// Tool calls in Muse Glimmer's ATEM markup: one invoke per call and one
// parameter element per argument. Strings are written raw, other values as JSON.
use anyhow::{Context, Result};
use llguidance::api::TopLevelGrammar;
use serde_json::{json, Map, Value};

const INVOKE: &str = "<atem:invoke name=\"";
const PARAM: &str = "<atem:parameter name=\"";
const PARAM_END: &str = "</atem:parameter>";

enum Kind {
    Text,
    Choice(Vec<String>),
    Json,
}

fn kind(schema: &Value) -> Kind {
    if let Some(c) = schema["const"].as_str() {
        return Kind::Choice(vec![c.to_owned()]);
    }
    let stringy = schema["type"].is_null() || schema["type"] == "string";
    let choices: Option<Vec<String>> = schema["enum"]
        .as_array()
        .and_then(|list| list.iter().map(|v| v.as_str().map(str::to_owned)).collect());
    match choices {
        Some(list) if stringy => Kind::Choice(list),
        None if schema["type"] == "string" && schema["enum"].is_null() => Kind::Text,
        _ => Kind::Json,
    }
}

fn literal(s: &str) -> String {
    serde_json::to_string(s).expect("strings serialize")
}

// A property schema with the definitions of its parameters, so local
// references still resolve when it stands alone.
fn standalone(schema: &Value, params: &Value) -> Value {
    let mut s = schema.clone();
    for key in ["$defs", "definitions"] {
        if !params[key].is_null() && s.is_object() {
            s[key] = params[key].clone();
        }
    }
    s
}

// The value of one parameter and its closing tag, plus any rule it needs.
fn value(rule: &str, schema: &Value, params: &Value, rules: &mut String) -> String {
    let end = literal(PARAM_END);
    match kind(schema) {
        Kind::Text => {
            rules.push_str(&format!("{rule}[suffix={end}]: /(?s:.*)/\n"));
            rule.to_owned()
        }
        Kind::Choice(list) => {
            let alts: Vec<String> = list.iter().map(|s| literal(s)).collect();
            format!("({}) {end}", alts.join(" | "))
        }
        Kind::Json => format!("%json {} {end}", standalone(schema, params)),
    }
}

// Arguments go in the order of the schema; required ones may not be skipped.
fn call_rule(i: usize, name: &str, params: &Value, rules: &mut String) -> String {
    let required: Vec<&str> = params["required"]
        .as_array()
        .map(|r| r.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let mut body = vec![literal(&format!("{INVOKE}{name}\">\n"))];
    if let Some(props) = params["properties"].as_object() {
        for (j, (key, schema)) in props.iter().enumerate() {
            let v = value(&format!("v{i}_{j}"), schema, params, rules);
            let open = literal(&format!("{PARAM}{key}\">"));
            let optional = if required.contains(&key.as_str()) {
                ""
            } else {
                "?"
            };
            body.push(format!("({open} {v} \"\\n\"){optional}"));
        }
    }
    body.push(literal("</atem:invoke>\n</atem:function_calls>"));
    body.join(" ")
}

// The opening tag is optional: a call found in text starts after it.
pub fn grammar(calls: &[(String, Value)]) -> TopLevelGrammar {
    let mut rules = String::new();
    let mut names = vec![];
    for (i, (name, params)) in calls.iter().enumerate() {
        let body = call_rule(i, name, params, &mut rules);
        rules.push_str(&format!("c{i}: {body}\n"));
        names.push(format!("c{i}"));
    }
    TopLevelGrammar::from_lark(format!(
        "start: \"<atem:function_calls>\"? \"\\n\" ({})\n{rules}",
        names.join(" | ")
    ))
}

fn after<'a>(text: &'a str, mark: &str) -> Option<&'a str> {
    text.find(mark).map(|i| &text[i + mark.len()..])
}

// The name and arguments of a finished call, as {"name", "arguments"}.
pub fn parse(data: &[u8], tools: &[Value]) -> Result<Value> {
    let text = std::str::from_utf8(data)?;
    let rest = after(text, INVOKE).context("call has no invoke")?;
    let (name, mut rest) = rest.split_once("\">").context("unterminated invoke")?;
    let f = tools
        .iter()
        .map(|t| &t["function"])
        .find(|f| f["name"] == name)
        .with_context(|| format!("unknown function {name}"))?;
    let props = &f["parameters"]["properties"];
    let mut args = Map::new();
    while let Some(next) = after(rest, PARAM) {
        let (key, tail) = next.split_once("\">").context("unterminated parameter")?;
        let (raw, tail) = tail.split_once(PARAM_END).context("unclosed parameter")?;
        let v = match kind(&props[key]) {
            Kind::Json => {
                serde_json::from_str(raw).with_context(|| format!("argument {key} is not JSON"))?
            }
            _ => json!(raw),
        };
        args.insert(key.to_owned(), v);
        rest = tail;
    }
    Ok(json!({"name": name, "arguments": args}))
}
