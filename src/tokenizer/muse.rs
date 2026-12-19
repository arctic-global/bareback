// The Muse Glimmer chat format, after the chat template in the GGUF, without
// images. Each assistant message is "<|start|>assistant to=RECIPIENT<|message|>".
use super::{to_json, Tokenizer};
use crate::{
    structured::{call_parts, Markers, Output},
    thinking::Thinking,
};
use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Value};

mod router;
pub use router::{Event, Router};

const BOS: u32 = 200000;
pub const END_OF_TEXT: u32 = 200001;
pub const EOM: u32 = 200007;
pub const EOT: u32 = 200008;
pub const START: u32 = 200022;
pub const MESSAGE: u32 = 200023;
const CUTOFF: &str = "2026-02-28";

// After a call only another call (EOM, then its message) or the end may follow.
pub const MARKERS: Markers = Markers {
    open: EOM,
    close: None,
    args: None,
    think: None,
    end: EOT,
    vocab: 202048,
    tag: Some(b"<atem:function_calls>"),
    atem: true,
};

// The template's reasoning strength for each effort. It has no "off".
// Without a reasoning_effort, the template's default of xhigh.
fn strength(thinking: &Thinking) -> u32 {
    if !thinking.given {
        return 512;
    }
    match thinking.effort {
        "medium" => 32,
        "high" => 256,
        "xhigh" => 512,
        _ => 8,
    }
}

// Caller text must not spell control tokens or media placeholders.
fn esc(s: &str) -> String {
    s.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}
fn esc_header(s: &str) -> String {
    esc(s).replace(['\r', '\n'], " ")
}
fn esc_attr(s: &str) -> String {
    esc_header(s)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn content(m: &Value) -> Result<String> {
    let c = &m["content"];
    if let Some(parts) = c.as_array() {
        let mut out = String::new();
        for part in parts {
            ensure!(part["type"] == "text", "only text content is supported");
            out.push_str(&esc(part["text"].as_str().context("missing text")?));
        }
        return Ok(out);
    }
    if c.is_null() {
        return Ok(String::new());
    }
    Ok(esc(c.as_str().context("content must be text")?))
}

// Today's date in UTC, as YYYY-MM-DD.
fn today() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let z = (secs / 86400) as i64 + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}")
}

// One line of the function schemas, as the template prints it.
fn function_line(f: &Value) -> String {
    let p = &f["parameters"];
    let params = match p.as_object() {
        None => r#"{"type": "object", "properties": {}, "additionalProperties": false}"#.into(),
        Some(map) if map.is_empty() => {
            r#"{"type": "object", "properties": {}, "additionalProperties": false}"#.into()
        }
        Some(map) if !map.contains_key("additionalProperties") => {
            let s = to_json(p);
            format!("{}, \"additionalProperties\": false}}", &s[..s.len() - 1])
        }
        Some(_) => to_json(p),
    };
    let description = f["description"].as_str().unwrap_or_default();
    format!(
        "\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}",
        esc(&to_json(&f["name"])),
        esc(&to_json(&json!(description))),
        esc(&params)
    )
}

const TOOL_INTRO: &str = "In this environment you have access to a set of tools you can use to answer the user's question.\n\nYou can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\nString and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\nHere are the functions available in JSONSchema format:\n";
const TOOL_EXAMPLES: &str = "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\nto=example_tool_name_1.example_function_name_1\n\n<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\nto=example_tool_name_2.example_function_name_2\n\n<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\nTool Use Constraints:\nYou can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.";

fn tool_defs(tools: &[Value]) -> String {
    let lines: String = tools
        .iter()
        .map(|t| function_line(&t["function"]))
        .collect();
    format!(
        "{TOOL_INTRO}// Tool metadata\n{{\"name\": \"\", \"description\": \"\"}}\n// Function schemas{lines}{TOOL_EXAMPLES}"
    )
}

fn recipients(tools: &[Value]) -> String {
    let mut out = String::from("Use the appropriate recipient for each message:\n\n- \"self\": private reasoning and tool planning.\n- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");
    let mut list = vec!["\"self\"".to_string(), "\"commentary\"".to_string()];
    if let Some(first) = tools.first() {
        let name = first["function"]["name"].as_str().unwrap_or_default();
        list.push(format!(
            "\"{}\"",
            esc_header(&format!("[func_name] (e.g., {name})"))
        ));
        out.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    list.push("\"user\"".into());
    out.push_str("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n");
    out.push_str(&format!("\n# Valid recipients: {}.", list.join(", ")));
    out
}

fn instructions(m: &Value) -> Result<String> {
    Ok(content(m)?
        .replace("Reasoning effort", "Reasoning strength")
        .replace("Reasoning Effort", "Reasoning Strength")
        .replace("reasoning effort", "reasoning strength")
        .replace("REASONING EFFORT", "REASONING STRENGTH"))
}

fn system(first: Option<&Value>, thinking: &Thinking, output: &Output) -> Result<String> {
    let mut parts = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs"
            .to_string(),
        format!("Knowledge cutoff: {CUTOFF}."),
        format!("Current date: {}.", today()),
    ];
    let given = first.map(instructions).transpose()?.unwrap_or_default();
    if !given.is_empty() {
        parts.push(given.clone());
    }
    if !output.tools.is_empty() {
        parts.push(tool_defs(&output.tools).trim().to_string());
    }
    if let Some(schema) = &output.schema {
        parts.push(format!("In your final response to the user's latest message the output must adhere to the following json schema: {}", esc(&to_json(schema))));
    }
    if !given.to_lowercase().contains("reasoning strength:") {
        parts.push(format!("Reasoning strength: {}.", strength(thinking)));
    }
    parts.push(recipients(&output.tools).trim().to_string());
    Ok(parts.join("\n\n"))
}

// An argument value as render_atem prints it.
fn atem_value(v: &Value) -> String {
    match v {
        Value::String(s) => esc(s),
        Value::Object(_) | Value::Array(_) => esc(&to_json(v)),
        _ => v.to_string(),
    }
}

fn atem(call: &Value) -> Result<String> {
    let (name, args) = call_parts(call)?;
    let mut out = format!(
        "<atem:function_calls>\n<atem:invoke name=\"{}\">\n",
        esc_attr(name)
    );
    for (k, v) in args.as_object().context("arguments must be an object")? {
        out.push_str(&format!(
            "<atem:parameter name=\"{}\">{}</atem:parameter>\n",
            esc_attr(k),
            atem_value(v)
        ));
    }
    out.push_str("</atem:invoke>\n</atem:function_calls>");
    Ok(out)
}

// The name of the function a tool message answers.
fn tool_name<'a>(m: &'a Value, list: &'a [Value]) -> Result<&'a str> {
    if let Some(name) = m["name"].as_str().filter(|n| !n.is_empty()) {
        return Ok(name);
    }
    let id = &m["tool_call_id"];
    list.iter()
        .rev()
        .filter_map(|x| x["tool_calls"].as_array())
        .flat_map(|calls| calls.iter().rev())
        .filter(|c| !id.is_null() && &c["id"] == id)
        .find_map(|c| c["function"]["name"].as_str())
        .or_else(|| id.as_str())
        .filter(|n| !n.is_empty())
        .context("tool message has no name and no matching tool_call_id")
}

struct Writer<'a> {
    tok: &'a Tokenizer,
    out: Vec<u32>,
}

impl Writer<'_> {
    fn message(&mut self, header: &str, body: &str, end: u32) -> Result<()> {
        self.out.push(START);
        self.tok.encode(header, &mut self.out)?;
        self.out.push(MESSAGE);
        self.tok.encode(body, &mut self.out)?;
        self.out.push(end);
        Ok(())
    }
    fn tool(&mut self, m: &Value, list: &[Value]) -> Result<()> {
        let name = tool_name(m, list)?;
        let body = format!(
            "<tool_output name=\"{}\">\n{}\n</tool_output>",
            esc_attr(name),
            content(m)?
        );
        self.message(&format!("tool {}", esc_header(name)), &body, EOT)
    }
    fn assistant(&mut self, m: &Value, end: u32) -> Result<()> {
        let reasoning = m["reasoning_content"]
            .as_str()
            .or_else(|| m["reasoning"].as_str())
            .filter(|r| !r.is_empty());
        if let Some(r) = reasoning {
            self.message("assistant to=self", &esc(r), EOM)?;
        }
        let body = content(m)?;
        if let Some(calls) = m["tool_calls"].as_array().filter(|c| !c.is_empty()) {
            if !body.is_empty() {
                self.message("assistant to=commentary", &body, EOM)?;
            }
            for (i, call) in calls.iter().enumerate() {
                let (name, _) = call_parts(call)?;
                let close = if i + 1 == calls.len() { end } else { EOM };
                self.message(
                    &format!("assistant to={}", esc_header(name)),
                    &atem(call)?,
                    close,
                )?;
            }
        } else if !body.is_empty() || reasoning.is_none() {
            self.message("assistant to=user", &body, EOT)?;
        }
        Ok(())
    }
}

pub(super) fn chat(
    tok: &Tokenizer,
    messages: &Value,
    thinking: &Thinking,
    output: &Output,
) -> Result<Vec<u32>> {
    let list = messages.as_array().context("messages must be an array")?;
    ensure!(!list.is_empty(), "empty messages");
    let instructed = matches!(list[0]["role"].as_str(), Some("system" | "developer"));
    let rest = &list[usize::from(instructed)..];
    let mut w = Writer {
        tok,
        out: vec![BOS],
    };
    w.out.push(START);
    tok.encode("system", &mut w.out)?;
    w.out.push(MESSAGE);
    tok.encode(
        &system(instructed.then(|| &list[0]), thinking, output)?,
        &mut w.out,
    )?;
    w.out.push(EOT);
    for (i, m) in rest.iter().enumerate() {
        let role = m["role"].as_str().unwrap_or_default();
        let same_next = rest.get(i + 1).is_some_and(|n| n["role"] == m["role"]);
        let end = if same_next { EOM } else { EOT };
        match role {
            "system" | "developer" => w.message(role, &content(m)?, EOT)?,
            "user" => w.message("user", &content(m)?, EOT)?,
            "tool" => w.tool(m, list)?,
            "assistant" => w.assistant(m, end)?,
            _ => bail!("unsupported role {role:?} for Muse Glimmer"),
        }
    }
    w.out.push(START);
    tok.encode("assistant", &mut w.out)?;
    Ok(w.out)
}

#[cfg(test)]
mod tests;
