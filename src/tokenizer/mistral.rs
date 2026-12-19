// The NemoChonk chat format, after models/templates/mistralai-NemoChonk.jinja
// in llama.cpp, without images.
use super::{to_json, Tokenizer};
use crate::{
    structured::{call_parts, Markers, Output},
    thinking::Thinking,
};
use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Value};

const BOS: u32 = 1;
pub const EOS: u32 = 2;
const INST: u32 = 3;
const INST_END: u32 = 4;
const TOOLS: u32 = 5;
const TOOLS_END: u32 = 6;
const RESULTS: u32 = 7;
const RESULTS_END: u32 = 8;
const CALLS: u32 = 9;
const SYSTEM: u32 = 17;
const SYSTEM_END: u32 = 18;
const ARGS: u32 = 32;
pub const THINK: u32 = 34;
pub const THINK_END: u32 = 35;
const SETTINGS: u32 = 36;
const SETTINGS_END: u32 = 37;

pub const MARKERS: Markers = Markers {
    open: CALLS,
    close: None,
    args: Some(ARGS),
    think: Some(THINK),
    end: EOS,
    vocab: 262144,
    tag: None,
    atem: false,
};

// NemoChonk has no "off": the lowest effort is "low".
fn effort(thinking: &Thinking) -> &'static str {
    match thinking.effort {
        "high" => "high",
        "xhigh" => "max",
        _ => "low",
    }
}

fn text(m: &Value) -> Result<String> {
    if let Some(parts) = m["content"].as_array() {
        let mut out = String::new();
        for part in parts {
            ensure!(part["type"] == "text", "only text content is supported");
            out.push_str(part["text"].as_str().context("missing text")?);
        }
        return Ok(out);
    }
    if m["content"].is_null() {
        return Ok(String::new());
    }
    Ok(m["content"]
        .as_str()
        .context("content must be text")?
        .to_owned())
}

// The available tools, in the order and shape the template lists them.
fn tool_list(tools: &[Value]) -> String {
    let specs: Vec<String> = tools
        .iter()
        .map(|t| {
            let f = &t["function"];
            let description = f["description"].as_str().unwrap_or_default();
            let parameters = if f["parameters"].is_null() {
                json!({})
            } else {
                f["parameters"].clone()
            };
            format!(
                r#"{{"type": "function", "function": {{"name": {}, "description": {}, "parameters": {}}}}}"#,
                json!(f["name"]),
                json!(description),
                to_json(&parameters)
            )
        })
        .collect();
    format!("[{}]", specs.join(", "))
}

struct Writer<'a> {
    tok: &'a Tokenizer,
    out: Vec<u32>,
    first_user: bool,
    // Whether the current block already holds text, so the next joins with a blank line.
    text: bool,
    calls: Vec<Value>,
    results: Vec<Value>,
}

impl Writer<'_> {
    fn encode(&mut self, s: &str) -> Result<()> {
        self.tok.encode(s, &mut self.out)
    }
    fn content(&mut self, m: &Value) -> Result<()> {
        let content = text(m)?;
        if content.is_empty() {
            return Ok(());
        }
        if std::mem::replace(&mut self.text, true) {
            self.encode("\n\n")?;
        }
        self.encode(&content)
    }
    fn system(&mut self, m: &Value) -> Result<()> {
        self.text = false;
        self.out.push(SYSTEM);
        self.content(m)?;
        self.out.push(SYSTEM_END);
        Ok(())
    }
    fn settings(&mut self, thinking: &Thinking, output: &Output) -> Result<()> {
        if !output.tools.is_empty() {
            self.out.push(TOOLS);
            self.encode(&tool_list(&output.tools))?;
            self.out.push(TOOLS_END);
        }
        let effort = json!(effort(thinking));
        let settings = match &output.schema {
            Some(schema) => format!(
                r#"{{"json_schema": {}, "reasoning_effort": {effort}}}"#,
                to_json(schema)
            ),
            None => format!(r#"{{"reasoning_effort": {effort}}}"#),
        };
        self.out.push(SETTINGS);
        self.encode(&settings)?;
        self.out.push(SETTINGS_END);
        Ok(())
    }
    fn user(
        &mut self,
        m: &Value,
        first: bool,
        last: bool,
        settings: (&Thinking, &Output),
    ) -> Result<()> {
        if std::mem::take(&mut self.first_user) {
            self.settings(settings.0, settings.1)?;
        }
        if first {
            self.out.push(INST);
        }
        self.content(m)?;
        if last {
            self.out.push(INST_END);
        }
        Ok(())
    }
    fn assistant(&mut self, m: &Value, first: bool, last: bool) -> Result<()> {
        if let Some(reasoning) = m["reasoning_content"].as_str().filter(|r| !r.is_empty()) {
            self.out.push(THINK);
            self.encode(reasoning)?;
            self.out.push(THINK_END);
            self.text = false;
        }
        self.content(m)?;
        if first {
            self.calls.clear();
        }
        if let Some(calls) = m["tool_calls"].as_array() {
            self.calls.extend(calls.iter().cloned());
        }
        if last {
            for call in self.calls.clone() {
                self.call(&call)?;
            }
            self.out.push(EOS);
        }
        Ok(())
    }
    fn call(&mut self, call: &Value) -> Result<()> {
        let (name, args) = call_parts(call)?;
        self.out.push(CALLS);
        self.encode(name)?;
        self.out.push(ARGS);
        match &call["function"]["arguments"] {
            Value::String(s) => self.encode(s),
            _ => self.encode(&to_json(&args)),
        }
    }
    // Results follow the order of the calls they answer, then any others.
    fn tool(&mut self, m: &Value, last: bool) -> Result<()> {
        self.results.push(m.clone());
        if !last {
            return Ok(());
        }
        let ids: Vec<Value> = self.calls.iter().map(|c| c["id"].clone()).collect();
        let mut ordered: Vec<Value> = vec![];
        for id in ids.iter().filter(|id| !id.is_null()) {
            ordered.extend(
                self.results
                    .iter()
                    .filter(|r| &r["tool_call_id"] == id)
                    .cloned(),
            );
        }
        ordered.extend(
            self.results
                .iter()
                .filter(|r| r["tool_call_id"].is_null() || !ids.contains(&r["tool_call_id"]))
                .cloned(),
        );
        for result in &ordered {
            self.out.push(RESULTS);
            self.encode(&text(result)?)?;
            self.out.push(RESULTS_END);
        }
        self.results.clear();
        self.calls.clear();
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
    let mut w = Writer {
        tok,
        out: vec![BOS],
        first_user: true,
        text: false,
        calls: vec![],
        results: vec![],
    };
    for (i, m) in list.iter().enumerate() {
        let role = m["role"].as_str().unwrap_or_default();
        let first = i == 0 || list[i - 1]["role"] != m["role"];
        let last = i + 1 == list.len() || list[i + 1]["role"] != m["role"];
        if first {
            w.text = false;
        }
        match role {
            "system" | "developer" => w.system(m)?,
            "user" => w.user(m, first, last, (thinking, output))?,
            "assistant" => w.assistant(m, first, last)?,
            "tool" => w.tool(m, last)?,
            _ => bail!("unsupported role {role:?} for NemoChonk"),
        }
    }
    Ok(w.out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn nemo() -> Result<Tokenizer> {
        let file = crate::gguf::FileMap::open(std::env::var("BAREBACK_TEST_NEMO")?)?;
        Tokenizer::new(&file)
    }
    fn weather() -> Value {
        json!({"tools":[{"type":"function","function":{"name":"get_weather",
            "description":"Weather now","parameters":{"type":"object",
            "properties":{"city":{"type":"string"}},"required":["city"]}}}]})
    }

    #[test]
    #[ignore = "needs the NemoChonk GGUF in BAREBACK_TEST_NEMO"]
    fn tool_history_layout() -> Result<()> {
        let tok = nemo()?;
        let request = weather();
        let output = Output::parse_with(&request, &tok.grammar, MARKERS)?;
        let messages = json!([
            {"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "content": null, "tool_calls": [{"id": "a", "type": "function",
                "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
            {"role": "tool", "tool_call_id": "a", "content": "18C"}
        ]);
        let ids = tok.chat(&messages, &Thinking::parse(&request)?, &output)?;
        let control: Vec<u32> = ids.iter().copied().filter(|&t| t < 1000).collect();
        let expected = [
            BOS,
            TOOLS,
            TOOLS_END,
            SETTINGS,
            SETTINGS_END,
            INST,
            INST_END,
            CALLS,
            ARGS,
            EOS,
            RESULTS,
            RESULTS_END,
        ];
        assert_eq!(control, expected);
        let between = |a: u32, b: u32| -> String {
            let (i, j) = (
                ids.iter().position(|&t| t == a).unwrap(),
                ids.iter().position(|&t| t == b).unwrap(),
            );
            String::from_utf8(
                ids[i + 1..j]
                    .iter()
                    .flat_map(|&t| tok.piece(t).to_vec())
                    .collect(),
            )
            .unwrap()
        };
        assert_eq!(
            between(TOOLS, TOOLS_END),
            r#"[{"type": "function", "function": {"name": "get_weather", "description": "Weather now", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]"#
        );
        assert_eq!(between(CALLS, ARGS), "get_weather");
        assert_eq!(between(RESULTS, RESULTS_END), "18C");
        Ok(())
    }

    #[test]
    #[ignore = "needs the NemoChonk GGUF in BAREBACK_TEST_NEMO"]
    fn required_tool_call_follows_the_grammar() -> Result<()> {
        let tok = nemo()?;
        let mut request = weather();
        request["tool_choice"] = json!("required");
        let mut output = Output::parse_with(&request, &tok.grammar, MARKERS)?;
        let mask = output.mask()?.context("no mask")?;
        assert!(mask.is_allowed(THINK) && mask.is_allowed(CALLS) && !mask.is_allowed(EOS));
        output.mark_thought();
        assert_eq!(output.forced()?, Some(CALLS));
        let mut ids = vec![CALLS];
        tok.encode("get_weather", &mut ids)?;
        ids.push(ARGS);
        tok.encode(r#"{"city": "Paris"}"#, &mut ids)?;
        let mut call = None;
        for &t in &ids {
            if t != CALLS {
                let mask = output.mask()?.context("no mask in call")?;
                assert!(mask.is_allowed(t), "token {t} masked");
            }
            if let crate::structured::Part::Call(c) =
                output.push(t, tok.piece(t), false, "t", false)?
            {
                call = Some(c);
            }
        }
        let call = call.context("no call")?;
        assert_eq!(call["function"]["name"], "get_weather");
        assert_eq!(call["function"]["arguments"], r#"{"city":"Paris"}"#);
        let after = output.mask()?.context("no mask after call")?;
        assert!(after.is_allowed(CALLS) && after.is_allowed(EOS) && !after.is_allowed(THINK));
        Ok(())
    }

    #[test]
    #[ignore = "needs the NemoChonk GGUF in BAREBACK_TEST_NEMO"]
    fn chat_layout_and_round_trip() -> Result<()> {
        let tok = nemo()?;
        let request = json!({"reasoning_effort": "high"});
        let output = Output::parse_with(&request, &tok.grammar, MARKERS)?;
        let messages = json!([
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello."},
            {"role": "user", "content": "Count: 1234567, ÄÖ ok?\n\n  done"}
        ]);
        let ids = tok.chat(&messages, &Thinking::parse(&request)?, &output)?;
        let control: Vec<u32> = ids.iter().copied().filter(|&t| t < 1000).collect();
        let expected = [
            BOS,
            SYSTEM,
            SYSTEM_END,
            SETTINGS,
            SETTINGS_END,
            INST,
            INST_END,
        ];
        assert_eq!(control[..7], expected);
        assert_eq!(control[7..], [EOS, INST, INST_END]);
        let text = |range: &[u32]| -> Vec<u8> {
            range.iter().flat_map(|&t| tok.piece(t).to_vec()).collect()
        };
        let settings = ids.iter().position(|&t| t == SETTINGS_END).unwrap();
        let start = ids.iter().position(|&t| t == SETTINGS).unwrap() + 1;
        assert_eq!(
            text(&ids[start..settings]),
            br#"{"reasoning_effort": "high"}"#
        );
        let last = ids.iter().rposition(|&t| t == INST).unwrap() + 1;
        assert_eq!(
            text(&ids[last..ids.len() - 1]),
            "Count: 1234567, ÄÖ ok?\n\n  done".as_bytes()
        );
        Ok(())
    }
}
