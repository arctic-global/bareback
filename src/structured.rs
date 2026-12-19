use anyhow::{bail, ensure, Context, Result};
use llguidance::{
    api::TopLevelGrammar,
    toktrie::{ApproximateTokEnv, SimpleVob, TokEnv, TokRxInfo, TokTrie},
    Matcher, ParserFactory,
};
use serde_json::{json, Value};
use std::{collections::HashSet, sync::Arc};

mod atem;

pub const OPEN: u32 = 248058;
pub const CLOSE: u32 = 248059;
pub const END: u32 = 248046;

// The control tokens that frame tool calls and answers in a chat format.
#[derive(Clone, Copy)]
pub struct Markers {
    pub open: u32,
    // Qwen4 ends a call with a token; Mistral calls end with their JSON.
    pub close: Option<u32>,
    // Mistral separates the function name from its arguments with a token.
    pub args: Option<u32>,
    // A reasoning block the model may open before a forced answer.
    pub think: Option<u32>,
    pub end: u32,
    pub vocab: usize,
    // Plain-text spelling of `open` that the model may write instead.
    pub tag: Option<&'static [u8]>,
    // Calls use Muse Glimmer's ATEM markup instead of JSON.
    pub atem: bool,
}

pub const QWEN: Markers = Markers {
    open: OPEN,
    close: Some(CLOSE),
    args: None,
    think: None,
    end: END,
    vocab: 248320,
    tag: Some(b"<tool_call>"),
    atem: false,
};

pub fn factory(
    bytes: &[Vec<u8>],
    control: std::ops::Range<usize>,
    end: u32,
) -> Result<ParserFactory> {
    let mut vocab = bytes.to_vec();
    // Control tokens must never be admitted as bytes inside JSON strings.
    for word in &mut vocab[control] {
        word.insert(0, TokTrie::SPECIAL_TOKEN_MARKER);
    }
    let info = TokRxInfo::new(vocab.len() as u32, end);
    let env: TokEnv = Arc::new(ApproximateTokEnv::new(TokTrie::from(&info, &vocab)));
    ParserFactory::new_simple(&env)
}

struct Grammar {
    matcher: Matcher,
    validator: jsonschema::Validator,
}

impl Grammar {
    fn new(factory: &ParserFactory, schema: Value) -> Result<Self> {
        let grammar = TopLevelGrammar::from_json_schema(schema.clone());
        Self::with(factory, &schema, grammar)
    }
    // Generation follows `grammar`; the finished value is checked against `schema`.
    fn with(factory: &ParserFactory, schema: &Value, grammar: TopLevelGrammar) -> Result<Self> {
        let validator = jsonschema::validator_for(schema)
            .map_err(|e| anyhow::anyhow!("invalid JSON schema: {e}"))?;
        let parser = factory
            .create_parser(grammar)
            .map_err(|e| anyhow::anyhow!("cannot compile JSON schema: {e}"))?;
        let matcher = Matcher::new(Ok(parser));
        if let Some(e) = matcher.get_error() {
            bail!("{e}")
        }
        Ok(Self { matcher, validator })
    }
    fn check(&self, data: &[u8]) -> Result<Value> {
        let v = serde_json::from_slice(data)?;
        ensure!(
            self.validator.is_valid(&v),
            "generated value failed schema validation"
        );
        Ok(v)
    }
}

fn function_name(f: &Value) -> Result<&str> {
    let name = f["name"]
        .as_str()
        .context("function.name must be a string")?;
    ensure!(
        (1..=64).contains(&name.len())
            && name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-')),
        "invalid function name"
    );
    Ok(name)
}

// The name and arguments of a call from the conversation history.
pub fn call_parts(call: &Value) -> Result<(&str, Value)> {
    let f = &call["function"];
    let name = function_name(f)?;
    let args = match &f["arguments"] {
        Value::String(s) => serde_json::from_str(s).context("tool arguments must encode JSON")?,
        Value::Null => json!({}),
        value => value.clone(),
    };
    ensure!(args.is_object(), "tool arguments must be an object");
    Ok((name, args))
}

pub fn history(call: &Value) -> Result<String> {
    let (name, args) = call_parts(call)?;
    Ok(json!({"name":name,"arguments":args}).to_string())
}

fn skip_spaces(text: &[u8]) -> &[u8] {
    let n = text.iter().take_while(|&&c| c == b' ').count();
    &text[n..]
}

// Start and end of `tag` in `text`. Spaces may follow the tag's `<`.
fn find_tag(text: &[u8], tag: &[u8]) -> Option<(usize, usize)> {
    (0..text.len())
        .filter(|&i| text[i] == tag[0])
        .find_map(|i| {
            let rest = skip_spaces(&text[i + 1..]);
            let end = text.len() - rest.len() + tag.len() - 1;
            rest.starts_with(&tag[1..]).then_some((i, end))
        })
}

// Length of the end of `text` that may still grow into `tag`.
fn tag_start_len(text: &[u8], tag: &[u8]) -> usize {
    text.iter().rposition(|&c| c == tag[0]).map_or(0, |i| {
        let rest = skip_spaces(&text[i + 1..]);
        if tag[1..].starts_with(rest) {
            text.len() - i
        } else {
            0
        }
    })
}

// A grammar for `name[ARGS]{arguments}` with the separator token `args`.
fn lark_calls(calls: &[(String, Value)], args: u32) -> TopLevelGrammar {
    let rules: String = calls
        .iter()
        .enumerate()
        .map(|(i, (name, params))| format!("c{i}: \"{name}\" <[{args}]> %json {params}\n"))
        .collect();
    let names: Vec<String> = (0..calls.len()).map(|i| format!("c{i}")).collect();
    TopLevelGrammar::from_lark(format!("start: {}\n{rules}", names.join(" | ")))
}

// Each parameters schema was a document root before embedding in anyOf.
fn embed_refs(node: &mut Value, prefix: &str) -> Result<()> {
    match node {
        Value::Object(map) => {
            for (key, value) in map {
                if key == "$ref" {
                    let target = value.as_str().context("expected string $ref")?;
                    ensure!(
                        target.starts_with('#'),
                        "only local function schema references are supported"
                    );
                    *value = json!(format!("{prefix}{}", &target[1..]));
                } else if !matches!(key.as_str(), "const" | "enum" | "default" | "examples") {
                    embed_refs(value, prefix)?;
                }
            }
        }
        Value::Array(list) => {
            for v in list {
                embed_refs(v, prefix)?;
            }
        }
        _ => {}
    }
    Ok(())
}

pub struct Output {
    pub instruction: String,
    // The answer schema and the offered tools, for formats that list them apart.
    pub schema: Option<Value>,
    pub tools: Vec<Value>,
    markers: Markers,
    // The name of the call in progress, once its arguments begin.
    name: Option<String>,
    thought: bool,
    response: Option<Grammar>,
    tool: Option<Grammar>,
    required: bool,
    parallel: bool,
    active: Option<Box<Matcher>>,
    data: Vec<u8>,
    pub calls: Vec<Value>,
    started: bool,
    probe: Vec<u8>,
}
pub enum Part {
    Text(Vec<u8>),
    More,
    Call(Value),
    Json(String),
}
impl Output {
    #[cfg(test)]
    pub fn parse(j: &Value, factory: &ParserFactory) -> Result<Self> {
        Self::parse_with(j, factory, QWEN)
    }
    pub fn parse_with(j: &Value, factory: &ParserFactory, markers: Markers) -> Result<Self> {
        let mut instruction = String::new();
        let format = &j["response_format"];
        let schema = match format["type"].as_str() {
            None if format.is_null() => None,
            Some("text") => None,
            Some("json_object") => Some(json!({"type":"object"})),
            Some("json_schema") => {
                let spec = &format["json_schema"];
                ensure!(
                    spec["schema"].is_object(),
                    "missing response_format.json_schema.schema"
                );
                Some(spec["schema"].clone())
            }
            _ => bail!("response_format.type must be text, json_object or json_schema"),
        };
        let response = if let Some(schema) = &schema {
            instruction.push_str(&format!("\n\nFor your final answer, return only valid JSON matching this schema without markdown:\n{schema}"));
            Some(Grammar::new(factory, schema.clone())?)
        } else {
            None
        };

        let parallel = if j["parallel_tool_calls"].is_null() {
            true
        } else {
            j["parallel_tool_calls"]
                .as_bool()
                .context("parallel_tool_calls must be boolean")?
        };
        let choice = &j["tool_choice"];
        let mut named = None;
        let required = match choice.as_str() {
            None if choice.is_null() => false,
            Some("auto" | "none") => false,
            Some("required") => true,
            None if choice["type"] == "function" => {
                named = Some(function_name(&choice["function"])?);
                true
            }
            _ => bail!("expected auto, none, required, or a named function for tool_choice"),
        };
        let mut variants = vec![];
        let mut names = HashSet::new();
        let mut specs = String::new();
        let mut listed = vec![];
        let mut calls = vec![];
        if !j["tools"].is_null() {
            let tools = j["tools"].as_array().context("tools must be an array")?;
            ensure!(tools.len() <= 128, "at most 128 tools");
            for tool in tools {
                ensure!(tool["type"] == "function", "expected a function tool");
                let f = &tool["function"];
                let name = function_name(f)?;
                ensure!(names.insert(name), "duplicate function {name}");
                if choice == "none" || named.is_some_and(|n| n != name) {
                    continue;
                }
                let mut params = f
                    .get("parameters")
                    .cloned()
                    .unwrap_or_else(|| json!({"type":"object","additionalProperties":false}));
                ensure!(
                    params.is_object() && (params["type"].is_null() || params["type"] == "object"),
                    "expected object parameters for {name}"
                );
                if params["type"].is_null() {
                    params["type"] = json!("object");
                }
                calls.push((name.to_owned(), params.clone()));
                listed.push(tool.clone());
                embed_refs(
                    &mut params,
                    &format!("#/anyOf/{}/properties/arguments", variants.len()),
                )?;
                variants.push(
                    json!({"type":"object","properties":{"name":{"const":name},"arguments":params},
                    "required":["name","arguments"],"additionalProperties":false}),
                );
                specs.push_str(&format!("{tool}\n"));
            }
        }
        ensure!(
            !required || !variants.is_empty(),
            "tool_choice requires a matching tool"
        );
        let tool = if variants.is_empty() {
            None
        } else {
            instruction.push_str(&format!("\n\n# Tools\n\nFunction signatures:\n<tools>\n{specs}</tools>\n\nUse only listed functions. Do not invent tool results."));
            if required {
                instruction.push_str("\nYou must call a function.");
            }
            if !parallel {
                instruction.push_str("\nCall exactly one function if you use a tool.");
            }
            let schema = json!({"anyOf":variants});
            let grammar = match markers.args {
                Some(args) => lark_calls(&calls, args),
                None if markers.atem => atem::grammar(&calls),
                None => TopLevelGrammar::from_json_schema(schema.clone()),
            };
            Some(Grammar::with(factory, &schema, grammar).context("invalid function parameters")?)
        };
        Ok(Self {
            instruction,
            schema,
            tools: listed,
            markers,
            name: None,
            thought: false,
            response,
            tool,
            parallel,
            required,
            active: None,
            data: vec![],
            calls: vec![],
            started: false,
            probe: Vec::new(),
        })
    }

    pub fn has_tools(&self) -> bool {
        self.tool.is_some()
    }
    pub fn required(&self) -> bool {
        self.required
    }
    // The format announced a call: its markup follows.
    pub fn expect_call(&mut self) -> Result<()> {
        let tool = self.tool.as_ref().context("unexpected tool call")?;
        self.active = Some(Box::new(tool.matcher.clone()));
        self.started = true;
        self.data.clear();
        self.name = None;
        Ok(())
    }
    pub fn free_tool_text(&self) -> bool {
        self.tool.is_some()
            && (!self.required || self.started)
            && self.response.is_none()
            && self.calls.is_empty()
            && self.active.is_none()
            && self.probe.is_empty()
    }
    pub fn structured(&self) -> bool {
        self.tool.is_some() || self.response.is_some()
    }
    pub fn finished(&self) -> bool {
        !self.calls.is_empty() && !self.parallel
    }
    // The model opened its reasoning; it may not open another before answering.
    pub fn mark_thought(&mut self) {
        self.thought = true;
    }
    fn may_think(&self) -> Option<u32> {
        self.markers
            .think
            .filter(|_| !self.thought && !self.started)
    }
    pub fn forced(&mut self) -> Result<Option<u32>> {
        if self.required && !self.started && self.may_think().is_none() {
            return Ok(Some(self.markers.open));
        }
        if let (Some(m), Some(close)) = (&mut self.active, self.markers.close) {
            if m.is_accepting()? {
                return Ok(Some(close));
            }
        }
        Ok(None)
    }
    pub fn has_schema(&self) -> bool {
        self.response.is_some()
    }
    // The GPU reads the same bitset produced by the parser. Only the actual
    // chosen token is ever pushed into the live grammar.
    pub fn mask(&mut self) -> Result<Option<SimpleVob>> {
        let think = self.may_think();
        let mut mask = self.answer_mask()?;
        if let (Some(mask), Some(think)) = (&mut mask, think) {
            mask.allow_token(think);
        }
        Ok(mask)
    }
    fn answer_mask(&mut self) -> Result<Option<SimpleVob>> {
        let Markers {
            open, end, vocab, ..
        } = self.markers;
        if let Some(m) = &mut self.active {
            return Ok(Some(m.compute_mask()?));
        }
        let only = |tokens: &[u32]| {
            let mut mask = SimpleVob::alloc(vocab);
            tokens.iter().for_each(|&t| mask.allow_token(t));
            mask
        };
        if !self.calls.is_empty() {
            return Ok(Some(only(&[open, end])));
        }
        if self.required && !self.started {
            return Ok(Some(only(&[open])));
        }
        if let Some(r) = &mut self.response {
            let mut mask = r.matcher.compute_mask()?;
            if !self.started && self.tool.is_some() {
                mask.allow_token(open);
            }
            return Ok(Some(mask));
        }
        Ok(None)
    }

    // A tag can be one Qwen control token or normal BPE pieces. Hold only
    // possible tag prefixes, never emitting them as content before deciding.
    fn probe_call(&mut self, bytes: &[u8], last: bool) -> Result<Part> {
        let Some(tag) = self.markers.tag else {
            return Ok(Part::Text(bytes.to_vec()));
        };
        self.probe.extend_from_slice(bytes);
        if let Some((i, end)) = find_tag(&self.probe, tag) {
            let mut matcher = self
                .tool
                .as_ref()
                .context("unexpected tool marker")?
                .matcher
                .clone();
            self.data = self.probe.split_off(end);
            self.probe.truncate(i);
            if !self.data.is_empty() {
                let ids = matcher.tok_env()?.tok_trie().greedy_tokenize(&self.data);
                matcher.consume_tokens(&ids)?;
            }
            self.active = Some(Box::new(matcher));
            return Ok(Part::Text(std::mem::take(&mut self.probe)));
        }
        let keep = if last {
            0
        } else {
            tag_start_len(&self.probe, tag)
        };
        let tail = self.probe.split_off(self.probe.len() - keep);
        Ok(Part::Text(std::mem::replace(&mut self.probe, tail)))
    }
    // `end` marks the model's end-of-answer tokens.
    pub fn push(
        &mut self,
        t: u32,
        bytes: &[u8],
        end: bool,
        request_id: &str,
        last: bool,
    ) -> Result<Part> {
        self.started = true;
        if let Some(tool) = self.tool.as_ref().filter(|_| t == self.markers.open) {
            self.active = Some(Box::new(tool.matcher.clone()));
            self.data.clear();
            self.name = None;
            return Ok(Part::More);
        }
        if self.active.is_some() {
            return self.push_call(t, bytes, request_id);
        }
        if end {
            if let Some(r) = &self.response {
                if self.calls.is_empty() {
                    r.check(&self.data)?;
                    return Ok(Part::Json(String::from_utf8(std::mem::take(
                        &mut self.data,
                    ))?));
                }
            }
            return Ok(Part::Text(std::mem::take(&mut self.probe)));
        }
        if let Some(r) = &mut self.response {
            r.matcher.consume_token(t)?;
            self.data.extend_from_slice(bytes);
            if r.matcher.is_accepting()? && matches!(self.data.last(), Some(b'}' | b']')) {
                r.check(&self.data)?;
                return Ok(Part::Json(String::from_utf8(std::mem::take(
                    &mut self.data,
                ))?));
            }
            return Ok(Part::More);
        }
        if self.tool.is_some() {
            self.probe_call(bytes, last)
        } else {
            Ok(Part::Text(bytes.to_vec()))
        }
    }

    fn push_call(&mut self, t: u32, bytes: &[u8], request_id: &str) -> Result<Part> {
        if Some(t) == self.markers.close {
            return self.finish_call(request_id);
        }
        let m = self.active.as_mut().context("no call in progress")?;
        m.consume_token(t)?;
        if Some(t) == self.markers.args {
            self.name = Some(String::from_utf8(std::mem::take(&mut self.data))?);
            return Ok(Part::More);
        }
        self.data.extend_from_slice(bytes);
        if self.markers.close.is_none() && m.is_accepting()? {
            return self.finish_call(request_id);
        }
        Ok(Part::More)
    }
    fn finish_call(&mut self, request_id: &str) -> Result<Part> {
        let tool = self.tool.as_ref().context("unexpected tool call")?;
        let v = match self.name.take() {
            Some(name) => {
                let args: Value = serde_json::from_slice(&self.data)?;
                tool.check(json!({"name":name,"arguments":args}).to_string().as_bytes())?
            }
            None if self.markers.atem => {
                let v = atem::parse(&self.data, &self.tools)?;
                tool.check(v.to_string().as_bytes())?
            }
            None => tool.check(&self.data)?,
        };
        let idx = self.calls.len();
        let mut call = json!({"id":format!("call_{request_id}_{idx}"),"type":"function",
            "function":{"name":v["name"],"arguments":v["arguments"].to_string()}});
        self.calls.push(call.clone());
        call["index"] = json!(idx);
        self.active = None;
        self.data.clear();
        Ok(Part::Call(call))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn factory_for_test() -> ParserFactory {
        ParserFactory::new_simple(&ApproximateTokEnv::single_byte_env()).unwrap()
    }
    fn request() -> Value {
        json!({"tools":[{"type":"function","function":{
            "name":"add","parameters":{"type":"object","properties":{"x":{"type":"integer"}},
            "required":["x"],"additionalProperties":false}
        }}],"parallel_tool_calls":false})
    }
    #[test]
    fn split_tag_and_typed_argument() -> Result<()> {
        let mut out = Output::parse(&request(), &factory_for_test())?;
        for bytes in [b"<to".as_slice(), b"ol_call>{\""] {
            assert!(matches!(out.probe_call(bytes,false)?,Part::Text(s) if s.is_empty()));
        }
        for b in br#"name":"add","arguments":{"x":42}}"# {
            out.push(*b as u32, &[*b], false, "test", false)?;
        }
        assert_eq!(out.forced()?, Some(CLOSE));
        let Part::Call(delta) = out.push(CLOSE, b"</tool_call>", false, "test", false)? else {
            bail!("missing call")
        };
        assert_eq!(delta["index"], 0);
        assert!(out.calls[0].get("index").is_none());
        assert!(out.finished());
        assert_eq!(
            history(&out.calls[0])?,
            r#"{"name":"add","arguments":{"x":42}}"#
        );
        Ok(())
    }
    // The model sometimes writes the tag as plain text with a space after `<`.
    #[test]
    fn spaced_tag_opens_a_call() -> Result<()> {
        let mut out = Output::parse(&request(), &factory_for_test())?;
        for (bytes, text) in [
            (
                b"sure, here:\n\n<".as_slice(),
                b"sure, here:\n\n".as_slice(),
            ),
            (b" tool", b""),
            (b"_call>{\"", b""),
        ] {
            assert!(matches!(out.probe_call(bytes,false)?,Part::Text(s) if s==text));
        }
        for b in br#"name":"add","arguments":{"x":1}}"# {
            out.push(*b as u32, &[*b], false, "test", false)?;
        }
        assert!(matches!(
            out.push(CLOSE, b"</tool_call>", false, "test", false)?,
            Part::Call(_)
        ));
        Ok(())
    }
    #[test]
    fn schema_blocks_invalid_enum() -> Result<()> {
        let j = json!({"response_format":{"type":"json_schema","json_schema":{"name":"recovery",
            "strict":true,"schema":{"type":"object","required":["action"],"additionalProperties":false,
            "properties":{"action":{"type":"string","enum":["retry","abort"]}}}}}});
        let mut out = Output::parse(&j, &factory_for_test())?;
        for b in br#"{"action":""# {
            out.push(*b as u32, &[*b], false, "test", false)?;
        }
        let mask = out.mask()?.unwrap();
        assert!(mask.is_allowed(b'r' as u32) && mask.is_allowed(b'a' as u32));
        assert!(!mask.is_allowed(b'x' as u32));
        for b in b"retry\"" {
            out.push(*b as u32, &[*b], false, "test", false)?;
        }
        assert!(
            matches!(out.push(b'}' as u32,b"}",false,"test",false)?,Part::Json(s) if s==r#"{"action":"retry"}"#)
        );
        Ok(())
    }
    #[test]
    fn tool_choice_and_plain_text() -> Result<()> {
        let factory = factory_for_test();
        let mut j = request();
        let mut out = Output::parse(&j, &factory)?;
        assert!(matches!(out.probe_call(b"some <t",false)?,Part::Text(s) if s==b"some "));
        assert!(matches!(out.probe_call(b"ext>",false)?,Part::Text(s) if s==b"<text>"));
        j["tool_choice"] = json!("none");
        assert!(!Output::parse(&j, &factory)?.structured());
        j["tool_choice"] = json!("required");
        assert_eq!(Output::parse(&j, &factory)?.forced()?, Some(OPEN));
        j["tool_choice"] = json!({"type":"function","function":{"name":"unknown"}});
        assert!(Output::parse(&j, &factory).is_err());
        Ok(())
    }

    const ATEM: Markers = Markers {
        open: 0,
        close: None,
        args: None,
        think: None,
        end: 0,
        vocab: 257,
        tag: Some(b"<atem:function_calls>"),
        atem: true,
    };
    fn atem_request() -> Value {
        json!({"tools":[{"type":"function","function":{"name":"add","parameters":{
            "type":"object","properties":{"x":{"type":"integer"},"note":{"type":"string"},
            "mode":{"enum":["fast","slow"]}},"required":["x"]}}}]})
    }
    // Feeds `text` byte by byte, each byte allowed by the mask; returns the call.
    fn feed(out: &mut Output, text: &str) -> Result<Option<Value>> {
        let mut call = None;
        for &b in text.as_bytes() {
            let mask = out.mask()?.context("no mask in call")?;
            ensure!(mask.is_allowed(b as u32), "byte {:?} masked", b as char);
            if let Part::Call(c) = out.push(b as u32, &[b], false, "t", false)? {
                call = Some(c);
            }
        }
        Ok(call)
    }

    #[test]
    fn atem_call_after_announced_message() -> Result<()> {
        let mut out = Output::parse_with(&atem_request(), &factory_for_test(), ATEM)?;
        out.expect_call()?;
        let text = "<atem:function_calls>\n<atem:invoke name=\"add\">\n<atem:parameter name=\"x\">42</atem:parameter>\n<atem:parameter name=\"note\">two\nlines </atem:parameter>\n<atem:parameter name=\"mode\">slow</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        let call = feed(&mut out, text)?.context("no call")?;
        assert_eq!(call["function"]["name"], "add");
        let args: Value = serde_json::from_str(call["function"]["arguments"].as_str().unwrap())?;
        assert_eq!(args, json!({"x":42,"note":"two\nlines ","mode":"slow"}));
        Ok(())
    }

    #[test]
    fn atem_call_found_in_text() -> Result<()> {
        let mut out = Output::parse_with(&atem_request(), &factory_for_test(), ATEM)?;
        let mut shown = vec![];
        for part in [
            "Sure.\n<atem:func",
            "tion_calls>\n<atem:invoke name=\"add\">\n",
        ] {
            let Part::Text(t) = out.push(1, part.as_bytes(), false, "t", false)? else {
                bail!("expected text")
            };
            shown.extend(t);
        }
        assert_eq!(shown, b"Sure.\n");
        let rest =
            "<atem:parameter name=\"x\">7</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        let call = feed(&mut out, rest)?.context("no call")?;
        assert_eq!(call["function"]["arguments"], r#"{"x":7}"#);
        Ok(())
    }

    #[test]
    fn atem_grammar_keeps_required_and_types() -> Result<()> {
        let mut out = Output::parse_with(&atem_request(), &factory_for_test(), ATEM)?;
        out.expect_call()?;
        let head = "<atem:function_calls>\n<atem:invoke name=\"add\">\n<atem:parameter name=\"";
        feed(&mut out, head)?;
        let allowed = |out: &mut Output, b: u8| -> Result<bool> {
            Ok(out.mask()?.context("no mask")?.is_allowed(b as u32))
        };
        // `x` is required and comes first.
        assert!(!allowed(&mut out, b'n')?);
        feed(&mut out, "x\">")?;
        assert!(!allowed(&mut out, b'a')?);
        feed(
            &mut out,
            "1</atem:parameter>\n<atem:parameter name=\"mode\">",
        )?;
        assert!(!allowed(&mut out, b'm')? && allowed(&mut out, b's')?);
        Ok(())
    }
}
