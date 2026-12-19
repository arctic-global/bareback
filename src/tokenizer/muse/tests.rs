use super::*;
use crate::structured::Part;

fn muse() -> Result<Tokenizer> {
    let file = crate::gguf::FileMap::open(std::env::var("BAREBACK_TEST_MUSE")?)?;
    Tokenizer::new(&file)
}
fn weather() -> Value {
    json!({"tools":[{"type":"function","function":{"name":"get_weather",
        "description":"Weather now","parameters":{"type":"object",
        "properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}}]})
}
fn text(tok: &Tokenizer, ids: &[u32]) -> String {
    String::from_utf8(ids.iter().flat_map(|&t| tok.piece(t).to_vec()).collect()).unwrap()
}
fn ids(tok: &Tokenizer, s: &str) -> Result<Vec<u32>> {
    let mut out = vec![];
    tok.encode(s, &mut out)?;
    Ok(out)
}

#[test]
#[ignore = "needs the Muse Glimmer GGUF in BAREBACK_TEST_MUSE"]
fn chat_layout() -> Result<()> {
    let tok = muse()?;
    let request = weather();
    let output = Output::parse_with(&request, &tok.grammar, MARKERS)?;
    let messages = json!([
        {"role": "system", "content": "Be brief. Reasoning effort matters."},
        {"role": "user", "content": "Weather in <|Paris|>?"},
        {"role": "assistant", "reasoning_content": "Look it up.", "content": null,
         "tool_calls": [{"id": "a", "type": "function",
            "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
        {"role": "tool", "tool_call_id": "a", "content": "18C"}
    ]);
    let out = tok.chat(&messages, &Thinking::parse(&json!({}))?, &output)?;
    let control: Vec<u32> = out.iter().copied().filter(|&t| t >= 200000).collect();
    let m = |end| [START, MESSAGE, end];
    let mut expected = vec![BOS];
    for end in [EOT, EOT, EOM, EOT, EOT] {
        expected.extend(m(end));
    }
    expected.push(START);
    assert_eq!(control, expected);
    let all = text(&tok, &out[1..]);
    let messages: Vec<&str> = all.split("<|start|>").skip(1).collect();
    let system = messages[0];
    assert!(system.starts_with("system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nCurrent date: "));
    assert!(system.contains(".\n\nBe brief. Reasoning strength matters.\n\nIn this environment"));
    assert!(system.contains("// Function schemas\n{\"name\": \"get_weather\", \"description\": \"Weather now\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}, \"days\": {\"type\": \"integer\"}}, \"required\": [\"city\"], \"additionalProperties\": false}}\n\n"));
    assert!(system.ends_with("one per message.\n\nReasoning strength: 512.\n\nUse the appropriate recipient for each message:\n\n- \"self\": private reasoning and tool planning.\n- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n- \"tool\" or \"[tool name]\": the name of the tool to call.\n- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: \"self\", \"commentary\", \"[func_name] (e.g., get_weather)\", \"user\".<|eot|>"));
    assert_eq!(messages[1], "user<|message|>Weather in < |Paris|>?<|eot|>");
    assert_eq!(
        messages[2],
        "assistant to=self<|message|>Look it up.<|eom|>"
    );
    assert_eq!(messages[3], "assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>");
    assert_eq!(
        messages[4],
        "tool get_weather<|message|><tool_output name=\"get_weather\">\n18C\n</tool_output><|eot|>"
    );
    assert_eq!(messages[5], "assistant");
    Ok(())
}

#[test]
#[ignore = "needs the Muse Glimmer GGUF in BAREBACK_TEST_MUSE"]
fn text_round_trips() -> Result<()> {
    let tok = muse()?;
    for s in [
        "Count: 1234567, ÄÖ ok?\n\n  done",
        "don't  stop\t\r\n",
        "日本語 テスト",
    ] {
        assert_eq!(text(&tok, &ids(&tok, s)?), s);
    }
    Ok(())
}

// Feeds the router, and the output for body tokens, as the session does.
struct Turn {
    router: Router,
    output: Output,
    reasoning: String,
    calls: Vec<Value>,
}

impl Turn {
    fn new(tok: &Tokenizer, request: &Value) -> Result<Self> {
        let output = Output::parse_with(request, &tok.grammar, MARKERS)?;
        let router = tok.router(&output)?.context("no router")?;
        Ok(Self {
            router,
            output,
            reasoning: String::new(),
            calls: vec![],
        })
    }
    fn allowed(&mut self, t: u32) -> Result<bool> {
        if let Some(f) = self.router.forced() {
            return Ok(f == t);
        }
        Ok(match self.router.mask()? {
            Some(m) => m.is_allowed(t),
            None if self.output.structured() => self.output.mask()?.is_none_or(|m| m.is_allowed(t)),
            None => true,
        })
    }
    fn feed(&mut self, tok: &Tokenizer, list: &[u32]) -> Result<Vec<Event>> {
        let mut events = vec![];
        let mut thought = false;
        for &t in list {
            ensure!(self.allowed(t)?, "token {t} {:?} masked", text(tok, &[t]));
            let calls = !self.output.calls.is_empty();
            let e = self.router.step(t, tok.piece(t), calls)?;
            match e {
                Event::Thought => thought = true,
                Event::Call => self.output.expect_call()?,
                Event::Body if thought && t == EOM => thought = false,
                Event::Body if thought => self.reasoning.push_str(&text(tok, &[t])),
                Event::Body => {
                    if let Part::Call(c) = self.output.push(t, tok.piece(t), false, "t", false)? {
                        self.calls.push(c);
                    }
                }
                _ => {}
            }
            events.push(e);
        }
        Ok(events)
    }
}

fn spell(tok: &Tokenizer, parts: &[&str]) -> Result<Vec<u32>> {
    let mut out = vec![];
    for p in parts {
        match *p {
            "<|start|>" => out.push(START),
            "<|message|>" => out.push(MESSAGE),
            "<|eom|>" => out.push(EOM),
            "<|eot|>" => out.push(EOT),
            s => tok.encode(s, &mut out)?,
        }
    }
    Ok(out)
}

#[test]
#[ignore = "needs the Muse Glimmer GGUF in BAREBACK_TEST_MUSE"]
fn reasoning_then_call() -> Result<()> {
    let tok = muse()?;
    let mut turn = Turn::new(&tok, &weather())?;
    let list = spell(
        &tok,
        &[
            " to=self", "<|message|>", "Need weather.", "<|eom|>",
            "<|start|>", "assistant to=get_weather", "<|message|>",
            "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
            "<|eot|>",
        ],
    )?;
    let events = turn.feed(&tok, &list)?;
    assert_eq!(turn.reasoning, "Need weather.");
    assert_eq!(turn.calls.len(), 1);
    assert_eq!(
        turn.calls[0]["function"]["arguments"],
        r#"{"city":"Paris"}"#
    );
    assert_eq!(events.last(), Some(&Event::End));
    Ok(())
}

#[test]
#[ignore = "needs the Muse Glimmer GGUF in BAREBACK_TEST_MUSE"]
fn headers_follow_the_request() -> Result<()> {
    let tok = muse()?;
    let mut required = weather();
    required["tool_choice"] = json!("required");
    let mut turn = Turn::new(&tok, &required)?;
    assert!(turn.feed(&tok, &spell(&tok, &[" to=user"])?).is_err());
    let mut turn = Turn::new(&tok, &json!({}))?;
    assert!(turn
        .feed(&tok, &spell(&tok, &[" to=get_weather"])?)
        .is_err());
    let mut turn = Turn::new(&tok, &json!({}))?;
    let events = turn.feed(
        &tok,
        &spell(&tok, &[" to=user", "<|message|>", "Hi", "<|eom|>"])?,
    )?;
    assert_eq!(events.last(), Some(&Event::End));
    Ok(())
}

#[test]
fn strength_follows_the_request() -> Result<()> {
    let level = |j: Value| -> Result<u32> { Ok(strength(&crate::thinking::Thinking::parse(&j)?)) };
    assert_eq!(level(json!({}))?, 512);
    assert_eq!(level(json!({"enable_thinking": true}))?, 512);
    assert_eq!(level(json!({"reasoning_effort": "none"}))?, 8);
    assert_eq!(level(json!({"reasoning_effort": "low"}))?, 8);
    assert_eq!(level(json!({"reasoning_effort": "medium"}))?, 32);
    assert_eq!(level(json!({"reasoning_effort": "high"}))?, 256);
    assert_eq!(level(json!({"reasoning_effort": "max"}))?, 512);
    Ok(())
}
