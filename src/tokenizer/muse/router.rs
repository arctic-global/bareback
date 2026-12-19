// Splits Muse Glimmer's answer into messages. Headers are hidden and
// constrained to the recipients the request allows; the bodies go to
// reasoning, to the answer or to a tool call.
use super::{END_OF_TEXT, EOM, EOT, MESSAGE, START};
use crate::structured::Output;
use anyhow::{bail, Result};
use llguidance::{api::TopLevelGrammar, toktrie::SimpleVob, Matcher, ParserFactory};

#[derive(Clone, Copy, PartialEq, Debug)]
enum Channel {
    Thought,
    // The user's answer ends the turn; commentary does not.
    Answer { ends: bool },
    Call,
}

enum State {
    Header(Box<Matcher>, Vec<u8>),
    Body(Channel),
    Between,
}

// What a token means for the reply.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Event {
    // Part of a header or a message break: nothing to deliver.
    Hidden,
    // A reasoning message opened.
    Thought,
    // A tool message opened; its markup follows.
    Call,
    // A token of the current message's body.
    Body,
    // The turn is over.
    End,
}

pub struct Router {
    first: Matcher,
    after_call: Matcher,
    state: State,
}

fn header(factory: &ParserFactory, recipients: &[&str]) -> Result<Matcher> {
    let alts: Vec<String> = recipients
        .iter()
        .map(|r| serde_json::to_string(r).expect("strings serialize"))
        .collect();
    let lark = format!(
        "start: \"assistant\"? \" to=\" ({}) <[{MESSAGE}]>",
        alts.join(" | ")
    );
    let parser = factory
        .create_parser(TopLevelGrammar::from_lark(lark))
        .map_err(|e| anyhow::anyhow!("cannot compile header grammar: {e}"))?;
    Ok(Matcher::new(Ok(parser)))
}

fn is_end(t: u32) -> bool {
    t == EOT || t == END_OF_TEXT
}

impl Router {
    pub fn new(factory: &ParserFactory, output: &Output) -> Result<Self> {
        let tools: Vec<&str> = output
            .tools
            .iter()
            .filter_map(|t| t["function"]["name"].as_str())
            .collect();
        let mut first = vec!["self"];
        if !output.required() {
            first.push("user");
            if !output.has_schema() {
                first.push("commentary");
            }
        }
        first.extend(&tools);
        let first = header(factory, &first)?;
        // An empty list would admit no header; the end token still can follow.
        let after_call = header(factory, if tools.is_empty() { &["user"] } else { &tools })?;
        // The prompt ends inside the first header.
        let state = State::Header(Box::new(first.clone()), vec![]);
        Ok(Self {
            first,
            after_call,
            state,
        })
    }

    pub fn forced(&self) -> Option<u32> {
        matches!(self.state, State::Between).then_some(START)
    }
    // End token of an unconstrained message body, or None when masked.
    pub fn body_boundary(&self, structured: bool) -> Option<u32> {
        match self.state {
            State::Body(Channel::Thought) => Some(EOM),
            State::Body(Channel::Answer { .. }) if !structured => Some(EOM),
            _ => None,
        }
    }
    pub fn mask(&mut self) -> Result<Option<SimpleVob>> {
        match &mut self.state {
            State::Header(m, _) => Ok(Some(m.compute_mask()?)),
            _ => Ok(None),
        }
    }

    // `calls` tells whether a call already finished in this turn.
    pub fn step(&mut self, t: u32, piece: &[u8], calls: bool) -> Result<Event> {
        if is_end(t) {
            return Ok(Event::End);
        }
        match &mut self.state {
            State::Between if t == START => {
                let m = if calls { &self.after_call } else { &self.first };
                self.state = State::Header(Box::new(m.clone()), vec![]);
                Ok(Event::Hidden)
            }
            State::Between => bail!("expected a message start"),
            State::Header(m, text) => {
                m.consume_token(t)?;
                if t != MESSAGE {
                    text.extend_from_slice(piece);
                    return Ok(Event::Hidden);
                }
                let channel = channel(text);
                self.state = State::Body(channel);
                Ok(match channel {
                    Channel::Thought => Event::Thought,
                    Channel::Call => Event::Call,
                    Channel::Answer { .. } => Event::Hidden,
                })
            }
            State::Body(channel) => {
                if t != EOM {
                    return Ok(Event::Body);
                }
                let channel = *channel;
                self.state = State::Between;
                Ok(match channel {
                    // The reasoning's end is a body token: it closes the thought.
                    Channel::Thought => Event::Body,
                    Channel::Answer { ends: true } => Event::End,
                    _ => Event::Hidden,
                })
            }
        }
    }
}

fn channel(header: &[u8]) -> Channel {
    let text = String::from_utf8_lossy(header);
    let recipient = text.rsplit("to=").next().unwrap_or_default().trim();
    match recipient {
        "self" => Channel::Thought,
        "user" => Channel::Answer { ends: true },
        "commentary" => Channel::Answer { ends: false },
        _ => Channel::Call,
    }
}
