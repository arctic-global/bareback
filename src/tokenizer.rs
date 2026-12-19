use crate::{gguf::FileMap, thinking::Thinking};
use anyhow::{ensure, Context, Result};
use fancy_regex::Regex;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::{cmp::Reverse, collections::BinaryHeap};

mod mistral;
mod muse;

pub use muse::{Event, Router};

const QWEN_SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
// tekken-num3 from llama.cpp: numbers split into right-aligned groups of three digits.
const TEKKEN_SPLIT: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

// gpt-4o / llama4 in llama.cpp, the regex from tokenizer.json.
const LLAMA4_SPLIT: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

// The chat format and control tokens of a model family.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Format {
    Qwen4,
    Mistral,
    Muse,
}

impl Format {
    fn vocab(self) -> usize {
        match self {
            Format::Qwen4 => 248320,
            Format::Mistral => 262144,
            Format::Muse => 202048,
        }
    }
    fn control(self) -> std::ops::Range<usize> {
        match self {
            Format::Qwen4 => 248044..248320,
            Format::Mistral => 0..1000,
            Format::Muse => 200000..202048,
        }
    }
}

pub struct Tokenizer {
    pub grammar: llguidance::ParserFactory,
    pub format: Format,
    ids: HashMap<String, u32>,
    bytes: Vec<Vec<u8>>,
    chars: [char; 256],
    pairs: HashMap<(u32, u32), (usize, u32)>,
    split: Regex,
}

impl Tokenizer {
    pub fn new(f: &FileMap) -> Result<Self> {
        let format = match f.meta["general.architecture"].as_str() {
            Some("qwen4exp") => Format::Qwen4,
            Some("nemochonk") => Format::Mistral,
            Some("muse-glimmer") => Format::Muse,
            other => anyhow::bail!("no tokenizer for architecture {other:?}"),
        };
        let mut next = 256;
        let chars = std::array::from_fn(|i| match i {
            33..=126 | 161..=172 | 174..=255 => i as u8 as char,
            _ => {
                next += 1;
                char::from_u32(next - 1).unwrap()
            }
        });
        let rev: HashMap<_, _> = chars
            .iter()
            .enumerate()
            .map(|(i, c)| (*c, i as u8))
            .collect();
        let tokens = f.meta["tokenizer.ggml.tokens"]
            .as_array()
            .context("missing vocabulary")?;
        ensure!(tokens.len() == format.vocab(), "unexpected vocabulary size");
        let mut bytes = vec![];
        let mut ids = HashMap::new();
        for (i, v) in tokens.iter().enumerate() {
            let s = v.as_str().context("invalid token")?;
            bytes.push(
                s.chars()
                    .map(|c| rev.get(&c).copied())
                    .collect::<Option<Vec<_>>>()
                    .unwrap_or_else(|| s.as_bytes().to_vec()),
            );
            ids.entry(s.to_string()).or_insert(i as u32);
        }
        let mut pairs = HashMap::new();
        for (rank, v) in f.meta["tokenizer.ggml.merges"]
            .as_array()
            .context("missing merges")?
            .iter()
            .enumerate()
        {
            let (a, b) = v
                .as_str()
                .and_then(|x| x.split_once(' '))
                .context("invalid merge")?;
            if let (Some(&i), Some(&j), Some(&k)) =
                (ids.get(a), ids.get(b), ids.get(&format!("{a}{b}")))
            {
                pairs.insert((i, j), (rank, k));
            }
        }
        let split = Regex::new(match format {
            Format::Qwen4 => QWEN_SPLIT,
            Format::Mistral => TEKKEN_SPLIT,
            Format::Muse => LLAMA4_SPLIT,
        })?;
        let end = match format {
            Format::Qwen4 => crate::structured::END,
            Format::Mistral => mistral::EOS,
            Format::Muse => muse::EOT,
        };
        let grammar = crate::structured::factory(&bytes, format.control(), end)?;
        Ok(Self {
            grammar,
            format,
            ids,
            bytes,
            chars,
            pairs,
            split,
        })
    }
    pub fn piece(&self, id: u32) -> &[u8] {
        &self.bytes[id as usize]
    }
    fn encode(&self, s: &str, out: &mut Vec<u32>) -> Result<()> {
        for word in self.split.find_iter(s) {
            let part: String = word?
                .as_str()
                .bytes()
                .map(|x| self.chars[x as usize])
                .collect();
            if let Some(id) = self.ids.get(&part) {
                out.push(*id);
                continue;
            }
            ensure!(part.len() <= 8 * 1024 * 1024, "input segment too long");
            let mut toks = part
                .chars()
                .map(|c| {
                    self.ids
                        .get(&c.to_string())
                        .copied()
                        .context("missing byte")
                })
                .collect::<Result<Vec<_>>>()?;
            if toks.len() < 128 {
                while let Some((_, i, k)) = toks
                    .windows(2)
                    .enumerate()
                    .filter_map(|(i, p)| self.pairs.get(&(p[0], p[1])).map(|&(r, k)| (r, i, k)))
                    .min()
                {
                    toks[i] = k;
                    toks.remove(i + 1);
                }
                out.extend(toks);
            } else {
                // Long unbroken words use ranked adjacent pairs and a linked list.
                let n = toks.len();
                let mut prev: Vec<_> = (0..n).map(|x| x.checked_sub(1).unwrap_or(n)).collect();
                let mut next: Vec<_> = (1..=n).collect();
                let mut heap = BinaryHeap::new();
                let add = |i: usize, t: &[u32], next: &[usize], q: &mut BinaryHeap<_>| {
                    if i < n && next[i] < n {
                        let j = next[i];
                        if let Some(&(rank, k)) = self.pairs.get(&(t[i], t[j])) {
                            q.push(Reverse((rank, i, j, t[i], t[j], k)));
                        }
                    }
                };
                for i in 0..n {
                    add(i, &toks, &next, &mut heap);
                }
                while let Some(Reverse((_, i, j, a, b, k))) = heap.pop() {
                    if next[i] != j || toks[i] != a || toks[j] != b {
                        continue;
                    }
                    toks[i] = k;
                    next[i] = next[j];
                    next[j] = n;
                    if next[i] < n {
                        prev[next[i]] = i;
                    }
                    add(prev[i], &toks, &next, &mut heap);
                    add(i, &toks, &next, &mut heap);
                }
                let mut i = 0;
                while i < n {
                    out.push(toks[i]);
                    i = next[i];
                }
            }
        }
        Ok(())
    }
    pub fn model_name(&self) -> &'static str {
        match self.format {
            Format::Qwen4 => "qwen4-35b-a3b",
            Format::Mistral => "nemochonk-nano-95b-a7b",
            Format::Muse => "muse-glimmer-1.5-30b",
        }
    }
    pub fn markers(&self) -> crate::structured::Markers {
        match self.format {
            Format::Qwen4 => crate::structured::QWEN,
            Format::Mistral => mistral::MARKERS,
            Format::Muse => muse::MARKERS,
        }
    }
    pub fn vocab_size(&self) -> usize {
        self.format.vocab()
    }
    pub fn is_end(&self, t: u32) -> bool {
        match self.format {
            Format::Qwen4 => matches!(t, 248044..=248046),
            Format::Mistral => t == mistral::EOS,
            Format::Muse => t == muse::EOT || t == muse::END_OF_TEXT,
        }
    }
    pub fn end_thought(&self) -> u32 {
        match self.format {
            Format::Qwen4 => self.ids["</think>"],
            Format::Mistral => mistral::THINK_END,
            Format::Muse => muse::EOM,
        }
    }
    // Whether the model reasons even when the request does not ask.
    pub fn always_reasons(&self) -> bool {
        self.format == Format::Muse
    }
    // Muse Glimmer's headers and message breaks, read apart from the bodies.
    pub fn router(&self, output: &crate::structured::Output) -> Result<Option<Router>> {
        if self.format != Format::Muse {
            return Ok(None);
        }
        Router::new(&self.grammar, output).map(Some)
    }
    // A token the model emits to open its reasoning. Qwen4 prompts open it instead.
    pub fn begin_thought(&self) -> Option<u32> {
        (self.format == Format::Mistral).then_some(mistral::THINK)
    }
    // Whether the answer starts inside the reasoning.
    pub fn starts_in_thought(&self, thinking: &Thinking) -> bool {
        self.format == Format::Qwen4 && thinking.enabled()
    }
    pub fn chat(
        &self,
        messages: &Value,
        thinking: &Thinking,
        output: &crate::structured::Output,
    ) -> Result<Vec<u32>> {
        match self.format {
            Format::Qwen4 => self.chat_qwen(messages, thinking, output),
            Format::Mistral => mistral::chat(self, messages, thinking, output),
            Format::Muse => muse::chat(self, messages, thinking, output),
        }
    }
    fn chat_qwen(
        &self,
        messages: &Value,
        thinking: &Thinking,
        output: &crate::structured::Output,
    ) -> Result<Vec<u32>> {
        let mut list: Vec<_> = messages
            .as_array()
            .context("messages must be an array")?
            .iter()
            .collect();
        // Qwen renders tool results in call order. OpenAI clients may return
        // parallel results in completion order instead.
        let mut start = 0;
        while start < list.len() {
            if list[start]["role"] != "tool" {
                start += 1;
                continue;
            }
            let mut end = start + 1;
            while end < list.len() && list[end]["role"] == "tool" {
                end += 1;
            }
            if start > 0 {
                if let Some(calls) = list[start - 1]["tool_calls"].as_array() {
                    let ids: Vec<_> = calls.iter().filter_map(|c| c["id"].as_str()).collect();
                    let pos = |m: &&Value| {
                        m["tool_call_id"]
                            .as_str()
                            .and_then(|id| ids.iter().position(|&s| s == id))
                    };
                    if list[start..end].iter().all(|m| pos(m).is_some()) {
                        list[start..end].sort_by_key(pos);
                    }
                }
            }
            start = end;
        }
        ensure!(!list.is_empty(), "empty messages");
        let mut out = vec![];
        let special = |s: &str| self.ids.get(s).copied().context("missing control token");
        let start = special("<|im_start|>")?;
        let end = special("<|im_end|>")?;
        let thought = [special("<think>")?, special("</think>")?];
        out.push(start);
        self.encode(
            &format!(
                "system\nReasoning effort is set to {}.{}",
                thinking.effort, output.instruction
            ),
            &mut out,
        )?;
        if output.has_tools() {
            self.encode("\nTo call a function, use exactly this format:\n", &mut out)?;
            out.push(crate::structured::OPEN);
            self.encode(
                r#"{"name":"function_name","arguments":{"key":"value"}}"#,
                &mut out,
            )?;
            out.push(crate::structured::CLOSE);
        }
        out.push(end);
        self.encode("\n", &mut out)?;
        let last_user = list.iter().rposition(|m| m["role"] == "user");
        for (idx, m) in list.iter().enumerate() {
            let role = match m["role"].as_str() {
                Some("system" | "developer") => "system",
                Some("user") => "user",
                Some("assistant") => "assistant",
                Some("tool") => "tool",
                _ => anyhow::bail!("unsupported role"),
            };
            let joined: String;
            let content =
                if role == "assistant" && m["content"].is_null() && m["tool_calls"].is_array() {
                    ""
                } else if let Some(parts) = m["content"].as_array() {
                    let mut text = String::new();
                    for part in parts {
                        ensure!(part["type"] == "text", "only text content is supported");
                        text.push_str(part["text"].as_str().context("missing text")?);
                    }
                    joined = text;
                    &joined
                } else {
                    m["content"].as_str().context("content must be text")?
                };
            out.push(start);
            if role == "assistant" {
                self.encode("assistant\n", &mut out)?;
                out.push(thought[0]);
                if thinking.preserve || last_user.is_none_or(|u| idx >= u) {
                    if let Some(history) = m["reasoning_content"]
                        .as_str()
                        .or_else(|| m["reasoning"].as_str())
                    {
                        self.encode(history.trim(), &mut out)?;
                    }
                }
                out.push(thought[1]);
                self.encode(content.trim(), &mut out)?;
                if !m["tool_calls"].is_null() {
                    for call in m["tool_calls"]
                        .as_array()
                        .context("expected tool_calls array")?
                    {
                        out.push(crate::structured::OPEN);
                        self.encode(&crate::structured::history(call)?, &mut out)?;
                        out.push(crate::structured::CLOSE);
                    }
                }
            } else if role == "tool" {
                self.encode(&format!("tool\n{content}\n"), &mut out)?;
            } else {
                self.encode(&format!("{role}\n{content}"), &mut out)?;
            }
            out.push(end);
            self.encode("\n", &mut out)?;
        }
        out.push(start);
        self.encode("assistant\n", &mut out)?;
        out.push(thought[0]);
        if !thinking.enabled() {
            out.push(thought[1]);
        }
        Ok(out)
    }
}

// JSON as the template's `tojson` writes it: ", " and ": " separators.
fn tojson(v: &Value, out: &mut String) {
    match v {
        Value::Object(map) => {
            out.push('{');
            for (i, (k, x)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&json!(k).to_string());
                out.push_str(": ");
                tojson(x, out);
            }
            out.push('}');
        }
        Value::Array(list) => {
            out.push('[');
            for (i, x) in list.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                tojson(x, out);
            }
            out.push(']');
        }
        _ => out.push_str(&v.to_string()),
    }
}

fn to_json(v: &Value) -> String {
    let mut out = String::new();
    tojson(v, &mut out);
    out
}
