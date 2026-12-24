use crate::{
    model::Model,
    spec::{Decoder, Mode},
    structured::{Output, Part},
    thinking::Thinking,
    tokenizer::{Router, Tokenizer},
};
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use std::{
    collections::{HashMap, VecDeque},
    io::{Read, Write},
};
use tiny_http::{Header, Method, Request, Response, Server};

mod schedule;
mod session;

const MAX_BODY: u64 = 16 * 1024 * 1024;

fn reply(r: Request, status: u16, v: Value) -> Result<()> {
    let h = Header::from_bytes("Content-Type", "application/json; charset=utf-8").unwrap();
    r.respond(
        Response::from_string(v.to_string())
            .with_header(h)
            .with_status_code(status),
    )?;
    Ok(())
}
fn error(r: Request, status: u16, message: &str) -> Result<()> {
    reply(
        r,
        status,
        json!({"error":{"message":message,"type":if status==500{"server_error"}else{"invalid_request_error"},"code":status}}),
    )
}

// A singleton grammar mask has a known distribution. Skip the vocabulary
// projection and GPU round trip, but still consume the usual sampled draw.
fn singleton(mask: &[u32]) -> Option<u32> {
    let mut only = None;
    for (word, &bits) in mask.iter().enumerate() {
        if bits == 0 {
            continue;
        }
        if only.is_some() || !bits.is_power_of_two() {
            return None;
        }
        only = Some(word as u32 * 32 + bits.trailing_zeros());
    }
    only
}

const STREAM_REPLY: usize = 8192;

// The output cap when the request names none. Like llama-server, a reply that
// reasons may fill the context, except on a parallel stream, whose context is
// fixed.
fn default_limit(reasons: bool, structured: bool, room: usize, streamable: bool) -> usize {
    let tokens = if reasons && !streamable {
        room
    } else if reasons {
        STREAM_REPLY
    } else if structured {
        4096
    } else {
        256
    };
    tokens.min(room)
}

struct Job {
    cache_prompt: bool,
    block: bool,
    spec: Mode,
    prompt: Vec<u32>,
    thinking: Thinking,
    output: Output,
    // Muse Glimmer's message headers.
    router: Option<Router>,
    limit: usize,
    temp: f32,
    top_p: f32,
    top_k: usize,
    presence_penalty: f32,
    frequency_penalty: f32,
    repetition_penalty: f32,
    repeat_last_n: usize,
    generated: Vec<u32>,
    recent: VecDeque<u32>,
    recent_counts: HashMap<u32, u32>,
    stream: bool,
    usage: bool,
    // The answer opens inside the reasoning.
    in_thought: bool,
    name: &'static str,
    stops: Vec<String>,
    rng: fastrand::Rng,
}
impl Job {
    fn parse(r: &mut Request, tok: &Tokenizer, default: Mode, model: &impl Model) -> Result<Self> {
        let (has_draft, has_mtp, context) = (model.has_draft(), model.has_mtp(), model.context());
        let mut buf = Vec::new();
        r.as_reader().take(MAX_BODY + 1).read_to_end(&mut buf)?;
        ensure!(buf.len() <= MAX_BODY as usize, "request exceeds 16 MiB");
        let j: Value = serde_json::from_slice(&buf)?;
        let name = tok.model_name();
        ensure!(j["model"] == name, "use model {name}");
        for key in ["logit_bias", "audio", "functions"] {
            ensure!(j[key].is_null(), "{key} is unsupported");
        }
        ensure!(
            j["n"].is_null() || j["n"] == 1,
            "only one completion per request"
        );
        let spec = if j["speculative"].is_null() {
            default
        } else {
            j["speculative"]
                .as_str()
                .context("speculative must be a string")?
                .parse()?
        };
        ensure!(
            !matches!(spec, Mode::Dflash | Mode::Hybrid) || has_draft,
            "DFlash2 unavailable, launch with --draft PATH"
        );
        ensure!(
            !matches!(spec, Mode::Mtp | Mode::Hybrid) || has_mtp,
            "native MTP unavailable, start with --mtp or --spec draft-mtp"
        );
        let thinking = Thinking::parse(&j)?;
        let output = Output::parse_with(&j, &tok.grammar, tok.markers())?;
        let prompt = tok.chat(&j["messages"], &thinking, &output)?;
        let router = tok.router(&output)?;
        ensure!(
            prompt.len() < context,
            "prompt exceeds context window ({context} tokens)"
        );
        let integer = |key: &str, default: u64| -> Result<u64> {
            if j[key].is_null() {
                Ok(default)
            } else {
                j[key].as_u64().with_context(|| format!("invalid {key}"))
            }
        };
        let number = |key: &str, default: f64| -> Result<f32> {
            Ok(if j[key].is_null() {
                default
            } else {
                j[key].as_f64().with_context(|| format!("invalid {key}"))?
            } as f32)
        };
        ensure!(
            j["max_tokens"].is_null() || j["max_completion_tokens"].is_null(),
            "provide only one completion limit"
        );
        let room = context - prompt.len();
        let default_tokens = default_limit(
            thinking.enabled() || tok.always_reasons(),
            output.structured(),
            room,
            model.stream_holds(prompt.len() + STREAM_REPLY),
        );
        let tokens = integer(
            "max_completion_tokens",
            integer("max_tokens", default_tokens as u64)?,
        )? as usize;
        ensure!(
            tokens > 0 && tokens <= context - prompt.len(),
            "prompt ({}) plus completion ({tokens}) must fit {context} tokens",
            prompt.len()
        );
        let temp = number("temperature", 0.0)?;
        let top_p = number("top_p", 0.95)?;
        let top_k = integer("top_k", 20)? as usize;
        let presence_penalty = number("presence_penalty", 0.0)?;
        let frequency_penalty = number("frequency_penalty", 0.0)?;
        let repetition_penalty = number("repetition_penalty", 1.0)?;
        let repeat_last_n = integer("repeat_last_n", 256)? as usize;
        ensure!(
            (0.0..=2.0).contains(&temp)
                && top_p > 0.
                && top_p <= 1.
                && (1..=tok.vocab_size()).contains(&top_k)
                && (-2.0..=2.0).contains(&presence_penalty)
                && (-2.0..=2.0).contains(&frequency_penalty)
                && (0.5..=2.0).contains(&repetition_penalty),
            "invalid sampling parameters"
        );
        let has_penalties = presence_penalty != 0.0
            || frequency_penalty != 0.0
            || (repetition_penalty - 1.0).abs() > 1e-6;
        let max_k = model.max_gpu_k();
        let eligible = matches!(spec, Mode::Auto | Mode::Hybrid | Mode::Dflash)
            && has_draft
            && model.supports_blocks()
            && !has_penalties
            && std::env::var("BAREBACK_GPU_ACCEPT").as_deref() != Ok("0")
            && top_k <= max_k;
        let block = match &j["rejection_sample_method"] {
            // Preserve the one-draw-per-token contract for seeded clients.
            Value::Null => {
                eligible
                    && temp > 0.
                    && top_k > 1
                    && j["seed"].is_null()
                    && std::env::var("BAREBACK_AUTO_BLOCK").as_deref() != Ok("0")
            }
            Value::String(s) if s == "standard" => false,
            Value::String(s) if s == "block" => {
                ensure!(
                    eligible,
                    "block verification requires Auto, hybrid or DFlash2, a loaded draft, GPU acceptance and top_k <= {max_k}");
                temp > 0. && top_k > 1
            }
            _ => anyhow::bail!("rejection_sample_method must be standard or block"),
        };
        let stream = if j["stream"].is_null() {
            false
        } else {
            j["stream"].as_bool().context("stream must be boolean")?
        };
        let usage = j["stream_options"]["include_usage"] == true;
        let mut stops = Vec::new();
        if let Some(stop) = j["stop"].as_str() {
            stops.push(stop.to_owned())
        } else if !j["stop"].is_null() {
            stops = serde_json::from_value(j["stop"].clone())?;
        }
        ensure!(
            stops.len() <= 4 && stops.iter().all(|s| !s.is_empty() && s.len() <= 512),
            "expected up to four nonempty stop strings"
        );
        let rng = fastrand::Rng::with_seed(integer("seed", fastrand::u64(..))?);
        Ok(Self {
            spec,
            block,
            cache_prompt: j
                .get("cache_prompt")
                .map(|v| v.as_bool().context("cache_prompt must be a boolean"))
                .transpose()?
                .unwrap_or(true),
            in_thought: tok.starts_in_thought(&thinking),
            name,
            prompt,
            thinking,
            output,
            router,
            limit: tokens,
            temp,
            top_p,
            top_k,
            presence_penalty,
            frequency_penalty,
            repetition_penalty,
            repeat_last_n,
            generated: Vec::new(),
            recent: VecDeque::new(),
            recent_counts: HashMap::new(),
            stream,
            usage,
            stops,
            rng,
        })
    }
    // Whether the request can run as a parallel stream beside others.
    fn shareable(&self, model: &impl Model) -> bool {
        model.stream_holds(self.prompt.len() + self.limit)
    }
    fn select(
        &mut self,
        model: &mut impl Model,
        decoder: &mut Decoder,
        in_thought: bool,
        tok: &Tokenizer,
    ) -> Result<u32> {
        if let Some(t) = self.router.as_ref().and_then(Router::forced) {
            return Ok(t);
        }
        let header = match &mut self.router {
            Some(r) => r.mask()?,
            None => None,
        };
        let mask = if header.is_some() {
            header
        } else if !in_thought && self.output.structured() {
            if let Some(t) = self.output.forced()? {
                return Ok(t);
            }
            self.output.mask()?
        } else {
            None
        };
        if model.fast_sample() {
            if let Some(id) = mask.as_ref().and_then(|m| singleton(m.as_slice())) {
                if self.temp != 0. {
                    decoder.observe(1.);
                    let _ = self.rng.f32();
                }
                return Ok(id);
            }
        }
        let has_penalties = self.presence_penalty != 0.0
            || self.frequency_penalty != 0.0
            || (self.repetition_penalty - 1.0).abs() > 1e-6;
        let (loop_period, loop_reps) = self.detect_loop();
        let breaking_loop = loop_reps >= 2 && loop_period * loop_reps >= 12;

        if self.temp == 0. && mask.is_none() && !has_penalties && !breaking_loop {
            return decoder.greedy(model);
        }
        let k = if self.temp == 0. && !has_penalties && !breaking_loop {
            1
        } else if has_penalties || breaking_loop {
            self.top_k.max(64).min(tok.vocab_size())
        } else {
            self.top_k
        };
        if mask.is_none() && !has_penalties && !breaking_loop {
            if let Some(id) = decoder.sampled(model, &self.rng, self.temp, self.top_p, k, tok)? {
                let _ = self.rng.f32();
                return Ok(id);
            }
        }
        let mut candidates = decoder.candidates(model, mask.as_ref().map(|m| m.as_slice()), k)?;
        if has_penalties || breaking_loop {
            self.apply_penalties(&mut candidates, breaking_loop, loop_period);
            candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(b.0.cmp(&a.0)));
            if self.temp > 0. && candidates.len() > self.top_k {
                candidates.truncate(self.top_k);
            }
        }
        if self.temp == 0. {
            return Ok(candidates[0].0 as u32);
        }
        Ok(self.sample(candidates, decoder))
    }
    pub(super) fn record_token(&mut self, t: u32) {
        self.generated.push(t);
        if self.repeat_last_n > 0 {
            self.recent.push_back(t);
            *self.recent_counts.entry(t).or_insert(0) += 1;
            while self.recent.len() > self.repeat_last_n {
                if let Some(old) = self.recent.pop_front() {
                    if let Some(c) = self.recent_counts.get_mut(&old) {
                        *c -= 1;
                        if *c == 0 {
                            self.recent_counts.remove(&old);
                        }
                    }
                }
            }
        }
    }
    // Detects an exact repeating suffix cycle of length 1..=128 at the end of generated tokens.
    // Returns (period, consecutive_repeats).
    pub(super) fn detect_loop(&self) -> (usize, usize) {
        detect_suffix_loop(&self.generated)
    }
    fn apply_penalties(
        &self,
        candidates: &mut [(usize, f32)],
        breaking_loop: bool,
        loop_period: usize,
    ) {
        let cycle_tail = if breaking_loop && loop_period > 0 && self.generated.len() >= loop_period {
            &self.generated[self.generated.len() - loop_period..]
        } else {
            &[]
        };
        let next_in_cycle = cycle_tail.first().copied();
        for (id, logit) in candidates.iter_mut() {
            let tid = *id as u32;
            if let Some(&cnt) = self.recent_counts.get(&tid) {
                if self.repetition_penalty != 1.0 {
                    if *logit > 0.0 {
                        *logit /= self.repetition_penalty;
                    } else {
                        *logit *= self.repetition_penalty;
                    }
                }
                *logit -= self.presence_penalty + self.frequency_penalty * (cnt as f32);
            }
            if breaking_loop {
                if Some(tid) == next_in_cycle {
                    // Strongly discourage continuing the exact repeating cycle.
                    *logit -= 6.0;
                } else if cycle_tail.contains(&tid) {
                    *logit -= 1.5;
                }
            }
        }
    }
    fn sample(&mut self, mut candidates: Vec<(usize, f32)>, decoder: &mut Decoder) -> u32 {
        let max = candidates[0].1;
        let mut z = 0.;
        for (_, weight) in &mut candidates {
            *weight = ((*weight - max) / self.temp).exp();
            z += *weight;
        }
        let mut total = 0.;
        for (_, w) in &candidates {
            total += *w;
            if total >= self.top_p * z {
                break;
            }
        }
        decoder.observe(candidates[0].1 / total);
        let mut p = self.rng.f32() * total;
        for (id, w) in &candidates {
            p -= *w;
            if p <= 0. {
                return *id as u32;
            }
        }
        candidates[0].0 as u32
    }
}

// Detects an exact repeating suffix cycle of length 1..=128 at the end of `tokens`.
// Returns (period, consecutive_repeats) for the strongest detected repetition.
fn detect_suffix_loop(tokens: &[u32]) -> (usize, usize) {
    let n = tokens.len();
    if n < 8 {
        return (0, 0);
    }
    let max_p = 128.min(n / 2);
    let mut best = (0usize, 0usize);
    for p in 1..=max_p {
        let pat = &tokens[n - p..];
        let mut reps = 1usize;
        let mut pos = n - p;
        while pos >= p && &tokens[pos - p..pos] == pat {
            reps += 1;
            pos -= p;
        }
        if reps >= 2 && p * reps > best.0 * best.1 {
            best = (p, reps);
        }
    }
    best
}

// Withhold a partial UTF-8 code point or stop sequence until it is unambiguous.
fn consume(pending: &mut Vec<u8>, stops: &[String], last: bool) -> (String, bool) {
    let mut n = pending.len();
    let mut matched = false;
    for s in stops {
        if let Some(i) = pending.windows(s.len()).position(|w| w == s.as_bytes()) {
            n = n.min(i);
            matched = true;
        }
    }
    if !last && !matched {
        for s in stops {
            let bytes = s.as_bytes();
            for k in (1..bytes.len().min(pending.len() + 1)).rev() {
                if pending.ends_with(&bytes[..k]) {
                    n = n.min(pending.len() - k);
                    break;
                }
            }
        }
        if let Err(e) = std::str::from_utf8(&pending[..n]) {
            if e.error_len().is_none() {
                n = e.valid_up_to();
            }
        }
    }
    let s = String::from_utf8_lossy(&pending[..n]).into_owned();
    pending.drain(..n);
    (s, matched)
}
fn write_chunk(w: &mut dyn Write, line: &str) -> Result<()> {
    write!(w, "{:x}\r\n{}\r\n", line.len(), line)?;
    w.flush()?;
    Ok(())
}
// Serve until `max_requests` have arrived and been answered.
pub fn serve(
    port: u16,
    tok: Tokenizer,
    model: impl Model,
    max_requests: Option<usize>,
    mode: Mode,
) -> Result<()> {
    let server = Server::http(("127.0.0.1", port)).map_err(|e| anyhow::anyhow!("{e}"))?;
    eprintln!("Ready on http://127.0.0.1:{port}/v1");
    let mut host = schedule::Host::new(&tok, model, mode);
    Ok(host.run(&server, max_requests.unwrap_or(usize::MAX))?)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn singleton_masks() {
        assert_eq!(singleton(&[0, 0]), None);
        assert_eq!(singleton(&[1, 0]), Some(0));
        assert_eq!(singleton(&[0, 1 << 31]), Some(63));
        assert_eq!(singleton(&[2, 1]), None);
        assert_eq!(singleton(&[0, 3]), None);
    }
    #[test]
    fn reasoning_replies_may_fill_the_context() {
        assert_eq!(default_limit(true, false, 100_000, false), 100_000);
        assert_eq!(default_limit(true, true, 100_000, false), 100_000);
        // A parallel stream has a fixed context, so its replies keep the cap.
        assert_eq!(default_limit(true, false, 100_000, true), STREAM_REPLY);
        assert_eq!(default_limit(true, false, 500, false), 500);
        assert_eq!(default_limit(false, true, 100_000, false), 4096);
        assert_eq!(default_limit(false, false, 100_000, false), 256);
    }
    #[test]
    fn split_stop() {
        let stops = vec!["<stop>".into()];
        let mut p = b"abc<st".to_vec();
        assert_eq!(consume(&mut p, &stops, false), ("abc".into(), false));
        p.extend_from_slice(b"op>trailing");
        assert_eq!(consume(&mut p, &stops, false), ("".into(), true));
    }
    #[test]
    fn unicode() {
        let mut p = vec![65, 0xe2, 0x82];
        assert_eq!(consume(&mut p, &[], false), ("A".into(), false));
        p.push(0xac);
        assert_eq!(consume(&mut p, &[], false), ("\u{20ac}".into(), false));
    }
    #[test]
    fn loop_detection() {
        // Non-repeating sequence
        assert_eq!(detect_suffix_loop(&[1, 2, 3, 4, 5, 6, 7, 8, 9]), (0, 0));
        // 6-token phrase repeating 3 times
        let mut v = vec![99, 100];
        for _ in 0..3 {
            v.extend_from_slice(&[10, 20, 30, 40, 50, 60]);
        }
        assert_eq!(detect_suffix_loop(&v), (6, 3));
    }
}
