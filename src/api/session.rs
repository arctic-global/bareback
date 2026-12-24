use super::*;
use crate::tokenizer::Event;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const HEAD: &str = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n\r\n";

// The event stream of one answer. Like llama-server it sends nothing, not
// even the response head, before its first line. A client that times an
// answer from the first byte then leaves the prompt out.
struct Events {
    w: Box<dyn Write + Send>,
    open: bool,
}

impl Events {
    fn new(w: Box<dyn Write + Send>) -> Self {
        Self { w, open: false }
    }
    fn line(&mut self, line: &str) -> Result<()> {
        if !std::mem::replace(&mut self.open, true) {
            write!(self.w, "{HEAD}")?;
        }
        write_chunk(&mut self.w, line)
    }
    fn data(&mut self, s: &str) -> Result<()> {
        self.line(&format!("data: {s}\n\n"))
    }
    fn close(&mut self) -> Result<()> {
        write!(self.w, "0\r\n\r\n")?;
        Ok(self.w.flush()?)
    }
}

// The speed report llama-server attaches to an answer, so a client shows
// the same figures for both servers. Times are in seconds.
fn timings(prompt: usize, cached: usize, reading: f64, generated: usize, writing: f64) -> Value {
    let read = prompt - cached;
    let (reading, writing) = (reading * 1e3, writing * 1e3);
    let rate = |n: usize, ms: f64| n as f64 * 1e3 / ms.max(1e-3);
    json!({
        "cache_n": cached,
        "prompt_n": read,
        "prompt_ms": reading,
        "prompt_per_token_ms": reading / read.max(1) as f64,
        "prompt_per_second": rate(read, reading),
        "predicted_n": generated,
        "predicted_ms": writing,
        "predicted_per_token_ms": writing / generated.max(1) as f64,
        "predicted_per_second": rate(generated, writing),
    })
}

// Where the answer goes: events as tokens arrive, or one body at the end.
enum Reply {
    Events(Events),
    Whole(Option<Request>),
}

// One chat completion from its prompt to its last token.
pub(super) struct Session {
    job: Job,
    reply: Reply,
    id: String,
    created: u64,
    decoder: Decoder,
    in_thought: bool,
    reasoning: String,
    reasoning_tokens: usize,
    pending: Vec<u8>,
    text: String,
    reason: &'static str,
    count: usize,
    reused: usize,
    start: Instant,
    prefill: f64,
    first: Option<Instant>,
    // Set once the request advances in passes shared with others.
    pub(super) shared: bool,
    greeted: bool,
}

impl Session {
    pub(super) fn open(r: Request, job: Job) -> Result<Self> {
        let unix = SystemTime::now().duration_since(UNIX_EPOCH)?;
        let reply = if job.stream {
            Reply::Events(Events::new(r.into_writer()))
        } else {
            Reply::Whole(Some(r))
        };
        Ok(Self {
            decoder: Decoder::new(job.spec, &job.prompt, job.temp == 0.),
            in_thought: job.in_thought,
            job,
            reply,
            id: format!("chatcmpl-{:x}", unix.as_nanos()),
            created: unix.as_secs(),
            reasoning: String::new(),
            reasoning_tokens: 0,
            pending: Vec::new(),
            text: String::new(),
            reason: "length",
            count: 0,
            reused: 0,
            start: Instant::now(),
            prefill: 0.,
            first: None,
            shared: false,
            greeted: false,
        })
    }

    fn chunk(&self, choices: Value) -> Value {
        json!({"id":self.id,"created":self.created,"model":self.job.name,"object":"chat.completion.chunk","choices":choices})
    }
    fn delta(&self, delta: Value, finish: Option<&str>) -> Value {
        self.chunk(json!([{"index":0,"delta":delta,"finish_reason":finish}]))
    }
    fn send(&mut self, delta: Value, finish: Option<&str>) -> Result<()> {
        self.send_chunk(self.delta(delta, finish))
    }
    // The role chunk opens the stream, just ahead of the first real chunk.
    fn send_chunk(&mut self, chunk: Value) -> Result<()> {
        let role = (!std::mem::replace(&mut self.greeted, true))
            .then(|| self.delta(json!({"role":"assistant","content":""}), None));
        let Reply::Events(events) = &mut self.reply else {
            return Ok(());
        };
        if let Some(role) = role {
            events.data(&role.to_string())?;
        }
        events.data(&chunk.to_string())
    }

    pub(super) fn shareable(&self, model: &impl Model) -> bool {
        self.job.shareable(model)
    }
    // Read the prompt into the engine's own sequence. `between` runs after
    // each pass, with the engine free for other sequences.
    pub(super) fn prefill<M: Model>(
        &mut self,
        model: &mut M,
        tok: &Tokenizer,
        mut between: impl FnMut(&mut M) -> Result<()>,
    ) -> Result<()> {
        self.start = Instant::now();
        let mut heartbeat = self.start;
        model.select_mtp(matches!(self.job.spec, Mode::Mtp | Mode::Hybrid))?;
        self.decoder.draft_cost = model.draft_cost();
        let reply = &mut self.reply;
        self.reused = model.begin_prompt(&self.job.prompt, self.job.cache_prompt, |model| {
            if heartbeat.elapsed().as_secs() >= 10 {
                if let Reply::Events(events) = reply {
                    events.line(": prefill\n\n")?;
                }
                heartbeat = Instant::now();
            }
            between(model)
        })?;
        self.prefill = self.start.elapsed().as_secs_f64();
        self.decoder.unconstrained = !self.job.output.structured() && self.job.router.is_none();
        if self.job.block {
            ensure!(model.supports_blocks(), "block verification unavailable");
            self.decoder.block_sampling = Some((self.job.temp, self.job.top_p, self.job.top_k));
        }
        if self.in_thought {
            self.decoder.thinking_until = Some(tok.end_thought());
        }
        Ok(())
    }

    // Choose and deliver the next token: from this request's row of a shared
    // pass, or from the engine's own sequence. Returns the token if the
    // model must read it for the answer to continue.
    pub(super) fn token(
        &mut self,
        model: &mut impl Model,
        tok: &Tokenizer,
        shared: Option<(usize, u32)>,
    ) -> Result<Option<u32>> {
        self.decoder.shared = shared;
        let t = self
            .job
            .select(model, &mut self.decoder, self.in_thought, tok)?;
        Ok(self.emit(t, tok)?.then_some(t))
    }

    // True if a verified block already covers token `t`.
    pub(super) fn settle(&mut self, t: u32, model: &mut impl Model) -> Result<bool> {
        self.decoder.tool_text = !self.in_thought && self.job.output.free_tool_text();
        self.decoder.settle(t, model)
    }
    // Let the engine's own sequence read token `t`.
    pub(super) fn read(&mut self, t: u32, model: &mut impl Model) -> Result<()> {
        let left = self.job.limit - self.count;
        self.decoder.proceed(t, left, model, &mut self.job.rng)
    }

    // Deliver token `t`. Returns false when the answer is complete.
    fn emit(&mut self, t: u32, tok: &Tokenizer) -> Result<bool> {
        self.first.get_or_insert_with(Instant::now);
        self.count += 1;
        self.job.record_token(t);
        let (loop_p, loop_r) = self.job.detect_loop();
        let hard_loop = loop_r >= 5 && loop_p * loop_r >= 24;
        let last = self.count == self.job.limit || hard_loop;
        let event = self.route(t, tok)?;
        if let Some(r) = &self.job.router {
            self.decoder.thinking_until = r.body_boundary(self.job.output.structured());
        }
        match event {
            Event::Hidden => return Ok(!last),
            Event::Call => {
                self.job.output.expect_call()?;
                return Ok(!last);
            }
            _ => {}
        }
        if !self.in_thought && (tok.begin_thought() == Some(t) || event == Event::Thought) {
            self.in_thought = true;
            self.job.output.mark_thought();
            self.decoder.thinking_until = Some(tok.end_thought());
            return Ok(!last);
        }
        let end = tok.is_end(t) || event == Event::End;
        let boundary = self.in_thought && t == tok.end_thought();
        if self.in_thought && !end {
            self.reasoning_tokens += 1;
        }
        let (delta, done) = if self.in_thought {
            let piece = if end || boundary {
                &[][..]
            } else {
                tok.piece(t)
            };
            let (delta, _) = self.add_text(piece, end || boundary || last);
            (delta, end)
        } else {
            match self.job.output.push(t, tok.piece(t), end, &self.id, last)? {
                Part::Text(piece) => {
                    let (delta, stop) = self.add_text(&piece, end || last);
                    (delta, end || stop)
                }
                Part::Json(s) => {
                    self.text = s;
                    (Some(json!({"content":self.text})), true)
                }
                Part::Call(call) => (
                    Some(json!({"tool_calls":[call]})),
                    self.job.output.finished() || last,
                ),
                Part::More => (None, end),
            }
        };
        if let Some(delta) = delta {
            self.send(delta, None)?;
        }
        if boundary {
            self.decoder.thinking_until = None;
            self.decoder.observe(0.0);
            self.in_thought = false;
        }
        if done {
            self.reason = if self.job.output.calls.is_empty() {
                "stop"
            } else {
                "tool_calls"
            };
        }
        Ok(!done && !last)
    }

    // How a token reads in formats with message headers.
    fn route(&mut self, t: u32, tok: &Tokenizer) -> Result<Event> {
        let calls = !self.job.output.calls.is_empty();
        match &mut self.job.router {
            Some(r) => r.step(t, tok.piece(t), calls),
            None => Ok(Event::Body),
        }
    }

    // Add decoded bytes to the reasoning or the answer. Returns the text
    // that is ready to send and whether a stop sequence ended the answer.
    fn add_text(&mut self, piece: &[u8], flush: bool) -> (Option<Value>, bool) {
        self.pending.extend_from_slice(piece);
        let stops = if self.in_thought {
            &[][..]
        } else {
            self.job.stops.as_slice()
        };
        let (s, stop) = consume(&mut self.pending, stops, flush);
        if s.is_empty() {
            return (None, stop);
        }
        let delta = if self.in_thought {
            self.reasoning.push_str(&s);
            json!({"reasoning_content":s})
        } else {
            self.text.push_str(&s);
            json!({"content":s})
        };
        (Some(delta), stop)
    }

    // `writing` is the time from the end of the prompt to the last token,
    // which is how llama-server counts its generation speed.
    fn log(&self, model: &impl Model, writing: f64) {
        let job = &self.job;
        model.report();
        let selection = if job.temp == 0. {
            "greedy"
        } else if model.fast_sample() && job.top_k <= model.max_gpu_k() {
            "gpu-top-k"
        } else {
            "cpu-top-k"
        };
        eprint!(
            "selection={selection} temp={} k={} p={} thinking={} schema={} tools={}, block={}, shared={}, ",
            job.temp,
            job.top_k,
            job.top_p,
            job.thinking.effort,
            job.output.has_schema(),
            job.output.has_tools(),
            job.block,
            self.shared
        );
        self.decoder.report();
        let first = self.first.unwrap_or(self.start);
        eprintln!(
            "{} input ({} cached), {} generated, first token {:.3}s, {:.1} prefill tokens/s, {:.1} decode tokens/s",
            job.prompt.len(),
            self.reused,
            self.count,
            first.duration_since(self.start).as_secs_f64(),
            (job.prompt.len() - self.reused) as f64 / self.prefill.max(1e-6),
            self.count as f64 / writing.max(1e-6)
        );
    }

    // Close the answer and log the request.
    pub(super) fn finish(mut self, model: &impl Model) -> Result<()> {
        let writing = self.start.elapsed().as_secs_f64() - self.prefill;
        self.decoder.finish();
        self.log(model, writing);
        let input = self.job.prompt.len();
        let usage = json!({"prompt_tokens":input,"prompt_tokens_details":{"cached_tokens":self.reused},"completion_tokens":self.count,"completion_tokens_details":{"reasoning_tokens":self.reasoning_tokens},"total_tokens":input+self.count});
        let speed = timings(input, self.reused, self.prefill, self.count, writing);
        let Reply::Whole(request) = &mut self.reply else {
            return self.finish_events(usage, speed);
        };
        let message = assistant_message(
            &self.text,
            &self.job.output.calls,
            &self.reasoning,
            self.job.thinking.enabled(),
        );
        reply(
            request.take().context("answered twice")?,
            200,
            json!({"id":self.id,"created":self.created,"model":self.job.name,"object":"chat.completion","choices":[{"index":0,"message":message,"finish_reason":self.reason}],"usage":usage,"timings":speed}),
        )
    }
    // As llama-server does, the last chunk carries the speed report.
    fn finish_events(&mut self, usage: Value, speed: Value) -> Result<()> {
        let mut last = self.delta(json!({}), Some(self.reason));
        if self.job.usage {
            self.send_chunk(last)?;
            last = self.chunk(json!([]));
            last["usage"] = usage;
        }
        last["timings"] = speed;
        self.send_chunk(last)?;
        let Reply::Events(events) = &mut self.reply else {
            return Ok(());
        };
        events.data("[DONE]")?;
        events.close()
    }

    pub(super) fn fail(mut self, e: anyhow::Error) {
        eprintln!("Request failed: {e:#}");
        match &mut self.reply {
            Reply::Whole(request) => {
                if let Some(r) = request.take() {
                    let _ = error(r, 500, "inference failed");
                }
            }
            Reply::Events(events) => {
                let _ = events.data(r#"{"error":{"message":"inference failed"}}"#);
                let _ = events.close();
            }
        }
    }
}

fn assistant_message(text: &str, calls: &[Value], reasoning: &str, thinking: bool) -> Value {
    let mut message = json!({"role":"assistant","content":text});
    if !calls.is_empty() {
        if text.trim().is_empty() {
            message["content"] = Value::Null;
        }
        message["tool_calls"] = json!(calls);
    }
    // A model that always reasons returns it even when the request did not ask.
    if thinking || !reasoning.is_empty() {
        message["reasoning_content"] = json!(reasoning);
    }
    message
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    struct Tap(Arc<Mutex<Vec<u8>>>);
    impl Write for Tap {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn silent_until_first_event() -> Result<()> {
        let sent = Arc::new(Mutex::new(Vec::new()));
        let mut events = Events::new(Box::new(Tap(sent.clone())));
        assert!(sent.lock().unwrap().is_empty());
        events.data("one")?;
        events.data("two")?;
        let text = String::from_utf8(sent.lock().unwrap().clone())?;
        assert!(text.starts_with("HTTP/1.1 200 OK\r\n"));
        assert_eq!(text.matches("HTTP/1.1").count(), 1);
        assert!(text.find("data: one").unwrap() < text.find("data: two").unwrap());
        Ok(())
    }

    #[test]
    fn timings_match_llama_server() {
        let t = timings(100, 60, 0.5, 32, 0.25);
        assert_eq!(t["cache_n"], 60);
        assert_eq!(t["prompt_n"], 40);
        assert_eq!(t["prompt_ms"], 500.);
        assert_eq!(t["prompt_per_second"], 80.);
        assert_eq!(t["predicted_n"], 32);
        assert_eq!(t["predicted_ms"], 250.);
        assert_eq!(t["predicted_per_second"], 128.);
    }

    // NemoChonk reasons even when the request did not ask for it.
    #[test]
    fn unrequested_reasoning_is_returned() {
        let m = assistant_message("Paris.", &[], "The user asks for a capital.", false);
        assert_eq!(m["reasoning_content"], "The user asks for a capital.");
        let m = assistant_message("Paris.", &[], "", false);
        assert!(m.get("reasoning_content").is_none());
    }
}
