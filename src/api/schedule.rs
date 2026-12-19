use super::{session::Session, *};
use std::{collections::VecDeque, time::Instant};

// What the request in the engine's own sequence does after a token.
enum Next {
    Solo,
    // Leave for a stream slot, where it reads this token.
    Stream(usize, u32),
    Done,
}

// A request that advances in shared passes: its stream slot and the token
// it reads in the next pass.
struct Row {
    session: Session,
    slot: usize,
    token: u32,
}

// Runs every request on one thread, in turns. A request alone uses the
// engine's own sequence, with prompt reuse and speculation. Requests that
// overlap become parallel streams and advance together, one row per pass.
pub(super) struct Host<'a, M: Model> {
    tok: &'a Tokenizer,
    model: M,
    mode: Mode,
    waiting: VecDeque<(Request, Job)>,
    solo: Option<Session>,
    streams: Vec<Row>,
}

fn close(model: &impl Model, session: Session, result: Result<()>) {
    match result {
        Ok(()) => {
            if let Err(e) = session.finish(model) {
                eprintln!("Request failed: {e:#}");
            }
        }
        Err(e) => session.fail(e),
    }
}
fn retire(model: &mut impl Model, row: Row, result: Result<()>) {
    model.release_stream(row.slot);
    close(model, row.session, result);
}

// One shared pass: every stream reads its token and chooses the next.
fn pass(model: &mut impl Model, tok: &Tokenizer, streams: &mut Vec<Row>) {
    let feed: Vec<_> = streams.iter().map(|row| (row.slot, row.token)).collect();
    let best = match model.step_streams(&feed) {
        Ok(best) => best,
        // A failed pass leaves the state of every row undefined.
        Err(e) => {
            let cause = format!("{e:#}");
            for row in streams.drain(..) {
                retire(model, row, Err(anyhow::anyhow!("{cause}")));
            }
            return;
        }
    };
    let rows = std::mem::take(streams).into_iter().zip(best).enumerate();
    for (z, (mut row, best)) in rows {
        match row.session.token(model, tok, Some((z, best))) {
            Ok(Some(token)) => streams.push(Row { token, ..row }),
            done => retire(model, row, done.map(|_| ())),
        }
    }
}

// Between the passes of a prompt: decode for the open streams about as long
// as the prompt pass took, so that neither side waits for the other to end.
fn share(model: &mut impl Model, tok: &Tokenizer, streams: &mut Vec<Row>) -> Result<()> {
    if streams.is_empty() {
        return Ok(());
    }
    let begin = Instant::now();
    // The first pass also waits for the prompt pass queued before it.
    pass(model, tok, streams);
    let waited = begin.elapsed();
    while !streams.is_empty() && begin.elapsed() < 2 * waited {
        pass(model, tok, streams);
    }
    Ok(())
}

impl<'a, M: Model> Host<'a, M> {
    pub(super) fn new(tok: &'a Tokenizer, model: M, mode: Mode) -> Self {
        Self {
            tok,
            model,
            mode,
            waiting: VecDeque::new(),
            solo: None,
            streams: Vec::new(),
        }
    }

    pub(super) fn run(&mut self, server: &Server, mut left: usize) -> std::io::Result<()> {
        while left > 0 || !self.idle() {
            left -= self.intake(server, left)?;
            if !self.idle() {
                self.turn();
            }
        }
        Ok(())
    }

    fn idle(&self) -> bool {
        self.solo.is_none() && self.streams.is_empty() && self.waiting.is_empty()
    }

    // Take the requests that have arrived, at most `left`. Wait for one only
    // when there is no work.
    fn intake(&mut self, server: &Server, left: usize) -> std::io::Result<usize> {
        let mut taken = 0;
        while taken < left {
            let request = if self.idle() {
                Some(server.recv()?)
            } else {
                server.try_recv()?
            };
            let Some(request) = request else { break };
            taken += 1;
            self.route(request);
        }
        Ok(taken)
    }

    fn route(&mut self, mut r: Request) {
        let url = r.url().split('?').next().unwrap_or_default().to_owned();
        let (name, context) = (self.tok.model_name(), self.model.context());
        let info = json!({"id":name,"object":"model","created":0,"owned_by":"local","context_length":context});
        let outcome = match (r.method(), url.as_str()) {
            (&Method::Get, "/health") => {
                reply(r, 200, json!({"status":"ok","context_length":context}))
            }
            (&Method::Get, "/v1/models") => reply(r, 200, json!({"object":"list","data":[info]})),
            (&Method::Get, path) if path == format!("/v1/models/{name}") => reply(r, 200, info),
            (&Method::Post, "/v1/chat/completions") => {
                match Job::parse(&mut r, self.tok, self.mode, &self.model) {
                    Ok(job) => {
                        self.waiting.push_back((r, job));
                        Ok(())
                    }
                    Err(e) => error(r, 400, &e.to_string()),
                }
            }
            _ => error(r, 404, "unknown endpoint"),
        };
        if let Err(e) = outcome {
            eprintln!("Request failed: {e:#}");
        }
    }

    fn turn(&mut self) {
        if let Some(mut session) = self.solo.take() {
            match self.solo_token(&mut session) {
                Ok(Next::Solo) => self.solo = Some(session),
                Ok(Next::Stream(slot, token)) => {
                    session.shared = true;
                    self.streams.push(Row {
                        session,
                        slot,
                        token,
                    });
                }
                Ok(Next::Done) => close(&self.model, session, Ok(())),
                Err(e) => close(&self.model, session, Err(e)),
            }
        } else if self.can_admit() {
            self.admit();
        } else {
            pass(&mut self.model, self.tok, &mut self.streams);
        }
    }

    // The first request in line starts when the engine's own sequence is
    // free, and either no stream is open or it can become one itself.
    fn can_admit(&self) -> bool {
        let Some((_, job)) = self.waiting.front() else {
            return false;
        };
        self.streams.is_empty() || (job.shareable(&self.model) && self.model.free_streams() > 0)
    }

    fn admit(&mut self) {
        let Some((request, job)) = self.waiting.pop_front() else {
            return;
        };
        let mut session = match Session::open(request, job) {
            Ok(session) => session,
            Err(e) => return eprintln!("Request failed: {e:#}"),
        };
        let (tok, streams) = (self.tok, &mut self.streams);
        let between = |model: &mut M| share(model, tok, streams);
        match session.prefill(&mut self.model, tok, between) {
            Ok(()) => self.solo = Some(session),
            Err(e) => session.fail(e),
        }
    }

    // One token of the request in the engine's own sequence.
    fn solo_token(&mut self, session: &mut Session) -> Result<Next> {
        let Some(token) = session.token(&mut self.model, self.tok, None)? else {
            return Ok(Next::Done);
        };
        if session.settle(token, &mut self.model)? {
            return Ok(Next::Solo);
        }
        if self.must_share(session) {
            return Ok(Next::Stream(self.model.detach()?, token));
        }
        session.read(token, &mut self.model)?;
        Ok(Next::Solo)
    }

    // Whether the request leaves the engine's own sequence for a stream:
    // another request runs or waits, and both fit a stream.
    fn must_share(&self, session: &Session) -> bool {
        let next = self.waiting.front();
        let others =
            !self.streams.is_empty() || next.is_some_and(|(_, job)| job.shareable(&self.model));
        others && session.shareable(&self.model) && self.model.free_streams() > 0
    }
}
