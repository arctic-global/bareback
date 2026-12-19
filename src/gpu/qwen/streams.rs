use super::*;

// Longest sequence of one stream: an eighth of the K/V address space.
pub(super) const CONTEXT: usize = super::CONTEXT / 8;
// Index keys of one stream and layer.
const POOL: usize = (CONTEXT / 4 + 1) * 128;
// First scratch arena of a stream pass. The engine's own sequence keeps
// residuals in arenas 0-31 and, after prefill, in the last arena of the pass.
const ARENA_BASE: usize = 32;
const PAD: u32 = 248044;

#[derive(Clone, Copy)]
struct Seat {
    position: usize,
    history: [u32; 2],
}

pub(super) struct Streams {
    // Body and head graphs for passes of 1, 2, 4 and 8 positions.
    passes: Vec<(CudaGraph, CudaGraph)>,
    small: CudaSlice<f32>,
    delta: CudaSlice<f32>,
    pool: CudaSlice<f32>,
    kv: vmm::VirtualKv,
    table: CudaSlice<u32>,
    seats: Vec<Option<Seat>>,
}

fn slot_count() -> Result<usize> {
    let slots = std::env::var("BAREBACK_STREAMS")
        .unwrap_or_else(|_| "8".into())
        .parse::<usize>()?;
    ensure!(
        matches!(slots, 1 | 2 | 4 | 8),
        "BAREBACK_STREAMS must be 1, 2, 4 or 8"
    );
    Ok(slots)
}

// The rows of one pass: the fed streams, then idle slots up to the next pass
// width. Idle rows compute on state that nobody reads, so that no two rows
// share a slot.
fn pass_rows(seats: &[Option<Seat>], feed: &[(usize, u32)]) -> Result<Vec<(usize, Lookup)>> {
    let width = feed.len().next_power_of_two();
    ensure!(
        !feed.is_empty() && width <= seats.len(),
        "bad stream pass width"
    );
    let mut rows = Vec::with_capacity(width);
    for &(slot, token) in feed {
        let seat = seats.get(slot).copied().flatten();
        let seat = seat.context("stream is not open")?;
        ensure!(seat.position < CONTEXT, "stream context is full");
        ensure!(
            rows.iter().all(|(other, _)| *other != slot),
            "stream fed twice"
        );
        let lookup = Lookup {
            token,
            position: seat.position,
            history: seat.history,
        };
        rows.push((slot, lookup));
    }
    let idle = (0..seats.len()).filter(|slot| seats[*slot].is_none());
    let pad = Lookup {
        token: PAD,
        position: 0,
        history: [PAD; 2],
    };
    rows.extend(idle.take(width - feed.len()).map(|slot| (slot, pad)));
    ensure!(rows.len() == width, "feed every open stream in each pass");
    Ok(rows)
}

impl Streams {
    pub(super) fn load(plan: &Plan, stream: &Arc<CudaStream>) -> Result<Option<Self>> {
        let slots = slot_count()?;
        if slots == 1 {
            return Ok(None);
        }
        let small = stream.alloc_zeros::<f32>(slots * SMALL_STATE)?;
        let delta = stream.alloc_zeros::<f32>(slots * DELTA_TOTAL)?;
        let pool = stream.alloc_zeros::<f32>(slots * 10 * POOL)?;
        let table = stream.alloc_zeros::<u32>(slots)?;
        let kv = vmm::VirtualKv::partitioned(CONTEXT * 2048, slots, 4 << 20)?;
        ensure!(kv.part_bytes() == CONTEXT * 2048, "K/V mapping step");
        let mut streams = Self {
            passes: Vec::new(),
            small,
            delta,
            pool,
            kv,
            table,
            seats: vec![None; slots],
        };
        for width in [1u32, 2, 4, 8].into_iter().filter(|w| *w as usize <= slots) {
            let pass = streams.plan(plan, width);
            streams
                .passes
                .push((pass.record(false)?, pass.record(true)?));
        }
        let state = streams.small.len() + streams.delta.len() + streams.pool.len();
        eprintln!(
            "Parallel streams: {slots} of up to {CONTEXT} tokens, {} MiB of state",
            (4 * state) >> 20
        );
        Ok(Some(streams))
    }
    // A pass of `width` streams, built from the plan of the engine's own
    // sequence.
    pub(super) fn plan<'a>(&self, plan: &Plan<'a>, width: u32) -> Plan<'a> {
        let stream = plan.stream;
        Plan {
            batch: width,
            draft: None,
            slots: Some(addr(&self.table, stream)),
            scratch: plan.scratch + (ARENA_BASE * ARENA * 4) as u64,
            state: addr(&self.small, stream),
            delta_state: addr(&self.delta, stream),
            kv: self.kv.ptrs(),
            index: addr(&self.pool, stream),
            ..plan.clone()
        }
    }
}

impl Engine {
    // Streams that can still open. Zero when parallel streams are off.
    pub fn free_streams(&self) -> usize {
        let seats = self.streams.iter().flat_map(|s| &s.seats);
        seats.filter(|seat| seat.is_none()).count()
    }
    // Whether a stream can hold a sequence of `tokens`.
    pub fn stream_holds(&self, tokens: usize) -> bool {
        self.streams.is_some() && tokens <= CONTEXT
    }
    // Copy the engine's own sequence into a free slot and return the slot.
    // The copy continues through `step_streams`; the original is not changed.
    pub fn detach(&mut self) -> Result<usize> {
        let (position, history) = (self.position, self.history);
        let streams = self.streams.as_mut().context("parallel streams are off")?;
        ensure!(position <= CONTEXT, "sequence too long for a stream");
        let free = streams.seats.iter().position(Option::is_none);
        let slot = free.context("no free stream")?;
        streams.kv.ensure_tokens(slot, position)?;
        let stream = &self.stream;
        let small = slot * SMALL_STATE..(slot + 1) * SMALL_STATE;
        stream.memcpy_dtod(
            &self.state.slice(..SMALL_STATE),
            &mut streams.small.slice_mut(small),
        )?;
        let delta = slot * DELTA_TOTAL..(slot + 1) * DELTA_TOTAL;
        stream.memcpy_dtod(&self.delta_state, &mut streams.delta.slice_mut(delta))?;
        // Group g of the index keys is row g+1 of its layer.
        let keys = (position / 4 + 1) * 128;
        let rows = (slot * streams.kv.part_bytes()) as u64;
        for layer in 0..10 {
            let (to, from) = (streams.kv.ptrs()[layer] + rows, self.kv.ptrs()[layer]);
            vmm::copy_device(to, from, position * 2048, stream.cu_stream())?;
            let from = self._index.slice(layer * INDEX..layer * INDEX + keys);
            let to = (slot * 10 + layer) * POOL;
            stream.memcpy_dtod(&from, &mut streams.pool.slice_mut(to..to + keys))?;
        }
        streams.seats[slot] = Some(Seat { position, history });
        Ok(slot)
    }
    pub fn release_stream(&mut self, slot: usize) {
        if let Some(streams) = &mut self.streams {
            streams.seats[slot] = None;
        }
    }
    // One pass that gives each (slot, token) of `feed` its next token.
    // Returns the most likely token after each, in order. Row i of the
    // logits belongs to feed[i] until the next pass: see `candidates`.
    pub fn step_streams(&mut self, feed: &[(usize, u32)]) -> Result<Vec<u32>> {
        let streams = self.streams.as_mut().context("parallel streams are off")?;
        let rows = pass_rows(&streams.seats, feed)?;
        let mut table = vec![0u32; streams.seats.len()];
        for (z, (slot, lookup)) in rows.iter().enumerate() {
            table[z] = *slot as u32;
            streams.kv.ensure_tokens(*slot, lookup.position + 1)?;
        }
        self.stream.memcpy_htod(&table, &mut streams.table)?;
        let lookups: Vec<_> = rows.iter().map(|(_, lookup)| *lookup).collect();
        self.stage_rows(&lookups)?;
        let streams = self.streams.as_mut().unwrap();
        let (body, head) = &streams.passes[rows.len().ilog2() as usize];
        body.launch()?;
        head.launch()?;
        for &(slot, token) in feed {
            let seat = streams.seats[slot].as_mut().unwrap();
            seat.position += 1;
            seat.history = next_history(seat.history, token);
        }
        let best = (ARENA_BASE * ARENA + 9 * 32768)..;
        let mut ids = [0f32; 8];
        self.stream.memcpy_dtoh(
            &self.scratch.slice(best).slice(..feed.len()),
            &mut ids[..feed.len()],
        )?;
        self.stream.synchronize()?;
        let ids = &ids[..feed.len()];
        ensure!(
            ids.iter().all(|t| (0.0..248320.).contains(t)),
            "bad stream logits"
        );
        Ok(ids.iter().map(|t| *t as u32).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seats(open: &[usize]) -> Vec<Option<Seat>> {
        let seat = Seat {
            position: 5,
            history: [1, 2],
        };
        (0..8).map(|i| open.contains(&i).then_some(seat)).collect()
    }

    #[test]
    fn pads_with_idle_slots() -> Result<()> {
        let rows = pass_rows(&seats(&[1, 4, 6]), &[(4, 10), (1, 11), (6, 12)])?;
        let slots: Vec<_> = rows.iter().map(|(slot, _)| *slot).collect();
        assert_eq!(slots, [4, 1, 6, 0]);
        assert_eq!((rows[1].1.token, rows[1].1.position), (11, 5));
        assert_eq!((rows[3].1.token, rows[3].1.position), (PAD, 0));
        Ok(())
    }

    #[test]
    fn rejects_bad_feeds() {
        let open = seats(&[0, 1, 2, 3, 4, 5, 6, 7]);
        assert!(pass_rows(&open, &[]).is_err());
        assert!(pass_rows(&open, &[(0, 1), (0, 2)]).is_err());
        // Five of eight open streams leave no idle slot for the other three rows.
        assert!(pass_rows(&open, &[(0, 1), (1, 1), (2, 1), (3, 1), (4, 1)]).is_err());
        assert!(pass_rows(&seats(&[0]), &[(1, 1)]).is_err());
    }

    fn chat(tok: &crate::tokenizer::Tokenizer, text: &str) -> Result<Vec<u32>> {
        let params = serde_json::json!({});
        let output = crate::structured::Output::parse(&params, &tok.grammar)?;
        let thinking = crate::thinking::Thinking::parse(&params)?;
        tok.chat(
            &serde_json::json!([{"role": "user", "content": text}]),
            &thinking,
            &output,
        )
    }

    // Each stream must see exactly what it would see alone: same logits at
    // every step, whatever the other rows of the pass hold.
    #[test]
    #[ignore = "requires local BAREBACK_TEST_MODEL and GPU"]
    fn streams_match_single() -> Result<()> {
        const STEPS: usize = 24;
        let path = std::env::var("BAREBACK_TEST_MODEL")?;
        let weights = FileMap::open(&path)?;
        let table = FileMap::open(path.replace("-00001-of-", "-00002-of-"))?;
        let mut m = Engine::load(&weights, table, None)?;
        let tok = crate::tokenizer::Tokenizer::new(&weights)?;
        let long = "Summarize this list. ".to_owned() + &"alpha beta gamma delta. ".repeat(450);
        let texts = [
            "Write a binary search in C++.",
            "Name three rivers in Europe.",
            long.as_str(),
            "What is 17 times 23?",
            "Explain what a mutex is.",
        ];
        let prompts: Vec<_> = texts.iter().map(|t| chat(&tok, t)).collect::<Result<_>>()?;
        assert!(prompts[2].len() > 2100, "one prompt must use the index");
        let mut alone = Vec::new();
        for prompt in &prompts {
            m.reset()?;
            m.prompt(prompt, |_| Ok(()))?;
            let mut steps = Vec::new();
            for _ in 0..STEPS {
                let logits = m.predict()?;
                let token = m.greedy()?;
                steps.push((token, logits));
                m.step(token)?;
            }
            alone.push(steps);
        }
        // Open the streams one at a time, so that passes of 1, 2, 4 and 8
        // rows all run and every stream starts at a different step.
        let mut open: Vec<(usize, usize, usize)> = Vec::new();
        let mut started = 0;
        let mut worst = 0f32;
        while started < prompts.len() || !open.is_empty() {
            if started < prompts.len() {
                m.reset()?;
                m.prompt(&prompts[started], |_| Ok(()))?;
                open.push((m.detach()?, started, 0));
                started += 1;
            }
            let feed: Vec<_> = open
                .iter()
                .map(|&(slot, prompt, step)| (slot, alone[prompt][step].0))
                .collect();
            let best = m.step_streams(&feed)?;
            for (row, entry) in open.iter_mut().enumerate() {
                entry.2 += 1;
                let Some((token, expected)) = alone[entry.1].get(entry.2) else {
                    continue;
                };
                let logits = m
                    .stream
                    .memcpy_dtov(&m.logits.slice(row * 248320..(row + 1) * 248320))?;
                let diff = logits.iter().zip(expected).map(|(a, b)| (a - b).abs());
                worst = worst.max(diff.fold(0., f32::max));
                assert_eq!(best[row], *token, "prompt {} step {}", entry.1, entry.2);
            }
            for (slot, _, _) in open.iter().filter(|entry| entry.2 + 1 >= STEPS) {
                m.release_stream(*slot);
            }
            open.retain(|entry| entry.2 + 1 < STEPS);
        }
        eprintln!("largest logit difference from single steps: {worst}");
        assert_eq!(worst, 0., "streams must reproduce single steps exactly");
        Ok(())
    }
}
