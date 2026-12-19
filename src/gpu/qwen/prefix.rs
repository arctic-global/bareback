use super::*;

// Only the current prompt's checkpoints survive. Attention rows and pooled
// indices are append-only, so a checkpoint shares them with the live request.
// Invalidate every divergent checkpoint BEFORE overwriting any shared rows.
pub(super) struct Prefix {
    ids: Vec<u32>,
    history: [u32; 2],
    small: CudaSlice<f32>,
    delta: CudaSlice<f32>,
    residual: CudaSlice<f32>,
    draft: Option<CudaSlice<f32>>,
}

impl Engine {
    fn checkpoint(&mut self, ids: &[u32]) -> Result<()> {
        ensure!(ids.len() == self.position);
        let stream = &self.stream;
        let snap = Prefix {
            ids: ids.to_vec(),
            history: self.history,
            small: stream.clone_dtod(&self.state.slice(..SMALL_STATE))?,
            delta: stream.clone_dtod(&self.delta_state)?,
            residual: stream.clone_dtod(&self.scratch.slice(..8192))?,
            // The draft ring, unlike target KV, can wrap during a completion.
            draft: self
                ._draft_cache
                .as_ref()
                .map(|d| stream.clone_dtod(d))
                .transpose()?,
        };
        self.prefixes.push(snap);
        Ok(())
    }
    fn restore_prefix(&mut self) -> Result<()> {
        let snap = self.prefixes.last().context("missing prompt checkpoint")?;
        self.stream
            .memcpy_dtod(&snap.small, &mut self.state.slice_mut(..SMALL_STATE))?;
        self.stream
            .memcpy_dtod(&snap.delta, &mut self.delta_state)?;
        self.stream
            .memcpy_dtod(&snap.residual, &mut self.scratch.slice_mut(..8192))?;
        if let (Some(from), Some(to)) = (&snap.draft, &mut self._draft_cache) {
            self.stream.memcpy_dtod(from, to)?;
        }
        // Checkpoints restore the last target residual into arena zero.
        // A previous verification can leave MTP pointing at any other row.
        if let Some(m) = &mut self.mtp {
            m.row = 0;
        }
        self.position = snap.ids.len();
        self.history = snap.history;
        Ok(())
    }
    pub fn begin_prompt(
        &mut self,
        ids: &[u32],
        enabled: bool,
        mut progress: impl FnMut(&mut Self) -> Result<()>,
    ) -> Result<usize> {
        ensure!(!ids.is_empty() && ids.len() <= CONTEXT);
        // The template/tools, system message, history, last full block and
        // exact prompt can diverge independently. A changed continuation
        // can only reuse full prompt blocks, never padded verification rows.
        let enabled = enabled && self.cache_enabled && ids.len() >= PREFILL;
        let mut ends = ids
            .iter()
            .enumerate()
            .filter(|(_, t)| **t == crate::structured::END)
            .map(|(i, _)| (i + 1) / PREFILL * PREFILL);
        let boundary = ends.clone().rev().nth(1).unwrap_or(0);
        let mut checkpoints = [
            ends.next().unwrap_or(0),
            ends.next().unwrap_or(0),
            boundary,
            ids.len() / PREFILL * PREFILL,
            ids.len(),
        ];
        checkpoints.sort_unstable();
        self.prefixes.retain(|p| {
            enabled
                && (p.ids.len() == ids.len() || p.ids.len().is_multiple_of(PREFILL))
                && ids.starts_with(&p.ids)
        });
        if self.prefixes.is_empty() {
            self.reset()?;
        } else {
            self.restore_prefix()?;
        }
        let reused = self.position;
        if !enabled {
            self.prompt(ids, progress)?;
            return Ok(0);
        }
        self.prefixes.retain(|p| checkpoints.contains(&p.ids.len()));
        for end in checkpoints {
            if end > self.position {
                self.prompt(&ids[self.position..end], &mut progress)?;
                self.checkpoint(&ids[..end])?;
            }
        }
        self.stream.synchronize()?;
        Ok(reused)
    }
}
