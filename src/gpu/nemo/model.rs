// NemoChonk behind the server's Model interface: one sequence, no speculation yet.
use super::*;
use crate::gpu::{cpu_candidates, BlockSample, Verification};
use crate::model::Model;
use anyhow::bail;

const NO_STREAMS: &str = "NemoChonk has no parallel streams yet";
const NO_SPECULATION: &str = "NemoChonk does not support speculation yet";
// Tokens between progress calls while reading a prompt.
const PROGRESS_EVERY: usize = 64;

impl Nemo {
    fn reset(&mut self) -> Result<()> {
        for &(ptr, bytes) in &self.states {
            unsafe {
                cudarc::driver::result::memset_d8_async(ptr, 0, bytes, self.stream.cu_stream())
            }?;
        }
        self.history.clear();
        Ok(())
    }
    pub(super) fn logits(&self) -> Result<Vec<f32>> {
        let mut out = vec![0f32; VOCAB];
        unsafe {
            cudarc::driver::result::memcpy_dtoh_async(
                &mut out,
                self.s.logits,
                self.stream.cu_stream(),
            )
        }?;
        self.stream.synchronize()?;
        Ok(out)
    }
}

impl Model for Nemo {
    fn context(&self) -> usize {
        CONTEXT
    }
    fn free_streams(&self) -> usize {
        0
    }
    fn stream_holds(&self, _tokens: usize) -> bool {
        false
    }
    fn detach(&mut self) -> Result<usize> {
        bail!(NO_STREAMS)
    }
    fn release_stream(&mut self, _slot: usize) {}
    fn step_streams(&mut self, _feed: &[(usize, u32)]) -> Result<Vec<u32>> {
        bail!(NO_STREAMS)
    }

    // The recurrent state cannot rewind, so only a prompt that extends the
    // sequence so far reuses it.
    fn begin_prompt(
        &mut self,
        ids: &[u32],
        enabled: bool,
        mut progress: impl FnMut(&mut Self) -> Result<()>,
    ) -> Result<usize> {
        ensure!(
            !ids.is_empty() && ids.len() < CONTEXT,
            "prompt does not fit"
        );
        let extends = ids.len() > self.history.len() && ids.starts_with(&self.history);
        if !(enabled && extends) {
            self.reset()?;
        }
        let reused = self.history.len();
        for (i, &t) in ids[reused..].iter().enumerate() {
            self.forward(t)?;
            if i % PROGRESS_EVERY == PROGRESS_EVERY - 1 {
                progress(self)?;
            }
        }
        Ok(reused)
    }
    fn step(&mut self, token: u32) -> Result<()> {
        self.forward(token)
    }
    fn greedy(&self) -> Result<u32> {
        let mut best = [0u32];
        unsafe {
            cudarc::driver::result::memcpy_dtoh_async(
                &mut best,
                self.s.best,
                self.stream.cu_stream(),
            )
        }?;
        self.stream.synchronize()?;
        Ok(best[0])
    }
    fn fast_sample(&self) -> bool {
        false
    }
    fn candidates(
        &mut self,
        row: Option<usize>,
        mask: Option<&[u32]>,
        k: usize,
    ) -> Result<Vec<(usize, f32)>> {
        ensure!(row.is_none(), "{NO_SPECULATION}");
        ensure!((1..=VOCAB).contains(&k), "bad candidate count");
        cpu_candidates(self.logits()?, mask, k)
    }

    fn verify_sized(&mut self, _: &[u32], _: bool, _: bool) -> Result<Verification> {
        bail!(NO_SPECULATION)
    }
    fn sample_verify(
        &mut self,
        _: &mut Verification,
        _: &fastrand::Rng,
        _: f32,
        _: f32,
        _: usize,
    ) -> Result<Option<(u32, f32)>> {
        bail!(NO_SPECULATION)
    }
    fn rank_block(&mut self, _: usize, _: usize) -> Result<Vec<Vec<(usize, f32)>>> {
        bail!(NO_SPECULATION)
    }
    fn commit_prefix(&mut self, _: usize, _: [u32; 2], _: &[u32], _: usize) -> Result<()> {
        bail!(NO_SPECULATION)
    }

    fn has_draft(&self) -> bool {
        false
    }
    fn can_propose(&self) -> bool {
        false
    }
    fn supports_blocks(&self) -> bool {
        false
    }
    fn draft_width(&self) -> usize {
        8
    }
    fn draft_verify(
        &mut self,
        _: u32,
        _: usize,
        _: bool,
        _: bool,
        _: &[f32],
        _: Option<BlockSample>,
    ) -> Result<Verification> {
        bail!(NO_SPECULATION)
    }
    fn has_mtp(&self) -> bool {
        false
    }
    fn select_mtp(&mut self, enabled: bool) -> Result<()> {
        ensure!(!enabled, "{NO_SPECULATION}");
        Ok(())
    }
    fn mtp_propose(&mut self, _: u32, _: usize) -> Result<[u32; 4]> {
        bail!(NO_SPECULATION)
    }

    fn report(&self) {}
}
