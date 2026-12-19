// The Qwen4 engine behind the server's Model interface. Every method is the
// engine's own; this only forwards.
use super::*;
use crate::model::Model;

impl Model for Engine {
    fn context(&self) -> usize {
        CONTEXT
    }
    fn free_streams(&self) -> usize {
        Engine::free_streams(self)
    }
    fn stream_holds(&self, tokens: usize) -> bool {
        Engine::stream_holds(self, tokens)
    }
    fn detach(&mut self) -> Result<usize> {
        Engine::detach(self)
    }
    fn release_stream(&mut self, slot: usize) {
        Engine::release_stream(self, slot)
    }
    fn step_streams(&mut self, feed: &[(usize, u32)]) -> Result<Vec<u32>> {
        Engine::step_streams(self, feed)
    }

    fn begin_prompt(
        &mut self,
        ids: &[u32],
        enabled: bool,
        progress: impl FnMut(&mut Self) -> Result<()>,
    ) -> Result<usize> {
        Engine::begin_prompt(self, ids, enabled, progress)
    }
    fn step(&mut self, token: u32) -> Result<()> {
        Engine::step(self, token)
    }
    fn greedy(&self) -> Result<u32> {
        Engine::greedy(self)
    }
    fn fast_sample(&self) -> bool {
        Engine::fast_sample(self)
    }
    fn candidates(
        &mut self,
        row: Option<usize>,
        mask: Option<&[u32]>,
        k: usize,
    ) -> Result<Vec<(usize, f32)>> {
        Engine::candidates(self, row, mask, k)
    }

    fn verify_sized(
        &mut self,
        block: &[u32],
        greedy: bool,
        unconstrained: bool,
    ) -> Result<Verification> {
        Engine::verify_sized(self, block, greedy, unconstrained)
    }
    fn sample_verify(
        &mut self,
        v: &mut Verification,
        rng: &fastrand::Rng,
        temp: f32,
        p: f32,
        k: usize,
    ) -> Result<Option<(u32, f32)>> {
        Engine::sample_verify(self, v, rng, temp, p, k)
    }
    fn rank_block(&mut self, len: usize, k: usize) -> Result<Vec<Vec<(usize, f32)>>> {
        Engine::rank_block(self, len, k)
    }
    fn commit_prefix(
        &mut self,
        start: usize,
        history: [u32; 2],
        block: &[u32],
        keep: usize,
    ) -> Result<()> {
        Engine::commit_prefix(self, start, history, block, keep)
    }

    fn has_draft(&self) -> bool {
        Engine::has_draft(self)
    }
    fn can_propose(&self) -> bool {
        Engine::can_propose(self)
    }
    fn supports_blocks(&self) -> bool {
        Engine::supports_blocks(self)
    }
    fn draft_width(&self) -> usize {
        8
    }
    fn draft_verify(
        &mut self,
        anchor: u32,
        n: usize,
        greedy: bool,
        unconstrained: bool,
        proposal: &[f32],
        sampling: Option<BlockSample>,
    ) -> Result<Verification> {
        Engine::draft_verify(
            self,
            anchor,
            n,
            greedy,
            unconstrained,
            proposal[..9].try_into()?,
            sampling,
        )
    }
    fn has_mtp(&self) -> bool {
        Engine::has_mtp(self)
    }
    fn select_mtp(&mut self, enabled: bool) -> Result<()> {
        Engine::select_mtp(self, enabled)
    }
    fn mtp_propose(&mut self, anchor: u32, n: usize) -> Result<[u32; 4]> {
        Engine::mtp_propose(self, anchor, n)
    }

    fn report(&self) {
        Engine::report_ple(self)
    }
}
