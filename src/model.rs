// What the server and the speculative decoder need from an inference engine.
// Each architecture implements it; the server code is generic over it.
use crate::gpu::{BlockSample, Verification};
use anyhow::Result;

pub trait Model {
    // Longest sequence, prompt and answer together, in tokens.
    fn context(&self) -> usize;

    // Parallel streams beside the engine's own sequence.
    fn free_streams(&self) -> usize;
    fn stream_holds(&self, tokens: usize) -> bool;
    fn detach(&mut self) -> Result<usize>;
    fn release_stream(&mut self, slot: usize);
    fn step_streams(&mut self, feed: &[(usize, u32)]) -> Result<Vec<u32>>;

    // The engine's own sequence.
    fn begin_prompt(
        &mut self,
        ids: &[u32],
        enabled: bool,
        progress: impl FnMut(&mut Self) -> Result<()>,
    ) -> Result<usize>;
    fn step(&mut self, token: u32) -> Result<()>;
    fn greedy(&self) -> Result<u32>;
    fn fast_sample(&self) -> bool;
    fn max_gpu_k(&self) -> usize {
        32
    }
    fn candidates(
        &mut self,
        row: Option<usize>,
        mask: Option<&[u32]>,
        k: usize,
    ) -> Result<Vec<(usize, f32)>>;

    // Verification of drafted blocks.
    fn verify_sized(
        &mut self,
        block: &[u32],
        greedy: bool,
        unconstrained: bool,
    ) -> Result<Verification>;
    fn sample_verify(
        &mut self,
        v: &mut Verification,
        rng: &fastrand::Rng,
        temp: f32,
        p: f32,
        k: usize,
    ) -> Result<Option<(u32, f32)>>;
    fn rank_block(&mut self, len: usize, k: usize) -> Result<Vec<Vec<(usize, f32)>>>;
    fn commit_prefix(
        &mut self,
        start: usize,
        history: [u32; 2],
        block: &[u32],
        keep: usize,
    ) -> Result<()>;

    // Draft models.
    fn has_draft(&self) -> bool;
    fn can_propose(&self) -> bool;
    fn supports_blocks(&self) -> bool;
    // The widest block a draft fills.
    fn draft_width(&self) -> usize;
    // The widest block verify_sized supports (default 32; NemoChonk uses 8).
    fn max_verify_width(&self) -> usize {
        32
    }
    fn draft_cost(&self) -> crate::spec::DraftCost {
        crate::spec::DraftCost::default()
    }
    fn draft_verify(
        &mut self,
        anchor: u32,
        n: usize,
        greedy: bool,
        unconstrained: bool,
        proposal: &[f32],
        sampling: Option<BlockSample>,
    ) -> Result<Verification>;
    fn has_mtp(&self) -> bool;
    fn select_mtp(&mut self, enabled: bool) -> Result<()>;
    fn mtp_propose(&mut self, anchor: u32, n: usize) -> Result<[u32; 4]>;

    fn report(&self);
}
