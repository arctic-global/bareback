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
    fn read_u32s(&self, src: u64, out: &mut [u32]) -> Result<()> {
        let mut pin = self.pin_out.lock().unwrap();
        unsafe {
            pin.copy_slice_from_device(0, src, out.len(), self.stream.cu_stream())?;
        }
        self.stream.synchronize()?;
        out.copy_from_slice(&pin.as_slice()[..out.len()]);
        Ok(())
    }
    fn upload_params(&mut self, header: &[u32], tail: Option<&[u32]>) -> Result<()> {
        let data = self.pin_params.as_mut_slice();
        data[..header.len()].copy_from_slice(header);
        let n = if let Some(t) = tail {
            data[header.len()..header.len() + t.len()].copy_from_slice(t);
            header.len() + t.len()
        } else {
            header.len()
        };
        unsafe {
            self.pin_params
                .copy_slice_to_device(0, self.s.params, n, self.stream.cu_stream())
        }
    }
}

fn unpack_ranks(words: &[u32]) -> Result<Vec<(usize, f32)>> {
    let mut out = Vec::with_capacity(words.len() / 2);
    for &[id, key] in words.as_chunks::<2>().0 {
        if key == 0 {
            break;
        }
        let val = f32::from_bits(
            key ^ if key >> 31 == 1 {
                0x8000_0000
            } else {
                u32::MAX
            },
        );
        ensure!(
            val.is_finite() && (id as usize) < VOCAB,
            "bad sampling rank"
        );
        out.push((id as usize, val));
    }
    ensure!(!out.is_empty(), "no valid continuation");
    Ok(out)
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
        let rem = &ids[reused..];
        let last = rem.len() - 1;
        for (i, &t) in rem.iter().enumerate() {
            self.forward_ex(t, i == last)?;
            if i & 3 == 3 {
                self.stream.synchronize()?;
            }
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
        self.read_u32s(self.s.best, &mut best)?;
        Ok(best[0])
    }
    fn fast_sample(&self) -> bool {
        true
    }
    fn max_gpu_k(&self) -> usize {
        SAMPLE_K
    }
    fn candidates(
        &mut self,
        row: Option<usize>,
        mask: Option<&[u32]>,
        k: usize,
    ) -> Result<Vec<(usize, f32)>> {
        ensure!(row.is_none(), "{NO_SPECULATION}");
        ensure!((1..=VOCAB).contains(&k), "bad candidate count");
        ensure!(
            mask.is_none_or(|m| m.len() >= VOCAB / 32),
            "short token mask"
        );
        if k > SAMPLE_K {
            return cpu_candidates(self.logits()?, mask, k);
        }
        let hdr = [0u32, k as u32, u32::from(mask.is_some())];
        self.upload_params(&hdr, mask.map(|m| &m[..VOCAB / 32]))?;
        self.rank_logits()?;
        let mut raw = [0u32; 2 * SAMPLE_K];
        self.read_u32s(self.s.ranked, &mut raw[..2 * k])?;
        unpack_ranks(&raw[..2 * k])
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
