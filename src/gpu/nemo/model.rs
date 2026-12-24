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
    fn save_checkpoint(&mut self) -> Result<()> {
        const MAX_CHECKPOINTS: usize = 12;
        if self.history.is_empty() {
            return Ok(());
        }
        // Avoid duplicating an identical-length checkpoint.
        if self
            .checkpoints
            .iter()
            .any(|c| c.history.len() == self.history.len() && c.history == self.history)
        {
            return Ok(());
        }
        let total: usize = self.states.iter().map(|&(_, b)| b).sum();
        let mut data = vec![0u8; total];
        let mut off = 0usize;
        for &(ptr, bytes) in &self.states {
            unsafe {
                let err = cudarc::driver::sys::cuMemcpyDtoHAsync_v2(
                    data.as_mut_ptr().add(off).cast(),
                    ptr,
                    bytes,
                    self.stream.cu_stream(),
                );
                ensure!(
                    err == cudarc::driver::sys::CUresult::CUDA_SUCCESS,
                    "checkpoint DtoH: {err:?}"
                );
            }
            off += bytes;
        }
        self.stream.synchronize()?;
        if self.checkpoints.len() >= MAX_CHECKPOINTS {
            // Preserve index 0 (earliest shared prefix / system prompt) and drop the next oldest.
            self.checkpoints.remove(1.min(self.checkpoints.len() - 1));
        }
        self.checkpoints.push(StateCheckpoint {
            history: self.history.clone(),
            data,
        });
        Ok(())
    }
    fn restore_checkpoint(&mut self, idx: usize) -> Result<()> {
        let cp = &self.checkpoints[idx];
        let mut off = 0usize;
        for &(ptr, bytes) in &self.states {
            unsafe {
                let err = cudarc::driver::sys::cuMemcpyHtoDAsync_v2(
                    ptr,
                    cp.data.as_ptr().add(off).cast(),
                    bytes,
                    self.stream.cu_stream(),
                );
                ensure!(
                    err == cudarc::driver::sys::CUresult::CUDA_SUCCESS,
                    "checkpoint HtoD: {err:?}"
                );
            }
            off += bytes;
        }
        self.stream.synchronize()?;
        self.history = cp.history.clone();
        // Checkpoints only snapshot GDP recurrent states and rely on the MQA KV cache
        // in VRAM still matching `self.history`. Discard any checkpoint beyond this
        // prefix because subsequent tokens will overwrite MQA KV positions >= len.
        self.checkpoints
            .retain(|c| self.history.starts_with(&c.history));
        Ok(())
    }
    fn reset(&mut self) -> Result<()> {
        for &(ptr, bytes) in &self.states {
            unsafe {
                cudarc::driver::result::memset_d8_async(ptr, 0, bytes, self.stream.cu_stream())
            }?;
        }
        self.history.clear();
        // Clearing/overwriting the sequence invalidates MQA KV cache for all prior checkpoints.
        self.checkpoints.clear();
        Ok(())
    }
    pub(super) fn logits_row(&self, row: usize) -> Result<Vec<f32>> {
        let mut out = vec![0f32; VOCAB];
        unsafe {
            cudarc::driver::result::memcpy_dtoh_async(
                &mut out,
                self.s.logits + (row * VOCAB * 4) as u64,
                self.stream.cu_stream(),
            )
        }?;
        self.stream.synchronize()?;
        Ok(out)
    }
    #[cfg(test)]
    pub(super) fn logits(&self) -> Result<Vec<f32>> {
        self.logits_row(0)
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

    // Keep host-RAM checkpoints at multiples of 2048, at len-16 (before trailing
    // <think>/assistant headers), and at len, so multi-turn chats reuse 95-99%
    // of their prompt even when <think> is stripped or the prompt tail changes.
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
        self.maybe_swap_between_requests();
        let extends_full =
            enabled && ids.len() > self.history.len() && ids.starts_with(&self.history);
        if !extends_full {
            // Find the longest matching host-RAM checkpoint whose prefix is still intact
            // in the live MQA KV cache (`self.history`).
            let best_cp = if enabled {
                self.checkpoints
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| {
                        ids.len() > c.history.len()
                            && ids.starts_with(&c.history)
                            && self.history.starts_with(&c.history)
                    })
                    .max_by_key(|(_, c)| c.history.len())
                    .map(|(idx, _)| idx)
            } else {
                None
            };
            if let Some(idx) = best_cp {
                self.restore_checkpoint(idx)?;
            } else {
                self.reset()?;
            }
        }
        let reused = self.history.len();
        let rem = &ids[reused..];
        let pre_tail = ids.len().saturating_sub(16);
        let mut pos = 0usize;
        while pos < rem.len() {
            let cur_abs = reused + pos;
            let mut take = (rem.len() - pos).min(MAX_BATCH);
            // Stop cleanly on pre_tail (before <think>\n) so we can checkpoint right there.
            if cur_abs < pre_tail && cur_abs + take > pre_tail {
                take = pre_tail - cur_abs;
            }
            let is_last = pos + take == rem.len();
            if is_last && take > 1 {
                self.forward_batch(&rem[pos..pos + take - 1], false, false)?;
                self.forward_ex(rem[pos + take - 1], true)?;
            } else {
                self.forward_batch(&rem[pos..pos + take], is_last, false)?;
            }
            pos += take;
            let new_abs = reused + pos;
            let crossed_2k = (cur_abs / 2048) < (new_abs / 2048);
            if new_abs == pre_tail || (crossed_2k && new_abs + 64 < ids.len()) {
                self.save_checkpoint()?;
            }
            if pos % PROGRESS_EVERY < MAX_BATCH {
                progress(self)?;
            }
        }
        self.save_checkpoint()?;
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
        let idx = row.unwrap_or(0);
        ensure!(idx < MAX_BATCH && (1..=VOCAB).contains(&k), "bad candidate count");
        ensure!(
            mask.is_none_or(|m| m.len() >= VOCAB / 32),
            "short token mask"
        );
        if k > SAMPLE_K {
            return cpu_candidates(self.logits_row(idx)?, mask, k);
        }
        let hdr = [0u32, k as u32, u32::from(mask.is_some())];
        self.upload_params(&hdr, mask.map(|m| &m[..VOCAB / 32]))?;
        self.rank_logits_row(idx)?;
        let mut raw = [0u32; 2 * SAMPLE_K];
        self.read_u32s(self.s.ranked, &mut raw[..2 * k])?;
        unpack_ranks(&raw[..2 * k])
    }

    fn verify_sized(&mut self, block: &[u32], greedy: bool, _: bool) -> Result<Verification> {
        let n = block.len();
        ensure!((1..=MAX_BATCH).contains(&n), "bad verify width {n}");
        let start = self.history.len();
        self.forward_batch(block, true, true)?;
        let greedy = if greedy {
            let mut ids = [0u32; 32];
            self.read_u32s(self.s.best, &mut ids[..n])?;
            ensure!(ids[..n].iter().all(|&t| (t as usize) < VOCAB), "bad block logits");
            Some(ids)
        } else {
            None
        };
        let mut full = [0u32; 32];
        full[..n].copy_from_slice(block);
        Ok(Verification {
            start,
            history: [0; 2],
            len: n,
            block: full,
            row: 0,
            greedy,
            committed: None,
            sampled: None,
        })
    }
    fn sample_verify(
        &mut self,
        _: &mut Verification,
        _: &fastrand::Rng,
        _: f32,
        _: f32,
        _: usize,
    ) -> Result<Option<(u32, f32)>> {
        Ok(None)
    }
    fn rank_block(&mut self, len: usize, k: usize) -> Result<Vec<Vec<(usize, f32)>>> {
        ensure!((1..=MAX_BATCH).contains(&len) && (1..=VOCAB).contains(&k), "bad block rank");
        if k > SAMPLE_K {
            return (0..len)
                .map(|row| cpu_candidates(self.logits_row(row)?, None, k))
                .collect();
        }
        self.upload_params(&[0, k as u32, 0], None)?;
        let mut out = Vec::with_capacity(len);
        let mut raw = [0u32; 2 * SAMPLE_K];
        for row in 0..len {
            self.rank_logits_row(row)?;
            self.read_u32s(self.s.ranked, &mut raw[..2 * k])?;
            out.push(unpack_ranks(&raw[..2 * k])?);
        }
        Ok(out)
    }
    fn commit_prefix(&mut self, start: usize, _: [u32; 2], _: &[u32], keep: usize) -> Result<()> {
        ensure!(start + keep <= self.history.len(), "bad block prefix");
        self.rewind_gdp(keep)?;
        self.history.truncate(start + keep);
        Ok(())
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
        MAX_BATCH
    }
    fn max_verify_width(&self) -> usize {
        MAX_BATCH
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
