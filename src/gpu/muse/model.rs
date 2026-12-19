// Muse Glimmer behind the server's Model interface: one sequence; blocks of
// guessed tokens are checked in one pass.
use super::{Arg::*, *};
use crate::gpu::{cpu_candidates, BlockSample, Verification};
use crate::model::Model;
use anyhow::bail;

const NO_STREAMS: &str = "Muse Glimmer has no parallel streams yet";
const NO_MTP: &str = "Muse Glimmer has no MTP head";
type SampledRows = [(u32, f32); MAX_ROWS];

pub(super) fn unpack_ranks(words: &[u32]) -> Result<Vec<(usize, f32)>> {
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

impl Muse {
    pub(super) fn download<T: cudarc::driver::DeviceRepr + Default + Clone>(
        &self,
        src: u64,
        n: usize,
    ) -> Result<Vec<T>> {
        let mut out = vec![T::default(); n];
        unsafe {
            cudarc::driver::result::memcpy_dtoh_async(&mut out, src, self.stream.cu_stream())
        }?;
        self.stream.synchronize()?;
        Ok(out)
    }
    pub(super) fn read_u32s(&self, src: u64, out: &mut [u32]) -> Result<()> {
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
    fn enqueue_block_decide(&mut self, temp: f32, samp: &BlockSample, n: usize) -> Result<()> {
        ensure!(samp.top_k <= TOP_K, "top_k exceeds GPU limit");
        let mut hdr = [0u32; 5 + draft::BLOCK];
        hdr[..5].copy_from_slice(&[
            0,
            samp.top_k as u32,
            0,
            temp.to_bits(),
            samp.top_p.to_bits(),
        ]);
        for (dst, &u) in hdr[5..5 + n].iter_mut().zip(&samp.draws[..n]) {
            *dst = u.to_bits();
        }
        self.upload_params(&hdr[..5 + n], None)?;
        self.rank_rows(n)?;
        let d = self.draft.as_ref().context("no drafter")?;
        self.run(
            "mg_block_decide",
            (1, 1),
            (32 * n) as u32,
            &[
                P(self.s.ranked),
                P(self.s.params),
                P(d.s.qout),
                P(d.s.tokens),
                P(self.s.packet),
                I(n as i32),
            ],
        )
    }
    fn apply_packet(raw: &[u32], n: usize) -> Result<Option<(usize, SampledRows)>> {
        let keep_f = f32::from_bits(raw[n]);
        if keep_f < 0. {
            return Ok(None);
        }
        let keep = keep_f as usize;
        ensure!((1..=n).contains(&keep), "bad sampled prefix");
        let sampled = std::array::from_fn(|i| {
            if i < n {
                (
                    f32::from_bits(raw[i]) as u32,
                    f32::from_bits(raw[n + 1 + i]),
                )
            } else {
                (0, 0.)
            }
        });
        Ok(Some((keep, sampled)))
    }
    pub(super) fn row_logits(&self, row: usize) -> Result<Vec<f32>> {
        self.download(self.s.logits + (row * VOCAB * 4) as u64, VOCAB)
    }
    pub(super) fn verify(&mut self, block: &[u32], greedy: bool) -> Result<Verification> {
        let start = self.history.len();
        self.read_block(block)?;
        let n = block.len();
        let greedy = if greedy {
            let mut ids = [0u32; MAX_ROWS];
            self.read_u32s(self.s.best, &mut ids[..n])?;
            ensure!(
                ids[..n].iter().all(|&t| (t as usize) < VOCAB),
                "bad block logits"
            );
            Some(ids)
        } else {
            None
        };
        let mut full = [0u32; MAX_ROWS];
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
    // Cached positions a new prompt can keep. The local caches hold the last
    // RING positions, so a long rewind loses the window before it.
    fn reusable(&self, ids: &[u32]) -> usize {
        let common = ids
            .iter()
            .zip(&self.history)
            .take_while(|(a, b)| a == b)
            .count()
            .min(ids.len() - 1);
        let rewind = self.history.len() - common;
        if rewind + WINDOW + BATCH > RING {
            0
        } else {
            common
        }
    }
}

impl Model for Muse {
    fn context(&self) -> usize {
        self.context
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

    fn begin_prompt(
        &mut self,
        ids: &[u32],
        enabled: bool,
        progress: impl FnMut(&mut Self) -> Result<()>,
    ) -> Result<usize> {
        ensure!(
            !ids.is_empty() && ids.len() < self.context,
            "prompt does not fit"
        );
        let reused = if enabled { self.reusable(ids) } else { 0 };
        self.history.truncate(reused);
        self.read_prompt(&ids[reused..], progress)?;
        Ok(reused)
    }
    fn step(&mut self, token: u32) -> Result<()> {
        self.forward(token)
    }
    fn greedy(&self) -> Result<u32> {
        let mut id = [0u32; 1];
        self.read_u32s(self.s.best, &mut id)?;
        Ok(id[0])
    }
    fn fast_sample(&self) -> bool {
        true
    }
    fn max_gpu_k(&self) -> usize {
        TOP_K
    }
    fn candidates(
        &mut self,
        row: Option<usize>,
        mask: Option<&[u32]>,
        k: usize,
    ) -> Result<Vec<(usize, f32)>> {
        let idx = row.unwrap_or(0);
        ensure!(
            idx < MAX_ROWS && (1..=VOCAB).contains(&k),
            "bad candidate count"
        );
        ensure!(
            mask.is_none_or(|m| m.len() >= VOCAB / 32),
            "short token mask"
        );
        if k > TOP_K {
            return cpu_candidates(self.row_logits(idx)?, mask, k);
        }
        let hdr = [idx as u32, k as u32, u32::from(mask.is_some())];
        self.upload_params(&hdr, mask.map(|m| &m[..VOCAB / 32]))?;
        self.rank_rows(1)?;
        let mut raw = [0u32; 2 * TOP_K];
        self.read_u32s(self.s.ranked, &mut raw[..2 * k])?;
        unpack_ranks(&raw[..2 * k])
    }

    fn verify_sized(&mut self, block: &[u32], greedy: bool, _: bool) -> Result<Verification> {
        self.verify(block, greedy)
    }
    fn sample_verify(
        &mut self,
        v: &mut Verification,
        rng: &fastrand::Rng,
        temp: f32,
        p: f32,
        k: usize,
    ) -> Result<Option<(u32, f32)>> {
        if k > TOP_K || std::env::var("BAREBACK_GPU_ACCEPT").as_deref() == Ok("0") {
            return Ok(None);
        }
        if v.row == 0 && v.sampled.is_none() {
            let n = v.len;
            let mut preview = fastrand::Rng::with_seed(rng.get_seed());
            let mut hdr = [0u32; 5 + 2 * MAX_ROWS];
            hdr[..5].copy_from_slice(&[0, k as u32, 0, temp.to_bits(), p.to_bits()]);
            for dst in &mut hdr[5..5 + n] {
                *dst = preview.f32().to_bits();
            }
            hdr[5 + n..5 + 2 * n].copy_from_slice(&v.block[..n]);
            self.upload_params(&hdr[..5 + 2 * n], None)?;
            self.rank_rows(n)?;
            self.run(
                "mg_sample_pick",
                (1, 1),
                (32 * n) as u32,
                &[
                    P(self.s.ranked),
                    P(self.s.params),
                    P(self.s.packet),
                    I(n as i32),
                ],
            )?;
            let mut raw = [0u32; 2 * MAX_ROWS + 1];
            self.read_u32s(self.s.packet, &mut raw[..2 * n + 1])?;
            if let Some((keep, sampled)) = Self::apply_packet(&raw[..2 * n + 1], n)? {
                v.sampled = Some(sampled);
                v.committed = Some(keep);
                self.commit_prefix(v.start, v.history, &v.block[..n], keep)?;
            }
        }
        Ok(v.sampled.as_ref().map(|ids| ids[v.row]))
    }
    fn rank_block(&mut self, len: usize, k: usize) -> Result<Vec<Vec<(usize, f32)>>> {
        ensure!(
            (1..=MAX_ROWS).contains(&len) && (1..=VOCAB).contains(&k),
            "bad block rank"
        );
        if k > TOP_K {
            return (0..len)
                .map(|row| cpu_candidates(self.row_logits(row)?, None, k))
                .collect();
        }
        self.upload_params(&[0, k as u32, 0], None)?;
        self.rank_rows(len)?;
        let mut raw = vec![0u32; len * 2 * TOP_K];
        self.read_u32s(self.s.ranked, &mut raw)?;
        raw.as_chunks::<{ 2 * TOP_K }>()
            .0
            .iter()
            .map(|r| unpack_ranks(&r[..2 * k]))
            .collect()
    }
    fn commit_prefix(&mut self, start: usize, _: [u32; 2], _: &[u32], keep: usize) -> Result<()> {
        ensure!(start + keep <= self.history.len(), "bad block prefix");
        self.history.truncate(start + keep);
        Ok(())
    }

    fn has_draft(&self) -> bool {
        self.draft.is_some()
    }
    fn can_propose(&self) -> bool {
        self.has_draft() && self.history.len() + draft::BLOCK <= self.context
    }
    fn supports_blocks(&self) -> bool {
        self.has_draft()
    }
    fn draft_width(&self) -> usize {
        draft::BLOCK
    }
    // A missed block costs about 1.45 single steps: 4.5 ms of drafting and a
    // 29.5 ms check, against 23.5 ms for one step.
    fn draft_cost(&self) -> crate::spec::DraftCost {
        crate::spec::DraftCost {
            breakeven: 1.45,
            pause_on_miss: false,
            fixed_width: Some(draft::BLOCK),
        }
    }
    // Drafts after `anchor`, then checks the anchor and the first n - 1 guesses.
    fn draft_verify(
        &mut self,
        anchor: u32,
        n: usize,
        greedy: bool,
        _: bool,
        proposal: &[f32],
        sampling: Option<BlockSample>,
    ) -> Result<Verification> {
        ensure!((2..=draft::BLOCK).contains(&n), "bad draft width {n}");
        let start = self.history.len();
        ensure!(start + draft::BLOCK <= self.context, "context is full");
        if n == draft::BLOCK {
            self.stage_draft(start, anchor, proposal)?;
            self.fused_draft
                .as_ref()
                .context("no fused draft graph")?
                .launch()?;
            let dtok = self.draft.as_ref().context("no drafter")?.s.tokens;
            let mut full = [0u32; MAX_ROWS];
            if let Some(samp) = sampling {
                let pkt_len = 2 * n + 1;
                self.enqueue_block_decide(proposal[0], &samp, n)?;
                let mut raw = [0u32; 2 * MAX_ROWS + 1];
                {
                    let mut pin = self.pin_out.lock().unwrap();
                    unsafe {
                        pin.copy_slice_from_device(0, dtok, n, self.stream.cu_stream())?;
                        pin.copy_slice_from_device(
                            n,
                            self.s.packet,
                            pkt_len,
                            self.stream.cu_stream(),
                        )?;
                    }
                    self.stream.synchronize()?;
                    full[..n].copy_from_slice(&pin.as_slice()[..n]);
                    raw[..pkt_len].copy_from_slice(&pin.as_slice()[n..n + pkt_len]);
                }
                full[0] = anchor;
                ensure!(
                    full[..n].iter().all(|&t| (t as usize) < VOCAB),
                    "bad draft tokens"
                );
                let (keep, sampled) =
                    Self::apply_packet(&raw[..pkt_len], n)?.context("invalid block residual")?;
                self.history.extend_from_slice(&full[..keep]);
                return Ok(Verification {
                    start,
                    history: [0; 2],
                    len: n,
                    block: full,
                    row: 0,
                    greedy: None,
                    committed: Some(keep),
                    sampled: Some(sampled),
                });
            }
            let greedy = if greedy {
                let mut pin = self.pin_out.lock().unwrap();
                unsafe {
                    pin.copy_slice_from_device(0, dtok, n, self.stream.cu_stream())?;
                    pin.copy_slice_from_device(n, self.s.best, n, self.stream.cu_stream())?;
                }
                self.stream.synchronize()?;
                full[..n].copy_from_slice(&pin.as_slice()[..n]);
                let mut ids = [0u32; MAX_ROWS];
                ids[..n].copy_from_slice(&pin.as_slice()[n..2 * n]);
                ensure!(
                    full[..n]
                        .iter()
                        .chain(&ids[..n])
                        .all(|&t| (t as usize) < VOCAB),
                    "bad block logits"
                );
                Some(ids)
            } else {
                self.read_u32s(dtok, &mut full[..n])?;
                ensure!(
                    full[..n].iter().all(|&t| (t as usize) < VOCAB),
                    "bad draft tokens"
                );
                None
            };
            full[0] = anchor;
            self.history.extend_from_slice(&full[..n]);
            return Ok(Verification {
                start,
                history: [0; 2],
                len: n,
                block: full,
                row: 0,
                greedy,
                committed: None,
                sampled: None,
            });
        }
        self.stage_draft(start, anchor, proposal)?;
        self.draft_graph
            .as_ref()
            .context("no draft graph")?
            .launch()?;
        let dtok = self.draft.as_ref().context("no drafter")?.s.tokens;
        let mut block = [0u32; draft::BLOCK];
        self.read_u32s(dtok, &mut block)?;
        block[0] = anchor;
        let mut v = self.verify(&block[..n], greedy)?;
        if let Some(samp) = sampling {
            let pkt_len = 2 * n + 1;
            self.enqueue_block_decide(proposal[0], &samp, n)?;
            let mut raw = [0u32; 2 * MAX_ROWS + 1];
            self.read_u32s(self.s.packet, &mut raw[..pkt_len])?;
            let (keep, sampled) =
                Self::apply_packet(&raw[..pkt_len], n)?.context("invalid block residual")?;
            v.committed = Some(keep);
            v.sampled = Some(sampled);
            self.commit_prefix(v.start, v.history, &v.block[..n], keep)?;
        }
        Ok(v)
    }
    fn has_mtp(&self) -> bool {
        false
    }
    fn select_mtp(&mut self, enabled: bool) -> Result<()> {
        ensure!(!enabled, "{NO_MTP}");
        Ok(())
    }
    fn mtp_propose(&mut self, _: u32, _: usize) -> Result<[u32; 4]> {
        bail!(NO_MTP)
    }

    fn report(&self) {}
}
