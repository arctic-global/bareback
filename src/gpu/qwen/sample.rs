use super::*;

const VOCAB: usize = 248320;
pub(super) const PARAMS: usize = 3 + VOCAB / 32;
pub(super) struct Selector {
    graph: CudaGraph,
    scalar: Option<CudaGraph>,
    unmasked: Option<(usize, usize)>,
    extra: [CudaGraph; 3],
    graph8: CudaGraph,
    graph32: CudaGraph,
    pub(super) params: CudaSlice<u32>,
    upload: vmm::PinnedBuf<u32>,
    packet: vmm::PinnedBuf<f32>,
}

impl Plan<'_> {
    pub(super) fn enqueue_ranks(&self, p: u64) -> Result<()> {
        let s = |i| self.slot(i);
        self.run(
            "sample_top",
            256,
            256,
            &[self.logits, p, 0, s(10), VOCAB as u64],
        )?;
        self.run(
            "sample_top",
            8,
            256,
            &[self.logits, p, s(10), s(11), 256 * 32],
        )?;
        self.run(
            "sample_top",
            1,
            256,
            &[self.logits, p, s(11), s(12), 8 * 32],
        )?;

        Ok(())
    }
    // The output head has finished using these scratch slots. The recurrent
    // checkpoints and all verification rows of logits remain intact during selection.
    pub(super) fn record_selector(&self) -> Result<Selector> {
        use cudarc::driver::sys::{
            CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
            CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        };
        let params = self.stream.alloc_zeros::<u32>(PARAMS)?;
        let p = addr(&params, self.stream);
        self.stream.synchronize()?;
        let capture = |batch, scalar: bool| -> Result<CudaGraph> {
            let plan = Self {
                batch,
                ..self.clone()
            };
            self.stream
                .begin_capture(CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            let s = |i| self.slot(i);
            // Scalar top-k does not consume the greedy argmax. Capture
            // projection and ranking together without launching best twice.
            plan.with_read_ahead(|| {
                if scalar {
                    plan.mixer("output_hc", true)?;
                    plan.mv("output", s(4), plan.logits, WIDTH, VOCAB)?;
                }
                plan.enqueue_ranks(p)
            })?;
            let graph = self
                .stream
                .end_capture(CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)?
                .context("missing sampling graph")?;
            Ok(graph)
        };
        Ok(Selector {
            graph: capture(1, false)?,
            extra: [capture(2, false)?, capture(4, false)?, capture(16, false)?],
            graph8: capture(8, false)?,
            graph32: capture(32, false)?,
            scalar: self
                .options
                .fast_sample
                .then(|| capture(1, true))
                .transpose()?,
            unmasked: None,
            upload: vmm::PinnedBuf::new(PARAMS)?,
            packet: vmm::PinnedBuf::new(65)?,
            params,
        })
    }
}

impl Selector {
    // One sequence, one ordered stream. The next selection is submitted
    // only after the previous result has been consumed.
    fn send(&self, stream: &Arc<CudaStream>, n: usize) -> Result<()> {
        unsafe {
            self.upload.copy_slice_to_device(
                0,
                self.params.device_ptr(stream).0,
                n,
                stream.cu_stream(),
            )
        }
    }

    // Every launch reads the same parameter buffer on the same stream.
    // A parser mask always invalidates the unmasked (row,k) cache.
    fn configure(
        &mut self,
        stream: &Arc<CudaStream>,
        row: usize,
        k: usize,
        mask: Option<&[u32]>,
    ) -> Result<()> {
        let cached = self.scalar.is_some() && mask.is_none();
        if cached && self.unmasked == Some((row, k)) {
            return Ok(());
        }
        self.unmasked = None;
        let header = [row as u32, k as u32, u32::from(mask.is_some())];
        let data = self.upload.as_mut_slice();
        data[..3].copy_from_slice(&header);
        if let Some(bits) = mask {
            data[3..].copy_from_slice(&bits[..VOCAB / 32]);
            self.send(stream, PARAMS)?;
        } else {
            self.send(stream, 3)?;
            if cached {
                self.unmasked = Some((row, k));
            }
        }
        Ok(())
    }
}

impl Engine {
    // Preview uniforms using a private copy. The request consumes its
    // live RNG only when a target token is delivered, including bonuses.
    pub fn sample_verify(
        &mut self,
        v: &mut Verification,
        rng: &fastrand::Rng,
        temp: f32,
        p: f32,
        k: usize,
    ) -> Result<Option<(u32, f32)>> {
        if self.sample_accept.is_empty() || k > 32 {
            return Ok(None);
        }
        if v.row == 0 && v.sampled.is_none() {
            let mut preview = fastrand::Rng::with_seed(rng.get_seed());
            let mut draws = [0.; 32];
            for x in &mut draws[..v.len] {
                *x = preview.f32();
            }
            self.submit_accept(temp, p, k, &draws[..v.len], false)?;
            self.commit_packet(v, false)?;
        }
        Ok(v.sampled.as_ref().map(|ids| ids[v.row]))
    }

    // Queue the verifier, sampler, prefix rollback and pinned result download
    // in stream order. Block sampling never needs the proposal ids on the
    // host before the acceptance decision.
    pub(super) fn submit_accept(
        &mut self,
        temp: f32,
        p: f32,
        k: usize,
        draws: &[f32],
        block: bool,
    ) -> Result<()> {
        let n = draws.len();
        let params = self.selector.upload.as_mut_slice();
        params[..5].copy_from_slice(&[0, k as u32, 0, temp.to_bits(), p.to_bits()]);
        for (dst, draw) in params[5..].iter_mut().zip(draws) {
            *dst = draw.to_bits();
        }
        self.selector.unmasked = None;
        self.selector.send(&self.stream, n + 5)?;
        let graphs = if block {
            &self.block_accept
        } else {
            &self.sample_accept
        };
        graphs[n.ilog2() as usize - 1].launch()?;
        unsafe {
            self.selector.packet.copy_from_device(
                addr(&self.scratch, &self.stream) + 9 * SLOT,
                self.stream.cu_stream(),
            )?;
        }
        self.stream.synchronize()?;
        Ok(())
    }

    pub(super) fn commit_packet(&mut self, v: &mut Verification, block: bool) -> Result<()> {
        let packet = self.selector.packet.as_slice();
        let n = v.len;
        if packet[n] < 0. {
            ensure!(!block, "invalid block residual");
            return Ok(());
        }
        let keep = packet[n] as usize;
        ensure!((1..=n).contains(&keep), "invalid sampled prefix");
        v.sampled = Some(std::array::from_fn(|i| {
            if i < n {
                (packet[i] as u32, packet[n + 1 + i])
            } else {
                (0, 0.)
            }
        }));
        v.committed = Some(keep);
        self.commit_history(v.start, v.history, &v.block[..keep]);
        Ok(())
    }

    pub fn fast_sample(&self) -> bool {
        self.selector.scalar.is_some()
    }

    // None requests a new scalar head. A row index selects target logits from
    // a pending verification block without recomputing the head.
    pub fn candidates(
        &mut self,
        row: Option<usize>,
        mask: Option<&[u32]>,
        k: usize,
    ) -> Result<Vec<(usize, f32)>> {
        let index = row.unwrap_or_default();
        ensure!(index < 32 && (1..=VOCAB).contains(&k));
        ensure!(
            mask.is_none_or(|m| m.len() >= VOCAB / 32),
            "short token mask"
        );
        let fused = row.is_none() && k <= 32 && self.fast_sample();
        if row.is_none() && !fused {
            self.head.launch()?;
        }
        if k > 32 {
            let logits = self
                .stream
                .memcpy_dtov(&self.logits.slice(index * VOCAB..(index + 1) * VOCAB))?;
            self.stream.synchronize()?;
            return cpu_candidates(logits, mask, k);
        }
        self.selector.configure(&self.stream, index, k, mask)?;
        if fused {
            self.selector.scalar.as_ref().unwrap().launch()?;
        } else {
            self.selector.graph.launch()?;
        }
        let mut packed = [0f32; 64];
        let start = 12 * 32768;
        self.stream.memcpy_dtoh(
            &self.scratch.slice(start..start + 2 * k),
            &mut packed[..2 * k],
        )?;
        self.stream.synchronize()?;
        unpack(&packed[..2 * k])
    }
    // Only unmasked rows can be ranked ahead of the grammar. The CPU still
    // consumes exactly one random draw per selected target token.
    pub fn rank_block(&mut self, len: usize, k: usize) -> Result<Vec<Vec<(usize, f32)>>> {
        ensure!(matches!(len, 2 | 4 | 8 | 16 | 32) && (1..=32).contains(&k));
        self.selector.configure(&self.stream, 0, k, None)?;
        match len {
            2 => &self.selector.extra[0],
            4 => &self.selector.extra[1],
            8 => &self.selector.graph8,
            16 => &self.selector.extra[2],
            _ => &self.selector.graph32,
        }
        .launch()?;
        let mut packed = [0f32; 32 * 64];
        let start = 12 * 32768;
        self.stream.memcpy_dtoh(
            &self.scratch.slice(start..start + len * 64),
            &mut packed[..len * 64],
        )?;
        self.stream.synchronize()?;
        packed[..len * 64]
            .as_chunks::<64>()
            .0
            .iter()
            .map(|r| unpack(&r[..2 * k]))
            .collect()
    }
}

fn unpack(packed: &[f32]) -> Result<Vec<(usize, f32)>> {
    let mut out = Vec::with_capacity(packed.len() / 2);
    for &[id, key] in packed.as_chunks::<2>().0 {
        let key = key.to_bits();
        if key == 0 {
            break;
        }
        let value = f32::from_bits(key ^ if key >> 31 == 1 { 0x80000000 } else { u32::MAX });
        ensure!(
            value.is_finite() && (id.to_bits() as usize) < VOCAB,
            "invalid sampling logits"
        );
        out.push((id.to_bits() as usize, value));
    }
    ensure!(!out.is_empty(), "no valid continuation");
    Ok(out)
}
#[cfg(test)]
pub(super) fn check_sampling(m: &mut Engine, logits: &[f32]) -> Result<()> {
    let mut mask = vec![0u32; VOCAB / 32];
    for i in [0, 31, 32, 3600, VOCAB - 1] {
        mask[i / 32] |= 1 << (i % 32);
    }
    for k in [1, 7, 20, 32, 33] {
        for bits in [None, Some(mask.as_slice())] {
            assert_eq!(
                m.candidates(None, bits, k)?,
                cpu_candidates(logits.to_vec(), bits, k)?
            );
        }
    }
    mask.fill(0);
    assert!(m.candidates(None, Some(&mask), 20).is_err());
    Ok(())
}
