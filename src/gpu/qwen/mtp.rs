use super::*;

pub(super) struct Native {
    pub active: bool,
    pub row: usize,
    ingest: Vec<CudaGraph>,
    draft: [CudaGraph; 2],
    control: CudaSlice<u32>,
    prev: CudaSlice<f32>,
    host: vmm::PinnedBuf<u32>,
}

pub(super) fn buffers(
    stream: &Arc<CudaStream>,
    weights: &mut HashMap<String, CudaSlice<u8>>,
    max_batch: usize,
) -> Result<()> {
    for (name, len) in [
        ("mtp:kv", KV * 2),
        ("mtp:index", INDEX * 4),
        ("mtp:raw", CONTEXT * 128 * 4),
        ("mtp:meta", max_batch * 2050 * 4),
    ] {
        weights.insert(name.into(), stream.alloc_zeros(len)?);
    }
    Ok(())
}

impl Plan<'_> {
    // bareback's first 8192 arena values are the target residuals. The
    // draft uses the unused tail of that slot and private KV/index arrays.
    fn native_layer(&self, source: u64, prior: u64, tokens: u64, ingest: bool) -> Result<()> {
        let s = |i| self.slot(i);
        let key = |name: &str| format!("blk.40.{name}");
        let w = |name: &str| self.w(&format!("blk.40.{name}.weight"));
        let mv = |name: &str, x, y, n, r| self.mv(&key(name), s(x), s(y), n, r);
        let kv = self.w("mtp:kv");
        let raw = self.w("mtp:raw");
        let pool = self.w("mtp:index");
        self.run(
            "mtp_prepare",
            2,
            256,
            &[
                tokens,
                source,
                prior,
                self.w("token_embd.weight"),
                w("nextn.enorm"),
                w("nextn.hnorm"),
                self.qx,
                self.qd,
                self.input,
                ingest as u64,
            ],
        )?;
        self.run(
            "mtp_eh",
            512,
            128,
            &[w("nextn.eh_proj"), self.qx, self.qd, s(0)],
        )?;
        self.mixer("blk.40.hc_attn", false)?;
        if !ingest {
            mv("indexer.q_proj", 4, 9, 2048, 512)?;
        }
        mv("indexer.k_proj", 4, 10, 2048, 128)?;
        self.run("mtp_key", 1, 128, &[s(10), raw, self.input])?;
        self.run(
            "mtp_index",
            if ingest { 1 } else { 5 },
            128,
            &[
                s(9),
                raw,
                w("indexer.q_norm"),
                w("indexer.k_norm"),
                pool,
                self.input,
                ingest as u64,
            ],
        )?;
        if !ingest {
            self.run("index_scores", 256, 128, &[s(9), pool, s(14), self.input])?;
            self.run("choose_groups", 1, 512, &[s(14), s(11), self.input])?;
            mv("attn_q", 4, 5, 2048, 8192)?;
        }
        mv("attn_k", 4, 6, 2048, 512)?;
        mv("attn_v", 4, 7, 2048, 512)?;
        self.run(
            "rope",
            18,
            256,
            &[
                if ingest { 0 } else { s(5) },
                s(6),
                s(7),
                w("attn_q_norm"),
                w("attn_k_norm"),
                kv,
                self.input,
            ],
        )?;
        if ingest {
            return Ok(());
        }
        self.attend(kv)?;
        mv("attn_output", 10, 8, 4096, 2048)?;
        self.scatter_into_mixer(8, "blk.40.hc_ffn")?;
        self.launch_raw(
            "router_shared",
            385,
            1,
            128,
            &[
                w("ffn_gate_inp"),
                w("ffn_gate_inp_shexp"),
                s(4),
                s(5),
                w("ffn_gate_shexp"),
                w("ffn_up_shexp"),
                self.qx,
                self.qd,
                s(15) + 4096 * 4,
                1,
            ],
        )?;
        self.launch_raw("route_warp", 1, 1, 32, &[s(5), s(12), s(13)])?;
        self.small_experts(40)?;
        self.run("combine", 8, 256, &[s(8), s(13), s(9), s(5), s(10)])?;
        self.run("scatter", 32, 256, &[s(0), s(10), s(2)])?;
        self.mixer("blk.40.nextn.hc_head", true)?;
        self.mv("output", s(4), self.logits, 2048, 248320)?;
        self.run("best", 256, 256, &[self.logits, s(8), 0])?;
        self.run("best", 1, 256, &[self.logits, s(8), s(9)])?;
        self.run("mtp_next", 1, 1, &[s(9), tokens])
    }
    pub(super) fn record_native(&self, max_batch: usize) -> Result<Native> {
        let prev = self.stream.alloc_zeros::<f32>(8192)?;
        let control = self.stream.alloc_zeros::<u32>(8)?;
        let prior = addr(&prev, self.stream);
        let packet = addr(&control, self.stream);
        let mut plan = Self {
            scratch: self.scratch + 8192 * 4,
            input: self.w("mtp:meta"),
            aux: None,
            slots: None,
            last_quant: std::cell::Cell::new(None),
            ..self.clone()
        };
        self.stream.synchronize()?;
        let mut ingest = Vec::new();
        for exponent in 0..=max_batch.ilog2() {
            plan.batch = 1 << exponent;
            ingest.push(plan.capture(|| plan.native_layer(self.scratch, prior, self.input, true))?);
        }
        plan.batch = 1;
        let record = |count: u64| {
            plan.capture(|| {
                for i in 0..count {
                    plan.native_layer(
                        if i == 0 { prior } else { plan.scratch },
                        prior,
                        packet + 8 * i,
                        false,
                    )?;
                }
                Ok(())
            })
        };
        Ok(Native {
            ingest,
            prev,
            control,
            draft: [record(1)?, record(3)?],
            row: 0,
            active: false,
            host: vmm::PinnedBuf::new(8)?,
        })
    }
}

impl Engine {
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    pub fn select_mtp(&mut self, enabled: bool) -> Result<()> {
        ensure!(
            !enabled || self.has_mtp(),
            "start with --mtp or --spec draft-mtp"
        );
        if let Some(m) = &mut self.mtp {
            if m.active != enabled {
                // Only MTP prompts have a corresponding shifted KV history.
                self.prefixes.clear();
                m.active = enabled;
            }
        }
        Ok(())
    }

    pub(super) fn save_prior(&mut self) -> Result<()> {
        if let Some(m) = self.mtp.as_mut().filter(|m| m.active) {
            let off = m.row * ARENA;
            self.stream
                .memcpy_dtod(&self.scratch.slice(off..off + 8192), &mut m.prev)?;
        }
        Ok(())
    }

    pub(super) fn ingest_mtp(&mut self, n: usize) -> Result<()> {
        if let Some(m) = self.mtp.as_mut().filter(|m| m.active) {
            m.ingest[n.ilog2() as usize].launch()?;
            m.row = n - 1;
        }
        Ok(())
    }

    pub fn mtp_propose(&mut self, anchor: u32, n: usize) -> Result<[u32; 4]> {
        ensure!(
            self.position > 0
                && self.position + n <= CONTEXT
                && matches!(n, 2 | 4)
                && anchor < 248320
        );
        self.save_prior()?;
        let m = self
            .mtp
            .as_mut()
            .filter(|m| m.active)
            .context("MTP unavailable")?;
        m.host.as_mut_slice()[..2].copy_from_slice(&[anchor, (self.position - 1) as u32]);
        unsafe {
            m.host.copy_slice_to_device(
                0,
                addr(&m.control, &self.stream),
                2,
                self.stream.cu_stream(),
            )?;
        }
        m.draft[usize::from(n == 4)].launch()?;
        unsafe {
            m.host
                .copy_from_device(addr(&m.control, &self.stream), self.stream.cu_stream())?;
        }
        self.stream.synchronize()?;
        let ids = std::array::from_fn(|i| m.host.as_slice()[2 * i]);
        ensure!(ids[0] == anchor && ids[..n].iter().all(|&i| i < 248320));
        Ok(ids)
    }
}

// Rendering the same target text alone cannot catch a broken proposer.
// Compare the shifted MTP history itself after padded prefill and rejection.
#[test]
#[ignore = "requires local BAREBACK_TEST_MODEL with native MTP and GPU"]
fn mtp_rollback() -> Result<()> {
    let path = std::env::var("BAREBACK_TEST_MODEL")?;
    let weights = FileMap::open(&path)?;
    let table = FileMap::open(path.replace("-00001-of-", "-00002-of-"))?;
    let external = std::env::var("BAREBACK_TEST_DRAFT")
        .ok()
        .map(FileMap::open)
        .transpose()?;
    super::warm_table(&table);
    let mut m = Engine::load_with_mtp(&weights, table, external.as_ref(), true)?;
    m.select_mtp(true)?;
    let prefix: Vec<_> = (0..2048).map(|i| (i * 6311 + 47) % 210000).collect();
    let history = |m: &Engine| -> Result<Vec<u8>> {
        let rows = m.position - 1;
        let mut out = Vec::new();
        for (key, size) in [
            ("mtp:kv", rows * 2048),
            ("mtp:raw", rows * 512),
            ("mtp:index", (1 + rows / 4) * 512),
        ] {
            out.extend(m.stream.memcpy_dtov(&m._weights[key].slice(..size))?);
        }
        m.stream.synchronize()?;
        Ok(out)
    };
    let tail = [31, 38, 27, 14, 45, 334, 601, 924, 1204, 14, 199];
    m.begin_prompt(&prefix, true, |_| Ok(()))?;
    for &token in &tail {
        m.step(token)?;
    }
    let expected = history(&m)?;
    let draft = m.mtp_propose(37, 4)?;
    for keep in 1..=4 {
        m.begin_prompt(&prefix, true, |_| Ok(()))?;
        let split = tail.len() - keep;
        m.prompt(&tail[..split], |_| Ok(()))?;
        let mut block = [888; 4];
        block[..keep].copy_from_slice(&tail[split..]);
        let mut v = m.verify_sized(&block, false, false)?;
        for &id in &block[1..keep] {
            ensure!(v.accept(id, &mut m)?);
        }
        ensure!(!v.accept(37, &mut m)?);
        ensure!(m.position == prefix.len() + tail.len());
        let actual = history(&m)?;
        if let Some(i) = expected.iter().zip(&actual).position(|(a, b)| a != b) {
            anyhow::bail!("MTP cache differs at byte {i} after keeping {keep} rows");
        }
        ensure!(m.mtp_propose(37, 2)?[..2] == draft[..2]);
        ensure!(m.mtp_propose(37, 4)? == draft);
    }
    // Exercise the two DFlash2 paths immediately after a nonzero accepted
    // row. Either path would overwrite the hidden predecessor if it were
    // saved after the draft. Compare both drafts against a scalar replay.
    if m.has_draft() {
        for fused in [true, false] {
            if !fused {
                m.fused.clear();
            }
            for keep in [1, 3, 8] {
                m.begin_prompt(&prefix, true, |_| Ok(()))?;
                let mut prior = m.verify_block([41, 42, 43, 44], false)?;
                ensure!(prior.accept(42, &mut m)? && !prior.accept(37, &mut m)?);
                let mut v = m.draft_verify(37, 8, false, false, &[0.; 9], None)?;
                let ids = v.block;
                for &id in &ids[1..keep] {
                    ensure!(v.accept(id, &mut m)?);
                }
                let correction = (ids[keep % 8] + 1) % 248320;
                ensure!(!v.accept(correction, &mut m)?);
                let actual = history(&m)?;
                let native = m.mtp_propose(correction, 4)?;
                let flash = m.propose(correction)?;
                m.begin_prompt(&prefix, true, |_| Ok(()))?;
                for id in [41, 42].into_iter().chain(ids[..keep].iter().copied()) {
                    m.step(id)?;
                }
                ensure!(
                    actual == history(&m)?,
                    "MTP history after DFlash2, fused={fused}, keep={keep}"
                );
                ensure!(
                    native == m.mtp_propose(correction, 4)?,
                    "MTP proposals after DFlash2 differ"
                );
                ensure!(
                    flash == m.propose(correction)?,
                    "DFlash2 proposals after rollback differ"
                );
            }
        }
    }
    Ok(())
}
