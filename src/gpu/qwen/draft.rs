use super::*;
use serde_json::json;

pub(super) const CACHE: usize = 2112 * 512;
pub(super) fn upload(
    d: &FileMap,
    stream: &Arc<CudaStream>,
    weights: &mut HashMap<String, CudaSlice<u8>>,
) -> Result<()> {
    for (key, v) in [
        ("general.architecture", json!("dflash")),
        ("dflash.block_count", json!(5)),
        ("dflash.block_size", json!(8)),
        ("dflash.target_layers", json!([20, 24, 28, 32, 36])),
        ("dflash.conv_kernel_size", json!(2)),
        ("dflash.conv_group_size", json!(16)),
        ("dflash.selector_rank", json!(256)),
        ("dflash.selector_top_k", json!(16)),
        ("dflash.attention.causal", json!(true)),
    ] {
        ensure!(
            d.meta.get(key) == Some(&v),
            "incompatible DFlash2 {key}, expected {v}, got {:?}",
            d.meta.get(key)
        );
    }
    let check = |name: &str, dims: &[usize], kind| -> Result<()> {
        let t = d
            .tensors
            .get(name)
            .with_context(|| format!("missing draft {name}"))?;
        ensure!(
            t.dims == dims && t.kind == kind,
            "wrong draft layout for {name}"
        );
        Ok(())
    };
    for name in ["enc.output_norm.weight", "output_norm.weight"] {
        check(name, &[2048], 0)?;
    }
    for name in ["selector_predecessor.weight", "selector_successor.weight"] {
        check(name, &[256, 248320], 8)?;
    }
    for i in 0..5 {
        for side in ["attn", "ffn"] {
            check(&format!("blk.{i}.{side}_conv_base"), &[2048, 2, 2], 0)?;
            check(&format!("blk.{i}.{side}_norm.weight"), &[2048], 0)?;
        }
        for h in ["k", "q"] {
            check(&format!("blk.{i}.attn_{h}_norm.weight"), &[128], 0)?;
        }
    }
    for (name, t) in &d.tensors {
        let n = t
            .dims
            .iter()
            .try_fold(1usize, |a, &b| a.checked_mul(b))
            .context("draft shape overflow")?;
        ensure!(
            match t.kind {
                0 => n <= t.len / 4,
                8 => n % 32 == 0 && n / 32 <= t.len / 34,
                _ => false,
            },
            "unsupported draft {name}"
        );
        weights.insert(
            format!("df:{name}"),
            stream.memcpy_stod(&d.data[t.offset..t.offset + t.len])?,
        );
    }
    Ok(())
}

impl Plan<'_> {
    fn layer_cache(&self, i: u64) -> u64 {
        self.cache + i * CACHE as u64 * 4
    }

    // Only target features (including the accepted part of a verification
    // batch) survive in the visible prefix of the draft cache.
    pub(super) fn inject(&self) -> Result<()> {
        let s = |i| self.slot(i);
        self.mv("df:fc", s(16), s(5), 10240, 2048)?;
        self.rms_quant(s(5), self.w("df:enc.output_norm.weight"), s(6))?;
        for i in 0..5 {
            self.mv(&format!("df:blk.{i}.attn_k"), s(6), s(7), 2048, 256)?;
            self.mv(&format!("df:blk.{i}.attn_v"), s(6), s(8), 2048, 256)?;
            let kn = self.w(&format!("df:blk.{i}.attn_k_norm.weight"));
            self.run(
                "draft_rope",
                2,
                128,
                &[0, s(7), s(8), 0, kn, self.layer_cache(i), self.input],
            )?;
        }
        Ok(())
    }

    pub(super) fn record_draft(&self, d: &FileMap) -> Result<CudaGraph> {
        self.capture(|| self.enqueue_draft(d))
    }
    fn enqueue_draft(&self, d: &FileMap) -> Result<()> {
        let mask = d
            .meta
            .get("tokenizer.ggml.mask_token_id")
            .and_then(|v| v.as_u64())
            .filter(|v| *v < 248320)
            .context("missing draft mask token")?;
        self.last_quant.set(None);
        let s = |n| self.slot(n);
        self.run(
            "draft_embed",
            8,
            256,
            &[self.w("token_embd.weight"), self.input, mask, s(0)],
        )?;
        for i in 0..5 {
            let w = |key: &str| self.w(&format!("df:blk.{i}.{key}"));
            let mv =
                |key: &str, x, y, n, r| self.mv(&format!("df:blk.{i}.{key}"), s(x), s(y), n, r);
            let cache = self.layer_cache(i);
            for side in ["attn", "ffn"] {
                self.rms_quant(s(0), w(&format!("{side}_norm.weight")), s(1))?;
                mv(&format!("{side}_conv_proj"), 1, 2, 2048, 512)?;
                let base = w(&format!("{side}_conv_base"));
                self.run("draft_conv", 8, 256, &[s(1), s(2), base, s(3), 0])?;
                if side == "attn" {
                    mv("attn_q", 3, 4, 2048, 2048)?;
                    mv("attn_k", 3, 5, 2048, 256)?;
                    mv("attn_v", 3, 6, 2048, 256)?;
                    self.run(
                        "draft_rope",
                        18,
                        128,
                        &[
                            s(4),
                            s(5),
                            s(6),
                            w("attn_q_norm.weight"),
                            w("attn_k_norm.weight"),
                            cache,
                            self.input,
                        ],
                    )?;
                    self.launch(
                        "draft_scores",
                        64,
                        16,
                        128,
                        &[s(4), cache, self.input, s(7)],
                    )?;
                    self.run("draft_values", 16, 128, &[s(7), cache, self.input, s(8)])?;
                    mv("attn_output", 8, 9, 2048, 2048)?;
                } else {
                    mv("ffn_gate", 3, 4, 2048, 6144)?;
                    mv("ffn_up", 3, 5, 2048, 6144)?;
                    self.swiglu_quant(24, s(4), s(5), 6144)?;
                    mv("ffn_down", 4, 9, 6144, 2048)?;
                }
                self.run("draft_conv", 8, 256, &[s(9), s(2), base, s(0), 1])?;
            }
        }
        self.rms_quant(s(0), self.w("df:output_norm.weight"), s(1))?;
        if self.options.draft_mma {
            self.launch_raw(
                if self.packed("output.weight") {
                    "packed_draft_head_mma"
                } else {
                    "draft_head_mma"
                },
                248320 / 64,
                1,
                128,
                &[
                    if self.packed("output.weight") {
                        self.w("df:head_tile")
                    } else {
                        self.w("output.weight")
                    },
                    self.qx,
                    self.qd,
                    self.logits,
                ],
            )?;
        } else {
            self.launch_raw(
                if self.packed("output.weight") {
                    "packed_q8_r4_t7_draft"
                } else {
                    "q8_r4_t7_draft"
                },
                248320u32.div_ceil(16),
                1,
                128,
                &[
                    self.w("output.weight"),
                    self.qx,
                    self.qd,
                    self.logits,
                    2048,
                    248320,
                ],
            )?;
        }
        self.mv("df:selector_hidden", s(1), s(2), 2048, 256)?;
        self.run("draft_top", 256, 256, &[self.logits, s(3), 0])?;
        self.run("draft_top", 1, 256, &[self.logits, s(3), s(4)])?;
        self.run(
            "draft_walk",
            1,
            512,
            &[
                self.logits,
                s(4),
                s(2),
                self.w("df:selector_predecessor.weight"),
                self.w("df:selector_successor.weight"),
                self.input,
                s(9),
                self.w("df:tool_guard"),
            ],
        )?;
        Ok(())
    }
}

impl Engine {
    pub fn has_draft(&self) -> bool {
        self.draft.is_some()
    }
    pub fn can_propose(&self) -> bool {
        self.has_draft() && self.position + 8 <= CONTEXT
    }
    pub fn supports_blocks(&self) -> bool {
        !self.block_accept.is_empty()
    }

    #[cfg(test)]
    pub fn propose(&mut self, anchor: u32) -> Result<[u32; 8]> {
        self.draw_proposal(anchor, &[0.; 9])
    }

    fn draw_proposal(&mut self, anchor: u32, proposal: &[f32; 9]) -> Result<[u32; 8]> {
        ensure!(anchor < 248320 && self.position + 8 <= CONTEXT);
        let mut meta = [0.; 11];
        meta[0] = f32::from_bits(anchor);
        meta[1] = f32::from_bits(self.position as u32);
        meta[2..].copy_from_slice(proposal);
        self.stream.memcpy_htod(&meta[..], &mut self.input)?;
        self.draft
            .as_ref()
            .context("DFlash2 not loaded")?
            .launch()?;
        let mut ids = [0f32; 8];
        self.stream
            .memcpy_dtoh(&self.scratch.slice(9 * 32768..9 * 32768 + 8), &mut ids[..])?;
        self.stream.synchronize()?;
        let ids = ids.map(f32::to_bits);
        ensure!(
            ids[0] == anchor && ids.iter().all(|&i| i < 248320),
            "bad DFlash2 candidate"
        );
        Ok(ids)
    }
}

// One stable set of pinned buffers per graph. The bridge only reads
// model data and fills host memory. CUDA calls are forbidden inside the
// callback. Engine is single-sequence and drains the graph before reuse.
struct Stage {
    ple: Arc<Ple>,
    rows: vmm::PinnedBuf<f32>,
    ids: vmm::PinnedBuf<u32>,
    position: usize,
    history: [u32; 2],
    valid: bool,
}
type Bridge = std::sync::Mutex<Stage>;
pub(super) struct Fused {
    graph: CudaGraph,
    bridge: Arc<Bridge>,
}

unsafe extern "C" fn lookup(user: *mut std::ffi::c_void) {
    let bridge = &*(user.cast::<Bridge>());
    let mut guard = bridge.lock().unwrap_or_else(|e| e.into_inner());
    let b = &mut *guard;
    let filled = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let width = b.rows.len() / STAGING;
        let ids = &b.ids.as_slice()[..width];
        b.ple
            .fill(ids, b.position, b.history, b.rows.as_mut_slice())
            .is_ok()
    }));
    b.valid = matches!(filled, Ok(true));
    // Never pass invalid indices to the following CUDA nodes on error.
    if !b.valid {
        b.rows.as_mut_slice().fill(0.);
    }
}

impl Plan<'_> {
    pub(super) fn record_fused(&self, d: &FileMap, width: u32, ple: Arc<Ple>) -> Result<Fused> {
        ensure!(self.batch == 8 && matches!(width, 2 | 4 | 8));
        let bridge = Arc::new(Bridge::new(Stage {
            ple,
            rows: vmm::PinnedBuf::new(width as usize * STAGING)?,
            ids: vmm::PinnedBuf::new(8)?,
            position: 0,
            history: [0; 2],
            valid: false,
        }));
        let mapped = {
            let stage = bridge.lock().unwrap();
            if stage.ple.directory.is_some() {
                Some(stage.rows.mapped()?)
            } else {
                None
            }
        };
        let graph = self.capture(|| {
            let s = self.stream.cu_stream();
            let mut stage = bridge.lock().unwrap();
            unsafe {
                stage.rows.copy_slice_to_device(0, self.input, 11, s)?;
            }
            self.enqueue_draft(d)?;
            // The CUDA stream orders both DMA nodes around the host lookup.
            // No intermediate Rust wait or re-submission of the target graph.
            unsafe {
                stage.ids.copy_from_device(self.slot(9), s)?;
                let status =
                    sys::cuLaunchHostFunc(s, Some(lookup), Arc::as_ptr(&bridge).cast_mut().cast());
                ensure!(
                    status == sys::CUresult::CUDA_SUCCESS,
                    "host node: {status:?}"
                );
                if mapped.is_none() {
                    stage.rows.copy_slice_to_device(
                        0,
                        self.input + (4 * PLE_OFFSET) as u64,
                        width as usize * PACKED_ROW,
                        s,
                    )?;
                }
            }
            let target = Self {
                batch: width,
                ..self.clone()
            };
            target.enqueue_with_input(false, mapped)?;
            target.enqueue(true)
        })?;
        Ok(Fused { graph, bridge })
    }
}

impl Fused {
    pub(super) fn read(&self, block: &mut [u32]) -> Result<()> {
        let b = self.bridge.lock().unwrap();
        ensure!(b.valid, "DFlash2 embedding lookup failed");
        block.copy_from_slice(&b.ids.as_slice()[..block.len()]);
        Ok(())
    }
}

impl Engine {
    pub fn draft_verify(
        &mut self,
        anchor: u32,
        n: usize,
        greedy: bool,
        unconstrained: bool,
        proposal: &[f32; 9],
        sampling: Option<BlockSample>,
    ) -> Result<Verification> {
        ensure!(anchor < 248320 && self.can_propose() && matches!(n, 2 | 4 | 8));
        // The DFlash2 graph uses the target scratch arenas for its own
        // residuals. Preserve the last committed target row before either path.
        self.save_prior()?;
        if self.fused.is_empty() {
            let b = self.draw_proposal(anchor, proposal)?;
            let mut v = self.verify_from_prior(&b[..n], greedy, unconstrained)?;
            if let Some(s) = sampling {
                self.submit_accept(proposal[0], s.top_p, s.top_k, &s.draws[..n], true)?;
                self.commit_packet(&mut v, true)?;
            }
            return Ok(v);
        }
        let start = self.position;
        self.kv.ensure_tokens(0, start + n)?;
        let graph = &self.fused[n.ilog2() as usize - 1];
        {
            let mut b = graph.bridge.lock().unwrap();
            b.valid = false;
            b.position = start;
            b.history = self.history;
            b.rows.as_mut_slice()[2..11].copy_from_slice(proposal);
            b.rows.as_mut_slice()[..2]
                .copy_from_slice(&[f32::from_bits(anchor), f32::from_bits(start as u32)]);
        }
        graph.graph.launch()?;
        self.position = start + n;
        let result = (|| -> Result<Verification> {
            self.ingest_mtp(n)?;
            if let Some(s) = sampling {
                self.submit_accept(proposal[0], s.top_p, s.top_k, &s.draws[..n], true)?;
                let mut ids = [0; 8];
                self.fused[n.ilog2() as usize - 1].read(&mut ids[..n])?;
                let mut v =
                    self.finish_verify(start, self.history, Some(&ids[..n]), false, false)?;
                self.commit_packet(&mut v, true)?;
                Ok(v)
            } else {
                self.finish_verify(start, self.history, None, greedy, unconstrained)
            }
        })();
        if result.is_err() {
            self.stream.synchronize()?;
        }
        result
    }
}
