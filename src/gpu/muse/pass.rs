// The layer stack for one token (captured as a CUDA graph) or for a batch
// of prompt positions.
use super::{Arg::*, *};

const NORM_THREADS: u32 = 1024;
const PIN_STRIDE: usize = PROP_WORDS + 1 + BATCH;

impl Muse {
    pub(super) fn stage_ids(&mut self, pos: usize, tokens: &[u32]) -> Result<()> {
        ensure!(
            tokens.len() <= BATCH && tokens.iter().all(|&t| (t as usize) < VOCAB),
            "bad token batch"
        );
        let at = self.pin_slot * PIN_STRIDE + PROP_WORDS;
        self.pin_slot = (self.pin_slot + 1) & 7;
        let buf = &mut self.pin_in.as_mut_slice()[at..at + 1 + tokens.len()];
        buf[0] = pos as u32;
        buf[1..].copy_from_slice(tokens);
        unsafe {
            self.pin_in.copy_slice_to_device(
                at,
                self.s.pos,
                1 + tokens.len(),
                self.stream.cu_stream(),
            )
        }
    }
    pub(super) fn stage_draft(&mut self, pos: usize, anchor: u32, proposal: &[f32]) -> Result<()> {
        ensure!(
            (anchor as usize) < VOCAB && proposal.len() <= PROP_WORDS,
            "bad draft anchor"
        );
        let at = self.pin_slot * PIN_STRIDE;
        self.pin_slot = (self.pin_slot + 1) & 7;
        let buf = &mut self.pin_in.as_mut_slice()[at..at + PROP_WORDS + 2];
        buf[..PROP_WORDS].fill(0);
        for (dst, &x) in buf.iter_mut().zip(proposal) {
            *dst = x.to_bits();
        }
        buf[PROP_WORDS] = pos as u32;
        buf[PROP_WORDS + 1] = anchor;
        unsafe {
            self.pin_in.copy_slice_to_device(
                at,
                self.s.prop,
                PROP_WORDS + 2,
                self.stream.cu_stream(),
            )
        }
    }
    pub(super) fn rank_rows(&self, n: usize) -> Result<()> {
        let s = &self.s;
        let (t1, t2) = ((TOP_TILES * TOP_K) as i32, (TOP_MID * TOP_K) as i32);
        self.run(
            "mg_top",
            (TOP_TILES, n),
            256,
            &[
                P(s.logits),
                P(s.params),
                P(0),
                P(s.top_tiles),
                I(VOCAB as i32),
                I(VOCAB as i32),
                I(t1),
            ],
        )?;
        self.run(
            "mg_top",
            (TOP_MID, n),
            256,
            &[
                P(s.logits),
                P(s.params),
                P(s.top_tiles),
                P(s.top_mid),
                I(t1),
                I(t1),
                I(t2),
            ],
        )?;
        self.run(
            "mg_top",
            (1, n),
            256,
            &[
                P(s.logits),
                P(s.params),
                P(s.top_mid),
                P(s.ranked),
                I(t2),
                I(t2),
                I(TOP_K as i32),
            ],
        )
    }
    pub(super) fn embed_gpu(&self, ids: u64, x: u64, n: usize, norm: bool) -> Result<()> {
        let name = if self.embd.kind == Q5K {
            "mg_embed_q5k"
        } else {
            "mg_embed"
        };
        self.run(
            name,
            (n, 1),
            256,
            &[P(ids), P(self.embd.ptr), P(x), I(norm as i32)],
        )
    }

    pub(super) fn record(&self) -> Result<CudaGraph> {
        self.capture(|| self.token_pass())
    }
    pub(super) fn capture(&self, pass: impl FnOnce() -> Result<()>) -> Result<CudaGraph> {
        use cudarc::driver::sys::{
            CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
            CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        };
        self.stream
            .begin_capture(CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        let result = pass();
        let graph = self
            .stream
            .end_capture(CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH);
        result?;
        graph?.context("empty CUDA graph")
    }
    // The layers and head of a block of n positions.
    pub(super) fn block_pass(&self, n: usize) -> Result<()> {
        self.block_pass_from(self.s.ids, n)
    }
    pub(super) fn block_pass_from(&self, ids: u64, n: usize) -> Result<()> {
        self.embed_gpu(ids, self.s.x, n, true)?;
        self.batch_layers(n, self.out_norm)?;
        self.head_quantized(n)?;
        self.inject(n)
    }
    // The layers for n positions, keeping the hidden states the drafter reads.
    fn batch_layers(&self, n: usize, last_norm: u64) -> Result<()> {
        self.norm_quant(self.s.x, self.layers[0].attn_norm, n, EMBD)?;
        for (i, l) in self.layers.iter().enumerate() {
            let next = self.layers.get(i + 1).map_or(last_norm, |nl| nl.attn_norm);
            self.batch_layer(l, n, self.tap_ptr(i), next)?;
        }
        Ok(())
    }
    // Runs the block pass of n positions, from a recorded graph when n is a power of two.
    fn launch_block(&mut self, n: usize) -> Result<()> {
        if !n.is_power_of_two() || n < 2 {
            return self.block_pass(n);
        }
        let slot = n.ilog2() as usize - 1;
        if self.blocks[slot].is_none() {
            self.blocks[slot] = Some(self.capture(|| self.block_pass(n))?);
        }
        self.blocks[slot]
            .as_ref()
            .context("no block graph")?
            .launch()?;
        Ok(())
    }

    pub(super) fn token_pass(&self) -> Result<()> {
        self.embed_gpu(self.s.ids, self.s.x, 1, true)?;
        self.norm_quant(self.s.x, self.layers[0].attn_norm, 1, EMBD)?;
        for (i, l) in self.layers.iter().enumerate() {
            let next = self
                .layers
                .get(i + 1)
                .map_or(self.out_norm, |nl| nl.attn_norm);
            self.token_layer(l, self.tap_ptr(i), next)?;
        }
        self.head_quantized(1)?;
        self.inject(1)
    }

    // Logits and the greedy token of n already-normed/quantized positions.
    fn head_quantized(&self, n: usize) -> Result<()> {
        let s = &self.s;
        if n == 1 {
            self.mv(&self.head, s.logits, false)?;
        } else {
            self.mm(&self.head, s.logits, n, VOCAB)?;
        }
        let total = n * VOCAB;
        self.run(
            "mg_logits",
            (total.div_ceil(256), 1),
            256,
            &[
                P(s.logits),
                P(total as u64),
                F(self.logit_scale),
                F(self.softcap),
            ],
        )?;
        self.run(
            "mg_argmax",
            (n, 1),
            1024,
            &[P(s.logits), I(VOCAB as i32), P(s.best)],
        )
    }

    fn norm_quant(&self, x: u64, w: u64, n: usize, cols: usize) -> Result<()> {
        let s = &self.s;
        self.run(
            "mg_norm_quant",
            (n, 1),
            NORM_THREADS,
            &[P(x), P(w), P(s.qx), P(s.qd), I(cols as i32), F(EPS)],
        )
    }
    pub(super) fn quant(&self, x: u64, n: usize, cols: usize) -> Result<()> {
        let s = &self.s;
        self.run(
            "mg_quant",
            ((cols / 32).div_ceil(8), n),
            256,
            &[P(x), P(s.qx), P(s.qd), I(cols as i32)],
        )
    }
    fn post_norm(&self, pw: u64, tap: u64, nw: u64, n: usize) -> Result<()> {
        let s = &self.s;
        self.run(
            "mg_post_norm",
            (n, 1),
            NORM_THREADS,
            &[
                P(s.y),
                P(pw),
                P(s.x),
                P(tap),
                P(nw),
                P(s.qx),
                P(s.qd),
                I(EMBD as i32),
                F(EPS),
            ],
        )
    }
    fn kind(m: &Mat) -> &'static str {
        match m.kind {
            NVFP4 => "f4",
            Q6K => "q6k",
            Q5K => "q5k",
            _ => "q4k",
        }
    }
    // y = W x for one position, from the quantized activations.
    fn mv(&self, m: &Mat, y: u64, add: bool) -> Result<()> {
        let s = &self.s;
        if m.kind == Q6K && m.rows <= 256 && !add {
            return self.run(
                "mg_mv4_q6k",
                (m.rows, 1),
                128,
                &[P(m.ptr), P(s.qx), P(s.qd), P(y), I(m.cols as i32)],
            );
        }
        let name = format!("mg_mv_{}", Self::kind(m));
        self.run(
            self.static_name(&name)?,
            (m.rows.div_ceil(4), 1),
            128,
            &[
                P(m.ptr),
                P(s.qx),
                P(s.qd),
                P(y),
                I(m.cols as i32),
                I(m.rows as i32),
                I(add as i32),
            ],
        )
    }
    // y[p * stride + r] = W x_p for n positions.
    pub(super) fn mm(&self, m: &Mat, y: u64, n: usize, stride: usize) -> Result<()> {
        self.mm_act(m, (self.s.qx, self.s.qd), y, n, stride)
    }
    pub(super) fn mm_act(
        &self,
        m: &Mat,
        act: (u64, u64),
        y: u64,
        n: usize,
        stride: usize,
    ) -> Result<()> {
        if n <= 4 && m.kind != NVFP4 && m.rows >= 512 {
            let name = match m.kind {
                Q6K => "mg_mvn_q6k",
                Q5K => "mg_mvn_q5k",
                _ => "mg_mvn_q4k",
            };
            return self.run(
                name,
                (m.rows.div_ceil(4), 1),
                128,
                &[
                    P(m.ptr),
                    P(act.0),
                    P(act.1),
                    P(y),
                    I(m.cols as i32),
                    I(m.rows as i32),
                    I(n as i32),
                    I(stride as i32),
                ],
            );
        }
        let shape = mm_shape(m.kind, m.rows, m.cols, n);
        let mid = if shape.wide {
            "128_"
        } else if n <= 16 {
            "16_"
        } else if n <= 32 && m.kind != NVFP4 {
            "32_"
        } else {
            "_"
        };
        let name = format!("mg_mm{mid}{}", Self::kind(m));
        if shape.grid.2 > 1 {
            let bytes = 4 * ((n - 1) * stride + m.rows);
            unsafe {
                cudarc::driver::result::memset_d8_async(y, 0, bytes, self.stream.cu_stream())
            }?;
        }
        let mut args = vec![
            P(m.ptr),
            P(act.0),
            P(act.1),
            P(y),
            I(m.cols as i32),
            I(m.rows as i32),
            I(n as i32),
            I(stride as i32),
        ];
        if m.kind == NVFP4 {
            args.push(F(m.scale));
        }
        self.run_smem(
            self.static_name(&name)?,
            shape.grid,
            shape.threads,
            shape.smem,
            &args,
        )
    }
    fn static_name(&self, name: &str) -> Result<&'static str> {
        self.funcs
            .keys()
            .find(|k| **k == name)
            .copied()
            .with_context(|| format!("kernel {name}"))
    }

    // Normed q, k and the cache entries of n positions.
    fn qkv(&self, l: &Layer, n: usize) -> Result<()> {
        let s = &self.s;
        let (vp, vs) = if l.v.is_some() {
            (s.v, KV)
        } else {
            (s.qkg + (QKG * 4) as u64, l.qkg.rows)
        };
        self.run(
            "mg_qkv",
            (n, HEADS + 2 * KV_HEADS),
            32,
            &[
                P(s.qkg),
                P(vp),
                P(l.q_norm),
                P(l.k_norm),
                P(s.q),
                P(l.keys),
                P(l.values),
                P(s.pos),
                I(l.local as i32),
                I(l.local as i32),
                F(self.rope_base),
                I(l.qkg.rows as i32),
                I(vs as i32),
            ],
        )
    }
    fn window(l: &Layer) -> i32 {
        if l.local {
            WINDOW as i32
        } else {
            0
        }
    }

    fn token_layer(&self, l: &Layer, tap: u64, next_norm: u64) -> Result<()> {
        let s = &self.s;
        self.mv(&l.qkg, s.qkg, false)?;
        if let Some(v) = &l.v {
            self.mv(v, s.v, false)?;
        }
        self.qkv(l, 1)?;
        self.attention(l, 1)?;
        self.mv(&l.out, s.y, false)?;
        self.post_norm(l.post_attn, 0, l.ffn_norm, 1)?;
        let glu = format!("mg_glu_{}", Self::kind(&l.gate));
        self.run(
            self.static_name(&glu)?,
            (FF.div_ceil(4), 1),
            128,
            &[
                P(l.gate.ptr),
                P(l.up.ptr),
                P(s.qx),
                P(s.qd),
                P(s.g),
                I(EMBD as i32),
                I(FF as i32),
            ],
        )?;
        self.quant(s.g, 1, FF)?;
        self.mv(&l.down, s.y, false)?;
        self.post_norm(l.post_ffn, tap, next_norm, 1)
    }

    // Gated attention of n positions from s.pos on. When n <= MAX_ROWS,
    // mg_attn_merge quantizes directly into (s.qx, s.qd); prompt batches
    // write s.att and quantize it.
    fn attention(&self, l: &Layer, n: usize) -> Result<()> {
        let s = &self.s;
        let (window, ring, qkg_s) = (Self::window(l), l.local as i32, l.qkg.rows as i32);
        if n > MAX_ROWS {
            self.run(
                "mg_attn_prompt",
                (n.div_ceil(8), KV_HEADS),
                256,
                &[
                    P(s.q),
                    P(l.keys),
                    P(l.values),
                    P(s.qkg),
                    P(s.att),
                    P(s.pos),
                    I(n as i32),
                    I(window),
                    I(ring),
                    I(qkg_s),
                ],
            )?;
            return self.quant(s.att, n, Q);
        }
        self.run_smem(
            "mg_attn_split",
            (SPLITS / n, KV_HEADS, n),
            128,
            0,
            &[
                P(s.q),
                P(l.keys),
                P(l.values),
                P(s.part),
                P(s.ml),
                P(s.pos),
                I(window),
                I(ring),
            ],
        )?;
        self.run(
            "mg_attn_merge",
            (HEADS, n),
            HEAD_DIM as u32,
            &[
                P(s.part),
                P(s.ml),
                P(s.qkg),
                P(s.att),
                P(s.qx),
                P(s.qd),
                P(s.pos),
                I(window),
                I(qkg_s),
            ],
        )
    }

    // One layer for n positions starting at s.pos (s.qx/qd holds attn_norm(s.x)).
    fn batch_layer(&self, l: &Layer, n: usize, tap: u64, next_norm: u64) -> Result<()> {
        let s = &self.s;
        self.mm(&l.qkg, s.qkg, n, l.qkg.rows)?;
        if let Some(v) = &l.v {
            self.mm(v, s.v, n, KV)?;
        }
        self.qkv(l, n)?;
        self.attention(l, n)?;
        self.mm(&l.out, s.y, n, EMBD)?;
        self.post_norm(l.post_attn, 0, l.ffn_norm, n)?;
        if n <= 4 {
            let glu = match l.gate.kind {
                Q6K => "mg_glu_n_q6k",
                Q5K => "mg_glu_n_q5k",
                _ => "mg_glu_n_q4k",
            };
            self.run(
                glu,
                (FF.div_ceil(4), 1),
                128,
                &[
                    P(l.gate.ptr),
                    P(l.up.ptr),
                    P(s.qx),
                    P(s.qd),
                    P(s.g),
                    I(EMBD as i32),
                    I(FF as i32),
                    I(n as i32),
                ],
            )?;
            self.quant(s.g, n, FF)?;
            self.mm(&l.down, s.y, n, EMBD)?;
        } else {
            let (glu, threads, r2) = match (n <= 16, n <= MAX_ROWS, l.gate.kind) {
                (true, _, Q6K) => ("mg_mm16_glu_q6k", 128, 32),
                (true, _, Q5K) => ("mg_mm16_glu_q5k", 128, 32),
                (true, _, _) => ("mg_mm16_glu_q4k", 128, 32),
                (false, true, Q6K) => ("mg_mm32_glu_q6k", 128, 32),
                (false, true, Q5K) => ("mg_mm32_glu_q5k", 128, 32),
                (false, true, _) => ("mg_mm32_glu_q4k", 128, 32),
                (_, _, Q6K) => ("mg_mm_glu_q6k", 256, 32),
                (_, _, Q5K) => ("mg_mm_glu_q5k", 256, 32),
                (_, _, _) => ("mg_mm_glu_q4k", 256, 64),
            };
            let units = match l.gate.kind {
                Q6K => 15,
                Q5K => 11,
                _ => 9,
            };
            let room = 8 * n.min(64).div_ceil(8);
            let smem =
                (2 * (2 * r2 * units * 16 + room * 352)).max(n.min(64) * 2 * (r2 + 1) * 4) as u32;
            self.run_smem(
                glu,
                (FF / r2, n.div_ceil(64), 1),
                threads,
                smem,
                &[
                    P(l.gate.ptr),
                    P(l.up.ptr),
                    P(s.qx),
                    P(s.qd),
                    P(s.qx2),
                    P(s.qd2),
                    I(EMBD as i32),
                    I(FF as i32),
                    I(n as i32),
                ],
            )?;
            self.mm_act(&l.down, (s.qx2, s.qd2), s.y, n, EMBD)?;
        }
        self.post_norm(l.post_ffn, tap, next_norm, n)
    }

    // Prompt positions from history.len() on, in batches; logits of the last.
    pub(super) fn read_prompt(
        &mut self,
        ids: &[u32],
        mut progress: impl FnMut(&mut Self) -> Result<()>,
    ) -> Result<()> {
        let end = self.history.len() + ids.len();
        for (i, chunk) in ids.chunks(BATCH).enumerate() {
            let pos = self.history.len();
            ensure!(pos + chunk.len() <= self.context, "context is full");
            self.stage_ids(pos, chunk)?;
            self.embed_gpu(self.s.ids, self.s.x, chunk.len(), true)?;
            self.batch_layers(chunk.len(), 0)?;
            // Drafts see only the last WINDOW positions.
            if pos + chunk.len() + WINDOW + MAX_ROWS > end {
                self.inject(chunk.len())?;
            }
            self.history.extend_from_slice(chunk);
            if i & 3 == 3 {
                self.stream.synchronize()?;
            }
            if let Err(e) = progress(self) {
                let _ = self.stream.synchronize();
                return Err(e);
            }
        }
        let last = (ids.len() - 1) % BATCH;
        self.norm_quant(self.s.x + (last * EMBD * 4) as u64, self.out_norm, 1, EMBD)?;
        self.head_quantized(1)?;
        self.stream.synchronize()?;
        Ok(())
    }

    // Reads a block of positions and keeps the logits of every row.
    pub(super) fn read_block(&mut self, block: &[u32]) -> Result<()> {
        let pos = self.history.len();
        ensure!(
            (1..=MAX_ROWS).contains(&block.len()) && pos + block.len() <= self.context,
            "block does not fit"
        );
        self.stage_ids(pos, block)?;
        self.launch_block(block.len())?;
        self.history.extend_from_slice(block);
        Ok(())
    }

    pub(super) fn forward(&mut self, token: u32) -> Result<()> {
        let pos = self.history.len();
        ensure!(pos < self.context, "context is full");
        self.stage_ids(pos, &[token])?;
        self.graph.as_ref().context("no graph")?.launch()?;
        self.history.push(token);
        Ok(())
    }
}
