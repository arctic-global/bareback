// One token through the layer stack.
use super::{Arg::*, *};

const CHANNELS: usize = 16896;
// Blocks of 8 warps that score the indexed positions in a grid-stride loop.
const INDEX_BLOCKS: usize = 1024;
// Rows per block of the expert kernels: 8 warps of NC_ROWS (4) rows.
const EXPERT_BLOCK_ROWS: usize = 32;

impl Nemo {
    pub(super) fn forward(&mut self, token: u32) -> Result<()> {
        self.forward_ex(token, true)
    }

    pub(super) fn forward_ex(&mut self, token: u32, with_head: bool) -> Result<()> {
        let pos = self.history.len();
        ensure!(pos < CONTEXT, "context is full");
        ensure!((token as usize) < VOCAB, "token {token} out of range");
        let at = self.pin_slot * PIN_IN_STRIDE;
        self.pin_slot = (self.pin_slot + 1) & 7;
        let dst = &mut self.pin_in.as_mut_slice()[at..at + PIN_IN_STRIDE];
        dst[..4].copy_from_slice(&(pos as i32).to_le_bytes());
        let src = &self.file.data[self.embd + token as usize * EMBD_ROW_BYTES..][..EMBD_ROW_BYTES];
        dst[4..].copy_from_slice(src);
        unsafe {
            self.pin_in.copy_slice_to_device(
                at,
                self.s.pos,
                PIN_IN_STRIDE,
                self.stream.cu_stream(),
            )
        }?;
        let graphs = if with_head {
            &self.graphs
        } else {
            &self.prefill_graphs
        };
        graphs[usize::from(pos >= TOP_K)].launch()?;
        self.history.push(token);
        self.note_token();
        Ok(())
    }

    // The pass including GPU embedding, as one CUDA graph. Kernels read the
    // position from the GPU; past TOP_K positions the indexer picks the keys.
    pub(super) fn record(&self, indexed: bool, with_head: bool) -> Result<CudaGraph> {
        self.capture(|| self.enqueue(indexed, with_head))
    }

    pub(super) fn capture(&self, work: impl FnOnce() -> Result<()>) -> Result<CudaGraph> {
        use cudarc::driver::sys::{
            CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
            CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        };
        self.stream
            .begin_capture(CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        let result = work();
        let graph = self
            .stream
            .end_capture(CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH);
        result?;
        graph?.context("empty CUDA graph")
    }

    fn enqueue(&self, indexed: bool, with_head: bool) -> Result<()> {
        let s = &self.s;
        self.run("nc_embed_q8", (EMBD / 32, 1), 32, &[P(s.embd_row), P(s.streams)])?;
        for i in 0..self.layers.len() {
            self.layer(i, indexed)?;
        }
        if with_head {
            self.read(&self.head, s.cur)?;
            self.mv(self.output, s.cur, s.logits, EMBD, VOCAB, false)?;
            self.run(
                "nc_argmax",
                (1, 1),
                1024,
                &[P(s.logits), I(VOCAB as i32), P(s.best)],
            )?;
        }
        Ok(())
    }

    pub(super) fn forward_batch(
        &mut self,
        tokens: &[u32],
        with_head: bool,
        save_rewind: bool,
    ) -> Result<()> {
        let n = tokens.len();
        ensure!((1..=MAX_BATCH).contains(&n), "bad batch size {n}");
        if n == 1 && !save_rewind {
            return self.forward_ex(tokens[0], with_head);
        }
        let pos0 = self.history.len();
        ensure!(pos0 + n <= CONTEXT, "context is full");
        if save_rewind {
            for (&(src, bytes), &(dst, _)) in self.states.iter().zip(&self.saved_states) {
                unsafe {
                    let err = cudarc::driver::sys::cuMemcpyDtoDAsync_v2(
                        dst,
                        src,
                        bytes,
                        self.stream.cu_stream(),
                    );
                    ensure!(
                        err == cudarc::driver::sys::CUresult::CUDA_SUCCESS,
                        "save state DtoD: {err:?}"
                    );
                }
            }
            self.last_batch_len = n;
        }
        let dst = self.pin_batch.as_mut_slice();
        for (t, &tok) in tokens.iter().enumerate() {
            ensure!((tok as usize) < VOCAB, "token {tok} out of range");
            dst[t * 4..(t + 1) * 4].copy_from_slice(&((pos0 + t) as i32).to_le_bytes());
            let src = &self.file.data[self.embd + tok as usize * EMBD_ROW_BYTES..][..EMBD_ROW_BYTES];
            let off = MAX_BATCH * 4 + t * EMBD_ROW_BYTES;
            dst[off..off + EMBD_ROW_BYTES].copy_from_slice(src);
        }
        let upload_bytes = MAX_BATCH * 4 + n * EMBD_ROW_BYTES;
        unsafe {
            self.pin_batch.copy_slice_to_device(
                0,
                self.s.pos,
                upload_bytes,
                self.stream.cu_stream(),
            )
        }?;
        self.enqueue_batch(pos0, n, with_head, save_rewind)?;
        self.history.extend_from_slice(tokens);
        for _ in 0..n {
            self.note_token();
        }
        Ok(())
    }

    pub(super) fn rewind_gdp(&mut self, keep: usize) -> Result<()> {
        ensure!(keep <= self.last_batch_len, "bad rewind prefix");
        if keep == self.last_batch_len {
            return Ok(());
        }
        for (&(dst, bytes), &(src, _)) in self.states.iter().zip(&self.saved_states) {
            unsafe {
                let err = cudarc::driver::sys::cuMemcpyDtoDAsync_v2(
                    dst,
                    src,
                    bytes,
                    self.stream.cu_stream(),
                );
                ensure!(
                    err == cudarc::driver::sys::CUresult::CUDA_SUCCESS,
                    "restore state DtoD: {err:?}"
                );
            }
        }
        if keep > 0 {
            let s = &self.s;
            for (i, l) in self.layers.iter().enumerate() {
                if let (Mixer::Gdp(g), Some(replay_big)) = (&l.mixer, self.gdp_replay[i]) {
                    let conv = [
                        P(replay_big),
                        P(g.conv_state),
                        P(g.conv),
                        P(s.mixed),
                        I(keep as i32),
                        I(GDP_IN_ROWS as i32),
                    ];
                    self.run("nc_conv_batch", (CHANNELS.div_ceil(256), 1), 256, &conv)?;
                    let delta = [
                        P(s.mixed),
                        P(replay_big),
                        P(g.dt),
                        P(g.a),
                        P(g.state),
                        P(s.gdp),
                        I(keep as i32),
                        I(GDP_IN_ROWS as i32),
                    ];
                    self.run("nc_gdp_batch", (24, 8), 256, &delta)?;
                }
            }
        }
        self.last_batch_len = keep;
        Ok(())
    }

    fn enqueue_batch(&self, pos0: usize, n: usize, with_head: bool, save_rewind: bool) -> Result<()> {
        let s = &self.s;
        self.run(
            "nc_embed_q8_batch",
            (EMBD / 32, n),
            32,
            &[P(s.embd_batch), P(s.streams), I(EMBD_ROW_BYTES as i32)],
        )?;
        for i in 0..self.layers.len() {
            self.layer_batch(i, pos0, n, save_rewind)?;
        }
        if with_head {
            self.read_batch(&self.head, s.cur, n)?;
            self.mm(self.output, s.cur, s.logits, EMBD, VOCAB, n, false)?;
            self.run(
                "nc_argmax_batch",
                (n, 1),
                1024,
                &[P(s.logits), I(VOCAB as i32), P(s.best)],
            )?;
        }
        Ok(())
    }

    fn layer_batch(&self, i: usize, pos0: usize, n: usize, save_rewind: bool) -> Result<()> {
        let (l, s) = (&self.layers[i], &self.s);
        self.read_batch(&l.attn, s.cur, n)?;
        if let Some((_, Ffn::Moe(m))) = &l.ffn {
            self.read_with_batch(m.read, m.pre_norm, s.shortcut, n)?;
        }
        match &l.mixer {
            Mixer::Gdp(g) => {
                let big_buf = if save_rewind {
                    self.gdp_replay[i].unwrap_or(s.big)
                } else {
                    s.big
                };
                self.gdp_batch(g, big_buf, n)?;
            }
            Mixer::Mqa(a) => self.mqa_batch(a, pos0, n)?,
        }
        self.write_batch(&l.attn, n)?;
        if let Some((mix, ffn)) = &l.ffn {
            self.read_batch(mix, s.cur, n)?;
            match ffn {
                Ffn::Dense { up, down } => self.dense_batch(*up, *down, n)?,
                Ffn::Moe(m) => self.moe_batch(m, n)?,
            }
            self.write_batch(mix, n)?;
        }
        Ok(())
    }

    fn read_batch(&self, m: &Mix, out: u64, n: usize) -> Result<()> {
        self.read_with_batch(m.read, m.norm, out, n)
    }
    fn read_with_batch(&self, w: u64, norm: u64, out: u64, n: usize) -> Result<()> {
        self.run("nc_read_batch", (n, 1), 1024, &[P(self.s.streams), P(w), P(norm), P(out)])
    }
    fn write_batch(&self, m: &Mix, n: usize) -> Result<()> {
        self.run(
            "nc_write_batch",
            (EMBD / 1024, n),
            1024,
            &[P(self.s.streams), P(m.mix), P(m.write), P(self.s.update)],
        )
    }
    fn gdp_batch(&self, g: &Gdp, big_buf: u64, n: usize) -> Result<()> {
        let s = &self.s;
        self.mm(g.input, s.cur, big_buf, EMBD, GDP_IN_ROWS, n, false)?;
        let conv = [
            P(big_buf),
            P(g.conv_state),
            P(g.conv),
            P(s.mixed),
            I(n as i32),
            I(GDP_IN_ROWS as i32),
        ];
        self.run("nc_conv_batch", (CHANNELS.div_ceil(256), 1), 256, &conv)?;
        let delta = [
            P(s.mixed),
            P(big_buf),
            P(g.dt),
            P(g.a),
            P(g.state),
            P(s.gdp),
            I(n as i32),
            I(GDP_IN_ROWS as i32),
        ];
        self.run("nc_gdp_batch", (24, 8), 256, &delta)?;
        let norm = [
            P(s.gdp),
            P(big_buf),
            P(g.norm),
            P(s.gdp_norm),
            I(GDP_IN_ROWS as i32),
        ];
        self.run("nc_gdp_norm_batch", (24, n), 64, &norm)?;
        self.mm(g.out, s.gdp_norm, s.update, 1536, EMBD, n, false)
    }
    fn mqa_batch(&self, a: &Mqa, pos0: usize, n: usize) -> Result<()> {
        let s = &self.s;
        self.mm(a.input, s.cur, s.q, EMBD, MQA_IN_ROWS, n, false)?;
        for t in 0..n {
            let qt = s.q + (t * MQA_IN_ROWS * 4) as u64;
            let kt = qt + 4 * 4096;
            let vt = kt + 4 * 256;
            let ikt = kt + 4 * 512;
            let pos_ptr = s.pos + (t * 4) as u64;
            self.run("nc_cache_fp4", (1, 1), 64, &[P(kt), P(a.keys), P(pos_ptr)])?;
            self.run("nc_cache_fp4", (1, 1), 64, &[P(vt), P(a.values), P(pos_ptr)])?;
            self.run(
                "nc_layernorm",
                (1, 1),
                128,
                &[P(ikt), P(a.idx_k_norm), P(a.idx_k_bias), P(ikt), I(128)],
            )?;
            self.run("nc_cache", (1, 1), 256, &[P(ikt), P(a.index), P(pos_ptr), I(128)])?;
            let list = if pos0 + t >= TOP_K {
                let cur_t = s.cur + (t * EMBD * 4) as u64;
                self.run(
                    "nc_layernorm",
                    (1, 1),
                    1024,
                    &[P(cur_t), P(a.idx_q_norm), P(a.idx_q_bias), P(s.iq_norm), I(EMBD as i32)],
                )?;
                self.mv(a.idx_q, s.iq_norm, s.iq, EMBD, 512, false)?;
                self.mv(a.idx_proj, cur_t, s.iw, EMBD, 4, false)?;
                self.run(
                    "nc_index_scores",
                    (INDEX_BLOCKS, 1),
                    256,
                    &[P(s.iq), P(s.iw), P(a.index), P(s.score), P(pos_ptr)],
                )?;
                self.run(
                    "nc_topk",
                    (1, 1),
                    1024,
                    &[P(s.score), P(pos_ptr), I(TOP_K as i32), P(s.list)],
                )?;
                s.list
            } else {
                0
            };
            self.run(
                "nc_attn_scores",
                (TOP_K / 8, 1),
                256,
                &[P(qt), P(a.keys), P(list), P(pos_ptr), P(s.att_scores)],
            )?;
            self.run("nc_softmax", (16, 1), 1024, &[P(s.att_scores), P(pos_ptr)])?;
            self.run(
                "nc_attn_values",
                (TOP_K / 64, 1),
                256,
                &[P(s.att_scores), P(a.values), P(list), P(pos_ptr), P(s.part)],
            )?;
            let att_t = s.att + (t * 4096 * 4) as u64;
            self.run("nc_attn_reduce", (4, 1), 1024, &[P(s.part), P(pos_ptr), P(att_t)])?;
        }
        self.mm(a.out, s.att, s.update, 4096, EMBD, n, false)
    }
    fn dense_batch(&self, up: u64, down: u64, n: usize) -> Result<()> {
        let s = &self.s;
        self.mm(up, s.cur, s.wide, EMBD, 12288, n, false)?;
        let tot = n * 12288;
        self.run("nc_act", (tot / 256, 1), 256, &[P(s.wide), I(tot as i32)])?;
        self.mm(down, s.wide, s.update, 12288, EMBD, n, false)
    }
    fn moe_batch(&self, m: &Moe, n: usize) -> Result<()> {
        let s = &self.s;
        let warps = MV_ROWS_PER_BLOCK as u32 * 32;
        self.run(
            "nc_mm_f32",
            (512 / MV_ROWS_PER_BLOCK, 1),
            warps,
            &[P(m.gate), P(s.shortcut), P(s.router), I(EMBD as i32), I(512), I(n as i32)],
        )?;
        self.mm(m.latent_down, s.shortcut, s.latent, EMBD, 768, n, false)?;
        self.run(
            "nc_route_batch",
            (n, 1),
            32,
            &[
                P(s.router),
                P(m.bias),
                P(m.slot),
                P(m.count),
                P(s.ids),
                P(s.wts),
                F(self.scale),
            ],
        )?;
        if m.mmap_stage != 0 && m.cpu_mxfp4 {
            let st = unsafe { &*(m.mmap_stage as *const MmapStage) };
            st.batch_n.store(n, std::sync::atomic::Ordering::Release);
            unsafe {
                let err = cudarc::driver::sys::cuMemcpyDtoHAsync_v2(
                    st.ids_host.cast(),
                    s.ids,
                    n * 40,
                    self.stream.cu_stream(),
                );
                ensure!(err == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "batch ids DtoH: {err:?}");
                let err = cudarc::driver::sys::cuMemcpyDtoHAsync_v2(
                    st.latent_host.cast(),
                    s.latent,
                    n * 768 * 4,
                    self.stream.cu_stream(),
                );
                ensure!(err == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "batch latent DtoH: {err:?}");
                let err = cudarc::driver::sys::cuLaunchHostFunc(
                    self.stream.cu_stream(),
                    Some(stage_from_mmap_batch_cb),
                    m.mmap_stage as *mut std::ffi::c_void,
                );
                ensure!(err == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "batch host func: {err:?}");
            }
            self.run3(
                "nc_exp_up_batch",
                (4096 / EXPERT_BLOCK_ROWS, 10, n),
                256,
                &[P(s.latent), P(m.up.gpu), P(0), I(self.split as i32), I(-39), P(s.ids), P(s.hidden)],
            )?;
            self.run3(
                "nc_exp_down_batch",
                (768 / EXPERT_BLOCK_ROWS, 10, n),
                256,
                &[P(s.hidden), P(m.down.gpu), P(m.eout_cpu), I(self.split as i32), I(-39), P(s.ids), P(s.eout)],
            )?;
        } else if m.mmap_stage == 0 {
            self.run3(
                "nc_exp_up_batch",
                (4096 / EXPERT_BLOCK_ROWS, 10, n),
                256,
                &[P(s.latent), P(m.up.gpu), P(m.up.host), I(self.split as i32), I(m.up.kind), P(s.ids), P(s.hidden)],
            )?;
            self.run3(
                "nc_exp_down_batch",
                (768 / EXPERT_BLOCK_ROWS, 10, n),
                256,
                &[P(s.hidden), P(m.down.gpu), P(m.down.host), I(self.split as i32), I(m.down.kind), P(s.ids), P(s.eout)],
            )?;
        } else {
            for t in 0..n {
                self.experts_at(m, t)?;
            }
        }
        self.run(
            "nc_moe_mix_batch",
            (n, 1),
            768,
            &[P(s.eout), P(s.wts), P(m.routed_norm), P(s.routed)],
        )?;
        self.mm(m.shared_up, s.cur, s.wide, EMBD, 4096, n, false)?;
        let tot = n * 4096;
        self.run("nc_act", (tot / 256, 1), 256, &[P(s.wide), I(tot as i32)])?;
        self.mm(m.shared_down, s.wide, s.update, 4096, EMBD, n, false)?;
        self.mm(m.latent_up, s.routed, s.update, 768, EMBD, n, true)
    }
    fn experts_at(&self, m: &Moe, t: usize) -> Result<()> {
        let (s, split) = (&self.s, self.split as i32);
        let lat_t = s.latent + (t * 768 * 4) as u64;
        let ids_t = s.ids + (t * 40) as u64;
        let eout_t = s.eout + (t * 10 * 768 * 4) as u64;
        let (stage_up, stage_down, up_kind, down_kind) = if m.mmap_stage != 0 {
            let st = unsafe { &*(m.mmap_stage as *const MmapStage) };
            unsafe {
                let err = cudarc::driver::sys::cuMemcpyDtoHAsync_v2(
                    st.ids_host.cast(),
                    ids_t,
                    40,
                    self.stream.cu_stream(),
                );
                ensure!(err == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "ids DtoH: {err:?}");
                let err = cudarc::driver::sys::cuLaunchHostFunc(
                    self.stream.cu_stream(),
                    Some(stage_from_mmap_cb),
                    m.mmap_stage as *mut std::ffi::c_void,
                );
                ensure!(err == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "stage host func: {err:?}");
            }
            (m.bounce_up, m.bounce_down, m.up.kind, m.down.kind)
        } else {
            if self.split != EXPERTS {
                self.run(
                    "nc_stage",
                    (32, 20),
                    256,
                    &[
                        P(ids_t),
                        I(split),
                        P(m.up.host),
                        I(m.up.bytes as i32),
                        P(s.stage_up),
                        P(m.down.host),
                        I(m.down.bytes as i32),
                        P(s.stage),
                    ],
                )?;
            }
            (s.stage_up, s.stage, m.up.kind, m.down.kind)
        };
        self.run(
            "nc_exp_up",
            (4096 / EXPERT_BLOCK_ROWS, 10),
            256,
            &[P(lat_t), P(m.up.gpu), P(stage_up), I(split), I(up_kind), P(ids_t), P(s.hidden)],
        )?;
        self.run(
            "nc_exp_down",
            (768 / EXPERT_BLOCK_ROWS, 10),
            256,
            &[P(s.hidden), P(m.down.gpu), P(stage_down), I(split), I(down_kind), P(ids_t), P(eout_t)],
        )
    }

    pub(super) fn rank_logits_row(&self, row: usize) -> Result<()> {
        let s = &self.s;
        let logits_row = s.logits + (row * VOCAB * 4) as u64;
        let (t1, t2) = ((TOP_TILES * SAMPLE_K) as i32, (TOP_MID * SAMPLE_K) as i32);
        self.run(
            "mg_top",
            (TOP_TILES, 1),
            256,
            &[
                P(logits_row),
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
            (TOP_MID, 1),
            256,
            &[
                P(logits_row),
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
            (1, 1),
            256,
            &[
                P(logits_row),
                P(s.params),
                P(s.top_mid),
                P(s.ranked),
                I(t2),
                I(t2),
                I(SAMPLE_K as i32),
            ],
        )
    }

    fn layer(&self, i: usize, indexed: bool) -> Result<()> {
        let (l, s) = (&self.layers[i], &self.s);
        self.read(&l.attn, s.cur)?;
        if let Some((_, Ffn::Moe(m))) = &l.ffn {
            self.read_with(m.read, m.pre_norm, s.shortcut)?;
        }
        match &l.mixer {
            Mixer::Gdp(g) => self.gdp(g)?,
            Mixer::Mqa(a) => self.mqa(a, indexed)?,
        }
        self.write(&l.attn)?;
        if let Some((mix, ffn)) = &l.ffn {
            self.read(mix, s.cur)?;
            match ffn {
                Ffn::Dense { up, down } => self.dense(*up, *down)?,
                Ffn::Moe(m) => self.moe(m)?,
            }
            self.write(mix)?;
        }
        Ok(())
    }

    pub(super) fn read(&self, m: &Mix, out: u64) -> Result<()> {
        self.read_with(m.read, m.norm, out)
    }
    pub(super) fn read_with(&self, w: u64, norm: u64, out: u64) -> Result<()> {
        let args = [P(self.s.streams), P(w), P(norm), P(out)];
        self.run("nc_read", (1, 1), 1024, &args)
    }
    pub(super) fn write(&self, m: &Mix) -> Result<()> {
        let args = [P(self.s.streams), P(m.mix), P(m.write), P(self.s.update)];
        self.run("nc_write", (EMBD / 1024, 1), 1024, &args)
    }

    pub(super) fn gdp(&self, g: &Gdp) -> Result<()> {
        let s = &self.s;
        // q k v (s.big), then the gate, beta and alpha that follow it.
        self.mv(g.input, s.cur, s.big, EMBD, GDP_IN_ROWS, false)?;
        let conv = [P(s.big), P(g.conv_state), P(g.conv), P(s.mixed)];
        self.run("nc_conv", (CHANNELS.div_ceil(256), 1), 256, &conv)?;
        let delta = [
            P(s.mixed),
            P(s.beta),
            P(s.alpha),
            P(g.dt),
            P(g.a),
            P(g.state),
            P(s.gdp),
        ];
        self.run("nc_gdp", (24, 8), 256, &delta)?;
        let norm = [P(s.gdp), P(s.gate), P(g.norm), P(s.gdp_norm)];
        self.run("nc_gdp_norm", (24, 1), 64, &norm)?;
        self.mv(g.out, s.gdp_norm, s.update, 1536, EMBD, false)
    }

    pub(super) fn mqa(&self, a: &Mqa, indexed: bool) -> Result<()> {
        let s = &self.s;
        // q, k, v and the index key, one after the other from s.q.
        self.mv(a.input, s.cur, s.q, EMBD, MQA_IN_ROWS, false)?;
        self.cache_fp4(s.k, a.keys)?;
        self.cache_fp4(s.v, a.values)?;
        let norm = [P(s.ik), P(a.idx_k_norm), P(a.idx_k_bias), P(s.ik), I(128)];
        self.run("nc_layernorm", (1, 1), 128, &norm)?;
        self.cache(s.ik, a.index, 128)?;
        let list = if indexed {
            self.select(a)?;
            s.list
        } else {
            0
        };
        // Grids cover TOP_K positions; blocks past the current span exit.
        let scores = [P(s.q), P(a.keys), P(list), P(s.pos), P(s.att_scores)];
        self.run("nc_attn_scores", (TOP_K / 8, 1), 256, &scores)?;
        self.run("nc_softmax", (16, 1), 1024, &[P(s.att_scores), P(s.pos)])?;
        let values = [P(s.att_scores), P(a.values), P(list), P(s.pos), P(s.part)];
        self.run("nc_attn_values", (TOP_K / 64, 1), 256, &values)?;
        let reduce = [P(s.part), P(s.pos), P(s.att)];
        self.run("nc_attn_reduce", (4, 1), 1024, &reduce)?;
        self.mv(a.out, s.att, s.update, 4096, EMBD, false)
    }
    // Stores x as row `pos` of a half cache with rows of n.
    fn cache(&self, x: u64, cache: u64, n: usize) -> Result<()> {
        let args = [P(x), P(cache), P(self.s.pos), I(n as i32)];
        self.run("nc_cache", (n.div_ceil(256), 1), 256, &args)
    }
    // Stores 256 floats as row `pos` of an NVFP4 cache (144 bytes/row).
    fn cache_fp4(&self, x: u64, cache: u64) -> Result<()> {
        let args = [P(x), P(cache), P(self.s.pos)];
        self.run("nc_cache_fp4", (1, 1), 64, &args)
    }
    // The lightning indexer picks the positions this token attends to.
    fn select(&self, a: &Mqa) -> Result<()> {
        let s = &self.s;
        let norm = [
            P(s.cur),
            P(a.idx_q_norm),
            P(a.idx_q_bias),
            P(s.iq_norm),
            I(EMBD as i32),
        ];
        self.run("nc_layernorm", (1, 1), 1024, &norm)?;
        self.mv(a.idx_q, s.iq_norm, s.iq, EMBD, 512, false)?;
        self.mv(a.idx_proj, s.cur, s.iw, EMBD, 4, false)?;
        let scores = [P(s.iq), P(s.iw), P(a.index), P(s.score), P(s.pos)];
        self.run("nc_index_scores", (INDEX_BLOCKS, 1), 256, &scores)?;
        let top = [P(s.score), P(s.pos), I(TOP_K as i32), P(s.list)];
        self.run("nc_topk", (1, 1), 1024, &top)
    }

    pub(super) fn dense(&self, up: u64, down: u64) -> Result<()> {
        let s = &self.s;
        self.mv(up, s.cur, s.wide, EMBD, 12288, false)?;
        self.run("nc_act", (12288 / 256, 1), 256, &[P(s.wide), I(12288)])?;
        self.mv(down, s.wide, s.update, 12288, EMBD, false)
    }

    pub(super) fn moe(&self, m: &Moe) -> Result<()> {
        let s = &self.s;
        let router = [
            P(m.gate),
            P(s.shortcut),
            P(s.router),
            I(EMBD as i32),
            I(512),
        ];
        let warps = MV_ROWS_PER_BLOCK as u32 * 32;
        self.run("nc_mv_f32", (512 / MV_ROWS_PER_BLOCK, 1), warps, &router)?;
        self.mv(m.latent_down, s.shortcut, s.latent, EMBD, 768, false)?;
        let route = [
            P(s.router),
            P(m.bias),
            P(m.slot),
            P(m.count),
            P(s.ids),
            P(s.wts),
            F(self.scale),
        ];
        self.run("nc_route", (1, 1), 32, &route)?;
        self.experts(m)?;
        let mix = [P(s.eout), P(s.wts), P(m.routed_norm), P(s.routed)];
        self.run("nc_moe_mix", (1, 1), 768, &mix)?;
        self.mv(m.shared_up, s.cur, s.wide, EMBD, 4096, false)?;
        self.run("nc_act", (4096 / 256, 1), 256, &[P(s.wide), I(4096)])?;
        self.mv(m.shared_down, s.wide, s.update, 4096, EMBD, false)?;
        self.mv(m.latent_up, s.routed, s.update, 768, EMBD, true)
    }
    pub(super) fn experts(&self, m: &Moe) -> Result<()> {
        let (s, split) = (&self.s, self.split as i32);
        let (stage_up, stage_down, up_kind, down_kind) = if m.mmap_stage != 0 {
            let st = unsafe { &*(m.mmap_stage as *const MmapStage) };
            unsafe {
                let err = cudarc::driver::sys::cuMemcpyDtoHAsync_v2(
                    st.ids_host.cast(),
                    s.ids,
                    40,
                    self.stream.cu_stream(),
                );
                ensure!(
                    err == cudarc::driver::sys::CUresult::CUDA_SUCCESS,
                    "cuMemcpyDtoHAsync ids: {err:?}"
                );
                if m.cpu_mxfp4 {
                    let err = cudarc::driver::sys::cuMemcpyDtoHAsync_v2(
                        st.latent_host.cast(),
                        s.latent,
                        768 * 4,
                        self.stream.cu_stream(),
                    );
                    ensure!(
                        err == cudarc::driver::sys::CUresult::CUDA_SUCCESS,
                        "cuMemcpyDtoHAsync latent: {err:?}"
                    );
                }
                let err = cudarc::driver::sys::cuLaunchHostFunc(
                    self.stream.cu_stream(),
                    Some(stage_from_mmap_cb),
                    m.mmap_stage as *mut std::ffi::c_void,
                );
                ensure!(
                    err == cudarc::driver::sys::CUresult::CUDA_SUCCESS,
                    "cuLaunchHostFunc stage: {err:?}"
                );
            }
            if m.cpu_mxfp4 {
                (0u64, m.eout_cpu, -39, -39)
            } else {
                (m.bounce_up, m.bounce_down, m.up.kind, m.down.kind)
            }
        } else {
            self.stage(&m.up, &m.down)?;
            (s.stage_up, s.stage, m.up.kind, m.down.kind)
        };
        let args = [
            P(s.latent),
            P(m.up.gpu),
            P(stage_up),
            I(split),
            I(up_kind),
            P(s.ids),
            P(s.hidden),
        ];
        self.run("nc_exp_up", (4096 / EXPERT_BLOCK_ROWS, 10), 256, &args)?;
        let args = [
            P(s.hidden),
            P(m.down.gpu),
            P(stage_down),
            I(split),
            I(down_kind),
            P(s.ids),
            P(s.eout),
        ];
        self.run("nc_exp_down", (768 / EXPERT_BLOCK_ROWS, 10), 256, &args)
    }
    // Copies the chosen experts that live in RAM to the staging slots.
    fn stage(&self, up: &Experts, down: &Experts) -> Result<()> {
        if self.split == EXPERTS {
            return Ok(());
        }
        let s = &self.s;
        let args = [
            P(s.ids),
            I(self.split as i32),
            P(up.host),
            I(up.bytes as i32),
            P(s.stage_up),
            P(down.host),
            I(down.bytes as i32),
            P(s.stage),
        ];
        self.run("nc_stage", (32, 20), 256, &args)
    }
}

unsafe extern "C" fn stage_from_mmap_batch_cb(user_data: *mut std::ffi::c_void) {
    let st = &*(user_data as *const MmapStage);
    let n = st.batch_n.load(std::sync::atomic::Ordering::Acquire);
    for t in 0..n {
        let ids = std::slice::from_raw_parts(st.ids_host.add(t * 10), 10);
        let latent = &*(st.latent_host.add(t * 768) as *const [f32; 768]);
        for (y, &slot_i) in ids.iter().enumerate() {
            let slot = slot_i as usize;
            if slot >= st.split {
                let e = st.order[slot - st.split];
                let eout = &mut *(st.eout_host.add((t * 10 + y) * 768) as *mut [f32; 768]);
                cpu_mxfp4::run_expert_mxfp4(
                    st.up_base.add(e * st.up_bytes),
                    st.down_base.add(e * st.down_bytes),
                    latent,
                    eout,
                );
            }
        }
    }
}

unsafe extern "C" fn stage_from_mmap_cb(user_data: *mut std::ffi::c_void) {
    let st = &*(user_data as *const MmapStage);
    let ids = std::slice::from_raw_parts(st.ids_host, 10);
    if st.cpu_mxfp4 {
        let latent = &*(st.latent_host as *const [f32; 768]);
        for (y, &slot_i) in ids.iter().enumerate() {
            let slot = slot_i as usize;
            if slot >= st.split {
                let e = st.order[slot - st.split];
                let eout = &mut *(st.eout_host.add(y * 768) as *mut [f32; 768]);
                cpu_mxfp4::run_expert_mxfp4(
                    st.up_base.add(e * st.up_bytes),
                    st.down_base.add(e * st.down_bytes),
                    latent,
                    eout,
                );
            }
        }
        return;
    }
    for (y, &slot_i) in ids.iter().enumerate() {
        let slot = slot_i as usize;
        if slot >= st.split {
            let e = st.order[slot - st.split];
            std::ptr::copy_nonoverlapping(
                st.up_base.add(e * st.up_bytes),
                st.up_dst.add(y * st.up_bytes),
                st.up_bytes,
            );
            std::ptr::copy_nonoverlapping(
                st.down_base.add(e * st.down_bytes),
                st.down_dst.add(y * st.down_bytes),
                st.down_bytes,
            );
        }
    }
}
