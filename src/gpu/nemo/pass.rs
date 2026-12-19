// One token through the layer stack.
use super::{Arg::*, *};
use half::f16;

const CHANNELS: usize = 16896;
// Blocks of 8 warps that score the indexed positions in a grid-stride loop.
const INDEX_BLOCKS: usize = 1024;
// Rows per block of the expert kernels: 8 warps of NC_ROWS (4) rows.
const EXPERT_BLOCK_ROWS: usize = 32;

impl Nemo {
    pub(super) fn forward(&mut self, token: u32) -> Result<()> {
        let pos = self.history.len();
        ensure!(pos < CONTEXT, "context is full");
        self.embed(token)?;
        unsafe {
            cudarc::driver::result::memcpy_htod_async(
                self.s.pos,
                &[pos as i32],
                self.stream.cu_stream(),
            )
        }?;
        self.graphs[usize::from(pos >= TOP_K)].launch()?;
        self.history.push(token);
        self.note_token();
        Ok(())
    }

    // The pass after the embedding, as one CUDA graph. Kernels read the
    // position from the GPU; past TOP_K positions the indexer picks the keys.
    pub(super) fn record(&self, indexed: bool) -> Result<CudaGraph> {
        self.capture(|| self.enqueue(indexed))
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

    fn enqueue(&self, indexed: bool) -> Result<()> {
        for i in 0..self.layers.len() {
            self.layer(i, indexed)?;
        }
        let s = &self.s;
        self.read(&self.head, s.cur)?;
        self.mv(self.output, s.cur, s.logits, EMBD, VOCAB, false)?;
        self.run(
            "nc_argmax",
            (1, 1),
            1024,
            &[P(s.logits), I(VOCAB as i32), P(s.best)],
        )
    }

    // The Q8_0 embedding row, repeated into the three residual streams.
    fn embed(&self, token: u32) -> Result<()> {
        ensure!((token as usize) < VOCAB, "token {token} out of range");
        let row = EMBD / 32 * 34;
        let bytes = &self.file.data[self.embd + token as usize * row..][..row];
        let mut x = vec![0f32; 3 * EMBD];
        for (b, blk) in bytes.as_chunks::<34>().0.iter().enumerate() {
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            for (j, q) in blk[2..].iter().enumerate() {
                x[32 * b + j] = d * *q as i8 as f32;
            }
        }
        x.copy_within(0..EMBD, EMBD);
        x.copy_within(0..EMBD, 2 * EMBD);
        unsafe {
            cudarc::driver::result::memcpy_htod_async(self.s.streams, &x, self.stream.cu_stream())
        }?;
        Ok(())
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
        self.cache(s.k, a.keys, 256)?;
        self.cache(s.v, a.values, 256)?;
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
        self.experts(&m.up, &m.down)?;
        let mix = [P(s.eout), P(s.wts), P(m.routed_norm), P(s.routed)];
        self.run("nc_moe_mix", (1, 1), 768, &mix)?;
        self.mv(m.shared_up, s.cur, s.wide, EMBD, 4096, false)?;
        self.run("nc_act", (4096 / 256, 1), 256, &[P(s.wide), I(4096)])?;
        self.mv(m.shared_down, s.wide, s.update, 4096, EMBD, false)?;
        self.mv(m.latent_up, s.routed, s.update, 768, EMBD, true)
    }
    pub(super) fn experts(&self, up: &Experts, down: &Experts) -> Result<()> {
        let (s, split) = (&self.s, self.split as i32);
        self.stage(up, down)?;
        let args = [
            P(s.latent),
            P(up.gpu),
            P(s.stage_up),
            I(split),
            P(s.ids),
            P(s.hidden),
        ];
        self.run("nc_exp_up", (4096 / EXPERT_BLOCK_ROWS, 10), 256, &args)?;
        let args = [
            P(s.hidden),
            P(down.gpu),
            P(s.stage),
            I(split),
            I(down.kind),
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
