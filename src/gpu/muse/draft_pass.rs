// The drafter's passes: target hidden states become draft keys and values
// (inject), and a block of the anchor and 15 masks becomes 15 guessed tokens.
use super::draft::*;
use super::{Arg::*, *};

impl Muse {
    // Device address of the drafter's feature slot after `layer`, or 0.
    pub(super) fn tap_ptr(&self, layer: usize) -> u64 {
        let (Some(d), Some(j)) = (&self.draft, TAPS.iter().position(|&t| t == layer)) else {
            return 0;
        };
        d.s.feat + (j * EMBD * 4) as u64
    }

    // Draft keys and values of n target positions from s.pos on.
    pub(super) fn inject(&self, n: usize) -> Result<()> {
        let Some(d) = &self.draft else {
            return Ok(());
        };
        let s = &d.s;
        self.f4_rows(&d.fc, s.feat, s.inject, n)?;
        self.draft_norm(s.inject, d.hidden_norm, s.inject, n)?;
        for l in &d.layers {
            self.f4_rows(&l.k, s.inject, s.ik, n)?;
            self.f4_rows(&l.v, s.inject, s.iv, n)?;
            self.qk_cache(d, l, (0, s.ik, s.iv, 0), n)?;
        }
        Ok(())
    }
    // y = W x for n rows, 16 at a time, with W in NVFP4 and BF16/FP16 tensor cores.
    fn f4_rows(&self, m: &Mat, x: u64, y: u64, n: usize) -> Result<()> {
        for c in (0..n).step_by(BLOCK) {
            let chunk = BLOCK.min(n - c);
            let xp = x + (c * m.cols * 4) as u64;
            let yp = y + (c * m.rows * 4) as u64;
            if chunk >= 8 && m.rows >= 4096 {
                let blocks = m.rows / 64;
                let splits = (4 * 82usize).div_ceil(blocks).min(m.cols / 256 / 4).max(1);
                if splits > 1 {
                    unsafe {
                        cudarc::driver::result::memset_d8_async(
                            yp,
                            0,
                            4 * chunk * m.rows,
                            self.stream.cu_stream(),
                        )
                    }?;
                }
                self.run_smem(
                    "md_mm_f4",
                    (blocks, 1, splits),
                    128,
                    0,
                    &[
                        P(m.ptr),
                        P(xp),
                        P(yp),
                        I(m.cols as i32),
                        I(m.rows as i32),
                        I(chunk as i32),
                        I(m.rows as i32),
                        F(m.scale),
                    ],
                )?;
            } else {
                self.run(
                    "md_f4",
                    (m.rows / 16, 1),
                    256,
                    &[
                        P(m.ptr),
                        P(xp),
                        P(yp),
                        I(m.cols as i32),
                        I(m.rows as i32),
                        I(chunk as i32),
                        I(m.rows as i32),
                        F(m.scale),
                    ],
                )?;
            }
        }
        Ok(())
    }
    // y = W x for n rows, 16 at a time; x and y come with their widths.
    fn bf16_rows(&self, w: u64, x: (u64, usize), y: (u64, usize), n: usize) -> Result<()> {
        for c in (0..n).step_by(BLOCK) {
            self.run(
                "md_bf16",
                (y.1 / 16, 1),
                256,
                &[
                    P(w),
                    P(x.0 + (c * x.1 * 4) as u64),
                    P(y.0 + (c * y.1 * 4) as u64),
                    I(x.1 as i32),
                    I(y.1 as i32),
                    I(BLOCK.min(n - c) as i32),
                    I(y.1 as i32),
                ],
            )?;
        }
        Ok(())
    }

    // Normed queries and keys; keys and values go to the layer's cache.
    fn qk_cache(
        &self,
        d: &Drafter,
        l: &DraftLayer,
        qkv: (u64, u64, u64, usize),
        n: usize,
    ) -> Result<()> {
        let (q, k, v, qheads) = qkv;
        self.run(
            "md_qk",
            (n, qheads + 8),
            HEAD_DIM as u32,
            &[
                P(q),
                P(k),
                P(v),
                P(l.q_norm),
                P(l.k_norm),
                P(l.keys),
                P(l.values),
                P(self.s.pos),
                I(qheads as i32),
                F(d.rope_base),
            ],
        )
    }

    fn draft_norm(&self, x: u64, w: u64, y: u64, n: usize) -> Result<()> {
        self.run(
            "md_norm",
            (n, 1),
            1024,
            &[P(x), P(w), P(y), I(EMBD as i32), F(EPS)],
        )
    }
    fn conv(&self, x: u64, base: u64, y: u64, side: i32) -> Result<()> {
        let d = self.draft.as_ref().context("no drafter")?;
        self.run(
            "md_conv",
            (EMBD / 256, BLOCK),
            256,
            &[P(x), P(d.s.dynamic), P(base), P(y), I(side), I(side)],
        )
    }

    fn draft_attention(&self, d: &Drafter, l: &DraftLayer) -> Result<()> {
        let s = &d.s;
        self.draft_norm(s.x, l.attn_norm, s.h, BLOCK)?;
        self.bf16_rows(l.attn_conv, (s.h, EMBD), (s.dynamic, CONV), BLOCK)?;
        self.conv(s.h, l.attn_base, s.h2, 0)?;
        self.quant(s.h2, BLOCK, EMBD)?;
        self.mm(&l.q, s.q, BLOCK, Q)?;
        self.mm(&l.k, s.k, BLOCK, DKV)?;
        self.mm(&l.v, s.v, BLOCK, DKV)?;
        self.qk_cache(d, l, (s.q, s.k, s.v, HEADS), BLOCK)?;
        self.run(
            "md_attn",
            (8, KEY_RUNS),
            256,
            &[
                P(s.q),
                P(l.keys),
                P(l.values),
                P(s.part),
                P(s.ml),
                P(self.s.pos),
            ],
        )?;
        self.run(
            "md_merge",
            (8, 4 * BLOCK),
            HEAD_DIM as u32,
            &[P(s.part), P(s.ml), P(s.att), P(self.s.pos)],
        )?;
        self.quant(s.att, BLOCK, Q)?;
        self.mm(&l.o, s.o, BLOCK, EMBD)?;
        self.conv(s.o, l.attn_base, s.x, 1)
    }

    fn draft_ffn(&self, d: &Drafter, l: &DraftLayer) -> Result<()> {
        let s = &d.s;
        let ts = &self.s;
        self.draft_norm(s.x, l.ffn_norm, s.h, BLOCK)?;
        self.bf16_rows(l.mlp_conv, (s.h, EMBD), (s.dynamic, CONV), BLOCK)?;
        self.conv(s.h, l.mlp_base, s.h2, 0)?;
        self.quant(s.h2, BLOCK, EMBD)?;
        let smem = (2 * (64 * 9 * 16 + 16 * 352)).max(BLOCK * 2 * 33 * 4) as u32;
        self.run_smem(
            "mg_mm16_glu_f4",
            (FF / 32, 1, 1),
            128,
            smem,
            &[
                P(l.gate.ptr),
                P(l.up.ptr),
                P(ts.qx),
                P(ts.qd),
                P(ts.qx2),
                P(ts.qd2),
                I(EMBD as i32),
                I(FF as i32),
                I(BLOCK as i32),
                F(l.gate.scale),
                F(l.up.scale),
            ],
        )?;
        self.mm_act(&l.down, (ts.qx2, ts.qd2), s.o, BLOCK, EMBD)?;
        self.conv(s.o, l.mlp_base, s.x, 1)
    }

    // The block's layers, the target's head, and the selector's walk.
    pub(super) fn draft_pass(&self) -> Result<()> {
        let d = self.draft.as_ref().context("no drafter")?;
        let s = &d.s;
        self.run(
            "md_init",
            (BLOCK, 1),
            256,
            &[
                P(self.s.ids),
                P(self.embd.ptr),
                P(s.x),
                P(s.tokens),
                I(MASK as i32),
            ],
        )?;
        for l in &d.layers {
            self.draft_attention(d, l)?;
            self.draft_ffn(d, l)?;
        }
        let masks = BLOCK - 1;
        let h1 = s.h + (EMBD * 4) as u64;
        self.draft_norm(s.x + (EMBD * 4) as u64, d.norm, h1, masks)?;
        self.bf16_rows(
            d.selector,
            (h1, EMBD),
            (s.gate + (RANK * 4) as u64, RANK),
            masks,
        )?;
        self.quant(h1, masks, EMBD)?;
        self.mm(
            &self.draft_head,
            s.logits + (VOCAB * 4) as u64,
            masks,
            VOCAB,
        )?;
        // Raw logits: the target's scale and softcap lower acceptance here.
        self.run(
            "md_top_tiles",
            (TILES, masks),
            256,
            &[P(s.logits), P(s.tiles), I(VOCAB as i32)],
        )?;
        self.run("md_top_merge", (masks, 1), 1024, &[P(s.tiles), P(s.cand)])?;
        self.run(
            "md_walk",
            (1, 1),
            512,
            &[
                P(s.logits),
                P(s.cand),
                P(s.gate),
                P(d.prev),
                P(d.next),
                P(s.tokens),
                I(VOCAB as i32),
                P(self.s.prop),
                P(s.qout),
            ],
        )
    }

    // The drafter's guesses after `anchor`, the token at position history.len().
    #[cfg(test)]
    pub(super) fn propose(&mut self, anchor: u32) -> Result<[u32; BLOCK]> {
        let pos = self.history.len();
        ensure!(pos + BLOCK <= self.context, "context is full");
        self.stage_draft(pos, anchor, &[0.; PROP_WORDS])?;
        let dtok = self.draft.as_ref().context("no drafter")?.s.tokens;
        if super::tests::profiling() {
            self.draft_pass()?;
        } else {
            self.draft_graph
                .as_ref()
                .context("no draft graph")?
                .launch()?;
        }
        let mut out = [0; BLOCK];
        self.read_u32s(dtok, &mut out)?;
        ensure!(
            out.iter().all(|&t| (t as usize) < VOCAB),
            "bad draft tokens"
        );
        Ok(out)
    }
}
