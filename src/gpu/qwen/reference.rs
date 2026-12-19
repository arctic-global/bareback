use super::*;

// FP32 oracle for the single-token graph. Only test builds compile its
// kernels, so release builds never take these branches.
impl Plan<'_> {
    pub(super) fn is_reference(&self) -> bool {
        cfg!(test) && self.options.reference && self.batch == 1
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn reference_mv(
        &self,
        key: &str,
        x: u64,
        y: u64,
        n: usize,
        rows: usize,
        kind: u32,
        expert: bool,
    ) -> Result<()> {
        let experts = if expert { self.slot(12) } else { 0 };
        let stride = if expert && n == 512 { 512 } else { 0 };
        self.launch_raw(
            "ref_mv",
            rows.div_ceil(4) as u32,
            if expert { 8 } else { 1 },
            128,
            &[
                self.w(key),
                x,
                y,
                n as u64,
                rows as u64,
                if self.packed(key) { 108 } else { kind as u64 },
                experts,
                stride,
            ],
        )
    }
    pub(super) fn reference_mixer_up(&self, prefix: &str) -> Result<()> {
        let s = |n| self.slot(n);
        self.mv(&format!("{prefix}_up"), s(2), s(3), 256, 8192)?;
        self.launch_raw("ref_mix", 8, 1, 256, &[s(1), s(3), s(4)])
    }
    pub(super) fn reference_shexp(&self, i: usize) -> Result<()> {
        let s = |n| self.slot(n);
        self.mv(&format!("blk.{i}.ffn_gate_shexp"), s(4), s(6), 2048, 512)?;
        self.mv(&format!("blk.{i}.ffn_up_shexp"), s(4), s(7), 2048, 512)?;
        self.launch_raw("swiglu", 2, 1, 256, &[s(6), s(7), 0, 0])
    }
    pub(super) fn reference_exps(&self, i: usize) -> Result<()> {
        let s = |n| self.slot(n);
        self.mv(&format!("blk.{i}.ffn_gate_exps"), s(4), s(15), 2048, 512)?;
        self.mv(&format!("blk.{i}.ffn_up_exps"), s(4), s(7), 2048, 512)?;
        self.launch_raw("swiglu", 16, 1, 256, &[s(15), s(7), 0, 0])?;
        self.mv(&format!("blk.{i}.ffn_down_exps"), s(15), s(8), 512, 2048)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{structured::Output, thinking::Thinking, tokenizer::Tokenizer};
    use serde_json::json;

    const TEXT: &str = "The harbour was quiet when the survey ship returned. Its crew had \
        spent eleven weeks mapping the trench, and the first officer still carried the \
        notebook in which she had copied every depth by hand. Explain in two sentences why \
        a navigator might keep paper records alongside electronic ones, then list three \
        prime numbers greater than forty and name the capital of Portugal.";

    struct Rig {
        file: FileMap,
        ptrs: HashMap<String, u64>,
        aux: Arc<CudaStream>,
        model: Engine,
    }
    impl Rig {
        fn load() -> Result<Self> {
            let path = std::env::var("BAREBACK_TEST_MODEL")?;
            let file = FileMap::open(&path)?;
            let table = FileMap::open(path.replace("-00001-of-", "-00002-of-"))?;
            let model = Engine::load(&file, table, None)?;
            let ptrs = model
                ._weights
                .iter()
                .map(|(k, v)| (k.clone(), addr(v, &model.stream)))
                .collect();
            let aux = model.stream.fork()?;
            Ok(Self {
                file,
                ptrs,
                aux,
                model,
            })
        }
        fn record(&self, options: Options, batch: u32, head: bool) -> Result<CudaGraph> {
            let m = &self.model;
            let qb = addr(&m._qbuf, &m.stream);
            let plan = Plan {
                options,
                aux: Some(&self.aux),
                stream: &m.stream,
                module: &m._module,
                weights: &self.ptrs,
                file: &self.file,
                draft: None,
                cache: 0,
                scratch: addr(&m.scratch, &m.stream),
                qx: qb,
                qd: qb + QD_OFFSET,
                state: addr(&m.state, &m.stream),
                delta_state: addr(&m.delta_state, &m.stream),
                delta_bak: addr(&m.delta_bak, &m.stream),
                delta_log: addr(&m.delta_log, &m.stream),
                kv: m.kv.ptrs(),
                index: addr(&m._index, &m.stream),
                input: addr(&m.input, &m.stream),
                logits: addr(&m.logits, &m.stream),
                batch,
                slots: None,
                last_quant: std::cell::Cell::new(None),
            };
            m.stream.synchronize()?;
            plan.record(head)
        }
        // Logits after each token, feeding the same ids one step at a time.
        fn stepwise(&mut self, ids: &[u32], start: usize) -> Result<Vec<Vec<f32>>> {
            self.model.reset()?;
            self.model.position = start;
            ids.iter()
                .map(|&id| {
                    self.model.step(id)?;
                    self.model.predict()
                })
                .collect()
        }
        fn prefilled(&mut self, ids: &[u32], start: usize) -> Result<Vec<f32>> {
            self.model.reset()?;
            self.model.position = start;
            self.model.prompt(ids, |_| Ok(()))?;
            self.model.predict()
        }
    }

    struct Gap {
        kl: f64,
        max_diff: f32,
        same_top: bool,
    }
    fn log_softmax(logits: &[f32]) -> Vec<f64> {
        let max = logits.iter().copied().fold(f32::MIN, f32::max) as f64;
        let z: f64 = logits.iter().map(|&x| (x as f64 - max).exp()).sum();
        logits.iter().map(|&x| x as f64 - max - z.ln()).collect()
    }
    fn top(logits: &[f32]) -> usize {
        (0..logits.len())
            .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
            .unwrap()
    }
    fn gap(reference: &[f32], other: &[f32]) -> Gap {
        let (p, q) = (log_softmax(reference), log_softmax(other));
        Gap {
            kl: p.iter().zip(&q).map(|(a, b)| a.exp() * (a - b)).sum(),
            max_diff: reference
                .iter()
                .zip(other)
                .map(|(a, b)| (a - b).abs())
                .fold(0., f32::max),
            same_top: top(reference) == top(other),
        }
    }

    // The int8 activation kernels against FP32 activations on real text.
    #[test]
    #[ignore = "requires local BAREBACK_TEST_MODEL and GPU"]
    fn quantized_accuracy() -> Result<()> {
        let mut rig = Rig::load()?;
        let tok = Tokenizer::new(&rig.file)?;
        let params = json!({});
        let ids = tok.chat(
            &json!([{"role":"user","content":TEXT}]),
            &Thinking::parse(&params)?,
            &Output::parse(&params, &tok.grammar)?,
        )?;
        let quantized = rig.stepwise(&ids, 0)?;
        let prefill = rig.prefilled(&ids, 0)?;
        let exact = Options {
            reference: true,
            ..Options::default()
        };
        rig.model.graph = rig.record(exact, 1, false)?;
        rig.model.head = rig.record(exact, 1, true)?;
        let reference = rig.stepwise(&ids, 0)?;

        let gaps: Vec<_> = reference
            .iter()
            .zip(&quantized)
            .map(|(r, q)| gap(r, q))
            .collect();
        let agree = gaps.iter().filter(|g| g.same_top).count();
        let mean_kl = gaps.iter().map(|g| g.kl).sum::<f64>() / gaps.len() as f64;
        let max_kl = gaps.iter().map(|g| g.kl).fold(0., f64::max);
        let max_diff = gaps.iter().map(|g| g.max_diff).fold(0., f32::max);
        let shifted = gaps.iter().filter(|g| g.kl > 0.01).count();
        let last = gap(reference.last().unwrap(), &prefill);
        eprintln!(
            "{} positions: top-1 agreement {agree}, mean KL {mean_kl:.5}, max KL {max_kl:.5}, max logit diff {max_diff:.3}, {shifted} above KL 0.01",
            gaps.len()
        );
        eprintln!(
            "prefill last position: KL {:.5}, max logit diff {:.3}, same top-1 {}",
            last.kl, last.max_diff, last.same_top
        );
        // Measured: 90 of 91 and mean KL 0.015 with the fine plane, 81 of 91
        // and 0.084 without it. A broken decoder or kernel lands far outside.
        let (agreement, kl) = if fine_activations() {
            (0.9, 0.05)
        } else {
            (0.75, 0.2)
        };
        assert!(
            agree as f64 >= gaps.len() as f64 * agreement,
            "top-1 agreement {agree}"
        );
        assert!(mean_kl < kl && last.kl < 0.5, "KL {mean_kl} {}", last.kl);
        Ok(())
    }

    // The 64-position prompt graph against single steps, across the sparse
    // attention boundary at 2,052 tokens.
    #[test]
    #[ignore = "requires local BAREBACK_TEST_MODEL and GPU"]
    fn prefill_matches_single_steps() -> Result<()> {
        let mut rig = Rig::load()?;
        let ids: Vec<u32> = (0..128).map(|x| (x * 3217) % 240000).collect();
        let scalar = rig.stepwise(&ids, 2044)?.pop().unwrap();
        // Each variant replaces only the 64-token graph under test.
        rig.model.wide_prefill.clear();
        for (mma, moe_mma, wy) in [
            (false, false, false),
            (false, true, false),
            (true, false, false),
            (true, true, false),
            (true, true, true),
        ] {
            let options = Options {
                mma,
                moe_mma,
                wy,
                wide_moe: Options::from_env().wide_moe,
                mix_mma: mma && moe_mma && Options::from_env().mix_mma,
                parallel: true,
                overlap: true,
                ..Options::default()
            };
            rig.model.prefill = rig.record(options, PREFILL as u32, false)?;
            let g = gap(&scalar, &rig.prefilled(&ids, 2044)?);
            eprintln!(
                "prefill MMA={mma}, expert MMA={moe_mma}, WY32={wy}: KL {:.6}, max logit diff {:.4}, same top-1 {}",
                g.kl, g.max_diff, g.same_top
            );
            // Tensor Core tiles sum in another order. Without them the
            // prompt graph must reproduce single steps bit for bit.
            if wy {
                assert!(
                    g.kl < 0.01 && g.same_top,
                    "WY32 prefill divergence {}",
                    g.kl
                );
            } else if mma || moe_mma {
                assert!(g.kl < 0.5, "MMA prefill KL {}", g.kl);
            } else {
                assert_eq!(g.max_diff, 0.0);
            }
        }
        Ok(())
    }
}
