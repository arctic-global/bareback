// Drafter kernels against CPU references on random data.
use super::super::draft::{repack_f4, BLOCK, CONV, DKV, KEY_RUNS, RANK, TILES, TOP};
use super::*;

fn e2m1(code: u8) -> f64 {
    const VALUES: [f64; 8] = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];
    let v = VALUES[(code & 7) as usize];
    if code & 8 != 0 {
        -v
    } else {
        v
    }
}

fn e4m3(b: u8) -> f64 {
    let (e, m) = (((b >> 3) & 15) as i32, (b & 7) as f64);
    let v = if e == 0 {
        m / 512.
    } else {
        (1. + m / 8.) * 2f64.powi(e - 7)
    };
    if b & 128 != 0 {
        -v
    } else {
        v
    }
}

fn bf16_bits(v: f32) -> u16 {
    half::bf16::from_f32(v).to_bits()
}
fn bf16_value(b: u16) -> f64 {
    half::bf16::from_bits(b).to_f32() as f64
}

// y = W x per position, in f64.
fn reference_mm(w: &[f64], x: &[f32], rows: usize, cols: usize, n: usize) -> Vec<f64> {
    (0..n)
        .flat_map(|p| {
            (0..rows).map(move |r| {
                (0..cols)
                    .map(|c| w[r * cols + c] * x[p * cols + c] as f64)
                    .sum()
            })
        })
        .collect()
}

#[test]
#[ignore = "needs the GPU"]
fn f4_matrices() -> Result<()> {
    let (rows, cols) = (128usize, 512usize);
    let mut rng = fastrand::Rng::with_seed(3);
    let codes: Vec<u8> = (0..rows * cols / 2).map(|_| rng.u8(..)).collect();
    let scales: Vec<u8> = (0..rows * cols / 16)
        .map(|_| (rng.u8(4..11) << 3) | rng.u8(0..8))
        .collect();
    let global = 0.01f32;
    let w: Vec<f64> = (0..rows * cols)
        .map(|i| {
            let code = (codes[i / 2] >> (4 * (i % 2))) & 15;
            e2m1(code) * e4m3(scales[i / 16]) * global as f64
        })
        .collect();
    let mut rig = Rig::new()?;
    let wp = rig.put(&repack_f4(&codes, &scales, rows, cols))?;
    for n in [1usize, 16, 70] {
        let x: Vec<f32> = (0..n * cols).map(|_| rng.f32() * 2. - 1.).collect();
        let want = reference_mm(&w, &x, rows, cols, n);
        let xp = rig.put(&x)?;
        let qx = rig.zeros(n * cols)?;
        let qd = rig.zeros(n * cols / 32 * 8)?;
        let y = rig.zeros(n * rows * 4)?;
        if n <= 16 {
            let args = [
                P(wp),
                P(xp),
                P(y),
                I(cols as i32),
                I(rows as i32),
                I(n as i32),
                I(rows as i32),
                F(global * 0.5),
            ];
            rig.run("md_f4", (rows / 16, 1), 256, &args)?;
            let w4a16 = rel(&rig.get::<f32>(y, n * rows)?, &want);
            rig.run("md_mm_f4", (rows / 64, 1), 128, &args)?;
            let mm_f4 = rel(&rig.get::<f32>(y, n * rows)?, &want);
            eprintln!("md_f4: {n} pos {w4a16:.2e}, md_mm_f4: {mm_f4:.2e}");
            ensure!(w4a16 < 5e-3 && mm_f4 < 5e-3, "md_f4 error too large");
        }
        rig.run(
            "mg_quant",
            ((cols / 32).div_ceil(8), n),
            256,
            &[P(xp), P(qx), P(qd), I(cols as i32)],
        )?;
        rig.mm(NVFP4, wp, (qx, qd), y, (rows, cols, n), global * 0.5)?;
        let err = rel(&rig.get::<f32>(y, n * rows)?, &want);
        eprintln!("f4: {n} positions, error {err:.2e}");
        ensure!(err < 2e-2, "NVFP4 matrix error too large");
    }
    Ok(())
}

#[test]
#[ignore = "needs the GPU"]
fn bf16_matrix() -> Result<()> {
    let (rows, cols) = (64usize, EMBD);
    let mut rng = fastrand::Rng::with_seed(4);
    let w: Vec<u16> = (0..rows * cols)
        .map(|_| bf16_bits(rng.f32() - 0.5))
        .collect();
    let wf: Vec<f64> = w.iter().map(|&b| bf16_value(b)).collect();
    let mut rig = Rig::new()?;
    let wp = rig.put(&w)?;
    for n in [5usize, BLOCK] {
        let x: Vec<f32> = (0..n * cols).map(|_| rng.f32() * 2. - 1.).collect();
        let want = reference_mm(&wf, &x, rows, cols, n);
        let (xp, y) = (rig.put(&x)?, rig.zeros(n * rows * 4)?);
        rig.run(
            "md_bf16",
            (rows / 16, 1),
            256,
            &[
                P(wp),
                P(xp),
                P(y),
                I(cols as i32),
                I(rows as i32),
                I(n as i32),
                I(rows as i32),
            ],
        )?;
        let err = rel(&rig.get::<f32>(y, n * rows)?, &want);
        eprintln!("bf16: {n} positions, error {err:.2e}");
        ensure!(err < 5e-3, "BF16 matrix error too large");
    }
    Ok(())
}

#[test]
#[ignore = "needs the GPU"]
fn convolution() -> Result<()> {
    let mut rng = fastrand::Rng::with_seed(5);
    let mut r = |n: usize| -> Vec<f32> { (0..n).map(|_| rng.f32() - 0.5).collect() };
    let (x, dynamic, base, y0) = (
        r(BLOCK * EMBD),
        r(BLOCK * CONV),
        r(4 * EMBD),
        r(BLOCK * EMBD),
    );
    let mut rig = Rig::new()?;
    let (xp, dp, bp) = (rig.put(&x)?, rig.put(&dynamic)?, rig.put(&base)?);
    for side in 0..2 {
        let yp = rig.put(&y0)?;
        rig.run(
            "md_conv",
            (EMBD / 256, BLOCK),
            256,
            &[P(xp), P(dp), P(bp), P(yp), I(side), I(side)],
        )?;
        let s = side as usize;
        let want: Vec<f64> = (0..BLOCK * EMBD)
            .map(|at| {
                let (p, i) = (at / EMBD, at % EMBD);
                let weight = |tap: usize| {
                    dynamic[p * CONV + (2 * s + tap) * 416 + i / 16] as f64
                        + base[(2 * s + tap) * EMBD + i] as f64
                };
                let mut v = x[at] as f64 * weight(0);
                if p > 0 {
                    v += x[at - EMBD] as f64 * weight(1);
                }
                if side == 1 {
                    v += y0[at] as f64;
                }
                v
            })
            .collect();
        let err = rel(&rig.get::<f32>(yp, BLOCK * EMBD)?, &want);
        eprintln!("convolution side {side}: error {err:.2e}");
        ensure!(err < 1e-6, "convolution error too large");
    }
    Ok(())
}

// The 16 best ids of a row, best first, lower ids first on ties.
fn reference_top(row: &[f32]) -> Vec<i32> {
    let mut ids: Vec<usize> = (0..row.len()).collect();
    ids.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
    ids[..TOP].iter().map(|&i| i as i32).collect()
}

#[test]
#[ignore = "needs the GPU"]
fn top_candidates() -> Result<()> {
    let mut rng = fastrand::Rng::with_seed(6);
    // Coarse values, so ties occur.
    let logits: Vec<f32> = (0..BLOCK * VOCAB)
        .map(|_| (rng.f32() * 4000.).round() / 100.)
        .collect();
    let mut rig = Rig::new()?;
    let lp = rig.put(&logits)?;
    let tiles = rig.zeros(BLOCK * TILES * TOP * 8)?;
    let cand = rig.zeros(BLOCK * TOP * 4)?;
    rig.run(
        "md_top_tiles",
        (TILES, BLOCK - 1),
        256,
        &[P(lp), P(tiles), I(VOCAB as i32)],
    )?;
    rig.run("md_top_merge", (BLOCK - 1, 1), 1024, &[P(tiles), P(cand)])?;
    let got = rig.get::<i32>(cand, BLOCK * TOP)?;
    for row in 1..BLOCK {
        let want = reference_top(&logits[row * VOCAB..(row + 1) * VOCAB]);
        ensure!(
            got[row * TOP..(row + 1) * TOP] == want[..],
            "row {row}: {:?} vs {want:?}",
            &got[row * TOP..(row + 1) * TOP]
        );
    }
    eprintln!("top candidates match");
    Ok(())
}

#[test]
#[ignore = "needs the GPU"]
fn selector_walk() -> Result<()> {
    let vocab = 4096usize;
    let mut rng = fastrand::Rng::with_seed(8);
    let logits: Vec<f32> = (0..BLOCK * vocab).map(|_| rng.f32() * 4.).collect();
    let gate: Vec<f32> = (0..BLOCK * RANK).map(|_| rng.f32() - 0.5).collect();
    let mut book = || -> Vec<u16> {
        (0..vocab * RANK)
            .map(|_| bf16_bits(rng.f32() - 0.5))
            .collect()
    };
    let (prev, next) = (book(), book());
    let mut cand = vec![0i32; BLOCK * TOP];
    for row in 1..BLOCK {
        cand[row * TOP..(row + 1) * TOP]
            .copy_from_slice(&reference_top(&logits[row * vocab..(row + 1) * vocab]));
    }
    let mut tokens = vec![0i32; BLOCK];
    tokens[0] = 77;
    let mut rig = Rig::new()?;
    let (lp, cp, gp) = (rig.put(&logits)?, rig.put(&cand)?, rig.put(&gate)?);
    let (pp, np, tp) = (rig.put(&prev)?, rig.put(&next)?, rig.put(&tokens)?);
    rig.run(
        "md_walk",
        (1, 1),
        512,
        &[
            P(lp),
            P(cp),
            P(gp),
            P(pp),
            P(np),
            P(tp),
            I(vocab as i32),
            P(0),
            P(0),
        ],
    )?;
    let got = rig.get::<i32>(tp, BLOCK)?;
    for b in 1..BLOCK {
        let score = |c: usize| {
            let id = cand[b * TOP + c] as usize;
            let pred = tokens[b - 1] as usize;
            let pair: f64 = (0..RANK)
                .map(|r| {
                    bf16_value(next[id * RANK + r])
                        * bf16_value(prev[pred * RANK + r])
                        * gate[b * RANK + r] as f64
                })
                .sum();
            pair + logits[b * vocab + id] as f64
        };
        let best = (0..TOP).fold(0, |best, c| if score(c) > score(best) { c } else { best });
        tokens[b] = cand[b * TOP + best];
    }
    ensure!(got == tokens, "walk {got:?} vs {tokens:?}");
    eprintln!("selector walk matches");
    Ok(())
}

// Normed and NeoX-rotated head vectors, as the drafter's keys and queries.
fn norm_rope(x: &[f32], w: &[f32], p: usize, base: f64) -> Vec<f64> {
    let ss: f64 = x.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / 128.;
    let r = 1. / (ss + 1e-5).sqrt();
    let y: Vec<f64> = x
        .iter()
        .zip(w)
        .map(|(&v, &w)| v as f64 * r * w as f64)
        .collect();
    (0..128)
        .map(|d| {
            let j = d % 64;
            let angle = p as f64 * base.powf(-(j as f64) / 64.);
            if d < 64 {
                y[d] * angle.cos() - y[d + 64] * angle.sin()
            } else {
                y[d] * angle.cos() + y[d - 64] * angle.sin()
            }
        })
        .collect()
}

#[test]
#[ignore = "needs the GPU"]
fn block_attention() -> Result<()> {
    const RING: usize = 4096;
    let (pos, base) = (3000usize, 500000f32);
    let mut rng = fastrand::Rng::with_seed(9);
    let mut r = |n: usize| -> Vec<f32> { (0..n).map(|_| rng.f32() * 2. - 1.).collect() };
    let mut kc: Vec<u16> = r(RING * DKV).into_iter().map(bf16_bits).collect();
    let mut vc: Vec<u16> = r(RING * DKV).into_iter().map(bf16_bits).collect();
    let (q, k, v) = (r(BLOCK * Q), r(BLOCK * DKV), r(BLOCK * DKV));
    let (qn, kn) = (r(HEAD_DIM), r(HEAD_DIM));
    let mut rig = Rig::new()?;
    let (qp, kp, vp) = (rig.put(&q)?, rig.put(&k)?, rig.put(&v)?);
    let (qnp, knp) = (rig.put(&qn)?, rig.put(&kn)?);
    let (kcp, vcp) = (rig.put(&kc)?, rig.put(&vc)?);
    let posp = rig.put(&[pos as i32])?;
    let part = rig.zeros(8 * KEY_RUNS * 4 * BLOCK * HEAD_DIM * 4)?;
    let ml = rig.zeros(8 * KEY_RUNS * 4 * BLOCK * 8)?;
    let att = rig.zeros(BLOCK * Q * 4)?;
    let args = [
        P(qp),
        P(kp),
        P(vp),
        P(qnp),
        P(knp),
        P(kcp),
        P(vcp),
        P(posp),
        I(HEADS as i32),
        F(base),
    ];
    rig.run("md_qk", (BLOCK, HEADS + 8), 128, &args)?;
    rig.run(
        "md_attn",
        (8, KEY_RUNS),
        256,
        &[P(qp), P(kcp), P(vcp), P(part), P(ml), P(posp)],
    )?;
    rig.run(
        "md_merge",
        (8, 4 * BLOCK),
        128,
        &[P(part), P(ml), P(att), P(posp)],
    )?;
    // The block's keys and values, as md_qk stores them.
    for z in 0..BLOCK {
        let slot = (pos + z) % RING;
        for h in 0..8 {
            let at = z * DKV + h * HEAD_DIM;
            let key = norm_rope(&k[at..at + HEAD_DIM], &kn, pos + z, base as f64);
            for d in 0..HEAD_DIM {
                kc[slot * DKV + h * HEAD_DIM + d] = bf16_bits(key[d] as f32);
                vc[slot * DKV + h * HEAD_DIM + d] = bf16_bits(v[at + d]);
            }
        }
    }
    let mut want = vec![0f64; BLOCK * Q];
    for z in 0..BLOCK {
        let p = pos + z;
        for h in 0..HEADS {
            let at = z * Q + h * HEAD_DIM;
            let qr = norm_rope(&q[at..at + HEAD_DIM], &qn, p, base as f64);
            let kh = h / 4;
            let keys: Vec<usize> = (p + 1 - WINDOW..pos + BLOCK).collect();
            let scores: Vec<f64> = keys
                .iter()
                .map(|&key| {
                    let row = &kc[(key % RING) * DKV + kh * HEAD_DIM..][..HEAD_DIM];
                    (0..HEAD_DIM)
                        .map(|d| qr[d] * bf16_value(row[d]))
                        .sum::<f64>()
                        / (128f64).sqrt()
                })
                .collect();
            let m = scores.iter().cloned().fold(f64::MIN, f64::max);
            let e: Vec<f64> = scores.iter().map(|s| (s - m).exp()).collect();
            let l: f64 = e.iter().sum();
            for d in 0..HEAD_DIM {
                want[at + d] = keys
                    .iter()
                    .zip(&e)
                    .map(|(&key, e)| e * bf16_value(vc[(key % RING) * DKV + kh * HEAD_DIM + d]))
                    .sum::<f64>()
                    / l;
            }
        }
    }
    let err = rel(&rig.get::<f32>(att, BLOCK * Q)?, &want);
    eprintln!("block attention error {err:.2e}");
    ensure!(err < 5e-3, "block attention error too large");
    Ok(())
}

// Greedy tokens from single steps.
fn plain_greedy(m: &mut Muse, prompt: &[u32], n: usize) -> Result<Vec<u32>> {
    use crate::model::Model;
    m.begin_prompt(prompt, false, |_| Ok(()))?;
    let mut out = vec![m.greedy()?];
    while out.len() < n {
        m.step(*out.last().unwrap())?;
        out.push(m.greedy()?);
    }
    Ok(out)
}

// Greedy tokens from draft blocks of `width`, with the tokens each block gave.
fn drafted_greedy(
    m: &mut Muse,
    prompt: &[u32],
    n: usize,
    width: usize,
) -> Result<(Vec<u32>, Vec<usize>)> {
    use crate::model::Model;
    m.begin_prompt(prompt, false, |_| Ok(()))?;
    let mut out = vec![m.greedy()?];
    let mut yields = vec![];
    while out.len() < n {
        let anchor = *out.last().unwrap();
        let v = m.draft_verify(anchor, width, true, true, &[0.; 9], None)?;
        let best = v.greedy.context("no greedy rows")?;
        let mut k = 0;
        while k + 1 < width && v.block[k + 1] == best[k] {
            k += 1;
        }
        m.commit_prefix(v.start, [0; 2], &v.block[..width], k + 1)?;
        out.extend_from_slice(&v.block[1..=k]);
        out.push(best[k]);
        yields.push(k + 1);
    }
    out.truncate(n);
    Ok((out, yields))
}

#[test]
#[ignore = "needs BAREBACK_TEST_MUSE, the drafter folder in BAREBACK_TEST_MUSE_DRAFT and about 24 GB of VRAM"]
fn draft_acceptance() -> Result<()> {
    use crate::{structured::Output, thinking::Thinking};
    use serde_json::json;
    let file = FileMap::open(std::env::var("BAREBACK_TEST_MUSE")?)?;
    let tok = crate::tokenizer::Tokenizer::new(&file)?;
    let chat = |content: &str| -> Result<Vec<u32>> {
        let request = json!({"messages":[{"role":"user","content":content}]});
        let output = Output::parse_with(&request, &tok.grammar, tok.markers())?;
        tok.chat(&request["messages"], &Thinking::parse(&request)?, &output)
    };
    let dir = std::env::var("BAREBACK_TEST_MUSE_DRAFT")?;
    let mut m = Muse::load(file, Some(std::path::Path::new(&dir)))?;
    let n = 256;
    for prompt in [
        "Write a Python function that checks whether a number is prime, with a docstring and tests.",
        "Explain in a few paragraphs why the sky is blue.",
    ] {
        let ids = chat(prompt)?;
        let start = std::time::Instant::now();
        let plain = plain_greedy(&mut m, &ids, n)?;
        let plain_secs = start.elapsed().as_secs_f64();
        let start = std::time::Instant::now();
        let (drafted, yields) = drafted_greedy(&mut m, &ids, n, 16)?;
        let secs = start.elapsed().as_secs_f64();
        let same = plain.iter().zip(&drafted).take_while(|(a, b)| a == b).count();
        let mean = n as f64 / yields.len() as f64;
        eprintln!(
            "{prompt:.30}: {mean:.2} tokens per block, {:.0} tok/s drafted vs {:.0} plain, first {same} of {n} agree",
            n as f64 / secs,
            n as f64 / plain_secs
        );
        eprintln!("yields {yields:?}");
    }
    Ok(())
}

#[test]
#[ignore = "needs BAREBACK_TEST_MUSE, the drafter folder in BAREBACK_TEST_MUSE_DRAFT and about 24 GB of VRAM"]
fn sampled_acceptance() -> Result<()> {
    use crate::gpu::BlockSample;
    use crate::model::Model;
    use crate::{structured::Output, thinking::Thinking};
    use serde_json::json;
    let file = FileMap::open(std::env::var("BAREBACK_TEST_MUSE")?)?;
    let tok = crate::tokenizer::Tokenizer::new(&file)?;
    let dir = std::env::var("BAREBACK_TEST_MUSE_DRAFT")?;
    let mut m = Muse::load(file, Some(std::path::Path::new(&dir)))?;
    let request = json!({"messages":[{"role":"user","content":"Write a Python function that checks whether a number is prime, with a docstring and tests."}]});
    let output = Output::parse_with(&request, &tok.grammar, tok.markers())?;
    let ids = tok.chat(&request["messages"], &Thinking::parse(&request)?, &output)?;
    m.begin_prompt(&ids, false, |_| Ok(()))?;
    let mut rng = fastrand::Rng::with_seed(42);
    let mut cur = m.candidates(None, None, 64)?[0].0 as u32;
    let mut emitted = 1usize;
    let mut blocks = 0usize;
    let start = std::time::Instant::now();
    while emitted < 256 {
        let mut prop = [0f32; 17];
        prop[0] = 1.0;
        prop[1] = f32::from_bits(tok.end_thought());
        for x in &mut prop[2..] {
            *x = rng.f32();
        }
        let samp = BlockSample {
            top_p: 0.95,
            top_k: 64,
            draws: std::array::from_fn(|_| rng.f32()),
        };
        let mut v = m.draft_verify(cur, 16, false, false, &prop, Some(samp))?;
        blocks += 1;
        loop {
            let (id, _) = m
                .sample_verify(&mut v, &rng, 1.0, 0.95, 64)?
                .context("missing block sample")?;
            cur = id;
            emitted += 1;
            if emitted >= 256 || !v.accept(id, &mut m)? {
                break;
            }
        }
    }
    let secs = start.elapsed().as_secs_f64();
    eprintln!(
        "sampled (temp=1.0, k=64, p=0.95): {:.2} tokens/block, {:.0} tok/s",
        emitted as f64 / blocks as f64,
        emitted as f64 / secs
    );
    Ok(())
}

#[test]
#[ignore = "needs BAREBACK_TEST_MUSE, the drafter folder in BAREBACK_TEST_MUSE_DRAFT and about 24 GB of VRAM"]
fn draft_profile() -> Result<()> {
    use crate::model::Model;
    let file = FileMap::open(std::env::var("BAREBACK_TEST_MUSE")?)?;
    let dir = std::env::var("BAREBACK_TEST_MUSE_DRAFT")?;
    let mut m = Muse::load(file, Some(std::path::Path::new(&dir)))?;
    let prompt: Vec<u32> = (0..300).map(|i| 1000 + i).collect();
    m.begin_prompt(&prompt, false, |_| Ok(()))?;
    let anchor = m.greedy()?;
    // Warm up, then time whole cycles and one profiled cycle.
    let v = m.draft_verify(anchor, 16, true, true, &[0.; 9], None)?;
    m.commit_prefix(v.start, [0; 2], &v.block[..16], 1)?;
    let start = std::time::Instant::now();
    m.propose(anchor)?;
    let draft_ms = start.elapsed().as_secs_f64() * 1000.;
    eprintln!("one draft: {draft_ms:.1} ms");
    *PROFILE.lock().unwrap() = Some(vec![]);
    m.propose(anchor)?;
    print_profile("draft")
}

// Mean tokens a draft block of 16 would give along a fixed greedy answer,
// checked every `stride` tokens.
fn replay_acceptance(m: &mut Muse, prompt: &[u32], answer: &[u32], stride: usize) -> Result<f64> {
    use crate::model::Model;
    m.begin_prompt(prompt, false, |_| Ok(()))?;
    let (mut total, mut blocks, mut i) = (0, 0, 0);
    while i + BLOCK < answer.len() {
        let guess = m.propose(answer[i])?;
        let k = (1..BLOCK)
            .take_while(|&j| guess[j] == answer[i + j])
            .count();
        total += k + 1;
        blocks += 1;
        let v = m.verify_sized(&answer[i..i + BLOCK], true, true)?;
        m.commit_prefix(v.start, [0; 2], &answer[i..i + BLOCK], stride)?;
        i += stride;
    }
    Ok(total as f64 / blocks as f64)
}

#[test]
#[ignore = "needs BAREBACK_TEST_MUSE, the drafter folder in BAREBACK_TEST_MUSE_DRAFT and about 24 GB of VRAM"]
fn draft_quality() -> Result<()> {
    use crate::{structured::Output, thinking::Thinking};
    use serde_json::json;
    let file = FileMap::open(std::env::var("BAREBACK_TEST_MUSE")?)?;
    let tok = crate::tokenizer::Tokenizer::new(&file)?;
    let chat = |content: &str| -> Result<Vec<u32>> {
        let request = json!({"messages":[{"role":"user","content":content}]});
        let output = Output::parse_with(&request, &tok.grammar, tok.markers())?;
        tok.chat(&request["messages"], &Thinking::parse(&request)?, &output)
    };
    let dir = std::env::var("BAREBACK_TEST_MUSE_DRAFT")?;
    let mut m = Muse::load(file, Some(std::path::Path::new(&dir)))?;
    let mut sum = 0.;
    for prompt in [
        "Write a Python function that checks whether a number is prime, with a docstring and tests.",
        "Explain in a few paragraphs why the sky is blue.",
        "List ten countries in Europe with their capitals as a markdown table.",
    ] {
        let ids = chat(prompt)?;
        let answer = plain_greedy(&mut m, &ids, 384)?;
        let mean = replay_acceptance(&mut m, &ids, &answer, 4)?;
        eprintln!("{prompt:.30}: {mean:.2} tokens per block");
        sum += mean;
    }
    eprintln!("mean {:.2} tokens per block", sum / 3.);
    Ok(())
}

#[test]
#[ignore = "needs the GPU"]
fn bf16_speed() -> Result<()> {
    let mut rig = Rig::new()?;
    warm_up(&rig)?;
    for (rows, cols) in [(CONV, EMBD), (EMBD, 5 * EMBD)] {
        let w = rig.zeros(rows * cols * 2)?;
        let x = rig.zeros(BLOCK * cols * 4)?;
        let y = rig.zeros(BLOCK * rows * 4)?;
        for n in [1usize, BLOCK] {
            let args = [
                P(w),
                P(x),
                P(y),
                I(cols as i32),
                I(rows as i32),
                I(n as i32),
                I(rows as i32),
            ];
            rig.run("md_bf16", (rows / 16, 1), 256, &args)?;
            let start = std::time::Instant::now();
            for _ in 0..20 {
                rig.run("md_bf16", (rows / 16, 1), 256, &args)?;
            }
            let ms = start.elapsed().as_secs_f64() * 1000. / 20.;
            let gbs = (rows * cols * 2) as f64 / ms / 1e6;
            eprintln!("bf16 {rows}x{cols} n={n}: {ms:.3} ms, {gbs:.0} GB/s");
        }
    }
    Ok(())
}

// Wall time of the parts of a drafted cycle: drafting, then checking 16.
#[test]
#[ignore = "needs BAREBACK_TEST_MUSE, the drafter folder in BAREBACK_TEST_MUSE_DRAFT and about 24 GB of VRAM"]
fn cycle_profile() -> Result<()> {
    use crate::model::Model;
    use std::time::Instant;
    let file = FileMap::open(std::env::var("BAREBACK_TEST_MUSE")?)?;
    let dir = std::env::var("BAREBACK_TEST_MUSE_DRAFT")?;
    let mut m = Muse::load(file, Some(std::path::Path::new(&dir)))?;
    let prompt: Vec<u32> = (1000..1600).collect();
    m.begin_prompt(&prompt, false, |_| Ok(()))?;
    let mut anchor = m.greedy()?;
    let (mut draft, mut check, mut step) = (0., 0., 0.);
    let cycles = 30;
    for _ in 0..cycles {
        let t = Instant::now();
        let mut block = m.propose(anchor)?;
        draft += t.elapsed().as_secs_f64();
        block[0] = anchor;
        let t = Instant::now();
        let v = m.verify(&block, true)?;
        check += t.elapsed().as_secs_f64();
        anchor = v.greedy.context("no greedy rows")?[0];
        m.commit_prefix(v.start, [0; 2], &block, 1)?;
        let t = Instant::now();
        m.forward(anchor)?;
        anchor = m.greedy()?;
        step += t.elapsed().as_secs_f64();
    }
    let ms = |s: f64| s * 1000. / cycles as f64;
    eprintln!(
        "draft {:.1} ms, check 16 {:.1} ms, one step {:.1} ms",
        ms(draft),
        ms(check),
        ms(step)
    );
    Ok(())
}
