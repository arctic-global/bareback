use super::*;
use crate::{structured::Output, thinking::Thinking, tokenizer::Tokenizer};
use half::f16;
use serde_json::json;

// The delta rule for one value column of one head, as nemochonk.cpp runs it.
// `gate` is [beta of the three updates, alpha + dt].
fn gdp_column(m: &[f32], gate: [f32; 4], a: f32, state: &mut [f32], h: usize, j: usize) -> f32 {
    let unit = |x: &[f32]| {
        let r = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
        x.iter().map(|v| v * r).collect::<Vec<_>>()
    };
    let sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());
    let decay = (gate[3].exp().ln_1p() * a).exp();
    for v in state.iter_mut() {
        *v *= decay;
    }
    for (r, b) in gate[..3].iter().enumerate() {
        let k = unit(&m[EMBD + (r * 24 + h) * 128..][..128]);
        let mem: f32 = state.iter().zip(&k).map(|(s, k)| s * k).sum();
        let d = (m[4 * EMBD + (r * 24 + h) * 64 + j] - mem) * sigmoid(*b);
        state.iter_mut().zip(&k).for_each(|(s, k)| *s += k * d);
    }
    let q = unit(&m[h * 128..][..128]);
    state.iter().zip(&q).map(|(s, q)| s * q).sum::<f32>() / 128f32.sqrt()
}

#[test]
#[ignore = "needs the GPU"]
fn gdp_kernel_matches_the_delta_rule() -> Result<()> {
    let mut rng = fastrand::Rng::with_seed(5);
    let mut rand = |n: usize, scale: f32| -> Vec<f32> {
        (0..n).map(|_| (rng.f32() * 2.0 - 1.0) * scale).collect()
    };
    let (mixed, beta, alpha) = (rand(16896, 1.0), rand(72, 2.0), rand(24, 2.0));
    let (dt, state) = (rand(24, 1.0), rand(24 * 64 * 128, 0.5));
    let a: Vec<f32> = rand(24, 1.0).iter().map(|v| -v.abs() - 0.1).collect();
    let (stream, module) = crate::gpu::compile()?;
    let up = |x: &[f32]| stream.memcpy_stod(x);
    let (dm, db, dal, ddt, da) = (up(&mixed)?, up(&beta)?, up(&alpha)?, up(&dt)?, up(&a)?);
    let mut dstate = up(&state)?;
    let mut dout = stream.alloc_zeros::<f32>(1536)?;
    let f = module.load_function("nc_gdp")?;
    let mut call = stream.launch_builder(&f);
    call.arg(&dm).arg(&db).arg(&dal).arg(&ddt).arg(&da);
    call.arg(&mut dstate).arg(&mut dout);
    let config = LaunchConfig {
        grid_dim: (24, 8, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe { call.launch(config) }?;
    let (got_state, got_out) = (stream.memcpy_dtov(&dstate)?, stream.memcpy_dtov(&dout)?);
    let mut want_state = state.clone();
    for h in 0..24 {
        for j in 0..64 {
            let gates = [beta[h], beta[24 + h], beta[48 + h], alpha[h] + dt[h]];
            let column = &mut want_state[(h * 64 + j) * 128..][..128];
            let want = gdp_column(&mixed, gates, a[h], column, h, j);
            let got = got_out[h * 64 + j];
            ensure!((got - want).abs() < 1e-4, "output {h}/{j}: {got} vs {want}");
        }
    }
    let worst = got_state
        .iter()
        .zip(&want_state)
        .map(|(g, w)| (g - w).abs())
        .fold(0f32, f32::max);
    ensure!(worst < 1e-4, "state differs by {worst}");
    Ok(())
}

// A prompt past the indexer's 2,048 positions, synchronized after every token
// so a fault names its position.
#[test]
#[ignore = "needs the NemoChonk GGUF in BAREBACK_TEST_NEMO and the GPU"]
fn long_prompt_runs_past_the_indexer_limit() -> Result<()> {
    let file = FileMap::open(std::env::var("BAREBACK_TEST_NEMO")?)?;
    let tok = Tokenizer::new(&file)?;
    let request = json!({});
    let output = Output::parse(&request, &tok.grammar)?;
    let text = include_str!("../../../README.md");
    let messages = json!([{"role": "user", "content": text}]);
    let mut ids = tok.chat(&messages, &Thinking::parse(&request)?, &output)?;
    ensure!(ids.len() > TOP_K + 64, "README too short for this test");
    ids.truncate(TOP_K + 64);
    let mut m = Nemo::load(file)?;
    m.usage
        .save_to(std::env::temp_dir().join("bareback-test.experts"));
    for (pos, &t) in ids.iter().enumerate() {
        m.forward(t)?;
        m.stream
            .synchronize()
            .with_context(|| format!("position {pos}"))?;
    }
    let logits = m.logits()?;
    ensure!(logits.iter().all(|v| v.is_finite()), "nonfinite logits");
    Ok(())
}

// Times nc_mv_q8 at the model's shapes on synthetic weights.
#[test]
#[ignore = "needs the GPU; prints timings"]
fn q8_matvec_bandwidth() -> Result<()> {
    let (stream, module) = crate::gpu::compile()?;
    let f = module.load_function("nc_mv_q8")?;
    let shapes = [
        (EMBD, VOCAB),
        (EMBD, 9216),
        (EMBD, 4096),
        (1536, EMBD),
        (12288, EMBD),
    ];
    for (cols, rows) in shapes {
        let bytes = rows * cols / 32 * 34;
        let w = stream.alloc_zeros::<u8>(bytes)?;
        let x = stream.alloc_zeros::<f32>(cols)?;
        let mut y = stream.alloc_zeros::<f32>(rows)?;
        let config = LaunchConfig {
            grid_dim: (rows.div_ceil(8) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (c, r, add) = (cols as i32, rows as i32, 0i32);
        let mut launch = || -> Result<()> {
            let mut call = stream.launch_builder(&f);
            call.arg(&w).arg(&x).arg(&mut y).arg(&c).arg(&r).arg(&add);
            unsafe { call.launch(config) }?;
            Ok(())
        };
        launch()?;
        stream.synchronize()?;
        let reps = 50;
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            launch()?;
        }
        stream.synchronize()?;
        let secs = t0.elapsed().as_secs_f64() / reps as f64;
        eprintln!(
            "{cols:>6} x {rows:>6}: {:8.1} us, {:6.0} GB/s",
            secs * 1e6,
            bytes as f64 / secs / 1e9
        );
    }
    Ok(())
}

// Repacked Q8_0 matvec against a CPU dot product of the file's blocks.
#[test]
#[ignore = "needs the GPU"]
fn repacked_q8_matvec_matches_the_cpu() -> Result<()> {
    let (cols, rows) = (1536, 72);
    let mut rng = fastrand::Rng::with_seed(9);
    let mut w = Vec::with_capacity(rows * cols / 32 * 34);
    for _ in 0..rows * cols / 32 {
        w.extend(f16::from_f32(rng.f32() * 0.02 + 0.001).to_le_bytes());
        w.extend((0..32).map(|_| rng.u8(..)));
    }
    let x: Vec<f32> = (0..cols).map(|_| rng.f32() * 2.0 - 1.0).collect();
    let want: Vec<f32> = w
        .chunks(cols / 32 * 34)
        .map(|row| {
            row.chunks(34)
                .zip(x.chunks(32))
                .map(|(b, xb)| {
                    let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
                    let s: f32 = b[2..]
                        .iter()
                        .zip(xb)
                        .map(|(q, v)| *q as i8 as f32 * v)
                        .sum();
                    d * s
                })
                .sum()
        })
        .collect();
    let (stream, module) = crate::gpu::compile()?;
    let src = stream.memcpy_stod(&w)?;
    let mut packed = stream.alloc_zeros::<u8>(w.len())?;
    let dx = stream.memcpy_stod(&x)?;
    let mut y = stream.alloc_zeros::<f32>(rows)?;
    let (c, r, add) = (cols as i32, rows as i32, 0i32);
    let config = |blocks: usize| LaunchConfig {
        grid_dim: (blocks as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let repack = module.load_function("nc_repack_q8")?;
    let mut call = stream.launch_builder(&repack);
    call.arg(&src).arg(&mut packed).arg(&r).arg(&c);
    unsafe { call.launch(config((rows * cols / 32).div_ceil(256))) }?;
    let mv = module.load_function("nc_mv_q8")?;
    let mut call = stream.launch_builder(&mv);
    call.arg(&packed)
        .arg(&dx)
        .arg(&mut y)
        .arg(&c)
        .arg(&r)
        .arg(&add);
    unsafe { call.launch(config(rows.div_ceil(8))) }?;
    let got = stream.memcpy_dtov(&y)?;
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        ensure!(
            (g - w).abs() <= 1e-4 * w.abs().max(1.0),
            "row {i}: {g} vs {w}"
        );
    }
    Ok(())
}

// GPU time per token of each part of the pass, every part captured as its own
// graph over all layers, after a short prompt.
#[test]
#[ignore = "needs the NemoChonk GGUF in BAREBACK_TEST_NEMO and the GPU; prints timings"]
fn profile_token_pass() -> Result<()> {
    let file = FileMap::open(std::env::var("BAREBACK_TEST_NEMO")?)?;
    let mut m = Nemo::load(file)?;
    m.usage
        .save_to(std::env::temp_dir().join("bareback-test.experts"));
    for t in 1000..1256 {
        m.forward(t)?;
    }
    let moes = || {
        m.layers.iter().filter_map(|l| match &l.ffn {
            Some((_, Ffn::Moe(x))) => Some(x),
            _ => None,
        })
    };
    let s = &m.s;
    let parts: Vec<(&str, CudaGraph)> = vec![
        ("whole pass", m.record(false)?),
        (
            "stream read/write",
            m.capture(|| {
                for l in &m.layers {
                    m.read(&l.attn, s.cur)?;
                    m.write(&l.attn)?;
                    if let Some((mix, _)) = &l.ffn {
                        m.read(mix, s.cur)?;
                        m.write(mix)?;
                    }
                }
                Ok(())
            })?,
        ),
        (
            "recurrent (GDP)",
            m.capture(|| {
                for l in &m.layers {
                    if let Mixer::Gdp(g) = &l.mixer {
                        m.gdp(g)?;
                    }
                }
                Ok(())
            })?,
        ),
        (
            "attention (MQA)",
            m.capture(|| {
                for l in &m.layers {
                    if let Mixer::Mqa(a) = &l.mixer {
                        m.mqa(a, false)?;
                    }
                }
                Ok(())
            })?,
        ),
        (
            "dense FFN",
            m.capture(|| {
                for l in &m.layers {
                    if let Some((_, Ffn::Dense { up, down })) = &l.ffn {
                        m.dense(*up, *down)?;
                    }
                }
                Ok(())
            })?,
        ),
        (
            "MoE total",
            m.capture(|| moes().try_for_each(|x| m.moe(x)))?,
        ),
        (
            "  routed experts",
            m.capture(|| moes().try_for_each(|x| m.experts(&x.up, &x.down)))?,
        ),
        (
            "  router",
            m.capture(|| {
                moes().try_for_each(|x| {
                    let w = MV_ROWS_PER_BLOCK as u32 * 32;
                    let args = [
                        Arg::P(x.gate),
                        Arg::P(s.shortcut),
                        Arg::P(s.router),
                        Arg::I(EMBD as i32),
                        Arg::I(512),
                    ];
                    m.run("nc_mv_f32", (512 / MV_ROWS_PER_BLOCK, 1), w, &args)
                })
            })?,
        ),
        (
            "  route top-10",
            m.capture(|| {
                moes().try_for_each(|x| {
                    let args = [
                        Arg::P(s.router),
                        Arg::P(x.bias),
                        Arg::P(x.slot),
                        Arg::P(x.count),
                        Arg::P(s.ids),
                        Arg::P(s.wts),
                        Arg::F(m.scale),
                    ];
                    m.run("nc_route", (1, 1), 32, &args)
                })
            })?,
        ),
        (
            "  latent down+up",
            m.capture(|| {
                moes().try_for_each(|x| {
                    m.mv(x.latent_down, s.shortcut, s.latent, EMBD, 768, false)?;
                    m.mv(x.latent_up, s.routed, s.update, 768, EMBD, true)
                })
            })?,
        ),
        (
            "  shared expert",
            m.capture(|| {
                moes().try_for_each(|x| {
                    m.mv(x.shared_up, s.cur, s.wide, EMBD, 4096, false)?;
                    m.run(
                        "nc_act",
                        (4096 / 256, 1),
                        256,
                        &[Arg::P(s.wide), Arg::I(4096)],
                    )?;
                    m.mv(x.shared_down, s.wide, s.update, 4096, EMBD, false)
                })
            })?,
        ),
        (
            "  mix",
            m.capture(|| {
                moes().try_for_each(|x| {
                    let args = [
                        Arg::P(s.eout),
                        Arg::P(s.wts),
                        Arg::P(x.routed_norm),
                        Arg::P(s.routed),
                    ];
                    m.run("nc_moe_mix", (1, 1), 768, &args)
                })
            })?,
        ),
        (
            "output head",
            m.capture(|| {
                m.read(&m.head, s.cur)?;
                m.mv(m.output, s.cur, s.logits, EMBD, VOCAB, false)
            })?,
        ),
    ];
    for (label, g) in &parts {
        for _ in 0..5 {
            g.launch()?;
        }
        m.stream.synchronize()?;
        let reps = 40;
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            g.launch()?;
        }
        m.stream.synchronize()?;
        let ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
        eprintln!("{label:<20} {ms:7.3} ms");
    }
    Ok(())
}

// The router's picks and weights against a CPU top-10 of sigmoid + bias.
#[test]
#[ignore = "needs the GPU"]
fn route_matches_a_cpu_top_10() -> Result<()> {
    let mut rng = fastrand::Rng::with_seed(3);
    let logits: Vec<f32> = (0..EXPERTS).map(|_| rng.f32() * 8.0 - 4.0).collect();
    let bias: Vec<f32> = (0..EXPERTS).map(|_| rng.f32() * 0.2).collect();
    let slot: Vec<i32> = (0..EXPERTS as i32).rev().collect();
    let prob: Vec<f32> = logits.iter().map(|x| 1.0 / (1.0 + (-x).exp())).collect();
    let mut order: Vec<usize> = (0..EXPERTS).collect();
    order.sort_by(|&a, &b| {
        (prob[b] + bias[b])
            .total_cmp(&(prob[a] + bias[a]))
            .then(a.cmp(&b))
    });
    let top = &order[..10];
    let sum: f32 = top.iter().map(|&e| prob[e]).sum();
    let (stream, module) = crate::gpu::compile()?;
    let (dl, db, ds) = (
        stream.memcpy_stod(&logits)?,
        stream.memcpy_stod(&bias)?,
        stream.memcpy_stod(&slot)?,
    );
    let mut count = stream.alloc_zeros::<u32>(EXPERTS)?;
    let mut ids = stream.alloc_zeros::<i32>(10)?;
    let mut wts = stream.alloc_zeros::<f32>(10)?;
    let scale = 2.0f32;
    let f = module.load_function("nc_route")?;
    let mut call = stream.launch_builder(&f);
    call.arg(&dl)
        .arg(&db)
        .arg(&ds)
        .arg(&mut count)
        .arg(&mut ids)
        .arg(&mut wts)
        .arg(&scale);
    let config = LaunchConfig {
        grid_dim: (1, 1, 1),
        block_dim: (32, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe { call.launch(config) }?;
    let (ids, wts, count) = (
        stream.memcpy_dtov(&ids)?,
        stream.memcpy_dtov(&wts)?,
        stream.memcpy_dtov(&count)?,
    );
    for (k, &e) in top.iter().enumerate() {
        ensure!(
            ids[k] == slot[e],
            "pick {k}: slot {} vs {}",
            ids[k],
            slot[e]
        );
        let want = prob[e] / sum * scale;
        ensure!(
            (wts[k] - want).abs() < 1e-5,
            "weight {k}: {} vs {want}",
            wts[k]
        );
        ensure!(count[e] == 1, "expert {e} counted {}", count[e]);
    }
    ensure!(count.iter().sum::<u32>() == 10);
    Ok(())
}
