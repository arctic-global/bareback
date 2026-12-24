// Kernel checks against CPU references on random data. They need only the
// GPU, not the model file.
use super::{Arg::*, *};
use cudarc::driver::{DevicePtr, DeviceRepr};
use half::f16;

// Per-kernel times, collected while PROFILE is on: each launch waits for the GPU.
static PROFILE: std::sync::Mutex<Option<Vec<(String, f64)>>> = std::sync::Mutex::new(None);

pub(super) fn profiling() -> bool {
    PROFILE.lock().unwrap().is_some()
}
pub(super) fn profile_start(stream: &Arc<CudaStream>) -> Result<Option<std::time::Instant>> {
    if PROFILE.lock().unwrap().is_none() {
        return Ok(None);
    }
    stream.synchronize()?;
    Ok(Some(std::time::Instant::now()))
}
pub(super) fn profile_end(
    stream: &Arc<CudaStream>,
    name: &str,
    grid: (usize, usize, usize),
    started: Option<std::time::Instant>,
) -> Result<()> {
    if let Some(t) = started {
        stream.synchronize()?;
        let key = format!("{name} {}x{}x{}", grid.0, grid.1, grid.2);
        if let Some(list) = PROFILE.lock().unwrap().as_mut() {
            list.push((key, t.elapsed().as_secs_f64() * 1000.));
        }
    }
    Ok(())
}

struct Rig {
    stream: Arc<CudaStream>,
    module: Arc<CudaModule>,
    keep: Vec<CudaSlice<u8>>,
}

impl Rig {
    fn new() -> Result<Self> {
        let (stream, module) = crate::gpu::compile()?;
        Ok(Self {
            stream,
            module,
            keep: vec![],
        })
    }
    fn zeros(&mut self, bytes: usize) -> Result<u64> {
        let s = self.stream.alloc_zeros::<u8>(bytes.max(4))?;
        let p = s.device_ptr(&self.stream).0;
        self.keep.push(s);
        Ok(p)
    }
    fn put<T: DeviceRepr>(&mut self, data: &[T]) -> Result<u64> {
        let p = self.zeros(std::mem::size_of_val(data))?;
        unsafe { cudarc::driver::result::memcpy_htod_async(p, data, self.stream.cu_stream()) }?;
        Ok(p)
    }
    fn get<T: DeviceRepr + Default + Clone>(&self, p: u64, n: usize) -> Result<Vec<T>> {
        let mut out = vec![T::default(); n];
        unsafe { cudarc::driver::result::memcpy_dtoh_async(&mut out, p, self.stream.cu_stream()) }?;
        self.stream.synchronize()?;
        Ok(out)
    }
    fn run(&self, name: &str, grid: (usize, usize), block: u32, args: &[Arg]) -> Result<()> {
        self.run3(name, (grid.0, grid.1, 1), block, args)
    }
    fn run3(
        &self,
        name: &str,
        grid: (usize, usize, usize),
        block: u32,
        args: &[Arg],
    ) -> Result<()> {
        self.launch(name, grid, block, 0, args)
    }
    // The batched matrix kernel as the engine launches it, for (rows, cols, n);
    // y starts at zero.
    fn mm(
        &self,
        kind: u32,
        w: u64,
        act: (u64, u64),
        y: u64,
        shape: (usize, usize, usize),
        scale: f32,
    ) -> Result<()> {
        let (rows, cols, n) = shape;
        let s = mm_shape(kind, rows, cols, n);
        unsafe {
            cudarc::driver::result::memset_d8_async(y, 0, n * rows * 4, self.stream.cu_stream())
        }?;
        if n <= 4 && kind != NVFP4 && rows >= 512 {
            let name = if kind == Q6K {
                "mg_mvn_q6k"
            } else {
                "mg_mvn_q4k"
            };
            let args = [
                P(w),
                P(act.0),
                P(act.1),
                P(y),
                I(cols as i32),
                I(rows as i32),
                I(n as i32),
                I(rows as i32),
            ];
            return self.launch(name, (rows.div_ceil(4), 1, 1), 128, 0, &args);
        }
        let name = if s.wide {
            "mg_mm128_q4k"
        } else {
            match (n <= 16, n <= 32, kind) {
                (true, _, Q4K) => "mg_mm16_q4k",
                (true, _, Q6K) => "mg_mm16_q6k",
                (true, _, _) => "mg_mm16_f4",
                (false, true, Q4K) => "mg_mm32_q4k",
                (false, true, Q6K) => "mg_mm32_q6k",
                (_, _, Q4K) => "mg_mm_q4k",
                (_, _, Q6K) => "mg_mm_q6k",
                _ => "mg_mm_f4",
            }
        };
        let mut args = vec![
            P(w),
            P(act.0),
            P(act.1),
            P(y),
            I(cols as i32),
            I(rows as i32),
            I(n as i32),
            I(rows as i32),
        ];
        if kind == NVFP4 {
            args.push(F(scale));
        }
        self.launch(name, s.grid, s.threads, s.smem, &args)
    }
    fn launch(
        &self,
        name: &str,
        grid: (usize, usize, usize),
        block: u32,
        smem: u32,
        args: &[Arg],
    ) -> Result<()> {
        let f = self.module.load_function(name)?;
        if smem > 0 {
            use cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES;
            f.set_attribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 96 << 10)?;
        }
        let mut call = self.stream.launch_builder(&f);
        for a in args {
            match a {
                P(p) => call.arg(p),
                I(i) => call.arg(i),
                F(x) => call.arg(x),
            };
        }
        let config = LaunchConfig {
            grid_dim: (grid.0 as u32, grid.1 as u32, grid.2 as u32),
            block_dim: (block, 1, 1),
            shared_mem_bytes: smem,
        };
        unsafe { call.launch(config) }?;
        self.stream.synchronize()?;
        Ok(())
    }
}

fn q6k_block(b: &[u8], out: &mut [f32]) {
    let d = f16::from_le_bytes([b[208], b[209]]).to_f32();
    for h in 0..2 {
        let (ql, qh, sc) = (&b[64 * h..], &b[128 + 32 * h..], &b[192 + 8 * h..]);
        for l in 0..32 {
            let is = l / 16;
            let q = [
                (ql[l] & 15) | ((qh[l] & 3) << 4),
                (ql[l + 32] & 15) | (((qh[l] >> 2) & 3) << 4),
                (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4),
                (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4),
            ];
            for k in 0..4 {
                let s = sc[is + 2 * k] as i8 as f32;
                out[128 * h + 32 * k + l] = d * s * (q[k] as i32 - 32) as f32;
            }
        }
    }
}

fn random_blocks(kind: u32, blocks: usize, rng: &mut fastrand::Rng) -> Vec<u8> {
    let size = if kind == Q4K { 144 } else { 210 };
    let mut out: Vec<u8> = (0..blocks * size).map(|_| rng.u8(..)).collect();
    for b in out.chunks_mut(size) {
        let d = f16::from_f32(rng.f32() * 0.01).to_le_bytes();
        let m = f16::from_f32(rng.f32() * 0.01).to_le_bytes();
        if kind == Q4K {
            b[..2].copy_from_slice(&d);
            b[2..4].copy_from_slice(&m);
        } else {
            b[208..].copy_from_slice(&d);
        }
    }
    out
}

fn dequant(kind: u32, raw: &[u8], values: usize) -> Vec<f32> {
    let size = if kind == Q4K { 144 } else { 210 };
    let mut out = vec![0f32; values];
    for (b, chunk) in raw.chunks(size).enumerate() {
        let dst = &mut out[256 * b..256 * (b + 1)];
        if kind == Q4K {
            q4k_block(chunk, dst)
        } else {
            q6k_block(chunk, dst)
        }
    }
    out
}

// Relative error of `got` against `want`.
fn rel(got: &[f32], want: &[f64]) -> f64 {
    let num: f64 = got
        .iter()
        .zip(want)
        .map(|(g, w)| (*g as f64 - w).powi(2))
        .sum();
    let den: f64 = want.iter().map(|w| w * w).sum();
    (num / den).sqrt()
}

fn upload_matrix(rig: &mut Rig, kind: u32, raw: &[u8]) -> Result<u64> {
    let p = rig.put(raw)?;
    if kind == Q4K {
        return Ok(p);
    }
    let blocks = raw.len() / 210;
    let dst = rig.zeros(blocks * 224)?;
    let b = blocks as u64;
    let f = rig.module.load_function("mg_repack_q6k")?;
    let mut call = rig.stream.launch_builder(&f);
    call.arg(&p).arg(&dst).arg(&b);
    let config = LaunchConfig {
        grid_dim: (blocks.div_ceil(256) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe { call.launch(config) }?;
    Ok(dst)
}

fn check_matrix(kind: u32) -> Result<()> {
    let (rows, cols, n) = (128usize, 512usize, 70usize);
    let mut rng = fastrand::Rng::with_seed(7);
    let raw = random_blocks(kind, rows * cols / 256, &mut rng);
    let w = dequant(kind, &raw, rows * cols);
    let x: Vec<f32> = (0..n * cols).map(|_| rng.f32() * 2. - 1.).collect();
    let want: Vec<f64> = (0..n)
        .flat_map(|p| {
            let (x, w) = (&x, &w);
            (0..rows).map(move |r| {
                (0..cols)
                    .map(|c| w[r * cols + c] as f64 * x[p * cols + c] as f64)
                    .sum()
            })
        })
        .collect();
    let mut rig = Rig::new()?;
    let wp = upload_matrix(&mut rig, kind, &raw)?;
    let xp = rig.put(&x)?;
    let qx = rig.zeros(n * cols)?;
    let qd = rig.zeros(n * cols / 32 * 8)?;
    let y = rig.zeros(n * rows * 4)?;
    rig.run(
        "mg_quant",
        ((cols / 32).div_ceil(8), n),
        256,
        &[P(xp), P(qx), P(qd), I(cols as i32)],
    )?;
    let k = if kind == Q4K { "q4k" } else { "q6k" };
    let mv_args = [
        P(wp),
        P(qx),
        P(qd),
        P(y),
        I(cols as i32),
        I(rows as i32),
        I(0),
    ];
    rig.run(&format!("mg_mv_{k}"), (rows / 4, 1), 128, &mv_args)?;
    let one = rel(&rig.get::<f32>(y, rows)?, &want[..rows]);
    rig.mm(kind, wp, (qx, qd), y, (rows, cols, 16), 1.)?;
    let small = rel(&rig.get::<f32>(y, 16 * rows)?, &want[..16 * rows]);
    rig.mm(kind, wp, (qx, qd), y, (rows, cols, n), 1.)?;
    let all = rel(&rig.get::<f32>(y, n * rows)?, &want);
    eprintln!("{k}: one {one:.2e}, 16 {small:.2e}, {n} {all:.2e}");
    ensure!(
        one < 1e-2 && small < 1e-2 && all < 1e-2,
        "{k} error too large"
    );
    Ok(())
}

#[test]
#[ignore = "needs the GPU"]
fn q4k_matrices() -> Result<()> {
    check_matrix(Q4K)
}

#[test]
#[ignore = "needs the GPU"]
fn q6k_matrices() -> Result<()> {
    check_matrix(Q6K)
}

fn bits(v: &[f16]) -> Vec<u16> {
    v.iter().map(|h| h.to_bits()).collect()
}

fn sigmoid(x: f64) -> f64 {
    1. / (1. + (-x).exp())
}

// Attention of query position p (heads in q) over cached keys, gated.
#[allow(clippy::too_many_arguments)]
fn reference_attention(
    q: &[f32],
    kc: &[f16],
    vc: &[f16],
    gate: &[f32],
    p: usize,
    window: usize,
    out: &mut Vec<f64>,
) {
    let first = if window > 0 {
        (p + 1).saturating_sub(window)
    } else {
        0
    };
    for h in 0..HEADS {
        let kh = h / 16;
        let qh = &q[h * HEAD_DIM..][..HEAD_DIM];
        let scores: Vec<f64> = (first..=p)
            .map(|k| {
                let kr = &kc[(k * KV_HEADS + kh) * HEAD_DIM..][..HEAD_DIM];
                qh.iter()
                    .zip(kr)
                    .map(|(a, b)| *a as f64 * b.to_f64())
                    .sum::<f64>()
                    / (HEAD_DIM as f64).sqrt()
            })
            .collect();
        let m = scores.iter().cloned().fold(f64::MIN, f64::max);
        let e: Vec<f64> = scores.iter().map(|s| (s - m).exp()).collect();
        let z: f64 = e.iter().sum();
        for d in 0..HEAD_DIM {
            let o: f64 = (first..=p)
                .zip(&e)
                .map(|(k, w)| w * vc[(k * KV_HEADS + kh) * HEAD_DIM + d].to_f64())
                .sum::<f64>()
                / z;
            out.push(o * sigmoid(gate[h * HEAD_DIM + d] as f64));
        }
    }
}

fn check_attention(window: usize) -> Result<()> {
    let (keys, pos0, n) = (5200usize, 5180usize, 20usize);
    let mut rng = fastrand::Rng::with_seed(11);
    let mut h = || f16::from_f32(rng.f32() * 2. - 1.);
    let kc: Vec<f16> = (0..keys * KV).map(|_| h()).collect();
    let vc: Vec<f16> = (0..keys * KV).map(|_| h()).collect();
    let q: Vec<f32> = (0..n * Q).map(|_| (rng.f32() * 2. - 1.) * 3.).collect();
    let qkg: Vec<f32> = (0..n * QKG).map(|_| rng.f32() * 4. - 2.).collect();
    let mut want = vec![];
    for z in 0..n {
        let gate = &qkg[z * QKG + Q + KV..][..Q];
        reference_attention(
            &q[z * Q..][..Q],
            &kc,
            &vc,
            gate,
            pos0 + z,
            window,
            &mut want,
        );
    }
    let mut rig = Rig::new()?;
    let (kp, vp) = (rig.put(&bits(&kc))?, rig.put(&bits(&vc))?);
    let (qp, gp) = (rig.put(&q)?, rig.put(&qkg)?);
    let out = rig.zeros(n * Q * 4)?;
    let pos = rig.put(&[pos0 as i32])?;
    let local = (window > 0) as i32;
    rig.run(
        "mg_attn_prompt",
        (n.div_ceil(8), KV_HEADS),
        256,
        &[
            P(qp),
            P(kp),
            P(vp),
            P(gp),
            P(out),
            P(pos),
            I(n as i32),
            I(window as i32),
            I(local),
            I(QKG as i32),
        ],
    )?;
    let prompt = rel(&rig.get::<f32>(out, n * Q)?, &want);
    // The last position alone, through the split kernels.
    let last = pos0 + n - 1;
    let lp = rig.put(&[last as i32])?;
    let ql = rig.put(&q[(n - 1) * Q..])?;
    let gl = rig.put(&qkg[(n - 1) * QKG..])?;
    let part = rig.zeros(KV_HEADS * SPLITS * 4 * 16 * HEAD_DIM * 4)?;
    let ml = rig.zeros(KV_HEADS * SPLITS * 4 * 16 * 8)?;
    rig.run(
        "mg_attn_split",
        (SPLITS, KV_HEADS),
        128,
        &[
            P(ql),
            P(kp),
            P(vp),
            P(part),
            P(ml),
            P(lp),
            I(window as i32),
            I(local),
        ],
    )?;
    rig.run(
        "mg_attn_merge",
        (HEADS, 1),
        HEAD_DIM as u32,
        &[
            P(part),
            P(ml),
            P(gl),
            P(out),
            P(0),
            P(0),
            P(lp),
            I(window as i32),
            I(QKG as i32),
        ],
    )?;
    let token = rel(&rig.get::<f32>(out, Q)?, &want[(n - 1) * Q..]);
    // All positions at once, as a verified block does.
    let args = [
        P(qp),
        P(kp),
        P(vp),
        P(part),
        P(ml),
        P(pos),
        I(window as i32),
        I(local),
    ];
    rig.run3("mg_attn_split", (SPLITS / n, KV_HEADS, n), 128, &args)?;
    let merge = [
        P(part),
        P(ml),
        P(gp),
        P(out),
        P(0),
        P(0),
        P(pos),
        I(window as i32),
        I(QKG as i32),
    ];
    rig.run("mg_attn_merge", (HEADS, n), HEAD_DIM as u32, &merge)?;
    let block = rel(&rig.get::<f32>(out, n * Q)?, &want);
    eprintln!("window {window}: prompt {prompt:.2e}, token {token:.2e}, block {block:.2e}");
    ensure!(
        prompt < 2e-2 && token < 2e-2 && block < 2e-2,
        "attention error too large"
    );
    Ok(())
}

#[test]
#[ignore = "needs the GPU"]
fn global_attention() -> Result<()> {
    check_attention(0)
}

#[test]
#[ignore = "needs the GPU"]
fn window_attention() -> Result<()> {
    check_attention(WINDOW)
}

#[test]
#[ignore = "needs the GPU"]
fn norm_and_rope() -> Result<()> {
    let (n, pos0, base) = (3usize, 1000usize, 500000f32);
    let mut rng = fastrand::Rng::with_seed(5);
    let qkg: Vec<f32> = (0..n * QKG).map(|_| rng.f32() * 2. - 1.).collect();
    let v: Vec<f32> = (0..n * KV).map(|_| rng.f32() * 2. - 1.).collect();
    let qn: Vec<f32> = (0..HEAD_DIM).map(|_| rng.f32() + 0.5).collect();
    let kn = vec![1f32; HEAD_DIM];
    let mut rig = Rig::new()?;
    let (gp, vp, qnp, knp) = (rig.put(&qkg)?, rig.put(&v)?, rig.put(&qn)?, rig.put(&kn)?);
    let q = rig.zeros(n * Q * 4)?;
    let kc = rig.zeros((pos0 + n) * KV * 2)?;
    let vc = rig.zeros((pos0 + n) * KV * 2)?;
    let pos = rig.put(&[pos0 as i32])?;
    let args = [
        P(gp),
        P(vp),
        P(qnp),
        P(knp),
        P(q),
        P(kc),
        P(vc),
        P(pos),
        I(1),
        I(0),
        F(base),
        I(QKG as i32),
        I(KV as i32),
    ];
    rig.run("mg_qkv", (n, HEADS + 2 * KV_HEADS), 32, &args)?;
    let got_q = rig.get::<f32>(q, n * Q)?;
    let got_k: Vec<f16> = rig
        .get::<u16>(kc + (pos0 * KV * 2) as u64, n * KV)?
        .into_iter()
        .map(f16::from_bits)
        .collect();
    let mut err: f64 = 0.0;
    for z in 0..n {
        let p = (pos0 + z) as f64;
        for h in 0..HEADS + KV_HEADS {
            let key = h >= HEADS;
            let at = z * QKG
                + if key {
                    Q + (h - HEADS) * HEAD_DIM
                } else {
                    h * HEAD_DIM
                };
            let x = &qkg[at..][..HEAD_DIM];
            let w = if key { &kn } else { &qn };
            let r = 1. / (x.iter().map(|a| (*a as f64).powi(2)).sum::<f64>() / 128. + 1e-5).sqrt();
            for i in 0..HEAD_DIM / 2 {
                let (a, b) = (
                    x[2 * i] as f64 * r * w[2 * i] as f64,
                    x[2 * i + 1] as f64 * r * w[2 * i + 1] as f64,
                );
                let theta = p * (base as f64).powf(-2. * i as f64 / 128.);
                let (s, c) = theta.sin_cos();
                let want = [a * c - b * s, a * s + b * c];
                let got = if key {
                    let at = (z * KV_HEADS + h - HEADS) * HEAD_DIM + 2 * i;
                    [got_k[at].to_f64(), got_k[at + 1].to_f64()]
                } else {
                    let at = (z * HEADS + h) * HEAD_DIM + 2 * i;
                    [got_q[at] as f64, got_q[at + 1] as f64]
                };
                for j in 0..2 {
                    err = err.max((got[j] - want[j]).abs());
                }
            }
        }
    }
    eprintln!("norm and rope: max error {err:.2e}");
    ensure!(err < 5e-3, "rope error too large");
    Ok(())
}

// Greedy tokens after `ids` until the end of the turn; text and seconds.
fn answer(
    m: &mut Muse,
    tok: &crate::tokenizer::Tokenizer,
    ids: &[u32],
    max: usize,
) -> Result<(String, usize, f64)> {
    use crate::model::Model;
    m.begin_prompt(ids, false, |_| Ok(()))?;
    let start = std::time::Instant::now();
    let mut text = vec![];
    let mut count = 0;
    for _ in 0..max {
        let t = m.greedy()?;
        count += 1;
        if tok.is_end(t) {
            break;
        }
        text.extend_from_slice(tok.piece(t));
        m.step(t)?;
    }
    m.stream.synchronize()?;
    Ok((
        String::from_utf8_lossy(&text).into_owned(),
        count,
        start.elapsed().as_secs_f64(),
    ))
}

#[test]
#[ignore = "needs the Muse Glimmer GGUF in BAREBACK_TEST_MUSE and about 21 GB of VRAM"]
fn answers_and_speed() -> Result<()> {
    use crate::model::Model;
    use crate::{structured::Output, thinking::Thinking};
    use serde_json::json;
    let file = FileMap::open(std::env::var("BAREBACK_TEST_MUSE")?)?;
    let tok = crate::tokenizer::Tokenizer::new(&file)?;
    let chat = |content: &str| -> Result<Vec<u32>> {
        let request = json!({"messages":[{"role":"user","content":content}]});
        let output = Output::parse_with(&request, &tok.grammar, tok.markers())?;
        tok.chat(&request["messages"], &Thinking::parse(&request)?, &output)
    };
    let started = std::time::Instant::now();
    let mut m = Muse::load(file, None)?;
    eprintln!("load {:.1}s", started.elapsed().as_secs_f64());
    let (text, n, secs) = answer(
        &mut m,
        &tok,
        &chat("What is the capital of France? Reply with one word.")?,
        300,
    )?;
    eprintln!(
        "answer ({n} tokens, {:.1} tok/s): {text:?}",
        n as f64 / secs
    );
    ensure!(text.contains("Paris"), "no Paris in the answer");
    let long = chat(&"The quick brown fox jumps over the lazy dog. ".repeat(800))?;
    let start = std::time::Instant::now();
    m.begin_prompt(&long, false, |_| Ok(()))?;
    m.greedy()?;
    let secs = start.elapsed().as_secs_f64();
    eprintln!(
        "prompt {} tokens: {:.0} tok/s",
        long.len(),
        long.len() as f64 / secs
    );
    Ok(())
}

#[test]
#[ignore = "needs the Muse Glimmer GGUF in BAREBACK_TEST_MUSE and about 21 GB of VRAM"]
fn blocks_match_steps() -> Result<()> {
    use crate::model::Model;
    use crate::{structured::Output, thinking::Thinking};
    use serde_json::json;
    let file = FileMap::open(std::env::var("BAREBACK_TEST_MUSE")?)?;
    let tok = crate::tokenizer::Tokenizer::new(&file)?;
    let request =
        json!({"messages":[{"role":"user","content":"Write a short poem about rivers."}]});
    let output = Output::parse_with(&request, &tok.grammar, tok.markers())?;
    let prompt = tok.chat(&request["messages"], &Thinking::parse(&request)?, &output)?;
    let mut m = Muse::load(file, None)?;
    m.begin_prompt(&prompt, false, |_| Ok(()))?;
    let mut steps = vec![m.greedy()?];
    let mut step_logits = vec![];
    for _ in 0..32 {
        m.step(*steps.last().unwrap())?;
        step_logits.push(m.row_logits(0)?);
        steps.push(m.greedy()?);
    }
    for n in [2usize, 8, 16, 32] {
        m.begin_prompt(&prompt, false, |_| Ok(()))?;
        let v = m.verify_sized(&steps[..n], true, true)?;
        let mut worst = 0f32;
        for row in 0..n {
            let block = m.row_logits(row)?;
            let diff = block
                .iter()
                .zip(&step_logits[row])
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            worst = worst.max(diff);
            let (got, want) = (v.greedy.unwrap()[row] as usize, steps[row + 1] as usize);
            if got != want {
                let margin = step_logits[row][want] - step_logits[row][got];
                ensure!(
                    margin < 0.2,
                    "width {n} row {row}: not a near tie ({margin})"
                );
                eprintln!(
                    "width {n} row {row}: block picks {got} ({:.3} vs {:.3}), steps pick {want} ({:.3} vs {:.3})",
                    block[got], block[want], step_logits[row][got], step_logits[row][want]
                );
            }
        }
        eprintln!("width {n}: largest logit difference {worst:.3}");
        let start = std::time::Instant::now();
        let runs = 5;
        for _ in 0..runs {
            m.commit_prefix(prompt.len(), [0; 2], &steps[..n], 0)?;
            m.verify_sized(&steps[..n], true, true)?;
        }
        let ms = start.elapsed().as_secs_f64() * 1000. / runs as f64;
        eprintln!("block of {n}: {ms:.1} ms");
    }
    let start = std::time::Instant::now();
    for &t in &steps[..16] {
        m.step(t)?;
        m.greedy()?;
    }
    eprintln!(
        "single step: {:.1} ms",
        start.elapsed().as_secs_f64() * 1000. / 16.
    );
    Ok(())
}

// Keeps the GPU busy until its clocks have risen.
fn warm_up(rig: &Rig) -> Result<()> {
    let start = std::time::Instant::now();
    let buf = rig.stream.alloc_zeros::<f32>(1 << 24)?;
    let p = buf.device_ptr(&rig.stream).0;
    while start.elapsed().as_millis() < 300 {
        rig.run(
            "mg_logits",
            ((1 << 24) / 256, 1),
            256,
            &[P(p), P(1 << 24), F(1.0), F(20.0)],
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "needs the GPU"]
fn matrix_speed() -> Result<()> {
    let mut rng = fastrand::Rng::with_seed(3);
    let mut rig = Rig::new()?;
    for (kind, rows, cols) in [
        (Q4K, 19968usize, 6656usize),
        (Q6K, 6656, 19968),
        (Q6K, 202048, 6656),
        (Q6K, 256, 6656),
        (Q4K, 6656, 4096),
    ] {
        let raw = random_blocks(kind, rows * cols / 256, &mut rng);
        let w = upload_matrix(&mut rig, kind, &raw)?;
        warm_up(&rig)?;
        let n = 512;
        let x: Vec<f32> = (0..n * cols).map(|_| rng.f32() - 0.5).collect();
        let xp = rig.put(&x)?;
        let qx = rig.zeros(n * cols)?;
        let qd = rig.zeros(n * cols / 32 * 8)?;
        let y = rig.zeros(n * rows * 4)?;
        rig.run(
            "mg_quant",
            ((cols / 32).div_ceil(8), n),
            256,
            &[P(xp), P(qx), P(qd), I(cols as i32)],
        )?;
        let k = if kind == Q4K { "q4k" } else { "q6k" };
        let time = |name: &str, grid: (usize, usize), threads: u32, args: &[Arg]| -> Result<f64> {
            rig.run(name, grid, threads, args)?;
            let start = std::time::Instant::now();
            for _ in 0..20 {
                rig.run(name, grid, threads, args)?;
            }
            Ok(start.elapsed().as_secs_f64() * 1000. / 20.)
        };
        let bytes = (raw.len() as f64) / 1e9;
        let mv = time(
            &format!("mg_mv_{k}"),
            (rows / 4, 1),
            128,
            &[
                P(w),
                P(qx),
                P(qd),
                P(y),
                I(cols as i32),
                I(rows as i32),
                I(0),
            ],
        )?;
        eprintln!(
            "{k} {rows}x{cols} mv: {mv:.3} ms, {:.0} GB/s",
            bytes / mv * 1000.
        );
        for n in [2usize, 8, 16, 32, 512] {
            rig.mm(kind, w, (qx, qd), y, (rows, cols, n), 1.)?;
            let start = std::time::Instant::now();
            for _ in 0..20 {
                rig.mm(kind, w, (qx, qd), y, (rows, cols, n), 1.)?;
            }
            rig.stream.synchronize()?;
            let mm = start.elapsed().as_secs_f64() * 1000. / 20.;
            eprintln!("{k} mm n={n}: {mm:.3} ms");
        }
    }
    Ok(())
}

#[test]
#[ignore = "needs the Muse Glimmer GGUF in BAREBACK_TEST_MUSE and about 21 GB of VRAM"]
fn block_profile() -> Result<()> {
    use crate::model::Model;
    let file = FileMap::open(std::env::var("BAREBACK_TEST_MUSE")?)?;
    let mut m = Muse::load(file, None)?;
    let prompt: Vec<u32> = (0..300).map(|i| 1000 + i).collect();
    m.begin_prompt(&prompt, false, |_| Ok(()))?;
    let n: usize = std::env::var("BAREBACK_PROFILE_WIDTH").map_or(Ok(16), |v| v.parse())?;
    let block: Vec<u32> = (0..n as u32).map(|i| 2000 + i).collect();
    *PROFILE.lock().unwrap() = Some(vec![]);
    m.stage_ids(prompt.len(), &block[..1])?;
    m.token_pass()?;
    eprintln!("one token:");
    print_profile("token")?;
    *PROFILE.lock().unwrap() = Some(vec![]);
    m.stage_ids(prompt.len(), &block)?;
    m.block_pass(n)?;
    eprintln!("width {n}:");
    print_profile("block")
}

// Prints the per-kernel times collected since PROFILE was switched on.
fn print_profile(what: &str) -> Result<()> {
    let list = PROFILE.lock().unwrap().take().unwrap();
    let mut sums: Vec<(String, f64, usize)> = vec![];
    for (k, t) in list {
        match sums.iter_mut().find(|e| e.0 == k) {
            Some(e) => {
                e.1 += t;
                e.2 += 1;
            }
            None => sums.push((k, t, 1)),
        }
    }
    sums.sort_by(|a, b| b.1.total_cmp(&a.1));
    let total: f64 = sums.iter().map(|e| e.1).sum();
    eprintln!("{what}: {total:.1} ms with a wait after each kernel");
    for (k, t, c) in sums {
        eprintln!("{t:7.2} ms {c:4}x {k}");
    }
    Ok(())
}

#[test]
#[ignore = "needs the GPU"]
fn gpu_top_and_sample() -> Result<()> {
    use crate::gpu::cpu_candidates;
    let mut rng = fastrand::Rng::with_seed(17);
    let n = 8usize;
    let logits: Vec<f32> = (0..n * VOCAB)
        .map(|_| (rng.f32() * 600. - 300.).round() / 16.)
        .collect();
    let mut rig = Rig::new()?;
    let lp = rig.put(&logits)?;
    let t1 = rig.zeros(n * TOP_TILES * TOP_K * 8)?;
    let t2 = rig.zeros(n * TOP_MID * TOP_K * 8)?;
    let ranked = rig.zeros(n * TOP_K * 8)?;
    let rank = |rig: &Rig, pp: u64, rows: usize| -> Result<()> {
        let (s1, s2) = ((TOP_TILES * TOP_K) as i32, (TOP_MID * TOP_K) as i32);
        rig.run(
            "mg_top",
            (TOP_TILES, rows),
            256,
            &[
                P(lp),
                P(pp),
                P(0),
                P(t1),
                I(VOCAB as i32),
                I(VOCAB as i32),
                I(s1),
            ],
        )?;
        rig.run(
            "mg_top",
            (TOP_MID, rows),
            256,
            &[P(lp), P(pp), P(t1), P(t2), I(s1), I(s1), I(s2)],
        )?;
        rig.run(
            "mg_top",
            (1, rows),
            256,
            &[
                P(lp),
                P(pp),
                P(t2),
                P(ranked),
                I(s2),
                I(s2),
                I(TOP_K as i32),
            ],
        )
    };
    let mut mask = vec![0u32; VOCAB / 32];
    for i in [0, 7, 31, 32, 4095, 100_000, VOCAB - 1] {
        mask[i / 32] |= 1 << (i % 32);
    }
    for k in [1, 7, 20, 32, 64] {
        let pp = rig.put(&[0u32, k as u32, 0])?;
        rank(&rig, pp, n)?;
        let raw = rig.get::<u32>(ranked, n * 2 * TOP_K)?;
        for r in 0..n {
            let got = model::unpack_ranks(&raw[r * 2 * TOP_K..][..2 * k])?;
            let want = cpu_candidates(logits[r * VOCAB..(r + 1) * VOCAB].to_vec(), None, k)?;
            ensure!(got == want, "unmasked k={k} row={r} mismatch");
        }
        let mut mp = vec![3u32, k as u32, 1];
        mp.extend_from_slice(&mask);
        let pp = rig.put(&mp)?;
        rank(&rig, pp, 1)?;
        let raw = rig.get::<u32>(ranked, 2 * k)?;
        let got = model::unpack_ranks(&raw)?;
        let want = cpu_candidates(logits[3 * VOCAB..4 * VOCAB].to_vec(), Some(&mask), k)?;
        ensure!(got == want, "masked k={k} mismatch");
    }
    // Check standard previewed sampling + prefix match at k=64.
    let (k, temp, top_p) = (64usize, 1.0f32, 0.95f32);
    let draws: Vec<f32> = (0..n).map(|i| 0.13 + 0.09 * i as f32).collect();
    let mut cpu_picks = vec![0u32; n];
    for r in 0..n {
        let mut cands = cpu_candidates(logits[r * VOCAB..(r + 1) * VOCAB].to_vec(), None, k)?;
        let mx = cands[0].1;
        let mut z = 0f32;
        for (_, w) in &mut cands {
            *w = ((*w - mx) / temp).exp();
            z += *w;
        }
        let mut tot = 0f32;
        for &(_, w) in &cands {
            tot += w;
            if tot >= top_p * z {
                break;
            }
        }
        let mut d = draws[r] * tot;
        cpu_picks[r] = cands[0].0 as u32;
        for &(id, w) in &cands {
            d -= w;
            if d <= 0. {
                cpu_picks[r] = id as u32;
                break;
            }
        }
    }
    let mut block = vec![99u32];
    block.extend_from_slice(&cpu_picks[..4]);
    block.push(cpu_picks[4] ^ 1);
    block.extend_from_slice(&cpu_picks[5..n - 1]);
    let mut hdr = vec![0u32, k as u32, 0, temp.to_bits(), top_p.to_bits()];
    hdr.extend(draws.iter().map(|u| u.to_bits()));
    hdr.extend_from_slice(&block);
    let pp = rig.put(&hdr)?;
    rank(&rig, pp, n)?;
    let pkt_p = rig.zeros((2 * n + 1) * 4)?;
    rig.run(
        "mg_sample_pick",
        (1, 1),
        (32 * n) as u32,
        &[P(ranked), P(pp), P(pkt_p), I(n as i32)],
    )?;
    let pkt: Vec<f32> = rig.get(pkt_p, 2 * n + 1)?;
    ensure!(pkt[n] == 5.0, "expected keep=5, got {}", pkt[n]);
    for r in 0..5 {
        ensure!(pkt[r] as u32 == cpu_picks[r], "sample_pick row {r}");
    }
    // Check probabilistic block_decide when q == p on rows 0..n-1.
    let mut qout = vec![0i32; n * 32];
    let mut dtok = vec![0i32; n];
    dtok[0] = 99;
    for r in 0..n - 1 {
        let cands = cpu_candidates(logits[r * VOCAB..(r + 1) * VOCAB].to_vec(), None, 16)?;
        let mx = cands[0].1;
        let ws: Vec<f32> = cands
            .iter()
            .map(|&(_, v)| ((v - mx) / temp).exp())
            .collect();
        let sum: f32 = ws.iter().sum();
        for i in 0..16 {
            qout[r * 32 + i] = cands[i].0 as i32;
            qout[r * 32 + 16 + i] = (ws[i] / sum).to_bits() as i32;
        }
        dtok[r + 1] = cands[0].0 as i32;
    }
    let qp = rig.put(&qout)?;
    let dp = rig.put(&dtok)?;
    let mut hdr = vec![0u32, 16, 0, temp.to_bits(), 1.0f32.to_bits()];
    hdr.extend((0..n).map(|_| 0.25f32.to_bits()));
    let pp = rig.put(&hdr)?;
    rank(&rig, pp, n)?;
    rig.run(
        "mg_block_decide",
        (1, 1),
        (32 * n) as u32,
        &[P(ranked), P(pp), P(qp), P(dp), P(pkt_p), I(n as i32)],
    )?;
    let pkt: Vec<f32> = rig.get(pkt_p, 2 * n + 1)?;
    ensure!(
        pkt[n] == n as f32,
        "exact q==p should accept all {n} rows, got {}",
        pkt[n]
    );
    eprintln!("gpu top-64, sample_pick and block_decide match");
    Ok(())
}

mod draft;
