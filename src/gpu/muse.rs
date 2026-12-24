// Muse Glimmer: a dense model, after llama.cpp's src/models/muse-glimmer.cpp.
// Prompts run in batches of positions; answers one token per CUDA graph.
use crate::gguf::FileMap;
use crate::gpu::vmm;
use anyhow::{ensure, Context, Result};
use cudarc::driver::{CudaGraph, CudaSlice, CudaStream};
#[cfg(test)]
use cudarc::driver::{CudaModule, LaunchConfig, PushKernelArg};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

mod draft;
mod draft_pass;
mod load;
mod model;
mod pass;

// The longest context; less when VRAM is short.
const MAX_CONTEXT: usize = 1_048_576;
const MIN_CONTEXT: usize = 16_384;
const EMBD: usize = 6656;
const VOCAB: usize = 202_048;
const FF: usize = 19968;
const HEADS: usize = 32;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 128;
const Q: usize = HEADS * HEAD_DIM;
const KV: usize = KV_HEADS * HEAD_DIM;
// Stacked q, k and gate rows.
const QKG: usize = 2 * Q + KV;
const LAYERS: usize = 52;
const WINDOW: usize = 2048;
// Positions kept by the caches of the sliding-window layers.
const RING: usize = 16384;
// Positions per prompt pass.
const BATCH: usize = 512;
// The widest block a verification checks.
const MAX_ROWS: usize = 32;
// Key splits of the one-token attention, each with 4 warps.
const SPLITS: usize = 64;
const TOP_K: usize = 64;
const TOP_TILES: usize = VOCAB.div_ceil(1024);
const TOP_MID: usize = TOP_TILES.div_ceil(16);
const SAMPLE_PARAMS: usize = 3 + VOCAB / 32;
const PROP_WORDS: usize = 17;
const EPS: f32 = 1e-5;
const Q4K: u32 = 12;
const Q5K: u32 = 13;
const Q6K: u32 = 14;
// NVFP4 matrices of the drafter, repacked at load.
const NVFP4: u32 = 4;

enum Arg {
    P(u64),
    I(i32),
    F(f32),
}

// Launch shape of the batched matrix kernel.
struct MmShape {
    grid: (usize, usize, usize),
    threads: u32,
    smem: u32,
    wide: bool,
}

// Warps of 16 rows per block: fewer for smaller matrices, so that each SM
// gets at least two blocks. Blocks take shares of the superblocks when there
// are fewer than four per SM; each share keeps at least four superblocks.
fn mm_shape(kind: u32, rows: usize, cols: usize, n: usize) -> MmShape {
    const SMS: usize = 82;
    let ny = n.div_ceil(64);
    let wide = kind == Q4K && n > 32 && rows.is_multiple_of(128) && rows / 128 * ny >= 4 * SMS;
    let groups = if wide {
        8
    } else {
        [4, 2]
            .into_iter()
            .find(|&g| rows.is_multiple_of(16 * g) && rows / (16 * g) * ny >= 2 * SMS)
            .unwrap_or(1)
    };
    let blocks = rows / (16 * groups) * ny;
    let splits = if blocks >= 4 * SMS {
        1
    } else {
        (4 * SMS).div_ceil(blocks).min(cols / 256 / 4).max(1)
    };
    let units = match kind {
        Q6K => 15,
        Q5K => 11,
        _ => 9,
    };
    let positions = 8 * n.min(64).div_ceil(8);
    let n_split = if !wide && (n > 32 || (n > 16 && kind == NVFP4)) {
        2
    } else {
        1
    };
    MmShape {
        grid: (rows / (16 * groups), ny, splits),
        threads: (32 * groups * n_split) as u32,
        smem: (2 * (16 * groups * units * 16 + positions * (68 * 4 + 10 * 8))) as u32,
        wide,
    }
}

// A quantized matrix: Q4_K as in the file, Q6_K with padded blocks, or
// NVFP4 with its scales beside each superblock. Products are multiplied by
// `scale`, which only NVFP4 needs.
#[derive(Clone, Copy)]
struct Mat {
    ptr: u64,
    kind: u32,
    rows: usize,
    cols: usize,
    scale: f32,
}

struct Layer {
    attn_norm: u64,
    qkg: Mat,
    v: Option<Mat>,
    q_norm: u64,
    k_norm: u64,
    out: Mat,
    post_attn: u64,
    ffn_norm: u64,
    gate: Mat,
    up: Mat,
    down: Mat,
    post_ffn: u64,
    local: bool,
    keys: u64,
    values: u64,
}

// Activations of up to BATCH positions.
struct Scratch {
    x: u64,
    qx: u64,
    qd: u64,
    qx2: u64,
    qd2: u64,
    qkg: u64,
    v: u64,
    q: u64,
    att: u64,
    y: u64,
    g: u64,
    part: u64,
    ml: u64,
    logits: u64,
    best: u64,
    params: u64,
    top_tiles: u64,
    top_mid: u64,
    ranked: u64,
    packet: u64,
    // Draft proposal parameters, then the pass start position and up to BATCH token ids.
    prop: u64,
    pos: u64,
    ids: u64,
}

pub struct Muse {
    stream: Arc<CudaStream>,
    funcs: HashMap<&'static str, cudarc::driver::sys::CUfunction>,
    embd: Mat,
    context: usize,
    rope_base: f32,
    logit_scale: f32,
    softcap: f32,
    layers: Vec<Layer>,
    out_norm: u64,
    head: Mat,
    draft_head: Mat,
    s: Scratch,
    pin_in: vmm::PinnedBuf<u32>,
    pin_slot: usize,
    pin_params: vmm::PinnedBuf<u32>,
    pin_out: Mutex<vmm::PinnedBuf<u32>>,
    history: Vec<u32>,
    draft: Option<draft::Drafter>,
    graph: Option<CudaGraph>,
    draft_graph: Option<CudaGraph>,
    fused_draft: Option<CudaGraph>,
    // Block passes by width: 2, 4, 8, 16 and 32 positions, recorded on first use.
    blocks: [Option<CudaGraph>; 5],
    _device: Vec<CudaSlice<u8>>,
    _module: Arc<crate::gpu::RawModule>,
}

impl Muse {
    fn run(&self, name: &str, grid: (usize, usize), block: u32, args: &[Arg]) -> Result<()> {
        self.run_smem(name, (grid.0, grid.1, 1), block, 0, args)
    }
    fn run_smem(
        &self,
        name: &str,
        grid: (usize, usize, usize),
        block: u32,
        smem: u32,
        args: &[Arg],
    ) -> Result<()> {
        let &f = self
            .funcs
            .get(name)
            .with_context(|| format!("kernel {name}"))?;
        let use_pdl = matches!(
            name,
            "mg_norm_quant"
                | "mg_quant"
                | "mg_post_norm"
                | "mg_logits"
                | "mg_argmax"
                | "mg_mv_q4k"
                | "mg_mv_q5k"
                | "mg_mv_q6k"
                | "mg_mv4_q6k"
                | "mg_glu_q4k"
                | "mg_glu_q5k"
                | "mg_glu_q6k"
                | "mg_qkv"
        );
        let mut ptrs: Vec<*mut std::ffi::c_void> = args
            .iter()
            .map(|a| match a {
                Arg::P(p) => (p as *const u64) as *mut std::ffi::c_void,
                Arg::I(i) => (i as *const i32) as *mut std::ffi::c_void,
                Arg::F(x) => (x as *const f32) as *mut std::ffi::c_void,
            })
            .collect();
        #[cfg(test)]
        let started = tests::profile_start(&self.stream)?;
        unsafe {
            crate::gpu::launch_raw(
                f,
                &self.stream,
                (grid.0 as u32, grid.1 as u32, grid.2 as u32),
                (block, 1, 1),
                smem,
                &mut ptrs,
                use_pdl,
            )
        }?;
        #[cfg(test)]
        tests::profile_end(&self.stream, name, grid, started)?;
        Ok(())
    }
}

// Lets a batched matrix kernel use more than the default 48 KiB of shared memory.
fn allow_large_smem(f: cudarc::driver::sys::CUfunction) -> Result<()> {
    use cudarc::driver::sys::{
        cuFuncSetAttribute,
        CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, CUresult,
    };
    let res = unsafe {
        cuFuncSetAttribute(
            f,
            CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            96 << 10,
        )
    };
    ensure!(res == CUresult::CUDA_SUCCESS, "cuFuncSetAttribute: {res:?}");
    Ok(())
}

// Dequantizes one Q4_K block of 256 values.
#[cfg(test)]
fn q4k_block(b: &[u8], out: &mut [f32]) {
    let d = half::f16::from_le_bytes([b[0], b[1]]).to_f32();
    let dmin = half::f16::from_le_bytes([b[2], b[3]]).to_f32();
    let s = &b[4..16];
    for j in 0..8 {
        let (sc, m) = if j < 4 {
            (s[j] & 63, s[j + 4] & 63)
        } else {
            (
                (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4),
                (s[j + 4] >> 4) | ((s[j] >> 6) << 4),
            )
        };
        let q = &b[16 + 32 * (j / 2)..][..32];
        for (l, &byte) in q.iter().enumerate() {
            let v = (byte >> (4 * (j % 2))) & 15;
            out[32 * j + l] = d * sc as f32 * v as f32 - dmin * m as f32;
        }
    }
}

#[cfg(test)]
mod tests;
