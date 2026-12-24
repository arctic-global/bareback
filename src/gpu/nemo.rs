// NemoChonk-Nano: one token per pass, after llama.cpp's src/models/nemochonk.cpp.
// Experts that do not fit in VRAM stay in pinned RAM and are staged per token.
use super::vmm::PinnedBuf;
use crate::gguf::FileMap;
use anyhow::{ensure, Context, Result};
use cudarc::driver::{CudaGraph, CudaSlice, CudaStream};
#[cfg(test)]
use cudarc::driver::{LaunchConfig, PushKernelArg};
use std::{collections::HashMap, sync::{Arc, Mutex}};

mod cpu_mxfp4;
mod load;
mod model;
mod pass;
mod usage;

pub const CONTEXT: usize = 131_072;
const MAX_BATCH: usize = 8;
const MAX_QX_COLS: usize = 12288;
const EMBD: usize = 3072;
const VOCAB: usize = 262_144;
const EXPERTS: usize = 512;
const TOP_K: usize = 2048;
const SAMPLE_K: usize = 64;
const TOP_TILES: usize = VOCAB.div_ceil(1024);
const TOP_MID: usize = TOP_TILES.div_ceil(16);
const SAMPLE_PARAMS: usize = 3 + VOCAB / 32;
const EMBD_ROW_BYTES: usize = EMBD / 32 * 34;
const PIN_IN_STRIDE: usize = 4 + EMBD_ROW_BYTES;
const PIN_BATCH_BYTES: usize = MAX_BATCH * 4 + MAX_BATCH * EMBD_ROW_BYTES;
// Matrix-vector kernels: a warp per row, this many rows per block.
const MV_ROWS_PER_BLOCK: usize = 4;
// Rows of the stacked input matrices: q k v gate beta alpha, and q k v index key.
const GDP_IN: [&str; 6] = [
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_gate",
    "ssm_beta",
    "ssm_alpha",
];
const GDP_IN_ROWS: usize = 16896 + 1536 + 72 + 24;
const MQA_IN: [&str; 4] = ["attn_q", "attn_k", "attn_v", "indexer.attn_k"];
const MQA_IN_ROWS: usize = 4096 + 256 + 256 + 128;

enum Arg {
    P(u64),
    I(i32),
    F(f32),
}

// One expert tensor: slots below the split in VRAM, the rest in mapped RAM.
struct Experts {
    gpu: u64,
    host: u64,
    bytes: usize,
    kind: i32,
}

pub(super) struct MmapStage {
    pub(super) ids_host: *mut i32,
    pub(super) latent_host: *mut f32,
    pub(super) eout_host: *mut f32,
    pub(super) batch_n: std::sync::atomic::AtomicUsize,
    pub(super) cpu_mxfp4: bool,
    pub(super) split: usize,
    pub(super) up_base: *const u8,
    pub(super) up_bytes: usize,
    pub(super) up_dst: *mut u8,
    pub(super) down_base: *const u8,
    pub(super) down_bytes: usize,
    pub(super) down_dst: *mut u8,
    pub(super) order: Box<[usize]>,
}

pub(super) struct SwapLayer {
    pub(super) up_file: *const u8,
    pub(super) down_file: *const u8,
    pub(super) up_gpu: u64,
    pub(super) down_gpu: u64,
    pub(super) up_pin: *mut u8,
    pub(super) down_pin: *mut u8,
    pub(super) mmap_stage: *mut MmapStage,
    pub(super) up_bytes: usize,
    pub(super) down_bytes: usize,
}

pub(super) struct SwapState {
    pub(super) slots_dev: u64,
    pub(super) slots_host: Vec<u32>,
    pub(super) slot_owner: Vec<usize>,
    pub(super) last_counts: Vec<u32>,
    pub(super) heat: Vec<f32>,
    pub(super) layers: Vec<Option<SwapLayer>>,
    pub(super) since_swap: usize,
}

struct Moe {
    read: u64,
    pre_norm: u64,
    gate: u64,
    bias: u64,
    latent_down: u64,
    latent_up: u64,
    routed_norm: u64,
    // This layer's expert slot table and pick counters.
    slot: u64,
    count: u64,
    up: Experts,
    down: Experts,
    mmap_stage: usize,
    bounce_up: u64,
    bounce_down: u64,
    eout_cpu: u64,
    cpu_mxfp4: bool,
    shared_up: u64,
    shared_down: u64,
}

enum Ffn {
    Dense { up: u64, down: u64 },
    Moe(Moe),
}

// Hyper-connection weights around one sublayer.
struct Mix {
    read: u64,
    write: u64,
    mix: u64,
    norm: u64,
}

struct Gdp {
    // Stacked GDP_IN matrices.
    input: u64,
    a: u64,
    dt: u64,
    conv: u64,
    norm: u64,
    out: u64,
    conv_state: u64,
    state: u64,
}

struct Mqa {
    // Stacked MQA_IN matrices.
    input: u64,
    out: u64,
    idx_k_norm: u64,
    idx_k_bias: u64,
    idx_q_norm: u64,
    idx_q_bias: u64,
    idx_q: u64,
    idx_proj: u64,
    keys: u64,
    values: u64,
    index: u64,
}

enum Mixer {
    Gdp(Gdp),
    Mqa(Mqa),
}

struct Layer {
    attn: Mix,
    mixer: Mixer,
    ffn: Option<(Mix, Ffn)>,
}

// Activations of the current token.
struct Scratch {
    streams: u64,
    cur: u64,
    shortcut: u64,
    update: u64,
    big: u64,
    mixed: u64,
    gate: u64,
    beta: u64,
    alpha: u64,
    gdp: u64,
    gdp_norm: u64,
    q: u64,
    k: u64,
    v: u64,
    ik: u64,
    iq_norm: u64,
    iq: u64,
    iw: u64,
    score: u64,
    list: u64,
    att_scores: u64,
    part: u64,
    att: u64,
    router: u64,
    latent: u64,
    ids: u64,
    wts: u64,
    hidden: u64,
    eout: u64,
    routed: u64,
    // Staging slots of the routed experts kept in RAM: down, then up.
    stage: u64,
    stage_up: u64,
    wide: u64,
    logits: u64,
    best: u64,
    params: u64,
    top_tiles: u64,
    top_mid: u64,
    ranked: u64,
    // Quantized Q8 activations for __dp4a matvec / batched GEMM.
    qx: u64,
    sx: u64,
    // The position(s) of the current token(s), followed by Q8_0 embedding row(s).
    pos: u64,
    embd_row: u64,
    embd_batch: u64,
}

pub(super) struct StateCheckpoint {
    pub(super) history: Vec<u32>,
    pub(super) data: Vec<u8>,
}

pub struct Nemo {
    stream: Arc<CudaStream>,
    funcs: HashMap<&'static str, cudarc::driver::sys::CUfunction>,
    file: FileMap,
    embd: usize,
    scale: f32,
    layers: Vec<Layer>,
    head: Mix,
    output: u64,
    s: Scratch,
    pin_in: PinnedBuf<u8>,
    pin_slot: usize,
    pin_batch: PinnedBuf<u8>,
    pin_params: PinnedBuf<u32>,
    pin_out: Mutex<PinnedBuf<u32>>,
    // Recurrent state to clear for a new sequence: pointer and bytes.
    states: Vec<(u64, usize)>,
    // Snapshot of recurrent states for speculative block rewind.
    saved_states: Vec<(u64, usize)>,
    // Host-RAM recurrent state checkpoints (0 VRAM) for instant multi-turn prefix cache hits
    // even when clients strip <think> or edit the tail of the prompt.
    checkpoints: Vec<StateCheckpoint>,
    // Per-layer GDP replay buffer (MAX_BATCH * GDP_IN_ROWS floats) for exact rewind.
    gdp_replay: Vec<Option<u64>>,
    last_batch_len: usize,
    split: usize,
    usage: usage::Usage,
    swap: Option<SwapState>,
    history: Vec<u32>,
    // Captured passes before and after the indexer limit (TOP_K positions):
    // full (with LM head) and prefill (skipping LM head).
    graphs: Vec<CudaGraph>,
    prefill_graphs: Vec<CudaGraph>,
    _device: Vec<CudaSlice<u8>>,
    _host: Vec<PinnedBuf<u8>>,
    _stages: Vec<Box<MmapStage>>,
    _extra_files: Vec<FileMap>,
    _module: Arc<crate::gpu::RawModule>,
}

impl Nemo {
    fn run3(&self, name: &str, grid: (usize, usize, usize), block: u32, args: &[Arg]) -> Result<()> {
        let &f = self
            .funcs
            .get(name)
            .with_context(|| format!("kernel {name}"))?;
        let use_pdl = matches!(
            name,
            "nc_read"
                | "nc_read_batch"
                | "nc_write"
                | "nc_write_batch"
                | "nc_quant_q8"
                | "nc_mv_q8"
                | "nc_mv_q8_dp4a"
                | "nc_mm_q8_dp4a"
                | "nc_mv_f32"
                | "nc_mm_f32"
                | "nc_act"
                | "nc_conv"
                | "nc_conv_batch"
                | "nc_gdp"
                | "nc_gdp_batch"
                | "nc_gdp_norm"
                | "nc_gdp_norm_batch"
                | "nc_route"
                | "nc_route_batch"
                | "nc_moe_mix"
                | "nc_moe_mix_batch"
                | "nc_argmax"
                | "nc_argmax_batch"
        );
        let mut ptrs: Vec<*mut std::ffi::c_void> = args
            .iter()
            .map(|a| match a {
                Arg::P(p) => (p as *const u64) as *mut std::ffi::c_void,
                Arg::I(i) => (i as *const i32) as *mut std::ffi::c_void,
                Arg::F(x) => (x as *const f32) as *mut std::ffi::c_void,
            })
            .collect();
        unsafe {
            crate::gpu::launch_raw(
                f,
                &self.stream,
                (grid.0 as u32, grid.1 as u32, grid.2 as u32),
                (block, 1, 1),
                0,
                &mut ptrs,
                use_pdl,
            )
        }?;
        Ok(())
    }
    fn run(&self, name: &str, grid: (usize, usize), block: u32, args: &[Arg]) -> Result<()> {
        self.run3(name, (grid.0, grid.1, 1), block, args)
    }
    // y = W x (+ y when add) for a Q8_0 matrix using hardware __dp4a.
    fn mv(&self, w: u64, x: u64, y: u64, cols: usize, rows: usize, add: bool) -> Result<()> {
        ensure!(cols % 32 == 0 && cols <= MAX_QX_COLS);
        self.run(
            "nc_quant_q8",
            (cols / 32, 1),
            32,
            &[Arg::P(x), Arg::P(self.s.qx), Arg::P(self.s.sx), Arg::I(cols as i32)],
        )?;
        let args = [
            Arg::P(w),
            Arg::P(self.s.qx),
            Arg::P(self.s.sx),
            Arg::P(y),
            Arg::I(cols as i32),
            Arg::I(rows as i32),
            Arg::I(add as i32),
        ];
        let warps = MV_ROWS_PER_BLOCK as u32 * 32;
        self.run(
            "nc_mv_q8_dp4a",
            (rows.div_ceil(MV_ROWS_PER_BLOCK * 2), 1),
            warps,
            &args,
        )
    }
    // Batched y[0..n] = W x[0..n] (+ y when add) for a Q8_0 matrix, reading W once.
    fn mm(
        &self,
        w: u64,
        x: u64,
        y: u64,
        cols: usize,
        rows: usize,
        n: usize,
        add: bool,
    ) -> Result<()> {
        ensure!(cols % 32 == 0 && cols <= MAX_QX_COLS && (1..=MAX_BATCH).contains(&n));
        self.run(
            "nc_quant_q8",
            (cols / 32, n),
            32,
            &[Arg::P(x), Arg::P(self.s.qx), Arg::P(self.s.sx), Arg::I(cols as i32)],
        )?;
        let args = [
            Arg::P(w),
            Arg::P(self.s.qx),
            Arg::P(self.s.sx),
            Arg::P(y),
            Arg::I(cols as i32),
            Arg::I(rows as i32),
            Arg::I(n as i32),
            Arg::I(add as i32),
        ];
        let warps = MV_ROWS_PER_BLOCK as u32 * 32;
        self.run(
            "nc_mm_q8_dp4a",
            (rows.div_ceil(MV_ROWS_PER_BLOCK), 1),
            warps,
            &args,
        )
    }
}

#[cfg(test)]
mod tests;
