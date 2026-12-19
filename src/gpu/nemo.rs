// NemoChonk-Nano: one token per pass, after llama.cpp's src/models/nemochonk.cpp.
// Experts that do not fit in VRAM stay in pinned RAM and are staged per token.
use super::vmm::PinnedBuf;
use crate::gguf::FileMap;
use anyhow::{ensure, Context, Result};
use cudarc::driver::{
    CudaFunction, CudaGraph, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use std::{collections::HashMap, sync::Arc};

mod load;
mod model;
mod pass;
mod usage;

pub const CONTEXT: usize = 65_536;
const EMBD: usize = 3072;
const VOCAB: usize = 262_144;
const EXPERTS: usize = 512;
const TOP_K: usize = 2048;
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
    // The position of the current token, read by the kernels.
    pos: u64,
}

pub struct Nemo {
    stream: Arc<CudaStream>,
    funcs: HashMap<&'static str, CudaFunction>,
    file: FileMap,
    embd: usize,
    scale: f32,
    layers: Vec<Layer>,
    head: Mix,
    output: u64,
    s: Scratch,
    // Recurrent state to clear for a new sequence: pointer and bytes.
    states: Vec<(u64, usize)>,
    split: usize,
    usage: usage::Usage,
    history: Vec<u32>,
    // The captured pass before and after the indexer limit (TOP_K positions).
    graphs: Vec<CudaGraph>,
    _device: Vec<CudaSlice<u8>>,
    _host: Vec<PinnedBuf<u8>>,
    _module: Arc<CudaModule>,
}

impl Nemo {
    fn run(&self, name: &str, grid: (usize, usize), block: u32, args: &[Arg]) -> Result<()> {
        let f = self
            .funcs
            .get(name)
            .with_context(|| format!("kernel {name}"))?;
        let mut call = self.stream.launch_builder(f);
        for a in args {
            match a {
                Arg::P(p) => call.arg(p),
                Arg::I(i) => call.arg(i),
                Arg::F(x) => call.arg(x),
            };
        }
        let config = LaunchConfig {
            grid_dim: (grid.0 as u32, grid.1 as u32, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { call.launch(config) }?;
        Ok(())
    }
    // y = W x (+ y when add) for a Q8_0 matrix.
    fn mv(&self, w: u64, x: u64, y: u64, cols: usize, rows: usize, add: bool) -> Result<()> {
        ensure!(cols % 32 == 0);
        let args = [
            Arg::P(w),
            Arg::P(x),
            Arg::P(y),
            Arg::I(cols as i32),
            Arg::I(rows as i32),
            Arg::I(add as i32),
        ];
        let warps = MV_ROWS_PER_BLOCK as u32 * 32;
        self.run(
            "nc_mv_q8",
            (rows.div_ceil(MV_ROWS_PER_BLOCK), 1),
            warps,
            &args,
        )
    }
}

#[cfg(test)]
mod tests;
