#[cfg(test)]
mod bench;
mod draft;
mod head;
mod model;
mod mtp;
mod prefix;
mod reference;
mod sample;
mod streams;
use super::*;

const ARENA: usize = 17 * 32768 + 256;
const MAX_BATCH: usize = 512;
// One pair of token/position words and sixteen 80-byte Q4_1 rows.
// Keep proposal probabilities in the original metadata area during verification.
const PACKED_ROW: usize = 2 + 16 * 80 / 4;
const PLE_OFFSET: usize = MAX_BATCH * 2050;
// Quantized activations: a coarse and a fine int8 plane for up to 256 positions,
// then one float pair per 32-value block.
const QPLANE: usize = MAX_BATCH * 2560;
const QBUF: usize = 2 * QPLANE + MAX_BATCH * 320 * 2;
const QD_OFFSET: u64 = 2 * QPLANE as u64 * 4;

// Two of a stream's 2,048 values per thread keep the norm kernels short.
// The count sets the order of their sums: keep it for every batch.
const NORM_THREADS: u32 = 1024;
// Eight warps per output row of the 8192-wide mixer projection.
const WIDE_THREADS: u32 = 256;
// Weights a layer reads up to its large projection, in the order it reads them.
fn layer_front(i: usize) -> Vec<String> {
    let recurrent: &[&str] = &["attn_qkv_gate", "ssm_beta_alpha"];
    let attention: &[&str] = &[
        "indexer.q_proj",
        "indexer.k_proj",
        "attn_q",
        "attn_k",
        "attn_v",
    ];
    ["hc_attn_down_inject", "hc_attn_up"]
        .iter()
        .chain(if i % 4 == 3 { attention } else { recurrent })
        .map(|name| format!("blk.{i}.{name}.weight"))
        .collect()
}
// Weights it reads from its output projection up to expert routing.
fn layer_back(i: usize) -> Vec<String> {
    let output = if i % 4 == 3 { "attn_output" } else { "ssm_out" };
    let shared = ["ffn_gate_inp", "ffn_gate_shexp", "ffn_up_shexp"];
    [output, "hc_ffn_down_inject", "hc_ffn_up"]
        .iter()
        .chain(&shared)
        .map(|name| format!("blk.{i}.{name}.weight"))
        .collect()
}
const SMALL_STATE: usize = 9 * 8192 + 30 * 3 * 8192 + 10 * 128;
const DELTA_LAYER: usize = 32 * 128 * 128;
const DELTA_TOTAL: usize = 30 * DELTA_LAYER;
const PREFILL: usize = 64;
const WIDTH: usize = 2048;
const SLOT: u64 = 32768 * 4;
pub const CONTEXT: usize = 262_144;
const KV: usize = CONTEXT * 1024;
const INDEX: usize = (CONTEXT / 4 + 1) * 128;

const BUNDLE: usize = 160; // u32 words
const HEADER: usize = 6;
const STAGING: usize = HEADER + 2 * BUNDLE;
const STAGE_OFFSET: usize = PLE_OFFSET + MAX_BATCH * PACKED_ROW;
const MISS: u32 = 1 << 31;

#[derive(Clone, Default)]
struct HotEntry {
    key: u64,
    epoch: u64,
    inline: u32,
    credit: u8,
}
struct Directory {
    entries: Vec<HotEntry>,
    epoch: u64,
    hits: u64,
    lookups: u64,
}
impl Directory {
    fn new(slots: usize) -> Self {
        Self {
            entries: vec![HotEntry::default(); slots],
            epoch: 0,
            hits: 0,
            lookups: 0,
        }
    }

    // Source is either a device slot or an offset into this upload.
    // A nonzero destination promotes the miss after staging. Only one
    // writer per slot, and no reader of that slot in the same grid.
    fn route(&mut self, group: usize, key: u64, offset: u32) -> (u32, u32) {
        let half = self.entries.len() / 2;
        let folded = key ^ (key >> 32);
        let slot = group * half + (folded.wrapping_mul(0x9e3779b97f4a7c15) as usize % half);
        let e = &mut self.entries[slot];
        self.lookups += 1;
        if e.epoch != 0 && e.key == key {
            self.hits += 1;
            e.credit = (e.credit + 1).min(8);
            if e.epoch == self.epoch {
                return (e.inline, 0);
            }
            e.epoch = self.epoch;
            e.inline = slot as u32;
            return (e.inline, 0);
        }
        let source = MISS | offset;
        if e.epoch == self.epoch || e.credit > 1 {
            e.credit = e.credit.saturating_sub(1);
            return (source, 0);
        }
        *e = HotEntry {
            key,
            epoch: self.epoch,
            inline: source,
            credit: 1,
        };
        (source, slot as u32 + 1)
    }
}
#[test]
fn hot_ple_collisions() {
    let mut c = Directory::new(2);
    c.epoch = 1;
    assert_eq!(c.route(0, 10, 6), (MISS | 6, 1));
    assert_eq!(c.route(0, 10, 166), (MISS | 6, 0));
    assert_eq!(c.route(0, 11, 166), (MISS | 166, 0));
    assert_eq!(c.route(1, 10, 326), (MISS | 326, 2));
    c.epoch += 1;
    assert_eq!(c.route(0, 10, 6), (0, 0));
    assert_eq!(c.route(0, 11, 6), (MISS | 6, 0));
    c.epoch += 1;
    assert_eq!(c.route(0, 11, 6), (MISS | 6, 1));
    assert_eq!(c.route(1, 10, 166), (1, 0));
}

struct Ple {
    directory: Option<std::sync::Mutex<Directory>>,
    table: FileMap,
    hash: [u64; 3],
    offsets: [u64; 16],
    sizes: [u64; 16],
}
// One token to embed: its position and the two tokens before it.
#[derive(Clone, Copy)]
struct Lookup {
    token: u32,
    position: usize,
    history: [u32; 2],
}
fn next_history(history: [u32; 2], token: u32) -> [u32; 2] {
    if token == 248044 {
        [token; 2]
    } else {
        [token, history[0]]
    }
}
// Consecutive tokens of one sequence, and the history after them.
fn lookups(ids: &[u32], position: usize, mut history: [u32; 2]) -> (Vec<Lookup>, [u32; 2]) {
    let rows = ids.iter().enumerate().map(|(i, &token)| {
        let row = Lookup {
            token,
            position: position + i,
            history,
        };
        history = next_history(history, token);
        row
    });
    (rows.collect(), history)
}

impl Ple {
    fn fill(
        &self,
        ids: &[u32],
        pos: usize,
        h: [u32; 2],
        slice: &mut [f32],
    ) -> Result<([u32; 2], usize)> {
        let (rows, history) = lookups(ids, pos, h);
        Ok((history, self.fill_rows(&rows, slice)?))
    }
    // The rows of one pass. Returns the number of staged words.
    fn fill_rows(&self, rows: &[Lookup], slice: &mut [f32]) -> Result<usize> {
        ensure!(slice.len() >= STAGING * rows.len());
        ensure!(
            rows.iter()
                .all(|row| row.position < CONTEXT && row.token < 248320),
            "token or context out of range"
        );
        let offset = self.table.tensors["per_layer_token_embd.weight"].offset;
        let mut cache = self.directory.as_ref().map(|lock| lock.lock().unwrap());
        if let Some(c) = cache.as_mut() {
            c.epoch += 1;
        }
        let mut used = if cache.is_some() {
            rows.len() * HEADER
        } else {
            rows.len() * PACKED_ROW
        };
        for (z, row) in rows.iter().enumerate() {
            let (token, h) = (row.token, row.history);
            let base = z * if cache.is_some() { HEADER } else { PACKED_ROW };
            slice[base] = f32::from_bits(token);
            slice[base + 1] = f32::from_bits(row.position as u32);
            let mut key = (token as u64 * self.hash[0]) ^ (h[0] as u64 * self.hash[1]);
            for group in 0..2 {
                if group == 1 {
                    key ^= h[1] as u64 * self.hash[2];
                }
                let dst = if let Some(c) = cache.as_mut() {
                    let (src, promote) = c.route(group, key, used as u32);
                    slice[base + 2 + group * 2] = f32::from_bits(src);
                    slice[base + 3 + group * 2] = f32::from_bits(promote);
                    if src != (MISS | used as u32) {
                        continue;
                    }
                    used += BUNDLE;
                    used - BUNDLE
                } else {
                    base + 2 + group * BUNDLE
                };
                for j in 0..8 {
                    let i = group * 8 + j;
                    let row = self.offsets[i] + key % self.sizes[i];
                    let from = offset + row as usize * 80;
                    let raw = &self.table.data[from..from + 80];
                    // The destination holds 20 words per original Q4_1 row.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            raw.as_ptr(),
                            slice[dst + j * 20..].as_mut_ptr().cast::<u8>(),
                            raw.len(),
                        );
                    }
                }
            }
        }
        Ok(used)
    }
}

pub struct Engine {
    mtp: Option<mtp::Native>,
    cache_enabled: bool,
    prefixes: Vec<prefix::Prefix>,
    selector: sample::Selector,
    graph: CudaGraph,
    accept_graphs: Vec<CudaGraph>,
    sample_accept: Vec<CudaGraph>,
    block_accept: Vec<CudaGraph>,
    draft: Option<CudaGraph>,
    _draft_cache: Option<CudaSlice<f32>>,
    prefill: CudaGraph,
    wide_prefill: Vec<(usize, CudaGraph)>,
    extra_verify: Vec<(CudaGraph, CudaGraph)>,
    verify32: CudaGraph,
    verify32_head: CudaGraph,
    verify: CudaGraph,
    verify_head: CudaGraph,
    head: CudaGraph,
    fast_head: Option<head::FastHead>,
    streams: Option<streams::Streams>,
    _module: Arc<CudaModule>,
    _weights: HashMap<String, CudaSlice<u8>>,
    scratch: CudaSlice<f32>,
    _qbuf: CudaSlice<u32>,
    state: CudaSlice<f32>,
    delta_state: CudaSlice<f32>,
    delta_bak: CudaSlice<f32>,
    delta_log: CudaSlice<f32>,
    ssm_ptrs: CudaSlice<u64>,
    kv: vmm::VirtualKv,
    _index: CudaSlice<f32>,
    input: CudaSlice<f32>,
    pinned_in: vmm::PinnedBuf<f32>,
    pinned_cursor: usize,
    logits: CudaSlice<f32>,
    stream: Arc<CudaStream>,
    ple: Arc<Ple>,
    fused: Vec<draft::Fused>,
    history: [u32; 2],
    position: usize,
}

fn addr<T>(s: &CudaSlice<T>, stream: &CudaStream) -> u64 {
    s.device_ptr(stream).0
}

#[derive(Clone, Copy, Default)]
struct Options {
    draft_mix: bool,
    draft_mma: bool,
    mix_mma: bool,
    moe_mma: bool,
    wide_moe: bool,
    tile_moe: bool,
    wide_dense: bool,
    wide_mix: bool,
    compact_moe: bool,
    fuse_router: bool,
    fast_moe: bool,
    fast_sample: bool,
    fast_verify: bool,
    fast_head: bool,
    mma: bool,
    parallel: bool,
    overlap: bool,
    read_ahead: bool,
    wy: bool,
    chunked: bool,
    reference: bool,
}
impl Options {
    fn from_env() -> Self {
        fn flag(key: &str, default: bool) -> bool {
            std::env::var(key).map_or(default, |x| x == "1")
        }
        Self {
            draft_mix: false,
            draft_mma: flag(
                "BAREBACK_DRAFT_MMA",
                flag("BAREBACK_MMA", true) && flag("BAREBACK_REPACK", true),
            ),
            mix_mma: flag("BAREBACK_MIX_MMA", flag("BAREBACK_MMA", true)),
            moe_mma: flag("BAREBACK_MOE_MMA", flag("BAREBACK_MMA", true)),
            wide_moe: flag("BAREBACK_WIDE_MOE", true),
            tile_moe: flag("BAREBACK_TILE_MOE", true),
            wide_dense: flag("BAREBACK_WIDE_DENSE", true),
            wide_mix: flag("BAREBACK_WIDE_MIX", true),
            compact_moe: flag("BAREBACK_COMPACT_MOE", true),
            fuse_router: flag("BAREBACK_FUSE_ROUTER", true),
            fast_moe: flag("BAREBACK_FAST_MOE", true),
            fast_sample: flag("BAREBACK_FAST_SAMPLE", true),
            fast_verify: flag("BAREBACK_FAST_VERIFY", true),
            fast_head: flag("BAREBACK_FAST_HEAD", true),
            wy: flag(
                "BAREBACK_WY32",
                flag("BAREBACK_MMA", true) && !flag("BAREBACK_CHUNKED", false),
            ),
            chunked: flag("BAREBACK_CHUNKED", false),
            mma: flag("BAREBACK_MMA", true),
            parallel: flag("BAREBACK_PARALLEL", true),
            overlap: flag("BAREBACK_OVERLAP", true),
            read_ahead: flag("BAREBACK_READ_AHEAD", true),
            reference: false,
        }
    }
}

#[derive(Clone)]
struct Plan<'a> {
    options: Options,
    aux: Option<&'a Arc<CudaStream>>,
    stream: &'a Arc<CudaStream>,
    module: &'a Arc<CudaModule>,
    weights: &'a HashMap<String, u64>,
    file: &'a FileMap,
    draft: Option<&'a FileMap>,
    cache: u64,
    scratch: u64,
    qx: u64,
    qd: u64,
    state: u64,
    delta_state: u64,
    delta_bak: u64,
    delta_log: u64,
    kv: [u64; 10],
    index: u64,
    input: u64,
    logits: u64,
    batch: u32,
    // Table naming the sequence of each position, in a pass of parallel
    // streams. Without one, the positions are consecutive tokens.
    slots: Option<u64>,
    last_quant: std::cell::Cell<Option<(u64, usize)>>,
}
impl Plan<'_> {
    fn slot(&self, n: u64) -> u64 {
        self.scratch + n * SLOT
    }
    fn w(&self, key: &str) -> u64 {
        self.weights
            .get(key)
            .copied()
            .unwrap_or_else(|| self.weights[&format!("packed:{key}")])
    }
    fn packed(&self, key: &str) -> bool {
        !self.weights.contains_key(key) && self.weights.contains_key(&format!("packed:{key}"))
    }
    fn launch_raw(&self, name: &str, x: u32, y: u32, n: u32, params: &[u64]) -> Result<()> {
        #[cfg(test)]
        bench::stamp(self, name, x, y)?;
        let func = self.module.load_function(name)?;
        let mut call = self.stream.launch_builder(&func);
        for p in params {
            call.arg(p);
        }
        let batch = self.batch as u64;
        let save = u64::from(matches!(self.batch, 2 | 4 | 8 | 16 | 32));
        let serial = matches!(name, "ple_conv" | "conv_l2" | "delta");
        if serial || name == "index_rope" {
            call.arg(&batch);
            call.arg(&save);
        }
        // Packed projections use the same launch shape as their standard counterpart.
        let name = name.strip_prefix("packed_").unwrap_or(name);
        let z = if matches!(name, "wy_delta" | "wy_tiles")
            || name.starts_with("wide_")
            || name.starts_with("compact_")
            || matches!(
                name,
                "router_shared" | "hc_up_mix_2" | "hc_up_mix_4" | "prefetch"
            ) {
            1
        } else if matches!(
            name,
            "moe_group"
                | "moe_mma_up"
                | "moe_mma_down"
                | "exps_up_grouped"
                | "exps_down_grouped"
                | "exps_down_stream"
        ) {
            self.batch.div_ceil(64)
        } else if serial
            || matches!(
                name,
                "draft_walk"
                    | "delta_chunk4"
                    | "conv_tail"
                    | "copy_delta"
                    | "verify_recurrent_2"
                    | "verify_recurrent_4"
                    | "verify_recurrent_8"
                    | "q8_r4_t7_draft"
                    | "draft_head_mma"
            )
        {
            1
        } else if matches!(
            name,
            "dense_f8"
                | "mix_up_mma"
                | "mix_down_mma"
                | "q8_wide_8"
                | "q8_r1_t8"
                | "q8_r2_t8"
                | "shexp_up_8"
                | "hc_up_mix_8"
                | "router_f_8"
        ) {
            self.batch / 8
        } else if matches!(name, "q8_wide_2" | "q8_wide_4" | "q8_r2_t2" | "q8_r2_t4") {
            1
        } else if matches!(name, "q8_r2_t16" | "q8_mma16") {
            self.batch / 16
        } else if matches!(name, "q8_mma64" | "mix_up_mma64") {
            self.batch / 64
        } else {
            self.batch
        };
        unsafe {
            call.launch(LaunchConfig {
                grid_dim: (x, y, z),
                block_dim: (n, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        Ok(())
    }
    fn launch(&self, name: &str, x: u32, y: u32, n: u32, params: &[u64]) -> Result<()> {
        if !matches!(name, "route" | "moe_group" | "draft_rope") {
            self.last_quant.set(None);
        }
        self.launch_raw(name, x, y, n, params)
    }
    fn run(&self, name: &str, x: u32, n: u32, p: &[u64]) -> Result<()> {
        self.launch(name, x, 1, n, p)
    }
    // Kernels that read or write the state of a sequence. In a pass of
    // parallel streams their stream variant finds it through the slot table.
    fn stateful(&self, name: &str, x: u32, y: u32, n: u32, params: &[u64]) -> Result<()> {
        let Some(slots) = self.slots else {
            return self.launch(name, x, y, n, params);
        };
        self.launch(
            &format!("stream_{name}"),
            x,
            y,
            n,
            &[params, &[slots]].concat(),
        )
    }
    // Verification keeps what the rollback of a rejected draft needs.
    fn rollback(&self) -> bool {
        self.slots.is_none() && matches!(self.batch, 2 | 4 | 8 | 16 | 32)
    }
    // Index keys of one attention layer.
    fn pool(&self, layer: usize) -> u64 {
        let context = if self.slots.is_some() {
            streams::CONTEXT
        } else {
            CONTEXT
        };
        self.index + (layer * (context / 4 + 1) * 128 * 4) as u64
    }
    pub(super) fn rms_quant(&self, x: u64, w: u64, y: u64) -> Result<()> {
        self.launch_raw("rms", 1, 1, 256, &[x, w, y, self.qx, self.qd])?;
        self.last_quant.set(Some((y, 2048)));
        Ok(())
    }
    pub(super) fn swiglu_quant(&self, blocks: u32, gate: u64, up: u64, n: usize) -> Result<()> {
        self.launch_raw("swiglu", blocks, 1, 256, &[gate, up, self.qx, self.qd])?;
        self.last_quant.set(Some((gate, n)));
        Ok(())
    }
    // Scores, softmax and gated values over the selected K/V rows: query in
    // slot 5, selected groups in slot 11, result in slot 10.
    pub(super) fn attend(&self, kv: u64) -> Result<()> {
        let s = |n| self.slot(n);
        // One row per warp hides the K/V fetch latency of a single step.
        let columns = if self.batch == 1 { 512 } else { 64 };
        let scores = [s(5), kv, s(14), s(11), self.input];
        self.stateful("scores_gqa", columns, 2, 128, &scores)?;
        self.run("attention_softmax", 2, 256, &[s(14), self.input])?;
        // The thread count sets the order of the sums: keep it for every batch.
        let values = [kv, s(14), s(5), s(10), s(11), self.input];
        self.stateful("values_gqa", 64, 1, 128, &values)
    }
    // What reading ahead pays for, as measured: every weight in passes of up
    // to four positions, which wait on memory, and the small mixer matrices
    // in prefill, which otherwise start cold. In between it costs time.
    fn worth_reading_ahead(&self, key: &str) -> bool {
        match self.batch as usize {
            1..=4 => true,
            PREFILL.. => key.contains(".hc_"),
            _ => false,
        }
    }
    // Warm the cache with weights, in the order given, on the second stream
    // once the work enqueued so far is done. Glue kernels leave the memory
    // bus idle: this fills that time, and nothing waits for it.
    fn read_ahead(&self, keys: &[String]) -> Result<()> {
        let Some(stream) = self.aux.filter(|_| self.options.read_ahead) else {
            return Ok(());
        };
        let wanted: Vec<_> = keys
            .iter()
            .filter(|key| self.worth_reading_ahead(key))
            .collect();
        if wanted.is_empty() {
            return Ok(());
        }
        stream.join(self.stream)?;
        let reader = Self {
            stream,
            aux: None,
            ..self.clone()
        };
        wanted.into_iter().try_for_each(|key| {
            let bytes = self.file.tensors[key].len as u64;
            reader.launch_raw("prefetch", 64, 1, 256, &[self.w(key), bytes])
        })
    }
    fn ensure_quant(&self, x: u64, n: usize) -> Result<()> {
        if self.last_quant.get() == Some((x, n)) {
            return Ok(());
        }
        let xs = if x == self.input + 8 { 2050 } else { ARENA };
        self.launch_raw(
            "quant_q8",
            n.div_ceil(128) as u32,
            1,
            128,
            &[x, self.qx, self.qd, n as u64, xs as u64],
        )?;
        self.last_quant.set(Some((x, n)));
        Ok(())
    }
    fn mv(&self, name: &str, x: u64, y: u64, n: usize, rows: usize) -> Result<()> {
        let key = format!("{name}.weight");
        let t = match key.strip_prefix("df:") {
            Some(name) => self.draft.context("no draft file")?.tensors.get(name),
            None => self.file.tensors.get(&key),
        }
        .with_context(|| format!("missing {key}"))?;
        let expert = name.ends_with("_exps");
        let shape = if expert {
            vec![n, rows, 256]
        } else if rows == 1 {
            vec![n]
        } else {
            vec![n, rows]
        };
        ensure!(
            t.dims == shape && matches!(t.kind, 0 | 8 | 12 | 13 | 23 | 30),
            "unsupported {key} {t:?}"
        );
        if self.is_reference() && !matches!(t.kind, 0 | 30) {
            return self.reference_mv(&key, x, y, n, rows, t.kind, expert);
        }
        let xs = if x == self.input + 8 { 2050 } else { ARENA };
        let ys = if y == self.logits { 248320 } else { ARENA };
        if !expert && t.kind == 8 {
            self.ensure_quant(x, n)?;
            if self.options.mma
                && self.batch >= PREFILL as u32
                && rows >= 2048
                && rows.is_multiple_of(16)
                && n >= 1024
            {
                // Every prompt width is a multiple of 64 positions.
                let wide = self.options.wide_dense && self.batch.is_multiple_of(64);
                let kernel = match (self.packed(&key), wide) {
                    (true, true) => "packed_q8_mma64",
                    (true, false) => "packed_q8_mma16",
                    (false, true) => "q8_mma64",
                    (false, false) => "q8_mma16",
                };
                return self.launch_raw(
                    kernel,
                    rows.div_ceil(64) as u32,
                    1,
                    128,
                    &[
                        self.w(&key),
                        self.qx,
                        self.qd,
                        y,
                        n as u64,
                        rows as u64,
                        ys as u64,
                    ],
                );
            }
            if n >= 8192 && rows <= 260 {
                let packed = self.packed(&key);
                return if self.batch == 1 {
                    self.launch_raw(
                        if packed {
                            "packed_q8_wide_1"
                        } else {
                            "q8_wide_1"
                        },
                        rows as u32,
                        1,
                        WIDE_THREADS,
                        &[self.w(&key), self.qx, self.qd, y, n as u64, rows as u64],
                    )
                } else {
                    self.launch_raw(
                        match (packed, self.batch) {
                            (true, 2) => "packed_q8_wide_2",
                            (true, 4) => "packed_q8_wide_4",
                            (true, _) => "packed_q8_wide_8",
                            (_, 2) => "q8_wide_2",
                            (_, 4) => "q8_wide_4",
                            _ => "q8_wide_8",
                        },
                        rows as u32,
                        1,
                        WIDE_THREADS,
                        &[
                            self.w(&key),
                            self.qx,
                            self.qd,
                            y,
                            n as u64,
                            rows as u64,
                            ys as u64,
                        ],
                    )
                };
            }
            if self.batch == 1 {
                return self.launch_raw(
                    if self.packed(&key) {
                        "packed_mv_q8"
                    } else {
                        "mv_q8"
                    },
                    rows.div_ceil(4) as u32,
                    1,
                    128,
                    &[self.w(&key), self.qx, self.qd, y, n as u64, rows as u64],
                );
            }
            let (kernel, tile) = if self.batch == 2 {
                ("q8_r2_t2", 8)
            } else if self.batch == 4 {
                ("q8_r2_t4", 8)
            } else if self.batch >= 16 && rows >= 2048 {
                ("q8_r2_t16", 8)
            } else if rows >= 1024 {
                ("q8_r2_t8", 8)
            } else {
                ("q8_r1_t8", 4)
            };
            let packed_kernel;
            let kernel = if self.packed(&key) {
                packed_kernel = format!("packed_{kernel}");
                packed_kernel.as_str()
            } else {
                kernel
            };
            return self.launch_raw(
                kernel,
                rows.div_ceil(tile) as u32,
                1,
                128,
                &[
                    self.w(&key),
                    self.qx,
                    self.qd,
                    y,
                    n as u64,
                    rows as u64,
                    ys as u64,
                ],
            );
        }
        if !expert && self.batch >= 8 && matches!(t.kind, 0 | 30) {
            return self.launch_raw(
                "dense_f8",
                rows.div_ceil(4) as u32,
                1,
                128,
                &[
                    self.w(&key),
                    x,
                    y,
                    n as u64,
                    rows as u64,
                    t.kind as u64,
                    xs as u64,
                    ys as u64,
                ],
            );
        }
        let stride = if expert && n == 512 { 512 } else { 0 };
        if matches!(t.kind, 12 | 13 | 23) {
            self.ensure_quant(x, if stride > 0 { n * 8 } else { n })?;
        }
        let idx = if expert { self.slot(12) } else { 0 };
        self.launch_raw(
            "mv",
            rows.div_ceil(4) as u32,
            if expert { 8 } else { 1 },
            128,
            &[
                self.w(&key),
                x,
                y,
                n as u64,
                rows as u64,
                t.kind as u64,
                idx,
                stride as u64,
                self.qx,
                self.qd,
            ],
        )
    }
    // Single step uses direct indices. Blocks up to eight positions can
    // share a compact queue with one entry per distinct routed expert.
    fn small_experts(&self, layer: usize) -> Result<()> {
        let s = |n| self.slot(n);
        let g = format!("blk.{layer}.ffn_gate_exps.weight");
        let u = format!("blk.{layer}.ffn_up_exps.weight");
        let d = format!("blk.{layer}.ffn_down_exps.weight");
        let shared = format!("blk.{layer}.ffn_down_shexp");
        let layout = |key: &str, n, rows| -> Result<&'static str> {
            let t = &self.file.tensors[key];
            ensure!(
                t.dims == [n, rows, 256],
                "unexpected expert shape for {key}"
            );
            Ok(match t.kind {
                8 if layer == 40 => "q8",
                23 => "iq4",
                12 => "q4k",
                13 => "q5k",
                _ => anyhow::bail!("unsupported expert layout for {key}"),
            })
        };
        let up = layout(&g, 2048, 512)?;
        ensure!(layout(&u, 2048, 512)? == up, "mismatched gate/up kind");
        let down = layout(&d, 512, 2048)?;
        let (family, jobs) = if self.batch == 1 {
            ("direct", s(12))
        } else {
            ("compact", s(14))
        };
        self.launch_raw(
            &format!("{family}_up_{up}"),
            128,
            8 * self.batch,
            128,
            &[self.w(&g), self.w(&u), self.qx, self.qd, jobs, s(15)],
        )?;
        // shexp_up wrote its 512 values immediately after the routed rows.
        // Both projections now share a single 4608-element quantization.
        self.ensure_quant(s(15), 4096 + 512)?;
        self.launch_raw(
            &format!("{family}_down_{down}"),
            512,
            8 * self.batch,
            128,
            &[self.w(&d), self.qx, self.qd, jobs, s(8)],
        )?;
        let x = s(15) + 4096 * 4;
        let shared_plan = Self {
            qx: self.qx + 4096,            // one byte per activation per plane
            qd: self.qd + (4096 / 32) * 8, // float2 per scale
            last_quant: std::cell::Cell::new(Some((x, 512))),
            ..self.clone()
        };
        shared_plan.mv(&shared, x, s(9), 512, 2048)?;
        self.last_quant.set(None);
        Ok(())
    }
    // The routed experts of a prompt pass. A job owns one expert and up to
    // 64 of its routes, so the expert's weights are read once per 64 routes
    // (BAREBACK_TILE_MOE=0: once per eight). Reading them is most of the cost:
    // on real text nearly every expert of a layer gets a few routes.
    fn wide_experts(&self, layer: usize, up_kind: u32, down_kind: u32) -> Result<()> {
        let s = |n| self.slot(n);
        let w = |part: &str| self.w(&format!("blk.{layer}.ffn_{part}_exps.weight"));
        let batch = self.batch as u64;
        let (size, jobs) = if self.options.tile_moe {
            ("64", self.batch / 8 + 252)
        } else {
            ("", self.batch + 224)
        };
        let launch = |kernel: &str, x, args: &[u64]| {
            self.launch_raw(&format!("{kernel}{size}"), x, jobs, 128, args)
        };
        self.launch_raw(
            &format!("wide_routes{size}"),
            1,
            1,
            256,
            &[s(12), s(14), batch],
        )?;
        let up = [
            w("gate"),
            w("up"),
            self.qx,
            self.qd,
            s(14),
            s(15),
            up_kind as u64,
        ];
        launch("wide_expert_up", 8, &up)?;
        self.ensure_quant(s(15), 4096)?;
        let down = [
            w("down"),
            0,
            self.qx,
            self.qd,
            s(14),
            s(8),
            down_kind as u64,
        ];
        launch("wide_expert_down", 32, &down)
    }
    fn exps_ffn(&self, i: usize) -> Result<()> {
        let s = |n| self.slot(n);
        let gk = format!("blk.{i}.ffn_gate_exps.weight");
        let uk = format!("blk.{i}.ffn_up_exps.weight");
        let dk = format!("blk.{i}.ffn_down_exps.weight");
        let g_kind = self.file.tensors[&gk].kind;
        let d_kind = self.file.tensors[&dk].kind;
        ensure!(
            self.file.tensors[&uk].kind == g_kind,
            "mismatched gate/up kind"
        );
        self.ensure_quant(s(4), 2048)?;
        if self.is_reference() {
            self.reference_exps(i)
        } else if self.batch == 1 {
            self.launch_raw(
                "exps_up_1",
                512 / 4,
                8,
                128,
                &[
                    self.w(&gk),
                    self.w(&uk),
                    self.qx,
                    self.qd,
                    s(12),
                    s(15),
                    g_kind as u64,
                ],
            )?;
            self.ensure_quant(s(15), 4096)?;
            self.mv(&format!("blk.{i}.ffn_down_exps"), s(15), s(8), 512, 2048)
        } else {
            if self.options.wide_moe && self.options.moe_mma && self.batch >= PREFILL as u32 {
                return self.wide_experts(i, g_kind, d_kind);
            }
            let max_active = 256u32.min(8 * self.batch);
            // Restrict the changed FP32 accumulation order to full prefill.
            let tensor = self.options.moe_mma && self.batch >= PREFILL as u32;
            self.launch_raw(
                "moe_group",
                1,
                1,
                256,
                &[s(12), s(14), self.batch.min(64) as u64, tensor as u64],
            )?;
            if tensor {
                self.launch_raw(
                    "moe_mma_up",
                    512 / 64,
                    self.batch.min(64),
                    128,
                    &[
                        self.w(&gk),
                        self.w(&uk),
                        self.qx,
                        self.qd,
                        s(14),
                        s(15),
                        g_kind as u64,
                    ],
                )?;
            }
            self.launch_raw(
                "exps_up_grouped",
                512 / 4,
                max_active,
                128,
                &[
                    self.w(&gk),
                    self.w(&uk),
                    self.qx,
                    self.qd,
                    s(14),
                    s(15),
                    g_kind as u64,
                ],
            )?;
            self.ensure_quant(s(15), 4096)?;
            if tensor {
                self.launch_raw(
                    "moe_mma_down",
                    2048 / 64,
                    self.batch.min(64),
                    128,
                    &[self.w(&dk), 0, self.qx, self.qd, s(14), s(8), d_kind as u64],
                )?;
            }
            self.launch_raw(
                if self.options.fast_moe {
                    "exps_down_stream"
                } else {
                    "exps_down_grouped"
                },
                2048 / 4,
                max_active,
                128,
                &[self.w(&dk), self.qx, self.qd, s(14), s(8), d_kind as u64],
            )
        }
    }
    fn mixer_tail(&self, prefix: &str, head: bool) -> Result<()> {
        let s = |n| self.slot(n);
        let down = format!("{prefix}_down{}", if head { "" } else { "_inject" });
        let tensor = self.options.mix_mma && !head && self.batch >= PREFILL as u32;
        if tensor {
            let down_key = format!("{down}.weight");
            let up_key = format!("{prefix}_up.weight");
            let d = &self.file.tensors[&down_key];
            let u = &self.file.tensors[&up_key];
            ensure!(
                d.kind == 8 && d.dims == [8192, 260] && u.kind == 8 && u.dims == [256, 8192],
                "invalid mixer weights"
            );
            self.ensure_quant(s(1), 8192)?;
            self.launch_raw(
                if self.packed(&down_key) {
                    "packed_mix_down_mma"
                } else {
                    "mix_down_mma"
                },
                17,
                1,
                128,
                &[self.w(&down_key), self.qx, self.qd, s(2)],
            )?;
        } else {
            self.mv(&down, s(1), s(2), 8192, if head { 256 } else { 260 })?;
        }
        self.launch_raw("activate", 1, 1, 256, &[s(2), self.qx, self.qd])?;
        if self.is_reference() {
            return self.reference_mixer_up(prefix);
        }
        self.launch_raw(
            // At 64 positions the wide kernel has too few blocks for the GPU.
            if tensor && self.options.wide_mix && self.batch >= 128 {
                "mix_up_mma64"
            } else if tensor {
                "mix_up_mma"
            } else if self.batch == 2 {
                "hc_up_mix_2"
            } else if self.batch == 4 {
                "hc_up_mix_4"
            } else if self.batch < 8 {
                "hc_up_mix_1"
            } else {
                "hc_up_mix_8"
            },
            if tensor { 2048 / 64 } else { 2048 / 4 },
            1,
            128,
            &[
                self.w(&format!("{prefix}_up.weight")),
                self.qx,
                self.qd,
                s(1),
                s(4),
            ],
        )?;
        self.last_quant.set(None);
        self.ensure_quant(s(4), 2048)
    }
    fn mixer(&self, prefix: &str, head: bool) -> Result<()> {
        let s = |n| self.slot(n);
        self.launch_raw(
            "rms",
            4,
            1,
            NORM_THREADS,
            &[
                s(0),
                self.w(&format!("{prefix}_norm.weight")),
                s(1),
                self.qx,
                self.qd,
            ],
        )?;
        self.last_quant.set(Some((s(1), 8192)));
        self.mixer_tail(prefix, head)
    }
    fn scatter_into_mixer(&self, out_slot: u64, prefix: &str) -> Result<()> {
        let s = |n| self.slot(n);
        self.launch_raw(
            "scatter_rms",
            4,
            1,
            NORM_THREADS,
            &[
                s(0),
                s(out_slot),
                s(2),
                self.w(&format!("{prefix}_norm.weight")),
                s(1),
                self.qx,
                self.qd,
            ],
        )?;
        self.last_quant.set(Some((s(1), 8192)));
        self.mixer_tail(prefix, false)
    }
    fn record_accept(
        &self,
        n: u64,
        ptrs: u64,
        sampling: Option<u64>,
        block: bool,
    ) -> Result<CudaGraph> {
        let out = self.slot(9);
        self.capture(|| {
            if let Some(params) = sampling {
                let rows = Self {
                    batch: n as u32,
                    ..self.clone()
                };
                rows.enqueue_ranks(params)?;
                if block {
                    self.launch_raw(
                        "block_pick",
                        1,
                        1,
                        n as u32 * 32,
                        &[self.slot(12), params, self.input, out, n],
                    )?;
                } else {
                    rows.run("sample_pick", 1, 32, &[self.slot(12), params, out, n])?;
                }
            }
            if !block {
                self.launch_raw("accept_prefix", 1, 1, 32, &[self.input, out, n])?;
            }
            self.launch_raw(
                "accept_small",
                SMALL_STATE.div_ceil(256) as u32,
                1,
                256,
                &[self.state, out, n],
            )?;
            self.launch_raw(
                "accept_delta",
                1024,
                30,
                128,
                &[
                    self.delta_bak,
                    self.delta_log,
                    ptrs,
                    self.delta_state,
                    out,
                    n,
                ],
            )
        })
    }
    fn record(&self, head: bool) -> Result<CudaGraph> {
        self.capture(|| self.enqueue(head))
    }
    // A capture can only depend on a second stream it already contains, and
    // must join it before ending. Bracket the work so that a plan of any
    // batch size inside it can read ahead.
    pub(super) fn with_read_ahead(&self, work: impl FnOnce() -> Result<()>) -> Result<()> {
        let Some(aux) = self.aux.filter(|_| self.options.read_ahead) else {
            return work();
        };
        aux.join(self.stream)?;
        work()?;
        Ok(self.stream.join(aux)?)
    }
    fn capture(&self, work: impl FnOnce() -> Result<()>) -> Result<CudaGraph> {
        use cudarc::driver::sys::{
            CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
            CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        };
        self.last_quant.set(None);
        self.stream
            .begin_capture(CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        let result = self.with_read_ahead(work);
        let graph = self
            .stream
            .end_capture(CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH);
        result?;
        graph?.context("empty CUDA graph")
    }
    fn enqueue(&self, head: bool) -> Result<()> {
        self.enqueue_with_input(head, None)
    }
    fn enqueue_with_input(&self, head: bool, mapped: Option<u64>) -> Result<()> {
        self.last_quant.set(None);
        let s = |n| self.slot(n);
        let side = self
            .aux
            .filter(|_| self.options.overlap && self.batch >= 8 && !head)
            .map(|stream| Self {
                stream,
                aux: None,
                ..self.clone()
            });
        if head {
            self.mixer("output_hc", true)?;
            self.mv("output", s(4), self.logits, WIDTH, 248320)?;
            self.run("best", 256, 256, &[self.logits, s(8), 0])?;
            self.run("best", 1, 256, &[self.logits, s(8), s(9)])?;
        } else {
            let rollback = self.rollback();
            let fused_backup =
                rollback && self.options.fast_verify && matches!(self.batch, 2 | 4 | 8);
            if rollback && !fused_backup {
                let n4 = (DELTA_TOTAL / 4) as u64;
                self.launch_raw(
                    "copy_delta",
                    n4.div_ceil(256) as u32,
                    1,
                    256,
                    &[self.delta_state, self.delta_bak, n4],
                )?;
            }
            if let Some(&slots) = self.weights.get("ple:hot") {
                self.run(
                    "gather_ple",
                    1,
                    256,
                    &[
                        mapped.unwrap_or(self.input + (4 * STAGE_OFFSET) as u64),
                        self.input + (4 * PLE_OFFSET) as u64,
                        slots,
                    ],
                )?;
            }
            self.run(
                "embed",
                32,
                256,
                &[
                    self.w("token_embd.weight"),
                    self.input,
                    s(0),
                    self.input + (4 * PLE_OFFSET) as u64,
                ],
            )?;
            let mut conv_state = self.state + 9 * 8192 * 4;
            let mut ssm_idx = 0usize;
            let mut attn_norm_done = false;
            self.read_ahead(&layer_front(0))?;
            for i in 0..40 {
                let k = |name: &str| format!("blk.{i}.{name}");
                let w = |name: &str| self.w(&k(name));
                let mv = |name: &str, x, y, n, r| self.mv(&k(name), s(x), s(y), n, r);
                let capture = self.draft.is_some() && (20..=36).contains(&i) && i % 4 == 0;
                if capture && !self.options.draft_mix {
                    self.run(
                        "feature_mean",
                        8,
                        256,
                        &[s(0), s(16) + ((i - 20) / 4 * 2048 * 4) as u64],
                    )?;
                }
                if i == 1 {
                    self.mv(&k("ple_key"), self.input + 8, s(5), 2048, 8192)?;
                    self.mv(&k("ple_value"), self.input + 8, s(6), 2048, 2048)?;
                    self.run(
                        "rms",
                        4,
                        256,
                        &[s(0), w("ple_norm_query.weight"), s(7), 0, 0],
                    )?;
                    self.run("rms", 4, 256, &[s(5), w("ple_norm_key.weight"), s(8), 0, 0])?;
                    self.run("ple_gate", 4, 256, &[s(7), s(8), s(6), s(9)])?;
                    self.run(
                        "rms",
                        4,
                        256,
                        &[s(9), w("ple_norm_conv.weight"), s(10), 0, 0],
                    )?;
                    self.stateful(
                        "ple_conv",
                        32,
                        1,
                        256,
                        &[
                            s(10),
                            w("ple_conv1d.weight"),
                            self.state,
                            s(9),
                            s(0),
                            self.input,
                        ],
                    )?;
                }
                if attn_norm_done {
                    self.mixer_tail(&k("hc_attn"), false)?;
                } else {
                    self.mixer(&k("hc_attn"), false)?;
                }
                // Tap the mixed attention input before QKV projection. Keep
                // its Q8 activation cache live for the target network.
                if capture && self.options.draft_mix {
                    self.launch_raw(
                        "feature_copy",
                        2,
                        1,
                        256,
                        &[s(4), s(16) + ((i - 20) / 4 * 2048 * 4) as u64],
                    )?;
                }
                if i % 4 != 3 {
                    let q8 = |name: &str, rows| {
                        self.file
                            .tensors
                            .get(&k(name))
                            .is_some_and(|t| t.kind == 8 && t.dims == [2048, rows])
                    };
                    let fused_verify = self.options.fast_verify
                        && matches!(self.batch, 2 | 4 | 8)
                        && self.packed(&k("attn_qkv_gate.weight"));
                    if self.options.fast_moe
                        && (self.batch == 1 || fused_verify)
                        && !self.is_reference()
                        && q8("attn_qkv_gate.weight", 12288)
                        && q8("ssm_beta_alpha.weight", 64)
                    {
                        self.ensure_quant(s(4), 2048)?;
                        self.launch_raw(
                            match self.batch {
                                2 => "verify_recurrent_2",
                                4 => "verify_recurrent_4",
                                8 => "verify_recurrent_8",
                                _ if self.packed(&k("attn_qkv_gate.weight")) => "packed_recurrent",
                                _ => "q8_recurrent",
                            },
                            if fused_verify { 1544 } else { 3088 },
                            1,
                            128,
                            &[
                                w("attn_qkv_gate.weight"),
                                w("ssm_beta_alpha.weight"),
                                self.qx,
                                self.qd,
                                s(5),
                                s(6),
                            ],
                        )?;
                    } else {
                        mv("attn_qkv_gate", 4, 5, 2048, 12288)?;
                        mv("ssm_beta_alpha", 4, 6, 2048, 64)?;
                    }
                    self.read_ahead(&layer_back(i))?;
                    let parallel =
                        (self.options.parallel || self.options.chunked || self.options.wy)
                            && self.batch >= PREFILL as u32;
                    if parallel {
                        self.run(
                            "conv_prompt",
                            64,
                            128,
                            &[s(5), w("ssm_conv1d.weight"), conv_state, s(9)],
                        )?;
                        self.run("conv_tail", 96, 256, &[s(5), conv_state, self.batch as u64])?;
                        self.run(
                            "delta_gates",
                            1,
                            32,
                            &[s(6), w("ssm_dt.bias"), w("ssm_a"), s(10)],
                        )?;
                    } else {
                        self.stateful(
                            "conv_l2",
                            64,
                            1,
                            128,
                            &[s(5), w("ssm_conv1d.weight"), conv_state],
                        )?;
                    }
                    if rollback {
                        self.launch_raw(
                            "log_delta_in",
                            33,
                            1,
                            256,
                            &[
                                s(5),
                                s(6),
                                self.delta_log + (ssm_idx * 32 * 8256 * 4) as u64,
                            ],
                        )?;
                    }
                    if parallel && self.options.wy {
                        self.run("wy_tiles", self.batch, 256, &[s(9), s(10), s(11)])?;
                        self.run(
                            "wy_delta",
                            256,
                            32,
                            &[
                                s(9),
                                s(11),
                                self.delta_state + (ssm_idx * DELTA_LAYER * 4) as u64,
                                s(7),
                                self.batch as u64,
                            ],
                        )?;
                    } else if parallel && self.options.chunked {
                        self.run("delta_gram", 16, 128, &[s(9), s(11)])?;
                        self.run(
                            "delta_chunk4",
                            1024,
                            128,
                            &[
                                s(9),
                                s(10),
                                s(11),
                                self.delta_state + (ssm_idx * DELTA_LAYER * 4) as u64,
                                s(7),
                                self.batch as u64,
                            ],
                        )?;
                    } else {
                        self.stateful(
                            "delta",
                            1024,
                            1,
                            128,
                            &[
                                if parallel { s(9) } else { s(5) },
                                if parallel { s(10) } else { s(6) },
                                if parallel { 0 } else { w("ssm_dt.bias") },
                                w("ssm_a"),
                                self.delta_state + (ssm_idx * DELTA_LAYER * 4) as u64,
                                s(7),
                                // Snapshot each FP32 element as the recurrence
                                // reads it. Avoid a separate 60 MiB source read.
                                if fused_backup {
                                    self.delta_bak + (ssm_idx * DELTA_LAYER * 4) as u64
                                } else {
                                    0
                                },
                            ],
                        )?;
                    }
                    self.launch_raw(
                        "gated_norm",
                        32,
                        1,
                        128,
                        &[s(7), w("ssm_norm.weight"), s(5), self.qx, self.qd],
                    )?;
                    self.last_quant.set(Some((s(7), 4096)));
                    mv("ssm_out", 7, 8, 4096, 2048)?;
                    conv_state += 3 * 8192 * 4;
                    ssm_idx += 1;
                } else {
                    let kv = self.kv[i / 4];
                    let pool = self.pool(i / 4);
                    // Index ranking uses independent float projections and temporary
                    // slots 9/10. The main branch can compute Q/K/V concurrently.
                    let rank = side.as_ref().unwrap_or(self);
                    if let Some(branch) = &side {
                        branch.stream.join(self.stream)?;
                    }
                    rank.mv(&k("indexer.q_proj"), s(4), s(9), 2048, 512)?;
                    rank.mv(&k("indexer.k_proj"), s(4), s(10), 2048, 128)?;
                    rank.stateful(
                        "index_rope",
                        5,
                        1,
                        128,
                        &[
                            s(9),
                            s(10),
                            w("indexer.q_norm.weight"),
                            w("indexer.k_norm.weight"),
                            pool,
                            self.input,
                            self.state + ((SMALL_STATE - 10 * 128 + i / 4 * 128) * 4) as u64,
                        ],
                    )?;
                    rank.stateful(
                        "index_scores",
                        256,
                        1,
                        128,
                        &[s(9), pool, s(14), self.input],
                    )?;
                    rank.run("choose_groups", 1, 512, &[s(14), s(11), self.input])?;
                    self.ensure_quant(s(4), 2048)?;
                    mv("attn_q", 4, 5, 2048, 8192)?;
                    mv("attn_k", 4, 6, 2048, 512)?;
                    mv("attn_v", 4, 7, 2048, 512)?;
                    self.read_ahead(&layer_back(i))?;
                    self.stateful(
                        "rope",
                        18,
                        1,
                        256,
                        &[
                            s(5),
                            s(6),
                            s(7),
                            w("attn_q_norm.weight"),
                            w("attn_k_norm.weight"),
                            kv,
                            self.input,
                        ],
                    )?;
                    if let Some(branch) = &side {
                        self.stream.join(branch.stream)?;
                    }
                    self.attend(kv)?;
                    mv("attn_output", 10, 8, 4096, 2048)?;
                }
                self.scatter_into_mixer(8, &k("hc_ffn"))?;
                let fast = self.options.fast_moe && !self.is_reference();
                let compact = fast && self.options.compact_moe && matches!(self.batch, 2 | 4 | 8);
                let small = compact || (fast && self.batch == 1);
                let shared = if small { s(15) + 4096 * 4 } else { s(6) };
                let fused = fast && self.options.fuse_router && self.batch <= 8;
                self.ensure_quant(s(4), 2048)?;
                if fused {
                    self.launch_raw(
                        "router_shared",
                        385,
                        1,
                        128,
                        &[
                            w("ffn_gate_inp.weight"),
                            w("ffn_gate_inp_shexp.weight"),
                            s(4),
                            s(5),
                            w("ffn_gate_shexp.weight"),
                            w("ffn_up_shexp.weight"),
                            self.qx,
                            self.qd,
                            shared,
                            self.batch as u64,
                        ],
                    )?;
                } else {
                    self.launch_raw(
                        if self.batch < 8 {
                            "router_f_1"
                        } else {
                            "router_f_8"
                        },
                        257,
                        1,
                        128,
                        &[
                            w("ffn_gate_inp.weight"),
                            w("ffn_gate_inp_shexp.weight"),
                            s(4),
                            s(5),
                        ],
                    )?;
                }
                if compact {
                    self.launch_raw(
                        "compact_route",
                        1,
                        1,
                        self.batch * 32,
                        &[s(5), s(12), s(13), s(14)],
                    )?;
                } else if fast {
                    self.launch_raw("route_warp", 1, 1, 32, &[s(5), s(12), s(13)])?;
                } else {
                    self.run("route", 1, 256, &[s(5), s(12), s(13)])?;
                }
                if self.is_reference() {
                    self.reference_shexp(i)?;
                } else if !fused {
                    self.launch_raw(
                        if self.batch < 8 {
                            "shexp_up_1"
                        } else {
                            "shexp_up_8"
                        },
                        128,
                        1,
                        128,
                        &[
                            w("ffn_gate_shexp.weight"),
                            w("ffn_up_shexp.weight"),
                            self.qx,
                            self.qd,
                            shared,
                        ],
                    )?;
                }
                if small {
                    self.small_experts(i)?;
                } else {
                    self.exps_ffn(i)?;
                    self.ensure_quant(s(6), 512)?;
                    mv("ffn_down_shexp", 6, 9, 512, 2048)?;
                }
                if i < 39 {
                    self.read_ahead(&layer_front(i + 1))?;
                }
                self.run("combine", 8, 256, &[s(8), s(13), s(9), s(5), s(10)])?;
                let next = i + 1;
                let can_fuse_next = next < 40
                    && next != 1
                    && (self.options.draft_mix
                        || !(self.draft.is_some() && (20..=36).contains(&next) && next % 4 == 0));
                if can_fuse_next {
                    self.launch_raw(
                        "scatter_rms",
                        4,
                        1,
                        NORM_THREADS,
                        &[
                            s(0),
                            s(10),
                            s(2),
                            self.w(&format!("blk.{next}.hc_attn_norm.weight")),
                            s(1),
                            self.qx,
                            self.qd,
                        ],
                    )?;
                    self.last_quant.set(Some((s(1), 8192)));
                    attn_norm_done = true;
                } else {
                    self.run("scatter", 32, 256, &[s(0), s(10), s(2)])?;
                    attn_norm_done = false;
                }
            }
            if self.draft.is_some() {
                self.inject()?;
            }
        }
        #[cfg(test)]
        bench::stamp(self, "end", 0, 0)?;
        Ok(())
    }
}

fn numbers<const N: usize>(file: &FileMap, key: &str) -> Result<[u64; N]> {
    let arr = file
        .meta
        .get(key)
        .and_then(|v| v.as_array())
        .context("missing PLE metadata")?;
    ensure!(arr.len() == N);
    let mut result = [0; N];
    for (i, v) in arr.iter().enumerate() {
        result[i] = v.as_u64().context("invalid PLE value")?;
    }
    Ok(result)
}

// Without this, n-gram rows are read from disk the first time a token needs them.
pub fn warm_table(table: &FileMap) {
    eprintln!("Warming PLE table in RAM...");
    vmm::warm_mmap(&table.data);
}

impl Engine {
    #[cfg(test)]
    pub fn load(file: &FileMap, table: FileMap, draft: Option<&FileMap>) -> Result<Self> {
        warm_table(&table);
        Self::load_with_mtp(file, table, draft, false)
    }
    pub fn load_with_mtp(
        file: &FileMap,
        table: FileMap,
        draft: Option<&FileMap>,
        native: bool,
    ) -> Result<Self> {
        // The non-matrix kernels read fixed-size arrays. Check the layout before
        // handing the driver any addresses derived from GGUF metadata.
        let check = |name: &str, dims: &[usize], kind: u32| -> Result<()> {
            let t = file
                .tensors
                .get(name)
                .with_context(|| format!("missing {name}"))?;
            ensure!(t.dims == dims && t.kind == kind, "wrong layout for {name}");
            Ok(())
        };
        if native {
            for (name, dims, kind) in [
                ("nextn.eh_proj", &[4096usize, 2048][..], 8),
                ("nextn.hnorm", &[8192], 0),
                ("nextn.enorm", &[2048], 0),
                ("nextn.hc_head_norm", &[8192], 0),
                ("hc_attn_norm", &[8192], 0),
                ("hc_ffn_norm", &[8192], 0),
                ("attn_k_norm", &[256], 0),
                ("attn_q_norm", &[256], 0),
                ("indexer.k_norm", &[128], 0),
                ("indexer.q_norm", &[128], 0),
                ("indexer.k_proj", &[2048, 128], 30),
                ("indexer.q_proj", &[2048, 512], 30),
                ("ffn_gate_inp", &[2048, 256], 0),
                ("ffn_gate_inp_shexp", &[2048], 0),
                ("ffn_gate_shexp", &[2048, 512], 8),
                ("ffn_up_shexp", &[2048, 512], 8),
                ("ffn_up_exps", &[2048, 512, 256], 8),
                ("ffn_gate_exps", &[2048, 512, 256], 8),
                ("ffn_down_exps", &[512, 2048, 256], 8),
            ] {
                check(&format!("blk.40.{name}.weight"), dims, kind)?;
            }
        }
        check("output_hc_norm.weight", &[8192], 0)?;
        for i in 0..40 {
            let local =
                |name: &str, dims: &[usize], kind| check(&format!("blk.{i}.{name}"), dims, kind);
            for name in ["hc_attn_norm.weight", "hc_ffn_norm.weight"] {
                local(name, &[8192], 0)?;
            }
            if i == 1 {
                for name in [
                    "ple_norm_conv.weight",
                    "ple_norm_key.weight",
                    "ple_norm_query.weight",
                ] {
                    local(name, &[8192], 0)?;
                }
                local("ple_conv1d.weight", &[4, 8192], 30)?;
            }
            if i % 4 == 3 {
                local("indexer.q_norm.weight", &[128], 0)?;
                local("indexer.k_norm.weight", &[128], 0)?;
                local("indexer.q_proj.weight", &[2048, 512], 30)?;
                local("indexer.k_proj.weight", &[2048, 128], 30)?;
                local("attn_k_norm.weight", &[256], 0)?;
                local("attn_q_norm.weight", &[256], 0)?;
            } else {
                local("ssm_a", &[32], 0)?;
                local("ssm_dt.bias", &[32], 0)?;
                local("ssm_norm.weight", &[128], 0)?;
                local("ssm_conv1d.weight", &[4, 8192], 0)?;
            }
        }
        ensure!(
            file.meta["general.architecture"] == "qwen4exp"
                && file.meta["split.no"] == 0
                && table.meta["split.no"] == 1
        );
        let t = table
            .tensors
            .get("per_layer_token_embd.weight")
            .context("missing n-gram table")?;
        ensure!(
            t.kind == 3 && t.dims == [128, 160003584] && t.len >= 80 * 160003584,
            "expected Q4_1 n-gram table"
        );
        check("token_embd.weight", &[2048, 248320], 8)?;
        let hash = numbers(file, "qwen4exp.ple.layer_multipliers")?;
        ensure!(
            hash.iter().all(|&m| m <= u64::MAX / 248320),
            "invalid hash multipliers"
        );
        let offsets = numbers(file, "qwen4exp.ple.head_offsets")?;
        let sizes = numbers(file, "qwen4exp.ple.head_vocab_sizes")?;
        for i in 0..16 {
            ensure!(sizes[i] > 0 && offsets[i].saturating_add(sizes[i]) <= 160003584);
        }
        let (stream, module) = compile()?;
        eprintln!("Uploading model to GPU...");
        let mut to_upload = Vec::with_capacity(file.tensors.len());
        for (name, t) in &file.tensors {
            if !native && name.starts_with("blk.40.") {
                continue;
            }
            let (unit, size) = match t.kind {
                0 => (1, 4),
                8 => (32, 34),
                12 => (256, 144),
                13 => (256, 176),
                23 => (256, 136),
                30 => (1, 2),
                _ => anyhow::bail!("unsupported {name}"),
            };
            let n = t
                .dims
                .iter()
                .try_fold(1usize, |a, &b| a.checked_mul(b))
                .context("shape overflow")?;
            ensure!(
                n % unit == 0 && n / unit <= t.len / size,
                "invalid size {name}"
            );
            to_upload.push((name, t.offset, t.len));
        }
        to_upload.sort_by_key(|x| x.1);
        let upload_start = std::time::Instant::now();
        let mut weights = vmm::upload_unbuffered(&file.path, &to_upload, &stream)?;
        let weight_bytes: usize = weights.values().map(|v| v.len()).sum();
        eprintln!(
            "Target weights {} MiB in {:.3}s",
            weight_bytes >> 20,
            upload_start.elapsed().as_secs_f64()
        );
        // Pack only the device allocations. A tagged key ties every graph
        // (including diagnostics and DFlash2) to its actual physical layout.
        if std::env::var("BAREBACK_REPACK").as_deref() != Ok("0") {
            let pack = module.load_function("repack_q8")?;
            let mut bytes = 0usize;
            for (name, t) in &file.tensors {
                if t.kind != 8
                    || !(name == "output.weight"
                        || name.ends_with("_down_inject.weight")
                        || name == "output_hc_down.weight"
                        || name.ends_with(".attn_q.weight")
                        || name.ends_with(".attn_qkv_gate.weight")
                        || name.ends_with(".ssm_out.weight")
                        || name.ends_with(".attn_output.weight"))
                {
                    continue;
                }
                let [n, r] = t.dims[..] else { continue };
                if n % 512 != 0 || (r < 2048 && n != 8192) {
                    continue;
                }
                let Some(mut device) = weights.remove(name) else {
                    continue;
                };
                let tiles = n * r / 512;
                let mut call = stream.launch_builder(&pack);
                call.arg(&mut device);
                unsafe {
                    call.launch(LaunchConfig {
                        grid_dim: (tiles.try_into()?, 1, 1),
                        block_dim: (64, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
                }
                bytes += tiles * 544;
                weights.insert(format!("packed:{name}"), device);
            }
            stream.synchronize()?;
            eprintln!("Repacked {} MiB of Q8 weights in VRAM", bytes >> 20);
        }
        let mut options = Options::from_env();
        let draft_cache =
            if let Some(d) = draft {
                draft::upload(d, &stream, &mut weights)?;
                // ASCII '<' is unchanged by the tokenizer byte mapping.
                let guard: Vec<u8> = file.meta["tokenizer.ggml.tokens"]
                    .as_array()
                    .context("missing vocabulary")?
                    .iter()
                    .enumerate()
                    .map(|(i, t)| {
                        u8::from(
                            i == crate::structured::OPEN as usize
                                || t.as_str().is_none_or(|s| s.contains('<')),
                        )
                    })
                    .collect();
                ensure!(guard.len() == 248320 && guard[0] == 0);
                weights.insert("df:tool_guard".into(), stream.memcpy_stod(&guard)?);
                if options.draft_mma {
                    if let Some(w) = weights.get("packed:output.weight") {
                        let mut tile = stream.alloc_zeros::<u8>(248320 * 64 * 34)?;
                        let f = module.load_function("layout_head")?;
                        unsafe {
                            stream.launch_builder(&f).arg(w).arg(&mut tile).launch(
                                LaunchConfig {
                                    grid_dim: (248320, 1, 1),
                                    block_dim: (128, 1, 1),
                                    shared_mem_bytes: 0,
                                },
                            )?;
                        }
                        weights.insert("df:head_tile".into(), tile);
                    }
                }
                Some(stream.alloc_zeros::<f32>(5 * draft::CACHE)?)
            } else {
                None
            };
        let max_batch = std::env::var("BAREBACK_BATCH")
            .unwrap_or_else(|_| "256".into())
            .parse::<usize>()?;
        ensure!(
            matches!(max_batch, 64 | 128 | 256 | 512),
            "BAREBACK_BATCH must be 64, 128, 256 or 512"
        );
        let scratch = stream.alloc_zeros::<f32>(max_batch * ARENA)?;
        let qbuf = stream.alloc_zeros::<u32>(QBUF)?;
        let state = stream.alloc_zeros::<f32>(32 * SMALL_STATE)?;
        let delta_state = stream.alloc_zeros::<f32>(DELTA_TOTAL)?;
        let delta_bak = stream.alloc_zeros::<f32>(DELTA_TOTAL)?;
        let delta_log = stream.alloc_zeros::<f32>(30 * 32 * 8256)?;
        if native {
            mtp::buffers(&stream, &mut weights, max_batch)?;
        }
        let kv = vmm::VirtualKv::new(KV * 2).context("reserving 5 GiB attention cache")?;
        let index = stream.alloc_zeros::<f32>(10 * INDEX)?;
        let cache_mib = std::env::var("BAREBACK_PLE_CACHE_MIB")
            .unwrap_or_else(|_| "160".into())
            .parse::<usize>()?;
        ensure!(cache_mib <= 1024, "BAREBACK_PLE_CACHE_MIB must be 0..1024");
        let slots = 2 * ((cache_mib << 20) / (2 * BUNDLE * 4));
        let directory = if slots > 0 {
            weights.insert(
                "ple:hot".into(),
                stream.alloc_zeros::<u8>(slots * BUNDLE * 4)?,
            );
            Some(std::sync::Mutex::new(Directory::new(slots)))
        } else {
            None
        };
        eprintln!("PLE VRAM cache {cache_mib} MiB ({slots} n-grams)");
        let input = stream.alloc_zeros::<f32>(STAGE_OFFSET + max_batch * STAGING)?;
        let pinned_in = vmm::PinnedBuf::<f32>::new(8 * max_batch * STAGING)?;
        let logits = stream.alloc_zeros::<f32>(32 * 248320)?;
        stream.synchronize()?;
        let ptrs: HashMap<String, u64> = weights
            .iter()
            .map(|(k, v)| (k.clone(), addr(v, &stream)))
            .collect();
        let mut ssm_host = Vec::with_capacity(60);
        for i in (0..40).filter(|i| i % 4 != 3) {
            ssm_host.push(ptrs[&format!("blk.{i}.ssm_dt.bias")]);
            ssm_host.push(ptrs[&format!("blk.{i}.ssm_a")]);
        }
        let ssm_ptrs = stream.memcpy_stod(&ssm_host)?;
        stream.synchronize()?;
        let qb = addr(&qbuf, &stream);
        if let Some(d) = draft {
            let configured = std::env::var("BAREBACK_DRAFT_FEATURE").ok();
            let feature = configured
                .as_deref()
                .or_else(|| {
                    d.meta
                        .get("dflash.target_feature_tap")
                        .and_then(|v| v.as_str())
                })
                .or_else(|| {
                    d.meta
                        .get("dflash.target.feature_source")
                        .and_then(|v| v.as_str())
                })
                .unwrap_or("attn_mix");
            options.draft_mix = match feature {
                "attn_mix" | "attn_input" | "attn_in_next" | "post_next_hc_mix" => true,
                "mean" | "layer_input" | "hc_mean" => false,
                _ => {
                    anyhow::bail!("unsupported DFlash2 feature {feature}, choose attn_mix or mean")
                }
            };
            eprintln!(
                "DFlash2 feature={feature}, draft head MMA={}",
                options.draft_mma
            );
        }
        let aux = if options.overlap || options.read_ahead {
            Some(stream.fork()?)
        } else {
            None
        };
        eprintln!(
            "Prefill MMA={}, expert MMA={}, parallel gates={}, overlapping indexer={}, chunked delta={}",
            options.mma, options.moe_mma, options.parallel, options.overlap, options.chunked
        );
        eprintln!(
            "Fast MoE and recurrent kernels={}, fused sampling={}, weight read-ahead={}",
            options.fast_moe, options.fast_sample, options.read_ahead
        );
        eprintln!(
            "Compact MoE={}, router fusion={}, WY32={}",
            options.compact_moe, options.fuse_router, options.wy
        );
        let mut plan = Plan {
            options,
            aux: aux.as_ref(),
            batch: 1,
            draft,
            cache: draft_cache.as_ref().map_or(0, |c| addr(c, &stream)),
            stream: &stream,
            module: &module,
            weights: &ptrs,
            file,
            scratch: addr(&scratch, &stream),
            qx: qb,
            qd: qb + QD_OFFSET,
            state: addr(&state, &stream),
            delta_state: addr(&delta_state, &stream),
            delta_bak: addr(&delta_bak, &stream),
            delta_log: addr(&delta_log, &stream),
            kv: kv.ptrs(),
            index: addr(&index, &stream),
            input: addr(&input, &stream),
            logits: addr(&logits, &stream),
            slots: None,
            last_quant: std::cell::Cell::new(None),
        };
        let selector = plan.record_selector()?;
        let mut sample_accept = Vec::new();
        let mut block_accept = Vec::new();
        let mut accept_graphs = Vec::new();
        if std::env::var("BAREBACK_GPU_ACCEPT").as_deref() != Ok("0") {
            let ptrs = addr(&ssm_ptrs, &stream);
            for n in [2, 4, 8, 16, 32] {
                accept_graphs.push(plan.record_accept(n, ptrs, None, false)?);
                sample_accept.push(plan.record_accept(
                    n,
                    ptrs,
                    Some(addr(&selector.params, &stream)),
                    false,
                )?);
                if n <= 8 && draft.is_some() {
                    block_accept.push(plan.record_accept(
                        n,
                        ptrs,
                        Some(addr(&selector.params, &stream)),
                        true,
                    )?);
                }
            }
        }
        let mtp = if native {
            Some(plan.record_native(max_batch)?)
        } else {
            None
        };
        let graph = plan.record(false)?;
        let head = plan.record(true)?;
        let fast_head = head::FastHead::load(&plan, &stream)?;
        let streams = streams::Streams::load(&plan, &stream)?;
        plan.batch = PREFILL as u32;
        let prefill = plan.record(false)?;
        let mut wide_prefill = Vec::new();
        for width in [128, 256, 512] {
            if width <= max_batch {
                plan.batch = width as u32;
                wide_prefill.push((width, plan.record(false)?));
            }
        }
        eprintln!(
            "Maximum prompt batch {max_batch}, wide expert groups={}",
            options.wide_moe && options.moe_mma
        );
        let (free, total) = cudarc::driver::result::mem_get_info()?;
        eprintln!("GPU free {} / {} MiB, KV mapped {} MiB of {} MiB, scratch {} MiB, PLE payload {} B/token",free>>20,total>>20,kv.mapped_mib(),(10*KV*2)>>20,(scratch.len()*4)>>20,PACKED_ROW*4);
        plan.batch = 32;
        let verify32 = plan.record(false)?;
        let verify32_head = plan.record(true)?;
        let mut extra_verify = Vec::new();
        for batch in [2, 4, 16] {
            plan.batch = batch;
            extra_verify.push((plan.record(false)?, plan.record(true)?));
        }
        plan.batch = 8;
        let verify = plan.record(false)?;
        let verify_head = plan.record(true)?;
        let ple = Arc::new(Ple {
            directory,
            table,
            hash,
            offsets,
            sizes,
        });
        let mut fused = Vec::new();
        if let Some(d) = draft {
            if std::env::var("BAREBACK_FUSED_DRAFT").as_deref() != Ok("0") {
                for width in [2, 4, 8] {
                    fused.push(plan.record_fused(d, width, ple.clone())?);
                }
            }
        }
        eprintln!(
            "Tensor Core mixer={}, GPU acceptance={}, combined DFlash2 graph={}",
            options.mix_mma,
            !accept_graphs.is_empty(),
            !fused.is_empty()
        );
        let draft = draft.map(|d| plan.record_draft(d)).transpose()?;
        Ok(Self {
            mtp,
            cache_enabled: std::env::var("BAREBACK_PREFIX").as_deref() != Ok("0"),
            prefixes: Vec::new(),
            selector,
            accept_graphs,
            sample_accept,
            block_accept,
            draft,
            _draft_cache: draft_cache,
            graph,
            prefill,
            wide_prefill,
            extra_verify,
            verify32,
            verify32_head,
            verify,
            verify_head,
            head,
            fast_head,
            streams,
            _module: module,
            _weights: weights,
            scratch,
            _qbuf: qbuf,
            state,
            delta_state,
            delta_bak,
            delta_log,
            ssm_ptrs,
            kv,
            _index: index,
            input,
            pinned_in,
            pinned_cursor: 0,
            logits,
            stream,
            ple,
            fused,
            history: [248044; 2],
            position: 0,
        })
    }
    pub fn reset(&mut self) -> Result<()> {
        self.prefixes.clear();
        self.position = 0;
        self.history = [248044; 2];
        if let Some(m) = &mut self.mtp {
            m.row = 0;
        }
        self.stream
            .memset_zeros(&mut self.state.slice_mut(..SMALL_STATE))?;
        self.stream.memset_zeros(&mut self.delta_state)?;
        Ok(())
    }
    fn stage_upload(&mut self, ids: &[u32]) -> Result<()> {
        self.kv.ensure_tokens(0, self.position + ids.len())?;
        let (rows, history) = lookups(ids, self.position, self.history);
        self.stage_rows(&rows)?;
        self.history = history;
        self.position += ids.len();
        Ok(())
    }
    // Stage and upload the embedding inputs of one pass.
    fn stage_rows(&mut self, rows: &[Lookup]) -> Result<()> {
        let n = STAGING * rows.len();
        if self.pinned_cursor + n > self.pinned_in.len() {
            self.stream.synchronize()?;
            self.pinned_cursor = 0;
        }
        let off = self.pinned_cursor;
        self.pinned_cursor += n;
        let used = self
            .ple
            .fill_rows(rows, &mut self.pinned_in.as_mut_slice()[off..off + n])?;
        let offset = if self.ple.directory.is_some() {
            STAGE_OFFSET
        } else {
            PLE_OFFSET
        };
        let dst = addr(&self.input, &self.stream) + (4 * offset) as u64;
        unsafe {
            self.pinned_in
                .copy_slice_to_device(off, dst, used, self.stream.cu_stream())?;
        }
        Ok(())
    }
    pub fn report_ple(&self) {
        if let Some(dir) = &self.ple.directory {
            let mut c = dir.lock().unwrap();
            eprintln!(
                "PLE cache hits {}/{} ({:.1}%), payload {} KiB, KV mapped {} MiB",
                c.hits,
                c.lookups,
                100. * c.hits as f64 / c.lookups.max(1) as f64,
                ((c.lookups - c.hits) * 640 + c.lookups * 12) >> 10,
                self.kv.mapped_mib()
            );
            c.hits = 0;
            c.lookups = 0;
        }
    }
    pub fn step(&mut self, token: u32) -> Result<()> {
        self.upload(&[token])?;
        self.graph.launch()?;
        self.ingest_mtp(1)
    }
    fn upload(&mut self, ids: &[u32]) -> Result<()> {
        self.save_prior()?;
        self.stage_upload(ids)
    }
    // `progress` runs between passes. It may use the engine for other
    // sequences, as parallel streams do.
    pub fn prompt(
        &mut self,
        ids: &[u32],
        mut progress: impl FnMut(&mut Self) -> Result<()>,
    ) -> Result<()> {
        ensure!(!ids.is_empty() && ids.len() <= CONTEXT);
        let mut left = ids;
        while !left.is_empty() {
            let n = left.len();
            let used = if n >= PREFILL {
                if let Some(index) = self.wide_prefill.iter().rposition(|(width, _)| *width <= n) {
                    let width = self.wide_prefill[index].0;
                    self.upload(&left[..width])?;
                    self.wide_prefill[index].1.launch()?;
                    width
                } else {
                    self.upload(&left[..PREFILL])?;
                    self.prefill.launch()?;
                    PREFILL
                }
            } else if n >= 2 {
                // Use the narrowest single graph covering the tail. Near
                // the context limit split instead of padding past the KV end.
                let mut width = n.next_power_of_two().min(32);
                if self.position + width > CONTEXT {
                    width /= 2;
                }
                let keep = n.min(width);
                let start = self.position;
                let history = self.history;
                let mut block = [0; 32];
                block[..keep].copy_from_slice(&left[..keep]);
                self.upload(&block[..width])?;
                match width {
                    2 => &self.extra_verify[0].0,
                    4 => &self.extra_verify[1].0,
                    8 => &self.verify,
                    16 => &self.extra_verify[2].0,
                    _ => &self.verify32,
                }
                .launch()?;
                self.ingest_mtp(width)?;
                self.commit_prefix(start, history, &block[..width], keep)?;
                keep
            } else {
                self.step(left[0])?;
                1
            };
            if used >= PREFILL {
                self.ingest_mtp(used)?;
            }
            left = &left[used..];
            if left.is_empty() && used > 1 {
                if let Some(m) = &mut self.mtp {
                    m.row = 0;
                }
                // The scalar head reads only the first arena's residual.
                let (mut first, last) = self.scratch.split_at_mut((used - 1) * ARENA);
                self.stream
                    .memcpy_dtod(&last.slice(..8192), &mut first.slice_mut(..8192))?;
            }
            progress(self)?;
        }
        self.stream.synchronize()?;
        Ok(())
    }
    fn commit_history(&mut self, start: usize, history: [u32; 2], block: &[u32]) {
        if let Some(m) = &mut self.mtp {
            m.row = block.len() - 1;
        }
        self.position = start + block.len();
        self.history = history;
        for &t in block {
            self.history = next_history(self.history, t);
        }
    }
    fn commit_prefix(
        &mut self,
        start: usize,
        history: [u32; 2],
        block: &[u32],
        keep: usize,
    ) -> Result<()> {
        if keep < block.len() {
            let (mut live, snapshots) = self.state.split_at_mut(SMALL_STATE);
            let src = snapshots.slice((keep - 1) * SMALL_STATE..keep * SMALL_STATE);
            self.stream.memcpy_dtod(&src, &mut live)?;
            let func = self._module.load_function("replay_delta")?;
            let bak = addr(&self.delta_bak, &self.stream);
            let log = addr(&self.delta_log, &self.stream);
            let ptrs = addr(&self.ssm_ptrs, &self.stream);
            let dst = addr(&self.delta_state, &self.stream);
            let k_arg = keep as u64;
            let mut call = self.stream.launch_builder(&func);
            call.arg(&bak);
            call.arg(&log);
            call.arg(&ptrs);
            call.arg(&dst);
            call.arg(&k_arg);
            unsafe {
                call.launch(LaunchConfig {
                    grid_dim: (1024, 30, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            }
            self.commit_history(start, history, &block[..keep]);
        }
        Ok(())
    }
    // Keep all rows resident. The request advances its grammar, RNG and
    // thinking state one emitted token at a time, including at boundaries.
    #[cfg(test)]
    pub fn verify_block<const N: usize>(
        &mut self,
        block: [u32; N],
        greedy: bool,
    ) -> Result<Verification> {
        self.verify_sized(&block, greedy, true)
    }
    pub fn verify_sized(
        &mut self,
        block: &[u32],
        greedy: bool,
        unconstrained: bool,
    ) -> Result<Verification> {
        self.save_prior()?;
        self.verify_from_prior(block, greedy, unconstrained)
    }

    // DFlash2 may have already overwritten the residual arena. Its caller
    // saves the target row before drafting and reuses it for shifted MTP KV.
    fn verify_from_prior(
        &mut self,
        block: &[u32],
        greedy: bool,
        unconstrained: bool,
    ) -> Result<Verification> {
        let n = block.len();
        ensure!(matches!(n, 2 | 4 | 8 | 16 | 32));
        let start = self.position;
        let history = self.history;
        self.stage_upload(block)?;
        let (body, head) = match n {
            8 => (&self.verify, &self.verify_head),
            32 => (&self.verify32, &self.verify32_head),
            _ => {
                let pair = &self.extra_verify[match n {
                    2 => 0,
                    4 => 1,
                    _ => 2,
                }];
                (&pair.0, &pair.1)
            }
        };
        body.launch()?;
        head.launch()?;
        self.ingest_mtp(n)?;
        self.finish_verify(start, history, Some(block), greedy, unconstrained)
    }
    fn finish_verify(
        &mut self,
        start: usize,
        history: [u32; 2],
        block: Option<&[u32]>,
        greedy: bool,
        unconstrained: bool,
    ) -> Result<Verification> {
        let n = self.position - start;
        let mut committed = None;
        let greedy = if greedy {
            let gpu = unconstrained && !self.accept_graphs.is_empty();
            if gpu {
                self.accept_graphs[n.ilog2() as usize - 1].launch()?;
            }
            let mut ids = [0f32; 33];
            let count = n + usize::from(gpu);
            self.stream.memcpy_dtoh(
                &self.scratch.slice(9 * 32768..9 * 32768 + count),
                &mut ids[..count],
            )?;
            self.stream.synchronize()?;
            ensure!(
                ids[..n].iter().all(|t| (0.0..248320.).contains(t)),
                "bad verification logits"
            );
            if gpu {
                let keep = ids[n] as usize;
                ensure!((1..=n).contains(&keep), "bad GPU acceptance");
                committed = Some(keep);
            }
            Some(std::array::from_fn(|i| ids[i] as u32))
        } else {
            None
        };
        let mut full = [0u32; 32];
        if let Some(ids) = block {
            full[..n].copy_from_slice(ids);
        } else {
            if greedy.is_none() {
                self.stream.synchronize()?;
            }
            self.fused[n.ilog2() as usize - 1].read(&mut full[..n])?;
        }
        if committed.is_some() || block.is_none() {
            let keep = committed.unwrap_or(n);
            self.commit_history(start, history, &full[..keep]);
        }
        Ok(Verification {
            start,
            history,
            len: n,
            block: full,
            row: 0,
            greedy,
            committed,
            sampled: None,
        })
    }
    pub fn greedy(&self) -> Result<u32> {
        // The two-stage head leaves bounds, not logits, in most rows.
        match &self.fast_head {
            Some(fast) => fast.graph.launch()?,
            None => self.head.launch()?,
        }
        self.head_token()
    }
    fn head_token(&self) -> Result<u32> {
        let mut result = [0.0f32];
        self.stream.memcpy_dtoh(
            &self.scratch.slice(9 * 32768..9 * 32768 + 1),
            &mut result[..],
        )?;
        self.stream.synchronize()?;
        ensure!(result[0] >= 0.0, "nonfinite logits");
        Ok(result[0] as u32)
    }
    #[cfg(test)]
    pub fn predict(&self) -> Result<Vec<f32>> {
        self.head.launch()?;
        let values = self.stream.memcpy_dtov(&self.logits.slice(..248320))?;
        self.stream.synchronize()?;
        ensure!(values.iter().all(|x| x.is_finite()), "nonfinite logits");
        Ok(values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires the project's GPU and NVRTC"]
    fn sparse_boundary() -> Result<()> {
        let (stream, module) = compile()?;
        let run = |name: &str, grid: u32, threads: u32, args: &[u64]| -> Result<()> {
            let f = module.load_function(name)?;
            let mut call = stream.launch_builder(&f);
            for p in args {
                call.arg(p);
            }
            unsafe {
                call.launch(LaunchConfig {
                    grid_dim: (grid, 1, 1),
                    block_dim: (threads, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            }
            Ok(())
        };
        let groups = stream.alloc_zeros::<i32>(512)?;
        let mut kv = stream.alloc_zeros::<u16>(KV)?;
        let out = stream.alloc_zeros::<f32>(4096)?;
        let query = stream.alloc_zeros::<f32>(8192)?;
        let g = addr(&groups, &stream);
        for (count, modulo) in [
            (2052usize, 1009usize),
            (CONTEXT - 1, 1),
            (CONTEXT, 65537),
            (CONTEXT, 17),
        ] {
            let pos = stream.memcpy_stod(&[0i32, (count - 1) as i32][..])?;
            let p = addr(&pos, &stream);
            let ranks: Vec<_> = (0..count / 4)
                .map(|i| ((i * 7919 + 71) % modulo) as f32)
                .collect();
            let scores = stream.memcpy_stod(&ranks)?;
            run("choose_groups", 1, 512, &[addr(&scores, &stream), g, p])?;
            let mut expected: Vec<_> = (0..count as i32 / 4).collect();
            expected.sort_by(|&a, &b| ranks[b as usize].total_cmp(&ranks[a as usize]));
            expected.truncate(512);
            expected.sort_unstable();
            let actual = stream.memcpy_dtov(&groups)?;
            stream.synchronize()?;
            assert_eq!(actual, expected);
            // Give a selected long-distance row (or the final tail row) a
            // nonzero value. Exercise the exact same source-row mapping as decode.
            let token = if count % 4 == 0 {
                expected[511] as usize * 4 + 3
            } else {
                count - 1
            };
            let begin = token * 1024 + 512;
            stream.memcpy_htod(&[0x4000u16; 512][..], &mut kv.slice_mut(begin..begin + 512))?;
            let prob = stream.memcpy_stod(&vec![1.0f32; 16 * 2052])?;
            run(
                "values_gqa",
                64,
                128,
                &[
                    addr(&kv, &stream),
                    addr(&prob, &stream),
                    addr(&query, &stream),
                    addr(&out, &stream),
                    g,
                    p,
                ],
            )?;
            let data = stream.memcpy_dtov(&out)?;
            stream.synchronize()?;
            assert!(data.iter().all(|&v| v == 1.));
            stream.memcpy_htod(&[0u16; 512][..], &mut kv.slice_mut(begin..begin + 512))?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the local model in BAREBACK_TEST_MODEL and a free GPU"]
    fn full_graph_last_position() -> Result<()> {
        let path = std::env::var("BAREBACK_TEST_MODEL")?;
        let weights = FileMap::open(&path)?;
        let table = FileMap::open(path.replace("-00001-of-", "-00002-of-"))?;
        let draft = std::env::var("BAREBACK_TEST_DRAFT")
            .ok()
            .map(FileMap::open)
            .transpose()?;
        let mut model = Engine::load(&weights, table, draft.as_ref())?;
        drop(weights);
        // Boundary/addressing test only. Unfilled prefix cache rows are zeros.
        // Exercise each tail length and completion of the final four-token group.
        model.position = CONTEXT - 4;
        for id in [248045, 846, 198, 3710] {
            model.step(id)?;
            let logits = model.predict()?;
            assert!(logits.iter().any(|&x| x != 0.0));
        }
        assert!(model.step(1).is_err());
        model.reset()?;
        model.step(248045)?;
        model.predict()?;
        Ok(())
    }

    // After the two-stage head, a row holds its full logit or an upper bound
    // of it, and the token is the full head's.
    #[test]
    #[ignore = "requires local BAREBACK_TEST_MODEL and GPU"]
    fn fast_head_matches_full() -> Result<()> {
        let path = std::env::var("BAREBACK_TEST_MODEL")?;
        let weights = FileMap::open(&path)?;
        let table = FileMap::open(path.replace("-00001-of-", "-00002-of-"))?;
        let mut m = Engine::load(&weights, table, None)?;
        // Real text: random tokens give flat logits, where every row survives.
        let tok = crate::tokenizer::Tokenizer::new(&weights)?;
        let params = serde_json::json!({});
        let output = crate::structured::Output::parse(&params, &tok.grammar)?;
        let thinking = crate::thinking::Thinking::parse(&params)?;
        let chat =
            serde_json::json!([{"role": "user", "content": "Write a binary search in C++."}]);
        m.prompt(&tok.chat(&chat, &thinking, &output)?, |_| Ok(()))?;
        let mut listed = vec![];
        for _ in 0..64 {
            let token = m.greedy()?;
            let fast = m.fast_head.as_ref().context("two-stage head is off")?;
            listed.push(fast.listed(&m.stream)?);
            let bounds = m.stream.memcpy_dtov(&m.logits.slice(..248320))?;
            let floor = m.stream.memcpy_dtov(&fast.work.slice(..248320))?;
            let full = m.predict()?;
            assert_eq!(token, m.head_token()?);
            assert!(bounds
                .iter()
                .zip(&full)
                .all(|(bound, logit)| bound >= logit));
            assert!(floor.iter().zip(&full).all(|(bound, logit)| bound <= logit));
            let exact = bounds.iter().zip(&full).filter(|(a, b)| a == b).count();
            assert!(exact >= *listed.last().unwrap());
            m.step(token)?;
        }
        listed.sort_unstable();
        eprintln!("rows listed: median {}, most {}", listed[32], listed[63]);
        assert!(
            listed[32] < 4096,
            "bounds too loose to pay for the first stage"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires local BAREBACK_TEST_MODEL and GPU"]
    fn batch_parity() -> Result<()> {
        let path = std::env::var("BAREBACK_TEST_MODEL")?;
        let weights = FileMap::open(&path)?;
        let table = FileMap::open(path.replace("-00001-of-", "-00002-of-"))?;
        let d = std::env::var("BAREBACK_TEST_DRAFT")
            .ok()
            .map(FileMap::open)
            .transpose()?;
        let mut m = Engine::load(&weights, table, d.as_ref())?;
        drop(weights);
        let ids: Vec<_> = (0..127).map(|x| (x * 3217) % 240000).collect();
        // Seed the position to also cross the 2,048-token attention window.
        m.position = 2044;
        for &t in &ids {
            m.step(t)?;
        }
        let scalar = m.predict()?;
        sample::check_sampling(&mut m, &scalar)?;
        let mut gold = vec![];
        for _ in 0..34 {
            let id = m.greedy()?;
            gold.push(id);
            m.step(id)?;
        }
        for n in [1, 2, 3, 4, 6, 8, 13, 16, 23, 32] {
            m.reset()?;
            m.position = 2044;
            // Compare verification math directly with scalar decoding.
            // Full 64-position prefill uses a different FP32 reduction tree.
            for chunk in ids.chunks(32) {
                m.prompt(chunk, |_| Ok(()))?;
            }
            let batch = m.predict()?;
            let error = scalar
                .iter()
                .zip(batch)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max);
            eprintln!("logit max diff {error}");
            assert_eq!(error, 0.0);
            if m.has_draft() {
                assert_eq!(m.propose(gold[0])?[0], gold[0]);
            }
            let mut b = [0; 32];
            b[..n].copy_from_slice(&gold[..n]);
            if n < 32 {
                b[n] = (gold[n] + 1) % 248320;
            }
            let mut check = match n {
                1..=2 => m.verify_block(<[u32; 2]>::try_from(&b[..2])?, true)?,
                3..=4 => m.verify_block(<[u32; 4]>::try_from(&b[..4])?, true)?,
                5..=8 => m.verify_block(<[u32; 8]>::try_from(&b[..8])?, true)?,
                9..=16 => m.verify_block(<[u32; 16]>::try_from(&b[..16])?, true)?,
                _ => m.verify_block(b, true)?,
            };
            let rows = m.rank_block(check.len, 20)?;
            for (i, &expected) in gold[1..=n].iter().enumerate() {
                assert_eq!(check.greedy()?, expected);
                let ranked = m.candidates(Some(check.row), None, 20)?;
                assert_eq!(ranked, rows[check.row]);
                assert_eq!(ranked[0].0, expected as usize);
                assert_eq!(check.accept(expected, &mut m)?, i + 1 < n);
            }
            m.step(gold[n])?;
            assert_eq!(m.greedy()?, gold[n + 1]);
        }
        // top_k=1 is deterministic, exercising the sampled packet,
        // bonus row, history, and device rollback without RNG ambiguity.
        if !m.sample_accept.is_empty() {
            for width in [2, 4, 8, 16, 32] {
                m.reset()?;
                m.position = 2044;
                for chunk in ids.chunks(32) {
                    m.prompt(chunk, |_| Ok(()))?;
                }
                let mut b = gold[..width].to_vec();
                let keep = width - 1;
                b[keep] = (b[keep] + 1) % 248320;
                let mut v = m.verify_sized(&b, false, true)?;
                let mut rng = fastrand::Rng::with_seed(42);
                for (i, &expected) in gold[1..=keep].iter().enumerate() {
                    assert_eq!(
                        m.sample_verify(&mut v, &rng, 1., 0.95, 1)?,
                        Some((expected, 1.))
                    );
                    let _ = rng.f32();
                    assert_eq!(v.accept(expected, &mut m)?, i + 1 < keep);
                }
                assert_eq!(m.position, 2044 + ids.len() + keep);
                m.step(gold[keep])?;
                assert_eq!(m.greedy()?, gold[keep + 1]);
            }
        }
        Ok(())
    }
}
