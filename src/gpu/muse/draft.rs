// The DFlash-2 drafter of meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant:
// five layers that guess 15 tokens at once from hidden states of the target.
// It is read from its safetensors folder; NVFP4 matrices are repacked so
// each superblock of 256 codes carries its 16 scales.
use super::*;
use crate::safetensors::SafeTensors;
use cudarc::driver::DevicePtr;
use std::path::Path;

// Positions of one draft block: the anchor and 15 masks.
pub(super) const BLOCK: usize = 16;
pub(super) const DKV: usize = 8 * HEAD_DIM;
// Coefficients of the grouped convolutions: 2 sides, 2 taps, 416 groups.
pub(super) const CONV: usize = 1664;
pub(super) const RANK: usize = 256;
pub(super) const TOP: usize = 16;
pub(super) const TILES: usize = 64;
// Runs of 32 keys the block attention splits into.
pub(super) const KEY_RUNS: usize = (WINDOW + BLOCK) / 32 + 1;
const RING_SLOTS: usize = 4096;
pub(super) const FEATURES: usize = 5 * EMBD;
// Target layers whose outputs the drafter reads, in feature order.
pub(super) const TAPS: [usize; 5] = [1, 13, 25, 37, 49];
pub(super) const MASK: u32 = 201_818;
const LAYER_COUNT: usize = 5;

pub(super) struct DraftLayer {
    pub attn_norm: u64,
    pub attn_conv: u64,
    pub attn_base: u64,
    pub q: Mat,
    pub k: Mat,
    pub v: Mat,
    pub q_norm: u64,
    pub k_norm: u64,
    pub o: Mat,
    pub ffn_norm: u64,
    pub mlp_conv: u64,
    pub mlp_base: u64,
    pub gate: Mat,
    pub up: Mat,
    pub down: Mat,
    pub keys: u64,
    pub values: u64,
}

// Activations of a draft block, and of target positions being injected.
pub(super) struct DraftScratch {
    pub x: u64,
    pub h: u64,
    pub h2: u64,
    pub dynamic: u64,
    pub q: u64,
    pub k: u64,
    pub v: u64,
    pub att: u64,
    pub o: u64,
    pub gate: u64,
    pub part: u64,
    pub ml: u64,
    pub logits: u64,
    pub tiles: u64,
    pub cand: u64,
    pub tokens: u64,
    pub qout: u64,
    pub feat: u64,
    pub inject: u64,
    pub ik: u64,
    pub iv: u64,
}

pub(super) struct Drafter {
    pub layers: Vec<DraftLayer>,
    pub fc: Mat,
    pub hidden_norm: u64,
    pub norm: u64,
    pub selector: u64,
    pub prev: u64,
    pub next: u64,
    pub rope_base: f32,
    pub s: DraftScratch,
    _keep: Vec<CudaSlice<u8>>,
}

// NVFP4 rows regrouped by superblock: 128 bytes of codes, then 16 scales.
pub(super) fn repack_f4(codes: &[u8], scales: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows * cols / 256 * 144);
    for r in 0..rows {
        for b in 0..cols / 256 {
            out.extend_from_slice(&codes[r * cols / 2 + b * 128..][..128]);
            out.extend_from_slice(&scales[r * cols / 16 + b * 16..][..16]);
        }
    }
    out
}

fn bf16_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| half::bf16::from_le_bytes(b).to_f32())
        .collect()
}

struct Loader<'a> {
    st: SafeTensors,
    stream: &'a Arc<CudaStream>,
    keep: Vec<CudaSlice<u8>>,
}

impl Loader<'_> {
    fn bytes(&mut self, data: &[u8]) -> Result<u64> {
        let s = self.stream.memcpy_stod(data)?;
        let p = s.device_ptr(self.stream).0;
        self.keep.push(s);
        Ok(p)
    }
    fn zeros(&mut self, n: usize) -> Result<u64> {
        let s = self.stream.alloc_zeros::<u8>(n)?;
        let p = s.device_ptr(self.stream).0;
        self.keep.push(s);
        Ok(p)
    }
    fn floats(&mut self, n: usize) -> Result<u64> {
        self.zeros(4 * n)
    }
    // A BF16 tensor kept as BF16.
    fn bf16(&mut self, name: &str, shape: &[usize]) -> Result<u64> {
        let data = self.st.expect(name, "BF16", shape)?.to_vec();
        self.bytes(&data)
    }
    // A BF16 tensor widened to F32.
    fn vector(&mut self, name: &str, shape: &[usize]) -> Result<u64> {
        let v = bf16_to_f32(self.st.expect(name, "BF16", shape)?);
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.bytes(&bytes)
    }
    fn f4(&mut self, name: &str, rows: usize, cols: usize) -> Result<Mat> {
        let codes = self
            .st
            .expect(&format!("{name}.weight"), "U8", &[rows, cols / 2])?;
        let scales = self.st.expect(
            &format!("{name}.weight_scale"),
            "F8_E4M3",
            &[rows, cols / 16],
        )?;
        let global = self
            .st
            .expect(&format!("{name}.weight_scale_2"), "F32", &[])?;
        let global = f32::from_le_bytes(global.try_into()?);
        let packed = repack_f4(codes, scales, rows, cols);
        Ok(Mat {
            ptr: self.bytes(&packed)?,
            kind: NVFP4,
            rows,
            cols,
            // Codes enter the products as twice their value.
            scale: global * 0.5,
        })
    }
    fn layer(&mut self, i: usize) -> Result<DraftLayer> {
        let n = |s: &str| format!("layers.{i}.{s}");
        Ok(DraftLayer {
            attn_norm: self.vector(&n("input_layernorm.weight"), &[EMBD])?,
            attn_conv: self.bf16(&n("attention_conv.kernel_projection.weight"), &[CONV, EMBD])?,
            attn_base: self.vector(&n("attention_conv.base_kernel"), &[2, 2, EMBD])?,
            q: self.f4(&n("self_attn.q_proj"), Q, EMBD)?,
            k: self.f4(&n("self_attn.k_proj"), DKV, EMBD)?,
            v: self.f4(&n("self_attn.v_proj"), DKV, EMBD)?,
            q_norm: self.vector(&n("self_attn.q_norm.weight"), &[HEAD_DIM])?,
            k_norm: self.vector(&n("self_attn.k_norm.weight"), &[HEAD_DIM])?,
            o: self.f4(&n("self_attn.o_proj"), EMBD, Q)?,
            ffn_norm: self.vector(&n("post_attention_layernorm.weight"), &[EMBD])?,
            mlp_conv: self.bf16(&n("mlp_conv.kernel_projection.weight"), &[CONV, EMBD])?,
            mlp_base: self.vector(&n("mlp_conv.base_kernel"), &[2, 2, EMBD])?,
            gate: self.f4(&n("mlp.gate_proj"), FF, EMBD)?,
            up: self.f4(&n("mlp.up_proj"), FF, EMBD)?,
            down: self.f4(&n("mlp.down_proj"), EMBD, FF)?,
            keys: self.zeros(RING_SLOTS * DKV * 2)?,
            values: self.zeros(RING_SLOTS * DKV * 2)?,
        })
    }
    fn scratch(&mut self) -> Result<DraftScratch> {
        Ok(DraftScratch {
            x: self.floats(BLOCK * EMBD)?,
            h: self.floats(BLOCK * EMBD)?,
            h2: self.floats(BLOCK * EMBD)?,
            dynamic: self.floats(BLOCK * CONV)?,
            q: self.floats(BLOCK * Q)?,
            k: self.floats(BLOCK * DKV)?,
            v: self.floats(BLOCK * DKV)?,
            att: self.floats(BLOCK * Q)?,
            o: self.floats(BLOCK * EMBD)?,
            gate: self.floats(BLOCK * RANK)?,
            part: self.floats(8 * KEY_RUNS * 4 * BLOCK * HEAD_DIM)?,
            ml: self.floats(8 * KEY_RUNS * 4 * BLOCK * 2)?,
            logits: self.floats(BLOCK * VOCAB)?,
            tiles: self.floats(BLOCK * TILES * TOP * 2)?,
            cand: self.floats(BLOCK * TOP)?,
            tokens: self.floats(BLOCK)?,
            qout: self.floats(BLOCK * 32)?,
            feat: self.floats(BATCH * FEATURES)?,
            inject: self.floats(BATCH * EMBD)?,
            ik: self.floats(BATCH * DKV)?,
            iv: self.floats(BATCH * DKV)?,
        })
    }
}

// The settings the kernels are written for, from the folder's config.json.
fn check_config(dir: &Path) -> Result<f32> {
    let text = std::fs::read_to_string(dir.join("config.json"))?;
    let c: serde_json::Value = serde_json::from_str(&text)?;
    let d = &c["dflash_config"];
    let expected = [
        (
            &c["architectures"][0],
            serde_json::json!("DFlash2DraftModel"),
        ),
        (&c["hidden_size"], serde_json::json!(EMBD)),
        (&c["num_hidden_layers"], serde_json::json!(LAYER_COUNT)),
        (&c["num_key_value_heads"], serde_json::json!(8)),
        (&c["is_causal"], serde_json::json!(false)),
        (&c["sliding_window"], serde_json::json!(WINDOW)),
        (&d["block_size"], serde_json::json!(BLOCK)),
        (&d["mask_token_id"], serde_json::json!(MASK)),
        (&d["target_layer_ids"], serde_json::json!(TAPS)),
        (&d["conv_kernel_size"], serde_json::json!(2)),
        (&d["conv_group_size"], serde_json::json!(16)),
        (&d["selector_rank"], serde_json::json!(RANK)),
        (&d["selector_top_k"], serde_json::json!(TOP)),
    ];
    for (got, want) in expected {
        ensure!(
            *got == want,
            "unsupported drafter: expected {want}, found {got}"
        );
    }
    c["rope_parameters"]["rope_theta"]
        .as_f64()
        .map(|v| v as f32)
        .context("drafter rope_theta")
}

impl Drafter {
    pub fn load(dir: &Path, stream: &Arc<CudaStream>) -> Result<Self> {
        let rope_base = check_config(dir)?;
        let mut l = Loader {
            st: SafeTensors::open(dir.join("model.safetensors"))?,
            stream,
            keep: vec![],
        };
        let layers = (0..LAYER_COUNT)
            .map(|i| l.layer(i))
            .collect::<Result<Vec<_>>>()?;
        let draft = Self {
            layers,
            fc: l.f4("fc", EMBD, FEATURES)?,
            hidden_norm: l.vector("hidden_norm.weight", &[EMBD])?,
            norm: l.vector("norm.weight", &[EMBD])?,
            selector: l.bf16("candidate_selector.hidden_projection.weight", &[RANK, EMBD])?,
            prev: l.bf16("candidate_selector.predecessor_codebook", &[VOCAB, RANK])?,
            next: l.bf16("candidate_selector.successor_codebook", &[VOCAB, RANK])?,
            rope_base,
            s: l.scratch()?,
            _keep: vec![],
        };
        stream.synchronize()?;
        Ok(Self {
            _keep: l.keep,
            ..draft
        })
    }
}
