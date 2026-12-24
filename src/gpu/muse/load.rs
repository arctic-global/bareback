// Loading: every matrix except the embedding goes to VRAM. The embedding
// stays in the mapped file and its rows are read on the CPU.
use super::*;
use crate::gguf::Tensor;
use crate::gpu::vmm;
use cudarc::driver::DevicePtr;

// VRAM left free after loading, for the driver and other programs.
const RESERVE: usize = 1536 << 20;
const KERNELS: &[&str] = &[
    "mg_embed",
    "mg_embed_q5k",
    "mg_norm_quant",
    "mg_quant",
    "mg_post_norm",
    "mg_logits",
    "mg_repack_q6k",
    "mg_q6k_to_q4k",
    "mg_mv_q4k",
    "mg_mv_q5k",
    "mg_mv_q6k",
    "mg_mv4_q6k",
    "mg_glu_q4k",
    "mg_glu_q5k",
    "mg_glu_q6k",
    "mg_mvn_q4k",
    "mg_mvn_q5k",
    "mg_mvn_q6k",
    "mg_glu_n_q4k",
    "mg_glu_n_q5k",
    "mg_glu_n_q6k",
    "mg_mm_q4k",
    "mg_mm128_q4k",
    "mg_mm_q5k",
    "mg_mm_q6k",
    "mg_mm_f4",
    "mg_mm16_q4k",
    "mg_mm16_q5k",
    "mg_mm16_q6k",
    "mg_mm16_f4",
    "mg_mm32_q4k",
    "mg_mm32_q5k",
    "mg_mm32_q6k",
    "mg_mm_glu_q4k",
    "mg_mm_glu_q5k",
    "mg_mm_glu_q6k",
    "mg_mm16_glu_q4k",
    "mg_mm16_glu_q5k",
    "mg_mm16_glu_q6k",
    "mg_mm16_glu_f4",
    "mg_mm32_glu_q4k",
    "mg_mm32_glu_q5k",
    "mg_mm32_glu_q6k",
    "mg_qkv",
    "mg_attn_prompt",
    "mg_attn_split",
    "mg_attn_merge",
    "mg_argmax",
    "mg_top",
    "mg_sample_pick",
    "mg_block_decide",
    "md_init",
    "md_norm",
    "md_bf16",
    "md_f4",
    "md_mm_f4",
    "md_conv",
    "md_qk",
    "md_attn",
    "md_merge",
    "md_top_tiles",
    "md_top_merge",
    "md_walk",
];
// Widest activation rows: the drafter's five stacked target states.
const WIDEST: usize = 5 * EMBD;

struct Alloc {
    stream: Arc<CudaStream>,
    keep: Vec<CudaSlice<u8>>,
}

impl Alloc {
    fn bytes(&mut self, n: usize) -> Result<u64> {
        let s = self.stream.alloc_zeros::<u8>(n)?;
        let p = s.device_ptr(&self.stream).0;
        self.keep.push(s);
        Ok(p)
    }
    fn floats(&mut self, n: usize) -> Result<u64> {
        self.bytes(4 * n)
    }
}

fn meta(file: &FileMap, key: &str) -> Result<f64> {
    file.meta[format!("muse-glimmer.{key}").as_str()]
        .as_f64()
        .with_context(|| format!("missing muse-glimmer.{key}"))
}

// The shapes the kernels are written for.
fn check_shape(file: &FileMap) -> Result<()> {
    let expected = [
        ("block_count", LAYERS),
        ("embedding_length", EMBD),
        ("feed_forward_length", FF),
        ("attention.head_count", HEADS),
        ("attention.head_count_kv", KV_HEADS),
        ("attention.key_length", HEAD_DIM),
        ("attention.value_length", HEAD_DIM),
        ("attention.sliding_window", WINDOW),
    ];
    for (key, want) in expected {
        ensure!(meta(file, key)? as usize == want, "unexpected {key}");
    }
    ensure!(
        matches!(file.tensors["token_embd.weight"].kind, Q4K | Q5K),
        "the embedding must be Q4_K or Q5_K"
    );
    Ok(())
}

// Whether each layer attends within the sliding window.
fn local_layers(file: &FileMap) -> Result<Vec<bool>> {
    let list = file.meta["muse-glimmer.attention.sliding_window_pattern"]
        .as_array()
        .context("missing sliding_window_pattern")?;
    ensure!(list.len() == LAYERS, "sliding_window_pattern length");
    list.iter()
        .map(|v| v.as_bool().context("sliding_window_pattern entry"))
        .collect()
}

fn tensor<'a>(file: &'a FileMap, name: &str) -> Result<&'a Tensor> {
    file.tensors
        .get(name)
        .with_context(|| format!("missing {name}"))
}

fn matrix_kind(t: &Tensor, name: &str) -> Result<u32> {
    ensure!(
        matches!(t.kind, Q4K | Q5K | Q6K),
        "{name}: only Q4_K, Q5_K and Q6_K matrices are supported, found type {}",
        t.kind
    );
    Ok(t.kind)
}

// File ranges to copy to VRAM, and Q6_K matrices to repack after.
struct Plan {
    ranges: Vec<(usize, usize, u64)>,
    q6k: Vec<(usize, usize, u64)>,
    alloc: Alloc,
}

impl Plan {
    // Allocates and schedules one matrix, or several stacked by rows.
    fn matrix(&mut self, file: &FileMap, names: &[String]) -> Result<Mat> {
        let parts: Vec<&Tensor> = names
            .iter()
            .map(|n| tensor(file, n))
            .collect::<Result<_>>()?;
        let kind = matrix_kind(parts[0], &names[0])?;
        let cols = parts[0].dims[0];
        for (t, n) in parts.iter().zip(names) {
            ensure!(
                matrix_kind(t, n)? == kind && t.dims[0] == cols,
                "{n} cannot stack with {}",
                names[0]
            );
        }
        let rows: usize = parts.iter().map(|t| t.dims[1]).sum();
        ensure!(
            rows.is_multiple_of(16) && cols.is_multiple_of(256),
            "{}: unsupported shape",
            names[0]
        );
        let blocks = rows * cols / 256;
        let ptr = if kind == Q6K {
            ensure!(parts.len() == 1, "stacked Q6_K matrices are not supported");
            let p = self.alloc.bytes(blocks * 224)?;
            self.q6k.push((parts[0].offset, parts[0].len, p));
            p
        } else {
            let block_bytes = if kind == Q5K { 176 } else { 144 };
            let p = self.alloc.bytes(blocks * block_bytes)?;
            let mut at = p;
            for t in &parts {
                self.ranges.push((t.offset, t.offset + t.len, at));
                at += t.len as u64;
            }
            p
        };
        Ok(Mat {
            ptr,
            kind,
            rows,
            cols,
            scale: 1.,
        })
    }
    fn vector(&mut self, file: &FileMap, name: &str) -> Result<u64> {
        let t = tensor(file, name)?;
        ensure!(t.kind == 0, "{name} must be F32");
        let p = self.alloc.bytes(t.len)?;
        self.ranges.push((t.offset, t.offset + t.len, p));
        Ok(p)
    }
}

fn layer(file: &FileMap, plan: &mut Plan, i: usize, local: bool, context: usize) -> Result<Layer> {
    let n = |s: &str| format!("blk.{i}.{s}.weight");
    let slots = if local { RING } else { context };
    // Local rings keep FP16 (512 B/pos); global layers use NVFP4 (144 B/pos = 72 B/head).
    let cache = if local {
        slots * KV * 2
    } else {
        slots * (KV / 2 + KV / 16)
    };
    let v_kind = tensor(file, &n("attn_v"))?.kind;
    let stack_v = v_kind == tensor(file, &n("attn_q"))?.kind && v_kind != Q6K;
    let qkg = if stack_v {
        plan.matrix(
            file,
            &[n("attn_q"), n("attn_k"), n("attn_gate"), n("attn_v")],
        )?
    } else {
        plan.matrix(file, &[n("attn_q"), n("attn_k"), n("attn_gate")])?
    };
    let v = if stack_v {
        None
    } else {
        Some(plan.matrix(file, &[n("attn_v")])?)
    };
    Ok(Layer {
        attn_norm: plan.vector(file, &n("attn_norm"))?,
        qkg,
        v,
        q_norm: plan.vector(file, &n("attn_q_norm"))?,
        k_norm: plan.vector(file, &n("attn_k_norm"))?,
        out: plan.matrix(file, &[n("attn_output")])?,
        post_attn: plan.vector(file, &n("post_attention_norm"))?,
        ffn_norm: plan.vector(file, &n("ffn_norm"))?,
        gate: plan.matrix(file, &[n("ffn_gate")])?,
        up: plan.matrix(file, &[n("ffn_up")])?,
        down: plan.matrix(file, &[n("ffn_down")])?,
        post_ffn: plan.vector(file, &n("post_ffw_norm"))?,
        local,
        keys: plan.alloc.bytes(cache)?,
        values: plan.alloc.bytes(cache)?,
    })
}

fn scratch(a: &mut Alloc) -> Result<Scratch> {
    let prop = a.floats(PROP_WORDS + 1 + BATCH)?;
    let pos = prop + (PROP_WORDS * 4) as u64;
    Ok(Scratch {
        x: a.floats(BATCH * EMBD)?,
        qx: a.bytes(BATCH * WIDEST)?,
        qd: a.bytes(BATCH * WIDEST / 32 * 8)?,
        qx2: a.bytes(BATCH * FF)?,
        qd2: a.bytes(BATCH * FF / 32 * 8)?,
        qkg: a.floats(BATCH * (QKG + KV))?,
        v: a.floats(BATCH * KV)?,
        q: a.floats(BATCH * Q)?,
        att: a.floats(BATCH * Q)?,
        y: a.floats(BATCH * EMBD)?,
        g: a.floats(4 * FF)?,
        part: a.floats(KV_HEADS * SPLITS * 4 * 16 * HEAD_DIM)?,
        ml: a.floats(KV_HEADS * SPLITS * 4 * 16 * 2)?,
        logits: a.floats(MAX_ROWS * VOCAB)?,
        best: a.floats(MAX_ROWS)?,
        params: a.floats(SAMPLE_PARAMS)?,
        top_tiles: a.bytes(MAX_ROWS * TOP_TILES * TOP_K * 8)?,
        top_mid: a.bytes(MAX_ROWS * TOP_MID * TOP_K * 8)?,
        ranked: a.bytes(MAX_ROWS * TOP_K * 8)?,
        packet: a.floats(2 * MAX_ROWS + 1)?,
        prop,
        pos,
        ids: pos + 4,
    })
}

// Cache bytes of one position in the global layers (NVFP4: 144 B for K + 144 B for V).
fn per_position(local: &[bool]) -> usize {
    local.iter().filter(|&&l| !l).count() * 2 * (KV / 2 + KV / 16)
}

// VRAM the model needs beside the global caches.
fn fixed_bytes(file: &FileMap, local: &[bool], has_draft: bool) -> usize {
    let weights: usize = file
        .tensors
        .values()
        .map(|t| {
            if t.kind == Q6K {
                t.len / 210 * 224
            } else {
                t.len
            }
        })
        .sum();
    let draft_head = if has_draft && file.tensors["output.weight"].kind == Q6K {
        VOCAB * EMBD / 256 * 144
    } else {
        0
    };
    let local_caches = local.iter().filter(|&&l| l).count() * 2 * KV * 2 * RING;
    weights
        + draft_head
        + local_caches
        + (BATCH * (2 * Q + QKG + 2 * KV + 2 * EMBD + 5 * FF / 8) + 4 * FF) * 4
        + RESERVE
}

// The longest context the free VRAM holds.
fn fit_context(file: &FileMap, local: &[bool], has_draft: bool) -> Result<usize> {
    let (free, _) = cudarc::driver::result::mem_get_info()?;
    let fixed = fixed_bytes(file, local, has_draft);
    let room = free.saturating_sub(fixed) / per_position(local);
    let context = room.min(MAX_CONTEXT) / 4096 * 4096;
    ensure!(
        context >= MIN_CONTEXT,
        "Muse Glimmer needs {} MiB of VRAM, {} MiB are free",
        (fixed + MIN_CONTEXT * per_position(local)) >> 20,
        free >> 20
    );
    Ok(context)
}

impl Muse {
    // The target from `file`, with the drafter from the folder `draft`.
    pub fn load(file: FileMap, draft: Option<&std::path::Path>) -> Result<Self> {
        check_shape(&file)?;
        let local = local_layers(&file)?;
        let (stream, module) = crate::gpu::compile_raw()?;
        let draft = draft
            .map(|dir| draft::Drafter::load(dir, &stream))
            .transpose()?;
        let context = fit_context(&file, &local, draft.is_some())?;
        let funcs = KERNELS
            .iter()
            .map(|&n| Ok((n, module.load_function(n)?)))
            .collect::<Result<HashMap<_, _>>>()?;
        for name in [
            "mg_mm_q4k",
            "mg_mm128_q4k",
            "mg_mm_q5k",
            "mg_mm_q6k",
            "mg_mm_f4",
            "mg_mm16_q4k",
            "mg_mm16_q5k",
            "mg_mm16_q6k",
            "mg_mm16_f4",
            "mg_mm32_q4k",
            "mg_mm32_q5k",
            "mg_mm32_q6k",
            "mg_mm_glu_q4k",
            "mg_mm_glu_q5k",
            "mg_mm_glu_q6k",
            "mg_mm16_glu_q4k",
            "mg_mm16_glu_q5k",
            "mg_mm16_glu_q6k",
            "mg_mm16_glu_f4",
            "mg_mm32_glu_q4k",
            "mg_mm32_glu_q5k",
            "mg_mm32_glu_q6k",
        ] {
            allow_large_smem(funcs[name])?;
        }
        let mut plan = Plan {
            ranges: vec![],
            q6k: vec![],
            alloc: Alloc {
                stream: stream.clone(),
                keep: vec![],
            },
        };
        let embd = plan.matrix(&file, &["token_embd.weight".to_string()])?;
        let layers = (0..LAYERS)
            .map(|i| layer(&file, &mut plan, i, local[i], context))
            .collect::<Result<Vec<_>>>()?;
        let out_norm = plan.vector(&file, "output_norm.weight")?;
        let head = plan.matrix(&file, &["output.weight".to_string()])?;
        let draft_head = if draft.is_some() && head.kind == Q6K {
            Mat {
                ptr: plan.alloc.bytes(head.rows * head.cols / 256 * 144)?,
                kind: Q4K,
                ..head
            }
        } else {
            head
        };
        let s = scratch(&mut plan.alloc)?;
        plan.ranges.sort_by_key(|r| r.0);
        vmm::read_to_device(&file.path, &plan.ranges, &stream)?;
        repack_q6k(&file, &plan.q6k, funcs["mg_repack_q6k"], &stream)?;
        if draft_head.ptr != head.ptr {
            let blocks = (head.rows * head.cols / 256) as u64;
            let mut params: [*mut std::ffi::c_void; 3] = [
                (&head.ptr as *const u64) as *mut _,
                (&draft_head.ptr as *const u64) as *mut _,
                (&blocks as *const u64) as *mut _,
            ];
            unsafe {
                crate::gpu::launch_raw(
                    funcs["mg_q6k_to_q4k"],
                    &stream,
                    ((blocks as usize).div_ceil(8) as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut params,
                    false,
                )
            }?;
        }
        stream.synchronize()?;
        let rope_base = meta(&file, "rope.freq_base")? as f32;
        let logit_scale = meta(&file, "logit_scale")? as f32;
        let softcap = meta(&file, "final_logit_softcapping")? as f32;
        drop(file);
        let mut muse = Self {
            funcs,
            embd,
            context,
            rope_base,
            logit_scale,
            softcap,
            layers,
            out_norm,
            head,
            draft_head,
            s,
            pin_in: vmm::PinnedBuf::new(8 * (PROP_WORDS + 1 + BATCH))?,
            pin_slot: 0,
            pin_params: vmm::PinnedBuf::new(SAMPLE_PARAMS)?,
            pin_out: Mutex::new(vmm::PinnedBuf::new(MAX_ROWS * 2 * TOP_K)?),
            history: Vec::new(),
            draft,
            graph: None,
            draft_graph: None,
            fused_draft: None,
            blocks: Default::default(),
            _device: plan.alloc.keep,
            _module: module,
            stream,
        };
        muse.graph = Some(muse.record()?);
        if let Some(dtok) = muse.draft.as_ref().map(|d| d.s.tokens) {
            muse.draft_graph = Some(muse.capture(|| muse.draft_pass())?);
            muse.fused_draft = Some(muse.capture(|| {
                muse.draft_pass()?;
                muse.block_pass_from(dtok, draft::BLOCK)
            })?);
        }
        let drafter = if muse.draft.is_some() {
            ", with the DFlash-2 drafter"
        } else {
            ""
        };
        eprintln!("Muse Glimmer loaded, context {context} tokens{drafter}");
        Ok(muse)
    }
}

// Reads each Q6_K matrix into one temporary buffer and pads its blocks.
fn repack_q6k(
    file: &FileMap,
    list: &[(usize, usize, u64)],
    f: cudarc::driver::sys::CUfunction,
    stream: &Arc<CudaStream>,
) -> Result<()> {
    let largest = list.iter().map(|r| r.1).max().unwrap_or(0);
    if largest == 0 {
        return Ok(());
    }
    let temp = unsafe { stream.alloc::<u8>(largest) }?;
    let tp = temp.device_ptr(stream).0;
    for &(offset, len, dst) in list {
        vmm::read_to_device(&file.path, &[(offset, offset + len, tp)], stream)?;
        let blocks = len / 210;
        let b = blocks as u64;
        let mut params: [*mut std::ffi::c_void; 3] = [
            (&tp as *const u64) as *mut _,
            (&dst as *const u64) as *mut _,
            (&b as *const u64) as *mut _,
        ];
        unsafe {
            crate::gpu::launch_raw(
                f,
                stream,
                (blocks.div_ceil(256) as u32, 1, 1),
                (256, 1, 1),
                0,
                &mut params,
                false,
            )
        }?;
        stream.synchronize()?;
    }
    Ok(())
}
