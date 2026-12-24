// Loading: dense weights and as many experts as fit go to VRAM, the other
// experts to pinned RAM.
use super::usage::{self, Placement, Usage};
use super::*;
use crate::gguf::Tensor;
use crate::gpu::vmm;
use cudarc::driver::DevicePtr;
use half::f16;

// VRAM left free after loading, for the driver and other programs.
const RESERVE: usize = 1024 << 20;
const KERNELS: [&str; 41] = [
    "nc_embed_q8",
    "nc_embed_q8_batch",
    "nc_repack_q8",
    "nc_quant_q8",
    "nc_read",
    "nc_read_batch",
    "nc_write",
    "nc_write_batch",
    "nc_mv_q8",
    "nc_mv_q8_dp4a",
    "nc_mm_q8_dp4a",
    "nc_mv_f32",
    "nc_mm_f32",
    "nc_act",
    "nc_cache",
    "nc_cache_fp4",
    "nc_conv",
    "nc_conv_batch",
    "nc_gdp",
    "nc_gdp_batch",
    "nc_gdp_norm",
    "nc_gdp_norm_batch",
    "nc_layernorm",
    "nc_index_scores",
    "nc_topk",
    "nc_attn_scores",
    "nc_softmax",
    "nc_attn_values",
    "nc_attn_reduce",
    "nc_route",
    "nc_route_batch",
    "nc_stage",
    "nc_exp_up",
    "nc_exp_up_batch",
    "nc_exp_down",
    "nc_exp_down_batch",
    "nc_moe_mix",
    "nc_moe_mix_batch",
    "nc_argmax",
    "nc_argmax_batch",
    "mg_top",
];

struct Store {
    map: HashMap<String, CudaSlice<u8>>,
    stream: Arc<CudaStream>,
    // Mapped pointers of the RAM halves of expert tensors.
    host: HashMap<String, u64>,
    // Raw host mutable pointers for pinned RAM expert halves (for dynamic swapping).
    host_mut: HashMap<String, *mut u8>,
    // Per-layer mmap fallback staging context pointer (0 when pinned).
    mmap_stages: HashMap<usize, usize>,
    bounce_up: u64,
    bounce_down: u64,
    eout_cpu: u64,
    cpu_mxfp4: bool,
}

impl Store {
    fn get(&self, name: &str) -> Result<u64> {
        let s = self
            .map
            .get(name)
            .with_context(|| format!("missing {name}"))?;
        Ok(s.device_ptr(&self.stream).0)
    }
    fn layer(&self, i: usize, name: &str) -> Result<u64> {
        self.get(&format!("blk.{i}.{name}"))
    }
}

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
    fn words(&mut self, data: &[u32]) -> Result<u64> {
        let bytes: Vec<u8> = data.iter().flat_map(|w| w.to_le_bytes()).collect();
        let s = self.stream.memcpy_stod(&bytes)?;
        let p = s.device_ptr(&self.stream).0;
        self.keep.push(s);
        Ok(p)
    }
}

struct Shards {
    files: Vec<FileMap>,
    index: HashMap<String, usize>,
}

impl Shards {
    fn open(first: FileMap) -> Result<Self> {
        let count = first
            .meta
            .get("split.count")
            .and_then(|v| v.as_u64())
            .unwrap_or(1) as usize;
        let mut files = vec![first];
        if count > 1 {
            let base = files[0].path.to_string_lossy().into_owned();
            ensure!(
                base.contains("-00001-of-"),
                "split GGUF must be opened from shard 1 (-00001-of-)"
            );
            for i in 2..=count {
                let p = base.replace("-00001-of-", &format!("-{i:05}-of-"));
                files.push(FileMap::open(&p)?);
            }
        }
        let mut index = HashMap::new();
        for (s, f) in files.iter().enumerate() {
            for name in f.tensors.keys() {
                index.insert(name.clone(), s);
            }
        }
        Ok(Self { files, index })
    }
    fn contains(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }
    fn get(&self, name: &str) -> (usize, &Tensor) {
        let s = self.index[name];
        (s, &self.files[s].tensors[name])
    }
    fn iter(&self) -> impl Iterator<Item = (&String, usize, &Tensor)> {
        self.files
            .iter()
            .enumerate()
            .flat_map(|(s, f)| f.tensors.iter().map(move |(n, t)| (n, s, t)))
    }
}

fn is_expert(name: &str) -> bool {
    name.ends_with("_exps.weight")
}

fn upload(
    shards: &Shards,
    stream: &Arc<CudaStream>,
    items: Vec<(usize, String, usize, usize)>,
) -> Result<HashMap<String, CudaSlice<u8>>> {
    let mut by_shard: Vec<Vec<(String, usize, usize)>> =
        (0..shards.files.len()).map(|_| Vec::new()).collect();
    for (s, n, o, l) in items {
        by_shard[s].push((n, o, l));
    }
    let mut out = HashMap::new();
    for (s, mut list) in by_shard.into_iter().enumerate() {
        if list.is_empty() {
            continue;
        }
        list.sort_by_key(|i| i.1);
        let refs: Vec<_> = list.iter().map(|(n, o, l)| (n, *o, *l)).collect();
        out.extend(vmm::upload_unbuffered(&shards.files[s].path, &refs, stream)?);
    }
    Ok(out)
}

// Everything except the embedding (read on the CPU), the experts, the Q8_0
// matrices and the FP16 stream mixes (all three converted below).
fn dense_items(shards: &Shards) -> Vec<(usize, String, usize, usize)> {
    shards
        .iter()
        .filter(|(n, _, t)| {
            *n != "token_embd.weight" && !is_expert(n) && !n.ends_with("_mix.weight") && t.kind != 8
        })
        .map(|(n, s, t)| (s, n.clone(), t.offset, t.len))
        .collect()
}

// Q8_0 matrices by buffer name. Matrices with the same input are stacked by
// rows under one name, so one launch computes them all.
fn q8_groups(shards: &Shards, layers: usize) -> Vec<(String, Vec<String>)> {
    let mut groups = Vec::new();
    let mut stacked = std::collections::HashSet::new();
    for i in 0..layers {
        let (parts, key) = if shards.contains(&format!("blk.{i}.ssm_a.weight")) {
            (&GDP_IN[..], "gdp_in")
        } else {
            (&MQA_IN[..], "mqa_in")
        };
        let names: Vec<String> = parts
            .iter()
            .map(|p| format!("blk.{i}.{p}.weight"))
            .collect();
        stacked.extend(names.iter().cloned());
        groups.push((format!("blk.{i}.{key}"), names));
    }
    for (name, _, t) in shards.iter() {
        if t.kind == 8 && name != "token_embd.weight" && !stacked.contains(name) {
            groups.push((name.clone(), vec![name.clone()]));
        }
    }
    groups
}

// The Q8_0 matrices, read raw into one temporary buffer and repacked from it
// into their own buffers as quants, then scales: the layout nc_mv_q8 reads.
// The temporary is one allocation, so the driver gets it back whole.
fn upload_q8(
    shards: &Shards,
    f: cudarc::driver::sys::CUfunction,
    store: &mut Store,
    layers: usize,
) -> Result<()> {
    let groups = q8_groups(shards, layers);
    let total: usize = groups
        .iter()
        .flat_map(|g| &g.1)
        .map(|n| shards.get(n).1.len)
        .sum();
    let stream = store.stream.clone();
    let raw = unsafe { stream.alloc::<u8>(total) }?;
    let base = raw.device_ptr(&stream).0;
    let mut by_shard: Vec<Vec<(usize, usize, u64)>> =
        (0..shards.files.len()).map(|_| Vec::new()).collect();
    let mut at = 0;
    let mut placed = Vec::with_capacity(groups.len());
    for (key, names) in groups {
        let cols = shards.get(&names[0]).1.dims[0];
        let (start, mut rows) = (at, 0);
        for name in &names {
            let (s, t) = shards.get(name);
            ensure!(t.dims[0] == cols, "{name} has other columns");
            rows += t.dims[1..].iter().product::<usize>();
            by_shard[s].push((t.offset, t.offset + t.len, base + at as u64));
            at += t.len;
        }
        placed.push((key, start, at - start, rows, cols));
    }
    for (s, mut ranges) in by_shard.into_iter().enumerate() {
        if ranges.is_empty() {
            continue;
        }
        ranges.sort_by_key(|r| r.0);
        vmm::read_to_device(&shards.files[s].path, &ranges, &stream)?;
    }
    for (key, start, len, rows, cols) in placed {
        let dst = unsafe { stream.alloc::<u8>(len) }?;
        let dst_ptr = dst.device_ptr(&stream).0;
        let (src, rows, cols) = (base + start as u64, rows as i32, cols as i32);
        let mut params: [*mut std::ffi::c_void; 4] = [
            (&src as *const u64) as *mut _,
            (&dst_ptr as *const u64) as *mut _,
            (&rows as *const i32) as *mut _,
            (&cols as *const i32) as *mut _,
        ];
        unsafe {
            crate::gpu::launch_raw(
                f,
                &stream,
                ((len / 34).div_ceil(256) as u32, 1, 1),
                (256, 1, 1),
                0,
                &mut params,
                false,
            )
        }?;
        store.map.insert(key, dst);
    }
    drop(raw);
    vmm::release_pool(&stream)
}

fn upload_mixes(shards: &Shards, store: &mut Store) -> Result<()> {
    for (name, s, t) in shards.iter().filter(|(n, _, _)| n.ends_with("_mix.weight")) {
        ensure!(t.kind == 1, "{name} is not FP16");
        let mix: Vec<u8> = shards.files[s].data[t.offset..][..18]
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|h| f16::from_le_bytes(*h).to_f32().to_le_bytes())
            .collect();
        store
            .map
            .insert(name.clone(), store.stream.memcpy_stod(&mix)?);
    }
    Ok(())
}

fn expert_bytes(t: &Tensor) -> Result<usize> {
    let (group, block) = match t.kind {
        21 => (256, 110),
        22 => (256, 82),
        39 => (32, 17),
        k => anyhow::bail!("unsupported expert type {k}"),
    };
    ensure!(t.dims.len() >= 3 && t.dims[2] == EXPERTS && t.dims[0].is_multiple_of(group));
    Ok(t.dims[0] / group * block * t.dims[1])
}

fn experts(shards: &Shards) -> Result<Vec<(&String, usize, &Tensor, usize)>> {
    shards
        .iter()
        .filter(|(n, _, _)| is_expert(n))
        .map(|(n, s, t)| Ok((n, s, t, expert_bytes(t)?)))
        .collect()
}

// Experts per layer that fit in the free VRAM, the same count in every layer.
fn expert_split(shards: &Shards) -> Result<usize> {
    let per: usize = experts(shards)?.iter().map(|e| e.3).sum();
    let (free, _) = cudarc::driver::result::mem_get_info()?;
    Ok((free.saturating_sub(RESERVE) / per).min(EXPERTS))
}

fn layer_of(name: &str) -> Result<usize> {
    let i = name.strip_prefix("blk.").and_then(|n| n.split('.').next());
    Ok(i.with_context(|| format!("no layer in {name}"))?.parse()?)
}

// The experts in slots [0, split) of each layer's order, read straight from
// the file into one VRAM buffer per tensor.
fn device_experts(
    shards: &Shards,
    stream: &Arc<CudaStream>,
    split: usize,
    orders: &[Vec<usize>],
) -> Result<HashMap<String, CudaSlice<u8>>> {
    let mut out = HashMap::new();
    let mut by_shard: Vec<Vec<(usize, usize, u64)>> =
        (0..shards.files.len()).map(|_| Vec::new()).collect();
    for (name, s, t, bytes) in experts(shards)? {
        let dev = unsafe { stream.alloc::<u8>(split * bytes) }?;
        let base = dev.device_ptr(stream).0;
        for (slot, &e) in orders[layer_of(name)?][..split].iter().enumerate() {
            let lo = t.offset + e * bytes;
            by_shard[s].push((lo, lo + bytes, base + (slot * bytes) as u64));
        }
        out.insert(name.clone(), dev);
    }
    for (s, mut ranges) in by_shard.into_iter().enumerate() {
        if ranges.is_empty() {
            continue;
        }
        ranges.sort_by_key(|r| r.0);
        vmm::read_to_device(&shards.files[s].path, &ranges, stream)?;
    }
    Ok(out)
}

// Pin up to 15 GiB of host experts (falling back cleanly if Windows WDDM hits its limit sooner).
const MAX_PINNED_HOST: usize = 15 << 30;

struct HostLoad {
    ptrs: HashMap<String, u64>,
    host_mut: HashMap<String, *mut u8>,
    bufs: Vec<PinnedBuf<u8>>,
    stages: Vec<Box<MmapStage>>,
    stage_ptrs: HashMap<usize, usize>,
    bounce_up: u64,
    bounce_down: u64,
    eout_cpu: u64,
    cpu_mxfp4: bool,
}

// The experts in slots [split, EXPERTS), pinned up to MAX_PINNED_HOST and
// mmap-staged via AVX-512 CPU execution (for MXFP4) or pinned bounce buffer.
fn host_experts(shards: &Shards, split: usize, orders: &[Vec<usize>]) -> Result<HostLoad> {
    let mut ptrs = HashMap::new();
    let mut host_mut = HashMap::new();
    let mut bufs = Vec::new();
    let mut stages = Vec::new();
    let mut stage_ptrs = HashMap::new();
    let want_cpu_mxfp4 = std::env::var("BAREBACK_CPU_EXPERTS").as_deref() != Ok("0")
        && cpu_mxfp4::has_avx512_vnni();

    let mut by_layer: std::collections::BTreeMap<
        usize,
        (
            Option<(String, usize, &Tensor, usize)>,
            Option<(String, usize, &Tensor, usize)>,
        ),
    > = std::collections::BTreeMap::new();
    for (name, s, t, bytes) in experts(shards)? {
        let l = layer_of(name)?;
        let entry = by_layer.entry(l).or_default();
        if name.ends_with("ffn_up_exps.weight") {
            entry.0 = Some((name.clone(), s, t, bytes));
        } else {
            entry.1 = Some((name.clone(), s, t, bytes));
        }
    }

    let mut pinned_bytes = 0usize;
    let mut ids_host_ptr: *mut i32 = std::ptr::null_mut();
    let mut latent_host_ptr: *mut f32 = std::ptr::null_mut();
    let mut eout_host_ptr: *mut f32 = std::ptr::null_mut();
    let mut eout_cpu_dev = 0u64;
    let mut bounce_up_ptr: *mut u8 = std::ptr::null_mut();
    let mut bounce_down_ptr: *mut u8 = std::ptr::null_mut();
    let mut bounce_up_dev = 0u64;
    let mut bounce_down_dev = 0u64;
    let mut mmap_layers = 0usize;
    let mut any_cpu_mxfp4 = false;

    for (l, (up_opt, down_opt)) in by_layer {
        let (up_name, up_s, up_t, up_b) = up_opt.context("missing up experts")?;
        let (dn_name, dn_s, dn_t, dn_b) = down_opt.context("missing down experts")?;
        let order = &orders[l][split..];
        let need = order.len() * (up_b + dn_b);

        let pinned = if pinned_bytes + need <= MAX_PINNED_HOST {
            match (
                PinnedBuf::<u8>::new(order.len() * up_b),
                PinnedBuf::<u8>::new(order.len() * dn_b),
            ) {
                (Ok(mut b_up), Ok(mut b_dn)) => {
                    gather_parallel(
                        &shards.files[up_s].data[up_t.offset..],
                        up_b,
                        order,
                        b_up.as_mut_slice(),
                    );
                    gather_parallel(
                        &shards.files[dn_s].data[dn_t.offset..],
                        dn_b,
                        order,
                        b_dn.as_mut_slice(),
                    );
                    ptrs.insert(up_name.clone(), b_up.mapped()?);
                    ptrs.insert(dn_name.clone(), b_dn.mapped()?);
                    host_mut.insert(up_name, b_up.as_mut_slice().as_mut_ptr());
                    host_mut.insert(dn_name, b_dn.as_mut_slice().as_mut_ptr());
                    bufs.push(b_up);
                    bufs.push(b_dn);
                    pinned_bytes += need;
                    true
                }
                _ => false,
            }
        } else {
            false
        };

        if !pinned {
            let layer_cpu_mxfp4 = want_cpu_mxfp4 && up_t.kind == 39 && dn_t.kind == 39;
            if layer_cpu_mxfp4 {
                any_cpu_mxfp4 = true;
            }
            if ids_host_ptr.is_null() {
                let mut ids_buf = PinnedBuf::<u8>::new(MAX_BATCH * 40)?;
                ids_host_ptr = ids_buf.as_mut_slice().as_mut_ptr().cast();
                let mut lat_buf = PinnedBuf::<u8>::new(MAX_BATCH * 768 * 4)?;
                latent_host_ptr = lat_buf.as_mut_slice().as_mut_ptr().cast();
                let mut eout_buf = PinnedBuf::<u8>::new(MAX_BATCH * 10 * 768 * 4)?;
                eout_host_ptr = eout_buf.as_mut_slice().as_mut_ptr().cast();
                eout_cpu_dev = eout_buf.mapped()?;
                bufs.push(ids_buf);
                bufs.push(lat_buf);
                bufs.push(eout_buf);
                if !layer_cpu_mxfp4 {
                    let mut b_up = PinnedBuf::<u8>::new(10 * 4096 * 24 * 17)?;
                    bounce_up_ptr = b_up.as_mut_slice().as_mut_ptr();
                    bounce_up_dev = b_up.mapped()?;
                    let mut b_dn = PinnedBuf::<u8>::new(10 * 768 * 128 * 17)?;
                    bounce_down_ptr = b_dn.as_mut_slice().as_mut_ptr();
                    bounce_down_dev = b_dn.mapped()?;
                    bufs.push(b_up);
                    bufs.push(b_dn);
                }
            }
            let st = Box::new(MmapStage {
                ids_host: ids_host_ptr,
                latent_host: latent_host_ptr,
                eout_host: eout_host_ptr,
                batch_n: std::sync::atomic::AtomicUsize::new(1),
                cpu_mxfp4: layer_cpu_mxfp4,
                split,
                up_base: unsafe { shards.files[up_s].data.as_ptr().add(up_t.offset) },
                up_bytes: up_b,
                up_dst: bounce_up_ptr,
                down_base: unsafe { shards.files[dn_s].data.as_ptr().add(dn_t.offset) },
                down_bytes: dn_b,
                down_dst: bounce_down_ptr,
                order: order.to_vec().into_boxed_slice(),
            });
            stage_ptrs.insert(l, (&*st as *const MmapStage) as usize);
            stages.push(st);
            mmap_layers += 1;
        }
    }
    if mmap_layers > 0 {
        let mode = if any_cpu_mxfp4 {
            "computed on CPU via AVX-512 VNNI"
        } else {
            "streamed via mmap bounce"
        };
        eprintln!(
            "NemoChonk: {:.1} GiB pinned in RAM, {mmap_layers} MoE layers {mode}",
            pinned_bytes as f64 / (1u64 << 30) as f64
        );
    }
    Ok(HostLoad {
        ptrs,
        host_mut,
        bufs,
        stages,
        stage_ptrs,
        bounce_up: bounce_up_dev,
        bounce_down: bounce_down_dev,
        eout_cpu: eout_cpu_dev,
        cpu_mxfp4: any_cpu_mxfp4,
    })
}

fn gather_parallel(src: &[u8], bytes: usize, order: &[usize], dst: &mut [u8]) {
    let per = order.len().div_ceil(16).max(1);
    std::thread::scope(|s| {
        for (d, ids) in dst.chunks_mut(per * bytes).zip(order.chunks(per)) {
            s.spawn(move || {
                for (d, &e) in d.chunks_mut(bytes).zip(ids) {
                    d.copy_from_slice(&src[e * bytes..][..bytes]);
                }
            });
        }
    });
}

fn scratch(a: &mut Alloc) -> Result<Scratch> {
    // Outputs of the stacked input matrices, in their row order (sized for MAX_BATCH).
    let big = a.floats(MAX_BATCH * GDP_IN_ROWS)?;
    let gate = big + 4 * 16896;
    let q = a.floats(MAX_BATCH * MQA_IN_ROWS)?;
    let k = q + 4 * 4096;
    let pos = a.bytes(PIN_BATCH_BYTES)?;
    Ok(Scratch {
        streams: a.floats(MAX_BATCH * 3 * EMBD)?,
        cur: a.floats(MAX_BATCH * EMBD)?,
        shortcut: a.floats(MAX_BATCH * EMBD)?,
        update: a.floats(MAX_BATCH * EMBD)?,
        big,
        mixed: a.floats(MAX_BATCH * 16896)?,
        gate,
        beta: gate + 4 * 1536,
        alpha: gate + 4 * (1536 + 72),
        gdp: a.floats(MAX_BATCH * 1536)?,
        gdp_norm: a.floats(MAX_BATCH * 1536)?,
        q,
        k,
        v: k + 4 * 256,
        ik: k + 4 * 512,
        iq_norm: a.floats(EMBD)?,
        iq: a.floats(512)?,
        iw: a.floats(4)?,
        score: a.floats(CONTEXT)?,
        list: a.floats(TOP_K)?,
        att_scores: a.floats(16 * TOP_K)?,
        part: a.floats(TOP_K / 64 * 4096)?,
        att: a.floats(MAX_BATCH * 4096)?,
        router: a.floats(MAX_BATCH * EXPERTS)?,
        latent: a.floats(MAX_BATCH * 768)?,
        ids: a.floats(MAX_BATCH * 10)?,
        wts: a.floats(MAX_BATCH * 10)?,
        hidden: a.floats(MAX_BATCH * 10 * 4096)?,
        eout: a.floats(MAX_BATCH * 10 * 768)?,
        routed: a.floats(MAX_BATCH * 768)?,
        stage: a.bytes(10 * 768 * 128 * 17)?,
        stage_up: a.bytes(10 * 4096 * 24 * 17)?,
        wide: a.floats(MAX_BATCH * 12288)?,
        logits: a.floats(MAX_BATCH * VOCAB)?,
        best: a.floats(MAX_BATCH)?,
        params: a.floats(SAMPLE_PARAMS)?,
        top_tiles: a.bytes(TOP_TILES * SAMPLE_K * 8)?,
        top_mid: a.bytes(TOP_MID * SAMPLE_K * 8)?,
        ranked: a.bytes(SAMPLE_K * 8)?,
        qx: a.bytes(MAX_BATCH * MAX_QX_COLS)?,
        sx: a.floats(MAX_BATCH * (MAX_QX_COLS / 32))?,
        pos,
        embd_row: pos + 4,
        embd_batch: pos + (MAX_BATCH * 4) as u64,
    })
}

// Per-layer sequence state: (conv, delta state) or (keys, values, index keys).
enum State {
    Gdp(u64, u64),
    Mqa(u64, u64, u64),
}

fn state(shards: &Shards, a: &mut Alloc, i: usize) -> Result<State> {
    Ok(
        if shards.contains(&format!("blk.{i}.ssm_a.weight")) {
            State::Gdp(a.floats(3 * 16896)?, a.floats(24 * 64 * 128)?)
        } else {
            // NVFP4 keys/values (144 B/pos each = 128 B codes + 16 B scales); index stays FP16.
            State::Mqa(
                a.bytes(CONTEXT * 144)?,
                a.bytes(CONTEXT * 144)?,
                a.bytes(CONTEXT * 256)?,
            )
        },
    )
}

fn mix(w: &Store, i: usize, part: &str, norm: &str) -> Result<Mix> {
    Ok(Mix {
        read: w.layer(i, &format!("hc_{part}_read.weight"))?,
        write: w.layer(i, &format!("hc_{part}_write.weight"))?,
        mix: w.layer(i, &format!("hc_{part}_mix.weight"))?,
        norm: w.layer(i, norm)?,
    })
}

fn gdp(w: &Store, i: usize, conv_state: u64, state: u64) -> Result<Gdp> {
    let g = |n: &str| w.layer(i, n);
    Ok(Gdp {
        input: g("gdp_in")?,
        a: g("ssm_a.weight")?,
        dt: g("ssm_dt.bias")?,
        conv: g("ssm_conv1d.weight")?,
        norm: g("ssm_norm.weight")?,
        out: g("attn_output.weight")?,
        conv_state,
        state,
    })
}

fn mqa(w: &Store, i: usize, keys: u64, values: u64, index: u64) -> Result<Mqa> {
    let g = |n: &str| w.layer(i, n);
    Ok(Mqa {
        input: g("mqa_in")?,
        out: g("attn_output.weight")?,
        idx_k_norm: g("indexer.k_norm.weight")?,
        idx_k_bias: g("indexer.k_norm.bias")?,
        idx_q_norm: g("indexer.q_norm.weight")?,
        idx_q_bias: g("indexer.q_norm.bias")?,
        idx_q: g("indexer.attn_q_b.weight")?,
        idx_proj: g("indexer.proj.weight")?,
        keys,
        values,
        index,
    })
}

fn expert_tensor(shards: &Shards, w: &Store, split: usize, name: &str) -> Result<Experts> {
    let (_, t) = shards.get(name);
    Ok(Experts {
        gpu: if split > 0 { w.get(name)? } else { 0 },
        host: w.host.get(name).copied().unwrap_or_default(),
        bytes: expert_bytes(t)?,
        kind: t.kind as i32,
    })
}

fn moe(shards: &Shards, w: &Store, p: &Placement, i: usize) -> Result<Moe> {
    let g = |n: &str| w.layer(i, n);
    let e = |n: &str| expert_tensor(shards, w, p.split, &format!("blk.{i}.{n}"));
    let (slot, count) = p.layer(i);
    Ok(Moe {
        slot,
        count,
        read: g("hc_moe_read.weight")?,
        pre_norm: g("ffn_pre_exp_norm.weight")?,
        gate: g("ffn_gate_inp.weight")?,
        bias: g("exp_probs_b.bias")?,
        latent_down: g("ffn_latent_down.weight")?,
        latent_up: g("ffn_latent_up.weight")?,
        routed_norm: g("ffn_routed_norm.weight")?,
        up: e("ffn_up_exps.weight")?,
        down: e("ffn_down_exps.weight")?,
        mmap_stage: w.mmap_stages.get(&i).copied().unwrap_or(0),
        bounce_up: w.bounce_up,
        bounce_down: w.bounce_down,
        eout_cpu: w.eout_cpu,
        cpu_mxfp4: w.cpu_mxfp4 && w.mmap_stages.contains_key(&i),
        shared_up: g("ffn_up_shexp.weight")?,
        shared_down: g("ffn_down_shexp.weight")?,
    })
}

fn ffn(shards: &Shards, w: &Store, p: &Placement, i: usize) -> Result<Option<(Mix, Ffn)>> {
    if !shards.contains(&format!("blk.{i}.ffn_norm.weight")) {
        return Ok(None);
    }
    let kind = if shards.contains(&format!("blk.{i}.ffn_up_exps.weight")) {
        Ffn::Moe(moe(shards, w, p, i)?)
    } else {
        Ffn::Dense {
            up: w.layer(i, "ffn_up.weight")?,
            down: w.layer(i, "ffn_down.weight")?,
        }
    };
    Ok(Some((mix(w, i, "ffn", "ffn_norm.weight")?, kind)))
}

fn layer(shards: &Shards, w: &Store, p: &Placement, i: usize, state: &State) -> Result<Layer> {
    let mixer = match *state {
        State::Gdp(conv, s) => Mixer::Gdp(gdp(w, i, conv, s)?),
        State::Mqa(k, v, x) => Mixer::Mqa(mqa(w, i, k, v, x)?),
    };
    Ok(Layer {
        attn: mix(w, i, "attn", "attn_norm.weight")?,
        mixer,
        ffn: ffn(shards, w, p, i)?,
    })
}

impl Nemo {
    pub fn load(file: FileMap) -> Result<Self> {
        let shards = Shards::open(file)?;
        let (stream, module) = crate::gpu::compile_raw()?;
        let funcs = KERNELS
            .iter()
            .map(|&n| Ok((n, module.load_function(n)?)))
            .collect::<Result<HashMap<_, _>>>()?;
        let map = upload(&shards, &stream, dense_items(&shards))?;
        let mut store = Store {
            map,
            stream: stream.clone(),
            host: HashMap::new(),
            host_mut: HashMap::new(),
            mmap_stages: HashMap::new(),
            bounce_up: 0,
            bounce_down: 0,
            eout_cpu: 0,
            cpu_mxfp4: false,
        };
        upload_mixes(&shards, &mut store)?;
        let mut alloc = Alloc {
            stream: stream.clone(),
            keep: Vec::new(),
        };
        let s = scratch(&mut alloc)?;
        let count = shards.files[0].meta["nemochonk.block_count"]
            .as_u64()
            .context("block_count")? as usize;
        upload_q8(&shards, funcs["nc_repack_q8"], &mut store, count)?;
        let states = (0..count)
            .map(|i| state(&shards, &mut alloc, i))
            .collect::<Result<Vec<_>>>()?;
        let mut saved_states = Vec::new();
        let mut gdp_replay = Vec::with_capacity(count);
        for st in &states {
            match *st {
                State::Gdp(..) => {
                    saved_states.push((alloc.bytes(3 * 16896 * 4)?, 3 * 16896 * 4));
                    saved_states.push((alloc.bytes(24 * 64 * 128 * 4)?, 24 * 64 * 128 * 4));
                    gdp_replay.push(Some(alloc.floats(MAX_BATCH * GDP_IN_ROWS)?));
                }
                State::Mqa(..) => gdp_replay.push(None),
            }
        }
        let path = usage::counts_path(&shards.files[0].path);
        let counts = usage::read_counts(&path, count);
        let orders: Vec<_> = counts.chunks(EXPERTS).map(usage::order).collect();
        let (split, host, stages) = Self::load_experts(&shards, &mut store, &counts, &orders)?;
        let slots_host = usage::slots(&orders);
        let place = Placement {
            split,
            slots: alloc.words(&slots_host)?,
            counts: alloc.words(&counts)?,
        };
        let swap = if split > 0 && split < EXPERTS {
            let mut slot_owner = vec![0usize; count * EXPERTS];
            for (l, ord) in orders.iter().enumerate() {
                for (sl, &e) in ord.iter().enumerate() {
                    slot_owner[l * EXPERTS + sl] = e;
                }
            }
            let mut layers_meta = Vec::with_capacity(count);
            for i in 0..count {
                let up_name = format!("blk.{i}.ffn_up_exps.weight");
                let dn_name = format!("blk.{i}.ffn_down_exps.weight");
                if shards.contains(&up_name) {
                    let (up_s, up_t) = shards.get(&up_name);
                    let (dn_s, dn_t) = shards.get(&dn_name);
                    layers_meta.push(Some(SwapLayer {
                        up_file: unsafe { shards.files[up_s].data.as_ptr().add(up_t.offset) },
                        down_file: unsafe { shards.files[dn_s].data.as_ptr().add(dn_t.offset) },
                        up_gpu: store.get(&up_name)?,
                        down_gpu: store.get(&dn_name)?,
                        up_pin: store
                            .host_mut
                            .get(&up_name)
                            .copied()
                            .unwrap_or(std::ptr::null_mut()),
                        down_pin: store
                            .host_mut
                            .get(&dn_name)
                            .copied()
                            .unwrap_or(std::ptr::null_mut()),
                        mmap_stage: store.mmap_stages.get(&i).copied().unwrap_or(0)
                            as *mut MmapStage,
                        up_bytes: expert_bytes(up_t)?,
                        down_bytes: expert_bytes(dn_t)?,
                    }));
                } else {
                    layers_meta.push(None);
                }
            }
            Some(SwapState {
                slots_dev: place.slots,
                slots_host,
                slot_owner,
                last_counts: counts.clone(),
                heat: counts.iter().map(|&c| (c as f32).min(50.0) * 0.25).collect(),
                layers: layers_meta,
                since_swap: 0,
            })
        } else {
            None
        };
        let layers = (0..count)
            .zip(&states)
            .map(|(i, st)| layer(&shards, &store, &place, i, st))
            .collect::<Result<Vec<_>>>()?;
        let head = Mix {
            read: store.get("hc_head_read.weight")?,
            write: 0,
            mix: 0,
            norm: store.get("output_norm.weight")?,
        };
        let recurrent = states.iter().filter_map(|st| match *st {
            State::Gdp(conv, s) => Some([(conv, 3 * 16896 * 4), (s, 24 * 64 * 128 * 4)]),
            State::Mqa(..) => None,
        });
        let embd = shards.files[0]
            .tensors
            .get("token_embd.weight")
            .context("token_embd.weight not in shard 1")?
            .offset;
        let scale = shards.files[0].meta["nemochonk.expert_weights_scale"]
            .as_f64()
            .context("expert_weights_scale")? as f32;
        stream.synchronize()?;
        let mut files = shards.files.into_iter();
        let file = files.next().unwrap();
        let extra_files: Vec<FileMap> = files.collect();
        let mut nemo = Self {
            funcs,
            embd,
            scale,
            output: store.get("output.weight")?,
            layers,
            head,
            s,
            pin_in: PinnedBuf::new(8 * PIN_IN_STRIDE)?,
            pin_slot: 0,
            pin_batch: PinnedBuf::new(PIN_BATCH_BYTES)?,
            pin_params: PinnedBuf::new(SAMPLE_PARAMS)?,
            pin_out: Mutex::new(PinnedBuf::new(2 * SAMPLE_K)?),
            states: recurrent.flatten().collect(),
            saved_states,
            checkpoints: Vec::new(),
            gdp_replay,
            last_batch_len: 0,
            split,
            usage: Usage::new(path, place.counts, count),
            swap,
            history: Vec::new(),
            graphs: Vec::new(),
            prefill_graphs: Vec::new(),
            _device: store.map.into_values().chain(alloc.keep).collect(),
            _host: host,
            _stages: stages,
            _extra_files: extra_files,
            _module: module,
            stream,
            file,
        };
        nemo.graphs = vec![nemo.record(false, true)?, nemo.record(true, true)?];
        nemo.prefill_graphs = vec![nemo.record(false, false)?, nemo.record(true, false)?];
        Ok(nemo)
    }

    fn load_experts(
        shards: &Shards,
        store: &mut Store,
        counts: &[u32],
        orders: &[Vec<usize>],
    ) -> Result<(usize, Vec<PinnedBuf<u8>>, Vec<Box<MmapStage>>)> {
        let split = expert_split(shards)?;
        let in_ram: usize = experts(shards)?.iter().map(|e| e.3 * (EXPERTS - split)).sum();
        eprintln!(
            "NemoChonk: {split} of {EXPERTS} experts per layer in VRAM, {:.1} GiB in RAM",
            in_ram as f64 / (1u64 << 30) as f64
        );
        match usage::ram_share(counts, orders, split) {
            Some(share) => eprintln!(
                "NemoChonk: placed by recorded use; {:.1}% of past picks would be in RAM",
                100.0 * share
            ),
            None => eprintln!("NemoChonk: no recorded expert use yet; it is saved as you go"),
        }
        if split > 0 {
            store
                .map
                .extend(device_experts(shards, &store.stream, split, orders)?);
        }
        if split < EXPERTS {
            let hl = host_experts(shards, split, orders)?;
            store.host = hl.ptrs;
            store.host_mut = hl.host_mut;
            store.mmap_stages = hl.stage_ptrs;
            store.bounce_up = hl.bounce_up;
            store.bounce_down = hl.bounce_down;
            store.eout_cpu = hl.eout_cpu;
            store.cpu_mxfp4 = hl.cpu_mxfp4;
            Ok((split, hl.bufs, hl.stages))
        } else {
            Ok((split, Vec::new(), Vec::new()))
        }
    }
}
