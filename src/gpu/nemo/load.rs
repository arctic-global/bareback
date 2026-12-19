// Loading: dense weights and as many experts as fit go to VRAM, the other
// experts to pinned RAM.
use super::usage::{self, Placement, Usage};
use super::*;
use crate::gguf::Tensor;
use crate::gpu::vmm;
use cudarc::driver::DevicePtr;
use half::f16;

// VRAM left free after loading, for the driver and other programs.
const RESERVE: usize = 1536 << 20;
const KERNELS: [&str; 23] = [
    "nc_repack_q8",
    "nc_read",
    "nc_write",
    "nc_mv_q8",
    "nc_mv_f32",
    "nc_act",
    "nc_cache",
    "nc_conv",
    "nc_gdp",
    "nc_gdp_norm",
    "nc_layernorm",
    "nc_index_scores",
    "nc_topk",
    "nc_attn_scores",
    "nc_softmax",
    "nc_attn_values",
    "nc_attn_reduce",
    "nc_route",
    "nc_stage",
    "nc_exp_up",
    "nc_exp_down",
    "nc_moe_mix",
    "nc_argmax",
];

struct Store {
    map: HashMap<String, CudaSlice<u8>>,
    stream: Arc<CudaStream>,
    // Mapped pointers of the RAM halves of expert tensors.
    host: HashMap<String, u64>,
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

fn is_expert(name: &str) -> bool {
    name.ends_with("_exps.weight")
}

fn upload(
    file: &FileMap,
    stream: &Arc<CudaStream>,
    mut items: Vec<(String, usize, usize)>,
) -> Result<HashMap<String, CudaSlice<u8>>> {
    if items.is_empty() {
        return Ok(HashMap::new());
    }
    items.sort_by_key(|i| i.1);
    let refs: Vec<_> = items.iter().map(|(n, o, l)| (n, *o, *l)).collect();
    vmm::upload_unbuffered(&file.path, &refs, stream)
}

// Everything except the embedding (read on the CPU), the experts, the Q8_0
// matrices and the FP16 stream mixes (all three converted below).
fn dense_items(file: &FileMap) -> Vec<(String, usize, usize)> {
    file.tensors
        .iter()
        .filter(|(n, t)| {
            *n != "token_embd.weight" && !is_expert(n) && !n.ends_with("_mix.weight") && t.kind != 8
        })
        .map(|(n, t)| (n.clone(), t.offset, t.len))
        .collect()
}

// Q8_0 matrices by buffer name. Matrices with the same input are stacked by
// rows under one name, so one launch computes them all.
fn q8_groups(file: &FileMap, layers: usize) -> Vec<(String, Vec<String>)> {
    let mut groups = Vec::new();
    let mut stacked = std::collections::HashSet::new();
    for i in 0..layers {
        let (parts, key) = if file.tensors.contains_key(&format!("blk.{i}.ssm_a.weight")) {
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
    for (name, t) in &file.tensors {
        if t.kind == 8 && name != "token_embd.weight" && !stacked.contains(name) {
            groups.push((name.clone(), vec![name.clone()]));
        }
    }
    groups
}

// The Q8_0 matrices, read raw into one temporary buffer and repacked from it
// into their own buffers as quants, then scales: the layout nc_mv_q8 reads.
// The temporary is one allocation, so the driver gets it back whole.
fn upload_q8(file: &FileMap, f: &CudaFunction, store: &mut Store, layers: usize) -> Result<()> {
    let groups = q8_groups(file, layers);
    let total: usize = groups
        .iter()
        .flat_map(|g| &g.1)
        .map(|n| file.tensors[n].len)
        .sum();
    let stream = store.stream.clone();
    let raw = unsafe { stream.alloc::<u8>(total) }?;
    let base = raw.device_ptr(&stream).0;
    let (mut ranges, mut at) = (Vec::new(), 0);
    let mut placed = Vec::with_capacity(groups.len());
    for (key, names) in groups {
        let cols = file.tensors[&names[0]].dims[0];
        let (start, mut rows) = (at, 0);
        for name in &names {
            let t = &file.tensors[name];
            ensure!(t.dims[0] == cols, "{name} has other columns");
            rows += t.dims[1..].iter().product::<usize>();
            ranges.push((t.offset, t.offset + t.len, base + at as u64));
            at += t.len;
        }
        placed.push((key, start, at - start, rows, cols));
    }
    ranges.sort_by_key(|r| r.0);
    vmm::read_to_device(&file.path, &ranges, &stream)?;
    for (key, start, len, rows, cols) in placed {
        let mut dst = unsafe { stream.alloc::<u8>(len) }?;
        let (src, rows, cols) = (base + start as u64, rows as i32, cols as i32);
        let mut call = stream.launch_builder(f);
        call.arg(&src).arg(&mut dst).arg(&rows).arg(&cols);
        let config = LaunchConfig {
            grid_dim: ((len / 34).div_ceil(256) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { call.launch(config) }?;
        store.map.insert(key, dst);
    }
    drop(raw);
    vmm::release_pool(&stream)
}

fn upload_mixes(file: &FileMap, store: &mut Store) -> Result<()> {
    for (name, t) in file
        .tensors
        .iter()
        .filter(|(n, _)| n.ends_with("_mix.weight"))
    {
        ensure!(t.kind == 1, "{name} is not FP16");
        let mix: Vec<u8> = file.data[t.offset..][..18]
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
    let block = match t.kind {
        21 => 110,
        22 => 82,
        k => anyhow::bail!("unsupported expert type {k}"),
    };
    ensure!(t.dims.len() >= 3 && t.dims[2] == EXPERTS && t.dims[0].is_multiple_of(256));
    Ok(t.dims[0] / 256 * block * t.dims[1])
}

fn experts(file: &FileMap) -> Result<Vec<(&String, &Tensor, usize)>> {
    file.tensors
        .iter()
        .filter(|(n, _)| is_expert(n))
        .map(|(n, t)| Ok((n, t, expert_bytes(t)?)))
        .collect()
}

// Experts per layer that fit in the free VRAM, the same count in every layer.
fn expert_split(file: &FileMap) -> Result<usize> {
    let per: usize = experts(file)?.iter().map(|e| e.2).sum();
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
    file: &FileMap,
    stream: &Arc<CudaStream>,
    split: usize,
    orders: &[Vec<usize>],
) -> Result<HashMap<String, CudaSlice<u8>>> {
    let (mut out, mut ranges) = (HashMap::new(), Vec::new());
    for (name, t, bytes) in experts(file)? {
        let dev = unsafe { stream.alloc::<u8>(split * bytes) }?;
        let base = dev.device_ptr(stream).0;
        for (slot, &e) in orders[layer_of(name)?][..split].iter().enumerate() {
            let lo = t.offset + e * bytes;
            ranges.push((lo, lo + bytes, base + (slot * bytes) as u64));
        }
        out.insert(name.clone(), dev);
    }
    ranges.sort_by_key(|r| r.0);
    vmm::read_to_device(&file.path, &ranges, stream)?;
    Ok(out)
}

// Mapped pointers by tensor name, and the pinned buffers behind them.
type HostExperts = (HashMap<String, u64>, Vec<PinnedBuf<u8>>);

// The experts in slots [split, EXPERTS), in slot order.
fn host_experts(file: &FileMap, split: usize, orders: &[Vec<usize>]) -> Result<HostExperts> {
    let (mut ptrs, mut bufs) = (HashMap::new(), Vec::new());
    for (name, t, bytes) in experts(file)? {
        let order = &orders[layer_of(name)?][split..];
        let mut buf = PinnedBuf::<u8>::new(order.len() * bytes)?;
        gather_parallel(&file.data[t.offset..], bytes, order, buf.as_mut_slice());
        ptrs.insert(name.clone(), buf.mapped()?);
        bufs.push(buf);
    }
    Ok((ptrs, bufs))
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
    // Outputs of the stacked input matrices, in their row order.
    let big = a.floats(GDP_IN_ROWS)?;
    let gate = big + 4 * 16896;
    let q = a.floats(MQA_IN_ROWS)?;
    let k = q + 4 * 4096;
    Ok(Scratch {
        streams: a.floats(3 * EMBD)?,
        cur: a.floats(EMBD)?,
        shortcut: a.floats(EMBD)?,
        update: a.floats(EMBD)?,
        big,
        mixed: a.floats(16896)?,
        gate,
        beta: gate + 4 * 1536,
        alpha: gate + 4 * (1536 + 72),
        gdp: a.floats(1536)?,
        gdp_norm: a.floats(1536)?,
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
        att: a.floats(4096)?,
        router: a.floats(EXPERTS)?,
        latent: a.floats(768)?,
        ids: a.floats(10)?,
        wts: a.floats(10)?,
        hidden: a.floats(10 * 4096)?,
        eout: a.floats(10 * 768)?,
        routed: a.floats(768)?,
        stage: a.bytes(10 * 768 * 16 * 110)?,
        stage_up: a.bytes(10 * 4096 * 246)?,
        wide: a.floats(12288)?,
        logits: a.floats(VOCAB)?,
        best: a.floats(1)?,
        pos: a.floats(1)?,
    })
}

// Per-layer sequence state: (conv, delta state) or (keys, values, index keys).
enum State {
    Gdp(u64, u64),
    Mqa(u64, u64, u64),
}

fn state(file: &FileMap, a: &mut Alloc, i: usize) -> Result<State> {
    Ok(
        if file.tensors.contains_key(&format!("blk.{i}.ssm_a.weight")) {
            State::Gdp(a.floats(3 * 16896)?, a.floats(24 * 64 * 128)?)
        } else {
            State::Mqa(
                a.bytes(CONTEXT * 512)?,
                a.bytes(CONTEXT * 512)?,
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

fn expert_tensor(file: &FileMap, w: &Store, split: usize, name: &str) -> Result<Experts> {
    let t = &file.tensors[name];
    Ok(Experts {
        gpu: if split > 0 { w.get(name)? } else { 0 },
        host: w.host.get(name).copied().unwrap_or_default(),
        bytes: expert_bytes(t)?,
        kind: t.kind as i32,
    })
}

fn moe(file: &FileMap, w: &Store, p: &Placement, i: usize) -> Result<Moe> {
    let g = |n: &str| w.layer(i, n);
    let e = |n: &str| expert_tensor(file, w, p.split, &format!("blk.{i}.{n}"));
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
        shared_up: g("ffn_up_shexp.weight")?,
        shared_down: g("ffn_down_shexp.weight")?,
    })
}

fn ffn(file: &FileMap, w: &Store, p: &Placement, i: usize) -> Result<Option<(Mix, Ffn)>> {
    if !file
        .tensors
        .contains_key(&format!("blk.{i}.ffn_norm.weight"))
    {
        return Ok(None);
    }
    let kind = if file
        .tensors
        .contains_key(&format!("blk.{i}.ffn_up_exps.weight"))
    {
        Ffn::Moe(moe(file, w, p, i)?)
    } else {
        Ffn::Dense {
            up: w.layer(i, "ffn_up.weight")?,
            down: w.layer(i, "ffn_down.weight")?,
        }
    };
    Ok(Some((mix(w, i, "ffn", "ffn_norm.weight")?, kind)))
}

fn layer(file: &FileMap, w: &Store, p: &Placement, i: usize, state: &State) -> Result<Layer> {
    let mixer = match *state {
        State::Gdp(conv, s) => Mixer::Gdp(gdp(w, i, conv, s)?),
        State::Mqa(k, v, x) => Mixer::Mqa(mqa(w, i, k, v, x)?),
    };
    Ok(Layer {
        attn: mix(w, i, "attn", "attn_norm.weight")?,
        mixer,
        ffn: ffn(file, w, p, i)?,
    })
}

impl Nemo {
    pub fn load(file: FileMap) -> Result<Self> {
        let (stream, module) = crate::gpu::compile()?;
        let funcs = KERNELS
            .iter()
            .map(|&n| Ok((n, module.load_function(n)?)))
            .collect::<Result<HashMap<_, _>>>()?;
        let map = upload(&file, &stream, dense_items(&file))?;
        let mut store = Store {
            map,
            stream: stream.clone(),
            host: HashMap::new(),
        };
        upload_mixes(&file, &mut store)?;
        let mut alloc = Alloc {
            stream: stream.clone(),
            keep: Vec::new(),
        };
        let s = scratch(&mut alloc)?;
        let count = file.meta["nemochonk.block_count"]
            .as_u64()
            .context("block_count")? as usize;
        upload_q8(&file, &funcs["nc_repack_q8"], &mut store, count)?;
        let states = (0..count)
            .map(|i| state(&file, &mut alloc, i))
            .collect::<Result<Vec<_>>>()?;
        let path = usage::counts_path(&file.path);
        let counts = usage::read_counts(&path, count);
        let orders: Vec<_> = counts.chunks(EXPERTS).map(usage::order).collect();
        let (split, host) = Self::load_experts(&file, &mut store, &counts, &orders)?;
        let place = Placement {
            split,
            slots: alloc.words(&usage::slots(&orders))?,
            counts: alloc.words(&counts)?,
        };
        let layers = (0..count)
            .zip(&states)
            .map(|(i, st)| layer(&file, &store, &place, i, st))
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
        stream.synchronize()?;
        let mut nemo = Self {
            funcs,
            embd: file.tensors["token_embd.weight"].offset,
            scale: file.meta["nemochonk.expert_weights_scale"]
                .as_f64()
                .context("expert_weights_scale")? as f32,
            output: store.get("output.weight")?,
            states: recurrent.flatten().collect(),
            layers,
            head,
            s,
            split,
            usage: Usage::new(path, place.counts, count),
            history: Vec::new(),
            graphs: Vec::new(),
            _device: store.map.into_values().chain(alloc.keep).collect(),
            _host: host,
            _module: module,
            stream,
            file,
        };
        nemo.graphs = vec![nemo.record(false)?, nemo.record(true)?];
        Ok(nemo)
    }

    fn load_experts(
        file: &FileMap,
        store: &mut Store,
        counts: &[u32],
        orders: &[Vec<usize>],
    ) -> Result<(usize, Vec<PinnedBuf<u8>>)> {
        let split = expert_split(file)?;
        let in_ram: usize = experts(file)?.iter().map(|e| e.2 * (EXPERTS - split)).sum();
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
                .extend(device_experts(file, &store.stream, split, orders)?);
        }
        let (ptrs, host) = if split < EXPERTS {
            host_experts(file, split, orders)?
        } else {
            (HashMap::new(), Vec::new())
        };
        store.host = ptrs;
        Ok((split, host))
    }
}
