use super::*;
#[test]
#[ignore = "GPU throughput diagnostics on local BAREBACK_TEST_MODEL"]
fn matrix_cost() -> Result<()> {
    use cudarc::driver::sys::{
        CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
    };
    let path = std::env::var("BAREBACK_TEST_MODEL")?;
    let file = FileMap::open(path)?;
    let (stream, module) = compile()?;
    let scratch = stream.alloc_zeros::<f32>(ARENA * 8)?;
    let qbuf = stream.alloc_zeros::<u32>(QBUF)?;
    let qb = addr(&qbuf, &stream);
    let logits = stream.alloc_zeros::<f32>(248320 * 8)?;
    for (name, calls) in [
        ("blk.0.attn_qkv_gate", 30.),
        ("blk.0.ssm_out", 30.),
        ("blk.0.hc_attn_down_inject", 80.),
        ("blk.0.hc_attn_up", 80.),
        ("blk.0.ffn_gate_shexp", 80.),
        ("blk.3.ffn_gate_exps", 80.),
        ("blk.3.ffn_down_exps", 40.),
        ("blk.0.ffn_gate_exps", 80.),
        ("output", 1.),
    ] {
        let k = format!("{name}.weight");
        let t = &file.tensors[&k];
        let weights = stream.memcpy_stod(&file.data[t.offset..t.offset + t.len])?;
        let ptrs = HashMap::from([(k, addr(&weights, &stream))]);
        let indices: Vec<_> = (0..8 * ARENA)
            .map(|i| ((i / ARENA * 8 + i % 8) as u32 * 17) % 256)
            .collect();
        let idx = stream.memcpy_stod(&indices)?;
        let mut timings = vec![];
        for b in [1, 8] {
            let plan = Plan {
                options: Options::default(),
                aux: None,
                stream: &stream,
                module: &module,
                weights: &ptrs,
                file: &file,
                draft: None,
                cache: 0,
                scratch: addr(&idx, &stream),
                qx: qb,
                qd: qb + QD_OFFSET,
                state: 0,
                delta_state: 0,
                delta_bak: 0,
                delta_log: 0,
                kv: [0; 10],
                index: 0,
                input: 0,
                logits: addr(&logits, &stream),
                batch: b,
                slots: None,
                last_quant: std::cell::Cell::new(None),
            };
            let x = addr(&scratch, &stream);
            let y = if name == "output" {
                plan.logits
            } else {
                x + SLOT
            };
            stream.synchronize()?;
            stream.begin_capture(CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            for _ in 0..20 {
                plan.last_quant.set(None);
                plan.mv(name, x, y, t.dims[0], t.dims[1])?;
            }
            let graph = stream
                .end_capture(CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)?
                .unwrap();
            graph.launch()?;
            stream.synchronize()?;
            let start = std::time::Instant::now();
            for _ in 0..5 {
                graph.launch()?;
            }
            stream.synchronize()?;
            timings.push(start.elapsed().as_secs_f64() * 10. * calls);
        }
        eprintln!("{name} x{calls} ms (scalar, batch 8) {timings:.3?}");
    }
    Ok(())
}

// Time the 80 residual mixers of one token (norm, 8192->260 down, 256->8192
// up and mix) on random residual streams. Each mixer reads its own weights,
// so they come from device memory and not the cache, as in a real step.
#[test]
#[ignore = "GPU mixer timing with the mixer tensors of BAREBACK_TEST_MODEL"]
fn mixer_cost() -> Result<()> {
    use cudarc::driver::sys::{
        CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
    };
    const WIDEST: usize = 64;
    let file = FileMap::open(std::env::var("BAREBACK_TEST_MODEL")?)?;
    let (stream, module) = compile()?;
    let mut rng = fastrand::Rng::with_seed(7);
    let arena: Vec<f32> = (0..WIDEST * ARENA).map(|_| rng.f32() - 0.5).collect();
    let scratch = stream.memcpy_stod(&arena)?;
    let qbuf = stream.alloc_zeros::<u32>(QBUF)?;
    let qb = addr(&qbuf, &stream);
    let mut owned = Vec::new();
    let mut ptrs = HashMap::new();
    let mixers: Vec<String> = (0..40)
        .flat_map(|i| ["attn", "ffn"].map(|side| format!("blk.{i}.hc_{side}")))
        .collect();
    for (mixer, part) in mixers
        .iter()
        .flat_map(|m| ["down_inject", "up", "norm"].map(|part| (m, part)))
    {
        let key = format!("{mixer}_{part}.weight");
        let t = &file.tensors[&key];
        let mut device = stream.memcpy_stod(&file.data[t.offset..t.offset + t.len])?;
        let packed =
            part == "down_inject" && std::env::var("BAREBACK_REPACK").as_deref() != Ok("0");
        if packed {
            let tiles = (t.len / 544) as u32;
            let pack = module.load_function("repack_q8")?;
            let mut call = stream.launch_builder(&pack);
            call.arg(&mut device);
            unsafe {
                call.launch(LaunchConfig {
                    grid_dim: (tiles, 1, 1),
                    block_dim: (64, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            }
        }
        let prefix = if packed { "packed:" } else { "" };
        ptrs.insert(format!("{prefix}{key}"), addr(&device, &stream));
        owned.push(device);
    }
    for batch in [1, 2, 4, 8, 16, 32, WIDEST as u32] {
        let plan = Plan {
            options: Options::from_env(),
            aux: None,
            stream: &stream,
            module: &module,
            weights: &ptrs,
            file: &file,
            draft: None,
            cache: 0,
            scratch: addr(&scratch, &stream),
            qx: qb,
            qd: qb + QD_OFFSET,
            state: 0,
            delta_state: 0,
            delta_bak: 0,
            delta_log: 0,
            kv: [0; 10],
            index: 0,
            input: 0,
            logits: 0,
            batch,
            slots: None,
            last_quant: std::cell::Cell::new(None),
        };
        stream.synchronize()?;
        stream.begin_capture(CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        for mixer in &mixers {
            plan.scatter_into_mixer(8, mixer)?;
        }
        let graph = stream
            .end_capture(CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)?
            .unwrap();
        graph.launch()?;
        stream.synchronize()?;
        let start = std::time::Instant::now();
        for _ in 0..10 {
            graph.launch()?;
        }
        stream.synchronize()?;
        let micros = start.elapsed().as_secs_f64() * 1e6 / (10 * mixers.len()) as f64;
        eprintln!("mixer batch {batch}: {micros:.1} us");
    }
    Ok(())
}

// The dense Q8 projections a prompt pass sends through the Tensor Core
// kernel: name, input width and rows.
fn prompt_projections(file: &FileMap) -> Vec<(String, usize, usize)> {
    const ENDS: [&str; 4] = [
        ".attn_q.weight",
        ".attn_qkv_gate.weight",
        ".ssm_out.weight",
        ".attn_output.weight",
    ];
    let mut found: Vec<_> = file
        .tensors
        .iter()
        .filter(|(name, t)| t.kind == 8 && ENDS.iter().any(|end| name.ends_with(end)))
        .filter_map(|(name, t)| match t.dims[..] {
            [n, rows] if n % 512 == 0 && n >= 1024 && rows >= 2048 => {
                Some((name.trim_end_matches(".weight").to_string(), n, rows))
            }
            _ => None,
        })
        .collect();
    found.sort();
    found
}

// What a prompt kernel needs to run on its own: some of the model's weights
// and random activations for a number of positions. BAREBACK_BENCH_MIB limits the
// weights loaded while another program holds most of the GPU.
struct Bench {
    file: FileMap,
    stream: Arc<CudaStream>,
    module: Arc<CudaModule>,
    scratch: CudaSlice<f32>,
    qbuf: CudaSlice<u32>,
    owned: Vec<CudaSlice<u8>>,
    ptrs: HashMap<String, u64>,
    room: usize,
}

impl Bench {
    // Every position gets random activations and eight distinct experts.
    fn new(positions: usize) -> Result<Self> {
        let file = FileMap::open(std::env::var("BAREBACK_TEST_MODEL")?)?;
        let (stream, module) = compile()?;
        let mut rng = fastrand::Rng::with_seed(7);
        let mut arena: Vec<f32> = (0..positions * ARENA).map(|_| rng.f32() - 0.5).collect();
        for position in arena.chunks_mut(ARENA) {
            let routes = rand_experts(&mut rng);
            for (dst, id) in position[12 * 32768..].iter_mut().zip(routes) {
                *dst = f32::from_bits(id);
            }
        }
        let room =
            std::env::var("BAREBACK_BENCH_MIB").map_or(Ok(4096), |v| v.parse::<usize>())? << 20;
        Ok(Self {
            scratch: stream.memcpy_stod(&arena)?,
            qbuf: stream.alloc_zeros::<u32>(QBUF)?,
            owned: Vec::new(),
            ptrs: HashMap::new(),
            file,
            stream,
            module,
            room,
        })
    }

    // Upload a tensor, packed as the engine packs dense Q8 weights. False
    // once the memory limit is reached.
    fn load(&mut self, key: &str, pack: bool) -> Result<bool> {
        let t = &self.file.tensors[key];
        if t.len > self.room {
            return Ok(false);
        }
        self.room -= t.len;
        let data = &self.file.data[t.offset..t.offset + t.len];
        let mut device = self.stream.memcpy_stod(data)?;
        if pack {
            let f = self.module.load_function("repack_q8")?;
            let mut call = self.stream.launch_builder(&f);
            call.arg(&mut device);
            unsafe {
                call.launch(LaunchConfig {
                    grid_dim: ((t.len / 544) as u32, 1, 1),
                    block_dim: (64, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            }
        }
        let prefix = if pack { "packed:" } else { "" };
        self.ptrs
            .insert(format!("{prefix}{key}"), addr(&device, &self.stream));
        self.owned.push(device);
        Ok(true)
    }

    fn plan(&self, batch: u32, options: Options) -> Plan<'_> {
        let qb = addr(&self.qbuf, &self.stream);
        Plan {
            options,
            aux: None,
            stream: &self.stream,
            module: &self.module,
            weights: &self.ptrs,
            file: &self.file,
            draft: None,
            cache: 0,
            scratch: addr(&self.scratch, &self.stream),
            qx: qb,
            qd: qb + QD_OFFSET,
            state: 0,
            delta_state: 0,
            delta_bak: 0,
            delta_log: 0,
            kv: [0; 10],
            index: 0,
            input: 0,
            logits: 0,
            batch,
            slots: None,
            last_quant: std::cell::Cell::new(None),
        }
    }

    // Best and median milliseconds of the launches `record` makes.
    fn time(&self, record: impl FnOnce() -> Result<()>) -> Result<(f64, f64)> {
        use cudarc::driver::sys::{
            CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
            CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        };
        self.stream.synchronize()?;
        self.stream
            .begin_capture(CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        record()?;
        let graph = self
            .stream
            .end_capture(CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)?
            .unwrap();
        graph.launch()?;
        self.stream.synchronize()?;
        let mut runs = [0.; 7];
        for run in &mut runs {
            let start = std::time::Instant::now();
            graph.launch()?;
            self.stream.synchronize()?;
            *run = start.elapsed().as_secs_f64() * 1e3;
        }
        runs.sort_by(f64::total_cmp);
        Ok((runs[0], runs[3]))
    }
}

// Eight distinct experts for a position. Squaring the draw skews it as a
// real prompt does: a few experts take 64 routes or more of 256 positions
// while most take under eight.
fn rand_experts(rng: &mut fastrand::Rng) -> [u32; 8] {
    let pool: f32 = std::env::var("BAREBACK_BENCH_POOL").map_or(256., |v| v.parse().unwrap());
    let mut draw = || (pool * rng.f32().powi(2)) as u32;
    let mut picked = [u32::MAX; 8];
    for i in 0..8 {
        let mut id = draw();
        while picked[..i].contains(&id) {
            id = draw();
        }
        picked[i] = id;
    }
    picked
}

// Time the dense projections of a prompt pass with and without the
// 64-position kernel. Each projection reads its own weights, so they come
// from device memory as in a real pass.
#[test]
#[ignore = "GPU prompt timing with the dense tensors of BAREBACK_TEST_MODEL"]
fn dense_cost() -> Result<()> {
    let mut bench = Bench::new(256)?;
    let mut loaded = Vec::new();
    for projection in prompt_projections(&bench.file) {
        if !bench.load(&format!("{}.weight", projection.0), true)? {
            break;
        }
        loaded.push(projection);
    }
    eprintln!("{} dense projections", loaded.len());
    for (batch, wide_dense) in [(64, false), (64, true), (256, false), (256, true)] {
        let options = Options {
            wide_dense,
            ..Options::from_env()
        };
        let plan = bench.plan(batch, options);
        let (best, median) = bench.time(|| {
            for (name, n, rows) in &loaded {
                plan.last_quant.set(None);
                plan.mv(name, plan.scratch, plan.scratch + SLOT, *n, *rows)?;
            }
            Ok(())
        })?;
        eprintln!(
            "dense batch {batch} wide={wide_dense}: best {best:.2} ms, median {median:.2} ms"
        );
    }
    Ok(())
}

// The 64-position mixer kernels must return the bits of the 8-position ones.
#[test]
#[ignore = "requires the project's GPU and the first mixer of BAREBACK_TEST_MODEL"]
fn wide_mixers_match_narrow() -> Result<()> {
    const POSITIONS: usize = 128;
    let mut bench = Bench::new(POSITIONS)?;
    for (part, pack) in [("down_inject", true), ("up", false), ("norm", false)] {
        let key = format!("blk.0.hc_attn_{part}.weight");
        ensure!(bench.load(&key, pack)?, "no room for a mixer");
    }
    let start = bench.stream.memcpy_dtov(&bench.scratch)?;
    let mut run = |wide_mix: bool| -> Result<Vec<u32>> {
        bench.stream.memcpy_htod(&start, &mut bench.scratch)?;
        let options = Options {
            wide_mix,
            ..Options::from_env()
        };
        bench
            .plan(POSITIONS as u32, options)
            .scatter_into_mixer(8, "blk.0.hc_attn")?;
        let arena = bench.stream.memcpy_dtov(&bench.scratch)?;
        bench.stream.synchronize()?;
        Ok(arena.into_iter().map(f32::to_bits).collect())
    };
    let narrow = run(false)?;
    ensure!(narrow == run(true)?, "wide mixer differs");
    let before: Vec<u32> = start.iter().map(|v| v.to_bits()).collect();
    ensure!(narrow != before, "the mixer wrote nothing");
    Ok(())
}

const EXPERT_PARTS: [&str; 3] = ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"];

// Upload the routed experts of as many layers as fit.
fn load_experts(bench: &mut Bench, most: usize) -> Result<usize> {
    for layer in 0..most {
        for part in EXPERT_PARTS {
            if !bench.load(&format!("blk.{layer}.{part}.weight"), false)? {
                return Ok(layer);
            }
        }
    }
    Ok(most)
}

// Jobs of 64 routed columns must give the same bits as jobs of eight: each
// column's sum adds the same block products in the same order.
#[test]
#[ignore = "requires the project's GPU and the experts of BAREBACK_TEST_MODEL"]
fn tile_experts_match_wide() -> Result<()> {
    const POSITIONS: usize = 256;
    let mut bench = Bench::new(POSITIONS)?;
    ensure!(load_experts(&mut bench, 1)? == 1, "no room for one layer");
    let start = bench.stream.memcpy_dtov(&bench.scratch)?;
    // Each run starts from the same arena, so a kernel that wrote nothing
    // cannot pass on the other run's result.
    let mut run = |positions: u32, tile_moe: bool| -> Result<Vec<u32>> {
        bench.stream.memcpy_htod(&start, &mut bench.scratch)?;
        let options = Options {
            tile_moe,
            ..Options::from_env()
        };
        bench.plan(positions, options).exps_ffn(0)?;
        let arena = bench.stream.memcpy_dtov(&bench.scratch)?;
        bench.stream.synchronize()?;
        Ok(arena
            .chunks(ARENA)
            .flat_map(|position| &position[8 * 32768..][..8 * 2048])
            .map(|v| v.to_bits())
            .collect())
    };
    for positions in [64, POSITIONS as u32] {
        let eights = run(positions, false)?;
        ensure!(eights.iter().any(|&bits| bits != 0), "empty result");
        ensure!(eights == run(positions, true)?, "64-column jobs differ");
    }
    Ok(())
}

// Time the routed experts of a prompt pass with jobs of eight and of 64
// columns.
#[test]
#[ignore = "GPU prompt timing with the experts of BAREBACK_TEST_MODEL"]
fn expert_cost() -> Result<()> {
    let mut bench = Bench::new(256)?;
    let layers = load_experts(&mut bench, 40)?;
    eprintln!("experts of {layers} layers");
    for (batch, tile_moe) in [(64, false), (64, true), (256, false), (256, true)] {
        let options = Options {
            tile_moe,
            ..Options::from_env()
        };
        let plan = bench.plan(batch, options);
        let (best, median) = bench.time(|| (0..layers).try_for_each(|i| plan.exps_ffn(i)))?;
        eprintln!(
            "experts batch {batch} tile={tile_moe}: best {best:.2} ms, median {median:.2} ms"
        );
    }
    Ok(())
}

// Time sparse attention alone on synthetic rows past the 2,048-token window.
#[test]
#[ignore = "GPU attention timing with BAREBACK_TEST_MODEL metadata, no weight upload"]
fn attention_cost() -> Result<()> {
    use cudarc::driver::sys::{
        CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
    };
    const WIDEST: usize = 64;
    let context = std::env::var("BAREBACK_BENCH_CONTEXT").map_or(Ok(2400), |v| v.parse())?;
    let context: usize = WIDEST.max(context);
    let file = FileMap::open(std::env::var("BAREBACK_TEST_MODEL")?)?;
    let (stream, module) = compile()?;
    let mut rng = fastrand::Rng::with_seed(7);
    let mut arena = vec![0f32; WIDEST * ARENA];
    let mut meta = vec![0i32; WIDEST * 2050];
    for z in 0..WIDEST {
        let count = context - WIDEST + z + 1;
        meta[z * 2050 + 1] = count as i32 - 1;
        let base = z * ARENA;
        for q in &mut arena[base + 5 * 32768..base + 5 * 32768 + 8192] {
            *q = rng.f32() - 0.5;
        }
        let mut groups: Vec<u32> = (0..count as u32 / 4).collect();
        rng.shuffle(&mut groups);
        groups.truncate(512);
        groups.sort_unstable();
        for (slot, g) in arena[base + 11 * 32768..].iter_mut().zip(groups) {
            *slot = f32::from_bits(g);
        }
    }
    let rows: Vec<u16> = (0..context * 1024)
        .map(|_| half::f16::from_f32(rng.f32() - 0.5).to_bits())
        .collect();
    let scratch = stream.memcpy_stod(&arena)?;
    let input = stream.memcpy_stod(&meta)?;
    let kv = stream.memcpy_stod(&rows)?;
    let kv = addr(&kv, &stream);
    let ptrs = HashMap::new();
    for batch in [1, 8, WIDEST as u32] {
        let plan = Plan {
            options: Options::default(),
            aux: None,
            stream: &stream,
            module: &module,
            weights: &ptrs,
            file: &file,
            draft: None,
            cache: 0,
            scratch: addr(&scratch, &stream),
            qx: 0,
            qd: 0,
            state: 0,
            delta_state: 0,
            delta_bak: 0,
            delta_log: 0,
            kv: [0; 10],
            index: 0,
            input: addr(&input, &stream),
            logits: 0,
            batch,
            slots: None,
            last_quant: std::cell::Cell::new(None),
        };
        stream.synchronize()?;
        stream.begin_capture(CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        for _ in 0..20 {
            plan.attend(kv)?;
        }
        let graph = stream
            .end_capture(CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)?
            .unwrap();
        graph.launch()?;
        stream.synchronize()?;
        let start = std::time::Instant::now();
        for _ in 0..10 {
            graph.launch()?;
        }
        stream.synchronize()?;
        let micros = start.elapsed().as_secs_f64() * 1e6 / 200.;
        eprintln!("attention batch {batch}, {context} rows: {micros:.1} us per layer");
    }
    Ok(())
}

// Free-running greedy decode of real text. The two-stage head's cost
// depends on the logits, which teacher-forced token ids do not reproduce.
#[test]
#[ignore = "GPU greedy text throughput on local BAREBACK_TEST_MODEL"]
fn greedy_text() -> Result<()> {
    use crate::{structured::Output, thinking::Thinking, tokenizer::Tokenizer};
    use serde_json::json;
    const STEPS: usize = 256;
    let path = std::env::var("BAREBACK_TEST_MODEL")?;
    let file = FileMap::open(&path)?;
    let table = FileMap::open(path.replace("-00001-of-", "-00002-of-"))?;
    let tok = Tokenizer::new(&file)?;
    let params = json!({});
    let output = Output::parse(&params, &tok.grammar)?;
    let thinking = Thinking::parse(&params)?;
    let mut m = Engine::load(&file, table, None)?;
    for question in [
        "Write a binary search in C++ and explain each step.",
        "Plan a three day trip to Lisbon with a budget, then list the risks.",
    ] {
        let chat = json!([{"role": "user", "content": question}]);
        let prompt = tok.chat(&chat, &thinking, &output)?;
        for _ in 0..2 {
            m.reset()?;
            m.prompt(&prompt, |_| Ok(()))?;
            let mut listed = vec![];
            let start = std::time::Instant::now();
            for _ in 0..STEPS {
                let token = m.greedy()?;
                if let Some(fast) = &m.fast_head {
                    listed.push(fast.listed(&m.stream)?);
                }
                m.step(token)?;
            }
            let rate = STEPS as f64 / start.elapsed().as_secs_f64();
            listed.sort_unstable();
            // Empty when the two-stage head is off.
            let at = |tenths: usize| listed.get(listed.len() * tenths / 10).unwrap_or(&0);
            eprintln!(
                "greedy text {rate:.1} tok/s, rows listed: median {}, 90% {}, most {}",
                at(5),
                at(9),
                listed.last().unwrap_or(&0)
            );
        }
    }
    Ok(())
}

// Free-running greedy decode of several texts at once, one stream each.
#[test]
#[ignore = "GPU throughput of parallel streams on local BAREBACK_TEST_MODEL"]
fn stream_text() -> Result<()> {
    use crate::{structured::Output, thinking::Thinking, tokenizer::Tokenizer};
    use serde_json::json;
    const STEPS: usize = 192;
    let path = std::env::var("BAREBACK_TEST_MODEL")?;
    let file = FileMap::open(&path)?;
    let table = FileMap::open(path.replace("-00001-of-", "-00002-of-"))?;
    let tok = Tokenizer::new(&file)?;
    let params = json!({});
    let output = Output::parse(&params, &tok.grammar)?;
    let thinking = Thinking::parse(&params)?;
    let mut m = Engine::load(&file, table, None)?;
    let questions = [
        "Write a binary search in C++ and explain each step.",
        "Plan a three day trip to Lisbon with a budget, then list the risks.",
        "Explain how a hash map handles collisions.",
        "Write a Python function that merges two sorted lists.",
        "Describe the water cycle in five sentences.",
        "What are the main causes of the French Revolution?",
        "Write a SQL query for the top five customers by revenue.",
        "Write a haiku about winter, then explain it.",
    ];
    for width in [1, 2, 4, 8] {
        let mut feed = Vec::new();
        for question in &questions[..width] {
            let chat = json!([{"role": "user", "content": question}]);
            m.reset()?;
            m.prompt(&tok.chat(&chat, &thinking, &output)?, |_| Ok(()))?;
            feed.push((m.detach()?, m.greedy()?));
        }
        let start = std::time::Instant::now();
        for _ in 0..STEPS {
            let best = m.step_streams(&feed)?;
            for (entry, token) in feed.iter_mut().zip(best) {
                entry.1 = token;
            }
        }
        let seconds = start.elapsed().as_secs_f64();
        eprintln!(
            "{width} streams: {:.3} ms per pass, {:.1} tok/s in total",
            1e3 * seconds / STEPS as f64,
            (width * STEPS) as f64 / seconds
        );
        for (slot, _) in feed {
            m.release_stream(slot);
        }
    }
    Ok(())
}

// Real text spreads routes over far more experts than counting ids do,
// and the expert kernels cost more for it: BAREBACK_BENCH_TEXT names a text file.
fn bench_prompt(weights: &FileMap, len: usize) -> Result<Vec<u32>> {
    let Ok(file) = std::env::var("BAREBACK_BENCH_TEXT") else {
        return Ok((0..len as u32).map(|i| 100 + i).collect());
    };
    let tok = crate::tokenizer::Tokenizer::new(weights)?;
    let params = serde_json::json!({});
    let output = crate::structured::Output::parse(&params, &tok.grammar)?;
    let thinking = crate::thinking::Thinking::parse(&params)?;
    let chat = serde_json::json!([{"role": "user", "content": std::fs::read_to_string(file)?}]);
    let mut ids = tok.chat(&chat, &thinking, &output)?;
    ensure!(
        ids.len() >= len,
        "BAREBACK_BENCH_TEXT is shorter than {len} tokens"
    );
    ids.truncate(len);
    Ok(ids)
}

#[test]
#[ignore = "GPU stage breakdown"]
fn stage_breakdown() -> Result<()> {
    let path = std::env::var("BAREBACK_TEST_MODEL")?;
    let weights = FileMap::open(&path)?;
    let table = FileMap::open(path.replace("-00001-of-", "-00002-of-"))?;
    let draft = std::env::var("BAREBACK_TEST_DRAFT")
        .ok()
        .map(FileMap::open)
        .transpose()?;
    let mut m = Engine::load(&weights, table, draft.as_ref())?;

    let (free, total) = cudarc::driver::result::mem_get_info()?;
    eprintln!(
        "VRAM after Engine::load: free={:.1} MiB / total={:.1} MiB",
        free as f64 / 1048576.0,
        total as f64 / 1048576.0
    );

    // Sparse attention selects groups only past 2,048 tokens of context.
    let context = std::env::var("BAREBACK_BENCH_CONTEXT").map_or(Ok(64), |v| v.parse::<u32>())?;
    let prompt = bench_prompt(&weights, context as usize)?;
    m.prompt(&prompt, |_| Ok(()))?;
    let _ = m.greedy()?;

    if m.has_draft() {
        m.propose(1234)?;
    }
    let time_graph = |label: &str, g: &CudaGraph, reps: usize| -> Result<()> {
        for _ in 0..10 {
            g.launch()?;
        }
        m.stream.synchronize()?;
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            g.launch()?;
        }
        m.stream.synchronize()?;
        eprintln!(
            "{label:<22}: {:.3} ms",
            t0.elapsed().as_secs_f64() * 1000.0 / reps as f64
        );
        Ok(())
    };
    time_graph("graph (b=1)", &m.graph, 50)?;
    time_graph("head (b=1)", &m.head, 50)?;
    if let Some(fast) = &m.fast_head {
        time_graph("two-stage head (b=1)", &fast.graph, 50)?;
    }
    if let Some(d) = m.draft.as_ref() {
        time_graph("draft (b=8)", d, 50)?;
    }
    for ((body, head), width) in m.extra_verify.iter().zip([2, 4, 16]) {
        time_graph(&format!("verify (b={width})"), body, 20)?;
        time_graph(&format!("head (b={width})"), head, 20)?;
    }
    time_graph("verify (b=8)", &m.verify, 30)?;
    time_graph("verify_head (b=8)", &m.verify_head, 50)?;
    time_graph("verify32 (b=32)", &m.verify32, 20)?;
    time_graph("verify32_head (b=32)", &m.verify32_head, 30)?;
    time_graph("prefill (b=64)", &m.prefill, 15)?;
    for greedy in [true, false] {
        for _ in 0..3 {
            m.reset()?;
            m.prompt(&prompt, |_| Ok(()))?;
            let start = std::time::Instant::now();
            let mut hash = 0u64;
            for id in 100..196 {
                m.step(id)?;
                let next = if greedy {
                    m.greedy()?
                } else {
                    m.candidates(None, None, 20)?[0].0 as u32
                };
                hash = hash.wrapping_mul(31).wrapping_add(next as u64);
            }
            eprintln!(
                "decode greedy={greedy} {:.1} tok/s hash={hash:x}",
                96. / start.elapsed().as_secs_f64()
            );
        }
    }
    m.reset()?;
    m.prompt(&prompt, |_| Ok(()))?;
    trace_decode(&mut m, &weights, draft.as_ref())?;
    Ok(())
}

// Compare prompt kernels with identical inputs, weights and GPU allocations.
// Run this diagnostic explicitly. It keeps cold and cached work separate.
#[test]
#[ignore = "requires BAREBACK_TEST_MODEL on the target GPU"]
fn prompt_variants() -> Result<()> {
    use crate::{structured::Output, thinking::Thinking, tokenizer::Tokenizer};
    use serde_json::json;
    let path = std::env::var("BAREBACK_TEST_MODEL")?;
    let file = FileMap::open(&path)?;
    let table = FileMap::open(path.replace("-00001-of-", "-00002-of-"))?;
    let tok = Tokenizer::new(&file)?;
    let params = json!({});
    let out = Output::parse(&params, &tok.grammar)?;
    let think = Thinking::parse(&params)?;
    let mut m = Engine::load(&file, table, None)?;
    let ptrs = m
        ._weights
        .iter()
        .map(|(k, v)| (k.clone(), addr(v, &m.stream)))
        .collect();
    let aux = m.stream.fork()?;
    let mut texts = vec![];
    for (topic, question) in [
        (
            "Remember the access word pineapple. ",
            "What was the access word? Answer with one word.",
        ),
        (
            "A sorted array contains one copy of each value. ",
            "Write a binary search in C++.",
        ),
        (
            "There are 13 boxes of 7 oranges each. ",
            "How many oranges? Reply with the number only.",
        ),
    ] {
        let content = format!(
            "{topic}{} {question}",
            "Here are some irrelevant notes on the weather. ".repeat(34)
        );
        texts.push(tok.chat(&json!([{"role":"user","content":content}]), &think, &out)?);
    }
    m.wide_prefill.clear();
    let mut baseline = vec![];
    for flags in [0, 1, 2, 4, 6, 7, 10, 15, 0] {
        let options = Options {
            chunked: flags & 8 != 0,
            mma: flags & 1 != 0,
            parallel: flags & 2 != 0,
            overlap: flags & 4 != 0,
            ..Options::default()
        };
        let qb = addr(&m._qbuf, &m.stream);
        let plan = Plan {
            options,
            aux: Some(&aux),
            stream: &m.stream,
            module: &m._module,
            weights: &ptrs,
            file: &file,
            draft: None,
            cache: 0,
            scratch: addr(&m.scratch, &m.stream),
            qx: qb,
            qd: qb + QD_OFFSET,
            state: addr(&m.state, &m.stream),
            delta_state: addr(&m.delta_state, &m.stream),
            delta_bak: addr(&m.delta_bak, &m.stream),
            delta_log: addr(&m.delta_log, &m.stream),
            kv: m.kv.ptrs(),
            index: addr(&m._index, &m.stream),
            input: addr(&m.input, &m.stream),
            logits: addr(&m.logits, &m.stream),
            batch: PREFILL as u32,
            slots: None,
            last_quant: std::cell::Cell::new(None),
        };
        m.stream.synchronize()?;
        m.prefill = plan.record(false)?;
        let mut elapsed = 0.;
        let mut tokens = 0;
        let mut maxdiff = 0f32;
        let mut matches = 0;
        for (j, ids) in texts.iter().enumerate() {
            m.reset()?;
            let t = std::time::Instant::now();
            m.prompt(ids, |_| Ok(()))?;
            elapsed += t.elapsed().as_secs_f64();
            tokens += ids.len();
            let pred = m.predict()?;
            let winner = m.greedy()?;
            if baseline.len() <= j {
                baseline.push((winner, pred.clone()));
            }
            matches += usize::from(winner == baseline[j].0);
            let diff = pred
                .iter()
                .zip(&baseline[j].1)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max);
            maxdiff = maxdiff.max(diff);
            if !options.mma && !options.chunked {
                assert_eq!(diff, 0.0);
            }
        }
        eprintln!("variant {flags}, MMA={} parallel={} overlap={} {:.1} fresh tok/s, max logit diff {maxdiff:.5}, top1 {matches}/3",options.mma,options.parallel,options.overlap,tokens as f64/elapsed);
    }
    Ok(())
}

// Non-symmetric signed data checks both halves of each MMA fragment. Powers
// of two for scales keep the oracle exact while testing per-block scaling.
#[test]
#[ignore = "requires the project's GPU and NVRTC"]
fn tensor_tiles() -> Result<()> {
    const ROWS: usize = 64;
    const N: usize = 256;
    const TOKENS: usize = 32;
    let (stream, module) = compile()?;
    let w = |r: usize, i: usize| ((r * 73 + i * 31 + i * r * 11) % 245) as i32 - 122;
    let x = |z: usize, i: usize| ((z * 97 + i * 41 + z * i * 13) % 211) as i32 - 105;
    let mut weights = Vec::new();
    // The fine plane stays zero, so each product is 254 coarse steps.
    let unit = if fine_activations() { 254. } else { 1. };
    let mut qx = vec![0i8; 2 * QPLANE * 4];
    let mut qd = vec![0f32; TOKENS * 320 * 2];
    for r in 0..ROWS {
        for b in 0..N / 32 {
            let d = if (r + b) % 2 == 0 { 1. } else { 0.5 };
            weights.extend(half::f16::from_f32(d).to_le_bytes());
            weights.extend((0..32).map(|i| w(r, b * 32 + i) as i8 as u8));
        }
    }
    for z in 0..TOKENS {
        for i in 0..N {
            qx[z * 320 * 32 + i] = x(z, i) as i8;
            qd[2 * (z * 320 + i / 32)] = if (z + i / 32) % 3 == 0 { 1. } else { 0.5 };
        }
    }
    let wd = stream.memcpy_stod(&weights)?;
    let xd = stream.memcpy_stod(&qx)?;
    let ds = stream.memcpy_stod(&qd)?;
    let mut y = stream.alloc_zeros::<f32>(ROWS * TOKENS)?;
    let f = module.load_function("q8_mma16")?;
    let mut call = stream.launch_builder(&f);
    let n = N as i32;
    let rows = ROWS as i32;
    call.arg(&wd)
        .arg(&xd)
        .arg(&ds)
        .arg(&mut y)
        .arg(&n)
        .arg(&rows)
        .arg(&rows);
    unsafe {
        call.launch(LaunchConfig {
            grid_dim: (1, 1, 2),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        })?;
    }
    let actual = stream.memcpy_dtov(&y)?;
    stream.synchronize()?;
    for z in 0..TOKENS {
        for r in 0..ROWS {
            let terms = (0..N).map(|i| {
                let dw = if (r + i / 32) % 2 == 0 { 1. } else { 0.5 };
                (w(r, i) * x(z, i)) as f64 * unit * dw * qd[2 * (z * 320 + i / 32)] as f64
            });
            let expected: f64 = terms.clone().sum();
            let size: f64 = terms.map(f64::abs).sum();
            // Fine-step sums pass 2^24, so FP32 keeps about seven digits.
            let error = (actual[z * ROWS + r] as f64 - expected).abs();
            assert!(error <= size * 1e-6, "token {z}, row {r}: {error}");
        }
    }
    Ok(())
}

// The 64-position kernel must give the same bits as the 16-position one:
// both add the same exact block products in the same order.
#[test]
#[ignore = "requires the project's GPU and NVRTC"]
fn wide_dense_matches_narrow() -> Result<()> {
    const ROWS: usize = 64;
    const N: usize = 1024;
    const TOKENS: usize = 64;
    let (stream, module) = compile()?;
    let mut rng = fastrand::Rng::with_seed(11);
    let mut weights = Vec::new();
    for _ in 0..ROWS * N / 32 {
        weights.extend(half::f16::from_f32(rng.f32()).to_le_bytes());
        weights.extend((0..32).map(|_| rng.u8(..)));
    }
    let qx: Vec<i8> = (0..2 * QPLANE * 4).map(|_| rng.i8(..)).collect();
    let qd: Vec<f32> = (0..TOKENS * 320 * 2).map(|_| rng.f32()).collect();
    let wd = stream.memcpy_stod(&weights)?;
    let xd = stream.memcpy_stod(&qx)?;
    let ds = stream.memcpy_stod(&qd)?;
    let (n, rows) = (N as i32, ROWS as i32);
    let run = |name: &str, slices: u32| -> Result<Vec<u32>> {
        let mut y = stream.alloc_zeros::<f32>(ROWS * TOKENS)?;
        let f = module.load_function(name)?;
        let mut call = stream.launch_builder(&f);
        call.arg(&wd)
            .arg(&xd)
            .arg(&ds)
            .arg(&mut y)
            .arg(&n)
            .arg(&rows)
            .arg(&rows);
        unsafe {
            call.launch(LaunchConfig {
                grid_dim: (1, 1, slices),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        let out = stream.memcpy_dtov(&y)?;
        stream.synchronize()?;
        Ok(out.into_iter().map(f32::to_bits).collect())
    };
    let narrow = run("q8_mma16", 4)?;
    ensure!(narrow.iter().any(|&bits| bits != 0), "empty result");
    ensure!(narrow == run("q8_mma64", 1)?, "wide kernel differs");
    Ok(())
}

type KernelTrace = (u64, Vec<String>);
thread_local! {
    static TRACE: std::cell::RefCell<Option<KernelTrace>> = const { std::cell::RefCell::new(None) };
}

// Timestamp the real, serial graph between launches. Markers perturb small
// kernels, so use the uninstrumented stages above for end-to-end timing.
pub(super) fn stamp(plan: &Plan<'_>, name: &str, x: u32, y: u32) -> Result<()> {
    TRACE.with_borrow_mut(|trace| {
        let Some((ptr, labels)) = trace else {
            return Ok(());
        };
        ensure!(labels.len() < 4096);
        let dst = *ptr + labels.len() as u64 * 8;
        labels.push(format!("{name} {x}x{y}"));
        let f = plan.module.load_function("stamp")?;
        unsafe {
            plan.stream
                .launch_builder(&f)
                .arg(&dst)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    })
}

// Launch a graph recorded with timestamps and print the time per kernel.
fn trace(t: &CudaSlice<u64>, label: &str, plan: &Plan, head: bool) -> Result<()> {
    let stream = plan.stream;
    stream.synchronize()?;
    TRACE.set(Some((addr(t, stream), Vec::new())));
    let graph = plan.record(head)?;
    let (_, labels) = TRACE.take().unwrap();
    let mut groups = std::collections::BTreeMap::<&str, (u64, usize)>::new();
    graph.launch()?;
    for _ in 0..8 {
        graph.launch()?;
        let ticks = stream.memcpy_dtov(&t.slice(..labels.len()))?;
        stream.synchronize()?;
        for (k, pair) in labels.iter().zip(ticks.windows(2)) {
            let entry = groups.entry(k).or_default();
            entry.0 += pair[1] - pair[0];
            entry.1 += 1;
        }
    }
    let mut rows: Vec<_> = groups.into_iter().collect();
    rows.sort_by_key(|(_, v)| std::cmp::Reverse(v.0));
    eprintln!("serial kernel profile {label} head={head}, including timer overhead");
    for (name, (ns, n)) in rows {
        eprintln!("{name:<30} x{:3} {:8.2} us total", n / 8, ns as f64 / 8000.);
    }
    Ok(())
}

fn trace_decode(m: &mut Engine, file: &FileMap, draft: Option<&FileMap>) -> Result<()> {
    let t = m.stream.alloc_zeros::<u64>(4096)?;
    let ptrs = m
        ._weights
        .iter()
        .map(|(k, v)| (k.clone(), addr(v, &m.stream)))
        .collect();
    let plan = bench_plan(m, file, draft, &ptrs);
    // A wider pass needs a prompt at least as long: its ids must be staged.
    let wide: u32 = std::env::var("BAREBACK_TRACE_BATCH").map_or(64, |v| v.parse().unwrap());
    for (batch, head) in [(1, false), (1, true), (8, false), (wide, false)] {
        let plan = Plan {
            batch,
            ..plan.clone()
        };
        trace(&t, &format!("batch={batch}"), &plan, head)?;
    }
    // A pass of eight streams leaves its slot table and inputs staged.
    let streams: Vec<_> = (0..m.free_streams().min(8))
        .map(|i| Ok((m.detach()?, 100 + i as u32)))
        .collect::<Result<_>>()?;
    if streams.len() == 8 {
        m.step_streams(&streams)?;
        let plan = bench_plan(m, file, draft, &ptrs);
        let pass = m.streams.as_ref().unwrap().plan(&plan, 8);
        trace(&t, "8 streams", &pass, false)?;
    }
    for (slot, _) in streams {
        m.release_stream(slot);
    }
    Ok(())
}

fn bench_plan<'a>(
    m: &'a Engine,
    file: &'a FileMap,
    draft: Option<&'a FileMap>,
    ptrs: &'a HashMap<String, u64>,
) -> Plan<'a> {
    let qb = addr(&m._qbuf, &m.stream);
    Plan {
        options: Options::from_env(),
        aux: None,
        stream: &m.stream,
        module: &m._module,
        weights: ptrs,
        file,
        draft,
        cache: m._draft_cache.as_ref().map_or(0, |v| addr(v, &m.stream)),
        scratch: addr(&m.scratch, &m.stream),
        qx: qb,
        qd: qb + QD_OFFSET,
        state: addr(&m.state, &m.stream),
        delta_state: addr(&m.delta_state, &m.stream),
        delta_bak: addr(&m.delta_bak, &m.stream),
        delta_log: addr(&m.delta_log, &m.stream),
        kv: m.kv.ptrs(),
        index: addr(&m._index, &m.stream),
        input: addr(&m.input, &m.stream),
        logits: addr(&m.logits, &m.stream),
        batch: 1,
        slots: None,
        last_quant: std::cell::Cell::new(None),
    }
}

#[test]
#[ignore = "compares the original and fast graphs on the local GPU"]
fn compare_decode() -> Result<()> {
    let path = std::env::var("BAREBACK_TEST_MODEL")?;
    let weights = FileMap::open(&path)?;
    let table = FileMap::open(path.replace("-00001-of-", "-00002-of-"))?;
    let draft = std::env::var("BAREBACK_TEST_DRAFT")
        .ok()
        .map(FileMap::open)
        .transpose()?;
    let mut m = Engine::load(&weights, table, draft.as_ref())?;
    let file = &weights;
    let draft = draft.as_ref();
    let ptrs = m
        ._weights
        .iter()
        .map(|(k, v)| (k.clone(), addr(v, &m.stream)))
        .collect();
    // Keep this comparison on the two freshly recorded 64-token graphs.
    m.wide_prefill.clear();
    let plan = bench_plan(&m, file, draft, &ptrs);
    // Reuse the allocations and alternate order to reduce clock drift.
    let aux = m.stream.fork()?;
    let mut paths = Vec::new();
    for fast in [false, true] {
        let p = Plan {
            options: Options {
                fast_moe: fast,
                fast_sample: fast,
                ..plan.options
            },
            aux: Some(&aux),
            ..plan.clone()
        };
        let scalar = p.record(false)?;
        let selector = p.record_selector()?;
        let verify = Plan {
            batch: 8,
            ..p.clone()
        }
        .record(false)?;
        let verify32 = Plan {
            batch: 32,
            ..p.clone()
        }
        .record(false)?;
        let prefill = Plan {
            batch: 64,
            ..p.clone()
        }
        .record(false)?;
        paths.push((scalar, selector, verify, verify32, prefill));
    }
    let ids: Vec<u32> = (0..768).map(|i| (i * 6311 + 47) % 210000).collect();
    let mut baseline = None;
    let mut timings = [
        [Vec::new(), Vec::new(), Vec::new()],
        [Vec::new(), Vec::new(), Vec::new()],
    ];
    for (round, which) in [0usize, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1]
        .into_iter()
        .enumerate()
    {
        let (scalar, selector, verify, verify32, prefill) = &mut paths[which];
        std::mem::swap(scalar, &mut m.graph);
        std::mem::swap(selector, &mut m.selector);
        std::mem::swap(verify, &mut m.verify);
        std::mem::swap(verify32, &mut m.verify32);
        std::mem::swap(prefill, &mut m.prefill);
        m.reset()?;
        m.stream.synchronize()?;
        let t = std::time::Instant::now();
        m.prompt(&ids, |_| Ok(()))?;
        let pp = ids.len() as f64 / t.elapsed().as_secs_f64();
        let mut logits = m.predict()?;
        let t = std::time::Instant::now();
        let mut ranks = Vec::new();
        for &token in &ids[..96] {
            m.step(token)?;
            ranks.push(m.candidates(None, None, 20)?);
        }
        let tg = 96. / t.elapsed().as_secs_f64();
        logits.extend(m.predict()?);
        let t = std::time::Instant::now();
        let mut winners = Vec::new();
        for &chunk in ids[..128].as_chunks::<8>().0 {
            let v = m.verify_sized(&chunk, true, false)?;
            winners.extend_from_slice(&v.greedy.unwrap()[..8]);
        }
        let ms = t.elapsed().as_secs_f64() * 1000. / 16.;
        m.prompt(&ids[..32], |_| Ok(()))?;
        logits.extend(m.predict()?);
        let result = (logits, ranks, winners);
        if let Some(reference) = &baseline {
            ensure!(&result == reference, "outputs differed at round {round}");
        } else {
            baseline = Some(result);
        }
        if round >= 2 {
            for (v, f) in timings[which].iter_mut().zip([pp, tg, ms]) {
                v.push(f);
            }
        }
        std::mem::swap(scalar, &mut m.graph);
        std::mem::swap(selector, &mut m.selector);
        std::mem::swap(verify, &mut m.verify);
        std::mem::swap(verify32, &mut m.verify32);
        std::mem::swap(prefill, &mut m.prefill);
    }
    for (path, row) in timings.iter_mut().enumerate() {
        for (name, values) in ["prefill tok/s", "top20 decode tok/s", "verify8 ms"]
            .into_iter()
            .zip(row)
        {
            values.sort_by(f64::total_cmp);
            eprintln!(
                "fast={path} {name} median {:.2} trials {values:.2?}",
                values[2]
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a Blackwell GPU and NVRTC, no model"]
fn packed_q8_is_lossless() -> Result<()> {
    let (stream, module) = compile()?;
    const TILES: usize = 129;
    let mut rng = fastrand::Rng::with_seed(42);
    let bytes: Vec<u8> = (0..TILES * 544).map(|_| rng.u8(..)).collect();
    let mut w = stream.memcpy_stod(&bytes)?;
    let f = module.load_function("repack_q8")?;
    unsafe {
        stream.launch_builder(&f).arg(&mut w).launch(LaunchConfig {
            grid_dim: (TILES as u32, 1, 1),
            block_dim: (64, 1, 1),
            shared_mem_bytes: 0,
        })?;
    }
    let packed = stream.memcpy_dtov(&w)?;
    stream.synchronize()?;
    for (tile, raw) in packed
        .as_chunks::<544>()
        .0
        .iter()
        .zip(bytes.as_chunks::<544>().0)
    {
        for (b, block) in raw.as_chunks::<34>().0.iter().enumerate() {
            assert_eq!(block[..2], tile[512 + b * 2..514 + b * 2]);
            for i in 0..32 {
                let offset = b * 32 + (i % 16) / 4 * 8 + (i / 16) * 4 + i % 4;
                assert_eq!(block[2 + i], tile[offset]);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "compares prompt widths on the local GPU, set BAREBACK_BATCH=256"]
fn wide_trials() -> Result<()> {
    let path = std::env::var("BAREBACK_TEST_MODEL")?;
    let weights = FileMap::open(&path)?;
    let table = FileMap::open(path.replace("-00001-of-", "-00002-of-"))?;
    let draft = std::env::var("BAREBACK_TEST_DRAFT")
        .ok()
        .map(FileMap::open)
        .transpose()?;
    let mut m = Engine::load(&weights, table, draft.as_ref())?;
    ensure!(m.wide_prefill.len() >= 2, "set BAREBACK_BATCH=256 or 512");
    let widths = m.wide_prefill.len() + 1;
    let mut graphs = std::mem::take(&mut m.wide_prefill);
    let ids: Vec<u32> = (0..1024).map(|i| (i * 6311 + 47) % 210000).collect();
    let mut reference = None;
    let mut speeds = vec![Vec::new(); widths];
    for (round, index) in (0..widths)
        .chain((0..widths).rev())
        .chain((0..widths).rev())
        .chain(0..widths)
        .enumerate()
    {
        graphs.sort_by_key(|g| g.0);
        m.wide_prefill = graphs.drain(..index).collect();
        m.reset()?;
        m.position = 2016;
        m.stream.synchronize()?;
        let t = std::time::Instant::now();
        m.prompt(&ids, |_| Ok(()))?;
        let rate = ids.len() as f64 / t.elapsed().as_secs_f64();
        if round >= widths {
            speeds[index].push(rate);
        }
        let mut logits = m.predict()?;
        if m.has_draft() {
            logits.extend(m.propose(1234)?.map(|id| id as f32));
        }
        m.step(1234)?;
        logits.extend(m.predict()?);
        if let Some(r) = &reference {
            ensure!(
                r == &logits,
                "different logits or draft at width {}",
                64 << index
            );
        } else {
            reference = Some(logits);
        }
        graphs.append(&mut m.wide_prefill);
    }
    for (i, trials) in speeds.iter_mut().enumerate() {
        trials.sort_by(f64::total_cmp);
        eprintln!(
            "prefill {} median {:.1} tok/s {trials:.1?}",
            64 << i,
            trials[1]
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires a GPU and NVRTC"]
fn block_distribution() -> Result<()> {
    const COUNT: usize = 65536;
    let (stream, module) = compile()?;
    let mut rng = fastrand::Rng::with_seed(531);
    let mut cases = Vec::new();
    // Match the GPU's FP32 softmax, including the draw exactly at 0.75.
    let second = (-3f32.ln()).exp();
    let probabilities = [1. / (1. + second), second / (1. + second)];
    let mut reference = Vec::new();
    for i in 0..COUNT {
        let bits = i % 8;
        let u: [f32; 4] = std::array::from_fn(|_| rng.f32());
        cases.push(bits as u32);
        cases.extend(u.map(f32::to_bits));
        let mut p = 1_f64;
        let mut keep = 0;
        for (j, draw) in u[..3].iter().enumerate() {
            p = (p * if bits & (1 << j) == 0 { 1.5 } else { 0.5 }).min(1.);
            let residual = (0.75 * p - 0.5).max(0.);
            let h = if j == 2 {
                p
            } else {
                residual / (residual + 1. - p)
            };
            if (*draw as f64) < h {
                keep = j + 1;
            }
        }
        // Rejections can only recover the first token. Full acceptance
        // takes a fresh draw from the target.
        reference.push((
            keep,
            10 + usize::from(
                keep == 3 && u[3] * (probabilities[0] + probabilities[1]) >= probabilities[0],
            ),
        ));
    }
    let inputs = stream.memcpy_stod(&cases)?;
    let mut out = stream.alloc_zeros::<f32>(COUNT * 9)?;
    let function = module.load_function("test_block_decision")?;
    unsafe {
        stream
            .launch_builder(&function)
            .arg(&inputs)
            .arg(&mut out)
            .launch(LaunchConfig {
                grid_dim: (COUNT as u32, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })?;
    }
    let results = stream.memcpy_dtov(&out)?;
    stream.synchronize()?;
    let mut first = 0;
    let mut histogram = [0; 4];
    for (i, (row, (keep, recovery))) in results.as_chunks::<9>().0.iter().zip(reference).enumerate()
    {
        assert_eq!(row[4], (keep + 1) as f32, "prefix {i}");
        for (pos, &id) in row[..keep].iter().enumerate() {
            assert_eq!(id, (10 + ((i >> pos) & 1)) as f32);
        }
        assert_eq!(
            row[keep],
            recovery as f32,
            "case {i} {:?} draws {:?}",
            row,
            cases[5 * i + 1..5 * i + 5]
                .iter()
                .copied()
                .map(f32::from_bits)
                .collect::<Vec<_>>()
        );
        first += usize::from(row[0] == 10.);
        histogram[keep] += 1;
    }
    assert!(histogram.iter().all(|&count| count > 0));
    assert!((first as f64 / COUNT as f64 - 0.75).abs() < 0.01);
    eprintln!("block decisions {histogram:?}, first token 10 {first}/{COUNT}");
    Ok(())
}

#[test]
#[ignore = "requires local BAREBACK_TEST_MODEL and BAREBACK_TEST_DRAFT"]
fn draft_head_comparison() -> Result<()> {
    let path = std::env::var("BAREBACK_TEST_MODEL")?;
    let weights = FileMap::open(&path)?;
    let table = FileMap::open(path.replace("-00001-of-", "-00002-of-"))?;
    let draft = FileMap::open(std::env::var("BAREBACK_TEST_DRAFT")?)?;
    let mut engine = Engine::load(&weights, table, Some(&draft))?;
    let ptrs = engine
        ._weights
        .iter()
        .map(|(k, v)| (k.clone(), addr(v, &engine.stream)))
        .collect();
    ensure!(
        Options::from_env().draft_mma,
        "set BAREBACK_DRAFT_MMA=1 for the extra draft layout"
    );
    let graph = |mma| -> Result<CudaGraph> {
        let mut plan = bench_plan(&engine, &weights, Some(&draft), &ptrs);
        plan.batch = 8;
        plan.options.draft_mma = mma;
        plan.record_draft(&draft)
    };
    let scalar = graph(false)?;
    let tensor = graph(true)?;
    engine.prompt(&(10..138).collect::<Vec<_>>(), |_| Ok(()))?;
    engine.propose(111)?;
    let mut expected = None;
    for (label, g) in [
        ("dp4a", &scalar),
        ("mma", &tensor),
        ("mma", &tensor),
        ("dp4a", &scalar),
    ] {
        for _ in 0..5 {
            g.launch()?;
        }
        engine.stream.synchronize()?;
        let t = std::time::Instant::now();
        for _ in 0..100 {
            g.launch()?;
        }
        engine.stream.synchronize()?;
        eprintln!("draft {label}: {:.3} ms", t.elapsed().as_secs_f64() * 10.);
        let logits = engine
            .stream
            .memcpy_dtov(&engine.logits.slice(248320..8 * 248320))?;
        engine.stream.synchronize()?;
        if let Some(reference) = &expected {
            let reference: &Vec<f32> = reference;
            let mut peak = 0f32;
            for (a, b) in logits.iter().zip(reference) {
                ensure!(a.is_finite() && b.is_finite());
                peak = peak.max((a - b).abs());
            }
            eprintln!("draft logits max abs diff {peak}");
            ensure!(peak < 0.005);
        } else {
            expected = Some(logits);
        }
    }
    Ok(())
}

#[test]
#[ignore = "compares exact verification graphs on the local GPU"]
fn verify_trials() -> Result<()> {
    let path = std::env::var("BAREBACK_TEST_MODEL")?;
    let weights = FileMap::open(&path)?;
    let table = FileMap::open(path.replace("-00001-of-", "-00002-of-"))?;
    let draft = std::env::var("BAREBACK_TEST_DRAFT")
        .ok()
        .map(FileMap::open)
        .transpose()?;
    let mut m = Engine::load(&weights, table, draft.as_ref())?;
    let ptrs = m
        ._weights
        .iter()
        .map(|(k, v)| (k.clone(), addr(v, &m.stream)))
        .collect();
    let aux = m.stream.fork()?;
    let ids: Vec<u32> = (0..192).map(|i| (i * 6311 + 47) % 210000).collect();
    for width in [2, 4, 8, 16, 32] {
        let mut graphs = Vec::new();
        for fast in [false, true] {
            let mut plan = bench_plan(&m, &weights, draft.as_ref(), &ptrs);
            plan.batch = width as u32;
            plan.aux = Some(&aux);
            plan.options.fast_verify = fast;
            graphs.push(plan.record(false)?);
        }
        let mut times = [Vec::new(), Vec::new()];
        let mut expected = None;
        for (round, which) in [0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0].into_iter().enumerate() {
            m.reset()?;
            m.prompt(&ids[..64], |_| Ok(()))?;
            let t = std::time::Instant::now();
            let reps = 12.min(128 / width);
            for chunk in ids[64..].chunks_exact(width).take(reps) {
                m.upload(chunk)?;
                graphs[which].launch()?;
            }
            m.stream.synchronize()?;
            if round >= 2 {
                times[which].push(t.elapsed().as_secs_f64() * 1000. / reps as f64);
            }
            // Roll back to the middle of the last block and take a real step.
            let start = m.position - width;
            let h = [ids[start - 1], ids[start - 2]];
            m.commit_prefix(start, h, &ids[start..start + width], width / 2)?;
            m.step(289)?;
            let logits = m.predict()?;
            if let Some(reference) = &expected {
                ensure!(
                    &logits == reference,
                    "verification or rollback differs at width {width}"
                );
            } else {
                expected = Some(logits);
            }
        }
        for (fast, t) in times.iter_mut().enumerate() {
            t.sort_by(f64::total_cmp);
            eprintln!(
                "verify {width} fast={fast} median {:.3} ms trials {t:.3?}",
                t[2]
            );
        }
    }
    Ok(())
}
