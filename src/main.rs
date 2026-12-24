mod api;
mod gguf;
mod gpu;
mod model;
mod mxfp4_huff;
mod safetensors;
mod spec;
mod structured;
mod thinking;
mod tokenizer;
use anyhow::{ensure, Result};
use gguf::FileMap;
use spec::Mode;

struct Args {
    port: u16,
    limit: Option<usize>,
    inspect: bool,
    mode: Mode,
    draft_path: Option<String>,
    model: Option<String>,
    native: bool,
    light: bool,
    pack_mxf4h: Option<(String, String)>,
    keep_vision: bool,
}

// None after --help.
fn parse_args() -> Result<Option<Args>> {
    let mut args = std::env::args().skip(1);
    let mut a = Args {
        port: 8080,
        limit: None,
        inspect: false,
        mode: Mode::Auto,
        draft_path: None,
        model: None,
        native: false,
        light: false,
        pack_mxf4h: None,
        keep_vision: false,
    };
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--spec" => a.mode = args.next().expect("spec mode").parse()?,
            "--draft" => a.draft_path = Some(args.next().expect("draft file")),
            "--port" => a.port = args.next().expect("port").parse::<u16>()?,
            "--requests" => a.limit = Some(args.next().expect("count").parse::<usize>()?),
            "--inspect" => a.inspect = true,
            "--mtp" => a.native = true,
            "--light" => a.light = true,
            "--model" => a.model = Some(args.next().expect("path")),
            "--pack-mxf4h" => {
                let src = args.next().expect("input safetensors");
                let dst = args.next().expect("output mxf4h");
                a.pack_mxf4h = Some((src, dst));
            }
            "--keep-vision" => a.keep_vision = true,
            "--help" => {
                println!(
                    "bareback [--port 8080] [--model GGUF|MXF4H] [--spec auto|hybrid|none|ngram-mod|draft-dflash2|draft-mtp] [--mtp] [--light] [--draft PATH] [--inspect] [--pack-mxf4h IN.safetensors OUT.mxf4h] [--keep-vision] [--requests COUNT]"
                );
                return Ok(None);
            }
            _ => anyhow::bail!("unknown option {arg}"),
        }
    }
    Ok(Some(a))
}

fn main() -> Result<()> {
    let Some(args) = parse_args()? else {
        return Ok(());
    };
    if let Some((src, dst)) = args.pack_mxf4h {
        let t0 = std::time::Instant::now();
        let (in_b, out_b, names) =
            mxfp4_huff::pack_safetensors_to_mxf4h(&src, &dst, !args.keep_vision, true)?;
        println!(
            "Packed {} -> {} ({} tensors, {:.2} MB -> {:.2} MB = {:.1}%, {:.2}s)",
            src,
            dst,
            names.len(),
            in_b as f64 / 1e6,
            out_b as f64 / 1e6,
            100.0 * out_b as f64 / (in_b.max(1) as f64),
            t0.elapsed().as_secs_f64()
        );
        return Ok(());
    }
    let path = args.model.clone().unwrap_or_else(|| {
        format!(
            r"{}\.cache\huggingface\hub\models--AtomicChat--Qwen4-35B-A3B-Uncensored-GGUF\snapshots\dbc6fe05b1d4f517c2a7f166f092b7ff91c844fd\Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf",
            std::env::var("USERPROFILE").unwrap()
        )
    });
    if path.ends_with(".mxf4h") {
        let shard = mxfp4_huff::Mxf4hShard::open(&path)?;
        shard.describe();
        return Ok(());
    }
    let file = FileMap::open(&path)?;
    spec::init_disk_ngram(std::path::Path::new(&path));
    let arch = file.meta["general.architecture"].as_str().unwrap_or("");
    match arch {
        "qwen4exp" => run_qwen4(file, &path, args),
        "nemochonk" => run_nemochonk(file, args),
        "muse-glimmer" => run_muse(file, args),
        _ => anyhow::bail!("unsupported architecture {arch:?}"),
    }
}

fn run_nemochonk(file: FileMap, args: Args) -> Result<()> {
    if args.inspect {
        file.describe();
        return Ok(());
    }
    ensure!(
        matches!(args.mode, Mode::None | Mode::Auto | Mode::Ngram),
        "NemoChonk supports --spec auto, ngram-mod or none"
    );
    let tok = tokenizer::Tokenizer::new(&file)?;
    let model = gpu::Nemo::load(file)?;
    api::serve(args.port, tok, model, args.limit, args.mode)
}

fn run_muse(file: FileMap, args: Args) -> Result<()> {
    if args.inspect {
        file.describe();
        return Ok(());
    }
    ensure!(
        matches!(
            args.mode,
            Mode::None | Mode::Auto | Mode::Ngram | Mode::Dflash
        ),
        "Muse Glimmer supports --spec auto, ngram-mod, draft-dflash2 or none"
    );
    let draft = match (&args.draft_path, args.mode) {
        (Some(p), _) => Some(muse_draft_dir(p)),
        (None, Mode::Auto | Mode::Dflash) => cached_muse_draft(),
        _ => None,
    };
    ensure!(
        args.mode != Mode::Dflash || draft.is_some(),
        "--spec draft-dflash2 needs the Muse-Glimmer-1.5-30B-NVFP4-assistant folder, give it with --draft"
    );
    let tok = tokenizer::Tokenizer::new(&file)?;
    let model = gpu::Muse::load(file, draft.as_deref())?;
    api::serve(args.port, tok, model, args.limit, args.mode)
}

// The drafter's folder, given as the folder or its model.safetensors.
fn muse_draft_dir(path: &str) -> std::path::PathBuf {
    let p = std::path::PathBuf::from(path);
    if p.is_file() {
        p.parent().map(|d| d.to_path_buf()).unwrap_or(p)
    } else {
        p
    }
}

// The drafter in the Hugging Face cache, if downloaded.
fn cached_muse_draft() -> Option<std::path::PathBuf> {
    let snapshots = std::path::Path::new(&std::env::var("USERPROFILE").ok()?).join(
        r".cache\huggingface\hub\models--meta-models--Muse-Glimmer-1.5-30B-NVFP4-assistant\snapshots",
    );
    std::fs::read_dir(snapshots)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .find(|d| d.join("model.safetensors").is_file())
}

fn run_qwen4(file: FileMap, path: &str, args: Args) -> Result<()> {
    ensure!(
        path.ends_with("-00001-of-00002.gguf"),
        "Qwen4 needs the first of its two shards"
    );
    let table = FileMap::open(path.replace("-00001-of-", "-00002-of-"))?;
    if args.inspect {
        file.describe();
        table.describe();
        return Ok(());
    }
    let tok = tokenizer::Tokenizer::new(&file)?;
    let mode = args.mode;
    let mut draft_path = args.draft_path;
    if draft_path.is_none() && matches!(mode, Mode::Auto | Mode::Hybrid | Mode::Dflash) {
        let local = format!(
            r"{}\.cache\huggingface\hub\models--unsloth--Qwen4-35B-A3B-GGUF\snapshots\3260a77d6f04ad2a5b227b1915b6a1d148140fad\MTP\dflash-Qwen4-35B-A3B-Q8_0.gguf",
            std::env::var("USERPROFILE").unwrap_or_default()
        );
        if std::path::Path::new(&local).is_file() {
            draft_path = Some(local);
        }
    }
    ensure!(
        !matches!(mode, Mode::Dflash | Mode::Hybrid) || draft_path.is_some(),
        "DFlash2 needs --draft PATH"
    );
    let draft = draft_path.map(FileMap::open).transpose()?;
    eprintln!("Speculation {mode:?}, DFlash2 loaded = {}", draft.is_some());
    let native = args.native || matches!(mode, Mode::Mtp | Mode::Hybrid);
    if !args.light {
        gpu::warm_table(&table);
    }
    let model = gpu::Engine::load_with_mtp(&file, table, draft.as_ref(), native)?;
    eprintln!("Native MTP loaded = {native}");
    drop(draft);
    drop(file);
    api::serve(args.port, tok, model, args.limit, mode)
}
