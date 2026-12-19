// IQ2_S / IQ3_S GPU decoders against a CPU port of ggml's dequantize_row_iq2_s
// and dequantize_row_iq3_s, bit for bit.
use super::*;
use half::f16;

const IQ3_S: u32 = 21;
const IQ2_S: u32 = 22;

fn block_size(kind: u32) -> usize {
    if kind == IQ2_S {
        82
    } else {
        110
    }
}

fn grid(name: &str) -> Vec<u64> {
    let src = include_str!("../iq_grids.cu");
    let body = src.split(name).nth(1).expect("grid in iq_grids.cu");
    let body = &body[body.find('{').unwrap() + 1..body.find('}').unwrap()];
    body.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| u64::from_str_radix(s.trim_start_matches("0x"), 16).unwrap())
        .collect()
}

fn sign(signs: u8, j: usize) -> f32 {
    if signs & (1 << j) != 0 {
        -1.0
    } else {
        1.0
    }
}

fn dequant_iq2s(x: &[u8], grid: &[u64], y: &mut Vec<f32>) {
    let d = f16::from_le_bytes([x[0], x[1]]).to_f32();
    let (mut qs, mut signs) = (2, 34);
    for ib32 in 0..8 {
        let scales = x[74 + ib32];
        let db = [
            d * (0.5 + (scales & 0xf) as f32) * 0.25,
            d * (0.5 + (scales >> 4) as f32) * 0.25,
        ];
        let qh = x[66 + ib32] as usize;
        for l in 0..4 {
            let g = grid[x[qs + l] as usize | (qh << (8 - 2 * l) & 0x300)].to_le_bytes();
            for (j, &v) in g.iter().enumerate() {
                y.push(db[l / 2] * v as f32 * sign(x[signs + l], j));
            }
        }
        qs += 4;
        signs += 4;
    }
}

fn dequant_iq3s(x: &[u8], grid: &[u64], y: &mut Vec<f32>) {
    let d = f16::from_le_bytes([x[0], x[1]]).to_f32();
    let (mut qs, mut qh, mut signs) = (2, 66, 74);
    for ib32 in (0..8).step_by(2) {
        let scales = x[106 + ib32 / 2];
        let db = [
            d * (1 + 2 * (scales & 0xf) as u32) as f32,
            d * (1 + 2 * (scales >> 4) as u32) as f32,
        ];
        for (half, &dh) in db.iter().enumerate() {
            let h = x[qh + half] as usize;
            for l in 0..4 {
                let g1 =
                    (grid[x[qs + 2 * l] as usize | (h << (8 - 2 * l) & 256)] as u32).to_le_bytes();
                let g2 = (grid[x[qs + 2 * l + 1] as usize | (h << (7 - 2 * l) & 256)] as u32)
                    .to_le_bytes();
                for j in 0..8 {
                    let v = if j < 4 { g1[j] } else { g2[j - 4] };
                    y.push(dh * v as f32 * sign(x[signs + l], j));
                }
            }
            qs += 8;
            signs += 4;
        }
        qh += 2;
    }
}

fn cpu_dequant(kind: u32, bytes: &[u8]) -> Vec<f32> {
    let grid = grid(if kind == IQ2_S {
        "IQ2S_GRID"
    } else {
        "IQ3S_GRID"
    });
    let mut y = Vec::with_capacity(bytes.len() / block_size(kind) * 256);
    for block in bytes.chunks_exact(block_size(kind)) {
        if kind == IQ2_S {
            dequant_iq2s(block, &grid, &mut y);
        } else {
            dequant_iq3s(block, &grid, &mut y);
        }
    }
    y
}

fn gpu_dequant(
    stream: &Arc<CudaStream>,
    module: &Arc<CudaModule>,
    kind: u32,
    bytes: &[u8],
) -> Result<Vec<f32>> {
    let groups = bytes.len() / block_size(kind) * 32;
    let w = stream.memcpy_stod(&bytes.to_vec())?;
    let mut y = stream.alloc_zeros::<f32>(groups * 8)?;
    let f = module.load_function("iq_dequant")?;
    unsafe {
        stream
            .launch_builder(&f)
            .arg(&w)
            .arg(&mut y)
            .arg(&(kind as i32))
            .arg(&(groups as i32))
            .launch(LaunchConfig {
                grid_dim: (groups.div_ceil(256) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
    }
    Ok(stream.memcpy_dtov(&y)?)
}

fn check(
    stream: &Arc<CudaStream>,
    module: &Arc<CudaModule>,
    kind: u32,
    bytes: &[u8],
) -> Result<()> {
    let gpu = gpu_dequant(stream, module, kind, bytes)?;
    let cpu = cpu_dequant(kind, bytes);
    ensure!(gpu.len() == cpu.len() && !cpu.is_empty());
    for (i, (a, b)) in gpu.iter().zip(&cpu).enumerate() {
        ensure!(
            a.to_bits() == b.to_bits(),
            "kind {kind} weight {i}: GPU {a}, CPU {b}"
        );
    }
    Ok(())
}

// Random bytes with a finite block scale.
fn random_blocks(rng: &mut fastrand::Rng, kind: u32, count: usize) -> Vec<u8> {
    let mut bytes: Vec<u8> = (0..count * block_size(kind)).map(|_| rng.u8(..)).collect();
    for block in bytes.chunks_exact_mut(block_size(kind)) {
        let d = f16::from_f32((rng.f32() - 0.5) * 0.02);
        block[..2].copy_from_slice(&d.to_le_bytes());
    }
    bytes
}

// The first and last blocks of a tensor, without its file padding.
fn tensor_ends(file: &FileMap, name: &str, kind: u32, count: usize) -> Result<Vec<u8>> {
    let t = file
        .tensors
        .get(name)
        .with_context(|| format!("missing {name}"))?;
    ensure!(t.kind == kind, "{name} is kind {}", t.kind);
    let blocks = t.dims.iter().product::<usize>() / 256;
    let data = &file.data[t.offset..t.offset + blocks * block_size(kind)];
    let n = count.min(blocks) * block_size(kind);
    Ok([&data[..n], &data[data.len() - n..]].concat())
}

#[test]
fn grids_match_ggml() {
    let (iq2, iq3) = (grid("IQ2S_GRID"), grid("IQ3S_GRID"));
    assert_eq!((iq2.len(), iq3.len()), (1024, 512));
    assert_eq!(
        (iq2[0], iq2[1], iq2[1023]),
        (0x0808080808080808, 0x080808080808082b, 0x2b2b2b2b2b2b2b2b)
    );
    assert_eq!(iq3[0], 0x01010101);
    assert_eq!(iq3[511], 0x0f0f0101);
}

#[test]
#[ignore = "requires a Blackwell GPU and NVRTC, no model"]
fn iq_decoders_match_ggml() -> Result<()> {
    let (stream, module) = compile()?;
    let mut rng = fastrand::Rng::with_seed(29);
    for kind in [IQ2_S, IQ3_S] {
        check(&stream, &module, kind, &random_blocks(&mut rng, kind, 4096))?;
    }
    Ok(())
}

#[test]
#[ignore = "requires a Blackwell GPU and the NemoChonk IQ2_M GGUF in BAREBACK_TEST_NEMO"]
fn iq_decoders_match_ggml_on_nemochonk() -> Result<()> {
    let (stream, module) = compile()?;
    let file = FileMap::open(std::env::var("BAREBACK_TEST_NEMO")?)?;
    for (name, kind) in [
        ("blk.5.ffn_up_exps.weight", IQ2_S),
        ("blk.5.ffn_down_exps.weight", IQ2_S),
        ("blk.3.ffn_down_exps.weight", IQ3_S),
    ] {
        check(
            &stream,
            &module,
            kind,
            &tensor_ends(&file, name, kind, 8192)?,
        )?;
    }
    Ok(())
}
