#[cfg(test)]
mod iq;
mod muse;
mod nemo;
mod qwen;
mod vmm;
use crate::gguf::FileMap;
use anyhow::{ensure, Context, Result};
use cudarc::{
    driver::*,
    nvrtc::{compile_ptx_with_opts, CompileOptions},
};
pub use muse::Muse;
pub use nemo::Nemo;
pub use qwen::{warm_table, Engine};
use std::{collections::HashMap, sync::Arc};

fn compile_source() -> Result<(Arc<CudaContext>, cudarc::nvrtc::Ptx)> {
    let dll = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("local/nvrtc/cuda_nvrtc-windows-x86_64-13.0.88-archive/bin/x64");
    if dll.is_dir() {
        let builtin = unsafe { libloading::Library::new(dll.join("nvrtc-builtins64_130.dll")) }?;
        std::mem::forget(builtin);
        let handle = unsafe { libloading::Library::new(dll.join("nvrtc64_130_0.dll")) }?;
        std::mem::forget(handle);
    } else {
        anyhow::bail!("project NVRTC folder missing, see README.md");
    }
    let ctx = CudaContext::new(0)?;
    eprintln!("{} {:?}", ctx.name()?, ctx.compute_capability()?);
    ensure!(
        ctx.compute_capability()? == (12, 0),
        "expected compute capability 12.0"
    );
    #[allow(unused_mut)]
    let mut source = concat!(
        include_str!("kernels.cu"),
        "\n",
        include_str!("qsa.cu"),
        "\n",
        include_str!("mtp.cu"),
        "\n",
        include_str!("draft.cu"),
        "\n",
        include_str!("sample.cu"),
        "\n",
        include_str!("parallel.cu"),
        "\n",
        include_str!("head.cu"),
        "\n",
        include_str!("streams.cu"),
        "\n",
        include_str!("iq_grids.cu"),
        "\n",
        include_str!("iq.cu"),
        "\n",
        include_str!("nemo.cu"),
        "\n",
        include_str!("muse.cu"),
        "\n",
        include_str!("muse_draft.cu"),
        "\n"
    )
    .to_owned();
    #[cfg(test)]
    source.push_str(include_str!("reference.cu"));
    source.insert_str(0, &format!("#define FINE {}\n", fine_activations() as u8));
    let ptx = compile_ptx_with_opts(
        source,
        CompileOptions {
            arch: Some("compute_120a"),
            use_fast_math: Some(true),
            ..Default::default()
        },
    )
    .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    Ok((ctx, ptx))
}

pub fn compile() -> Result<(Arc<CudaStream>, Arc<CudaModule>)> {
    let (ctx, ptx) = compile_source()?;
    Ok((ctx.new_stream()?, ctx.load_module(ptx)?))
}

// Raw driver CUmodule wrapper so Muse and Nemo can invoke cuLaunchKernelEx with PDL attributes.
pub(crate) struct RawModule {
    module: sys::CUmodule,
    _ctx: Arc<CudaContext>,
}

impl RawModule {
    pub(crate) fn load_function(&self, name: &str) -> Result<sys::CUfunction> {
        let cname = std::ffi::CString::new(name)?;
        let mut func = std::ptr::null_mut();
        let res = unsafe { sys::cuModuleGetFunction(&mut func, self.module, cname.as_ptr()) };
        ensure!(res == sys::CUresult::CUDA_SUCCESS, "cuModuleGetFunction({name}): {res:?}");
        Ok(func)
    }
}

impl Drop for RawModule {
    fn drop(&mut self) {
        unsafe {
            let _ = sys::cuModuleUnload(self.module);
        }
    }
}

pub(crate) fn compile_raw() -> Result<(Arc<CudaStream>, Arc<RawModule>)> {
    let (ctx, ptx) = compile_source()?;
    let stream = ctx.new_stream()?;
    let cstr = std::ffi::CString::new(ptx.to_src())?;
    let mut module = std::ptr::null_mut();
    let mut err_buf = vec![0u8; 8192];
    let mut opts = [
        sys::CUjit_option::CU_JIT_ERROR_LOG_BUFFER,
        sys::CUjit_option::CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
    ];
    let mut vals: [*mut std::ffi::c_void; 2] = [
        err_buf.as_mut_ptr().cast(),
        err_buf.len() as *mut std::ffi::c_void,
    ];
    let res = unsafe {
        sys::cuModuleLoadDataEx(
            &mut module,
            cstr.as_ptr().cast(),
            opts.len() as u32,
            opts.as_mut_ptr(),
            vals.as_mut_ptr(),
        )
    };
    if res != sys::CUresult::CUDA_SUCCESS {
        let len = err_buf.iter().position(|&b| b == 0).unwrap_or(err_buf.len());
        let log = String::from_utf8_lossy(&err_buf[..len]);
        anyhow::bail!("cuModuleLoadDataEx: {res:?}\n{log}");
    }
    Ok((stream, Arc::new(RawModule { module, _ctx: ctx })))
}

#[cfg(test)]
mod basalt_opt_tests {
    use super::*;

    #[test]
    fn gpu_pdl_and_nvfp4_kv_smoke() -> Result<()> {
        let (stream, module) = compile_raw()?;
        // Verify all new PDL + NVFP4 KV kernels JIT cleanly on sm_120a
        for name in [
            "mg_qkv",
            "mg_attn_split",
            "mg_attn_prompt",
            "mg_mv_q5k",
            "mg_mm_q5k",
            "nc_cache_fp4",
            "nc_attn_scores",
            "nc_attn_values",
            "nc_exp_up",
            "nc_exp_down",
        ] {
            let _ = module.load_function(name)?;
        }
        // Test PDL launch (nc_act) + NVFP4 KV cache write (nc_cache_fp4) on GPU
        let n = 256usize;
        let host_x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.17).sin() * 3.0).collect();
        let mut dev_x = stream.memcpy_stod(&host_x)?;
        let dev_cache = stream.alloc_zeros::<u8>(144)?;
        let dev_pos = stream.memcpy_stod(&[0i32])?;

        let x_ptr = dev_x.device_ptr(&stream).0;
        let c_ptr = dev_cache.device_ptr(&stream).0;
        let p_ptr = dev_pos.device_ptr(&stream).0;
        let n_i32 = n as i32;

        // 1) Launch nc_act with PDL enabled
        let f_act = module.load_function("nc_act")?;
        let mut act_params: [*mut std::ffi::c_void; 2] = [
            (&x_ptr as *const u64) as *mut _,
            (&n_i32 as *const i32) as *mut _,
        ];
        unsafe { launch_raw(f_act, &stream, (1, 1, 1), (256, 1, 1), 0, &mut act_params, true) }?;

        // 2) Launch nc_cache_fp4 to quantize 256 floats into 144-byte NVFP4 cell
        // Use clean E2M1-representable values with exact E4M3 group scales to verify bit-exact roundtrip!
        let clean_x: Vec<f32> = (0..n)
            .map(|i| {
                let vals = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0, 2.0];
                let scales = [0.5f32, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0];
                vals[i % 16] * scales[(i / 16) % 8]
            })
            .collect();
        let dev_clean = stream.memcpy_stod(&clean_x)?;
        let cx_ptr = dev_clean.device_ptr(&stream).0;
        let f_kv = module.load_function("nc_cache_fp4")?;
        let mut kv_params: [*mut std::ffi::c_void; 3] = [
            (&cx_ptr as *const u64) as *mut _,
            (&c_ptr as *const u64) as *mut _,
            (&p_ptr as *const u64) as *mut _,
        ];
        unsafe { launch_raw(f_kv, &stream, (1, 1, 1), (64, 1, 1), 0, &mut kv_params, false) }?;

        // 3) Decode back via nc_attn_values with sc[0] = 1.0 and verify exact roundtrip!
        let mut host_sc = vec![0.0f32; 16 * 2048];
        host_sc[0] = 1.0;
        let dev_sc = stream.memcpy_stod(&host_sc)?;
        let dev_part = stream.alloc_zeros::<f32>(4096)?;
        let sc_ptr = dev_sc.device_ptr(&stream).0;
        let part_ptr = dev_part.device_ptr(&stream).0;
        let null_ptr = 0u64;
        let f_val = module.load_function("nc_attn_values")?;
        let mut val_params: [*mut std::ffi::c_void; 5] = [
            (&sc_ptr as *const u64) as *mut _,
            (&c_ptr as *const u64) as *mut _,
            (&null_ptr as *const u64) as *mut _,
            (&p_ptr as *const u64) as *mut _,
            (&part_ptr as *const u64) as *mut _,
        ];
        unsafe { launch_raw(f_val, &stream, (1, 1, 1), (256, 1, 1), 0, &mut val_params, false) }?;

        // 4) Also verify nc_attn_scores dot product against clean_x (should equal ||clean_x||^2 / 16)
        let mut host_q = vec![0.0f32; 16 * 256];
        host_q[..256].copy_from_slice(&clean_x);
        let dev_q = stream.memcpy_stod(&host_q)?;
        let dev_out_sc = stream.alloc_zeros::<f32>(16 * 2048)?;
        let q_ptr = dev_q.device_ptr(&stream).0;
        let osc_ptr = dev_out_sc.device_ptr(&stream).0;
        let f_scr = module.load_function("nc_attn_scores")?;
        let mut scr_params: [*mut std::ffi::c_void; 5] = [
            (&q_ptr as *const u64) as *mut _,
            (&c_ptr as *const u64) as *mut _,
            (&null_ptr as *const u64) as *mut _,
            (&p_ptr as *const u64) as *mut _,
            (&osc_ptr as *const u64) as *mut _,
        ];
        unsafe { launch_raw(f_scr, &stream, (1, 1, 1), (256, 1, 1), 0, &mut scr_params, false) }?;

        stream.synchronize()?;
        let decoded = stream.memcpy_dtov(&dev_part)?;
        let mut max_err = 0.0f32;
        for i in 0..n {
            let err = (decoded[i] - clean_x[i]).abs();
            if err > max_err {
                max_err = err;
            }
        }
        eprintln!("NVFP4 KV nc_attn_values max_err = {max_err:.6}");
        assert!(max_err < 1e-2, "NVFP4 KV value roundtrip error too high: {max_err}");

        let scores = stream.memcpy_dtov(&dev_out_sc)?;
        let expected_dot: f32 = clean_x.iter().map(|v| v * v).sum::<f32>() * 0.0625;
        let rel_err = (scores[0] - expected_dot).abs() / expected_dot;
        eprintln!("NVFP4 KV nc_attn_scores got={}, expected={}, rel_err={rel_err:.6}", scores[0], expected_dot);
        assert!(rel_err < 1e-2, "NVFP4 KV score dot error too high: rel_err={rel_err}");

        // Keep dev_x alive
        let _ = &mut dev_x;
        Ok(())
    }
}
fn fine_activations() -> bool {
    std::env::var("BAREBACK_FINE").as_deref() != Ok("0")
}

// Launches a raw CUfunction, optionally with Hopper/Blackwell Programmatic Dependent Launch (PDL).
pub(crate) unsafe fn launch_raw(
    func: sys::CUfunction,
    stream: &CudaStream,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    smem: u32,
    params: &mut [*mut std::ffi::c_void],
    pdl: bool,
) -> Result<()> {
    if pdl {
        let mut attr: sys::CUlaunchAttribute = std::mem::zeroed();
        attr.id = sys::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
        attr.value.programmaticStreamSerializationAllowed = 1;
        let cfg = sys::CUlaunchConfig {
            gridDimX: grid.0,
            gridDimY: grid.1,
            gridDimZ: grid.2,
            blockDimX: block.0,
            blockDimY: block.1,
            blockDimZ: block.2,
            sharedMemBytes: smem,
            hStream: stream.cu_stream(),
            attrs: &mut attr,
            numAttrs: 1,
        };
        let res = sys::cuLaunchKernelEx(&cfg, func, params.as_mut_ptr(), std::ptr::null_mut());
        ensure!(res == sys::CUresult::CUDA_SUCCESS, "cuLaunchKernelEx: {res:?}");
        return Ok(());
    }
    let res = sys::cuLaunchKernel(
        func,
        grid.0,
        grid.1,
        grid.2,
        block.0,
        block.1,
        block.2,
        smem,
        stream.cu_stream(),
        params.as_mut_ptr(),
        std::ptr::null_mut(),
    );
    ensure!(res == sys::CUresult::CUDA_SUCCESS, "cuLaunchKernel: {res:?}");
    Ok(())
}

pub fn cpu_candidates(
    logits: Vec<f32>,
    mask: Option<&[u32]>,
    k: usize,
) -> Result<Vec<(usize, f32)>> {
    ensure!(logits.iter().all(|v| v.is_finite()), "nonfinite logits");
    let mut v: Vec<_> = logits
        .into_iter()
        .enumerate()
        .filter(|&(i, _)| mask.is_none_or(|bits| bits[i / 32] & (1 << (i % 32)) != 0))
        .collect();
    ensure!(!v.is_empty(), "no valid continuation");
    let cmp = |a: &(usize, f32), b: &(usize, f32)| b.1.total_cmp(&a.1).then(b.0.cmp(&a.0));
    if v.len() > k {
        v.select_nth_unstable_by(k - 1, cmp);
        v.truncate(k);
    }
    v.sort_unstable_by(cmp);
    Ok(v)
}

pub struct BlockSample {
    pub top_p: f32,
    pub top_k: usize,
    pub draws: [f32; 16],
}

pub struct Verification {
    start: usize,
    history: [u32; 2],
    pub(crate) len: usize,
    block: [u32; 32],
    pub row: usize,
    greedy: Option<[u32; 32]>,
    committed: Option<usize>,
    sampled: Option<[(u32, f32); 32]>,
}
impl Verification {
    // A matching boundary inside a draft would allow unmasked GPU selection
    // to commit structured answer tokens. A mismatch or bonus ends the block.
    pub fn plain_predictions(&self, tok: &crate::tokenizer::Tokenizer) -> bool {
        self.block[1..self.len]
            .iter()
            .all(|&id| id != crate::structured::OPEN && !tok.piece(id).contains(&b'<'))
    }

    pub fn predicts(&self, token: u32) -> bool {
        self.block[1..self.len].contains(&token)
    }

    pub fn greedy(&self) -> Result<u32> {
        Ok(self
            .greedy
            .as_ref()
            .context("expected greedy verification")?[self.row])
    }
    // One more matching draft advances to the next target row. A mismatch
    // (or the bonus after all draft tokens match) leaves the new token unprocessed.
    pub fn accept(&mut self, t: u32, model: &mut impl crate::model::Model) -> Result<bool> {
        let keep = self.row + 1;
        if let Some(end) = self.committed {
            // The GPU has already compared the selected prefix against the draft.
            if keep < end {
                self.row = keep;
                return Ok(true);
            }
            return Ok(false);
        }
        if keep < self.len && self.block[keep] == t {
            self.row = keep;
            Ok(true)
        } else {
            model.commit_prefix(self.start, self.history, &self.block[..self.len], keep)?;
            Ok(false)
        }
    }
}

// Each half of a PLE lookup selects eight Q4_1 rows from a single
// bigram or trigram hash. The host directory maps each full hash to one
// 640-byte device slot. A hit skips all eight random host reads.

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thought_boundary_in_proposals() {
        let mut block = [0; 32];
        block[..5].copy_from_slice(&[10, 11, 12, 13, 14]);
        let v = Verification {
            start: 0,
            history: [0; 2],
            len: 4,
            block,
            row: 0,
            greedy: None,
            committed: None,
            sampled: None,
        };
        assert!(!v.predicts(10)); // already consumed anchor
        assert!(v.predicts(11));
        assert!(v.predicts(13));
        assert!(!v.predicts(14)); // unused storage
    }
}
