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

pub fn compile() -> Result<(Arc<CudaStream>, Arc<CudaModule>)> {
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
            arch: Some("compute_120"),
            use_fast_math: Some(true),
            ..Default::default()
        },
    )
    .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    Ok((ctx.new_stream()?, ctx.load_module(ptx)?))
}

// BAREBACK_FINE=0 drops the fine plane: about 8-bit activations, faster and less accurate.
fn fine_activations() -> bool {
    std::env::var("BAREBACK_FINE").as_deref() != Ok("0")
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
