// A memory-mapped .safetensors file: an 8-byte header length, a JSON header
// naming each tensor's dtype, shape and byte range, then the data.
use anyhow::{ensure, Context, Result};
use std::{collections::HashMap, path::Path};

pub struct Tensor {
    pub dtype: String,
    pub shape: Vec<usize>,
    start: usize,
    end: usize,
}

pub struct SafeTensors {
    map: memmap2::Mmap,
    tensors: HashMap<String, Tensor>,
}

impl SafeTensors {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let file = std::fs::File::open(path.as_ref())
            .with_context(|| format!("open {}", path.as_ref().display()))?;
        let map = unsafe { memmap2::Mmap::map(&file) }?;
        ensure!(map.len() >= 8, "safetensors file too short");
        let len = u64::from_le_bytes(map[..8].try_into()?) as usize;
        ensure!(8 + len <= map.len(), "safetensors header too long");
        let header: serde_json::Value = serde_json::from_slice(&map[8..8 + len])?;
        let base = 8 + len;
        let mut tensors = HashMap::new();
        for (name, v) in header.as_object().context("safetensors header")? {
            if name == "__metadata__" {
                continue;
            }
            let t = parse(v, base).with_context(|| format!("tensor {name}"))?;
            ensure!(t.end <= map.len(), "{name} runs past the file");
            tensors.insert(name.clone(), t);
        }
        Ok(Self { map, tensors })
    }

    pub fn tensor(&self, name: &str) -> Result<(&Tensor, &[u8])> {
        let t = self
            .tensors
            .get(name)
            .with_context(|| format!("missing tensor {name}"))?;
        Ok((t, &self.map[t.start..t.end]))
    }

    // The bytes of a tensor that must have this dtype and shape.
    pub fn expect(&self, name: &str, dtype: &str, shape: &[usize]) -> Result<&[u8]> {
        let (t, bytes) = self.tensor(name)?;
        ensure!(
            t.dtype == dtype && t.shape == shape,
            "{name}: expected {dtype} {shape:?}, found {} {:?}",
            t.dtype,
            t.shape
        );
        Ok(bytes)
    }
}

fn parse(v: &serde_json::Value, base: usize) -> Result<Tensor> {
    let dtype = v["dtype"].as_str().context("dtype")?.to_string();
    let shape = v["shape"]
        .as_array()
        .context("shape")?
        .iter()
        .map(|d| d.as_u64().map(|d| d as usize).context("dim"))
        .collect::<Result<Vec<_>>>()?;
    let range = v["data_offsets"].as_array().context("data_offsets")?;
    ensure!(range.len() == 2, "data_offsets");
    let start = base + range[0].as_u64().context("offset")? as usize;
    let end = base + range[1].as_u64().context("offset")? as usize;
    ensure!(start <= end, "data_offsets order");
    Ok(Tensor {
        dtype,
        shape,
        start,
        end,
    })
}
