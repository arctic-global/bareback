use anyhow::{bail, ensure, Context, Result};
use memmap2::Mmap;
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Cursor, Read},
    path::Path,
};

type Reader<'a> = Cursor<&'a [u8]>;
fn read<const N: usize>(r: &mut Reader) -> Result<[u8; N]> {
    let mut b = [0; N];
    r.read_exact(&mut b)?;
    Ok(b)
}
fn int(r: &mut Reader) -> Result<u32> {
    Ok(u32::from_le_bytes(read(r)?))
}
fn long(r: &mut Reader) -> Result<u64> {
    Ok(u64::from_le_bytes(read(r)?))
}
fn string(r: &mut Reader) -> Result<String> {
    let n = long(r)? as usize;
    ensure!(n <= 16 << 20, "oversized GGUF string");
    let mut b = vec![0; n];
    r.read_exact(&mut b)?;
    Ok(String::from_utf8(b)?)
}
fn value(r: &mut Reader, t: u32) -> Result<Value> {
    Ok(match t {
        0 => json!(read::<1>(r)?[0]),
        1 => json!(read::<1>(r)?[0] as i8),
        2 => json!(u16::from_le_bytes(read(r)?)),
        3 => json!(i16::from_le_bytes(read(r)?)),
        4 => json!(int(r)?),
        5 => json!(int(r)? as i32),
        6 => json!(f32::from_le_bytes(read(r)?)),
        7 => json!(read::<1>(r)?[0] != 0),
        8 => json!(string(r)?),
        9 => {
            let kind = int(r)?;
            let n = long(r)?;
            ensure!(n <= 1_000_000 && kind != 9, "unsupported GGUF array");
            Value::Array((0..n).map(|_| value(r, kind)).collect::<Result<_>>()?)
        }
        10 => json!(long(r)?),
        11 => json!(long(r)? as i64),
        12 => json!(f64::from_le_bytes(read(r)?)),
        _ => bail!("unknown metadata type {t}"),
    })
}
#[derive(Debug)]
pub struct Tensor {
    pub dims: Vec<usize>,
    pub kind: u32,
    pub offset: usize,
    pub len: usize,
}
pub struct FileMap {
    pub path: std::path::PathBuf,
    pub data: Mmap,
    pub meta: BTreeMap<String, Value>,
    pub tensors: BTreeMap<String, Tensor>,
}
impl FileMap {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path_buf = path.as_ref().to_path_buf();
        let f = File::open(&path_buf).with_context(|| path_buf.display().to_string())?;
        // Checkpoints are read-only and must not be truncated while mapped.
        let data = unsafe { Mmap::map(&f)? };
        let mut r = Cursor::new(&data[..]);
        ensure!(
            &read::<4>(&mut r)? == b"GGUF" && int(&mut r)? == 3,
            "expected GGUF v3"
        );
        let nt = long(&mut r)?;
        let nm = long(&mut r)?;
        ensure!(nt <= 100000 && nm <= 100000, "invalid header");
        let mut meta = BTreeMap::new();
        for _ in 0..nm {
            let name = string(&mut r)?;
            let kind = int(&mut r)?;
            let v = value(&mut r, kind)?;
            meta.insert(name, v);
        }
        let mut entries = vec![];
        for _ in 0..nt {
            let name = string(&mut r)?;
            let n = int(&mut r)?;
            ensure!((1..=4).contains(&n));
            let dims = (0..n)
                .map(|_| Ok(long(&mut r)? as usize))
                .collect::<Result<Vec<_>>>()?;
            let kind = int(&mut r)?;
            let offset = long(&mut r)? as usize;
            entries.push((
                name,
                Tensor {
                    dims,
                    kind,
                    offset,
                    len: 0,
                },
            ));
        }
        let align = meta
            .get("general.alignment")
            .and_then(Value::as_u64)
            .unwrap_or(32) as usize;
        ensure!(align.is_power_of_two() && align <= 65536);
        let start = (r.position() as usize).next_multiple_of(align);
        entries.sort_by_key(|e| e.1.offset);
        let mut end = data.len();
        let mut tensors = BTreeMap::new();
        for (k, mut t) in entries.into_iter().rev() {
            t.offset = t.offset.checked_add(start).context("offset overflow")?;
            ensure!(
                t.offset < end && t.offset % align == 0,
                "invalid offset for {k}"
            );
            t.len = end - t.offset;
            end = t.offset;
            ensure!(tensors.insert(k, t).is_none(), "duplicate tensor");
        }
        Ok(Self {
            path: path_buf,
            data,
            meta,
            tensors,
        })
    }
    pub fn describe(&self) {
        for (k, v) in &self.meta {
            if v.as_array().is_some_and(|a| a.len() > 64) {
                println!("{k} len {}", v.as_array().unwrap().len());
            } else if k.contains("chat_template") {
                println!("template length {}", v.as_str().unwrap_or("").len())
            } else {
                println!("{k} {v}")
            }
        }
        let mut types = BTreeMap::new();
        for (k, t) in &self.tensors {
            *types.entry(t.kind).or_insert(0) += 1;
            if !k.starts_with("blk.")
                || k.starts_with("blk.0.")
                || k.starts_with("blk.3.")
                || k.contains("ple_")
            {
                println!("{k} {:?} {} {}", t.dims, t.kind, t.len)
            }
        }
        println!("types {types:?}");
    }
}
