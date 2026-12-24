// MXF4H v1: Bit-exact Canonical-Huffman-compressed OCP MXFP4 shard loader,
// CUDA NVRTC row-parallel decoder, and multi-threaded MXFP8->MXF4H packer.
//
// Format of a `.mxf4h` shard:
//   [0..8]               magic = b"MXF4H001"
//   [8..16]              header_len: u64 LE
//   [16..16+header_len]  UTF-8 JSON object: { tensor_name: { encoding, dtype, shape, data_offsets: [start, end] } }
//   [16+header_len..]    tensor payloads (relative to 16+header_len)
//
// Payload of an `"mxfp4_huff"` tensor of shape [rows, cols] (cols % 32 == 0):
//   data_lens:          [u8; 256]          canonical Huffman code lengths (0 = unused, 1..=12) for packed MXFP4 bytes
//   scale_lens:         [u8; 256]          canonical Huffman code lengths (0 = unused, 1..=15) for UE8M0 scale bytes
//   data_bit_offsets:   [u32; rows + 1]    bit offset per row in data_stream (LE)
//   scale_bit_offsets:  [u32; rows + 1]    bit offset per row in scale_stream (LE)
//   data_stream_bytes:  u32 LE
//   scale_stream_bytes: u32 LE
//   data_stream:        [u8; data_stream_bytes]   (MSB-first canonical bits, zero-padded to 8 bytes)
//   scale_stream:       [u8; scale_stream_bytes]  (MSB-first canonical bits, zero-padded to 8 bytes)

#![allow(dead_code)]
use anyhow::{ensure, Context, Result};
use memmap2::Mmap;
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BinaryHeap, HashMap},
    fs::File,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};

pub const MAGIC: &[u8; 8] = b"MXF4H001";
pub const MAX_DATA_BITS: u8 = 12;
pub const MAX_SCALE_BITS: u8 = 15;

// OCP MXFP4 E2M1 magnitude lookup (index 0..8 -> positive value; bit 3 = sign)
const E2M1_POS: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
// Midpoints between adjacent E2M1 magnitudes for round-to-nearest-even
const E2M1_MID: [f32; 7] = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0];

// Precomputed FP8 E4M3FN (u8 -> f32) lookup table.
fn build_fp8_e4m3fn_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    for i in 0..256usize {
        let sign = if (i & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
        let exp = ((i >> 3) & 0xF) as i32;
        let mant = (i & 0x7) as f32;
        lut[i] = if exp == 15 && (i & 0x7) == 7 {
            0.0 // NaN -> 0
        } else if exp == 0 {
            sign * (mant / 8.0) * 2.0f32.powi(-6)
        } else {
            sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
        };
    }
    lut
}

// Precomputed UE8M0 (u8 -> f32) lookup table: 2^(byte - 127), 255 -> 0.
fn build_ue8m0_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    for i in 0..255usize {
        lut[i] = 2.0f32.powi(i as i32 - 127);
    }
    lut[255] = 0.0;
    lut
}

#[inline(always)]
fn quantize_e2m1(val: f32) -> u8 {
    let sign = if val.is_sign_negative() { 8u8 } else { 0u8 };
    let a = val.abs();
    let idx = if a < E2M1_MID[3] {
        if a < E2M1_MID[1] {
            if a < E2M1_MID[0] { 0 } else { 1 }
        } else if a < E2M1_MID[2] {
            2
        } else {
            3
        }
    } else if a < E2M1_MID[5] {
        if a < E2M1_MID[4] { 4 } else { 5 }
    } else if a < E2M1_MID[6] {
        6
    } else {
        7
    };
    if idx == 0 { 0 } else { sign | idx }
}

// Quantize one row of FP8 E4M3FN + UE8M0 block-32 scales -> packed MXFP4 bytes + UE8M0 scales.
fn quantize_mxfp8_row_to_mxfp4(
    w_row: &[u8],
    s_row: &[u8],
    fp8_lut: &[f32; 256],
    ue8_lut: &[f32; 256],
    out_data: &mut [u8],
    out_scales: &mut [u8],
) {
    let n_blocks = w_row.len() / 32;
    let mut vals = [0.0f32; 32];
    for b in 0..n_blocks {
        let s = ue8_lut[s_row[b] as usize];
        let base = b * 32;
        let mut amax = 0.0f32;
        for j in 0..32 {
            let v = fp8_lut[w_row[base + j] as usize] * s;
            vals[j] = v;
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        // OCP MXFP4 scale: smallest power of 2 >= amax / 6.0
        let (scale_byte, inv_scale) = if amax == 0.0 {
            (0u8, 0.0f32)
        } else {
            let target = amax / 6.0f32;
            let bits = target.to_bits();
            let mut exp = ((bits >> 23) & 0xFF) as i32 - 127;
            // Round up to next power of 2 if mantissa != 0 so max |v|/scale <= 6.0
            if (bits & 0x7FFFFF) != 0 {
                exp += 1;
            }
            let e_clamped = exp.clamp(-127, 127);
            let sb = (e_clamped + 127) as u8;
            (sb, 2.0f32.powi(-e_clamped))
        };
        out_scales[b] = scale_byte;
        let pbase = b * 16;
        for j in 0..16 {
            let q0 = quantize_e2m1(vals[2 * j] * inv_scale);
            let q1 = quantize_e2m1(vals[2 * j + 1] * inv_scale);
            out_data[pbase + j] = q0 | (q1 << 4);
        }
    }
}

// ---------- Canonical Huffman (length-limited, deterministic) ----------

#[derive(Eq, PartialEq)]
struct HeapNode {
    freq: u64,
    sym: usize,
    node: usize,
}
impl Ord for HeapNode {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other.freq.cmp(&self.freq).then_with(|| other.sym.cmp(&self.sym))
    }
}
impl PartialOrd for HeapNode {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

// Build length-limited canonical Huffman code lengths for 256 symbols (1..=max_bits, 0 = unused).
pub fn build_code_lengths(counts: &[u64; 256], max_bits: u8) -> [u8; 256] {
    let mut active: Vec<(usize, u64)> = counts
        .iter()
        .enumerate()
        .filter(|&(_, &c)| c > 0)
        .map(|(i, &c)| (i, c))
        .collect();
    let mut lens = [0u8; 256];
    if active.is_empty() {
        return lens;
    }
    if active.len() == 1 {
        lens[active[0].0] = 1;
        return lens;
    }

    // Standard Huffman tree
    let mut left: Vec<Option<usize>> = vec![None; active.len()];
    let mut right: Vec<Option<usize>> = vec![None; active.len()];
    let mut node_sym: Vec<Option<usize>> = active.iter().map(|&(s, _)| Some(s)).collect();
    let mut heap = BinaryHeap::new();
    for (idx, &(s, c)) in active.iter().enumerate() {
        heap.push(HeapNode { freq: c, sym: s, node: idx });
    }
    while heap.len() > 1 {
        let a = heap.pop().unwrap();
        let b = heap.pop().unwrap();
        let id = left.len();
        left.push(Some(a.node));
        right.push(Some(b.node));
        node_sym.push(None);
        heap.push(HeapNode {
            freq: a.freq + b.freq,
            sym: a.sym.min(b.sym),
            node: id,
        });
    }
    let root = heap.pop().unwrap().node;
    let mut stack = vec![(root, 0u8)];
    while let Some((n, d)) = stack.pop() {
        if let Some(s) = node_sym[n] {
            lens[s] = d.max(1);
        } else {
            if let Some(l) = left[n] {
                stack.push((l, d + 1));
            }
            if let Some(r) = right[n] {
                stack.push((r, d + 1));
            }
        }
    }

    // Enforce max_bits via Kraft inequality adjustment (if any code exceeds max_bits).
    let max_b = max_bits as usize;
    if lens.iter().any(|&l| l as usize > max_b) {
        // Clamp to max_bits, then lengthen shortest codes until Kraft sum <= 2^max_b
        for l in &mut lens {
            if *l as usize > max_b {
                *l = max_bits;
            }
        }
        let limit: u64 = 1u64 << max_b;
        let kraft = |ls: &[u8; 256]| -> u64 {
            ls.iter()
                .filter(|&&l| l > 0)
                .map(|&l| 1u64 << (max_b - l as usize))
                .sum()
        };
        // Sort active symbols by frequency descending so we lengthen lowest-freq first
        active.sort_by(|a, b| a.1.cmp(&b.1));
        while kraft(&lens) > limit {
            for &(s, _) in &active {
                if (lens[s] as usize) < max_b {
                    lens[s] += 1;
                    if kraft(&lens) <= limit {
                        break;
                    }
                }
            }
        }
        // Tighten: shorten highest-freq symbols if spare Kraft budget exists
        active.reverse();
        loop {
            let mut improved = false;
            for &(s, _) in &active {
                if lens[s] > 1 {
                    let delta = 1u64 << (max_b - lens[s] as usize);
                    if kraft(&lens) + delta <= limit {
                        lens[s] -= 1;
                        improved = true;
                    }
                }
            }
            if !improved {
                break;
            }
        }
    }
    lens
}

// Build canonical codes (MSB-aligned within `len` bits) from code lengths.
pub fn build_canonical_codes(lens: &[u8; 256]) -> [u32; 256] {
    let mut bl_count = [0u32; 32];
    let mut max_len = 0usize;
    for &l in lens {
        if l > 0 {
            bl_count[l as usize] += 1;
            max_len = max_len.max(l as usize);
        }
    }
    let mut next_code = [0u32; 32];
    let mut code = 0u32;
    for bits in 1..=max_len {
        code = (code + bl_count[bits - 1]) << 1;
        next_code[bits] = code;
    }
    let mut codes = [0u32; 256];
    for sym in 0..256 {
        let l = lens[sym] as usize;
        if l > 0 {
            codes[sym] = next_code[l];
            next_code[l] += 1;
        }
    }
    codes
}

// Fast O(1) lookup table for canonical Huffman decoding up to `table_bits` (<= 15).
// Entry packs: low 8 bits = symbol, high 8 bits = code length.
pub struct HuffDecoder {
    pub table_bits: u8,
    pub lut: Vec<u16>,
}

impl HuffDecoder {
    pub fn from_lengths(lens: &[u8; 256]) -> Result<Self> {
        let max_len = *lens.iter().max().unwrap_or(&0);
        ensure!(max_len <= 15, "Huffman code length {max_len} > 15");
        let table_bits = max_len.max(1);
        let codes = build_canonical_codes(lens);
        let mut lut = vec![0u16; 1usize << table_bits];
        for sym in 0..256usize {
            let l = lens[sym];
            if l == 0 {
                continue;
            }
            let shift = (table_bits - l) as usize;
            let base = (codes[sym] as usize) << shift;
            let count = 1usize << shift;
            let entry = ((l as u16) << 8) | (sym as u16);
            for k in 0..count {
                lut[base + k] = entry;
            }
        }
        Ok(Self { table_bits, lut })
    }

    #[inline(always)]
    pub fn decode_row(&self, stream: &[u8], start_bit: u32, out: &mut [u8]) {
        let tb = self.table_bits as u32;
        let mask = (1u64 << tb) - 1;
        let mut bit_pos = start_bit as usize;
        let n_bytes = stream.len();
        for slot in out.iter_mut() {
            let byte_idx = bit_pos >> 3;
            let bit_in_byte = bit_pos & 7;
            // Read up to 4 bytes big-endian safely
            let b0 = if byte_idx < n_bytes { stream[byte_idx] as u64 } else { 0 };
            let b1 = if byte_idx + 1 < n_bytes { stream[byte_idx + 1] as u64 } else { 0 };
            let b2 = if byte_idx + 2 < n_bytes { stream[byte_idx + 2] as u64 } else { 0 };
            let word = (b0 << 16) | (b1 << 8) | b2;
            let idx = ((word >> (24 - bit_in_byte as u32 - tb)) & mask) as usize;
            let entry = self.lut[idx];
            *slot = (entry & 0xFF) as u8;
            bit_pos += (entry >> 8) as usize;
        }
    }
}

struct BitWriter {
    buf: Vec<u8>,
    acc: u64,
    nbits: u32,
}
impl BitWriter {
    fn new(cap_bytes: usize) -> Self {
        Self { buf: Vec::with_capacity(cap_bytes), acc: 0, nbits: 0 }
    }
    #[inline(always)]
    fn write(&mut self, code: u32, len: u8) {
        self.acc = (self.acc << len) | (code as u64);
        self.nbits += len as u32;
        while self.nbits >= 8 {
            self.nbits -= 8;
            self.buf.push((self.acc >> self.nbits) as u8);
        }
    }
    fn total_bits(&self) -> u32 {
        (self.buf.len() as u32) * 8 + self.nbits
    }
    fn finish(mut self) -> Vec<u8> {
        if self.nbits > 0 {
            self.buf.push((self.acc << (8 - self.nbits)) as u8);
        }
        // Pad to 8-byte multiple for safe 32/64-bit GPU/CPU loads
        while self.buf.len() % 8 != 0 {
            self.buf.push(0);
        }
        self.buf
    }
}

// Encode packed MXFP4 bytes + UE8M0 scales into an MXF4H tensor payload.
pub fn encode_mxfp4_huff(
    rows: usize,
    cols: usize,
    packed_data: &[u8],
    scales: &[u8],
) -> Vec<u8> {
    let packed_cols = cols / 2;
    let scale_cols = cols / 32;
    let mut d_counts = [0u64; 256];
    let mut s_counts = [0u64; 256];
    for &b in packed_data {
        d_counts[b as usize] += 1;
    }
    for &b in scales {
        s_counts[b as usize] += 1;
    }
    let d_lens = build_code_lengths(&d_counts, MAX_DATA_BITS);
    let s_lens = build_code_lengths(&s_counts, MAX_SCALE_BITS);
    let d_codes = build_canonical_codes(&d_lens);
    let s_codes = build_canonical_codes(&s_lens);

    let mut d_writer = BitWriter::new(packed_data.len());
    let mut d_offs = Vec::with_capacity(rows + 1);
    for r in 0..rows {
        d_offs.push(d_writer.total_bits());
        let row = &packed_data[r * packed_cols..(r + 1) * packed_cols];
        for &b in row {
            d_writer.write(d_codes[b as usize], d_lens[b as usize]);
        }
    }
    d_offs.push(d_writer.total_bits());
    let d_stream = d_writer.finish();

    let mut s_writer = BitWriter::new(scales.len());
    let mut s_offs = Vec::with_capacity(rows + 1);
    for r in 0..rows {
        s_offs.push(s_writer.total_bits());
        let row = &scales[r * scale_cols..(r + 1) * scale_cols];
        for &b in row {
            s_writer.write(s_codes[b as usize], s_lens[b as usize]);
        }
    }
    s_offs.push(s_writer.total_bits());
    let s_stream = s_writer.finish();

    let total = 256 + 256 + (rows + 1) * 8 + 8 + d_stream.len() + s_stream.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&d_lens);
    out.extend_from_slice(&s_lens);
    for o in &d_offs {
        out.extend_from_slice(&o.to_le_bytes());
    }
    for o in &s_offs {
        out.extend_from_slice(&o.to_le_bytes());
    }
    out.extend_from_slice(&(d_stream.len() as u32).to_le_bytes());
    out.extend_from_slice(&(s_stream.len() as u32).to_le_bytes());
    out.extend_from_slice(&d_stream);
    out.extend_from_slice(&s_stream);
    out
}

// ---------- Loader (Mmap-backed `.mxf4h` shard + multi-shard model) ----------

#[derive(Debug, Clone)]
pub struct Mxf4hTensorMeta {
    pub encoding: String, // "raw" or "mxfp4_huff"
    pub dtype: String,    // "BF16", "F32", "MXFP4"
    pub shape: Vec<usize>,
    pub start: usize,
    pub end: usize,
}

pub struct Mxf4hShard {
    pub path: PathBuf,
    map: Mmap,
    pub tensors: BTreeMap<String, Mxf4hTensorMeta>,
}

impl Mxf4hShard {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path_buf = path.as_ref().to_path_buf();
        let file = File::open(&path_buf).with_context(|| format!("open {}", path_buf.display()))?;
        let map = unsafe { Mmap::map(&file)? };
        ensure!(map.len() >= 16 && &map[..8] == MAGIC, "not a valid MXF4H001 file");
        let hlen = u64::from_le_bytes(map[8..16].try_into()?) as usize;
        ensure!(16 + hlen <= map.len(), "MXF4H header runs past EOF");
        let header: Value = serde_json::from_slice(&map[16..16 + hlen])?;
        let base = 16 + hlen;
        let mut tensors = BTreeMap::new();
        for (name, v) in header.as_object().context("MXF4H header object")? {
            if name == "__metadata__" {
                continue;
            }
            let encoding = v["encoding"].as_str().context("encoding")?.to_string();
            let dtype = v["dtype"].as_str().context("dtype")?.to_string();
            let shape = v["shape"]
                .as_array()
                .context("shape")?
                .iter()
                .map(|d| d.as_u64().map(|x| x as usize).context("dim"))
                .collect::<Result<Vec<_>>>()?;
            let offs = v["data_offsets"].as_array().context("data_offsets")?;
            ensure!(offs.len() == 2, "data_offsets len");
            let start = base + offs[0].as_u64().context("start")? as usize;
            let end = base + offs[1].as_u64().context("end")? as usize;
            ensure!(start <= end && end <= map.len(), "{name}: invalid offsets");
            tensors.insert(name.clone(), Mxf4hTensorMeta { encoding, dtype, shape, start, end });
        }
        Ok(Self { path: path_buf, map, tensors })
    }

    pub fn raw_bytes(&self, name: &str) -> Result<(&Mxf4hTensorMeta, &[u8])> {
        let m = self.tensors.get(name).with_context(|| format!("missing tensor {name}"))?;
        Ok((m, &self.map[m.start..m.end]))
    }

    // Decode an `"mxfp4_huff"` tensor back to bit-exact packed MXFP4 bytes + UE8M0 scales.
    pub fn decode_mxfp4(&self, name: &str) -> Result<(Vec<u8>, Vec<u8>)> {
        let (meta, payload) = self.raw_bytes(name)?;
        ensure!(meta.encoding == "mxfp4_huff", "{name} is not mxfp4_huff");
        ensure!(meta.shape.len() == 2, "{name} expected 2D shape");
        let (rows, cols) = (meta.shape[0], meta.shape[1]);
        let packed_cols = cols / 2;
        let scale_cols = cols / 32;

        let hdr_fixed = 512 + (rows + 1) * 8 + 8;
        ensure!(payload.len() >= hdr_fixed, "{name}: truncated payload");
        let d_lens: &[u8; 256] = payload[0..256].try_into()?;
        let s_lens: &[u8; 256] = payload[256..512].try_into()?;
        let d_dec = HuffDecoder::from_lengths(d_lens)?;
        let s_dec = HuffDecoder::from_lengths(s_lens)?;

        let mut cur = 512;
        let mut d_offs = Vec::with_capacity(rows + 1);
        for _ in 0..=rows {
            d_offs.push(u32::from_le_bytes(payload[cur..cur + 4].try_into()?));
            cur += 4;
        }
        let mut s_offs = Vec::with_capacity(rows + 1);
        for _ in 0..=rows {
            s_offs.push(u32::from_le_bytes(payload[cur..cur + 4].try_into()?));
            cur += 4;
        }
        let d_len = u32::from_le_bytes(payload[cur..cur + 4].try_into()?) as usize;
        let s_len = u32::from_le_bytes(payload[cur + 4..cur + 8].try_into()?) as usize;
        cur += 8;
        ensure!(cur + d_len + s_len <= payload.len(), "{name}: truncated streams");
        let d_stream = &payload[cur..cur + d_len];
        let s_stream = &payload[cur + d_len..cur + d_len + s_len];

        let mut out_data = vec![0u8; rows * packed_cols];
        let mut out_scales = vec![0u8; rows * scale_cols];
        for r in 0..rows {
            d_dec.decode_row(d_stream, d_offs[r], &mut out_data[r * packed_cols..(r + 1) * packed_cols]);
            s_dec.decode_row(s_stream, s_offs[r], &mut out_scales[r * scale_cols..(r + 1) * scale_cols]);
        }
        Ok((out_data, out_scales))
    }

    pub fn describe(&self) {
        let mut n_huff = 0usize;
        let mut n_raw = 0usize;
        let mut huff_bytes = 0usize;
        let mut raw_bytes = 0usize;
        let mut uncompressed_mxfp4 = 0usize;
        for (name, m) in &self.tensors {
            let sz = m.end - m.start;
            if m.encoding == "mxfp4_huff" {
                n_huff += 1;
                huff_bytes += sz;
                let elems: usize = m.shape.iter().product();
                uncompressed_mxfp4 += elems / 2 + elems / 32;
            } else {
                n_raw += 1;
                raw_bytes += sz;
            }
            if n_huff + n_raw <= 10 {
                println!("  {name} {:?} {} ({} bytes)", m.shape, m.encoding, sz);
            }
        }
        println!(
            "MXF4H shard {}: {} mxfp4_huff ({:.2} MB vs {:.2} MB raw MXFP4 = {:.1}%), {} raw ({:.2} MB)",
            self.path.display(),
            n_huff,
            huff_bytes as f64 / 1e6,
            uncompressed_mxfp4 as f64 / 1e6,
            if uncompressed_mxfp4 > 0 { 100.0 * huff_bytes as f64 / uncompressed_mxfp4 as f64 } else { 0.0 },
            n_raw,
            raw_bytes as f64 / 1e6,
        );
    }
}

// Multi-shard model directory loader (reads `model.mxf4h.index.json` + lazy-mmaps shards).
pub struct Mxf4hModel {
    pub dir: PathBuf,
    pub weight_map: HashMap<String, String>,
    shards: HashMap<String, Mxf4hShard>,
}

impl Mxf4hModel {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        let idx_path = dir.join("model.mxf4h.index.json");
        let idx: Value = serde_json::from_str(&std::fs::read_to_string(&idx_path)?)?;
        let mut weight_map = HashMap::new();
        for (k, v) in idx["weight_map"].as_object().context("weight_map")? {
            weight_map.insert(k.clone(), v.as_str().context("shard name")?.to_string());
        }
        Ok(Self { dir, weight_map, shards: HashMap::new() })
    }

    pub fn shard_for(&mut self, tensor: &str) -> Result<&Mxf4hShard> {
        let sname = self
            .weight_map
            .get(tensor)
            .with_context(|| format!("tensor {tensor} not in index"))?
            .clone();
        if !self.shards.contains_key(&sname) {
            let s = Mxf4hShard::open(self.dir.join(&sname))?;
            self.shards.insert(sname.clone(), s);
        }
        Ok(&self.shards[&sname])
    }

    pub fn decode_mxfp4(&mut self, tensor: &str) -> Result<(Vec<u8>, Vec<u8>)> {
        self.shard_for(tensor)?.decode_mxfp4(tensor)
    }
}

// CUDA NVRTC kernel source for on-GPU row-parallel Huffman -> packed MXFP4 decompression.
// One thread per row decodes directly into device MXFP4 buffers (zero host roundtrip).
pub const CUDA_DECODE_MXF4H_SRC: &str = r#"
extern "C" __global__ void decode_mxf4h_rows(
    const unsigned char* __restrict__ stream,
    const unsigned int*  __restrict__ row_bit_offsets,
    const unsigned short* __restrict__ lut,
    unsigned char*       __restrict__ out,
    int rows,
    int out_cols,
    int table_bits,
    int stream_len
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    unsigned int bit_pos = row_bit_offsets[r];
    unsigned int mask = (1u << table_bits) - 1u;
    unsigned char* dst = out + (long long)r * out_cols;
    for (int c = 0; c < out_cols; ++c) {
        int bi = (int)(bit_pos >> 3);
        int sh = (int)(bit_pos & 7u);
        unsigned int b0 = (bi < stream_len)     ? (unsigned int)stream[bi]     : 0u;
        unsigned int b1 = (bi + 1 < stream_len) ? (unsigned int)stream[bi + 1] : 0u;
        unsigned int b2 = (bi + 2 < stream_len) ? (unsigned int)stream[bi + 2] : 0u;
        unsigned int word = (b0 << 16) | (b1 << 8) | b2;
        unsigned int idx = (word >> (24 - sh - table_bits)) & mask;
        unsigned short entry = lut[idx];
        dst[c] = (unsigned char)(entry & 0xFFu);
        bit_pos += (unsigned int)(entry >> 8);
    }
}
"#;

// ---------- Multi-threaded MXFP8 SafeTensors -> MXF4H Packer ----------

pub fn pack_safetensors_to_mxf4h(
    in_path: impl AsRef<Path>,
    out_path: impl AsRef<Path>,
    drop_vision: bool,
    verify_first: bool,
) -> Result<(usize, usize, Vec<String>)> {
    let in_path = in_path.as_ref();
    let out_path = out_path.as_ref();
    let file = File::open(in_path).with_context(|| format!("open {}", in_path.display()))?;
    let map = unsafe { Mmap::map(&file)? };
    ensure!(map.len() >= 8, "safetensors too short");
    let hlen = u64::from_le_bytes(map[..8].try_into()?) as usize;
    let header: Value = serde_json::from_slice(&map[8..8 + hlen])?;
    let base = 8 + hlen;

    struct StEntry {
        dtype: String,
        shape: Vec<usize>,
        start: usize,
        end: usize,
    }
    let mut entries: BTreeMap<String, StEntry> = BTreeMap::new();
    for (name, v) in header.as_object().context("st header")? {
        if name == "__metadata__" {
            continue;
        }
        if drop_vision && name.starts_with("model.visual.") {
            continue;
        }
        let dtype = v["dtype"].as_str().context("dtype")?.to_string();
        let shape = v["shape"]
            .as_array()
            .context("shape")?
            .iter()
            .map(|d| d.as_u64().map(|x| x as usize).context("dim"))
            .collect::<Result<Vec<_>>>()?;
        let offs = v["data_offsets"].as_array().context("data_offsets")?;
        let start = base + offs[0].as_u64().context("start")? as usize;
        let end = base + offs[1].as_u64().context("end")? as usize;
        entries.insert(name.clone(), StEntry { dtype, shape, start, end });
    }

    // Identify MXFP8 pairs: `X.weight` (F8_E4M3, 2D, cols%32==0) + `X.weight_scale_inv` (U8)
    let mut jobs: Vec<(String, bool)> = Vec::new(); // (name, is_mxfp8_pair)
    let mut consumed_scales = std::collections::HashSet::new();
    for (name, e) in &entries {
        if name.ends_with(".weight")
            && e.dtype == "F8_E4M3"
            && e.shape.len() == 2
            && e.shape[1] % 32 == 0
        {
            let sk = format!("{name}_scale_inv");
            if entries.contains_key(&sk) {
                consumed_scales.insert(sk);
                jobs.push((name.clone(), true));
                continue;
            }
        }
        if !name.ends_with(".weight_scale_inv") {
            jobs.push((name.clone(), false));
        }
    }
    // Keep any unconsumed scale tensors raw just in case
    for name in entries.keys() {
        if name.ends_with(".weight_scale_inv") && !consumed_scales.contains(name) {
            jobs.push((name.clone(), false));
        }
    }

    let fp8_lut = build_fp8_e4m3fn_lut();
    let ue8_lut = build_ue8m0_lut();
    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(16);

    struct EncodedTensor {
        name: String,
        encoding: &'static str,
        dtype: String,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    }

    let chunk_size = (jobs.len() + n_threads - 1) / n_threads.max(1);
    let results: Vec<Vec<EncodedTensor>> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for chunk in jobs.chunks(chunk_size.max(1)) {
            let entries_ref = &entries;
            let map_ref = &map;
            let fp8_ref = &fp8_lut;
            let ue8_ref = &ue8_lut;
            handles.push(scope.spawn(move || -> Result<Vec<EncodedTensor>> {
                let mut local = Vec::with_capacity(chunk.len());
                for (name, is_mxfp8) in chunk {
                    let e = &entries_ref[name];
                    if *is_mxfp8 {
                        let se = &entries_ref[&format!("{name}_scale_inv")];
                        let (rows, cols) = (e.shape[0], e.shape[1]);
                        let w_bytes = &map_ref[e.start..e.end];
                        let s_bytes = &map_ref[se.start..se.end];
                        let packed_cols = cols / 2;
                        let scale_cols = cols / 32;
                        let mut packed = vec![0u8; rows * packed_cols];
                        let mut scales = vec![0u8; rows * scale_cols];
                        for r in 0..rows {
                            quantize_mxfp8_row_to_mxfp4(
                                &w_bytes[r * cols..(r + 1) * cols],
                                &s_bytes[r * scale_cols..(r + 1) * scale_cols],
                                fp8_ref,
                                ue8_ref,
                                &mut packed[r * packed_cols..(r + 1) * packed_cols],
                                &mut scales[r * scale_cols..(r + 1) * scale_cols],
                            );
                        }
                        let payload = encode_mxfp4_huff(rows, cols, &packed, &scales);
                        if verify_first && local.is_empty() {
                            // Bit-exact self-check on first encoded tensor of each worker
                            let d_dec = HuffDecoder::from_lengths(payload[0..256].try_into()?)?;
                            let s_dec = HuffDecoder::from_lengths(payload[256..512].try_into()?)?;
                            let d_off0 = u32::from_le_bytes(payload[512..516].try_into()?);
                            let s_off0_pos = 512 + (rows + 1) * 4;
                            let s_off0 = u32::from_le_bytes(payload[s_off0_pos..s_off0_pos + 4].try_into()?);
                            let len_pos = 512 + (rows + 1) * 8;
                            let d_len = u32::from_le_bytes(payload[len_pos..len_pos + 4].try_into()?) as usize;
                            let s_len = u32::from_le_bytes(payload[len_pos + 4..len_pos + 8].try_into()?) as usize;
                            let d_stream = &payload[len_pos + 8..len_pos + 8 + d_len];
                            let s_stream = &payload[len_pos + 8 + d_len..len_pos + 8 + d_len + s_len];
                            let mut chk_d = vec![0u8; packed_cols];
                            let mut chk_s = vec![0u8; scale_cols];
                            d_dec.decode_row(d_stream, d_off0, &mut chk_d);
                            s_dec.decode_row(s_stream, s_off0, &mut chk_s);
                            ensure!(chk_d == packed[..packed_cols], "{name}: data bit-exact check failed");
                            ensure!(chk_s == scales[..scale_cols], "{name}: scale bit-exact check failed");
                        }
                        local.push(EncodedTensor {
                            name: name.clone(),
                            encoding: "mxfp4_huff",
                            dtype: "MXFP4".to_string(),
                            shape: e.shape.clone(),
                            bytes: payload,
                        });
                    } else {
                        local.push(EncodedTensor {
                            name: name.clone(),
                            encoding: "raw",
                            dtype: e.dtype.clone(),
                            shape: e.shape.clone(),
                            bytes: map_ref[e.start..e.end].to_vec(),
                        });
                    }
                }
                Ok(local)
            }));
        }
        handles.into_iter().map(|h| h.join().expect("worker panic")).collect::<Result<Vec<_>>>()
    })?;

    let mut flat: Vec<EncodedTensor> = results.into_iter().flatten().collect();
    flat.sort_by(|a, b| a.name.cmp(&b.name));

    let mut hdr_map = serde_json::Map::new();
    let mut off = 0usize;
    let mut names = Vec::with_capacity(flat.len());
    for t in &flat {
        let end = off + t.bytes.len();
        hdr_map.insert(
            t.name.clone(),
            json!({
                "encoding": t.encoding,
                "dtype": t.dtype,
                "shape": t.shape,
                "data_offsets": [off, end],
            }),
        );
        names.push(t.name.clone());
        off = end;
    }
    let mut hdr_bytes = serde_json::to_vec(&Value::Object(hdr_map))?;
    while (16 + hdr_bytes.len()) % 8 != 0 {
        hdr_bytes.push(b' ');
    }

    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp_path = out_path.with_extension("mxf4h.tmp");
    {
        let mut w = BufWriter::with_capacity(8 << 20, File::create(&tmp_path)?);
        w.write_all(MAGIC)?;
        w.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
        w.write_all(&hdr_bytes)?;
        for t in &flat {
            w.write_all(&t.bytes)?;
        }
        w.flush()?;
    }
    std::fs::rename(&tmp_path, out_path)?;
    let out_bytes = 16 + hdr_bytes.len() + off;
    Ok((map.len(), out_bytes, names))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_mxfp4_huff_bit_exact() {
        let rows = 32;
        let cols = 128;
        let mut packed = vec![0u8; rows * (cols / 2)];
        let mut scales = vec![0u8; rows * (cols / 32)];
        for (i, b) in packed.iter_mut().enumerate() {
            // Skewed distribution like real E2M1 weights
            let lo = (i % 5) as u8;
            let hi = ((i / 3) % 4) as u8;
            *b = lo | (hi << 4);
        }
        for (i, s) in scales.iter_mut().enumerate() {
            *s = if i % 10 == 0 { 114 } else { 113 };
        }
        let payload = encode_mxfp4_huff(rows, cols, &packed, &scales);
        let d_dec = HuffDecoder::from_lengths(payload[0..256].try_into().unwrap()).unwrap();
        let s_dec = HuffDecoder::from_lengths(payload[256..512].try_into().unwrap()).unwrap();
        let len_pos = 512 + (rows + 1) * 8;
        let d_len = u32::from_le_bytes(payload[len_pos..len_pos + 4].try_into().unwrap()) as usize;
        let s_len = u32::from_le_bytes(payload[len_pos + 4..len_pos + 8].try_into().unwrap()) as usize;
        let d_stream = &payload[len_pos + 8..len_pos + 8 + d_len];
        let s_stream = &payload[len_pos + 8 + d_len..len_pos + 8 + d_len + s_len];
        let mut out_d = vec![0u8; packed.len()];
        let mut out_s = vec![0u8; scales.len()];
        for r in 0..rows {
            let doff = u32::from_le_bytes(payload[512 + r * 4..516 + r * 4].try_into().unwrap());
            let soff = u32::from_le_bytes(payload[512 + (rows + 1) * 4 + r * 4..516 + (rows + 1) * 4 + r * 4].try_into().unwrap());
            d_dec.decode_row(d_stream, doff, &mut out_d[r * 64..(r + 1) * 64]);
            s_dec.decode_row(s_stream, soff, &mut out_s[r * 4..(r + 1) * 4]);
        }
        assert_eq!(out_d, packed);
        assert_eq!(out_s, scales);
        assert!(payload.len() < packed.len() + scales.len());
    }
}
