//! Two-stage greedy head. See head.cu for the method and the copy's layout.
use super::*;

const VOCAB: usize = 248320;
/// HEAD_GROUP in head.cu.
const GROUP: usize = 152;
/// NORM_CODE in head.cu.
const NORM_CODE: f32 = 5.;
/// Bytes of one Q8_0 row of the output matrix.
const Q8_ROW: usize = WIDTH / 32 * 34;

pub(super) struct FastHead {
    pub(super) graph: CudaGraph,
    _copy: CudaSlice<u8>,
    // A lower bound per row, the activation block norms, the best row.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) work: CudaSlice<f32>,
    // The number of listed rows, then the rows.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) list: CudaSlice<i32>,
}

// Eight Q8 blocks to one group of the 4-bit copy.
fn pack_group(blocks: &[u8; 8 * 34], group: &mut [u8; GROUP]) {
    for (b, block) in blocks.as_chunks::<34>().0.iter().enumerate() {
        let (scale, weights) = block.split_at(2);
        let mut dropped = 0f32;
        for t in 0..4 {
            let mut word = 0u32;
            for k in 0..4 {
                for (half, i) in [(0, 4 * t + k), (1, 16 + 4 * t + k)] {
                    word |= u32::from(weights[i] >> 4) << (16 * half + 4 * k);
                    dropped += (f32::from(weights[i] & 15) - 7.5).powi(2);
                }
            }
            group[b * 16 + t * 4..][..4].copy_from_slice(&word.to_le_bytes());
        }
        group[128 + 2 * b..][..2].copy_from_slice(scale);
        group[144 + b] = (NORM_CODE * dropped.sqrt()).ceil() as u8 + 1;
    }
}

fn pack(head: &[u8]) -> Vec<u8> {
    const ROWS: usize = 16384;
    let mut copy = vec![0u8; head.len() / Q8_ROW * 8 * GROUP];
    std::thread::scope(|scope| {
        let parts = head
            .chunks(ROWS * Q8_ROW)
            .zip(copy.chunks_mut(ROWS * 8 * GROUP));
        for (rows, out) in parts {
            scope.spawn(move || {
                let groups = out.as_chunks_mut::<GROUP>().0;
                for (blocks, group) in rows.as_chunks::<{ 8 * 34 }>().0.iter().zip(groups) {
                    pack_group(blocks, group);
                }
            });
        }
    });
    copy
}

impl FastHead {
    /// None when the option is off or the exact pass has no tiled matrix to read.
    pub(super) fn load(plan: &Plan, stream: &Arc<CudaStream>) -> Result<Option<Self>> {
        let key = "output.weight";
        if !plan.options.fast_head || !plan.packed(key) {
            return Ok(None);
        }
        let tensor = &plan.file.tensors[key];
        ensure!(tensor.len == VOCAB * Q8_ROW, "unexpected output matrix");
        let copy = stream.memcpy_stod(&pack(&plan.file.data[tensor.offset..][..tensor.len]))?;
        let work = stream.alloc_zeros::<f32>(VOCAB + WIDTH / 32 + 1)?;
        let list = stream.alloc_zeros::<i32>(1 + VOCAB)?;
        let graph = plan.record_fast_head(
            addr(&copy, stream),
            addr(&work, stream),
            addr(&list, stream),
        )?;
        eprintln!("Two-stage greedy head: {} MiB copy", copy.len() >> 20);
        Ok(Some(Self {
            graph,
            _copy: copy,
            work,
            list,
        }))
    }
    /// Rows the last launch rescored with the full weights.
    #[cfg(test)]
    pub(super) fn listed(&self, stream: &Arc<CudaStream>) -> Result<usize> {
        let count = stream.memcpy_dtov(&self.list.slice(..1))?;
        stream.synchronize()?;
        Ok(count[0] as usize)
    }
}

impl Plan<'_> {
    fn record_fast_head(&self, copy: u64, work: u64, list: u64) -> Result<CudaGraph> {
        let s = |n| self.slot(n);
        let (floor, norm) = (work, work + 4 * VOCAB as u64);
        let top = norm + 4 * (WIDTH / 32) as u64;
        let (count, rows) = (list, list + 4);
        let weights = self.w("output.weight");
        self.capture(|| {
            self.mixer("output_hc", true)?;
            self.ensure_quant(s(4), WIDTH)?;
            self.launch_raw("head_norms", 8, 1, 256, &[s(4), self.qd, norm])?;
            let coarse = [copy, self.qx, self.qd, norm, self.logits, floor, count];
            self.launch_raw("head_coarse", (VOCAB / 4) as u32, 1, 128, &coarse)?;
            self.run("best", 256, 256, &[floor, s(8), 0])?;
            self.run("best", 1, 256, &[floor, s(8), top])?;
            let pick = [self.logits, floor, top, count, rows];
            self.launch_raw("head_pick", (VOCAB / 256) as u32, 1, 256, &pick)?;
            let exact = [weights, self.qx, self.qd, count, rows, self.logits];
            self.launch_raw("head_exact", (VOCAB / 4) as u32, 1, 128, &exact)?;
            self.run("best", 256, 256, &[self.logits, s(8), 0])?;
            self.run("best", 1, 256, &[self.logits, s(8), s(9)])
        })
    }
}
