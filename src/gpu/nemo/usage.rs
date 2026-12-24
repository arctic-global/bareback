// Expert placement from real use: the router counts its picks on the GPU, the
// counts are saved beside the model, and the next load puts the most-picked
// experts of each layer in VRAM.
use super::*;
use std::path::{Path, PathBuf};

// Tokens between saves of the pick counts.
const SAVE_EVERY: usize = 512;

pub(super) struct Usage {
    path: PathBuf,
    // Device counters [layer][expert] as u32.
    counts: u64,
    layers: usize,
    unsaved: usize,
}

// Where an expert of each layer is stored, and the counters the router bumps.
pub(super) struct Placement {
    pub split: usize,
    // Device tables [layer][expert] as u32: the expert's slot, VRAM below split.
    pub slots: u64,
    pub counts: u64,
}

impl Placement {
    pub fn layer(&self, i: usize) -> (u64, u64) {
        let at = (i * EXPERTS * 4) as u64;
        (self.slots + at, self.counts + at)
    }
}

pub(super) fn counts_path(model: &Path) -> PathBuf {
    let mut p = model.as_os_str().to_owned();
    p.push(".experts");
    PathBuf::from(p)
}

// Saved counts, or zeros when there are none for this layout.
pub(super) fn read_counts(path: &Path, layers: usize) -> Vec<u32> {
    match std::fs::read(path) {
        Ok(b) if b.len() == layers * EXPERTS * 4 => b
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect(),
        _ => vec![0; layers * EXPERTS],
    }
}

// Experts of one layer, most picked first; ties keep the lower id first.
pub(super) fn order(counts: &[u32]) -> Vec<usize> {
    let mut ids: Vec<usize> = (0..counts.len()).collect();
    ids.sort_by_key(|&e| std::cmp::Reverse(counts[e]));
    ids
}

// slots[e] = position of expert e in its layer's order.
pub(super) fn slots(orders: &[Vec<usize>]) -> Vec<u32> {
    let mut out = vec![0; orders.len() * EXPERTS];
    for (layer, order) in out.chunks_mut(EXPERTS).zip(orders) {
        for (slot, &e) in order.iter().enumerate() {
            layer[e] = slot as u32;
        }
    }
    out
}

// Share of the recorded picks that land on experts kept in RAM.
pub(super) fn ram_share(counts: &[u32], orders: &[Vec<usize>], split: usize) -> Option<f64> {
    let total: u64 = counts.iter().map(|&c| u64::from(c)).sum();
    let in_ram: u64 = counts
        .chunks(EXPERTS)
        .zip(orders)
        .flat_map(|(c, o)| o[split..].iter().map(|&e| u64::from(c[e])))
        .sum();
    (total > 0).then(|| in_ram as f64 / total as f64)
}

impl Usage {
    pub fn new(path: PathBuf, counts: u64, layers: usize) -> Self {
        Self {
            path,
            counts,
            layers,
            unsaved: 0,
        }
    }
    // Keeps test runs out of the counts of real use.
    #[cfg(test)]
    pub fn save_to(&mut self, path: PathBuf) {
        self.path = path;
    }
}

// Tokens between dynamic VRAM/RAM expert swap checks.
const SWAP_EVERY: usize = 512;
const MAX_SWAPS_PER_LAYER: usize = 1;

impl Nemo {
    pub(super) fn note_token(&mut self) {
        self.usage.unsaved += 1;
        if let Some(sw) = &mut self.swap {
            sw.since_swap += 1;
        }
        if self.usage.unsaved < SAVE_EVERY {
            return;
        }
        self.usage.unsaved = 0;
        if let Err(e) = self.save_usage() {
            eprintln!("NemoChonk: could not save expert use: {e:#}");
        }
    }

    // Only swap experts between requests (never mid-prefill or mid-decode).
    pub(super) fn maybe_swap_between_requests(&mut self) {
        let due = self.swap.as_ref().is_some_and(|sw| sw.since_swap >= SWAP_EVERY);
        if due {
            if let Some(sw) = &mut self.swap {
                sw.since_swap = 0;
            }
            if let Err(e) = self.maybe_swap_experts() {
                eprintln!("NemoChonk: expert swap error: {e:#}");
            }
        }
    }

    pub(super) fn maybe_swap_experts(&mut self) -> Result<()> {
        if self.swap.is_none() || self.split == 0 || self.split >= EXPERTS {
            return Ok(());
        }
        let mut counts = vec![0u32; self.usage.layers * EXPERTS];
        unsafe {
            cudarc::driver::result::memcpy_dtoh_async(
                &mut counts,
                self.usage.counts,
                self.stream.cu_stream(),
            )
        }?;
        self.stream.synchronize()?;

        let split = self.split;
        let sw = self.swap.as_mut().unwrap();
        for i in 0..counts.len() {
            let delta = counts[i].saturating_sub(sw.last_counts[i]) as f32;
            sw.last_counts[i] = counts[i];
            sw.heat[i] = sw.heat[i] * 0.85 + delta;
        }

        let mut total_swaps = 0usize;
        for (l, meta_opt) in sw.layers.iter().enumerate() {
            let Some(meta) = meta_opt else {
                continue;
            };
            let base = l * EXPERTS;
            for _ in 0..MAX_SWAPS_PER_LAYER {
                // Find coldest VRAM slot and hottest RAM slot.
                let (mut cold_slot, mut cold_heat) = (0usize, f32::INFINITY);
                for sl in 0..split {
                    let e = sw.slot_owner[base + sl];
                    let h = sw.heat[base + e];
                    if h < cold_heat {
                        cold_heat = h;
                        cold_slot = sl;
                    }
                }
                let (mut hot_slot, mut hot_heat) = (split, -1.0f32);
                for sl in split..EXPERTS {
                    let e = sw.slot_owner[base + sl];
                    let h = sw.heat[base + e];
                    if h > hot_heat {
                        hot_heat = h;
                        hot_slot = sl;
                    }
                }
                if hot_heat <= cold_heat * 2.0 + 16.0 {
                    break;
                }
                let hot_e = sw.slot_owner[base + hot_slot];
                let cold_e = sw.slot_owner[base + cold_slot];
                unsafe {
                    let err = cudarc::driver::sys::cuMemcpyHtoDAsync_v2(
                        meta.up_gpu + (cold_slot * meta.up_bytes) as u64,
                        meta.up_file.add(hot_e * meta.up_bytes).cast(),
                        meta.up_bytes,
                        self.stream.cu_stream(),
                    );
                    ensure!(
                        err == cudarc::driver::sys::CUresult::CUDA_SUCCESS,
                        "swap up HtoD: {err:?}"
                    );
                    let err = cudarc::driver::sys::cuMemcpyHtoDAsync_v2(
                        meta.down_gpu + (cold_slot * meta.down_bytes) as u64,
                        meta.down_file.add(hot_e * meta.down_bytes).cast(),
                        meta.down_bytes,
                        self.stream.cu_stream(),
                    );
                    ensure!(
                        err == cudarc::driver::sys::CUresult::CUDA_SUCCESS,
                        "swap down HtoD: {err:?}"
                    );
                    if !meta.up_pin.is_null() {
                        std::ptr::copy_nonoverlapping(
                            meta.up_file.add(cold_e * meta.up_bytes),
                            meta.up_pin.add((hot_slot - split) * meta.up_bytes),
                            meta.up_bytes,
                        );
                        std::ptr::copy_nonoverlapping(
                            meta.down_file.add(cold_e * meta.down_bytes),
                            meta.down_pin.add((hot_slot - split) * meta.down_bytes),
                            meta.down_bytes,
                        );
                    } else if !meta.mmap_stage.is_null() {
                        (*meta.mmap_stage).order[hot_slot - split] = cold_e;
                    }
                }
                sw.slot_owner[base + cold_slot] = hot_e;
                sw.slot_owner[base + hot_slot] = cold_e;
                sw.slots_host[base + hot_e] = cold_slot as u32;
                sw.slots_host[base + cold_e] = hot_slot as u32;
                total_swaps += 1;
            }
        }
        if total_swaps > 0 {
            unsafe {
                let err = cudarc::driver::sys::cuMemcpyHtoDAsync_v2(
                    sw.slots_dev,
                    sw.slots_host.as_ptr().cast(),
                    sw.slots_host.len() * 4,
                    self.stream.cu_stream(),
                );
                ensure!(
                    err == cudarc::driver::sys::CUresult::CUDA_SUCCESS,
                    "swap slots HtoD: {err:?}"
                );
            }
            self.stream.synchronize()?;
            eprintln!("NemoChonk: dynamically swapped {total_swaps} hot experts into VRAM");
        }
        Ok(())
    }

    fn save_usage(&self) -> Result<()> {
        let mut counts = vec![0u32; self.usage.layers * EXPERTS];
        unsafe {
            cudarc::driver::result::memcpy_dtoh_async(
                &mut counts,
                self.usage.counts,
                self.stream.cu_stream(),
            )
        }?;
        self.stream.synchronize()?;
        let bytes: Vec<u8> = counts.iter().flat_map(|c| c.to_le_bytes()).collect();
        let tmp = self.usage.path.with_extension("experts.tmp");
        std::fs::write(&tmp, bytes)?;
        std::fs::rename(&tmp, &self.usage.path)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn most_picked_experts_come_first() {
        let mut counts = vec![0u32; 2 * EXPERTS];
        counts[7] = 5;
        counts[3] = 5;
        counts[EXPERTS + 511] = 1;
        let orders: Vec<_> = counts.chunks(EXPERTS).map(order).collect();
        assert_eq!(orders[0][..3], [3, 7, 0]);
        assert_eq!(orders[1][..2], [511, 0]);
        let slots = slots(&orders);
        assert_eq!((slots[3], slots[7], slots[0]), (0, 1, 2));
        assert_eq!(slots[EXPERTS + 511], 0);
        // Layer 0 keeps experts 3 and 7 in VRAM; layer 1's single pick is too.
        assert_eq!(ram_share(&counts, &orders, 2), Some(0.0));
        assert_eq!(ram_share(&counts, &orders, 1), Some(5.0 / 11.0));
    }
}
