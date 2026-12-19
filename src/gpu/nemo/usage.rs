// Expert placement from real use: the router counts its picks on the GPU, the
// counts are saved beside the model, and the next load puts the most-picked
// experts of each layer in VRAM.
use super::*;
use std::path::{Path, PathBuf};

// Tokens between saves of the pick counts.
const SAVE_EVERY: usize = 2048;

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

impl Nemo {
    pub(super) fn note_token(&mut self) {
        self.usage.unsaved += 1;
        if self.usage.unsaved < SAVE_EVERY {
            return;
        }
        self.usage.unsaved = 0;
        if let Err(e) = self.save_usage() {
            eprintln!("NemoChonk: could not save expert use: {e:#}");
        }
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
