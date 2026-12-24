use crate::{gpu::Verification, model::Model};
use anyhow::Result;
use std::{
    path::{Path, PathBuf},
    sync::{OnceLock, RwLock},
    time::Instant,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    None,
    Auto,
    Hybrid,
    Ngram,
    Dflash,
    Mtp,
}
impl std::str::FromStr for Mode {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        Ok(match s {
            "none" => Self::None,
            "auto" => Self::Auto,
            "hybrid" => Self::Hybrid,
            "ngram-mod" => Self::Ngram,
            "draft-dflash2" | "dflash2" => Self::Dflash,
            "draft-mtp" | "mtp" => Self::Mtp,
            _ => {
                anyhow::bail!("expected auto, hybrid, none, ngram-mod, draft-mtp or draft-dflash2")
            }
        })
    }
}

// Persistent on-disk n-gram bank (orders 6 and 4 -> 8-token continuation)
// shared across requests and sessions so cold prompts get instant n-gram hits.
const DISK_MAGIC: &[u8; 8] = b"BBNG0001";
const DISK_SLOTS: usize = 1 << 18; // 262,144 entries (~12 MiB on disk)
const DISK_ENTRY_BYTES: usize = 48; // key(8) + hits(4) + len(4) + next(32)

#[derive(Clone, Copy)]
struct DiskEntry {
    key: u64,
    hits: u32,
    len: u32,
    next: [u32; 8],
}

impl Default for DiskEntry {
    fn default() -> Self {
        Self {
            key: 0,
            hits: 0,
            len: 0,
            next: [0; 8],
        }
    }
}

struct DiskNgram {
    path: PathBuf,
    table: Vec<DiskEntry>,
    dirty: usize,
}

static DISK_NGRAM: OnceLock<RwLock<Option<DiskNgram>>> = OnceLock::new();

fn disk_hash64(slice: &[u32]) -> u64 {
    let mut h = 0xcbf29ce484222325u64 ^ ((slice.len() as u64).wrapping_mul(0x9e3779b97f4a7c15));
    for &t in slice {
        h = (h ^ u64::from(t)).wrapping_mul(0x100000001b3);
    }
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58476d1ce4e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d049bb133111eb);
    h ^= h >> 31;
    if h == 0 { 1 } else { h }
}

impl DiskNgram {
    fn load(path: PathBuf) -> Self {
        let mut table = vec![DiskEntry::default(); DISK_SLOTS];
        let expected = 8 + DISK_SLOTS * DISK_ENTRY_BYTES;
        if let Ok(bytes) = std::fs::read(&path) {
            if bytes.len() == expected && &bytes[..8] == DISK_MAGIC {
                let mut populated = 0usize;
                for (i, chunk) in bytes[8..].chunks_exact(DISK_ENTRY_BYTES).enumerate() {
                    let key = u64::from_le_bytes(chunk[0..8].try_into().unwrap());
                    if key != 0 {
                        let hits = u32::from_le_bytes(chunk[8..12].try_into().unwrap());
                        let len = u32::from_le_bytes(chunk[12..16].try_into().unwrap()).min(8);
                        let mut next = [0u32; 8];
                        for j in 0..8 {
                            next[j] = u32::from_le_bytes(chunk[16 + j * 4..20 + j * 4].try_into().unwrap());
                        }
                        table[i] = DiskEntry { key, hits, len, next };
                        populated += 1;
                    }
                }
                eprintln!(
                    "N-gram disk cache: loaded {populated} entries from {}",
                    path.display()
                );
            }
        }
        Self {
            path,
            table,
            dirty: 0,
        }
    }

    fn save(&mut self) -> Result<()> {
        let mut out = Vec::with_capacity(8 + DISK_SLOTS * DISK_ENTRY_BYTES);
        out.extend_from_slice(DISK_MAGIC);
        for e in &self.table {
            out.extend_from_slice(&e.key.to_le_bytes());
            out.extend_from_slice(&e.hits.to_le_bytes());
            out.extend_from_slice(&e.len.to_le_bytes());
            for &t in &e.next {
                out.extend_from_slice(&t.to_le_bytes());
            }
        }
        let mut tmp = self.path.as_os_str().to_owned();
        tmp.push(".tmp");
        let tmp = PathBuf::from(tmp);
        std::fs::write(&tmp, out)?;
        std::fs::rename(&tmp, &self.path)?;
        self.dirty = 0;
        Ok(())
    }

    fn insert(&mut self, ctx: &[u32], cont: &[u32]) {
        if cont.len() < 2 {
            return;
        }
        let key = disk_hash64(ctx);
        let slot = (key as usize) & (DISK_SLOTS - 1);
        let e = &mut self.table[slot];
        let n = cont.len().min(8);
        if e.key == key && e.next[0] == cont[0] && e.next[1] == cont[1] {
            e.hits = e.hits.saturating_add(1);
            if n as u32 > e.len {
                e.len = n as u32;
                e.next[..n].copy_from_slice(&cont[..n]);
            }
            self.dirty += 1;
        } else if e.key == 0 || e.hits <= 2 {
            let mut next = [0u32; 8];
            next[..n].copy_from_slice(&cont[..n]);
            *e = DiskEntry {
                key,
                hits: 1,
                len: n as u32,
                next,
            };
            self.dirty += 1;
        } else {
            // Decay stale entry slowly so new patterns can eventually replace old ones.
            e.hits = e.hits.saturating_sub(1);
        }
    }

    fn ingest(&mut self, seq: &[u32]) {
        for i in 4..seq.len() {
            let cont = &seq[i..seq.len().min(i + 8)];
            if cont.len() < 2 {
                break;
            }
            if i >= 6 {
                self.insert(&seq[i - 6..i], cont);
            }
            self.insert(&seq[i - 4..i], cont);
        }
    }

    fn lookup<const L: usize>(&self, seq: &[u32], anchor: u32, min_order: usize) -> Option<[u32; L]> {
        let len = seq.len();
        if len < 4 || seq.last() != Some(&anchor) {
            return None;
        }
        for &k in &[6usize, 4] {
            if k < min_order || len < k {
                continue;
            }
            let key = disk_hash64(&seq[len - k..len]);
            let e = self.table[(key as usize) & (DISK_SLOTS - 1)];
            if e.key == key && e.len >= 2 {
                let mut b = [anchor; L];
                let take = (e.len as usize).min(L - 1);
                for j in 0..take {
                    b[1 + j] = e.next[j];
                }
                return Some(b);
            }
        }
        None
    }
}

pub fn init_disk_ngram(model_path: &Path) {
    if std::env::var("BAREBACK_NGRAM_DISK").as_deref() == Ok("0") {
        return;
    }
    let mut p = model_path.as_os_str().to_owned();
    p.push(".ngram");
    let bank = DiskNgram::load(PathBuf::from(p));
    let lock = DISK_NGRAM.get_or_init(|| RwLock::new(None));
    if let Ok(mut g) = lock.write() {
        *g = Some(bank);
    }
}

fn lookup_disk_ngram<const L: usize>(seq: &[u32], anchor: u32, min_order: usize) -> Option<[u32; L]> {
    let lock = DISK_NGRAM.get()?;
    let g = lock.read().ok()?;
    g.as_ref()?.lookup::<L>(seq, anchor, min_order)
}

fn record_disk_ngram(seq: &[u32], prompt_len: usize) {
    let start = prompt_len.saturating_sub(256);
    if seq.len().saturating_sub(start) < 8 {
        return;
    }
    let slice = seq[start..].to_vec();
    std::thread::spawn(move || {
        let Some(lock) = DISK_NGRAM.get() else {
            return;
        };
        if let Ok(mut g) = lock.write() {
            if let Some(bank) = g.as_mut() {
                bank.ingest(&slice);
                if bank.dirty >= 64 {
                    if let Err(e) = bank.save() {
                        eprintln!("N-gram disk cache save failed: {e:#}");
                    }
                }
            }
        }
    });
}

// Multi-order exact suffix history index (orders 12, 6, and 4) backed by the
// request's full token sequence. Supports both 8-token and 32-token blocks.
const SLOTS: usize = 1 << 17;
struct Ngram {
    seq: Vec<u32>,
    prompt_len: usize,
    idx12: Vec<u32>,
    idx6: Vec<u32>,
    idx4: Vec<u32>,
}
impl Ngram {
    fn new(prompt: &[u32]) -> Self {
        let mut n = Self {
            seq: Vec::with_capacity(prompt.len() + 1024),
            prompt_len: prompt.len(),
            idx12: vec![u32::MAX; SLOTS],
            idx6: vec![u32::MAX; SLOTS],
            idx4: vec![u32::MAX; SLOTS],
        };
        for &id in prompt {
            n.push(id);
        }
        n
    }
    fn hash(slice: &[u32]) -> usize {
        slice.iter().fold(0xcbf29ce484222325u64, |h, &t| {
            (h ^ u64::from(t)).wrapping_mul(0x100000001b3)
        }) as usize
            & (SLOTS - 1)
    }
    fn push(&mut self, id: u32) {
        let m = self.seq.len();
        if m >= 12 {
            self.idx12[Self::hash(&self.seq[m - 12..m])] = m as u32;
        }
        if m >= 6 {
            self.idx6[Self::hash(&self.seq[m - 6..m])] = m as u32;
        }
        if m >= 4 {
            self.idx4[Self::hash(&self.seq[m - 4..m])] = m as u32;
        }
        self.seq.push(id);
    }
    fn lookup_order<const L: usize>(&self, anchor: u32, k: usize) -> Option<[u32; L]> {
        let len = self.seq.len();
        if len < k || self.seq.last() != Some(&anchor) {
            return None;
        }
        let suffix = &self.seq[len - k..len];
        let table = match k {
            12 => &self.idx12,
            6 => &self.idx6,
            _ => &self.idx4,
        };
        let m = table[Self::hash(suffix)] as usize;
        if m < k || m >= len || &self.seq[m - k..m] != suffix {
            return None;
        }
        let period = len - m;
        let mut b = [anchor; L];
        for step in 0..(L - 1) {
            b[1 + step] = if m + step < len {
                self.seq[m + step]
            } else {
                b[1 + step - period]
            };
        }
        Some(b)
    }
    fn propose<const L: usize>(&self, anchor: u32, min_order: usize) -> Option<[u32; L]> {
        for &k in &[12usize, 6, 4] {
            if k >= min_order {
                if let Some(b) = self.lookup_order::<L>(anchor, k) {
                    return Some(b);
                }
            }
        }
        if min_order <= 6 {
            if let Some(b) = lookup_disk_ngram::<L>(&self.seq, anchor, min_order) {
                return Some(b);
            }
        }
        None
    }
}

// Ways of producing a token, indexing the measured cost of each.
const STEP: usize = 0;
const NGRAM: usize = 1;
const DRAFT: usize = 2;
const NATIVE: usize = 3;
const METHODS: usize = 4;
// Speculation runs unjudged for this many blocks, then must beat single steps.
const TRIAL_BLOCKS: usize = 6;
// Single steps timed before a method is judged against them.
const BASELINE_STEPS: usize = 4;
// Single steps between retries of a method that stopped paying.
const PROBE_STEPS: usize = 12;

// How a model's drafter compares with single steps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DraftCost {
    // Tokens per block at which drafting pays, before single steps are timed.
    pub breakeven: f64,
    // Take single steps for a while after a sampled block misses.
    pub pause_on_miss: bool,
    // Fixed verification width when drafting and checking narrower blocks saves nothing.
    pub fixed_width: Option<usize>,
}
impl Default for DraftCost {
    fn default() -> Self {
        Self {
            breakeven: 2.5,
            pause_on_miss: true,
            fixed_width: None,
        }
    }
}

// A complete block is evidence that a wider one may pay. Cut the
// width only after two early rejections, so one unusual token cannot
// immediately switch a predictable sequence to short blocks.
#[derive(Clone, Copy)]
struct Window {
    width: usize,
    misses: u8,
}
impl Window {
    fn new(width: usize) -> Self {
        Self { width, misses: 0 }
    }
    fn update(&mut self, len: usize, accepted: usize, max: usize) {
        if accepted + 1 == len {
            self.width = (len * 2).min(max).max(self.width);
            self.misses = 0;
        } else if accepted < len / 4 || accepted == 0 {
            self.misses += 1;
            if self.misses >= 2 {
                self.width = (len / 2).max(2);
                self.misses = 0;
            }
        } else {
            self.misses = 0;
        }
    }
    fn fit(self, remaining: usize) -> usize {
        1usize << self.width.min(remaining).max(1).ilog2()
    }
}

pub struct Decoder {
    adaptive: bool,
    ng_window: Window,
    df_window: Window,
    mt_window: Window,
    mt_hits: usize,
    mt_blocks: usize,
    mt_proposed: usize,
    widths: [usize; 5],
    df_proposed: usize,
    mode: Mode,
    ngram: Option<Ngram>,
    pending: Option<(Verification, Mode)>,
    // Row of a shared pass that holds this request's logits, and the most
    // likely token there. Set while the request runs as a parallel stream.
    pub shared: Option<(usize, u32)>,
    greedy: bool,
    pub unconstrained: bool,
    pub tool_text: bool,
    pub block_sampling: Option<(f32, f32, usize)>,
    pub thinking_until: Option<u32>,
    pub draft_cost: DraftCost,
    draft_pause: usize,
    steps: usize,
    confident: usize,
    ranks: Vec<Vec<(usize, f32)>>,
    ng_proposed: usize,
    ng_blocks: usize,
    df_blocks: usize,
    ng_hits: usize,
    df_hits: usize,
    clock: Option<Instant>,
    block_seconds: f64,
    seconds: [f64; METHODS],
    emitted: [usize; METHODS],
    since_probe: [usize; METHODS],
    recent: [f64; METHODS],
}
impl Decoder {
    pub fn new(mode: Mode, prompt: &[u32], greedy: bool) -> Self {
        Self {
            mode,
            adaptive: std::env::var("BAREBACK_ADAPTIVE").as_deref() != Ok("0"),
            ng_window: Window::new(16),
            df_window: Window::new(if greedy { 8 } else { 4 }),
            widths: [0; 5],
            df_proposed: 0,
            mt_window: Window::new(4),
            mt_hits: 0,
            mt_blocks: 0,
            mt_proposed: 0,
            ngram: matches!(mode, Mode::Auto | Mode::Hybrid | Mode::Ngram)
                .then(|| Ngram::new(prompt)),
            pending: None,
            shared: None,
            greedy,
            unconstrained: false,
            tool_text: false,
            block_sampling: None,
            thinking_until: None,
            draft_cost: DraftCost::default(),
            draft_pause: 0,
            steps: 0,
            confident: 0,
            ranks: Vec::new(),
            ng_proposed: 0,
            ng_blocks: 0,
            df_blocks: 0,
            ng_hits: 0,
            df_hits: 0,
            clock: None,
            block_seconds: 0.,
            seconds: [0.; METHODS],
            emitted: [0; METHODS],
            since_probe: [0; METHODS],
            recent: [0.; METHODS],
        }
    }
    pub fn sampled(
        &mut self,
        model: &mut impl Model,
        rng: &fastrand::Rng,
        temp: f32,
        p: f32,
        k: usize,
        tok: &crate::tokenizer::Tokenizer,
    ) -> Result<Option<u32>> {
        if !self.greedy {
            if let Some((v, _)) = &mut self.pending {
                if !self.unconstrained
                    && self.thinking_until.is_none_or(|end| v.predicts(end))
                    && !(self.tool_text && v.plain_predictions(tok))
                {
                    return Ok(None);
                }
                if let Some((id, confidence)) = model.sample_verify(v, rng, temp, p, k)? {
                    self.observe(confidence);
                    return Ok(Some(id));
                }
            }
        }
        Ok(None)
    }
    pub fn candidates(
        &mut self,
        model: &mut impl Model,
        mask: Option<&[u32]>,
        k: usize,
    ) -> Result<Vec<(usize, f32)>> {
        if let Some((row, _)) = self.shared {
            return model.candidates(Some(row), mask, k);
        }
        if let Some((v, _)) = &self.pending {
            if mask.is_none() && k <= model.max_gpu_k() && !self.greedy {
                if self.ranks.is_empty() {
                    self.ranks = model.rank_block(v.len, k)?;
                }
                return Ok(std::mem::take(&mut self.ranks[v.row]));
            }
        }
        model.candidates(self.row(), mask, k)
    }
    pub fn row(&self) -> Option<usize> {
        self.pending.as_ref().map(|(v, _)| v.row)
    }
    pub fn greedy(&self, model: &impl Model) -> Result<u32> {
        match (self.shared, &self.pending) {
            (Some((_, best)), _) => Ok(best),
            (None, Some((v, _))) => v.greedy(),
            (None, None) => model.greedy(),
        }
    }
    pub fn observe(&mut self, probability: f32) {
        self.confident = if probability >= 0.8 {
            self.confident + 1
        } else {
            0
        };
    }
    fn rate(&self, kind: usize) -> f64 {
        self.emitted[kind] as f64 / self.seconds[kind].max(1e-9)
    }
    // Whether a speculative method emits tokens at least as fast as single
    // steps. After its trial it waits for enough single steps to compare.
    fn pays(&self, kind: usize) -> bool {
        let (blocks, breakeven) = if kind == DRAFT {
            (self.df_blocks, self.draft_cost.breakeven)
        } else {
            (self.ng_blocks, DraftCost::default().breakeven)
        };
        blocks < TRIAL_BLOCKS
            || (self.adaptive
                && self.emitted[STEP] < BASELINE_STEPS
                && self.emitted[kind] as f64 >= breakeven * blocks as f64)
            || (self.emitted[STEP] >= BASELINE_STEPS && self.recent[kind] >= self.recent[STEP])
    }
    fn allowed(&self, kind: usize) -> bool {
        self.pays(kind) || self.since_probe[kind] >= PROBE_STEPS
    }
    // A successful n-gram block must not postpone a pending draft retry.
    fn begin(&mut self, kind: usize) {
        if self.mode == Mode::Hybrid {
            self.since_probe[NATIVE] += 1;
            self.since_probe[DRAFT] += 1;
        }
        self.since_probe[kind] = 0;
        if kind == NATIVE {
            self.mt_blocks += 1;
        } else if kind == DRAFT {
            self.df_blocks += 1;
        } else {
            self.ng_blocks += 1;
        }
    }
    // Charge the time since the previous token to whatever produced this one.
    fn charge(&mut self) {
        let now = Instant::now();
        if let Some(last) = self.clock.replace(now) {
            let kind = match self.pending {
                Some((_, Mode::Ngram)) => NGRAM,
                Some((_, Mode::Mtp)) => NATIVE,
                Some(_) => DRAFT,
                None => STEP,
            };
            let dt = (now - last).as_secs_f64();
            self.seconds[kind] += dt;
            // Only the first row of a verification incurs GPU time. Estimate
            // throughput once the entire accepted prefix is known.
            if self.pending.is_none() {
                self.update_rate(STEP, 1, dt);
            } else if self.row() == Some(0) {
                self.block_seconds = dt;
            } else {
                self.block_seconds += dt;
            }
            self.emitted[kind] += 1;
        }
    }
    pub fn finish(&mut self) {
        self.charge();
        if let Some(n) = &self.ngram {
            record_disk_ngram(&n.seq, n.prompt_len);
        }
    }
    fn update_rate(&mut self, kind: usize, n: usize, dt: f64) {
        let speed = n as f64 / dt.max(1e-6);
        let old = self.recent[kind];
        self.recent[kind] = if old == 0. {
            speed
        } else {
            0.75 * old + 0.25 * speed
        };
    }
    // Decide once per verified prefix. A long exact match is cheaper than
    // either neural draft. Try the other draft on weak stretches, and
    // occasionally retry it when a different part of the answer starts.
    fn hybrid_choice(&self, can_flash: bool) -> Mode {
        if !can_flash {
            return Mode::Mtp;
        }
        let df = self.recent[DRAFT];
        let mtp = self.recent[NATIVE];
        let weak = self.draft_pause != 0 && self.confident < 2;
        if self.df_blocks == 0 {
            return Mode::Dflash;
        }
        if self.mt_blocks == 0 {
            // A single miss in a fast eight-row window is a poor reason to
            // pay for three serial MTP projections. Probe on sustained misses.
            let low_yield = self.emitted[DRAFT] * 2 < 5 * self.df_blocks;
            let stalled =
                self.df_blocks >= 2 && weak && (low_yield || df < 0.75 * self.rate(DRAFT));
            return if stalled || (self.df_blocks >= 5 && low_yield) {
                Mode::Mtp
            } else {
                Mode::Dflash
            };
        }
        // Once both drafts struggle, measure the single-step baseline.
        // Do not force calibration when either method is productive.
        if self.df_blocks >= 4 && self.mt_blocks >= 3 {
            if self.emitted[STEP] < BASELINE_STEPS {
                if self.emitted[DRAFT] < 2 * self.df_blocks
                    && self.emitted[NATIVE] < 2 * self.mt_blocks
                {
                    return Mode::None;
                }
            } else if df.max(mtp) < self.recent[STEP] {
                if self.since_probe[DRAFT] >= PROBE_STEPS {
                    return Mode::Dflash;
                }
                if self.since_probe[NATIVE] >= PROBE_STEPS {
                    return Mode::Mtp;
                }
                return Mode::None;
            }
        }
        // A two-token probe has high variance. Blend the measured request
        // throughput with the recent rate to avoid chasing one cheap block.
        let flash_score = 0.5 * (df + self.rate(DRAFT));
        let native_score = 0.5 * (mtp + self.rate(NATIVE));
        let struggling = weak || self.emitted[DRAFT] * 2 < 5 * self.df_blocks;
        if self.since_probe[DRAFT] >= 3 || (self.df_blocks < 3 && !weak) {
            Mode::Dflash
        } else if (self.mt_blocks < 2 && struggling)
            || (self.since_probe[NATIVE] >= 14 && struggling)
            || native_score > flash_score * 1.04
            || (weak && native_score >= flash_score && self.since_probe[DRAFT] == 0)
        {
            Mode::Mtp
        } else {
            Mode::Dflash
        }
    }
    fn use_draft(&self, loaded: bool) -> bool {
        if self.mode != Mode::Auto {
            return self.mode == Mode::Dflash;
        }
        if !loaded || !self.allowed(DRAFT) {
            return false;
        }
        if self.greedy {
            return true;
        }
        if self.adaptive {
            // Probe immediately. Retry a poor block after a few single
            // steps, or sooner if several tokens become predictable.
            return self.draft_pause == 0 || self.confident >= 2;
        }
        self.confident >= 6
    }
    fn draft_feedback(&mut self, matches: usize) {
        if !self.greedy && self.draft_cost.pause_on_miss {
            self.draft_pause = match matches {
                0 if self.recent[DRAFT] < self.recent[STEP] => 5,
                0 => 2,
                1 if self.recent[DRAFT] < self.recent[STEP] => 1,
                _ => 0,
            };
        }
    }
    // Count `t` against the pending verified block. True if the block holds
    // the row after it. False leaves `t` for the model to read.
    pub fn settle(&mut self, t: u32, model: &mut impl Model) -> Result<bool> {
        self.charge();
        if let Some(n) = &mut self.ngram {
            n.push(t);
        }
        if let Some((mut check, mode)) = self.pending.take() {
            if check.accept(t, model)? {
                if mode == Mode::Ngram {
                    self.ng_hits += 1;
                } else if mode == Mode::Mtp {
                    self.mt_hits += 1;
                } else {
                    self.df_hits += 1;
                }
                self.pending = Some((check, mode));
                return Ok(true);
            }
            self.update_rate(
                match mode {
                    Mode::Ngram => NGRAM,
                    Mode::Mtp => NATIVE,
                    _ => DRAFT,
                },
                check.row + 1,
                self.block_seconds,
            );
            if self.adaptive {
                if mode == Mode::Ngram {
                    self.ng_window.update(check.len, check.row, model.max_verify_width());
                } else if mode == Mode::Mtp {
                    self.mt_window.update(check.len, check.row, 4);
                } else {
                    self.df_window
                        .update(check.len, check.row, model.draft_width());
                    self.draft_feedback(check.row);
                    if self.mode == Mode::Hybrid {
                        // The draft always computes seven predictions. Two
                        // target rows seldom recover that fixed cost.
                        self.df_window.width = self.df_window.width.max(4);
                        if check.len == 8 && check.row < 2 {
                            self.df_window.width = 4;
                        }
                    }
                }
            }
            self.ranks.clear();
            if check.row < 2 {
                self.confident = 0;
            }
        }
        Ok(false)
    }
    // Read `t`: verify a draft that starts with it, or take a single step.
    pub fn proceed(
        &mut self,
        t: u32,
        remaining: usize,
        model: &mut impl Model,
        rng: &mut fastrand::Rng,
    ) -> Result<()> {
        if remaining >= if self.adaptive { 2 } else { 8 } {
            let hybrid = self.mode == Mode::Hybrid;
            let choice = if hybrid {
                self.hybrid_choice(model.can_propose())
            } else if self.mode == Mode::Mtp {
                Mode::Mtp
            } else if self.use_draft(model.has_draft()) && model.can_propose() {
                Mode::Dflash
            } else {
                Mode::None
            };
            let min_order = if hybrid && self.allowed(NGRAM) {
                if choice == Mode::None {
                    4
                } else {
                    6
                }
            } else if choice == Mode::Dflash || !self.allowed(NGRAM) {
                12
            } else {
                4
            };
            if let Some(n) = &self.ngram {
                let max_w = model.max_verify_width();
                let width = if self.adaptive {
                    self.ng_window.fit(remaining.min(max_w))
                } else if remaining >= 32 && max_w >= 32 {
                    32
                } else {
                    8usize.min(max_w).min(remaining)
                };
                // Require a long exact suffix for 16/32. A weaker suffix
                // can still propose a short block if no draft is active.
                let strong = (width >= 16).then(|| n.propose::<32>(t, 12)).flatten();
                let proposal = strong.or_else(|| n.propose::<32>(t, min_order));
                if let Some(b) = proposal {
                    self.verify(
                        model,
                        &b,
                        if strong.is_some() {
                            width
                        } else {
                            width.min(8).min(max_w)
                        },
                        Mode::Ngram,
                    )?;
                    return Ok(());
                }
            }
            if choice == Mode::Mtp {
                let width = if remaining >= 4 && (!self.adaptive || self.mt_window.width == 4) {
                    4
                } else {
                    2
                };
                let proposal = model.mtp_propose(t, width)?;
                self.verify(model, &proposal, width, Mode::Mtp)?;
                return Ok(());
            }
            if choice == Mode::Dflash {
                let width = if let Some(w) = self.draft_cost.fixed_width {
                    Window::new(w).fit(remaining)
                } else if self.adaptive {
                    self.df_window.fit(remaining)
                } else {
                    8
                };
                let dlen = model.draft_width();
                let mut proposal = [0.; 17];
                let mut draws = None;
                if let Some((temp, top_p, top_k)) = self.block_sampling.filter(|_| {
                    self.unconstrained || self.thinking_until.is_some() || self.tool_text
                }) {
                    // Exclude the grammar boundary from q only. It can still
                    // be selected as a recovery or bonus from the target.
                    proposal[0] = temp;
                    proposal[1] = f32::from_bits(if self.unconstrained {
                        u32::MAX
                    } else {
                        self.thinking_until.unwrap_or(u32::MAX - 1)
                    });
                    for x in &mut proposal[2..dlen + 1] {
                        *x = rng.f32();
                    }
                    let mut u = [0.; 16];
                    for x in &mut u[..width] {
                        *x = rng.f32();
                    }
                    draws = Some(crate::gpu::BlockSample {
                        top_p,
                        top_k,
                        draws: u,
                    });
                }
                let v = model.draft_verify(
                    t,
                    width,
                    self.greedy,
                    self.unconstrained,
                    &proposal[..dlen + 1],
                    draws,
                )?;
                self.track(v, Mode::Dflash);
                return Ok(());
            }
        }
        self.draft_pause = self.draft_pause.saturating_sub(1);
        self.steps += 1;
        self.since_probe[DRAFT] += 1;
        self.since_probe[NATIVE] += 1;
        self.since_probe[NGRAM] += 1;
        model.step(t)
    }
    fn verify(
        &mut self,
        model: &mut impl Model,
        block: &[u32],
        width: usize,
        mode: Mode,
    ) -> Result<()> {
        let v = model.verify_sized(&block[..width], self.greedy, self.unconstrained)?;
        self.track(v, mode);
        Ok(())
    }
    fn track(&mut self, v: Verification, mode: Mode) {
        let width = v.len;
        self.pending = Some((v, mode));
        self.widths[width.ilog2() as usize - 1] += 1;
        if mode == Mode::Ngram {
            self.ng_proposed += width - 1;
            self.begin(NGRAM);
        } else if mode == Mode::Mtp {
            self.mt_proposed += width - 1;
            self.begin(NATIVE);
        } else {
            self.df_proposed += width - 1;
            self.begin(DRAFT);
        }
    }
    fn report_drafts(&self) {
        let rate = |kind| self.rate(kind).round();
        eprintln!(
            "measured tokens/s: single {}, ngram-mod {}, DFlash2 {}, MTP {}",
            rate(STEP),
            rate(NGRAM),
            rate(DRAFT),
            rate(NATIVE)
        );
    }
    pub fn report(&self) {
        let drafts = self.df_blocks + self.mt_blocks;
        let passes = self.steps + drafts + self.ng_blocks;
        let n: usize = self.emitted.iter().sum();
        eprintln!(
            "spec={:?}, single steps={}, verified draft matches: ngram-mod {}/{}, DFlash2 {}/{}, MTP {}/{}, {:.2} tokens/pass, {} draft passes ({} DFlash2, {} MTP)",
            self.mode, self.steps, self.ng_hits, self.ng_proposed, self.df_hits, self.df_proposed,
            self.mt_hits, self.mt_proposed, n as f64 / passes.max(1) as f64, drafts, self.df_blocks, self.mt_blocks
        );
        if self.adaptive {
            eprintln!("verified blocks [2,4,8,16,32] {:?}", self.widths);
        }
        self.report_drafts();
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn skip_calibration_only_for_productive_blocks() {
        let mut d = Decoder::new(Mode::Auto, &[], true);
        d.adaptive = true;
        d.df_blocks = TRIAL_BLOCKS;
        d.emitted[DRAFT] = 5 * TRIAL_BLOCKS / 2;
        assert!(d.pays(DRAFT));
        d.emitted[DRAFT] -= 1;
        assert!(!d.pays(DRAFT));
        d.adaptive = false;
        d.emitted[DRAFT] += 1;
        assert!(!d.pays(DRAFT));
    }
    #[test]
    fn cheap_drafts_pay_sooner_without_pauses() {
        let mut d = Decoder::new(Mode::Auto, &[], false);
        d.adaptive = true;
        d.draft_cost = DraftCost {
            breakeven: 1.6,
            pause_on_miss: false,
            fixed_width: None,
        };
        d.df_blocks = 10;
        d.emitted[DRAFT] = 16;
        assert!(d.pays(DRAFT));
        d.emitted[DRAFT] = 15;
        assert!(!d.pays(DRAFT));
        d.draft_feedback(0);
        assert_eq!(d.draft_pause, 0);
    }
    #[test]
    fn hybrid_uses_independent_measurements_and_probes() {
        let mut d = Decoder::new(Mode::Hybrid, &[], false);
        assert_eq!(d.hybrid_choice(true), Mode::Dflash);
        assert_eq!(d.hybrid_choice(false), Mode::Mtp);
        d.df_blocks = 5;
        d.recent[DRAFT] = 180.;
        d.emitted[DRAFT] = 18;
        d.seconds[DRAFT] = 0.1;
        d.draft_feedback(0);
        assert_eq!(d.hybrid_choice(true), Mode::Dflash);
        d.emitted[DRAFT] = 10;
        d.seconds[DRAFT] = 10. / 180.;
        assert_eq!(d.hybrid_choice(true), Mode::Mtp);
        d.mt_blocks = 3;
        d.emitted[NATIVE] = 6;
        d.seconds[NATIVE] = 6. / 198.;
        d.recent[NATIVE] = 198.;
        assert_eq!(d.hybrid_choice(true), Mode::Mtp);
        for _ in 0..3 {
            d.begin(NATIVE);
            d.emitted[NATIVE] += 2;
            d.seconds[NATIVE] += 2. / 198.;
        }
        assert_eq!(d.hybrid_choice(true), Mode::Dflash);
        d.begin(DRAFT);
        d.emitted[DRAFT] += 2;
        d.seconds[DRAFT] += 2. / 180.;
        d.recent[NATIVE] = 111.;
        d.seconds[NATIVE] = 12. / 111.;
        assert_eq!(d.hybrid_choice(true), Mode::Dflash);
        d.recent[STEP] = 205.;
        d.emitted[STEP] = BASELINE_STEPS;
        assert_eq!(d.hybrid_choice(true), Mode::None);
        d.since_probe[NATIVE] = PROBE_STEPS;
        assert_eq!(d.hybrid_choice(true), Mode::Mtp);
    }
    #[test]
    fn adaptive_widths() {
        let mut w = Window::new(8);
        for (len, hits, width) in [
            (8, 0, 8),
            (8, 1, 4),
            (4, 0, 4),
            (4, 0, 2),
            (2, 1, 4),
            (4, 3, 8),
            (8, 7, 8),
        ] {
            w.update(len, hits, 8);
            assert_eq!(w.width, width);
        }
        w.update(8, 7, 32);
        assert_eq!(w.fit(32), 16);
        w.update(16, 15, 32);
        assert_eq!(w.fit(32), 32);
        for n in 1..32 {
            assert!(w.fit(n) <= n && w.fit(n).is_power_of_two());
        }
    }
    #[test]
    fn repeated_prefix() {
        let mut n = Ngram::new(&(0..25).collect::<Vec<_>>());
        assert!(n.propose::<8>(24, 3).is_none());
        for t in 0..12 {
            n.push(t);
        }
        assert_eq!(
            n.propose::<8>(11, 3),
            Some([11, 12, 13, 14, 15, 16, 17, 18])
        );
        n.push(99);
        assert!(n.propose::<8>(99, 3).is_none());
    }
    #[test]
    fn confidence_gate() {
        let mut d = Decoder::new(Mode::Auto, &[], false);
        d.adaptive = false;
        for _ in 0..6 {
            assert!(!d.use_draft(true));
            d.observe(0.92);
        }
        assert!(d.use_draft(true));
        assert!(!d.use_draft(false));
        d.observe(0.3);
        assert!(!d.use_draft(true));
        assert!(Decoder::new(Mode::Dflash, &[], false).use_draft(true));
    }
    #[test]
    fn sampled_thinking_probes_and_backs_off() {
        let mut d = Decoder::new(Mode::Auto, &[], false);
        d.adaptive = true;
        d.thinking_until = Some(99);
        assert!(!d.use_draft(false));
        assert!(d.use_draft(true));
        d.draft_feedback(0);
        assert!(!d.use_draft(true));
        for _ in 0..3 {
            d.observe(0.95);
        }
        assert!(d.use_draft(true));
        d.observe(0.);
        d.recent[STEP] = 140.;
        d.draft_feedback(1);
        assert!(!d.use_draft(true));
        d.draft_feedback(3);
        assert!(d.use_draft(true));
        d.df_blocks = TRIAL_BLOCKS;
        assert!(!d.use_draft(true));
        d.df_blocks = 0;
        d.thinking_until = None;
        assert!(d.use_draft(true));
    }
    #[test]
    fn probe_runs_one_block() {
        let mut d = Decoder::new(Mode::Auto, &[], true);
        d.df_blocks = TRIAL_BLOCKS;
        d.since_probe[DRAFT] = PROBE_STEPS;
        d.begin(NGRAM);
        assert!(d.use_draft(true));
        // The probe block also missed. No single step has run since.
        d.begin(DRAFT);
        assert!(!d.use_draft(true));
    }
    #[test]
    fn speculation_must_beat_single_steps() {
        let mut d = Decoder::new(Mode::Auto, &[], true);
        d.df_blocks = TRIAL_BLOCKS;
        d.ng_blocks = TRIAL_BLOCKS;
        d.seconds = [1., 1., 1., 0.];
        d.emitted = [150, 400, 120, 0];
        d.recent = [150., 400., 120., 0.];
        assert!(d.allowed(NGRAM));
        assert!(!d.use_draft(true));
        d.recent[DRAFT] = 151.;
        assert!(d.use_draft(true));
        // Too few single steps to trust the comparison yet.
        d.emitted[DRAFT] = 0;
        d.emitted[STEP] = BASELINE_STEPS - 1;
        d.seconds[STEP] = 1.;
        assert!(!d.use_draft(true));
    }
    #[test]
    fn cycle() {
        let n = Ngram::new(&[42; 13]);
        assert_eq!(n.propose::<8>(42, 12), Some([42; 8]));
    }
    #[test]
    fn disk_ngram_roundtrip() {
        let tmp = std::env::temp_dir().join("bareback_test_disk.ngram");
        let _ = std::fs::remove_file(&tmp);
        let mut bank = DiskNgram::load(tmp.clone());
        let seq: Vec<u32> = (100..130).collect();
        bank.ingest(&seq);
        bank.save().unwrap();

        let reloaded = DiskNgram::load(tmp.clone());
        let query = [100u32, 101, 102, 103, 104, 105];
        let got = reloaded.lookup::<8>(&query, 105, 4);
        assert_eq!(got, Some([105, 106, 107, 108, 109, 110, 111, 112]));
        let _ = std::fs::remove_file(&tmp);
    }
}
