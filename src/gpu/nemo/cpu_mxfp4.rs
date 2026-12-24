// AVX-512 VNNI CPU execution for RAM-offloaded MXFP4 experts (adapted from Basalt's mxfp4_avx512.cpp).
// Uses a persistent spin-then-park thread pool to avoid per-layer OS thread spawn overhead on Windows.
use std::sync::{
    atomic::{AtomicPtr, AtomicU64, AtomicUsize, Ordering},
    Condvar, Mutex, OnceLock,
};

// GGML MXFP4 E2M1 magnitudes * 2 (integers 0..12) and signed values * 2 (-12..12).
const KVALUES_MXFP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
const KMAG_MXFP4: [u8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12];

// E8M0 half-scale LUT (matches GGML_CPU_E8M0_TO_FP32_HALF and nc_e8m0 * 0.5f).
const E8M0_HALF: [f32; 256] = {
    let mut t = [0.0f32; 256];
    let mut x = 0u32;
    while x < 256 {
        let bits = if x < 2 {
            0x0020_0000u32 << x
        } else {
            (x - 1) << 23
        };
        t[x as usize] = f32::from_bits(bits);
        x += 1;
    }
    t
};

#[inline(always)]
fn relu2(v: f32) -> f32 {
    let c = (16.0 * (v * 0.0625).tanh()).max(0.0);
    c * c
}

// Quantize a float slice (length a multiple of 32) into Q8_0 blocks (int8[32] + f32 scale).
fn quantize_q8(x: &[f32], qx: &mut [i8], qd: &mut [f32]) {
    for (b, chunk) in x.chunks_exact(32).enumerate() {
        let mut amax = 0.0f32;
        for &v in chunk {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let d = amax * (1.0 / 127.0);
        let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        qd[b] = d;
        let dst = &mut qx[b * 32..b * 32 + 32];
        for i in 0..32 {
            dst[i] = (chunk[i] * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn dot_mxfp4_q8_avx512(row: *const u8, qx: *const i8, qd: *const f32, nblocks: usize) -> f32 {
    use std::arch::x86_64::*;

    let mag128 = _mm_loadu_si128(KMAG_MXFP4.as_ptr() as *const __m128i);
    let magnitudes = _mm512_broadcast_i32x4(mag128);
    let zero = _mm512_setzero_si512();
    let mask_lo = _mm512_set1_epi8(15);
    let mask_sign = _mm512_set1_epi8(8);
    let mut acc = _mm512_setzero_ps();

    let npairs = nblocks / 2;
    for ip in 0..npairs {
        let b0 = row.add((2 * ip) * 17);
        let b1 = b0.add(17);

        let e0 = *b0 as usize;
        let e1 = *b1 as usize;
        let q0 = _mm_loadu_si128(b0.add(1) as *const __m128i);
        let q1 = _mm_loadu_si128(b1.add(1) as *const __m128i);
        let q256 = _mm256_inserti128_si256(_mm256_castsi128_si256(q0), q1, 1);
        let q512 = _mm512_castsi256_si512(q256);
        // [lo0 | hi0 | lo1 | hi1]
        let repeated = _mm512_shuffle_i64x2::<0x50>(q512, q512);
        let nibbles = _mm512_mask_srli_epi16::<4>(repeated, 0xff00_ff00u32, repeated);
        let codes = _mm512_and_si512(nibbles, mask_lo);
        let negative = _mm512_test_epi8_mask(nibbles, mask_sign);
        let aw = _mm512_shuffle_epi8(magnitudes, codes);

        let a = _mm512_loadu_si512(qx.add(ip * 64) as *const __m512i);
        let sa = _mm512_mask_sub_epi8(a, negative, zero, a);
        let p = _mm512_dpbusd_epi32(zero, aw, sa);

        let s0 = _mm256_set1_ps(E8M0_HALF[e0] * *qd.add(2 * ip));
        let s1 = _mm256_set1_ps(E8M0_HALF[e1] * *qd.add(2 * ip + 1));
        let scale = _mm512_insertf32x8::<1>(_mm512_castps256_ps512(s0), s1);
        acc = _mm512_fmadd_ps(scale, _mm512_cvtepi32_ps(p), acc);
    }

    let lo256 = _mm512_castps512_ps256(acc);
    let hi256 = _mm512_extractf32x8_ps::<1>(acc);
    let sum256 = _mm256_add_ps(lo256, hi256);
    let lo128 = _mm256_castps256_ps128(sum256);
    let hi128 = _mm256_extractf128_ps::<1>(sum256);
    let s128 = _mm_add_ps(lo128, hi128);
    let shuf = _mm_movehdup_ps(s128);
    let sums = _mm_add_ps(s128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

unsafe fn dot_mxfp4_q8_scalar(row: *const u8, qx: *const i8, qd: *const f32, nblocks: usize) -> f32 {
    let mut sum = 0.0f32;
    for b in 0..nblocks {
        let blk = row.add(b * 17);
        let d = E8M0_HALF[*blk as usize] * *qd.add(b);
        let qs = blk.add(1);
        let ax = qx.add(b * 32);
        let mut isum = 0i32;
        for i in 0..16 {
            let byte = *qs.add(i);
            isum += KVALUES_MXFP4[(byte & 15) as usize] as i32 * (*ax.add(i) as i32);
            isum += KVALUES_MXFP4[(byte >> 4) as usize] as i32 * (*ax.add(i + 16) as i32);
        }
        sum += d * (isum as f32);
    }
    sum
}

pub fn has_avx512_vnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512vnni")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

struct Job {
    weights: *const u8,
    qx: *const i8,
    qd: *const f32,
    out: *mut f32,
    rows: usize,
    nblocks: usize,
    row_bytes: usize,
    apply_relu2: bool,
    use_avx512: bool,
}

struct Pool {
    n_workers: usize,
    gen: AtomicU64,
    done: AtomicUsize,
    job: AtomicPtr<Job>,
    lock: Mutex<u64>,
    cv: Condvar,
}

static POOL: OnceLock<Pool> = OnceLock::new();

fn run_slice(job: &Job, r0: usize, r1: usize) {
    unsafe {
        for r in r0..r1 {
            let row = job.weights.add(r * job.row_bytes);
            #[cfg(target_arch = "x86_64")]
            let v = if job.use_avx512 {
                dot_mxfp4_q8_avx512(row, job.qx, job.qd, job.nblocks)
            } else {
                dot_mxfp4_q8_scalar(row, job.qx, job.qd, job.nblocks)
            };
            #[cfg(not(target_arch = "x86_64"))]
            let v = dot_mxfp4_q8_scalar(row, job.qx, job.qd, job.nblocks);
            *job.out.add(r) = if job.apply_relu2 { relu2(v) } else { v };
        }
    }
}

fn pool() -> &'static Pool {
    POOL.get_or_init(|| {
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8);
        // Use up to 8 threads (7 background workers + calling thread) to match 8 physical Zen 5 cores.
        let total = cores.min(8).max(1);
        let n_workers = total.saturating_sub(1);
        let p = Pool {
            n_workers,
            gen: AtomicU64::new(0),
            done: AtomicUsize::new(0),
            job: AtomicPtr::new(std::ptr::null_mut()),
            lock: Mutex::new(0),
            cv: Condvar::new(),
        };
        // Leak-free: POOL is static for process lifetime.
        p
    })
}

static WORKERS_STARTED: OnceLock<()> = OnceLock::new();

fn ensure_workers() -> &'static Pool {
    let p = pool();
    WORKERS_STARTED.get_or_init(|| {
        for wid in 0..p.n_workers {
            let total = p.n_workers + 1;
            std::thread::Builder::new()
                .name(format!("bb-mxfp4-{wid}"))
                .spawn(move || {
                    let mut seen = 0u64;
                    loop {
                        let mut cur = p.gen.load(Ordering::Acquire);
                        if cur == seen {
                            // Brief spin (~100 us) so back-to-back layers wake in <1 us.
                            for _ in 0..2000 {
                                std::hint::spin_loop();
                                cur = p.gen.load(Ordering::Acquire);
                                if cur != seen {
                                    break;
                                }
                            }
                            if cur == seen {
                                let mut g = p.lock.lock().unwrap();
                                while *g == seen {
                                    g = p.cv.wait(g).unwrap();
                                }
                                cur = *g;
                            }
                        }
                        seen = cur;
                        let jptr = p.job.load(Ordering::Acquire);
                        if !jptr.is_null() {
                            let job = unsafe { &*jptr };
                            let chunk = job.rows.div_ceil(total);
                            let r0 = ((wid + 1) * chunk).min(job.rows);
                            let r1 = (r0 + chunk).min(job.rows);
                            if r0 < r1 {
                                run_slice(job, r0, r1);
                            }
                        }
                        p.done.fetch_add(1, Ordering::Release);
                    }
                })
                .ok();
        }
    });
    p
}

fn dispatch(job: &Job) {
    let p = ensure_workers();
    if p.n_workers == 0 {
        run_slice(job, 0, job.rows);
        return;
    }
    let total = p.n_workers + 1;
    p.done.store(0, Ordering::Relaxed);
    p.job.store(job as *const Job as *mut Job, Ordering::Release);
    let next = p.gen.load(Ordering::Relaxed) + 1;
    p.gen.store(next, Ordering::Release);
    {
        let mut g = p.lock.lock().unwrap();
        *g = next;
    }
    p.cv.notify_all();

    let chunk = job.rows.div_ceil(total);
    let r1 = chunk.min(job.rows);
    run_slice(job, 0, r1);

    while p.done.load(Ordering::Acquire) < p.n_workers {
        std::hint::spin_loop();
    }
}

/// Computes one MXFP4 NemoChonk expert on CPU:
///   hidden[4096] = relu2(up[4096 x 768] * latent[768])
///   eout[768]    = down[768 x 4096] * hidden[4096]
pub unsafe fn run_expert_mxfp4(
    up_ptr: *const u8,
    down_ptr: *const u8,
    latent: &[f32; 768],
    eout: &mut [f32; 768],
) {
    let use_avx512 = has_avx512_vnni();
    let mut qx_lat = [0i8; 768];
    let mut qd_lat = [0.0f32; 768 / 32];
    quantize_q8(latent, &mut qx_lat, &mut qd_lat);

    let mut hidden = [0.0f32; 4096];
    let up_job = Job {
        weights: up_ptr,
        qx: qx_lat.as_ptr(),
        qd: qd_lat.as_ptr(),
        out: hidden.as_mut_ptr(),
        rows: 4096,
        nblocks: 768 / 32,
        row_bytes: (768 / 32) * 17,
        apply_relu2: true,
        use_avx512,
    };
    dispatch(&up_job);

    let mut qx_hid = [0i8; 4096];
    let mut qd_hid = [0.0f32; 4096 / 32];
    quantize_q8(&hidden, &mut qx_hid, &mut qd_hid);

    let down_job = Job {
        weights: down_ptr,
        qx: qx_hid.as_ptr(),
        qd: qd_hid.as_ptr(),
        out: eout.as_mut_ptr(),
        rows: 768,
        nblocks: 4096 / 32,
        row_bytes: (4096 / 32) * 17,
        apply_relu2: false,
        use_avx512,
    };
    dispatch(&down_job);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avx512_matches_scalar_mxfp4() {
        let nblocks = 24; // 768 elements
        let mut row = vec![0u8; nblocks * 17];
        for b in 0..nblocks {
            row[b * 17] = (120 + (b % 15)) as u8;
            for i in 0..16 {
                row[b * 17 + 1 + i] = (((b * 7 + i * 3) & 15) | (((b * 5 + i * 11) & 15) << 4)) as u8;
            }
        }
        let mut x = [0.0f32; 768];
        for i in 0..768 {
            x[i] = ((i as f32 * 0.137).sin()) * 2.5;
        }
        let mut qx = [0i8; 768];
        let mut qd = [0.0f32; 24];
        quantize_q8(&x, &mut qx, &mut qd);

        let scalar = unsafe { dot_mxfp4_q8_scalar(row.as_ptr(), qx.as_ptr(), qd.as_ptr(), nblocks) };
        if has_avx512_vnni() {
            #[cfg(target_arch = "x86_64")]
            let avx = unsafe { dot_mxfp4_q8_avx512(row.as_ptr(), qx.as_ptr(), qd.as_ptr(), nblocks) };
            let diff = (scalar - avx).abs();
            assert!(
                diff <= 1e-3 * scalar.abs().max(1.0),
                "avx512 ({avx}) != scalar ({scalar}), diff={diff}"
            );
        }
    }
}
