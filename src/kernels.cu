// Qwen4-35B-A3B, single sequence. Blackwell SM 12.0 coalesced __dp4a kernels.
typedef unsigned char byte;
#define KERNEL extern "C" __global__ void
#define DEVICE __device__ __forceinline__
#define T threadIdx.x
#define B blockIdx.x
#define I (B*blockDim.x+T)
#define ARENA (17*32768+256)
#define Z (blockIdx.z*ARENA)
#define META 2050
#define SMALL_STATE (9*8192+30*3*8192+10*128)
#define VOCAB 248320
#define QBLOCKS 320
#define QINTS (QBLOCKS*8)
// Activations are 254*coarse+fine int8 steps (about 15 bits) when FINE is set,
// and coarse int8 steps alone otherwise. The fine plane follows all coarse rows.
#ifndef FINE
#define FINE 1
#endif
#define PLANE (512*QINTS)

// Programmatic Dependent Launch (Hopper/Blackwell sm_90+): overlaps kernel launch/prologue
// with the previous kernel's tail while preserving strict stream memory ordering.
DEVICE void pdl_wait(){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
DEVICE void pdl_launch_dependents(){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// NVFP4 KV cache helpers (1x16 E2M1 codes + E4M3 scale per 16 channels, Blackwell sm_120).
DEVICE unsigned kv4_e4m3_encode(float v){
    unsigned short p;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p) : "f"(v), "f"(v));
    return (unsigned)(p & 0xffu);
}
DEVICE float kv4_e4m3_to_f(unsigned b){
    unsigned h2;
    unsigned short p = (unsigned short)(b | (b << 8));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(p));
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"((unsigned short)(h2 & 0xffffu)));
    return f;
}
DEVICE unsigned kv4_e2m1_code(float v){
    float a = fabsf(v);
    unsigned m;
    if(a <= 0.25f) m = 0;
    else if(a < 0.75f) m = 1;
    else if(a <= 1.25f) m = 2;
    else if(a < 1.75f) m = 3;
    else if(a <= 2.5f) m = 4;
    else if(a < 3.5f) m = 5;
    else if(a <= 5.0f) m = 6;
    else m = 7;
    return m | ((__float_as_uint(v) >> 31) << 3);
}
DEVICE uint4 kv4_decode8(unsigned codes, unsigned scale_byte){
    unsigned sc2;
    unsigned short p = (unsigned short)(scale_byte | (scale_byte << 8));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(sc2) : "h"(p));
    uint4 out;
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        ".reg .b32 t0, t1, t2, t3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 t0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 t1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 t2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 t3, b3;\n"
        "mul.rn.f16x2 %0, t0, %5;\n"
        "mul.rn.f16x2 %1, t1, %5;\n"
        "mul.rn.f16x2 %2, t2, %5;\n"
        "mul.rn.f16x2 %3, t3, %5;\n"
        "}\n"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "r"(codes), "r"(sc2));
    return out;
}

DEVICE float fp16(const byte *p) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(*(const unsigned short*)p));
    return f;
}
DEVICE float sig(float x){return 1.f/(1.f+__expf(-x));}
DEVICE float warp(float s){
    #pragma unroll
    for(int i=16;i;i>>=1) s=__fadd_rn(s,__shfl_xor_sync(0xffffffff,s,i));
    return s;
}
DEVICE float sum(float x){
    __shared__ float tile[32];
    float w=warp(x);
    __syncthreads();
    if((T&31)==0) tile[T>>5]=w;
    __syncthreads();
    return warp((T&31)<blockDim.x/32?tile[T&31]:0.f);
}
// Pack 4 IQ4_XS signed values in 9 instructions using hardware 4-byte __byte_perm (10x fewer ALU ops!).
DEVICE int pack_iq4_4(unsigned nibs){
    unsigned m = nibs & 0x07070707u;
    unsigned t = (m | (m >> 4)) & 0x00ff00ffu;
    unsigned sel = t | (t >> 8);
    unsigned lo4 = __byte_perm(0xbfad9881u, 0xf6eaddcfu, sel);
    unsigned hi4 = __byte_perm(0x26190d01u, 0x71594535u, sel);
    unsigned mask = ((nibs >> 3) & 0x01010101u) * 0xffu;
    return (int)((lo4 & ~mask) | (hi4 & mask));
}
DEVICE int pack_iq4_lo(unsigned raw){ return pack_iq4_4(raw); }
DEVICE int pack_iq4_hi(unsigned raw){ return pack_iq4_4(raw >> 4); }

struct Act { int c0, c1, f0, f1; };
DEVICE Act load_act(const int *q, int i0, int i1) {
    Act a;
    a.c0 = q[i0]; a.c1 = q[i1];
#if FINE
    a.f0 = q[PLANE + i0]; a.f1 = q[PLANE + i1];
#else
    a.f0 = a.f1 = 0;
#endif
    return a;
}
// Eight weights times eight activations, in units of the block's qd.x step.
DEVICE int dot_act(int w0, int w1, Act a) {
    int coarse = __dp4a(w0, a.c0, __dp4a(w1, a.c1, 0));
#if FINE
    return 254 * coarse + __dp4a(w0, a.f0, __dp4a(w1, a.f1, 0));
#else
    return coarse;
#endif
}
// Each lane's byte joins its three neighbours in the lane that is a multiple of four.
DEVICE int pack4(int q) {
    unsigned b = (unsigned)(q & 0xff);
    return (int)(b
        | (__shfl_xor_sync(0xffffffff, b, 1) << 8)
        | (__shfl_xor_sync(0xffffffff, b, 2) << 16)
        | (__shfl_xor_sync(0xffffffff, b, 3) << 24));
}
DEVICE void quant32(float v, int *qx, float2 *qd) {
    int lane = T & 31;
    // Absolute finite floats have the same ordering as their unsigned bits.
    float amax = __uint_as_float(__reduce_max_sync(0xffffffff, __float_as_uint(fabsf(v))));
    float step = amax * (1.f / 127.f);
    float inv = amax > 0.f ? 127.f / amax : 0.f;
    int q = __float2int_rn(v * inv);
    int units = q;
    int coarse = pack4(q);
#if FINE
    // The remainder is at most half a coarse step, which is 127 fine steps.
    int r = __float2int_rn((v - (float)q * step) * (254.f * inv));
    r = max(-127, min(127, r));
    int fine = pack4(r);
    units = 254 * q + r;
    step *= 1.f / 254.f;
    if ((lane & 3) == 0) qx[PLANE + (lane >> 2)] = fine;
#endif
    int s = __reduce_add_sync(0xffffffff, units);
    if ((lane & 3) == 0) qx[lane >> 2] = coarse;
    if (lane == 0) *qd = make_float2(step, step * (float)s);
}

// Touch one word per 32-byte cache sector so a weight range is cached
// before the kernel that reads it.
KERNEL prefetch(const byte *w, unsigned long long bytes) {
    size_t step = (size_t)gridDim.x * blockDim.x * 32;
    for (size_t i = (size_t)I * 32; i < bytes; i += step)
        (void)*(volatile const unsigned*)(w + i);
}

KERNEL quant_q8(const float *x, int *qx, float2 *qd, int n, int xs) {
    int z = blockIdx.z;
    const float *xp = x + (size_t)z * xs;
    int idx = B * 128 + T;
    if (idx >= n) return;
    int blk = idx >> 5;
    quant32(xp[idx], qx + z * QINTS + blk * 8, qd + z * QBLOCKS + blk);
}

DEVICE int load_q8_word(const byte *p, int blk_odd, int k4) {
    const byte *qp = p + 2 + 4 * k4;
    if (blk_odd) return *(const int*)qp;
    unsigned lo = *(const unsigned*)(qp - 2);
    unsigned hi = *(const unsigned*)(qp + 2);
    return (int)__byte_perm(lo, hi, 0x5432);
}

// High-occupancy 4-warps-per-row Q8_0 kernel for wide, narrow-output projections (n=8192, rows<=260).
// Identical reduction tree across TOK=1 (b=1) and TOK=8 (b=8, b=64) guarantees 0.0 ULP parity.
template<int TOK,bool PACKED=false>
DEVICE void q8_wide_impl(const byte *w, const int *qx, const float2 *qd, float *y, int n, int rows, int ys) {
    int r = B;
    if (r >= rows) return;
    int z_base = blockIdx.z * TOK;
    qx += z_base * QINTS;
    qd += z_base * QBLOCKS;
    y += (size_t)z_base * ys;

    int wid = T >> 5, lane = T & 31;
    int sub = lane >> 2, tid = lane & 3;
    int nblk = n >> 5;
    const byte *rp = w + (size_t)r * nblk * 34;

    int warps = blockDim.x >> 5;
    float acc[TOK] = {};
    for (int base = wid * 8; base < nblk; base += warps * 8) {
        int blk = base + sub, odd = blk & 1;
        float dw; int w0,w1;
        if(PACKED){
            const byte *tile=rp+(blk/16)*544;
            int2 v=((const int2*)tile)[(blk%16)*4+tid];
            dw=fp16(tile+512+2*(blk%16));
            w0=v.x; w1=v.y;
        }else{
            const byte *p=rp+blk*34;
            dw=fp16(p);
            w0=load_q8_word(p,odd,tid);
            w1=load_q8_word(p,odd,tid+4);
        }
        #pragma unroll
        for (int z = 0; z < TOK; z++) {
            const int *qxz = qx + z * QINTS + blk * 8;
            int dot = dot_act(w0, w1, load_act(qxz, tid, tid + 4));
            float dx = qd[z * QBLOCKS + blk].x;
            acc[z] = __fadd_rn(acc[z], __fmul_rn((float)dot, __fmul_rn(dw, dx)));
        }
    }
    __shared__ float sw[32][TOK];
    #pragma unroll
    for (int z = 0; z < TOK; z++) {
        float s = warp(acc[z]);
        if (lane == 0) sw[wid][z] = s;
    }
    __syncthreads();
    if (T < TOK) {
        float s = sw[0][T];
        for (int k = 1; k < warps; k++) s = __fadd_rn(s, sw[k][T]);
        y[(size_t)T * ys + r] = s;
    }
}

KERNEL packed_q8_wide_1(const byte *w,const int *qx,const float2 *qd,float *y,int n,int rows){
    q8_wide_impl<1,true>(w,qx,qd,y,n,rows,ARENA);
}
KERNEL packed_q8_wide_2(const byte *w,const int *qx,const float2 *qd,float *y,int n,int rows,int ys){
    q8_wide_impl<2,true>(w,qx,qd,y,n,rows,ys);
}
KERNEL packed_q8_wide_4(const byte *w,const int *qx,const float2 *qd,float *y,int n,int rows,int ys){
    q8_wide_impl<4,true>(w,qx,qd,y,n,rows,ys);
}
KERNEL packed_q8_wide_8(const byte *w,const int *qx,const float2 *qd,float *y,int n,int rows,int ys){
    q8_wide_impl<8,true>(w,qx,qd,y,n,rows,ys);
}
KERNEL q8_wide_1(const byte *w, const int *qx, const float2 *qd, float *y, int n, int rows) {
    q8_wide_impl<1>(w, qx, qd, y, n, rows, ARENA);
}
KERNEL q8_wide_8(const byte *w, const int *qx, const float2 *qd, float *y, int n, int rows, int ys) {
    q8_wide_impl<8>(w, qx, qd, y, n, rows, ys);
}

// Zero-loop-shuffle, zero-barrier coalesced 272-byte Q8_0 kernel (R rows per warp x TOK tokens).
// Identical per-lane FMA + final warp() reduction guarantees 0.0 ULP parity across all R and TOK.
// A CTA owns exactly 16 adjacent Q8_0 blocks. Load all 544 bytes
// before overwriting this tile in device memory. The first 512 bytes
// become 64 aligned int2 pairs, then 16 unchanged binary16 scales.
KERNEL repack_q8(byte *w) {
    byte *tile = w + (size_t)B * 544;
    int b = T / 4, t = T % 4;
    const byte *p = tile + b*34;
    int lo = load_q8_word(p,b&1,t);
    int hi = load_q8_word(p,b&1,t+4);
    unsigned short scale = *(const unsigned short*)p;
    __syncthreads();
    ((int2*)tile)[T] = make_int2(lo,hi);
    if (!t) ((unsigned short*)(tile+512))[b] = scale;
}

template<bool PACKED>
DEVICE void q8_pair(const byte *row, int blk, int tid, float &d, int &v0, int &v1) {
    if (PACKED) {
        const byte *tile = row + (blk/16)*544;
        int2 v = ((const int2*)tile)[(blk%16)*4+tid];
        d = fp16(tile+512+(blk%16)*2);
        v0=v.x; v1=v.y;
    } else {
        const byte *p=row+blk*34;
        d=fp16(p);
        v0=load_q8_word(p,blk&1,tid);
        v1=load_q8_word(p,blk&1,tid+4);
    }
}

template<int R, int TOK, bool PACKED=false>
DEVICE void dp4a_q8_impl(const byte *w, const int *qx, const float2 *qd, float *y, int n, int rows, int ys, int first_tile = 0) {
    int r0 = ((B - first_tile) * 4 + (T >> 5)) * R;
    if (r0 >= rows) return;
    int z_base = blockIdx.z * TOK;
    qx += z_base * QINTS;
    qd += z_base * QBLOCKS;
    y += (size_t)z_base * ys;

    int lane = T & 31;
    int sub = lane >> 2, tid = lane & 3;
    int nblk = n >> 5;
    size_t row_bytes = (size_t)nblk * 34;
    const byte *rp = w + (size_t)r0 * row_bytes;

    float acc[R][TOK] = {};
    #pragma unroll 2
    for (int base = 0; base < nblk; base += 8) {
        int blk = base + sub;
        Act x[TOK];
        float dx[TOK];
        #pragma unroll
        for (int z = 0; z < TOK; z++) {
            const int *qxz = qx + z * QINTS + blk * 8;
            x[z] = load_act(qxz, tid, tid + 4);
            dx[z] = qd[z * QBLOCKS + blk].x;
        }
        #pragma unroll
        for (int rr = 0; rr < R; rr++) {
            if (r0 + rr < rows) {
                float dw; int w0,w1;
                q8_pair<PACKED>(rp+(size_t)rr*row_bytes,blk,tid,dw,w0,w1);
                #pragma unroll
                for (int z = 0; z < TOK; z++) {
                    int dot = dot_act(w0, w1, x[z]);
                    acc[rr][z] = __fadd_rn(acc[rr][z], __fmul_rn((float)dot, __fmul_rn(dw, dx[z])));
                }
            }
        }
    }
    #pragma unroll
    for (int rr = 0; rr < R; rr++) {
        if (r0 + rr < rows) {
            #pragma unroll
            for (int z = 0; z < TOK; z++) {
                float s = warp(acc[rr][z]);
                if (lane == 0) y[(size_t)z * ys + r0 + rr] = s;
            }
        }
    }
}

// Both Q8 projections consume the same quantized residual. Run the 64
// gate rows in the tail of the larger projection's grid.
KERNEL q8_recurrent(const byte *qkv, const byte *gates, const int *qx,
                    const float2 *qd, float *out, float *gate_out) {
    if (B < 3072)
        dp4a_q8_impl<1,1>(qkv, qx, qd, out, 2048, 12288, ARENA);
    else
        dp4a_q8_impl<1,1>(gates, qx, qd, gate_out, 2048, 64, ARENA, 3072);
}
KERNEL mv_q8(const byte *w, const int *qx, const float2 *qd, float *y, int n, int rows) {
    dp4a_q8_impl<1, 1>(w, qx, qd, y, n, rows, ARENA);
}
KERNEL q8_r1_t8(const byte *w, const int *qx, const float2 *qd, float *y, int n, int rows, int ys) {
    dp4a_q8_impl<1, 8>(w, qx, qd, y, n, rows, ys);
}
KERNEL q8_r2_t8(const byte *w, const int *qx, const float2 *qd, float *y, int n, int rows, int ys) {
    dp4a_q8_impl<2, 8>(w, qx, qd, y, n, rows, ys);
}
template<bool PACKED>
DEVICE void draft_output(const byte *w, const int *qx, const float2 *qd, float *y, int n, int rows) {
    int r0 = (B * 4 + (T >> 5)) * 4;
    if (r0 >= rows) return;
    qx += QINTS;
    qd += QBLOCKS;
    y += VOCAB;
    int lane = T & 31, sub = lane >> 2, tid = lane & 3;
    int nblk = n >> 5;
    size_t row_bytes = (size_t)nblk * 34;
    const byte *rp = w + (size_t)r0 * row_bytes;
    float acc[4][7] = {};
    #pragma unroll 2
    for (int base = 0; base < nblk; base += 8) {
        int blk = base + sub;
        Act x[7];
        float dx[7];
        #pragma unroll
        for (int z = 0; z < 7; z++) {
            const int *qxz = qx + z * QINTS + blk * 8;
            x[z] = load_act(qxz, tid, tid + 4);
            dx[z] = qd[z * QBLOCKS + blk].x;
        }
        #pragma unroll
        for (int rr = 0; rr < 4; rr++) {
            if (r0 + rr < rows) {
                float dw; int w0,w1;
                q8_pair<PACKED>(rp+(size_t)rr*row_bytes,blk,tid,dw,w0,w1);
                #pragma unroll
                for (int z = 0; z < 7; z++) {
                    int dot = dot_act(w0, w1, x[z]);
                    acc[rr][z] = __fadd_rn(acc[rr][z], __fmul_rn((float)dot, __fmul_rn(dw, dx[z])));
                }
            }
        }
    }
    #pragma unroll
    for (int rr = 0; rr < 4; rr++) {
        if (r0 + rr < rows) {
            #pragma unroll
            for (int z = 0; z < 7; z++) {
                float s = warp(acc[rr][z]);
                if (lane == 0) y[(size_t)z * VOCAB + r0 + rr] = s;
            }
        }
    }
}

KERNEL q8_r4_t7_draft(const byte *w, const int *qx, const float2 *qd, float *y, int n, int rows) {
    draft_output<false>(w,qx,qd,y,n,rows);
}
KERNEL packed_q8_r4_t7_draft(const byte *w, const int *qx, const float2 *qd, float *y, int n, int rows) {
    draft_output<true>(w,qx,qd,y,n,rows);
}
KERNEL q8_r2_t16(const byte *w, const int *qx, const float2 *qd, float *y, int n, int rows, int ys) {
    dp4a_q8_impl<2, 16>(w, qx, qd, y, n, rows, ys);
}

// Fused hc_up(256->8192) + mix(4x2048->2048), eliminating mix launch and 8192-float s(3) global round-trip!
template<int TOK>
DEVICE void hc_up_mix_impl(const byte *w, const int *qx, const float2 *qd, const float *x1, float *out) {
    int i = B * 4 + (T >> 5);
    if (i >= 2048) return;
    int z_base = blockIdx.z * TOK;
    qx += z_base * QINTS;
    qd += z_base * QBLOCKS;
    x1 += (size_t)z_base * ARENA;
    out += (size_t)z_base * ARENA;

    int lane = T & 31, sub = lane >> 2, tid = lane & 3, odd = sub & 1;
    Act lx[TOK];
    float ldx[TOK], sum_v[TOK] = {};
    #pragma unroll
    for (int z = 0; z < TOK; z++) {
        const int *qxz = qx + z * QINTS + sub * 8;
        lx[z] = load_act(qxz, tid, tid + 4);
        ldx[z] = qd[z * QBLOCKS + sub].x;
    }
    #pragma unroll
    for (int h = 0; h < 4; h++) {
        const byte *p = w + (size_t)(i + h * 2048) * (8 * 34) + sub * 34;
        float dw = fp16(p);
        int w0 = load_q8_word(p, odd, tid);
        int w1 = load_q8_word(p, odd, tid + 4);
        #pragma unroll
        for (int z = 0; z < TOK; z++) {
            int dot = dot_act(w0, w1, lx[z]);
            float g = warp(__fmul_rn((float)dot, __fmul_rn(dw, ldx[z])));
            if (lane == 0) sum_v[z] += x1[(size_t)z * ARENA + i + h * 2048] * sig(g);
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int z = 0; z < TOK; z++) out[(size_t)z * ARENA + i] = sum_v[z] * 0.25f;
    }
}
KERNEL hc_up_mix_1(const byte *w, const int *qx, const float2 *qd, const float *x1, float *out) {
    hc_up_mix_impl<1>(w, qx, qd, x1, out);
}
KERNEL hc_up_mix_2(const byte *w, const int *qx, const float2 *qd, const float *x1, float *out){
    hc_up_mix_impl<2>(w,qx,qd,x1,out);
}
KERNEL hc_up_mix_4(const byte *w, const int *qx, const float2 *qd, const float *x1, float *out){
    hc_up_mix_impl<4>(w,qx,qd,x1,out);
}
KERNEL hc_up_mix_8(const byte *w, const int *qx, const float2 *qd, const float *x1, float *out) {
    hc_up_mix_impl<8>(w, qx, qd, x1, out);
}

// High-occupancy 4-warps-per-row FP32 router + shared-expert gate (256 + 1 = 257 rows in 1 launch!).
template<int TOK>
DEVICE void router_f_impl(const float *w_router, const float *w_shexp, const float *x, float *y) {
    int r = B;
    if (r >= 257) return;
    int z_base = blockIdx.z * TOK;
    x += (size_t)z_base * ARENA;
    y += (size_t)z_base * ARENA;

    const float4 *f4 = (const float4*)(r == 256 ? w_shexp : (w_router + (size_t)r * 2048));
    int wid = T >> 5, lane = T & 31;
    float acc[TOK] = {};
    for (int j = wid * 32 + lane; j < 512; j += 128) {
        float4 fw = f4[j];
        #pragma unroll
        for (int z = 0; z < TOK; z++) {
            float4 xv = ((const float4*)(x + (size_t)z * ARENA))[j];
            acc[z] = __fadd_rn(acc[z], __fmul_rn(fw.x, xv.x));
            acc[z] = __fadd_rn(acc[z], __fmul_rn(fw.y, xv.y));
            acc[z] = __fadd_rn(acc[z], __fmul_rn(fw.z, xv.z));
            acc[z] = __fadd_rn(acc[z], __fmul_rn(fw.w, xv.w));
        }
    }
    __shared__ float sw[4][TOK];
    #pragma unroll
    for (int z = 0; z < TOK; z++) {
        float s = warp(acc[z]);
        if (lane == 0) sw[wid][z] = s;
    }
    __syncthreads();
    if (T < TOK) {
        float a = __fadd_rn(sw[0][T], sw[1][T]);
        float b = __fadd_rn(sw[2][T], sw[3][T]);
        y[(size_t)T * ARENA + r] = __fadd_rn(a, b);
    }
}
KERNEL router_f_1(const float *wr, const float *ws, const float *x, float *y) {
    router_f_impl<1>(wr, ws, x, y);
}
KERNEL router_f_8(const float *wr, const float *ws, const float *x, float *y) {
    router_f_impl<8>(wr, ws, x, y);
}

// Fused shared-expert gate + up + swiglu (n=2048, rows=512) with in-register Q8_0 __dp4a!
template<int TOK>
DEVICE void shexp_up_impl(const byte *wg, const byte *wu, const int *qx, const float2 *qd, float *y, int offset=0) {
    int r = (B-offset) * 4 + (T >> 5);
    if (r >= 512) return;
    int z_base = blockIdx.z * TOK;
    qx += z_base * QINTS;
    qd += z_base * QBLOCKS;
    y += (size_t)z_base * ARENA;

    int lane = T & 31;
    int sub = lane >> 2, tid = lane & 3;
    size_t row_bytes = 64 * 34;
    const byte *pg_base = wg + (size_t)r * row_bytes;
    const byte *pu_base = wu + (size_t)r * row_bytes;

    float ga[TOK] = {}, ua[TOK] = {};
    #pragma unroll 2
    for (int base = 0; base < 64; base += 8) {
        int blk = base + sub, odd = blk & 1;
        const byte *pg = pg_base + blk * 34;
        const byte *pu = pu_base + blk * 34;
        float dg = fp16(pg), du = fp16(pu);
        int gw0 = load_q8_word(pg, odd, tid), gw1 = load_q8_word(pg, odd, tid + 4);
        int uw0 = load_q8_word(pu, odd, tid), uw1 = load_q8_word(pu, odd, tid + 4);
        #pragma unroll
        for (int z = 0; z < TOK; z++) {
            const int *qxz = qx + z * QINTS + blk * 8;
            Act x = load_act(qxz, tid, tid + 4);
            float dx = qd[z * QBLOCKS + blk].x;
            int gd = dot_act(gw0, gw1, x);
            int ud = dot_act(uw0, uw1, x);
            ga[z] = __fadd_rn(ga[z], __fmul_rn((float)gd, __fmul_rn(dg, dx)));
            ua[z] = __fadd_rn(ua[z], __fmul_rn((float)ud, __fmul_rn(du, dx)));
        }
    }
    #pragma unroll
    for (int z = 0; z < TOK; z++) {
        float g = warp(ga[z]);
        float u = warp(ua[z]);
        if (lane == 0) y[(size_t)z * ARENA + r] = g * sig(g) * u;
    }
}

KERNEL shexp_up_1(const byte *wg, const byte *wu, const int *qx, const float2 *qd, float *y) {
    shexp_up_impl<1>(wg, wu, qx, qd, y);
}
KERNEL shexp_up_8(const byte *wg, const byte *wu, const int *qx, const float2 *qd, float *y) {
    shexp_up_impl<8>(wg, wu, qx, qd, y);
}
// The router and the shared expert consume the same mixed state.
// Assign separate CTAs to their rows to retain the scalar reduction order.
KERNEL router_shared(const float *wr,const float *ws,const float *x,float *gate,
                     const byte *wg,const byte *wu,const int *qx,const float2 *qd,
                     float *shared,int width) {
    if(B<257) {
        if(width==8) router_f_impl<8>(wr,ws,x,gate);
        else if(width==4) router_f_impl<4>(wr,ws,x,gate);
        else if(width==2) router_f_impl<2>(wr,ws,x,gate);
        else router_f_impl<1>(wr,ws,x,gate);
    }else{
        if(width==8) shexp_up_impl<8>(wg,wu,qx,qd,shared,257);
        else if(width==4) shexp_up_impl<4>(wg,wu,qx,qd,shared,257);
        else if(width==2) shexp_up_impl<2>(wg,wu,qx,qd,shared,257);
        else shexp_up_impl<1>(wg,wu,qx,qd,shared,257);
    }
}

template<int KIND>
DEVICE void decode_sb_t(const byte *p, int lane, int &w0, int &w1, float &scale, float &dmin) {
    int g = lane >> 2, tid = lane & 3;
    float d = fp16(p);
    if (KIND == 23) {
        int h = *(const unsigned short*)(p + 2);
        int sc = ((p[4 + (g >> 1)] >> (4 * (g & 1))) & 15) | (((h >> (g * 2)) & 3) << 4);
        unsigned raw = *(const unsigned*)(p + 8 + 4 * lane);
        w0 = pack_iq4_lo(raw);
        w1 = pack_iq4_hi(raw);
        scale = d * (float)(sc - 32);
        dmin = 0.f;
    } else {
        const byte *s = p + 4;
        float dm = fp16(p + 2);
        const byte *q = p + (KIND == 12 ? 16 : 48);
        int a = g < 4 ? (s[g] & 63) : ((s[g + 4] & 15) | ((s[g - 4] >> 6) << 4));
        int m = g < 4 ? (s[g + 4] & 63) : ((s[g + 4] >> 4) | ((s[g] >> 6) << 4));
        uint2 raw = *(const uint2*)(q + 32 * (g >> 1) + 8 * tid);
        int sh = 4 * (g & 1);
        unsigned u0 = (raw.x >> sh) & 0x0f0f0f0fu;
        unsigned u1 = (raw.y >> sh) & 0x0f0f0f0fu;
        if (KIND == 13) {
            uint2 hb = *(const uint2*)(p + 16 + 8 * tid);
            u0 |= ((hb.x >> g) & 0x01010101u) << 4;
            u1 |= ((hb.y >> g) & 0x01010101u) << 4;
        }
        w0 = (int)u0;
        w1 = (int)u1;
        scale = d * (float)a;
        dmin = dm * (float)m;
    }
}

// IQ4_XS lanes hold bytes 4t and 16+4t of a block. K-quant lanes hold eight consecutive bytes.
template<int KIND>
DEVICE Act load_qx_sb(int lane, const int *qx) {
    int g = lane >> 2, tid = lane & 3;
    int i0 = 8 * g + (KIND == 23 ? tid : 2 * tid);
    return load_act(qx, i0, i0 + (KIND == 23 ? 4 : 1));
}

template<int KIND>
DEVICE float eval_sb(int lane, int w0, int w1, float scale, float dmin, Act x, float2 ds) {
    int dot = dot_act(w0, w1, x);
    float term = __fmul_rn((float)dot, __fmul_rn(scale, ds.x));
    if (KIND != 23 && (lane & 3) == 0) term = __fsub_rn(term, __fmul_rn(dmin, ds.y));
    return term;
}

KERNEL moe_group(const int *ids, byte *moe_buf, int batch, int mma) {
    // Each z slice has its own mask, jobs and slot map. Keep the same
    // 64-position routing boundaries regardless of prompt graph width.
    ids += blockIdx.z * 64 * ARENA;
    moe_buf += blockIdx.z * 64 * ARENA * sizeof(float);
    int *active_count = (int*)moe_buf;
    int *active_ids = (int*)(moe_buf + 256);
    unsigned long long *active_masks = (unsigned long long*)(moe_buf + 1280);
    byte *slot_map = moe_buf + 3328;

    __shared__ int s_ids[64][8];
    __shared__ int s_cnt, tile_count;
    // The 64x256 slot map ends at byte 19712. At most 512 routed
    // positions form 64 complete tiles of eight positions each.
    int *jobs = (int*)(moe_buf + 20000);
    if (T == 0) { s_cnt = 0; tile_count = 0; }
    for (int idx = T; idx < batch * 8; idx += 256) {
        int z = idx >> 3, k = idx & 7;
        s_ids[z][k] = ids[z * ARENA + k];
    }
    __syncthreads();

    unsigned long long mask = 0;
    for (int z = 0; z < batch; z++) {
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            if (s_ids[z][k] == (int)T) {
                mask |= (1ull << z);
                slot_map[z * 256 + T] = (byte)k;
            }
        }
    }
    if (mma) {
        while (__popcll(mask) >= 8) {
            int *job = jobs + 1 + 9 * atomicAdd(&tile_count,1);
            job[0] = T;
            #pragma unroll
            for (int j=1; j<=8; ++j) {
                job[j] = __ffsll(mask)-1;
                mask &= mask-1;
            }
        }
    }
    if (mask) {
        int pos = atomicAdd(&s_cnt, 1);
        active_ids[pos] = T;
        active_masks[pos] = mask;
    }
    __syncthreads();
    if (T == 0) { *active_count = s_cnt; jobs[0] = tile_count; }
}

template<int KIND>
DEVICE void exps_up_1_impl(const byte *wg, const byte *wu, const int *qx, const float2 *qd,
                           const int *experts, float *y) {
    int r = B * 4 + (T >> 5), lane = T & 31, g = lane >> 2, slot = blockIdx.y;
    if (r >= 512) return;
    int e = experts[slot];
    const int size = KIND == 23 ? 136 : (KIND == 12 ? 144 : 176);
    size_t off = (size_t)(e * 512 + r) * 8 * size;
    const byte *pg = wg + off, *pu = wu + off;
    float ga = 0.f, ua = 0.f;
    #pragma unroll
    for (int sb = 0; sb < 8; sb++, pg += size, pu += size) {
        int gw0, gw1, uw0, uw1;
        float gsc, gdm, usc, udm;
        decode_sb_t<KIND>(pg, lane, gw0, gw1, gsc, gdm);
        decode_sb_t<KIND>(pu, lane, uw0, uw1, usc, udm);
        Act x = load_qx_sb<KIND>(lane, qx + sb * 64);
        float2 ds = KIND == 23 ? make_float2(qd[sb * 8 + g].x, 0.f) : qd[sb * 8 + g];
        ga = __fadd_rn(ga, eval_sb<KIND>(lane, gw0, gw1, gsc, gdm, x, ds));
        ua = __fadd_rn(ua, eval_sb<KIND>(lane, uw0, uw1, usc, udm, x, ds));
    }
    ga = warp(ga);
    ua = warp(ua);
    if (lane == 0) y[slot * 512 + r] = ga * sig(ga) * ua;
}

KERNEL exps_up_1(const byte *wg, const byte *wu, const int *qx, const float2 *qd,
                 const int *experts, float *y, int kind) {
    if (kind == 23) exps_up_1_impl<23>(wg, wu, qx, qd, experts, y);
    else if (kind == 12) exps_up_1_impl<12>(wg, wu, qx, qd, experts, y);
    else exps_up_1_impl<13>(wg, wu, qx, qd, experts, y);
}

template<int KIND,bool COMPACT=false>
DEVICE void exps_up_grouped_impl(const byte *wg, const byte *wu, const int *qx, const float2 *qd,
                                 const byte *moe_buf, float *y) {
    int count = *(const int*)moe_buf;
    if ((int)blockIdx.y >= count) return;
    int r = B * 4 + (T >> 5), lane = T & 31, g = lane >> 2;
    if (r >= 512) return;
    uint2 job = COMPACT ? ((const uint2*)moe_buf)[1+blockIdx.y] : make_uint2(0,0);
    int e = COMPACT ? int(job.x&255) : ((const int*)(moe_buf+256))[blockIdx.y];
    unsigned long long rem = COMPACT ? job.x>>8 : ((const unsigned long long*)(moe_buf+1280))[blockIdx.y];
    const byte *slot_map = moe_buf + 3328;

    const int size = KIND == 23 ? 136 : (KIND == 12 ? 144 : 176);
    size_t off = (size_t)(e * 512 + r) * 8 * size;
    while (rem) {
        int tok[8], cnt = 0;
        #pragma unroll
        for (int m = 0; m < 8; m++) {
            if (rem) {
                tok[m] = __ffsll(rem) - 1;
                rem &= rem - 1;
                cnt++;
            } else {
                tok[m] = 0;
            }
        }
        float ga[8] = {}, ua[8] = {};
        const byte *pg = wg + off, *pu = wu + off;
        for (int sb = 0; sb < 8; sb++, pg += size, pu += size) {
            int gw0, gw1, uw0, uw1;
            float gsc, gdm, usc, udm;
            decode_sb_t<KIND>(pg, lane, gw0, gw1, gsc, gdm);
            decode_sb_t<KIND>(pu, lane, uw0, uw1, usc, udm);
            #pragma unroll
            for (int m = 0; m < 8; m++) {
                if (m < cnt) {
                    int z = tok[m];
                    Act x = load_qx_sb<KIND>(lane, qx + z * QINTS + sb * 64);
                    const float2 *qdz = qd + z * QBLOCKS + sb * 8 + g;
                    float2 ds = KIND == 23 ? make_float2(qdz->x, 0.f) : *qdz;
                    ga[m] = __fadd_rn(ga[m], eval_sb<KIND>(lane, gw0, gw1, gsc, gdm, x, ds));
                    ua[m] = __fadd_rn(ua[m], eval_sb<KIND>(lane, uw0, uw1, usc, udm, x, ds));
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < 8; m++) {
            if (m < cnt) {
                float gv = warp(ga[m]);
                float uv = warp(ua[m]);
                if (lane == 0) {
                    int z = tok[m];
                    int slot = COMPACT ? int((job.y>>(4*z))&15)-1 : slot_map[z * 256 + e];
                    y[(size_t)z * ARENA + slot * 512 + r] = gv * sig(gv) * uv;
                }
            }
        }
    }
}

KERNEL exps_up_grouped(const byte *wg, const byte *wu, const int *qx, const float2 *qd,
                       const byte *moe_buf, float *y, int kind) {
    int base=blockIdx.z*64;
    moe_buf+=base*ARENA*sizeof(float);
    y+=base*ARENA; qx+=base*QINTS; qd+=base*QBLOCKS;
    if (kind == 23) exps_up_grouped_impl<23>(wg, wu, qx, qd, moe_buf, y);
    else if (kind == 12) exps_up_grouped_impl<12>(wg, wu, qx, qd, moe_buf, y);
    else exps_up_grouped_impl<13>(wg, wu, qx, qd, moe_buf, y);
}

template<int KIND>
DEVICE void exps_down_grouped_impl(const byte *wd, const int *qx, const float2 *qd,
                                   const byte *moe_buf, float *y) {
    int count = *(const int*)moe_buf;
    if ((int)blockIdx.y >= count) return;
    int r = B * 4 + (T >> 5), lane = T & 31, g = lane >> 2;
    if (r >= 2048) return;
    int e = ((const int*)(moe_buf + 256))[blockIdx.y];
    unsigned long long rem = ((const unsigned long long*)(moe_buf + 1280))[blockIdx.y];
    const byte *slot_map = moe_buf + 3328;

    const int size = KIND == 23 ? 136 : (KIND == 12 ? 144 : 176);
    size_t off = (size_t)(e * 2048 + r) * 2 * size;
    while (rem) {
        int tok[8], sl[8], cnt = 0;
        #pragma unroll
        for (int m = 0; m < 8; m++) {
            if (rem) {
                int z = __ffsll(rem) - 1;
                rem &= rem - 1;
                tok[m] = z;
                sl[m] = slot_map[z * 256 + e];
                cnt++;
            } else {
                tok[m] = 0;
                sl[m] = 0;
            }
        }
        float acc[8] = {};
        const byte *pd = wd + off;
        #pragma unroll
        for (int sb = 0; sb < 2; sb++, pd += size) {
            int w0, w1;
            float sc, dm;
            decode_sb_t<KIND>(pd, lane, w0, w1, sc, dm);
            #pragma unroll
            for (int m = 0; m < 8; m++) {
                if (m < cnt) {
                    int blk_base = sl[m] * 16 + sb * 8;
                    Act x = load_qx_sb<KIND>(lane, qx + tok[m] * QINTS + blk_base * 8);
                    const float2 *qdz = qd + tok[m] * QBLOCKS + blk_base + g;
                    float2 ds = KIND == 23 ? make_float2(qdz->x, 0.f) : *qdz;
                    acc[m] = __fadd_rn(acc[m], eval_sb<KIND>(lane, w0, w1, sc, dm, x, ds));
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < 8; m++) {
            if (m < cnt) {
                float s = warp(acc[m]);
                if (lane == 0) y[(size_t)tok[m] * ARENA + sl[m] * 2048 + r] = s;
            }
        }
    }
}

KERNEL exps_down_grouped(const byte *wd, const int *qx, const float2 *qd,
                         const byte *moe_buf, float *y, int kind) {
    int base=blockIdx.z*64;
    moe_buf+=base*ARENA*sizeof(float);
    y+=base*ARENA; qx+=base*QINTS; qd+=base*QBLOCKS;
    if (kind == 23) exps_down_grouped_impl<23>(wd, qx, qd, moe_buf, y);
    else if (kind == 12) exps_down_grouped_impl<12>(wd, qx, qd, moe_buf, y);
    else exps_down_grouped_impl<13>(wd, qx, qd, moe_buf, y);
}

template<int KIND>
DEVICE float mv_sb_loop(const byte *w, int row, int n, int lane, const int *qxp, const float2 *qdp) {
    const int size = KIND == 23 ? 136 : (KIND == 12 ? 144 : 176);
    const byte *p = w + (size_t)row * (n >> 8) * size;
    int g = lane >> 2;
    float acc = 0.f;
    #pragma unroll 2
    for (int sb = 0; sb < (n >> 8); sb++, p += size) {
        int w0, w1;
        float sc, dm;
        decode_sb_t<KIND>(p, lane, w0, w1, sc, dm);
        Act x = load_qx_sb<KIND>(lane, qxp + sb * 64);
        float2 ds = KIND == 23 ? make_float2(qdp[sb * 8 + g].x, 0.f) : qdp[sb * 8 + g];
        acc = __fadd_rn(acc, eval_sb<KIND>(lane, w0, w1, sc, dm, x, ds));
    }
    return warp(acc);
}

KERNEL mv(const byte *w, const float *x, float *y, int n, int rows, int kind,
          const int *experts, int stride, const int *qx, const float2 *qd) {
    int z = blockIdx.z;
    x += (size_t)z * ARENA;
    y += rows == VOCAB ? (size_t)z * VOCAB : (size_t)z * ARENA;
    if (experts) experts += (size_t)z * ARENA;
    int r = B * 4 + (T >> 5), lane = T & 31, e = blockIdx.y;
    if (r >= rows) return;
    int row = r + (experts ? experts[e] * rows : 0);
    if (kind == 0) {
        x += stride * e;
        const float4 *f4 = (const float4*)((const float*)w + (size_t)row * n);
        const float4 *x4 = (const float4*)x;
        float v = 0.f;
        for (int j = lane; j < (n >> 2); j += 32) {
            float4 fw = f4[j], xv = x4[j];
            v = __fadd_rn(v, __fmul_rn(fw.x, xv.x));
            v = __fadd_rn(v, __fmul_rn(fw.y, xv.y));
            v = __fadd_rn(v, __fmul_rn(fw.z, xv.z));
            v = __fadd_rn(v, __fmul_rn(fw.w, xv.w));
        }
        v = warp(v);
        if (!lane) y[e * rows + r] = v;
    } else if (kind == 30) {
        x += stride * e;
        const uint2 *bf4 = (const uint2*)((const unsigned short*)w + (size_t)row * n);
        const float4 *x4 = (const float4*)x;
        float v = 0.f;
        for (int j = lane; j < (n >> 2); j += 32) {
            uint2 bw = bf4[j];
            float4 xv = x4[j];
            v = __fadd_rn(v, __fmul_rn(xv.x, __uint_as_float(bw.x << 16)));
            v = __fadd_rn(v, __fmul_rn(xv.y, __uint_as_float(bw.x & 0xffff0000u)));
            v = __fadd_rn(v, __fmul_rn(xv.z, __uint_as_float(bw.y << 16)));
            v = __fadd_rn(v, __fmul_rn(xv.w, __uint_as_float(bw.y & 0xffff0000u)));
        }
        v = warp(v);
        if (!lane) y[e * rows + r] = v;
    } else {
        int blk_off = (stride * e) >> 5;
        const int *qxp = qx + z * QINTS + blk_off * 8;
        const float2 *qdp = qd + z * QBLOCKS + blk_off;
        float acc = kind == 23
            ? mv_sb_loop<23>(w, row, n, lane, qxp, qdp)
            : (kind == 12
                ? mv_sb_loop<12>(w, row, n, lane, qxp, qdp)
                : mv_sb_loop<13>(w, row, n, lane, qxp, qdp));
        if (!lane) y[e * rows + r] = acc;
    }
}

KERNEL dense_f8(const byte *w, const float *x, float *y, int n, int rows, int kind, int xs, int ys) {
    int r = B * 4 + (T >> 5), l = T & 31;
    if (r >= rows) return;
    x += (size_t)blockIdx.z * 8 * xs;
    y += (size_t)blockIdx.z * 8 * ys;
    float v[8] = {};
    if (kind == 0) {
        const float4 *f4 = (const float4*)((const float*)w + (size_t)r * n);
        for (int j = l; j < (n >> 2); j += 32) {
            float4 fw = f4[j];
            #pragma unroll
            for (int z = 0; z < 8; z++) {
                float4 xv = ((const float4*)(x + (size_t)z * xs))[j];
                v[z] = __fadd_rn(v[z], __fmul_rn(fw.x, xv.x));
                v[z] = __fadd_rn(v[z], __fmul_rn(fw.y, xv.y));
                v[z] = __fadd_rn(v[z], __fmul_rn(fw.z, xv.z));
                v[z] = __fadd_rn(v[z], __fmul_rn(fw.w, xv.w));
            }
        }
    } else {
        const uint2 *bf4 = (const uint2*)((const unsigned short*)w + (size_t)r * n);
        for (int j = l; j < (n >> 2); j += 32) {
            uint2 bw = bf4[j];
            float4 fw = make_float4(
                __uint_as_float(bw.x << 16),
                __uint_as_float(bw.x & 0xffff0000u),
                __uint_as_float(bw.y << 16),
                __uint_as_float(bw.y & 0xffff0000u)
            );
            #pragma unroll
            for (int z = 0; z < 8; z++) {
                float4 xv = ((const float4*)(x + (size_t)z * xs))[j];
                v[z] = __fadd_rn(v[z], __fmul_rn(fw.x, xv.x));
                v[z] = __fadd_rn(v[z], __fmul_rn(fw.y, xv.y));
                v[z] = __fadd_rn(v[z], __fmul_rn(fw.z, xv.z));
                v[z] = __fadd_rn(v[z], __fmul_rn(fw.w, xv.w));
            }
        }
    }
    #pragma unroll
    for (int z = 0; z < 8; z++) {
        float a = warp(v[z]);
        if (!l) y[(size_t)z * ys + r] = a;
    }
}

// A packet has six words per token and a dense tail of 640-byte misses.
// Each lookup carries one source and at most one writer per cache slot.
KERNEL gather_ple(const unsigned *packet,unsigned *out,unsigned *slots){
    const unsigned *header=packet+6*blockIdx.z;
    out+=322*blockIdx.z;
    if(T<2)out[T]=header[T];
    int group=T/128;
    unsigned source=header[2+2*group],dest=header[3+2*group];
    const unsigned *p=(source>>31) ? packet+(source&0x7fffffffU) : slots+160*source;
    for(int j=T%128;j<160;j+=128){
        unsigned w=p[j];
        out[2+group*160+j]=w;
        if(dest)slots[(dest-1)*160+j]=w;
    }
}
KERNEL embed(const byte *w,int *meta,float *res,const int *packed){
    res+=Z; meta+=blockIdx.z*META; packed+=blockIdx.z*322;
    if(I<2)meta[I]=packed[I];
    if(I<1024){
        const byte *p=(const byte*)(packed+2)+(I/16)*20;
        int v=p[4+I%16];
        float d=fp16(p), m=fp16(p+2);
        float *dst=(float*)(meta+2)+(I/16)*32+I%16;
        dst[0]=__fadd_rn(m,d*(v&15));
        dst[16]=__fadd_rn(m,d*(v>>4));
    }
    int i=I%2048;
    const byte *p=w+(packed[0]*64+i/32)*34;
    res[I]=fp16(p)*(signed char)p[2+i%32];
}
KERNEL rms(const float *x,const float *w,float *y,int *qx,float2 *qd){
    int z=blockIdx.z;
    x+=(size_t)z*ARENA; y+=(size_t)z*ARENA;
    int i=B*2048;
    float s=0;
    for(int k=T;k<2048;k+=blockDim.x)s+=x[i+k]*x[i+k];
    float a=rsqrtf(sum(s)/2048+1e-6f);
    for(int k=T;k<2048;k+=blockDim.x){
        float out=x[i+k]*a*w[i+k];
        y[i+k]=out;
        if(qx){
            int blk=(i+k)>>5;
            quant32(out,qx+z*QINTS+blk*8,qd+z*QBLOCKS+blk);
        }
    }
}
KERNEL activate(float *lo,int *qx,float2 *qd){
    int z=blockIdx.z;
    lo+=(size_t)z*ARENA;
    float u=lo[T]*0.25f;
    float out=u*sig(u);
    lo[T]=out;
    if(qx){
        int blk=T>>5;
        quant32(out,qx+z*QINTS+blk*8,qd+z*QBLOCKS+blk);
    }
}
KERNEL scatter(float *res,const float *out,const float *lo){
    res+=Z; out+=Z; lo+=Z;
    res[I]+=out[I%2048]*(2.f*sig(lo[256+I/2048]*0.25f));
}
KERNEL scatter_rms(float *res,const float *out,const float *lo,const float *w,float *y,int *qx,float2 *qd){
    int z=blockIdx.z;
    res+=(size_t)z*ARENA; out+=(size_t)z*ARENA; lo+=(size_t)z*ARENA; y+=(size_t)z*ARENA;
    int i=B*2048;
    float scale_gate=2.f*sig(lo[256+B]*0.25f);
    float s=0;
    // Room for the eight values per thread of a 256-thread block.
    float vals[8];
    #pragma unroll
    for(int m=0;m<8;m++){
        int k=T+m*blockDim.x;
        if(k>=2048)break;
        float r=res[i+k]+out[k]*scale_gate;
        res[i+k]=r;
        vals[m]=r;
        s+=r*r;
    }
    float a=rsqrtf(sum(s)/2048+1e-6f);
    #pragma unroll
    for(int m=0;m<8;m++){
        int k=T+m*blockDim.x;
        if(k>=2048)break;
        float v=vals[m]*a*w[i+k];
        y[i+k]=v;
        int blk=(i+k)>>5;
        quant32(v,qx+z*QINTS+blk*8,qd+z*QBLOCKS+blk);
    }
}

KERNEL ple_gate(const float *q,const float *k,const float *v,float *g){
    q+=Z; k+=Z; v+=Z; g+=Z;
    int base=2048*B;
    float s=0;
    for(int j=T;j<2048;j+=256)s+=q[base+j]*k[base+j];
    s=sum(s)*rsqrtf(2048.f);
    float a=sig(s==0?0:copysignf(sqrtf(fmaxf(1e-6f,fabsf(s))),s));
    for(int j=T;j<2048;j+=256)g[base+j]=v[j]*a;
}
// The serial kernels walk the positions of one sequence in order. Their
// bodies are shared with the stream kernels, which give each position the
// state of its own sequence.
DEVICE void ple_conv_impl(const float *x,const unsigned short *w,float *hist,const float *g,float *res,const int *meta,int batch,int save){
    int i=I;
    for(int b=0;b<batch;b++){
        int p=meta[1]+b;
        float v=0;
        for(int j=0;j<4;j++){
            float a=j==3?x[i]:hist[((p+3*j)%9)*8192+i];
            v+=a*__uint_as_float((unsigned)w[4*i+j]<<16);
        }
        hist[(p%9)*8192+i]=x[i];
        res[i]+=g[i]+v*sig(v);
        if(save && b+1<batch)for(int j=0;j<9;j++)
            hist[(b+1)*SMALL_STATE+8192*j+i]=hist[8192*j+i];
        x+=ARENA;g+=ARENA;res+=ARENA;
    }
}
KERNEL ple_conv(const float *x,const unsigned short *w,float *hist,const float *g,float *res,const int *meta,int batch,int save){
    ple_conv_impl(x,w,hist,g,res,meta,batch,save);
}
DEVICE void conv_l2_impl(float *x,const float *w,float *hist,int batch,int save){
    int i=I;
    float a=hist[i],b=hist[i+8192],c=hist[i+16384];
    for(int z=0;z<batch;z++){
        float d=x[i];
        float v=a*w[4*i]+b*w[4*i+1]+c*w[4*i+2]+d*w[4*i+3];
        a=b;b=c;c=d;
        if(save || z+1==batch){
            int j=i+(z+1==batch?0:(z+1)*SMALL_STATE);
            hist[j]=a;hist[j+8192]=b;hist[j+16384]=c;
        }
        float out=v*sig(v);
        if(B<32){
            float scale=rsqrtf(sum(out*out)+1e-6f);
            out*=scale;
        }
        x[i]=out;x+=ARENA;
    }
}
KERNEL conv_l2(float *x,const float *w,float *hist,int batch,int save){
    conv_l2_impl(x,w,hist,batch,save);
}
KERNEL copy_delta(const float4 *src, float4 *dst, int n4) {
    int idx = B * 256 + T;
    if (idx < n4) dst[idx] = src[idx];
}
KERNEL log_delta_in(const float *x, const float *ba, float *log_dst) {
    int z = blockIdx.z;
    x += (size_t)z * ARENA;
    ba += (size_t)z * ARENA;
    log_dst += (size_t)z * 8256;
    int idx = B * 256 + T;
    if (idx < 8192) log_dst[idx] = x[idx];
    else if (idx < 8256) log_dst[idx] = ba[idx - 8192];
}
DEVICE void delta_impl(const float *x,const float *ba,const float *dt,const float *a,float *state,float *out,float *backup,int batch){
    int lane=T%32, col=B*4+T/32, h=col/128;
    int qhead=h%16;
    float memory[4];
    #pragma unroll
    for(int j=0;j<4;j++){
        int idx=128*col+32*j+lane;
        memory[j]=state[idx];
        if(backup)backup[idx]=memory[j];
    }
    for(int b=0;b<batch;b++){
    float decay=ba[h],beta=ba[h+32];
    if(dt){
        float z=ba[h+32]+dt[h];
        decay=__expf(a[h]*(fmaxf(z,0.f)+log1pf(__expf(-fabsf(z)))));
        beta=sig(ba[h]);
    }
    float old[4],k[4],q[4],dot=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        int i=32*j+lane;
        q[j]=x[128*qhead+i];k[j]=x[2048+128*qhead+i];
        old[j]=decay*memory[j]; dot+=old[j]*k[j];
    }
    float correction=(x[4096+col]-warp(dot))*beta;
    float acc=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        float v=old[j]+correction*k[j];
        memory[j]=v;acc+=v*q[j];
        if(b+1==batch)state[col*128+32*j+lane]=v;
    }
    acc=warp(acc);
    if(!lane)out[col]=acc*rsqrtf(128.f);
    x+=ARENA;ba+=ARENA;out+=ARENA;
    }
}
KERNEL delta(const float *x,const float *ba,const float *dt,const float *a,float *state,float *out,float *backup,int batch,int save){
    (void)save;
    delta_impl(x,ba,dt,a,state,out,backup,batch);
}
DEVICE void replay_delta_impl(const float *bak, const float *log_in, const unsigned long long *ptrs, float *live, int keep) {
    int s_idx = blockIdx.y;
    const float *dt = (const float*)ptrs[s_idx * 2];
    const float *a = (const float*)ptrs[s_idx * 2 + 1];
    bak += (size_t)s_idx * (32 * 128 * 128);
    live += (size_t)s_idx * (32 * 128 * 128);
    log_in += (size_t)s_idx * (32 * 8256);

    int lane = T % 32, col = B * 4 + T / 32, h = col / 128, qhead = h % 16;
    float memory[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) memory[j] = bak[128 * col + 32 * j + lane];
    for (int b = 0; b < keep; b++) {
        const float *x = log_in + b * 8256;
        const float *ba = x + 8192;
        float z = ba[h + 32] + dt[h];
        float decay = __expf(a[h] * (fmaxf(z, 0.f) + log1pf(__expf(-fabsf(z)))));
        float old[4], k[4], dot = 0;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int i = 32 * j + lane;
            k[j] = x[2048 + 128 * qhead + i];
            old[j] = decay * memory[j];
            dot += old[j] * k[j];
        }
        float correction = (x[4096 + col] - warp(dot)) * sig(ba[h]);
        #pragma unroll
        for (int j = 0; j < 4; j++) memory[j] = old[j] + correction * k[j];
    }
    #pragma unroll
    for (int j = 0; j < 4; j++) live[128 * col + 32 * j + lane] = memory[j];
}

KERNEL replay_delta(const float *bak,const float *log_in,const unsigned long long *ptrs,float *live,int keep){
    replay_delta_impl(bak,log_in,ptrs,live,keep);
}

// All target rows have been scored. Keep the anchor plus the matching
// prefix, and expose one target token beyond the matching predictions.
KERNEL accept_prefix(const int *meta,float *result,int n) {
    unsigned i=T;
    bool valid=i>=n || (result[i]>=0.f && result[i]<VOCAB);
    bool stop=i+1>=n || result[i]!=(float)meta[(i+1)*META];
    unsigned ends=__ballot_sync(0xffffffffu,stop);
    bool ok=__all_sync(0xffffffffu,valid);
    if(i==0) result[n]=ok ? (float)__ffs(ends) : -1.f;
}
KERNEL accept_small(float *state,const float *result,int n){
    int keep=(int)result[n];
    if(keep>0 && keep<n && I<SMALL_STATE) state[I]=state[keep*SMALL_STATE+I];
}
KERNEL accept_delta(const float *bak,const float *log_in,const unsigned long long *ptrs,
                    float *live,const float *result,int n){
    int keep=(int)result[n];
    if(keep>0 && keep<n) replay_delta_impl(bak,log_in,ptrs,live,keep);
}
KERNEL gated_norm(float *v,const float *w,const float *x,int *qx,float2 *qd){
    int z=blockIdx.z;
    v+=(size_t)z*ARENA; x+=(size_t)z*ARENA;
    float a=v[I];
    float scale=rsqrtf(sum(a*a)/128+1e-6f);
    float out=a*scale*w[T]*sig(x[8192+I]);
    v[I]=out;
    if(qx){
        int blk=I>>5;
        quant32(out,qx+z*QINTS+blk*8,qd+z*QBLOCKS+blk);
    }
}

KERNEL route(const float *scores,int *ids,float *probs){
    scores+=Z; ids+=Z; probs+=Z;
    int lane=T&31, wid=T>>5;
    __shared__ float wv[8];
    __shared__ int wi[8];
    __shared__ int chosen;
    float val=scores[T], mx=0;
    for(int i=0;i<8;i++){
        float best=val; int winner=T;
        #pragma unroll
        for(int d=16;d>0;d>>=1){
            float ov=__shfl_xor_sync(0xffffffff,best,d);
            int oi=__shfl_xor_sync(0xffffffff,winner,d);
            if(ov>best||(ov==best&&oi<winner)){best=ov;winner=oi;}
        }
        if(!lane){wv[wid]=best;wi[wid]=winner;}
        __syncthreads();
        if(!wid){
            best=lane<8?wv[lane]:-1e30f;
            winner=lane<8?wi[lane]:256;
            #pragma unroll
            for(int d=4;d>0;d>>=1){
                float ov=__shfl_xor_sync(0xffffffff,best,d);
                int oi=__shfl_xor_sync(0xffffffff,winner,d);
                if(ov>best||(ov==best&&oi<winner)){best=ov;winner=oi;}
            }
            if(!lane){
                if(!i)mx=best;
                chosen=winner;
                ids[i]=winner;
                probs[i]=__expf(best-mx);
            }
        }
        __syncthreads();
        if(chosen==int(T))val=-1e30f;
    }
    if(!T){
        float z=0;for(int i=0;i<8;i++)z+=probs[i];
        for(int i=0;i<8;i++)probs[i]/=z;
    }
}
KERNEL swiglu(float *gate,const float *up,int *qx,float2 *qd){
    int z=blockIdx.z;
    gate+=(size_t)z*ARENA; up+=(size_t)z*ARENA;
    float a=gate[I];
    float out=a*sig(a)*up[I];
    gate[I]=out;
    if(qx){
        int blk=I>>5;
        quant32(out,qx+z*QINTS+blk*8,qd+z*QBLOCKS+blk);
    }
}
KERNEL combine(const float *down,const float *probs,const float *shared,const float *gate,float *out){
    down+=Z; probs+=Z; shared+=Z; gate+=Z; out+=Z;
    float s=shared[I]*sig(gate[256]);
    #pragma unroll
    for(int j=0;j<8;j++)s+=probs[j]*down[j*2048+I];
    out[I]=s;
}

KERNEL best(const float *logits, float *pairs, float *result){
    logits+=blockIdx.z*VOCAB; pairs+=Z; if(result)result+=blockIdx.z;
    __shared__ int ids[256];
    __shared__ float vals[256];
    int id=0;
    float val=-3.4028234e38f;
    if(result){
        val=pairs[T];id=(int)pairs[T+256];
    }else{
        for(int j=I;j<248320;j+=65536){
            float v=logits[j];
            if(!isfinite(v)){id=-1;break;}
            if(v>=val){val=v;id=j;}
        }
    }
    ids[T]=id;vals[T]=val;__syncthreads();
    for(int d=128;d;d/=2){
        if(T<d && ids[T]>=0){
            int j=T+d;
            if(ids[j]<0||vals[j]>vals[T]||(vals[j]==vals[T]&&ids[j]>ids[T])){
                vals[T]=vals[j];ids[T]=ids[j];
            }
        }
        __syncthreads();
    }
    if(!T){
        if(result) result[0]=(float)ids[0];
        else {pairs[B]=vals[0];pairs[B+256]=(float)ids[0];}
    }
}

// The eight routed activations occupy the first 4096 columns. The shared
// expert uses the following 512 columns of the same quantization pass.
// Resolve the weight layout during graph construction to avoid compiling
// all three decoders into a single high-register-count entry point.
template<int KIND>
DEVICE void direct_down(const byte *wd, const int *qx, const float2 *qd,
                        const int *ids, float *out) {
    const int slot = blockIdx.y, lane = T & 31;
    const int r = B * 4 + (T >> 5);
    const int row = ids[Z + slot] * 2048 + r;
    const int b = blockIdx.z * QBLOCKS + slot * 16;
    float v = mv_sb_loop<KIND>(wd, row, 512, lane, qx + b * 8, qd + b);
    if (!lane) out[Z + slot * 2048 + r] = v;
}

#define DIRECT_EXPERTS(NAME, KIND) \
KERNEL direct_up_##NAME(const byte *wg, const byte *wu, const int *qx, const float2 *qd, \
                        const int *ids, float *out) { \
    exps_up_1_impl<KIND>(wg, wu, qx + blockIdx.z * QINTS, qd + blockIdx.z * QBLOCKS, \
                         ids + Z, out + Z); \
} \
KERNEL direct_down_##NAME(const byte *wd, const int *qx, const float2 *qd, \
                          const int *ids, float *out) { \
    direct_down<KIND>(wd, qx, qd, ids, out); \
}
DIRECT_EXPERTS(iq4, 23)
DIRECT_EXPERTS(q4k, 12)
DIRECT_EXPERTS(q5k, 13)
#undef DIRECT_EXPERTS

// One warp keeps eight candidates per lane in registers. Integer warp
// reductions order finite floats and break ties by the smallest expert id.
// Keep the serial normalizer in selection order, as in route().
DEVICE void route_row(const float *scores,int *ids,float *probs,int lane) {
    unsigned key[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v = scores[32*i + lane];
        unsigned bits = v == 0.f ? 0u : __float_as_uint(v);
        key[i] = max(1u, bits ^ (bits >> 31 ? 0xffffffffu : 0x80000000u));
    }
    float weights[8], mx = 0.f, sum_w = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        unsigned best = 0, id = 256;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (key[j] > best) { best = key[j]; id = 32*j + lane; }
        }
        unsigned top = __reduce_max_sync(0xffffffff, best);
        unsigned winner = __reduce_min_sync(0xffffffff, best == top ? id : 256u);
        #pragma unroll
        for (int j = 0; j < 8; ++j) if (32*j + lane == winner) key[j] = 0;
        if (!lane) {
            float v = __uint_as_float(top ^ (top >> 31 ? 0x80000000u : 0xffffffffu));
            if (i == 0) mx = v;
            ids[i] = winner;
            weights[i] = __expf(v - mx);
            sum_w += weights[i];
        }
    }
    if (!lane) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) probs[i] = weights[i] / sum_w;
    }
}
KERNEL route_warp(const float *scores,int *ids,float *probs) {
    route_row(scores+Z,ids+Z,probs+Z,T);
}

// One warp per token selects its eight distinct experts. A 4-bit field
// per token stores slot+1 (zero means absent). Only the first writer
// queues each expert, even when several warps select it together.
KERNEL compact_route(const float *scores,int *ids,float *probs,uint2 *queue) {
    __shared__ unsigned slots[256], count, active[64];
    int z=T/32,lane=T%32;
    for(int i=T;i<256;i+=blockDim.x) slots[i]=0;
    if(!T) count=0;
    route_row(scores+z*ARENA,ids+z*ARENA,probs+z*ARENA,lane);
    __syncthreads();
    if(lane<8) {
        unsigned e=ids[z*ARENA+lane];
        if(atomicOr(slots+e,(lane+1u)<<(4*z))==0)
            active[atomicAdd(&count,1u)]=e;
    }
    __syncthreads();
    if(T<count){
        unsigned e=active[T],s=slots[e],mask=0;
        #pragma unroll
        for(int i=0;i<8;i++) mask|=unsigned(((s>>(4*i))&15)!=0)<<i;
        queue[T+1]=make_uint2(e|(mask<<8),s);
    }
    if(!T) queue[0]=make_uint2(count,0);
}

// Each lane owns eight weights from each of the only two superblocks
// in a 512-wide expert down projection. Reuse both decoded fragments
// across the entire expert mask, including experts used by >8 tokens.
template<int KIND,bool COMPACT=false>
DEVICE void grouped_down_stream(const byte *wd, const int *qx, const float2 *qd,
                                const byte *groups, float *y) {
    if (blockIdx.y >= *(const unsigned*)groups) return;
    uint2 job = COMPACT ? ((const uint2*)groups)[1+blockIdx.y] : make_uint2(0,0);
    int e = COMPACT ? int(job.x&255) : ((const int*)(groups+256))[blockIdx.y];
    unsigned long long rem = COMPACT ? job.x>>8 : ((const unsigned long long*)(groups+1280))[blockIdx.y];
    int r = B * 4 + (T >> 5), lane = T & 31;
    const int size = KIND == 23 ? 136 : (KIND == 12 ? 144 : 176);
    const byte *p = wd + (size_t)(e * 2048 + r) * (2 * size);
    int w0[2], w1[2];
    float scale[2], dmin[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        decode_sb_t<KIND>(p + i * size, lane, w0[i], w1[i], scale[i], dmin[i]);
    while (rem) {
        int z = __ffsll(rem) - 1;
        rem &= rem - 1;
        int slot = COMPACT ? int((job.y>>(4*z))&15)-1 : groups[3328 + z * 256 + e];
        float v = 0.f;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int b = z * QBLOCKS + slot * 16 + i * 8;
            Act x = load_qx_sb<KIND>(lane, qx + b * 8);
            float2 ds = qd[b + (lane >> 2)];
            v = __fadd_rn(v, eval_sb<KIND>(lane, w0[i], w1[i], scale[i], dmin[i], x, ds));
        }
        v = warp(v);
        if (!lane) y[z * ARENA + slot * 2048 + r] = v;
    }
}

KERNEL exps_down_stream(const byte *wd, const int *qx, const float2 *qd,
                        const byte *groups, float *y, int kind) {
    int base=blockIdx.z*64;
    groups+=base*ARENA*sizeof(float);
    y+=base*ARENA; qx+=base*QINTS; qd+=base*QBLOCKS;
    if (kind == 23) grouped_down_stream<23>(wd, qx, qd, groups, y);
    else if (kind == 12) grouped_down_stream<12>(wd, qx, qd, groups, y);
    else grouped_down_stream<13>(wd, qx, qd, groups, y);
}



KERNEL q8_wide_2(const byte *w,const int *qx,const float2 *qd,float *y,int n,int rows,int ys) {
    q8_wide_impl<2>(w,qx,qd,y,n,rows,ys);
}
KERNEL q8_r2_t2(const byte *w,const int *qx,const float2 *qd,float *y,int n,int rows,int ys) {
    dp4a_q8_impl<2,2>(w,qx,qd,y,n,rows,ys);
}

KERNEL q8_wide_4(const byte *w,const int *qx,const float2 *qd,float *y,int n,int rows,int ys) {
    q8_wide_impl<4>(w,qx,qd,y,n,rows,ys);
}
KERNEL q8_r2_t4(const byte *w,const int *qx,const float2 *qd,float *y,int n,int rows,int ys) {
    dp4a_q8_impl<2,4>(w,qx,qd,y,n,rows,ys);
}

KERNEL packed_mv_q8(const byte *w,const int *qx,const float2 *qd,float *y,int n,int rows) {
    dp4a_q8_impl<1,1,true>(w,qx,qd,y,n,rows,ARENA);
}
KERNEL packed_recurrent(const byte *qkv,const byte *gates,const int *qx,
                        const float2 *qd,float *out,float *gate_out) {
    if (B < 3072)
        dp4a_q8_impl<1,1,true>(qkv,qx,qd,out,2048,12288,ARENA);
    else
        dp4a_q8_impl<1,1>(gates,qx,qd,gate_out,2048,64,ARENA,3072);
}
// Combine the 64 recurrent gates with the large QKV projection. Only
// the last eight CTAs use the untiled gate weights. Keep dp4a's row order.
template<int TOK>
DEVICE void verify_recurrent(const byte *qkv, const byte *gates, const int *qx,
                              const float2 *qd, float *out, float *gate_out) {
    if (B < 1536)
        dp4a_q8_impl<2,TOK,true>(qkv,qx,qd,out,2048,12288,ARENA);
    else
        dp4a_q8_impl<2,TOK>(gates,qx,qd,gate_out,2048,64,ARENA,1536);
}
#define VERIFY_RECURRENT(N) \
KERNEL verify_recurrent_##N(const byte *qkv,const byte *gates,const int *qx, \
                         const float2 *qd,float *out,float *gate_out){ \
    verify_recurrent<N>(qkv,gates,qx,qd,out,gate_out); \
}
VERIFY_RECURRENT(2)
VERIFY_RECURRENT(4)
VERIFY_RECURRENT(8)
#undef VERIFY_RECURRENT

KERNEL packed_q8_r2_t2(const byte *w,const int *qx,const float2 *qd,float *y,int n,int rows,int ys) {
    dp4a_q8_impl<2,2,true>(w,qx,qd,y,n,rows,ys);
}
KERNEL packed_q8_r2_t4(const byte *w,const int *qx,const float2 *qd,float *y,int n,int rows,int ys) {
    dp4a_q8_impl<2,4,true>(w,qx,qd,y,n,rows,ys);
}
KERNEL packed_q8_r2_t8(const byte *w,const int *qx,const float2 *qd,float *y,int n,int rows,int ys) {
    dp4a_q8_impl<2,8,true>(w,qx,qd,y,n,rows,ys);
}
KERNEL packed_q8_r2_t16(const byte *w,const int *qx,const float2 *qd,float *y,int n,int rows,int ys) {
    dp4a_q8_impl<2,16,true>(w,qx,qd,y,n,rows,ys);
}

// Split the down projection over unique experts. Each CTA writes its
// partial to the original router slot, so combine() reduces deterministically.
#define SMALL_MOE(NAME,KIND) \
KERNEL compact_up_##NAME(const byte *g,const byte *u,const int *qx,const float2 *qd, \
                          const byte *jobs,float *out) { \
    exps_up_grouped_impl<KIND,true>(g,u,qx,qd,jobs,out); \
} \
KERNEL compact_down_##NAME(const byte *w,const int *qx,const float2 *qd, \
                            const byte *jobs,float *out) { \
    grouped_down_stream<KIND,true>(w,qx,qd,jobs,out); \
}
SMALL_MOE(iq4,23)
SMALL_MOE(q4k,12)
SMALL_MOE(q5k,13)
#undef SMALL_MOE
