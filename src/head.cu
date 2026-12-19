// Two-stage greedy head. A 4-bit copy of the output matrix scores every row
// with a proven error bound. Only the rows that could still hold the largest
// logit are rescored with the full weights, so the argmax is the full head's.
//
// One row of the copy is eight groups of eight Q8 blocks. A group holds
//   32 x u32  the weights' high nibbles: word t of a block has weights
//             4t..4t+3 in its low half and 16+4t..16+4t+3 in its high half
//   8 x f16   the block scales
//   8 x u8    the norm of each block's dropped low nibbles, times NORM_CODE,
//             rounded up, plus one to cover float rounding
#define HEAD_GROUP 152
#define HEAD_ROW (8*HEAD_GROUP)
#define NORM_CODE 5.f

// Four nibbles to four sign-extended bytes.
DEVICE int nibbles4(unsigned x) {
    x = (x | (x << 8)) & 0x00ff00ffu;
    x = (x | (x << 4)) & 0x0f0f0f0fu;
    return (int)(x | (((x >> 3) & 0x01010101u) * 0xf0u));
}

// Upper bound of each activation block's norm as the head reads it: a
// quantized value sits within half a step of its float.
KERNEL head_norms(const float *x, const float2 *qd, float *norm) {
    float v = x[I];
    float s = warp(v * v);
    if ((T & 31) == 0) norm[I >> 5] = (sqrtf(s) + 3.f * qd[I >> 5].x) * 1.0001f;
}

// Score every row from the high nibbles. A dropped nibble is 7.5 plus a
// remainder of at most 7.5: the first part is exact (q.y is the block's
// activation sum), the second is bounded block by block (Cauchy-Schwarz).
// out gets an upper bound of the row's full logit and floor a lower bound.
KERNEL head_coarse(const byte *copy, const int *qx, const float2 *qd, const float *norm,
                   float *out, float *floor, int *count) {
    if (I == 0) *count = 0;
    int r = B * 4 + (T >> 5);
    int lane = T & 31, sub = lane >> 2, tid = lane & 3;
    const byte *row = copy + (size_t)r * HEAD_ROW;
    float acc = 0, slack = 0;
    #pragma unroll 2
    for (int g = 0; g < 8; g++) {
        const byte *group = row + g * HEAD_GROUP;
        int blk = g * 8 + sub;
        unsigned nib = ((const unsigned*)group)[sub * 4 + tid];
        float d = fp16(group + 128 + sub * 2);
        float2 q = qd[blk];
        Act x = load_act(qx + blk * 8, tid, tid + 4);
        int dot = dot_act(nibbles4(nib & 0xffff), nibbles4(nib >> 16), x);
        acc += (float)dot * (16.f * d * q.x);
        if (tid == 0) {
            acc += 7.5f * d * q.y;
            slack += d * (float)group[144 + sub] * norm[blk];
        }
    }
    acc = warp(acc);
    slack = warp(slack) * (1.f / NORM_CODE);
    if (lane == 0) {
        out[r] = acc + slack;
        floor[r] = acc - slack;
    }
}

// List the rows whose upper bound reaches the best lower bound.
KERNEL head_pick(const float *out, const float *floor, const float *best_row, int *count, int *list) {
    int top = (int)best_row[0];
    if (top < 0) return; // nonfinite scores: the final argmax reports them
    if (out[I] >= floor[top]) list[atomicAdd(count, 1)] = I;
}

// One lane's share of a tiled Q8 row times the activations, in the order of
// dp4a_q8_impl: warp() of the 32 lanes is that kernel's result to the last bit.
DEVICE float q8_row_lane(const byte *row, const int *qx, const float2 *qd, int nblk) {
    int lane = T & 31, sub = lane >> 2, tid = lane & 3;
    float acc = 0;
    #pragma unroll 2
    for (int base = 0; base < nblk; base += 8) {
        int blk = base + sub;
        Act x = load_act(qx + blk * 8, tid, tid + 4);
        float dw; int w0, w1;
        q8_pair<true>(row, blk, tid, dw, w0, w1);
        acc = __fadd_rn(acc, __fmul_rn((float)dot_act(w0, w1, x), __fmul_rn(dw, qd[blk].x)));
    }
    return acc;
}

// Replace the bound of each listed row with its full logit. Flat logits can
// list every row: that still costs less than a second, full pass.
KERNEL head_exact(const byte *w, const int *qx, const float2 *qd, const int *count,
                  const int *list, float *out) {
    int slot = B * 4 + (T >> 5);
    if (slot >= *count) return;
    int r = list[slot];
    float s = warp(q8_row_lane(w + (size_t)r * (64 * 34), qx, qd, 64));
    if ((T & 31) == 0) out[r] = s;
}
