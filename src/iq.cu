// IQ2_S (kind 22, 82-byte blocks) and IQ3_S (kind 21, 110-byte blocks) of 256 weights.
// A group is eight consecutive weights: int8 values times one float scale,
// equal to ggml's dequantize_row_iq2_s / dequantize_row_iq3_s.
struct Grid8 { int lo, hi; float d; };

// Negate the bytes of v whose bit is set in the low four bits of s.
DEVICE int apply_signs(unsigned v,unsigned s){
    unsigned m=((s*0x00204081u)&0x01010101u)*0xffu;
    return (int)__vsub4(v^m,m);
}
// Group g (0..31) of an IQ2_S block.
DEVICE Grid8 iq2s_group(const byte *blk,int g){
    int b=g/4, l=g%4;
    int index=blk[2+g]|((blk[66+b]<<(8-2*l))&0x300);
    unsigned long long grid=IQ2S_GRID[index];
    unsigned s=blk[34+g], scale=(blk[74+b]>>(4*(l/2)))&15;
    Grid8 r;
    r.lo=apply_signs((unsigned)grid,s&15);
    r.hi=apply_signs((unsigned)(grid>>32),s>>4);
    r.d=__fmul_rn(__fmul_rn(fp16(blk),__fadd_rn(0.5f,(float)scale)),0.25f);
    return r;
}
// Group g (0..31) of an IQ3_S block.
DEVICE Grid8 iq3s_group(const byte *blk,int g){
    int b=g/4, l=g%4, qh=blk[66+b];
    int i1=blk[2+8*b+2*l]|((qh<<(8-2*l))&256);
    int i2=blk[3+8*b+2*l]|((qh<<(7-2*l))&256);
    unsigned s=blk[74+4*b+l], scale=(blk[106+b/2]>>(4*(b%2)))&15;
    Grid8 r;
    r.lo=apply_signs(IQ3S_GRID[i1],s&15);
    r.hi=apply_signs(IQ3S_GRID[i2],s>>4);
    r.d=__fmul_rn(fp16(blk),(float)(1+2*scale));
    return r;
}
