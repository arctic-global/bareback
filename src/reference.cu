// Test oracle: FP32 activations multiplied by exactly dequantized weights, one
// element at a time. Shares no decoding code with the __dp4a kernels.
DEVICE int iq4(int k){
    unsigned lo=__byte_perm(0xbfad9881u,0xf6eaddcfu,k&7);
    unsigned hi=__byte_perm(0x26190d01u,0x71594535u,k&7);
    return (signed char)(k<8?lo:hi);
}
// Element i of a flattened Q8_0 (8), Q4_K (12), Q5_K (13) or IQ4_XS (23) tensor.
DEVICE float ref_weight(const byte *w,int kind,size_t i){
    if(kind==108){
        const byte *p=w+544*(i/512);
        int b=(i/32)%16, l=i%32;
        return fp16(p+512+2*b)*(signed char)p[b*32+(l%16)/4*8+(l/16)*4+l%4];
    }
    if(kind==8){
        const byte *p=w+34*(i/32);
        return fp16(p)*(signed char)p[2+i%32];
    }
    int size=kind==23?136:(kind==12?144:176);
    const byte *p=w+(i/256)*size;
    int g=(i%256)/32,l=i%32;
    float d=fp16(p);
    if(kind==23){
        int h=*(const unsigned short*)(p+2);
        int sc=((p[4+g/2]>>(4*(g%2)))&15)|(((h>>(g*2))&3)<<4);
        int k=(p[8+16*g+l%16]>>(l/16*4))&15;
        return d*(sc-32)*iq4(k);
    }
    const byte *s=p+4;
    float dm=fp16(p+2);
    const byte *q=p+(kind==12?16:48);
    int a=g<4?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4);
    int m=g<4?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4);
    int k=(q[32*(g/2)+l]>>(4*(g%2)))&15;
    if(kind==13)k|=((p[16+l]>>g)&1)<<4;
    return d*a*k-dm*m;
}
// One warp per row, single position. blockIdx.y selects a routed expert.
KERNEL ref_mv(const byte *w,const float *x,float *y,int n,int rows,int kind,
              const int *experts,int stride){
    int r=B*4+T/32,lane=T%32,e=blockIdx.y;
    if(r>=rows)return;
    size_t row=r+(experts?(size_t)experts[e]*rows:0);
    x+=stride*e;
    float v=0;
    for(int j=lane;j<n;j+=32)v+=x[j]*ref_weight(w,kind,row*n+j);
    v=warp(v);
    if(!lane)y[e*rows+r]=v;
}
KERNEL ref_mix(const float *x,const float *gate,float *out){
    float v=0;
    for(int h=0;h<4;h++){int i=I+h*2048;v+=x[i]*sig(gate[i]);}
    out[I]=v*0.25f;
}

KERNEL stamp(unsigned long long *dst) {
    unsigned long long tick;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tick));
    *dst = tick;
}

// Compare recovery, full acceptance and intermediate prefixes against
// the host implementation with a binary target (3:1) and uniform draft.
KERNEL test_block_decision(const unsigned *data,float *out) {
    __shared__ Rank items[128];
    __shared__ int q[32];
    __shared__ unsigned params[9];
    const unsigned *sample=data+B*5;
    int lane=T%32;
    items[T]=token_rank(lane==0?logf(3.f):0.f,10+lane);
    if(T<32)q[T]=T<16 ? 10+T : __float_as_int(T<18?0.5f:0.f);
    if(T<9)params[T]=T==1?2:(T<5?__float_as_uint(1.f):sample[T-4]);
    __syncthreads();
    block_decide(items,params,q,10+((sample[0]>>(T/32))&1),out+B*9,4);
}
// One thread per group of eight weights of an IQ2_S (22) or IQ3_S (21) tensor.
KERNEL iq_dequant(const byte *w,float *y,int kind,int groups){
    if(I>=groups)return;
    const byte *blk=w+(size_t)(I/32)*(kind==22?82:110);
    Grid8 r=kind==22?iq2s_group(blk,I%32):iq3s_group(blk,I%32);
    for(int j=0;j<8;j++){
        int v=(j<4?r.lo:r.hi)>>(8*(j%4));
        y[8*I+j]=__fmul_rn(r.d,(float)(signed char)v);
    }
}
