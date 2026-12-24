// Muse Glimmer, after llama.cpp's src/models/muse-glimmer.cpp. Dense layers,
// sliding-window layers with RoPE and global layers without. Kernel names
// start with mg_. Activations are FP32 and enter the matrices as Q8 blocks of
// 32 (int8 values, scale, scale times their sum), as in llama.cpp's mmvq.
#define MG_HEADS 32
#define MG_KV 2
#define MG_D 128
#define MG_Q (MG_HEADS*MG_D)
// Stacked q, k and gate rows of one position.
#define MG_QKG (2*MG_Q+MG_KV*MG_D)
#define MG_GATE (MG_Q+MG_KV*MG_D)
#define MG_RING 16384
#define MG_SPLITS 64
#define MG_SPLIT_KEYS 512
#define MG_Q4K 144
#define MG_Q5K 176
// Q6_K blocks padded from 210 to 224 bytes at load, so 16-byte loads align.
#define MG_Q6K 224
#define MG_NEG (-1e30f)

DEVICE float mg_silu(float x){ return x/(1.f+__expf(-x)); }

// One Q8 block of 32 values, one per lane.
DEVICE void mg_q8(float v,int *qx,float2 *qd){
    int lane=T&31;
    float amax=__uint_as_float(__reduce_max_sync(0xffffffff,__float_as_uint(fabsf(v))));
    float d=amax*(1.f/127.f), inv=amax>0.f?127.f/amax:0.f;
    int q=__float2int_rn(v*inv);
    int s=__reduce_add_sync(0xffffffff,q);
    int packed=pack4(q);
    if((lane&3)==0) qx[lane>>2]=packed;
    if(lane==0) *qd=make_float2(d,d*(float)s);
}

// Q8 of x * rsqrt(mean(x^2) + eps) * w, w optional. One block per position.
KERNEL mg_norm_quant(const float *x,const float *w,int *qx,float2 *qd,int n,float eps){
    size_t z=blockIdx.x;
    x+=z*n; qx+=z*(n/4); qd+=z*(n/32);
    pdl_wait();
    pdl_launch_dependents();
    float ss=0.f;
    for(int i=T;i<n;i+=blockDim.x) ss+=x[i]*x[i];
    float r=rsqrtf(sum(ss)/n+eps);
    for(int c=T>>5;c<n/32;c+=blockDim.x>>5){
        int i=c*32+(T&31);
        mg_q8(x[i]*r*(w?w[i]:1.f),qx+c*8,qd+c);
    }
}
// Q8 of x. Warps take blocks of 32; blockIdx.y is the position.
KERNEL mg_quant(const float *x,int *qx,float2 *qd,int n){
    int c=B*(blockDim.x>>5)+(T>>5);
    size_t z=blockIdx.y;
    if(c>=n/32) return;
    pdl_wait();
    pdl_launch_dependents();
    mg_q8(x[z*n+c*32+(T&31)],qx+z*(n/4)+c*8,qd+z*(n/32)+c);
}
// Fused x += rmsnorm(y, 1e-8)*pw, optional drafter feature tap, and next rmsnorm+Q8 quant.
KERNEL __launch_bounds__(1024) mg_post_norm(const float *y,const float *pw,float *x,float *tap,
                                            const float *nw,int *qx,float2 *qd,int n,float eps){
    size_t z=B;
    y+=z*n; x+=z*n;
    pdl_wait();
    pdl_launch_dependents();
    float yv[7], ssy=0.f;
    #pragma unroll
    for(int k=0;k<7;k++){
        int i=k*1024+T;
        float v=i<n?y[i]:0.f;
        yv[k]=v;
        ssy+=v*v;
    }
    float ry=rsqrtf(sum(ssy)/n+1e-8f), ssx=0.f;
    #pragma unroll
    for(int k=0;k<7;k++){
        int i=k*1024+T;
        if(i<n){
            float v=x[i]+yv[k]*ry*pw[i];
            x[i]=v;
            if(tap) tap[z*(5*6656)+i]=v;
            ssx+=v*v;
        }
    }
    if(!nw) return;
    float rx=rsqrtf(sum(ssx)/n+eps);
    qx+=z*(n/4); qd+=z*(n/32);
    for(int c=T>>5;c<n/32;c+=32){
        int i=c*32+(T&31);
        mg_q8(x[i]*rx*nw[i],qx+c*8,qd+c);
    }
}
// Logit scale, then the tanh softcap.
KERNEL mg_logits(float *l,size_t n,float scale,float cap){
    size_t i=(size_t)B*blockDim.x+T;
    pdl_wait();
    pdl_launch_dependents();
    if(i<n) l[i]=cap*tanhf(l[i]*scale/cap);
}
// Index of the largest value of each row (blockIdx.x), lowest index on ties.
KERNEL mg_argmax(const float *x,int n,int *out){
    __shared__ float bv[32];
    __shared__ int bi[32];
    x+=(size_t)B*n;
    pdl_wait();
    pdl_launch_dependents();
    float v=MG_NEG;
    int i=0;
    for(int k=T;k<n;k+=blockDim.x) if(x[k]>v){ v=x[k]; i=k; }
    for(int o=16;o;o>>=1){
        float ov=__shfl_xor_sync(0xffffffff,v,o);
        int oi=__shfl_xor_sync(0xffffffff,i,o);
        if(ov>v||(ov==v&&oi<i)){ v=ov; i=oi; }
    }
    if((T&31)==0){ bv[T>>5]=v; bi[T>>5]=i; }
    __syncthreads();
    if(T<32){
        v=T<(int)(blockDim.x>>5)?bv[T]:MG_NEG;
        i=T<(int)(blockDim.x>>5)?bi[T]:0;
        for(int o=16;o;o>>=1){
            float ov=__shfl_xor_sync(0xffffffff,v,o);
            int oi=__shfl_xor_sync(0xffffffff,i,o);
            if(ov>v||(ov==v&&oi<i)){ v=ov; i=oi; }
        }
        if(T==0) out[B]=i;
    }
}
KERNEL mg_repack_q6k(const byte *src,byte *dst,size_t blocks){
    size_t b=(size_t)B*blockDim.x+T;
    if(b>=blocks) return;
    const byte *s=src+b*210;
    byte *d=dst+b*MG_Q6K;
    for(int i=0;i<210;i++) d[i]=s[i];
}

DEVICE unsigned short mg_to_fp16(float f){
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

// Quantizes padded 224-byte Q6_K superblocks into 144-byte Q4_K superblocks (1 warp per block).
KERNEL mg_q6k_to_q4k(const byte *src,byte *dst,size_t blocks){
    size_t b=(size_t)B*(blockDim.x>>5)+(T>>5);
    if(b>=blocks) return;
    int lane=T&31;
    const byte *s=src+b*MG_Q6K;
    byte *out=dst+b*MG_Q4K;
    float d6=fp16(s+208), val[8], scf[8], mnf[8], max_sc=0.f, max_mn=0.f;
    #pragma unroll
    for(int j=0;j<8;j++){
        int h=j>>2, k=j&3;
        unsigned ql=s[64*h+32*(k&1)+lane], qh=s[128+32*h+lane];
        int q=(int)(((ql>>(4*(k>>1)))&15u)|(((qh>>(2*k))&3u)<<4))-32;
        float v=d6*(float)((const signed char*)(s+192))[2*j+(lane>>4)]*(float)q;
        val[j]=v;
        float vmin=v, vmax=v;
        #pragma unroll
        for(int o=16;o;o>>=1){
            vmin=fminf(vmin,__shfl_xor_sync(0xffffffff,vmin,o));
            vmax=fmaxf(vmax,__shfl_xor_sync(0xffffffff,vmax,o));
        }
        mnf[j]=fmaxf(0.f,-vmin);
        scf[j]=fmaxf(0.f,(vmax+mnf[j])*(1.f/15.f));
        max_sc=fmaxf(max_sc,scf[j]);
        max_mn=fmaxf(max_mn,mnf[j]);
    }
    unsigned short dh=mg_to_fp16(max_sc*(1.f/63.f)), dmh=mg_to_fp16(max_mn*(1.f/63.f));
    if(lane==0){ *(unsigned short*)out=dh; *(unsigned short*)(out+2)=dmh; }
    float df, dmf;
    asm("cvt.f32.f16 %0, %1;" : "=f"(df) : "h"(dh));
    asm("cvt.f32.f16 %0, %1;" : "=f"(dmf) : "h"(dmh));
    int sc[8], mn[8], q4[8];
    #pragma unroll
    for(int j=0;j<8;j++){
        sc[j]=df>0.f?min(63,__float2int_rn(scf[j]/df)):0;
        mn[j]=dmf>0.f?min(63,__float2int_rn(mnf[j]/dmf)):0;
        float dsc=df*(float)sc[j], dmm=dmf*(float)mn[j];
        q4[j]=dsc>0.f?max(0,min(15,__float2int_rn((val[j]+dmm)/dsc))):0;
    }
    if(lane<4){
        out[4+lane]=(byte)((sc[lane]&63)|((sc[lane+4]>>4)<<6));
        out[8+lane]=(byte)((mn[lane]&63)|((mn[lane+4]>>4)<<6));
        out[12+lane]=(byte)((sc[lane+4]&15)|((mn[lane+4]&15)<<4));
    }
    #pragma unroll
    for(int h=0;h<4;h++) out[16+32*h+lane]=(byte)(q4[2*h]|(q4[2*h+1]<<4));
}

// ---- Weights: one block of 32 values (chunk c of a row) ----

DEVICE void mg_q4k_scales(const byte *b,int j,float &dsc,float &dmm){
    const byte *s=b+4;
    int sc,m;
    if(j<4){ sc=s[j]&63; m=s[j+4]&63; }
    else { sc=(s[j+4]&15)|((s[j-4]>>6)<<4); m=(s[j+4]>>4)|((s[j]>>6)<<4); }
    dsc=fp16(b)*(float)sc;
    dmm=fp16(b+2)*(float)m;
}

// Q4_K embedding rows `ids[0..n)` into `x`, RMS-normed when `norm` is nonzero.
KERNEL mg_embed(const int *ids,const byte *embd,float *x,int norm){
    int z=B, id=ids[z];
    const byte *row=embd+(size_t)id*(6656/256)*MG_Q4K;
    x+=(size_t)z*6656;
    int j=T>>5, l=T&31;
    float v[26], ss=0.f;
    #pragma unroll
    for(int b=0;b<26;b++){
        const byte *blk=row+b*MG_Q4K;
        float dsc,dmm;
        mg_q4k_scales(blk,j,dsc,dmm);
        unsigned q=(blk[16+32*(j>>1)+l]>>(4*(j&1)))&15u;
        float y=dsc*(float)q-dmm;
        v[b]=y;
        ss+=y*y;
    }
    float r=norm?rsqrtf(sum(ss)/6656.f+1e-5f):1.f;
    #pragma unroll
    for(int b=0;b<26;b++) x[b*256+T]=v[b]*r;
}
// Q5_K embedding rows `ids[0..n)` into `x`, RMS-normed when `norm` is nonzero.
KERNEL mg_embed_q5k(const int *ids,const byte *embd,float *x,int norm){
    int z=B, id=ids[z];
    const byte *row=embd+(size_t)id*(6656/256)*MG_Q5K;
    x+=(size_t)z*6656;
    int j=T>>5, l=T&31;
    float v[26], ss=0.f;
    #pragma unroll
    for(int b=0;b<26;b++){
        const byte *blk=row+b*MG_Q5K;
        float dsc,dmm;
        mg_q4k_scales(blk,j,dsc,dmm);
        unsigned q=((blk[48+32*(j>>1)+l]>>(4*(j&1)))&15u)|(((blk[16+l]>>j)&1u)<<4);
        float y=dsc*(float)q-dmm;
        v[b]=y;
        ss+=y*y;
    }
    float r=norm?rsqrtf(sum(ss)/6656.f+1e-5f):1.f;
    #pragma unroll
    for(int b=0;b<26;b++) x[b*256+T]=v[b]*r;
}
// Word i (4 values) of chunk c: values 0..15.
DEVICE int mg_q4k_word(const byte *b,int j,int i){
    unsigned u=*(const unsigned*)(b+16+32*(j>>1)+4*i);
    return (int)((u>>(4*(j&1)))&0x0f0f0f0fu);
}
// Word i of chunk c: values -32..31.
DEVICE int mg_q6k_word(const byte *b,int j,int i){
    int h=j>>2,k=j&3;
    unsigned lo=*(const unsigned*)(b+64*h+32*(k&1)+4*i);
    unsigned hi=*(const unsigned*)(b+128+32*h+4*i);
    unsigned q=((lo>>(4*(k>>1)))&0x0f0f0f0fu)|(((hi>>(2*k))&0x03030303u)<<4);
    return (int)__vsubss4(q,0x20202020u);
}
// The two 16-value scales of chunk j, times d.
DEVICE float2 mg_q6k_scales(const byte *b,int j){
    float d=fp16(b+208);
    const signed char *s=(const signed char*)(b+192+2*j);
    return make_float2(d*(float)s[0],d*(float)s[1]);
}

// Dot of chunk c with 32 Q8 activations.
template<int K>
DEVICE float mg_chunk_dot(const byte *row,int c,const int *x,float2 ds){
    int j=c&7;
    const int4 *x4=(const int4*)x;
    int4 xa=x4[0], xb=x4[1];
    int xs[8]={xa.x,xa.y,xa.z,xa.w,xb.x,xb.y,xb.z,xb.w};
    if(K==12){
        const byte *b=row+(size_t)(c>>3)*MG_Q4K;
        const uint4 *q=(const uint4*)(b+16+32*(j>>1));
        uint4 a=__ldg(q), e=__ldg(q+1);
        unsigned u[8]={a.x,a.y,a.z,a.w,e.x,e.y,e.z,e.w};
        int sh=4*(j&1), dot=0;
        #pragma unroll
        for(int i=0;i<8;i++) dot=__dp4a((int)((u[i]>>sh)&0x0f0f0f0fu),xs[i],dot);
        float dsc,dmm;
        mg_q4k_scales(b,j,dsc,dmm);
        return dsc*ds.x*(float)dot-dmm*ds.y;
    }
    if(K==13){
        const byte *b=row+(size_t)(c>>3)*MG_Q5K;
        const uint4 *qh=(const uint4*)(b+16);
        const uint4 *q=(const uint4*)(b+48+32*(j>>1));
        uint4 ha=__ldg(qh), hb=__ldg(qh+1);
        uint4 a=__ldg(q), e=__ldg(q+1);
        unsigned h[8]={ha.x,ha.y,ha.z,ha.w,hb.x,hb.y,hb.z,hb.w};
        unsigned u[8]={a.x,a.y,a.z,a.w,e.x,e.y,e.z,e.w};
        int sh=4*(j&1), dot=0;
        #pragma unroll
        for(int i=0;i<8;i++){
            unsigned w=((u[i]>>sh)&0x0f0f0f0fu)|(((h[i]>>j)&0x01010101u)<<4);
            dot=__dp4a((int)w,xs[i],dot);
        }
        float dsc,dmm;
        mg_q4k_scales(b,j,dsc,dmm);
        return dsc*ds.x*(float)dot-dmm*ds.y;
    }
    const byte *b=row+(size_t)(c>>3)*MG_Q6K;
    int h=j>>2,k=j&3;
    const uint4 *ql=(const uint4*)(b+64*h+32*(k&1));
    const uint4 *qh=(const uint4*)(b+128+32*h);
    uint4 l0=__ldg(ql), l1=__ldg(ql+1), h0=__ldg(qh), h1=__ldg(qh+1);
    unsigned lo[8]={l0.x,l0.y,l0.z,l0.w,l1.x,l1.y,l1.z,l1.w};
    unsigned hi[8]={h0.x,h0.y,h0.z,h0.w,h1.x,h1.y,h1.z,h1.w};
    int d0=0,d1=0;
    #pragma unroll
    for(int i=0;i<8;i++){
        unsigned q=((lo[i]>>(4*(k>>1)))&0x0f0f0f0fu)|(((hi[i]>>(2*k))&0x03030303u)<<4);
        int w=(int)__vsubss4(q,0x20202020u);
        if(i<4) d0=__dp4a(w,xs[i],d0); else d1=__dp4a(w,xs[i],d1);
    }
    float2 sc=mg_q6k_scales(b,j);
    return ds.x*(sc.x*(float)d0+sc.y*(float)d1);
}

template<int K>
DEVICE float mg_row_dot(const byte *w,int r,int cols,const int *qx,const float2 *qd){
    const byte *row=w+(size_t)r*(cols/256)*(K==12?MG_Q4K:(K==13?MG_Q5K:MG_Q6K));
    float acc=0.f;
    #pragma unroll 2
    for(int c=T&31;c<cols/32;c+=32) acc+=mg_chunk_dot<K>(row,c,qx+c*8,qd[c]);
    return warp(acc);
}

// y = W x (+ y when add) for one position. One warp per row.
template<int K>
DEVICE void mg_mv(const byte *w,const int *qx,const float2 *qd,float *y,int cols,int rows,int add){
    int r=B*(blockDim.x>>5)+(T>>5);
    if(r>=rows) return;
    pdl_wait();
    pdl_launch_dependents();
    float s=mg_row_dot<K>(w,r,cols,qx,qd);
    if((T&31)==0) y[r]=(add?y[r]:0.f)+s;
}
KERNEL mg_mv_q4k(const byte *w,const int *qx,const float2 *qd,float *y,int cols,int rows,int add){ mg_mv<12>(w,qx,qd,y,cols,rows,add); }
KERNEL mg_mv_q5k(const byte *w,const int *qx,const float2 *qd,float *y,int cols,int rows,int add){ mg_mv<13>(w,qx,qd,y,cols,rows,add); }
KERNEL mg_mv_q6k(const byte *w,const int *qx,const float2 *qd,float *y,int cols,int rows,int add){ mg_mv<14>(w,qx,qd,y,cols,rows,add); }

// 4 warps per row for short Q6_K matrices (attn_v: 256 rows x 6656 cols).
KERNEL __launch_bounds__(128) mg_mv4_q6k(const byte *w,const int *qx,const float2 *qd,float *y,int cols){
    const byte *row=w+(size_t)B*(cols/256)*MG_Q6K;
    pdl_wait();
    pdl_launch_dependents();
    float acc=0.f;
    for(int c=T;c<cols/32;c+=128) acc+=mg_chunk_dot<14>(row,c,qx+c*8,qd[c]);
    float s=sum(acc);
    if(T==0) y[B]=s;
}

// y = silu(G x) * (U x) for one position, loading activations once for both matrices.
template<int K>
DEVICE void mg_mv_glu(const byte *g,const byte *u,const int *qx,const float2 *qd,float *y,int cols,int rows){
    int r=B*(blockDim.x>>5)+(T>>5);
    if(r>=rows) return;
    size_t stride=(size_t)(cols/256)*(K==12?MG_Q4K:(K==13?MG_Q5K:MG_Q6K));
    const byte *rg=g+(size_t)r*stride, *ru=u+(size_t)r*stride;
    pdl_wait();
    pdl_launch_dependents();
    float a=0.f, b=0.f;
    #pragma unroll 2
    for(int c=T&31;c<cols/32;c+=32){
        const int4 *x4=(const int4*)(qx+c*8);
        int4 xa=__ldg(x4), xb=__ldg(x4+1);
        int xs[8]={xa.x,xa.y,xa.z,xa.w,xb.x,xb.y,xb.z,xb.w};
        float2 ds=__ldg(qd+c);
        if(K==12){
            int j=c&7, sh=4*(j&1), dg=0, du=0;
            const byte *bg=rg+(size_t)(c>>3)*MG_Q4K, *bu=ru+(size_t)(c>>3)*MG_Q4K;
            uint4 ga=__ldg((const uint4*)(bg+16+32*(j>>1))), gb=__ldg((const uint4*)(bg+32+32*(j>>1)));
            uint4 ua=__ldg((const uint4*)(bu+16+32*(j>>1))), ub=__ldg((const uint4*)(bu+32+32*(j>>1)));
            unsigned gu[8]={ga.x,ga.y,ga.z,ga.w,gb.x,gb.y,gb.z,gb.w};
            unsigned uu[8]={ua.x,ua.y,ua.z,ua.w,ub.x,ub.y,ub.z,ub.w};
            #pragma unroll
            for(int i=0;i<8;i++){
                dg=__dp4a((int)((gu[i]>>sh)&0x0f0f0f0fu),xs[i],dg);
                du=__dp4a((int)((uu[i]>>sh)&0x0f0f0f0fu),xs[i],du);
            }
            float gs,gm,us,um;
            mg_q4k_scales(bg,j,gs,gm);
            mg_q4k_scales(bu,j,us,um);
            a+=gs*ds.x*(float)dg-gm*ds.y;
            b+=us*ds.x*(float)du-um*ds.y;
        } else if(K==13){
            int j=c&7, sh=4*(j&1), dg=0, du=0;
            const byte *bg=rg+(size_t)(c>>3)*MG_Q5K, *bu=ru+(size_t)(c>>3)*MG_Q5K;
            uint4 gha=__ldg((const uint4*)(bg+16)), ghb=__ldg((const uint4*)(bg+32));
            uint4 ga=__ldg((const uint4*)(bg+48+32*(j>>1))), gb=__ldg((const uint4*)(bg+64+32*(j>>1)));
            uint4 uha=__ldg((const uint4*)(bu+16)), uhb=__ldg((const uint4*)(bu+32));
            uint4 ua=__ldg((const uint4*)(bu+48+32*(j>>1))), ub=__ldg((const uint4*)(bu+64+32*(j>>1)));
            unsigned gh[8]={gha.x,gha.y,gha.z,gha.w,ghb.x,ghb.y,ghb.z,ghb.w};
            unsigned gu[8]={ga.x,ga.y,ga.z,ga.w,gb.x,gb.y,gb.z,gb.w};
            unsigned uh[8]={uha.x,uha.y,uha.z,uha.w,uhb.x,uhb.y,uhb.z,uhb.w};
            unsigned uu[8]={ua.x,ua.y,ua.z,ua.w,ub.x,ub.y,ub.z,ub.w};
            #pragma unroll
            for(int i=0;i<8;i++){
                unsigned gw=((gu[i]>>sh)&0x0f0f0f0fu)|(((gh[i]>>j)&0x01010101u)<<4);
                unsigned uw=((uu[i]>>sh)&0x0f0f0f0fu)|(((uh[i]>>j)&0x01010101u)<<4);
                dg=__dp4a((int)gw,xs[i],dg);
                du=__dp4a((int)uw,xs[i],du);
            }
            float gs,gm,us,um;
            mg_q4k_scales(bg,j,gs,gm);
            mg_q4k_scales(bu,j,us,um);
            a+=gs*ds.x*(float)dg-gm*ds.y;
            b+=us*ds.x*(float)du-um*ds.y;
        } else {
            a+=mg_chunk_dot<K>(rg,c,qx+c*8,ds);
            b+=mg_chunk_dot<K>(ru,c,qx+c*8,ds);
        }
    }
    a=warp(a); b=warp(b);
    if((T&31)==0) y[r]=mg_silu(a)*b;
}
KERNEL mg_glu_q4k(const byte *g,const byte *u,const int *qx,const float2 *qd,float *y,int cols,int rows){ mg_mv_glu<12>(g,u,qx,qd,y,cols,rows); }
KERNEL mg_glu_q5k(const byte *g,const byte *u,const int *qx,const float2 *qd,float *y,int cols,int rows){ mg_mv_glu<13>(g,u,qx,qd,y,cols,rows); }
KERNEL mg_glu_q6k(const byte *g,const byte *u,const int *qx,const float2 *qd,float *y,int cols,int rows){ mg_mv_glu<14>(g,u,qx,qd,y,cols,rows); }

// ---- Prompt matrices: int8 tensor cores, 16 rows per warp, 64 positions per block ----

#define MG_STAGE_INTS (8*8+4)
#define MG_SCALE_ROW 10

DEVICE void mg_mma32(int v[4],const int a[4],int b0,int b1){
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};"
        : "=r"(v[0]),"=r"(v[1]),"=r"(v[2]),"=r"(v[3])
        : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
}
DEVICE void mg_mma16(int v[4],int a0,int a1,int b0){
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {0,0,0,0};"
        : "=r"(v[0]),"=r"(v[1]),"=r"(v[2]),"=r"(v[3])
        : "r"(a0),"r"(a1),"r"(b0));
}

// NVFP4 superblocks of 256 values, repacked at load: 128 bytes of e2m1
// codes (two per byte, low nibble first) and 16 FP8 E4M3 scales, one per 16
// values. Codes become int8 twice their value, so a matrix's scale is half
// its global scale.
#define MG_F4 4
DEVICE float mg_e4m3(unsigned b){
    unsigned e=(b>>3)&15, m=b&7;
    float v=e?__uint_as_float(((e+120)<<23)|(m<<20)):m*(1.f/512.f);
    return (b&128)?-v:v;
}
// Values 4i..4i+3 of chunk j as int8.
DEVICE int mg_f4_word(const byte *b,int j,int i){
    unsigned q=*(const unsigned short*)(b+16*j+2*i);
    unsigned sel=q&0x7777u, sign=(q&0x8888u)>>1;
    unsigned pos=__byte_perm(0x03020100u,0x0C080604u,sel);
    unsigned neg=__byte_perm(0xFDFEFF00u,0xF4F8FAFCu,sel);
    return (int)__byte_perm(pos,neg,0x3210u|sign);
}
DEVICE float2 mg_f4_scales(const byte *b,int j){
    return make_float2(mg_e4m3(b[128+2*j]),mg_e4m3(b[129+2*j]));
}

// Evaluates one staged superblock (256 cols) of b0 (row g) and b1 (row g+8)
// against `live` groups of 8 positions starting at group `n0`.
template<int K,int MAX_LIVE> struct MgSbSmem;

template<int MAX_LIVE> struct MgSbSmem<12,MAX_LIVE> {
    static DEVICE void run(float acc[MAX_LIVE][4],const byte *b0,const byte *b1,
                           const int (*sx)[MG_STAGE_INTS],const float2 (*se)[MG_SCALE_ROW],
                           int g,int t,int n0,int live){
        float d0=fp16(b0), dm0=fp16(b0+2), d1=fp16(b1), dm1=fp16(b1+2);
        const byte *s0=b0+4, *s1=b1+4;
        #pragma unroll
        for(int h=0;h<4;h++){
            unsigned q0a=*(const unsigned*)(b0+16+32*h+4*t), q0b=*(const unsigned*)(b0+32+32*h+4*t);
            unsigned q1a=*(const unsigned*)(b1+16+32*h+4*t), q1b=*(const unsigned*)(b1+32+32*h+4*t);
            #pragma unroll
            for(int sub=0;sub<2;sub++){
                int j=2*h+sub, sh=4*sub;
                int a[4]={(int)((q0a>>sh)&0x0f0f0f0fu),(int)((q1a>>sh)&0x0f0f0f0fu),
                          (int)((q0b>>sh)&0x0f0f0f0fu),(int)((q1b>>sh)&0x0f0f0f0fu)};
                int sc0=j<4?(s0[j]&63):((s0[j+4]&15)|((s0[j-4]>>6)<<4));
                int m0 =j<4?(s0[j+4]&63):((s0[j+4]>>4)|((s0[j]>>6)<<4));
                int sc1=j<4?(s1[j]&63):((s1[j+4]&15)|((s1[j-4]>>6)<<4));
                int m1 =j<4?(s1[j+4]&63):((s1[j+4]>>4)|((s1[j]>>6)<<4));
                float ds0=d0*(float)sc0, ms0=dm0*(float)m0, ds1=d1*(float)sc1, ms1=dm1*(float)m1;
                #pragma unroll
                for(int n=0;n<MAX_LIVE;n++){
                    if(n>=live) break;
                    int ng=n0+n;
                    const int *b=sx[8*ng+g]+j*8;
                    int v[4];
                    mg_mma32(v,a,b[t],b[t+4]);
                    float2 e0=se[8*ng+2*t][j], e1=se[8*ng+2*t+1][j];
                    acc[n][0]+=v[0]*(ds0*e0.x)-ms0*e0.y;
                    acc[n][1]+=v[1]*(ds0*e1.x)-ms0*e1.y;
                    acc[n][2]+=v[2]*(ds1*e0.x)-ms1*e0.y;
                    acc[n][3]+=v[3]*(ds1*e1.x)-ms1*e1.y;
                }
            }
        }
    }
};

template<int MAX_LIVE> struct MgSbSmem<13,MAX_LIVE> {
    static DEVICE void run(float acc[MAX_LIVE][4],const byte *b0,const byte *b1,
                           const int (*sx)[MG_STAGE_INTS],const float2 (*se)[MG_SCALE_ROW],
                           int g,int t,int n0,int live){
        float d0=fp16(b0), dm0=fp16(b0+2), d1=fp16(b1), dm1=fp16(b1+2);
        const byte *s0=b0+4, *s1=b1+4;
        unsigned h0a=*(const unsigned*)(b0+16+4*t), h0b=*(const unsigned*)(b0+32+4*t);
        unsigned h1a=*(const unsigned*)(b1+16+4*t), h1b=*(const unsigned*)(b1+32+4*t);
        #pragma unroll
        for(int h=0;h<4;h++){
            unsigned q0a=*(const unsigned*)(b0+48+32*h+4*t), q0b=*(const unsigned*)(b0+64+32*h+4*t);
            unsigned q1a=*(const unsigned*)(b1+48+32*h+4*t), q1b=*(const unsigned*)(b1+64+32*h+4*t);
            #pragma unroll
            for(int sub=0;sub<2;sub++){
                int j=2*h+sub, sh=4*sub;
                int a[4]={
                    (int)(((q0a>>sh)&0x0f0f0f0fu)|(((h0a>>j)&0x01010101u)<<4)),
                    (int)(((q1a>>sh)&0x0f0f0f0fu)|(((h1a>>j)&0x01010101u)<<4)),
                    (int)(((q0b>>sh)&0x0f0f0f0fu)|(((h0b>>j)&0x01010101u)<<4)),
                    (int)(((q1b>>sh)&0x0f0f0f0fu)|(((h1b>>j)&0x01010101u)<<4))
                };
                int sc0=j<4?(s0[j]&63):((s0[j+4]&15)|((s0[j-4]>>6)<<4));
                int m0 =j<4?(s0[j+4]&63):((s0[j+4]>>4)|((s0[j]>>6)<<4));
                int sc1=j<4?(s1[j]&63):((s1[j+4]&15)|((s1[j-4]>>6)<<4));
                int m1 =j<4?(s1[j+4]&63):((s1[j+4]>>4)|((s1[j]>>6)<<4));
                float ds0=d0*(float)sc0, ms0=dm0*(float)m0, ds1=d1*(float)sc1, ms1=dm1*(float)m1;
                #pragma unroll
                for(int n=0;n<MAX_LIVE;n++){
                    if(n>=live) break;
                    int ng=n0+n;
                    const int *b=sx[8*ng+g]+j*8;
                    int v[4];
                    mg_mma32(v,a,b[t],b[t+4]);
                    float2 e0=se[8*ng+2*t][j], e1=se[8*ng+2*t+1][j];
                    acc[n][0]+=v[0]*(ds0*e0.x)-ms0*e0.y;
                    acc[n][1]+=v[1]*(ds0*e1.x)-ms0*e1.y;
                    acc[n][2]+=v[2]*(ds1*e0.x)-ms1*e0.y;
                    acc[n][3]+=v[3]*(ds1*e1.x)-ms1*e1.y;
                }
            }
        }
    }
};

template<int MAX_LIVE> struct MgSbSmem<14,MAX_LIVE> {
    static DEVICE void run(float acc[MAX_LIVE][4],const byte *b0,const byte *b1,
                           const int (*sx)[MG_STAGE_INTS],const float2 (*se)[MG_SCALE_ROW],
                           int g,int t,int n0,int live){
        float d0=fp16(b0+208), d1=fp16(b1+208);
        const signed char *sc0=(const signed char*)(b0+192), *sc1=(const signed char*)(b1+192);
        #pragma unroll
        for(int h=0;h<2;h++){
            unsigned hi0a=*(const unsigned*)(b0+128+32*h+4*t), hi0b=*(const unsigned*)(b0+144+32*h+4*t);
            unsigned hi1a=*(const unsigned*)(b1+128+32*h+4*t), hi1b=*(const unsigned*)(b1+144+32*h+4*t);
            unsigned lo0_0a=*(const unsigned*)(b0+64*h+4*t), lo0_0b=*(const unsigned*)(b0+64*h+16+4*t);
            unsigned lo0_1a=*(const unsigned*)(b0+64*h+32+4*t), lo0_1b=*(const unsigned*)(b0+64*h+48+4*t);
            unsigned lo1_0a=*(const unsigned*)(b1+64*h+4*t), lo1_0b=*(const unsigned*)(b1+64*h+16+4*t);
            unsigned lo1_1a=*(const unsigned*)(b1+64*h+32+4*t), lo1_1b=*(const unsigned*)(b1+64*h+48+4*t);
            #pragma unroll
            for(int k=0;k<4;k++){
                int j=4*h+k, shl=4*(k>>1), shh=2*k;
                unsigned l0a=(k&1)?lo0_1a:lo0_0a, l0b=(k&1)?lo0_1b:lo0_0b;
                unsigned l1a=(k&1)?lo1_1a:lo1_0a, l1b=(k&1)?lo1_1b:lo1_0b;
                int lo0=(int)__vsubss4(((l0a>>shl)&0x0f0f0f0fu)|(((hi0a>>shh)&0x03030303u)<<4),0x20202020u);
                int hi0=(int)__vsubss4(((l0b>>shl)&0x0f0f0f0fu)|(((hi0b>>shh)&0x03030303u)<<4),0x20202020u);
                int lo1=(int)__vsubss4(((l1a>>shl)&0x0f0f0f0fu)|(((hi1a>>shh)&0x03030303u)<<4),0x20202020u);
                int hi1=(int)__vsubss4(((l1b>>shl)&0x0f0f0f0fu)|(((hi1b>>shh)&0x03030303u)<<4),0x20202020u);
                int s0a=sc0[2*j], s0b=sc0[2*j+1], s1a=sc1[2*j], s1b=sc1[2*j+1];
                #pragma unroll
                for(int n=0;n<MAX_LIVE;n++){
                    if(n>=live) break;
                    int ng=n0+n;
                    const int *b=sx[8*ng+g]+j*8;
                    int v[4],w[4];
                    mg_mma16(v,lo0,lo1,b[t]);
                    mg_mma16(w,hi0,hi1,b[t+4]);
                    float e0=se[8*ng+2*t][j].x, e1=se[8*ng+2*t+1][j].x;
                    acc[n][0]+=(float)(s0a*v[0]+s0b*w[0])*(d0*e0);
                    acc[n][1]+=(float)(s0a*v[1]+s0b*w[1])*(d0*e1);
                    acc[n][2]+=(float)(s1a*v[2]+s1b*w[2])*(d1*e0);
                    acc[n][3]+=(float)(s1a*v[3]+s1b*w[3])*(d1*e1);
                }
            }
        }
    }
};

template<int MAX_LIVE> struct MgSbSmem<MG_F4,MAX_LIVE> {
    static DEVICE void run(float acc[MAX_LIVE][4],const byte *b0,const byte *b1,
                           const int (*sx)[MG_STAGE_INTS],const float2 (*se)[MG_SCALE_ROW],
                           int g,int t,int n0,int live){
        #pragma unroll
        for(int j=0;j<8;j++){
            int lo0=mg_f4_word(b0,j,t), lo1=mg_f4_word(b1,j,t);
            int hi0=mg_f4_word(b0,j,t+4), hi1=mg_f4_word(b1,j,t+4);
            float2 s0=mg_f4_scales(b0,j), s1=mg_f4_scales(b1,j);
            #pragma unroll
            for(int n=0;n<MAX_LIVE;n++){
                if(n>=live) break;
                int ng=n0+n;
                const int *b=sx[8*ng+g]+j*8;
                int v[4],w[4];
                mg_mma16(v,lo0,lo1,b[t]);
                mg_mma16(w,hi0,hi1,b[t+4]);
                float e0=se[8*ng+2*t][j].x, e1=se[8*ng+2*t+1][j].x;
                acc[n][0]+=(s0.x*v[0]+s0.y*w[0])*e0;
                acc[n][1]+=(s0.x*v[1]+s0.y*w[1])*e1;
                acc[n][2]+=(s1.x*v[2]+s1.y*w[2])*e0;
                acc[n][3]+=(s1.x*v[3]+s1.y*w[3])*e1;
            }
        }
    }
};

template<int K,int MAX_LIVE>
DEVICE void mg_sb_smem(float acc[MAX_LIVE][4],const byte *b0,const byte *b1,
                       const int (*sx)[MG_STAGE_INTS],const float2 (*se)[MG_SCALE_ROW],
                       int g,int t,int n0,int live){
    MgSbSmem<K,MAX_LIVE>::run(acc,b0,b1,sx,se,g,t,n0,live);
}

// 16-byte units of one superblock in the file and in shared memory. Q6_K
// rows are spaced 240 bytes apart there so the fragment loads avoid bank conflicts.
template<int K> struct MgUnits { static const int file=9, smem=9; };
template<> struct MgUnits<13> { static const int file=11, smem=11; };
template<> struct MgUnits<14> { static const int file=14, smem=15; };

DEVICE void mg_cp16(void *dst,const void *src,bool valid){
    unsigned d=(unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d),"l"(src),"r"(valid?16:0));
}
DEVICE void mg_cp_commit(){ asm volatile("cp.async.commit_group;"); }

// One stage of the batched matrix kernel: a superblock of the block's rows
// and of the activations of its positions.
struct MgStage {
    uint4 *w;
    int (*x)[MG_STAGE_INTS];
    float2 (*e)[MG_SCALE_ROW];
};
template<int K>
DEVICE MgStage mg_stage_at(uint4 *base,int tile,int room,int which){
    const int bytes=tile*MgUnits<K>::smem*16+room*(MG_STAGE_INTS*4+MG_SCALE_ROW*8);
    byte *p=(byte*)base+which*bytes;
    MgStage st;
    st.w=(uint4*)p;
    st.x=(int(*)[MG_STAGE_INTS])(p+tile*MgUnits<K>::smem*16);
    st.e=(float2(*)[MG_SCALE_ROW])(p+tile*MgUnits<K>::smem*16+room*MG_STAGE_INTS*4);
    return st;
}
// Starts copying superblock s into a stage.
template<int K>
DEVICE void mg_issue(MgStage st,const byte *w,size_t stride,int row0,int rows,int tile,
                     const int *qx,const float2 *qd,int cols,int z,int n,int room,int s){
    const int U=MgUnits<K>::file, S=MgUnits<K>::smem;
    for(int i=T;i<tile*U;i+=blockDim.x){
        int r=i/U, u=i%U;
        bool ok=row0+r<rows;
        mg_cp16(st.w+r*S+u,w+(ok?(size_t)(row0+r)*stride+(size_t)s*16*U+16*u:0),ok);
    }
    for(int i=T;i<room*16;i+=blockDim.x){
        int p=i>>4, u=i&15;
        bool ok=z+p<n;
        mg_cp16(st.x[p]+4*u,qx+(ok?(size_t)(z+p)*(cols/4)+s*64+4*u:0),ok);
    }
    for(int i=T;i<room*4;i+=blockDim.x){
        int p=i>>2, u=i&3;
        bool ok=z+p<n;
        mg_cp16(st.e[p]+2*u,qd+(ok?(size_t)(z+p)*(cols/32)+s*8+2*u:0),ok);
    }
    mg_cp_commit();
}

// y[p*ys+r] = W x_p for n positions: 16 rows per warp, up to 64 positions
// per block. Two stages in shared memory: the next superblock of weights and
// activations is copied while the current one is used. Each stage holds the
// weights and the activations of min(n, 64) positions rounded up to 8.
// With gridDim.z > 1 each block takes a share of the superblocks and adds its
// sums to y, which starts at zero.
// N_SPLIT warps share each 16-row group across subsets of the 64 positions
// (N_SPLIT=1 for n <= 32, N_SPLIT=4 -> 512 threads = 16 warps/CTA for prefill).
template<int K,int MAX_LIVE,int N_SPLIT>
DEVICE void mg_mm(const byte *w,const int *qx,const float2 *qd,float *y,int cols,int rows,int n,int ys,float scale=1.f){
    extern __shared__ __align__(16) uint4 dyn[];
    const int S=MgUnits<K>::smem;
    int lane=T&31, g=lane>>2, t=lane&3, wi=T>>5;
    int wi_m=wi/N_SPLIT, wi_n=wi%N_SPLIT;
    int tile=(blockDim.x/N_SPLIT)>>1, row0=B*tile, row=row0+wi_m*16;
    int z=blockIdx.y*64, nsb=cols/256, n0=MAX_LIVE*wi_n;
    int rem=n-z-8*n0, live=rem>0?min(MAX_LIVE,(rem+7)/8):0;
    int room=8*min(MAX_LIVE*N_SPLIT,(n+7)/8);
    size_t stride=(size_t)nsb*16*MgUnits<K>::file;
    int per=(nsb+gridDim.z-1)/gridDim.z, first=blockIdx.z*per, last=min(nsb,first+per);
    MgStage st[2]={mg_stage_at<K>(dyn,tile,room,0),mg_stage_at<K>(dyn,tile,room,1)};
    if(first<last) mg_issue<K>(st[first&1],w,stride,row0,rows,tile,qx,qd,cols,z,n,room,first);
    float acc[MAX_LIVE][4]={};
    for(int s=first;s<last;s++){
        if(s+1<last){
            mg_issue<K>(st[(s+1)&1],w,stride,row0,rows,tile,qx,qd,cols,z,n,room,s+1);
            asm volatile("cp.async.wait_group 1;");
        } else asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        MgStage c=st[s&1];
        const byte *b0=(const byte*)(c.w+(wi_m*16+g)*S), *b1=(const byte*)(c.w+(wi_m*16+g+8)*S);
        mg_sb_smem<K,MAX_LIVE>(acc,b0,b1,c.x,c.e,g,t,n0,live);
        __syncthreads();
    }
    if(row>=rows||live<=0) return;
    bool add=gridDim.z>1;
    #pragma unroll
    for(int n2=0;n2<MAX_LIVE;n2++){
        int p=z+8*(n0+n2)+2*t;
        float *y0=y+(size_t)p*ys+row+g, *y1=y0+ys;
        float a0=scale*acc[n2][0], a1=scale*acc[n2][1], a2=scale*acc[n2][2], a3=scale*acc[n2][3];
        if(p<n){ if(add){ atomicAdd(y0,a0); atomicAdd(y0+8,a2); } else { y0[0]=a0; y0[8]=a2; } }
        if(p+1<n){ if(add){ atomicAdd(y1,a1); atomicAdd(y1+8,a3); } else { y1[0]=a1; y1[8]=a3; } }
    }
}
KERNEL __launch_bounds__(256) mg_mm_q4k(const byte *w,const int *qx,const float2 *qd,float *y,int cols,int rows,int n,int ys){ mg_mm<12,4,2>(w,qx,qd,y,cols,rows,n,ys); }
KERNEL __launch_bounds__(256) mg_mm128_q4k(const byte *w,const int *qx,const float2 *qd,float *y,int cols,int rows,int n,int ys){ mg_mm<12,8,1>(w,qx,qd,y,cols,rows,n,ys); }
KERNEL __launch_bounds__(256) mg_mm_q5k(const byte *w,const int *qx,const float2 *qd,float *y,int cols,int rows,int n,int ys){ mg_mm<13,4,2>(w,qx,qd,y,cols,rows,n,ys); }
KERNEL __launch_bounds__(256) mg_mm_q6k(const byte *w,const int *qx,const float2 *qd,float *y,int cols,int rows,int n,int ys){ mg_mm<14,4,2>(w,qx,qd,y,cols,rows,n,ys); }
KERNEL __launch_bounds__(256) mg_mm_f4(const byte *w,const int *qx,const float2 *qd,float *y,int cols,int rows,int n,int ys,float scale){ mg_mm<MG_F4,4,2>(w,qx,qd,y,cols,rows,n,ys,scale); }
KERNEL __launch_bounds__(128) mg_mm16_q4k(const byte *w,const int *qx,const float2 *qd,float *y,int cols,int rows,int n,int ys){ mg_mm<12,2,1>(w,qx,qd,y,cols,rows,n,ys); }
KERNEL __launch_bounds__(128) mg_mm16_q5k(const byte *w,const int *qx,const float2 *qd,float *y,int cols,int rows,int n,int ys){ mg_mm<13,2,1>(w,qx,qd,y,cols,rows,n,ys); }
KERNEL __launch_bounds__(128) mg_mm16_q6k(const byte *w,const int *qx,const float2 *qd,float *y,int cols,int rows,int n,int ys){ mg_mm<14,2,1>(w,qx,qd,y,cols,rows,n,ys); }
KERNEL __launch_bounds__(128) mg_mm16_f4(const byte *w,const int *qx,const float2 *qd,float *y,int cols,int rows,int n,int ys,float scale){ mg_mm<MG_F4,2,1>(w,qx,qd,y,cols,rows,n,ys,scale); }
KERNEL __launch_bounds__(128) mg_mm32_q4k(const byte *w,const int *qx,const float2 *qd,float *y,int cols,int rows,int n,int ys){ mg_mm<12,4,1>(w,qx,qd,y,cols,rows,n,ys); }
KERNEL __launch_bounds__(128) mg_mm32_q5k(const byte *w,const int *qx,const float2 *qd,float *y,int cols,int rows,int n,int ys){ mg_mm<13,4,1>(w,qx,qd,y,cols,rows,n,ys); }
KERNEL __launch_bounds__(128) mg_mm32_q6k(const byte *w,const int *qx,const float2 *qd,float *y,int cols,int rows,int n,int ys){ mg_mm<14,4,1>(w,qx,qd,y,cols,rows,n,ys); }

// Fused cp.async SwiGLU + Q8 quant: R2 output rows per CTA (R2 gate + R2 up),
// up to 64 positions per blockIdx.y split across N_SPLIT warps per m-group.
template<int K,int R2>
DEVICE void mg_issue_glu(MgStage st,const byte *wg,const byte *wu,size_t stride,int row0,
                         const int *qx,const float2 *qd,int cols,int z,int n,int room,int s){
    const int U=MgUnits<K>::file, S=MgUnits<K>::smem;
    for(int i=T;i<2*R2*U;i+=blockDim.x){
        int r=i/U, u=i%U;
        const byte *base=r<R2?wg+(size_t)(row0+r)*stride:wu+(size_t)(row0+r-R2)*stride;
        mg_cp16(st.w+r*S+u,base+(size_t)s*16*U+16*u,true);
    }
    for(int i=T;i<room*16;i+=blockDim.x){
        int p=i>>4, u=i&15;
        bool ok=z+p<n;
        mg_cp16(st.x[p]+4*u,qx+(ok?(size_t)(z+p)*(cols/4)+s*64+4*u:0),ok);
    }
    for(int i=T;i<room*4;i+=blockDim.x){
        int p=i>>2, u=i&3;
        bool ok=z+p<n;
        mg_cp16(st.e[p]+2*u,qd+(ok?(size_t)(z+p)*(cols/32)+s*8+2*u:0),ok);
    }
    mg_cp_commit();
}

template<int K,int R2,int MAX_LIVE,int N_SPLIT>
DEVICE void mg_mm_glu(const byte *wg,const byte *wu,const int *qx,const float2 *qd,int *qxo,float2 *qdo,int cols,int rows,int n,float sg=1.f,float su=1.f){
    extern __shared__ __align__(16) uint4 dyn[];
    const int S=MgUnits<K>::smem, MG=R2/16, CH=R2/32;
    int lane=T&31, g=lane>>2, t=lane&3, wi=T>>5, warps=blockDim.x>>5;
    int wi_m=wi/N_SPLIT, wi_n=wi%N_SPLIT, row0=B*R2, z=blockIdx.y*64;
    int nsb=cols/256, n0=MAX_LIVE*wi_n;
    int rem=n-z-8*n0, live=rem>0?min(MAX_LIVE,(rem+7)/8):0;
    int room=8*min(MAX_LIVE*N_SPLIT,(n+7)/8);
    size_t stride=(size_t)nsb*16*MgUnits<K>::file;
    MgStage st[2]={mg_stage_at<K>(dyn,2*R2,room,0),mg_stage_at<K>(dyn,2*R2,room,1)};
    mg_issue_glu<K,R2>(st[0],wg,wu,stride,row0,qx,qd,cols,z,n,room,0);
    float acc[MAX_LIVE][4]={};
    for(int s=0;s<nsb;s++){
        if(s+1<nsb){
            mg_issue_glu<K,R2>(st[(s+1)&1],wg,wu,stride,row0,qx,qd,cols,z,n,room,s+1);
            asm volatile("cp.async.wait_group 1;");
        } else asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        MgStage c=st[s&1];
        const byte *b0=(const byte*)(c.w+(wi_m*16+g)*S), *b1=b0+8*S*16;
        mg_sb_smem<K,MAX_LIVE>(acc,b0,b1,c.x,c.e,g,t,n0,live);
        __syncthreads();
    }
    float (*out)[2][R2+1]=(float(*)[2][R2+1])dyn;
    int side=wi_m/MG, col=(wi_m%MG)*16+g, cnt=min(64,n-z);
    float sc=side?su:sg;
    if(live>0){
        #pragma unroll
        for(int n2=0;n2<MAX_LIVE;n2++){
            int lp=8*(n0+n2)+2*t;
            if(lp<cnt){ out[lp][side][col]=sc*acc[n2][0]; out[lp][side][col+8]=sc*acc[n2][2]; }
            if(lp+1<cnt){ out[lp+1][side][col]=sc*acc[n2][1]; out[lp+1][side][col+8]=sc*acc[n2][3]; }
        }
    }
    __syncthreads();
    for(int idx=wi;idx<CH*cnt;idx+=warps){
        int lp=idx/CH, h=idx%CH, p=z+lp, c=32*h+lane;
        mg_q8(mg_silu(out[lp][0][c])*out[lp][1][c],qxo+(size_t)p*(rows/4)+(B*CH+h)*8,qdo+(size_t)p*(rows/32)+B*CH+h);
    }
}
KERNEL __launch_bounds__(128) mg_mm16_glu_q4k(const byte *wg,const byte *wu,const int *qx,const float2 *qd,int *qxo,float2 *qdo,int cols,int rows,int n){ mg_mm_glu<12,32,2,1>(wg,wu,qx,qd,qxo,qdo,cols,rows,n); }
KERNEL __launch_bounds__(128) mg_mm16_glu_q5k(const byte *wg,const byte *wu,const int *qx,const float2 *qd,int *qxo,float2 *qdo,int cols,int rows,int n){ mg_mm_glu<13,32,2,1>(wg,wu,qx,qd,qxo,qdo,cols,rows,n); }
KERNEL __launch_bounds__(128) mg_mm16_glu_q6k(const byte *wg,const byte *wu,const int *qx,const float2 *qd,int *qxo,float2 *qdo,int cols,int rows,int n){ mg_mm_glu<14,32,2,1>(wg,wu,qx,qd,qxo,qdo,cols,rows,n); }
KERNEL __launch_bounds__(128) mg_mm16_glu_f4(const byte *wg,const byte *wu,const int *qx,const float2 *qd,int *qxo,float2 *qdo,int cols,int rows,int n,float sg,float su){ mg_mm_glu<MG_F4,32,2,1>(wg,wu,qx,qd,qxo,qdo,cols,rows,n,sg,su); }
KERNEL __launch_bounds__(128) mg_mm32_glu_q4k(const byte *wg,const byte *wu,const int *qx,const float2 *qd,int *qxo,float2 *qdo,int cols,int rows,int n){ mg_mm_glu<12,32,4,1>(wg,wu,qx,qd,qxo,qdo,cols,rows,n); }
KERNEL __launch_bounds__(128) mg_mm32_glu_q5k(const byte *wg,const byte *wu,const int *qx,const float2 *qd,int *qxo,float2 *qdo,int cols,int rows,int n){ mg_mm_glu<13,32,4,1>(wg,wu,qx,qd,qxo,qdo,cols,rows,n); }
KERNEL __launch_bounds__(128) mg_mm32_glu_q6k(const byte *wg,const byte *wu,const int *qx,const float2 *qd,int *qxo,float2 *qdo,int cols,int rows,int n){ mg_mm_glu<14,32,4,1>(wg,wu,qx,qd,qxo,qdo,cols,rows,n); }
KERNEL __launch_bounds__(256) mg_mm_glu_q4k(const byte *wg,const byte *wu,const int *qx,const float2 *qd,int *qxo,float2 *qdo,int cols,int rows,int n){ mg_mm_glu<12,64,8,1>(wg,wu,qx,qd,qxo,qdo,cols,rows,n); }
KERNEL __launch_bounds__(256) mg_mm_glu_q5k(const byte *wg,const byte *wu,const int *qx,const float2 *qd,int *qxo,float2 *qdo,int cols,int rows,int n){ mg_mm_glu<13,32,4,2>(wg,wu,qx,qd,qxo,qdo,cols,rows,n); }
KERNEL __launch_bounds__(256) mg_mm_glu_q6k(const byte *wg,const byte *wu,const int *qx,const float2 *qd,int *qxo,float2 *qdo,int cols,int rows,int n){ mg_mm_glu<14,32,4,2>(wg,wu,qx,qd,qxo,qdo,cols,rows,n); }

// ---- Small-batch matrices (n <= 4): 1 warp per row, coalesced weight loads ----

template<int K>
DEVICE void mg_decode_chunk(const byte *row,int c,int wq[8],float &s0,float &s1){
    int j=c&7;
    if(K==12){
        const byte *b=row+(size_t)(c>>3)*MG_Q4K;
        const uint4 *q=(const uint4*)(b+16+32*(j>>1));
        uint4 a=__ldg(q), e=__ldg(q+1);
        unsigned u[8]={a.x,a.y,a.z,a.w,e.x,e.y,e.z,e.w};
        int sh=4*(j&1);
        #pragma unroll
        for(int i=0;i<8;i++) wq[i]=(int)((u[i]>>sh)&0x0f0f0f0fu);
        mg_q4k_scales(b,j,s0,s1);
    } else if(K==13){
        const byte *b=row+(size_t)(c>>3)*MG_Q5K;
        const uint4 *qh=(const uint4*)(b+16);
        const uint4 *q=(const uint4*)(b+48+32*(j>>1));
        uint4 ha=__ldg(qh), hb=__ldg(qh+1);
        uint4 a=__ldg(q), e=__ldg(q+1);
        unsigned h[8]={ha.x,ha.y,ha.z,ha.w,hb.x,hb.y,hb.z,hb.w};
        unsigned u[8]={a.x,a.y,a.z,a.w,e.x,e.y,e.z,e.w};
        int sh=4*(j&1);
        #pragma unroll
        for(int i=0;i<8;i++) wq[i]=(int)(((u[i]>>sh)&0x0f0f0f0fu)|(((h[i]>>j)&0x01010101u)<<4));
        mg_q4k_scales(b,j,s0,s1);
    } else {
        const byte *b=row+(size_t)(c>>3)*MG_Q6K;
        int h=j>>2, k=j&3;
        const uint4 *ql=(const uint4*)(b+64*h+32*(k&1));
        const uint4 *qh=(const uint4*)(b+128+32*h);
        uint4 l0=__ldg(ql), l1=__ldg(ql+1), h0=__ldg(qh), h1=__ldg(qh+1);
        unsigned lo[8]={l0.x,l0.y,l0.z,l0.w,l1.x,l1.y,l1.z,l1.w};
        unsigned hi[8]={h0.x,h0.y,h0.z,h0.w,h1.x,h1.y,h1.z,h1.w};
        #pragma unroll
        for(int i=0;i<8;i++){
            unsigned q=((lo[i]>>(4*(k>>1)))&0x0f0f0f0fu)|(((hi[i]>>(2*k))&0x03030303u)<<4);
            wq[i]=(int)__vsubss4(q,0x20202020u);
        }
        float2 sc=mg_q6k_scales(b,j);
        s0=sc.x; s1=sc.y;
    }
}

template<int K>
DEVICE float mg_dot8(const int wq[8],const int xs[8],float s0,float s1,float2 ds){
    if(K==12||K==13){
        int dot=0;
        #pragma unroll
        for(int i=0;i<8;i++) dot=__dp4a(wq[i],xs[i],dot);
        return s0*ds.x*(float)dot-s1*ds.y;
    }
    int d0=0,d1=0;
    #pragma unroll
    for(int i=0;i<4;i++) d0=__dp4a(wq[i],xs[i],d0);
    #pragma unroll
    for(int i=4;i<8;i++) d1=__dp4a(wq[i],xs[i],d1);
    return ds.x*(s0*(float)d0+s1*(float)d1);
}

template<int K>
DEVICE void mg_mvn(const byte *w,const int *qx,const float2 *qd,float *y,int cols,int rows,int n,int ys){
    int r=B*(blockDim.x>>5)+(T>>5);
    if(r>=rows) return;
    const byte *row=w+(size_t)r*(cols/256)*(K==12?MG_Q4K:(K==13?MG_Q5K:MG_Q6K));
    float acc[4]={};
    int nchunks=cols/32;
    for(int c=T&31;c<nchunks;c+=32){
        int wq[8]; float s0,s1;
        mg_decode_chunk<K>(row,c,wq,s0,s1);
        #pragma unroll
        for(int p=0;p<4;p++){
            if(p>=n) break;
            const int4 *x4=(const int4*)(qx+(size_t)p*(cols/4)+c*8);
            int4 xa=__ldg(x4), xb=__ldg(x4+1);
            int xs[8]={xa.x,xa.y,xa.z,xa.w,xb.x,xb.y,xb.z,xb.w};
            acc[p]+=mg_dot8<K>(wq,xs,s0,s1,__ldg(qd+(size_t)p*nchunks+c));
        }
    }
    #pragma unroll
    for(int p=0;p<4;p++){
        if(p>=n) break;
        float s=warp(acc[p]);
        if((T&31)==0) y[(size_t)p*ys+r]=s;
    }
}
KERNEL __launch_bounds__(128) mg_mvn_q4k(const byte *w,const int *qx,const float2 *qd,float *y,int cols,int rows,int n,int ys){ mg_mvn<12>(w,qx,qd,y,cols,rows,n,ys); }
KERNEL __launch_bounds__(128) mg_mvn_q5k(const byte *w,const int *qx,const float2 *qd,float *y,int cols,int rows,int n,int ys){ mg_mvn<13>(w,qx,qd,y,cols,rows,n,ys); }
KERNEL __launch_bounds__(128) mg_mvn_q6k(const byte *w,const int *qx,const float2 *qd,float *y,int cols,int rows,int n,int ys){ mg_mvn<14>(w,qx,qd,y,cols,rows,n,ys); }

template<int K>
DEVICE void mg_glu_mvn(const byte *wg,const byte *wu,const int *qx,const float2 *qd,float *y,int cols,int rows,int n){
    int r=B*(blockDim.x>>5)+(T>>5);
    if(r>=rows) return;
    size_t stride=(size_t)(cols/256)*(K==12?MG_Q4K:(K==13?MG_Q5K:MG_Q6K));
    const byte *rg=wg+(size_t)r*stride, *ru=wu+(size_t)r*stride;
    float ag[4]={}, au[4]={};
    int nchunks=cols/32;
    for(int c=T&31;c<nchunks;c+=32){
        int gq[8], uq[8]; float gs0,gs1,us0,us1;
        mg_decode_chunk<K>(rg,c,gq,gs0,gs1);
        mg_decode_chunk<K>(ru,c,uq,us0,us1);
        #pragma unroll
        for(int p=0;p<4;p++){
            if(p>=n) break;
            const int4 *x4=(const int4*)(qx+(size_t)p*(cols/4)+c*8);
            int4 xa=__ldg(x4), xb=__ldg(x4+1);
            int xs[8]={xa.x,xa.y,xa.z,xa.w,xb.x,xb.y,xb.z,xb.w};
            float2 ds=__ldg(qd+(size_t)p*nchunks+c);
            ag[p]+=mg_dot8<K>(gq,xs,gs0,gs1,ds);
            au[p]+=mg_dot8<K>(uq,xs,us0,us1,ds);
        }
    }
    #pragma unroll
    for(int p=0;p<4;p++){
        if(p>=n) break;
        float a=warp(ag[p]), b=warp(au[p]);
        if((T&31)==0) y[(size_t)p*rows+r]=mg_silu(a)*b;
    }
}
KERNEL __launch_bounds__(128) mg_glu_n_q4k(const byte *wg,const byte *wu,const int *qx,const float2 *qd,float *y,int cols,int rows,int n){ mg_glu_mvn<12>(wg,wu,qx,qd,y,cols,rows,n); }
KERNEL __launch_bounds__(128) mg_glu_n_q5k(const byte *wg,const byte *wu,const int *qx,const float2 *qd,float *y,int cols,int rows,int n){ mg_glu_mvn<13>(wg,wu,qx,qd,y,cols,rows,n); }
KERNEL __launch_bounds__(128) mg_glu_n_q6k(const byte *wg,const byte *wu,const int *qx,const float2 *qd,float *y,int cols,int rows,int n){ mg_glu_mvn<14>(wg,wu,qx,qd,y,cols,rows,n); }

// ---- Attention ----

// Stores 128 channels (4 per lane of a 32-thread warp) as one 72-byte NVFP4 cell
// (64 bytes E2M1 codes + 8 bytes E4M3 scales, 1 scale per 16 channels).
DEVICE void mg_store_kv_fp4(byte *cell,const float x[4],int lane){
    float a=fmaxf(fmaxf(fabsf(x[0]),fabsf(x[1])),fmaxf(fabsf(x[2]),fabsf(x[3])));
    a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,1));
    a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,2));
    unsigned sb=kv4_e4m3_encode(fmaxf(a,6.f*0.001953125f)*(1.f/6.f));
    float inv=1.f/kv4_e4m3_to_f(sb);
    unsigned c0=kv4_e2m1_code(fminf(fmaxf(x[0]*inv,-6.f),6.f));
    unsigned c1=kv4_e2m1_code(fminf(fmaxf(x[1]*inv,-6.f),6.f));
    unsigned c2=kv4_e2m1_code(fminf(fmaxf(x[2]*inv,-6.f),6.f));
    unsigned c3=kv4_e2m1_code(fminf(fmaxf(x[3]*inv,-6.f),6.f));
    cell[2*lane]=(byte)(c0|(c1<<4));
    cell[2*lane+1]=(byte)(c2|(c3<<4));
    if((lane&3)==0) cell[64+(lane>>2)]=(byte)sb;
}

// Per position (blockIdx.x) and head (blockIdx.y: 32 q, 2 k, 2 v): RMS-norm
// q and k heads, rotate them on local layers, store q as floats and k, v as
// halves on local rings or NVFP4 (72 bytes/head) on global layers.
KERNEL mg_qkv(const float *qkg,const float *v,const float *qn,const float *kn,float *q,
              Half *kc,Half *vc,const int *pos,int rope,int ring,float base,int qkg_s,int v_s){
    int z=blockIdx.x, h=blockIdx.y, lane=T;
    pdl_wait();
    pdl_launch_dependents();
    int p=*pos+z, slot=ring?p%MG_RING:p;
    if(h>=MG_HEADS+MG_KV){
        int kh=h-MG_HEADS-MG_KV;
        const float *vs=v+(size_t)z*v_s+kh*MG_D;
        if(ring){
            for(int d=lane;d<MG_D;d+=32)
                vc[((size_t)slot*MG_KV+kh)*MG_D+d]=pack_half(vs[d]);
        } else {
            float x[4]={vs[4*lane],vs[4*lane+1],vs[4*lane+2],vs[4*lane+3]};
            mg_store_kv_fp4((byte*)vc+((size_t)slot*MG_KV+kh)*72,x,lane);
        }
        return;
    }
    bool key=h>=MG_HEADS;
    const float *src=qkg+(size_t)z*qkg_s+(key?MG_Q+(h-MG_HEADS)*MG_D:h*MG_D);
    const float *nw=key?kn:qn;
    float x[4];
    float ss=0.f;
    for(int i=0;i<4;i++){ x[i]=src[4*lane+i]; ss+=x[i]*x[i]; }
    float r=rsqrtf(warp(ss)/MG_D+1e-5f);
    for(int i=0;i<4;i++) x[i]*=r*nw[4*lane+i];
    if(rope){
        for(int i=0;i<2;i++){
            int pair=2*lane+i;
            float theta=(float)p*powf(base,-2.f*pair/MG_D), s,c;
            sincosf(theta,&s,&c);
            float a=x[2*i], b=x[2*i+1];
            x[2*i]=a*c-b*s;
            x[2*i+1]=a*s+b*c;
        }
    }
    if(key){
        if(ring){
            Half *dst=kc+((size_t)slot*MG_KV+(h-MG_HEADS))*MG_D+4*lane;
            for(int i=0;i<4;i++) dst[i]=pack_half(x[i]);
        } else {
            mg_store_kv_fp4((byte*)kc+((size_t)slot*MG_KV+(h-MG_HEADS))*72,x,lane);
        }
    } else {
        for(int i=0;i<4;i++) q[((size_t)z*MG_HEADS+h)*MG_D+4*lane+i]=x[i];
    }
}

DEVICE unsigned mg_h2(float a,float b){
    return (unsigned)pack_half(a)|((unsigned)pack_half(b)<<16);
}
DEVICE void mg_mma_f16(float c[4],const unsigned a[4],unsigned b0,unsigned b1){
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
        : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
}

// A warp's 16 query heads of one position, as fp16 A fragments over the
// 8 steps of 16 dims, scaled so scores come out in log2 units.
DEVICE void mg_load_q(unsigned qa[8][4],const float *q,int g,int t){
    const float scale=0.08838834764f*1.4426950409f;
    #pragma unroll
    for(int s=0;s<8;s++){
        const float *r0=q+g*MG_D+16*s, *r1=r0+8*MG_D;
        qa[s][0]=mg_h2(r0[2*t]*scale,r0[2*t+1]*scale);
        qa[s][1]=mg_h2(r1[2*t]*scale,r1[2*t+1]*scale);
        qa[s][2]=mg_h2(r0[8+2*t]*scale,r0[8+2*t+1]*scale);
        qa[s][3]=mg_h2(r1[8+2*t]*scale,r1[8+2*t+1]*scale);
    }
}

#define MG_KPAD (MG_D+8)
#define MG_VPAD (16+8)

// Running softmax state of a warp's 16 rows: lane rows g and g+8.
struct MgSoft { float m[2], l[2], o[16][4]; };

DEVICE void mg_soft_init(MgSoft &s){
    s.m[0]=s.m[1]=MG_NEG; s.l[0]=s.l[1]=0.f;
    #pragma unroll
    for(int n=0;n<16;n++) for(int i=0;i<4;i++) s.o[n][i]=0.f;
}

// Adds 16 keys staged in smem (k: [16][MG_KPAD], vt: [MG_D][MG_VPAD]) whose
// positions start at k0. Keys outside [lo, hi] are masked.
DEVICE void mg_keys16(MgSoft &s,const unsigned qa[8][4],const Half *k,const Half *vt,
                      int k0,int lo,int hi,int g,int t){
    float sc[2][4]={};
    #pragma unroll
    for(int n=0;n<2;n++){
        const Half *kr=k+(8*n+g)*MG_KPAD;
        #pragma unroll
        for(int st=0;st<8;st++){
            unsigned b0=*(const unsigned*)(kr+16*st+2*t);
            unsigned b1=*(const unsigned*)(kr+16*st+8+2*t);
            mg_mma_f16(sc[n],qa[st],b0,b1);
        }
    }
    float mx[2]={MG_NEG,MG_NEG};
    #pragma unroll
    for(int n=0;n<2;n++) for(int i=0;i<4;i++){
        int kp=k0+8*n+2*t+(i&1);
        if(kp<lo||kp>hi) sc[n][i]=MG_NEG;
        mx[i>>1]=fmaxf(mx[i>>1],sc[n][i]);
    }
    float scale[2];
    #pragma unroll
    for(int r=0;r<2;r++){
        mx[r]=fmaxf(mx[r],__shfl_xor_sync(0xffffffff,mx[r],1));
        mx[r]=fmaxf(mx[r],__shfl_xor_sync(0xffffffff,mx[r],2));
        float m=fmaxf(s.m[r],mx[r]);
        scale[r]=exp2f(s.m[r]-m);
        s.m[r]=m;
        s.l[r]*=scale[r];
    }
    float pr[2][4];
    #pragma unroll
    for(int n=0;n<2;n++) for(int i=0;i<4;i++){
        int r=i>>1;
        pr[n][i]=sc[n][i]<=MG_NEG*0.5f?0.f:exp2f(sc[n][i]-s.m[r]);
        s.l[r]+=pr[n][i];
    }
    #pragma unroll
    for(int n=0;n<16;n++){
        s.o[n][0]*=scale[0]; s.o[n][1]*=scale[0];
        s.o[n][2]*=scale[1]; s.o[n][3]*=scale[1];
    }
    unsigned pa[4]={mg_h2(pr[0][0],pr[0][1]),mg_h2(pr[0][2],pr[0][3]),
                    mg_h2(pr[1][0],pr[1][1]),mg_h2(pr[1][2],pr[1][3])};
    #pragma unroll
    for(int n=0;n<16;n++){
        const Half *vr=vt+(8*n+g)*MG_VPAD;
        unsigned b0=*(const unsigned*)(vr+2*t);
        unsigned b1=*(const unsigned*)(vr+8+2*t);
        mg_mma_f16(s.o[n],pa,b0,b1);
    }
}

// Copies 16 keys and values of kv head kh from position k0 into smem.
// Local rings store FP16; global layers store 72-byte NVFP4 cells decoded on the fly.
DEVICE void mg_stage16(Half *k,Half *vt,const Half *kc,const Half *vc,int kh,int k0,int last,
                       int ring,int lane,int lanes){
    if(ring){
        for(int i=lane;i<16*MG_D/4;i+=lanes){
            int key=i/(MG_D/4), d=4*(i%(MG_D/4)), p=k0+key;
            uint2 kv=make_uint2(0,0), vv=make_uint2(0,0);
            if(p>=0&&p<=last){
                size_t slot=p%MG_RING;
                size_t at=(slot*MG_KV+kh)*MG_D+d;
                kv=__ldg((const uint2*)(kc+at));
                vv=__ldg((const uint2*)(vc+at));
            }
            *(uint2*)(k+key*MG_KPAD+d)=kv;
            vt[d*MG_VPAD+key]=(Half)(vv.x&0xffff);
            vt[(d+1)*MG_VPAD+key]=(Half)(vv.x>>16);
            vt[(d+2)*MG_VPAD+key]=(Half)(vv.y&0xffff);
            vt[(d+3)*MG_VPAD+key]=(Half)(vv.y>>16);
        }
        return;
    }
    for(int i=lane;i<16*(MG_D/8);i+=lanes){
        int key=i>>4, d=8*(i&15), p=k0+key;
        uint4 kv=make_uint4(0,0,0,0), vv=make_uint4(0,0,0,0);
        if(p>=0&&p<=last){
            size_t off=((size_t)p*MG_KV+kh)*72;
            const byte *kcell=(const byte*)kc+off;
            const byte *vcell=(const byte*)vc+off;
            kv=kv4_decode8(__ldg((const unsigned*)(kcell+(d>>1))),__ldg(kcell+64+(d>>4)));
            vv=kv4_decode8(__ldg((const unsigned*)(vcell+(d>>1))),__ldg(vcell+64+(d>>4)));
        }
        *(uint4*)(k+key*MG_KPAD+d)=kv;
        vt[(d+0)*MG_VPAD+key]=(Half)(vv.x&0xffff);
        vt[(d+1)*MG_VPAD+key]=(Half)(vv.x>>16);
        vt[(d+2)*MG_VPAD+key]=(Half)(vv.y&0xffff);
        vt[(d+3)*MG_VPAD+key]=(Half)(vv.y>>16);
        vt[(d+4)*MG_VPAD+key]=(Half)(vv.z&0xffff);
        vt[(d+5)*MG_VPAD+key]=(Half)(vv.z>>16);
        vt[(d+6)*MG_VPAD+key]=(Half)(vv.w&0xffff);
        vt[(d+7)*MG_VPAD+key]=(Half)(vv.w>>16);
    }
}

// The first key position of query p.
DEVICE int mg_first_key(int p,int window){ return window?max(0,p-window+1):0; }

// Normalized output of a warp's rows times the sigmoid gate.
DEVICE void mg_store(const MgSoft &s,const float *gate,float *out,int g,int t){
    float l0=s.l[0], l1=s.l[1];
    l0+=__shfl_xor_sync(0xffffffff,l0,1); l0+=__shfl_xor_sync(0xffffffff,l0,2);
    l1+=__shfl_xor_sync(0xffffffff,l1,1); l1+=__shfl_xor_sync(0xffffffff,l1,2);
    float i0=l0>0.f?1.f/l0:0.f, i1=l1>0.f?1.f/l1:0.f;
    #pragma unroll
    for(int n=0;n<16;n++) for(int i=0;i<4;i++){
        int r=g+8*(i>>1), d=8*n+2*t+(i&1);
        out[r*MG_D+d]=s.o[n][i]*((i>>1)?i1:i0)*sig(gate[r*MG_D+d]);
    }
}

// Prompt attention: blockIdx.y is the kv head, each warp one position of
// the block's 8 (16 query heads as MMA rows). Keys are staged in rounds of 16.
KERNEL __launch_bounds__(256) mg_attn_prompt(const float *q,const Half *kc,const Half *vc,
        const float *qkg,float *out,const int *pos,int n,int window,int ring,int qkg_s){
    __shared__ __align__(16) Half k[16*MG_KPAD];
    __shared__ __align__(16) Half vt[MG_D*MG_VPAD];
    int w=T>>5, lane=T&31, g=lane>>2, t=lane&3, kh=blockIdx.y;
    int z0=B*8, z=z0+w;
    int p0=*pos+z0, pz=*pos+z, plast=*pos+min(z0+7,n-1);
    bool live=z<n;
    unsigned qa[8][4];
    MgSoft s;
    mg_soft_init(s);
    if(live) mg_load_q(qa,q+((size_t)z*MG_HEADS+kh*16)*MG_D,g,t);
    int lo=mg_first_key(p0,window)&~15, hi=plast;
    for(int k0=lo;k0<=hi;k0+=16){
        __syncthreads();
        mg_stage16(k,vt,kc,vc,kh,k0,plast,ring,T,blockDim.x);
        __syncthreads();
        if(live&&k0<=pz&&k0+15>=mg_first_key(pz,window))
            mg_keys16(s,qa,k,vt,k0,mg_first_key(pz,window),pz,g,t);
    }
    if(!live) return;
    mg_store(s,qkg+(size_t)z*qkg_s+MG_GATE+kh*16*MG_D,out+(size_t)z*MG_Q+kh*16*MG_D,g,t);
}

// Splits of the keys of one of n positions: enough of MG_SPLIT_KEYS each,
// and the n positions share MG_SPLITS.
DEVICE int mg_splits(int keys,int n){
    return min(MG_SPLITS/n,max(1,(keys+MG_SPLIT_KEYS-1)/MG_SPLIT_KEYS));
}

// A few positions (blockIdx.z of gridDim.z, from *pos on): blockIdx.y is the
// kv head, blockIdx.x the split, each of the 4 warps a quarter of the split.
// Partial outputs and (max, sum) go to part, MG_SPLITS*4 entries per kv head.
KERNEL __launch_bounds__(128) mg_attn_split(const float *q,const Half *kc,const Half *vc,
        float *part,float2 *ml,const int *pos,int window,int ring){
    __shared__ __align__(16) Half k[4][16*MG_KPAD];
    __shared__ __align__(16) Half vt[4][MG_D*MG_VPAD];
    int w=T>>5, lane=T&31, g=lane>>2, t=lane&3, kh=blockIdx.y, z=blockIdx.z;
    int p=*pos+z, first=mg_first_key(p,window), keys=p-first+1, splits=mg_splits(keys,gridDim.z);
    if((int)B>=splits) return;
    int part_keys=(keys+4*splits-1)/(4*splits);
    int idx=(B*4+w), from=first+idx*part_keys, to=min(p,from+part_keys-1);
    unsigned qa[8][4];
    MgSoft s;
    mg_soft_init(s);
    mg_load_q(qa,q+(size_t)z*MG_Q+kh*16*MG_D,g,t);
    for(int k0=from;k0<=to;k0+=16){
        mg_stage16(k[w],vt[w],kc,vc,kh,k0,to,ring,lane,32);
        __syncwarp();
        mg_keys16(s,qa,k[w],vt[w],k0,from,to,g,t);
        __syncwarp();
    }
    size_t at=((size_t)kh*MG_SPLITS*4+z*4*(MG_SPLITS/gridDim.z)+idx)*16;
    float l0=s.l[0], l1=s.l[1];
    l0+=__shfl_xor_sync(0xffffffff,l0,1); l0+=__shfl_xor_sync(0xffffffff,l0,2);
    l1+=__shfl_xor_sync(0xffffffff,l1,1); l1+=__shfl_xor_sync(0xffffffff,l1,2);
    if(t==0){ ml[at+g]=make_float2(s.m[0],l0); ml[at+g+8]=make_float2(s.m[1],l1); }
    #pragma unroll
    for(int n=0;n<16;n++) for(int i=0;i<4;i++){
        int r=g+8*(i>>1), d=8*n+2*t+(i&1);
        part[(at+r)*MG_D+d]=s.o[n][i];
    }
}

// Merges the splits of each head (blockIdx.x) of each position (blockIdx.y),
// applies the gate, and quantizes directly into (qx, qd) when qx is non-null.
KERNEL mg_attn_merge(const float *part,const float2 *ml,const float *qkg,float *out,
                     int *qx,float2 *qd,const int *pos,int window,int qkg_s){
    int h=B, kh=h/16, r=h%16, d=T, z=blockIdx.y;
    int p=*pos+z, keys=p-mg_first_key(p,window)+1, n=4*mg_splits(keys,gridDim.y);
    size_t base=(size_t)kh*MG_SPLITS*4+z*4*(MG_SPLITS/gridDim.y);
    qkg+=(size_t)z*qkg_s;
    float m=MG_NEG;
    for(int i=0;i<n;i++) m=fmaxf(m,ml[(base+i)*16+r].x);
    float l=0.f, o=0.f;
    for(int i=0;i<n;i++){
        float2 e=ml[(base+i)*16+r];
        if(e.y==0.f) continue;
        float f=exp2f(e.x-m);
        l+=e.y*f;
        o+=part[((base+i)*16+r)*MG_D+d]*f;
    }
    float val=(l>0.f?o/l:0.f)*sig(qkg[MG_GATE+h*MG_D+d]);
    if(qx){
        int c=h*4+(d>>5);
        mg_q8(val,qx+(size_t)z*(MG_Q/4)+c*8,qd+(size_t)z*(MG_Q/32)+c);
    } else {
        out[(size_t)z*MG_Q+h*MG_D+d]=val;
    }
}

// ---- GPU top-k (k <= 64) and speculative sampling ----

#define MG_TOP_K 64
#define MG_VOCAB 202048

DEVICE float mg_rank_val(Rank r){
    unsigned key=(unsigned)(r>>32);
    return __uint_as_float(key^((key>>31)?0x80000000u:0xffffffffu));
}

// Three-pass top-k (k <= 64) across blockIdx.y rows.
KERNEL __launch_bounds__(256) mg_top(const float *logits,const unsigned *params,const Rank *src,
                                     Rank *out,int count,int in_stride,int out_stride){
    int row=blockIdx.y;
    unsigned k=params[1], lane=T&31;
    if(src) src+=(size_t)row*in_stride;
    else logits+=(size_t)(params[0]+row)*MG_VOCAB;
    out+=(size_t)row*out_stride+B*MG_TOP_K;
    Rank items[4]={};
    #pragma unroll
    for(int i=0;i<4;i++){
        unsigned j=B*1024+i*256+T;
        if(j>=(unsigned)count) continue;
        if(src){
            if((j&63u)<k) items[i]=src[j];
        } else if(!params[2]||((params[3+(j>>5)]>>(j&31))&1u)){
            items[i]=token_rank(logits[j],j);
        }
    }
    __shared__ Rank best[8], winner;
    for(unsigned round=0;round<k;round++){
        Rank v=0;
        #pragma unroll
        for(int i=0;i<4;i++) v=max(v,items[i]);
        #pragma unroll
        for(int d=16;d>0;d>>=1) v=max(v,__shfl_xor_sync(0xffffffff,v,d));
        if(!lane) best[T>>5]=v;
        __syncthreads();
        if(T<32){
            v=best[lane&7];
            #pragma unroll
            for(int d=4;d>0;d>>=1) v=max(v,__shfl_xor_sync(0xffffffff,v,d));
            if(!T){ winner=v; out[round]=v; }
        }
        __syncthreads();
        Rank w=winner;
        if(!w){
            for(unsigned c=round+T;c<k;c+=256) out[c]=0;
            return;
        }
        #pragma unroll
        for(int i=0;i<4;i++) if(items[i]==w) items[i]=0;
    }
}

// Standard exact previewed sampling across n <= 32 rows (1 warp per row, k <= 64).
// params[5..5+n] holds uniforms; params[5+n..5+2*n] holds the drafted block ids.
KERNEL __launch_bounds__(1024) mg_sample_pick(const Rank *ranked,const unsigned *params,float *out,int n){
    int row=T>>5, lane=T&31, k=params[1];
    const Rank *items=ranked+row*MG_TOP_K;
    float temp=__uint_as_float(params[3]), p=__uint_as_float(params[4]);
    float v0=mg_rank_val(items[min(lane,k-1)]), v1=mg_rank_val(items[min(lane+32,k-1)]);
    float mx=__shfl_sync(0xffffffffu,v0,0);
    __shared__ float weights[32][MG_TOP_K];
    weights[row][lane]=lane<k?expf((v0-mx)/temp):0.f;
    weights[row][lane+32]=lane+32<k?expf((v1-mx)/temp):0.f;
    __syncwarp();
    if(!lane){
        float z=0.f, total=0.f;
        for(int j=0;j<k;j++) z+=weights[row][j];
        bool close=!isfinite(z);
        float limit=__fmul_rn(p,z);
        for(int j=0;j<k;j++){
            total+=weights[row][j];
            if(p<1.f&&fabsf(total-limit)<1e-5f*z) close=true;
            if(total>=limit) break;
        }
        float draw=__fmul_rn(__uint_as_float(params[5+row]),total);
        unsigned id=(unsigned)items[0];
        for(int j=0;j<k;j++){
            draw-=weights[row][j];
            if(fabsf(draw)<1e-5f*total) close=true;
            if(draw<=0.f){ id=(unsigned)items[j]; break; }
        }
        float conf=weights[row][0]/total;
        out[row]=(close||fabsf(conf-0.8f)<1e-5f||id>=MG_VOCAB)?-1.f:(float)id;
        out[n+1+row]=conf;
    }
    __syncthreads();
    if(!T){
        if(out[0]<0.f){ out[n]=-1.f; return; }
        int keep=1;
        while(keep<n&&(unsigned)out[keep-1]==params[5+n+keep]){
            if(out[keep]<0.f){ out[n]=-1.f; return; }
            keep++;
        }
        out[n]=(float)keep;
    }
}

// Sun et al. Alg. 2 probabilistic block verification across n <= 16 rows (k <= 64).
KERNEL __launch_bounds__(512) mg_block_decide(const Rank *ranked,const unsigned *params,
                                              const int *qout,const int *dtok,float *out,int n){
    int row=T>>5, lane=T&31, k=params[1];
    const Rank *items=ranked+row*MG_TOP_K;
    Rank it0=items[min(lane,k-1)], it1=items[min(lane+32,k-1)];
    unsigned id0=(unsigned)it0, id1=(unsigned)it1;
    float v0=mg_rank_val(it0), v1=mg_rank_val(it1);
    float mx=__shfl_sync(0xffffffffu,v0,0), temp=__uint_as_float(params[3]);
    float w0=lane<k?expf((v0-mx)/temp):0.f, w1=lane+32<k?expf((v1-mx)/temp):0.f;
    __shared__ float weights[16][MG_TOP_K], ratio[16], survival[16], mass[16];
    __shared__ int accepted;
    weights[row][lane]=w0;
    weights[row][lane+32]=w1;
    __syncwarp();
    int active=0;
    float total=0.f;
    if(!lane){
        float z=0.f;
        for(int i=0;i<k;i++) z+=weights[row][i];
        while(active<k){
            total+=weights[row][active++];
            if(total>=__uint_as_float(params[4])*z) break;
        }
        out[n+row+1]=weights[row][0]/total;
    }
    active=__shfl_sync(0xffffffffu,active,0);
    total=__shfl_sync(0xffffffffu,total,0);
    float p0=lane<active?w0/total:0.f, p1=lane+32<active?w1/total:0.f;
    float q0=0.f, q1=0.f;
    if(row<n-1){
        const int *prop=qout+row*32;
        unsigned guessed=(unsigned)dtok[row+1];
        float draft_p=0.f;
        #pragma unroll
        for(int i=0;i<16;i++){
            unsigned pid=(unsigned)prop[i];
            float pv=__int_as_float(prop[16+i]);
            if(pid==id0) q0=pv;
            if(pid==id1) q1=pv;
            if(pid==guessed) draft_p=pv;
        }
        float tp=(lane<active&&id0==guessed?p0:0.f)+(lane+32<active&&id1==guessed?p1:0.f);
        float target_p=warp(tp);
        if(!lane){
            ratio[row]=draft_p>0.f?target_p/draft_p:0.f;
            out[row]=(float)guessed;
        }
    }
    __syncthreads();
    if(!T){
        double product=1.;
        survival[0]=1.f;
        for(int i=1;i<n;i++){
            product=fmin(1.,product*ratio[i-1]);
            survival[i]=(float)product;
        }
    }
    __syncthreads();
    float r0=row==n-1?p0:fmaxf(0.f,survival[row]*p0-q0);
    float r1=row==n-1?p1:fmaxf(0.f,survival[row]*p1-q1);
    float sum=warp(r0+r1);
    if(!lane) mass[row]=sum;
    __syncthreads();
    if(!T){
        int keep=0;
        for(int i=1;i<n;i++){
            float h=survival[i];
            if(i<n-1&&h<1.f) h=mass[i]/(1.f-h+mass[i]);
            if(__uint_as_float(params[4+i])<h) keep=i;
        }
        accepted=keep;
    }
    __syncthreads();
    if(row==accepted){
        weights[row][lane]=r0;
        weights[row][lane+32]=r1;
        __syncwarp();
        if(!lane){
            float x=sum*__uint_as_float(params[4+n]);
            int pick=-1;
            for(int i=0;i<active;i++){
                float a=weights[row][i];
                if(a>0.f) pick=i;
                x-=a;
                if(x<0.f) break;
            }
            if(pick>=0) out[row]=(float)(unsigned)items[pick];
            out[n]=(pick<0&&row==n-1)?-1.f:(float)(row+1);
        }
    }
}
