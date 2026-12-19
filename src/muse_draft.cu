// The DFlash-2 drafter of Muse Glimmer (meta-models/Muse-Glimmer-1.5-30B-
// NVFP4-assistant), after llama.cpp's src/models/dflash.cpp and dflash2.cpp.
// Five non-causal layers read a block of 16 positions: the last sampled token
// and 15 mask tokens. Their keys and values sit beside those projected from
// the target's hidden states at earlier positions. Kernel names start md_.
#define MD_EMBD 6656
#define MD_FEATURES (5*MD_EMBD)
#define MD_KV 8
#define MD_DKV (MD_KV*MG_D)
#define MD_DQ (MG_HEADS*MG_D)
#define MD_CONV 1664
#define MD_GROUPS 416
#define MD_RING 4096
#define MD_WINDOW 2048
#define MD_BLOCK 16
#define MD_KEYS 32
#define MD_SPLITS ((MD_WINDOW+MD_BLOCK)/MD_KEYS+1)
#define MD_RANK 256
#define MD_TOP 16
#define MD_TILES 64
#define MD_PER_THREAD 13
#define MD_LOW __int_as_float(0xff800000)

DEVICE float md_bf(unsigned short h){ return __uint_as_float((unsigned)h<<16); }
DEVICE unsigned short md_to_bf(float a){
    unsigned x=__float_as_uint(a);
    x+=0x7fffu+((x>>16)&1u);
    return (unsigned short)(x>>16);
}

// Initializes a draft block's embeddings (anchor at 0, mask at 1..15) and tokens[0].
KERNEL md_init(const int *ids,const byte *embd,float *x,int *tokens,int mask_id){
    int z=B, id=z==0?ids[0]:mask_id;
    if(z==0&&T==0) tokens[0]=id;
    const byte *row=embd+(size_t)id*(MD_EMBD/256)*MG_Q4K;
    x+=(size_t)z*MD_EMBD;
    int j=T>>5, l=T&31;
    #pragma unroll
    for(int b=0;b<MD_EMBD/256;b++){
        const byte *blk=row+b*MG_Q4K;
        float dsc,dmm;
        mg_q4k_scales(blk,j,dsc,dmm);
        unsigned q=(blk[16+32*(j>>1)+l]>>(4*(j&1)))&15u;
        x[b*256+T]=dsc*(float)q-dmm;
    }
}

// y = x * rsqrt(mean(x^2) + eps) * w. One block per position; y may be x.
KERNEL md_norm(const float *x,const float *w,float *y,int n,float eps){
    size_t z=B;
    x+=z*n; y+=z*n;
    float ss=0.f;
    for(int i=T;i<n;i+=blockDim.x) ss+=x[i]*x[i];
    float r=rsqrtf(sum(ss)/n+eps);
    for(int i=T;i<n;i+=blockDim.x) y[i]=x[i]*r*w[i];
}

// BF16 pair of two floats, rounded to nearest even.
DEVICE unsigned md_bf2(float a,float b){
    unsigned x=__float_as_uint(a), y=__float_as_uint(b);
    x+=0x7fffu+((x>>16)&1u); y+=0x7fffu+((y>>16)&1u);
    return (x>>16)|(y&0xffff0000u);
}
DEVICE void md_mma_bf16(float c[4],const unsigned a[4],unsigned b0,unsigned b1){
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
        : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
}

// y[p*ys+r] = W x_p for up to 16 positions, W in BF16, on tensor cores with
// activations rounded to BF16. A block takes 16 rows; its warps take every
// warps-th chunk of 64 columns and add their sums at the end. Within a chunk
// lane t holds columns 16t..16t+15 of its rows and positions, the same order
// for both, so each lane loads 32 contiguous bytes per row.
KERNEL __launch_bounds__(256) md_bf16(const unsigned short *w,const float *x,float *y,
                                      int cols,int rows,int n,int ys){
    __shared__ float red[8][32][8];
    int lane=T&31, g=lane>>2, t=lane&3, wi=T>>5, warps=blockDim.x>>5, r0=B*16;
    const unsigned short *w0=w+(size_t)(r0+g)*cols, *w1=w0+(size_t)8*cols;
    float acc[2][4]={};
    for(int c=wi*64;c<cols;c+=64*warps){
        uint4 a0[2], a1[2];
        a0[0]=__ldg((const uint4*)(w0+c+16*t)); a0[1]=__ldg((const uint4*)(w0+c+16*t+8));
        a1[0]=__ldg((const uint4*)(w1+c+16*t)); a1[1]=__ldg((const uint4*)(w1+c+16*t+8));
        const unsigned *p0=(const unsigned*)a0, *p1=(const unsigned*)a1;
        unsigned b[2][8];
        #pragma unroll
        for(int nt=0;nt<2;nt++){
            int p=8*nt+g;
            const float4 *xp=(const float4*)(x+(size_t)p*cols+c+16*t);
            #pragma unroll
            for(int q=0;q<4;q++){
                float4 v=p<n?xp[q]:make_float4(0.f,0.f,0.f,0.f);
                b[nt][2*q]=md_bf2(v.x,v.y); b[nt][2*q+1]=md_bf2(v.z,v.w);
            }
        }
        #pragma unroll
        for(int m=0;m<4;m++){
            unsigned a[4]={p0[2*m],p1[2*m],p0[2*m+1],p1[2*m+1]};
            md_mma_bf16(acc[0],a,b[0][2*m],b[0][2*m+1]);
            if(n>8) md_mma_bf16(acc[1],a,b[1][2*m],b[1][2*m+1]);
        }
    }
    #pragma unroll
    for(int i=0;i<8;i++) red[wi][lane][i]=acc[i>>2][i&3];
    __syncthreads();
    if(wi>0) return;
    for(int v=1;v<warps;v++)
        #pragma unroll
        for(int i=0;i<8;i++) acc[i>>2][i&3]+=red[v][lane][i];
    #pragma unroll
    for(int nt=0;nt<2;nt++){
        int p=8*nt+2*t;
        if(p<n){ y[(size_t)p*ys+r0+g]=acc[nt][0]; y[(size_t)p*ys+r0+g+8]=acc[nt][2]; }
        if(p+1<n){ y[(size_t)(p+1)*ys+r0+g]=acc[nt][1]; y[(size_t)(p+1)*ys+r0+g+8]=acc[nt][3]; }
    }
}

// Decodes 16 NVFP4 values (8 bytes) times `s` into 8 packed BF16 pairs.
DEVICE void md_f4_frag(unsigned out[8],uint2 code,float s){
    unsigned words[2]={code.x,code.y};
    #pragma unroll
    for(int m=0;m<4;m++){
        unsigned u16=(words[m>>1]>>(16*(m&1)))&0xffffu;
        unsigned sel=u16&0x7777u, sign=(u16&0x8888u)>>1;
        unsigned pos=__byte_perm(0x03020100u,0x0C080604u,sel);
        unsigned neg=__byte_perm(0xFDFEFF00u,0xF4F8FAFCu,sel);
        int q4=(int)__byte_perm(pos,neg,0x3210u|sign);
        float v0=(float)(signed char)q4*s, v1=(float)(signed char)(q4>>8)*s;
        float v2=(float)(signed char)(q4>>16)*s, v3=(float)(signed char)(q4>>24)*s;
        out[2*m]=md_bf2(v0,v1);
        out[2*m+1]=md_bf2(v2,v3);
    }
}

// W4A16 NVFP4 matrix times up to 16 FP32 activation rows on BF16 tensor cores.
KERNEL __launch_bounds__(256) md_f4(const byte *w,const float *x,float *y,
                                    int cols,int rows,int n,int ys,float scale){
    __shared__ float red[8][32][8];
    int lane=T&31, g=lane>>2, t=lane&3, wi=T>>5, warps=blockDim.x>>5, r0=B*16;
    size_t stride=(size_t)(cols/256)*144;
    const byte *w0=w+(size_t)(r0+g)*stride, *w1=w0+8*stride;
    float acc[2][4]={};
    for(int c=wi*64;c<cols;c+=64*warps){
        int sb=c>>8, q=(c>>6)&3;
        const byte *b0=w0+(size_t)sb*144, *b1=w1+(size_t)sb*144;
        uint2 c0=__ldg((const uint2*)(b0+32*q+8*t)), c1=__ldg((const uint2*)(b1+32*q+8*t));
        unsigned sc0=(__ldg((const unsigned*)(b0+128+4*q))>>(8*t))&0xffu;
        unsigned sc1=(__ldg((const unsigned*)(b1+128+4*q))>>(8*t))&0xffu;
        unsigned p0[8], p1[8], b[2][8];
        md_f4_frag(p0,c0,scale*mg_e4m3(sc0));
        md_f4_frag(p1,c1,scale*mg_e4m3(sc1));
        #pragma unroll
        for(int nt=0;nt<2;nt++){
            if(nt==1&&n<=8) break;
            int p=8*nt+g;
            const float4 *xp=(const float4*)(x+(size_t)p*cols+c+16*t);
            #pragma unroll
            for(int k=0;k<4;k++){
                float4 v=p<n?__ldg(xp+k):make_float4(0.f,0.f,0.f,0.f);
                b[nt][2*k]=md_bf2(v.x,v.y); b[nt][2*k+1]=md_bf2(v.z,v.w);
            }
        }
        #pragma unroll
        for(int m=0;m<4;m++){
            unsigned a[4]={p0[2*m],p1[2*m],p0[2*m+1],p1[2*m+1]};
            md_mma_bf16(acc[0],a,b[0][2*m],b[0][2*m+1]);
            if(n>8) md_mma_bf16(acc[1],a,b[1][2*m],b[1][2*m+1]);
        }
    }
    #pragma unroll
    for(int i=0;i<8;i++) red[wi][lane][i]=acc[i>>2][i&3];
    __syncthreads();
    if(wi>0) return;
    for(int v=1;v<warps;v++)
        #pragma unroll
        for(int i=0;i<8;i++) acc[i>>2][i&3]+=red[v][lane][i];
    #pragma unroll
    for(int nt=0;nt<2;nt++){
        int p=8*nt+2*t;
        if(p<n){ y[(size_t)p*ys+r0+g]=acc[nt][0]; y[(size_t)p*ys+r0+g+8]=acc[nt][2]; }
        if(p+1<n){ y[(size_t)(p+1)*ys+r0+g]=acc[nt][1]; y[(size_t)(p+1)*ys+r0+g+8]=acc[nt][3]; }
    }
}

// Decodes 16 NVFP4 values (8 bytes) times E4M3 `sc` into 8 packed FP16 pairs (zero I2F).
DEVICE void md_f4_h2(unsigned out[8],uint2 code,unsigned sc){
    unsigned h=mg_to_fp16(mg_e4m3(sc)), s2=h|(h<<16);
    unsigned words[2]={code.x,code.y};
    #pragma unroll
    for(int k=0;k<8;k++){
        unsigned b=(words[k>>2]>>(8*(k&3)))&0xffu;
        unsigned sel=((b&7u)<<4)|(((b>>4)&7u)<<12);
        unsigned sgn=((b&8u)<<12)|((b&128u)<<24);
        unsigned f2=__byte_perm(0x42403c00u,0x4a484644u,sel)|sgn;
        asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out[k]) : "r"(f2), "r"(s2));
    }
}

// cp.async 64-row W4A16 NVFP4 matmul for n <= 16 (gridDim.z splits columns when > 1).
DEVICE void md_issue_f4(uint4 *sw,const byte *w,size_t stride,int row0,int rows,int tile,int s){
    for(int i=T;i<tile*9;i+=128){
        int r=i/9, u=i%9;
        bool ok=row0+r<rows;
        mg_cp16(sw+r*10+u,w+(ok?(size_t)(row0+r)*stride+(size_t)s*144+16*u:0),ok);
    }
    mg_cp_commit();
}
DEVICE unsigned md_clamp_h2(float a,float b){
    a=fmaxf(-65504.f,fminf(65504.f,a));
    b=fmaxf(-65504.f,fminf(65504.f,b));
    return mg_h2(a,b);
}
DEVICE void md_stage_x(unsigned (*sx)[129],const float *x,int cols,int n,int s){
    #pragma unroll
    for(int i=T;i<16*64;i+=128){
        int p=i>>6, u=i&63;
        float4 v=p<n?__ldg((const float4*)(x+(size_t)p*cols+s*256+4*u)):make_float4(0.f,0.f,0.f,0.f);
        sx[p][2*u]=md_clamp_h2(v.x,v.y);
        sx[p][2*u+1]=md_clamp_h2(v.z,v.w);
    }
}
DEVICE void md_tile_f4(float acc[2][4],const byte *b0,const byte *b1,const unsigned (*sx)[129],
                       int g,int t,int n){
    #pragma unroll
    for(int q=0;q<4;q++){
        uint2 c0=*(const uint2*)(b0+32*q+8*t), c1=*(const uint2*)(b1+32*q+8*t);
        unsigned sc0=(*(const unsigned*)(b0+128+4*q)>>(8*t))&0xffu;
        unsigned sc1=(*(const unsigned*)(b1+128+4*q)>>(8*t))&0xffu;
        unsigned p0[8], p1[8];
        md_f4_h2(p0,c0,sc0);
        md_f4_h2(p1,c1,sc1);
        const unsigned *x0=sx[g]+32*q+8*t, *x1=sx[8+g]+32*q+8*t;
        #pragma unroll
        for(int m=0;m<4;m++){
            unsigned a[4]={p0[2*m],p1[2*m],p0[2*m+1],p1[2*m+1]};
            mg_mma_f16(acc[0],a,x0[2*m],x0[2*m+1]);
            if(n>8) mg_mma_f16(acc[1],a,x1[2*m],x1[2*m+1]);
        }
    }
}

KERNEL __launch_bounds__(128) md_mm_f4(const byte *w,const float *x,float *y,
                                       int cols,int rows,int n,int ys,float scale){
    __shared__ __align__(16) uint4 sw[2][64*10];
    __shared__ unsigned sx[16][129];
    int lane=T&31, g=lane>>2, t=lane&3, wi=T>>5, row0=B*64, row=row0+wi*16;
    int nsb=cols/256, per=(nsb+gridDim.z-1)/gridDim.z, first=blockIdx.z*per, last=min(nsb,first+per);
    size_t stride=(size_t)nsb*144;
    if(first<last) md_issue_f4(sw[first&1],w,stride,row0,rows,64,first);
    float acc[2][4]={};
    for(int s=first;s<last;s++){
        if(s+1<last){
            md_issue_f4(sw[(s+1)&1],w,stride,row0,rows,64,s+1);
            md_stage_x(sx,x,cols,n,s);
            asm volatile("cp.async.wait_group 1;");
        } else {
            md_stage_x(sx,x,cols,n,s);
            asm volatile("cp.async.wait_group 0;");
        }
        __syncthreads();
        const byte *b0=(const byte*)(sw[s&1]+(wi*16+g)*10), *b1=b0+8*160;
        md_tile_f4(acc,b0,b1,sx,g,t,n);
        __syncthreads();
    }
    if(row>=rows) return;
    bool add=gridDim.z>1;
    #pragma unroll
    for(int nt=0;nt<2;nt++){
        int p=8*nt+2*t;
        float *y0=y+(size_t)p*ys+row+g, *y1=y0+ys;
        float a0=scale*acc[nt][0], a1=scale*acc[nt][1], a2=scale*acc[nt][2], a3=scale*acc[nt][3];
        if(p<n){ if(add){ atomicAdd(y0,a0); atomicAdd(y0+8,a2); } else { y0[0]=a0; y0[8]=a2; } }
        if(p+1<n){ if(add){ atomicAdd(y1,a1); atomicAdd(y1+8,a3); } else { y1[0]=a1; y1[8]=a3; } }
    }
}

// The grouped convolution over the block's positions: tap 0 reads the
// position itself, tap 1 the one before it. Each value's weight is its
// group's coefficient from `dyn` plus a learned base. With add, y += result.
KERNEL md_conv(const float *x,const float *dyn,const float *base,float *y,int side,int add){
    int i=I, p=blockIdx.y, g=i/16;
    const float *c=dyn+(size_t)p*MD_CONV+side*2*MD_GROUPS;
    const float *bs=base+side*2*MD_EMBD;
    float v=x[(size_t)p*MD_EMBD+i]*(c[g]+bs[i]);
    if(p>0) v+=x[(size_t)(p-1)*MD_EMBD+i]*(c[MD_GROUPS+g]+bs[MD_EMBD+i]);
    size_t at=(size_t)p*MD_EMBD+i;
    y[at]=add?y[at]+v:v;
}

// RMS norm and NeoX RoPE of the query heads (the first qheads of
// blockIdx.y) and key heads of n positions from *pos on. Keys and values go
// to the ring cache.
KERNEL md_qk(float *q,const float *k,const float *v,const float *qn,const float *kn,
             unsigned short *kc,unsigned short *vc,const int *pos,int qheads,float base){
    int z=B, h=blockIdx.y, d=T, p=*pos+z;
    bool isq=h<qheads;
    int kh=h-qheads;
    float x=isq?q[(size_t)z*MD_DQ+h*MG_D+d]:k[(size_t)z*MD_DKV+kh*MG_D+d];
    float r=rsqrtf(sum(x*x)/MG_D+1e-5f);
    __shared__ float row[MG_D];
    row[d]=x*r*(isq?qn[d]:kn[d]);
    __syncthreads();
    int j=d&63;
    float angle=(float)p*powf(base,-(float)j/64.f), sn, cs;
    sincosf(angle,&sn,&cs);
    float y=d<64?row[d]*cs-row[d+64]*sn:row[d]*cs+row[d-64]*sn;
    if(isq){ q[(size_t)z*MD_DQ+h*MG_D+d]=y; return; }
    size_t slot=(size_t)(p%MD_RING)*MD_DKV+kh*MG_D+d;
    kc[slot]=md_to_bf(y);
    vc[slot]=md_to_bf(v[(size_t)z*MD_DKV+kh*MG_D+d]);
}

// Non-causal attention of the 16 block positions over keys first..P+15,
// where each position p sees keys above p-2048. blockIdx.x is the kv head,
// blockIdx.y a run of 32 keys; each warp takes 8 of the 64 query rows
// (4 heads per kv head at 16 positions). Partial sums go to part and ml.
KERNEL __launch_bounds__(256) md_attn(const float *q,const unsigned short *kc,const unsigned short *vc,
                                      float *part,float2 *ml,const int *pos){
    __shared__ float ks[MD_KEYS][MG_D+1];
    __shared__ float4 vs[MD_KEYS][MG_D/4];
    int kh=B, s=blockIdx.y, w=T>>5, lane=T&31;
    int P=*pos, last=P+MD_BLOCK-1, first=max(0,P-MD_WINDOW+1), k0=first+s*MD_KEYS;
    if(k0>last) return;
    for(int i=T;i<MD_KEYS*MG_D;i+=blockDim.x){
        int kk=i/MG_D, d=i%MG_D, key=k0+kk;
        bool ok=key<=last;
        size_t slot=(size_t)(key%MD_RING)*MD_DKV+kh*MG_D+d;
        ks[kk][d]=ok?md_bf(kc[slot]):0.f;
        ((float*)vs[kk])[d]=ok?md_bf(vc[slot]):0.f;
    }
    __syncthreads();
    for(int r=w;r<4*MD_BLOCK;r+=8){
        int z=r>>2, p=P+z, key=k0+lane;
        const float *qr=q+(size_t)z*MD_DQ+(kh*4+(r&3))*MG_D;
        float sc=0.f;
        #pragma unroll 8
        for(int d=0;d<MG_D;d++) sc+=qr[d]*ks[lane][d];
        bool valid=key<=last && p-key<MD_WINDOW;
        sc=valid?sc*rsqrtf((float)MG_D):MG_NEG;
        float m=sc;
        #pragma unroll
        for(int o=16;o;o>>=1) m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,o));
        float e=valid?__expf(sc-m):0.f, l=warp(e);
        float4 acc=make_float4(0.f,0.f,0.f,0.f);
        #pragma unroll 8
        for(int kk=0;kk<MD_KEYS;kk++){
            float f=__shfl_sync(0xffffffff,e,kk);
            float4 v=vs[kk][lane];
            acc.x+=f*v.x; acc.y+=f*v.y; acc.z+=f*v.z; acc.w+=f*v.w;
        }
        size_t at=((size_t)kh*MD_SPLITS+s)*4*MD_BLOCK+r;
        ((float4*)(part+at*MG_D))[lane]=acc;
        if(lane==0) ml[at]=make_float2(m,l);
    }
}

// Merges the key runs of each query row (blockIdx.y) of kv head blockIdx.x.
KERNEL md_merge(const float *part,const float2 *ml,float *att,const int *pos){
    int kh=B, r=blockIdx.y, d=T, P=*pos;
    int first=max(0,P-MD_WINDOW+1), n=(P+MD_BLOCK-1-first)/MD_KEYS+1;
    size_t base=(size_t)kh*MD_SPLITS*4*MD_BLOCK+r;
    float m=MG_NEG;
    for(int s=0;s<n;s++){
        float2 e=ml[base+s*4*MD_BLOCK];
        if(e.y>0.f) m=fmaxf(m,e.x);
    }
    float l=0.f, o=0.f;
    for(int s=0;s<n;s++){
        size_t at=base+s*4*MD_BLOCK;
        float2 e=ml[at];
        if(e.y==0.f) continue;
        float f=__expf(e.x-m);
        l+=e.y*f;
        o+=part[at*MG_D+d]*f;
    }
    att[(size_t)(r>>2)*MD_DQ+(kh*4+(r&3))*MG_D+d]=l>0.f?o/l:0.f;
}

// The block's best (value, id); ties go to the lower id. Every thread gets it.
DEVICE void md_best(float &v,int &id){
    __shared__ float sv[32];
    __shared__ int si[32];
    #pragma unroll
    for(int o=16;o;o>>=1){
        float ov=__shfl_xor_sync(0xffffffff,v,o);
        int oi=__shfl_xor_sync(0xffffffff,id,o);
        if(ov>v||(ov==v&&oi<id)){ v=ov; id=oi; }
    }
    __syncthreads();
    if((T&31)==0){ sv[T>>5]=v; si[T>>5]=id; }
    __syncthreads();
    if(T<32){
        bool have=T<blockDim.x/32;
        v=have?sv[T]:MD_LOW; id=have?si[T]:0x7fffffff;
        #pragma unroll
        for(int o=16;o;o>>=1){
            float ov=__shfl_xor_sync(0xffffffff,v,o);
            int oi=__shfl_xor_sync(0xffffffff,id,o);
            if(ov>v||(ov==v&&oi<id)){ v=ov; id=oi; }
        }
        if(T==0){ sv[0]=v; si[0]=id; }
    }
    __syncthreads();
    v=sv[0]; id=si[0];
}

// The best 16 of each of 64 tiles of logits row blockIdx.y+1, as (value, id).
KERNEL __launch_bounds__(256) md_top_tiles(const float *logits,float2 *tiles,int vocab){
    int row=blockIdx.y+1, per=(vocab+MD_TILES-1)/MD_TILES, lo=B*per, hi=min(vocab,lo+per);
    const float *x=logits+(size_t)row*vocab;
    float v[MD_PER_THREAD];
    int id[MD_PER_THREAD];
    #pragma unroll
    for(int i=0;i<MD_PER_THREAD;i++){
        int c=lo+T+i*256;
        id[i]=c;
        v[i]=c<hi?x[c]:MD_LOW;
    }
    for(int k=0;k<MD_TOP;k++){
        float bv=MD_LOW;
        int bi=0x7fffffff;
        #pragma unroll
        for(int i=0;i<MD_PER_THREAD;i++)
            if(v[i]>bv||(v[i]==bv&&id[i]<bi)){ bv=v[i]; bi=id[i]; }
        md_best(bv,bi);
        #pragma unroll
        for(int i=0;i<MD_PER_THREAD;i++) if(id[i]==bi) v[i]=MD_LOW;
        if(T==0) tiles[((size_t)row*MD_TILES+B)*MD_TOP+k]=make_float2(bv,__int_as_float(bi));
    }
}

// The best 16 ids of row blockIdx.x+1 from its tiles, best first.
KERNEL __launch_bounds__(1024) md_top_merge(const float2 *tiles,int *cand){
    int row=B+1;
    float2 e=tiles[(size_t)row*MD_TILES*MD_TOP+T];
    float v=e.x;
    int id=__float_as_int(e.y);
    for(int k=0;k<MD_TOP;k++){
        float bv=v;
        int bi=id;
        md_best(bv,bi);
        if(id==bi) v=MD_LOW;
        if(T==0) cand[row*MD_TOP+k]=bi;
    }
}

// The selector's walk over the candidates: greedy when prop is null or prop[0]==0,
// or temperature-sampled into qout (16 ids + 16 probs per position) when prop[0]>0.
KERNEL __launch_bounds__(512) md_walk(const float *logits,const int *cand,const float *gate,
                                      const unsigned short *prev,const unsigned short *next,
                                      int *tokens,int vocab,const float *prop,int *qout){
    int c=T>>5, lane=T&31;
    __shared__ float sc[MD_TOP];
    float temp=prop?prop[0]:0.f;
    int excluded=prop?__float_as_int(prop[1]):-1;
    for(int b=1;b<MD_BLOCK;b++){
        int id=cand[b*MD_TOP+c], pred=tokens[b-1];
        float s=0.f;
        for(int r=lane;r<MD_RANK;r+=32)
            s+=md_bf(next[(size_t)id*MD_RANK+r])*md_bf(prev[(size_t)pred*MD_RANK+r])*gate[b*MD_RANK+r];
        s=warp(s);
        if(lane==0) sc[c]=s+logits[(size_t)b*vocab+id];
        __syncthreads();
        if(T==0){
            if(temp>0.f){
                int *q=qout+32*(b-1), best=-1;
                for(int i=0;i<MD_TOP;i++){
                    int cid=cand[b*MD_TOP+i];
                    if(cid==excluded) continue;
                    if(best<0||sc[i]>sc[best]) best=i;
                }
                if(best<0){
                    for(int i=0;i<MD_TOP;i++){ q[i]=i?-1:0; q[16+i]=__float_as_int(i?0.f:1.f); }
                    tokens[b]=0;
                } else {
                    float mx=sc[best], sum=0.f, w[MD_TOP];
                    for(int i=0;i<MD_TOP;i++){
                        int cid=cand[b*MD_TOP+i];
                        q[i]=cid;
                        w[i]=cid==excluded?0.f:expf((sc[i]-mx)/temp);
                        sum+=w[i];
                    }
                    float draw=prop[1+b]*sum;
                    bool chosen=false;
                    for(int i=0;i<MD_TOP;i++){
                        q[16+i]=__float_as_int(w[i]/sum);
                        if(!chosen&&w[i]>0.f){ best=i; draw-=w[i]; chosen=draw<0.f; }
                    }
                    tokens[b]=cand[b*MD_TOP+best];
                }
            } else {
                int best=0;
                for(int i=1;i<MD_TOP;i++) if(sc[i]>sc[best]) best=i;
                tokens[b]=cand[b*MD_TOP+best];
            }
        }
        __syncthreads();
    }
}
