// NemoChonk-Nano, one token per pass, after llama.cpp's src/models/nemochonk.cpp.
// Activations are FP32; kernel names start with nc_.
#define NC_E 3072
#define NC_CH 16896
#define NC_HEADS 24
#define NC_TOPK 2048
#define NC_UP_ROW 246
#define NC_NEG (-3.402823466e38f)

DEVICE float nc_sigmoid(float x){ return 1.f/(1.f+expf(-x)); }
// relu(16 tanh(x/16)) squared.
DEVICE float nc_relu2(float v){ float c=fmaxf(16.f*tanhf(v*0.0625f),0.f); return c*c; }
DEVICE float nc_max(float x){
    __shared__ float tile[32];
    for(int i=16;i;i>>=1) x=fmaxf(x,__shfl_xor_sync(0xffffffff,x,i));
    __syncthreads();
    if((T&31)==0) tile[T>>5]=x;
    __syncthreads();
    x=(T&31)<blockDim.x/32?tile[T&31]:NC_NEG;
    for(int i=16;i;i>>=1) x=fmaxf(x,__shfl_xor_sync(0xffffffff,x,i));
    return x;
}
// Largest value and its lowest index within a warp.
DEVICE void nc_warp_best(float &v,int &i){
    for(int o=16;o;o>>=1){
        float ov=__shfl_xor_sync(0xffffffff,v,o);
        int oi=__shfl_xor_sync(0xffffffff,i,o);
        if(ov>v||(ov==v&&oi<i)){ v=ov; i=oi; }
    }
}

// Weighted sum of the three residual streams, RMS-normed. 1024 threads.
KERNEL nc_read(const float *s,const float *w,const float *norm,float *out){
    float v[3], ss=0.f;
    for(int k=0;k<3;k++){
        int i=T+1024*k;
        v[k]=w[0]*s[i]+w[1]*s[NC_E+i]+w[2]*s[2*NC_E+i];
        ss+=v[k]*v[k];
    }
    float r=rsqrtf(sum(ss)/NC_E+1e-5f);
    for(int k=0;k<3;k++){ int i=T+1024*k; out[i]=v[k]*r*norm[i]; }
}
// streams = mix * streams + w * update.
KERNEL nc_write(float *s,const float *mix,const float *w,const float *u){
    int i=I;
    if(i>=NC_E) return;
    float a=s[i], b=s[NC_E+i], c=s[2*NC_E+i];
    for(int m=0;m<3;m++) s[m*NC_E+i]=mix[3*m]*a+mix[3*m+1]*b+mix[3*m+2]*c+w[m]*u[i];
}

// Dequantize one Q8_0 embedding row (3072 = 96 * 32) into the 3 residual streams.
// Grid (96, 1), block 32.
KERNEL nc_embed_q8(const byte *row,float *streams){
    const byte *blk=row+B*34;
    float d=fp16(blk);
    float v=d*(float)(signed char)blk[2+T];
    int i=B*32+T;
    streams[i]=v;
    streams[NC_E+i]=v;
    streams[2*NC_E+i]=v;
}
// Q8_0 weights repacked at load: int8 quants [rows][cols], then the f16
// scales [rows][cols/32], so a lane reads 16 aligned quants at a time.
KERNEL nc_repack_q8(const byte *src,byte *dst,int rows,int cols){
    size_t b=I, blocks=(size_t)rows*(cols/32);
    if(b>=blocks) return;
    const byte *p=src+b*34;
    dst[(size_t)rows*cols+2*b]=p[0];
    dst[(size_t)rows*cols+2*b+1]=p[1];
    for(int j=0;j<32;j++) dst[b*32+j]=p[2+j];
}
DEVICE float nc_dot4i(int q,float4 x){
    return (float)(signed char)q*x.x+(float)(signed char)(q>>8)*x.y
          +(float)(signed char)(q>>16)*x.z+(float)(q>>24)*x.w;
}
// y = (add ? y : 0) + W x for a repacked Q8_0 matrix. One warp per 2 rows.
KERNEL nc_mv_q8(const byte *w,const float *x,float *y,int cols,int rows,int add){
    int r0=(B*(blockDim.x/32)+T/32)*2, lane=T%32;
    if(r0>=rows) return;
    bool has1=r0+1<rows;
    const int4 *q0=(const int4*)(w+(size_t)r0*cols);
    const int4 *q1=has1?(const int4*)(w+(size_t)(r0+1)*cols):q0;
    const byte *sc0=w+(size_t)rows*cols+(size_t)r0*(cols/32)*2;
    const byte *sc1=has1?sc0+(cols/32)*2:sc0;
    const float4 *x4=(const float4*)x;
    float acc0=0.f, acc1=0.f;
    #pragma unroll 4
    for(int i=lane;i<cols/16;i+=32){
        float4 a0=x4[4*i], a1=x4[4*i+1], a2=x4[4*i+2], a3=x4[4*i+3];
        int4 v0=__ldg(q0+i);
        float s0=nc_dot4i(v0.x,a0)+nc_dot4i(v0.y,a1)+nc_dot4i(v0.z,a2)+nc_dot4i(v0.w,a3);
        acc0+=fp16(sc0+(i/2)*2)*s0;
        if(has1){
            int4 v1=__ldg(q1+i);
            float s1=nc_dot4i(v1.x,a0)+nc_dot4i(v1.y,a1)+nc_dot4i(v1.z,a2)+nc_dot4i(v1.w,a3);
            acc1+=fp16(sc1+(i/2)*2)*s1;
        }
    }
    acc0=warp(acc0);
    if(lane==0) y[r0]=(add?y[r0]:0.f)+acc0;
    if(has1){
        acc1=warp(acc1);
        if(lane==0) y[r0+1]=(add?y[r0+1]:0.f)+acc1;
    }
}
// y = W x for an f32 matrix, cols a multiple of 4. One warp per row.
KERNEL nc_mv_f32(const float *w,const float *x,float *y,int cols,int rows){
    int r=B*(blockDim.x/32)+T/32, lane=T%32;
    if(r>=rows) return;
    const float4 *row=(const float4*)(w+(size_t)r*cols), *x4=(const float4*)x;
    float acc=0.f;
    #pragma unroll 4
    for(int i=lane;i<cols/4;i+=32){
        float4 a=__ldg(row+i), b=x4[i];
        acc+=a.x*b.x+a.y*b.y+a.z*b.z+a.w*b.w;
    }
    acc=warp(acc);
    if(lane==0) y[r]=acc;
}
KERNEL nc_act(float *x,int n){ if(I<n) x[I]=nc_relu2(x[I]); }
// Row `pos` of a cache with rows of n halves.
KERNEL nc_cache(const float *x,Half *cache,const int *pos,int n){ if(I<n) cache[(size_t)*pos*n+I]=pack_half(x[I]); }
// Positions attended to: all so far, at most NC_TOPK.
DEVICE int nc_span(const int *pos){ return min(*pos+1,NC_TOPK); }

// Causal convolution over the last four inputs of each channel, then SiLU.
KERNEL nc_conv(const float *x,float *state,const float *w,float *out){
    int c=I;
    if(c>=NC_CH) return;
    float a=state[c], b=state[NC_CH+c], d=state[2*NC_CH+c], e=x[c];
    const float *k=w+4*c;
    float v=a*k[0]+b*k[1]+d*k[2]+e*k[3];
    out[c]=v*nc_sigmoid(v);
    state[c]=b; state[NC_CH+c]=d; state[2*NC_CH+c]=e;
}
// 128 values, 4 per lane, L2-normed across the warp.
DEVICE float4 nc_unit(const float *x,int lane){
    float4 v=((const float4*)x)[lane];
    float r=rsqrtf(warp(v.x*v.x+v.y*v.y+v.z*v.z+v.w*v.w)+1e-6f);
    return make_float4(v.x*r,v.y*r,v.z*r,v.w*r);
}
DEVICE float nc_dot4(float4 a,float4 b){ return warp(a.x*b.x+a.y*b.y+a.z*b.z+a.w*b.w); }
// Gated delta product: three delta-rule updates per token, decay before the
// first, output after the last. A head's state is [64 values][128 keys] and
// each value column is independent: warp per column, 8 per block, grid (24, 8).
KERNEL nc_gdp(const float *mixed,const float *beta,const float *alpha,const float *dt,
              const float *a,float *state,float *out){
    int h=B, j=blockIdx.y*8+T/32, lane=T%32;
    const float *km=mixed+NC_E, *vm=mixed+4*NC_E;
    float g=alpha[h]+dt[h];
    float decay=expf((g>20.f?g:log1pf(expf(g)))*a[h]);
    float4 *st=(float4*)(state+((size_t)h*64+j)*128)+lane;
    float4 s=*st;
    s.x*=decay; s.y*=decay; s.z*=decay; s.w*=decay;
    #pragma unroll
    for(int r=0;r<3;r++){
        float4 k=nc_unit(km+(r*NC_HEADS+h)*128,lane);
        float d=(vm[(r*NC_HEADS+h)*64+j]-nc_dot4(s,k))*nc_sigmoid(beta[r*NC_HEADS+h]);
        s.x+=k.x*d; s.y+=k.y*d; s.z+=k.z*d; s.w+=k.w*d;
    }
    *st=s;
    float o=nc_dot4(s,nc_unit(mixed+h*128,lane));
    if(lane==0) out[h*64+j]=o*rsqrtf(128.f);
}
// Output gate, then RMS norm per head. 24 blocks of 64.
KERNEL nc_gdp_norm(const float *o,const float *gate,const float *norm,float *out){
    int i=B*64+T;
    float g=gate[i], y=o[i]*g*nc_sigmoid(g);
    float r=rsqrtf(sum(y*y)/64+1e-5f);
    out[i]=y*r*norm[i];
}

// Layer norm with weight and bias.
KERNEL nc_layernorm(const float *x,const float *w,const float *b,float *out,int n){
    float s=0.f;
    for(int i=T;i<n;i+=blockDim.x) s+=x[i];
    float mean=sum(s)/n, v=0.f;
    for(int i=T;i<n;i+=blockDim.x){ float d=x[i]-mean; v+=d*d; }
    float r=rsqrtf(sum(v)/n+1e-6f);
    for(int i=T;i<n;i+=blockDim.x) out[i]=(x[i]-mean)*r*w[i]+b[i];
}
// Lightning indexer: sum over 4 heads of w_h relu(q_h . k_p). Warp per position.
KERNEL nc_index_scores(const float *q,const float *w,const Half *keys,float *score,const int *pos){
    int n=*pos+1, lane=T%32;
    for(int p=B*8+T/32;p<n;p+=gridDim.x*8){
        float kv[4];
        for(int m=0;m<4;m++) kv[m]=unpack_half(keys+(size_t)p*128+lane*4+m);
        float total=0.f;
        for(int h=0;h<4;h++){
            float d=0.f;
            for(int m=0;m<4;m++) d+=q[h*128+lane*4+m]*kv[m];
            total+=fmaxf(warp(d),0.f)*w[h]*rsqrtf(512.f);
        }
        if(lane==0) score[p]=total;
    }
}
DEVICE unsigned nc_order(float f){
    unsigned u=__float_as_uint(f);
    return (u>>31)?~u:(u|0x80000000u);
}
// Positions of the k largest scores, in no particular order. One block of 1024.
KERNEL nc_topk(const float *score,const int *pos,int k,int *list){
    int n=*pos+1;
    __shared__ unsigned count, filled;
    unsigned t=0;
    for(int bit=31;bit>=0;bit--){
        unsigned c=t|(1u<<bit);
        if(T==0) count=0;
        __syncthreads();
        unsigned mine=0;
        for(int i=T;i<n;i+=1024) mine+=nc_order(score[i])>=c;
        atomicAdd(&count,mine);
        __syncthreads();
        if(count>=(unsigned)k) t=c;
        __syncthreads();
    }
    if(T==0) filled=0;
    __syncthreads();
    for(int i=T;i<n;i+=1024) if(nc_order(score[i])>t) list[atomicAdd(&filled,1)]=i;
    __syncthreads();
    for(int i=T;i<n;i+=1024){
        if(nc_order(score[i])!=t) continue;
        unsigned slot=atomicAdd(&filled,1);
        if(slot<(unsigned)k) list[slot]=i;
    }
}
// Scores of the 16 query heads at the listed positions (positions 0..n-1 without a list).
// Warp per position; scores are [16][NC_TOPK].
KERNEL nc_attn_scores(const float *q,const Half *kc,const int *list,const int *pos,float *sc){
    int n=nc_span(pos);
    if(B*8>=n) return;
    __shared__ float qs[16*256];
    for(int i=T;i<16*256;i+=blockDim.x) qs[i]=q[i];
    __syncthreads();
    int idx=B*8+T/32, lane=T%32;
    if(idx>=n) return;
    int p=list?list[idx]:idx;
    float kv[8];
    for(int m=0;m<8;m++) kv[m]=unpack_half(kc+(size_t)p*256+lane*8+m);
    for(int h=0;h<16;h++){
        float d=0.f;
        for(int m=0;m<8;m++) d+=qs[h*256+lane*8+m]*kv[m];
        d=warp(d);
        if(lane==0) sc[h*NC_TOPK+idx]=d*0.0625f;
    }
}
// Softmax of one head's scores per block. 1024 threads.
KERNEL nc_softmax(float *sc,const int *pos){
    int n=nc_span(pos);
    float *row=sc+B*NC_TOPK;
    float m=NC_NEG;
    for(int i=T;i<n;i+=1024) m=fmaxf(m,row[i]);
    m=nc_max(m);
    float s=0.f;
    for(int i=T;i<n;i+=1024){ float e=expf(row[i]-m); row[i]=e; s+=e; }
    float inv=1.f/sum(s);
    for(int i=T;i<n;i+=1024) row[i]*=inv;
}
// Weighted values of 64 positions per block, summed later by nc_attn_reduce. 256 threads.
KERNEL nc_attn_values(const float *sc,const Half *vc,const int *list,const int *pos,float *part){
    int n=nc_span(pos);
    if(B*64>=n) return;
    float acc[16]={};
    int end=min(n,(int)(B+1)*64);
    for(int idx=B*64;idx<end;idx++){
        int p=list?list[idx]:idx;
        float v=unpack_half(vc+(size_t)p*256+T);
        for(int h=0;h<16;h++) acc[h]+=sc[h*NC_TOPK+idx]*v;
    }
    for(int h=0;h<16;h++) part[(size_t)B*4096+h*256+T]=acc[h];
}
KERNEL nc_attn_reduce(const float *part,const int *pos,float *out){
    int i=I, chunks=(nc_span(pos)+63)/64;
    if(i>=4096) return;
    float s=0.f;
    for(int c=0;c<chunks;c++) s+=part[(size_t)c*4096+i];
    out[i]=s;
}

// Top 10 of 512 experts by sigmoid score plus bias. Weights are the unbiased
// scores, normalized and scaled. Each pick is counted and returned as the
// expert's storage slot. One warp; lane l holds experts l, l+32, ...
KERNEL nc_route(const float *logits,const float *bias,const int *slot,unsigned *count,
                int *ids,float *wts,float scale){
    int lane=T;
    float prob[16], sel[16], p[10], total=0.f;
    int chosen[10];
    #pragma unroll
    for(int j=0;j<16;j++){
        prob[j]=nc_sigmoid(logits[lane+32*j]);
        sel[j]=prob[j]+bias[lane+32*j];
    }
    #pragma unroll
    for(int k=0;k<10;k++){
        float v=NC_NEG;
        int i=0x7fffffff;
        #pragma unroll
        for(int j=0;j<16;j++) if(sel[j]>v){ v=sel[j]; i=lane+32*j; }
        nc_warp_best(v,i);
        float mine=0.f;
        #pragma unroll
        for(int j=0;j<16;j++) if(lane+32*j==i){ mine=prob[j]; sel[j]=NC_NEG; }
        p[k]=__shfl_sync(0xffffffff,mine,i&31);
        chosen[k]=i;
        total+=p[k];
    }
    if(lane==0){
        total=fmaxf(total,6.103515625e-5f);
        for(int k=0;k<10;k++){
            ids[k]=slot[chosen[k]]; wts[k]=p[k]/total*scale; count[chosen[k]]++;
        }
    }
}
// Expert slots [0, split) are in device memory, the others in mapped host
// memory; nc_stage copies the chosen ones of the up (blockIdx.y < 10) and
// down tensors to staging slot y before use. Grid (32, 20).
KERNEL nc_stage(const int *ids,int split,const uint4 *up,int up_bytes,uint4 *up_stage,
                const uint4 *down,int down_bytes,uint4 *down_stage){
    bool is_up=blockIdx.y<10;
    int y=blockIdx.y%10, e=ids[y];
    if(e<split) return;
    int n=(is_up?up_bytes:down_bytes)/16;
    const uint4 *src=(is_up?up:down)+(size_t)(e-split)*n;
    uint4 *dst=(is_up?up_stage:down_stage)+(size_t)y*n;
    for(int i=I;i<n;i+=gridDim.x*blockDim.x) dst[i]=src[i];
}
DEVICE const byte *nc_expert(const byte *gpu,const byte *stage,int split,int e,size_t bytes){
    return e<split?gpu+(size_t)e*bytes:stage+(size_t)blockIdx.y*bytes;
}
DEVICE float nc_dot8(Grid8 g,const float *x){
    float s=0.f;
    for(int j=0;j<4;j++) s+=(float)(signed char)(g.lo>>(8*j))*x[j]+(float)(signed char)(g.hi>>(8*j))*x[4+j];
    return g.d*s;
}
static __device__ const signed char NC_FP4[16]={0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
DEVICE float nc_e8m0(byte e){
    return e==0?__uint_as_float(0x00400000u):__uint_as_float((unsigned)e<<23);
}
DEVICE float nc_dot8_mxfp4(const byte *blk,int il,float4 xlo,float4 xhi){
    float d=nc_e8m0(__ldg(blk))*0.5f;
    const byte *q=blk+1+4*il;
    byte b0=__ldg(q), b1=__ldg(q+1), b2=__ldg(q+2), b3=__ldg(q+3);
    float s=(float)NC_FP4[b0&15]*xlo.x+(float)NC_FP4[b0>>4]*xhi.x
           +(float)NC_FP4[b1&15]*xlo.y+(float)NC_FP4[b1>>4]*xhi.y
           +(float)NC_FP4[b2&15]*xlo.z+(float)NC_FP4[b2>>4]*xhi.z
           +(float)NC_FP4[b3&15]*xlo.w+(float)NC_FP4[b3>>4]*xhi.w;
    return d*s;
}
// Rows per warp in the expert kernels: the input slice is loaded once for all.
#define NC_ROWS 4
// h[e] = relu2(up_e . latent) for the routed experts: IQ2_S (22) or MXFP4 (39) rows of 768.
// Grid (4096/32, 10) of 8 warps.
KERNEL nc_exp_up(const float *x,const byte *gpu,const byte *stage,int split,int kind,const int *ids,float *h){
    int r0=(B*8+T/32)*NC_ROWS, lane=T%32, e=ids[blockIdx.y];
    float acc[NC_ROWS]={};
    if(kind==39){
        const int row=24*17;
        const byte *rows=nc_expert(gpu,stage,split,e,(size_t)4096*row)+(size_t)r0*row;
        int ib=lane>>2, il=lane&3;
        #pragma unroll
        for(int m=0;m<3;m++){
            const float *xp=x+256*m+32*ib+4*il;
            float4 xlo=*(const float4*)xp, xhi=*(const float4*)(xp+16);
            #pragma unroll
            for(int k=0;k<NC_ROWS;k++) acc[k]+=nc_dot8_mxfp4(rows+k*row+(8*m+ib)*17,il,xlo,xhi);
        }
    }else{
        const byte *rows=nc_expert(gpu,stage,split,e,(size_t)4096*NC_UP_ROW)+(size_t)r0*NC_UP_ROW;
        #pragma unroll
        for(int m=0;m<3;m++){
            const float *xm=x+256*m+8*lane;
            #pragma unroll
            for(int k=0;k<NC_ROWS;k++) acc[k]+=nc_dot8(iq2s_group(rows+k*NC_UP_ROW+82*m,lane),xm);
        }
    }
    #pragma unroll
    for(int k=0;k<NC_ROWS;k++){
        float v=warp(acc[k]);
        if(lane==0) h[blockIdx.y*4096+r0+k]=nc_relu2(v);
    }
}
// y[e] = down_e . h[e]: IQ2_S (22), IQ3_S (21), or MXFP4 (39) rows of 4096.
// Grid (768/32, 10) of 8 warps.
KERNEL nc_exp_down(const float *h,const byte *gpu,const byte *stage,int split,int kind,const int *ids,float *y){
    int r0=(B*8+T/32)*NC_ROWS, lane=T%32, e=ids[blockIdx.y];
    const float *x=h+blockIdx.y*4096;
    float acc[NC_ROWS]={};
    if(kind==39){
        const int row=128*17;
        const byte *rows=nc_expert(gpu,stage,split,e,(size_t)768*row)+(size_t)r0*row;
        int ib=lane>>2, il=lane&3;
        for(int m=0;m<16;m++){
            const float *xp=x+256*m+32*ib+4*il;
            float4 xlo=*(const float4*)xp, xhi=*(const float4*)(xp+16);
            #pragma unroll
            for(int k=0;k<NC_ROWS;k++) acc[k]+=nc_dot8_mxfp4(rows+k*row+(8*m+ib)*17,il,xlo,xhi);
        }
    }else{
        int size=kind==22?82:110;
        const byte *rows=nc_expert(gpu,stage,split,e,(size_t)768*16*size)+(size_t)r0*16*size;
        for(int m=0;m<16;m++){
            const float *xm=x+256*m+8*lane;
            #pragma unroll
            for(int k=0;k<NC_ROWS;k++){
                const byte *blk=rows+(k*16+m)*size;
                acc[k]+=nc_dot8(kind==22?iq2s_group(blk,lane):iq3s_group(blk,lane),xm);
            }
        }
    }
    #pragma unroll
    for(int k=0;k<NC_ROWS;k++){
        float v=warp(acc[k]);
        if(lane==0) y[blockIdx.y*768+r0+k]=v;
    }
}
// Weighted sum of the expert outputs, RMS-normed. 768 threads.
KERNEL nc_moe_mix(const float *y,const float *wts,const float *norm,float *out){
    float v=0.f;
    for(int e=0;e<10;e++) v+=wts[e]*y[e*768+T];
    float r=rsqrtf(sum(v*v)/768+1e-5f);
    out[T]=v*r*norm[T];
}
// Index of the largest value, lowest index on ties. One block of 1024.
KERNEL nc_argmax(const float *x,int n,int *out){
    __shared__ float bestv[32];
    __shared__ int besti[32];
    float v=NC_NEG;
    int i=0;
    for(int k=T;k<n;k+=1024) if(x[k]>v){ v=x[k]; i=k; }
    nc_warp_best(v,i);
    if(T%32==0){ bestv[T/32]=v; besti[T/32]=i; }
    __syncthreads();
    if(T<32){
        v=bestv[T]; i=besti[T];
        nc_warp_best(v,i);
        if(T==0) *out=i;
    }
}
