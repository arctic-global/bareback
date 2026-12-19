// Qwen4 sparse attention for a single, contiguous text sequence.
// Each layer holds 1024 FP16 K/V elements per token, one FP32 running
// sum and a 128-float index key per completed group of four.
typedef unsigned short Half;
DEVICE Half pack_half(float x) {
    Half result;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(result) : "f"(x));
    return result;
}
DEVICE float unpack_half(const Half *p) { return fp16((const byte*)p); }
DEVICE float rotate(const float *row,int j,int pos){
    if(j>=64)return row[j];
    float theta=pos*powf(1e7f,-float(j%32)/32);
    return row[j]*cosf(theta)+(j<32?-1:1)*row[j^32]*sinf(theta);
}

// Blocks 0-3 rotate the query of one position, which sits at q and has
// position p0. Block 4 adds the keys of `batch` positions from k and p0 on
// to the running group sums and stores each finished group in the pool.
DEVICE void index_rope_impl(float *q,const float *k,const float *qn,const float *kn,
                            float *pool,int p0,float *running,int batch,int save){
    int j=T;
    bool key=B==4;
    __shared__ float row[128];
    float a=key?running[j]:0.f;
    for(int b=0;b<(key?batch:1);b++){
        int p=p0+b;
        float x;
        if(key){
            a=(p%4==0?0.f:a)+k[b*ARENA+j];
            if(save||b+1==batch)running[(b+1==batch?0:(b+1)*SMALL_STATE)+j]=a;
            if(p%4!=3)continue;
            x=a*.25f; p-=3;
        }else{
            if(p<2051)return;
            x=q[I];
        }
        float inv=rsqrtf(sum(x*x)/128+1e-6f);
        row[j]=x*inv*(key?kn[j]:qn[j]);
        __syncthreads();
        float y=rotate(row,j,p);
        if(key)pool[(1+p/4)*128+j]=y;
        else q[I]=y;
        __syncthreads();
    }
}
KERNEL index_rope(float *q,const float *k,const float *qn,const float *kn,
                  float *pool,const int *meta,float *running,int batch,int save){
    bool key=B==4;
    if(key && blockIdx.z!=0)return;
    index_rope_impl(q+Z,k,qn,kn,pool,meta[1]+(key?0:int(blockIdx.z)),running,batch,save);
}

DEVICE void index_scores_impl(const float *q,const float *pool,float *rank,const int *meta){
    q+=Z; rank+=Z; meta+=blockIdx.z*META;
    int n=(meta[1]+1)/4;
    if(n<=512)return;
    int lane=T%32;
    for(int i=B*4+T/32;i<n;i+=gridDim.x*4){
        float v[4]={};
        #pragma unroll
        for(int j=0;j<4;j++){
            int d=j*32+lane;
            float x=pool[(i+1)*128+d];
            #pragma unroll
            for(int h=0;h<4;h++)v[h]+=x*q[h*128+d];
        }
        float s=0;
        for(int h=0;h<4;h++)s+=fmaxf(0.f,warp(v[h]));
        if(!lane)rank[i]=s*rsqrtf(128.f);
    }
}
KERNEL index_scores(const float *q,const float *pool,float *rank,const int *meta){
    index_scores_impl(q,pool,rank,meta);
}

// Exact 512th-largest nonnegative FP32 score by four radix passes.
// Prefix counts compact all winners in sequence order, breaking ties
// in favor of the earliest groups. No CPU synchronization or sorting.
KERNEL choose_groups(const float *rank,int *groups,const int *meta){
    rank+=Z; groups+=Z; meta+=blockIdx.z*META;
    int n=(meta[1]+1)/4;
    if(n<=512)return;
    __shared__ unsigned bins[16][256],coarse[16],cut;
    __shared__ int need,warp_above[16],warp_equal[16];
    if(!T){cut=0;need=512;}
    __syncthreads();
    unsigned mask=0;
    for(int shift=24;shift>=0;shift-=8){
        for(int i=T;i<4096;i+=512)bins[i/256][i%256]=0;
        __syncthreads();
        for(int i=T;i<n;i+=512){
            unsigned bits=__float_as_uint(rank[i]);
            if((bits&mask)==cut)atomicAdd(&bins[T/32][(bits>>shift)&255],1u);
        }
        __syncthreads();
        if(T<256){
            unsigned count=0;
            for(int j=0;j<16;j++)count+=bins[j][T];
            bins[0][T]=count;
        }
        __syncthreads();
        if(T<16){
            unsigned total=0;
            for(int j=0;j<16;j++)total+=bins[0][T*16+j];
            coarse[T]=total;
        }
        __syncthreads();
        // Walk sixteen group totals, then the sixteen bins of one group.
        if(!T){
            int g=15,b;
            while(need>(int)coarse[g])need-=coarse[g--];
            for(b=g*16+15;need>(int)bins[0][b];b--)need-=bins[0][b];
            cut|=unsigned(b)<<shift;
        }
        mask|=255u<<shift;
        __syncthreads();
    }
    int begin=n*T/512,end=n*(T+1)/512;
    int greater=0,tied=0;
    for(int i=begin;i<end;i++){
        unsigned bits=__float_as_uint(rank[i]);
        greater+=bits>cut;tied+=bits==cut;
    }
    // Counts in earlier threads: a scan inside each warp, then whole warps.
    int lane=T%32,above=greater,equal=tied;
    #pragma unroll
    for(int d=1;d<32;d*=2){
        int a=__shfl_up_sync(0xffffffff,above,d),e=__shfl_up_sync(0xffffffff,equal,d);
        if(lane>=d){above+=a;equal+=e;}
    }
    if(lane==31){warp_above[T/32]=above;warp_equal[T/32]=equal;}
    __syncthreads();
    above-=greater;equal-=tied;
    for(int w=0;w<T/32;w++){above+=warp_above[w];equal+=warp_equal[w];}
    int dest=above+min(need,equal),remain=need-equal;
    for(int i=begin;i<end;i++){
        unsigned bits=__float_as_uint(rank[i]);
        if(bits>cut || (bits==cut && remain-->0))groups[dest++]=i;
    }
}

DEVICE int selected_count(int count){ return min(512,count/4)*4+count%4; }
DEVICE int source_row(int t,int count,const int *groups){
    if(count<2052)return t;
    if(t>=2048)return (count&~3)+t-2048;
    return 4*groups[t/4]+t%4;
}

DEVICE void rope_impl(float *q,const float *k,const float *v,const float *qn,const float *kn,Half *kv,const int *meta){
    k+=Z; v+=Z; meta+=blockIdx.z*META;
    int h=B,j=T,p=meta[1];
    bool key=h>=16;
    if(p<0 || (!key && !q))return; // MTP prefix K/V only
    float x=key?k[(h-16)*256+j]:q[Z+h*512+j];
    float a=rsqrtf(sum(x*x)/256+1e-6f);
    __shared__ float temp[256];
    temp[j]=x*a*(key?kn[j]:qn[j]);__syncthreads();
    float y=rotate(temp,j,p);
    if(key){
        int i=(h-16)*256+j;
        kv[p*1024+i]=pack_half(y);
        kv[p*1024+512+i]=pack_half(v[i]);
    }else q[Z+h*512+j]=y;
}
KERNEL rope(float *q,const float *k,const float *v,const float *qn,const float *kn,Half *kv,const int *meta){
    rope_impl(q,k,v,qn,kn,kv,meta);
}

// Reduce eight per-thread values over the block: warps by shuffle, then one
// thread per value walks the warp results in order.
DEVICE void reduce8(float *v,bool peak,float (*tile)[8],float *out){
    #pragma unroll
    for(int k=0;k<8;k++){
        float x=v[k];
        #pragma unroll
        for(int d=16;d;d>>=1){
            float y=__shfl_xor_sync(0xffffffff,x,d);
            x=peak?fmaxf(x,y):x+y;
        }
        if(T%32==0)tile[T/32][k]=x;
    }
    __syncthreads();
    if(T<8){
        float x=tile[0][T];
        for(int w=1;w<blockDim.x/32;w++)x=peak?fmaxf(x,tile[w][T]):x+tile[w][T];
        out[T]=x;
    }
    __syncthreads();
}
DEVICE void load8(const float4 *p,float *v){
    float4 a=p[0],b=p[1];
    v[0]=a.x;v[1]=a.y;v[2]=a.z;v[3]=a.w;v[4]=b.x;v[5]=b.y;v[6]=b.z;v[7]=b.w;
}
DEVICE void store8(float4 *p,const float *v){
    p[0]=make_float4(v[0],v[1],v[2],v[3]);
    p[1]=make_float4(v[4],v[5],v[6],v[7]);
}
// Scores live as score[(kv_h*2052+t)*8+sub]: the eight query heads that
// share one K/V head sit together, so one row's weights load at once.
DEVICE size_t score_row(int kv_h,int t){ return ((size_t)kv_h*2052+t)*8; }
// Row of the score table past the last selected row: 1/total per query head.
#define SCALE_ROW 2051
// One block per K/V head turns the scores of its eight query heads into
// softmax weights. They stay unnormalized: values_gqa applies 1/total.
KERNEL attention_softmax(float *score,const int *meta){
    score+=Z; meta+=blockIdx.z*META;
    int n=selected_count(meta[1]+1);
    float4 *rows=(float4*)(score+score_row(B,0));
    __shared__ float tile[32][8],peak[8],total[8];
    float v[8],best[8],mass[8];
    #pragma unroll
    for(int k=0;k<8;k++){best[k]=-1e30f;mass[k]=0;}
    for(int t=T;t<n;t+=blockDim.x){
        load8(rows+2*t,v);
        #pragma unroll
        for(int k=0;k<8;k++)best[k]=fmaxf(best[k],v[k]);
    }
    reduce8(best,true,tile,peak);
    for(int t=T;t<n;t+=blockDim.x){
        load8(rows+2*t,v);
        #pragma unroll
        for(int k=0;k<8;k++){v[k]=__expf(v[k]-peak[k]);mass[k]+=v[k];}
        store8(rows+2*t,v);
    }
    reduce8(mass,false,tile,total);
    if(T<8)score[score_row(B,SCALE_ROW)+T]=1.f/total[T];
}
DEVICE float half_bits(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
DEVICE void unpack_halves(uint4 bits,float *v){
    v[0]=half_bits(bits.x&0xffff); v[1]=half_bits(bits.x>>16);
    v[2]=half_bits(bits.y&0xffff); v[3]=half_bits(bits.y>>16);
    v[4]=half_bits(bits.z&0xffff); v[5]=half_bits(bits.z>>16);
    v[6]=half_bits(bits.w&0xffff); v[7]=half_bits(bits.w>>16);
}
// One warp scores one selected row against the eight query heads of its K/V
// head. The block first copies those queries into shared memory.
DEVICE void scores_gqa_impl(const float *q,const Half *kv,float *score,const int *groups,const int *meta){
    q+=Z; score+=Z; groups+=Z; meta+=blockIdx.z*META;
    int kv_h=blockIdx.y, l=T%32, count=meta[1]+1, n=selected_count(count);
    if((int)B*4>=n)return;
    __shared__ float4 query[8][64];
    for(int i=T;i<512;i+=blockDim.x)
        query[i/64][i%64]=((const float4*)(q+(kv_h*8+i/64)*512))[i%64];
    __syncthreads();
    for(int t=B*4+T/32;t<n;t+=gridDim.x*4){
        const uint4 *row=(const uint4*)(kv+source_row(t,count,groups)*1024+kv_h*256);
        float k[8],s[8];
        unpack_halves(row[l],k);
        #pragma unroll
        for(int sub=0;sub<8;sub++){
            float4 qa=query[sub][l*2], qb=query[sub][l*2+1];
            float v=__fadd_rn(__fmul_rn(qa.x,k[0]),__fmul_rn(qa.y,k[1]));
            v=__fadd_rn(v,__fmul_rn(qa.z,k[2]));
            v=__fadd_rn(v,__fmul_rn(qa.w,k[3]));
            v=__fadd_rn(v,__fmul_rn(qb.x,k[4]));
            v=__fadd_rn(v,__fmul_rn(qb.y,k[5]));
            v=__fadd_rn(v,__fmul_rn(qb.z,k[6]));
            v=__fadd_rn(v,__fmul_rn(qb.w,k[7]));
            s[sub]=warp(v)/16.f;
        }
        if(l)continue;
        store8((float4*)(score+score_row(kv_h,t)),s);
    }
}
KERNEL scores_gqa(const float *q,const Half *kv,float *score,const int *groups,const int *meta){
    scores_gqa_impl(q,kv,score,groups,meta);
}
// One block owns eight value dimensions of one K/V head. Each thread sums
// its own subset of the selected rows for the eight query heads sharing that
// head, so a 2,048-row window costs nine rows per thread instead of 256.
DEVICE void values_gqa_impl(const Half *kv,const float *score,const float *q,float *out,const int *groups,const int *meta){
    score+=Z; q+=Z; out+=Z; groups+=Z; meta+=blockIdx.z*META;
    int kv_h=B/32, chunk=B%32, count=meta[1]+1, n=selected_count(count);
    float acc[64]={};
    for(int t=T;t<n;t+=blockDim.x){
        const uint4 *row=(const uint4*)(kv+source_row(t,count,groups)*1024+512+kv_h*256);
        float s[8],v[8];
        load8((const float4*)(score+score_row(kv_h,t)),s);
        unpack_halves(row[chunk],v);
        #pragma unroll
        for(int sub=0;sub<8;sub++){
            #pragma unroll
            for(int d=0;d<8;d++)acc[sub*8+d]+=s[sub]*v[d];
        }
    }
    // Warps past the last row hold only zeros: a short context skips them.
    int live=(min((int)blockDim.x,n)+31)/32;
    __shared__ float part[32][64];
    if(T/32<live){
        #pragma unroll
        for(int k=0;k<64;k++){
            float total=warp(acc[k]);
            if(T%32==0)part[T/32][k]=total;
        }
    }
    __syncthreads();
    if(T>=64)return;
    float y=0;
    for(int w=0;w<live;w++)y+=part[w][T];
    int head=kv_h*8+T/8, dim=chunk*8+T%8;
    y*=score[score_row(kv_h,SCALE_ROW)+T/8];
    out[head*256+dim]=y*sig(q[head*512+256+dim]);
}
KERNEL values_gqa(const Half *kv,const float *score,const float *q,float *out,const int *groups,const int *meta){
    values_gqa_impl(kv,score,q,out,groups,meta);
}
