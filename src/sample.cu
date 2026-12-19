// Sortable FP32 bits followed by a token id, with larger ids winning ties.
// Zero means disallowed or padding. All ones reports a non-finite logit.
typedef unsigned long long Rank;
DEVICE Rank token_rank(float x, unsigned id) {
    if (!isfinite(x)) return ~Rank(0);
    unsigned bits=__float_as_uint(x);
    unsigned key=bits ^ ((bits>>31) ? 0xffffffffu : 0x80000000u);
    return (Rank(key)<<32) | id;
}

// Each block reduces a 1024-element tile to at most 32 candidates. The
// subsequent two passes merge 256 tiles into eight, then one. The bit mask
// comes directly from the parser after the preceding token was consumed.
KERNEL sample_top(const float *logits,const unsigned *params,const Rank *src,
                  Rank *out,int count){
    // Intermediate tiles are private to each activation arena. Pack only the
    // final candidate rows contiguously for a single device-to-host copy.
    if(src)src+=Z/2;
    out+=gridDim.x==1?blockIdx.z*32:Z/2;
    logits+=blockIdx.z*VOCAB;
    unsigned k=params[1], lane=T%32;
    Rank items[4]={};
    #pragma unroll
    for(int i=0;i<4;i++){
        unsigned j=B*1024+i*256+T;
        if(j>=count)continue;
        if(src){
            if(lane<k)items[i]=src[j];
        }else if(!params[2] || ((params[3+j/32]>>(j%32))&1u)){
            items[i]=token_rank(logits[params[0]*VOCAB+j],j);
        }
    }
    __shared__ Rank best[8];
    __shared__ Rank winner;
    for(unsigned round=0;round<k;round++){
        Rank v=0;
        #pragma unroll
        for(int i=0;i<4;i++)v=max(v,items[i]);
        #pragma unroll
        for(int d=16;d>0;d>>=1)v=max(v,__shfl_xor_sync(0xffffffff,v,d));
        if(!lane)best[T/32]=v;
        __syncthreads();
        if(T<32){
            v=best[lane%8];
            #pragma unroll
            for(int d=4;d>0;d>>=1)v=max(v,__shfl_xor_sync(0xffffffff,v,d));
            if(!T){winner=v;out[B*32+round]=v;}
        }
        __syncthreads();
        Rank w=winner;
        if(!w) {
            if(T+round+1<k)out[B*32+T+round+1]=0;
            return;
        }
        #pragma unroll
        for(int i=0;i<4;i++)if(items[i]==w)items[i]=0;
    }
}

// One lane per candidate. The final summation and CDF walk stay in
// rank order, matching the scalar sampler. Close calls fall back to
// the host before committing state, to avoid an exp rounding tie.
KERNEL sample_pick(const Rank *packed,const unsigned *params,float *out,int n){
    int row=blockIdx.z,k=params[1];
    const Rank *items=packed+row*32;
    unsigned key=items[min((int)T,k-1)]>>32;
    float v=__uint_as_float(key ^ (key>>31 ? 0x80000000u : 0xffffffffu));
    float best=__shfl_sync(0xffffffff,v,0);
    __shared__ float weights[32];
    float temp=__uint_as_float(params[3]),p=__uint_as_float(params[4]);
    weights[T]=expf((v-best)/temp);
    __syncwarp();
    if(T)return;
    float z=0.f,total=0.f;
    for(int j=0;j<k;j++) z+=weights[j];
    bool close=!isfinite(z);
    float limit=__fmul_rn(p,z);
    for(int j=0;j<k;j++){
        total+=weights[j];
        if(p<1.f && fabsf(total-limit)<1e-5f*z) close=true;
        if(total>=limit) break;
    }
    float draw=__fmul_rn(__uint_as_float(params[5+row]),total);
    unsigned id=(unsigned)items[0];
    for(int j=0;j<k;j++){
        draw-=weights[j];
        if(fabsf(draw)<1e-5f*total) close=true;
        if(draw<=0.f){ id=(unsigned)items[j];break; }
    }
    float confidence=weights[0]/total;
    out[row]=(close || fabsf(confidence-0.8f)<1e-5f || id>=VOCAB)?-1.f:(float)id;
    out[n+1+row]=confidence;
}

// Sun et al., Block Verification Accelerates Speculative Decoding,
// arXiv:2403.10444, Alg. 2. One warp per conditional target distribution.
// The last row represents the full-accept bonus. q contains only the
// drafter's top 16, whereas p covers the target's actual top-k/top-p.
DEVICE void block_decide(const Rank *ranked,const unsigned *params,const int *proposal,
                         int guessed,float *out,int n){
    int row=T/32,lane=T%32,k=params[1];
    const Rank *items=ranked+row*32;
    Rank item=items[min(lane,k-1)];
    unsigned key=item>>32,id=(unsigned)item;
    float v=__uint_as_float(key ^ (key>>31 ? 0x80000000u : 0xffffffffu));
    float mx=__shfl_sync(0xffffffffu,v,0);
    float w=lane<k ? expf((v-mx)/__uint_as_float(params[3])) : 0.f;
    __shared__ float weights[8][32],ratio[8],survival[8],mass[8];
    __shared__ int accepted;
    weights[row][lane]=w;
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
    float p=lane<active ? w/total : 0.f, q=0.f;
    if(row<n-1){

        float draft_p=0.f;
        #pragma unroll
        for(int i=0;i<16;i++){
            float value=__int_as_float(proposal[16+i]);
            if(proposal[i]==id) q=value;
            if(proposal[i]==guessed) draft_p=value;
        }
        float target_p=warp(lane<active && id==guessed?p:0.f);
        if(!lane){
            ratio[row]=target_p/draft_p;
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
    float residual=row==n-1?p:fmaxf(0.f,survival[row]*p-q);
    float sum=warp(residual);
    if(!lane) mass[row]=sum;
    __syncthreads();
    if(!T){
        int keep=0;
        for(int i=1;i<n;i++){
            float h=survival[i];
            if(i<n-1 && h<1.f) h=mass[i]/(1.f-h+mass[i]);
            if(__uint_as_float(params[4+i])<h) keep=i;
        }
        accepted=keep;
    }
    __syncthreads();
    if(row==accepted){
        weights[row][lane]=residual;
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
            out[n]=pick<0?-1.f:(float)(row+1);
        }
    }
}

KERNEL block_pick(const Rank *ranked,const unsigned *params,const int *meta,float *out,int n){
    int row=T/32;
    int guess=row<n-1 ? meta[(row+1)*META] : 0;
    block_decide(ranked,params,meta+32*META+32*row,guess,out,n);
}
