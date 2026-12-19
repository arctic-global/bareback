// DFlash2: only a 2048-token window is visible. Extra ring slots ensure
// speculative writes cannot evict any still-live context on a rejection.
#define RING 2112
KERNEL feature_mean(const float *res,float *dest){
    int i=Z+I;
    dest[i]=(res[i]+res[i+2048]+res[i+4096]+res[i+6144])*0.25f;
}
DEVICE float q8row(const byte *w,int i){
    const byte *p=w+34*(i/32);
    return fp16(p)*(signed char)p[2+i%32];
}
KERNEL draft_embed(const byte *w,const int *meta,int mask,float *res){
    int id=blockIdx.z==0?meta[0]:mask;
    res[Z+I]=q8row(w,id*2048+I);
}
KERNEL draft_conv(const float *x,const float *dynamic,const float *base,
                  float *y,int side){
    int i=I;
    const float *coef=dynamic+Z+side*256;
    base+=side*4096;
    float v=x[Z+i]*(coef[i/16]+base[i]);
    if(blockIdx.z)v+=x[Z-ARENA+i]*(coef[i/16+128]+base[i+2048]);
    if(side)y[Z+i]+=v;
    else y[Z+i]=v;
}
// The committed context projects only K/V. The eight draft positions also
// project Q and use the same RoPE and RMS-normalized key space.
KERNEL draft_rope(float *q,const float *k,const float *v,const float *qn,
                  const float *kn,float *cache,const int *meta){
    int p=meta[1]+blockIdx.z,j=T;
    bool key=B<2;
    float x=key?k[Z+I]:q[Z+I-256];
    __shared__ float row[128];
    float inv=rsqrtf(sum(x*x)/128+1e-6f);
    row[j]=x*inv*(key?kn[j]:qn[j]);__syncthreads();
    float angle=p*powf(1e7f,-float(j%64)/64);
    float y=row[j]*cosf(angle)+(j<64?-1:1)*row[j^64]*sinf(angle);
    if(key){
        int i=(p%RING)*512+I;
        cache[i]=y;cache[i+256]=v[Z+I];
    }else q[Z+I-256]=y;
}
KERNEL draft_scores(const float *q,const float *cache,const int *meta,float *scores){
    int h=blockIdx.y,l=T%32,p=meta[1]+blockIdx.z;
    int start=max(0,p+1-2048);
    for(int t=B*4+T/32;t<=p-start;t+=gridDim.x*4){
        int r=((start+t)%RING)*512+h/8*128;
        float a=0;
        for(int j=l;j<128;j+=32)a+=q[Z+h*128+j]*cache[r+j];
        a=warp(a);
        if(!l)scores[Z+h*2048+t]=a*rsqrtf(128.f);
    }
}
KERNEL draft_values(const float *scores,const float *cache,const int *meta,float *out){
    int p=meta[1]+blockIdx.z,start=max(0,p+1-2048),n=p-start+1;
    __shared__ float a[2048];
    scores+=Z+B*2048;
    float mx=-1e30f;
    for(int i=T;i<n;i+=128)mx=fmaxf(mx,scores[i]);
    a[T]=mx;__syncthreads();
    for(int d=64;d;d/=2){
        if(T<d)a[T]=fmaxf(a[T],a[T+d]);
        __syncthreads();
    }
    mx=a[0];__syncthreads();
    float den=0;
    for(int i=T;i<n;i+=128){float f=__expf(scores[i]-mx);den+=f;a[i]=f;}
    den=sum(den);
    float y=0;
    for(int i=0;i<n;i++)y+=a[i]*cache[((i+start)%RING)*512+256+B/8*128+T];
    out[Z+I]=y/den;
}

// Top 16 per position using warp shuffle reduction instead of 144 syncthreads barriers.
KERNEL draft_top(const float *logits,int *tiles,int *ids){
    if(blockIdx.z==0)return;
    logits+=blockIdx.z*VOCAB;tiles+=Z;
    int local_id[16];
    float local_v[16];
    int count=ids?16:4, lane=T&31, wid=T>>5;
    #pragma unroll
    for(int i=0;i<16;i++){
        if(i<count){
            int id=ids?tiles[i*256+T]:int(B*1024+i*256+T);
            local_id[i]=id;
            local_v[i]=(id>=0&&id<VOCAB)?logits[id]:-1e30f;
        }else{
            local_id[i]=-1;
            local_v[i]=-1e30f;
        }
    }
    __shared__ float wv[8];
    __shared__ int wi[8];
    __shared__ int chosen;
    for(int k=0;k<16;k++){
        float best=-1e30f;int winner=-1;
        #pragma unroll
        for(int i=0;i<16;i++){
            if(i<count && local_id[i]>=0 && (local_v[i]>best || (local_v[i]==best && (winner<0 || local_id[i]<winner)))){
                best=local_v[i];winner=local_id[i];
            }
        }
        #pragma unroll
        for(int d=16;d>0;d>>=1){
            float ov=__shfl_xor_sync(0xffffffff,best,d);
            int oi=__shfl_xor_sync(0xffffffff,winner,d);
            if(oi>=0 && (ov>best || (ov==best && (winner<0 || oi<winner)))){best=ov;winner=oi;}
        }
        if(lane==0){wv[wid]=best;wi[wid]=winner;}
        __syncthreads();
        if(wid==0){
            best=lane<8?wv[lane]:-1e30f;
            winner=lane<8?wi[lane]:-1;
            #pragma unroll
            for(int d=4;d>0;d>>=1){
                float ov=__shfl_xor_sync(0xffffffff,best,d);
                int oi=__shfl_xor_sync(0xffffffff,winner,d);
                if(oi>=0 && (ov>best || (ov==best && (winner<0 || oi<winner)))){best=ov;winner=oi;}
            }
            if(lane==0){
                chosen=winner;
                if(ids)ids[blockIdx.z*16+k]=winner;
                else tiles[B*16+k]=winner;
            }
        }
        __syncthreads();
        int id=chosen;
        #pragma unroll
        for(int i=0;i<16;i++)if(i<count && local_id[i]==id)local_id[i]=-1;
    }
}
// One warp per candidate, predecessor-dependent logits from the rank-256 selector.
KERNEL draft_walk(const float *logits,const int *ids,const float *gate,
                  const byte *prev,const byte *next,int *meta,int *tokens,const byte *tool_guard){
    int c=T/32,l=T%32;
    __shared__ float scores[16];
    if(T==0)tokens[0]=meta[0];__syncthreads();
    for(int b=1;b<8;b++){
        int id=max(0,ids[16*b+c]),pred=max(0,tokens[b-1]);
        float s=0;
        for(int j=l;j<256;j+=32)
            s+=q8row(next,id*256+j)*(gate[b*ARENA+j]*q8row(prev,pred*256+j));
        s=warp(s);
        if(!l)scores[c]=s+logits[b*VOCAB+id];
        __syncthreads();
        if(!T){
            int best=0;
            for(int i=1;i<16;i++)if(scores[i]>scores[best])best=i;
            const float temperature=__int_as_float(meta[2]);
            if(temperature>0.f) {
                // Store the conditional 16-way distribution beyond all input
                // rows used by verification. The 64-row minimum reserves it.
                int *q=meta+32*META+32*(b-1);
                int excluded=meta[3];
                // -2 keeps complete and split tool tags out of the draft
                // distribution. The target can open one as correction/bonus.
                best=-1;
                for(int i=0;i<16;i++){
                    int id=ids[16*b+i];
                    if(id==excluded || (excluded==-2 && tool_guard[id])) continue;
                    if(best<0 || scores[i]>scores[best])best=i;
                }
                if(best<0){
                    // A point mass on a safe token is still a valid proposal.
                    for(int i=0;i<16;i++){q[i]=i?-1:0;q[16+i]=__float_as_int(i?0.f:1.f);}
                    tokens[b]=0;
                }else{
                float mx=scores[best],sum=0.f;
                for(int i=0;i<16;i++){
                    q[i]=ids[16*b+i];
                    scores[i]=(q[i]==excluded || (excluded==-2 && tool_guard[q[i]])) ? 0.f : expf((scores[i]-mx)/temperature);
                    sum+=scores[i];
                }
                float draw=__int_as_float(meta[3+b])*sum;
                bool chosen=false;
                for(int i=0;i<16;i++){
                    q[16+i]=__float_as_int(scores[i]/sum);
                    if(!chosen && scores[i]>0.f) {
                        best=i;
                        draw-=scores[i];
                        chosen=draw<0.f;
                    }
                }
                }
            }
            if(best>=0)tokens[b]=ids[16*b+best];
        }
        __syncthreads();
    }
}
