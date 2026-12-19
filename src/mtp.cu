// Qwen4 native prediction layer. Token t[p] is paired with the target
// residual at p-1. The first prompt token has no predecessor.
KERNEL mtp_prepare(const int *tokens,const float *res,const float *prior,
                   const byte *emb,const float *en,const float *hn,
                   int *qx,float2 *qd,int *meta,int ingest) {
    int z=blockIdx.z;
    tokens+=z*META;
    const float *h=ingest ? (z?res+(z-1)*ARENA:prior) : res;
    if(!B && !T){
        meta[z*META]=tokens[0];
        meta[z*META+1]=tokens[1]-ingest;
    }
    const byte *w=emb+(size_t)tokens[0]*64*34;
    qx+=z*QINTS; qd+=z*QBLOCKS;
    int n=B?8192:2048;
    float ss=0.f;
    for(int i=T;i<n;i+=256){
        const byte *b=w+34*(i/32);
        float v=B?h[i]:fp16(b)*(signed char)b[2+i%32];
        ss+=v*v;
    }
    float a=rsqrtf(sum(ss)/n+1e-6f);
    for(int i=T;i<n;i+=256){
        const byte *b=w+34*(i/32);
        float v=B?h[i]:fp16(b)*(signed char)b[2+i%32];
        int k=(B?2048:0)+i;
        quant32(v*a*(B?hn[i]:en[i]),qx+(k/32)*8,qd+k/32);
    }
}

// Reuse the projection of the embedding for all four streams. Quantized
// activations hold one embedding followed by four normalized hidden rows.
KERNEL mtp_eh(const byte *w,const int *qx,const float2 *qd,float *out){
    int lane=T%32,t=lane%4,r=B*4+T/32;
    qx+=blockIdx.z*QINTS; qd+=blockIdx.z*QBLOCKS;
    w+=(size_t)r*128*34;
    float e=0.f,hidden[4]={};
    #pragma unroll 2
    for(int k=lane/4;k<64;k+=8){
        float d;int a,b;
        q8_pair<false>(w,k,t,d,a,b);
        e+=dot_act(a,b,load_act(qx+k*8,t,t+4))*(d*qd[k].x);
        q8_pair<false>(w,k+64,t,d,a,b);
        #pragma unroll
        for(int j=0;j<4;j++){
            int off=(j+1)*64+k;
            hidden[j]+=dot_act(a,b,load_act(qx+off*8,t,t+4))*(d*qd[off].x);
        }
    }
    for(int j=0;j<4;j++){
        float v=warp(e+hidden[j]);
        if(!lane)out[Z+j*2048+r]=v;
    }
}

// Retain raw index keys as well as the pooled entries. Replacing the
// rejected suffix then needs no rollback of a running sum.
KERNEL mtp_key(const float *k,float *raw,const int *meta){
    int p=meta[blockIdx.z*META+1];
    if(p>=0)raw[p*128+T]=k[Z+T];
}
KERNEL mtp_index(float *q,const float *raw,const float *qn,const float *kn,
                 float *pool,const int *meta,int ingest){
    int p=meta[blockIdx.z*META+1], j=T;
    bool key=B==0;
    if(p<0 || (key?p%4!=3:(ingest||p<2051)))return;
    __shared__ float row[128];
    float v;
    if(key){
        p-=3;
        const float *k=raw+p*128+j;
        v=(k[0]+k[128]+k[256]+k[384])*.25f;
    }else v=q[Z+(B-1)*128+j];
    row[j]=v*rsqrtf(sum(v*v)/128+1e-6f)*(key?kn[j]:qn[j]);
    __syncthreads();
    float y=rotate(row,j,p);
    if(key)pool[(1+p/4)*128+j]=y;
    else q[Z+(B-1)*128+j]=y;
}

template<bool UP>
DEVICE void mtp_expert(const byte *w,const byte *u,const int *qx,const float2 *qd,
                       const int *ids,float *y){
    int slot=blockIdx.y,lane=T%32,t=lane%4,r=B*4+T/32;
    int rows=UP?512:2048, blocks=UP?64:16;
    size_t off=(size_t)(ids[slot]*rows+r)*blocks*34;
    if(!UP){qx+=slot*128;qd+=slot*16;}
    float g=0.f,h=0.f;
    for(int k=lane/4;k<blocks;k+=8){
        Act a=load_act(qx+k*8,t,t+4);
        float scale; int x0,x1;
        q8_pair<false>(w+off,k,t,scale,x0,x1);
        g+=dot_act(x0,x1,a)*(scale*qd[k].x);
        if(UP){
            q8_pair<false>(u+off,k,t,scale,x0,x1);
            h+=dot_act(x0,x1,a)*(scale*qd[k].x);
        }
    }
    g=warp(g); if(UP)h=warp(h);
    if(!lane)y[slot*rows+r]=UP?g*sig(g)*h:g;
}
KERNEL direct_up_q8(const byte *w,const byte *u,const int *qx,const float2 *qd,const int *ids,float *y){
    mtp_expert<true>(w,u,qx,qd,ids,y);
}
KERNEL direct_down_q8(const byte *w,const int *qx,const float2 *qd,const int *ids,float *y){
    mtp_expert<false>(w,nullptr,qx,qd,ids,y);
}
KERNEL mtp_next(const float *best,int *control){
    int id=(int)*best;
    control[2]=(id>=0 && id<VOCAB)?id:0;
    control[3]=control[1]+1;
}
