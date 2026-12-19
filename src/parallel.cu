// One warp multiplies 16 Q8 rows by 16 prompt positions. Keep the GGUF
// scale boundary at K=32. The integer dot is exact inside each MMA tile.
// This changes the FP32 reduction order, so use only for prompt ingestion.
template<bool PACKED>
DEVICE void dense_mma16(const byte *w,const int *qx,const float2 *qd,float *y,
                int n,int rows,int ys){
    int row=(B*4+T/32)*16;
    if(row>=rows)return;
    int lane=T%32,g=lane/4,t=lane%4;
    int z=blockIdx.z*16, nb=n/32;
    const byte *a=w+(size_t)(row+g)*nb*34;
    qx+=(z+g)*QINTS;
    qd+=z*QBLOCKS;
    float acc[2][4]={};
    #pragma unroll 2
    for(int k=0;k<nb;k++){
        int a0,a1,a2,a3; float d0,d1;
        q8_pair<PACKED>(a,k,t,d0,a0,a2);
        q8_pair<PACKED>(a+8*nb*34,k,t,d1,a1,a3);
        #pragma unroll
        for(int j=0;j<2;j++){
            const int *b=qx+j*8*QINTS+k*8+t;
            int v0,v1,v2,v3;
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};"
                : "=r"(v0),"=r"(v1),"=r"(v2),"=r"(v3)
                : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b[0]),"r"(b[4]));
#if FINE
            int c0=254*v0,c1=254*v1,c2=254*v2,c3=254*v3;
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                : "=r"(v0),"=r"(v1),"=r"(v2),"=r"(v3)
                : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b[PLANE]),"r"(b[PLANE+4]),
                  "r"(c0),"r"(c1),"r"(c2),"r"(c3));
#endif
            float e0=qd[(j*8+2*t)*QBLOCKS+k].x;
            float e1=qd[(j*8+2*t+1)*QBLOCKS+k].x;
            acc[j][0]+=v0*(d0*e0);
            acc[j][1]+=v1*(d0*e1);
            acc[j][2]+=v2*(d1*e0);
            acc[j][3]+=v3*(d1*e1);
        }
    }
    #pragma unroll
    for(int j=0;j<2;j++){
        float *p=y+(z+8*j+2*t)*ys+row+g;
        p[0]=acc[j][0];p[ys]=acc[j][1];
        p[8]=acc[j][2];p[ys+8]=acc[j][3];
    }
}

// Produce every prefill position independently using the original convolution
// inputs. Separate output storage avoids readers racing earlier positions.
KERNEL conv_prompt(const float *x,const float *w,const float *hist,float *out){
    int i=I,b=blockIdx.z;
    const float *p=x+i;
    float a=b<3?hist[b*8192+i]:p[(b-3)*ARENA];
    float c=b<2?hist[(b+1)*8192+i]:p[(b-2)*ARENA];
    float d=b<1?hist[(b+2)*8192+i]:p[(b-1)*ARENA];
    float v=a*w[4*i]+c*w[4*i+1]+d*w[4*i+2]+p[b*ARENA]*w[4*i+3];
    v*=sig(v);
    if(B<32)v*=rsqrtf(sum(v*v)+1e-6f);
    out[Z+i]=v;
}
// Copy only the last three original input rows after conv_prompt completes.
KERNEL conv_tail(const float *x,float *hist,int batch){
    hist[I]=x[(batch-3+I/8192)*ARENA+I%8192];
}
// Each pair of gate coefficients is shared by 128 state columns. The prompt
// computes them in parallel, once per head and position.
KERNEL delta_gates(const float *ba,const float *dt,const float *a,float *gates){
    int h=T;
    float z=ba[Z+h+32]+dt[h];
    gates[Z+h]=__expf(a[h]*(fmaxf(z,0.f)+log1pf(__expf(-fabsf(z)))));
    gates[Z+h+32]=sig(ba[Z+h]);
}

// Four-step delta-rule chunks for full prefill batches only. The lower
// triangle maps the three earlier key updates to each new dot product.
// Keys are shared by heads h and h+16. Each warp computes a separate pair.
KERNEL delta_gram(const float *x,float *gram){
    int i=blockIdx.z, j=T/32, lane=T%32;
    if(j>=i%4)return;
    const float *a=x+2048+B*128+lane;
    float dot=0;
    #pragma unroll
    for(int k=0;k<4;k++)
        dot+=a[i*ARENA+32*k]*a[(i/4*4+j)*ARENA+32*k];
    dot=warp(dot);
    if(!lane)gram[(i*16+B)*4+j]=dot;
}

KERNEL delta_chunk4(const float *x,const float *gates,const float *gram,
                    float *state,float *out,int batch){
    int lane=T%32,col=B*4+T/32,h=col/128,head=h%16;
    float mem[4];
    #pragma unroll
    for(int k=0;k<4;k++)mem[k]=state[col*128+32*k+lane];
    for(int base=0;base<batch;base+=4){
        float keys[4][4],q[4][4],dots[4]={},d[4],beta[4],value[4],cor[4];
        #pragma unroll
        for(int i=0;i<4;i++){
            int pos=base+i;
            d[i]=gates[pos*ARENA+h];
            beta[i]=gates[pos*ARENA+h+32];
            value[i]=x[pos*ARENA+4096+col];
            #pragma unroll
            for(int k=0;k<4;k++){
                int off=pos*ARENA+head*128+32*k+lane;
                keys[i][k]=x[off+2048];
                q[i][k]=x[off];
                dots[i]+=mem[k]*keys[i][k];
            }
            dots[i]=warp(dots[i]);
        }
        #pragma unroll
        for(int i=0;i<4;i++){
            float dot=dots[i];
            #pragma unroll
            for(int j=0;j<i;j++)
                dot=d[j]*dot+cor[j]*gram[((base+i)*16+head)*4+j];
            cor[i]=beta[i]*(value[i]-d[i]*dot);
            float acc=0;
            #pragma unroll
            for(int k=0;k<4;k++){
                mem[k]=mem[k]*d[i]+cor[i]*keys[i][k];
                acc+=mem[k]*q[i][k];
            }
            acc=warp(acc);
            if(!lane)out[(base+i)*ARENA+col]=acc*rsqrtf(128.f);
        }
    }
    #pragma unroll
    for(int k=0;k<4;k++)state[col*128+32*k+lane]=mem[k];
}

KERNEL q8_mma16(const byte *w,const int *qx,const float2 *qd,float *y,int n,int rows,int ys) {
    dense_mma16<false>(w,qx,qd,y,n,rows,ys);
}
KERNEL packed_q8_mma16(const byte *w,const int *qx,const float2 *qd,float *y,int n,int rows,int ys) {
    dense_mma16<true>(w,qx,qd,y,n,rows,ys);
}

#define STAGE 8                 // Q8 blocks of K staged per round
#define STAGE_INTS (STAGE*8+4)  // padded so a warp's 32 loads use 32 banks
#define STAGE_SCALES (STAGE+1)

// v = c + A (16 rows x 32) * B (32 x 8 positions), exact in int32.
DEVICE void mma_s8(int v[4],const int a[4],int b0,int b1,const int c[4]){
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
        : "=r"(v[0]),"=r"(v[1]),"=r"(v[2]),"=r"(v[3])
        : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1),
          "r"(c[0]),"r"(c[1]),"r"(c[2]),"r"(c[3]));
}

// Copy the next STAGE blocks of 64 positions into shared memory: the
// coarse plane, the fine plane after it, and the block scales.
DEVICE void stage_positions(int (*sx)[STAGE_INTS],float (*se)[STAGE_SCALES],
                const int *qx,const float2 *qd,int k0){
    for(int i=T;i<64*STAGE*8;i+=blockDim.x){
        int p=i/(STAGE*8),word=i%(STAGE*8);
        const int *src=qx+p*QINTS+k0*8+word;
        sx[p][word]=src[0];
#if FINE
        sx[64+p][word]=src[PLANE];
#endif
    }
    for(int i=T;i<64*STAGE;i+=blockDim.x)
        se[i/STAGE][i%STAGE]=qd[i/STAGE*QBLOCKS+k0+i%STAGE].x;
}

// Add staged block k to a lane's sums for 16 rows and 64 positions.
DEVICE void tile_block(float acc[8][4],const int a[4],const float d[2],
                const int (*sx)[STAGE_INTS],const float (*se)[STAGE_SCALES],
                int k,int g,int t){
    const int zero[4]={};
    #pragma unroll
    for(int j=0;j<8;j++){
        const int *b=sx[8*j+g]+k*8+t;
        int v[4];
        mma_s8(v,a,b[0],b[4],zero);
#if FINE
        const int *f=sx[64+8*j+g]+k*8+t;
        int c[4]={254*v[0],254*v[1],254*v[2],254*v[3]};
        mma_s8(v,a,f[0],f[4],c);
#endif
        float e0=se[8*j+2*t][k],e1=se[8*j+2*t+1][k];
        acc[j][0]+=v[0]*(d[0]*e0);
        acc[j][1]+=v[1]*(d[0]*e1);
        acc[j][2]+=v[2]*(d[1]*e0);
        acc[j][3]+=v[3]*(d[1]*e1);
    }
}

// A lane's own weights for STAGE blocks of K: the values and scales of its
// two rows.
struct Rows { int a[STAGE][4]; float d[STAGE][2]; };
template<bool PACKED>
DEVICE void load_rows(Rows &r,const byte *a,int nb,int k0,int t){
    #pragma unroll
    for(int k=0;k<STAGE;k++){
        q8_pair<PACKED>(a,k0+k,t,r.d[k][0],r.a[k][0],r.a[k][2]);
        q8_pair<PACKED>(a+8*nb*34,k0+k,t,r.d[k][1],r.a[k][1],r.a[k][3]);
    }
}

// One block multiplies 16 Q8 rows per warp by 64 prompt positions, so the
// weights are read once per 64 positions. The positions are staged in
// shared memory in rounds of STAGE blocks of K, and a lane reads the next
// round's weights while the current round multiplies. The sums and their
// order are those of dense_mma16.
template<bool PACKED>
DEVICE void dense_tile(const byte *w,const int *qx,const float2 *qd,float *y,
                int n,int rows,int ys){
    __shared__ int sx[128][STAGE_INTS];
    __shared__ float se[64][STAGE_SCALES];
    int row=(B*(blockDim.x/32)+T/32)*16;
    bool live=row<rows;
    int lane=T%32,g=lane/4,t=lane%4;
    int z=blockIdx.z*64, nb=n/32;
    const byte *a=w+(size_t)(row+g)*nb*34;
    qx+=z*QINTS;
    qd+=z*QBLOCKS;
    float acc[8][4]={};
    Rows now={},next={};
    if(live)load_rows<PACKED>(now,a,nb,0,t);
    for(int k0=0;k0<nb;k0+=STAGE){
        stage_positions(sx,se,qx,qd,k0);
        if(live&&k0+STAGE<nb)load_rows<PACKED>(next,a,nb,k0+STAGE,t);
        __syncthreads();
        #pragma unroll
        for(int k=0;live&&k<STAGE;k++)
            tile_block(acc,now.a[k],now.d[k],sx,se,k,g,t);
        __syncthreads();
        now=next;
    }
    if(!live)return;
    #pragma unroll
    for(int j=0;j<8;j++){
        float *p=y+(z+8*j+2*t)*ys+row+g;
        p[0]=acc[j][0];p[ys]=acc[j][1];
        p[8]=acc[j][2];p[ys+8]=acc[j][3];
    }
}

KERNEL q8_mma64(const byte *w,const int *qx,const float2 *qd,float *y,int n,int rows,int ys) {
    dense_tile<false>(w,qx,qd,y,n,rows,ys);
}
KERNEL packed_q8_mma64(const byte *w,const int *qx,const float2 *qd,float *y,int n,int rows,int ys) {
    dense_tile<true>(w,qx,qd,y,n,rows,ys);
}

// A job owns one expert and eight distinct prompt positions. The
// remaining positions for that expert stay on the original DP4A path.
// All columns in the MMA fragment use the same 32-element scale block.
struct ExpertTile { float v[4]; };
// A lane's part of 16 expert rows for one K block: values, scales, minimums.
struct ExpertRows { int a[4]; float d[2],m[2]; };
template<int KIND>
DEVICE ExpertRows expert_rows(const byte *weight, int k, int blocks, int row) {
    const int bytes = KIND==23 ? 136 : (KIND==12 ? 144 : 176);
    const byte *p = weight + (size_t)(row * (blocks/8) + k/8) * bytes;
    int lane = (k%8)*4 + T%4;
    ExpertRows r;
    decode_sb_t<KIND>(p,lane,r.a[0],r.a[2],r.d[0],r.m[0]);
    decode_sb_t<KIND>(p+blocks*bytes,lane,r.a[1],r.a[3],r.d[1],r.m[1]);
    return r;
}
DEVICE void expert_add(ExpertTile &acc, const ExpertRows &r, Act x, float2 ds0, float2 ds1) {
    const int zero[4]={};
    int v[4];
    mma_s8(v,r.a,x.c0,x.c1,zero);
#if FINE
    int c[4]={254*v[0],254*v[1],254*v[2],254*v[3]};
    mma_s8(v,r.a,x.f0,x.f1,c);
#endif
    acc.v[0]+=v[0]*(r.d[0]*ds0.x)-r.m[0]*ds0.y;
    acc.v[1]+=v[1]*(r.d[0]*ds1.x)-r.m[0]*ds1.y;
    acc.v[2]+=v[2]*(r.d[1]*ds0.x)-r.m[1]*ds0.y;
    acc.v[3]+=v[3]*(r.d[1]*ds1.x)-r.m[1]*ds1.y;
}
template<int KIND>
DEVICE void expert_product(const byte *weight, int k, int blocks, int row,
                           Act x, float2 ds0, float2 ds1, ExpertTile &acc) {
    expert_add(acc,expert_rows<KIND>(weight,k,blocks,row),x,ds0,ds1);
}

// Pack all eight routes per position across a whole prompt graph. Each
// expert owns consecutive eight-column jobs. Columns carry both token
// and router slot, so the final reduction stays in original router order.
// Max 512 positions plus at most seven padding columns per expert.
KERNEL wide_routes(const int *ids,int *jobs,int n){
    __shared__ int counts[256], first[256], cursor[256], total;
    counts[T]=cursor[T]=0;
    if(!T) total=0;
    __syncthreads();
    for(int i=T;i<n*8;i+=256) atomicAdd(counts+ids[(i/8)*ARENA+i%8],1);
    __syncthreads();
    int num=(counts[T]+7)/8;
    int start=num ? atomicAdd(&total,num) : 0;
    first[T]=start;
    for(int j=0;j<num;j++){
        int *job=jobs+1+9*(start+j);
        job[0]=T;
        if(j==num-1)for(int i=counts[T]-j*8;i<8;i++)job[i+1]=-1;
    }
    __syncthreads();
    if(!T)jobs[0]=total;
    for(int i=T;i<n*8;i+=256){
        int e=ids[(i/8)*ARENA+i%8];
        int j=atomicAdd(cursor+e,1);
        jobs[2+9*(first[e]+j/8)+j%8]=i;
    }
}

template<int KIND,bool UP,bool WIDE=false>
DEVICE void expert_mma(const byte *w,const byte *u,const int *qx,const float2 *qd,
                       const byte *groups,float *out) {
    const int base=WIDE ? 0 : blockIdx.z*64;
    groups+=base*ARENA*sizeof(float);
    out+=base*ARENA; qx+=base*QINTS; qd+=base*QBLOCKS;
    const int *jobs=(const int*)(groups+(WIDE?0:20000));
    if (blockIdx.y >= jobs[0]) return;
    const int *job=jobs+1+9*blockIdx.y;
    int e=job[0], g=(T%32)/4, t=T%4;
    const int rows=UP ? 512 : 2048, blocks=UP ? 64 : 16;
    int row=(B*4+T/32)*16+g;
    int z=job[1+g], z0=job[1+2*t], z1=job[2+2*t];
    const byte *slots=groups+3328+e;
    int slot0=WIDE?0:slots[z0*256], slot1=WIDE?0:slots[z1*256];
    int column=0;
    if(WIDE){
        column=z;
        slot0=z0&7; slot1=z1&7;
        z=max(z,0)/8;z0=max(z0,0)/8;z1=max(z1,0)/8;
    }
    int b=z*QBLOCKS+(UP ? 0 : (WIDE ? (column&7) : slots[z*256])*blocks);
    int b0=z0*QBLOCKS+(UP ? 0 : slot0*blocks);
    int b1=z1*QBLOCKS+(UP ? 0 : slot1*blocks);
    ExpertTile a={}, h={};
    #pragma unroll 2
    for (int k=0;k<blocks;k++) {
        // K-quant lanes carry consecutive four-byte words. Permute B to
        // match A. IQ4_XS already uses the native pair of half rows.
        Act x=load_qx_sb<KIND>(t,qx+(b+k)*8);
        float2 s0=qd[b0+k],s1=qd[b1+k];
        expert_product<KIND>(w,k,blocks,e*rows+row,x,s0,s1,a);
        if (UP) expert_product<KIND>(u,k,blocks,e*rows+row,x,s0,s1,h);
    }
    #pragma unroll
    for(int j=0;j<4;j++){
        int pos=(j&1)?z1:z0, slot=(j&1)?slot1:slot0;
        if(WIDE && job[1+2*t+(j&1)]<0) continue;
        float v=a.v[j];
        out[pos*ARENA+slot*rows+row+(j/2)*8]=UP ? v*sig(v)*h.v[j] : v;
    }
}

#define EXPERT_MMA(NAME, UP, WIDE) \
KERNEL NAME(const byte *w,const byte *u,const int *qx,const float2 *qd, \
            const byte *groups,float *out,int kind){ \
    if(kind==23) expert_mma<23,UP,WIDE>(w,u,qx,qd,groups,out); \
    else if(kind==12) expert_mma<12,UP,WIDE>(w,u,qx,qd,groups,out); \
    else expert_mma<13,UP,WIDE>(w,u,qx,qd,groups,out); \
}
EXPERT_MMA(moe_mma_up,true,false)
EXPERT_MMA(moe_mma_down,false,false)
EXPERT_MMA(wide_expert_up,true,true)
EXPERT_MMA(wide_expert_down,false,true)
#undef EXPERT_MMA

#define JOB 66                  // an expert, its column count and 64 columns

// As wide_routes, with jobs of up to 64 columns: an expert's weights are
// then decoded once per 64 routed positions instead of once per eight.
KERNEL wide_routes64(const int *ids,int *jobs,int n){
    __shared__ int counts[256], first[256], cursor[256], total;
    counts[T]=cursor[T]=0;
    if(!T) total=0;
    __syncthreads();
    for(int i=T;i<n*8;i+=256) atomicAdd(counts+ids[(i/8)*ARENA+i%8],1);
    __syncthreads();
    int num=(counts[T]+63)/64;
    int start=num ? atomicAdd(&total,num) : 0;
    first[T]=start;
    for(int j=0;j<num;j++){
        int *job=jobs+1+JOB*(start+j);
        job[0]=T;
        job[1]=min(64,counts[T]-64*j);
    }
    __syncthreads();
    if(!T)jobs[0]=total;
    for(int i=T;i<n*8;i+=256){
        int e=ids[(i/8)*ARENA+i%8];
        int j=atomicAdd(cursor+e,1);
        jobs[3+JOB*(first[e]+j/64)+j%64]=i;
    }
}

// Block of the quantized input a lane reads for a job's column: a
// position's residual, or for the down projection the hidden values of
// its router slot. Columns past the count read the job's first.
DEVICE int column_block(const int *job,int c,int slot_blocks){
    int col=job[2+(c<job[1] ? c : 0)];
    return (col/8)*QBLOCKS+(col&7)*slot_blocks;
}

// One block computes 64 rows of one expert for a job of up to 64 columns.
// A lane decodes AHEAD blocks of K at a time, so that their reads overlap,
// and reuses each for every group of eight columns. The sums and their
// order are those of expert_mma.
template<int KIND,bool UP>
DEVICE void expert_job(const byte *w,const byte *u,const int *qx,const float2 *qd,
                       const int *jobs,float *out) {
    if (blockIdx.y >= jobs[0]) return;
    const int *job=jobs+1+JOB*blockIdx.y;
    const int rows=UP ? 512 : 2048, blocks=UP ? 64 : 16, AHEAD=UP ? 8 : 4;
    int count=job[1], groups=(count+7)/8, g=(T%32)/4, t=T%4;
    int row=(B*4+T/32)*16+g, first=job[0]*rows+row;
    // A lane multiplies column g of each group and sums columns 2t, 2t+1.
    int b[8], b0[8], b1[8];
    #pragma unroll
    for (int j=0;j<8;j++) {
        b[j]=column_block(job,8*j+g,UP ? 0 : blocks);
        b0[j]=column_block(job,8*j+2*t,UP ? 0 : blocks);
        b1[j]=column_block(job,8*j+2*t+1,UP ? 0 : blocks);
    }
    ExpertTile a[8]={}, h[8]={};
    for (int k0=0;k0<blocks;k0+=AHEAD) {
        ExpertRows gate[AHEAD], up[AHEAD]={};
        #pragma unroll
        for (int k=0;k<AHEAD;k++) {
            gate[k]=expert_rows<KIND>(w,k0+k,blocks,first);
            if (UP) up[k]=expert_rows<KIND>(u,k0+k,blocks,first);
        }
        #pragma unroll
        for (int k=0;k<AHEAD;k++) {
            #pragma unroll
            for (int j=0;j<8;j++) if (j<groups) {
                Act x=load_qx_sb<KIND>(t,qx+(b[j]+k0+k)*8);
                float2 s0=qd[b0[j]+k0+k], s1=qd[b1[j]+k0+k];
                expert_add(a[j],gate[k],x,s0,s1);
                if (UP) expert_add(h[j],up[k],x,s0,s1);
            }
        }
    }
    #pragma unroll
    for (int j=0;j<8;j++) for (int i=0;i<4;i++) {
        int c=8*j+2*t+(i&1);
        if (c>=count) continue;
        float v=a[j].v[i];
        int col=job[2+c];
        out[(col/8)*ARENA+(col&7)*rows+row+(i/2)*8]=UP ? v*sig(v)*h[j].v[i] : v;
    }
}

#define EXPERT_JOBS(NAME, UP) \
KERNEL NAME(const byte *w,const byte *u,const int *qx,const float2 *qd, \
            const int *jobs,float *out,int kind){ \
    if(kind==23) expert_job<23,UP>(w,u,qx,qd,jobs,out); \
    else if(kind==12) expert_job<12,UP>(w,u,qx,qd,jobs,out); \
    else expert_job<13,UP>(w,u,qx,qd,jobs,out); \
}
EXPERT_JOBS(wide_expert_up64,true)
EXPERT_JOBS(wide_expert_down64,false)
#undef EXPERT_JOBS

// One warp accumulates a 16-row by 8-position tile. Each integer dot
// ends at the Q8 scale boundary. The residual path uses no FP4 weights.
template<int NB,int STRIDE,bool PACKED=false,bool ROW_PACKED=false>
DEVICE void mix_tile(const byte *w,const int *qx,const float2 *qd,
                     int r0,int r1,int start,float *acc) {
    int g=(T%32)/4,t=T%4,z=blockIdx.z*8;
    qx+=(z+g)*QINTS;
    qd+=(z+2*t)*QBLOCKS;
    #pragma unroll 4
    for(int k=start;k<NB;k+=STRIDE) {
        int a0,a1,a2,a3; float d0,d1;
        if(PACKED) {
            const byte *tile=w+((r0/16)*NB+k)*544;
            int4 data=((const int4*)tile)[T%32];
            a0=data.x; a1=data.y; a2=data.z; a3=data.w;
            d0=fp16(tile+512+g*4);
            d1=fp16(tile+514+g*4);
        }else{
            q8_pair<ROW_PACKED>(w+(size_t)r0*NB*34,k,t,d0,a0,a2);
            q8_pair<ROW_PACKED>(w+(size_t)r1*NB*34,k,t,d1,a1,a3);
        }
        const int *b=qx+k*8+t;
        int v0,v1,v2,v3;
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};"
            : "=r"(v0),"=r"(v1),"=r"(v2),"=r"(v3)
            : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b[0]),"r"(b[4]));
#if FINE
        int c0=254*v0,c1=254*v1,c2=254*v2,c3=254*v3;
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
            : "=r"(v0),"=r"(v1),"=r"(v2),"=r"(v3)
            : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b[PLANE]),"r"(b[PLANE+4]),
              "r"(c0),"r"(c1),"r"(c2),"r"(c3));
#endif

        float e0=qd[k].x,e1=qd[QBLOCKS+k].x;
        acc[0]+=v0*(d0*e0); acc[1]+=v1*(d0*e1);
        acc[2]+=v2*(d1*e0); acc[3]+=v3*(d1*e1);
    }
}

// Four warps split K=8192. Clamp loads for the four injection rows in
// the last tile and suppress stores outside the 260-row matrix.
template<bool PACKED>
DEVICE void mix_down_body(const byte *w,const int *qx,const float2 *qd,float *out) {
    int warp_id=T/32,lane=T%32,row=B*16+lane/4;
    float acc[4]={};
    mix_tile<256,4,false,PACKED>(w,qx,qd,min(row,259),min(row+8,259),warp_id,acc);
    __shared__ float partial[4][128];
    #pragma unroll
    for(int i=0;i<4;i++) partial[i][T]=acc[i];
    __syncthreads();
    int r=row+8*(warp_id/2),z=blockIdx.z*8+2*(lane%4)+(warp_id%2);
    float *a=partial[warp_id]+lane;
    if(r<260) out[z*ARENA+r]=(a[0]+a[32])+(a[64]+a[96]);
}

KERNEL mix_down_mma(const byte *w,const int *qx,const float2 *qd,float *out){
    mix_down_body<false>(w,qx,qd,out);
}
KERNEL packed_mix_down_mma(const byte *w,const int *qx,const float2 *qd,float *out){
    mix_down_body<true>(w,qx,qd,out);
}

// Apply the sigmoid gate as each stream's tile completes. The 8192
// projected values never have to be materialized in global memory.
KERNEL mix_up_mma(const byte *w,const int *qx,const float2 *qd,const float *x,float *out) {
    int row=(B*4+T/32)*16+(T%32)/4;
    int z=blockIdx.z*8+2*(T%4);
    float sum4[4]={};
    #pragma unroll
    for(int h=0;h<4;h++) {
        float acc[4]={};
        int r=row+2048*h;
        mix_tile<8,1>(w,qx,qd,r,r+8,0,acc);
        #pragma unroll
        for(int i=0;i<4;i++) sum4[i]+=x[(z+i%2)*ARENA+r+8*(i/2)]*sig(acc[i]);
    }
    #pragma unroll
    for(int i=0;i<4;i++) out[(z+i%2)*ARENA+row+8*(i/2)]=sum4[i]*0.25f;
}

// As mix_up_mma for 64 positions per weight read. All four streams read
// the same positions, so they are staged once. The down projection keeps
// tiles of eight positions: with 8192 inputs for 16 rows, staging its
// positions costs more than it saves (measured 6.0 ms against 9.7 ms).
KERNEL mix_up_mma64(const byte *w,const int *qx,const float2 *qd,const float *x,float *out) {
    __shared__ int sx[128][STAGE_INTS];
    __shared__ float se[64][STAGE_SCALES];
    int g=(T%32)/4,t=T%4,row=(B*4+T/32)*16+g,z=blockIdx.z*64;
    stage_positions(sx,se,qx+z*QINTS,qd+z*QBLOCKS,0);
    __syncthreads();
    float sum[8][4]={};
    #pragma unroll
    for(int h=0;h<4;h++) {
        int r=row+2048*h;
        Rows rows;
        load_rows<false>(rows,w+(size_t)r*8*34,8,0,t);
        float acc[8][4]={};
        #pragma unroll
        for(int k=0;k<8;k++) tile_block(acc,rows.a[k],rows.d[k],sx,se,k,g,t);
        #pragma unroll
        for(int j=0;j<8;j++) for(int i=0;i<4;i++)
            sum[j][i]+=x[(z+8*j+2*t+i%2)*ARENA+r+8*(i/2)]*sig(acc[j][i]);
    }
    #pragma unroll
    for(int j=0;j<8;j++) for(int i=0;i<4;i++)
        out[(z+8*j+2*t+i%2)*ARENA+row+8*(i/2)]=sum[j][i]*0.25f;
}

KERNEL feature_copy(const float *src,float *dst) {
    ((float4*)(dst+Z))[I]=((const float4*)(src+Z))[I];
}

// All eight columns share each Q8 block. Skip the anchor store since
// the selector reads only the seven predicted positions.
template<bool PACKED>
DEVICE void draft_head_tile(const byte *w,const int *qx,const float2 *qd,float *logits) {
    int r=(B*4+T/32)*16+(T%32)/4;
    float a[4]={};
    mix_tile<64,1,PACKED>(w,qx,qd,r,r+8,0,a);
    #pragma unroll
    for(int j=0;j<4;j++){
        int z=2*(T%4)+j%2;
        if(z) logits[z*VOCAB+r+8*(j/2)]=a[j];
    }
}
KERNEL draft_head_mma(const byte *w,const int *qx,const float2 *qd,float *logits) {
    draft_head_tile<false>(w,qx,qd,logits);
}
KERNEL packed_draft_head_mma(const byte *w,const int *qx,const float2 *qd,float *logits) {
    draft_head_tile<true>(w,qx,qd,logits);
}

// Chunked gated delta rule. For i >= j, D(i,j) is the product of the
// decays *after* j through i. Build L_ij=beta_i D(i,j) (k_i . k_j)
// below the diagonal, and O_ij=D(i,j) (q_i . k_j) including the diagonal.
// Each 32-token chunk has 32 heads, so use one scratch row per head.
KERNEL wy_tiles(const float *x,const float *gate,float *tiles){
    int h=B%32,start=B-h,lane=T%32,w=T/32;
    float *a=tiles+B*ARENA;
    __shared__ float keys[32][128],queries[32][128];
    __shared__ float lower[32][33],dec[32],beta[32],tail[32];
    if(T<32){
        dec[T]=gate[(start+T)*ARENA+h];
        beta[T]=gate[(start+T)*ARENA+32+h];
    }
    for(int t=T;t<4096;t+=256){
        int i=t/128,k=t%128;
        int p=(start+i)*ARENA+(h%16)*128+k;
        keys[i][k]=x[p+2048];
        queries[i][k]=x[p];
    }
    __syncthreads();
    // Direct products remain finite even when earlier decays underflow.
    if(T<32){
        float d=1.f;
        for(int j=0;j<=T;j++)d*=dec[j];
        a[2048+T]=d;
        d=1.f;
        for(int j=T+1;j<32;j++)d*=dec[j];
        tail[T]=d;
    }
    __syncthreads();
    for(int t=T;t<4096;t+=256){
        int i=t/128,k=t%128;
        a[2080+k*32+i]=tail[i]*keys[i][k];
    }
    for(int i=w;i<32;i+=8){
        float d=1.f;
        for(int j=i;j>=0;j--){
            float gram=0.f,read=0.f;
            #pragma unroll
            for(int k=lane;k<128;k+=32){
                float v=keys[j][k];
                gram+=keys[i][k]*v;
                read+=queries[i][k]*v;
            }
            gram=warp(gram); read=warp(read);
            if(lane==0){
                lower[i][j]=i==j?0.f:beta[i]*d*gram;
                a[1024+i*32+j]=d*read;
            }
            d*=dec[j];
        }
        if(lane>i){ lower[i][lane]=0.f; a[1024+i*32+lane]=0.f; }
    }
    __syncthreads();
    // Each warp solves four columns of (I+L) W = diag(beta) in FP32.
    float sol[4]={};
    for(int i=0;i<32;i++){
        float l=lower[i][lane];
        #pragma unroll
        for(int c=0;c<4;c++){
            float y=warp(l*sol[c]);
            if(i==lane)sol[c]=(i==4*w+c?beta[i]:0.f)-y;
        }
    }
    #pragma unroll
    for(int c=0;c<4;c++) a[lane*32+4*w+c]=sol[c];
}

DEVICE unsigned wy_pack(float lo,float hi){
    unsigned r;
    asm("cvt.rn.f16x2.f32 %0,%1,%2;" : "=r"(r) : "f"(hi),"f"(lo));
    return r;
}
DEVICE unsigned wy_error(unsigned bits,float lo,float hi){
    float l,h;
    asm("cvt.f32.f16 %0,%1;" : "=f"(l) : "h"((unsigned short)bits));
    asm("cvt.f32.f16 %0,%1;" : "=f"(h) : "h"((unsigned short)(bits>>16)));
    // Scale the residual before conversion to protect small values.
    return wy_pack((lo-l)*2048.f,(hi-h)*2048.f);
}
DEVICE void wy_product(float *d,unsigned r0,unsigned r1,unsigned r2,unsigned r3,unsigned c0,unsigned c1){
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
        : "r"(r0),"r"(r1),"r"(r2),"r"(r3),"r"(c0),"r"(c1));
}
DEVICE void wy_mma(float *d,const float *a0,const float *a1,const float *b) {
    unsigned r0=wy_pack(a0[0],a0[1]),r1=wy_pack(a0[2],a0[3]);
    unsigned r2=wy_pack(a1[0],a1[1]),r3=wy_pack(a1[2],a1[3]);
    unsigned c0=wy_pack(b[0],b[1]),c1=wy_pack(b[8],b[9]);
    // Compensate both operands. In a sparse MoE, small errors in
    // projections can otherwise flip one of the eight routing decisions.
    float error[4]={};
    wy_product(error,wy_error(r0,a0[0],a0[1]),wy_error(r1,a0[2],a0[3]),
                     wy_error(r2,a1[0],a1[1]),wy_error(r3,a1[2],a1[3]),c0,c1);
    wy_product(error,r0,r1,r2,r3,wy_error(c0,b[0],b[1]),wy_error(c1,b[8],b[9]));
    wy_product(d,r0,r1,r2,r3,c0,c1);
    #pragma unroll
    for(int i=0;i<4;i++) d[i]+=error[i]*(1.f/2048.f);
}

// A warp owns 16 value columns (one 16x128 fragment in FP32 registers).
// Feed MMA output pairs directly to the next multiplication. No global
// state snapshots between chunks. Used only for full prefill graphs.
KERNEL wy_delta(const float *x,const float *tiles,float *state,float *out,int batch){
    int h=B/8,col=B*16,g=T/4,pair=2*(T%4);
    float mem[16][4];
    #pragma unroll
    for(int r=0;r<16;r++){
        #pragma unroll
        for(int i=0;i<4;i++)
            mem[r][i]=state[(col+g+8*(i/2))*128+8*r+pair+i%2];
    }
    for(int start=0;start<batch;start+=32){
        const float *a=tiles+(start+h)*ARENA;
        float rhs[4][4]={},y[4][4]={},u[4][4]={};
        #pragma unroll
        for(int k=0;k<16;k+=2){
            #pragma unroll
            for(int j=0;j<4;j++){
                const float *b=x+(start+j*8+g)*ARENA+(h%16)*128+k*8+pair;
                wy_mma(rhs[j],mem[k],mem[k+1],b+2048);
                wy_mma(y[j],mem[k],mem[k+1],b);
            }
        }
        #pragma unroll
        for(int j=0;j<4;j++){
            #pragma unroll
            for(int i=0;i<4;i++){
                int index=j*8+pair+i%2;
                float val=x[(start+index)*ARENA+4096+col+g+8*(i/2)];
                float d=a[2048+index];
                rhs[j][i]=val-d*rhs[j][i];
                y[j][i]*=d;
            }
        }
        #pragma unroll
        for(int j=0;j<4;j++){
            const float *b=a+(j*8+g)*32+pair;
            wy_mma(u[j],rhs[0],rhs[1],b);
            wy_mma(u[j],rhs[2],rhs[3],b+16);
        }
        #pragma unroll
        for(int j=0;j<4;j++){
            const float *b=a+1024+(j*8+g)*32+pair;
            wy_mma(y[j],u[0],u[1],b);
            wy_mma(y[j],u[2],u[3],b+16);
            #pragma unroll
            for(int i=0;i<4;i++)
                out[(start+8*j+pair+i%2)*ARENA+col+g+8*(i/2)]=y[j][i]*rsqrtf(128.f);
        }
        float last=a[2048+31];
        #pragma unroll
        for(int r=0;r<16;r++){
            #pragma unroll
            for(int i=0;i<4;i++) mem[r][i]*=last;
            const float *b=a+2080+(r*8+g)*32+pair;
            wy_mma(mem[r],u[0],u[1],b);
            wy_mma(mem[r],u[2],u[3],b+16);
        }
    }
    #pragma unroll
    for(int r=0;r<16;r++){
        #pragma unroll
        for(int i=0;i<4;i++)
            state[(col+g+8*(i/2))*128+8*r+pair+i%2]=mem[r][i];
    }
}
// Draft-only Q8 tiles. Interleave two rows in the native operand order
// for mma.m16n8k32. Preserve both original binary16 scales bit for bit.
KERNEL layout_head(const byte *w,byte *dst) {
    int tile=B*4+T/32,k=tile%64,g=(T%32)/4,t=T%4;
    const byte *a=w+(size_t)((tile/64)*16+g)*64*34+(k/16)*544;
    const byte *b=a+8*64*34;
    int ix=(k%16)*4+t;
    int2 u=((const int2*)a)[ix], v=((const int2*)b)[ix];
    byte *target=dst+tile*544;
    ((int4*)target)[T%32]=make_int4(u.x,v.x,u.y,v.y);
    if(!t){
        ((unsigned short*)(target+512))[2*g]=((const unsigned short*)(a+512))[k%16];
        ((unsigned short*)(target+512))[2*g+1]=((const unsigned short*)(b+512))[k%16];
    }
}
