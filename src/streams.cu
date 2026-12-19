// Parallel streams: each position of a pass is the next token of a separate
// sequence. slots[z] names the sequence at position z. Its recurrent state,
// K/V rows and index keys sit at a fixed stride from those of sequence zero.
#define STREAM_CONTEXT 32768
#define STREAM_KV ((size_t)STREAM_CONTEXT*1024)
#define STREAM_POOL ((size_t)10*(STREAM_CONTEXT/4+1)*128)
#define STREAM_DELTA ((size_t)30*32*128*128)
#define SLOT_OF(z) ((size_t)slots[z])

KERNEL stream_ple_conv(const float *x,const unsigned short *w,float *hist,const float *g,
                       float *res,const int *meta,const int *slots){
    int z=blockIdx.z;
    ple_conv_impl(x+Z,w,hist+SLOT_OF(z)*SMALL_STATE,g+Z,res+Z,meta+z*META,1,0);
}
KERNEL stream_conv_l2(float *x,const float *w,float *hist,const int *slots){
    conv_l2_impl(x+Z,w,hist+SLOT_OF(blockIdx.z)*SMALL_STATE,1,0);
}
KERNEL stream_delta(const float *x,const float *ba,const float *dt,const float *a,
                    float *state,float *out,float *backup,const int *slots){
    (void)backup;
    delta_impl(x+Z,ba+Z,dt,a,state+SLOT_OF(blockIdx.z)*STREAM_DELTA,out+Z,0,1);
}
KERNEL stream_index_rope(float *q,const float *k,const float *qn,const float *kn,
                         float *pool,const int *meta,float *running,const int *slots){
    int z=blockIdx.z;
    size_t slot=SLOT_OF(z);
    index_rope_impl(q+Z,k+Z,qn,kn,pool+slot*STREAM_POOL,meta[z*META+1],
                    running+slot*SMALL_STATE,1,0);
}
KERNEL stream_index_scores(const float *q,const float *pool,float *rank,const int *meta,
                           const int *slots){
    index_scores_impl(q,pool+SLOT_OF(blockIdx.z)*STREAM_POOL,rank,meta);
}
KERNEL stream_rope(float *q,const float *k,const float *v,const float *qn,const float *kn,
                   Half *kv,const int *meta,const int *slots){
    rope_impl(q,k,v,qn,kn,kv+SLOT_OF(blockIdx.z)*STREAM_KV,meta);
}
KERNEL stream_scores_gqa(const float *q,const Half *kv,float *score,const int *groups,
                         const int *meta,const int *slots){
    scores_gqa_impl(q,kv+SLOT_OF(blockIdx.z)*STREAM_KV,score,groups,meta);
}
KERNEL stream_values_gqa(const Half *kv,const float *score,const float *q,float *out,
                         const int *groups,const int *meta,const int *slots){
    values_gqa_impl(kv+SLOT_OF(blockIdx.z)*STREAM_KV,score,q,out,groups,meta);
}
