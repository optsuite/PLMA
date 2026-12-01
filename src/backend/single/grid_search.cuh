// Each matrix code is its nearest integer on a host-certified grid. A gap
// of one integer unit strictly separates the corresponding FP64 deltas.
// Only tied grid minima require the original FP64 operation sequence.
template <bool FullFlowByte>
__device__ int grid_swap(const unsigned char* d,const unsigned char* f,
                         int stride,int r,int s) {
    auto dr=reinterpret_cast<const int*>(d+r*stride);
    auto ds=reinterpret_cast<const int*>(d+s*stride);
    auto fr=reinterpret_cast<const int*>(f+r*stride);
    auto fs=reinterpret_cast<const int*>(f+s*stride);
    int sum=0;
    #pragma unroll 4
    for (int k=0;k<stride/4;++k) {
        int distance = static_cast<int>(__vsub4(dr[k],ds[k]));
        if constexpr (FullFlowByte) {
            // Bias both unsigned flow codes by 128. Two signed dot products
            // give distance*(fs-fr) even when the flow difference exceeds 127.
            sum = __dp4a(distance, static_cast<int>(fs[k] ^ 0x80808080u), sum);
            int reverse = static_cast<int>(__vsub4(ds[k],dr[k]));
            sum = __dp4a(reverse, static_cast<int>(fr[k] ^ 0x80808080u), sum);
        } else {
            sum = __dp4a(distance, static_cast<int>(__vsub4(fs[k],fr[k])), sum);
        }
    }
    int rr=r*stride+r, ss=s*stride+s, rs=r*stride+s, sr=s*stride+r;
    // Remove k=r,s from the vector dot product, then apply the two reference end terms.
    sum-=(d[rr]-d[sr])*(f[sr]-f[rr]);
    sum-=(d[rs]-d[ss])*(f[ss]-f[rs]);
    return 2*sum + (d[rr]-d[ss])*(f[ss]-f[rr]) + (d[rs]-d[sr])*(f[sr]-f[rs]);
}

__device__ __forceinline__ double grid_exact(const unsigned char* d,const unsigned char* f,
        const double* lut,int n,int stride,int r,int s) {
    const double* flut=lut+256;
    double value=0.;
    #pragma unroll 4
    for(int k=0;k<n;++k) if(k!=r && k!=s) {
        int i=r*stride+k,j=s*stride+k;
        double a=lut[d[i]]-lut[d[j]], b=flut[f[j]]-flut[f[i]];
        value+=a*b;
        value+=a*b;
    }
    int x=r*stride+r,y=s*stride+s;
    value+=(lut[d[x]]-lut[d[y]])*(flut[f[y]]-flut[f[x]]);
    x=r*stride+s;y=s*stride+r;
    value+=(lut[d[x]]-lut[d[y]])*(flut[f[y]]-flut[f[x]]);
    return value;
}

// The flow is symmetric. For a non-symmetric distance matrix accumulate the
// outgoing and incoming distance products separately. dt stores D transposed.
__device__ int directional_grid_swap(const unsigned char* d, const unsigned char* dt,
        const unsigned char* f, int stride, int r, int s) {
    auto row = reinterpret_cast<const int*>(d + r*stride);
    auto other = reinterpret_cast<const int*>(d + s*stride);
    auto col = reinterpret_cast<const int*>(dt + r*stride);
    auto other_col = reinterpret_cast<const int*>(dt + s*stride);
    auto fr = reinterpret_cast<const int*>(f + r*stride);
    auto fs = reinterpret_cast<const int*>(f + s*stride);
    int key = 0;
    #pragma unroll 4
    for (int j=0; j<stride/4; ++j) {
        int flow = static_cast<int>(__vsub4(fs[j],fr[j]));
        key = __dp4a(static_cast<int>(__vsub4(col[j],other_col[j])), flow, key);
        key = __dp4a(static_cast<int>(__vsub4(row[j],other[j])), flow, key);
    }
    int rr=r*stride+r, ss=s*stride+s, rs=r*stride+s, sr=s*stride+r;
    key -= (2*d[rr]-d[rs]-d[sr])*(f[sr]-f[rr]);
    key -= (d[rs]+d[sr]-2*d[ss])*(f[ss]-f[rs]);
    return key + (d[rr]-d[ss])*(f[ss]-f[rr]) + (d[rs]-d[sr])*(f[sr]-f[rs]);
}

__device__ double directional_grid_exact(const unsigned char* d, const unsigned char* dt,
        const unsigned char* f, const double* lut, int n, int stride, int r, int s) {
    const double* flut=lut+256;
    double value=0;
    #pragma unroll 4
    for(int k=0; k<n; ++k) if(k!=r && k!=s) {
        int x=r*stride+k, y=s*stride+k;
        double factor=flut[f[y]]-flut[f[x]];
        value+=(lut[dt[x]]-lut[dt[y]])*factor;
        value+=(lut[d[x]]-lut[d[y]])*factor;
    }
    int x=r*stride+r, y=s*stride+s;
    value+=(lut[d[x]]-lut[d[y]])*(flut[f[y]]-flut[f[x]]);
    x=r*stride+s; y=s*stride+r;
    value+=(lut[d[x]]-lut[d[y]])*(flut[f[y]]-flut[f[x]]);
    return value;
}

__device__ __forceinline__ int grid_warp_min(int value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    // Older architectures use the dense backend. Keep the source buildable
    // for them when both backends are compiled into the same library.
    for (int mask = 16; mask > 0; mask >>= 1)
        value = min(value, __shfl_xor_sync(0xffffffff, value, mask));
    return value;
#else
    return __reduce_min_sync(0xffffffff, value);
#endif
}

template <bool FullFlowByte, bool Directional=false>
__device__ __forceinline__ void grid_search_body(int* permutations,const unsigned char* codes,const double* values,
                        int n,int samples,int actions,int rounds,curandState* states) {
    extern __shared__ double shared[];
    double* lut=shared;
    double* scores=lut+512;
    int* moves=reinterpret_cast<int*>(scores+blockDim.x);
    int* p=moves+blockDim.x;
    unsigned char* d=reinterpret_cast<unsigned char*>(p+((n+3)&~1));
    int stride=(((n+3)/4)|1)*4;
    unsigned char* f=d+n*stride;
    unsigned char* dt=f+n*stride;
    __shared__ int lowest;
    int t=threadIdx.x, sample=blockIdx.x;
    for(int k=t;k<n;k+=blockDim.x) p[k]=permutations[sample*n+k];
    for(int k=t;k<512;k+=blockDim.x) lut[k]=values[k];
    curandState rng;
    if(t<actions)rng=states[sample*actions+t];
    __syncthreads();
    for(int i=t;i<n*stride;i+=blockDim.x) {
        int k=i/stride,j=i%stride;
        d[i]=j<n?codes[k*n+j]:0;
        if constexpr (Directional) dt[i]=j<n?codes[j*n+k]:0;
        f[i]=j<n?codes[n*n+p[k]*n+p[j]]:0;
    }
    __syncthreads();
    for(int step=0;step<rounds;++step) {
        int r=0,s=0,q=0x7fffffff;
        if(t<actions) {
            r=curand(&rng)%n; s=(r+curand(&rng)%(n-1)+1)%n;
            if constexpr (Directional) q=directional_grid_swap(d,dt,f,stride,r,s);
            else q=grid_swap<FullFlowByte>(d,f,stride,r,s);
        }
        int warp_min=grid_warp_min(q);
        if((t&31)==0) moves[t>>5]=warp_min;
        __syncthreads();
        if(t<32) {
            warp_min=grid_warp_min(t<blockDim.x/32?moves[t]:0x7fffffff);
            if(t==0)lowest=warp_min;
        }
        __syncthreads();
        int min_q=lowest;
        if(min_q>0) continue;
        int winners=__syncthreads_count(q==min_q);
        if(min_q<0 && winners==1) {
            if(q==min_q) p[n]=r*n+s;
        } else {
            double value=0.;
            if(q==min_q) {
                if constexpr (Directional) value=directional_grid_exact(d,dt,f,lut,n,stride,r,s);
                else value=grid_exact(d,f,lut,n,stride,r,s);
            }
            scores[t]=value<0?value:0.; moves[t]=r*n+s;
            __syncthreads();
            for(int offset=blockDim.x/2;offset>=32;offset>>=1) {
                if(t<offset && scores[t+offset]<scores[t]) {
                    scores[t]=scores[t+offset];moves[t]=moves[t+offset];
                }
                __syncthreads();
            }
            if(t<32) {
                double best=scores[t];int move=moves[t];
                #pragma unroll
                for(int offset=16;offset;offset>>=1) {
                    double other=__shfl_down_sync(0xffffffff,best,offset);
                    int partner=__shfl_down_sync(0xffffffff,move,offset);
                    if(t<offset && other<best){best=other;move=partner;}
                }
                if(t==0)p[n]=best<0?move:-1;
            }
        }
        __syncthreads();
        int selected=p[n];
        if(selected>=0) {
            int a=selected/n,b=selected%n;
            for(int k=t;k<n;k+=blockDim.x) {
                if(k==a) {
                    int tmp=p[a];p[a]=p[b];p[b]=tmp;
                    unsigned char diag=f[a*stride+a],cross=f[a*stride+b];
                    f[a*stride+a]=f[b*stride+b];f[b*stride+b]=diag;
                    f[a*stride+b]=f[b*stride+a];f[b*stride+a]=cross;
                } else if(k!=b) {
                    unsigned char row=f[a*stride+k],col=f[k*stride+a];
                    f[a*stride+k]=f[b*stride+k];f[b*stride+k]=row;
                    f[k*stride+a]=f[k*stride+b];f[k*stride+b]=col;
                }
            }
            __syncthreads();
        }
    }
    if(t<actions) states[sample*actions+t]=rng;
    for(int k=t;k<n;k+=blockDim.x)permutations[sample*n+k]=p[k];
}

__global__ void grid_search(int* permutations,const unsigned char* codes,const double* values,
                            int n,int samples,int actions,int rounds,curandState* states) {
    grid_search_body<false>(permutations,codes,values,n,samples,actions,rounds,states);
}

__global__ void grid_search_full_flow_byte(int* permutations,const unsigned char* codes,
        const double* values,int n,int samples,int actions,int rounds,curandState* states) {
    grid_search_body<true>(permutations,codes,values,n,samples,actions,rounds,states);
}

__global__ void grid_search_directional(int* p, const unsigned char* codes, const double* lookup,
        int n, int samples, int actions, int rounds, curandState* rng) {
    grid_search_body<false,true>(p,codes,lookup,n,samples,actions,rounds,rng);
}
