// Matrix row k contains paired D[k,j] and F[p[k],p[j]]. Values in the
// FP32 path come only from FP32 inputs: double precision arithmetic is used
// for all subtractions and fused multiply-adds.
__device__ __forceinline__ double2 decode_pair(float2 item) {
    return make_double2(item.x, item.y);
}

__device__ __forceinline__ void swap_flow(float2& a, float2& b) {
    float tmp = a.y;
    a.y = b.y;
    b.y = tmp;
}

template <bool Symmetric>
__device__ __forceinline__ double paired_exact_delta(
        const float2* m, int n, int r, int s) {
    double acc = 0;
    #pragma unroll 4
    for (int k = 0; k < n; ++k) {
        if (k != r && k != s) {
            double2 a = decode_pair(m[k*n+r]), b = decode_pair(m[k*n+s]);
            acc += (a.x-b.x)*(b.y-a.y);
            if (Symmetric) {
                acc += (a.x-b.x)*(b.y-a.y);
            } else {
                a = decode_pair(m[r*n+k]); b = decode_pair(m[s*n+k]);
                acc += (a.x-b.x)*(b.y-a.y);
            }
        }
    }
    double2 a = decode_pair(m[r*n+r]), b = decode_pair(m[s*n+s]);
    acc += (a.x-b.x)*(b.y-a.y);
    a = decode_pair(m[r*n+s]); b = decode_pair(m[s*n+r]);
    acc += (a.x-b.x)*(b.y-a.y);
    return acc;
}

template <bool Symmetric>
__global__ void paired_search(int* permutations, const double* D, const double* F,
        int n, int samples,
        int actions, int rounds, curandState* states) {
    extern __shared__ double shared[];
    double* deltas = shared;
    int* moves = reinterpret_cast<int*>(deltas + blockDim.x);
    int* p = moves + blockDim.x;
    float2* matrix = reinterpret_cast<float2*>(p + ((n+3)&~1));
    int t = threadIdx.x, sample = blockIdx.x;
    D += (sample / samples) * n*n;
    F += (sample / samples) * n*n;
    for (int k = t; k < n; k += blockDim.x) p[k] = permutations[sample*n+k];
    curandState rng;
    if (t < actions) rng = states[sample*actions+t];
    __syncthreads();
    for (int k=t; k<n*n; k+=blockDim.x) {
        int fk = p[k/n]*n+p[k%n];
        matrix[k] = make_float2(D[k], F[fk]);
    }
    __syncthreads();
    for (int step=0;step<rounds;++step) {
        double delta=0;
        int move = -1;
        if (t < actions) {
            int r = curand(&rng)%n;
            int s = (r + curand(&rng)%(n-1) + 1)%n;
            delta = paired_exact_delta<Symmetric>(matrix,n,r,s);
            move = r*n+s;
        }
        deltas[t] = delta < 0 ? delta : 0;
        moves[t] = move;
        __syncthreads();
        for (int stride=blockDim.x/2;stride>=32;stride>>=1) {
            if (t < stride && deltas[t+stride] < deltas[t]) {
                deltas[t] = deltas[t+stride];
                moves[t] = moves[t+stride];
            }
            __syncthreads();
        }
        if (t < 32) {
            double best = deltas[t]; int best_move = moves[t];
            #pragma unroll
            for (int stride=16;stride>0;stride>>=1) {
                double other = __shfl_down_sync(0xffffffff,best,stride);
                int partner = __shfl_down_sync(0xffffffff,best_move,stride);
                if (t<stride && other<best) { best=other; best_move=partner; }
            }
            if (t == 0) {
                p[n] = best < 0 ? best_move : -1;
                if (best < 0) {
                    int a=best_move/n,b=best_move%n,tmp=p[a];
                    p[a]=p[b]; p[b]=tmp;
                }
            }
        }
        __syncthreads();
        int selected = p[n];
        if (selected>=0) {
            int a=selected/n,b=selected%n;
            for (int k=t;k<n;k+=blockDim.x) {
                if (k == a) {
                    swap_flow(matrix[a*n+a],matrix[b*n+b]);
                    swap_flow(matrix[a*n+b],matrix[b*n+a]);
                } else if (k != b) {
                    swap_flow(matrix[a*n+k],matrix[b*n+k]);
                    swap_flow(matrix[k*n+a],matrix[k*n+b]);
                }
            }
            __syncthreads();
        }
    }
    if (t < actions) states[sample*actions+t]=rng;
    for (int k=t;k<n;k+=blockDim.x) permutations[sample*n+k]=p[k];
}

