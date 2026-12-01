// Descending-stride strict comparisons retain the original priority for tied
// candidates. The last warp completes the same tree without block barriers.
template <int Threads>
__device__ __forceinline__ void reduce_search_block(int tid, float* rankings, int* moves) {
    #pragma unroll
    for (int stride = Threads/2; stride >= 32; stride >>= 1) {
        if (tid < stride && rankings[tid+stride] < rankings[tid]) {
            rankings[tid] = rankings[tid+stride];
            moves[tid] = moves[tid+stride];
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void reduce_search_warp(int tid, float& rank, int& move) {
    #pragma unroll
    for (int stride = 16; stride; stride >>= 1) {
        float other_rank = __shfl_down_sync(0xffffffff, rank, stride);
        int other_move = __shfl_down_sync(0xffffffff, move, stride);
        if (tid < stride && other_rank < rank) {
            rank = other_rank;
            move = other_move;
        }
    }
}

// A block owns one permutation. For a fixed k, neighboring candidate threads
// can look up both D[row,k] and F[p[row],p[k]] with a single shared load.
template <int N, typename Acc>
__device__ Acc paired_delta(const float2* matrix, int r, int s) {
    Acc delta = 0;
    // Partial unrolling keeps the serial addition order and limits code size.
    #pragma unroll 4
    for (int k = 0; k < N; ++k) {
        if (k != r && k != s) {
            float2 a = matrix[k*N+r], b = matrix[k*N+s];
            delta += Acc(2) * (Acc(a.x) - Acc(b.x)) * (Acc(b.y) - Acc(a.y));
        }
    }
    float2 rr = matrix[r*N+r], ss = matrix[s*N+s];
    delta += (Acc(rr.x) - Acc(ss.x)) * (Acc(ss.y) - Acc(rr.y));
    float2 rs = matrix[s*N+r], sr = matrix[r*N+s];
    delta += (Acc(rs.x) - Acc(sr.x)) * (Acc(sr.y) - Acc(rs.y));
    return delta;
}

template <int N, int Actions, int Threads>
__global__ void batched_symmetric_search(
    int* permutations, const float* d_batch, const float* f_batch,
    int num_samples, int rounds, curandState* states) {
    extern __shared__ float2 matrix[];
    __shared__ int p[N], moves[Threads], accepted_move;
    __shared__ float rankings[Threads];
    const int tid = threadIdx.x;
    const long long sample = blockIdx.x;
    const long long instance_offset = (sample / num_samples) * N * N;
    const float* D = d_batch + instance_offset;
    const float* F = f_batch + instance_offset;

    for (int k = tid; k < N; k += Threads) p[k] = permutations[sample*N+k];
    curandState rng;
    if (tid < Actions) rng = states[sample*Actions+tid];
    __syncthreads();
    for (int i = tid; i < N*N; i += Threads) {
        const int row = i % N, k = i / N;
        matrix[i] = make_float2(D[row*N+k], F[p[row]*N+p[k]]);
    }
    __syncthreads();

    for (int iteration = 0; iteration < rounds; ++iteration) {
        float delta = 0;
        int r = 0, s = 0;
        if (tid < Actions) {
            r = curand(&rng) % N;
            s = (r + curand(&rng) % (N-1) + 1) % N;
            delta = paired_delta<N,float>(matrix,r,s);
        }
        rankings[tid] = delta < 0 ? delta : 0;
        moves[tid] = r*N+s;
        __syncthreads();
        // Keep the eager backend's descending-stride strict-comparison tree.
        reduce_search_block<Threads>(tid, rankings, moves);
        if (tid < 32) {
            float rank = rankings[tid];
            int move = moves[tid];
            reduce_search_warp(tid, rank, move);
            if (tid == 0) {
                accepted_move = -1;
                if (rank < 0) {
                    int a = move/N, b = move%N;
                    if (paired_delta<N,double>(matrix,a,b) < 0) {
                        int tmp = p[a]; p[a] = p[b]; p[b] = tmp;
                        accepted_move = move;
                    }
                }
            }
        }
        __syncthreads();
        const int move = accepted_move;
        if (move >= 0) {
            int a = move / N, b = move % N;
            // A swap changes two rows and two columns of F[p,p]. Disjoint
            // cells are updated together; the four intersections belong to a.
            for (int k = tid; k < N; k += Threads) {
                if (k == a) {
                    float diagonal = matrix[a*N+a].y, cross = matrix[a*N+b].y;
                    matrix[a*N+a].y = matrix[b*N+b].y;
                    matrix[b*N+b].y = diagonal;
                    matrix[a*N+b].y = matrix[b*N+a].y;
                    matrix[b*N+a].y = cross;
                } else if (k != b) {
                    float row = matrix[a*N+k].y, column = matrix[k*N+a].y;
                    matrix[a*N+k].y = matrix[b*N+k].y;
                    matrix[b*N+k].y = row;
                    matrix[k*N+a].y = matrix[k*N+b].y;
                    matrix[k*N+b].y = column;
                }
            }
            __syncthreads();
        }
    }
    if (tid < Actions) states[sample*Actions+tid] = rng;
    for (int k = tid; k < N; k += Threads) permutations[sample*N+k] = p[k];
}

template <int N, int Actions, int Threads>
bool try_batched_symmetric_search(int* p, const float* D, const float* F,
    int instances, int samples, int rounds, curandState* states, cudaStream_t stream) {
    constexpr int matrix_bytes = N*N*sizeof(float2);
    if (matrix_bytes > 49152) {
        // GPUs with smaller shared memory limits may use the general kernel.
        cudaError_t result = cudaFuncSetAttribute(
            batched_symmetric_search<N,Actions,Threads>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, matrix_bytes);
        if (result == cudaErrorInvalidValue) {
            cudaGetLastError();
            return false;
        }
        CUDA_CHECK(result);
    }
    batched_symmetric_search<N,Actions,Threads><<<(long long)instances*samples,
        Threads, matrix_bytes, stream>>>(p, D, F, samples, rounds, states);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// For symmetric matrices, every lane can read the same matrix row at a given
// k even though lanes propose different (r,s) swaps. Preserve the original
// addition order, final swap terms and FP64 acceptance check.
template<int N, typename Acc>
__device__ Acc large_delta(const float* D, const float* F, const int* p, int r, int s) {
    const int pr = p[r], ps = p[s];
    Acc delta = 0;
    #pragma unroll 4
    for (int k = 0; k < N; ++k) {
        if (k != r && k != s) {
            const float* d_row = D + k*N;
            const float* f_row = F + p[k]*N;
            delta += Acc(2) * (Acc(d_row[r]) - Acc(d_row[s]))
                            * (Acc(f_row[ps]) - Acc(f_row[pr]));
        }
    }
    delta += (Acc(D[r*N+r]) - Acc(D[s*N+s])) * (Acc(F[ps*N+ps]) - Acc(F[pr*N+pr]));
    delta += (Acc(D[r*N+s]) - Acc(D[s*N+r])) * (Acc(F[ps*N+pr]) - Acc(F[pr*N+ps]));
    return delta;
}

template<int N, int Threads>
__global__ __launch_bounds__(Threads) void large_row_search(
    int* permutations, const float* distances, const float* flows, int samples,
    int rounds, curandState* states) {
    const int tid = threadIdx.x;
    const long long sample = blockIdx.x;
    const long long offset = sample / samples * N*N;
    const float* D = distances + offset;
    const float* F = flows + offset;
    constexpr int actions = 2*N;
    __shared__ int p[N], moves[Threads];
    __shared__ float ranks[Threads];
    if (tid < N) p[tid] = permutations[sample*N+tid];
    curandState rng;
    if (tid < actions) rng = states[sample*actions+tid];
    __syncthreads();
    for (int iteration = 0; iteration < rounds; ++iteration) {
        float delta = 0;
        int r = 0, s = 0;
        if (tid < actions) {
            r = curand(&rng) % N;
            s = (r + curand(&rng) % (N-1) + 1) % N;
            delta = large_delta<N,float>(D,F,p,r,s);
        }
        ranks[tid] = delta < 0 ? delta : 0;
        moves[tid] = r*N+s;
        __syncthreads();
        reduce_search_block<Threads>(tid, ranks, moves);
        if (tid < 32) {
            float rank = ranks[tid];
            int move = moves[tid];
            reduce_search_warp(tid, rank, move);
            if (tid == 0 && rank < 0) {
                int a = move/N, b = move%N;
                if (large_delta<N,double>(D,F,p,a,b) < 0) {
                    int tmp = p[a]; p[a] = p[b]; p[b] = tmp;
                }
            }
        }
        __syncthreads();
    }
    if (tid < actions) states[sample*actions+tid] = rng;
    if (tid < N) permutations[sample*N+tid] = p[tid];
}
