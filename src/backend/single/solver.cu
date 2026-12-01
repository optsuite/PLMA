// Single-instance QAP evaluation. One block searches one permutation.
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cstdint>

namespace {

constexpr int kThreads = 256;

__global__ void initialize_rng(curandState* states, long long count,
                               unsigned long long seed) {
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) curand_init(seed, i, 0, states + i);
}

__global__ void metropolis(int* permutations, const double* heatmap, curandState* states,
                           int n, int samples, long long total, int steps) {
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const double* h = heatmap + (i / samples) * n * n;
    int* p = permutations + i * n;
    curandState rng = states[i];
    for (int step = 0; step < steps; ++step) {
        int r = curand(&rng) % n;
        int s = (r + curand(&rng) % (n - 1) + 1) % n;
        int pr = p[r], ps = p[s];
        double old_prob = h[r * n + pr] * h[s * n + ps];
        double new_prob = h[r * n + ps] * h[s * n + pr];
        if (curand_uniform_double(&rng) < new_prob / (old_prob + 1e-12)) {
            p[r] = ps;
            p[s] = pr;
        }
    }
    states[i] = rng;
}

template <typename Pair>
__global__ void permutation_cost(const Pair* distances, const Pair* flows,
                                 const int* permutations, double* costs, int n, int samples) {
    extern __shared__ double partial[];
    long long sample = blockIdx.x, offset = (sample / samples) * n * n;
    const Pair* D = distances + offset;
    const Pair* F = flows + offset;
    const int* p = permutations + sample * n;
    int t = threadIdx.x;
    double sum = 0;
    for (int i = t; i < n; i += blockDim.x) {
        for (int j = 0; j < n; ++j) {
            sum += double(D[i * n + j].x) * double(F[p[i] * n + p[j]].x);
        }
    }
    partial[t] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (t < stride) partial[t] += partial[t + stride];
        __syncthreads();
    }
    if (t == 0) costs[sample] = partial[0];
}

// Each element stores M[i,j] and M[j,i]. At a fixed k, the forward and
// reverse coefficients are available together, including for directed inputs.
template <typename Pair>
__device__ __forceinline__ double swap_delta(const Pair* D, const Pair* F, const int* p,
                                             int n, int r, int s) {
    int pr = p[r], ps = p[s];
    double sum = 0;
    #pragma unroll 4
    for (int k = 0; k < n; ++k) {
        if (k != r && k != s) {
            int pk = p[k];
            Pair dr = D[k * n + r], ds = D[k * n + s];
            Pair fr = F[pk * n + pr], fs = F[pk * n + ps];
            sum += (double(dr.x) - double(ds.x)) * (double(fs.x) - double(fr.x));
            sum += (double(dr.y) - double(ds.y)) * (double(fs.y) - double(fr.y));
        }
    }
    sum += (double(D[r * n + r].x) - double(D[s * n + s].x))
         * (double(F[ps * n + ps].x) - double(F[pr * n + pr].x));
    Pair cross_d = D[r * n + s], cross_f = F[ps * n + pr];
    sum += (double(cross_d.x) - double(cross_d.y))
         * (double(cross_f.x) - double(cross_f.y));
    return sum;
}

// Preserve the original descending-stride reduction: equal negative deltas
// retain the winning lane on the left at every stride.
__device__ int best_swap(double delta, int move, double* deltas, int* moves) {
    int t = threadIdx.x;
    deltas[t] = delta;
    moves[t] = move;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride >= 32; stride /= 2) {
        if (t < stride && deltas[t + stride] < deltas[t]) {
            deltas[t] = deltas[t + stride];
            moves[t] = moves[t + stride];
        }
        __syncthreads();
    }
    if (t < 32) {
        delta = deltas[t];
        move = moves[t];
        for (int stride = 16; stride > 0; stride /= 2) {
            double other = __shfl_down_sync(0xffffffff, delta, stride);
            int partner = __shfl_down_sync(0xffffffff, move, stride);
            if (t < stride && other < delta) {
                delta = other;
                move = partner;
            }
        }
    }
    return move;
}

template <typename Pair, bool MultipleActions>
__global__ void search(int* permutations, const Pair* distances, const Pair* flows,
                       curandState* states, int n, int samples, int actions, int rounds,
                       bool cache_matrices, bool cache_permutation) {
    extern __shared__ double2 storage[];
    long long sample = blockIdx.x, offset = (sample / samples) * n * n;
    const Pair* D = distances + offset;
    const Pair* F = flows + offset;
    Pair* cache = reinterpret_cast<Pair*>(storage);
    int t = threadIdx.x;
    if (cache_matrices) {
        for (int i = t; i < n * n; i += blockDim.x) {
            cache[i] = D[i];
            cache[n * n + i] = F[i];
        }
        D = cache;
        F = cache + n * n;
    }
    double* deltas = reinterpret_cast<double*>(cache + (cache_matrices ? 2 * n * n : 0));
    int* moves = reinterpret_cast<int*>(deltas + blockDim.x);
    int* original = permutations + sample * n;
    int* p = cache_permutation ? moves + blockDim.x : original;
    if (cache_permutation) {
        for (int i = t; i < n; i += blockDim.x) p[i] = original[i];
    }
    states += sample * actions;
    curandState rng;
    if (!MultipleActions && t < actions) rng = states[t];
    __syncthreads();
    for (int step = 0; step < rounds; ++step) {
        double best = 0;
        int move = -1;
        for (int a = t; a < actions; a += blockDim.x) {
            if (MultipleActions) rng = states[a];
            int r = curand(&rng) % n;
            int s = (r + curand(&rng) % (n - 1) + 1) % n;
            if (MultipleActions) states[a] = rng;
            double delta = swap_delta(D, F, p, n, r, s);
            if (delta < best) {
                best = delta;
                move = r * n + s;
            }
        }
        move = best_swap(best, move, deltas, moves);
        if (t == 0 && move >= 0) {
            int a = move / n, b = move % n;
            int tmp = p[a];
            p[a] = p[b];
            p[b] = tmp;
        }
        __syncthreads();
    }
    if (!MultipleActions && t < actions) states[t] = rng;
    if (cache_permutation) {
        for (int i = t; i < n; i += blockDim.x) original[i] = p[i];
    }
}

int search_threads(int actions) {
    int threads = 32;
    while (threads < actions && threads < kThreads) threads *= 2;
    return threads;
}

template <typename Pair>
cudaError_t launch_search(int* p, const void* D, const void* F, curandState* states,
                          int n, int batch, int samples, int actions, int steps,
                          size_t limit, cudaStream_t stream) {
    int threads = search_threads(actions);
    size_t bytes = threads * (sizeof(double) + sizeof(int));
    bool cache_permutation = bytes + n * sizeof(int) <= limit;
    if (cache_permutation) bytes += n * sizeof(int);
    size_t matrix_bytes = size_t(2) * n * n * sizeof(Pair);
    bool cache_matrices = matrix_bytes + bytes <= limit;
    if (cache_matrices) bytes += matrix_bytes;
    auto kernel = actions <= kThreads ? search<Pair, false> : search<Pair, true>;
    if (bytes > 48 * 1024) {
        cudaError_t err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, limit);
        if (err != cudaSuccess) return err;
    }
    kernel<<<static_cast<long long>(batch) * samples, threads, bytes, stream>>>(
        p, static_cast<const Pair*>(D), static_cast<const Pair*>(F), states,
        n, samples, actions, steps, cache_matrices, cache_permutation);
    return cudaGetLastError();
}

} // namespace

#include "paired_search.cuh"
#include "grid_search.cuh"

extern "C" {
int dataset_rng_bytes() { return sizeof(curandState); }
const char* dataset_error_string(int error) { return cudaGetErrorString(static_cast<cudaError_t>(error)); }

int dataset_shared_limit() {
    int device = 0, limit = 0;
    if (cudaGetDevice(&device) == cudaSuccess)
        cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    return limit ? limit : 48 * 1024;
}

int dataset_seed(curandState* states, long long count, unsigned long long seed, cudaStream_t stream) {
    initialize_rng<<<(count + kThreads - 1) / kThreads, kThreads, 0, stream>>>(states, count, seed);
    return cudaGetLastError();
}
int dataset_metropolis(int* p, const double* h, curandState* states, int n,
                       int batch, int samples, int steps, cudaStream_t stream) {
    if (steps == 0) return cudaSuccess;
    long long total = static_cast<long long>(batch) * samples;
    metropolis<<<(total + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        p, h, states, n, samples, total, steps);
    return cudaGetLastError();
}
int dataset_cost(const void* D, const void* F, const int* p, double* costs,
                 int n, int batch, int samples, bool fp64, cudaStream_t stream) {
    int blocks = batch * samples;
    if (fp64)
        permutation_cost<<<blocks, kThreads, kThreads * sizeof(double), stream>>>(
            static_cast<const double2*>(D), static_cast<const double2*>(F), p, costs, n, samples);
    else
        permutation_cost<<<blocks, kThreads, kThreads * sizeof(double), stream>>>(
            static_cast<const float2*>(D), static_cast<const float2*>(F), p, costs, n, samples);
    return cudaGetLastError();
}
int dataset_search(int* p, const void* D, const void* F, curandState* states,
                   int n, int batch, int samples, int actions, int rounds,
                   int limit, bool fp64, cudaStream_t stream) {
    if (rounds == 0) return cudaSuccess;
    if (fp64)
        return launch_search<double2>(p, D, F, states, n, batch, samples, actions, rounds, limit, stream);
    return launch_search<float2>(p, D, F, states, n, batch, samples, actions, rounds, limit, stream);
}

int dataset_search_grid(int* p, const unsigned char* codes, const double* values, curandState* states,
                        int n, int samples, int actions, int rounds, bool directional,
                        bool full_flow, cudaStream_t stream) {
    if (rounds == 0) return cudaSuccess;
    const int threads = search_threads(actions);
    const int stride = (((n + 3) / 4) | 1) * 4;
    const size_t shared = (512 + threads) * sizeof(double)
        + (threads + ((n + 3) & ~1)) * sizeof(int)
        + (directional ? 3 : 2) * n * stride;
    auto kernel = directional ? grid_search_directional
        : (full_flow ? grid_search_full_flow_byte : grid_search);
    if (shared + sizeof(int) > 48 * 1024) {
        cudaError_t status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared);
        if (status != cudaSuccess) return status;
    }
    kernel<<<samples, threads, shared, stream>>>(p, codes, values, n, samples, actions, rounds, states);
    return cudaGetLastError();
}

int dataset_search_paired(int* p, const double* D, const double* F, curandState* states,
                          int n, int samples, int actions, int rounds, bool symmetric,
                          cudaStream_t stream) {
    if (rounds == 0) return cudaSuccess;
    const int threads = search_threads(actions);
    const size_t shared = threads * (sizeof(double) + sizeof(int))
        + ((n + 3) & ~1) * sizeof(int) + n * n * sizeof(float2);
    auto kernel = symmetric ? paired_search<true> : paired_search<false>;
    kernel<<<samples, threads, shared, stream>>>(p, D, F, n, samples, actions, rounds, states);
    return cudaGetLastError();
}
}

// Default PyTorch 2.4 foreach Adam, FP32. The inter-operation rounding,
// especially the second moment and addcdiv, affects downstream MCMC.
struct AdamParameter {
    float* weight;
    const float* gradient;
    unsigned long long offset, size;
};
struct AdamTile { int parameter, start; };

__global__ void dataset_adam_kernel(const AdamParameter* parameters, const AdamTile* tiles,
                                    float* first, float* second, float scale, float correction) {
    const AdamTile tile = tiles[blockIdx.x];
    const AdamParameter p = parameters[tile.parameter];
    for (int j = 0; j < 4; ++j) {
        const int i = tile.start + j * blockDim.x + threadIdx.x;
        if (i >= p.size) break;
        const float grad = p.gradient[i];
        float m = first[p.offset + i], v = second[p.offset + i];
        m = fmaf(0.1f, grad - m, m);
        v = fmaf(0.001f, __fmul_rn(grad, grad), __fmul_rn(0.999f, v));
        const float denom = __fadd_rn(__fdiv_rn(sqrtf(v), correction), 1e-8f);
        p.weight[i] = fmaf(scale, __fdiv_rn(m, denom), p.weight[i]);
        first[p.offset + i] = m;
        second[p.offset + i] = v;
    }
}

extern "C" int plma_dataset_adam_cuda(const AdamParameter* p, const AdamTile* tiles, int blocks,
                                      float* m, float* v, float scale, float corr, cudaStream_t stream) {
    dataset_adam_kernel<<<blocks, 256, 0, stream>>>(p, tiles, m, v, scale, corr);
    return cudaGetLastError();
}
