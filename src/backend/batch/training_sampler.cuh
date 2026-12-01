#include <math_constants.h>

// One warp constructs one complete permutation. Each row samples the softmax
// restricted to facilities that have not yet been selected. Input uniforms come
// from PyTorch's seeded generator; search/MCMC cuRAND states are untouched.
template <int ColumnsPerLane>
__global__ void sample_permutations_kernel(
    const float* logits, const float* uniforms, int* permutations,
    int n, int samples, long long total_samples)
{
    const int lane = threadIdx.x & 31;
    const long long sample = (static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    if (sample >= total_samples) return;  // The whole warp takes this branch.
    const float* heatmap = logits + (sample / samples) * n * n;
    unsigned used = 0;
    constexpr unsigned mask = 0xffffffffu;
    for (int row = 0; row < n; ++row) {
        float values[ColumnsPerLane];
        float maximum = -CUDART_INF_F;
        #pragma unroll
        for (int k = 0; k < ColumnsPerLane; ++k) {
            const int column = lane + 32 * k;
            values[k] = column < n && !(used & (1u << k))
                ? heatmap[row*n + column] : -CUDART_INF_F;
            maximum = fmaxf(maximum, values[k]);
        }
        for (int offset = 16; offset > 0; offset >>= 1)
            maximum = fmaxf(maximum, __shfl_xor_sync(mask, maximum, offset));
        double mass = 0.0;
        #pragma unroll
        for (int k = 0; k < ColumnsPerLane; ++k) {
            values[k] = expf(values[k] - maximum);
            mass += values[k];
        }
        // Categories are ordered by lane, then by the column within that lane.
        // This order affects seeded samples, but not categorical probabilities.
        double prefix = mass;
        for (int offset = 1; offset < 32; offset <<= 1) {
            const double preceding = __shfl_up_sync(mask, prefix, offset);
            if (lane >= offset) prefix += preceding;
        }
        const double total = __shfl_sync(mask, prefix, 31);
        const float u = __shfl_sync(mask, lane == 0 ? uniforms[sample*n + row] : 0.0f, 0);
        const double target = static_cast<double>(u) * total;
        const unsigned candidates = __ballot_sync(mask, mass > 0.0 && target < prefix);
        const int winner = __ffs(candidates) - 1;
        const double previous = __shfl_up_sync(mask, prefix, 1);
        int selected = -1;
        if (lane == winner) {
            double cumulative = lane == 0 ? 0.0 : previous;
            int last_positive = -1;
            #pragma unroll
            for (int k = 0; k < ColumnsPerLane; ++k) {
                cumulative += values[k];
                if (values[k] > 0.0f) {
                    last_positive = k;
                    if (selected < 0 && target < cumulative) selected = k;
                }
            }
            // Protect the endpoint from a final double-precision rounding ulp.
            if (selected < 0) selected = last_positive;
            used |= 1u << selected;
            selected = lane + 32 * selected;
        }
        selected = __shfl_sync(mask, selected, winner);
        if (lane == 0) permutations[sample*n + row] = selected;
    }
}

extern "C" void sample_permutations_cuda(
    const float* logits, const float* uniforms, int* permutations,
    int n, int instances, int samples, cudaStream_t stream)
{
    const long long total = static_cast<long long>(instances) * samples;
    const int threads = 128;
    const int blocks = static_cast<int>((total + threads/32 - 1) / (threads/32));
    if (n <= 32)
        sample_permutations_kernel<1><<<blocks, threads, 0, stream>>>(logits, uniforms, permutations, n, samples, total);
    else if (n <= 64)
        sample_permutations_kernel<2><<<blocks, threads, 0, stream>>>(logits, uniforms, permutations, n, samples, total);
    else
        sample_permutations_kernel<4><<<blocks, threads, 0, stream>>>(logits, uniforms, permutations, n, samples, total);
    CUDA_CHECK(cudaGetLastError());
}
