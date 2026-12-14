#include "kernels.h"

#include <cuda_runtime.h>

namespace {
constexpr int threads = 256;

__global__ void scale(float *data, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        data[i] *= 2.0f;
}

__global__ void bias_relu(float *data, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float x = data[i] + 1.0f;
        data[i] = x > 0.0f ? x : 0.0f;
    }
}
} // namespace

cudaError_t launch_scale(float *data, int n, cudaStream_t stream)
{
    scale<<<(n + threads - 1) / threads, threads, 0, stream>>>(data, n);
    return cudaGetLastError();
}

cudaError_t launch_bias_relu(float *data, int n, cudaStream_t stream)
{
    bias_relu<<<(n + threads - 1) / threads, threads, 0, stream>>>(data, n);
    return cudaGetLastError();
}
