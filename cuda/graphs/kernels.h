#ifndef CUDA_GRAPH_KERNELS_H
#define CUDA_GRAPH_KERNELS_H

#include <cuda_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Enqueue on the caller's stream so the launches join its active capture. */
cudaError_t launch_scale(float *data, int n, cudaStream_t stream);
cudaError_t launch_bias_relu(float *data, int n, cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif
