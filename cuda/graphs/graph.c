#include "kernels.h"

#include <stdio.h>
#include <stdlib.h>

#define CUDA_CHECK(call)                                                 \
    do {                                                                 \
        cudaError_t err = (call);                                        \
        if (err != cudaSuccess) {                                        \
            fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(err));  \
            exit(EXIT_FAILURE);                                          \
        }                                                                \
    } while (0)

int main(void)
{
    const int n = 1025; /* Includes a partial CUDA block. */
    const size_t nbytes = n * sizeof(float);
    void *device, *host_mem;
    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t exec;

    /* Use pinned host memory for the async copies. Both buffers must outlive replay. */
    CUDA_CHECK(cudaMalloc(&device, nbytes));
    CUDA_CHECK(cudaMallocHost(&host_mem, nbytes));
    float *host = host_mem;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    /* Capture records operations without running them. One stream preserves their order. */
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    CUDA_CHECK(cudaMemcpyAsync(device, host, nbytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(launch_scale(device, n, stream));
    CUDA_CHECK(launch_bias_relu(device, n, stream));
    CUDA_CHECK(cudaMemcpyAsync(host, device, nbytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));

    /* Instantiate once, then reuse the executable graph. */
    CUDA_CHECK(cudaGraphInstantiateWithFlags(&exec, graph, 0));

    for (int replay = 0; replay < 2; ++replay) {
        /* The graph captures buffer addresses, not input values. */
        for (int i = 0; i < n; ++i)
            host[i] = (float)(i - n / 2 + replay);

        CUDA_CHECK(cudaGraphLaunch(exec, stream));
        /* Wait for the copy back before reading or overwriting the host buffer. */
        CUDA_CHECK(cudaStreamSynchronize(stream));
        printf("replay %d: first=%.0f last=%.0f\n", replay + 1, host[0], host[n - 1]);
    }

    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFreeHost(host_mem));
    CUDA_CHECK(cudaFree(device));
    return EXIT_SUCCESS;
}
