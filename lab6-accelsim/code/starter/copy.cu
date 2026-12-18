// A simple, coalesced global-memory copy: each thread copies one FP32 value.
// The lab uses 4,194,304 elements: 16 MiB input and 16 MiB output.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

__global__ void copy_kernel(const float* src, float* dst, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = src[i];
    }
}

#define CUDA_CHECK(call) do { \
    cudaError_t status = (call); \
    if (status != cudaSuccess) { \
        std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(status)); \
        return 2; \
    } \
} while (0)

int main(int argc, char** argv) {
    const unsigned n = argc > 1 ? std::strtoul(argv[1], nullptr, 10) : 4194304;
    if (n == 0 || n > 16777216) return 2;
    const size_t bytes = size_t(n) * sizeof(float);
    std::vector<float> input(n), output(n);
    for (unsigned i = 0; i < n; ++i) {
        input[i] = float(int(i % 2048) - 1024) * 0.25f;
    }

    float *src, *dst;
    CUDA_CHECK(cudaMalloc(&src, bytes));
    CUDA_CHECK(cudaMalloc(&dst, bytes));
    // This input copy is recorded in the trace, matching the other lab kernels.
    CUDA_CHECK(cudaMemcpy(src, input.data(), bytes, cudaMemcpyHostToDevice));
    const unsigned threads = 256;
    const unsigned blocks = (n + threads - 1) / threads;
    copy_kernel<<<blocks, threads>>>(src, dst, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(output.data(), dst, bytes, cudaMemcpyDeviceToHost));

    // Check every output, including the final partial block in small test cases.
    for (unsigned i = 0; i < n; ++i) {
        if (output[i] != input[i]) {
            std::fprintf(stderr, "Mismatch at %u: got %g, expected %g\n",
                         i, output[i], input[i]);
            return 3;
        }
    }
    CUDA_CHECK(cudaFree(src));
    CUDA_CHECK(cudaFree(dst));
    std::printf("{\"elements\":%u,\"input_bytes\":%zu,\"output_bytes\":%zu,"
                "\"threads\":%u,\"blocks\":%u,\"all_outputs_correct\":true}\n",
                n, bytes, bytes, threads, blocks);
    return 0;
}
