#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

// CUDA kernel: element-wise add
__global__ void add_kernel(const float* a, const float* b, float* c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}

// CUDA implementation of add
torch::Tensor add_cuda(torch::Tensor a, torch::Tensor b) {
    // Check shape match
    TORCH_CHECK(a.sizes() == b.sizes(), "Input tensors must have the same shape");

    // Create output tensor
    auto c = torch::empty_like(a);

    // Get pointer and size
    const float* a_ptr = a.data_ptr<float>();
    const float* b_ptr = b.data_ptr<float>();
    float* c_ptr = c.data_ptr<float>();
    int n = a.numel();

    // Launch kernel
    const int block_size = 256;
    const int num_blocks = (n + block_size - 1) / block_size;
    add_kernel<<<num_blocks, block_size>>>(a_ptr, b_ptr, c_ptr, n);

    // Check for errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }

    return c;
}
