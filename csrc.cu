#include <cuda_runtime.h>

#include <cstdio>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/nn/functional.h>
#include <torch/python.h>

#define gpuErrchk(ans) \
  { gpuAssert((ans), __FILE__, __LINE__); }

#define CHECK_DEVICE(x) TORCH_CHECK(x.is_cuda(), #x " must be on CUDA")
#define CHECK_SHAPE(x, ...)                                   \
  TORCH_CHECK(x.sizes() == torch::IntArrayRef({__VA_ARGS__}), \
              #x " must have shape (" #__VA_ARGS__ ")")
#define CHECK_CONTIGUOUS(x) \
  TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")

inline void gpuAssert(cudaError_t code, const char* file, int line,
                      bool abort = true) {
  if (code != cudaSuccess) {
    fprintf(stderr, "GPUassert: %s %s:%d\n", cudaGetErrorString(code), file,
            line);
    if (abort)
      exit(code);
  }
}

void __global__ add_to_pinned_kernel(int* A, int* B, int* C_pinned, int M) {
  int global_idx = blockIdx.x * blockDim.x + threadIdx.x;

  if (global_idx < M)
    C_pinned[global_idx] = A[global_idx] + B[global_idx];
}

void add_to_pinned(at::Tensor& A, at::Tensor& B, at::Tensor& C_pinned) {
  int M = int(A.size(0));

  CHECK_SHAPE(A, M);
  CHECK_SHAPE(B, M);
  CHECK_SHAPE(C_pinned, M);

  CHECK_CONTIGUOUS(A);
  CHECK_CONTIGUOUS(B);
  CHECK_CONTIGUOUS(C_pinned);

  CHECK_DEVICE(A);
  CHECK_DEVICE(B);

  TORCH_CHECK(A.scalar_type() == torch::kInt32 && B.scalar_type() == torch::kInt32
              && C_pinned.scalar_type() == torch::kInt32,
              "Expected Int32 dtypes.")

  at::cuda::CUDAGuard device_guard{(char)A.get_device()};

  auto stream = at::cuda::getCurrentCUDAStream().stream();

  static constexpr int num_threads = 128;
  int num_blocks = (M + num_threads - 1) / num_threads;

  dim3 grid_dims(num_blocks);
  dim3 block_dims(num_threads);
  add_to_pinned_kernel<<<grid_dims, block_dims>>>(static_cast<int*>(A.data_ptr()),
                                                  static_cast<int*>(B.data_ptr()),
                                                  static_cast<int*>(C_pinned.data_ptr()),
                                                  M);

  gpuErrchk(cudaPeekAtLastError());
}

TORCH_LIBRARY(opcheck_pinned, m) {
  m.def("add_to_pinned(Tensor A, Tensor B, Tensor(C_pinned!) C_pinned) -> ()");
}

TORCH_LIBRARY_IMPL(opcheck_pinned, CUDA, m) {
  m.impl("add_to_pinned", &add_to_pinned);
}
