// backends/cuda/kernels/indexing/take.cu
/**
 * @file take.cu
 * @brief CUDA kernel for take operation.
 */

#include "../../registry/cuda_registry.h"
#include "insight/c_api/array.h"
#include <cuda_runtime.h>

template <typename T>
__global__ void take_kernel(const T *src, const int64_t *indices, T *dst,
                            int64_t n, int64_t ndim, const int64_t *out_dims,
                            const int64_t *src_strides,
                            const int64_t *dst_strides, int64_t src_offset,
                            int64_t dst_offset, int64_t axis, int64_t idx_len,
                            int64_t src_axis_len, int64_t src_size,
                            bool has_axis) {
  int64_t linear = blockIdx.x * blockDim.x + threadIdx.x;
  if (linear >= n)
    return;

  if (!has_axis) {
    int64_t pos = indices[linear];
    if (pos < 0)
      pos += src_size;
    dst[dst_offset + linear * dst_strides[0]] =
        src[src_offset + pos * src_strides[0]];
    return;
  }

  int64_t axis_mult = 1;
  for (int64_t d = axis + 1; d < ndim; ++d) {
    axis_mult *= out_dims[d];
  }
  int64_t axis_coord = (linear / axis_mult) % out_dims[axis];
  int64_t pos = indices[axis_coord % idx_len];
  if (pos < 0)
    pos += src_axis_len;

  int64_t src_idx = src_offset;
  int64_t dst_idx = dst_offset;
  int64_t tmp = linear;
  for (int64_t d = ndim - 1; d >= 0; --d) {
    int64_t coord = tmp % out_dims[d];
    tmp /= out_dims[d];
    dst_idx += coord * dst_strides[d];
    src_idx += (d == axis ? pos : coord) * src_strides[d];
  }
  dst[dst_idx] = src[src_idx];
}

extern "C" {

C_Status take_kernel_gpu(void **inputs, void **outputs) {
  InsightArray *out = static_cast<InsightArray *>(outputs[0]);
  InsightArray *x = static_cast<InsightArray *>(inputs[1]);
  InsightArray *indices = static_cast<InsightArray *>(inputs[2]);

  if (!out || !x || !indices) {
    gpu_set_last_error("take: null array pointer");
    return C_FAILED;
  }

  if (indices->dtype != INSIGHT_DTYPE_I64) {
    gpu_set_last_error("take: index array must be int64");
    return C_FAILED;
  }

  int64_t n = out->numel;
  if (n == 0)
    return C_SUCCESS;

  int normalized_axis = *static_cast<int *>(inputs[3]);
  bool has_axis = *static_cast<bool *>(inputs[4]);
  int64_t ndim = out->ndim;
  if (normalized_axis < 0)
    normalized_axis += ndim;

  int64_t *d_dims = nullptr;
  int64_t *d_src_strides = nullptr;
  int64_t *d_dst_strides = nullptr;
  cudaMalloc(&d_dims, ndim * sizeof(int64_t));
  cudaMalloc(&d_src_strides, ndim * sizeof(int64_t));
  cudaMalloc(&d_dst_strides, ndim * sizeof(int64_t));
  cudaMemcpy(d_dims, out->dims, ndim * sizeof(int64_t),
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_src_strides, x->strides, ndim * sizeof(int64_t),
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_dst_strides, out->strides, ndim * sizeof(int64_t),
             cudaMemcpyHostToDevice);

  int threads = 256;
  int blocks = (n + threads - 1) / threads;
  int64_t idx_len = indices->numel;
  int64_t src_axis_len =
      has_axis ? x->dims[normalized_axis] : x->numel;

  switch (out->dtype) {
  case INSIGHT_DTYPE_F32:
    take_kernel<float><<<blocks, threads>>>(
        static_cast<const float *>(x->data),
        static_cast<const int64_t *>(indices->data),
        static_cast<float *>(out->data), n, ndim, d_dims, d_src_strides,
        d_dst_strides, x->offset, out->offset, normalized_axis, idx_len,
        src_axis_len, x->numel, has_axis);
    break;
  case INSIGHT_DTYPE_F64:
    take_kernel<double><<<blocks, threads>>>(
        static_cast<const double *>(x->data),
        static_cast<const int64_t *>(indices->data),
        static_cast<double *>(out->data), n, ndim, d_dims, d_src_strides,
        d_dst_strides, x->offset, out->offset, normalized_axis, idx_len,
        src_axis_len, x->numel, has_axis);
    break;
  case INSIGHT_DTYPE_I32:
    take_kernel<int32_t><<<blocks, threads>>>(
        static_cast<const int32_t *>(x->data),
        static_cast<const int64_t *>(indices->data),
        static_cast<int32_t *>(out->data), n, ndim, d_dims, d_src_strides,
        d_dst_strides, x->offset, out->offset, normalized_axis, idx_len,
        src_axis_len, x->numel, has_axis);
    break;
  case INSIGHT_DTYPE_I64:
    take_kernel<int64_t><<<blocks, threads>>>(
        static_cast<const int64_t *>(x->data),
        static_cast<const int64_t *>(indices->data),
        static_cast<int64_t *>(out->data), n, ndim, d_dims, d_src_strides,
        d_dst_strides, x->offset, out->offset, normalized_axis, idx_len,
        src_axis_len, x->numel, has_axis);
    break;
  default:
    cudaFree(d_dims);
    cudaFree(d_src_strides);
    cudaFree(d_dst_strides);
    gpu_set_last_error("take: unsupported dtype");
    return C_FAILED;
  }

  cudaError_t err = cudaGetLastError();
  cudaFree(d_dims);
  cudaFree(d_src_strides);
  cudaFree(d_dst_strides);
  if (err != cudaSuccess) {
    gpu_set_last_error(cudaGetErrorString(err));
    return C_FAILED;
  }

  return C_SUCCESS;
}

} // extern "C"

REGISTER_GPU_KERNEL(take, INSIGHT_DTYPE_F32, take_kernel_gpu);
REGISTER_GPU_KERNEL(take, INSIGHT_DTYPE_F64, take_kernel_gpu);
REGISTER_GPU_KERNEL(take, INSIGHT_DTYPE_I32, take_kernel_gpu);
REGISTER_GPU_KERNEL(take, INSIGHT_DTYPE_I64, take_kernel_gpu);
