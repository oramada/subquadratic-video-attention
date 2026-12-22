#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cub/cub.cuh>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace {

__global__ void initialize_segments(
    int32_t* token_ids,
    int32_t* segment_offsets,
    int tokens,
    int heads) {
  const int item = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = heads * tokens;
  if (item < total) {
    token_ids[item] = item % tokens;
  }
  if (item <= heads) {
    segment_offsets[item] = item * tokens;
  }
}

}  // namespace

std::vector<torch::Tensor> segmented_assignment_sort_cuda(
    torch::Tensor assignments,
    int64_t centroids) {
  TORCH_CHECK(assignments.is_cuda(), "assignments must be a CUDA tensor");
  TORCH_CHECK(assignments.scalar_type() == torch::kInt32,
              "assignments must be int32");
  TORCH_CHECK(assignments.is_contiguous(), "assignments must be contiguous");
  TORCH_CHECK(assignments.dim() == 2, "assignments must have shape [H,N]");
  TORCH_CHECK(centroids > 0 && centroids <= INT32_MAX,
              "centroid count must fit signed 32-bit");

  const int64_t heads64 = assignments.size(0);
  const int64_t tokens64 = assignments.size(1);
  const int64_t items64 = assignments.numel();
  TORCH_CHECK(heads64 > 0 && tokens64 > 0, "assignment geometry must be nonempty");
  TORCH_CHECK(heads64 <= INT32_MAX && tokens64 <= INT32_MAX && items64 <= INT32_MAX,
              "assignment geometry exceeds CUB's 32-bit item range");
  const int heads = static_cast<int>(heads64);
  const int tokens = static_cast<int>(tokens64);
  const int items = static_cast<int>(items64);

  c10::cuda::CUDAGuard guard(assignments.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(assignments.get_device());
  auto sorted_assignments = torch::empty_like(assignments);
  auto token_ids = torch::empty_like(assignments);
  auto sorted_token_ids = torch::empty_like(assignments);
  auto offsets = torch::empty(
      {heads + 1}, assignments.options().dtype(torch::kInt32));

  constexpr int kThreads = 256;
  const int blocks = static_cast<int>((std::max(items64, heads64 + 1) + kThreads - 1) / kThreads);
  initialize_segments<<<blocks, kThreads, 0, stream>>>(
      token_ids.data_ptr<int32_t>(), offsets.data_ptr<int32_t>(), tokens, heads);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  int end_bit = 0;
  for (uint32_t value = static_cast<uint32_t>(centroids - 1); value != 0;
       value >>= 1) {
    ++end_bit;
  }
  end_bit = end_bit == 0 ? 1 : end_bit;

  size_t temporary_bytes = 0;
  C10_CUDA_CHECK(cub::DeviceSegmentedRadixSort::SortPairs(
      nullptr,
      temporary_bytes,
      assignments.data_ptr<int32_t>(),
      sorted_assignments.data_ptr<int32_t>(),
      token_ids.data_ptr<int32_t>(),
      sorted_token_ids.data_ptr<int32_t>(),
      items,
      heads,
      offsets.data_ptr<int32_t>(),
      offsets.data_ptr<int32_t>() + 1,
      0,
      end_bit,
      stream));
  auto temporary = torch::empty(
      {static_cast<int64_t>(temporary_bytes)},
      assignments.options().dtype(torch::kUInt8));
  C10_CUDA_CHECK(cub::DeviceSegmentedRadixSort::SortPairs(
      temporary.data_ptr(),
      temporary_bytes,
      assignments.data_ptr<int32_t>(),
      sorted_assignments.data_ptr<int32_t>(),
      token_ids.data_ptr<int32_t>(),
      sorted_token_ids.data_ptr<int32_t>(),
      items,
      heads,
      offsets.data_ptr<int32_t>(),
      offsets.data_ptr<int32_t>() + 1,
      0,
      end_bit,
      stream));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {sorted_assignments, sorted_token_ids};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def(
      "segmented_assignment_sort",
      &segmented_assignment_sort_cuda,
      "Stable per-head assignment radix sort (CUDA)");
}
