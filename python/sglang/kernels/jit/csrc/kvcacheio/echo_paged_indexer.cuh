#pragma once

#include <cutlass/cuda_host_adapter.hpp>

#include "sm90_echo_paged_mqa.cuh"
#include <array>

namespace sglang::echo {

// The same tensor maps as DeepGEMM's SM90 paged FP8 launcher. K payload and
// scales occupy separate spans within each 64-token page, with a shared pitch.
template <size_t Rank>
inline CUtensorMap score_map(
    void* data,
    CUtensorMapDataType dtype,
    std::array<cuuint64_t, Rank> dims,
    std::array<cuuint64_t, Rank - 1> strides,
    std::array<cuuint32_t, Rank> box,
    CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_NONE) {
  CUtensorMap descriptor{};
  std::array<cuuint32_t, Rank> steps;
  steps.fill(1);
  CUresult result = CUTLASS_CUDA_DRIVER_WRAPPER_CALL(cuTensorMapEncodeTiled)(
      &descriptor,
      dtype,
      Rank,
      data,
      dims.data(),
      strides.data(),
      box.data(),
      steps.data(),
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      swizzle,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  host::RuntimeCheck(result == CUDA_SUCCESS, "ECHO paged MQA tensor map error ", static_cast<int>(result));
  return descriptor;
}

template <int Heads>
void launch_sm90_scores(
    View query,
    View keys,
    View weights,
    View lens,
    View pages,
    View metadata,
    View out,
    View reqs,
    View ema,
    tvm::ffi::Optional<View> last_exact,
    View stage_counts,
    int offset,
    View rev,
    View owner,
    View free_slots,
    View priority,
    View epoch,
    View candidates,
    View plan,
    View stage_kv,
    View stage_hosts,
    int stage_width,
    View hosts,
    View latest,
    tvm::ffi::Optional<View> first_written,
    View real,
    View src,
    View dst,
    int first,
    int bytes) {
  constexpr int dim = 128, page = 64, groups = 4, stages = 3;
  const auto batch = static_cast<unsigned>(query.shape()[0]);
  const auto blocks = static_cast<cuuint64_t>(keys.shape()[0]);
  // DLPack may normalize a singleton outer stride to 1. TMA still
  // requires a legal byte pitch, including for a one-request decode.
  const auto pitch = blocks == 1 ? page * (dim + sizeof(float)) : static_cast<cuuint64_t>(keys.strides()[0]);
  const auto weight_pitch = (batch == 1 ? Heads : weights.strides()[0]) * sizeof(float);
  const auto q_map = score_map<2>(
      query.data_ptr(),
      CU_TENSOR_MAP_DATA_TYPE_UINT8,
      {dim, batch * Heads},
      {dim},
      {dim, Heads},
      CU_TENSOR_MAP_SWIZZLE_128B);
  const auto k_map = score_map<3>(
      keys.data_ptr(),
      CU_TENSOR_MAP_DATA_TYPE_UINT8,
      {dim, page, blocks},
      {dim, pitch},
      {dim, page, 1},
      CU_TENSOR_MAP_SWIZZLE_128B);
  const auto sf_map = score_map<2>(
      ptr<uint8_t>(keys) + page * dim, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, {page, blocks}, {pitch}, {page, 1});
  const auto w_map =
      score_map<2>(weights.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, {Heads, batch}, {weight_pitch}, {Heads, 1});

  const auto p = pool(
      rev,
      owner,
      free_slots,
      priority,
      epoch,
      candidates,
      plan,
      stage_kv,
      stage_hosts,
      stage_width,
      hosts,
      latest,
      first_written,
      real,
      src,
      dst,
      first,
      bytes);
  const ScorePrefetch prefetch{
      p,
      indices(reqs),
      ptr<float>(ema),
      last_exact ? ptr<float>(last_exact.value()) : nullptr,
      ptr<int>(stage_counts),
      offset};
  constexpr auto kernel = deep_gemm::sm90_echo_fp8_paged_mqa_logits<
      1,
      Heads,
      dim,
      page,
      true,
      false,
      stages,
      stages,
      page * groups,
      128,
      groups * 128,
      float>;
  // In each pipe the scales/weights per stage and both barrier arrays are
  // rounded to a 1024-byte swizzle boundary, just as in the device layout.
  constexpr int alignment = dim * 8;
  constexpr int q_bytes = stages * (Heads * dim + alignment) + alignment;
  constexpr int kv_bytes = stages * (page * dim + alignment) + alignment;
  constexpr int smem = q_bytes + groups * kv_bytes;
  host::runtime::set_max_dynamic_smem_per_device<kernel>(query.device(), smem);
  // Schedule boundaries were computed for this exact SM count (which may
  // differ from the physical count if DeepGEMM is using an SM subset).
  const int sms = metadata.shape()[0] - 1;
  host::LaunchKernel(sms, (groups + 2) * 128, query.device(), smem)(
      kernel,
      prefetch,
      batch,
      unsigned(out.strides()[0]),
      unsigned(pages.strides()[0]),
      ptr<uint32_t>(lens),
      ptr<float>(out),
      ptr<uint32_t>(pages),
      static_cast<const uint32_t*>(nullptr),
      ptr<uint32_t>(metadata),
      q_map,
      k_map,
      sf_map,
      w_map);
}

}  // namespace sglang::echo
