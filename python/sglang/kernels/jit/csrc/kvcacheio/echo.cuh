// ECHO decode cache and FP8 indexer. Launches are ordered on the forward stream.
#include <sgl_kernel/mbarrier.cuh>
#include <sgl_kernel/runtime.cuh>

#include <sgl_kernel/deepseek_v4/kvcacheio.cuh>

#include <cuda/atomic>
#include <cuda/ptx>
#include <tvm/ffi/optional.h>

#include <cmath>
#include <cuda_pipeline.h>

namespace sglang::echo {
using View = tvm::ffi::TensorView;
template <class T>
inline T* ptr(View v) {
  return static_cast<T*>(v.data_ptr());
}

// Batch metadata can be int32 or int64. Pass the existing graph buffers through
// without allocating cast tensors at every layer.
struct IndexVector {
  const void* data;
  int stride;
  bool wide;
  __device__ int operator[](int i) const {
    int64_t offset = int64_t(i) * stride;
    return wide ? int(static_cast<const int64_t*>(data)[offset]) : static_cast<const int*>(data)[offset];
  }
};
inline IndexVector indices(View v) {
  if (v.dtype().code != kDLInt || (v.dtype().bits != 32 && v.dtype().bits != 64))
    throw std::invalid_argument("ECHO expects int32/int64 batch metadata");
  return {v.data_ptr(), int(v.strides()[0]), v.dtype().bits == 64};
}

struct Pool {
  int* reverse;  // resident slot, -1 absent, -2 copy claimed, <= -3 in scratch
  int* owner;    // cache slot -> host id
  const int* free_slots;
  int64_t* priority;
  const int64_t* epoch;
  const int* candidates;
  int* plan;
  char* stage_kv;
  int* stage_hosts;
  int stage_width;
  const int64_t* hosts;  // request x logical token -> host id
  const int* latest;
  const int* first_written;  // Hopper C4 private ring, null for a single write slot
  const int* real_rows;
  const char* src;
  char* dst;
  int first_slot, host_stride, bytes;

  __device__ int private_begin(int req, int newest) const {
    return first_written ? max(first_written[req], newest - 63) : newest;
  }
};

inline Pool pool(
    View reverse,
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
    int first_slot,
    int bytes) {
  return {
      ptr<int>(reverse),
      ptr<int>(owner),
      ptr<int>(free_slots),
      ptr<int64_t>(priority),
      ptr<int64_t>(epoch),
      ptr<int>(candidates),
      ptr<int>(plan),
      ptr<char>(stage_kv),
      ptr<int>(stage_hosts),
      stage_width,
      ptr<int64_t>(hosts),
      ptr<int>(latest),
      first_written ? ptr<int>(first_written.value()) : nullptr,
      ptr<int>(real),
      static_cast<const char*>(host::runtime::get_device_accessible_ptr(src)),
      ptr<char>(dst),
      first_slot,
      static_cast<int>(hosts.strides()[0]),
      bytes};
}

// Host, scratch and resident records have identical layouts (including C4 scales).
template <bool C4>
__device__ void copy_record(char* dst, int target, const char* src, int source, int bytes) {
  if constexpr (C4) {
    device::hisparse::transfer_item(dst, const_cast<char*>(src), target, source);
  } else {
    auto from = reinterpret_cast<const int*>(src + int64_t(source) * bytes);
    auto to = reinterpret_cast<int*>(dst + int64_t(target) * bytes);
    for (int i = threadIdx.x % 32; i < bytes / 4; i += 32)
      to[i] = from[i];
  }
}

// Claim all absent candidates in a score tile in parallel. Only successful
// claims reserve physical staging slots, once per warp rather than per token.
template <bool C4>
__device__ void prefetch_tile(Pool p, int row, int req, int pos, unsigned candidates, int* stage_count) {
  int lane = threadIdx.x % 32;
  bool candidate = (candidates >> lane) & 1u;
  int host_id = candidate ? p.hosts[int64_t(req) * p.host_stride + pos + lane] : -1;
  using DeviceAtomic = cuda::atomic_ref<int, cuda::thread_scope_device>;
  bool absent = host_id >= 0 && DeviceAtomic(p.reverse[host_id]).load(cuda::memory_order_relaxed) == -1;
  if (!__any_sync(0xffffffff, absent)) return;
  // Another CTA may claim the same Host ID between the probe and the CAS.
  bool claimed = absent && atomicCAS(p.reverse + host_id, -1, -2) == -1;
  unsigned claims = __ballot_sync(0xffffffff, claimed);
  if (!claims) return;
  int start = 0;
  if (lane == 0) {
    start = atomicAdd(stage_count, 0);
    while (start < p.stage_width) {
      int next = start + min(__popc(claims), p.stage_width - start);
      int old = atomicCAS(stage_count, start, next);
      if (old == start) break;
      start = old;
    }
  }
  start = __shfl_sync(0xffffffff, start, 0);
  int ticket = start + __popc(claims & ((1u << lane) - 1));
  int stage = -1;
  if (claimed) {
    if (ticket < p.stage_width) {
      stage = row * p.stage_width + ticket;
      p.stage_hosts[stage] = host_id;
    }
    atomicExch(p.reverse + host_id, stage >= 0 ? -3 - stage : -1);
  }
  unsigned copies = __ballot_sync(0xffffffff, stage >= 0);
  while (copies) {
    int leader = __ffs(copies) - 1;
    int src = __shfl_sync(0xffffffff, host_id, leader);
    int dst = __shfl_sync(0xffffffff, stage, leader);
    copy_record<C4>(p.stage_kv, dst, p.src, src, p.bytes);
    copies &= copies - 1;
  }
}

template <bool C4>
__global__ void recall(Pool p, const int3* misses, int* output) {
  int need = p.plan[0];
  int from_free = p.plan[5];
  for (int i = blockIdx.x * 4 + threadIdx.x / 32; i < need; i += gridDim.x * 4) {
    // Each unique copy publishes the slot for the reference that claimed it.
    int3 item = misses[i];
    if (item.x < 0) asm volatile("trap;");  // selected KV must have backing storage
    int slot = i < from_free ? p.free_slots[p.plan[6] + i] : p.candidates[i - from_free];
    if (threadIdx.x % 32 == 0) {
      int victim = p.owner[slot];
      if (victim >= 0) p.reverse[victim] = -1;
      p.owner[slot] = item.x;
      p.priority[slot] = *p.epoch;
      p.reverse[item.x] = slot;
      output[item.z] = p.first_slot + slot;
    }
    bool staged = item.y <= -3;
    copy_record<C4>(p.dst, p.first_slot + slot, staged ? p.stage_kv : p.src, staged ? -3 - item.y : item.x, p.bytes);
  }
}

template <bool C4>
void launch_recall(
    View misses,
    View output,
    int max_misses,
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
  auto p = pool(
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
  int sms = host::runtime::get_sm_count(misses.device().device_id);
  int blocks = std::min((max_misses + 3) / 4, 4 * sms);
  host::LaunchKernel(dim3(blocks), 128, misses.device())(recall<C4>, p, ptr<int3>(misses), ptr<int>(output));
}

// Single-producer/single-consumer handoff for a shared-memory ring. Acquire /
// release are CTA scoped. The warp reconverges before consuming or publishing.
__device__ inline void await_stage(int& flag, int generation) {
  if ((threadIdx.x & 31) == 0) {
    cuda::atomic_ref<int, cuda::thread_scope_block> state(flag);
    while (state.load(cuda::memory_order_acquire) != generation) {
    }
  }
  __syncwarp();
}
__device__ inline void publish(int& flag, int generation) {
  __syncwarp();
  if ((threadIdx.x & 31) == 0)
    cuda::atomic_ref<int, cuda::thread_scope_block>(flag).store(generation, cuda::memory_order_release);
}

// One m16n8k32 MMA scores 16 tokens against 8 query heads. A and B each
// pack four E4M3 elements per register. C is accumulated in FP32.
__device__ inline void mma(float (&c)[4], const uint8_t* k, const uint8_t* q) {
#if __CUDA_ARCH__ >= 890
  int g = (threadIdx.x & 31) / 4, t = threadIdx.x % 4;
  auto a = reinterpret_cast<const uint32_t*>(k + g * 128) + t;
  auto b = reinterpret_cast<const uint32_t*>(q + g * 128) + t;
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[256]), "r"(a[4]), "r"(a[260]), "r"(b[0]), "r"(b[4]));
#endif
}

template <bool C4, bool Fuse>
__global__ void indexer(
    Pool p,
    const uint8_t* query,
    int64_t q_stride,
    int heads,
    const uint8_t* keys,
    int64_t key_stride,
    const float* weight,
    int w_stride,
    const int* pages,
    int page_stride,
    IndexVector reqs,
    IndexVector lens,
    const float* ema,
    const float* last_exact,
    int* stage_counts,
    float* out,
    int width,
    int row_offset) {
  constexpr int D = 128, T = 16, KStages = 2, PStages = 4;
  extern __shared__ __align__(16) uint8_t q[];
  __shared__ __align__(16) uint8_t key[KStages][T * D];
  __shared__ __align__(16) float scale[KStages][T];
  __shared__ float scores[PStages][T];
#if __CUDA_ARCH__ >= 900
  __shared__ uint64_t arrived[KStages];
#endif
  __shared__ int k_ready[KStages], s_ready[PStages];
  int row = blockIdx.y, global_row = row + row_offset;
  if (global_row >= *p.real_rows) return;
  int req = reqs[row], len = min(lens[row], width);
  if (req == 0 || blockIdx.x * T >= len) return;
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  for (int i = threadIdx.x; i < heads * D / 16; i += blockDim.x)
    reinterpret_cast<int4*>(q)[i] = reinterpret_cast<const int4*>(query + row * q_stride)[i];
  if (threadIdx.x < KStages) {
    k_ready[threadIdx.x] = 0;
#if __CUDA_ARCH__ >= 900
    device::ptx::mbar_init(arrived + threadIdx.x, 1);
    cuda::ptx::fence_mbarrier_init(cuda::ptx::sem_release, cuda::ptx::scope_cluster);
#endif
  }
  if (threadIdx.x < PStages) s_ready[threadIdx.x] = 0;
  __syncthreads();
  int newest = -2, oldest = -2;
  bool staging_full = false;
  float threshold = 0;
  if constexpr (Fuse) {
    if (warp == 2) {
      newest = p.latest[req];
      oldest = C4 ? p.private_begin(req, newest) : newest;
      threshold = ema[req];
      if constexpr (C4) {
        if (last_exact != nullptr) threshold = fmaxf(threshold, last_exact[req]);
      }
    }
  }
  for (int n = 0, pos = blockIdx.x * T; pos < len; ++n, pos += gridDim.x * T) {
    int ks = n % KStages, ps = n % PStages;
    if (warp == 0) {
      int page = pages[int64_t(row) * page_stride + pos / 64];
      auto base = keys + int64_t(page) * key_stride;
#if __CUDA_ARCH__ >= 900
      // The TMA warp can issue both K stages before the GEMM warp finishes
      // the first. Keys and scales share one byte-counted transaction barrier.
      await_stage(k_ready[ks], n / KStages);
      if (lane == 0) {
        using namespace cuda::ptx;
        device::ptx::mbar_arrive_expect_tx(arrived + ks, T * (D + sizeof(float)));
        cp_async_bulk(space_cluster, space_global, key[ks], base + (pos % 64) * D, T * D, arrived + ks);
        cp_async_bulk(
            space_cluster,
            space_global,
            scale[ks],
            reinterpret_cast<const float*>(base + 64 * D) + pos % 64,
            T * sizeof(float),
            arrived + ks);
      }
#else
      await_stage(k_ready[ks], 2 * (n / KStages));
      for (int i = lane; i < T * D / 16; i += 32)
        __pipeline_memcpy_async(key[ks] + i * 16, base + (pos % 64) * D + i * 16, 16);
      __pipeline_commit();
      if (lane < T) scale[ks][lane] = reinterpret_cast<const float*>(base + 64 * D)[pos % 64 + lane];
      __pipeline_wait_prior(0);
      publish(k_ready[ks], 2 * (n / KStages) + 1);
#endif
    } else if (warp == 1) {
#if __CUDA_ARCH__ >= 900
      device::ptx::mbar_wait_parity(arrived + ks, (n / KStages) & 1);
      asm volatile("" ::: "memory");  // the asynchronous copy wrote key and scale
#else
      await_stage(k_ready[ks], 2 * (n / KStages) + 1);
#endif
      float lo = 0, hi = 0;
      for (int h = 0; h < heads; h += 8) {
        float c[4] = {};
#pragma unroll
        for (int d = 0; d < D; d += 32)
          mma(c, key[ks] + d, q + h * D + d);
        const float* w = weight + int64_t(row) * w_stride + h + 2 * (lane % 4);
        lo += fmaxf(c[0], 0.f) * w[0] + fmaxf(c[1], 0.f) * w[1];
        hi += fmaxf(c[2], 0.f) * w[0] + fmaxf(c[3], 0.f) * w[1];
      }
      for (int delta = 2; delta > 0; delta /= 2) {
        lo += __shfl_xor_sync(0xffffffff, lo, delta);
        hi += __shfl_xor_sync(0xffffffff, hi, delta);
      }
      int r = lane / 4;
      lo *= scale[ks][r];
      hi *= scale[ks][r + 8];
#if __CUDA_ARCH__ >= 900
      publish(k_ready[ks], n / KStages + 1);
#else
      publish(k_ready[ks], 2 * (n / KStages) + 2);
#endif
      if constexpr (Fuse) await_stage(s_ready[ps], 2 * (n / PStages));
      if (lane % 4 == 0) {
        if constexpr (Fuse) {
          scores[ps][r] = lo;
          scores[ps][r + 8] = hi;
        }
        if (pos + r < len) out[int64_t(row) * width + pos + r] = lo;
        if (pos + r + 8 < len) out[int64_t(row) * width + pos + r + 8] = hi;
      }
      if constexpr (Fuse) publish(s_ready[ps], 2 * (n / PStages) + 1);
    } else if constexpr (Fuse) {
      await_stage(s_ready[ps], 2 * (n / PStages) + 1);
      // Once the staging row is full, drain the ring without
      // looking up host IDs or contending for their slot claims.
      bool candidate = !staging_full && newest != -2 && lane < T && pos + lane < len &&
                       (pos + lane < oldest || pos + lane > newest) && scores[ps][lane] > threshold;
      unsigned mask = __ballot_sync(0xffffffff, candidate);
      publish(s_ready[ps], 2 * (n / PStages) + 2);
      if (mask) {
        int used = lane == 0 ? atomicAdd(stage_counts + global_row, 0) : 0;
        if (__shfl_sync(0xffffffff, used, 0) >= p.stage_width) {
          staging_full = true;  // the row is reclaimed after exact recall
        } else {
          prefetch_tile<C4>(p, global_row, req, pos, mask, stage_counts + global_row);
        }
      }
    }
  }
}

template <bool C4>
void launch_indexer(
    View query,
    View keys,
    View weights,
    View pages,
    View reqs,
    View lens,
    View ema,
    tvm::ffi::Optional<View> last_exact,
    View stage_counts,
    bool prefetch_enabled,
    View out,
    int row_offset,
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
  auto p = pool(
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
  int heads = weights.shape()[1], width = out.shape()[1], rows = out.shape()[0];
  int tiles = (width + 15) / 16;
  int sms = host::runtime::get_sm_count(query.device().device_id);
  // Populate multiple CTAs per SM for small batches. Large batches also
  // split long rows: a single compute warp should not walk the entire row.
  int splits = std::min(tiles, std::max((4 * sms + rows - 1) / rows, std::min(32, (tiles + 15) / 16)));
  host::LaunchKernel(dim3(splits, rows), prefetch_enabled ? 96 : 64, query.device(), heads * 128)(
      prefetch_enabled ? indexer<C4, true> : indexer<C4, false>,
      p,
      ptr<uint8_t>(query),
      query.strides()[0],
      heads,
      ptr<uint8_t>(keys),
      keys.strides()[0] * int64_t(keys.dtype().bits / 8),
      ptr<float>(weights),
      int(weights.strides()[0]),
      ptr<int>(pages),
      int(pages.strides()[0]),
      indices(reqs),
      indices(lens),
      ptr<float>(ema),
      last_exact.has_value() ? ptr<float>(last_exact.value()) : nullptr,
      ptr<int>(stage_counts),
      ptr<float>(out),
      width,
      row_offset);
}
}  // namespace sglang::echo
