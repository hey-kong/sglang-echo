// ECHO decode cache and FP8 indexer. Launches are ordered on the forward stream.
#include <sgl_kernel/mbarrier.cuh>
#include <sgl_kernel/runtime.cuh>

#include <sgl_kernel/deepseek_v4/kvcacheio.cuh>

#include <cuda/atomic>
#include <cuda/ptx>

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
  bool* free;
  int* priority;
  const int* candidates;
  int* plan;
  char* stage_kv;
  int* stage_hosts;
  int stage_width;
  const int64_t* hosts;  // request x logical token -> host id
  const int* latest;     // unbacked token position per request
  const int* real_rows;
  const char* src;
  char* dst;
  int first_slot, host_stride, bytes;
};

inline Pool pool(
    View reverse,
    View owner,
    View free,
    View priority,
    View candidates,
    View plan,
    View stage_kv,
    View stage_hosts,
    int stage_width,
    View hosts,
    View latest,
    View real,
    View src,
    View dst,
    int first_slot,
    int bytes) {
  return {
      ptr<int>(reverse),
      ptr<int>(owner),
      ptr<bool>(free),
      ptr<int>(priority),
      ptr<int>(candidates),
      ptr<int>(plan),
      ptr<char>(stage_kv),
      ptr<int>(stage_hosts),
      stage_width,
      ptr<int64_t>(hosts),
      ptr<int>(latest),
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

template <bool C4>
__device__ void prefetch(Pool p, int row, int host_id, int* budget, int limit) {
  int stage = -1;
  if ((threadIdx.x % 32) == 0 && host_id >= 0 && atomicCAS(p.reverse + host_id, -1, -2) == -1) {
    // Reserve a ticket only if room remains. The counter is also the exact
    // length of the scratch mapping to clean up after guaranteed recall.
    int used = atomicAdd(budget, 0);
    while (used < limit) {
      int old = atomicCAS(budget, used, used + 1);
      if (old == used) {
        stage = row * p.stage_width + used;
        p.stage_hosts[stage] = host_id;
        break;
      }
      used = old;
    }
    atomicExch(p.reverse + host_id, stage >= 0 ? -3 - stage : -1);
  }
  stage = __shfl_sync(0xffffffff, stage, 0);
  if (stage >= 0) copy_record<C4>(p.stage_kv, stage, p.src, host_id, p.bytes);
}

template <bool C4>
__global__ void recall(
    Pool p,
    IndexVector reqs,
    IndexVector lens,
    const int* top,
    int width,
    int stride,
    const int* sources,
    int source_stride) {
  int row = blockIdx.y;
  if (row >= *p.real_rows) return;
  int req = reqs[row];
  int col = blockIdx.x * 4 + threadIdx.x / 32;
  if (req == 0 || p.latest[req] == -2 || col >= width) return;
  int pos = top[int64_t(row) * stride + col];
  if (pos < 0 || pos >= lens[row] || pos == p.latest[req]) return;
  int host_id = p.hosts[int64_t(req) * p.host_stride + pos];
  if (host_id < 0) asm volatile("trap;");
  int source = sources[int64_t(row) * source_stride + col];
  if (source == -2) return;
  int slot = 0;
  if ((threadIdx.x % 32) == 0) {
    int i = atomicAdd(p.plan + 5, 1);
    slot = p.candidates[i];
    int victim = p.owner[slot];
    if (victim >= 0) p.reverse[victim] = -1;
    p.owner[slot] = host_id;
    p.free[slot] = false;
    p.priority[slot] = 254;  // same age as this step's protected hits
    p.reverse[host_id] = slot;
  }
  slot = __shfl_sync(0xffffffff, slot, 0);
  bool staged = source <= -3;
  copy_record<C4>(p.dst, p.first_slot + slot, staged ? p.stage_kv : p.src, staged ? -3 - source : host_id, p.bytes);
}

template <bool C4>
void launch_recall(
    View reqs,
    View lens,
    View top,
    View sources,
    View rev,
    View owner,
    View free,
    View priority,
    View candidates,
    View plan,
    View stage_kv,
    View stage_hosts,
    int stage_width,
    View hosts,
    View latest,
    View real,
    View src,
    View dst,
    int first,
    int bytes) {
  auto p = pool(
      rev,
      owner,
      free,
      priority,
      candidates,
      plan,
      stage_kv,
      stage_hosts,
      stage_width,
      hosts,
      latest,
      real,
      src,
      dst,
      first,
      bytes);
  int k = top.shape()[1];
  host::LaunchKernel(dim3((k + 3) / 4, reqs.numel()), 128, top.device())(
      recall<C4>,
      p,
      indices(reqs),
      indices(lens),
      ptr<int>(top),
      k,
      int(top.strides()[0]),
      ptr<int>(sources),
      int(sources.strides()[0]));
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
    int* budgets,
    double fraction,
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
  int limit = 0, newest = -2;
  float threshold = 0;
  if constexpr (Fuse) {
    if (warp == 2) {
      limit = min(p.stage_width, int(double(len) * fraction));
      newest = p.latest[req];
      threshold = ema[req];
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
      // Once the shared row budget has been exhausted, drain the ring without
      // looking up host IDs or contending for their slot claims.
      int room = lane == 0 && limit > 0 && newest != -2 && atomicAdd(budgets + global_row, 0) < limit;
      bool candidate = __shfl_sync(0xffffffff, room, 0) && lane < T && pos + lane < len && pos + lane != newest &&
                       scores[ps][lane] > threshold;
      unsigned mask = __ballot_sync(0xffffffff, candidate);
      publish(s_ready[ps], 2 * (n / PStages) + 2);
      while (mask) {
        int token = pos + __ffs(mask) - 1;
        prefetch<C4>(p, global_row, p.hosts[int64_t(req) * p.host_stride + token], budgets + global_row, limit);
        mask &= mask - 1;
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
    View budgets,
    double fraction,
    View out,
    int row_offset,
    View rev,
    View owner,
    View free,
    View priority,
    View candidates,
    View plan,
    View stage_kv,
    View stage_hosts,
    int stage_width,
    View hosts,
    View latest,
    View real,
    View src,
    View dst,
    int first,
    int bytes) {
  auto p = pool(
      rev,
      owner,
      free,
      priority,
      candidates,
      plan,
      stage_kv,
      stage_hosts,
      stage_width,
      hosts,
      latest,
      real,
      src,
      dst,
      first,
      bytes);
  int heads = weights.shape()[1], width = out.shape()[1], rows = out.shape()[0];
  int splits = std::min((width + 15) / 16, std::max(1, 256 / rows));
  host::LaunchKernel(dim3(splits, rows), fraction > 0 ? 96 : 64, query.device(), heads * 128)(
      fraction > 0 ? indexer<C4, true> : indexer<C4, false>,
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
      ptr<int>(budgets),
      fraction,
      ptr<float>(out),
      width,
      row_offset);
}
}  // namespace sglang::echo
