#pragma once

#include "echo.cuh"

namespace sglang::echo {

struct ScorePrefetch {
  Pool pool;
  IndexVector reqs;
  const float* ema;
  const float* last_exact;
  int* stage_counts;
  int row_offset;
};

// SPSC per math warp, with one consumer warp for all four slices of a KV page.
// Stage reuse is ordered by a release/acquire pair in both directions.
struct ScoreRing {
  static constexpr int kStages = 4;
  enum Submission { QueueBusy = 0, Submitted = 1, RowFull = 2 };
  int final_count;  // -1 while open; separate from the reusable stages
  struct Stage {
    float scores[64];
    int2 page;  // (query row, first token)
    int ready[4];
    int released;
  } stages[kStages];

  __device__ void init_stage(int index) {
    if (index == 0) final_count = -1;
    stages[index].released = 0;
    for (int& flag : stages[index].ready)
      flag = 0;
  }

  __device__ Submission try_produce(
      unsigned& step, int group, int warp, int lane, const ScorePrefetch& args, int row, int pos, float lo, float hi) {
    Stage& stage = stages[step % kStages];
    const int turn = step / kStages;
    int votes = 0;
    if (warp == 0) {
      if (lane == 0) {
        cuda::atomic_ref<int, cuda::thread_scope_device> used(args.stage_counts[args.row_offset + row]);
        cuda::atomic_ref<int, cuda::thread_scope_block> released(stage.released);
        if (used.load(cuda::memory_order_relaxed) >= args.pool.stage_width) {
          votes = RowFull;
        } else if (released.load(cuda::memory_order_acquire) == turn) {
          votes = Submitted;
        }
      }
      votes = __shfl_sync(0xffffffff, votes, 0);
    }
    // Broadcast the leader's three-way decision with one 128-thread named
    // barrier (IDs 1..4). Its acquire/release also orders all writers after
    // the leader's acquire of released. Only the first warp casts votes.
    int decision;
    asm volatile(
        "{ .reg .pred p;\n"
        "  setp.lt.s32 p, %1, %2;\n"
        "  barrier.red.popc.u32 %0, %3, 128, p; }"
        : "=r"(decision)
        : "r"(lane), "r"(votes), "r"(group + 1)
        : "memory");
    if (decision != Submitted) return static_cast<Submission>(decision);
    if (warp == 0 && lane == 0) stage.page = make_int2(row, pos);
    // The native xor reduction replicates the final values across four lanes.
    if (lane % 4 == 0) {
      stage.scores[warp * 16 + lane / 4] = lo;
      stage.scores[warp * 16 + lane / 4 + 8] = hi;
    }
    publish(stage.ready[warp], turn + 1);
    ++step;
    return Submitted;
  }

  // One writer. Other math warps may still be publishing the last page;
  // their ordinary ready flags protect its score fragments.
  __device__ void finish(unsigned step) {
    cuda::atomic_ref<int, cuda::thread_scope_block>(final_count).store(step, cuda::memory_order_release);
  }

  __device__ bool receive(unsigned step, int2& page, float& lo, float& hi) {
    const int lane = threadIdx.x % 32;
    Stage& stage = stages[step % kStages];
    const int ready = step / kStages + 1;
    int done = 0;
    if (lane == 0) {
      cuda::atomic_ref<int, cuda::thread_scope_block> first_ready(stage.ready[0]);
      cuda::atomic_ref<int, cuda::thread_scope_block> final(final_count);
      while (first_ready.load(cuda::memory_order_acquire) != ready) {
        if (final.load(cuda::memory_order_acquire) == static_cast<int>(step)) {
          done = 1;
          break;
        }
      }
    }
    if (__shfl_sync(0xffffffff, done, 0)) return false;
    __syncwarp();
    page = stage.page;
    for (int warp = 1; warp < 4; ++warp)
      await_stage(stage.ready[warp], ready);
    lo = stage.scores[lane];
    hi = stage.scores[32 + lane];
    publish(stage.released, ready);

    return true;
  }

  __device__ void consume(const ScorePrefetch& args, const uint32_t* lens) {
    const Pool& p = args.pool;
    const int lane = threadIdx.x % 32;
    for (unsigned step = 0;; ++step) {
      int2 page;
      float lo, hi;
      if (!receive(step, page, lo, hi)) return;
      const int len = lens[page.x];
      const int req = args.reqs[page.x];
      if (page.y >= len || req <= 0) continue;
      const int latest = p.latest[req];
      if (latest == -2) continue;
      const int oldest = p.private_begin(req, latest);
      const int global_row = args.row_offset + page.x;
      const float threshold = args.last_exact ? fmaxf(args.ema[req], args.last_exact[req]) : args.ema[req];
      for (int half = 0; half < 2; ++half) {
        const int base = page.y + half * 32;
        const int token = base + lane;
        const unsigned mask = __ballot_sync(
            0xffffffff, token < len && (token < oldest || token > latest) && (half ? hi : lo) > threshold);
        // A page already in flight can lose the last ticket to another CTA.
        if (mask) prefetch_tile<true>(p, global_row, req, base, mask, args.stage_counts + global_row);
      }
    }
  }
};

}  // namespace sglang::echo
