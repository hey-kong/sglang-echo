#pragma once

#include "echo.cuh"

namespace sglang::echo {

struct ScorePrefetch {
  Pool pool;
  IndexVector reqs;
  const float* ema;
  const float* last_exact;
  int* budgets;
  double fraction;
  int row_offset;

  __device__ int limit(int len) const {
    return min(pool.stage_width, int(double(len) * fraction));
  }

  // One budget snapshot for all four math warps. Named barriers 1..4
  // belong to the four math warpgroups; barrier 0 is used by __syncthreads.
  __device__ bool handoff_page(int group, int row, int row_limit) const {
    int vote = 0;
    if (threadIdx.x % 128 == 0 && row_limit > 0) {
      cuda::atomic_ref<int, cuda::thread_scope_device> used(budgets[row_offset + row]);
      vote = used.load(cuda::memory_order_relaxed) < row_limit;
    }
    int handoff;
    asm volatile(
        "{ .reg .pred p, result;\n"
        "  setp.ne.s32 p, %1, 0;\n"
        "  barrier.red.or.pred result, %2, 128, p;\n"
        "  selp.u32 %0, 1, 0, result; }"
        : "=r"(handoff)
        : "r"(vote), "r"(group + 1)
        : "memory");
    return handoff;
  }
};

// SPSC per math warp, with one consumer warp for all four slices of a KV page.
// Stage reuse is ordered by a release/acquire pair in both directions.
struct ScoreRing {
  static constexpr int kStages = 4;
  struct Stage {
    float scores[64];
    int2 page;  // (query row, first token); row -1 ends this group's stream
    int ready[4];
    int released;
  } stages[kStages];

  __device__ void init_stage(int index) {
    stages[index].released = 0;
    for (int& flag : stages[index].ready)
      flag = 0;
  }

  __device__ void produce(unsigned step, int warp, int lane, int row, int pos, float lo, float hi) {
    Stage& stage = stages[step % kStages];
    const int turn = step / kStages;
    await_stage(stage.released, turn);
    if (warp == 0 && lane == 0) stage.page = make_int2(row, pos);
    // The native xor reduction replicates the final values across four lanes.
    if (lane % 4 == 0) {
      stage.scores[warp * 16 + lane / 4] = lo;
      stage.scores[warp * 16 + lane / 4 + 8] = hi;
    }
    publish(stage.ready[warp], turn + 1);
  }

  // Only warp zero sends the end marker, even when every page was bypassed.
  __device__ void finish(unsigned step) {
    Stage& stage = stages[step % kStages];
    const int turn = step / kStages;
    await_stage(stage.released, turn);
    if (threadIdx.x % 32 == 0) stage.page = make_int2(-1, 0);
    publish(stage.ready[0], turn + 1);
  }

  __device__ void consume(const ScorePrefetch& args, const uint32_t* lens) {
    const Pool& p = args.pool;
    const int lane = threadIdx.x % 32;
    for (unsigned step = 0;; ++step) {
      Stage& stage = stages[step % kStages];
      const int ready = step / kStages + 1;
      await_stage(stage.ready[0], ready);
      const int2 page = stage.page;
      if (page.x < 0) return;
      for (int warp = 1; warp < 4; ++warp)
        await_stage(stage.ready[warp], ready);
      const float lo = stage.scores[lane], hi = stage.scores[32 + lane];
      publish(stage.released, ready);

      const int len = lens[page.x];
      const int req = args.reqs[page.x];
      if (page.y >= len || req <= 0) continue;
      const int latest = p.latest[req];
      if (latest == -2) continue;
      const int global_row = args.row_offset + page.x;
      const int limit = args.limit(len);
      const float threshold = args.last_exact ? fmaxf(args.ema[req], args.last_exact[req]) : args.ema[req];
      for (int half = 0; half < 2; ++half) {
        const int base = page.y + half * 32;
        const int token = base + lane;
        const unsigned mask = __ballot_sync(0xffffffff, token < len && token != latest && (half ? hi : lo) > threshold);
        // A page already in flight can lose the last ticket to another CTA.
        if (mask) prefetch_tile<true>(p, global_row, req, base, mask, args.budgets + global_row, limit);
      }
    }
  }
};

}  // namespace sglang::echo
