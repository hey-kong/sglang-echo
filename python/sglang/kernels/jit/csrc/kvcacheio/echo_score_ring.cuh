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
};

// SPSC per math warp, with one consumer warp for all four slices of a KV page.
// Stage reuse is ordered by a release/acquire pair in both directions.
struct ScoreRing {
  static constexpr int kStages = 4;
  struct Stage {
    float scores[64];
    int ready[4];
    int released;
  } stages[kStages];

  __device__ void init_stage(int index) {
    stages[index].released = 0;
    for (int& flag : stages[index].ready)
      flag = 0;
  }

  __device__ void produce(unsigned step, int warp, int lane, float lo, float hi) {
    Stage& stage = stages[step % kStages];
    const int turn = step / kStages;
    await_stage(stage.released, turn);
    // The native xor reduction replicates the final values across four lanes.
    if (lane % 4 == 0) {
      stage.scores[warp * 16 + lane / 4] = lo;
      stage.scores[warp * 16 + lane / 4 + 8] = hi;
    }
    publish(stage.ready[warp], turn + 1);
  }

  __device__ void consume(unsigned step, const ScorePrefetch& args, int row, int pos, int len) {
    Stage& stage = stages[step % kStages];
    const int turn = step / kStages;
    for (int& flag : stage.ready)
      await_stage(flag, turn + 1);
    const int lane = threadIdx.x % 32;
    const float lo = stage.scores[lane], hi = stage.scores[32 + lane];
    // The next producer can proceed as soon as scores are in registers.
    publish(stage.released, turn + 1);

    const Pool& p = args.pool;
    const int global_row = args.row_offset + row;
    if (global_row >= *p.real_rows || pos >= len) return;
    const int req = args.reqs[row];
    if (req <= 0) return;
    const int limit = min(p.stage_width, int(double(len) * args.fraction));
    int* budget = args.budgets + global_row;
    // Read-only fast path shared by all CTAs scoring this row. The ticket
    // CAS in prefetch_tile enforces the cap if another warp races this load.
    const int used =
        lane == 0 ? cuda::atomic_ref<int, cuda::thread_scope_device>(*budget).load(cuda::memory_order_relaxed) : 0;
    if (__shfl_sync(0xffffffff, used, 0) >= limit) return;
    const int latest = p.latest[req];
    if (latest == -2) return;
    const float threshold = args.last_exact ? fmaxf(args.ema[req], args.last_exact[req]) : args.ema[req];
    for (int half = 0; half < 2; ++half) {
      const int base = pos + half * 32;
      const int token = base + lane;
      const unsigned mask = __ballot_sync(0xffffffff, token < len && token != latest && (half ? hi : lo) > threshold);
      if (mask) prefetch_tile<true>(p, global_row, req, base, mask, budget, limit);
    }
  }
};

}  // namespace sglang::echo
