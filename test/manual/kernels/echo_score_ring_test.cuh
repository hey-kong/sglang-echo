// Deterministically pause the prefetch warp while one math warpgroup submits.
#include "kvcacheio/echo_score_ring.cuh"

namespace sglang::echo::test {

__global__ void score_ring(int* counts, int* decisions, int* pages, int* scores, bool empty) {
  __shared__ ScoreRing ring;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  if (tid < ScoreRing::kStages) ring.init_stage(tid);
  __syncthreads();

  ScorePrefetch args{};
  args.pool.stage_width = 64;
  args.stage_counts = counts;
  unsigned submitted = 0, read = 0;
  auto push = [&](int attempt, int row) {
    const int offset = warp * 16 + lane / 4;
    const int base = attempt * 64;
    const auto result = ring.try_produce(submitted, 0, warp, lane, args, row, base, base + offset, base + offset + 8);
    decisions[attempt * 128 + tid] = result;
  };
  auto pop = [&]() {
    int2 page;
    float lo, hi;
    if (!ring.receive(read, page, lo, hi)) return false;
    if (lane == 0) pages[read] = page.y;
    scores[read * 64 + lane] = int(lo);
    scores[read * 64 + 32 + lane] = int(hi);
    ++read;
    return true;
  };

  if (!empty && warp < 4)
    for (int i = 0; i < 5; ++i)
      push(i, 0);  // the fifth attempt sees a full queue
  __syncthreads();
  if (!empty && warp == 4) pop();  // free exactly one stage
  __syncthreads();
  if (!empty && warp < 4) {
    push(5, 1);  // this row has no staging space
    push(6, 0);  // the earlier busy attempt left the sequence number intact
  }
  // All four slots can still be occupied at close; the consumer deliberately
  // cannot start draining until after finish has returned.
  if (tid == 0) ring.finish(submitted);
  __syncthreads();
  if (warp == 4) {
    while (pop()) {
    }
    if (!lane) pages[5] = read;
  }
}

inline void launch(View counts, View decisions, View pages, View scores, bool empty) {
  host::LaunchKernel(1, 160, counts.device())(
      score_ring, ptr<int>(counts), ptr<int>(decisions), ptr<int>(pages), ptr<int>(scores), empty);
}
}  // namespace sglang::echo::test
