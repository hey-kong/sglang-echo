"""Time ECHO's histogram, cutoff and candidate selection on a single CUDA GPU."""

import argparse
import importlib.util
import statistics
from pathlib import Path

import torch
import triton

CASES = (("all-hit", 0), ("small", 64), ("large", 32_768))


def measure(echo, priority, epoch, blocks, repeats):
    layers, capacity = priority.shape
    opt = {"dtype": torch.int32, "device": priority.device}
    # Pad the nine plan entries so every layer has an aligned base like the
    # production workspace, while allowing all plans to reset before replay.
    initial_plan = torch.zeros((layers, 16), **opt)
    plans = initial_plan.clone()
    hists = torch.zeros((layers, 256), **opt)
    free = torch.zeros(layers, **opt)
    indices = torch.empty(capacity, **opt)
    grid = (blocks,)

    def run_layer(i):
        echo._histogram[grid](
            priority[i], epoch[i], free[i], plans[i], hists[i], capacity, 256
        )
        echo._cutoff[(1,)](plans[i], hists[i], free[i])
        echo._candidates[grid](priority[i], epoch[i], indices, plans[i], capacity, 256)

    def reset():
        # Each captured layer gets fresh counters before replay, outside timing.
        plans.copy_(initial_plan)
        hists.zero_()

    # Epoch and free-count slices can have different pointer alignments.
    # Warm their JIT specializations before capture.
    for i in range(layers):
        run_layer(i)
    reset()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for i in range(layers):
            run_layer(i)

    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(repeats)
    ]
    for start, end in events:
        start.record()
        end.record()
    times = []
    for _, victims in CASES:
        # All three workloads replay the same graph for this grid.
        initial_plan[:, 0] = victims
        for _ in range(5):
            reset()
            graph.replay()
        for start, end in events:
            reset()
            start.record()
            graph.replay()
            end.record()
        torch.cuda.synchronize()
        if not torch.all(plans[:, 7] == victims).item():
            raise RuntimeError(
                f"Graph replay did not select {victims} in-window victims per layer"
            )
        median_ms = statistics.median(start.elapsed_time(end) for start, end in events)
        times.append(median_ms * 1000 / layers)
    return times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=50, help="timed graph replays")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if not torch.cuda.is_available() or torch.version.cuda is None:
        parser.exit(1, "This benchmark requires an NVIDIA CUDA device.\n")

    # Load the same kernel file used by the server without importing the serving runtime.
    path = (
        Path(__file__).resolve().parents[2]
        / "python/sglang/kernels/ops/kvcache/echo.py"
    )
    spec = importlib.util.spec_from_file_location("echo_kernels", path)
    echo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(echo)

    layers, capacity = 21, 136_448
    epoch = torch.full((layers,), 512, dtype=torch.int64, device="cuda")
    stamps = 1 + torch.arange(capacity, device="cuda") % 511
    stamps[::8] = 512  # protected current-step hits
    priority = stamps.repeat(layers, 1)
    grids = (16, 32, 64, triton.cdiv(capacity, 256))
    print(
        f"{torch.cuda.get_device_name()} | {layers} layers | {capacity} slots | median us/layer"
    )
    print("  CTAs   " + " ".join(f"{label:>8}({victims})" for label, victims in CASES))
    for blocks in grids:
        times = measure(echo, priority, epoch, blocks, args.repeats)
        print(f"{blocks:6}   " + " ".join(f"{value:12.3f}" for value in times))


if __name__ == "__main__":
    main()
