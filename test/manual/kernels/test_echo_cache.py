"""ECHO decode kernel checks. See benchmark/echo/README.md for the commands."""

import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import triton

# The Triton interpreter cases also run on a CPU-only build machine without
# importing the full SGLang runtime or initializing a CUDA device.
path = Path(__file__).resolve().parents[3] / "python/sglang/kernels/ops/kvcache/echo.py"
spec = importlib.util.spec_from_file_location("echo_kernels", path)
echo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(echo)

interpreter = os.environ.get("TRITON_INTERPRET") == "1"
on_gpu = torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9)
device = "cpu" if interpreter else "cuda"


def ints(data):
    return torch.tensor(data, dtype=torch.int32, device=device)


def test_sm90_chunk_forwards_schedule_layer_and_global_row(monkeypatch):
    launcher = Mock()
    monkeypatch.setattr(echo, "_sm90_paged_indexer", lambda heads: launcher)
    cache = echo.EchoCache.__new__(echo.EchoCache)
    cache.ema, cache.last_exact = torch.rand(2, 5), torch.rand(2, 5)
    cache.stage_counts = torch.zeros(4, dtype=torch.int32)
    cache._args = lambda layer: ()
    q = torch.empty((2, 1, 32, 128), dtype=torch.float8_e4m3fn)
    keys = torch.empty((10, 64, 1, 132), dtype=torch.uint8)
    weights = torch.ones(2, 32)
    lens = torch.tensor([[301], [151]], dtype=torch.int32)
    pages = torch.arange(10, dtype=torch.int32).view(2, 5)
    reqs = torch.tensor([3, 4])
    schedule = torch.tensor([[0, 0], [1, 0], [2, 0]], dtype=torch.int32)
    args = (1, q, keys, weights, lens, pages, reqs, 301, 2)
    logits = cache.scores(*args, sm90_schedule=schedule)
    assert logits.shape == (2, 301) and logits.stride() == (512, 1)
    passed = launcher.scores.call_args.args
    assert passed[5] is schedule and passed[6] is logits and passed[7] is reqs
    assert passed[8].data_ptr() == cache.ema[1].data_ptr()
    assert passed[9].data_ptr() == cache.last_exact[1].data_ptr()
    assert passed[10] is cache.stage_counts and passed[11:] == (2,)
    with pytest.raises(ValueError, match="SM90"):
        cache.scores(*args, sm90_schedule=schedule.T)
    launcher.scores.assert_called_once()


@pytest.mark.parametrize("enabled", [True, False])
def test_generic_indexer_forwards_prefetch_mode(enabled):
    cache = echo.EchoCache.__new__(echo.EchoCache)
    cache.ema, cache.last_exact = torch.rand(1, 2), None
    cache.stage_counts = torch.zeros(1, dtype=torch.int32)
    cache.prefetch_enabled = enabled
    cache.module = Mock()
    cache._args = lambda layer: ()
    q = torch.empty((1, 16, 128), dtype=torch.float8_e4m3fn)
    keys = torch.empty((1, 64, 1, 132), dtype=torch.uint8)
    lens = torch.tensor([16], dtype=torch.int32)
    pages = torch.zeros((1, 1), dtype=torch.int32)
    reqs = torch.ones(1, dtype=torch.int64)
    cache.scores(0, q, keys, torch.ones(1, 16), lens, pages, reqs, 16)
    args = cache.module.indexer.call_args.args
    assert args[8] is cache.stage_counts and args[9] is enabled


@pytest.mark.skipif(
    not (interpreter or on_gpu), reason="requires Triton interpreter or CUDA"
)
@pytest.mark.parametrize("reset_row", [False, True])
def test_c4_transfer_counts_from_budget_discard_and_miss_plan(reset_row):
    hosts = ints([[0, 1, 2, 3, 4], [-1] * 5, [5, 6, 7, -1, -1]])
    # The last occupied row may have been filled by a later score chunk.
    used = ints([5, 0, 3])
    counts = torch.zeros((3, 3, 3), dtype=torch.int64, device=device)
    before = ints([41, -4, -5, 42, -7, -13, 43, -15])

    def step(layer):
        counters = counts[layer]
        reverse = before.clone()
        stage_counts = used.clone()
        echo._cutoff[(1,)](ints([6] + [0] * 8), ints([0] * 256), ints([10]), counters)
        block = 128 if reset_row else 2
        echo._discard_prefetch[(triton.cdiv(5, block), 3)](
            hosts, stage_counts, reverse, 5, block, counters, RESET_ROW=reset_row
        )
        assert stage_counts.tolist() == ([0, 0, 0] if reset_row else used.tolist())
        assert reverse.tolist() == [41, -1, -1, 42, -1, -1, 43, -1]

    counts[1, 0] = 2**32
    step(1)
    assert counts[1, 0].tolist() == [2**32 + 5, 2**32 + 3, 2**32 + 6]
    counts.zero_()
    step(1)
    step(1)
    assert counts[1].tolist() == [[10, 6, 12], [0, 0, 0], [6, 4, 0]]
    # A second layer has only exact misses. The third is idle.
    echo._cutoff[(1,)](ints([4] + [0] * 8), ints([0] * 256), ints([10]), counts[0])
    assert counts.sum(dim=1).tolist() == [[0, 0, 4], [16, 10, 12], [0, 0, 0]]


def test_c4_summary_aggregates_matching_layers_across_workers():
    summary = echo.summarize_c4_transfers_by_layer(
        [
            {"per_layer": [[0, 0, 4], [16, 10, 12], [0, 0, 0]]},
            {"per_layer": [[2, 1, 3], [1, 0, 2], [0, 0, 0]]},
        ]
    )
    assert summary == {
        "p": 19,
        "w": 11,
        "m": 21,
        "wasted_kv_bytes": 584 * 11,
        "wasted_kv_h2d_fraction": 11 / 32,
        "on_demand_host_records": 13,
        "per_layer": [
            {"c4_layer_id": 0, "p": 2, "w": 1, "m": 7},
            {"c4_layer_id": 1, "p": 17, "w": 10, "m": 14},
            {"c4_layer_id": 2, "p": 0, "w": 0, "m": 0},
        ],
    }


def test_c4_summary_after_reset():
    summary = echo.summarize_c4_transfers_by_layer([{"per_layer": [[0, 0, 0]]}])
    assert summary["wasted_kv_h2d_fraction"] == 0.0
    assert summary["per_layer"] == [{"c4_layer_id": 0, "p": 0, "w": 0, "m": 0}]


@pytest.mark.parametrize("prefetched", [0, 100])
def test_c4_summary_distinguishes_useful_prefetch_with_equal_on_demand(prefetched):
    summary = echo.summarize_c4_transfers_by_layer(
        [{"per_layer": [[prefetched, 0, prefetched + 10]]}]
    )
    raw = {"p": prefetched, "w": 0, "m": prefetched + 10}
    assert summary == {
        **raw,
        "wasted_kv_bytes": 0,
        "wasted_kv_h2d_fraction": 0.0,
        "on_demand_host_records": 10,
        "per_layer": [{"c4_layer_id": 0, **raw}],
    }


def test_backup_gather_extends_only_the_exhausted_host_page():
    pool = torch.tensor([[-1] * 4, [6, 7, -1, -1], [4, 5, -1, -1]])
    allocated = torch.tensor([0, 2, 2])
    calls = []

    def extend(mapping, lengths, req, pos, size):
        calls.append((req, pos, size))
        mapping[req, pos : pos + 2] = torch.tensor([8, 9])
        lengths[req] += 2

    cache = echo.EchoCache.__new__(echo.EchoCache)
    cache.c = SimpleNamespace(
        req_to_host_pool=pool,
        req_to_host_pool_allocated_len=allocated,
        compress_ratio=4,
        mem_pool_host=SimpleNamespace(alloc_paged_token_slots=extend),
    )
    slots = cache.backup_host_locs(
        [2, 0], [1, 0, 2], [9, 7, 13], torch.tensor([2, 1]), torch.tensor([2, 1])
    )
    assert slots.tolist() == [8, 7]
    assert calls == [(2, 2, 1)]


@pytest.mark.skipif(
    not (interpreter or on_gpu), reason="requires Triton interpreter or CUDA"
)
def test_protect_age_and_release():
    # Two requests share the four slots. Request ID 0 is padding. Request 2's
    # position 1 is the newest, unbacked token in its private write page.
    owner = ints([0, 2, 1, -1])
    reverse = ints([0, 2, 1, -1])
    epoch = torch.tensor([2**31], dtype=torch.int64, device=device)
    priority = ints([22, 1, 97, 0]).long()
    plan = ints([-1] * 10)
    hist = ints([-1] * 256)
    echo._begin_step[(1,)](epoch, plan, hist)
    assert epoch.item() == 2**31 + 1
    assert not hist.any() and not plan.any()
    latest = ints([-1, -1, 1])
    writes = ints([0, 44, 45])
    hosts = ints([[-1, -1], [0, 1], [2, 3]]).long()
    reqs = ints([1, 2, 0])
    lens = ints([2, 2, 2])
    top = ints([[0, -1], [0, 1], [0, 1]])
    output = torch.empty_like(top)
    echo._lookup[(3, 1)](
        reqs,
        lens,
        top,
        hosts,
        reverse,
        priority,
        epoch,
        latest,
        writes,
        ints([2]),
        output,
        plan,
        ints([[-1] * 3] * 4),
        4,
        64,
        2,
        2,
        1,
        2,
        2,
        4,
    )
    assert priority.tolist() == [epoch.item(), epoch.item(), 97, 0]
    assert plan[0].item() == 0
    assert output.tolist() == [[64, -1], [65, 45], [-1, -1]]
    owners = torch.stack([owner, ints([1, -1, 2, 0])])
    rev = torch.stack([reverse, ints([3, 0, 2, -1])])
    stamps = torch.stack([priority, ints([19, 0, 254, 88]).long()])
    free_slots, counts = ints([[3, -1, -1, -1], [1, -1, -1, -1]]), ints([1, 1])
    # Duplicate releases, absent IDs and padding must not push duplicate slots.
    echo._release[(2, 2)](
        ints([0, 1, 0, -1, 3]).long(),
        rev,
        owners,
        free_slots,
        counts,
        stamps,
        5,
        4,
        4,
        4,
    )
    assert owners.tolist() == [[-1, 2, -1, -1], [-1, -1, 2, -1]]
    assert rev.tolist() == [[-1, -1, 1, -1], [-1, -1, 2, -1]]
    assert torch.equal(stamps == 0, owners < 0)
    assert counts.tolist() == [3, 3]
    for row in (0, 1):
        assert set(free_slots[row, :3].tolist()) == set(
            torch.where(owners[row] < 0)[0].tolist()
        )


@pytest.mark.skipif(
    not (interpreter or on_gpu), reason="requires Triton interpreter or CUDA"
)
def test_kth_score_ema():
    scores = ints([[3, 7, 6, 0], [4, 9, 7, 3], [99, 2, 9, 8]]).float()
    top = ints([[1, 2], [0, -1], [0, 2]])
    ema = torch.full((4,), float("inf"), device=device)
    last_exact = torch.full_like(ema, float("inf"))
    args = (
        scores,
        top,
        ints([4, 1, 4]),
        ints([2, 1, 3]),
        ints([2]),
        ema,
        0,
        4,
        2,
        2,
        4,
        0.5,
        2,
        last_exact,
    )
    echo._observe[(3,)](*args)
    assert ema.tolist() == [float("inf"), float("inf"), 6, float("inf")]
    torch.testing.assert_close(last_exact, ema)
    scores[0, 2] = 4
    echo._observe[(3,)](*args)
    assert ema[2].item() == 5
    assert last_exact[2].item() == 4
    scores[0, 2] = 7
    echo._observe[(3,)](*args)
    assert ema[2].item() == 6
    assert last_exact.tolist() == [float("inf"), float("inf"), 7, float("inf")]
    # Incomplete or non-finite next observations leave both predictors intact.
    scores[0, 2] = -float("inf")
    echo._observe[(3,)](*args)
    assert (ema[2].item(), last_exact[2].item()) == (6, 7)


@pytest.mark.skipif(
    not (interpreter or on_gpu), reason="requires Triton interpreter or CUDA"
)
@pytest.mark.parametrize("need", [0, 7, 56, 312, 740])
def test_lowest_priority_slots_across_blocks(need):
    # Partial final block, free slots, ties at the cutoff and protected hits.
    n = 777
    slot = torch.arange(n, device=device, dtype=torch.int32)
    free = slot % 23 == 0
    epoch = ints([300]).long()
    stamps = (1 + slot * 37 % 299).long()
    stamps[free] = 0
    stamps[(slot % 79 == 1) & ~free] = epoch.item()
    before = stamps.clone()
    ages = (epoch - stamps).clamp(max=254)
    eligible = ~free & (stamps != epoch.item())
    free_slots = torch.where(free)[0]
    count = ints([free_slots.numel()])
    indices = torch.full_like(slot, -1)
    plan = ints([need] + [0] * 8)
    hist = ints([0] * 256)
    echo._histogram[(2,)](stamps, epoch, count, plan, hist, n, 256)
    echo._cutoff[(1,)](plan, hist, count)
    echo._candidates[(2,)](stamps, epoch, indices, plan, n, 256)
    take = min(need, free_slots.numel())
    assert count.item() == free_slots.numel() - take
    if take:
        assert plan[6].item() == count.item()
    assert plan[5].item() == take
    victims = need - take
    if victims == 0:
        assert not hist.any()
    chosen = indices[:victims].long()
    assert chosen.unique().numel() == victims
    assert eligible[chosen].all()
    assert (indices[victims:] == -1).all()
    expected = ages[eligible].sort(descending=True).values[:victims]
    torch.testing.assert_close(ages[chosen].sort(descending=True).values, expected)
    torch.testing.assert_close(stamps, before)


@pytest.mark.skipif(
    not (interpreter or on_gpu), reason="requires Triton interpreter or CUDA"
)
@pytest.mark.parametrize("available_in_window", [0, 7, 300])
def test_clock_window_and_protected_spill(available_in_window):
    # The rotating window wraps and ends mid-block. Place eligible slots in
    # the last tiles of each range so both passes must traverse multiple strides.
    n, now, need = 5593, 100, 277
    window = 8 * need
    epoch = ints([now]).long()
    stamps = torch.full((n,), now, dtype=torch.int64, device=device)
    rotated = (now * 2053 + torch.arange(n, device=device)) % n
    stamps[rotated[window - available_in_window : window]] = 1
    stamps[rotated[-need:]] = 2
    plan, hist, free_count = ints([need] + [0] * 8), ints([0] * 256), ints([0])
    indices = ints([-1] * n)
    grid = (2,)
    echo._histogram[grid](stamps, epoch, free_count, plan, hist, n, 256)
    assert hist[:255].sum().item() == available_in_window
    echo._cutoff[(1,)](plan, hist, free_count)
    echo._candidates[grid](stamps, epoch, indices, plan, n, 256)
    chosen = indices[:need].long()
    assert chosen.unique().numel() == need
    assert (chosen >= 0).all() and (indices[need:] == -1).all()
    assert (stamps[chosen] == 1).sum().item() == min(need, available_in_window)
    assert (stamps[chosen] == 2).sum().item() == max(0, need - available_in_window)


@pytest.mark.skipif(
    not (interpreter or on_gpu), reason="requires Triton interpreter or CUDA"
)
@pytest.mark.parametrize("blocks", [16, 32, 64])
def test_eviction_grid_covers_large_window(blocks):
    # Larger than 64 tiles, including a partial final tile and cutoff ties.
    n, now, need = 18_401, 400, 8192
    slot = torch.arange(n, device=device)
    stamps = 1 + slot % now
    epoch = ints([now]).long()
    plan, hist, count = ints([need] + [0] * 8), ints([0] * 256), ints([0])
    indices = torch.full((n,), -1, dtype=torch.int32, device=device)
    echo._histogram[(blocks,)](stamps, epoch, count, plan, hist, n, 256)
    echo._cutoff[(1,)](plan, hist, count)
    echo._candidates[(blocks,)](stamps, epoch, indices, plan, n, 256)
    ages = (now - stamps).clamp(max=254)
    expected = ages[ages > 0]
    torch.testing.assert_close(
        hist[:255].long(), torch.bincount(255 - expected, minlength=255)
    )
    chosen = indices[:need].long()
    assert (chosen >= 0).all() and chosen.unique().numel() == need
    assert (indices[need:] == -1).all()
    torch.testing.assert_close(
        ages[chosen].sort(descending=True).values, expected.topk(need).values
    )


@pytest.mark.skipif(
    not (interpreter or on_gpu), reason="requires Triton interpreter or CUDA"
)
def test_duplicate_misses_and_unused_predictions():
    # Requests alias Host IDs across rows and lookup blocks. Host 0 is resident,
    # 1 is staged, 2 is an unused prediction, and 3 needs a Host copy.
    reqs, lens = ints([1, 2, 1]), ints([4, 4, 4])
    hosts = ints([[-1] * 4, [0, 1, 2, 3], [3, 2, 1, 0]]).long()
    top = ints([[0, 1, 3, 1, 3, -1], [0, 2, 3, 0, 2, 4], [0, 1, 2, 3, 0, 1]])
    reverse = ints([3, -3, -4, -1])
    priority = ints([0, 0, 0, 9]).long()
    backing = ints([[-99] * 8] * 3)
    result = backing[:, 1:7]
    capacity = 2 * top.shape[1]  # the padded third row has no workspace
    misses = ints([[-99] * 3] * capacity)
    plan = ints([0] * 10)
    echo._lookup[(3, 3)](
        reqs,
        lens,
        top,
        hosts,
        reverse,
        priority,
        ints([27]).long(),
        ints([-2, -1, -1]),
        ints([0, 64, 128]),
        ints([2]),
        result,
        plan,
        misses,
        capacity,
        64,
        4,
        6,
        1,
        result.stride(0),
        6,
        2,
    )
    assert result.tolist() == [
        [67, -99, -99, -99, -99, -1],
        [-99, -99, 67, -99, -99, -1],
        [-1] * 6,
    ]
    assert (plan[0].item(), plan[9].item()) == (2, 6)
    assert sorted(misses[:2, :2].tolist()) == [[1, -3], [3, -1]]
    assert (misses[2:-6] == -99).all()
    assert priority[-1].item() == 27
    assert reverse.tolist() == [3, -2, -4, -2]
    # Publish the winning locations as the CUDA copy warp would. The winner
    # for a given Host ID can be in either row.
    for host, _, offset in misses[:2].tolist():
        slot = {1: 0, 3: 1}[host]
        reverse[host] = slot
        result[divmod(offset, result.stride(0))] = 64 + slot
    echo._discard_prefetch[(1, 1)](ints([1, 2, -1, -1]), ints([2]), reverse, 4, 4)
    echo._resolve_duplicates[(1,)](result, reverse, plan, misses, capacity, 64, 2)
    assert reverse.tolist() == [3, 0, -1, 1]
    assert result.tolist() == [
        [67, 64, 65, 64, 65, -1],
        [65, 64, 67, 65, 64, -1],
        [-1] * 6,
    ]
    assert (backing[:, [0, 7]] == -99).all()


@pytest.mark.skipif(not (interpreter or on_gpu), reason="requires Triton or CUDA")
@pytest.mark.parametrize("num_hosts", [1, 513, 1024])
def test_full_miss_workspace(num_hosts):
    # All 2 x 512 references miss. The unique and duplicate lists must fit
    # exactly, including blocks containing only winners or only duplicates.
    k = 512
    capacity = 2 * k
    ids = torch.arange(capacity, device=device).reshape(2, k) % num_hosts
    hosts = torch.cat((torch.full_like(ids[:1], -1), ids))
    top = ints(range(k)).repeat(2, 1)
    records = ints([[-99] * 3] * capacity)
    plan = ints([0] * 10)
    echo._lookup[(2, k // 128)](
        ints([1, 2]),
        ints([k, k]),
        top,
        hosts,
        ints([-1] * num_hosts),
        torch.zeros(num_hosts, dtype=torch.int64, device=device),
        ints([1]).long(),
        ints([-2, -1, -1]),
        ints([0, 64, 128]),
        ints([2]),
        torch.empty_like(top),
        plan,
        records,
        capacity,
        64,
        k,
        k,
        1,
        k,
        k,
        128,
    )
    assert (plan[0].item(), plan[9].item()) == (num_hosts, capacity - num_hosts)
    assert records[:num_hosts, 0].unique().numel() == num_hosts
    assert (records[:num_hosts, 1] == -1).all()
    assert (records[num_hosts:, 1] == -99).all()
    by_offset = records[records[:, 2].argsort()]
    assert torch.equal(by_offset[:, 2], torch.arange(capacity, device=device))
    assert torch.equal(by_offset[:, 0], ids.flatten())


@pytest.mark.skipif(
    not (interpreter or on_gpu), reason="requires Triton interpreter or CUDA"
)
def test_c4_maps_only_completed_groups():
    reqs, lens = ints([2, 3, 0, 1, 4]), ints([8, 6, 4, 12, 0])
    writes = ints([[0, 0], [64, 65], [128, 129], [192, 193], [256, 257]]).long()
    mapping = ints([0] * 8).long()
    latest = ints([-2, 1, -1, 0, -1])
    echo._map_c4_write[(2,)](
        reqs,
        lens,
        ints([19, 5, 3, 11, 0]).long(),
        writes,
        mapping,
        latest,
        5,
        2,
        4,
        4,
    )
    assert mapping.tolist() == [0, 0, 64, 0, 128, 0, 0, 0]
    assert latest.tolist() == [-2, 2, 1, 0, -1]


@pytest.mark.skipif(
    interpreter or not on_gpu or torch.cuda.get_device_capability() != (9, 0),
    reason="requires Hopper",
)
@pytest.mark.parametrize("empty", [False, True])
def test_sm90_nonblocking_score_ring(empty):
    from sglang.kernels.jit.utils import load_jit

    module = load_jit(
        "test_echo_score_ring",
        cuda_files=[
            str(Path(__file__).resolve().with_name("echo_score_ring_test.cuh"))
        ],
        extra_include_paths=[str(path.parents[2] / "jit/csrc")],
        cuda_wrappers=[("run", "sglang::echo::test::launch")],
    )
    decisions = torch.full((7, 128), -1, dtype=torch.int32, device=device)
    pages = ints([-1] * 6)
    scores = torch.full((5, 64), -1, dtype=torch.int32, device=device)
    module.run(ints([0, 64]), decisions, pages, scores, empty)
    if empty:
        assert pages.tolist() == [-1] * 5 + [0]
        return
    # All four math warps saw the same status for each attempt.
    assert torch.equal(
        decisions, ints([1, 1, 1, 1, 0, 2, 1])[:, None].expand_as(decisions)
    )
    expected = ints([0, 64, 128, 192, 384])
    assert pages.tolist() == expected.tolist() + [5]
    assert torch.equal(scores, expected[:, None] + torch.arange(64, device=device))


@pytest.mark.parametrize(
    ("c4", "threshold", "sm90_heads"),
    [
        (False, "max_ema_last", None),
        (True, "ema", None),
        (True, "max_ema_last", None),
        (True, "ema", 32),
        (True, "max_ema_last", 64),
    ],
)
@pytest.mark.skipif(
    interpreter or not on_gpu, reason="requires NVIDIA SM89+ and mapped host memory"
)
def test_fused_index_and_graph_recall(c4, threshold, sm90_heads):
    if sm90_heads and torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("SM90 DeepGEMM comparison requires Hopper")
    torch.manual_seed(9)
    n, k, heads, width = 16384, 16, sm90_heads or 16, 32
    capacity = 2 * k
    # Both requests share the physical tail, with different logical host spans.
    host_map = torch.full((3, n), -1, dtype=torch.int64, device=device)
    host_map[1:] = torch.arange(2 * n, device=device).view(2, n)
    page_bytes = ((64 * 584 + 575) // 576) * 576
    if c4:
        src = torch.empty((2 * n // 64, page_bytes), dtype=torch.uint8, pin_memory=True)
        dst = torch.zeros((4, page_bytes), dtype=torch.uint8, device=device)
    else:
        src = torch.empty((2 * n, width), dtype=torch.uint8, pin_memory=True)
        dst = torch.zeros((128, width), dtype=torch.uint8, device=device)
    src.random_(0, 256)
    device_layers = [dst, torch.zeros_like(dst)] if c4 else [dst]
    c = SimpleNamespace(
        token_to_kv_pool_allocator=SimpleNamespace(
            hisparse_attn_allocator=SimpleNamespace(
                page_size=64 if c4 else 1,
                available_size=lambda: 63 + capacity,
                reserve_tail=lambda _: 64,
            )
        ),
        is_m3_hisparse=False,
        device=device,
        page_size=1,
        top_k=k,
        is_dsv4_hisparse=c4,
        req_to_host_pool=host_map,
        num_real_reqs=ints([2]),
        mem_pool_device=SimpleNamespace(
            kv_buffer=device_layers,
            layer_num=len(device_layers),
            bytes_per_page_padded=page_bytes,
        ),
        mem_pool_host=SimpleNamespace(kv_buffer=[src] * len(device_layers), size=2 * n),
        item_size_bytes=584 if c4 else width,
        req_to_device_buffer=ints([[0], [1], [2]]),
        top_k_device_locs_buffer=ints([[-1] * k] * 3),
    )
    if c4:
        # The test pool reserves a full C4 page, twice the exact working set.
        capacity, c.page_size = 64, 64
        c.req_to_device_buffer = torch.arange(64, 256, device=device).view(3, 64)
    cache = echo.EchoCache(
        c,
        capacity,
        2,
        0.5,
        prefetch_enabled=True,
        transfer_stats=c4,
        c4_threshold=threshold,
    )
    assert (cache.last_exact is not None) == (c4 and threshold == "max_ema_last")
    stage_width = 64 if c4 else k
    assert cache.stage_width == stage_width
    q = torch.randn((2, heads, 128), device=device).to(torch.float8_e4m3fn)
    keys = torch.randn((2 * n, 128), device=device).to(torch.float8_e4m3fn)
    weights = torch.randn((2, heads), device=device)
    scales = torch.rand((2 * n,), device=device) + 0.5
    packed = torch.cat(
        (
            keys.view(torch.uint8).view(-1, 64 * 128),
            scales.view(torch.uint8).view(-1, 64 * 4),
        ),
        dim=1,
    ).view(-1, 64, 1, 132)
    pages = torch.randperm(2 * n // 64, device=device).int().view(2, -1)
    reqs, lens = ints([1, 2]), ints([n, n])

    if sm90_heads:
        import deep_gemm

        # Exercise strided TMA descriptors, including a padded page pitch.
        backing = torch.empty(
            (packed.shape[0], 64 * 132 + 256), device=device, dtype=packed.dtype
        )
        packed = backing[:, : 64 * 132].view_as(packed).copy_(packed)
        weights = torch.nn.functional.pad(weights, (0, 8))[:, :heads]
        # One schedule stresses ring wrap and row transitions, the other
        # exercises cross-CTA slot contention and native SM assignment.
        num_sms = 1 if sm90_heads == 32 else deep_gemm.get_num_sms()
        full_schedule = deep_gemm.get_paged_mqa_logits_metadata(
            lens[:, None], 64, num_sms
        )
        native = deep_gemm.fp8_paged_mqa_logits(
            q[:, None],
            packed,
            weights,
            lens[:, None],
            pages,
            deep_gemm.get_paged_mqa_logits_metadata(
                lens[:, None], 64, deep_gemm.get_num_sms()
            ),
            n,
            False,
        )

    def score(chunk=slice(None), logical_width=n):
        row_q, row_lens = q[chunk], lens[chunk]
        schedule = None
        if sm90_heads:
            row_q, row_lens = row_q[:, None], row_lens[:, None]
            schedule = (
                full_schedule
                if chunk == slice(None)
                else deep_gemm.get_paged_mqa_logits_metadata(row_lens, 64, num_sms)
            )
        return cache.scores(
            0,
            row_q,
            packed,
            weights[chunk],
            row_lens,
            pages[chunk],
            reqs[chunk],
            logical_width,
            offset=chunk.start or 0,
            sm90_schedule=schedule,
        )

    def payload(t, ids):
        if not c4:
            return t[ids]
        pg, off = ids // 64, ids % 64
        value = off[..., None] * 576 + torch.arange(576)
        scale = 64 * 576 + off[..., None] * 8 + torch.arange(8)
        return t[pg[..., None], torch.cat((value, scale), -1)]

    cache.latest[1:] = -1
    if sm90_heads:
        # Seed real staging records: row 0 is already full and row 1 has one
        # ticket left when the same scoring graph is entered. With one CTA
        # this crosses rows; with the native SM count CTAs race for the ticket.
        cache.kth_scores.fill_(-1e9)
        # A single valid page per launch guarantees a free score slot. The
        # second row has exactly one fewer backed candidate than staging slots.
        lens.copy_(ints([stage_width, stage_width - 1]))
        score(slice(0, 1))
        score(slice(1, 2))
        lens.fill_(n)
        assert cache.stage_counts.tolist() == [stage_width, stage_width - 1]
        staged = cache.stage_hosts.view(2, stage_width)
        before = staged.clone()
        budget_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(budget_graph):
            bypass_logits = score()
        # Second replay starts with both rows full. Poison the graph output
        # on each replay to catch a bypass that also skips the logits stores.
        for _ in range(2):
            bypass_logits.fill_(float("nan"))
            budget_graph.replay()
            assert torch.equal(bypass_logits, native)
            assert cache.stage_counts.tolist() == [stage_width, stage_width]
            assert torch.equal(staged[0], before[0])
            assert torch.equal(staged[1, :-1], before[1, :-1])
            assert staged[1].unique().numel() == stage_width
        from sglang.kernels.ops.attention.dsv4.topk import plan_topk_v2

        selected = torch.empty((2, k), dtype=torch.int32, device=device)
        cache.topk_v2(0, reqs, 0, bypass_logits, lens, selected, plan_topk_v2(lens))
        chosen = native.gather(1, selected.long())
        assert torch.equal(chosen.sort(descending=True).values, native.topk(k).values)
        ids = selected.cpu().long() + torch.arange(2)[:, None] * n
        useful = (ids[:, :, None] == staged.cpu()[:, None, :]).any(-1).sum().item()
        locs = cache.recall(0, reqs, lens, selected).cpu().long()
        torch.testing.assert_close(payload(dst.cpu(), locs), payload(src, ids))
        assert cache.transfer_counts[0].sum(0).tolist() == [
            2 * stage_width,
            2 * stage_width - useful,
            2 * k,
        ]
        assert not cache.stage_counts.any()
        for req in (1, 2):
            cache.release(req, host_map[req])
        cache.latest[1:] = -1
        cache.transfer_counts.zero_()

        # Only a few specific native logits clear the threshold. Mask the
        # highest position as unbacked and the other request as graph padding.
        best = native[0].topk(k + 1)
        cache.ema[0, 1] = best.values[-1]
        if cache.last_exact is not None:
            cache.last_exact[0, 1] = cache.ema[0, 1]
        cache.latest[1] = best.indices[0]
        cache.first_written[1] = best.indices[0]
        c.num_real_reqs.fill_(1)
        cache.kth_scores[:, 0, 2] = -1e9
        assert torch.equal(score(), native)
        expected = torch.nonzero(native[0] > best.values[-1]).flatten()
        expected = expected[expected != best.indices[0]]
        assert expected.numel() > 0
        used, padded = cache.stage_counts.tolist()
        assert 0 <= used <= expected.numel() and padded == 0
        staged = cache.stage_hosts[:used].long()
        assert staged.unique().numel() == used
        assert torch.isin(staged, expected).all()
        cache.recall(
            0, reqs, lens, torch.full((2, k), -1, device=device, dtype=torch.int32)
        )
        cache.transfer_counts.zero_()
        cache.kth_scores.fill_(float("inf"))
        cache.latest[1] = -1
        c.num_real_reqs.fill_(2)
    if cache.first_written is not None:
        # Every score clears the threshold. Of the 29 backed prefix entries,
        # k are resident and the others can be staged only once across passes.
        lens[0] = 64
        cache.first_written[1], cache.latest[1] = 29, 63
        selected = torch.full((2, k), -1, dtype=torch.int32, device=device)
        selected[0] = ints(range(k))
        cache.recall(0, reqs, lens, selected)
        resident = cache.reverse[0, :k].clone()
        cache.kth_scores.fill_(-1e9)
        for _ in range(2):
            score(slice(0, 1), 64)
            used = cache.stage_counts[0].item()
            assert used == 29 - k
            assert torch.equal(
                cache.stage_hosts[:used].sort().values, ints(range(k, 29))
            )
            assert torch.equal(cache.reverse[0, :k], resident)
        cache.recall(
            0, reqs, lens, torch.full((2, k), -1, device=device, dtype=torch.int32)
        )
        cache.transfer_counts.zero_()
        cache.release(1, host_map[1])
        cache.kth_scores.fill_(float("inf"))
        cache.latest[1] = -1
        lens.fill_(n)
    if cache.last_exact is not None:
        # Set the exact threshold to each row's maximum. Equality must skip
        # even with a very low EMA, while guaranteed recall still supplies K.
        first = score()
        cache.last_exact[0, 1:] = first.amax(dim=1)
        cache.ema.fill_(-1e9)
        gated = score()
        assert torch.equal(gated, first) and not cache.stage_counts.any()
        selected = gated.topk(k).indices.int()
        locs = cache.recall(0, reqs, lens, selected).cpu().long()
        ids = selected.cpu().long() + torch.arange(2)[:, None] * n
        torch.testing.assert_close(payload(dst.cpu(), locs), payload(src, ids))
        assert cache.transfer_counts[0].sum(0).tolist() == [0, 0, 2 * k]
        for row in (1, 2):
            cache.release(row, host_map[row])
        cache.latest[1:] = -1
        cache.transfer_counts.zero_()
    cache.kth_scores.fill_(-1e9)
    logits = score()
    if sm90_heads:
        assert torch.equal(logits, native)
        assert torch.equal(logits.topk(k).indices, native.topk(k).indices)
    else:
        # Independent FP32 formulation of FP8 MQA on the paged keys.
        mapped = pages.long().unsqueeze(-1) * 64 + torch.arange(64, device=device)
        mapped = mapped.view(2, n)
        ref = (
            torch.bmm(keys.float()[mapped], q.float().transpose(1, 2)).relu()
            * weights.unsqueeze(1)
        ).sum(-1) * scales[mapped]
        torch.testing.assert_close(logits, ref, atol=0.002, rtol=0.0001)
    # The speculative transfer uses scratch only, even with a low threshold.
    assert (cache.owner == -1).all()
    assert all(0 <= used <= stage_width for used in cache.stage_counts.tolist())
    assert (cache.reverse <= -3).sum().item() == cache.stage_counts.sum().item()
    if not sm90_heads:
        cache.prefetch_enabled = False
        assert torch.equal(score(), logits)
        cache.prefetch_enabled = True

    # A long row may have skipped pages. Give each row a fresh launch on one
    # fully backed page to deterministically fill staging for the copy oracle.
    lens.fill_(64)
    for row in range(2):
        score(slice(row, row + 1), 64)
    lens.fill_(n)
    assert cache.stage_counts.tolist() == [stage_width] * 2
    # Force the exact recall to use both sources in a single batch. Overwrite
    # the pinned fixture *after* prefetch to distinguish an HBM scratch hit
    # from an accidental second host read, then restore it for graph replay.
    staged = cache.stage_hosts.view(2, stage_width).cpu().long()
    local = staged - torch.arange(2)[:, None] * n
    missing = torch.stack(
        [torch.arange(n)[~torch.isin(torch.arange(n), ids)][: k // 2] for ids in local]
    )
    positions = torch.cat((local[:, : k // 2], missing), dim=1)
    # Two references to one staged KV and two to one Host KV in each row.
    positions[:, 1] = positions[:, 0]
    positions[:, -1] = positions[:, -2]
    host_ids = positions + torch.arange(2)[:, None] * n
    expected = payload(src, host_ids).clone()
    src.bitwise_xor_(255)
    locations = cache.recall(
        0, reqs, lens, positions.to(device=device, dtype=torch.int32)
    )
    actual = payload(dst.cpu(), locations.cpu().long())
    assert cache.plan[9].item() == 4
    torch.testing.assert_close(actual[:, : k // 2], expected[:, : k // 2])
    torch.testing.assert_close(
        actual[:, k // 2 :], expected[:, k // 2 :].bitwise_xor(255)
    )
    if c4:
        assert cache.transfer_counts[0].sum(0).tolist() == [
            2 * stage_width,
            2 * stage_width - (k - 2),
            2 * (k - 2),
        ]
    src.bitwise_xor_(255)
    assert (cache.reverse >= -1).all()
    assert (cache.owner >= 0).sum().item() == 2 * (k - 2)
    # Re-admit both fixtures with the restored host payload.
    for row in (1, 2):
        cache.release(row, host_map[row])
    cache.latest[1:] = -1
    selected = logits.topk(k).indices.int()
    cache.observe(0, logits, selected, lens, reqs)
    cache.recall(0, reqs, lens, selected)
    assert (cache.reverse >= -1).all()
    assert torch.equal(cache.priority == 0, cache.owner < 0)
    assert cache.free_count[0].item() == capacity - cache.owner[0].ge(0).sum().item()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual_scores = score()
        cache.observe(0, actual_scores, selected, lens, reqs)
        locations = cache.recall(0, reqs, lens, selected)

    if c4:
        cache.transfer_counts.zero_()
        graph.replay()  # previously selected rows are still resident
        p, w, m = cache.transfer_counts[0].sum(0).tolist()
        assert m == 0 and p == w

    for positions in (
        torch.arange(k),
        torch.arange(n - k, n),
        n // 2 + torch.arange(k) // 2,
    ):
        selected.copy_(positions.expand(2, -1))
        graph.replay()
        torch.testing.assert_close(actual_scores, logits)
        slots = locations.cpu().long()
        ids = selected.cpu().long() + torch.arange(2)[:, None] * n
        assert torch.all((slots >= 64) & (slots < 64 + capacity))

        torch.testing.assert_close(payload(dst.cpu(), slots), payload(src, ids))

    # Finish row 1 and reuse its host IDs with a new payload. Row 2 stays live.
    cache.release(1, host_map[1])
    assert torch.all(cache.reverse[0, :n] == -1)
    assert cache.kth_scores[:, 0, 1].isinf().all()
    torch.cuda.synchronize()
    src[: src.shape[0] // 2].bitwise_xor_(255)
    cache.latest[1] = -1
    graph.replay()
    torch.testing.assert_close(
        payload(dst.cpu(), locations.cpu().long()), payload(src, ids)
    )

    # C4 may score row chunks before the batch-wide recall. The second chunk
    # uses its own staging page even when the contexts have different lengths.
    cache.kth_scores.fill_(-1e9)
    lengths = [n, n // 2 + 3]
    lens.copy_(ints(lengths))
    for row, length in enumerate(lengths):
        chunk = slice(row, row + 1)
        scores = score(chunk, length)
        if sm90_heads:
            assert scores.shape == (1, length)
            assert scores.stride(0) == (length + 255) // 256 * 256
            assert torch.equal(scores[0], native[row, :length])
        torch.testing.assert_close(scores[0], logits[row, :length])
        selected[row].copy_(scores[0, :length].topk(k).indices)
    assert all(0 <= used <= stage_width for used in cache.stage_counts.tolist())
    locations = cache.recall(0, reqs, lens, selected)
    ids = selected.cpu().long() + torch.arange(2)[:, None] * n
    torch.testing.assert_close(
        payload(dst.cpu(), locations.cpu().long()), payload(src, ids)
    )
    assert (cache.reverse >= -1).all()

    if c4:
        first_layer = cache.transfer_counts[0].clone()
        assert not cache.transfer_counts[1].any()
        cache.recall(1, reqs, lens, selected)
        assert cache.transfer_counts[1].sum(0).tolist() == [0, 0, 2 * k]
        assert torch.equal(cache.transfer_counts[0], first_layer)


@pytest.mark.skipif(
    interpreter or not on_gpu or torch.cuda.get_device_capability() != (9, 0),
    reason="requires the native Hopper paged Top-k v2",
)
@pytest.mark.parametrize(
    "rows,width,keep_last", [(17, 8192, True), (4, 70016, False), (64, 70016, True)]
)
def test_sm90_topk_observes_exact_boundary(rows, width, keep_last):
    from sglang.kernels.ops.attention.dsv4.topk import (
        plan_topk_v2,
        topk_transform_paged_v2,
    )

    k, offset = 512, 3
    rng = torch.Generator(device=device).manual_seed(430)
    scores = torch.randn(rows, width, device=device, generator=rng)
    lens = ints([width - 3] * rows)
    reqs = torch.arange(
        1, rows + 1, device=device, dtype=torch.int64 if keep_last else torch.int32
    )
    pages = (
        torch.arange(width // 64, device=device, dtype=torch.int32)
        .repeat(rows, 1)
        .flip(1)
    )
    if width == 8192:
        # Force one FP16 histogram bin to contain these distinct FP32
        # candidates. Exercise ranked, all-selected, radix and overflow ties.
        for row, ties in enumerate((1, 9, 17, 47, 89, 191, 1408, 2700)):
            above = k - min(ties, 9)
            scores[row].fill_(-2)
            scores[row, :above] = 2
            scores[row, above : above + ties] = (
                1 + torch.arange(ties, device=device) * 2**-23
            )
        scores[0, k - 1] = 0.75  # Row 0 has exactly k - 1 higher scores.
        lens[8:12] = ints([0, k - 1, k, k + 1])
        scores[12].fill_(float("inf"))
        scores[13].fill_(-float("inf"))
        reqs[14] = 0
        lens[15] = k
        scores[15].fill_(float("nan"))
    else:
        # Mixed register, streaming and cluster work. A nonzero offset and
        # an otherwise valid final row reproduce row-chunk/graph padding.
        lens[1:3] = ints([15001, 18001])
    # Distinct scores give this row a unique set of raw positions.
    scores[-1] = torch.randperm(width, device=device, generator=rng) / width
    plan = plan_topk_v2(lens, static_threshold=32768)
    raw_storage = torch.full(
        (offset + rows + 1, k), -2, dtype=torch.int32, device=device
    )
    raw = raw_storage[offset : offset + rows]
    native_raw, native_mapped = torch.empty_like(raw), torch.empty_like(raw)
    cache = echo.EchoCache.__new__(echo.EchoCache)
    cache.alpha = 0.3
    cache.ema = torch.full((2, rows + 1), float("inf"), device=device)
    if width == 8192:
        cache.ema[1, 1] = 0.25  # Row 0 uses request slot 1.
    cache.last_exact = torch.full_like(cache.ema, -99) if keep_last else None
    cache.c = SimpleNamespace(num_real_reqs=ints([offset + rows - 1]))
    reference = echo.EchoCache.__new__(echo.EchoCache)
    reference.__dict__.update(cache.__dict__)
    reference.ema = cache.ema.clone()
    reference.last_exact = cache.last_exact.clone() if keep_last else None

    def run():
        cache.topk_v2(1, reqs, offset, scores, lens, raw, plan)
        # Compare against the actual emitted set, including backend tie choices.
        reference.observe(1, scores, raw, lens, reqs, offset)

    run()  # JIT before capture
    if width == 8192:
        # fmaf(0.7f, 0.75f, 0.3f * 0.25f) is 0x3f19999a.
        # Fusing the prior term, or rounding both products, gives 0x3f199999.
        for state in (cache, reference):
            assert state.ema[1, 1].view(torch.int32).item() == 0x3F19999A
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for delta in (0.0, -0.125):
        scores.add_(delta)
        raw.fill_(-2)
        graph.replay()
        assert torch.equal(cache.ema.view(torch.int32), reference.ema.view(torch.int32))
        if keep_last:
            torch.testing.assert_close(
                cache.last_exact, reference.last_exact, atol=0, rtol=0
            )
        topk_transform_paged_v2(
            scores, lens, pages, native_mapped, 64, plan, native_raw
        )
        valid = torch.arange(k, device=device) < lens[:, None]
        assert torch.where(valid, (raw >= 0) & (raw < lens[:, None]), raw == -1).all()
        assert (raw_storage[:offset] == -2).all()
        assert (raw_storage[offset + rows :] == -2).all()
        assert torch.equal(raw[-1].sort().values, native_raw[-1].sort().values)
        pos = native_raw.long().clamp_min(0)
        expected_mapped = torch.where(
            valid, pages.gather(1, pos // 64) * 64 + pos % 64, -1
        )
        assert torch.equal(native_mapped, expected_mapped)

        def selected_values(indices):
            values = scores.gather(1, indices.long().clamp_min(0))
            return values.masked_fill(indices < 0, -float("inf")).sort().values

        torch.testing.assert_close(
            selected_values(raw),
            selected_values(native_raw),
            atol=0,
            rtol=0,
            equal_nan=True,
        )


@pytest.mark.skipif(
    interpreter or not on_gpu or torch.cuda.get_device_capability() != (9, 0),
    reason="requires Hopper and pinned Host memory",
)
@pytest.mark.parametrize("prefetch", [False, True])
def test_glm53_indexshare_graph(prefetch):
    # One full layer, one follower with different KV, and a graph padding row.
    # The last valid score is the first token in a partial page.
    k, n, padded, width = 2048, 4097, 4160, 512 + 4 * 4 + 64 * 2
    capacity = 2 * k
    hosts = torch.full((2, padded), -1, device=device, dtype=torch.int64)
    hosts[1, : n - 1] = torch.arange(n - 1, device=device)
    src = torch.empty((2, padded, 1, width), dtype=torch.uint8, pin_memory=True)
    src.random_(0, 256)
    dst = torch.zeros((2, capacity + 128, 1, width), dtype=torch.uint8, device=device)
    physical = SimpleNamespace(page_size=64, reserve_tail=lambda _: 128)
    c = SimpleNamespace(
        token_to_kv_pool_allocator=SimpleNamespace(hisparse_attn_allocator=physical),
        is_m3_hisparse=False,
        is_dsv4_hisparse=False,
        device=device,
        page_size=64,
        top_k=k,
        req_to_host_pool=hosts,
        num_real_reqs=ints([1]),
        mem_pool_device=SimpleNamespace(kv_buffer=dst, layer_num=2),
        mem_pool_host=SimpleNamespace(kv_buffer=src, size=padded),
        item_size_bytes=width,
        req_to_device_buffer=ints([[0], [64]]),
        top_k_device_locs_buffer=ints([[-1] * k] * 2),
    )
    cache = echo.EchoCache(c, capacity, 2, 0.5, prefetch_enabled=prefetch)
    assert cache.first_written is None and cache.stage_width == (k if prefetch else 0)
    reqs, lens = ints([1, 0]), ints([n, 1])
    q = torch.ones((2, 32, 128), device=device).to(torch.float8_e4m3fn)
    weights = torch.ones((2, 32), device=device)
    keys = torch.ones((padded, 128), device=device).to(q.dtype)
    scales = torch.arange(padded, device=device, dtype=torch.float32) / 4096
    packed = torch.cat(
        (
            keys.view(torch.uint8).view(-1, 64 * 128),
            scales.view(torch.uint8).view(-1, 64 * 4),
        ),
        dim=1,
    ).view(-1, 64, 1, 132)
    pages = torch.arange(padded // 64, device=device, dtype=torch.int32).repeat(2, 1)
    expected = torch.arange(n - 1, n - 1 - k, -1)

    def step():
        scores = cache.scores(0, q, packed, weights, lens, pages, reqs, n)
        positions = scores.topk(k).indices.int()
        staged = cache.stage_counts.clone()
        first = cache.recall(0, reqs, lens, positions).clone()
        copies = cache.plan[0].clone()
        useful = (cache.misses[: k - 1, 1] <= -3).sum()
        second = cache.recall(1, reqs, lens, positions).clone()
        return scores, positions, staged, first, copies, useful, second

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()  # JIT with an unadmitted row
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        scores, positions, staged, first, copies, useful, second = step()
    for iteration in range(2):
        # Fresh data in reused Host slots must replace both layers' old KV.
        if iteration:
            src.bitwise_xor_(255)
        dst[:, 64].copy_(src[:, n - 1])
        cache.latest[1] = n - 1
        cache.ema[0, 1] = 3900
        graph.replay()
        assert torch.equal(scores[0].cpu(), torch.arange(n).float())
        assert torch.equal(positions[0].cpu(), expected)
        assert staged.tolist() == ([195, 0] if prefetch else [0, 0])
        assert useful.item() == staged[0].item() and copies.item() == k - 1
        for layer, locs in enumerate((first, second)):
            assert locs[0, 0].item() == 64 and (locs[1] == -1).all()
            assert torch.equal(dst[layer, locs[0].long()].cpu(), src[layer, expected])
        graph.replay()
        assert not staged.any() and copies.item() == 0 and not cache.stage_counts.any()
        cache.release(1, hosts[1, : n - 1])
        assert (cache.reverse == -1).all() and (cache.free_count == capacity).all()
        assert torch.isinf(cache.ema[:, 1]).all() and cache.latest[1].item() == -2


@pytest.mark.skipif(not (interpreter or on_gpu), reason="requires Triton or CUDA")
def test_c4_private_window_lookup():
    # Two active rows and a graph padding row. Pre-admission Host IDs are
    # resident so the returned slots distinguish the private and shared paths.
    reqs = ints([1, 2, 0])
    writes = torch.arange(192, device=device).long().view(3, 64)
    first, latest = ints([-1, -1, -1]), ints([-2, -1, -1])
    mapping = torch.zeros(3, dtype=torch.int64, device=device)
    hosts = torch.arange(256, device=device).repeat(3, 1)
    reverse = ints(range(256))
    output = torch.empty((3, 5), dtype=torch.int32, device=device)
    for pos in range(29, 165):
        positions = ints([pos, pos + 5, 0])
        echo._map_c4_write[(1,)](
            reqs,
            (positions + 1) * 4,
            ints([3, 7, 11]),
            writes,
            mapping,
            latest,
            3,
            64,
            4,
            4,
            first,
        )
        assert mapping.tolist() == [64 + pos % 64, 128 + (pos + 5) % 64, 0]
        if pos not in (29, 31, 64, 92, 93, 128, 157, 164):
            continue
        oldest = torch.maximum(first[reqs.long()], positions - 63)
        top = torch.stack([oldest - 1, oldest, positions, positions + 1, oldest], 1)
        plan = ints([0] * 10)
        echo._lookup[(3, 1)](
            reqs,
            positions + 1,
            top,
            hosts,
            reverse,
            reverse.long(),
            ints([1]).long(),
            latest,
            writes,
            ints([2]),
            output,
            plan,
            ints([[-1] * 3] * 10),
            10,
            512,
            256,
            5,
            64,
            5,
            5,
            8,
            first,
        )
        assert first.tolist() == [-1, 29, 34] and latest.tolist() == [-2, pos, pos + 5]
        for row, req in enumerate((1, 2)):
            lo = oldest[row].item()
            assert output[row].tolist() == [
                512 + lo - 1,
                req * 64 + lo % 64,
                req * 64 + positions[row].item() % 64,
                -1,
                req * 64 + lo % 64,
            ]
        assert (output[2] == -1).all() and plan[0].item() == 0
