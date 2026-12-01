"""ECHO decode kernel checks. See benchmark/echo/README.md for the commands."""

import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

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


@pytest.mark.skipif(
    not (interpreter or on_gpu), reason="requires Triton interpreter or CUDA"
)
def test_protect_age_and_release():
    # Two requests share the four slots. Request ID 0 is padding. Request 2's
    # position 1 is the newest, unbacked token in its private write page.
    owner = ints([0, 2, 1, -1])
    reverse = ints([0, 2, 1, -1])
    ages = ints([22, 1, 97, -1])
    free = owner < 0
    plan = ints([0] * 6)
    latest = ints([-1, -1, 1])
    writes = ints([0, 44, 45])
    hosts = ints([[-1, -1], [0, 1], [2, 3]]).long()
    reqs = ints([1, 2, 0])
    lens = ints([2, 2, 2])
    top = ints([[0, -1], [0, 1], [0, 1]])
    output = torch.empty_like(top)
    args = (
        reqs,
        lens,
        top,
        hosts,
        reverse,
        ages,
        latest,
        writes,
        ints([2]),
        output,
        plan,
        64,
        2,
        2,
        1,
        2,
        2,
    )
    echo._lookup[(3, 1)](*args, True, 4)
    assert ages.tolist() == [255, 255, 97, -1]
    assert plan[0].item() == 0
    candidates = ints([-1] * 4)
    echo._candidates[(1,)](free, ages, candidates, plan, 4, 4)
    assert ages.tolist() == [254, 254, 96, -1]
    echo._lookup[(3, 1)](*args, False, 4)
    assert output.tolist() == [[64, -1], [65, 45], [-1, -1]]
    owners = torch.stack([owner, ints([1, -1, 2, 0])])
    rev = torch.stack([reverse, ints([3, 0, 2, -1])])
    priority = torch.stack([ages, ints([19, -1, 254, 88])])
    free = owners < 0
    echo._release[(1, 2)](hosts[1], rev, owners, free, priority, 2, 4, 4, 4)
    assert torch.equal(free, owners < 0)
    assert torch.all(priority[free] == -1)
    assert owners.tolist() == [[-1, 2, -1, -1], [-1, -1, 2, -1]]
    assert rev.tolist() == [[-1, -1, 1, -1], [-1, -1, 2, -1]]


@pytest.mark.skipif(
    not (interpreter or on_gpu), reason="requires Triton interpreter or CUDA"
)
def test_kth_score_ema():
    scores = ints([[3, 7, 6, 0], [4, 9, 7, 3], [99, 2, 9, 8]]).float()
    top = ints([[1, 2], [0, -1], [0, 2]])
    ema = torch.full((4,), float("inf"), device=device)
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
    )
    echo._observe[(3,)](*args)
    assert ema.tolist() == [float("inf"), float("inf"), 6, float("inf")]
    scores[0, 2] = 4
    echo._observe[(3,)](*args)
    assert ema[2].item() == 5


@pytest.mark.skipif(
    not (interpreter or on_gpu), reason="requires Triton interpreter or CUDA"
)
@pytest.mark.parametrize("need", [0, 7, 56, 312, 740])
def test_lowest_priority_slots_across_blocks(need):
    # Partial final block, free slots, ties at the cutoff and protected hits.
    n = 777
    slot = torch.arange(n, device=device, dtype=torch.int32)
    free = slot % 23 == 0
    priority = torch.where(free, -1, 1 + slot * 37 % 254)
    priority[(slot % 79 == 1) & ~free] = 255
    expected = priority[priority != 255].sort().values[:need]
    indices = torch.full_like(priority, -1)
    plan = ints([need, 0, 0, 0, 0, 0])
    hist = ints([0] * 256)
    echo._histogram[(4,)](free, priority, plan, hist, n, 256)
    echo._cutoff[(1,)](plan, hist)
    before = priority.clone()
    echo._candidates[(4,)](free, priority, indices, plan, n, 256)
    chosen = indices[:need]
    assert chosen.unique().numel() == need
    assert (indices[need:] == -1).all()
    torch.testing.assert_close(before[chosen.long()].sort().values, expected)
    torch.testing.assert_close(priority[~free], (before[~free] - 1).clamp_min(1))


@pytest.mark.skipif(
    not (interpreter or on_gpu), reason="requires Triton interpreter or CUDA"
)
def test_duplicate_misses_and_unused_predictions():
    # Host 0 is resident. Host 1 was prefetched correctly, host 2 is a false
    # positive, and host 3 must be fetched from host. Each miss occurs twice.
    reqs, lens = ints([1]), ints([4])
    hosts = ints([[-1] * 4, [0, 1, 2, 3]]).long()
    top = ints([[0, 1, 3, 1, 3, -1]])
    reverse = ints([3, -3, -4, -1])
    priority = ints([-1, -1, -1, 9])
    sources = torch.empty_like(top)
    plan = ints([0] * 6)
    echo._lookup[(1, 3)](
        reqs,
        lens,
        top,
        hosts,
        reverse,
        priority,
        ints([-2, -1]),
        ints([0, 64]),
        ints([1]),
        sources,
        plan,
        64,
        4,
        6,
        1,
        6,
        6,
        True,
        2,
    )
    assert sorted(sources.flatten().tolist()) == [-3, -2, -2, -2, -2, -1]
    assert plan[0].item() == 2
    assert priority[-1].item() == 255
    assert reverse.tolist() == [3, -2, -4, -2]
    # The copy kernel has promoted host 1 and filled host 3. Only host 2's
    # temporary mapping should be removed, even when scratch slots are reused.
    reverse[1] = 0
    reverse[3] = 1
    echo._discard_prefetch[(1, 1)](ints([1, 2, -1, -1]), ints([2]), reverse, 4, 4)
    assert reverse.tolist() == [3, 0, -1, 1]


@pytest.mark.parametrize("c4", [False, True])
@pytest.mark.skipif(
    interpreter or not on_gpu, reason="requires NVIDIA SM89+ and mapped host memory"
)
def test_fused_index_and_graph_recall(c4):
    torch.manual_seed(9)
    n, k, heads, width = 16384, 16, 16, 32
    capacity = 2 * k
    # Both requests share the physical tail, with different logical host spans.
    host_map = torch.full((3, n), -1, dtype=torch.int64, device=device)
    host_map[1:] = torch.arange(2 * n, device=device).view(2, n)
    page_bytes = ((64 * 584 + 575) // 576) * 576
    if c4:
        src = torch.empty((2 * n // 64, page_bytes), dtype=torch.uint8, pin_memory=True)
        dst = torch.zeros((2, page_bytes), dtype=torch.uint8, device=device)
    else:
        src = torch.empty((2 * n, width), dtype=torch.uint8, pin_memory=True)
        dst = torch.zeros((128, width), dtype=torch.uint8, device=device)
    src.random_(0, 256)
    c = SimpleNamespace(
        token_to_kv_pool_allocator=SimpleNamespace(
            hisparse_attn_allocator=SimpleNamespace(reserve_tail=lambda _: 64)
        ),
        is_m3_hisparse=False,
        device=device,
        page_size=1,
        top_k=k,
        is_dsv4_hisparse=c4,
        req_to_host_pool=host_map,
        num_real_reqs=ints([2]),
        mem_pool_device=SimpleNamespace(
            kv_buffer=[dst], layer_num=1, bytes_per_page_padded=page_bytes
        ),
        mem_pool_host=SimpleNamespace(kv_buffer=[src], size=2 * n),
        item_size_bytes=584 if c4 else width,
        req_to_device_buffer=ints([[0], [1], [2]]),
        top_k_device_locs_buffer=ints([[-1] * k] * 3),
    )
    if c4:
        # The test pool reserves a full C4 page, twice the exact working set.
        capacity, c.page_size = 64, 64
    cache = echo.EchoCache(c, capacity, 2, 0.5, 0.001)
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

    def payload(t, ids):
        if not c4:
            return t[ids]
        pg, off = ids // 64, ids % 64
        value = off[..., None] * 576 + torch.arange(576)
        scale = 64 * 576 + off[..., None] * 8 + torch.arange(8)
        return t[pg[..., None], torch.cat((value, scale), -1)]

    cache.latest[1:] = -1
    cache.ema.fill_(-1e9)
    logits = cache.scores(0, q, packed, weights, lens, pages, reqs, n)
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
    assert cache.budgets.tolist() == [int(n * cache.fraction)] * 2
    assert (cache.reverse <= -3).sum().item() == cache.budgets.sum().item()
    cache.fraction = 0.0
    control = cache.scores(0, q, packed, weights, lens, pages, reqs, n)
    assert torch.equal(control, logits)
    cache.fraction = 0.001
    # Force the exact recall to use both sources in a single batch. Overwrite
    # the pinned fixture *after* prefetch to distinguish an HBM scratch hit
    # from an accidental second host read, then restore it for graph replay.
    staged = cache.stage_hosts.view(2, cache.stage_width)[:, :k].cpu().long()
    local = staged - torch.arange(2)[:, None] * n
    missing = torch.stack(
        [torch.arange(n)[~torch.isin(torch.arange(n), ids)][: k // 2] for ids in local]
    )
    positions = torch.cat((local[:, : k // 2], missing), dim=1)
    host_ids = positions + torch.arange(2)[:, None] * n
    expected = payload(src, host_ids).clone()
    src.bitwise_xor_(255)
    locations = cache.recall(
        0, reqs, lens, positions.to(device=device, dtype=torch.int32)
    )
    actual = payload(dst.cpu(), locations.cpu().long())
    torch.testing.assert_close(actual[:, : k // 2], expected[:, : k // 2])
    torch.testing.assert_close(
        actual[:, k // 2 :], expected[:, k // 2 :].bitwise_xor(255)
    )
    src.bitwise_xor_(255)
    assert (cache.reverse >= -1).all()
    assert (cache.owner >= 0).sum().item() == 2 * k
    # Re-admit both fixtures with the restored host payload.
    for row in (1, 2):
        cache.release(row, host_map[row])
    cache.latest[1:] = -1
    selected = logits.topk(k).indices.int()
    cache.observe(0, logits, selected, lens, reqs)
    cache.recall(0, reqs, lens, selected)
    assert (cache.reverse >= -1).all()
    assert torch.equal(cache.free, cache.owner < 0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual_scores = cache.scores(0, q, packed, weights, lens, pages, reqs, n)
        cache.observe(0, actual_scores, selected, lens, reqs)
        locations = cache.recall(0, reqs, lens, selected)

    for positions in (torch.arange(k), torch.arange(n - k, n), torch.arange(k) // 2):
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
    assert cache.ema[0, 1].isinf()
    torch.cuda.synchronize()
    src[: src.shape[0] // 2].bitwise_xor_(255)
    cache.latest[1] = -1
    graph.replay()
    torch.testing.assert_close(
        payload(dst.cpu(), locations.cpu().long()), payload(src, ids)
    )

    # C4 may score row chunks before the batch-wide recall. The second chunk
    # must keep the first chunk's tickets and apply its own, shorter budget.
    cache.ema.fill_(-1e9)
    lengths = [n, n // 2 + 3]
    lens.copy_(ints(lengths))
    for row, length in enumerate(lengths):
        chunk = slice(row, row + 1)
        scores = cache.scores(
            0,
            q[chunk],
            packed,
            weights[chunk],
            lens[chunk],
            pages[chunk],
            reqs[chunk],
            n,
            offset=row,
        )
        torch.testing.assert_close(scores[0, :length], logits[row, :length])
        selected[row].copy_(scores[0, :length].topk(k).indices)
    assert cache.budgets.tolist() == [
        int(length * cache.fraction) for length in lengths
    ]
    locations = cache.recall(0, reqs, lens, selected)
    ids = selected.cpu().long() + torch.arange(2)[:, None] * n
    torch.testing.assert_close(
        payload(dst.cpu(), locations.cpu().long()), payload(src, ids)
    )
    assert (cache.reverse >= -1).all()
