"""Graph-capturable metadata passes for the layer-shared ECHO decode cache."""

import math

import torch
import triton
import triton.language as tl


# Priority 255 protects the current exact working set, 1 is the oldest
# resident class. Histogram bin 0 is reserved for free slots.
@triton.jit
def _histogram(free, priority, plan, hist, capacity: tl.constexpr, BLOCK: tl.constexpr):
    if tl.load(plan) > 0:
        slot = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        live = slot < capacity
        value = tl.load(priority + slot, live, other=255)
        bucket = tl.where(tl.load(free + slot, live, other=False), 0, value)
        counts = tl.histogram(bucket, 256)
        tl.atomic_add(hist + tl.arange(0, 256), counts, counts > 0, sem="relaxed")


@triton.jit
def _cutoff(plan, hist):
    # Select exactly the lowest-priority miss_count slots, ties in any order.
    bins = tl.arange(0, 256)
    counts = tl.load(hist + bins)
    prefix = tl.cumsum(counts, 0)
    need = tl.load(plan)
    cutoff = tl.min(tl.where(prefix >= need, bins, 256), 0)
    below = tl.sum(tl.where(bins < cutoff, counts, 0), 0)
    tl.store(plan + 1, cutoff)
    tl.store(plan + 2, below)


@triton.jit
def _candidates(
    free, priority, indices, plan, capacity: tl.constexpr, BLOCK: tl.constexpr
):
    slot = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = slot < capacity
    is_free = tl.load(free + slot, live, other=False)
    value = tl.load(priority + slot, live, other=255)
    need = tl.load(plan)
    if need > 0:
        cutoff = tl.load(plan + 1)
        bucket = tl.where(is_free, 0, value)
        for group in tl.static_range(2):
            if group == 0:
                member = live & (bucket < cutoff)
                start = 0
            else:
                member = live & (bucket == cutoff) & (bucket < 255)
                start = tl.load(plan + 2)
            count = tl.sum(member.to(tl.int32), 0)
            if count > 0:
                base = start + tl.atomic_add(plan + 3 + group, count, sem="relaxed")
                rank = base + tl.cumsum(member.to(tl.int32), 0) - 1
                tl.store(indices + rank, slot, member & (rank < need))
    tl.store(priority + slot, tl.maximum(value - 1, 1), live & ~is_free)


@triton.jit
def _lookup(
    reqs,
    lens,
    top,
    hosts,
    reverse,
    priority,
    latest,
    writes,
    real,
    output,
    plan,
    first: tl.constexpr,
    H: tl.constexpr,
    I: tl.constexpr,
    W: tl.constexpr,
    O: tl.constexpr,
    K: tl.constexpr,
    protect: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    req = tl.load(reqs + row)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    pos = tl.load(top + row * I + col, col < K, other=-1)
    valid = (row < tl.load(real)) & (req > 0) & (pos >= 0) & (pos < tl.load(lens + row))
    newest = tl.load(latest + req)
    valid = valid & (newest != -2)
    pending = valid & (pos == newest)
    host = tl.load(hosts + req.to(tl.int64) * H + pos, valid & ~pending, other=-1)
    if protect:
        # One occurrence of a missing host ID owns the copy, even across CTAs.
        # Preserve its source (-1 host, <= -3 prefetch scratch) in the output
        # workspace until the copy completes. -2 means no copy for this column.
        active = host >= 0
        slot = tl.atomic_add(reverse + host, 0, active, sem="relaxed")
        hit = active & (slot >= 0)
        tl.atomic_max(priority + slot, 255, hit, sem="relaxed")
        missing = active & (slot < 0)
        source = tl.atomic_xchg(reverse + host, -2, missing, sem="relaxed")
        winner = missing & (source != -2)
        tl.store(output + row * O + col, tl.where(winner, source, -2), col < K)
        count = tl.sum(winner.to(tl.int32), 0)
        if count > 0:
            tl.atomic_add(plan, count, sem="relaxed")
    else:
        slot = tl.load(reverse + host, host >= 0, other=-1)
        physical = tl.where(
            pending, tl.load(writes + req * W), tl.where(slot >= 0, slot + first, -1)
        )
        tl.store(output + row * O + col, physical, col < K)


@triton.jit
def _release(
    hosts,
    reverse,
    owner,
    free,
    priority,
    n,
    HOSTS: tl.constexpr,
    CAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    layer = tl.program_id(1)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    h = tl.load(hosts + i, i < n, other=-1)
    rev = reverse + layer.to(tl.int64) * HOSTS
    slot = tl.load(rev + h, h >= 0, other=-1)
    idx = layer.to(tl.int64) * CAP + slot
    tl.store(owner + idx, -1, slot >= 0)
    tl.store(free + idx, True, slot >= 0)
    tl.store(priority + idx, -1, slot >= 0)
    tl.store(rev + h, -1, h >= 0)


@triton.jit
def _discard_prefetch(
    host_ids, budgets, reverse, WIDTH: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(1)
    start = tl.program_id(0) * BLOCK
    used = tl.load(budgets + row)
    if start < used:
        col = start + tl.arange(0, BLOCK)
        stage = row * WIDTH + col
        host = tl.load(host_ids + stage, col < used, other=-1)
        slot = tl.load(reverse + host, host >= 0, other=-1)
        # A guaranteed recall has already promoted the selected predictions.
        tl.store(reverse + host, -1, (host >= 0) & (slot == -3 - stage))


@triton.jit
def _observe(
    logits,
    selected,
    lens,
    reqs,
    real,
    ema,
    offset,
    L: tl.constexpr,
    S: tl.constexpr,
    K: tl.constexpr,
    WIDTH: tl.constexpr,
    ALPHA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    req = tl.load(reqs + row)
    n = tl.load(lens + row)
    col = tl.arange(0, BLOCK)
    pos = tl.load(selected + row * S + col, col < K, other=-1)
    valid = (pos >= 0) & (pos < n) & (pos < WIDTH)
    values = tl.load(logits + row.to(tl.int64) * L + pos, valid, other=float("inf"))
    kth = tl.min(values, 0)
    prior = tl.load(ema + req)
    update = tl.where(prior == float("inf"), kth, ALPHA * prior + (1.0 - ALPHA) * kth)
    tl.store(
        ema + req,
        update,
        (req > 0)
        & (row + offset < tl.load(real))
        & (tl.sum(valid.to(tl.int32), 0) == K)
        & (kth < float("inf"))
        & (kth > -float("inf")),
    )


class EchoCache:
    def __init__(self, coordinator, capacity, max_batch, alpha, fraction):
        from sglang.kernels.jit.utils import load_jit

        c = coordinator
        allocator = c.token_to_kv_pool_allocator.hisparse_attn_allocator
        if (
            c.is_m3_hisparse
            or torch.version.hip
            or torch.device(c.device).type != "cuda"
        ):
            raise ValueError("ECHO requires CUDA DSA MLA or DeepSeek-V4 C4")
        if torch.cuda.get_device_capability(c.device) < (8, 9):
            raise ValueError("The ECHO FP8 indexer requires SM89 or newer")
        if not 0 <= alpha <= 1 or not 0 <= fraction <= 1:
            raise ValueError("echo_alpha and echo_prefetch_fraction must be in [0, 1]")
        if (
            type(capacity) is not int
            or capacity % c.page_size
            or capacity < max_batch * c.top_k
        ):
            raise ValueError(
                "echo_pool_size must be page aligned and cover max_running_requests * index_topk"
            )
        if c.item_size_bytes % 4:
            raise ValueError("ECHO requires word-aligned MLA cache records")
        if c.is_dsv4_hisparse and (c.page_size != 64 or c.item_size_bytes != 584):
            raise ValueError(
                "ECHO C4 requires the V4 64-slot page with 576 value and 8 scale bytes per token"
            )
        self.first = allocator.reserve_tail(capacity)
        self.capacity, self.alpha, self.fraction = capacity, alpha, fraction
        self.c = c
        layers = c.mem_pool_device.layer_num
        slots = c.req_to_host_pool.shape[0]
        opt = {"dtype": torch.int32, "device": c.device}
        self.owner = torch.full((layers, capacity), -1, **opt)
        self.free = torch.ones_like(self.owner, dtype=torch.bool)
        self.priority = torch.full_like(self.owner, -1)
        self.reverse = torch.full((layers, c.mem_pool_host.size), -1, **opt)
        # A layer finishes on the forward stream before the next uses the workspace.
        self.indices = torch.empty(capacity, **opt)
        # Miss count, cutoff, count below cutoff, two compaction cursors, allocation cursor.
        self.plan = torch.empty(6, **opt)
        self.hist = torch.empty(256, **opt)
        # -2 denotes an unadmitted row (also used by graph/autotune warmup);
        # -1 means every token is backed. Nonnegative is the write-page token.
        self.latest = torch.full((slots,), -2, **opt)
        self.stage_width = max(1, math.ceil(c.req_to_host_pool.shape[1] * fraction))
        stage_slots = max_batch * self.stage_width if fraction else 1
        if stage_slots >= 2**31 - 2:
            raise ValueError("ECHO prefetch workspace exceeds the int32 mapping range")
        self.budgets = torch.zeros(max_batch, **opt)
        self.stage_hosts = torch.empty((stage_slots,), **opt)
        if c.is_dsv4_hisparse:
            stage_bytes = (
                triton.cdiv(stage_slots, 64) * c.mem_pool_device.bytes_per_page_padded
            )
        else:
            stage_bytes = stage_slots * c.item_size_bytes
        self.stage_kv = torch.empty(stage_bytes, dtype=torch.uint8, device=c.device)
        self.prefetch_enabled = fraction > 0
        self.ema = torch.full(
            (layers, slots), float("inf"), device=c.device, dtype=torch.float32
        )
        layout = "true" if c.is_dsv4_hisparse else "false"
        self.module = load_jit(
            "echo_cache",
            layout,
            cuda_files=["kvcacheio/echo.cuh"],
            cuda_wrappers=[
                (name, f"sglang::echo::launch_{name}<{layout}>")
                for name in ("indexer", "recall")
            ],
        )

    def _args(self, layer):
        c = self.c
        return (
            self.reverse[layer],
            self.owner[layer],
            self.free[layer],
            self.priority[layer],
            self.indices,
            self.plan,
            self.stage_kv,
            self.stage_hosts,
            self.stage_width,
            c.req_to_host_pool,
            self.latest,
            c.num_real_reqs,
            c.mem_pool_host.kv_buffer[layer],
            c.mem_pool_device.kv_buffer[layer],
            self.first,
            c.item_size_bytes,
        )

    def scores(self, layer, q, keys, weights, lens, pages, reqs, width, offset=0):
        if (
            q.dtype != torch.float8_e4m3fn
            or q.shape[-1] != 128
            or q.shape[-2] % 8
            or q.stride(-2) != 128
            or q.stride(-1) != 1
            or keys.element_size() != 1
            or keys.shape[1:] != (64, 1, 132)
            or weights.dtype != torch.float32
            or weights.stride(-1) != 1
            or pages.dtype != torch.int32
            or pages.stride(-1) != 1
        ):
            raise ValueError(
                "ECHO decode expects packed 64-token FP8 index pages and FP32 head weights"
            )
        rows = lens.numel()
        if (
            q.shape[-2] != weights.shape[-1]
            or min(q.shape[0], weights.shape[0], reqs.numel(), pages.shape[0]) < rows
            or lens.stride(0) != 1
            or reqs.stride(0) != 1
        ):
            raise ValueError(
                "ECHO indexer batch metadata does not match the query rows"
            )
        logits = torch.empty((rows, width), dtype=torch.float32, device=q.device)
        if not rows or not width:
            return logits
        self.module.indexer(
            q,
            keys,
            weights,
            pages,
            reqs,
            lens,
            self.ema[layer],
            self.budgets,
            self.fraction,
            logits,
            offset,
            *self._args(layer),
        )
        return logits

    def observe(self, layer, logits, selected, lens, reqs, offset=0):
        if logits.shape[0]:
            k = selected.shape[1]
            _observe[(logits.shape[0],)](
                logits,
                selected,
                lens,
                reqs,
                self.c.num_real_reqs,
                self.ema[layer],
                offset,
                logits.stride(0),
                selected.stride(0),
                k,
                logits.shape[1],
                self.alpha,
                triton.next_power_of_2(k),
            )

    def recall(self, layer, reqs, lens, top):
        c = self.c
        rows, k = reqs.numel(), top.shape[-1]
        if (
            top.ndim != 2
            or top.dtype != torch.int32
            or top.stride(1) != 1
            or top.shape[0] < rows
            or lens.numel() < rows
            or reqs.stride(0) != 1
            or lens.stride(0) != 1
            or k != c.top_k
        ):
            raise ValueError(
                "ECHO requires single-step int32 raw Top-k token positions"
            )
        output = c.top_k_device_locs_buffer[:rows]
        if not rows:
            return output
        grid = (rows, triton.cdiv(k, 128))
        args = (
            reqs,
            lens,
            top,
            c.req_to_host_pool,
            self.reverse[layer],
            self.priority[layer],
            self.latest,
            c.req_to_device_buffer,
            c.num_real_reqs,
            output,
            self.plan,
            self.first,
            c.req_to_host_pool.stride(0),
            top.stride(0),
            c.req_to_device_buffer.stride(0),
            output.stride(0),
            k,
        )
        self.plan.zero_()
        self.hist.zero_()
        _lookup[grid](*args, True, 128)
        blocks = (triton.cdiv(self.capacity, 256),)
        _histogram[blocks](
            self.free[layer],
            self.priority[layer],
            self.plan,
            self.hist,
            self.capacity,
            256,
        )
        _cutoff[(1,)](self.plan, self.hist)
        _candidates[blocks](
            self.free[layer],
            self.priority[layer],
            self.indices,
            self.plan,
            self.capacity,
            256,
        )
        self.module.recall(reqs, lens, top, output, *self._args(layer))
        if self.prefetch_enabled:
            _discard_prefetch[
                (triton.cdiv(self.stage_width, 128), min(rows, self.budgets.numel()))
            ](
                self.stage_hosts,
                self.budgets,
                self.reverse[layer],
                self.stage_width,
                128,
            )
            self.budgets.zero_()
        _lookup[grid](*args, False, 128)
        return output

    def release(self, req, host_ids):
        if host_ids.numel():
            _release[(triton.cdiv(host_ids.numel(), 256), self.owner.shape[0])](
                host_ids,
                self.reverse,
                self.owner,
                self.free,
                self.priority,
                host_ids.numel(),
                self.reverse.shape[1],
                self.capacity,
                256,
            )
        self.latest[req] = -2
        self.ema[:, req] = float("inf")
