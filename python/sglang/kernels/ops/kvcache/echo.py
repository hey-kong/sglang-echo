"""Graph-capturable metadata passes for the layer-shared ECHO decode cache."""

from functools import cache
from pathlib import Path

import torch
import triton
import triton.language as tl


def summarize_c4_transfers(workers):
    # Sum counts before taking the ratio; DP workers can see different loads.
    p = sum(worker["p"] for worker in workers)
    w = sum(worker["w"] for worker in workers)
    m = sum(worker["m"] for worker in workers)
    return {
        "p": p,
        "w": w,
        "m": m,
        "wasted_kv_bytes": 584 * w,
        "wasted_kv_h2d_fraction": w / (m + w) if m + w else 0.0,
        "on_demand_host_records": m - (p - w),
    }


def summarize_c4_transfers_by_layer(workers):
    """Combine each worker's TP-reduced [C4 layer, (P, W, M)] counts."""
    per_layer = []
    for layer, contributions in enumerate(
        zip(*(worker["per_layer"] for worker in workers), strict=True)
    ):
        p, w, m = (sum(column) for column in zip(*contributions, strict=True))
        per_layer.append({"c4_layer_id": layer, "p": p, "w": w, "m": m})
    return {**summarize_c4_transfers(per_layer), "per_layer": per_layer}


@triton.jit
def _begin_step(epoch, plan, hist):
    # All layers share the plan/histogram on the ordered forward stream.
    i = tl.arange(0, 256)
    tl.store(hist + i, 0)
    tl.store(plan + i, 0, i < 10)
    tl.store(epoch, tl.load(epoch) + 1)


@triton.jit
def _bucket(priority, now, slot, live):
    # Lazy equivalent of decrementing each resident's priority every step.
    # Bucket 255 excludes current hits, free slots and padding from eviction.
    last = tl.load(priority + slot, live, other=0)
    age = tl.minimum(now - last, 254).to(tl.int32)
    return tl.where((last == 0) | (age == 0), 255, 255 - age)


@triton.jit
def _window_size(victims, capacity: tl.constexpr):
    return tl.minimum(capacity, tl.maximum(2048, victims * 8))


@triton.jit
def _rotated_slots(now, offset, capacity: tl.constexpr):
    start = ((now * 2053) % capacity).to(tl.int32)
    slot = start + offset
    return tl.where(slot >= capacity, slot - capacity, slot)


@triton.jit
def _histogram(
    priority, epoch, free_count, plan, hist, capacity: tl.constexpr, BLOCK: tl.constexpr
):
    victims = tl.load(plan) - tl.load(free_count)
    first = tl.program_id(0) * BLOCK
    stride = tl.num_programs(0) * BLOCK
    window = _window_size(victims, capacity)
    if (victims > 0) & (first < window):
        now = tl.load(epoch)
        counts = tl.full((256,), 0, tl.int32)
        base = first
        while base < window:
            offset = base + tl.arange(0, BLOCK)
            slot = _rotated_slots(now, offset, capacity)
            counts += tl.histogram(_bucket(priority, now, slot, offset < window), 256)
            base += stride
        tl.atomic_add(hist + tl.arange(0, 256), counts, counts > 0, sem="relaxed")


@triton.jit
def _cutoff(plan, hist, free_count, counters=None):
    need = tl.load(plan)
    if need > 0:
        if counters is not None:
            # One program per layer/step, including when prefetch is disabled.
            tl.store(counters + 2, tl.load(counters + 2) + need)
        available = tl.load(free_count)
        take = tl.minimum(need, available)
        tl.store(free_count, available - take)
        tl.store(plan + 5, take)
        tl.store(plan + 6, available - take)
        victims = need - take
        if victims > 0:
            bins = tl.arange(0, 256)
            counts = tl.where(bins < 255, tl.load(hist + bins), 0)
            sampled = tl.minimum(victims, tl.sum(counts, 0))
            prefix = tl.cumsum(counts, 0)
            cutoff = tl.min(tl.where(prefix >= sampled, bins, 256), 0)
            below = tl.sum(tl.where(bins < cutoff, counts, 0), 0)
            tl.store(plan + 1, cutoff)
            tl.store(plan + 2, below)
            tl.store(plan + 7, sampled)


@triton.jit
def _emit_victims(member, slot, indices, cursor, start, end):
    count = tl.sum(member.to(tl.int32), 0)
    if count > 0:
        base = start + tl.atomic_add(cursor, count, sem="relaxed")
        rank = base + tl.cumsum(member.to(tl.int32), 0) - 1
        tl.store(indices + rank, slot, member & (rank < end))


@triton.jit
def _candidates(
    priority, epoch, indices, plan, capacity: tl.constexpr, BLOCK: tl.constexpr
):
    victims = tl.load(plan) - tl.load(plan + 5)
    if victims > 0:
        now = tl.load(epoch)
        first = tl.program_id(0) * BLOCK
        stride = tl.num_programs(0) * BLOCK
        window = _window_size(victims, capacity)
        sampled = tl.load(plan + 7)
        cutoff = tl.load(plan + 1)
        below = tl.load(plan + 2)
        base = first
        while base < window:
            offset = base + tl.arange(0, BLOCK)
            slot = _rotated_slots(now, offset, capacity)
            bucket = _bucket(priority, now, slot, offset < window)
            _emit_victims(bucket < cutoff, slot, indices, plan + 3, 0, sampled)
            _emit_victims(
                (bucket == cutoff) & (bucket < 255),
                slot,
                indices,
                plan + 4,
                below,
                sampled,
            )
            base += stride
        # If every usable slot in the window is exhausted, cover its disjoint
        # complement. Even an adversarial pattern of protected hits must fit.
        if sampled < victims:
            base = window + first
            while base < capacity:
                offset = base + tl.arange(0, BLOCK)
                slot = _rotated_slots(now, offset, capacity)
                bucket = _bucket(priority, now, slot, offset < capacity)
                _emit_victims(bucket < 255, slot, indices, plan + 8, sampled, victims)
                base += stride


@triton.jit
def _lookup(
    reqs,
    lens,
    top,
    hosts,
    reverse,
    priority,
    epoch,
    latest,
    writes,
    real,
    output,
    plan,
    misses,
    CAP: tl.constexpr,
    first: tl.constexpr,
    H: tl.constexpr,
    I: tl.constexpr,
    W: tl.constexpr,
    O: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    first_written=None,
):
    row = tl.program_id(0)
    req = tl.load(reqs + row)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    pos = tl.load(top + row * I + col, col < K, other=-1)
    newest = tl.load(latest + req)
    valid = (
        (row < tl.load(real))
        & (req > 0)
        & (newest != -2)
        & (pos >= 0)
        & (pos < tl.load(lens + row))
    )
    if first_written is not None:
        oldest = tl.maximum(tl.load(first_written + req), newest - 63)
        pending = valid & (pos >= oldest) & (pos <= newest)
        # Each request owns one physically contiguous C4 page.
        private_slot = tl.load(writes + req * W) + (pos & 63)
    else:
        pending = valid & (pos == newest)
        private_slot = tl.load(writes + req * W)
    host = tl.load(hosts + req.to(tl.int64) * H + pos, valid & ~pending, other=-1)
    active = host >= 0
    slot = tl.atomic_add(reverse + host, 0, active, sem="relaxed")
    hit = active & (slot >= 0)
    tl.atomic_max(priority + slot, tl.load(epoch), hit, sem="relaxed")
    missing = active & (slot < 0)
    source = tl.atomic_xchg(reverse + host, -2, missing, sem="relaxed")
    # Include invalid backing IDs in the plan so the copy kernel reports the
    # same invariant violation as the ordinary guaranteed-recall path.
    winner = (missing & (source != -2)) | (valid & ~pending & ~active)
    duplicate = missing & (source == -2)
    # Each count is at most BLOCK. Pack them into one reduction so a block
    # of hits pays for just one collective, as in the original lookup.
    radix: tl.constexpr = 2 * BLOCK
    counts = tl.sum(tl.where(duplicate, radix, winner.to(tl.int32)), 0)
    out_offset = row * O + col
    count = counts % radix
    if count > 0:
        base = tl.atomic_add(plan, count, sem="relaxed")
        index = base + tl.cumsum(winner.to(tl.int32), 0) - 1
        record = misses + 3 * index.to(tl.int64)
        tl.store(record, host, winner)
        tl.store(record + 1, source, winner)
        tl.store(record + 2, out_offset, winner)
    # Duplicate references grow from the other end. Every selected position
    # contributes at most one record, so the two lists cannot overlap.
    duplicates = counts // radix
    if duplicates > 0:
        base = tl.atomic_add(plan + 9, duplicates, sem="relaxed")
        index = base + tl.cumsum(duplicate.to(tl.int32), 0) - 1
        record = misses + 3 * (CAP - 1 - index).to(tl.int64)
        tl.store(record, host, duplicate)
        tl.store(record + 2, out_offset, duplicate)
    physical = tl.where(hit, first + slot, -1)
    physical = tl.where(pending, private_slot, physical)
    tl.store(output + out_offset, physical, (col < K) & ~missing)


@triton.jit
def _resolve_duplicates(
    output,
    reverse,
    plan,
    misses,
    CAP: tl.constexpr,
    first: tl.constexpr,
    BLOCK: tl.constexpr,
):
    count = tl.load(plan + 9)
    base = tl.program_id(0) * BLOCK
    while base < count:
        i = base + tl.arange(0, BLOCK)
        record = misses + 3 * (CAP - 1 - i).to(tl.int64)
        host = tl.load(record, i < count, other=0)
        offset = tl.load(record + 2, i < count, other=0)
        slot = tl.load(reverse + host, i < count, other=0)
        tl.store(output + offset, first + slot, i < count)
        base += tl.num_programs(0) * BLOCK


@triton.jit
def _release(
    hosts,
    reverse,
    owner,
    free_slots,
    free_count,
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
    slot = tl.atomic_xchg(rev + h, -1, h >= 0, sem="relaxed")
    resident = (h >= 0) & (slot >= 0)
    base = layer.to(tl.int64) * CAP
    tl.store(owner + base + slot, -1, resident)
    tl.store(priority + base + slot, 0, resident)
    count = tl.sum(resident.to(tl.int32), 0)
    if count > 0:
        start = tl.atomic_add(free_count + layer, count, sem="relaxed")
        rank = start + tl.cumsum(resident.to(tl.int32), 0) - 1
        tl.store(free_slots + base + rank, slot, resident)


@triton.jit
def _map_c4_write(
    reqs,
    lens,
    locs,
    writes,
    mapping,
    latest,
    n,
    W: tl.constexpr,
    RATIO: tl.constexpr,
    BLOCK: tl.constexpr,
    first_written=None,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    req = tl.load(reqs + row, row < n, other=0)
    length = tl.load(lens + row, row < n, other=0)
    loc = tl.load(locs + row, row < n, other=-1)
    active = (row < n) & (req > 0) & (length > 0) & (length % RATIO == 0)
    pos = length // RATIO - 1
    slot = tl.load(writes + req * W, active, other=0)
    if first_written is not None:
        first_write = tl.load(latest + req, active, other=-1) == -1
        tl.store(first_written + req, pos, active & first_write)
        slot += pos & 63
    tl.store(mapping + (loc - (RATIO - 1)) // RATIO, slot, active)
    tl.store(latest + req, pos, active)


@triton.jit
def _discard_prefetch(
    host_ids,
    stage_counts,
    reverse,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    counters=None,
    RESET_ROW: tl.constexpr = False,
):
    row = tl.program_id(1)
    start = tl.program_id(0) * BLOCK
    used = tl.load(stage_counts + row)
    if start < used:
        col = start + tl.arange(0, BLOCK)
        stage = row * WIDTH + col
        host = tl.load(host_ids + stage, col < used, other=-1)
        slot = tl.load(reverse + host, host >= 0, other=-1)
        # A guaranteed recall has already promoted the selected predictions.
        discard = (host >= 0) & (slot == -3 - stage)
        tl.store(reverse + host, -1, discard)
        if counters is not None:
            row_counts = counters + row * 3
            if start == 0:
                tl.store(row_counts, tl.load(row_counts) + used)
            wasted = tl.sum(discard.to(tl.int32), 0)
            if wasted > 0:
                tl.atomic_add(row_counts + 1, wasted.to(tl.int64), sem="relaxed")
    if RESET_ROW:
        tl.static_assert(WIDTH <= BLOCK)
        tl.store(stage_counts + row, 0)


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
    last_exact=None,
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
    # Match EchoTopKProblem::observe_kth: round the prior term before the FMA.
    update = tl.where(
        prior == float("inf"), kth, tl.fma(1.0 - ALPHA, kth, ALPHA * prior)
    )
    valid_kth = (
        (req > 0)
        & (row + offset < tl.load(real))
        & (tl.sum(valid.to(tl.int32), 0) == K)
        & (kth < float("inf"))
        & (kth > -float("inf"))
    )
    tl.store(ema + req, update, valid_kth)
    if last_exact is not None:
        tl.store(last_exact + req, kth, valid_kth)


@cache
def _sm90_paged_indexer(heads):
    import deep_gemm

    from sglang.kernels.jit.utils import load_jit

    return load_jit(
        "echo_sm90_paged_mqa",
        str(heads),
        cuda_files=["kvcacheio/echo_paged_indexer.cuh"],
        cuda_wrappers=[("scores", f"sglang::echo::launch_sm90_scores<{heads}>")],
        extra_include_paths=[str(Path(deep_gemm.__file__).parent / "include")],
    )


def _reserve_echo_pool(allocator, capacity):
    if allocator.page_size == 1:
        available = allocator.available_size()
        if available - capacity < 2:
            raise ValueError(
                f"echo_pool_size={capacity} with {available} available physical slots: "
                "page_size=1 MLA must leave one private write slot and one temporary "
                "decode slot for the first request."
            )
    return allocator.reserve_tail(capacity)


class EchoCache:
    def __init__(
        self,
        coordinator,
        capacity,
        max_batch,
        alpha,
        *,
        prefetch_enabled=False,
        transfer_stats=False,
        c4_threshold="max_ema_last",
    ):
        from sglang.kernels.jit.utils import load_jit

        c = coordinator
        allocator = c.token_to_kv_pool_allocator.hisparse_attn_allocator
        if (
            c.is_m3_hisparse
            or torch.version.hip
            or torch.device(c.device).type != "cuda"
        ):
            raise ValueError("ECHO requires CUDA DSA MLA or DeepSeek-V4 C4")
        capability = torch.cuda.get_device_capability(c.device)
        if capability < (8, 9):
            raise ValueError("The ECHO FP8 indexer requires SM89 or newer")
        if not 0 <= alpha <= 1:
            raise ValueError("echo_alpha must be in [0, 1]")
        if not isinstance(prefetch_enabled, bool):
            raise ValueError("echo_prefetch_enabled must be a boolean")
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
        if not c.is_dsv4_hisparse:
            for buffers in (c.mem_pool_host.kv_buffer, c.mem_pool_device.kv_buffer):
                row = buffers[0]
                if (
                    not row.is_contiguous()
                    or row.stride(0) * row.element_size() != c.item_size_bytes
                ):
                    raise ValueError(
                        "ECHO needs matching contiguous Host and device MLA token strides"
                    )
        if c.is_dsv4_hisparse and (c.page_size != 64 or c.item_size_bytes != 584):
            raise ValueError(
                "ECHO C4 requires the V4 64-slot page with 576 value and 8 scale bytes per token"
            )
        if transfer_stats and not c.is_dsv4_hisparse:
            raise ValueError("echo_transfer_stats requires the DeepSeek-V4 C4 cache")
        if c4_threshold not in ("ema", "max_ema_last"):
            raise ValueError("echo_c4_threshold must be 'ema' or 'max_ema_last'")
        self.first = _reserve_echo_pool(allocator, capacity)
        self.capacity, self.alpha = capacity, alpha
        self.prefetch_enabled = prefetch_enabled
        # Both passes are captured once. Only their device-side loop bounds
        # depend on the misses at replay time.
        self.eviction_grid = (min(32, triton.cdiv(capacity, 256)),)
        self.c = c
        layers = c.mem_pool_device.layer_num
        # Within each layer, P and W are sharded by batch row. Row zero holds M.
        self.transfer_counts = (
            torch.zeros((layers, max_batch, 3), dtype=torch.int64, device=c.device)
            if transfer_stats
            else None
        )
        slots = c.req_to_host_pool.shape[0]
        opt = {"dtype": torch.int32, "device": c.device}
        self.owner = torch.full((layers, capacity), -1, **opt)
        self.free_slots = torch.arange(capacity, **opt).repeat(layers, 1)
        self.free_count = torch.full((layers,), capacity, **opt)
        self.priority = torch.zeros_like(self.owner, dtype=torch.int64)
        self.epoch = torch.zeros(layers, device=c.device, dtype=torch.int64)
        self.reverse = torch.full((layers, c.mem_pool_host.size), -1, **opt)
        # A layer finishes on the forward stream before the next uses the workspace.
        self.indices = torch.empty(capacity, **opt)
        # (host ID, copy source, output offset); duplicates only need ID and offset.
        self.misses = torch.empty((max_batch * c.top_k, 3), **opt)
        # Miss count, cutoff, count below, two bucket cursors, free stack count/base,
        # victims from the sampled window, complement cursor, duplicate count.
        self.plan = torch.empty(10, **opt)
        self.hist = torch.empty(256, **opt)
        # -2 denotes an unadmitted row (also used by graph/autotune warmup);
        # -1 is an admitted row with no decode writes yet.
        self.latest = torch.full((slots,), -2, **opt)
        self.first_written = (
            torch.full_like(self.latest, -1)
            if c.is_dsv4_hisparse and capability == (9, 0)
            else None
        )
        # The forward stream reuses this workspace across layers. Each C4
        # row owns one physical page; MLA can stage one exact working set.
        self.stage_width = c.page_size if c.is_dsv4_hisparse else c.top_k
        if not prefetch_enabled:
            self.stage_width = 0
        # The shared recall ABI still takes tensor handles in the off mode.
        stage_slots = max(1, max_batch * self.stage_width)
        if stage_slots >= 2**31 - 2:
            raise ValueError("ECHO prefetch workspace exceeds the int32 mapping range")
        self.stage_counts = torch.zeros(max_batch, **opt)
        self.stage_hosts = torch.empty((stage_slots,), **opt)
        if c.is_dsv4_hisparse:
            stage_bytes = (
                triton.cdiv(stage_slots, 64) * c.mem_pool_device.bytes_per_page_padded
            )
        else:
            stage_bytes = stage_slots * c.item_size_bytes
        self.stage_kv = torch.empty(stage_bytes, dtype=torch.uint8, device=c.device)
        keep_last = (
            c.is_dsv4_hisparse
            and self.prefetch_enabled
            and c4_threshold == "max_ema_last"
        )
        self.kth_scores = torch.full(
            (2 if keep_last else 1, layers, slots),
            float("inf"),
            device=c.device,
            dtype=torch.float32,
        )
        self.ema = self.kth_scores[0]
        self.last_exact = self.kth_scores[1] if keep_last else None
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
            self.free_slots[layer],
            self.priority[layer],
            self.epoch[layer],
            self.indices,
            self.plan,
            self.stage_kv,
            self.stage_hosts,
            self.stage_width,
            c.req_to_host_pool,
            self.latest,
            self.first_written,
            c.num_real_reqs,
            c.mem_pool_host.kv_buffer[layer],
            c.mem_pool_device.kv_buffer[layer],
            self.first,
            c.item_size_bytes,
        )

    def scores(
        self,
        layer,
        q,
        keys,
        weights,
        lens,
        pages,
        reqs,
        width,
        offset=0,
        *,
        sm90_schedule=None,
    ):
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
        if sm90_schedule is not None:
            heads = q.shape[-2]
            if (
                heads not in (32, 64)
                or q.shape != (rows, 1, heads, 128)
                or not q.is_contiguous()
                or keys.dtype != torch.uint8
                or keys.stride(1) != 132
                or weights.shape != (rows, heads)
                or lens.dtype != torch.int32
                or lens.shape != (rows, 1)
                or not lens.is_contiguous()
                or sm90_schedule.dtype != torch.int32
                or sm90_schedule.ndim != 2
                or sm90_schedule.shape[0] < 2
                or sm90_schedule.shape[1] != 2
                or not sm90_schedule.is_contiguous()
                or offset < 0
            ):
                raise ValueError("Invalid SM90 DeepGEMM single-step paged MQA layout")
            # The native kernel stores whole 256-position splits, including
            # the tail. Top-k uses the logical width and per-row valid lens.
            stride = triton.cdiv(width, 256) * 256
            logits = torch.empty((rows, stride), dtype=torch.float32, device=q.device)[
                :, :width
            ]
            if rows and width:
                _sm90_paged_indexer(heads).scores(
                    q,
                    keys,
                    weights,
                    lens,
                    pages,
                    sm90_schedule,
                    logits,
                    reqs,
                    self.ema[layer],
                    self.last_exact[layer] if self.last_exact is not None else None,
                    self.stage_counts,
                    offset,
                    *self._args(layer),
                )
            return logits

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
            self.last_exact[layer] if self.last_exact is not None else None,
            self.stage_counts,
            self.prefetch_enabled,
            logits,
            offset,
            *self._args(layer),
        )
        return logits

    def topk_v2(self, layer, reqs, offset, logits, lens, raw_indices, plan):
        """Write raw positions for Hopper C4 recall and update this layer's predictor."""
        from sglang.kernels.ops.attention.dsv4.topk import _jit_topk_v2_module

        _jit_topk_v2_module(echo=True).topk_transform_paged_echo(
            logits,
            lens,
            raw_indices,
            plan,
            reqs,
            self.c.num_real_reqs,
            self.ema[layer],
            self.last_exact[layer] if self.last_exact is not None else None,
            offset,
            self.alpha,
        )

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
                self.last_exact[layer] if self.last_exact is not None else None,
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
        record_capacity = self.misses.shape[0]
        max_records = min(rows * k, record_capacity)
        epoch = self.epoch[layer]
        priority = self.priority[layer]
        free_count = self.free_count[layer]
        _begin_step[(1,)](epoch, self.plan, self.hist)
        _lookup[grid](
            reqs,
            lens,
            top,
            c.req_to_host_pool,
            self.reverse[layer],
            priority,
            epoch,
            self.latest,
            c.req_to_device_buffer,
            c.num_real_reqs,
            output,
            self.plan,
            self.misses,
            record_capacity,
            self.first,
            c.req_to_host_pool.stride(0),
            top.stride(0),
            c.req_to_device_buffer.stride(0),
            output.stride(0),
            k,
            128,
            self.first_written,
        )
        _histogram[self.eviction_grid](
            priority, epoch, free_count, self.plan, self.hist, self.capacity, 256
        )
        counters = (
            self.transfer_counts[layer] if self.transfer_counts is not None else None
        )
        _cutoff[(1,)](self.plan, self.hist, free_count, counters)
        _candidates[self.eviction_grid](
            priority, epoch, self.indices, self.plan, self.capacity, 256
        )
        self.module.recall(self.misses, output, max_records, *self._args(layer))
        if self.prefetch_enabled:
            reset_row = c.is_dsv4_hisparse and self.stage_width <= 128
            # Recall covers the whole batch after all score chunks. Include
            # padded rows with storage, but never index past the staging pool.
            _discard_prefetch[
                (
                    triton.cdiv(self.stage_width, 128),
                    min(rows, self.stage_counts.numel()),
                )
            ](
                self.stage_hosts,
                self.stage_counts,
                self.reverse[layer],
                self.stage_width,
                128,
                counters,
                RESET_ROW=reset_row,
            )
            if not reset_row:
                self.stage_counts.zero_()
        _resolve_duplicates[(min(32, triton.cdiv(max_records, 128)),)](
            output,
            self.reverse[layer],
            self.plan,
            self.misses,
            record_capacity,
            self.first,
            128,
        )
        return output

    def map_c4_write(self, reqs, lens, locs):
        c = self.c
        if reqs.numel():
            _map_c4_write[(triton.cdiv(reqs.numel(), 128),)](
                reqs,
                lens,
                locs,
                c.req_to_device_buffer,
                c.mem_pool_device.full_to_hisparse_device_index_mapping,
                self.latest,
                reqs.numel(),
                c.req_to_device_buffer.stride(0),
                c.compress_ratio,
                128,
                self.first_written,
            )

    def backup_host_locs(self, rows, cpu_reqs, cpu_lens, gpu_reqs, positions):
        c = self.c
        allocated = c.req_to_host_pool_allocated_len.tolist()
        for row in rows:
            req = cpu_reqs[row]
            pos = (cpu_lens[row] - 1) // c.compress_ratio - 1
            if pos >= allocated[req]:
                c.mem_pool_host.alloc_paged_token_slots(
                    c.req_to_host_pool, c.req_to_host_pool_allocated_len, req, pos, 1
                )
        # The ordinary step reuses pages already owned by the requests. One
        # batched gather replaces building and concatenating one view per row.
        return c.req_to_host_pool[gpu_reqs, positions]

    def release(self, req, host_ids):
        if host_ids.numel():
            _release[(triton.cdiv(host_ids.numel(), 256), self.owner.shape[0])](
                host_ids,
                self.reverse,
                self.owner,
                self.free_slots,
                self.free_count,
                self.priority,
                host_ids.numel(),
                self.reverse.shape[1],
                self.capacity,
                256,
            )
        self.latest[req] = -2
        self.kth_scores[..., req] = float("inf")
