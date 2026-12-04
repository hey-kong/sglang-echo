"""Dependency and byte-level checks for Hopper C4 private-page writeback."""

import importlib.util
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch


path = (
    Path(__file__).resolve().parents[3]
    / "python/sglang/srt/managers/echo_c4_writeback.py"
)
spec = importlib.util.spec_from_file_location("echo_c4_writeback", path)
writeback = importlib.util.module_from_spec(spec)
spec.loader.exec_module(writeback)


def test_delayed_half_page_events(monkeypatch):
    # A deliberately stalled stream: a submitted copy only reads device bytes
    # when a waiter advances the FIFO up to that particular event.
    pending, waits, submissions = [], [], []
    stream = Mock()
    producer = object()
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: producer)
    completed = 0

    def record_event():
        stop = len(pending)

        def wait():
            nonlocal completed
            waits.append(stop)
            while completed < stop:
                pending[completed]()
                completed += 1

        return Mock(wait=wait)

    stream.record_event.side_effect = record_event
    slots = torch.arange(3 * 64).view(3, 64)
    host_map = torch.arange(3 * 256).view(3, 256)
    host = torch.zeros(3 * 256, 584, dtype=torch.uint8)
    gpu = torch.zeros(3 * 64, 584, dtype=torch.uint8)
    golden = torch.randint(1, 256, host.shape, dtype=torch.uint8)

    def copy(dst, src):
        submissions.append(dst.tolist())
        pending.append(lambda: host.index_copy_(0, dst, gpu[src]))

    # Rows initially own a prefill page. Extend the Host table only when a
    # submitted range actually enters a new page.
    def allocate(mapping, lengths, req, start, count):
        assert start <= lengths[req] < start + count
        lengths[req] = (start + count + 63) // 64 * 64

    c = SimpleNamespace(
        decode_backup_stream=stream,
        compress_ratio=4,
        req_to_host_pool=host_map,
        req_to_device_buffer=slots,
        req_to_host_pool_allocated_len=torch.tensor([0, 64, 64]),
        mem_pool_host=SimpleNamespace(
            alloc_paged_token_slots=allocate, backup_tokens_from_device_all_layer=copy
        ),
    )
    wb = writeback.EchoC4Writeback(c)
    assert not wb.prepare(torch.tensor([1, 2, 0]), torch.tensor([117, 249, 4]))
    wb.after_forward()
    assert not submissions and not waits
    for step in range(135):
        # Two mixed requests start at 29 and 61: both first halves seal in
        # the same batch. Row 2 retracts immediately after that submission.
        reqs = [1, 2] if step < 3 else [1]
        positions = [29 + step, 61 + step][: len(reqs)]
        wb.prepare(torch.tensor(reqs), (torch.tensor(positions) + 1) * 4)
        for req, pos in zip(reqs, positions):
            gpu[slots[req, pos % 64]] = golden[host_map[req, pos]]
        if step == 2:
            assert not submissions
        wb.after_forward()
        if step == 2:
            assert submissions == [[285, 286, 287, 573, 574, 575]]
            assert not waits and not host.any()
            wb.release(2, flush_tail=False)
            assert waits == [1]
            assert torch.equal(host[573:576], golden[573:576])
            gpu[slots[2]] = 0  # immediate reuse after retract
        if step == 63:  # position 92 still fits, 93 will overwrite slot 29
            assert waits == [1]
        if step == 64:
            assert waits == [1, 1]
    assert [len(batch) for batch in submissions] == [6, 32, 32, 32, 32]
    wb.release(1, flush_tail=True)
    assert len(submissions[-1]) == 4
    assert torch.equal(host[256 + 29 : 256 + 164], golden[256 + 29 : 256 + 164])
    assert not wb.dirty and not wb.ready and not wb.in_flight
    assert stream.wait_stream.call_count == len(submissions)
    stream.wait_stream.assert_called_with(producer)

    # A finished request has no Host consumer. Its partial tail is discarded
    # and must not be included in the next occupant's first half.
    wb.prepare(torch.tensor([1]), torch.tensor([12]))
    wb.release(1, flush_tail=False)
    assert len(submissions) == 6
    wb.prepare(torch.tensor([1]), torch.tensor([128]))
    wb.after_forward()
    assert submissions[-1] == [256 + 31]
    wb.release(1, flush_tail=False)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="requires Hopper, CUDA Graph and mapped Host memory",
)
def test_delayed_c4_graph_recall_and_readmission(monkeypatch):
    from sglang.kernels.ops.kvcache.echo import EchoCache
    from sglang.srt.managers.hisparse_coordinator import HiSparseCoordinator
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
    from sglang.srt.mem_cache.memory_pool_host import DeepSeekV4PagedHostPool

    n, k, steps, retract_step = 256, 5, 168, 100
    page_bytes = (64 * 584 + 575) // 576 * 576
    layers = [
        torch.zeros(4, page_bytes, dtype=torch.uint8, device="cuda") for _ in range(2)
    ]
    # Both rows together own five Host pages just before retraction. This
    # forces real Host slot reuse even though admission allocates only a prefix.
    host = DeepSeekV4PagedHostPool("test_c4", layers, page_bytes, 5, 64)
    for mirror in host.kv_buffer:
        mirror.zero_()
    transfer = host.backup_tokens_from_device_all_layer

    def delayed_transfer(dst, src):
        torch.cuda._sleep(5_000_000)
        transfer(dst, src)

    monkeypatch.setattr(host, "backup_tokens_from_device_all_layer", delayed_transfer)
    schedule = torch.cuda.current_stream()
    producer = torch.cuda.Stream()
    c = HiSparseCoordinator.__new__(HiSparseCoordinator)
    c.device, c.compress_ratio, c.page_size, c.top_k = "cuda", 4, 64, k
    c.is_m3_hisparse, c.is_dsv4_hisparse, c.item_size_bytes = False, True, 584
    c.decode_producer_stream, c.decode_backup_stream = producer, torch.cuda.Stream()
    c.mem_pool_host = host
    full = torch.arange(3 * n * 4, device="cuda").view(3, -1)
    mapping = torch.zeros(3 * n, dtype=torch.int64, device="cuda")
    c.mem_pool_device = SimpleNamespace(
        layer_num=2,
        kv_buffer=layers,
        bytes_per_page_padded=page_bytes,
        translate_loc_from_full_to_compressed=lambda x: x[x % 4 == 3] // 4,
        full_to_hisparse_device_index_mapping=mapping,
    )
    c.req_to_token_pool = SimpleNamespace(req_to_token=full)
    # Physical pages 1 and 2 belong to the requests; page 3 is the shared pool.
    private_pages = [
        torch.arange(i * 64, (i + 1) * 64, device="cuda") for i in (1, 2, 2)
    ]
    c.token_to_kv_pool_allocator = Mock()
    c.token_to_kv_pool_allocator.get_kvcache.return_value = Mock(
        spec=DeepSeekV4TokenToKVPool
    )
    c.token_to_kv_pool_allocator.hisparse_attn_allocator.reserve_tail.return_value = 192
    c.token_to_kv_pool_allocator.hisparse_attn_allocator.alloc.side_effect = (
        private_pages
    )
    c.req_to_device_buffer = torch.zeros(3, 64, dtype=torch.int64, device="cuda")
    c.req_device_buffer_size = torch.zeros(3, dtype=torch.int64)
    c.req_to_host_pool = torch.full((3, n), -1, device="cuda")
    c.req_to_host_pool_allocated_len = torch.zeros(3, dtype=torch.int64)
    c._skip_first_backup = [False] * 3
    c.req_device_buffer_tokens = c.req_device_buffer_token_locs = c.lru_slots = (
        torch.empty(2, 3, 0, device="cuda")
    )
    c._lru_init = torch.empty(0, device="cuda")
    c.spec_swap = Mock()
    c.spec_swap.extend_owned_locs.side_effect = lambda req, locs: locs
    c.num_real_reqs = torch.tensor([2], dtype=torch.int32, device="cuda")
    c.top_k_device_locs_buffer = torch.empty(2, k, dtype=torch.int32, device="cuda")
    c.echo = EchoCache(c, 64, 2, 0.5, prefetch_enabled=False)
    c.c4_writeback = writeback.EchoC4Writeback(c)

    def packed_indices(slots):
        offset = slots[..., None] % 64
        value = offset * 576 + torch.arange(576, device=slots.device)
        scale = 64 * 576 + offset * 8 + torch.arange(8, device=slots.device)
        return slots[..., None] // 64, torch.cat((value, scale), -1)

    rng = torch.Generator().manual_seed(431)
    records = torch.randint(0, 256, (2, 2, 2, n, 584), dtype=torch.uint8, generator=rng)
    data = records.cuda()  # generation, layer, batch row, logical position, byte
    requests = [
        SimpleNamespace(
            kv=SimpleNamespace(req_pool_idx=r, kv_allocated_len=n * 4),
            extend_end=0,
            hisparse_staging=False,
        )
        for r in (1, 2)
    ]

    def admit(row, generation, prefix):
        req = requests[row]
        req.extend_end = prefix * 4
        locs = host.alloc_paged_token_slots(
            c.req_to_host_pool, c.req_to_host_pool_allocated_len, row + 1, 0, prefix
        ).cpu()
        assert c.req_to_host_pool_allocated_len[row + 1].item() == 64
        for layer, mirror in enumerate(host.kv_buffer):
            mirror[packed_indices(locs)] = records[generation, layer, row, :prefix]
        c.admit_request_direct(req)
        return locs

    admit(0, 0, 29)
    reused_host = admit(1, 0, 61)
    reqs_cpu = torch.tensor([1, 2])
    reqs = reqs_cpu.cuda()
    batch_rows = reqs - 1
    mapping[reqs * n] = c.req_to_device_buffer[reqs, 0]
    pos = torch.zeros(2, dtype=torch.int64, device="cuda")
    gen = torch.zeros_like(pos)
    top = torch.zeros((2, k), dtype=torch.int32, device="cuda")
    actual = torch.empty(steps, 2, 2, k, 584, dtype=torch.uint8, device="cuda")
    expected = torch.empty_like(actual, device="cpu")

    def forward():
        written = mapping[reqs * n + pos]
        results = []
        for layer, buf in enumerate(layers):
            buf[packed_indices(written)] = data[gen, layer, batch_rows, pos]
            slots = c.swap_in_selected_pages(reqs, pos + 1, top, layer)
            results.append(buf[packed_indices(slots.long())])
        return torch.stack(results)

    producer.wait_stream(schedule)
    with torch.cuda.stream(producer):
        forward()  # compile before capturing
    schedule.wait_stream(producer)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=producer):
        out = forward()

    # Request 1 extends its Host mapping when positions 64..95 and 128..159 seal.
    host_capacity_at_pos = {94: 64, 95: 128, 158: 128, 159: 192}
    for step in range(steps):
        if step == retract_step:
            # Rebootstrap discards a partial tail. Reuse both the physical
            # write page and exactly the same Host IDs with different bytes.
            c.retract_req(requests[1])
            assert torch.equal(admit(1, 1, 5), reused_host[:5])
        cpu_pos = torch.tensor(
            [29 + step, 61 + step if step < retract_step else 5 + step - retract_step]
        )
        lengths = 4 * (cpu_pos + 1)
        gpu_lengths = lengths.cuda()
        c.map_last_loc_to_buffer(
            gpu_lengths, reqs * n * 4 + gpu_lengths - 1, reqs, lengths, reqs_cpu
        )
        pos.copy_(cpu_pos)
        generations = torch.tensor([0, int(step >= retract_step)])
        gen.copy_(generations)
        selection = torch.stack(
            [
                torch.zeros_like(cpu_pos),
                (cpu_pos - 64).clamp_min(0),
                (cpu_pos - 63).clamp_min(0),
                cpu_pos - 1,
                cpu_pos,
            ],
            1,
        )
        top.copy_(selection)
        for row in range(2):
            expected[step, :, row] = records[generations[row], :, row][
                :, selection[row]
            ]
        producer.wait_stream(schedule)
        with torch.cuda.stream(producer):
            graph.replay()
            actual[step].copy_(out)
            c.c4_writeback.after_forward()
        first_pos = cpu_pos[0].item()
        if first_pos in host_capacity_at_pos:
            assert (
                c.req_to_host_pool_allocated_len[1].item()
                == host_capacity_at_pos[first_pos]
            )
    # A consumer of the mirror needs the open half as well as both sealed halves.
    # Flushing positions 192..196 allocates one last page. The real free()
    # receives the complete logical-to-Host mapping before the row is cleared.
    assert c.req_to_host_pool_allocated_len[1].item() == 192
    with patch.object(host, "free", wraps=host.free) as free:
        c.request_finished(requests[0], flush_tail=True)
    free.assert_called_once()
    first_host = free.call_args.args[0].cpu()
    assert first_host.numel() == n
    c.request_finished(requests[1])
    schedule.synchronize()
    assert torch.equal(actual.cpu(), expected)
    for layer, mirror in enumerate(host.kv_buffer):
        end = 29 + steps
        assert torch.equal(
            mirror[packed_indices(first_host[:end])], records[0, layer, 0, :end]
        )
    host.destroy()
