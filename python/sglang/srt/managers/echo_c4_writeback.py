"""Host writeback for the two halves of a Hopper ECHO C4 private page."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from sglang.srt.managers.hisparse_coordinator import HiSparseCoordinator


class EchoC4Writeback:
    def __init__(self, coordinator: HiSparseCoordinator):
        self.c = coordinator
        # Inclusive compressed positions prepared for this single-step forward.
        self.dirty: dict[int, tuple[int, int]] = {}
        self.ready: dict[int, tuple[int, int]] = {}
        # (request, physical half) -> (first copied position, completion).
        # One submission can cover several rows and share one event.
        self.in_flight: dict[tuple[int, int], tuple[int, torch.cuda.Event]] = {}

    def prepare(self, reqs_cpu: torch.Tensor, lens_cpu: torch.Tensor) -> bool:
        """Fence overwrites on the schedule stream. Return whether this step writes C4."""
        writes = False
        waits = set()
        for req, length in zip(reqs_cpu.tolist(), lens_cpu.tolist(), strict=True):
            if req <= 0 or length <= 0 or length % self.c.compress_ratio:
                continue
            writes = True
            pos = length // self.c.compress_ratio - 1
            key = (req, (pos // 32) % 2)
            prior = self.in_flight.get(key)
            if prior is not None and pos >= prior[0] + 64:
                waits.add(prior[1])
                del self.in_flight[key]
            start = self.dirty.get(req, (pos, pos))[0]
            if pos % 32 == 31:
                self.ready[req] = (start, pos)
                self.dirty.pop(req, None)
            else:
                self.dirty[req] = (start, pos)
        for event in waits:
            event.wait()
        return writes

    def after_forward(self) -> None:
        """Called outside capture, after all C4 layer writes have been enqueued."""
        if self.ready:
            self._submit(self.ready)
            self.ready.clear()

    def _submit(self, ranges: dict[int, tuple[int, int]]) -> None:
        c = self.c
        host, device = [], []
        for req, (start, end) in ranges.items():
            if end >= int(c.req_to_host_pool_allocated_len[req]):
                c.mem_pool_host.alloc_paged_token_slots(
                    c.req_to_host_pool,
                    c.req_to_host_pool_allocated_len,
                    req,
                    start,
                    end - start + 1,
                )
            host.append(c.req_to_host_pool[req, start : end + 1])
            device.append(c.req_to_device_buffer[req, start % 64 : end % 64 + 1])
        # The caller has ordered both the layer writes and the Host mapping
        # updates on its stream. Slot-table views stay owned until release().
        stream = c.decode_backup_stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            c.mem_pool_host.backup_tokens_from_device_all_layer(
                host[0] if len(host) == 1 else torch.cat(host),
                device[0] if len(device) == 1 else torch.cat(device),
            )
            done = stream.record_event()
        for req, (start, _) in ranges.items():
            self.in_flight[req, (start // 32) % 2] = (start, done)

    def release(self, req: int, *, flush_tail: bool) -> None:
        """Fence this request's Host and device slots before returning them to the pools."""
        tail = self.ready.pop(req, None) or self.dirty.pop(req, None)
        if tail is not None and flush_tail:
            self._submit({req: tail})
        for half in (0, 1):
            prior = self.in_flight.pop((req, half), None)
            if prior is not None:
                prior[1].wait()
