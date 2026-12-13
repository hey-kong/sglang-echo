"""Opt-in one-request DSA correctness trace. Keep all graph writes on device."""

import json
import logging
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from sglang.srt.configs.model_config import is_deepseek_dsa
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_exec, get_parallel

logger = logging.getLogger(__name__)


def loaded_model_metadata(model):
    """Measure loading before KV pools and graph workspaces affect the peak."""
    from sglang.srt.layers.quantization.compressed_tensors.schemes import (
        CompressedTensorsW4AFP8MoE,
    )

    if "sitecustomize" in sys.modules:
        raise RuntimeError(
            "Run DSA verification in a clean worker without sitecustomize"
        )
    routed = [
        layer
        for layer in model.modules()
        if isinstance(getattr(layer, "scheme", None), CompressedTensorsW4AFP8MoE)
    ]
    return {
        "gpu": torch.cuda.get_device_name(),
        "sm": list(torch.cuda.get_device_capability()),
        "load_peak_bytes": torch.cuda.max_memory_allocated(),
        "parameter_bytes": sum(p.nbytes for p in model.parameters()),
        "packed_cutlass_layers": sum(
            layer.w13_weight_packed.dtype == layer.w2_weight_packed.dtype == torch.int8
            and layer.is_w4afp8_converted
            for layer in routed
        ),
    }


class DSATrace:
    """Collect pre-sampling logits and logical (pre-swap) positions on TP ranks."""

    def __init__(self, runner, directory):
        cfg = runner.model_config.hf_text_config
        parallel = get_parallel()
        if (
            not is_deepseek_dsa(cfg)
            or not getattr(cfg, "indexer_types", None)
            or torch.device(runner.device).type != "cuda"
            or not runner.spec_algorithm.is_none()
            or parallel.pp_size != 1
            or parallel.dp_size != 1
            or envs.SGLANG_DSA_FUSE_TOPK.get()
        ):
            raise ValueError(
                "DSA trace requires CUDA DSA with indexer_types, PP=DP=1, no draft, SGLANG_DSA_FUSE_TOPK=0"
            )
        self.directory = Path(directory) / f"tp{parallel.tp_rank}"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.writer = ThreadPoolExecutor(max_workers=1)
        self.pending = deque()
        self.echo = getattr(runner.hisparse_coordinator, "echo", None)
        mode = "plain" if runner.hisparse_coordinator is None else "hisparse"
        if self.echo is not None:
            mode = "prefetch" if self.echo.prefetch_enabled else "echo"
        metadata = {
            **runner.dsa_load_metadata,
            "mode": mode,
            "tp": parallel.tp_size,
            "attn_tp": parallel.attn_tp_size,
            "attn_dp": parallel.attn_dp_size,
            "cp": parallel.attn_cp_size,
            "dcp": parallel.dcp_size,
            "ep": parallel.moe_ep_size,
            "moe_tp": parallel.moe_tp_size,
            "page": runner.page_size,
            "prefill": get_exec().kernel.dsa_prefill_backend,
            "decode": get_exec().kernel.dsa_decode_backend,
            "kv_dtype": runner.kv_cache_dtype_str,
            "layers": cfg.indexer_types,
            "k": cfg.index_topk,
            "peak_bytes": torch.cuda.max_memory_allocated(),
            "capacity": self.echo.capacity if self.echo is not None else 0,
            "max_running_requests": runner.max_running_requests,
            "logical_slots": runner.logical_max_total_num_tokens,
            "native_indexshare_copy": bool(
                runner.hisparse_coordinator
                and runner.hisparse_coordinator.enable_prefetch
            ),
        }
        (self.directory / "worker.json").write_text(json.dumps(metadata))
        self.positions = torch.full(
            (cfg.num_hidden_layers, cfg.index_topk),
            -1,
            dtype=torch.int32,
            device=runner.device,
        )
        self.counts = torch.zeros(
            (cfg.num_hidden_layers, 3), dtype=torch.int32, device=runner.device
        )
        self.offsets = torch.arange(cfg.index_topk, device=runner.device)
        logger.info(
            "DSA trace %s TP=%d attn_TP=%d attn_DP=%d CP=%d DCP=%d EP=%d "
            "backend=%s/%s page=%d logical_tokens=%d max_running=%d "
            "HiSparse=%s ECHO=%s prefetch=%s allocated_peak_bytes=%d",
            self.directory,
            parallel.tp_size,
            parallel.attn_tp_size,
            parallel.attn_dp_size,
            parallel.attn_cp_size,
            parallel.dcp_size,
            parallel.moe_ep_size,
            get_exec().kernel.dsa_prefill_backend,
            get_exec().kernel.dsa_decode_backend,
            runner.page_size,
            runner.max_total_num_tokens,
            runner.max_running_requests,
            runner.hisparse_coordinator is not None,
            self.echo is not None,
            bool(self.echo and self.echo.prefetch_enabled),
            torch.cuda.max_memory_allocated(),
        )

    def capture(self, layer, positions):
        # The trace is for a single live request, even on a padded graph.
        self.positions[layer].copy_(positions[0])
        if self.echo is not None:
            self.counts[layer, 0].copy_(self.echo.stage_counts[0])

    def capture_recall(self, layer):
        if self.echo is None:
            return
        misses = self.echo.plan[0]
        self.counts[layer, 1].copy_(misses)
        staged = self.echo.misses[: self.offsets.numel(), 1] <= -3
        self.counts[layer, 2].copy_(((self.offsets < misses) & staged).sum())

    def record(self, step, batch, output):
        if batch.batch_size != 1 or not (
            batch.forward_mode.is_decode() or batch.forward_mode.is_extend()
        ):
            return
        logits = getattr(output.logits_output, "next_token_logits", None)
        if logits is None or logits.numel() == 0:
            return
        while self.pending and self.pending[0].done():
            self.pending.popleft().result()
        decode = batch.forward_mode.is_decode()
        values = {
            "logits": logits[0],
            "length": batch.seq_lens[:1],
            "input": batch.input_ids,
        }
        if decode:
            values.update(positions=self.positions, counts=self.counts)
        # Ordered after replay and before any graph buffer is reused. Only the
        # file writer waits for D2H completion, never the forward stream.
        record = {k: v.to("cpu", non_blocking=True) for k, v in values.items()}
        record.update(graph=output.can_run_graph, decode=decode)
        ready = torch.cuda.Event()
        ready.record()
        if decode:
            self.positions.fill_(-1)
            self.counts.zero_()
        self.pending.append(
            self.writer.submit(
                self._save, ready, record, self.directory / f"{step:09d}.pt"
            )
        )

    @staticmethod
    def _save(ready, record, path):
        ready.synchronize()
        temporary = path.with_suffix(".tmp")
        torch.save(record, temporary)
        temporary.replace(path)
