"""Exercise the shipped launch examples against the real argument parsers."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from sglang.srt.managers import hisparse_coordinator as coord
from sglang.srt.mem_cache.sparsity import factory
from sglang.srt.model_executor import model_runner
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

ROOT = Path(__file__).resolve().parents[4]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run = load("glm53_run", "benchmark/echo/glm53/run.py")
check = load("glm53_check", "benchmark/echo/glm53/check.py")


@pytest.mark.parametrize(
    "case",
    [
        "single plain --eager",
        "single hisparse",
        "single echo",
        "single prefetch",
        "prefill",
        "decode hisparse",
        "decode echo",
        "decode prefetch",
    ],
)
def test_worker(monkeypatch, case):
    monkeypatch.setenv("MODEL_PATH", "/glm")
    for name in ("GPU_IDS", "MAX_RUNNING", "ECHO_POOL_SIZE", "HOST_RATIO"):
        monkeypatch.delenv(name, raising=False)
    args = run.parse(case.split())
    env, command = run.command(args)
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    cfg = parser.parse_args(command[4:])
    assert env["CUDA_VISIBLE_DEVICES"] == (
        "4,5,6,7" if args.role == "decode" else "0,1,2,3"
    )
    assert cfg.tp_size == 4
    assert (
        cfg.dp_size,
        cfg.attn_dp_size,
        cfg.attn_cp_size,
        cfg.dcp_size,
        cfg.pp_size,
        cfg.ep_size,
    ) == (1,) * 6
    assert cfg.dsa_prefill_backend == cfg.dsa_decode_backend == "flashmla_kv"
    assert cfg.kv_cache_dtype == "fp8_e4m3" and cfg.page_size == 64
    assert cfg.context_length == 4232 and cfg.speculative_algorithm is None
    assert cfg.enable_hisparse == (args.mode != "plain")
    if args.role != "single":
        assert (
            cfg.disaggregation_mode == args.role
            and cfg.disaggregation_transfer_backend == "mooncake"
        )
    if args.eager or args.role == "prefill":
        assert cfg.disable_decode_cuda_graph
    else:
        assert cfg.cuda_graph_backend_decode == "full"
    if not cfg.enable_hisparse:
        return
    allocator = SimpleNamespace(
        compress_ratio=1,
        hisparse_attn_allocator=SimpleNamespace(
            page_size=64, available_size=lambda: 16384
        ),
    )
    text = SimpleNamespace(index_topk=2048)
    runner = SimpleNamespace(
        enable_hisparse=True,
        device="cuda",
        max_running_requests=4,
        req_to_token_pool=object(),
        token_to_kv_pool_allocator=allocator,
        model_config=SimpleNamespace(
            hf_text_config=text, context_len=cfg.context_length
        ),
        effective_logical_max_total_num_tokens=65536,
        spec_algorithm=SimpleNamespace(is_none=lambda: True),
    )
    with (
        patch.object(factory, "get_memory", return_value=cfg),
        patch.object(
            model_runner,
            "get_disagg",
            return_value=SimpleNamespace(
                disaggregation_mode=cfg.disaggregation_mode, enable_pd_role_switch=False
            ),
        ),
        patch.object(model_runner, "get_parallel") as parallel,
        patch.object(model_runner, "get_exec") as execution,
        patch.object(model_runner, "get_dp_tp_group"),
        patch.object(coord, "resolve_shared_index_layers"),
        patch.object(coord, "HiSparseCoordinator") as coordinator,
    ):
        parallel.return_value.dcp_enabled = False
        execution.return_value.overlap.enable_two_batch_overlap = False
        execution.return_value.kernel.enable_deepseek_v4_fp4_indexer = False
        model_runner.ModelRunner.maybe_init_hisparse_coordinator(runner)
        kw = coordinator.call_args.kwargs
        assert (
            kw["top_k"],
            kw["device_buffer_size"],
            kw["host_to_device_ratio"],
            kw["swap_in_block_size"],
        ) == (2048, 6144, 4, 960)
        capacity = 16128 if args.role == "decode" else 11840
        assert kw["echo_pool_size"] == (None if args.mode == "hisparse" else capacity)
        assert kw["echo_prefetch_enabled"] == (args.mode == "prefetch")
        assert kw["echo_alpha"] == 0.5


def test_router_and_bench(monkeypatch):
    monkeypatch.setenv("MODEL_PATH", "/glm")
    router = load(
        "router_args",
        "sgl-model-gateway/bindings/python/src/sglang_router/router_args.py",
    )
    parser = argparse.ArgumentParser()
    router.RouterArgs.add_cli_args(parser)
    _, cmd = run.command(run.parse(["router"]))
    parsed = router.RouterArgs.from_cli_args(parser.parse_args(cmd[4:]))
    parsed._validate_router_args()
    assert parsed.pd_disaggregation and not parsed.mini_lb
    from sglang.benchmark import serving

    _, cmd = run.command(run.parse(["bench", "--workload", "100k2k"]))
    with (
        patch.object(sys, "argv", cmd[3:]),
        patch.object(serving, "run_benchmark") as bench,
    ):
        serving.cli_main()
    cfg = bench.call_args.args[0]
    assert (cfg.random_input_len, cfg.random_output_len) == (102400, 2048)
    assert cfg.tokenize_prompt and cfg.random_range_ratio == 1


@pytest.mark.parametrize("pool", [None, 8192, False, True, -1, 0, 1.5, "8192"])
def test_pool_parser(pool):
    with patch.object(
        factory,
        "get_memory",
        return_value=SimpleNamespace(
            hisparse_config=json.dumps({"echo_pool_size": pool})
        ),
    ):
        if pool is None or pool == 8192:
            assert factory.parse_hisparse_config().sparse_extra_config == {
                "echo_pool_size": pool,
                "echo_prefetch_enabled": False,
            }
        else:
            with pytest.raises(ValueError, match="echo_pool_size"):
                factory.parse_hisparse_config()


def test_benchmark_lengths(tmp_path):
    args = run.parse(["bench", "--requests", "2"])
    path = tmp_path / "result.jsonl"
    row = {
        "completed": 2,
        "max_concurrency": 4,
        "duration": 1,
        "output_throughput": 256,
        "total_input_tokens": 8192,
        "total_output_tokens": 256,
        "input_lens": [4096] * 2,
        "output_lens": [128] * 2,
    }
    path.write_text(json.dumps(row))
    run.check_benchmark(path, args)
    for name, bad in [
        ("input_lens", [4095, 4097]),
        ("output_lens", [126, 130]),
        ("completed", 1),
    ]:
        path.write_text(json.dumps(row | {name: bad}))
        with pytest.raises(ValueError, match=name):
            run.check_benchmark(path, args)


def test_trace_records_and_follower_positions():
    from sglang.srt.debug_utils.dsa_trace import DSATrace

    trace = DSATrace.__new__(DSATrace)
    trace.offsets = torch.arange(3)
    trace.echo = SimpleNamespace(
        stage_counts=torch.tensor([2]),
        plan=torch.tensor([2]),
        misses=torch.tensor([[3, -3, 0], [4, -1, 1], [5, -4, 2]]),
    )
    trace.positions = torch.full((2, 3), -1, dtype=torch.int32)
    trace.counts = torch.zeros((2, 3), dtype=torch.int32)
    top = torch.tensor([[1, 7, 5], [-1, -1, -1]])
    trace.capture(0, top)
    trace.capture_recall(0)
    trace.echo.stage_counts.zero_()
    trace.echo.misses[:, 1].fill_(-1)
    trace.capture(1, top)
    trace.capture_recall(1)
    assert trace.counts.tolist() == [[2, 2, 1], [0, 2, 0]]
    row = {"positions": trace.positions, "counts": trace.counts}
    assert check.positions(row, ["full", "shared"], 3, 8).tolist() == [[1, 5, 7]] * 2
    trace.positions[1, 0] = 3
    with pytest.raises(ValueError, match="IndexShare"):
        check.positions(row, ["full", "shared"], 3, 8)
    trace.positions[1, 0] = -1
    with pytest.raises(ValueError, match="logical"):
        check.positions(row, ["full", "shared"], 3, 8)


@pytest.mark.parametrize("generated", [124, 125, 127])
def test_pd_late_rebootstrap_fits_prefill_worker(monkeypatch, generated):
    from sglang.srt.managers import tp_worker
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.managers.utils import validate_input_length
    from sglang.srt.sampling.sampling_params import SamplingParams

    monkeypatch.setenv("MODEL_PATH", "/glm")
    _, command = run.command(run.parse(["prefill", "--workload", "4k128"]))
    context = int(command[command.index("--context-length") + 1])
    worker = Mock(
        model_config=SimpleNamespace(context_len=context), dllm_algorithm=None
    )
    worker.model_runner.effective_logical_max_total_num_tokens = 65536
    with patch.object(tp_worker, "get_schedule"):
        limit = tp_worker.TpModelWorker.get_worker_info(worker)[5]

    # D replays the last sampled token locally, so only the previous ones go to P.
    req = Mock(
        origin_input_ids=range(4096),
        output_ids=list(range(generated)),
        sampling_params=SamplingParams(temperature=0, max_new_tokens=128),
    )
    _enqueue_retracted(req)
    payload = Req.build_rebootstrap_payload(req)
    assert req.pd_rebootstrap_forced_output_id == generated - 1
    assert len(payload["input_ids"]) == 4096 + generated - 1
    assert req.sampling_params.max_new_tokens == 128
    assert payload["sampling_params"]["max_new_tokens"] == 1
    prefill_req = SimpleNamespace(origin_input_ids=payload["input_ids"])
    assert validate_input_length(prefill_req, limit, allow_auto_truncate=False) is None


def _enqueue_retracted(req):
    from sglang.srt.disaggregation import decode
    from sglang.srt.mem_cache.allocator.hisparse import HiSparseTokenToKVPoolAllocator
    from sglang.srt.mem_cache.hisparse_memory_pool import HiSparseDSATokenToKVPool

    pool = Mock(spec=HiSparseDSATokenToKVPool, device="cuda")
    allocator = HiSparseTokenToKVPoolAllocator.__new__(HiSparseTokenToKVPoolAllocator)
    allocator._kvcache = pool
    allocator.page_size = 64
    queue = decode.DecodePreallocQueue.__new__(decode.DecodePreallocQueue)
    queue.token_to_kv_pool_allocator = allocator
    queue.token_to_kv_pool = pool
    queue.num_reserved_decode_tokens = 512
    queue.scheduler = Mock(enable_hisparse=True)
    queue.scheduler.tp_worker.model_runner.max_token_pool_size = 65536
    queue._create_receiver_and_enqueue = Mock()
    queue._resolve_prefill_dp_rank = Mock(return_value=0)
    queue._init_receiver = Mock()
    with (
        patch.object(
            decode, "get_memory", return_value=SimpleNamespace(disable_radix_cache=True)
        ),
        patch.object(decode, "_is_fake_transfer", return_value=False),
    ):
        queue.add(req, is_retracted=True)
    queue._create_receiver_and_enqueue.assert_called_once_with(req, is_rebootstrap=True)
    return queue


def test_pd_hisparse_retract_recomputes_only_committed_prefix():
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.common import backup_kv_cache, needs_pd_rebootstrap
    from sglang.srt.mem_cache.hisparse_memory_pool import HiSparseDSATokenToKVPool
    from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
    from sglang.srt.sampling.sampling_params import SamplingParams

    pool = Mock(spec=HiSparseDSATokenToKVPool, device="cuda")
    allocator = Mock()
    allocator.get_kvcache.return_value = pool
    req = Mock(
        origin_input_ids=[1, 2, 3],
        output_ids=[4, 5],
        multimodal_inputs=None,
        sampling_params=SamplingParams(temperature=0),
    )
    with patch.object(torch, "get_device_module") as module:
        assert not backup_kv_cache(req, None, None, allocator, "none")
        assert backup_kv_cache(req, None, None, allocator, "cpu_tensor")
        module.return_value.synchronize.assert_called_once_with("cuda")
    req.offload_kv_cache.assert_not_called()
    queue = _enqueue_retracted(req)
    assert req.pd_rebootstrap_forced_output_id == 5
    assert queue._pre_alloc_fill_len(req) == queue._rebootstrap_prefill_len(req) == 4
    assert Req.build_rebootstrap_payload(req)["input_ids"] == [1, 2, 3, 4]
    allocator.get_kvcache.return_value = Mock(spec=DSATokenToKVPool)
    assert not needs_pd_rebootstrap(allocator)


def test_comparator_split_prefill_and_decode(tmp_path, monkeypatch):
    args = SimpleNamespace(
        ref=tmp_path / "ref",
        target=tmp_path / "d",
        prefill=tmp_path / "p",
        mode="prefetch",
        eager=False,
        atol=0.0,
    )
    for directory in (args.ref, args.target):
        directory.mkdir()
        (directory / "request.json").write_text(
            json.dumps({"prompt": check.prompt(), "ids": [1] * 128})
        )
    cfg = {"layers": ["full", "shared"], "k": 2}
    first = {
        "decode": False,
        "input": torch.tensor(check.prompt()[-2:]),
        "logits": torch.tensor([0.0, 1.0]),
    }
    decode = {
        "decode": True,
        "graph": True,
        "input": torch.tensor([1]),
        "logits": torch.tensor([0.0, 1.0]),
        "positions": torch.tensor([[2, 3], [2, 3]]),
        "counts": torch.tensor([[1, 2, 1], [0, 2, 0]]),
    }
    changed = {}

    def records(directory, start, end, mode):
        for n in range(start, end):
            row = first if n == 4096 else decode
            if mode == "prefetch" and n == 4099:
                row = row | changed
            yield cfg, row

    monkeypatch.setattr(check, "records", records)
    check.compare(args, 0)
    changed["graph"] = False
    with pytest.raises(ValueError, match="step 3 .*wrong replay"):
        check.compare(args, 0)
    changed.clear()
    changed["logits"] = torch.tensor([0.1, 1.0])
    with pytest.raises(ValueError, match="step 3 .*logit error"):
        check.compare(args, 0)
