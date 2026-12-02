"""Exercise ECHO statistics failures through the serving benchmark JSONL writer."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import requests
from sglang.benchmark import serving


@pytest.mark.parametrize(
    ("failure", "output_details", "error_type"),
    [
        (None, False, None),
        ("read timeout", False, "Timeout"),
        ("read 503", True, "HTTPError"),
        ("invalid JSON", True, "JSONDecodeError"),
        ("legacy response", False, "ValueError"),
        ("reset", False, "HTTPError"),
    ],
)
def test_echo_stats_benchmark_result(
    tmp_path, monkeypatch, failure, output_details, error_type
):
    path = tmp_path / "result.jsonl"
    args = SimpleNamespace(
        backend="sglang",
        dataset_name="random",
        echo_transfer_stats_url="http://decode",
        warmup_requests=1,
        output_file=str(path),
        output_details=output_details,
        plot_throughput=False,
        cache_report=False,
        goodput=None,
        sharegpt_output_len=None,
        random_input_len=32,
        random_output_len=4,
        random_range_ratio=0.0,
    )
    monkeypatch.setattr(serving, "args", args, raising=False)
    monkeypatch.delenv("SGLANG_IS_IN_CI", raising=False)
    monkeypatch.setattr(serving.asyncio, "sleep", AsyncMock())
    monkeypatch.setattr(
        serving, "time", SimpleNamespace(perf_counter=Mock(side_effect=[10.0, 12.0]))
    )
    generate = AsyncMock(
        return_value=serving.RequestFuncOutput(
            success=True,
            prompt_len=32,
            output_len=4,
            generated_text="abcd",
            latency=0.4,
            ttft=0.1,
            itl=[0.1] * 3,
        )
    )
    monkeypatch.setitem(serving.ASYNC_REQUEST_FUNCS, "sglang", generate)
    monkeypatch.setattr(serving.requests, "get", lambda *a, **kw: Mock(status_code=404))
    summary = {
        "wasted_kv_bytes": 0,
        "wasted_kv_h2d_fraction": 0.0,
        "on_demand_host_records": 10,
    }
    if failure != "legacy response":
        counts = {"p": 100, "w": 0, "m": 110}
        summary.update(counts, per_layer=[{"c4_layer_id": 0, **counts}])
    actions = []

    def post(url, **kwargs):
        action = url.rsplit("/", 1)[-1]
        actions.append((action, generate.await_count))
        response = requests.Response()
        response.status_code = 200
        if action == "reset":
            response.status_code = 503 if failure == "reset" else 204
        elif failure == "read timeout":
            raise requests.Timeout("decode stats timed out")
        elif failure == "read 503":
            response.status_code = 503
        else:
            response._content = (
                b"broken" if failure == "invalid JSON" else json.dumps(summary).encode()
            )
        return response

    monkeypatch.setattr(serving.requests, "post", post)
    bench = serving.benchmark(
        backend="sglang",
        api_url="http://router/generate",
        base_url="http://router",
        model_id="test",
        tokenizer=Mock(encode=lambda s, **kw: list(s)),
        input_requests=[serving.DatasetRow(prompt="x", prompt_len=32, output_len=4)]
        * 256,
        request_rate=float("inf"),
        max_concurrency=256,
        disable_tqdm=True,
        lora_names=[],
        lora_request_distribution=None,
        lora_zipf_alpha=None,
        extra_request_body={},
        profile=False,
        warmup_requests=1,
    )
    if failure == "reset":
        with pytest.raises(requests.HTTPError):
            asyncio.run(bench)
        assert actions == [("reset", 1)] and generate.await_count == 1
        assert not path.exists()
        return

    asyncio.run(bench)
    assert actions == [("reset", 1), ("read", 257)]
    result = json.loads(path.read_text())
    assert result["completed"] == 256
    assert result["duration"] == 2.0
    assert result["output_throughput"] == 512.0
    assert result["total_output_tokens"] == 1024
    assert ("output_lens" in result) == output_details
    if failure is None:
        assert result["echo_transfer_stats"] == summary
        assert "echo_transfer_stats_error" not in result
    else:
        assert "echo_transfer_stats" not in result
        error = result["echo_transfer_stats_error"]
        assert error["type"] == error_type
        assert error["message"]
        if failure == "legacy response":
            assert "m, p, per_layer, w" in error["message"]
