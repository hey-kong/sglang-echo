import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "benchmark/echo/check_throughput.py"


@pytest.fixture
def runs():
    result = {}
    for workload, count, prompt, output in (
        ("32k", 256, 32_768, 8192),
        ("100k", 128, 102_400, 2048),
    ):
        result[workload] = [
            {
                "backend": "sglang",
                "dataset_name": "random",
                "request_rate": "inf",
                "max_concurrency": count,
                "completed": count,
                "total_input_tokens": count * prompt,
                "total_output_tokens": count * output,
                "duration": 100,
                "input_lens": [prompt] * count,
                "output_lens": [output] * count,
            }
            for _ in range(2)
        ]
    return result


def check(tmp_path, runs):
    args = [sys.executable, str(SCRIPT)]
    for workload, pair in runs.items():
        args.append(f"--{workload}")
        for role, record in zip(("native", "echo"), pair):
            path = tmp_path / f"{role}-{workload}.jsonl"
            path.write_text(json.dumps(record) + "\n")
            args.append(str(path))
    return subprocess.run(args, capture_output=True, text=True, check=False)


@pytest.mark.parametrize("details", [True, False])
def test_valid_fixed_lengths(tmp_path, runs, details):
    if not details:
        for pair in runs.values():
            for row in pair:
                del row["input_lens"], row["output_lens"]
    result = check(tmp_path, runs)
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("PASS") == 2


@pytest.mark.parametrize("workload", ["32k", "100k"])
def test_matching_short_prompts_are_invalid(tmp_path, runs, workload):
    for row in runs[workload]:
        row["total_input_tokens"] = row["completed"] * 1024
        del row["input_lens"], row["output_lens"]
    result = check(tmp_path, runs)
    assert result.returncode == 2
    assert workload in result.stderr and "total_input_tokens" in result.stderr


@pytest.mark.parametrize("role", [0, 1])
@pytest.mark.parametrize("field", ["input_lens", "output_lens"])
def test_wrong_lengths_with_the_right_sum(tmp_path, runs, role, field):
    lengths = runs["100k"][role][field]
    lengths[0] -= 1
    lengths[1] += 1
    result = check(tmp_path, runs)
    assert result.returncode == 2
    assert field in result.stderr


@pytest.mark.parametrize("incomplete", ["short", "missing"])
def test_incomplete_details(tmp_path, runs, incomplete):
    row = runs["32k"][1]
    if incomplete == "short":
        row["output_lens"].pop()
    else:
        del row["output_lens"]
    result = check(tmp_path, runs)
    assert result.returncode == 2
    assert "output_lens" in result.stderr


def test_valid_slower_run_reports_throughput_failure(tmp_path, runs):
    runs["100k"][1]["duration"] += 1
    result = check(tmp_path, runs)
    assert result.returncode == 1
    assert "FAIL" in result.stdout
