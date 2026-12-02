"""Compare the two matched bench_serving runs for each DeepSeek-V4 workload."""

import argparse
import json
import math
from pathlib import Path


def read_result(path, concurrency, output_len):
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    if len(lines) != 1:
        raise ValueError(f"{path}: expected one bench_serving result per file")
    row = json.loads(lines[0])
    for name, expected in (
        ("max_concurrency", concurrency),
        ("completed", concurrency),
        ("total_output_tokens", concurrency * output_len),
    ):
        if row[name] != expected:
            raise ValueError(f"{path}: expected {name}={expected}, got {row[name]}")
    if (
        row["total_input_tokens"] <= 0
        or not math.isfinite(row["duration"])
        or row["duration"] <= 0
    ):
        raise ValueError(f"{path}: invalid input count or wall time")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--32k", "--100k"):
        parser.add_argument(
            flag, nargs=2, type=Path, required=True, metavar=("HISPARSE", "ECHO")
        )
    args = vars(parser.parse_args())
    passed = True
    for label, concurrency, output_len in (("32k", 256, 8192), ("100k", 128, 2048)):
        try:
            if args[label][0].samefile(args[label][1]):
                raise ValueError("supply distinct native and ECHO result files")
            native, echo = [
                read_result(p, concurrency, output_len) for p in args[label]
            ]
            for name in (
                "backend",
                "dataset_name",
                "request_rate",
                "total_input_tokens",
            ):
                if native[name] != echo[name]:
                    raise ValueError(
                        f"mismatched {name}: {native[name]} vs {echo[name]}"
                    )
        except (KeyError, OSError, TypeError, ValueError) as exc:
            parser.exit(2, f"{label}: {exc}\n")
        ref = native["total_output_tokens"] / native["duration"]
        measured = echo["total_output_tokens"] / echo["duration"]
        ok = measured >= ref
        print(
            f"{label}  HiSparse {ref:.3f}  ECHO {measured:.3f} tok/s  {measured / ref - 1:+.2%}  {'PASS' if ok else 'FAIL'}"
        )
        passed &= ok
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
