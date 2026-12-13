"""Launch the GLM-5.3 TP4 baselines in an installed SGLang checkout."""

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

REVISION = "cb867a359aa39552f48f14f294a5f15418c97789"
MODES = ("plain", "hisparse", "echo", "prefetch")
WORKLOADS = {
    "4k128": (4096, 128),
    "32k512": (32768, 512),
    "32k8k": (32768, 8192),
    "100k2k": (102400, 2048),
}


def audit(model, *, metadata_only=False):
    """Pin the original metadata. Check shard headers without loading model weights."""
    for filename, digest in (
        (
            "config.json",
            "3b3ba4150f459cbcbd9f4d1b2ac2fbbc367f7315ce8375c01083b99a6a92242d",
        ),
        (
            "model.safetensors.index.json",
            "9e54706c66dca659a06db725e3265c37f063150ac71c194b167b44c16ede6415",
        ),
    ):
        data = (model / filename).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(
                f"{filename} differs from gpustack/GLM-5.3-W4A8@{REVISION}"
            )
    index = json.loads(data)
    shards = {}
    for name, file in index["weight_map"].items():
        shards.setdefault(file, set()).add(name)
    print(
        f"gpustack/GLM-5.3-W4A8@{REVISION} {len(shards)} files, {len(index['weight_map'])} keys, {index['metadata']['total_size']} bytes",
        flush=True,
    )
    if metadata_only:
        return
    for file, names in shards.items():
        with (model / file).open("rb") as stream:
            length = int.from_bytes(stream.read(8), "little")
            if not 0 < length < 100_000_000:
                raise ValueError(f"Invalid safetensors header: {file}")
            header = json.loads(stream.read(length))
            header.pop("__metadata__", None)
            if (
                header.keys() != names
                or max(t["data_offsets"][1] for t in header.values()) + 8 + length
                != os.fstat(stream.fileno()).st_size
            ):
                raise ValueError(
                    f"Missing or unexpected weights or truncated file: {file}"
                )


def sparse_config(mode, pool="auto", host_ratio=4):
    config = {
        "top_k": 2048,
        "device_buffer_size": 6144,
        "host_to_device_ratio": host_ratio,
        "swap_in_block_size": 960,
    }
    if mode in ("echo", "prefetch"):
        config.update(
            echo_pool_size=pool if pool == "auto" else int(pool),
            echo_alpha=0.5,
            echo_prefetch_enabled=mode == "prefetch",
        )
    return json.dumps(config, separators=(",", ":"))


def command(args):
    env = {}
    get = os.environ.get
    p, d, router = (
        get("P_PORT", "32071"),
        get("D_PORT", "32072"),
        get("ROUTER_PORT", "32073"),
    )
    host = get("BIND_HOST", "127.0.0.1")
    port = get("PORT", "30000")
    cmd = [sys.executable, "-I", "-m"]
    if args.role == "router":
        return env, cmd + [
            "sglang_router.launch_router",
            "--pd-disaggregation",
            "--prefill",
            f"http://127.0.0.1:{p}",
            "--decode",
            f"http://127.0.0.1:{d}",
            "--host",
            host,
            "--port",
            router,
            "--request-timeout-secs",
            "21600",
        ]
    model = get("MODEL_PATH")
    if not model:
        raise ValueError(
            "Set MODEL_PATH to the original gpustack/GLM-5.3-W4A8 directory"
        )
    n, out = WORKLOADS[args.workload]
    if args.role == "bench":
        return env, cmd + [
            "sglang.benchmark.serving",
            "--backend",
            "sglang",
            "--base-url",
            get("URL", f"http://127.0.0.1:{port}"),
            "--model",
            model,
            "--dataset-name",
            "random-ids",
            "--tokenize-prompt",
            "--random-input-len",
            str(n),
            "--random-output-len",
            str(out),
            "--random-range-ratio",
            "1",
            "--num-prompts",
            str(args.requests),
            "--max-concurrency",
            str(args.concurrency),
            "--seed",
            "42",
            "--temperature",
            "0",
            "--warmup-requests",
            "1",
            "--output-details",
            "--output-file",
            args.output,
        ]
    decode = args.role == "decode"
    ids = get("GPU_IDS", "4,5,6,7" if decode else "0,1,2,3")
    if len(ids.split(",")) != 4 or len(set(ids.split(","))) != 4:
        raise ValueError("GPU_IDS must specify exactly four distinct devices")
    env["CUDA_VISIBLE_DEVICES"] = ids
    if args.trace:
        env.update(
            SGLANG_DSA_TRACE_DIR=str(Path(args.trace).resolve()),
            SGLANG_DSA_FUSE_TOPK="0",
        )
    if args.role != "single":
        port = d if decode else p
    running = get("MAX_RUNNING", "4")
    cmd += [
        "sglang.launch_server",
        "--model-path",
        model,
        "--host",
        host,
        "--port",
        port,
        "--dist-init-addr",
        get("DIST_INIT_ADDR", "127.0.0.1:" + ("29532" if decode else "29531")),
        "--tp-size",
        "4",
        "--dp-size",
        "1",
        "--attn-dp-size",
        "1",
        "--attn-cp-size",
        "1",
        "--dcp-size",
        "1",
        "--pp-size",
        "1",
        "--ep-size",
        "1",
        "--attention-backend",
        "dsa",
        "--dsa-prefill-backend",
        "flashmla_kv",
        "--dsa-decode-backend",
        "flashmla_kv",
        "--dsa-paged-mqa-logits-backend",
        "deepgemm",
        "--kv-cache-dtype",
        "fp8_e4m3",
        # TpModelWorker reserves one position, then Scheduler.init_req_max_new_tokens
        # reserves another. Without this allowance the output is two tokens short.
        "--page-size",
        "64",
        "--disable-radix-cache",
        "--context-length",
        str(n + out + 2),
        "--max-running-requests",
        running,
        "--mem-fraction-static",
        get("MEM_FRACTION", "0.85"),
        "--enable-metrics",
        "--watchdog-timeout",
        "1800",
        "--disable-prefill-cuda-graph",
        "--random-seed",
        "42",
    ]
    if args.eager or args.role == "prefill":
        cmd += ["--disable-decode-cuda-graph"]
    else:
        cmd += [
            "--cuda-graph-backend-decode",
            "full",
            "--cuda-graph-max-bs-decode",
            running,
        ]
    if get("MAX_TOTAL_TOKENS"):
        cmd += ["--max-total-tokens", get("MAX_TOTAL_TOKENS")]
    if not decode:
        cmd += ["--chunked-prefill-size", get("CHUNK", "2048")]
    if args.role != "single":
        cmd += [
            "--disaggregation-mode",
            args.role,
            "--disaggregation-transfer-backend",
            "mooncake",
        ]
        if get("IB_DEVICE"):
            cmd += ["--disaggregation-ib-device", get("IB_DEVICE")]
    if args.mode != "plain":
        cmd += [
            "--enable-hisparse",
            "--hisparse-config",
            sparse_config(
                args.mode, get("ECHO_POOL_SIZE", "auto"), int(get("HOST_RATIO", "4"))
            ),
        ]
    return env, cmd


def check_benchmark(path, args):
    n, out = WORKLOADS[args.workload]
    result = json.loads(path.read_text())
    expected = {
        "completed": args.requests,
        "max_concurrency": args.concurrency,
        "total_input_tokens": n * args.requests,
        "total_output_tokens": out * args.requests,
        "input_lens": [n] * args.requests,
        "output_lens": [out] * args.requests,
    }
    for field, value in expected.items():
        if result.get(field) != value:
            raise ValueError(f"{path}: unexpected {field} for {args.workload}")
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "completed",
                    "duration",
                    "total_input_tokens",
                    "total_output_tokens",
                    "output_throughput",
                )
            }
        )
    )


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "role", choices=("single", "prefill", "decode", "router", "bench")
    )
    parser.add_argument("mode", nargs="?", choices=MODES)
    parser.add_argument("--workload", choices=WORKLOADS, default="4k128")
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--trace")
    parser.add_argument("--requests", type=int, default=16)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--output", default="results.jsonl")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.role in ("single", "decode"):
        if not args.mode or (args.role == "decode" and args.mode == "plain"):
            parser.error("Choose a mode. Only single accepts plain.")
    elif args.mode:
        parser.error("Mode applies to single or decode only")
    else:
        args.mode = "plain"
    return args


if __name__ == "__main__":
    args = parse()
    env, cmd = command(args)
    print(
        shlex.join([f"{key}={value}" for key, value in env.items()] + cmd), flush=True
    )
    if not args.dry_run:
        if "sitecustomize" in sys.modules:
            raise RuntimeError("Use a clean venv without sitecustomize")
        if args.trace and Path(args.trace).exists():
            raise ValueError("Choose a fresh trace directory")
        if args.role in ("single", "prefill", "decode"):
            audit(Path(os.environ["MODEL_PATH"]))
        child = os.environ.copy()
        for key in ("PYTHONPATH", "PYTHONHOME", "SGLANG_DSA_TRACE_DIR"):
            child.pop(key, None)
        if args.role == "bench":
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            if output.exists():
                raise ValueError("Choose a new output file for each run")
            subprocess.run(cmd, env=child | env, check=True)
            check_benchmark(output, args)
        else:
            os.execve(cmd[0], cmd, child | env)
