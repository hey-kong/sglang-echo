"""Single-request GLM logits and logical DSA trace verification, plus lifecycle smoke."""

import argparse
import json
import os
import random
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def post(url, route, data):
    return urlopen(
        Request(
            url + route,
            data=json.dumps(data).encode(),
            headers={"Content-Type": "application/json"},
        ),
        timeout=21600,
    )


def prompt(n=4096):
    rng = random.Random(42)
    return [rng.randrange(1000, 30000) for _ in range(n)]


def payload(tokens, count):
    return {
        "input_ids": tokens,
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": count,
            "ignore_eos": True,
        },
    }


def request(url, n=4096, count=128):
    tokens = prompt(n)
    with post(url, "/generate", payload(tokens, count)) as response:
        result = json.load(response)
    ids = result["output_ids"]
    meta = result["meta_info"]
    require(
        len(ids) == count == meta["completion_tokens"] and meta["prompt_tokens"] == n,
        str(meta),
    )
    return {"prompt": tokens, "ids": ids}


def lifecycle(url):
    # Abort an in-flight request after a confirmed first emission, before reuse.
    rid = uuid.uuid4().hex
    with post(
        url, "/generate", dict(payload(prompt(), 128), rid=rid, stream=True)
    ) as stream:
        sent = False
        aborted = False
        for line in stream:
            if not line.startswith(b"data:") or line.strip() == b"data: [DONE]":
                continue
            meta = json.loads(line[5:])["meta_info"]
            if not sent:
                require(meta["id"] == rid, "request ID changed")
                with post(url, "/abort_request", {"rid": rid}):
                    sent = True
            if (meta.get("finish_reason") or {}).get("type") == "abort":
                aborted = True
        require(aborted, "no confirmed abort")
    with ThreadPoolExecutor(max_workers=4) as workers:
        previous = None
        for _ in range(2):
            jobs = [
                workers.submit(request, url, n, out)
                for n, out in ((4095, 1), (4096, 128), (4097, 64), (4033, 127))
            ]
            results = [job.result()["ids"] for job in jobs]
            if previous is not None:
                require(previous == results, "mixed-batch token mismatch on re-entry")
            previous = results
    print("abort and mixed re-entry verified")


def records(directory, start, end, mode):
    import torch

    worker = json.loads((directory / "worker.json").read_text())
    for key, value in {
        "tp": 4,
        "attn_tp": 4,
        "cp": 1,
        "attn_dp": 1,
        "dcp": 1,
        "moe_tp": 4,
        "ep": 1,
        "kv_dtype": "fp8_e4m3",
        "page": 64,
        "prefill": "flashmla_kv",
        "decode": "flashmla_kv",
        "mode": mode,
        "k": 2048,
        "sm": [9, 0],
        "packed_cutlass_layers": 75,
        "native_indexshare_copy": mode == "hisparse",
    }.items():
        require(
            worker[key] == value,
            f"{directory}: {key}={worker[key]!r}, expected {value}",
        )
    require(
        (worker["capacity"] > 0) == (mode in ("echo", "prefetch")),
        "wrong shared capacity",
    )
    layers = worker["layers"]
    require(
        layers.count("full") == 21
        and layers.count("shared") == 57
        and len(layers) == 78,
        "unexpected indexer_types",
    )
    seen = start
    for path in sorted(directory.glob("*.pt")):
        data = torch.load(path, map_location="cpu", weights_only=True)
        n = int(data["length"].item())
        if n < start or n >= end:
            continue
        require(seen == n, f"{directory}: expected length {seen}, got {n}")
        seen += 1
        yield worker, data
    require(seen == end, f"{directory}: incomplete trace, stopped before length {seen}")


def positions(row, layers, k, n):
    import torch

    pos = row["positions"]
    require(pos.shape == (len(layers), k), "missing Top-k rows")
    ordered = pos.sort(dim=1).values
    require(
        bool(((pos >= 0) & (pos < n)).all() and (ordered.diff(dim=1) > 0).all()),
        "invalid logical positions",
    )
    shared = torch.tensor([kind == "shared" for kind in layers])
    require(
        not shared[0] and torch.equal(pos[shared], pos[:-1][shared[1:]]),
        "IndexShare mismatch",
    )
    counts = row["counts"].long()
    require(
        bool(
            (counts >= 0).all()
            and (counts <= k).all()
            and (counts[shared, 0] == 0).all()
            and (counts[:, 2] <= counts[:, 0]).all()
            and (counts[:, 2] <= counts[:, 1]).all()
        ),
        "invalid stage, miss or staging-source counts",
    )
    return ordered


def compare(args, rank):
    from itertools import chain

    import torch

    target = json.loads((args.target / "request.json").read_text())
    ref = json.loads((args.ref / "request.json").read_text())
    require(ref["prompt"] == target["prompt"] == prompt(), "wrong prompt")
    require(len(ref["ids"]) == len(target["ids"]) == 128, "wrong output length")
    n = len(ref["prompt"])
    end = n + len(ref["ids"])
    tp = f"tp{rank}"
    baseline = records(args.ref / tp, n, end, "plain")
    candidate = records(args.target / tp, n + int(bool(args.prefill)), end, args.mode)
    if args.prefill:
        candidate = chain(records(args.prefill / tp, n, n + 1, "plain"), candidate)
    totals = torch.zeros(3, dtype=torch.long)
    maximum = 0
    for i, ((cfg, a), (other, b)) in enumerate(zip(baseline, candidate, strict=True)):
        at = f"{tp} step {i} prefix length {n + i}"
        require(cfg["layers"] == other["layers"], at + " layer layout")
        for data in (a, b):
            require(data["decode"] == (i > 0), at + " wrong phase")
            if i:
                require(data["input"].item() == ref["ids"][i - 1], at + " input ID")
            else:
                chunk = data["input"].tolist()
                require(
                    chunk and chunk == ref["prompt"][-len(chunk) :],
                    at + " prefill input",
                )
            require(
                bool(torch.isfinite(data["logits"]).all()), at + " nonfinite logits"
            )
        require(a["logits"].shape == b["logits"].shape, at + " vocabulary shape")
        diff = (a["logits"].float() - b["logits"].float()).abs().max().item()
        maximum = max(maximum, diff)
        if i:
            require(b["graph"] == (not args.eager), at + " wrong replay mode")
            left = positions(a, cfg["layers"], cfg["k"], n + i)
            right = positions(b, cfg["layers"], cfg["k"], n + i)
            if not torch.equal(left, right):
                layer = int((left != right).nonzero()[0, 0])
                raise ValueError(
                    f"{at} first logical Top-k mismatch layer {layer}, logit error {diff}"
                )
            totals += b["counts"].sum(0)
        require(
            ref["ids"][i]
            == target["ids"][i]
            == int(a["logits"].argmax())
            == int(b["logits"].argmax()),
            f"{at} greedy mismatch {ref['ids'][i]} vs {target['ids'][i]}, logit error {diff}",
        )
        require(diff <= args.atol, f"{at} logit error {diff} > {args.atol}")
    staged, misses, used = totals.tolist()
    require(
        (staged > 0) == (args.mode == "prefetch"),
        f"{tp} unexpected prefetch activity {staged}",
    )
    if args.mode == "prefetch":
        require(used > 0, f"{tp} no useful staging copies")
    if args.mode in ("echo", "prefetch"):
        require(misses > used, f"{tp} Guaranteed Recall not exercised")
    print(
        json.dumps(
            {
                "rank": rank,
                "steps": end - n,
                "max_abs_logit_error": maximum,
                "atol": args.atol,
                "staged": staged,
                "staged_used": used,
                "host_recall": misses - used,
            }
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("request", "lifecycle"):
        sub = actions.add_parser(name)
        sub.add_argument(
            "--url", default=os.environ.get("URL", "http://127.0.0.1:30000")
        )
        if name == "request":
            sub.add_argument("target", type=Path)
    sub = actions.add_parser("compare")
    sub.add_argument("ref", type=Path)
    sub.add_argument("target", type=Path)
    sub.add_argument("--prefill", type=Path)
    sub.add_argument(
        "--mode", choices=("plain", "hisparse", "echo", "prefetch"), required=True
    )
    sub.add_argument("--atol", type=float, default=0)
    sub.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    if args.action == "lifecycle":
        lifecycle(args.url)
    elif args.action == "request":
        with (args.target / "request.json").open("x") as file:
            json.dump(request(args.url), file)
    else:
        import torch

        torch.set_num_threads(1)
        for rank in range(4):
            compare(args, rank)


if __name__ == "__main__":
    main()
