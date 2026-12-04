# SGLang-ECHO

An implementation of ECHO built on SGLang’s HiSparse.

## Installation

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install --prerelease=allow -e ./python sglang-router mooncake-transfer-engine
```

## Launch DeepSeek-V4-Flash-0731

Replace `/path/to/model` with your local model path and the `mlx5_*` entries with the network device names on your machine.

### Prefill

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m sglang.launch_server \
  --model-path /path/to/model --trust-remote-code --tp-size 4 \
  --moe-runner-backend marlin --mem-fraction-static 0.85 --disable-custom-all-reduce \
  --disaggregation-transfer-backend mooncake \
  --disaggregation-ib-device '{"0":"mlx5_9","1":"mlx5_8","2":"mlx5_7","3":"mlx5_6"}' \
  --reasoning-parser deepseek-v4 --tool-call-parser deepseekv4 \
  --host 0.0.0.0 --port 32071 --dist-init-addr 127.0.0.1:29531 \
  --chunked-prefill-size 4096 --disaggregation-mode prefill
```

### Decode

In the decode terminal, set `KV_CONFIG` to one of the two configurations below, then run the launch command in the same terminal.

**ECHO**

```bash
KV_CONFIG='{"top_k":512,"device_buffer_size":1536,"host_to_device_ratio":10,"swap_in_block_size":960,"echo_pool_size":"auto","echo_alpha":0.5}'
```

**HiSparse**

```bash
KV_CONFIG='{"top_k":512,"device_buffer_size":1536,"host_to_device_ratio":10,"swap_in_block_size":960}'
```

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 python -m sglang.launch_server \
  --model-path /path/to/model --trust-remote-code --tp-size 4 \
  --moe-runner-backend marlin --mem-fraction-static 0.85 --disable-custom-all-reduce \
  --disaggregation-transfer-backend mooncake \
  --disaggregation-ib-device '{"0":"mlx5_9","1":"mlx5_8","2":"mlx5_7","3":"mlx5_6"}' \
  --reasoning-parser deepseek-v4 --tool-call-parser deepseekv4 \
  --host 0.0.0.0 --port 32072 --dist-init-addr 127.0.0.1:29532 \
  --served-model-name deepseek-v4-flash --disable-radix-cache --disaggregation-mode decode \
  --enable-hisparse --hisparse-config "$KV_CONFIG" --enable-metrics --watchdog-timeout 1800
```

### Router

```bash
python -m sglang_router.launch_router --pd-disaggregation \
  --prefill http://127.0.0.1:32071 --decode http://127.0.0.1:32072 \
  --host 0.0.0.0 --port 32073 --request-timeout-secs 21600
```

## 32K/8K Throughput Benchmark

Run the command below for both configurations. For the HiSparse run, change the output filename to `hisparse-32k8k.jsonl`. Compare the `output_throughput` values (tok/s) in the two result files.

```bash
python -m sglang.benchmark.serving --backend sglang \
  --base-url http://127.0.0.1:32073 --model /path/to/model --ready-check-timeout-sec 5400 \
  --dataset-name random-ids --tokenize-prompt --seed 42 --random-range-ratio 1 \
  --random-input-len 32768 --random-output-len 8192 \
  --num-prompts 256 --max-concurrency 256 --warmup-requests 1 \
  --output-details --output-file echo-32k8k.jsonl
```
