# SGLang-ECHO

基于 SGLang HiSparse 的 ECHO 复现，支持 DeepSeek-V4-Flash-0731 和 GLM-5.2。[实现与验证](benchmark/echo/README.md)

## 安装

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install --prerelease=allow -e ./python sglang-router mooncake-transfer-engine
```

## 启动 DeepSeek-V4-Flash-0731

将 `/path/to/model` 和 `mlx5_*` 换成本机的模型路径和网卡名。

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

在 Decode 终端选择一组配置，再运行下方启动命令。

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

## 32K/8K 吞吐测试

两组使用同一命令。测 HiSparse 时将输出文件名改为 `hisparse-32k8k.jsonl`，比较两份结果的 `output_throughput`（tok/s）。

```bash
python -m sglang.benchmark.serving --backend sglang \
  --base-url http://127.0.0.1:32073 --model /path/to/model --ready-check-timeout-sec 5400 \
  --dataset-name random-ids --tokenize-prompt --seed 42 --random-range-ratio 1 \
  --random-input-len 32768 --random-output-len 8192 \
  --num-prompts 256 --max-concurrency 256 --warmup-requests 1 \
  --output-details --output-file echo-32k8k.jsonl
```
