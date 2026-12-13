# GLM-5.3-W4A8 on H20 TP4

目标是原版 [gpustack/GLM-5.3-W4A8](https://huggingface.co/gpustack/GLM-5.3-W4A8/tree/cb867a359aa39552f48f14f294a5f15418c97789)，revision `cb867a359aa39552f48f14f294a5f15418c97789`。代码基于本仓库 SGLang v0.5.23，基线 commit `2e91abf`。无上游 tag 的源码安装可能报告 `0.0.0.dev0`，请同时记录 Git SHA。

**硬件验收待完成。** 当前可在 CPU 上检查配置、索引、合成分片、命令、部分缓存和重入逻辑。尚无 H20 全权重推理、独立参考 logits、CUDA Graph 回放、真实 Mooncake 传输或吞吐结果。

## 安装

从仓库根目录运行。使用 Linux、Python 3.12、CUDA 13 开发环境、Rust/Cargo、匹配的驱动及 RDMA 环境。每个终端激活同一个干净的 venv，模型目录不要放到 Python 搜索路径中。

```bash
unset PYTHONPATH PYTHONHOME
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e python sglang-router==0.3.2 mooncake-transfer-engine-cuda13==0.3.13.post1 pytest
export MODEL_PATH=/mnt/models/GLM-5.3-W4A8
hf download gpustack/GLM-5.3-W4A8 --revision cb867a359aa39552f48f14f294a5f15418c97789 \
  --local-dir "$MODEL_PATH" --exclude sitecustomize.py
git rev-parse HEAD
python -I -c 'import sglang, torch, sys; print(sglang.__file__, sglang.__version__, torch.__version__, torch.version.cuda); assert "sitecustomize" not in sys.modules'
export B=benchmark/echo/glm53
```

启动器会比对原始 config 和索引的 SHA-256，检查 141 个分片的文件长度与键名。完整下载约 400 GB。该检查不校验权重内容哈希。只运行 CPU 检查时可在下载命令中同时排除 `'*.safetensors'`，保留索引、tokenizer 和聊天模板。运行 `bash "$B/test_cpu.sh"` 查看测试与 dry-run。Hopper 上另跑以下用例。

```bash
python -m pytest -q -c /dev/null test/manual/kernels/test_echo_cache.py -k glm53
python -m pytest -q -c /dev/null test/registered/unit/mem_cache/test_decode_retraction_backup.py
```

## 单实例

每次启动一个服务。先用 `--eager` 排查加载和单步计算，再去掉该参数验证 Decode CUDA Graph。下列命令可追加 `--dry-run` 查看完整参数和 JSON。

```bash
python -I "$B/run.py" single plain --eager --trace traces/eager
python -I "$B/run.py" single plain --trace traces/plain
python -I "$B/run.py" single hisparse --trace traces/hisparse
python -I "$B/run.py" single echo --trace traces/echo
python -I "$B/run.py" single prefetch --trace traces/prefetch
```

默认 `GPU_IDS=0,1,2,3 PORT=30000 DIST_INIT_ADDR=127.0.0.1:29531`。TP、attention TP、MoE TP 均为 4。DP、attention DP、CP、DCP、PP 和 EP 均为 1。各组统一 FP8 E4M3 KV、64 槽页、DSA FlashMLA KV、greedy、seed 42，无 draft 或 MTP。保留原生 SM90 CUTLASS 路由专家实现，打包 INT4、分组 128、动态 FP8 激活。该实现的两个 GEMM 使用动态 tensorwise 激活尺度，配置声明的 token 粒度与其数值差异仍需独立参考验证。普通与共享专家线性层使用 128×128 block FP8。保持默认 MLA BMM 路径，192 维非 RoPE 头无法按每头 128 整块拆分。

| 模式 | 每个 D worker 的缓存 |
|---|---|
| `plain` | 单实例普通 SGLang |
| `hisparse` | Top-k 2048，device_buffer_size 6144，host_to_device_ratio 4，swap_in_block_size 960，使用原生 IndexShare 拷贝 |
| `echo` | 基础 JSON 加 `echo_pool_size="auto"`、`echo_alpha=0.5`、`echo_prefetch_enabled=false` |
| `prefetch` | 同一共享池，`echo_prefetch_enabled=true`，只有 full 层打分和预测，shared 层用本层 KV 做精确召回 |

省略或传 null 池大小保持 HiSparse。可设 `ECHO_POOL_SIZE=8192` 测试固定容量。默认 `MAX_RUNNING=4 MEM_FRACTION=0.85 HOST_RATIO=4 CHUNK=2048`。可设 `MAX_TOTAL_TOKENS` 限制缓存。auto 在各 rank 读取实际可用物理槽，扣除每请求一页私有写入和单实例的 prefill 空间，按页向下取整，目标为 6144 × MAX_RUNNING。低于 2048 × MAX_RUNNING 会报错。预取暂存区在池外按每行 2048 条分配，各层复用。还需为反向映射、图和 CUTLASS 工作区留显存。

单 rank 的 Host MLA 主体约为日志中 `host_slots × 78 × 656` 字节。每条含 FP8 latent 512 B、4 个 FP32 scale 和 BF16 RoPE 128 B。每 rank 若有 100 万 Host 槽约占 47.7 GiB，TP4 约 190.6 GiB，另外预留加载、页对齐、传输注册和系统内存。完整 Index K 在 GPU，full 层每页含 64×128 B 数据及 64×4 B scale。空间不足先下调 MAX_RUNNING，按 Host 余量下调 HOST_RATIO，核对日志的实际槽数并记录调整。所有组用同一并发和输入。

## 正确性

每个带 `--trace` 的服务只跑一个测试请求。日志包含输入、模型输出和 logits，使用隔离目录。启动后从另一终端按实际模式发送请求。每组用新目录，完成后等写盘或正常停服，再离线比较。

```bash
MODE=plain  # 分别替换为 eager、plain、hisparse、echo、prefetch
python -I "$B/check.py" request "traces/$MODE" --url http://127.0.0.1:30000
python -I "$B/check.py" compare traces/eager traces/plain --mode plain
for mode in hisparse echo prefetch
do
  python -I "$B/check.py" compare traces/plain "traces/$mode" --mode "$mode"
done
```

检查四个 TP rank 的 `worker.json`、75 个已重排的 CUTLASS 层、首步和后续 127 步采样前 logits、相同 token 前缀、greedy IDs、Decode 图回放及各层逻辑 Top-k。诊断统一使用 `SGLANG_DSA_FUSE_TOPK=0` 获取逻辑位置。检查 21 个 full 和 57 个 shared 层，按实际 indexer_types 验证跟随层复用同一组位置。prefetch 组必须观察到实际暂存、暂存命中及 Host 补回，计数取自 GLM 召回记录。首步来自 prefill，不拿它充当 Decode 图回放。比较目标为 eager 时加 `--eager`。

默认最大绝对误差容限为 0，作为逐位数值一致性的起点。若相同普通模型多次运行出现浮点差异，先保存重复测量的误差范围及首个差异位置，再显式指定 `--atol`，IDs 和位置集合仍严格一致。普通组和稀疏组共用加载器，仍需用独立实现或可信参考 logits 验证加载精度。GPU 单测独立计算已知分数，并逐字节对比两层的 KV、scale 和 RoPE。

另启不带 trace 的单实例，运行 `python -I "$B/check.py" lifecycle`，覆盖流式取消、跨页、提前结束、混合批次和重入。单独在服务启动前设置 `SGLANG_TEST_RETRACT=1 SGLANG_TEST_RETRACT_INTERVAL=47`，重跑混合请求并核对实际 retract 计数和输出。正式测试移除这两项环境变量。

## 真实 P/D

单机 8 张 H20，分别在三个服务终端启动 P、D、Router。每轮只选一条 D 命令。按实际拓扑设置 `IB_DEVICE`，例如 `mlx5_0,mlx5_1,mlx5_2,mlx5_3`，也可传 Mooncake 的 GPU 到网卡映射 JSON。端口可设 `P_PORT`、`D_PORT`、`ROUTER_PORT`，监听地址可设 `BIND_HOST`。

```bash
GPU_IDS=0,1,2,3 python -I "$B/run.py" prefill --trace traces/p

GPU_IDS=4,5,6,7 python -I "$B/run.py" decode hisparse --trace traces/d-hisparse
GPU_IDS=4,5,6,7 python -I "$B/run.py" decode echo --trace traces/d-echo
GPU_IDS=4,5,6,7 python -I "$B/run.py" decode prefetch --trace traces/d-prefetch

python -I "$B/run.py" router
```

为每轮 P 指定新的 trace 目录，比较时同步替换。保留两端日志和 /metrics，核对相同 bootstrap room 的发送、接收和 D 端实际缓存配置。P 的 MLA 页写入 D 的 Host，Index K 页按 D 的逻辑页写入 GPU。发生文本请求 retract 时 P 重算已提交前缀，D 回放边界 token。

```bash
export URL=http://127.0.0.1:32073
MODE=echo
python -I "$B/check.py" request "traces/d-$MODE"
python -I "$B/check.py" compare traces/plain "traces/d-$MODE" --mode "$MODE" --prefill traces/p
curl -fsS http://127.0.0.1:32071/metrics | grep kv_transfer_speed
curl -fsS http://127.0.0.1:32072/metrics | grep -E 'num_running_reqs|gen_throughput|num_retracted_requests'
```

只有 P 传输计数增量、D 接收日志和两端 trace 均匹配才记作真实 PD。两个独立副本可分别用 `GPU_IDS=0,1,2,3 PORT=30000` 和 `GPU_IDS=4,5,6,7 PORT=30001 DIST_INIT_ADDR=127.0.0.1:29532` 启动 single，客户端分别连接两个地址。独立副本、离线合成 KV 回放和真实 PD 分栏保存。

## 吞吐

所有服务重启并移除 `--trace`。客户端和各模型进程传相同的 `--workload`。单实例设置 `URL=http://127.0.0.1:30000`，PD 指向 Router。

```bash
URL=http://127.0.0.1:32073 python -I "$B/run.py" bench --workload 4k128 \
  --requests 16 --concurrency 4 --output results/pd-echo-4k128.jsonl
```

依次测试 `4k128`、`32k512`、`32k8k` 和 `100k2k`，输入/输出分别为 4096/128、32768/512、32768/8192 和 102400/2048。context length 取两者之和再加 2，抵消 TP worker 和 scheduler 各自预留的一个位置。预热 1 请求，正式计时从发出测量请求到全部结束。JSONL 校验逐请求长度、成功数和总量。端到端 output throughput 取实际输出总数除以 duration。

稳定 Decode TPS 单独记录 D 的连续 `Decode batch` 日志和 `sglang:gen_throughput`，只选 running 稳定且无预热、扩批或排空的区间，保留区间起止、实际生成量和平均并发。短负载没有稳态就标记缺失。逐档提高 MAX_RUNNING 和并发，记录最后一个无错误、无 retract 的并发值，每次变更都重测各模式。另存每卡加载峰值、常驻参数字节、实际池容量、后端、并行组、图捕获及回放证据和 retract 增量。
