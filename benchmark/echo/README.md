# 在 HiSparse Decode 上运行 ECHO baseline

该实验面向 `deepseek-ai/DeepSeek-V4-Flash-0731` 和 `zai-org/GLM-5.2` 系列权重，使用 Linux、NVIDIA CUDA、FP8 Indexer K 和单步自回归解码。自定义核使用 SM89 及以上的 FP8 MMA 指令。具体模型的 Attention 和 MoE 后端也需要支持所用 GPU。运行时须加载本仓库的 Python 源码，并使用与此 SGLang 版本匹配的依赖和 CUDA JIT 编译环境。

实现对应论文 §4.1–4.2 的逐层缓存、§5.1 的 Decode 阈值预测，以及 §5.3 图 10 的融合流水线。论文 §5.2 的 Prefill 跨查询预取不在本实验范围。论文的吞吐结果来自作者的模型、硬件和工作负载，两个新模型需各自测量。[ECHO，OSDI 2026](https://www.usenix.org/conference/osdi26/presentation/liu-guangda)

## 部署和对照

沿用已有的 HiSparse PD 部署、权重、TP、KV 精度和 RDMA 配置，在 **Decode** 实例设置以下参数。Prefill 和 Decode 需对 KV 格式使用相同的模型配置。DeepSeek-V4 使用原生 C4 Attention 路径。GLM-5.2 的 FP8 KV 可使用两端匹配的 `flashmla_kv`。关闭 MTP，使用 PP=1、DCP=1 和默认的非池化 FP8 Indexer。部署步骤见 [HiSparse 指南](../../docs/docs/advanced_features/hisparse_guide.mdx)。

以下是一组可加到 Decode 启动命令的参数。

```bash
--disaggregation-mode decode \
--disable-radix-cache \
--enable-hisparse \
--max-running-requests 8 \
--hisparse-config '{"host_to_device_ratio":2,"echo_pool_size":"auto"}'
```

| 实验组 | Decode 配置 |
| --- | --- |
| 原生 HiSparse | 省略 `echo_pool_size` 或设为 `null`，沿用原有工作集配置。记录 GLM 原生 IndexShare 预取是否启用 |
| ECHO 共享池，仅按需召回 | 设置 `"echo_pool_size": "auto"` 或用正整数固定共享池容量。预取默认关闭 |
| ECHO 共享池和融合预取 | 使用同一池大小，显式设置 `"echo_prefetch_enabled": true` |

自动配池读取该 worker 划池前的物理槽数 `A` 和生效并发上限 `R`，每个请求预留一页（`P` 槽）用于写 KV。共享池取 `min(R × device_buffer_size, A − R × P − W)` 并向下按页对齐。纯 Decode 的 C4 路径取 `W=0`。例如 `A=152832, P=64, device_buffer_size=1536` 时，`R=256` 得到 136448 槽，`R=8` 得到 12288 槽。

能执行 prefill 的实例（含 P/D 角色切换）在 `W` 中按整页预留一条最长输入的 KV，输入上限取模型配置的上下文长度和 worker 逻辑容量的较小值。C4 每四个输入 token 存一条压缩 KV，GLM MLA 每个 token 存一条。MLA 页长为 1 时，`W` 还包含每个 decode 行所需的一个临时物理槽。启动日志列出各项槽数，若共享池放不下 `R × index_topk` 个位置则报错。显式整数沿用固定容量。

`echo_pool_size` 是每层共享的物理 token 槽数。C4 以**压缩后的 token** 计数。取值须按设备页对齐，并覆盖每个 worker 的最大同时解码请求数乘模型的 `index_topk`。设备池还要有空间容纳每个已接纳请求的一页新 KV 写入区，以及该部署的预填充工作区。做等显存比较时，将这些页、逐层元数据、跨层复用的预取暂存区和原生 HiSparse 的工作集一并计入。开启预取时，C4 为每个 batch 行分配一页、各层依次复用。每页含 64 个压缩 KV 槽，显存为并发上限乘以 C4 设备页的实际字节数（含对齐）；64 是本移植的首版容量选择。GLM MLA 每行按模型的 `index_topk` 分配暂存槽。论文图 7 使用 α=0.5，本移植沿用这一平滑系数。

升级配置时，原先的 `echo_prefetch_fraction=0` 应替换为 JSON 布尔值 `"echo_prefetch_enabled": false`。原先启用预取的实验应删除旧键并设置 `"echo_prefetch_enabled": true`。服务启动时会拒绝含旧键的配置并提示迁移。

## 实现与测量

- 每层用预分配的空闲槽栈、最近访问步数和 Host ↔ GPU 双向映射管理共享池。精确 Top-k 先保护整个 batch 的命中槽，将不同的缺失 Host ID 压紧写入召回清单。全命中或空槽充足时跳过驻留槽扫描。需要淘汰时，在轮转窗口内按最近访问时间分桶，优先淘汰最久未命中的槽。窗口大小为池大小与 `max(2048, 8 × 所需淘汰数)` 的较小值。窗口内可淘汰项不足时从其余未受保护的槽补齐。请求结束时逐层归还驻留槽。
- Hopper C4 将每个请求原有的写页用作 64 槽环形缓冲。精确召回直接读取本轮 decode 写入且仍在窗口内的 KV，融合预取跳过这些位置。写满当前 32 槽半页后，backup stream 在该步所有层写完后批量复制各层的 value 和 scale。首个半页只复制实际写入的位置。调度流在即将覆盖某条在途记录或释放该请求的页时等待对应事件。DeepSeek-V4 retract 由 P 端重算前缀，可丢弃未提交的尾部。此机制同时用于 ECHO 的预取开启组和关闭组。
- 每个执行 Indexer 的层按请求保存第 k 大分数的 EMA。首次拿到完整的 k 个有效分数后初始化。DeepSeek-V4 C4 默认同时保存最近一次有效的精确第 k 大分数，下一步用它与 EMA 的较大值作为阈值。Hopper C4 开启预取并使用默认 SGL Top-k v2 时，由负责最终选择的线程在核内更新 EMA 和最近的精确分数。行长不足 k、填充行或第 k 大分数非有限时跳过更新。其他 Top-k 后端沿用选中后按索引取分的路径。GLM 继续使用 EMA。分数严格大于阈值的缺失项可进入临时 GPU 缓冲，同一行的多个 CTA 通过原子操作领取实际暂存槽，最多占满本行的物理容量。精确 Top-k 完成后，从暂存区或 Host 补齐必要 KV，丢弃未入选的预测。阈值偏低会增加传输，错误候选不会挤出共享池中原有的 KV。
- Hopper（H20/H100/H200）上，DeepSeek-V4 C4 单步 FP8 decode 默认使用 DeepGEMM。开启预取时，SGLang JIT 使用已安装的 `sgl-deep-gemm==0.2.3.post2` 头文件编译其 SM90 paged MQA 打分核的融合版本。原生调度按 256 个 KV 位置分工，四个计算 warpgroup 各处理一个 64-token 页。每页完成跨 lane 归约后，计算 warp 始终写出精确 logits。四个计算 warp 共用一次提交决定。暂存行有空槽且四级分数队列的下一格已释放时才提交本页。队列忙时直接计算下一页并重试。暂存行满时跳过该请求后续页的交接，切换请求后重新判断。预取 warp 取出分数即释放队列格，之后的 KV 搬运可与后续页打分重叠。KV 暂存槽在本层精确召回和清理后回收。打分端在结束时发布最终提交页数，预取 warp 消费完这些页后退出。随后仍对原生布局的 logits 执行精确 Top-k 和召回。显式选择其他 Hopper 打分后端时沿用所选后端，直接按需召回。
- GLM 和其他已支持架构上的融合预取沿用 16-token 分块的 FP8 MMA 实现，其归约顺序可能影响接近并列的分数。所有架构在关闭预取时均使用模型原生 paged Indexer，继续使用逐层共享池和精确召回。
- GLM 的 IndexShare 层复用模型传来的精确索引，在本层的 KV 池中完成召回。DeepSeek-V4 仅对 C4 KV 工作集执行上述流程，沿用 HiSparse 的独立 Indexer K、SWA 和 C128 路径。

## 验证

在仓库根目录运行。CPU 检查用 Triton 解释器执行元数据核。GPU 测试用真实的映射 Host 内存、随机重排的索引页和多请求执行融合打分，检查暂存占用及与关闭预取时的打分一致性，并在 CUDA Graph 重放后按字节比较召回的 KV。C4 的 value 与 scale 分区分别参与比较。Hopper 用例另对 32 头和 64 头直接调用原版 DeepGEMM，逐元素比较有效 logits 和精确 Top-k，并覆盖非整页行长、分块行的暂存容量、未备份位置及 CUDA Graph 填充行。

```bash
TRITON_INTERPRET=1 python -m pytest -c /dev/null -q test/manual/kernels/test_echo_cache.py test/manual/kernels/test_echo_c4_writeback.py
# 在装有本仓库 SGLang 和所需 CUDA 依赖的 NVIDIA 节点
python -m pytest -q test/manual/kernels/test_echo_cache.py test/manual/kernels/test_echo_c4_writeback.py
```

运行模型基准时，两种 ECHO 配置使用相同的请求、采样方式和并发，比较输出 token、逐步延迟和吞吐。对应论文图 18，分别记录不同上下文长度、batch size 和命中率下的 Indexer 时间、Guaranteed Recall 时间，以及两者的总时间。选择压缩后仍超过 Top-k 的上下文，并包括请求交错结束和槽位复用的批次。用 Nsight Systems 检查 Decode 图中的 indexer、recall 和 attention 顺序，用设备计数器或 profiler 确认带宽和时间。离线编译和 CPU 元数据测试无法给出端到端性能或精度结论。

### 淘汰 kernel 的 grid 对比

共享池初始化时，`_histogram` 和 `_candidates` 的 grid 均固定为 `min(32, ceil(池大小 / 256))` 个 block。CUDA Graph 重放时，各 block 按 grid 步长遍历当步的淘汰窗口。全命中或空槽足够时直接退出。窗口内可淘汰项不足时，候选选择再按同样的步长遍历窗口以外的槽。

以下单卡微基准使用 136,448 槽和 21 层。它对比每个 kernel 使用 16、32、64 和 533 个 block。533 是同一份内核代码按整个池大小发射的对照。32 是待真机验证的默认值。

```bash
env -u TRITON_INTERPRET python benchmark/echo/bench_eviction_grid.py --repeats 50
```

每种 grid 捕获一次 CUDA Graph，然后分别以 0、64 和 32,768 个待淘汰槽重放，覆盖全命中、2,048 槽窗口和全池窗口。脚本报告三道元数据操作（直方图、淘汰分界和候选选择）合计的每层耗时，单位为微秒，取多次重放的中位数。计数器复位在计时区间之外。端到端吞吐使用下节的 P/D 验收。

### DeepSeek-V4-Flash-0731 吞吐验收

此前使用 95% FULL 准入水位的 H100 实测中，同一共享池关闭预取为 **2977.205 tok/s**，PR #6 开启预取为 **2849.540 tok/s**，低约 4.29%。按当前默认的 90% 准入水位复测时，两组应使用相同负载、共享池容量和计时方式，仅切换 `echo_prefetch_enabled`。下表的原生 HiSparse 数字用于独立的缓存方案对照。

要同时测 C4 KV 搬运量，在 D 端的 `--hisparse-config` 中加入 `"echo_transfer_stats": true`。给 Python `bench_serving` 命令追加 `--echo-transfer-stats-url http://127.0.0.1:32072`，地址指向本次负载独占的 Decode 实例。客户端在预热后、计时前清零，在计时结束后读取一次。结果打印到终端并写入结果 JSONL 的 `echo_transfer_stats` 字段。自定义压测程序也可在相同边界分别 POST 到 D 端的 `/echo_transfer_stats/reset` 和 `/echo_transfer_stats/read`。

GPU 按 C4 层用 64 位整数累计实际预取条数 P、清理掉的预取条数 W、精确 Top-k 的唯一缺失条数 M。`echo_transfer_stats.per_layer` 中每项包含 `c4_layer_id`、`p`、`w` 和 `m`，按 C4 缓存池从 0 开始的 `compress_layer_id` 排列，零搬运的层也会列出。各 GPU 对应层的物理传输相加，TP 多个 rank 分别搬运同一条 KV 时，各计一笔。顶层 `p`、`w`、`m` 分别是各层计数之和，并用于计算以下三项。

| 字段 | 定义 |
| --- | --- |
| `wasted_kv_bytes` | 584 × W 字节，含 C4 value 和 scale |
| `wasted_kv_h2d_fraction` | W / (M + W)，总搬运为零时返回 0 |
| `on_demand_host_records` | M − (P − W)，精确召回中仍需从 Host 读取的条数 |

预热后若 `/reset` 失败，本轮在发送正式请求前停止。计时结束后若 `/read` 超时、返回 HTTP 错误或响应无法解析，客户端仍将完成请求数、耗时和 TPS 写入同一条 JSONL 记录，并在 `echo_transfer_stats_error` 中记录错误的 `type` 和 `message`。读取统计的等待时间不计入 TPS。

用同一版本做 C4 阈值对照时，在两次 D 端启动参数中分别设置 `"echo_c4_threshold": "ema"` 和 `"echo_c4_threshold": "max_ema_last"`（默认）。两组均设置 `"echo_prefetch_enabled": true` 并启用统计，保持暂存容量、共享池容量和请求相同。先比较无效预取占比，再比较按需补回条数和输出 TPS。分数阈值快速回落时，较高的门槛可能削减有用预取。

用同一 P/D 集群、TP=4、prompt、采样参数和计时方式分别跑原生和 ECHO。D 端保留原配置：`top_k=512`、`device_buffer_size=1536`、`host_to_device_ratio=10` 和 `swap_in_block_size=960`。原生组设置 `"echo_pool_size": null`。固定容量 ECHO 组设置 `echo_pool_size=136448`、`echo_alpha=0.5`，通过 `echo_prefetch_enabled` 做开关对照。两组沿用相同的 Decode 并发上限。每组预热，并为每次运行指定独立的 `bench_serving --output-file`。记录每组的峰值 running 和 retract，以及实际生成的 token 数。

ECHO 的 D 端对新请求预分配使用 90% 的逻辑 FULL 池准入水位。设备上已有请求时，接纳队首后须至少剩余 10% 的 FULL 槽（向上按逻辑页取整）。设备空闲时首个请求沿用原容量检查。已准入请求可继续生成并使用这部分余量，原有的 512-token 预留独立计算。

| 负载 | 并发 / 请求数 | 每请求输入 / 输出 token | 输入 token 总数 | 输出 token 总数 | 此部署已报告的原生输出 tok/s |
| --- | --- | --- | --- | --- | --- |
| 32K/8K | 256 / 256 | 32,768 / 8,192 | 8,388,608 | 2,097,152 | 2827.26 |
| 100K/2K | 128 / 128 | 102,400 / 2,048 | 13,107,200 | 262,144 | 392.42 |

先为输出创建目录。每份结果都须符合表中的并发、完成请求数和输入、输出总数。运行 `bench_serving` 时加上 `--output-details`，脚本会进一步检查 `input_lens` 和 `output_lens` 的条数及每条请求的长度。仅有汇总数据时，长度校验止于总数。

完成同机配对测试后，以下命令按实际输出 token 总数除以墙钟耗时逐组比较。两组均达到配对的原生吞吐时返回 0，任一组吞吐下降时返回 1，结果文件缺失或负载校验失败时返回 2。

```bash
mkdir -p results/hisparse results/echo
# 分别将四次 bench_serving 的单次 JSONL 输出写到以下路径
python benchmark/echo/check_throughput.py \
  --32k results/hisparse/32k.jsonl results/echo/32k.jsonl \
  --100k results/hisparse/100k.jsonl results/echo/100k.jsonl
```
