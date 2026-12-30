---
title: "RL 训推权重同步机制：Megatron-Bridge、CUDA IPC 与 Mooncake 传输链路"
subtitle: "并行分片在线转换、五类转换加速优化、同卡显存句柄共享与跨机 RDMA 弹性更新"
date: "2026-12-30"
updated: "2026-12-30"
category: "post-training"
keywords: ["权重同步", "Megatron-Bridge", "CUDA IPC", "Mooncake", "NCCL"]
summary: "70B Dense 到 671B MoE 模型在每轮 RL 策略更新后，都需要将数百 GB 至 TB 级参数从多维并行训练拓扑同步到推理集群。转换层借助 mbridge 与 Megatron-Bridge 完成并行重组、布局拆分与在线量化，搬运层则分别依托共卡 CUDA IPC、跨机 NCCL 广播与 Mooncake RDMA 实现高吞吐更新。"
featured: false
---

一个 70B Dense 模型在 BF16 精度下占用约 $140\text{ GB}$ 参数空间。一个 671B MoE 模型（如 DeepSeek-V3/V3.1）在 BF16 下达到约 $1.34\text{ TB}$。万亿参数的 Kimi-K2 在 FP8 精度下也接近 $1\text{ TB}$。在强化学习后训练（PPO、GRPO、DAPO）的每个迭代步中，actor 完成梯度更新后，系统都必须把新版本参数同步到全部 rollout 推理引擎，才能生成对齐新策略的下一批轨迹。

Rollout 到 Trainer 方向搬运的是 token 轨迹与多模态样本，该方向的数据打包、Ray 传输与 TransferQueue 优化见 [RL 数据打包、Ray 传输与多模态流水线](/post/rl-data-packing-ray-transport-and-multimodal-pipeline)。Trainer 到 Rollout 方向的权重同步位于反向链路。它的单次搬运量达到数百 GB 至 TB 级，而且两端并行切分策略与张量内存排布高度不对称。

## 1. 权重同步的规模量级与双层解耦模型

### 1.1 TB 级参数同步的带宽估算与拓扑不对称性

单次全量权重同步的字节总量由参数规模 $N_{\text{param}}$ 与传输精度字节宽度 $b_{\text{dtype}}$ 共同决定：

$$
V_{\text{sync}} = N_{\text{param}} \times b_{\text{dtype}}
$$

在单源节点发送模型下，若发送端有效网络出口带宽为 $B_{\text{eff}}$，跨机同步耗时的理论下界为 $T_{\text{sync}} \ge V_{\text{sync}} / B_{\text{eff}}$。下表按理论带宽 $85\%$ 有效利用率估算常见模型在不同网络配置下的耗时下界，暂不计入格式转换与反序列化开销：

| 模型规模与传输精度 | 单次同步字节量 $V_{\text{sync}}$ | 单口 100 Gb/s NIC（$\approx 10.6\text{ GB/s}$） | 单口 400 Gb/s NIC（$\approx 42.5\text{ GB/s}$） | 8×400 Gb/s 多轨聚合（$\approx 340\text{ GB/s}$） |
| :--- | :---: | :---: | :---: | :---: |
| 7B Dense（BF16） | $\approx 14\text{ GB}$ | $1.32\text{ s}$ | $0.33\text{ s}$ | $0.04\text{ s}$ |
| 70B Dense（BF16） | $\approx 140\text{ GB}$ | $13.2\text{ s}$ | $3.29\text{ s}$ | $0.41\text{ s}$ |
| 235B MoE（BF16） | $\approx 470\text{ GB}$ | $44.3\text{ s}$ | $11.1\text{ s}$ | $1.38\text{ s}$ |
| 671B MoE（BF16） | $\approx 1{,}342\text{ GB}$ | $126.6\text{ s}$ | $31.6\text{ s}$ | $3.95\text{ s}$ |
| 1T MoE（FP8） | $\approx 1{,}000\text{ GB}$ | $94.3\text{ s}$ | $23.5\text{ s}$ | $2.94\text{ s}$ |

从数量级可以看到，如果千亿级 MoE 集群沿用单源 rank 0 串行推送或先落盘再加载，一次权重更新就会拖慢整个 RL 训练步数分钟。

带宽之外，另一重工程障碍来自训推并行拓扑与张量语义的不对称。训练引擎（Megatron-Core 或 FSDP2）需要容纳梯度、FP32 优化器状态与长序列激活，常启用 5D 或 6D 混合并行。这些维度包括数据并行 DP、张量并行 TP、流水线并行 PP、虚拟流水线并行 VPP、上下文并行 CP，以及专家并行 EP 与 ETP。推理引擎（vLLM、SGLang、TensorRT-LLM）追求低延迟自回归解码与大 KV Cache 空间，通常只启用较小的 TP、DP 与 EP，很少引入训练侧的 PP 或 VPP 切分。

即便两端使用相同卡数，参数在显存中的组织方式依然大相径庭：

- 训练侧按 PP stage 把网络层分布在不同节点，同一层内部按 TP 切分列或行，MoE 专家按 EP 分散在各卡。
- Megatron-Core 将注意力 Q、K、V 权重融合为交错排布的 `linear_qkv`，将 SwiGLU 门控与上投影融合为 `linear_fc1`。
- 训练侧常对词表维度按 TP 大小补零对齐（vocab padding），推理侧则要求截断回精确的 `vocab_size`。
- 推理侧多采用 Hugging Face 命名或推理框架自研融合布局，并常在 FP8、MXFP8 或 NVFP4 精度下持有量化权重与 scale 张量。

### 1.2 转换层与搬运层的正交边界

把权重同步拆成转换层与搬运层两个正交子系统，可以大幅降低分布式 RL 框架的耦合度。

转换层负责把训练框架内部的分布式分片状态，还原为推理引擎可识别的目标命名、张量布局与数据精度。它接收训练侧本地参数字典与并行拓扑元数据，输出按目标语义组织好的流式张量块。转换层内部会触发训练进程组内的集合通信，例如 PP 广播与 TP/EP `AllGather`，但它不关心最终数据走本地显存句柄还是跨机网络。

搬运层负责把转换层产出的张量块送入推理引擎参数槽位，并协调显存生命周期与在途请求状态。共卡部署时，搬运层在物理同卡的不同进程间交换 CUDA IPC 显存句柄，并通过 VMM 显存管理协调 `sleep` 与 `wake_up`。分离部署时，搬运层经由跨机 NCCL 广播、Mooncake RDMA、NVIDIA NIXL 或 Ray Direct Transport 把数据送达全部推理副本。

![RL 训推权重同步的双层解耦架构：转换层与搬运层正交边界示意图](./assets/rl-weight-sync-01-two-layer-architecture.svg)

| 层次 | 解决的核心问题 | 典型输入与输出 | 代表组件与实现 |
| :--- | :--- | :--- | :--- |
| 转换层（Conversion Layer） | 参数命名映射、融合投影拆分、MoE 专家解包、并行重切分、在线量化 | 训练并行分片 → 目标语义张量流 / 切片桶 | `mbridge`、`Megatron-Bridge`（已并入 `Megatron-LM`）、FSDP2 DTensor 映射器、`mcore_adapter` |
| 搬运层（Transport Layer） | 跨进程零拷贝传递、跨机高带宽分发、显存腾挪与 CUDA Graph 保活、弹性扩缩容与故障隔离 | 扁平化张量桶 → 推理引擎 `model.weight` 原地更新 | CUDA IPC + `CuMemAllocator`/`TorchMemorySaver`、NCCL Broadcast、Mooncake Transfer Engine、`checkpoint-engine`、NIXL、RDT |

两层解耦后，新增一个模型结构只需在转换层注册映射规则，不必改动任何传输协议。将集群从 NCCL 广播升级为 Mooncake RDMA 或 Direct Sharded P2P 时，模型转换逻辑也可以完整复用。

## 2. 转换层架构演进：mbridge 到 Megatron-Bridge 与 Unified Megatron-LM

### 2.1 在线桥接动机与 mbridge 的组件分工

早期将 Megatron-Core 接入 RL 框架时，工程团队通常只有两种做法。第一种是把 Megatron checkpoint 写回共享存储，再离线转成 HF 格式供 vLLM 或 SGLang 加载。这种方式会引入严重的磁盘读写开销。第二种是在每个 RL 框架内部手写模型专属的 `megatron_to_hf` 脚本。每当新架构发布，各框架都要重复适配一次。

开源项目 `ISEEKYAN/mbridge` 作为轻量桥接原型解决了这一问题。它允许训练进程直接从运行中的 Megatron-Core 模型流式导出 HF 权重，也支持在线把 HF 权重按并行策略切分加载进 Megatron-Core，省去中间落盘步骤。

从内部架构看，`mbridge` 将在线桥接拆分为四个子模块。

#### 自动发现与模型注册表

入口类 `AutoBridge` 提供 `from_pretrained()` 与 `from_config()` 接口。它读取 HF 配置中的 `model_type`，随后在全局 `_MODEL_REGISTRY` 字典中查找通过 `@register_model` 注册的桥接子类。

#### 并行状态封装

`ParallelStates` 类统一封装 Megatron 的全部并行维度与通信组句柄。它记录 `tp_size`/`tp_rank`、`pp_size`/`pp_rank`、`vpp_size`、`cp_size`、`ep_size`/`ep_rank` 与 `etp_size`/`etp_rank`，把转换逻辑与底层并行初始化隔离。

#### 桥接模板基类

基类 `Bridge` 向上暴露 `get_model()`、`load_weights()`、`save_weights()` 与流式生成器 `export_weights()`。一次在线导出沿固定流水线推进：先将局部层号映射为全局层号，再执行 PP 跨 stage 广播与 EP/TP `AllGather` 合并，最后完成张量布局拆分与 HF 名称映射。

#### 模型规则配置与格式转换器

不同模型子类维护各自的命名映射表与参数状态规则。这些规则标明每个张量的切分维度 `partition_dim` 以及转换模式，覆盖普通 TP 切分、QKV 融合重排、SwiGLU 门控拆分、MoE 专家合并与多模态视觉塔映射。

在线转换有两处极易触发静默精度错误。第一处是局部层号到全局层号的映射。启用 PP 与 VPP 后，单个 rank 持有的 `decoder.layers[idx]` 只是局部编号。在线导出必须读取每个层对象的 `layer.layer_number - 1` 还原全局索引，离线转换则按 `vpp_stage * pp_size + pp_stage` 累加前置 stage 层数。

第二处是融合权重在 TP 合并时的切分顺序。以 SwiGLU 的 `linear_fc1` 为例，Megatron-Core 在每个 TP rank 上把本分片的 `gate` 与 `up` 拼在同一张量内。若先沿 `dim=0` 把全部 TP 分片直接 `torch.cat` 再对半拆分，不同 rank 的 gate 与 up 会错位混排。正确做法是先对每个 TP 分片各自 `chunk(2)` 拆出局部 gate 与局部 up，再分别跨 TP rank 拼接。GQA 场景下的 `linear_qkv` 同理，它在每个 TP 分片内按 query group 交错存放 $[Q_g, K_g, V_g]$，必须先按 `(num_query_groups, q_per_kv + 2, head_dim, hidden_size)` 重塑再切片还原：

```python title="megatron_tp_merge_and_split.py"
import torch


def merge_tp_swiglu(tp_shards: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """每个 TP 分片内部存储 [gate_shard; up_shard]，须先拆后拼。"""
    gates, ups = [], []
    for shard in tp_shards:
        gate_local, up_local = torch.chunk(shard, chunks=2, dim=0)
        gates.append(gate_local)
        ups.append(up_local)
    return torch.cat(gates, dim=0), torch.cat(ups, dim=0)


def split_megatron_gqa_qkv(
    qkv_weight: torch.Tensor,
    num_attention_heads: int,
    num_query_groups: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """将 Megatron 交错排布的 linear_qkv 还原为独立 q/k/v 投影权重。"""
    hidden_size = qkv_weight.shape[1]
    q_per_kv = num_attention_heads // num_query_groups
    reshaped = qkv_weight.view(num_query_groups, q_per_kv + 2, head_dim, hidden_size)
    q_proj = reshaped[:, :q_per_kv, :, :].reshape(-1, hidden_size)
    k_proj = reshaped[:, q_per_kv : q_per_kv + 1, :, :].reshape(-1, hidden_size)
    v_proj = reshaped[:, q_per_kv + 1 :, :, :].reshape(-1, hidden_size)
    return q_proj, k_proj, v_proj
```

此外，词表嵌入 `word_embeddings.weight` 与输出头 `output_layer.weight` 在 Megatron 中常为满足 TP 整除在末尾补零。导出时必须按 `hf_config.vocab_size` 截断尾部填充，否则推理引擎加载会直接报形状错误。

### 2.2 从社区原型到 NVIDIA Megatron-Bridge 与 Unified Megatron-LM

`ISEEKYAN/mbridge` 验证了在线无盘桥接的路线，但它在 PEFT/LoRA、低精度导出与新架构适配上的扩展能力有限。在 2025 至 2026 年间，桥接层完成了两步清晰演进。

第一步是 NVIDIA 采纳 `mbridge` 设计并发布官方 `NVIDIA-NeMo/Megatron-Bridge`。`ISEEKYAN/mbridge` 仓库 README 已明确标注废弃状态，停止支持新模型，并将社区引导至 `Megatron-Bridge`。官方仓库在 `src/megatron/bridge/models/conversion/` 下重构了强类型的 `MegatronParamMapping` 子类族：

- 常规并行映射涵盖 `DirectMapping`、`ColumnParallelMapping`、`RowParallelMapping`、`ReplicatedMapping` 与 `AutoMapping`。
- 融合算子映射涵盖 `QKVMapping`、`QKVGMapping`、`GatedMLPMapping`、`MambaInProjMapping` 以及线性注意力专用 `GDNLinearMapping`。
- 稀疏专家映射提供 `FusedExpertMapping` 与 `FusedGatedExpertMapping`。
- 扩展模块补齐了原生 PEFT/LoRA 导出（`peft_bridge.py`）与 Transformer Engine FP8/MXFP8 直出（`fp8_export.py` 中的 `FP8ExportLayout`）。

针对 RL 权重同步，`Megatron-Bridge` 用 `AutoBridge.get_conversion_tasks(model)` 将映射规划与实际张量搬运解耦，并在 `export_hf_weights()` 中提供 `cpu` 与 `current_pp_stage_only` 参数。开启 `current_pp_stage_only=True` 后，每个 PP stage 只导出本地持有的网络层，避免所有 rank 重复汇聚全模型。

第二步发生在 2026 年 12 月。独立仓库 `NVIDIA-NeMo/Megatron-Bridge` 转为只读归档，全部桥接代码并入统一主仓 `NVIDIA/Megatron-LM` 下的 `megatron/bridge/` 目录。这次合并消除了 `Megatron-Core` 与桥接库之间的跨仓版本错配，让训练引擎、权重桥接与 RL 接口在同一发布周期内同步维护。

下表总结主流开源 RL 框架在 2026 年底对桥接层的接入状态：

| 框架 | 当前桥接层主干实现 | 说明与演进状态 |
| :--- | :--- | :--- |
| NeMo-RL | 原生 `Megatron-Bridge` | 直接集成 `Megatron-Bridge` 工作区，提供完整的 `AutoBridge` 导入与在线 refit 流水线 |
| verl | `Megatron-Bridge` + `mbridge` 兼容 | MoE、`delta_sharded` 与 `sharded_p2p` 探针等新链路已基于 `Megatron-Bridge` 构建 |
| Slime / Miles | `HfWeightIteratorBridge` + 直接转换器 | Miles 通过 `AutoBridge` 与 `miles_plugins/megatron_bridge` 接入官方桥接，并保留 `mbridge` 与直转插件 |
| AReaL | `bridge_type: megatron-bridge` 与 `mbridge` 并存 | 文档推荐新 GPU 流程选用 `megatron-bridge` 以支持 PEFT/LoRA 与 MTP，`mbridge` 仅作兼容保留 |
| ROLL | `mcore_adapter`（`ModelConverter`） | 使用自研 Megatron 适配层完成权重汇聚与 HF 转换，同时支持 FSDP2 直转路径 |

## 3. 权重转换层的五类工程加速手段

在 235B 至 1T 规模的 MoE 模型上，如果逐个张量执行 `AllGather`、格式拆分与发送，转换层自身就会消耗数十秒并拉高显存峰值。当前开源 RL 框架与桥接库普遍叠加了五类转换加速手段。

### 3.1 流式分桶转换与转换-搬运流水线重叠

如果在同步起点一次性把整个 Megatron 模型转成完整 HF `state_dict`，训练进程必须在参数、梯度与优化器之外再腾出 $1\times$ 到 $2\times$ 全模型容量的 HBM。对于 70B 以上模型，这会直接导致 OOM。

流式分桶转换把导出器写成按字节预算切分的 Python 生成器。典型例子包括 `Megatron-Bridge` 的 `export_hf_weights()` 与 `Slime`/`Miles` 的 `get_hf_weight_chunks()`。系统设定固定桶上限 $B_{\text{bucket}}$，在 `verl`、`Slime` 与 `Miles` 中通常为 $256\text{ MB}$ 到 $1\text{ GB}$，在 `checkpoint-engine` 中默认上限为 $8\text{ GB}$。每凑满一个桶便立即产出并推入传输队列，发送完成后立刻释放或复用缓冲。

记单个桶的 GPU 转换耗时为 $t_{\text{conv}}$，搬运耗时为 $t_{\text{xfer}}$，总桶数为 $K = \lceil V_{\text{sync}} / B_{\text{bucket}} \rceil$。采用双缓冲（Double Buffering）重叠第 $k+1$ 桶转换与第 $k$ 桶传输后，峰值暂存显存被严格限制在 $2 \cdot B_{\text{bucket}}$。端到端耗时收敛为两阶段中的较慢项：

$$
T_{\text{pipe}} = t_{\text{conv}} + t_{\text{xfer}} + (K - 1) \cdot \max(t_{\text{conv}}, t_{\text{xfer}})
$$

以 470 GB 模型按 512 MB 分桶为例，总桶数 $K \approx 918$。只要 $t_{\text{conv}}$ 与 $t_{\text{xfer}}$ 量级接近，双缓冲流水线就能把转换等待基本隐藏在通信时间窗内。

![权重转换层的五类加速优化与双缓冲流式重叠时间线](./assets/rl-weight-sync-02-conversion-pipeline.svg)

### 3.2 扁平化连续大桶打包（Flattened Contiguous Bucket Packing）

MoE 模型的独立张量个数远超稠密模型。一个 61 层、每层 256 个路由专家、每专家含 3 个投影矩阵的模型，仅专家权重就超过 $45{,}000$ 个张量。逐张量发起 CUDA IPC 导出、Ray/ZMQ RPC 或 NCCL 广播时，每次调用的框架调度开销（约 $50$–$200\,\mu\text{s}$）与 Python 元数据序列化成本会累加到数十秒。细碎小消息也无法打满 NVLink 与 RDMA 带宽。

扁平化大桶把同批次内的上百上千个张量打包成单一连续 `uint8` 字节缓冲，再附带一份紧凑偏移表。SGLang 的 `FlattenedTensorBucket` 与 vLLM 的 `PackedIpcConsumer`/`packed_ipc_producer` 均采用这一机制。发送端将各张量经 `tensor.flatten().view(torch.uint8)` 依次写入连续显存，并记录 `(name, shape, dtype, start_idx, end_idx, numel)`。整桶只需一次句柄导出或一次大块传输，接收端拿到指针后按字节偏移零拷贝切回原形状视图。

如果每轮同步都反复向 PyTorch CachingAllocator 申请并释放数百 MB 连续显存，极易引发显存碎片。框架因此普遍配合持久化缓冲池。`Slime` 与 `Miles` 使用 `TensorBackuper` 维护常驻参数引用。`NeMo-RL` 的 `NIXLCheckpointEngine` 则按 `update_weights_bucket_memory_ratio`（默认单卡总显存的 $5\%$）在初始化阶段一次分配并注册两块固定传输缓冲，全生命周期循环复用。

### 3.3 GPU 端融合重排与消除全量 AllGather（Direct Sharded Resharding）

早期离线脚本常把张量拷回 CPU 再用循环切分专家权重，这会带来两次 PCIe 往返和单核 CPU 瓶颈。现代在线桥接将 QKV 解交织、SwiGLU 拆分与 GroupedGEMM 解包全部留在 GPU 执行，并用异步集合通信（如 `Slime` 的 `all_gather_params_async`）批量重叠小张量聚合。

更深层的瓶颈来自冗余聚合与冗余广播。在传统 `AllGather + Broadcast` 模式下，每个训练 TP/EP 组先重建完整矩阵，再把完整模型广播给所有推理 rank。一个 `TP=16, EP=16` 的推理 worker 实际只需 $1/16$ 的专家权重与 $1/16$ 的 TP 切片，却被迫接收 $100\%$ 网络流量并就地丢弃其余部分。

为消除这类冗余流量，2025 至 2026 年的多个框架转向了所有权感知的直接重切分（Direct Sharded Resharding）。这一路线包含三个关键环节。

第一是按 PP Stage 局部导出。`Megatron-Bridge` 的 `current_pp_stage_only=True` 与 `Slime` 的 per-PP 通信组（`slime-pp_{pp_rank}`）不再跨 PP 汇聚全模型，每个 PP stage 直接作为所辖层的独立发送源。

第二是推理侧所有权上报与干跑探测。首次同步前，每个推理 worker 上报自身的 `RolloutLayout`，声明 TP/PP/EP rank、层范围与本地常驻专家列表。对于按 TP 切分的权重，vLLM 的 `sharded_rdt_engine` 与 `verl` 的 `sharded_p2p` 在初始化时构造无底层显存的伪张量（如 `FakeRDTTensor`），干跑一次 `model.load_weights()`。引擎拦截所有 `narrow()` 与最终 `copy_()` 调用，记录每个推理 rank 真正保留的源切片坐标。

第三是点对点精准投递。训练侧每个 rank 依据缓存的切片路由表，仅把本地分片中与目标推理 rank 交叠的字节区间打包，通过单边 P2P RDMA（NIXL/HIXL/Mooncake）或定向 `nccl_reshard` 写入目标缓冲，跳过全局 `AllGather` 与全量广播。

在 `verl` 官方 `sharded_p2p` 基准中（B300 节点、400 Gb/s RoCE、GPUDirect RDMA、NIXL 1.4.1、vLLM 0.24.0、512 MB 桶），同步 Qwen3-235B-A22B（Megatron `TP4/PP2/CP2/EP8` → vLLM `TP16/EP16`）时，`nccl` 广播耗时 `21.7 s`，`nixl` 环形传输耗时 `21.1 s`，`sharded_p2p` 降至 `6.35 s`。在 16×H20 集群上，当训推 EP 对齐（`EP16 → TP8/DP2/EP16`）时，235B BF16 同步进一步压至 `2.42 s`，有效模型吞吐达到 `194.3 GB/s`。

### 3.4 发送前在线量化（Quantize-Before-Sync）

强化学习训练侧通常维持 BF16 权重与 FP32 主权重以保障更新精度。推理侧为了提升解码吞吐并腾出更多 KV Cache 空间，常采用 FP8（E4M3 块量化或 MXFP8）甚至 NVFP4/INT4 执行 rollout。低精度格式与微缩放布局详见 [TorchTitan 低精度训练：FP8、MXFP8 与 NVFP4](/post/torchtitan-low-precision-fp8-mxfp8-nvfp4)。

如果先同步 BF16 权重再让每个推理副本各自量化，网络字节量会多花 $2\times$ 到 $4\times$，且所有推理副本都在重复执行量化核函数。发送前在线量化把量化算子前移到转换层装桶阶段。训练侧拆分出目标布局后，直接在 GPU 完成低精度转换，并将量化权重与对应 scale 打包写入同一个传输桶。

上游仓库已形成多套工程实现。`Megatron-Bridge` 在 `fp8_export.py` 中定义了 `FP8ExportLayout`，严格区分普通 FP8 的 `float32` 块级 scale 与 MXFP8 的紧凑非 swizzle `uint8` scale。`Miles` 在 `HfWeightIteratorBridge` 中挂载了 `quantizer_fp8.py`、`quantizer_mxfp8.py`、`quantizer_nvfp4.py` 与 `quantizer_compressed_tensors.py`（对称 INT4 打包为 INT32），并按源参数名将权重与 scale 绑定为原子发送单元。`NeMo-RL` 在开启 `nvfp4_pertoken_rollout` 或 ModelOpt `real_quant` 时，通过 vLLM 原生 `reload_weights` 接口接收打包张量与 scale。

> [!WARNING]
> 触发条件：在未核验数值偏移的情况下开启 BF16 训练搭配 FP8/FP4 rollout 量化同步。失效结果：推理侧 `rollout_log_probs` 与训练侧重算概率之间的 KL 散度显著放大，可能引发策略梯度方差激增或训练发散。规避做法：上线前抽检训推概率偏移，并配合 [RL 中的训推一致性](/post/what-is-train-inference-consistency-in-rl) 所述的 Importance Sampling 修正与路由重放策略控制误差。

### 3.5 映射计划预编译与零拷贝张量视图

权重转换中的名称正则匹配、层号映射、目标切片路由与桶偏移排布只依赖模型结构与并行拓扑，在整个 RL 训练周期内保持静态。若每步都重新解析正则并重建元数据字典，Python CPU 开销会拖慢千亿 MoE 同步。

成熟引擎在 Step 1 编译好全部 `WeightConversionTask` 与 `RolloutLayout` 路由表，并生成带哈希摘要（plan key）的缓存计划。Step 2 起训练侧只发送极短的计划摘要与同步版本号，直接按静态偏移表执行拷贝与写入。

`verl` 的 `sharded_p2p` 实测数据显示了计划缓存的冷热差异。在 64 卡集群同步 Qwen3-235B 与 DeepSeek-V4.1-Flash（552B）时，Step 1 控制面元数据交换达 `345–567 MB` 并附带一次性探测编译耗时。从 Step 2 起控制面元数据降至 `1.18 MB`，稳态同步时间相比冷启动缩短 `33×` 到 `95×`。对于输入输出布局一致的参数（如 LayerNorm、Router 与未融合投影），映射层直接返回 `view` 或 `narrow` 零拷贝视图，仅在 QKV 重排与连续装桶时触发拷贝。

## 4. 共卡搬运层：CUDA IPC 零拷贝传递与 VMM 显存切换

在 8 至 128 卡的中小规模集群或强 on-policy 场景中，训练进程与推理引擎常采用共卡分时复用部署。权重无需经过跨机网卡，工程重点转为同卡跨进程显存共享与单卡 HBM 腾挪。

### 4.1 同卡跨进程 CUDA IPC 句柄传递全链路

共卡模式下，训练侧的 Megatron/FSDP worker 与推理侧的 vLLM/SGLang worker 绑定在同一物理 GPU 上，但运行在两个独立的操作系统进程中。由于 CUDA 虚拟地址空间按进程隔离，训练进程不能直接把 `tensor.data_ptr()` 交给推理进程访问。

跨进程共享同一块 HBM 依赖 CUDA IPC 句柄传递机制，整条路径包含五个步骤：

1. 训练侧转换层输出目标语义张量，经 `FlattenedTensorBucket` 或 packed buffer 拷贝至连续 GPU `uint8` 暂存桶。
2. 发送端调用 `torch.multiprocessing.reductions.reduce_tensor()`（封装 `cudaIpcGetMemHandle`）或 `MultiprocessingSerializer`，生成约 64 字节的 IPC 句柄，并附带物理 GPU UUID（`torch.cuda.get_device_properties(idx).uuid`）。
3. 控制面转发轻量句柄与偏移元数据，不发送任何权重字节流。在 `Slime`/`Miles` 中，同引擎对应的训练 rank 经本地 `Gloo` 通信组执行 `dist.gather_object()` 汇总句柄，再经 Ray RPC 调用 SGLang 的 `update_weights_from_tensor()`。在 `vLLM`、`NeMo-RL` 与 `checkpoint-engine` 中，发送端直接通过本地 ZeroMQ socket 传给推理 worker。
4. 推理 worker 按物理 GPU UUID 匹配句柄，把句柄内的逻辑 `device_id` 改写为本进程可见设备号，再调用 `rebuild_cuda_tensor()`（封装 `cudaIpcOpenMemHandle`）将发送端 HBM 映射到自身虚拟地址空间。
5. 推理引擎按偏移元数据从共享缓冲中切出各张量视图，执行 `load_weights()` 原地拷贝进模型参数槽位，完成后关闭视图并返回确认信号。

下面的精简代码展示扁平装桶打包与跨进程 IPC 设备号重映射的核心逻辑（对应 `SGLang`、`Slime` 与 `checkpoint-engine` 实现）：

```python title="cuda_ipc_bucket_handoff.py"
from dataclasses import dataclass
from typing import Any, Callable
import torch
from torch.multiprocessing.reductions import reduce_tensor


@dataclass
class TensorSliceMeta:
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    start_byte: int
    end_byte: int


def pack_and_export_ipc(
    named_tensors: list[tuple[str, torch.Tensor]],
) -> tuple[torch.Tensor, Any, list[TensorSliceMeta]]:
    """将多个 GPU 张量扁平打包为连续 uint8 桶并导出 CUDA IPC 句柄。"""
    metas: list[TensorSliceMeta] = []
    flat_views: list[torch.Tensor] = []
    offset = 0
    for name, t in named_tensors:
        raw = t.contiguous().view(-1).view(torch.uint8)
        nbytes = raw.numel()
        metas.append(TensorSliceMeta(name, tuple(t.shape), t.dtype, offset, offset + nbytes))
        flat_views.append(raw)
        offset += nbytes
    bucket = torch.cat(flat_views, dim=0)
    # 必须保持 bucket 存活直到消费端完成 copy_
    ipc_handle = reduce_tensor(bucket)
    return bucket, ipc_handle, metas


def attach_and_unpack_ipc(
    ipc_handle: tuple[Callable[..., torch.Tensor], tuple[Any, ...]],
    local_device_id: int,
    metas: list[TensorSliceMeta],
) -> dict[str, torch.Tensor]:
    """推理进程按本地设备号打开 IPC 句柄并零拷贝还原参数视图。"""
    rebuild_fn, args = ipc_handle
    remapped_args = list(args)
    remapped_args[6] = local_device_id  # 修正跨进程 CUDA_VISIBLE_DEVICES 差异
    shared_bucket = rebuild_fn(*remapped_args)
    return {
        m.name: shared_bucket[m.start_byte : m.end_byte].view(m.dtype).view(m.shape)
        for m in metas
    }
```

这里的“零拷贝”特指跳过主机内存（CPU RAM）中转、PCIe 往返与跨机网络序列化。GPU 内部仍会发生一到两次片内 HBM 拷贝，包括训练参数写入 staging bucket 以及 staging bucket 拷入推理参数槽位。在 H100/H200/B200 硬件上，HBM 片内带宽达到 $3.35$–$8\text{ TB/s}$，这两次片内拷贝耗时远小于跨机网络传输。

### 4.2 基于 CUDA VMM 的显存腾挪与 CUDA Graph 保活

共卡部署最直接的约束是单卡 HBM 容量。单张 80 GB 或 141 GB GPU 无法同时驻留完整训练状态（权重、梯度、FP32 优化器与激活）与完整推理状态（推理权重、超大 KV Cache 与 CUDA Graph 工作区）。

若每轮切回训练前都销毁推理进程、训练后再冷启动重建，模型初始化、算子 JIT 编译与 CUDA Graph 捕获会浪费数十秒。vLLM 因而实现 `sleep(level=1/2)` 与 `wake_up(tags=...)`（底层为 `CuMemAllocator`），SGLang 生态实现 `release_memory_occupation` 与 `resume_memory_occupation`（底层为 `TorchMemorySaver`）。

休眠唤醒的关键技术难点是保活 CUDA Graph。自回归解码依赖 CUDA Graph 消除核函数发射开销，而 CUDA Graph 在捕获时会把权重指针与 KV Cache 基址固化为 GPU 虚拟地址。若休眠调用传统 `cudaFree` 且唤醒重新 `cudaMalloc`，重新分配得到的虚拟地址通常会变化，导致已捕获的 CUDA Graph 失效或触发非法访存。

`CuMemAllocator` 与 `TorchMemorySaver` 通过 PyTorch 可插拔分配器调用底层 CUDA 虚拟内存管理（CUDA VMM）Driver API 解决该问题：

1. 初始化阶段调用 `cuMemAddressReserve` 预留固定虚拟地址区间，再调用 `cuMemCreate` 申请物理显存句柄，并通过 `cuMemMap` 绑定映射。
2. 进入训练阶段时调用 `cuMemUnmap` 与 `cuMemRelease` 归还物理显存给驱动，供同卡训练进程使用，同时保留预留虚拟地址不释放。vLLM `sleep(level=1)` 会先把权重卸载到 CPU 内存再解绑物理页。RL 权重同步场景下一轮一定会写入全新参数，调用 `sleep(level=2)` 直接丢弃旧权重与 KV Cache 物理页，省去卸载拷贝时间。
3. 训练更新完成后执行两阶段唤醒。先调用 `wake_up(tags=["weights"])` 或 `resume_memory_occupation(tags=["weights"])`，通过 `cuMemCreate` 与 `cuMemMap` 把新物理页重映射回原虚拟地址。此时 KV Cache 保持未映射，为训练侧留出转换与 IPC 缓冲空间。接着通过 CUDA IPC 写入新权重，释放或卸载训练侧状态，最后唤醒 `kv_cache` 并直接复用原有 CUDA Graph 启动 rollout。

![共卡模式下同卡跨进程 CUDA IPC 句柄传递与 VMM 两阶段唤醒时序](./assets/rl-weight-sync-03-colocated-cuda-ipc-vmm.svg)

### 4.3 共卡工程边界：句柄生命周期、VMM 兼容与同步屏障

共卡 CUDA IPC 在工程落地中有四条必须严守的边界约束。

#### 1. 句柄生命周期与 CUDA Stream 同步点

`cudaIpcOpenMemHandle` 只在消费端映射发送端物理页，既不会延长发送端 PyTorch 张量的引用计数，也不会自动插入跨进程流同步。如果训练侧在发送句柄后立刻复用或释放 `bucket`，或者装桶核函数尚未在发送端流上完成，推理侧就会读入脏数据甚至触发 `illegal memory access`。发送端必须在导出句柄前确保装桶流已完成，并等待推理侧完成全部 `load_weights()` 且返回 ACK 后，才可覆盖或释放该桶显存。

#### 2. CUDA VMM 分配器与传统 `cudaIpcGetMemHandle` 的兼容性约束

CUDA 驱动规范限制传统 `cudaIpcGetMemHandle` 仅适用于常规 `cudaMalloc` 显存。它无法导出由 `cuMemCreate`（CUDA VMM）或 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 分配的显存块，强行调用会报错。工程上存在两种可靠规避方案。

推荐方案是在普通 PyTorch 分配器上下文中分配发送端 IPC 暂存桶，关闭该上下文的 `expandable_segments`，并使其位于 `CuMemAllocator` 或 `TorchMemorySaver` 之外。推理侧打开 IPC 句柄后，再将数据拷入自身位于 VMM 空间内的模型权重张量。若业务确需跨进程共享 VMM 内存块本身，则需改用 `cuMemExportToShareableHandle`（指定 `CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR`）导出文件描述符，通过 Unix Domain Socket 的 `SCM_RIGHTS` 传递，再在消费端调用 `cuMemImportFromShareableHandle` 导入。

#### 3. 物理 GPU UUID 映射防错位

在 Ray 或多容器调度下，训练与推理进程看到的 `CUDA_VISIBLE_DEVICES` 顺序可能不一致。训练进程逻辑 `cuda:0` 可能与推理进程逻辑 `cuda:2` 对应同一物理卡。因此不能按逻辑 rank 编号打开句柄，必须以物理 GPU UUID（如 `GPU-<uuid>`）作为索引键，并在 `attach` 时将 `rebuild_cuda_tensor` 参数中的设备号改写为消费端本地编号。

#### 4. 暂停、清缓存与恢复顺序

共卡更新必须严格执行 `pause_generation → flush_cache → update_weights → continue_generation` 顺序。在途解码核函数绝不能与原地权重覆写并发执行。上一轮策略 $v_k$ 写入 RadixAttention 或 PagedAttention 前缀缓存的 KV Cache 必须清空，防止新策略 $v_{k+1}$ 误用旧策略算出的键值状态。

## 5. 分离式搬运层：NCCL 广播、Mooncake RDMA 与弹性同步

当模型规模超过 200B 或集群扩至数百上千张 GPU 时，训练与推理各自的最优并行拓扑和算力配比分化明显。训练侧常采用 `TP4/PP4/EP16`，推理侧常采用大批量 `TP8/EP16` 或 PD 分离。系统因此转向训推分离（Disaggregated）架构，让训练池与推理池物理隔离，通过 InfiniBand 或 RoCEv2 网络跨机同步权重。

### 5.1 无状态 NCCL 分桶广播与规模瓶颈

分离式架构最早落地的跨机方案是独立无状态 NCCL 通信组广播。训练集群与推理集群分属不同的 `torch.distributed` 默认进程组，不能直接调用全局 `dist.broadcast`。vLLM 的 `StatelessProcessGroup` 与 SGLang 的 `init_weights_update_group` 采用如下三步流程：

1. 训练侧源 rank 分配空闲 TCP 端口，通知全部推理引擎按 `world_size = N_rollout_gpus + 1`、`rank_offset` 从 1 递增接入，建立独立 NCCL 通信器。在 `Slime` 的 Megatron 后端中，每个 PP stage 各自建立一组 `"slime-pp_{pp_rank}"`，由该 stage 内 `DP=0, TP=0` 的 rank 担任源。
2. 发送每个参数桶前，源 rank 先获取全局 Ray 互斥锁（如 `rollout_engine_lock`），防止并发异步更新以错乱顺序进入 NCCL 内核导致死锁。随后通过 RPC 下发 `(names, dtypes, shapes)` 元数据，再执行 `dist.broadcast()`，结束后释放锁。
3. 推理侧根据元数据分配或复用接收缓冲，阻塞等待 `broadcast` 完成，最后把桶内张量拷贝进模型权重。

在固定拓扑的中小规模分离集群上，NCCL 广播代码简洁且能利用树状集合通信带宽。进入千卡规模后，它暴露出两类结构瓶颈。

第一是单源节点出口带宽受限。若全量参数都从单一训练 rank 0 广播，即便配备 400 Gb/s NIC（有效约 $42.5\text{ GB/s}$），发送 671B MoE 的 1.34 TB BF16 权重也需要超过 $31\text{ s}$。若仅配 100 Gb/s 链路，耗时会超过两分钟。多 PP 分组虽把源端分散到多个 stage，但组间仍需锁串行化或竞争推理侧入口带宽。

第二是静态通信组的弹性脆弱性。NCCL 通信器是强一致静态状态机。千卡级长稳 RL 训练中，一旦单台推理节点掉卡重启，或调度系统按负载动态扩容新推理副本，全局 NCCL 同步组就会失效甚至永久 hang 住。销毁并重建数百卡的 NCCL 通信器耗时可观，还会中断全部健康节点的在线采样。

![分离式权重同步拓扑对比：单源 Rank 0 NCCL 广播与所有权感知 Direct Sharded P2P](./assets/rl-weight-sync-04-nccl-vs-sharded-p2p.svg)

### 5.2 Mooncake Transfer Engine：单边 RDMA、多 NIC 聚合与故障隔离

针对静态集合通信在弹性与容错上的局限，源自 Kimi 生产体系的 `kvcache-ai/Mooncake`（USENIX FAST 2025 Best Paper）提供了 **Mooncake Transfer Engine**。它在 2025 至 2026 年成为分离式 RL 权重同步与 KV Cache 搬运的通用数据面底座。

Mooncake Transfer Engine 的机制建立在三个设计之上。

#### 1. 控制面与数据面解耦

每个参与进程初始化一个 `TransferEngine`（`engine.initialize(ip, "P2PHANDSHAKE", protocol, rdma_device)`），调用 `register_memory()` 或 `batch_register_memory()` 将 GPU 显存或锁页主机内存注册为 RDMA Memory Region。控制面只经由轻量 RPC 交换会话 ID、虚拟地址与字节长度。大块权重搬运全部走单边 GPUDirect RDMA `READ` 或 `WRITE`，对应 `batch_transfer_sync_read()` 与 `batch_transfer_sync_write()`。单边 RDMA 由网卡硬件直接读写远端已注册内存，无需远端 CPU 参与拷贝或同步。

#### 2. 多 NIC 拓扑感知与多轨聚合

8 卡 GPU 服务器通常配备 4 至 8 张 200G/400G RDMA 网卡（如 `mlx5_0` 到 `mlx5_7`），每张 GPU 与同一 PCIe Switch 下的本地 HCA 物理距离最短。若主机内存流量未绑定本地网卡而跨 NUMA 均摊到全部 HCA，实测带宽会大幅下滑，这也是 `Miles` 文档要求为每台主机显式设置 `MOONCAKE_DEVICE` 的原因。Mooncake Transfer Engine 允许每个 rank 绑定亲和的 RDMA 设备（或读取 `PS_P2P_STORE_RDMA_DEVICES` / `NCCL_IB_HCA`），多轨并发收发不同张量桶，充分跑满整机 RDMA 聚合带宽。

#### 3. 故障隔离与无中断弹性扩容

Mooncake Transfer Engine 维护的是按需点对点 RDMA 会话，不存在全局集合通信环。任意推理节点宕机或退出只会让指向该节点的单次传输返回错误，不会阻断其他健康节点。新扩容的推理节点启动后，只需注册自己的 `TransferEngine` 地址并拉取最新权重版本即可并入集群，存量推理服务保持零停顿。

2025 至 2026 年间，Mooncake 已广泛集成进主流开源 RL 与分布式通信栈：

- `MoonshotAI/checkpoint-engine` 采用 Mooncake Transfer Engine 作为 P2P 弹性同步数据面。
- `verl` 内置 `mooncake`（环形 P2P）与 `kimi_ckpt_engine` 两个后端，同时覆盖 NVIDIA GPU 与昇腾 NPU（通过 ACL 2 MiB 大页注册）。
- `Miles` 实现了基于 `batch_transfer_sync_write` 的 `MooncakeTransport` 权重同步与基于 Mooncake Store 的 rollout 数据传输。
- `ROLL`（`RollArt`，`arXiv:2512.22560`）与 `TorchTitan RL` 均引入 Mooncake 作为跨池权重与 KV 中继。
- `NVIDIA NIXL` 将 Mooncake 纳入官方后端插件，`PyTorch 2.16`（2026 年 12 月）更是将 Mooncake 直接引入 `torch.distributed._transport`，作为原生单边张量传输后端服务于训推权重同步。

### 5.3 `checkpoint-engine` 双模架构：Broadcast 流水线与 Mooncake P2P 弹性拉取

`MoonshotAI/checkpoint-engine`（伴随 Kimi-K2 技术报告 `arXiv:2507.20534` 开源）把集合通信高吞吐与 Mooncake P2P 弹性能力整合在了同一个轻量中间件里。核心组件 `ParameterServer` 与推理引擎共机部署，根据同步场景切换两种模式。

#### Broadcast 模式（稳态全集群同步刷新）

当一轮 RL 更新完成、需要向全集群推理卡推送新权重时，`ParameterServer._update_per_bucket()` 在 `ranks=None` 时进入 Broadcast 模式。源端先把分片权重注册在锁页主机内存中，中间件按空闲显存协商最大桶长（`PS_MAX_BUCKET_SIZE_GB` 默认上限 `8 GB`），将更新编排为三阶段流水线：

1. H2D 阶段把当前桶从锁页主机内存异步拷入 GPU `h2d_buffer`。
2. Broadcast 阶段通过 NCCL/HCCL 在各 `ParameterServer` 进程间广播该桶，写入一块与本地推理引擎共享的 CUDA IPC 缓冲（由 `TorchIPCHandler` 管理）。
3. Reload 阶段通过本地 ZMQ socket 通知同卡推理引擎（vLLM 或 SGLang），推理引擎按本卡 TP/EP 归属从共享 IPC 缓冲拷贝所需切片。

如果推理侧剩余 HBM 无法容纳双缓冲，`_detect_bucket_size()` 会自动回退为串行分桶，防止同步期 OOM。

#### P2P 模式（弹性扩容与故障节点无损恢复）

当存量推理实例正在处理线上 rollout，集群新增一批 GPU 或故障机重启归队时，系统传入目标 `ranks` 列表，自动切换为 Mooncake P2P 模式。存量实例的 `P2PStore` 已在 `mooncake.engine.TransferEngine` 中注册了主机内存里的权重分片。新实例直接调用 `batch_transfer_sync_read()` 从存量节点主机内存单边 RDMA 拉取权重，完全不干扰存量 GPU 计算。

为避免多个新节点集中打爆同一台源节点的网卡，`_assign_receiver_ranks()` 按源端与目标端的 RDMA HCA 拓扑构建矩阵轮转表，把分桶均衡分配到不同收发网卡对上，最大化聚合带宽。

![checkpoint-engine 双模同步架构：稳态三阶段 Broadcast 流水线与弹性 Mooncake P2P 拉取](./assets/rl-weight-sync-05-mooncake-checkpoint-engine.svg)

下表汇总 `MoonshotAI/checkpoint-engine` 官方基准实测数据（推理侧为 vLLM，括号内为动态协商的实测桶大小）：

| 模型与精度 | 集群与推理并行配置 | 元数据收集（GatherMetas） | Broadcast 模式耗时 | Mooncake P2P 模式耗时 |
| :--- | :--- | :---: | :---: | :---: |
| GLM-4.5-Air（BF16） | 8×H800，TP8 | $0.12\text{ s}$ | $3.47\text{ s}$（$3.02\text{ GiB}$） | $4.12\text{ s}$（$3.02\text{ GiB}$） |
| Qwen3-235B-A22B（BF16） | 8×H800，TP8 | $0.33\text{ s}$ | $6.22\text{ s}$（$2.67\text{ GiB}$） | $7.10\text{ s}$（$2.68\text{ GiB}$） |
| DeepSeek-V3.1（FP8） | 16×H20，TP16 | $1.17\text{ s}$ | $10.19\text{ s}$（$5.39\text{ GiB}$） | $11.80\text{ s}$（$5.41\text{ GiB}$） |
| Kimi-K2-Instruct（1T FP8） | 16×H20，TP16 | $1.33\text{ s}$ | $14.36\text{ s}$（$5.89\text{ GiB}$） | $17.49\text{ s}$（$5.91\text{ GiB}$） |
| DeepSeek-V3.1（FP8） | 256×H20，16×TP16 | $0.80\text{ s}$ | $11.33\text{ s}$（$8.00\text{ GiB}$） | $11.81\text{ s}$（$8.00\text{ GiB}$） |
| Kimi-K2-Instruct（1T FP8） | 256×H20，16×TP16 | $1.22\text{ s}$ | $16.04\text{ s}$（$8.00\text{ GiB}$） | $16.75\text{ s}$（$8.00\text{ GiB}$） |

从 16 卡扩展至 256 卡（16 倍推理副本），DeepSeek-V3.1（FP8）与 1T 参数 Kimi-K2（FP8）的同步耗时几乎保持常数，分别稳定在 `11.3 s` 与 `16.0 s` 左右。Mooncake P2P 模式耗时仅比全集群 Broadcast 多不到 1 秒。在 Kimi-K2 生产千卡集群中，该引擎将 1T 模型全量刷新控制在约 `20 s`。

### 5.4 四类跨机传输方案横向权衡：NCCL、Mooncake、NIXL 与 Ray Direct Transport

除 NCCL 广播与 Mooncake 之外，跨机搬运层在 2025 至 2026 年还发展出 **NVIDIA NIXL** 与 **Ray Direct Transport（RDT）** 两条路线。下表对比四类方案的核心差异：

| 传输方案 | 底层通信原语 | 典型数据流模式 | 弹性扩缩容与容错 | 硬件与生态支持 | 代表集成框架 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| NCCL Broadcast / Reshard | NCCL 双边集合通信（Ring/Tree Broadcast、All-to-All Reshard） | 训练源（单点或按 PP/切片）→ 全体推理副本 | 弱（节点增减需重建通信器，单点故障易致全局 hang） | NVIDIA GPU（昇腾对应 HCCL） | `Slime`、`NeMo-RL`（`nccl_reshard`）、`verl`、`AReaL`、`OpenRLHF` |
| Mooncake RDMA / `checkpoint-engine` | 单边 GPUDirect RDMA（`READ`/`WRITE`）+ Broadcast 双模 | 稳态走 Broadcast + IPC，扩容与恢复走多轨 P2P RDMA 拉取 | 强（P2P 会话隔离，支持无中断弹性扩容） | CUDA / ROCm / 昇腾 NPU，`PyTorch 2.16` 原生接入 | `checkpoint-engine`、`verl`、`Miles`、`ROLL`、`TorchTitan RL` |
| NVIDIA NIXL | 多后端统一传输层（UCX / UCCL / Mooncake 插件，支持 `MAX_RMA_RAILS=8`） | 单边 P2P `WRITE`/`READ`，支持 D2D、H2D、H2H 与分片直写 | 强（按同步轮次动态更新对端句柄，无全局静态通信组） | NVIDIA / AMD GPU（昇腾对应 HIXL 适配层） | `NeMo-RL`（`NIXLCheckpointEngine`）、`verl`（`nixl` 与 `sharded_p2p`）、`vLLM` |
| Ray Direct Transport（RDT） | Ray Actor 间零拷贝直连（绕过 CPU Object Store，底层走 NCCL/NIXL） | Pull-Based 按需拉取：推理侧借 `FakeRDTTensor` 录制切片计划精准拉取 | 中高（基于 Ray Actor 引用与直连通道动态绑定） | 深度集成 Ray 调度器与 vLLM `sharded_rdt_engine` | `vLLM`（Kimi-K2 BF16 在 48×8×H100 上同步约 `7.5 s`）、`SkyRL` |

工程演进的共同方向是从全量推送（Push-All Broadcast）转向按切片点对点直写或按需拉取（Direct Sharded P2P）。无论是 `verl` 基于 NIXL/HIXL 的 `sharded_p2p`，还是 `vLLM` 基于 RDT 的 `sharded_rdt_engine`，加速来源均由两部分叠加：一是让全部训练 rank 并行发送以打破 rank 0 单点 NIC 限制，二是按目标推理 rank 的 TP/EP 所有权精确过滤以消除跨卡冗余字节。

### 5.5 异步 RL 下的在途权重推进与版本协调

进入异步 RL 后，训练器发起权重同步时，推理集群往往仍有大量长序列请求正在解码。异步调度、staleness 流控与 Bypass Mode 修正的完整分析见 [异步 RL 系统架构对比：verl、AReaL、ROLL、NeMo-RL 与 Miles](/post/async-rl-architecture-evolution-verl-areal-roll-nemo-miles)。从搬运层与推理引擎配合的视角看，在途请求协调分为三种策略。

第一种是排空等待（Drain-Before-Sync）。推理引擎停止接新 prompt，等待全部在途请求解码结束后再执行权重刷新。这种做法保证每条轨迹严格出自单一权重版本，没有任何前缀重算浪费。但在长思维链与多轮工具调用场景下，少数慢请求会拖住整轮同步。

第二种是暂停截断与前缀续写（Pause / Abort + Flush + Resume）。控制器立即暂停或中止未完成请求，保留已生成 token 与逐 token `rollout_log_probs`，清空旧 KV Cache 并刷入新权重 $v_{k+1}$。恢复后，推理引擎对已生成前缀执行一次 Prefill 重建新权重 KV 状态再继续解码。这是 `verl colocate_async`、`Slime` 与 `AReaL` 处理长尾请求的常用方式。

第三种是版本标签驱动的异步滚动更新（Version-Tagged Rolling Pull）。依托 Mooncake P2P 或 NIXL 的节点隔离能力，推理副本分批滚动拉取新权重，全集群无需同时停顿。每个样本记录生成各片段时使用的 `weight_version`（例如 `Slime` 在 `Sample` 中维护 `weight_versions` 列表）。训练器据此计算 staleness，决定触发 Importance Sampling 修正还是丢弃超龄样本。

## 6. 主流开源 RL 框架权重同步实现对照

基于六个主流开源 RL 框架 2026 年主干源码，下表对照它们在转换层、搬运层与关键优化上的工程选型：

| 框架 | 转换层选型 | 共卡搬运路径 | 分离式搬运路径 | 典型特色与优化 |
| :--- | :--- | :--- | :--- | :--- |
| `verl` | `Megatron-Bridge`（兼容 `mbridge`）、FSDP2 DTensor | `naive`（CUDA IPC / 本地重排）、`sharded_p2p` | 统一 `CheckpointEngine`：`nccl`、`hccl`、`nixl`、`mooncake`、`kimi_ckpt_engine`、`sharded_p2p`、`delta_sharded` | 后端抽象最全，`sharded_p2p` 支持所有权感知直写与 `rank_local_bake` 计划缓存，兼容稀疏增量同步 |
| `Slime` / `Miles` | `Megatron-Bridge`（`HfWeightIteratorBridge`）+ 模型直转 + `mbridge` 插件 | `UpdateWeightFromTensor`（Gloo `gather_object` + `FlattenedTensorBucket` + CUDA IPC → SGLang） | `UpdateWeightFromDistributed`（per-PP NCCL + `rollout_engine_lock`）与 `Miles` `MooncakeTransport`（RDMA P2P） | 发送前在线量化链路齐全（FP8、MXFP8、NVFP4、INT4），`TensorBackuper` 常驻缓冲与 `TorchMemorySaver` 联动 |
| `NeMo-RL` | 原生 `Megatron-Bridge` + Automodel | ZMQ + CUDA IPC（vLLM/TRT-LLM）、Ray CUDA IPC（SGLang）、MCore wake-reshard | NCCL 广播、`nccl_reshard`、`NIXLCheckpointEngine`（多轨 UCX）、稀疏增量（`vllm_zmq_sparse` / `vllm_s3_sparse`） | 单一配置项 `refit_transport` 统一路由，`nccl_reshard` 与 `reload_weights` 原生支持 NVFP4 与 real-quant 刷新 |
| `AReaL` | `megatron-bridge`（推荐）与 `mbridge`（兼容默认）、FSDP | 本地权重驻留管理（`weight_residency`）与同机桥接 | `WeightUpdateController` + HTTP Gateway + XCCL/NCCL 广播与磁盘路径 | 独立权重更新控制网关，支持 SGLang/vLLM 多引擎代理与原生 MTP 投机解码头同步 |
| `ROLL` | `mcore_adapter`（`ModelConverter`）、FSDP2 `model_update` | `ModelUpdateGroup` + `MultiprocessingSerializer`（CUDA IPC） | 多组 NCCL 广播 + Mooncake Store 异步中继（`RollArt` 架构） | 面向多任务 Agentic 异构集群，支持多目标集群分组更新与按步频 `frequency` 节流同步 |
| `OpenRLHF` | DeepSpeed ZeRO-3 / FSDP 参数汇聚 | vLLM 原生 `weight_transfer_config: {"backend": "ipc"}` | vLLM 原生 `weight_transfer_config: {"backend": "nccl"}` | 轻量化接入 vLLM 标准 `start_weight_update` / `update_weights` / `finish_weight_update` 与 `reset_prefix_cache` |

对照可见，转换层正在向 `Megatron-Bridge`（已并入 `Megatron-LM`）与 PyTorch FSDP2 DTensor 集中，减少各框架重复维护模型映射表的成本。搬运层则通过统一插件接口（如 `verl` 与 `NeMo-RL` 的 `CheckpointEngine`、vLLM 的 `WeightTransferEngine`）分化为三条路径：共卡用扁平大桶 CUDA IPC，固定规模分离集群用 NCCL 广播或 `nccl_reshard`，大规模弹性与千亿 MoE 集群用 Mooncake RDMA、NIXL 或 RDT 的所有权感知 P2P 传输。

## 7. 工程选型边界与排障检查清单

### 7.1 架构与传输选型边界

设计 RL 权重同步方案时，应按模型参数量、集群规模与量化需求选择转换与搬运组合：

| 场景条件 | 推荐转换层配置 | 推荐搬运层配置 | 关键调优参数 |
| :--- | :--- | :--- | :--- |
| $\le 70\text{B}$、8–64 卡、追求高卡效与强 on-policy | `Megatron-Bridge`（`current_pp_stage_only=True`）或 FSDP2 分桶 | 共卡 `FlattenedTensorBucket` + CUDA IPC + `sleep(level=2)` 两阶段唤醒 | 桶大小 `256–512 MB`，关闭暂存桶上下文的 `expandable_segments` |
| $70\text{B}$–$235\text{B}$、固定分离集群、IB/RoCE 完备 | `Megatron-Bridge` + GPU 融合重排 + 预编译映射计划 | 多 PP 源 NCCL 广播、`nccl_reshard` 或 `checkpoint-engine` Broadcast | 控制 `update_weights_bucket_memory_ratio` 在 `0.05` 左右，多源并发加锁防乱序 |
| $> 235\text{B}$ MoE、数百至数千卡、需弹性扩容或容错 | `Megatron-Bridge` + 发送前 FP8/NVFP4 量化 + 干跑切片探针 | `checkpoint-engine`（Broadcast + Mooncake P2P）或 `sharded_p2p`（NIXL/Mooncake/RDT） | 显式绑定本地 RDMA HCA（`MOONCAKE_DEVICE` / `NCCL_IB_HCA`），开启多轨 `MAX_RMA_RAILS` |

### 7.2 上线前核验与故障排查清单

1. 检查共卡显存预算。确认训练峰值显存加上 $2 \times B_{\text{bucket}}$ 小于单卡可用 HBM，并验证推理引擎按 `weights → sync → kv_cache` 两阶段顺序唤醒。若同步期触发 OOM，优先下调 `--update-weight-buffer-size` 或 `PS_MAX_BUCKET_SIZE_GB`，不要先砍训练 batch size。
2. 检查 CUDA IPC 与 VMM 边界。若共卡同步报 `cudaErrorInvalidValue` 或 `illegal memory access`，先确认发送端暂存桶未分配在 `CuMemAllocator`、`TorchMemorySaver` 或 `expandable_segments:True` 空间内。再核对跨进程是否通过物理 GPU UUID 改写了本地设备号，并确认发送端等待消费端同步 ACK 后才复用缓冲。
3. 抽检 MoE 与融合投影数值。接入新模型后，在 Step 0 对比训练导出权重与原始 HF checkpoint 的 `max_abs_diff`。重点核验 SwiGLU 门控与上投影顺序、GQA QKV 解交织维度、词表 padding 截断以及本地专家到全局专家的映射，详细定位流程见 [RL 训练精度排查方法论](/post/rl-training-precision-debugging-methodology)。
4. 排查 NCCL 死锁与 RDMA 网卡亲和。分离式 NCCL 同步 hang 住时，检查是否缺少全局互斥锁导致多个 PP 组或异步步骤乱序调用 `dist.broadcast`，同时核对各推理引擎的 `rank_offset` 与 `world_size` 是否连续无重叠。启用 Mooncake 或 NIXL 跑 RDMA 时，确认已绑定与 GPU 同 PCIe Switch 的本地 HCA。
5. 分开统计 Step-1 冷启动与稳态耗时。Step 1 包含通信组初始化、RDMA Memory Region 注册与 `rank_local_bake` 切片计划编译，耗时会显著高于稳态。若 Step 2+ 仍偏慢，重点检查计划缓存是否生效、是否每步频繁调用 `empty_cache()` 或遗漏发送前在线量化。
6. 核验 KV Cache 刷新与版本一致性。确认每次权重覆写前均触发 `flush_cache` 或 `reset_prefix_cache`，并确认异步滚动更新下的每条轨迹准确携带对应 `weight_version`，防止旧策略前缀缓存混入新策略采样。

## 参考文献

1. NVIDIA NeMo Team. **[NVIDIA-NeMo/Megatron-Bridge & Unified Megatron-LM](https://github.com/NVIDIA/Megatron-LM)**. GitHub Repository, 2025–2026. — 官方 Megatron-Core 与 Hugging Face 双向桥接库，定义了 `AutoBridge`、`MegatronParamMapping`、`FP8ExportLayout` 与 RL 在线导出接口，于 2026 年 12 月正式并入 `NVIDIA/Megatron-LM`（原独立仓 `NVIDIA-NeMo/Megatron-Bridge` 已只读归档）。
2. ISEEKYAN. **[MBridge: Bridge Megatron-Core to Hugging Face / Reinforcement Learning](https://github.com/ISEEKYAN/mbridge)**. GitHub Repository, 2025. — 社区早期在线无盘权重桥接原型，其核心架构被 `Megatron-Bridge` 采纳并演进。
3. Ruoyu Qin, Zheming Li, Weiran He, Jialei Cui, Feng Ren, Mingxing Zhang, Yongwei Wu, Weimin Zheng, Xinran Xu. **[Mooncake: Trading More Storage for Less Computation — A KVCache-centric Architecture for Serving LLM Chatbot](https://arxiv.org/abs/2407.00079)**. USENIX FAST 2025 (Best Paper Award). — 提出 Mooncake 分离式架构与基于单边 RDMA 的高性能传输引擎，对应开源仓库 `kvcache-ai/Mooncake`。
4. Kimi Team. **[Kimi K2: Open Agentic Intelligence](https://arxiv.org/abs/2507.20534)**. arXiv:2507.20534, 2025. — 介绍万亿参数 MoE 模型 Kimi-K2 的 RL 训练基础设施与三阶段流水线权重广播机制，对应开源中间件 `MoonshotAI/checkpoint-engine`。
5. Moonshot AI. **[Checkpoint Engine: Lightweight Middleware for In-Place LLM Weight Updates](https://github.com/MoonshotAI/checkpoint-engine)**. GitHub Repository, 2025–2026. — 实现 `ParameterServer` 双模（Broadcast + Mooncake P2P）权重更新、CUDA IPC 共享与多模型多集群实测基准。
6. verl Contributors. **[verl Checkpoint Engine & Direct Sharded P2P Weight Synchronization](https://github.com/verl-project/verl/blob/main/verl/checkpoint_engine/README.md)**. GitHub Repository, 2025–2026. — 定义统一 `CheckpointEngine` 抽象，涵盖 `naive`、NCCL/HCCL、NIXL、Mooncake、`kimi_ckpt_engine` 与 `sharded_p2p` 实现及 235B/552B 实测基准。
7. THUDM & RadixArk. **[slime](https://github.com/THUDM/slime) & [Miles](https://github.com/radixark/miles)**. GitHub Repositories, 2025–2026. — 实现共卡 Gloo + `FlattenedTensorBucket` + CUDA IPC、分离式 per-PP NCCL、`MooncakeTransport` 以及发送前在线 FP8/MXFP8/NVFP4 量化同步。
8. NVIDIA NeMo-RL Contributors. **[NeMo-RL Weight Refit & Checkpoint Engines Design](https://github.com/NVIDIA-NeMo/RL/blob/main/docs/guides/refit.md)**. GitHub Repository, 2025–2026. — 详述 `refit_transport` 路由（CUDA IPC、NCCL、`nccl_reshard`、`NIXLCheckpointEngine`、稀疏增量）与 vLLM `reload_weights` 集成。
9. Wei Gao, Yuheng Zhao, Tianyuan Wu, Shaopan Xiong, et al. **[RollArt: Disaggregated Multi-Task Agentic RL Training at Scale](https://arxiv.org/abs/2512.22560)**. arXiv:2512.22560, 2025. — 对应开源仓库 `alibaba/ROLL`，探讨异构分离式 Agentic RL 架构及基于 Mooncake 的异步权重与状态流转。
10. AReaL & OpenRLHF Contributors. **[AReaL](https://github.com/areal-project/AReaL) & [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF)**. GitHub Repositories, 2025–2026. — 分别提供 `megatron-bridge` 后端与独立权重更新网关，以及基于 vLLM 原生 `weight_transfer_config`（IPC/NCCL）的轻量化同步实现。
11. vLLM & SGLang Contributors. **[vLLM Weight Transfer & CuMemAllocator](https://github.com/vllm-project/vllm)** & **[SGLang Weight Sync & FlattenedTensorBucket](https://github.com/sgl-project/sglang)**. GitHub Repositories, 2025–2026. — 实现基于 CUDA VMM 的推理引擎休眠唤醒、扁平大桶打包、`StatelessProcessGroup` 与 Ray Direct Transport 分片拉取引擎。
