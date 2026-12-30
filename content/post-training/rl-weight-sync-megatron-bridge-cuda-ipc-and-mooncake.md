---
title: "RL 训推权重同步机制：Megatron-Bridge、CUDA IPC、Mooncake 与同步期在线量化"
subtitle: "并行分片在线转换、六类搬运方案优缺点与实测速度对比，以及主流 RL 框架同步期量化实现"
date: "2026-12-30"
updated: "2026-12-30"
category: "post-training"
keywords: ["权重同步", "Megatron-Bridge", "CUDA IPC", "Mooncake", "NCCL"]
summary: "当 RL 后训练进入 2.74T MiniMax-M4 与 2.8T Kimi K3.1 Pro 等多万亿参数 MoE 级别，每轮策略更新都要跨不对称拓扑同步数 TB 权重与数十万张量。文章结合 6 张张量分发与协议时序 Mermaid 图，对比共卡 CUDA IPC、NCCL 广播、分片直连 P2P、Mooncake 与 checkpoint-engine 的优缺点和实测速度，并核查同步期 FP8、MXFP8、MXFP4 与 NVFP4 在线量化实现。"
featured: false
---

随着前沿后训练步入多万亿参数混合专家（MoE）时代，权重同步正成为决定 RL 迭代吞吐的首要瓶颈。2026 年公开的旗舰模型 **MiniMax-M4**（2.74T 总参数 / 66B 激活 / 384 路由专家）与 **Kimi K3.1 Pro**（2.8T 总参数 / 104B 激活 / 93 层 896 路由专家）在 BF16 精度下占用 $5.48\text{ TB}$ 至 $5.60\text{ TB}$ 参数空间，压缩到原生 FP4 或 MXFP4 后仍达 $1.49\text{–}1.55\text{ TB}$。相比早期的 70B Dense（BF16 仅 $140\text{ GB}$），以及 671B DeepSeek-V3.1（BF16 约 $1.34\text{ TB}$）和 1T Kimi-K2（FP8 约 $1\text{ TB}$），3T 级前沿 MoE 将单次同步字节量推高一个数量级，同时把独立专家张量数量拉到数万至二十余万级。在 PPO、GRPO、DAPO 或 CISPO 的每个迭代步中，actor 完成梯度更新后，系统必须把新版本参数高效送达全部 rollout 推理引擎，才能继续生成对齐新策略的轨迹。

Rollout 到 Trainer 方向搬运的是 token 轨迹与多模态样本，该方向的数据打包、Ray 传输与 TransferQueue 优化见 [RL 数据打包、Ray 传输与多模态流水线](/post/rl-data-packing-ray-transport-and-multimodal-pipeline)。Trainer 到 Rollout 方向的权重同步位于反向链路。它的单次搬运量达到数百 GB 至 TB 级，而且两端并行切分策略与张量内存排布高度不对称。

## 1. 权重同步的规模量级与双层解耦模型

### 1.1 TB 级参数同步的带宽估算与拓扑不对称性

单次全量权重同步的字节总量由参数规模 $N_{\text{param}}$ 与传输精度字节宽度 $b_{\text{dtype}}$ 共同决定：

$$
V_{\text{sync}} = N_{\text{param}} \times b_{\text{dtype}}
$$

一次端到端同步的总耗时由格式转换 $T_{\text{conv}}$、实际网络或显存搬运 $V_{\text{eff}} / B_{\text{eff}}$ 以及控制面与显存切换开销 $T_{\text{ctrl/mem}}$ 构成。启用流式双缓冲重叠后，总耗时近似满足：

$$
T_{\text{total}} \approx \max\!\left(T_{\text{conv}},\; \frac{V_{\text{eff}}}{B_{\text{eff}}}\right) + T_{\text{ctrl/mem}}
$$

其中 $V_{\text{eff}}$ 为实际发送字节量（受在线量化、分片过滤与稀疏增量影响），$B_{\text{eff}}$ 为链路有效带宽，$T_{\text{ctrl/mem}}$ 包含元数据交换、CUDA VMM 休眠唤醒、KV Cache 清空以及推理端量化重排耗时。下表按理论带宽 $85\%$ 有效利用率估算单源发送的纯网络耗时下界（$V_{\text{eff}} = V_{\text{sync}}$，暂不计入转换与控制开销）：

| 模型规模与传输精度 | 单次同步字节量 $V_{\text{sync}}$ | 单口 100 Gb/s NIC（$\approx 10.6\text{ GB/s}$） | 单口 400 Gb/s NIC（$\approx 42.5\text{ GB/s}$） | 8×400 Gb/s 多轨聚合（$\approx 340\text{ GB/s}$） |
| :--- | :---: | :---: | :---: | :---: |
| 70B Dense（BF16，早期基线） | $\approx 140\text{ GB}$ | $13.2\text{ s}$ | $3.29\text{ s}$ | $0.41\text{ s}$ |
| 235B MoE（BF16，如 Qwen3-235B） | $\approx 470\text{ GB}$ | $44.3\text{ s}$ | $11.1\text{ s}$ | $1.38\text{ s}$ |
| 671B MoE（BF16，如 DeepSeek-V3.1） | $\approx 1{,}342\text{ GB}$ | $126.6\text{ s}$ | $31.6\text{ s}$ | $3.95\text{ s}$ |
| 1T MoE（FP8，如 Kimi-K2） | $\approx 1{,}000\text{ GB}$ | $94.3\text{ s}$ | $23.5\text{ s}$ | $2.94\text{ s}$ |
| 1.6T MoE（BF16，DeepSeek-V4-Pro） | $\approx 3{,}200\text{ GB}$ | $301.9\text{ s}$ | $75.3\text{ s}$ | $9.41\text{ s}$ |
| 2.74T MoE（BF16，MiniMax-M4） | $\approx 5{,}480\text{ GB}$ | $517.0\text{ s}$ | $128.9\text{ s}$ | $16.1\text{ s}$ |
| 2.74T MoE（FP4/FP8 QAT，MiniMax-M4） | $\approx 1{,}550\text{ GB}$ | $146.2\text{ s}$ | $36.5\text{ s}$ | $4.56\text{ s}$ |
| 2.8T MoE（BF16，Kimi K3.1 Pro） | $\approx 5{,}600\text{ GB}$ | $528.3\text{ s}$ | $131.8\text{ s}$ | $16.5\text{ s}$ |
| 2.8T MoE（MXFP4，Kimi K3.1 Pro） | $\approx 1{,}490\text{ GB}$ | $140.6\text{ s}$ | $35.1\text{ s}$ | $4.38\text{ s}$ |

注：上表按各模型公开参数量与数据格式估算理论传输下界。其中 `MiniMax-M4` 混合 FP4/FP8 QAT 计入 384 路由专家 1D 块缩放 FP4、注意力与共享专家 FP8 及 scale 开销约 $1.55\text{ TB}$。`Kimi K3.1 Pro` 原生 MXFP4 按每 32 元素附 1 字节 E8M0 scale 折合 $0.531\text{ B/param}$ 约 $1.49\text{ TB}$。第 5.4 节再对照真实集群实测耗时。

从量级变化可以看出 3T 级前沿模型为何更容易卡在权重分发上。在 70B Dense 上，单口 400G NIC 只需 $3.29\text{ s}$。到了 2.74T `MiniMax-M4` 与 2.8T `Kimi K3.1 Pro` 级别，全量 BF16 经单口 400G NIC 串行推送需要超过两分钟（$128.9\text{–}131.8\text{ s}$），即便打满单节点 8×400G 多轨聚合也仍要 $16\text{ s}$ 以上。只有同时叠加**多源分片并发直连**与**同步期 FP4/MXFP4 在线量化**（将载荷压缩 $3.5\times\text{–}3.8\times$），才能把 3T 级模型拉回秒级刷新窗口。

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

在线转换有两处极易触发静默精度错误。第一处是局部层号到全局层号的映射。启用 PP 与 VPP 后，单卡持有的 `decoder.layers[idx]` 只是局部编号。在线导出须读取 `layer.layer_number - 1` 还原全局索引，离线转换则按 `vpp_stage * pp_size + pp_stage` 累加前置 stage 层数。

第二处是融合权重在 TP 合并时的切分顺序。Megatron-Core 在每个 TP rank 的 `linear_fc1` 内拼接局部 `gate` 与 `up`。若先跨 TP 执行 `torch.cat` 再对半拆分，不同 rank 的行会错位混排。正确顺序是先对每个分片 `chunk(2)` 再跨 TP 拼接。GQA 的 `linear_qkv` 在分片内按 query group 交错存放 $[Q_g, K_g, V_g]$，须先重塑为 `(num_query_groups, q_per_kv + 2, head_dim, hidden_size)` 再切片。词表嵌入 `word_embeddings.weight` 与输出头 `output_layer.weight` 则须按 `hf_config.vocab_size` 截断尾部 TP 补零。

```mermaid
%% caption: Megatron 3D/5D 并行分片经局部聚合、GPU 融合拆解到连续 uint8 装桶的张量变换流程
flowchart TD
    S0["训练侧本地分片 (PP / VPP / TP / EP)<br/>current_pp_stage_only=True 仅导出本 stage 层"] --> S1["层号重映射<br/>decoder.layers[idx] → layer.layer_number - 1"]
    S1 --> B1["GQA linear_qkv (QKVMapping)<br/>TP 局部 AllGather → view(G, q_per_kv+2, d, H)<br/>GPU 解交织为 q_proj / k_proj / v_proj"]
    S1 --> B2["SwiGLU linear_fc1 / MoE FusedGatedExpertMapping<br/>各 TP 分片先 chunk(2) 拆 gate 与 up 再跨 TP 拼接<br/>EP 本地专家解包并映射全局 expert_id"]
    S1 --> B3["词表与常规投影 (DirectMapping)<br/>word_embeddings / output_layer 截断至 vocab_size<br/>兼容张量直接返回零拷贝 view / narrow"]
    B1 --> B4["连续大桶打包 (FlattenedTensorBucket)<br/>tensor.flatten().view(uint8) 写入连续 GPU 缓冲<br/>附带 (name, shape, dtype, start, end) 偏移表"]
    B2 --> B4
    B3 --> B4
    B4 --> B5["移交搬运层 (CUDA IPC / Sharded P2P / NCCL / Mooncake)"]
```

下面的代码对应上述 GQA 与 SwiGLU 的核心拆解步骤：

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

### 2.2 从社区原型到 NVIDIA Megatron-Bridge 与 Unified Megatron-LM

`ISEEKYAN/mbridge` 验证了在线无盘桥接的路线，但它在 PEFT/LoRA、低精度导出与新架构适配上的扩展能力有限。在 2025 至 2026 年间，桥接层完成了两步清晰演进。

第一步是 NVIDIA 采纳 `mbridge` 设计并发布官方 `NVIDIA-NeMo/Megatron-Bridge`。`ISEEKYAN/mbridge` 仓库 README 已明确标注废弃状态，停止支持新模型，并将社区引导至 `Megatron-Bridge`。官方仓库在 `src/megatron/bridge/models/conversion/` 下重构了强类型的 `MegatronParamMapping` 子类族：

- 常规并行映射涵盖 `DirectMapping`、`ColumnParallelMapping`、`RowParallelMapping`、`ReplicatedMapping` 与 `AutoMapping`。
- 融合算子映射涵盖 `QKVMapping`、`QKVGMapping`、`GatedMLPMapping`、`MambaInProjMapping` 以及线性注意力专用 `GDNLinearMapping`。
- 稀疏专家映射提供 `FusedExpertMapping` 与 `FusedGatedExpertMapping`。
- 扩展模块补齐了原生 PEFT/LoRA 导出（`peft_bridge.py`）与 Transformer Engine FP8/MXFP8 直出（`fp8_export.py` 中的 `FP8ExportLayout`）。

针对 RL 权重同步，`Megatron-Bridge` 用 `AutoBridge.get_conversion_tasks(model)` 将映射规划与实际张量搬运解耦，并在 `export_hf_weights()` 中提供 `cpu` 与 `current_pp_stage_only` 参数。开启 `current_pp_stage_only=True` 后，每个 PP stage 只导出本地持有的网络层，避免所有 rank 重复汇聚全模型。

第二步发生在 2026 年 12 月。独立仓库 `NVIDIA-NeMo/Megatron-Bridge` 转为只读归档，全部桥接代码并入统一主仓 `NVIDIA/Megatron-LM` 下的 `megatron/bridge/` 目录（转换核心位于 `megatron/bridge/conversion/`）。这次合并消除了 `Megatron-Core` 与桥接库之间的跨仓版本错配，让训练引擎、权重桥接与 RL 接口在同一发布周期内同步维护。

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

以 470 GB 模型（235B BF16）按 512 MB 分桶为例，总桶数 $K \approx 918$。若升至 2.8T `Kimi K3.1 Pro` 的 BF16 权重（$\approx 5.60\text{ TB}$）按 1 GB 分桶，总桶数高达 $K \approx 5{,}600$，压成 MXFP4（$\approx 1.49\text{ TB}$）后仍需约 $1{,}490$ 桶。只要 $t_{\text{conv}}$ 与 $t_{\text{xfer}}$ 量级接近，双缓冲流水线就能把转换等待基本隐藏在通信时间窗内，并把峰值暂存显存牢牢钉在 $2 \cdot B_{\text{bucket}}$。

![权重转换层的五类加速优化与双缓冲流式重叠时间线](./assets/rl-weight-sync-02-conversion-pipeline.svg)

### 3.2 扁平化连续大桶打包（Flattened Contiguous Bucket Packing）

超大规模 MoE 模型的独立张量数量远超稠密模型。一个 61 层、每层 256 路由专家、每专家 3 投影的 671B 模型已超过 $45{,}000$ 个专家张量。到了 2026 年的 3T 级旗舰上，张量碎片化进一步放大：**`MiniMax-M4`**（68 层、每层 384 路由专家）的路由专家矩阵超过 $70{,}000$ 个，而 **`Kimi K3.1 Pro`**（93 层含 92 层 MoE、每层 896 路由专家、每专家 3 个 SiTU-GLU 矩阵）仅路由专家权重就达到 $92 \times 896 \times 3 = 247{,}296$ 个独立张量，计入 MXFP4 scale 后接近 50 万个张量。若逐张量发起 CUDA IPC 导出、Ray/ZMQ RPC 或 NCCL 广播，按每次 $50$–$200\,\mu\text{s}$ 发射开销估算，24.7 万个张量仅框架调度就要消耗 $12$–$49\text{ s}$，且细碎小消息无法打满 NVLink 与 RDMA 带宽。

扁平化大桶把同批次内的上百上千个张量打包成单一连续 `uint8` 字节缓冲，再附带一份紧凑偏移表。SGLang 的 `FlattenedTensorBucket` 与 vLLM 的 `PackedIpcConsumer`/`packed_ipc_producer` 均采用这一机制。发送端将各张量经 `tensor.flatten().view(torch.uint8)` 依次写入连续显存，并记录 `(name, shape, dtype, start_idx, end_idx, numel)`。整桶只需一次句柄导出或一次大块传输，接收端拿到指针后按字节偏移零拷贝切回原形状视图。

如果每轮同步都反复向 PyTorch CachingAllocator 申请并释放数百 MB 连续显存，极易引发显存碎片。框架因此普遍配合持久化缓冲池。`Slime` 与 `Miles` 使用 `TensorBackuper` 维护常驻参数引用。`NeMo-RL` 的 `NIXLCheckpointEngine` 则按 `update_weights_bucket_memory_ratio`（默认单卡总显存的 $5\%$）在初始化阶段一次分配并注册两块固定传输缓冲，全生命周期循环复用。

### 3.3 GPU 端融合重排与消除全量 AllGather（Direct Sharded Resharding）

早期离线脚本常把张量拷回 CPU 再用循环切分专家权重，这会带来两次 PCIe 往返和单核 CPU 瓶颈。现代在线桥接将 QKV 解交织、SwiGLU 拆分与 GroupedGEMM 解包全部留在 GPU 执行，并用异步集合通信（如 `Slime` 的 `all_gather_params_async`）批量重叠小张量聚合。

更深层的瓶颈来自冗余聚合与冗余广播。在传统 `AllGather + Broadcast` 模式下，每个训练 TP/EP 组先重建完整矩阵，再把完整模型广播给所有推理 rank。以 896 专家的 `Kimi K3.1 Pro` 或 384 专家的 `MiniMax-M4` 为例，当推理侧运行 `EP=64` 时，单张推理卡每层实际只持有 $1/64$ 的专家（14 个或 6 个专家），却在全量广播下被迫接收 $100\%$ 流量并就地丢弃 $98.4\%$ 的专家权重（`TP=16, EP=16` 下也会丢弃 $93.75\%$）。

为消除这类冗余流量，多个框架转向了所有权感知的直接重切分（Direct Sharded Resharding）。该路线包含三个环节：

1. 按 PP Stage 局部导出。`Megatron-Bridge` 的 `current_pp_stage_only=True` 与 `Slime` 的 per-PP 通信组（`slime-pp_{pp_rank}`）让每个 PP stage 仅作为所辖层的发送源，不跨 stage 汇聚全模型。
2. 所有权上报与干跑探测。首次同步前，各推理 worker 上报 `RolloutLayout`（TP/PP/EP rank、层范围与本地专家）。vLLM 的 `sharded_rdt_engine` 与 `verl` 的 `sharded_p2p` 用无显存伪张量（如 `FakeRDTTensor`）干跑 `model.load_weights()`，拦截 `narrow()` 与 `copy_()` 记录目标切片坐标。
3. 点对点精准直写。训练 rank 按缓存路由表仅打包本地分片与目标推理 rank 的交集区间，经多 NIC 单边 RDMA（NIXL/HIXL/Mooncake）或定向 `nccl_reshard` 并发写入目标缓冲。

```mermaid
%% caption: 分片直连张量分发（以 3T 级超多专家 MoE 的 sharded_p2p / sharded_rdt_engine 为例）的干跑路由与多 NIC 直写流程
flowchart TD
    subgraph S1["Step 1: 冷启动干跑规划 (控制面 345-567 MB)"]
        T1["各训练 Rank 上报本地分片坐标<br/>(PP 层范围, TP 切片, 384/896 专家 EP 归属)"] --> M1["交集路由匹配器<br/>对齐训练 (TP, EP) 与推理 (TP', EP')"]
        R1["各推理 Rank 上报 RolloutLayout<br/>用 FakeRDTTensor 干跑 model.load_weights()<br/>拦截 narrow() / copy_() 捕获精确切片"] --> M1
        M1 --> P1["编译并缓存静态路由表与 plan_key<br/>(src_rank, byte_slice) → (dst_rank, slot)"]
    end
    subgraph S2["Step 2+: 稳态并发张量分发 (控制面降至 1.18 MB)"]
        K1["仅交换极短 plan_key 与同步版本号"] --> T2["全部训练 Rank 并行切片装桶<br/>跳过全局 AllGather 与 Rank 0 汇聚"]
        T2 --> N1["多 NIC 单边 RDMA 并发直写<br/>(NIXL / HIXL / Mooncake)"]
        N1 --> R2["各推理 Rank 仅收本卡专家与 TP 切片<br/>避免 EP64 下 98.4% 冗余广播丢弃"]
    end
    P1 --> K1
```

在 `verl` 官方 `sharded_p2p` 基准中（B300 节点、400 Gb/s RoCE、GPUDirect RDMA、NIXL 1.4.1、vLLM 0.24.0、512 MB 桶），同步 Qwen3-235B-A22B（Megatron `TP4/PP2/CP2/EP8` → vLLM `TP16/EP16`）时，`nccl` 广播耗时 `21.7 s`，`nixl` 环形传输耗时 `21.1 s`，`sharded_p2p` 降至 `6.35 s`。在 16×H20 集群上，当训推 EP 对齐（`EP16 → TP8/DP2/EP16`）时，235B BF16 同步进一步压至 `2.42 s`，有效模型吞吐达到 `194.3 GB/s`。

### 3.4 发送前在线量化与稀疏增量压缩

当训练侧维持 BF16/FP32 参数而推理侧运行 FP8、MXFP8、NVFP4 或 INT4 时，将量化前移到转换层装桶阶段可把网络字节量直接压缩 $2\times$ 到 $4\times$，并省去推理侧多副本重复量化计算。这一机制涉及发送端与接收端放置权衡、scale 布局对齐、vLLM/SGLang 核函数重排以及训推 KL 偏移，第 6 节将对原理与各主流框架源码实现展开详细核查。

除精度压缩外，另一条正交压缩思路是**无损稀疏增量同步**（如 `verl` 的 `delta_sharded`、`NeMo-RL` 的 `vllm_zmq_sparse` / `vllm_s3_sparse`，以及 `MiniMax-M4` 的 Forge V2.0 **Checkpoint Service**）。在 RL 低学习率（如 $10^{-6}$）单步更新中，BF16 权重存在大量比特级未变动元素。`verl` 的 `delta_sharded` 让每个训练 rank 在本地将本卡分片与锁页内存快照做逐字节异或比对，仅收集并流式广播变化的 `(int32 位置索引, 新值)`，在 0.5B 到 235B 实测中相对全量广播取得 `1.3×` 至 `21×` 加速且逐比特一致。在 2.74T `MiniMax-M4` 的多教师 MOPD 生产场景中（`arXiv:2612.11484`，详见 [MiniMax-M4 后训练与 RL 设计](/post/minimax-m4-rl-mopd-forge)），40 多个领域专家同源微调自同一 SFT 权重，Forge V2.0 预计算并压缩的权重 Delta 仅占完整 3T checkpoint 的 `1%–10%`，实例经 RDMA 拉取后片上解压叠加，把 3T 专家切换从共享文件系统的 `100 s` 以上压到 `10 s` 以内。

### 3.5 映射计划预编译与零拷贝张量视图

权重转换中的名称正则匹配、层号映射、目标切片路由与桶偏移排布只依赖模型结构与并行拓扑，在整个 RL 训练周期内保持静态。若每步都重新解析正则并重建元数据字典，Python CPU 开销会拖慢千亿 MoE 同步。

成熟引擎在 Step 1 编译好全部 `WeightConversionTask` 与 `RolloutLayout` 路由表，并生成带哈希摘要（plan key）的缓存计划。Step 2 起训练侧只发送极短的计划摘要与同步版本号，直接按静态偏移表执行拷贝与写入。

`verl` 的 `sharded_p2p` 实测数据显示了计划缓存的冷热差异。在 64 卡集群同步 Qwen3-235B 与 DeepSeek-V4.1-Flash（552B）时，Step 1 控制面元数据交换达 `345–567 MB` 并附带一次性探测编译耗时。从 Step 2 起控制面元数据降至 `1.18 MB`，稳态同步时间相比冷启动缩短 `33×` 到 `95×`。对于输入输出布局一致的参数（如 LayerNorm、Router 与未融合投影），映射层直接返回 `view` 或 `narrow` 零拷贝视图，仅在 QKV 重排与连续装桶时触发拷贝。

## 4. 共卡搬运层：CUDA IPC 零拷贝传递与 VMM 显存切换

在 8 至 128 卡的中小规模集群或强 on-policy 场景中，训练进程与推理引擎常采用共卡分时复用部署。权重无需经过跨机网卡，工程重点转为同卡跨进程显存共享与单卡 HBM 腾挪。

### 4.1 同卡跨进程 CUDA IPC 句柄传递全链路

共卡模式下，训练侧的 Megatron/FSDP worker 与推理侧的 vLLM/SGLang worker 绑定在同一物理 GPU 上，但运行在两个独立的操作系统进程中。由于 CUDA 虚拟地址空间按进程隔离，训练进程不能直接把 `tensor.data_ptr()` 交给推理进程访问。

跨进程共享同一块 HBM 依赖 CUDA IPC 句柄传递，整条路径包含五个步骤：

1. 训练侧转换层把目标张量经 `FlattenedTensorBucket` 或 packed buffer 打包为连续 GPU `uint8` 暂存桶。
2. 发送端调用 `torch.multiprocessing.reductions.reduce_tensor()`（封装 `cudaIpcGetMemHandle`）或 `MultiprocessingSerializer`，导出约 64 字节句柄并附带物理 GPU UUID（`torch.cuda.get_device_properties(idx).uuid`）。
3. 控制面仅转发轻量句柄与偏移元数据，不传权重字节流。`Slime`/`Miles` 经本地 `Gloo` 的 `dist.gather_object()` 汇总后由 Ray RPC 调用 SGLang 的 `update_weights_from_tensor()`。`vLLM`、`NeMo-RL` 与 `checkpoint-engine` 经本地 ZeroMQ socket 直发。
4. 推理 worker 按物理 GPU UUID 匹配句柄，改写本地 `device_id`，再调用 `rebuild_cuda_tensor()`（封装 `cudaIpcOpenMemHandle`）映射发送端 HBM。
5. 推理引擎按偏移切出张量视图，执行 `load_weights()` 原地拷贝进参数槽位，关闭视图后回传 ACK 释放发送桶。

结合下一节的 CUDA VMM 两阶段唤醒，共卡权重同步的跨进程协议与显存生命周期时序如下：

```mermaid
%% caption: 共卡模式下 CUDA IPC 跨进程句柄传递与两段式 VMM 唤醒完整时序
sequenceDiagram
    participant T as Trainer 进程
    participant C as 控制面 (Gloo / ZMQ / Ray)
    participant R as Rollout 引擎 (vLLM / SGLang)
    participant M as GPU HBM / CUDA VMM

    R->>M: sleep(level=2) 卸载权重与 KV 物理页 (保留虚拟地址)
    Note over T,M: Trainer 复用腾出的 HBM 完成本轮梯度更新
    C->>R: wake_up(tags=["weights"])
    R->>M: cuMemCreate + cuMemMap 映射权重虚拟地址 (KV 保持未映射)

    loop 逐个 uint8 暂存桶 (常规分配器, expandable_segments=False)
        T->>M: 转换装桶并同步装桶 CUDA Stream
        T->>C: reduce_tensor() 导出 64B IPC 句柄 + GPU UUID + 偏移表
        C->>R: 转发轻量句柄与偏移元数据 (零权重字节经 CPU/PCIe)
        R->>M: 按 UUID 改写 device_id → cudaIpcOpenMemHandle 原地 copy_
        R-->>T: 关闭 IPC 视图并返回 ACK (允许复用或释放发送桶)
    end

    C->>R: wake_up(tags=["kv_cache"])
    R->>M: 重映射 KV 物理页并直接复用已捕获 CUDA Graph
```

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

## 5. 分离式搬运层与六类权重同步方案综合对比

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

```mermaid
%% caption: checkpoint-engine 稳态三阶段流水线广播与 Mooncake P2P 弹性扩容拉取时序
sequenceDiagram
    participant PS0 as 源端 PS (锁页 Host RAM)
    participant Ctrl as 控制面 (ZMQ / Metadata)
    participant Peer as 存量 PS + Rollout (GPU / P2PStore)
    participant New as 新扩容 Rollout (P2P Joiner)

    alt Broadcast 模式 (ranks=None, 稳态全集群刷新)
        Ctrl->>Peer: GatherMetas + _detect_bucket_size() (上限 8 GB, 不足回退串行)
        loop 逐桶 k 流水重叠 (Bucket k+1 H2D 并行于 Bucket k Broadcast/Reload)
            PS0->>PS0: Stage 1 H2D: Host RAM 异步拷入 GPU h2d_buffer
            PS0->>Peer: Stage 2 Broadcast: NCCL/HCCL 写入共享 CUDA IPC 缓冲
            Ctrl->>Peer: Stage 3 Reload: ZMQ 通知同卡 vLLM/SGLang 拷贝本地 TP/EP 切片
        end
    else Mooncake P2P 模式 (ranks=[new], 弹性扩容或故障恢复)
        New->>Ctrl: P2PHANDSHAKE 注册 TransferEngine 与本地 HCA 设备
        Ctrl->>New: _assign_receiver_ranks() 下发多 HCA 轮转表与 P2PStore 地址
        New->>Peer: batch_transfer_sync_read() 单边 RDMA READ 直读存量 Host RAM
        Note over Peer,New: 存量 Rollout GPU 零停顿继续解码, 新节点加载完成后并入集群
    end
```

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

### 5.4 各类权重同步方案的优缺点、失效边界与实测速度对比

综合共卡与分离式全部路径，当前 RL 权重同步形成了七类工程方案。每种方案的吞吐上限、显存增量与容错弹性各有明确边界。

**共卡 CUDA IPC（配合 VMM 显存腾挪）** 跳过主机内存和网卡，利用片内 $3.35$–$8\text{ TB/s}$ HBM 带宽拷贝，中小集群卡效最高。但训练与推理必须时间片串行切换，无法物理分离异步，且须避开 `cudaIpcGetMemHandle` 与 VMM 分配器的兼容限制。

**单源或按 PP 分组的 NCCL Broadcast** 实现简洁，固定拓扑下能复用树状集合通信带宽且无需额外 RDMA 服务。它的上限卡在源节点出口网卡，高 TP/EP 推理卡会丢弃冗余切片，且单节点掉线就会导致静态通信器失效。

**分片直连 P2P 与 NCCL Resharding**（`verl sharded_p2p`、`delta_sharded` 与 `NeMo-RL nccl_reshard`）让全训练 rank 并行按目标切片直写，稳态吞吐最高、显存峰值最低（`verl` 64 卡实测比 `naive` IPC 省 `0.83–8.60 GB` HBM）。代价是 Step 1 干跑编译耗时较长（Megatron 路径 `74–352 s`，Step 2 起降至数秒），且 `NeMo-RL nccl_reshard` 限定 Megatron 后端、推理 `ETP=1` 且不支持 `VPP > 1`。

**`checkpoint-engine` Broadcast** 在 16 至 256 卡下耗时近乎恒定，显存紧张时自动回退串行，但依赖锁页主机内存与 PS 集合组。**Mooncake P2P** 用单边 RDMA 会话换取故障隔离与零中断扩容，全量刷新仅比 Broadcast 慢 `0.5–0.7 s`（256×H20），前提是配置好本地 HCA 亲和与大页 MR 注册。

**NVIDIA NIXL 与 Ray Direct Transport（RDT）** 提供可插拔跨机单边传输。NIXL 统一封装 UCX、UCCL 与 Mooncake（支持 `MAX_RMA_RAILS=8`），但不叠加分片过滤时耗时与 NCCL 接近。RDT 绕过 Ray CPU Object Store，vLLM `sharded_rdt_engine` 在 48×8×H100 上以约 `7.5 s` 同步 Kimi-K2 BF16，但强耦合 Ray 与 vLLM 接口。

**共享存储与对象存储回退**（`Slime update_weight_from_disk`、`AReaL` 磁盘路径、`NeMo-RL vllm_s3_sparse`）不依赖 RDMA 且天然支持跨机房恢复。受限于存储 IOPS，百 B 模型全量同步为分钟级，通常作为保底或搭配稀疏增量压缩使用。

下表按统一维度对比各方案的核心优缺点与失效边界：

| 同步方案 | 核心优点 | 核心缺点与失效边界 | 显存增量开销 | 弹性扩缩容与容错 |
| :--- | :--- | :--- | :--- | :--- |
| 共卡 CUDA IPC（+ VMM） | 免网络与 CPU 跳板，利用 HBM 带宽，卡效高 | 仅限同机分时复用，无法物理分离异步，且须避开 VMM IPC 限制 | `1–2 × bucket` + 唤醒权重槽位 | 弱（与训练进程同生共死） |
| 单源 / per-PP NCCL Broadcast | 实现简单，固定拓扑树状广播成熟，零额外服务 | 单源 NIC 瓶颈，TP/EP 接收冗余字节，节点故障引发全局重建或 hang | `1–2 × bucket` + NCCL 缓冲 | 弱（静态通信器强绑定） |
| 分片直连 P2P / `nccl_reshard` | 全训练 rank 并行发送，零冗余切片，稳态速度与显存最优 | Step 1 干跑规划冷启动耗时长，`nccl_reshard` 限制 `ETP=1` 且不支持 VPP | 低（免全量 AllGather，仅双缓冲切片） | P2P 强（动态 peer），`nccl_reshard` 弱 |
| `checkpoint-engine` Broadcast | 三阶段流水线可扩展至千卡，耗时近似常数，显存不足可自动降级 | 需要锁页主机内存暂存，全量更新依赖 PS 集合通信组 | 显存自适应（`2–8 GB` 桶，支持串行回退） | 中（稳态需同步组，配合 P2P 补齐） |
| Mooncake P2P RDMA | 单边 RDMA 免远端 CPU 干预，多 HCA 聚合，扩容恢复零中断 | 全量同步吞吐略低于流水线 Broadcast，须精细配置 HCA 亲和与 MR | 极低（源端可驻留主机内存 MR） | 强（会话独立，单点故障零扩散） |
| NIXL / Ray Direct Transport | NIXL 多后端统一且多轨，RDT 配合 `FakeRDTTensor` 精准拉取速度极快 | NIXL 需 UCX/RDMA 调优，RDT 强耦合 Ray 与 vLLM 生态 | `2 × bucket`（NIXL 默认 `5%` 显存/桶） | 强（无全局静态通信器） |
| 共享存储 / 对象存储（含稀疏 S3） | 零 RDMA 依赖，跨网络解耦，天然可持久化复盘 | 全量吞吐低（分钟级），高存储 IOPS 压力，通常仅作保底或配合稀疏增量 | 极低（可经主机流式落盘） | 极强（完全异步解耦） |

不同公开基准的硬件平台、模型规模与权重精度差异很大，绝不能脱离前提直接横比秒数。下表严格标注模型大小、精度、硬件互联与并行拓扑，汇总各一手上游仓库的公开实测速度：

| 同步方案与来源 | 模型与传输精度 | 硬件与互联规格 | 训推并行配置 | 实测同步耗时 | 有效模型吞吐 |
| :--- | :--- | :--- | :--- | :---: | :---: |
| `verl` `naive` IPC / `vllm_ipc` | Qwen3-235B-A22B（BF16，470.2 GB） | 2×8 H20-96GB，NVLink + 8×200G RoCEv2 | VeOmni `SP2/EP8` → vLLM `TP8/DP2/EP16` | `10.02 s` / `9.03 s` | `46.9` / `52.1 GB/s` |
| `verl` `sharded_p2p`（共卡对齐 EP） | Qwen3-235B-A22B（BF16，470.2 GB） | 2×8 H20-96GB，NVLink + 8×200G RoCEv2，NIXL 1.5.2 | VeOmni `EP16` → vLLM `TP8/DP2/EP16` | **`2.42 s`**（send `1.68 s`） | **`194.3 GB/s`** |
| `verl` `nccl` / `nixl`（环形） | Qwen3-235B-A22B（BF16，470.2 GB） | B300 节点，400 Gb/s RoCE，NIXL 1.4.1，512 MB 桶 | Megatron `TP4/PP2/CP2/EP8` → vLLM `TP16/EP16` | `21.7 s` / `21.1 s` | `21.7` / `22.3 GB/s` |
| `verl` `sharded_p2p`（分离直写） | Qwen3-235B-A22B（BF16，470.2 GB） | B300 节点，400 Gb/s RoCE，NIXL 1.4.1，512 MB 桶 | Megatron `TP4/PP2/CP2/EP8` → vLLM `TP16/EP16` | **`6.35 s`** | **`74.0 GB/s`** |
| `verl` `sharded_p2p`（超大规模） | DeepSeek-V4.1-Flash（552B BF16，1,104.1 GB） | 64 卡昇腾 950DT（4×16），HIXL，总发送 `2.02 TiB` | VeOmni `CP2/EP16` → `TP1/DP64/EP64` | **`24.66–25.05 s`** | **`86.7–88.0 GB/s`**（总载荷） |
| `checkpoint-engine` Broadcast / P2P | Qwen3-235B-A22B（BF16，470.2 GB） | 8×H800，TP8（约 `2.67 GiB` 桶） | 单机 PS → vLLM `TP8` | `6.22 s` / `7.10 s` | `75.6` / `66.2 GB/s` |
| `checkpoint-engine` Broadcast / P2P | DeepSeek-V3.1（671B FP8，$\approx 671\text{ GB}$） | 256×H20（16×TP16，`8.00 GiB` 桶） | 分布式 PS → 16 副本 vLLM `TP16` | `11.33 s` / `11.81 s` | `59.2` / `56.8 GB/s` |
| `checkpoint-engine` Broadcast / P2P | Kimi-K2（1T FP8，$\approx 1{,}000\text{ GB}$） | 256×H20（16×TP16，`8.00 GiB` 桶） | 分布式 PS → 16 副本 vLLM `TP16` | `16.04 s` / `16.75 s` | `62.3` / `59.7 GB/s` |
| `vLLM` `sharded_rdt_engine`（RDT） | Kimi-K2（1T BF16，$\approx 2{,}000\text{ GB}$） | 48×8 H100（32 训练节点 → 16 推理节点） | 分布式 Trainer → 16 节点 vLLM | **`~7.5 s`** | **`~267 GB/s`** |

注：表中“有效模型吞吐”统一按单份模型字节量除以实测耗时计算（DeepSeek-V4.1-Flash 一行按 `verl` 报告的 `2.02 TiB` 聚合扇出载荷口径）。同硬件对照最能反映机制差距：在相同 B300 400G RoCE 环境下，分片直连 `sharded_p2p` 将 235B 同步从 `21.7 s` 压到 `6.35 s`（`3.4×`）。在相同 256×H20 环境下，Mooncake P2P 仅比 Broadcast 慢不到 `0.8 s`，同时换来零停顿弹性扩容能力。

![主流 RL 权重同步方案实测耗时与有效吞吐对照（按模型规模与硬件互联分组标注）](./assets/rl-weight-sync-07-sync-methods-speed-matrix.svg)

### 5.5 异步 RL 下的在途权重推进与版本协调

进入异步 RL 后，训练器发起权重同步时，推理集群往往仍有大量长序列请求正在解码。异步调度、staleness 流控与 Bypass Mode 修正的完整分析见 [异步 RL 系统架构对比：verl、AReaL、ROLL、NeMo-RL 与 Miles](/post/async-rl-architecture-evolution-verl-areal-roll-nemo-miles)。从搬运层与推理引擎配合的视角看，在途请求协调分为三种策略。

第一种是排空等待（Drain-Before-Sync）。推理引擎停止接新 prompt，等待全部在途请求解码结束后再刷新权重。每条轨迹严格出自单一权重版本且无前缀重算，但长思维链或多轮工具调用中的慢请求会拖住整轮同步。

第二种是暂停截断与前缀续写（Pause / Abort + Flush + Resume）。控制器立即暂停或中止未完成请求，保留已生成 token 与逐 token `rollout_log_probs`，清空旧 KV Cache 并刷入新权重 $v_{k+1}$。恢复后，引擎对已生成前缀执行一次 Prefill 重建 KV 再继续解码。`verl colocate_async`、`Slime` 与 `AReaL` 常用该方式处理长尾请求。

第三种是版本标签驱动的异步滚动更新（Version-Tagged Rolling Pull）。依托 Mooncake P2P 或 NIXL 的节点隔离能力，推理副本分批滚动拉取新权重，全集群无需停顿。样本记录每段生成对应的 `weight_version`（如 `Slime` 的 `Sample` 维护 `weight_versions` 列表），训练器据此计算 staleness 并决定触发 Importance Sampling 修正或丢弃超龄样本。

```mermaid
%% caption: 异步 RL 在途请求下的三种权重更新协调时序对比
sequenceDiagram
    participant Tr as Trainer
    participant Ctl as Rollout 控制器
    participant R1 as Rollout 副本 A (在途解码)
    participant R2 as Rollout 副本 B (滚动节点)

    alt 策略 1: Drain-Before-Sync (排空等待)
        Ctl->>R1: 停止派发新 prompt，等待在途长尾请求解码完毕
        R1-->>Ctl: 全部轨迹结束 (纯单版本 v_k, 存在慢请求拖尾)
        Tr->>R1: flush_cache → 写入新权重 v_k+1
    else 策略 2: Pause/Abort + Flush + Resume (中断续写)
        Ctl->>R1: 立即 pause/abort，保留前缀 token 与 rollout_log_probs
        Tr->>R1: flush_cache → 写入新权重 v_k+1 (消除长尾等待)
        R1->>R1: Prefill 已生成前缀重建 KV → 在 v_k+1 下续写剩余 token
    else 策略 3: Version-Tagged Rolling Pull (异步滚动拉取)
        Note over R1: 副本 A 保持 v_k 无中断服务在线请求
        R2->>Tr: 副本 B 经 Mooncake P2P/NIXL 独立拉取 v_k+1
        R1-->>Tr: 上报分段 weight_versions 供计算 staleness 与 IS 修正
    end
```

## 6. 权重同步过程中的在线量化（In-Sync Quantization）

在大型 RL 生产集群中，训练侧普遍维持 BF16 权重与 FP32 主权重以保证优化器收敛稳定，而推理侧则希望在 FP8（E4M3 `128×128` block-wise、per-tensor 或 per-channel）、MXFP8（32 元素微缩放）、NVFP4（16 元素 FP8 局部 scale 加全局 scale）或 W8A8/INT4 下执行解码，既能压缩权重显存腾出更多 KV Cache 槽位，又能提高长思维链生成吞吐。如何在权重同步链路中插入量化算子，直接决定传输字节量、显存峰值与训推数值一致性。

### 6.1 同步期量化的三种架构路径与系统权衡

按量化发生的位置与训练精度的不同，开源生态形成了三种架构路径。

#### 路径一：发送端量化（Quantize-Before-Sync）

训练侧在 Bridge 转换并拆出目标布局后，直接在 GPU 上完成量化，将量化权重与配套 scale（如 DeepSeek `128×128` 块级 `weight_scale_inv`、MXFP8 `uint8` E8M0 scale 或 NVFP4 打包权重与双层 scale）按同一参数原子装桶发送。

发送端量化的直接收益是把跨机传输字节量压缩 $2\times$ 到 $4\times$（1T MoE 从约 $2\text{ TB}$ 降至约 $1\text{ TB}$，2.8T `Kimi K3.1 Pro` 从 $5.60\text{ TB}$ BF16 降至 $1.49\text{ TB}$ MXFP4，2.74T `MiniMax-M4` 从 $5.48\text{ TB}$ 降至约 $1.55\text{ TB}$ 混合 FP4/FP8）。整个集群只需在训练侧量化一次，避免 $R$ 个推理副本各自重复计算，也消除了推理侧加载 BF16 临时张量的显存尖峰。代价是占用训练端 GPU 算力，且发送端代码必须严格对齐推理引擎的量化粒度、取整规则与 scale 内存排布（例如 Blackwell DeepGEMM 要求的 `ue8m0` 变换布局）。

#### 路径二：接收端量化（Quantize-On-Load）

训练侧依然按纯 BF16 流式导出并传输权重，推理引擎在 `load_weights` 或原生 `reload_weights` 钩子内收到 BF16 张量后，当场在推理卡上执行在线量化并写入量化参数槽位。

接收端量化的优点是训练端与推理端完全解耦。训练侧和传输协议无需感知推理侧采用的是 FP8、MXFP8 还是 NVFP4，也不必维护推理核函数的 scale 布局细节。缺点是跨机网络依然要承担全量 BF16 字节开销（比发送端量化多传 $2\times$ 数据），每个推理副本都要重复执行量化，且接收端在加载瞬间必须同时容纳 BF16 输入桶与目标量化权重，峰值显存压力更大。

#### 路径三：低精度原生训练直通（FP8/MXFP8 Native Training → FP8 Rollout）

当训练侧本身开启了 FP8 或 MXFP8 训练（低精度训练格式与微缩放细节见 [TorchTitan 低精度训练：FP8、MXFP8 与 NVFP4](/post/torchtitan-low-precision-fp8-mxfp8-nvfp4)）时，最理想的状态是把训练态低精度权重直接送给推理侧，免去重复量化。

但在真实框架中，低精度训练并不总能零转换直通，核心障碍来自两类不匹配：

1. 持久化权重仍在 BF16。`verl` 的 MXFP8（`fp8_recipe: "mxfp8"`）与 `NeMo-RL` 的 `nvfp4_pertoken` 默认关闭 `fp8_param` 与 `fp4_param`，参数本体仍存 BF16，同步时须重新量化。
2. 量化粒度与 Scale 布局错位。即使开启 `fp8_param=true`，训练侧 delayed scaling、per-tensor 缩放或 GEMM swizzled scale 也常与推理 DeepGEMM（`128×128` 块级或非 swizzle `ue8m0`）、Marlin 或 FlashInfer 不匹配。只有通过 `Megatron-Bridge` `FP8ExportLayout` 校验时才能直出，否则须先还原逻辑 BF16 再重量化。

![权重同步期在线量化的三种架构路径对比：发送端量化、接收端量化与原生低精度训练直通](./assets/rl-weight-sync-06-in-sync-quantization-paths.svg)

### 6.2 推理引擎接收端机制（vLLM 与 SGLang）与一致性边界

无论发送端量化还是接收端量化，推理引擎在原地热更新量化权重时都面临一个容易忽略的底层限制：推理启动时的 `process_weights_after_loading()` 会改写权重的物理形状与排布。

在冷启动加载阶段，vLLM 与 SGLang 的量化层（FP8、MXFP8、NVFP4、Marlin、CUTLASS、DeepGEMM、FlashInfer MoE）会把 checkpoint 格式的权重重排为核函数专用格式，包括 INT4/FP4 `int32` 打包、矩阵转置、`weight_scale_inv` 交错排布，以及绑定核函数常量（如 `gemm1_alpha`、`gemm1_beta`）。如果 RL 同步期间直接把新权重硬写进已重排的张量，或替换 `Parameter` 对象改变了显存虚拟指针，轻则产生乱码输出，重则破坏已捕获的 CUDA Graph。

针对这一问题，两大推理引擎都建立了明确的量化重载生命周期。从发送端在线量化、敏感层分流打包到推理端指针保活重载的完整链路如下：

```mermaid
%% caption: 同步期在线量化张量与 Scale 成对分发及推理引擎指针保活重载流程
flowchart TD
    Q0["Trainer 目标张量流 (Bridge 拆分后 BF16)"] --> Q1{"是否属于敏感或非对齐层?"}
    Q1 -- "是: embed_tokens / lm_head / router / norm / 首尾保护层" --> Q2["跳过量化<br/>保留 BF16 / FP32 原精度"]
    Q1 -- "否: Linear 与 MoE 专家投影" --> Q3["发送端 GPU 在线量化 (FP4 场景按需加同步边界 SR)<br/>产出成对 (FP8/MXFP8/MXFP4/NVFP4 权重, weight_scale_inv / ue8m0)"]
    Q2 --> Q4["混装进 FlattenedTensorBucket (连续 uint8 桶 + 偏移表)<br/>经 CUDA IPC / Sharded P2P / NCCL / Mooncake 分发"]
    Q3 --> Q4
    subgraph Reload["推理引擎量化热重载会话 (vLLM / SGLang)"]
        R1["1. 开启重载会话<br/>vLLM: start_reload / initialize_layerwise_reload<br/>SGLang: begin_weight_update (恢复 checkpoint 可写布局)"] --> R2["2. 原地指针保活拷贝<br/>按偏移切出 (weight, scale) 执行原地 copy_<br/>(prefer_copy=True / _wrap_parameter_or_copy 保持 CUDA Graph VA)"]
        R2 --> R3["3. 结束会话与延迟核函数重排<br/>finish_reload / end_weight_update<br/>触发 process_weights_after_loading() 重建 Marlin / DeepGEMM 排布"]
    end
    Q4 --> R1
```

#### vLLM 的 `reload_weights` 生命周期与原地指针保活

在 `vLLM` 中，量化权重热更新必须运行在重载会话内（对应 `start_reload` / `finish_reload` 或层粒度的 `initialize_layerwise_reload` / `finalize_layerwise_reload`）。开始时先将层参数恢复为可接收 checkpoint 格式的状态，流式拷贝成对的新 `(weight, weight_scale_inv)`，全部桶写完后再原地重跑 `process_weights_after_loading()` 重建 Marlin、DeepGEMM 或 FlashInfer 核函数布局。同时，为了不破坏 CUDA Graph 绑定的虚拟指针，底层更新必须使用原地 `copy_`（如 `checkpoint-engine` 的 `patches/vllm_fp8.patch` 引入 `_wrap_parameter_or_copy` 并保留 `weight_loader` 属性，vLLM 新版通过 `replace_parameter(prefer_copy=True)` 实现 Reload-Safe Weights）。

#### SGLang 的权重更新会话与延迟核函数重排

在 `SGLang` 中，`update_weights_from_tensor` 与 `update_weights_from_distributed` 在 `begin_weight_update` / `end_weight_update` 会话内接收成对的量化权重与 `weight_scale_inv`（在 `FlattenedTensorBucket` 中以连续 `uint8` 打包，支持多 dtype 混装）。针对 Hopper 与 Blackwell 的 DeepGEMM，发送端（如 `Slime`/`Miles`/`AReaL`）会提前把 scale 转换为 `ue8m0` 排布，而最终的核函数重排与 Marlin/MXFP8 布局转换延迟到 `end_weight_update` 触发 `process_weights_after_loading` 一次性完成。

#### 必须保留高精度的敏感层

几乎所有主流框架在同步期量化时都会将数值敏感层与维度不对齐层排除在外，保留为 BF16 或 FP32。标准排除集合包括词表嵌入 `embed_tokens`、输出头 `lm_head`、MoE 路由门控 `router` / `gate`、所有归一化层、多模态视觉塔、MTP 投机头、维度不能被 `128×128` 整除的投影层，以及按需指定的首尾保护层（例如 `NeMo-RL` 与 `Miles` 的 `num_first_layers_in_bf16` / `num_last_layers_in_bf16`）。

#### 同步期量化对训推一致性的影响

量化同步会直接改变推理侧的采样分布。`verl` 团队在 `FP8-RL` 技术报告（`arXiv:2601.18150`）与 `docs/low_precision/fp8.md` 中给出了清晰实测：在 Qwen3-30B-A3B（H20，100 步 DAPO）上，训推 KL 散度（`rollout_corr/k3_kl`）严格呈现 `FP8 rollout-only > FP8 E2E > BF16 E2E` 的排序。FP8 E2E 相比 BF16 约使末期 KL 翻倍（`0.00065 → 0.00131`），若再叠加未校准的 FP8 KV Cache（`scales=1.0`），KL 会再翻倍至 `0.00290`（同时把 rollout 生成耗时再压低 `13%`）。在不开启 token 级 TIS（如 `C=2`）时，FP8 rollout-only 会出现明显精度回落，开启 TIS 或重要性采样修正后才能与 BF16 收敛曲线对齐。相关数学机制与偏差预算详见 [RL 中的训推一致性](/post/what-is-train-inference-consistency-in-rl)。

当 3T 级模型进一步把同步精度压到 4-bit（如 `MiniMax-M4` 384 路由专家采用 1D 块缩放 FP4，或 `Kimi K3.1 Pro` 采用 MXFP4）时，系统还会遇到**亚网格更新死区（Sub-Grid Update Deadzone）**。`MiniMax-M4` 技术报告（`arXiv:2612.11484`）指出，在极小 RL 学习率下，FP32 主权重的单步增量 $|\Delta w|$ 常小于 FP4 量化网格半宽 $\frac{1}{2}\Delta_{\mathrm{FP4}}$。若从预量化权重冷启动且同步期做确定性就近舍入，更新后的参数会反复舍入回原 4-bit 码字，导致推理侧策略停滞。工程上须从高精度 SFT 主权重初始化，并按赛道在**权重同步边界**执行一次随机舍入（Stochastic Rounding），使 $\mathbb{E}[\mathrm{SR}(w+\Delta w)] = w+\Delta w$ 且该步训练前向与 Rollout 共享同一份固化低精度权重。

### 6.3 主流开源框架同步期量化能力核查对照

下表汇总八个主流上游仓库在 2026 年主干代码中核实到的同步期量化真实能力、放置位置与关键限制：

| 框架 / 组件 | 量化放置位置 | 支持格式与粒度 | 核心源码模块与配置项 | 已知限制与工程边界 |
| :--- | :--- | :--- | :--- | :--- |
| **`NVIDIA/Megatron-LM`**（`megatron/bridge/`） | 原生导出直通 / 转换层 | TE `blockwise` FP8（`fp32` scale）、`mxfp8`（`(1, 32)` 非 swizzle `uint8` scale） | `conversion/fp8_export.py`（`FP8ExportLayout`、`detect_fp8_export_layout`）、`quant_bridge.py` | 交错 GLU 量化导出不支持 Megatron FSDP，需先导逻辑 BF16 再量化 |
| **`Slime` & `Miles`** | 发送端量化 | `Slime` 支持 FP8 `128×128`（含 `ue8m0`）与 INT4，`Miles` 新增 MXFP8 与 NVFP4 | `quantizer_fp8.py`、`quantizer_mxfp8.py`、`quantizer_nvfp4.py`、`quantizer_compressed_tensors.py` | `Miles` NVFP4 导出不支持开启 `fp4_param_gather`，需用 `extra_high_precision_layers_megatron` 保护敏感层 |
| **`verl`** | 发送端量化（+ FP8/MXFP8 E2E） | `FP8_BLOCK`（`128×128`）、`MXFP8`（32 元素）、可选 FP8 KV Cache | `verl/workers/qat/compressed_tensors.py`、`rollout.quantization.linear/moe`、vLLM `start_reload`/`finish_reload` | 压缩张量路径限 Megatron + vLLM/SGLang（SGLang 仅 Hopper 验证，不含 TRT-LLM/FSDP），MXFP8 主权重仍为 BF16 |
| **`NeMo-RL`** | 双路径（FP8/NVFP4 走接收端，ModelOpt `real_quant` 走发送端） | DeepSeek sub-channel FP8、MXFP8、`nvfp4_pertoken`、ModelOpt 规范格式 | `init_fp8`、`nvfp4_pertoken_rollout`、`real_quant: true`、vLLM `initialize_layerwise_reload` | `nvfp4_pertoken` 传 BF16 在接收端量化路由专家，`real_quant` 需 policy-first 启动且不支持 `nccl_reshard` |
| **`AReaL`** | 发送端量化 | FP8 `128×128`（Triton / Blackwell `ue8m0`）、per-tensor FP8 | `areal/engine/megatron_utils/fp8/quantize.py`（改自 `slime`）、`archon/fp8.py` | 需与推理侧 `weight_scale_inv` / `weight_scale` 命名及 `scale_dtype` 严格匹配 |
| **`ROLL`** | 接收端量化 | Dense 支持 per-tensor 或 `128×128` per-block FP8，MoE 强制 `128×128` | `roll/utils/fp8.py`（`per_block_fp8_quant`）、`roll/third_party/vllm/fp8.py`、`hf_overrides.quantization_config` | 挂钩 `_fp8_linear_weight_loader` 在加载期量化 BF16 并跳过后处理，但仍消耗 BF16 网络带宽 |
| **`OpenRLHF`** | 无内置同步期量化 | 主干代码默认传输 BF16 | `weight_transfer_config`（`ipc`/`nccl`） | 主干未包含 FP8/INT8 同步量化模块，依赖外部 vLLM 加载配置 |
| **`checkpoint-engine`** | 搬运预量化 FP8 + scale | FP8 权重与 `weight_scale_inv` 同桶打包（`8 GB` 桶） | `ParameterServer`、`patches/vllm_fp8.patch`（`_wrap_parameter_or_copy`，对应 vLLM PR #24488） | 将 1T Kimi-K2 与 671B DeepSeek-V3.1 载荷减半，旧版 vLLM 需打补丁防止 FP8 重载破坏 CUDA Graph 指针 |

逐框架拆解可以看到三条清晰的工程分野。第一阵营（`Slime`/`Miles`、`verl`、`AReaL` 与 `NeMo-RL` ModelOpt `real_quant`）坚持**发送端量化**，优先把跨机与跨卡传输字节量砍掉 $2\times$ 到 $4\times$，并由转换层精确输出 `weight_scale_inv` 与 `ue8m0` 布局。第二阵营（`ROLL` 与 `NeMo-RL` 的标准 FP8 / `nvfp4_pertoken`）选择**接收端量化**，以多传一倍 BF16 带宽换取训练导出器与推理核函数的低耦合。第三阵营（`checkpoint-engine`）作为纯数据面中间件，直接按字节透明搬运成对的 FP8 权重与 scale 桶，把万亿模型的跨集群同步时间压缩到 16–20 秒量级。

## 7. 主流开源 RL 框架权重同步实现对照

综合转换层、搬运层与同步期量化三个维度，下表汇总六个主流开源 RL 框架 2026 年主干的完整技术栈：

| 框架 | 转换层选型 | 共卡搬运路径 | 分离式搬运路径 | 同步期量化与典型特色 |
| :--- | :--- | :--- | :--- | :--- |
| `verl` | `Megatron-Bridge`（兼容 `mbridge`）、FSDP2 DTensor | `naive`（CUDA IPC / 本地重排）、`sharded_p2p` | 统一 `CheckpointEngine`：`nccl`、`hccl`、`nixl`、`mooncake`、`kimi_ckpt_engine`、`sharded_p2p`、`delta_sharded` | 发送端 `FP8_BLOCK`/`MXFP8` 量化、`sharded_p2p` 所有权直写与 `rank_local_bake` 缓存、无损稀疏增量同步 |
| `Slime` / `Miles` | `Megatron-Bridge`（`HfWeightIteratorBridge`）+ 模型直转 + `mbridge` 插件 | `UpdateWeightFromTensor`（Gloo `gather_object` + `FlattenedTensorBucket` + CUDA IPC → SGLang） | `UpdateWeightFromDistributed`（per-PP NCCL + `rollout_engine_lock`）与 `Miles` `MooncakeTransport`（RDMA P2P） | 发送端量化覆盖最广（FP8 `ue8m0`、MXFP8、NVFP4、INT4），`TensorBackuper` 常驻缓冲与 `TorchMemorySaver` 联动 |
| `NeMo-RL` | 原生 `Megatron-Bridge` + Automodel | ZMQ + CUDA IPC（vLLM/TRT-LLM）、Ray CUDA IPC（SGLang）、MCore wake-reshard | NCCL 广播、`nccl_reshard`、`NIXLCheckpointEngine`（多轨 UCX）、稀疏增量（`vllm_zmq_sparse` / `vllm_s3_sparse`） | `refit_transport` 统一路由，支持接收端 FP8/MXFP8/`nvfp4_pertoken` 与发送端 ModelOpt `real_quant` |
| `AReaL` | `megatron-bridge`（推荐）与 `mbridge`（兼容默认）、FSDP | 本地权重驻留管理（`weight_residency`）与同机桥接 | `WeightUpdateController` + HTTP Gateway + XCCL/NCCL 广播与磁盘路径 | 发送端 FP8 `128×128`（含 `ue8m0`）量化，独立控制网关，支持原生 MTP 投机头同步 |
| `ROLL` | `mcore_adapter`（`ModelConverter`）、FSDP2 `model_update` | `ModelUpdateGroup` + `MultiprocessingSerializer`（CUDA IPC） | 多组 NCCL 广播 + Mooncake Store 异步中继（`RollArt` 架构） | 接收端 FP8 在线量化，面向多任务 Agentic 异构集群，支持多目标分组与按步频 `frequency` 节流 |
| `OpenRLHF` | DeepSpeed ZeRO-3 / FSDP 参数汇聚 | vLLM 原生 `weight_transfer_config: {"backend": "ipc"}` | vLLM 原生 `weight_transfer_config: {"backend": "nccl"}` | 轻量化对接 vLLM 标准权重更新协议，主干默认 BF16 同步 |

## 8. 工程选型边界与排障检查清单

### 8.1 按规模、形态与互联的工程选型矩阵

设计 RL 权重同步与在线量化方案时，应按模型参数量、部署形态、互联带宽与推理精度目标共同决策：

| 模型规模与部署场景 | 互联与硬件条件 | 推荐转换与量化配置 | 推荐搬运层配置 | 关键调优参数 |
| :--- | :--- | :--- | :--- | :--- |
| 7B–70B Dense，共卡同步 / 强 on-policy | 单机或 8–64 卡 NVLink | `Megatron-Bridge`（`current_pp_stage_only=True`）或 FSDP2，显存紧张时开 FP8 发送端量化 | 共卡 `FlattenedTensorBucket` + CUDA IPC + `sleep(level=2)` 两阶段唤醒 | 桶长 `256–512 MB`，关闭暂存桶上下文 `expandable_segments` |
| 70B–235B MoE，固定分离集群 | 100G–400G IB / RoCEv2 | `Megatron-Bridge` + GPU 融合重排 + 预编译映射计划 + 发送端 `FP8_BLOCK` / `MXFP8` | `sharded_p2p`（NIXL/Mooncake）、`nccl_reshard` 或 `checkpoint-engine` Broadcast | `update_weights_bucket_memory_ratio=0.05`，开启 token 级 TIS 稳住量化 KL |
| 235B–1T MoE，百卡至千卡弹性异步集群 | 多轨 200G/400G RoCE / IB | `Megatron-Bridge` + 发送端 FP8/NVFP4 量化 + 干跑切片探针（缓存 plan key） | `checkpoint-engine`（稳态 Broadcast + 扩容 Mooncake P2P）或 `sharded_p2p` / RDT | 绑定本地 HCA（`MOONCAKE_DEVICE` / `NCCL_IB_HCA`），开启 `MAX_RMA_RAILS` |
| 1.6T–3T+ 前沿 MoE（如 DeepSeek-V4-Pro、MiniMax-M4、Kimi K3.1 Pro） | 千卡至万卡多轨 400G RDMA + 分布式 DRAM 池 | 扁平大桶（消除 7 万–24 万张量发射墙）+ 原生/发送端 FP4/MXFP4（按需同步边界 SR）+ 稀疏 Delta | 多源分片直连 P2P / `checkpoint-engine` 双模 / Forge 式 Checkpoint Service（Delta 热切换） | 同时压低字节量、张量数与单源扇出，避免全量广播下 `EP64` 丢弃 `98%` 流量 |
| 异构跨池 / 无高速 RDMA 带宽受限集群 | 常规以太网或共享对象存储 | 稀疏增量编码（`delta_sharded` / XOR 压缩）+ 必要时接收端量化 | `vllm_zmq_sparse` / `vllm_s3_sparse` 或磁盘增量同步 | 按步频节流同步，配合离线与在线 staleness 上界控制 |

### 8.2 上线前核验与故障排查清单

1. 检查共卡显存预算。确认训练峰值显存加上 $2 \times B_{\text{bucket}}$ 小于单卡可用 HBM，并验证推理引擎按 `weights → sync → kv_cache` 两阶段顺序唤醒。若同步期触发 OOM，优先下调 `--update-weight-buffer-size` 或 `PS_MAX_BUCKET_SIZE_GB`，不要先砍训练 batch size。
2. 检查 CUDA IPC 与 VMM 边界。若共卡同步报 `cudaErrorInvalidValue` 或 `illegal memory access`，先确认发送端暂存桶未分配在 `CuMemAllocator`、`TorchMemorySaver` 或 `expandable_segments:True` 空间内。再核对跨进程是否通过物理 GPU UUID 改写了本地设备号，并确认发送端等待消费端同步 ACK 后才复用缓冲。
3. 抽检 MoE 与融合投影数值。接入新模型后，在 Step 0 对比训练导出权重与原始 HF checkpoint 的 `max_abs_diff`。重点核验 SwiGLU 门控与上投影顺序、GQA QKV 解交织维度、词表 padding 截断以及本地专家到全局专家的映射，详细定位流程见 [RL 训练精度排查方法论](/post/rl-training-precision-debugging-methodology)。
4. 核验同步期量化布局与敏感层排除。开启 FP8、MXFP8 或 NVFP4 同步时，核对发送端 `weight_scale_inv` 粒度（`128×128` 或 `32` 元素 `ue8m0`）与推理核函数一致，并保留 `embed_tokens`、`lm_head`、MoE router 与归一化层为 BF16。同时确认 vLLM 走 `start_reload`/`finish_reload`、SGLang 在 `end_weight_update` 重跑后处理，避免 CUDA Graph 指针失效。
5. 监控量化同步后的训推 KL 偏移。在切换至 FP8/FP4 rollout 的前 10 个训练步，重点对比 `rollout_corr/k3_kl` 与 BF16 基线。如果开启了 FP8 KV Cache，需检查注意力 scale 是否保留了 dummy 初始化的随机脏值，并配合 TIS 或重要性采样修正控制方差。
6. 排查 NCCL 死锁与 RDMA 网卡亲和。分离式 NCCL 同步 hang 住时，检查是否缺少全局互斥锁导致多个 PP 组或异步步骤乱序调用 `dist.broadcast`，同时核对各推理引擎的 `rank_offset` 与 `world_size` 是否连续无重叠。启用 Mooncake 或 NIXL 跑 RDMA 时，确认已绑定与 GPU 同 PCIe Switch 的本地 HCA。
7. 分开统计 Step-1 冷启动与稳态耗时。Step 1 包含通信组初始化、RDMA Memory Region 注册与 `rank_local_bake` 切片计划编译，耗时会显著高于稳态。若 Step 2+ 仍偏慢，重点检查计划缓存是否生效、是否每步频繁调用 `empty_cache()` 或未开启发送端量化。
8. 核验 KV Cache 刷新与版本一致性。确认每次权重覆写前均触发 `flush_cache` 或 `reset_prefix_cache`，并确认异步滚动更新下的每条轨迹准确携带对应 `weight_version`，防止旧策略前缀缓存混入新策略采样。

## 参考文献

1. NVIDIA NeMo Team. **[NVIDIA-NeMo/Megatron-Bridge & Unified Megatron-LM](https://github.com/NVIDIA/Megatron-LM)**. GitHub Repository, 2025–2026. — 官方 Megatron-Core 与 Hugging Face 双向桥接库，定义了 `AutoBridge`、`MegatronParamMapping`、`FP8ExportLayout` 与 RL 在线导出接口，于 2026 年 12 月正式并入 `NVIDIA/Megatron-LM`（原独立仓 `NVIDIA-NeMo/Megatron-Bridge` 已只读归档）。
2. ISEEKYAN. **[MBridge: Bridge Megatron-Core to Hugging Face / Reinforcement Learning](https://github.com/ISEEKYAN/mbridge)**. GitHub Repository, 2025. — 社区早期在线无盘权重桥接原型，其核心架构被 `Megatron-Bridge` 采纳并演进。
3. Ruoyu Qin, Zheming Li, Weiran He, Jialei Cui, Feng Ren, Mingxing Zhang, Yongwei Wu, Weimin Zheng, Xinran Xu. **[Mooncake: Trading More Storage for Less Computation — A KVCache-centric Architecture for Serving LLM Chatbot](https://arxiv.org/abs/2407.00079)**. USENIX FAST 2025 (Best Paper Award). — 提出 Mooncake 分离式架构与基于单边 RDMA 的高性能传输引擎，对应开源仓库 `kvcache-ai/Mooncake`。
4. Kimi Team. **[Kimi K2: Open Agentic Intelligence](https://arxiv.org/abs/2507.20534)**. arXiv:2507.20534, 2025. — 介绍万亿参数 MoE 模型 Kimi-K2 的 RL 训练基础设施与三阶段流水线权重广播机制，对应开源中间件 `MoonshotAI/checkpoint-engine`。
5. Moonshot AI. **[Checkpoint Engine: Lightweight Middleware for In-Place LLM Weight Updates](https://github.com/MoonshotAI/checkpoint-engine)**. GitHub Repository, 2025–2026. — 实现 `ParameterServer` 双模（Broadcast + Mooncake P2P）权重更新、CUDA IPC 共享、FP8 权重重载补丁（`patches/vllm_fp8.patch`）与多模型多集群实测基准。
6. verl Contributors. **[verl Checkpoint Engine, Sharded P2P, Delta Sync & Low-Precision FP8/MXFP8 Docs](https://github.com/verl-project/verl/blob/main/verl/checkpoint_engine/README.md)**. GitHub Repository, 2025–2026. — 定义统一 `CheckpointEngine` 抽象与 `sharded_p2p`、`delta_sharded` 实现，并提供 `FP8_BLOCK` / `MXFP8` 在线量化同步方案及 235B/552B 实测基准。
7. Zhaopeng Qiu, Shuang Yu, Jingqi Zhang, Shuai Zhang, Xue Huang, Jingyi Yang, Junjie Lai. **[FP8-RL: A Practical and Stable Low-Precision Stack for LLM Reinforcement Learning](https://arxiv.org/abs/2601.18150)**. arXiv:2601.18150, 2026. — 系统评测 BF16、FP8 Rollout-Only、FP8 E2E 与 FP8 KV Cache 在强化学习中的 KL 偏移、吞吐加速与 TIS 稳定性边界。
8. THUDM & RadixArk. **[slime](https://github.com/THUDM/slime) & [Miles](https://github.com/radixark/miles)**. GitHub Repositories, 2025–2026. — 实现共卡 Gloo + `FlattenedTensorBucket` + CUDA IPC、分离式 per-PP NCCL、`MooncakeTransport` 以及发送端在线 FP8（`ue8m0`）、MXFP8、NVFP4 与 INT4 量化同步。
9. NVIDIA NeMo-RL Contributors. **[NeMo-RL Weight Refit, NCCL Reshard, ModelOpt Real-Quant & Per-Token NVFP4 Rollout](https://github.com/NVIDIA-NeMo/RL/blob/main/docs/guides/refit.md)**. GitHub Repository, 2025–2026. — 详述 `refit_transport` 路由（CUDA IPC、NCCL、`nccl_reshard`、`NIXLCheckpointEngine`、稀疏增量）及接收端 FP8/NVFP4 与发送端 ModelOpt `real_quant` 重载机制。
10. Wei Gao, Yuheng Zhao, Tianyuan Wu, Shaopan Xiong, et al. **[RollArt: Disaggregated Multi-Task Agentic RL Training at Scale](https://arxiv.org/abs/2512.22560)**. arXiv:2512.22560, 2025. — 对应开源仓库 `alibaba/ROLL`，探讨异构分离式 Agentic RL 架构、基于 Mooncake 的异步权重流转与接收端 FP8 在线量化配置。
11. AReaL & OpenRLHF Contributors. **[AReaL](https://github.com/areal-project/AReaL) & [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF)**. GitHub Repositories, 2025–2026. — 分别提供 `megatron-bridge` 后端、发送端 FP8 `128×128` 量化与独立权重更新网关，以及基于 vLLM 原生 `weight_transfer_config`（IPC/NCCL）的轻量化同步实现。
12. vLLM & SGLang Contributors. **[vLLM Weight Transfer, Reload-Safe Weights & CuMemAllocator](https://github.com/vllm-project/vllm)** & **[SGLang Weight Sync & FlattenedTensorBucket](https://github.com/sgl-project/sglang)**. GitHub Repositories, 2025–2026. — 实现基于 CUDA VMM 的推理引擎休眠唤醒、扁平大桶打包、`process_weights_after_loading` 量化热重载与 Ray Direct Transport 分片拉取引擎。
13. MiniMax. **[MiniMax-M4: Scaling Model Intelligence Under Compute Constraints](https://arxiv.org/abs/2612.11484)** & **[Forge V2.0: Cluster-Scale Agentic RL Systems and Algorithms Behind MiniMax M4](https://huggingface.co/blog/MiniMaxAI/forge-v2)**. arXiv:2612.11484 / Hugging Face Blog, 2026. — 披露 2.74T / 384 路由专家 MoE 架构、FP4/FP8 QAT、权重同步边界随机舍入消除亚网格更新死区，以及 Checkpoint Service 1%–10% Delta 热切换（3T 专家切换低于 10 秒）。
14. Moonshot AI. **[Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653)** & **[Kimi-K3.1-Pro Model Card](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)**. arXiv:2607.24653 / Hugging Face, 2026. — 披露 2.8T / 104B 激活、93 层 896 路由专家 Stable LatentMoE 与原生 MXFP4/MXFP8 QAT 规格，作为 3T 级多专家张量打包与权重分发瓶颈算例来源。
15. DeepSeek-AI. **[DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)**. arXiv:2606.19348, 2026. — 披露 1.6T `DeepSeek-V4-Pro` 与 284B `DeepSeek-V4-Flash` 规模参数，用于多万亿级参数权重同步理论带宽估算。
