---
title: "流水线并行负载均衡：NoopTransformerLayer 空层机制与非对称切分方案对比"
subtitle: "从 MoE 首尾阶段失衡定量拆解出发，剖析空层占位、VPP 块级排布与 Megatron / MindSpeed / TorchTitan 主干实现"
date: "2026-12-13"
updated: "2026-12-13"
category: "pre-training"
keywords: ["流水线并行", "Megatron", "MoE", "MindSpeed", "TorchTitan"]
summary: "在大词表稀疏 MoE 预训练中，流水线末段的 LM Head 与 Loss 计算折合的等效层数显著高于稠密模型，容易成为整条 1F1B 流水线的长板瓶颈。本文结合 Megatron-LM、MindSpeed 与 TorchTitan 主干源码，定量拆解首尾失衡成因、NoopTransformerLayer 空层占位与 VPP 块级排布差异，并对比四种非对称切分方案的工程边界。"
featured: false
---

在大型 Transformer 模型的 3D 并行预训练中，标准流水线并行（Pipeline Parallelism, PP）默认把 $L$ 个 Transformer 层均分给 $p$ 个流水阶段（Stage）。当层数 $L$ 恰好被 $p$ 整除时，表面上每个 Stage 持有相同的层数，实际耗时却很少均衡：Stage 0 附带词嵌入（Embedding）并承受最高的在途激活峰值，最后一段（Stage $p-1$）则要额外执行 Final Norm、大词表输出投影（LM Head）与交叉熵损失（Cross-Entropy Loss）。

这个问题在稀疏混合专家（MoE）模型上会明显放大。MoE 将单个 Transformer 层的激活算力压缩到同总参稠密模型的几分之一，而大词表（如 $V = 128\text{K}\text{--}152\text{K}$）的 LM Head 仍然是面向全部 token 的稠密矩阵乘。结果是末段附加计算折合的「等效 Transformer 层数」显著抬高，拖慢整个 1F1B 或 Interleaved 1F1B（VPP）流水线的步进节奏。

工程上绕过均匀整除约束的常见做法之一，是引入无参数恒等映射的空层 `NoopTransformerLayer` 占用虚拟层槽位，在不改动真实网络结构的前提下重塑各 Stage 的实际层数配比；与此同时，新版开源框架也陆续提供了原生的非对称切分与自定义排布能力。下文所有框架接口与实现细节均核对自上游主干提交：`NVIDIA/Megatron-LM`（`fd8330e`，2026-12-13）、`Ascend/MindSpeed`（`40ad7a3`，2026-12-09）、`Ascend/MindSpeed-LLM`（`2934ad6`，2026-12-11）以及 `pytorch/torchtitan`（`57b06f2`，2026-12-12）。

## 1. 流水线首尾失衡的成因：为什么 MoE 场景更突出

### 1.1 短板约束与失衡气泡放大

在 1F1B 与 Interleaved 1F1B（VPP）调度下，每个 micro-batch 必须按顺序穿过全部 $p$ 个流水阶段，且相邻阶段之间存在严格的点对点（P2P）激活与梯度依赖。设阶段 $s \in \{0, \dots, p-1\}$ 处理单个 micro-batch 的前向与反向总耗时为 $T_s = T_s^{\text{fwd}} + T_s^{\text{bwd}}$，每步包含 $m$ 个 micro-batch、虚拟流水切分数为 $v$。

在各阶段完全均衡（$T_0 = \dots = T_{p-1} = \bar{T}$）的理想条件下，Interleaved 1F1B 的理论流水气泡率为（Narayanan et al., arXiv:2104.04473）：

$$
r_{\text{bubble}}^{\text{ideal}} = \frac{p - 1}{v \cdot m + p - 1} \approx \frac{p - 1}{v \cdot m}
$$

一旦存在最慢阶段 $T_{\max} = \max_s T_s > \bar{T}$，稳态 1F1B 的全局节拍就由 $T_{\max}$ 决定。其余较快的阶段每处理完一个 micro-batch，都必须等待最慢阶段完成 P2P 握手，单步总耗时近似满足：

$$
T_{\text{step}} \;\gtrsim\; m \cdot T_{\max} + T_{\text{warmup/cooldown}}
$$

即使 $m$ 足够大、冷启动与排空气泡趋近于零，单靠负载不均就会引入一个无法被增大 micro-batch 数消除的稳态气泡下界：

$$
r_{\text{imbalance}} \;\approx\; 1 - \frac{\bar{T}}{T_{\max}}, \qquad \bar{T} = \frac{1}{p}\sum_{s=0}^{p-1} T_s
$$

以 $p = 6$ 为例：若前 5 个 Stage 耗时为 $8$ 单位，最后一个 Stage 因额外输出层耗时达到 $10$ 单位（仅多出 $25\%$），仅失衡项就会带来 $1 - \frac{50/6}{10} = 16.67\%$ 的常驻算力空转，远高于增大 VPP 省下来的启动气泡。

### 1.2 首段与尾段的非对称开销拆解

均匀切分 $L$ 层时，中间阶段（Stage $1 \dots p-2$）只承载纯 Transformer 层，而首尾两段分别叠加了两类不同性质的负载：

1. **首段（Stage 0）——激活显存压力最大，计算附加较轻**：
   - **Word Embedding 与位置编码**：查表前向开销通常远小于单层 Transformer，但反向阶段需对词表梯度做稀疏累加；若启用权重绑定（Tied Embedding），每步反向末尾还需在 Stage 0 与 Stage $p-1$ 之间执行一次大词表梯度的 `All-Reduce`。
   - **1F1B 在途激活峰值最高**：在标准 1F1B（$v=1$）下，Stage 0 在首个反向返回前需连续发射 $p$ 个 micro-batch 的前向，在途激活数是末段的 $p$ 倍。在 Interleaved 1F1B（$v > 1$）下，Megatron-LM 中 rank $r$ 的 warmup 块数为：
     $$
     n_{\text{warmup}}(r) = \min\!\big(2(p - r - 1) + (v - 1) p,\; m \cdot v\big)
     $$
     Stage 0 的在途块数始终为全流水线最高（达到 $n_{\text{warmup}}(0) + 1$ 块），因此最先触发 OOM。
2. **尾段（Stage $p-1$）——计算与瞬时显存双高**：
   - **Final Norm + LM Head 稠密投影**：将所有 token 的隐藏态 $\mathbf{H} \in \mathbb{R}^{(B_{\text{micro}} \cdot S) \times h}$ 线性映射为词表维度的 Logits $\mathbf{Z} \in \mathbb{R}^{(B_{\text{micro}} \cdot S) \times V}$。即便开启张量并行（Vocab-Parallel），每个 TP rank 仍需完成 $(B_{\text{micro}} \cdot S) \times h \times (V / \text{TP})$ 的矩阵乘以及跨 TP 组的规约通信。
   - **FP32 Logits 峰值显存与 Cross-Entropy**：为保证 Softmax 数值稳定，Cross-Entropy 通常将 Logits 提升至 FP32 并在词表维计算 `log_softmax`（除非接入 Chunked Loss 分块算子，其显存优化机制可参阅 [ChunkLoss 设计与显存拆解](#/post/rl-chunkloss-design)）。单张卡单 micro-batch 仅 FP32 Logits 一项就会产生：
     $$
     M_{\text{logits}} = \frac{B_{\text{micro}} \cdot S \cdot V \cdot 4\text{ bytes}}{\text{TP}}
     $$
     反向阶段还要同时保留或重算概率分布以求 $\nabla_{\mathbf{Z}}\mathcal{L}$ 与 $\nabla_{\mathbf{W}_{\text{head}}}\mathcal{L}$，这部分高带宽访存与大尺寸 GEMM 直接拉长尾段的壁钟时间。

### 1.3 定量对照：48 层 MoE 与 70B 稠密模型的尾段等效层数

为了定量观察为何 MoE 对尾段失衡更敏感，我们构造一组参数完全公开的 48 层稀疏 MoE 基准规格，并与同总参量级的 70B 稠密模型对比。统一设序列长度 $S = 4096$、词表大小 $V = 152{,}064$（当前主流多语种大词表量级）、采用无偏置 SwiGLU 与 GQA 注意力，前向 FLOPs 按矩阵乘 $2 \times \text{MACs}$ 与因果注意力 $2 S h$ 口径核算：

- **48 层 MoE 示例规格（约 62.2B 总参 / 9.6B 激活参，含非绑定 Embedding 与 LM Head）**：$L = 48$、隐藏维 $h = 4096$、注意力头 $n_q = 32, n_{kv} = 8, d_{\text{head}} = 128$；每层含 $E = 64$ 个路由专家（Top-$K = 6$ 激活）与 $1$ 个共享专家，单专家中间维 $d_{\text{ff}} = 1536$。
- **70B 稠密参照规格**：$h = 8192$、$n_q = 64, n_{kv} = 8, d_{\text{head}} = 128$、SwiGLU 中间维 $d_{\text{ff}} = 28{,}672$。

| 计算项（单 token 前向 FLOPs，$S=4096, V=152{,}064$） | 48 层 MoE 示例（$h=4096$） | 70B 稠密参照（$h=8192$） |
| :--- | :---: | :---: |
| 注意力线性投影（Q/K/V/O，$5 h^2$ 或 $4.5 h^2$） | $83.89\text{M}$ | $301.99\text{M}$ |
| 因果自注意力核心（$2 S h$） | $33.55\text{M}$ | $67.11\text{M}$ |
| 单层激活 FFN（MoE: $6(K+1)h d_{\text{ff}}$；Dense: $6 h d_{\text{ff}}$） | $264.24\text{M}$ | $1{,}409.29\text{M}$ |
| **单个 Transformer 层前向总计** | **$381.68\text{M}$** | **$1{,}778.38\text{M}$** |
| **LM Head 投影前向（$2 h V$）** | **$1{,}245.71\text{M}$** | **$2{,}491.42\text{M}$** |
| **$\text{FLOPs}_{\text{LM Head}} / \text{FLOPs}_{\text{1 Layer}}$** | **$3.26\times$** | **$1.40\times$** |
| 单微批 FP32 Logits 显存（$B_{\text{micro}}=1$，TP1 / TP8） | $2.32\text{ GiB}$ / $0.29\text{ GiB}$ | $2.32\text{ GiB}$ / $0.29\text{ GiB}$ |

上表给出了一条明确的量化分界：在相同 $152\text{K}$ 词表下，70B 稠密模型的 LM Head 前向计算量约为单个稠密层的 $1.40\times$，而在 48 层 MoE 示例中，LM Head 前向计算量高达单个激活 MoE 层的 **$3.26\times$**。

需要区分「纯 FLOPs 比值」与「实际壁钟等效层数 $c_{\text{out}}$」：单个 MoE 层在真实集群上除了矩阵乘，还要承担 Router 打分、Token 置换、EP `All-to-All` 通信与较低算术强度的 Grouped GEMM，因此单层壁钟时间比纯 FLOPs 估算更长；而 LM Head 是规整大矩阵乘叠加访存密集型 FP32 Vocab-Parallel Cross-Entropy，其整体硬件利用率通常高于稀疏 MoE 层。综合两方面效应后，大词表 MoE 尾段输出与损失模块的实际壁钟耗时，在工程实践中往往折合 **$c_{\text{out}} \approx 1.5\text{--}2.5$ 个等效 Transformer 层**（具体值随 $V$、$h$、序列长度、是否开启 TP 与 Chunked Loss 变化，必须以目标集群 Profiler 实测为准）。

## 2. NoopTransformerLayer 的实现原理与 48 层算例拆解

### 2.1 空层模块的源码机制（MindSpeed 实现核对）

`NVIDIA/Megatron-LM`（`fd8330e`）主干并不包含 `NoopTransformerLayer` 类，而是通过后文第 4 节对比的原生布局接口解决失衡。在基于 Megatron-Core 扩展的 `Ascend/MindSpeed`（`40ad7a3`）与相关衍生框架中，空层机制通过 `--noop-layers` 命令行参数与 `NoopLayersFeature`（位于 `mindspeed/features_manager/pipeline_parallel/noop_layers.py`）以补丁方式接入，共覆盖四处核心逻辑：

1. **空层定义（`mindspeed/core/pipeline_parallel/noop_layers/adaptor.py`）**：
   ```python title="mindspeed_noop_layer.py"
   class NoopTransformerLayer(MegatronModule):
       def __init__(self, layer_number: int):
           super().__init__(None)
           self.layer_number = layer_number

       def forward(
           self,
           hidden_states: Tensor,
           attention_mask: Optional[Tensor],
           context: Optional[Tensor] = None,
           *args,
           **kwargs,
       ):
           return hidden_states.clone(), context
   ```
   `NoopTransformerLayer` 不持有任何可学习参数，不执行注意力和 MLP 计算，仅记录全局 `layer_number` 并在前向透传张量。这里调用 `hidden_states.clone()` 而非直接返回原张量引用，目的是避免在开启激活重计算、流水线缓冲复用或下游原地算子时触发 PyTorch Autograd 的张量版本冲突（aliasing / in-place modification 错误）；反向传播时 `clone()` 的梯度仅执行等价的恒等回传，开销极小。

2. **按全局索引替换构建（`mindspeed/core/pipeline_parallel/noop_layers/transformer.py`）**：
   `NoopLayersFeature.post_validate_args` 将逗号分隔的 `--noop-layers` 解析为 0-based 整数集合，并校验所有索引满足 $0 \le i < \text{num\_layers}$。随后 `build_layers_impl` 接管 `TransformerBlock._build_layers`，按当前 `(pp_rank, vp_rank)` 的偏移计算 1-based 的 `global_layer_number`：
   ```python title="mindspeed_build_layers.py"
   def build_layer(layer_spec, layer_number):
       global_layer_number = _get_layer_offset(transformer.config) + layer_number
       if (
           isinstance(transformer.config.noop_layers, set)
           and global_layer_number - 1 in transformer.config.noop_layers
       ):
           return noop_trasformer(global_layer_number)
       return build_module(
           layer_spec,
           config=transformer.config,
           layer_number=layer_number,
       )
   ```
   由于 `NoopTransformerLayer` 仍占满 `TransformerBlock.layers` 中的一个槽位，Megatron 原有的均匀切分校验 `num_layers % (PP * VPP) == 0` 和调度循环完全无需修改。

3. **FLOPs 与 MFU 统计修正（`calc_flop.py`）**：
   启用空层后，`args.num_layers` 从真实层数 $L$ 增大为虚拟槽位数 $L + L_{\text{noop}}$。如果不做修正，Megatron 原生 `num_floating_point_operations` 会把空层也算进理论 FLOPs，导致日志里的 TFLOPS 与 MFU 虚高。MindSpeed 的 `calc_flop` 补丁在调用原估算函数前临时执行 `args.num_layers -= len(args.noop_layers)`，返回后再恢复原值。

4. **MoE 辅助损失统计修正（`moe_metrics_tracker.py`）**：
   Megatron 的 `moe_layer_wise_logging_tracker` 默认按 `num_layers` 分配长度为总槽位数的统计张量，并在日志上报时执行 `loss_list.mean()`。空层不会产生路由统计，对应位置恒为 $0$，直接求均值会人为压低记录的辅助损失。MindSpeed 的 `get_mean` 将其改为 `values.sum() / (num_layers - len(noop_layers))` 以剔除空层稀释。

### 2.2 从 PP6/VPP4 到 PP5/VPP5：2 个空层如何重塑层分布

回到前文的 48 层 MoE 模型。在传统均匀切分约束下，48 的正因数只有 $\{1, 2, 3, 4, 6, 8, 12, 16, 24, 48\}$：

- **基线方案（48 层，`PP=6, VPP=4`）**：总虚拟块数为 $6 \times 4 = 24$，每块 $2$ 个真实层，每个 Stage 分配 $8$ 个真实层。当尾段输出与损失耗时折合 $c_{\text{out}} = 2.0$ 个等效层时，Stage 5 的实际负载达到 $8 + 2.0 = 10.0$，比 Stage 1–4 的 $8.0$ 高出 $25\%$，整条流水线被迫以 Stage 5 的速度运转。
- **空层平衡方案（50 槽位 = 48 真实层 + 2 空层，`PP=5, VPP=5`）**：48 本身不能被 5 整除，但在逻辑上将 `--num-layers` 设为 `50` 并配置 `--noop-layers 48,49` 后，总槽位数变为 $50$，恰好满足 $50 / (5 \times 5) = 2$ 槽位/块、每 Stage $10$ 槽位。此时：
  - Stage 0–3 各承载 $10$ 个真实层（分成 5 个 VPP 块，每块 2 个真实层）；
  - Stage 4 承载 $8$ 个真实层 + $2$ 个空层 + Output/Loss。当 $c_{\text{out}} \approx 2.0$ 时，Stage 4 的实际计算负载为 $8 + 0 + 2.0 = 10.0$，与前 4 个 Stage 的 $10$ 个真实层精确对齐。

下图直观对比了两种切分方式下每个 `(PP rank, VPP chunk)` 的真实层与空层槽位分布：

![48 层 MoE 模型在 PP6/VPP4 均匀切分与 PP5/VPP5 引入 2 个空层后的阶段与 VPP 块负载分布对比](./assets/pp-noop-layer-distribution.svg)

从集群资源视角看，PP 度从 6 降为 5 后，单条流水线消耗的卡数减少 $1/6$。在总卡数不变的大规模集群上，这等价于把原本浪费在尾段等待气泡上的算力释放给数据并行（DP 副本数提升 $20\%$）或其他并行维度，而单个模型副本的真实层数、参数规模与前向数学函数完全不变。

### 2.3 VPP 块级排布的关键细节：集中尾块 vs 分散跨块 vs 首尾各一

仅仅算出「在 Stage 4 放 2 个空层」还不够。在 Interleaved 1F1B（`VPP=5`）中，50 个槽位是按循环交错方式映射到 5 个 Stage 的：

| VPP 轮次 | Stage 0 | Stage 1 | Stage 2 | Stage 3 | Stage 4 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `VPP 0`（层 0–9） | `[0, 1]` + Emb | `[2, 3]` | `[4, 5]` | `[6, 7]` | `[8, 9]` |
| `VPP 1`（层 10–19） | `[10, 11]` | `[12, 13]` | `[14, 15]` | `[16, 17]` | `[18, 19]` |
| `VPP 2`（层 20–29） | `[20, 21]` | `[22, 23]` | `[24, 25]` | `[26, 27]` | `[28, 29]` |
| `VPP 3`（层 30–39） | `[30, 31]` | `[32, 33]` | `[34, 35]` | `[36, 37]` | `[38, 39]` |
| `VPP 4`（层 40–49） | `[40, 41]` | `[42, 43]` | `[44, 45]` | `[46, 47]` | `[48, 49]` + Output/Loss |

仔细观察 Stage 4 的 5 个 VPP 块，就会发现**空层放到哪个 VPP 块，直接决定块级时序是否存在新的气泡**：

1. **尾块集中摆放（`--noop-layers 48,49`）**：2 个空层全部落入 `(Stage 4, VPP 4)`。Stage 4 的 5 个块耗时分别为 `[2.0, 2.0, 2.0, 2.0, 0 + c_out]`。当 $c_{\text{out}} = 2.0$ 时，Stage 4 内部 5 个块全部等于 `2.0`，与 Stage 1–3 的每个块完全一致，实现块级对齐（Chunk-Level Balance）。
2. **分散跨块摆放（例如 `--noop-layers 39,49`）**：1 个空层在 `VPP 3`，1 个在 `VPP 4`。此时 Stage 4 的总负载仍然是 $8 + c_{\text{out}} = 10.0$，与集中摆放的 Stage 总量完全相同。但块级耗时变成了 `[2.0, 2.0, 2.0, 1.0, 1.0 + c_out]`——当 $c_{\text{out}} = 2.0$ 时，`VPP 3` 仅需 `1.0`，而 `VPP 4` 高达 `3.0`。由于 Interleaved 1F1B 要求 `VPP 4` 的前向立刻衔接同一块的反向并向 `Stage 3` 发送梯度，这个 `3.0` 的长块会在每轮循环中卡住相邻 rank，造成明显的**块间失衡气泡**。
3. **首尾各放一层（`--noop-layers 0,49`）**：1 个空层在 `(Stage 0, VPP 0)`，1 个在 `(Stage 4, VPP 4)`。当尾段附加开销较轻（$c_{\text{out}} \approx 1.0$，例如词表较小、采用 Chunked Loss 或稠密模型）时，`(Stage 4, VPP 4)` 为 `1.0 + 1.0 = 2.0`，恰好与中间块对齐，同时 `(Stage 0, VPP 0)` 降为 `1.0 + c_emb`，还能有效降低 Stage 0 的峰值激活显存。

下图基于第 5 节的离散事件仿真坐标，展示了在 $c_{\text{out}} = 2.0$ 时上述三种排布在 Interleaved 1F1B 稳态窗口中的真实时序差异：

![PP6/VPP4 基线、PP5/VPP5 分散空层与尾块集中空层在 Interleaved 1F1B 下的稳态时序与气泡传播对比](./assets/pp-interleaved-1f1b-timeline.svg)

> [!IMPORTANT] 块级均衡优先于 Stage 总量均衡
> 在开启 VPP（$v > 1$）时，负载平衡的最小粒度不是「单个 PP Stage 的总层数」，而是「单个 `(PP rank, VPP chunk)` 的执行时长」。哪怕 Stage 总耗时完全一致，只要包含 Output/Loss 的末尾 VPP 块显著长于其余块，Interleaved 1F1B 仍会因 P2P 依赖链产生额外的块间等待气泡。

### 2.4 理论指标与离散事件仿真对比（PP6/VPP4 vs PP5/VPP5）

为避免凭经验估算收益，我们直接用第 5 节的确定性离散事件仿真器模拟标准 Megatron-LM Interleaved 1F1B 调度（严格遵循每卡顺序执行、跨卡 P2P 激活/梯度依赖及 $T^{\text{bwd}} = 2 T^{\text{fwd}}$ 关系）。取 $m = 60$ 个 micro-batch（同时被 $p=6$ 与 $p=5$ 整除，满足 Megatron Interleaved 1F1B 的 $m \bmod p = 0$ 约束）、$c_{\text{emb}} = 0.2$，在不同尾段等效层数 $c_{\text{out}} \in \{1.0, 1.5, 2.0, 2.5\}$ 下的完整仿真结果如下（归一化单微批卡时定义为 $\frac{p \cdot T_{\text{step}}}{m}$，单位为单个真实层前向耗时，越低代表同卡数集群吞吐越高）：

| 尾段等效层数 $c_{\text{out}}$ | 切分方案 | 单步总耗时 $T_{\text{step}}$ | 归一化卡时 $\frac{p \cdot T_{\text{step}}}{m}$ | 实际流水气泡率 | 各 Stage 负载（前向等效层） | Stage 0 峰值在途真实层数 |
| :---: | :--- | :---: | :---: | :---: | :--- | :---: |
| **$1.0$** | `48L PP6/VPP4`（基线） | $1653.6$ | $165.36$ | $10.74\%$ | `[8.2, 8, 8, 8, 8, 9.0]` | $58$ |
| $1.0$ | `50L PP5/VPP5` `noop={48,49}` | $1841.2$ | $153.43$ | $3.80\%$ | `[10.2, 10, 10, 10, 9.0]` | $58$ |
| $1.0$ | `50L PP5/VPP5` `noop={0,49}`（首尾） | **$1821.6$** | **$151.80$** | **$2.77\%$** | `[9.2, 10, 10, 10, 10.0]` | **$49$** |
| **$1.5$** | `48L PP6/VPP4`（基线） | $1743.6$ | $174.36$ | $14.49\%$ | `[8.2, 8, 8, 8, 8, 9.5]` | $58$ |
| $1.5$ | `50L PP5/VPP5` `noop={48,49}`（尾块） | **$1841.7$** | **$153.48$** | **$2.85\%$** | `[10.2, 10, 10, 10, 9.5]` | $58$ |
| $1.5$ | `50L PP5/VPP5` `noop={39,49}`（分散） | $1866.0$ | $155.50$ | $4.12\%$ | `[10.2, 10, 10, 10, 9.5]` | $58$ |
| $1.5$ | `50L PP5/VPP5` `noop={0,49}`（首尾） | $1911.6$ | $159.30$ | $6.40\%$ | `[9.2, 10, 10, 10, 10.5]` | $49$ |
| **$2.0$** | `48L PP6/VPP4`（基线） | $1833.6$ | $183.36$ | $17.87\%$ | `[8.2, 8, 8, 8, 8, 10.0]` | $58$ |
| $2.0$ | `50L PP5/VPP5` `noop={48,49}`（尾块） | **$1851.0$** | **$154.25$** | **$2.37\%$** | `[10.2, 10, 10, 10, 10.0]` | $58$ |
| $2.0$ | `50L PP5/VPP5` `noop={39,49}`（分散） | $1941.0$ | $161.75$ | $6.89\%$ | `[10.2, 10, 10, 10, 10.0]` | $58$ |
| $2.0$ | `50L PP5/VPP5` `noop={0,49}`（首尾） | $2001.6$ | $166.80$ | $9.71\%$ | `[9.2, 10, 10, 10, 11.0]` | $49$ |
| **$2.5$** | `48L PP6/VPP4`（基线） | $1923.6$ | $192.36$ | $20.93\%$ | `[8.2, 8, 8, 8, 8, 10.5]` | $58$ |
| $2.5$ | `50L PP5/VPP5` `noop={48,49}`（尾块） | **$1917.0$** | **$159.75$** | **$4.79\%$** | `[10.2, 10, 10, 10, 10.5]` | $58$ |
| $2.5$ | `50L PP5/VPP5` `noop={39,49}`（分散） | $2031.0$ | $169.25$ | $10.13\%$ | `[10.2, 10, 10, 10, 10.5]` | $58$ |

> [!NOTE] 仿真口径与静态显存代价边界
> 上表数据来自确定性离散事件流水线模型（忽略 P2P 通信抖动、MoE 动态路由偏斜与框架内核调度开销），用于定量隔离「切分拓扑与空层排布」本身带来的气泡差异，不等同于特定硬件集群的实测端到端加速比。同时需要注意一个常被忽略的显存代价：将 PP 从 6 缩减到 5 后，Stage 0–3 的单卡静态参数与优化器状态从 8 个真实层增至 10 个真实层（$+25\%$）；工程落地时通常需要借助分布式优化器（ZeRO-1）、更大 DP/TP 分片或 FSDP 来吸收这部分静态权重增量。

对照上表可以归纳出三条直接可操作的结论：

1. **大词表 MoE 典型区间（$c_{\text{out}} \in [1.5, 2.5]$）下，`noop={48,49}` 全面领先**：以 $c_{\text{out}} = 2.0$ 为例，实际气泡率从基线的 $17.87\%$ 降至 $2.37\%$，归一化单微批卡时从 $183.36$ 降至 $154.25$；即便与 Stage 总量完全相同的分散排布 `noop={39,49}` 相比，尾块集中摆放也少产生 $4.52$ 个百分点的块间失衡气泡。
2. **尾段较轻（$c_{\text{out}} \approx 1.0$）时，`noop={0,49}` 反超**：此时把 2 个空层全压在尾段反而会让尾段过轻（$9.0 < 10.0$），改为首尾各放 1 个空层能把气泡进一步压至 $2.77\%$，并把 Stage 0 的峰值在途真实层数从 $58$ 降至 $49$。
3. **Stage 0 峰值激活数在 `PP6/VPP4` 与 `PP5/VPP5 (tail)` 之间恰好持平**：虽然 `PP5/VPP5` 每 Stage 多了 2 个真实层，但两者在 Stage 0 的 warmup 块数均为 $n_{\text{warmup}}(0) = 2(6-1) + 3 \times 6 = 28$ 与 $2(5-1) + 4 \times 5 = 28$，峰值在途块数同为 $29$ 块、每块 $2$ 个真实层，总计都是 $58$ 个「层 × 微批」激活副本。

## 3. 工程落地边界与四类常见坑点

空层方案实现简洁，但本质上是在配置层向模型注入了「虚假层数」。在长期预训练与跨阶段迁移（如预训练切 SFT 或推理导出）中，需要逐项核对以下四类工程边界。

### 3.1 层号偏移与 Checkpoint 转换兼容性

Megatron-Core 的 `TransformerBlock.sharded_state_dict`（`megatron/core/transformer/transformer_block.py`）使用 1-based 的 `layer.layer_number` 计算每层在分布式 Checkpoint 中的全局偏移：`global_layer_offset = layer.layer_number - 1`。当引入 `noop_layers` 后，会出现两类直接影响权重保存与加载的行为：

- **空层放在末尾（如 `48,49`）**：前 48 个真实层的 `global_layer_offset` 仍为 `0..47`，与原始 48 层模型逐层一一对应，但 Checkpoint 元数据中的 `num_layers` 已变为 `50`，直接以 `num_layers=48` 加载或更改 PP/VPP 配置时仍会触发形状/层数校验错误。
- **空层放在首部或中部（如 `0,49`）**：真实第 0 层在 Megatron 内部会被编号为 `layer_number = 2`（全局偏移 `1`），后续所有真实层的键名索引全部顺延 `+1`。此时必须依赖专门的映射转换逻辑。

在 `Ascend/MindSpeed-LLM`（`2934ad6`）的 `mindspeed_llm/tasks/checkpoint/convert_hf2mg.py` 中，可以看到开源社区处理该问题的标准模式：转换脚本先算出真实层数 `num_real_layers = num_layers - len(noop_layers)`，维护真实 HF 层索引队列 `0..num_real_layers-1`，再遍历每个 `(pp_rank, vp_rank)` 的本地槽位——遇到属于 `noop_layers` 的全局索引直接跳过，其余槽位按序弹出真实 HF 权重写入。如果团队维护自研转换脚本或需要在训练中途动态切换 `--noop-layers` 位置，必须先为 HF ↔ Megatron 双向转换补齐跳过空层索引的映射测试。

### 3.2 Stage 0 显存倾斜与首尾空层权衡

很多训练任务的瓶颈并非尾段算力，而是 Stage 0 的显存上限（尤其在长序列、开启全量重计算前或大 `micro_batch_size` 场景下）。从第 2.4 节的峰值激活统计可以看到一个容易被直觉忽略的放大效应：

在 `PP=5, VPP=5` 下，Stage 0 的 `VPP 0` 块最早进入流水线，也最晚收到对应的反向梯度。在前 28 块 warmup 阶段中，`VPP 0` 块会被连续执行 $5 + 4 = 9$ 个 micro-batch 后才迎来首个反向释放。因此，**每从 `(Stage 0, VPP 0)` 移走 1 个真实层（例如设置层 `0` 为空层），Stage 0 的峰值在途激活副本会直接减少 $9$ 层-微批**（从 $58$ 降至 $49$，降幅 $15.5\%$）；而在 `(Stage 0, VPP 4)` 移走 1 个真实层只能减少 $1$ 层-微批。

如果 Profiler 显示瓶颈在 Stage 0 显存而非尾段算力，空层应优先放在最靠前的 `0` 号层（首段第 0 块），以最小的计算失衡代价换取最大的显存释放；采用后文的原生 `PipelineParallelLayerLayout` 时，同样应把 Stage 0 的减层动作放在 `VPP 0` 块（如 `"Et|..."`）。

### 3.3 MFU 统计、MoE Aux Loss 与 MTP 协同约束

在稀疏 MoE 与现代多 Token 预测（Multi-Token Prediction, MTP，如 DeepSeek-V3 arXiv:2412.19437）训练中，引入空层还会波及三类外围统计与模块：

1. **FLOPs / MFU 口径**：如第 2.1 节所述，未打补丁的 FLOPs 公式会按 50 层核算，使 Transformer 层的理论 FLOPs 虚增 $50/48 \approx 1.042\times$，进而拉高表观 MFU。评估优化前后吞吐时，必须统一以真实 tokens/s 或扣除 `len(noop_layers)` 后的有效 FLOPs 为准。
2. **MoE Aux Loss 与混合层频次边界**：MindSpeed 的 `moe_metrics_tracker.py` 通过 `values.sum() / (num_moe_layers - len(noop_layers))` 修正辅助损失均值。但如果模型同时设置了 `first_k_dense_replace`（前 $k$ 层为稠密层，其余为 MoE 层），且把某个空层放在了稠密层索引位置（例如 `noop_layers = {0}` 且 `first_k_dense_replace = 3`），那么实际缺失的 MoE 层数为 $0$ 而非 `len(noop_layers)`，直接用 `num_moe_layers - len(noop_layers)` 做分母反而会高估 MoE Aux Loss。更稳妥的做法是把空层限制在纯 MoE 层区间，或按真实被替换的 MoE 层集合单独计数。
3. **MTP 模块的尾段叠加**：开启 MTP（如 `mtp_num_layers = 1`）后，MTP 预测头与额外的共享输出投影默认挂载在最后一个 Stage（或在原生布局下独立拆出），进一步推高尾段负载。此时 2 个空层未必够抵消 `LM Head + Loss + MTP` 的复合耗时，需要在 Profiler 实测后考虑 `PipelineParallelLayerLayout` 独立安排 MTP 块，或增加空层/减层配额。

### 3.4 动态负载波动与重计算策略的边界

空层属于编译期与初始化期的静态拓扑调整，适合解决由 Embedding、LM Head、Loss 和 MTP 造成的确定性、长期稳定存在的首尾失衡，但无法消除以下两类问题：

- **MoE 动态路由偏斜**：若某些中段 MoE 层因路由坍缩导致局部专家 token 溢出，耗时抖动会随训练步数迁移，静态空层无法缓解，需要通过路由均衡机制（如 Aux-Loss-Free 偏置或 Quantile Balancing，参见 [Latent MoE 结构设计与训练稳定性分析](#/post/latent-moe-architecture-and-stability)）治理。
- **精细的显存—算力局部补偿**：有时不需要改变 PP 度和总层数，仅对 Stage 0 施加更细粒度的选择性激活重计算以压低显存峰值，或在尾段尚有显存余量时关闭末块重计算（对应 MindSpeed 的 `reduce_recompute_for_last_chunk` 思路）即可缩短最慢 Stage 耗时；但在尾段本身已满载且显存吃紧时，重计算无法再压缩尾段时长，仍需从层数切分下手。

## 4. 四种非对称流水线切分方案横向对比

除了通过空层凑齐均匀整除，新版开源框架也提供了原生的非对称切分能力。对照 `NVIDIA/Megatron-LM`（`fd8330e`）、`Ascend/MindSpeed`（`40ad7a3`）与 `pytorch/torchtitan`（`57b06f2`）主干源码，当前主流的非对称均衡方案可分为四类：

| 对比维度 | `NoopTransformerLayer` (`--noop-layers`) | Megatron 首尾计数 / 占位开关 | Megatron 自定义排布 (`--pipeline-model-parallel-layout`) | TorchTitan 显式模块与权重切分 |
| :--- | :--- | :--- | :--- | :--- |
| **代表框架与源码锚点** | `Ascend/MindSpeed`（`noop_layers/adaptor.py`, `transformer.py`） | `NVIDIA/Megatron-LM`（`transformer_block.py:101-200`, `transformer_config.py:3989-4012`） | `NVIDIA/Megatron-LM`（`pipeline_parallel_layer_layout.py`, `PipelineParallelLayerLayout`） | `pytorch/torchtitan`（`pipeline_parallel.py:555-727`, `config/parallelism.py:68-95`） |
| **核心机制** | 将 `num_layers` 放大至 $L + L_{\text{noop}}$，用恒等映射空层占位以满足均匀整除 | ① `--account-for-embedding/loss-in-pipeline-split`（首/尾各折算 1 虚拟层）；② `--decoder-first/last-pipeline-num-layers`（指定首/尾总层数） | 用字符串显式声明每个 `(pp, vpp)` 块包含的 `E` / `t` / `m` / `L`（支持空块与独立 MTP 块） | ① `pipeline_parallel_first/last_stage_less_layers` 加权自动切分；② `pipeline_parallel_module_fqns_per_model_part` 显式列出每块 FQN |
| **48 层 `PP5/VPP5` 尾段减 2 层能否表达** | 可以（`--num-layers 50 --noop-layers 48,49`） | **均不可直接表达**：`account_for_loss` 固定仅减 1 层；`--decoder-last-pipeline-num-layers 8` 因 `8 % 5 != 0` 在校验期直接报错 | 可以（`"Ett\|(tt\|)*23,L"`，块级与 `noop={48,49}` 严格等价） | 可以（`first_stage_less_layers=0, last_stage_less_layers=2` 自动导出 25 块，末尾仅含 `norm, lm_head`） |
| **真实层号与 Checkpoint 干净度** | 改变 `num_layers`，非尾部空层会引起全局层号偏移，需转换脚本跳过空层 | 保持真实 `num_layers=48` 与连续层号，无需额外转换 | 保持真实 `num_layers=48` 与严格连续层号（`get_layer_offset` 仅累加 `LayerType.decoder`） | `nn.ModuleDict` 裁剪未用层，全局 FQN（`layers.0..47`）保持不变，原生兼容 PyTorch DCP |
| **外围统计侵入度** | 需补丁修正 FLOPs/MFU 与 MoE Aux Loss 分母 | 原生集成，无统计失真 | 原生集成，无统计失真（但校验不允许与 `--hybrid-layer-pattern` 混用） | 原生集成，无虚拟层干扰 |
| **典型适用场景** | 老版本 Megatron 衍生仓、MindSpeed 生态或尚未升级自定义 Layout 的内部训练框架 | 首尾只需各减 1 层，或未开启 VPP / 尾段层数能被 VPP 整除的常规模型 | Megatron-Core 新主干上的复杂大词表 MoE、MTP 与异构 VPP 调优 | 基于 PyTorch 原生 `torch.distributed.pipelining` 与 FSDP2 的预训练栈 |

下面列出三种主流框架实现「48 层 `PP5/VPP5`、尾段末块专跑 Output/Loss（等价于减 2 层）」的真实配置写法，方便直接对照：

```bash title="compare_asymmetric_pp_configs.sh"
# 1. MindSpeed (--noop-layers 方案：虚拟总层数 50，第 48、49 层为空层)
--num-layers 50 \
--pipeline-model-parallel-size 5 \
--num-layers-per-virtual-pipeline-stage 2 \
--noop-layers 48,49

# 2. Megatron-LM 主干 (--pipeline-model-parallel-layout 原生方案：真实 48 层，零空层)
# 25 个 VPP 块：第 0 块 Ett，中间 23 块各 tt，末尾第 24 块仅含 L（Final Norm + LM Head + Loss）
--num-layers 48 \
--pipeline-model-parallel-size 5 \
--pipeline-model-parallel-layout "Ett|(tt|)*23,L"

# 若尾段负载较轻（c_out ≈ 1.0）或需缓解 Stage 0 显存，改为首尾各减 1 层：
# --pipeline-model-parallel-layout "Et|(tt|)*23,tL"
```

在 TorchTitan（`57b06f2`）的 `ParallelismConfig` 中，同样无需引入任何虚拟空层即可自动生成等价的 25 块排布（源码见 `torchtitan/distributed/pipeline_parallel.py` 的 `_generate_llm_fqn_per_model_part`）：

```python title="torchtitan_asymmetric_pp.py"
# 3. TorchTitan 加权自动切分（num_effective_layers = 48 + 0 + 2 = 50 -> 25 块 × 2 层/块）
parallelism.pipeline_parallel_degree = 5
parallelism.pipeline_parallel_schedule = "Interleaved1F1B"
parallelism.pipeline_parallel_layers_per_stage = 2
parallelism.pipeline_parallel_first_stage_less_layers = 0
parallelism.pipeline_parallel_last_stage_less_layers = 2
# 第 0 块自动包含 ["tok_embeddings", "layers.0", "layers.1"]，
# 第 24 块自动包含 ["norm", "lm_head"]（0 个 decoder 层），且全部层 FQN 维持 layers.0..47。
```

Megatron-LM 的 `--decoder-first-pipeline-num-layers` 与 `--decoder-last-pipeline-num-layers` 在无 VPP（`VPP=1`）时使用简洁，但在开启 VPP 后，`TransformerConfig`（`transformer_config.py:4000-4012`）强制要求首尾层数都能被 `virtual_pipeline_model_parallel_size` 整除。对于 48 层 `PP5/VPP5` 来说，尾段 8 层无法整除 `VPP=5`，因此该参数会被直接拒绝。这也是许多旧版 Megatron 分支在引入 `PipelineParallelLayerLayout` 之前，必须依赖 `NoopTransformerLayer` 才能落地的根本原因。

选型上可以按框架版本直接划界：如果代码库已经基于新版 Megatron-Core 或 TorchTitan，优先使用原生 `--pipeline-model-parallel-layout` 或 `first/last_stage_less_layers`（不改动层数元数据，也不需要额外补丁）；如果团队维护的是尚未升级该特性的 Megatron 衍生框架或运行在 MindSpeed 栈上，则采用 `--noop-layers`，优先将空层集中放在最末尾的 VPP 块（或按 Profiler 结果放在首尾极端块），并同步接好 FLOPs、MoE 指标与 Checkpoint 转换校验。

## 5. 最小可验证 Python 流水线仿真与布局校验

下面的独立脚本仅依赖 Python 标准库，无需 GPU 集群即可直接运行。它同时验证了本文全部三组定量结论：

1. **48 层 MoE vs 70B 稠密模型**的前向 FLOPs 比值（$3.26\times$ vs $1.40\times$）与 FP32 Logits 显存核算；
2. **Interleaved 1F1B 离散事件仿真器**：严格遵循 Megatron-LM 的 warmup/steady/cooldown 顺序与跨卡 P2P 依赖，复现第 2.4 节的全部对比数值，并断言 `noop={48,49}` 与 Megatron 原生布局 `"Ett|(tt|)*23,L"` 的步进耗时逐位一致；
3. **块级排布与 Stage 0 峰值激活校验**：定量验证在 $c_{\text{out}} = 2.0$ 时集中尾块显著优于分散跨块（气泡率 $2.37\%$ vs $6.89\%$），以及在 $c_{\text{out}} = 1.0$ 时首尾空层进一步降低气泡（$2.77\%$）并将 Stage 0 峰值在途真实层数从 $58$ 降至 $49$。

```python title="pp_noop_balance_sim.py"
"""Deterministic Interleaved 1F1B simulator and PP load-balance verifier."""

from __future__ import annotations

from dataclasses import dataclass
import re


def verify_moe_vs_dense_ratios() -> None:
    """Verify forward FLOPs ratios and FP32 logits memory for 48L MoE vs 70B Dense."""
    seq_len, vocab = 4096, 152_064

    # 48L MoE: h=4096, GQA 32/8 (d_head=128), E=64 routed (Top-6) + 1 shared, d_ff=1536
    h_m, d_ff_m, n_kv_m, d_head = 4096, 1536, 8, 128
    attn_proj_m = 2 * (h_m * h_m + 2 * h_m * (n_kv_m * d_head) + h_m * h_m)
    attn_core_m = 2 * seq_len * h_m
    ffn_m = 6 * (6 + 1) * h_m * d_ff_m
    layer_m = attn_proj_m + attn_core_m + ffn_m
    lm_head_m = 2 * h_m * vocab
    ratio_m = lm_head_m / layer_m

    # 70B Dense: h=8192, GQA 64/8 (d_head=128), d_ff=28672
    h_d, d_ff_d, n_kv_d = 8192, 28_672, 8
    attn_proj_d = 2 * (h_d * h_d + 2 * h_d * (n_kv_d * d_head) + h_d * h_d)
    attn_core_d = 2 * seq_len * h_d
    ffn_d = 6 * h_d * d_ff_d
    layer_d = attn_proj_d + attn_core_d + ffn_d
    lm_head_d = 2 * h_d * vocab
    ratio_d = lm_head_d / layer_d

    logits_gib_tp1 = (seq_len * vocab * 4) / (1024**3)
    assert abs(ratio_m - 3.26) < 0.01
    assert abs(ratio_d - 1.40) < 0.01
    assert abs(logits_gib_tp1 - 2.32) < 0.01
    print(
        f"[PASS] FLOPs ratio LM_Head/1_Layer: MoE={ratio_m:.2f}x, "
        f"Dense70B={ratio_d:.2f}x, FP32_Logits(TP1)={logits_gib_tp1:.2f} GiB"
    )


def parse_megatron_layout(layout_str: str, pp: int) -> list[list[list[str]]]:
    """Parse Megatron-LM PipelineParallelLayerLayout string into [pp_rank][vpp_rank]."""
    s = layout_str.replace(",", "")
    for pat in (r"\(([^)]+)\)\*(\d+)", r"(.)\*(\d+)"):
        s = re.sub(pat, lambda m: m.group(1) * int(m.group(2)), s)
    chunks = [list(stage) for stage in s.split("|")]
    if len(chunks) % pp != 0:
        raise ValueError(f"Total chunks {len(chunks)} not divisible by pp={pp}")
    vpp = len(chunks) // pp
    return [[chunks[v * pp + r] for v in range(vpp)] for r in range(pp)]


def layout_to_chunk_costs(
    layout_2d: list[list[list[str]]],
    c_emb: float,
    c_out: float,
) -> tuple[list[list[float]], list[list[int]]]:
    """Convert parsed Megatron layout into per-chunk forward costs and real layer counts."""
    pp, vpp = len(layout_2d), len(layout_2d[0])
    costs = [[0.0] * vpp for _ in range(pp)]
    real_layers = [[0] * vpp for _ in range(pp)]
    for r in range(pp):
        for v in range(vpp):
            items = layout_2d[r][v]
            dec = items.count("t")
            real_layers[r][v] = dec
            costs[r][v] = dec + (c_emb if "E" in items else 0.0) + (c_out if "L" in items else 0.0)
    return costs, real_layers


def noop_config_to_chunk_costs(
    pp: int,
    vpp: int,
    num_slots: int,
    noop_layers: set[int],
    c_emb: float,
    c_out: float,
) -> tuple[list[list[float]], list[list[int]]]:
    """Convert MindSpeed --noop-layers config into per-chunk forward costs and real layer counts."""
    if num_slots % (pp * vpp) != 0:
        raise ValueError(f"{num_slots} not divisible by pp*vpp={pp * vpp}")
    per_chunk = num_slots // (pp * vpp)
    costs = [[0.0] * vpp for _ in range(pp)]
    real_layers = [[0] * vpp for _ in range(pp)]
    for v in range(vpp):
        for r in range(pp):
            base = (v * pp + r) * per_chunk
            dec = sum(1 for idx in range(base, base + per_chunk) if idx not in noop_layers)
            real_layers[r][v] = dec
            cost = float(dec)
            if r == 0 and v == 0:
                cost += c_emb
            if r == pp - 1 and v == vpp - 1:
                cost += c_out
            costs[r][v] = cost
    return costs, real_layers


def build_interleaved_1f1b_schedule(
    pp: int, vpp: int, num_microbatches: int
) -> list[list[tuple[str, int, int]]]:
    """Generate per-rank (op_type, vpp_chunk, microbatch_id) order for Interleaved 1F1B."""
    if num_microbatches % pp != 0:
        raise ValueError("num_microbatches must be divisible by pp")
    total_chunks = num_microbatches * vpp

    def chunk_mb(step_idx: int) -> tuple[int, int]:
        group_size = pp * vpp
        grp, rem = divmod(step_idx, group_size)
        return rem // pp, grp * pp + (rem % pp)

    schedule: list[list[tuple[str, int, int]]] = []
    for r in range(pp):
        n_warmup = (
            min(pp - r - 1, total_chunks)
            if vpp == 1
            else min(2 * (pp - r - 1) + (vpp - 1) * pp, total_chunks)
        )
        n_steady = total_chunks - n_warmup
        seq: list[tuple[str, int, int]] = []
        f_idx, b_idx = 0, 0
        for _ in range(n_warmup):
            vc, mb = chunk_mb(f_idx)
            seq.append(("F", vc, mb))
            f_idx += 1
        for _ in range(n_steady):
            vc_f, mb_f = chunk_mb(f_idx)
            seq.append(("F", vc_f, mb_f))
            f_idx += 1
            vc_b, mb_b = chunk_mb(b_idx)
            seq.append(("B", vpp - 1 - vc_b, mb_b))
            b_idx += 1
        while b_idx < total_chunks:
            vc_b, mb_b = chunk_mb(b_idx)
            seq.append(("B", vpp - 1 - vc_b, mb_b))
            b_idx += 1
        schedule.append(seq)
    return schedule


@dataclass(frozen=True)
class SimResult:
    makespan: float
    gpu_time_per_mb: float
    bubble_ratio: float
    stage_loads: tuple[float, ...]
    peak_real_layer_acts: tuple[int, ...]


def simulate_interleaved_1f1b(
    chunk_costs: list[list[float]],
    real_layers: list[list[int]],
    num_microbatches: int,
    bwd_multiplier: float = 2.0,
) -> SimResult:
    """Discrete-event simulation enforcing per-rank order and cross-rank P2P dependencies."""
    pp, vpp = len(chunk_costs), len(chunk_costs[0])
    ops = build_interleaved_1f1b_schedule(pp, vpp, num_microbatches)
    done: dict[tuple[str, int, int, int], float] = {}
    rank_time = [0.0] * pp
    rank_busy = [0.0] * pp
    ptr = [0] * pp
    cur_acts = [0] * pp
    peak_acts = [0] * pp
    completed = 0
    total_ops = pp * len(ops[0])

    while completed < total_ops:
        ready_best: tuple[float, int, str, int, int] | None = None
        for r in range(pp):
            if ptr[r] >= len(ops[r]):
                continue
            kind, vc, mb = ops[r][ptr[r]]
            if kind == "F":
                if r == 0 and vc == 0:
                    dep_time = 0.0
                else:
                    prev_r = (r - 1) % pp
                    prev_vc = vc - 1 if r == 0 else vc
                    dep_key = ("F", prev_r, prev_vc, mb)
                    if dep_key not in done:
                        continue
                    dep_time = done[dep_key]
            else:
                if r == pp - 1 and vc == vpp - 1:
                    dep_key = ("F", r, vc, mb)
                else:
                    next_r = (r + 1) % pp
                    next_vc = vc + 1 if r == pp - 1 else vc
                    dep_key = ("B", next_r, next_vc, mb)
                if dep_key not in done:
                    continue
                dep_time = done[dep_key]
            start = max(rank_time[r], dep_time)
            if ready_best is None or start < ready_best[0]:
                ready_best = (start, r, kind, vc, mb)

        assert ready_best is not None, "Pipeline schedule deadlock detected"
        start, r, kind, vc, mb = ready_best
        dur = chunk_costs[r][vc] * (1.0 if kind == "F" else bwd_multiplier)
        end = start + dur
        rank_time[r] = end
        rank_busy[r] += dur
        done[(kind, r, vc, mb)] = end
        ptr[r] += 1
        completed += 1
        if kind == "F":
            cur_acts[r] += real_layers[r][vc]
            peak_acts[r] = max(peak_acts[r], cur_acts[r])
        else:
            cur_acts[r] -= real_layers[r][vc]

    makespan = max(rank_time)
    avg_busy = sum(rank_busy) / pp
    return SimResult(
        makespan=makespan,
        gpu_time_per_mb=makespan * pp / num_microbatches,
        bubble_ratio=1.0 - avg_busy / makespan,
        stage_loads=tuple(round(sum(row), 2) for row in chunk_costs),
        peak_real_layer_acts=tuple(peak_acts),
    )


def verify_pipeline_strategies() -> None:
    m, c_emb = 60, 0.2

    # Case 1: c_out = 2.0 (large-vocab MoE regime)
    base_c, base_l = noop_config_to_chunk_costs(6, 4, 48, set(), c_emb, 2.0)
    tail_c, tail_l = noop_config_to_chunk_costs(5, 5, 50, {48, 49}, c_emb, 2.0)
    split_c, split_l = noop_config_to_chunk_costs(5, 5, 50, {39, 49}, c_emb, 2.0)
    native_c, native_l = layout_to_chunk_costs(
        parse_megatron_layout("Ett|(tt|)*23,L", pp=5), c_emb, 2.0
    )

    r_base = simulate_interleaved_1f1b(base_c, base_l, m)
    r_tail = simulate_interleaved_1f1b(tail_c, tail_l, m)
    r_split = simulate_interleaved_1f1b(split_c, split_l, m)
    r_native = simulate_interleaved_1f1b(native_c, native_l, m)

    # Tail-concentrated noop and native Megatron layout are mathematically identical
    assert r_tail == r_native
    # Even with identical stage totals, chunk-balanced {48,49} beats split {39,49}
    assert r_tail.stage_loads == r_split.stage_loads
    assert r_tail.bubble_ratio < r_split.bubble_ratio < r_base.bubble_ratio
    assert r_tail.gpu_time_per_mb < r_split.gpu_time_per_mb < r_base.gpu_time_per_mb
    assert r_base.peak_real_layer_acts[0] == r_tail.peak_real_layer_acts[0] == 58

    print(
        f"[PASS] c_out=2.0 | base bubble={r_base.bubble_ratio:.2%}, "
        f"split={r_split.bubble_ratio:.2%}, tail/native={r_tail.bubble_ratio:.2%}"
    )

    # Case 2: c_out = 1.0 (lighter tail / memory-bound Stage 0 regime)
    tail1_c, tail1_l = noop_config_to_chunk_costs(5, 5, 50, {48, 49}, c_emb, 1.0)
    ht1_c, ht1_l = noop_config_to_chunk_costs(5, 5, 50, {0, 49}, c_emb, 1.0)
    r_tail1 = simulate_interleaved_1f1b(tail1_c, tail1_l, m)
    r_ht1 = simulate_interleaved_1f1b(ht1_c, ht1_l, m)

    assert r_ht1.bubble_ratio < r_tail1.bubble_ratio
    assert r_ht1.peak_real_layer_acts[0] == 49
    print(
        f"[PASS] c_out=1.0 | tail bubble={r_tail1.bubble_ratio:.2%}, "
        f"head+tail={r_ht1.bubble_ratio:.2%}, Stage0 peak acts: 58 -> {r_ht1.peak_real_layer_acts[0]}"
    )


if __name__ == "__main__":
    verify_moe_vs_dense_ratios()
    verify_pipeline_strategies()
```

## 参考文献

1. Deepak Narayanan, Mohammad Shoeybi, Jared Casper, et al. **[Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/abs/2104.04473)**. SC '21 / arXiv:2104.04473, 2021. — 提出 Interleaved 1F1B（VPP）流水线调度并推导理想气泡率与在途激活显存边界。
2. DeepSeek-AI. **[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)**. arXiv:2412.19437, 2024. — 分析大规模稀疏 MoE 预训练中的大词表输出、MTP 预测头与流水线均衡工程实践。
3. NVIDIA Megatron-LM Team. **[Megatron-LM Pipeline Layout & TransformerBlock Source (`NVIDIA/Megatron-LM` @ `fd8330e`)](https://github.com/NVIDIA/Megatron-LM/blob/fd8330e0e8fc89c12a6796a83a496e8ab39bc615/megatron/core/transformer/pipeline_parallel_layer_layout.py)**. GitHub Repository, 2026. — 本文核对的 `PipelineParallelLayerLayout`、`get_num_layers_to_build`、`account_for_embedding/loss_in_pipeline_split` 及 `sharded_state_dict` 源码锚点。
4. Ascend MindSpeed Team. **[MindSpeed Noop Layers Feature & Adaptor (`Ascend/MindSpeed` @ `40ad7a3`)](https://github.com/Ascend/MindSpeed/tree/40ad7a3ccabcb124a0d271979ac1d55abd00ab18/mindspeed/core/pipeline_parallel/noop_layers)**. GitHub Repository, 2026. — 本文核对的 `NoopTransformerLayer`、`build_layers_impl`、`calc_flop` 与 `moe_metrics_tracker` 公开实现。
5. Ascend MindSpeed-LLM Team. **[MindSpeed-LLM HF-to-Megatron Checkpoint Conversion (`Ascend/MindSpeed-LLM` @ `2934ad6`)](https://github.com/Ascend/MindSpeed-LLM/blob/2934ad632f78d4f4fc1550b208be38efd9be8241/mindspeed_llm/tasks/checkpoint/convert_hf2mg.py)**. GitHub Repository, 2026. — 本文核对的含 `noop_layers` 模型在 HF 与 Megatron 权重间转换的层号跳过映射实现。
6. PyTorch / TorchTitan Team. **[TorchTitan Pipeline Parallelism & Config Source (`pytorch/torchtitan` @ `57b06f2`)](https://github.com/pytorch/torchtitan/blob/57b06f2e2e7882978f5f979741e846e90c8697d5/torchtitan/distributed/pipeline_parallel.py)**. GitHub Repository, 2026. — 本文核对的 `pipeline_parallel_first/last_stage_less_layers`、`pipeline_parallel_module_fqns_per_model_part` 及 `nn.ModuleDict` 阶段裁剪实现。
