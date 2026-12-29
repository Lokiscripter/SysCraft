---
title: "RL 训练数据面设计与多模态流水线"
subtitle: "对比五种变长序列打包表示、Karmarkar-Karp 跨 DP 同步、TransferQueue 控数分离及图像、音频、视频多模态传输"
date: "2026-12-25"
updated: "2026-12-29"
category: "post-training"
keywords: ["Sequence Packing", "NestedTensor", "TransferQueue", "Ray", "多模态 RL"]
summary: "长尾响应与多模态输入把 RL 后训练的瓶颈从算力推向数据面。本文对照 verl、NeMo-RL、ROLL、AReaL、Miles、OpenRLHF 与 VeOmni 主干源码，对比五种张量装包表示、Dynamic Batch Size 跨 DP 同步、Ray 控数分离传输机制，以及图像、音频、视频多模态 RL 的载荷压缩与负载均衡方法。"
featured: false
---

在单轮短文本 RLHF 中，训练数据面很少成为瓶颈。一个包含 512 条短文本的批次经二维张量 `[B, S]` 补零拼齐后，由 Ray Driver 广播给训练 Worker，总通信量只有几十 MiB，耗时远低于前反向计算。

进入长思维链推理（RLVR）、多轮 Agentic RL 与多模态（图像、音频、视频）后训练后，数据面的三个默认前提不再成立。

第一，序列长度呈重尾分布。同一 batch 中既有 256 token 的短回答，也有 32K token 的长轨迹。二维补零矩阵会把 60% 到 90% 以上的显存、算力和序列化带宽浪费在无效 PAD 上。

第二，单控制器 Ray 传输成为瓶颈。传统 Single-Controller 架构把全量 `DataProto` 汇总到单个 Ray Driver 执行 `concat`、`repeat` 与 `chunk`，再写入 Plasma `/dev/shm`。集群规模扩大后，Driver 内存、Python `pickle` CPU 与单机网卡迅速过载。

第三，多模态载荷叠加 GRPO 组倍增。单条高分辨率图像或 64 帧视频的解码浮点张量是纯文本的数百至数千倍。再乘以 GRPO 组采样倍数 $G = 8\text{–}16$ 后，单个全局 batch 的原始张量体积会达到数百 GiB 甚至 TiB，超出宿主机内存与 `/dev/shm` 容量。

下文依次讨论单机张量表示与打包、跨 DP 动态组批同步、Ray 跨阶段传输以及多模态数据面改造。文中涉及的框架机制与参数均核验自 2026 年 12 月各开源仓库主干源码。

> [!NOTE] 与站内关联文章的边界
> - [Context Parallelism 与 Sequence Packing 下的 LogP 显存优化](/post/verl-cp-packing-logp-memory-opt) 讨论 LM Head 之后本地计算 `log_probs`、跨 CP 聚合标量及因果移位对齐。本文聚焦数据进入模型前的装包、分箱与跨阶段搬运。
> - [异步 RL 系统架构对比](/post/async-rl-architecture-evolution-verl-areal-roll-nemo-miles) 覆盖五大框架的异步控制流、Partial Rollout 与 staleness 采样器。本文聚焦承载变长张量与多模态大对象的数据平面。
> - [Agentic RL 中的轨迹压缩与分叉](/post/agentic-rl-trajectory-compaction-branching) 与 [Harbor 与 Agentic RL 接入生态](/post/harbor-agentic-rl-harness-ecosystem) 覆盖 TITO 网关与前缀树训练。本文在 1.2 节简要对比平铺 1D 打包与前缀树打包的适用边界。
> - [Megatron-LM Loss 计算与梯度缩放历次演进](/post/megatron-loss-scaling-evolution-and-parallel-equivalence) 与 [PyTorch H2D/D2H 异步传输与 CPU Offload 机制](/post/pytorch-async-transfer-cpu-offload-pipeline) 分别对应本文 2.3 节的变长微批梯度归一与 3.2 节的锁页 DMA 与卸载边界。

---

## 1. 变长轨迹的数据装包与压缩表示

### 1.1 为什么 2D Padding 在 RL 长尾分布下会失效

在传统 PyTorch 批处理中，训练器把 $B$ 条变长样本补齐到批内最大长度 $S_{\max} = \max_{1 \le i \le B} L_i$，构成二维矩阵 `[B, S_max]` 与同形状的 `attention_mask`。填充浪费率由下式给出：

$$
\text{Waste}_{\text{pad}} = 1 - \frac{\sum_{i=1}^{B} L_i}{B \cdot S_{\max}}
$$

在 RLVR 数学与代码推理任务中，响应长度通常呈重尾分布。两组具体算例可以直接说明损耗幅度。

在一个 4 样本微批中，四条轨迹的长度分别为 `[1200, 320, 4096, 640]`。有效 token 总数为 $6{,}256$，而 2D 补齐矩阵包含 $4 \times 4{,}096 = 16{,}384$ 个元素，填充浪费率达到 **61.8%**。

在一个 32 样本长尾批次中（$B = 32$），24 条短轨迹长 512 token，6 条中等轨迹长 2,048 token，1 条长轨迹长 8,192 token，另有 1 条长尾轨迹达到 32,768 token 上限。有效 token 总数为 $24 \times 512 + 6 \times 2{,}048 + 8{,}192 + 32{,}768 = 65{,}536$，而 2D 补齐矩阵体积为 $32 \times 32{,}768 = 1{,}048{,}576$，**填充浪费高达 93.75%**。

RL 轨迹还存在**双侧填充**特征。Rollout 阶段为了右对齐批量生成，通常对 `prompt` 执行左填充（Left Padding），对变长 `response` 执行右填充（Right Padding）。每条样本的有效 token 位于矩阵中段，左右两侧都是无效 PAD。即便传统 2D 注意力启用了 `mask_compress` 跳过末尾全 PAD 列，FFN 线性层、激活保存以及中段左右交错的无效区间依然占用显存与矩阵乘算力。

### 1.2 五种张量容器与压缩表示的逐步变换对比

为了消除 60%–90% 以上的填充冗余，开源 RL 框架形成了五类张量装包表示。下图以同一组 4 条变长轨迹为输入，对比它们在压缩变换前后的物理内存排布与元数据索引方式：

![同一个变长 RL 批次在 2D 双侧填充与 Flat 1D Packed、PyTorch Jagged NestedTensor、Megatron THD 及 Prefix-Shared 树打包五种表示下的压缩前后内存布局对比](./assets/rl-packing-before-after-layouts.svg)

#### 1. 2D Padded `TensorDict` 与 `attention_mask`

这是 `verl` 早期 `DataProto`（`verl/protocol.py`）与标准 PyTorch `DataLoader` 的默认布局。训练器把所有样本补齐到固定形状 `[B, S_max]`，并用布尔或整型 `attention_mask` 标记有效位。这种表示的切片、拼接和广播接口统一，几乎所有模型前向都能直接读取。代价是计算量、激活显存和跨进程传输字节数全部按 $B \cdot S_{\max}$ 膨胀。

下面用一组最小微批（$B = 3$）展示双端填充的逐格布局。三条轨迹的 `(prompt, response)` 长度分别为 `(2, 2)`、`(1, 1)` 与 `(3, 3)`，共 12 个有效 token 落在 `[3, 6]` 的 18 格网格内。图中同时标出了 `attention_mask` 以及左填充 RoPE 所需的 masked cumsum `position_ids`：

![2D 双侧填充 TensorDict 内部结构详图：B=3 轨迹在 3×6 网格内的左填充 Prompt、右填充 Response 空洞分布，以及逐格对齐的 attention_mask 与 masked cumsum position_ids](./assets/rl-detail-2d-dual-padded.svg)

#### 2. Flat 1D Packed（`[1, T_total]` 与 `cu_seqlens` / `position_ids`）

Flat 1D Packing 在进入模型前调用 `unpad_input` 剥离所有 PAD token（对应 `verl` 的 `use_remove_padding` / `rmpad`、`OpenRLHF` 的 `--packing_samples` 与 `VeOmni` 的 `position_ids` packing）。它将 $B$ 条有效序列首尾相接，展平为长度为 $T_{\text{total}} = \sum_{i=1}^{B} L_i$ 的连续一维缓冲 `[1, T_total]`。

展平之后，所有 FFN、LayerNorm 与线性投影层只在有效 token 上执行稠密矩阵乘。为了防止样本 $i$ 与样本 $i+1$ 在自注意力中跨样本串联，框架额外维护两份轻量元数据。

第一份元数据是 `cu_seqlens`（Cumulative Sequence Lengths，形状 `[B + 1]`，`int32`）。它记录每条样本在一维缓冲中的起止偏移，例如上文 4 条样本对应 `[0, 1200, 1520, 5616, 6256]`。模型将 `cu_seqlens` 与 `max_seqlen` 传入 `flash_attn_varlen_func`，在片上分块计算块对角因果注意力。

第二份元数据是逐样本归零重排的 `position_ids`。每条样本内部位置编号各自从 `0` 重新递增（`[0..1199, 0..319, 0..4095, 0..639]`），避免 RoPE 位置相位跨样本串扰。若下游需要还原回 2D 样本级输出，框架根据打包期保存的 `indices` 调用 `pad_input`。

Flat 1D Packing 在图编译场景有一项明确边界。动态总长 $T_{\text{total}}$ 每步都在变化，直接开启 `torch.compile` 或 CUDA Graph 会触发反复重编译。为此，`VeOmni`（`docs/usage/data_packing_and_dyn_bsz.md`）与 `verl`（`pad_to_length`）都提供了**尾部分桶补齐（`pad_packed_to_length`）**。打包器先将真实样本紧凑拼接，再在整条序列末尾补齐到固定桶长，将尾部 label 设为 `IGNORE_INDEX` 并在 `cu_seqlens` 末尾追加一个虚段。这种方式既消除内部空洞，又固定了编译图形状。

沿用上面的 `[3, 6]` 微批示例，下图追踪了 `unpad_input` 提取 12 个有效 token 的完整过程。图中展示了原始一维回写索引 `indices = [1, 2, 3, 4, 8, 9, 12..17]`、`cu_seqlens = [0, 4, 6, 12]`、`flash_attn_varlen_func` 内部的 12×12 块对角因果掩码，以及 `pad_input` 还原、直通 packed loss 和尾部分桶对齐三条输出路径：

![Flat 1D Packed rmpad 变换详图：从 3×6 经 unpad_input 展平为 1×12、indices 与归零 position_ids、12x12 块对角因果注意力隔离，以及 pad_input 还原、直通 packed loss 与尾部分桶补齐](./assets/rl-detail-flat-1d-rmpad.svg)

#### 3. PyTorch `NestedTensor`（Jagged Layout，`torch.jagged`）

Flat 1D Packing 消除了计算期 PAD，但把数据张量与边界元数据（`cu_seqlens`、`indices`）拆成了孤立字段。每当框架执行样本切片、重排或过滤时，调用方都必须同步更新所有配套索引，维护成本很高。此外，如果数据在 Rollout 到 Trainer 搬运期间仍保持 2D padded 格式，直到进入前向才 unpad，网络传输和主机内存依然承受 60%–90% 的填充放大。

**PyTorch Jagged `NestedTensor`（NJT，`layout=torch.jagged`）**把 `cu_seqlens` 直接封装为 PyTorch 原生张量类型。它的物理存储只包含两块紧凑缓冲：连续一维数据缓冲 `values`（形状 `[T_total, ...]`）与前缀和偏移 `offsets`（形状 `[B + 1]`，`int64`，语义等价于 `cu_seqlens`）。上层逻辑形状表现为 `(B, j1, ...)`，其中 `j1` 是符号化变长维度。NJT 可以直接放进 `TensorDict` 执行按样本索引、拼接与切分，不再需要人工同步 `attention_mask` 或 `cu_seqlens`。

核对 2026 年 12 月上游主干源码，两大主流框架已将 NJT 用作核心数据容器。

在 **`verl` V1**（`verl-project/verl@10ad34e263a8`）中，`verl/utils/tensor/tensordict_utils.py` 提供了 `nested_tensor_from_tensor_list` 与 `concat_nested_tensors`。框架将 `input_ids`、`position_ids`、`log_probs`、`entropy` 与 `teacher_ids` 统一存为 Jagged `NestedTensor`。进入 `FSDPEngineWithLMHead.prepare_model_inputs`（`verl/workers/engine/fsdp/transformer_impl.py`）时，引擎通过 `input_ids.values().unsqueeze(0)` 与 `input_ids.offsets()` 零拷贝取出 1D 缓冲和 `packed_cu_seqlens`。算完标量 `log_probs` 后，引擎再通过 `torch.nested.nested_tensor_from_jagged(log_probs, cu_seqlens)` 封装返回。

在 **`NeMo-RL`**（`NVIDIA-NeMo/RL@dcaba545448b`）中，`nemo_rl/data_plane/codec.py` 实现了 wire-jagged 编解码层（`pack_jagged_fields`、`to_nested_by_length`、`materialize`）。Worker 在写入 `TransferQueue` 边界即把变长字段压成 Jagged `NestedTensor` 传输，读取端仅在下游需要固定维度时按需还原。

使用 NJT 时必须留意其算子能力边界。PyTorch 原生 `F.scaled_dot_product_attention` 与 `torch.compile` 已支持符号维度 `j1`，可避免动态形状重编译。但标准 NJT 目前只支持单个变长维度，且自定义 Triton Kernel、FlashAttention varlen、Ulysses SP/CP、Megatron-Core 与 MoE 路由算子仍要求普通 dense 张量输入。因此，各框架普遍在传输、缓冲、动态组批与 `TensorDict` 切片层持有 Jagged `NestedTensor`，在进入加速算子边界时零拷贝解包 `.values()` 与 `.offsets()`。另外，从非连续视图组装 NJT 前应对每条样本切片显式调用 `.contiguous()`，防止部分加速器后端因底层大存储视图触发 `values.numel()` 校验失败。

下图沿用长度 `[4, 2, 6]` 的 12 token 示例，展示 NJT 的逻辑视图 `(B=3, j1, D)`、底层物理 `_values` / `_offsets` 与极值缓存、`__torch_dispatch__` 原生算子分发，以及 `FSDPEngine` 边界的零拷贝解包与 `.contiguous()` 校验：

![PyTorch Jagged NestedTensor 内部机制详图：逻辑 (B=3, j1, D) 视图与物理连续 _values/_offsets 分离、__torch_dispatch__ 原生算子路由，以及 FSDP2/CP 边界零拷贝解包与连续性校验](./assets/rl-detail-pytorch-nested-tensor.svg)

#### 4. Megatron-Core `THD` 格式与 `PackedSeqParams`

Megatron-LM 与 TransformerEngine（TE）使用 **`qkv_format="thd"`**（Total tokens × Heads × Head-dim）承载变长打包，以取代 `[S, B, H, D]` 的 `sbhd` 或 `[B, S, H, D]` 的 `bshd`。边界与并行元信息由 `megatron/core/packed_seq_params.py`（核验自 `NVIDIA/Megatron-LM@f1cd7f6b7405`）中的 `PackedSeqParams` 数据类统一管理。

与纯 1D 展平不同，`THD` 在多维并行与低精度训练下需要**受控的逐样本对齐填充**。

首先，`PackedSeqParams` 通过双指针区分真实长度与对齐长度。它同时维护真实有效偏移 `cu_seqlens_q` / `cu_seqlens_kv` 与物理对齐偏移 `cu_seqlens_q_padded` / `cu_seqlens_kv_padded`。

其次，对齐模数取决于并行拓扑与量化配方。开启张量并行序列并行（TP-SP）与 Contiguous CP 时，每条样本补齐到 $\text{TP} \cdot \text{CP}$ 的倍数。开启 Megatron 默认的因果负载均衡 Zigzag CP（每条样本切为 $2 \cdot \text{CP}$ 块并头尾配对分配给各 rank）时，每条样本必须补齐到 $2 \cdot \text{TP} \cdot \text{CP}$ 的倍数。若同时开启 TE FP8 或 NVFP4，还需满足量化块对齐，将总长补齐到 `align_size * 128`。

最后，主干 `PackedSeqParams` 已扩展支持 CUDA Graph、Mamba 与 MoE HybridEP。其 `__post_init__` 根据 `cu_seqlens_q_padded` 与 `total_tokens` 预计算 `seq_idx`（如 `[0,0,0,1,1,2,2,...]`），供 Mamba 与混合架构捕获 CUDA Graph。数据类还新增 `local_cp_size`、`cp_group` 与 `cp_partition_mode`，支持微批级动态上下文并行。在 MoE 专家并行下，各 EP rank 若打包总长不等，会在通信重叠时挂死。为此，`NeMo-RL` 引入了 `moe_hybridep_prepad_packed_inputs: true`，在前向开始前一次性对齐各 EP rank 的打包长度，省去每个 MoE 层内部的标量对齐通信。

下图以有效长度 `[4, 2, 6]` 在 `TP=1, CP=2`（对齐模数 $2 \cdot \text{TP} \cdot \text{CP} = 4$）下的打包为例，标出了 `[T_padded=16, H, D]` 物理存储、`cu_seqlens_q = [0, 4, 6, 12]` 与 `cu_seqlens_q_padded = [0, 4, 8, 16]` 的分工，以及各样本按 4 块头尾交错落到 `CP Rank 0` 与 `CP Rank 1`（各 8 个本地 token）的切分方式：

![Megatron-Core THD 与 PackedSeqParams 详图：有效长度 4/2/6 按 2*TP*CP=4 对齐到 16 token 的双 cu_seqlens 边界、seq_idx 元数据、TE 屏蔽契约与 Zigzag CP 跨卡切分](./assets/rl-detail-megatron-thd-packedseqparams.svg)

#### 5. Prefix-Shared / Tree Packing（与平铺 1D 打包的边界）

前四种格式都按多条独立样本平铺拼接。在 GRPO（同组 $G=8\text{–}16$ 条 response 共享一条长 prompt）或多轮 Agentic RL（多条分支共享数万 token 历史前缀）下，平铺 1D 打包仍会把共享前缀重复计算 $G$ 遍或 $K$ 遍。

**Prefix-Shared / Tree Packing**（如 Tree-MSA、AReaL-DTA、PrefixFlow、psRL）将共享前缀折叠成树结构，只在缓冲区中保留一份前缀 token。它通过逻辑深度 `position_ids` 与树状因果注意力掩码保持前反向梯度严格等价，把前缀算力降至 $1/K$。树状掩码内核、MoE 路由重数恢复与树感知 CP 详见 [Agentic RL 中的轨迹压缩与分叉](/post/agentic-rl-trajectory-compaction-branching) 第 4.3 节。在单轮 RL 或共享前缀占比低于 30% 的场景下，平铺 1D、NJT 与 THD 在吞吐与工程复杂度之间更均衡。

下图以最小 GRPO 分组（1 条长度 4 的共享 prompt `P` 配 $G = 3$ 条 response `R0[3]`、`R1[2]`、`R2[3]`）展示平铺 20 token 压缩为树状 12 token 的布局。图中标出了各分支从深度 4 重启的逻辑 `position_ids` 与共享 KV 反向梯度累加等价式。右侧则给出 12×12 树状因果注意力可见性掩码，其中蓝色列复用 `P` 的单份 KV，阴影区隔离兄弟分支：

![Prefix-Shared 树状打包详图：GRPO 共享前缀从 20 token 压至 12 token、分支逻辑深度 position_ids、共享 KV 梯度累加等价式与 12x12 树状因果注意力可见性掩码矩阵](./assets/rl-detail-prefix-tree-packing.svg)

下表汇总五类张量装包表示的核心取舍：

| 装包表示 | 物理内存布局 | 填充浪费 | 元数据与索引方式 | 框架 / 内核兼容性 | 典型工程归属 |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **2D Padded `TensorDict`** | `[B, S_max]` 稠密矩阵 | 极高（60%–90%+） | `attention_mask [B, S_max]` | 全框架通用，无内核门槛 | 旧版 `verl DataProto`、基础原型 |
| **Flat 1D Packed (`rmpad`)** | `[1, T_total]` 连续一维 | 0%（可选尾部桶补齐） | 外部 `cu_seqlens`、`position_ids`、`indices` | FlashAttn varlen、FSDP + Ulysses，需手工同步切片 | `verl` `rmpad`、`OpenRLHF`、`VeOmni` |
| **PyTorch `NestedTensor` (NJT)** | `values [T_total]` + `offsets [B+1]` | 0% | 封装为 `(B, j1)` 原生张量对象 | 原生 `TensorDict` / SDPA / `torch.compile`，FA/CP/Megatron 需解包 `.values()` | `verl` V1、`NeMo-RL` TQ wire codec |
| **Megatron-Core `THD`** | `[T_padded, H, D]` 连续打包 | 极低（逐样本对齐 pad） | `PackedSeqParams`（双 `cu_seqlens`、`seq_idx`） | Megatron-Core、TE FP8/NVFP4、Zigzag CP、HybridEP | `verl` Megatron、`Miles`/`Slime`、`NeMo-RL` |
| **Prefix-Shared / Tree Packing** | 去重前缀 + 分支后缀平铺 | 消除 $O(K \cdot L_{\text{prefix}})$ 重复 | 树拓扑 + 逻辑 `position_ids` + 树掩码 | 需专用树注意力或 DFS 伴随缓存内核 | MiniMax Tree-MSA、AReaL-DTA、PrefixFlow |

下面这段精简 PyTorch 骨架展示了同一个 2D padded batch 如何先转为零拷贝 Jagged `NestedTensor`，再分别对接 FSDP 1D `rmpad` 与 Megatron `THD` 逐样本对齐：

```python title="packed_jagged_thd_bridge.py"
import torch


def build_jagged_and_thd(
    input_ids_2d: torch.Tensor,
    attention_mask: torch.Tensor,
    align_size: int = 1,
) -> dict[str, torch.Tensor]:
    """Convert 2D padded batch into Jagged NestedTensor and aligned THD metadata."""
    # 1. Strip left/right pads per sample and pack into a Jagged NestedTensor (B, j1)
    seqs = [row[mask.bool()].contiguous() for row, mask in zip(input_ids_2d, attention_mask)]
    jagged = torch.nested.as_nested_tensor(seqs, layout=torch.jagged)

    # 2. Zero-copy unwrap for FSDP / FlashAttention varlen ([1, T_total] + cu_seqlens)
    flat_1d = jagged.values().unsqueeze(0)
    cu_seqlens = jagged.offsets().to(torch.int32)

    # 3. Megatron-Core THD per-sample alignment (e.g., align_size = 2 * TP * CP)
    lengths = cu_seqlens.diff()
    pad = (align_size - lengths % align_size) % align_size
    lengths_padded = lengths + pad
    cu_seqlens_padded = torch.zeros_like(cu_seqlens)
    cu_seqlens_padded[1:] = torch.cumsum(lengths_padded, dim=0)

    thd_buf = torch.zeros(int(cu_seqlens_padded[-1].item()), dtype=flat_1d.dtype, device=flat_1d.device)
    for i, seq in enumerate(seqs):
        s = int(cu_seqlens_padded[i].item())
        thd_buf[s : s + seq.numel()] = seq

    return {
        "jagged": jagged,
        "flat_1d": flat_1d,
        "cu_seqlens": cu_seqlens,
        "thd_buf": thd_buf,
        "cu_seqlens_padded": cu_seqlens_padded,
    }
```

---

## 2. Dynamic Batch Size、负载均衡装箱与跨 DP 同步

只把 2D 矩阵压成 1D packed 序列还不够。如果打包前仍按固定样本数（例如 `micro_batch_size = 4`）切分 micro-batch，某个微批可能凑巧分到 4 条 16K 长样本（总长 64K）而触发 OOM。相邻微批则可能分到 4 条 512 token 短样本（总长 2K），让其他 DP rank 空闲等待。因此训练器必须将 Sequence Packing 与 **Dynamic Batch Size（按 token 预算动态组批）** 配合使用。

### 2.1 按 Token 预算动态切分与 FLOPs 负载建模

Dynamic Batch Size 把切分约束从固定样本数 $m$ 改为**每微批有效 token 总量不超过 `max_token_len`**。

不过，长序列下只按一次项 token 长度 $\sum L_i$ 均衡各微批或各 DP rank 的耗时仍会出现偏差。Transformer 的 FFN 投影计算量随序列长度线性增长 $\mathcal{O}(L)$，而自注意力计算量随单条序列长度平方增长 $\mathcal{O}(L^2)$。一条 16K 序列与 16 条 1K 序列总 token 数相同，前者的注意力 FLOPs 却是后者的 16 倍。

在 `verl/utils/tensor/seqlen_balancing.py`（`verl-project/verl@10ad34e263a8`）中，`calculate_workload()` 引入了解析 FLOPs 负载模型。该函数优先调用已注册模型的 `FlopsCounter` 解析估计器，未注册模型则回退到显式线性项加二次项近似：

$$
W(L) = \frac{6 H}{r_{\text{full}}} \cdot L + L^2
$$

其中 $H$ 为模型隐藏维 `hidden_size`，$r_{\text{full}} \in (0, 1]$ 为混合注意力架构中全注意力层的占比。纯全注意力模型取 $r_{\text{full}} = 1$。未提供配置时，默认线性系数为 `24576`（对应 $H = 4096$）。

各开源框架在动态组批与装箱策略上采用了不同设计。

`verl` 将 Packing 与 Dynamic Batch Size 耦合启用（`use_remove_padding=True` 配合 `use_dynamic_bsz=True`）。规划器先按 `sequence_length_alignment` 将每条样本的对齐成本向上取整，再以 `calculate_workload()` 为权重调用 **Karmarkar-Karp** 切分微批。它还提供 `force_group_size`（保证 RM 成对样本同批）和 `get_group_balanced_partitions`（保证同一 `uid` 共享前缀的样本落在同一 DP rank）。

`NeMo-RL` 在 `docs/design-docs/sequence-packing-and-dynamic-batching.md` 中将 **Sequence Packing**（多条样本拼入同一条 packed 序列）与 **Dynamic Batching**（按相近长度排序分箱、保留 2D 行并缩小 pad）设为互斥开关。`nemo_rl/data/packing/algorithms.py` 内置了 6 种装箱算法。训练期默认推荐 **Modified First Fit Decreasing（MFFD，Johnson & Garey 1985 五阶段启发式）**，Energon SFT 配方默认使用 **Balanced Greedy Knapsack**，其余还提供 `FFD`、`Greedy Knapsack`、`Concatenative` 与 `First Fit Shuffle`。

`AReaL` 在 `MicroBatchSpec`（`docs/en/algorithms/sequence_packing.md`）中提供两种算法：`packing_algorithm: ffd`（默认，速度快，适合均匀分布）与 `kk`（Karmarkar-Karp，适合高 DP 度与双峰长尾分布）。

`VeOmni` 除按物理总 token 数计数（`dyn_bsz_count_mode="total"`）外，还支持按参与损失的有效 token 计数（`effective`）。为了防止 prompt 极长、回复极短的样本导致单个微批超出显存，它同时以 `dyn_bsz_physical_overflow_ratio`（默认 `1.5`）封顶物理总长。

### 2.2 Karmarkar-Karp 装箱、硬上限可行性迭代与 PP 气泡重排

确定单样本负载权重后，规划器需要将 $N$ 条样本划入 $k$ 个总负载尽量接近的分区。朴素贪心算法（`greedy_partition`，逐个放入当前总和最小的桶）在长短悬殊的双峰分布下容易留出较大极差。为此，`verl` 与 `AReaL` 均引入了 **Karmarkar-Karp 多路差分启发式（Largest Differencing Method, LDM）**：

1. 为每个元素构造含 $k$ 个子集的初始状态，最大子集装入该元素，其余 $k-1$ 个为空，以极差 `spread = sets[0].sum - sets[-1].sum` 为键压入最大堆。
2. 每次从堆顶弹出极差最大的两个状态 `state0` 与 `state1`，将 `state0` 降序子集与 `state1` 升序子集一一配对合并，重新排序并压回堆中。
3. 重复合并直至堆中仅剩 1 个状态，其内部 $k$ 个子集即为近似均衡的划分结果。

直接把 Karmarkar-Karp 接到 `max_token_len` 预算上会遇到一处边界问题：**理论下界 $\lceil \sum L_i / \text{max\_token\_len} \rceil$ 不能保证每个分区都不超上限**。原因在于单条样本不可拆分，且 Karmarkar-Karp 均衡的是二次负载 $W(L)$ 而非纯线性 token 和。例如 `max_token_len = 8192`、三条样本长度为 `5000, 5000, 5000` 时，理论下界是 $\lceil 15000 / 8192 \rceil = 2$ 个微批。但无论怎么分配，2 个微批中必有一个装入两条样本（`10000 > 8192`），前向打包时会直接触发显存溢出或断言失败。

早期做法依赖带硬上限的堆划分（`heapq_partition_with_max`）或事后补拆微批。最新 `verl` 主干（`verl/utils/tensor/seqlen_balancing.py` L508–L528）改用全局可行性迭代循环：

1. 先按 `batch_length_alignment` 为 `max_token_len` 预留尾部对齐余量，计算初始 `num_micro_batches`。
2. 进入 `while True` 循环，调用 `get_seqlen_balanced_partitions(workloads, num_micro_batches, equal_size=False)`，检查本地每个分区的真实对齐 token 和是否均满足 `<= max_token_len`。
3. 跨 DP 组执行一次 `dist.all_reduce(within_limit, op=ReduceOp.MIN, group=dp_group)`。只要任意一张 DP 卡存在超限分区，所有 DP 卡同步执行 `num_micro_batches += step`（`step = num_batches_divided_by or 1`）并重算划分，直至全集群满足上限。

启用流水线并行（PP）后，微批排列顺序还会影响 1F1B 调度的启动（warmup）和排空（cooldown）气泡。开启 `use_dynamic_bsz_balance=True` 时，`verl` 先按总负载降序排列微批，再用 `micro_bsz_idx[::2][::-1] + micro_bsz_idx[1::2]` 重排顺序。这种排法把较轻的微批放在序列两端、最重的微批放在中段稳态区，从而缩短 PP 首尾暴露的空泡时长。

![Dynamic Batch Size 下的解析 FLOPs 负载建模、Karmarkar-Karp 分箱硬上限重试循环及跨 DP 微批数同步与死锁对比](./assets/rl-dynamic-bsz-kk-dp-sync.svg)

### 2.3 跨 DP 微批数同步与全局 Token 归一化

分布式训练启用动态组批时，必须满足两项硬约束。

#### 跨 DP 统一微批数以防止 NCCL 死锁

在 FSDP、ZeRO-3 与 Megatron DDP 下，训练器在每个 micro-batch 内部（如参数 All-Gather、MoE All-to-All）及步末梯度归约点都要发起跨 DP 集合通信。如果 DP Rank 0 样本偏短、切出 3 个微批，而 DP Rank 1 切出 4 个微批，Rank 0 跑完第 3 个微批就会进入步末梯度 `AllReduce` 或优化器同步点。此时 Rank 1 仍在第 4 个微批的前向中等待参数 `AllGather`，双方会因集合通信算子不匹配而互等，直到 NCCL Watchdog 超时崩溃。

三大框架都将跨 DP 统一微批数实现为强不变量。

在 `verl` 中，规划器先用 `AllReduce(MAX)` 同步初始 `num_micro_batches`，叠加 `min_num_micro_batch`（PP 最小微批数）与 `roundup_divisible(..., num_batches_divided_by)`（VPP 虚拟流水线整除要求），再在可行性循环中用 `AllReduce(MIN)` 同步递增步长。抛出 `ValueError` 前，它还会先跨 DP `AllReduce` 同步 `max_group_token_len` 与 `min_num_groups`，防止单卡提前异常退出导致其余卡阻塞在下一条集合通信上。

在 `NeMo-RL` 中，`nemo_rl/data_plane/preshard.py` 在 Driver 侧凭 `KVBatchMeta.sequence_lengths` 一次性调用 `shard_by_batch_size(..., bin_count_multiple=DP_world)` 生成各 DP rank 的 `micro_batch_indices` 并写入 `meta.extra_info`。Worker 严格消费预分片结果，禁止在本地重新打包。

在 `OpenRLHF` 中，`openrlhf/trainer/ppo_utils/experience_maker.py` 将 `num_batch` 向上取整为有效 DP actor 数量的整数倍。源码注释直接指出，ZeRO-3 参数收集要求所有 DP rank 执行完全相同次数的前向传播。

#### 动态微批下的全局 Token 级 Loss 归一化

动态组批后，同一个全局 batch 中不同微批包含的样本数与有效 token 数互不相等。例如微批 1 装入 1 条 8K 长样本，微批 2 装入 8 条 1K 短样本。如果训练后端仍按微批各自求平均、步末再除以微批数 $G$，就会复现 [Megatron-LM Loss 计算与梯度缩放历次演进](/post/megatron-loss-scaling-evolution-and-parallel-equivalence) 推导的梯度权重失衡。

开启 Dynamic Batch Size 时，必须采用**全局有效 token 总数归一化**（Megatron `--calculate-per-token-loss` 或 DAPO `token-mean`）。所有 DP 卡先累加各微批的逐 token 损失和，步末统一除以全局有效 token 数 $N_{\text{global}}$。若同时开启 CP，还须与 [CP 与 Sequence Packing 下的 LogP 显存优化](/post/verl-cp-packing-logp-memory-opt) 中的本地 `log_probs` 对齐边界保持一致。

> [!TIP] 反向起始显存峰值的一个实用工程边界
> 即使启用了 Sequence Packing 与 `max_token_len` 上限，RL Actor 更新在反向传播刚启动时仍容易触碰 HBM 峰值，因为重计算激活此时全部驻留显存。前向与反向阶段并不读取 AdamW 的一阶/二阶动量状态（分片前共占约 $8\Psi$ 字节）。可以将 `backward` 与 `optimizer.step` 的状态生命周期解耦。前反向期间仅保留模型权重与 FP32 主权重，将动量留在主机锁页内存，直到执行 `optimizer.step` 前后再按需换入换出。这样可以显著释放显存，为动态打包留出更高的 `max_token_len` 预算。具体异步锁页搬运与防碎片边界见 [PyTorch H2D/D2H 异步传输与 CPU Offload 机制](/post/pytorch-async-transfer-cpu-offload-pipeline)。

下面给出 `rearrange_micro_batches` 核心同步与可行性检查逻辑的最小骨架：

```python title="dp_synced_dynamic_packer.py"
import math
import torch
import torch.distributed as dist


def plan_dp_synced_micro_batches(
    seq_lens: list[int],
    max_token_len: int,
    hidden_size: int,
    dp_group: dist.ProcessGroup | None = None,
    min_num_mb: int = 1,
    mb_divisor: int = 1,
    partition_fn=None,  # e.g. Karmarkar-Karp LDM returning list[list[int]]
) -> list[list[int]]:
    """Compute DP-synchronized micro-batch indices that strictly satisfy max_token_len."""
    assert max(seq_lens) <= max_token_len, "Single sample exceeds max_token_len"
    workloads = [6 * hidden_size * l + l * l for l in seq_lens]

    # 1. Lower bound on micro-batch count, aligned for PP (min_num_mb) and VPP (mb_divisor)
    num_mb = min(len(seq_lens), max(min_num_mb, math.ceil(sum(seq_lens) / max_token_len)))
    if dp_group is not None and dist.is_initialized():
        t = torch.tensor([num_mb], dtype=torch.long, device="cuda")
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=dp_group)
        num_mb = int(t.item())
    num_mb = ((num_mb + mb_divisor - 1) // mb_divisor) * mb_divisor

    # 2. Iterative feasibility check: indivisible samples may overflow max_token_len
    while True:
        parts = partition_fn(workloads, num_mb)
        ok = all(sum(seq_lens[i] for i in p) <= max_token_len for p in parts)
        if dp_group is not None and dist.is_initialized():
            flag = torch.tensor([int(ok)], dtype=torch.int32, device="cuda")
            dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=dp_group)
            ok = bool(flag.item())
        if ok:
            break
        num_mb += mb_divisor

    # 3. Reorder: place lighter micro-batches at both ends to shrink PP warmup/cooldown bubbles
    parts.sort(key=lambda p: sum(workloads[i] for i in p), reverse=True)
    return parts[::2][::-1] + parts[1::2]
```

---

## 3. Ray 体系下的 Rollout 到 Train 跨阶段数据搬运

解决单卡打包与 DP 组均衡之后，大规模集群上的下一个瓶颈通常会转移到 GPU 之外，即 **Rollout 引擎与 Trainer 引擎之间的 Ray 数据传输路径**。

### 3.1 单控制器 DataProto、Driver RPC 与 Plasma 共享内存的瓶颈

早期基于 Ray 的 RL 框架（以 `verl` v0.9 之前的 `RayPPOTrainer` 为代表）采用控数耦合的单控制器数据流，每步按三步流转：

1. 数十到数百个 Rollout Worker 生成轨迹后，将包含 `batch: TensorDict` 与 `non_tensor_batch: dict[str, np.ndarray(dtype=object)]` 的 `DataProto` 经 Ray 返回给单个 Python Driver 进程。
2. Driver 对全集群轨迹依次执行 `DataProto.concat()`、GRPO 组扩增 `repeat(G)`、reward 与 advantage 计算，再按训练集群 DP 拓扑执行 `chunk()`。
3. Driver 把切分后的子批重新序列化并写入 Ray Plasma 对象存储（Linux 下默认挂载在 `/dev/shm`），再由各训练 Worker 通过 `ray.get()` 拉取并反序列化。

当集群超过数十张卡或序列拉长到 16K–32K 后，这条路径会连续遭遇四项资源瓶颈。

第一是 Driver 进程内存峰值翻倍与 OOM。`concat` 为整个全局 batch 分配一块连续大内存，`repeat`、`chunk` 以及写入 Plasma 前的序列化还会产生多份临时副本。单机 Driver 的 CPU RAM 随全局 batch size 与集群规模线性膨胀。

第二是 `non_tensor_batch` 引发严重的 Python `pickle` 开销。对于连续 PyTorch 或 NumPy 数值数组，Ray 可以通过共享内存提供近似零拷贝视图。但 `non_tensor_batch` 使用 `np.ndarray(dtype=object)` 保存变长列表、对话历史、工具 JSON 和多模态图片对象。`object` 数组无法走零拷贝缓冲，每次跨进程传输都要经 Python `pickle` 逐元素序列化与反序列化，导致单核 CPU 飙升并触发数秒级垃圾回收（GC）停顿。

第三是 Plasma `/dev/shm` 容量上限与单对象尺寸限制。容器环境中的 `/dev/shm` 通常只占宿主机内存的 30%–50%，大批量写入很快触发对象溢出落盘（Object Spilling），使吞吐降级为磁盘 I/O 水平。此外，`alibaba/ROLL` 文档（`remote_batch_transfer.md`）记录了一项硬约束：底层 `msgpack` 对单个对象存在 **4 GB 上限**，大批量 `non_tensor_batch` 必须拆片到多个存储单元。

第四是 Driver 单机网卡扇入与扇出拥塞。在训推分离的多机集群中，所有 Rollout 节点先向 Driver 所在单机汇聚，再由同一块网卡扇出给所有 Trainer 节点。全部数据跨网络走两跳，并被单机网卡带宽卡住。

### 3.2 六大开源框架的控数分离数据平面

为绕开单控制器传输瓶颈，2025 至 2026 年的开源 RL 框架普遍采用控数分离架构。控制面继续保持单控制器集中编排，只传递 KB 级元数据与引用键。数据面则下沉为分布式 Worker-to-Worker 直传存储层。

![传统单控制器 Ray Driver / Plasma 耦合传输瓶颈与现代控数分离 TransferQueue / RDMA / RDT 架构及 DP Leader 广播对比](./assets/rl-ray-coupled-driver-vs-transferqueue.svg)

核对六大开源仓库截至 2026 年 12 月的主干源码，各框架的具体实现路径如下。

#### 1. `verl`（`verl-project/verl@10ad34e263a8`）：从 `DataProtoFuture` 到 `TransferQueue` 与 `RayRDT`

`verl` 的传输架构经历了三个阶段：早期经 Driver 全量收发 `DataProto`，中期引入 `DataProtoFuture`（`verl/protocol.py`）延迟传递 Ray `ObjectRef` 避免多余拉取，2026 年 4 月通过 PR `#5401` 在 V1 主线正式集成 **`TransferQueue`**（`Ascend/TransferQueue`，源自 `AsyncFlow` 论文 `arXiv:2507.01663`）。

`TransferQueue` 将数据面抽象为按「行 = 样本索引、列 = 数据字段（`input_ids`、`rollout_log_probs`、`advantages` 等）」组织的分布式二维表。控制面 `TransferQueueController` 只跟踪每个 `(sample, field)` 的生产与消费状态位图，不经手大张量，并允许下游借助 `Sampler`（如 `GRPOGroupNSampler`）和 `StreamingDataLoader` 按微批流式拉取。

数据面由可插拔 `StorageManager` 暴露统一的异步 `put_data`、`get_data` 与 `clear_data` 接口，支持四种存储后端。默认后端是分布式 CPU 内存 Actor `SimpleStorageUnit`。高性能场景可切换至支持 GPU↔DRAM RDMA 的 **`MooncakeStore`**、支持 HBM/DRAM/SSD 分级的 **`Yuanrong`**，或者基于 **Ray Direct Transport（`RayRDT`）** 绕过 Plasma、直接在 Ray Actor 间经 NCCL/NIXL/RDMA 点对点传输。

根据 `verl/docs/data/transfer_queue.md` 记录的实测数据，在 128 × H100 多模态后训练集群上，接入 `TransferQueue` 带来 **49.1%** 的端到端性能提升。在 32 节点 GLM-5.2 集群（Dressage）中，主节点数据面峰值内存下降 **91%**。压测同时验证了 4 节点上超过 8,192 个并发客户端稳定写入 2 TB 数据。

#### 2. `NeMo-RL`（`NVIDIA-NeMo/RL@dcaba545448b`）：`SingleControllerActor`、Wire-Jagged `TransferQueue` 与 DP Leader 广播

`NeMo-RL` 在控制面与训练入口的每一环都执行了零 Driver 大张量约束（见 `nemo_rl/data_plane/README.md` 与 `preshard.py`）。

在写入阶段，Rollout Worker 调用 `codec.pack_jagged_fields` 将变长轨迹压成 Jagged `NestedTensor` 按列写入 `TransferQueue`。后端支持 `simple` 与 `mooncake_cpu`，其中 `mooncake_cpu` 支持 GPUDirect RDMA staging，并在内存占用达 80%（`offload_threshold: 0.8`）时自动溢出到本地 NVMe SSD。控制面只收回轻量的 `KVBatchMeta`（含 `keys`、`sequence_lengths`、`tags`、`extra_info`）。

在分片阶段，Driver 仅凭 `KVBatchMeta.sequence_lengths` 调用 `preshard.shard_meta_for_dp()` 完成各 DP rank 的长度均衡切分，零大张量 I/O。Driver 同时在 `extra_info` 中统一写入 `global_forward_pad_seqlen`，防止各 DP rank 局部补齐导致 MoE All-to-All 或 CP 形状不一致。

在读取阶段，每个 DP 副本组（覆盖整组 TP × CP × PP）仅由 Rank 0 Leader 从 `TransferQueue` 按 `select_fields` 拉取所需列。Leader 随后逐字段经 GPU NCCL 广播（`_broadcast_batched_data_dict`）给同组其余 TP/CP/PP rank，将跨节点数据面读取流量再降低 $\text{TP} \times \text{CP} \times \text{PP}$ 倍。

在可观测性方面，`MetricsDataPlaneClient` 直接上报 `step/frac_of_step`（按最慢进程墙钟统计数据面占步时比例）与 `step/codec/{pack_s, unpack_s}`，帮助定位瓶颈来自传输带宽还是编解码打包。

#### 3. `ROLL`（`alibaba/ROLL@344f0838734a`）：`RemoteBatch` 代理与按需物化

`ROLL` 在 PR `#463` 中引入 **`RemoteBatch`**（`docs_roll/.../remote_batch_transfer.md`），以较低侵入度改造既有 `DataProto` 接口。调用 `DataProto.to_remote()` 后，张量与非张量字段上传至远端后端（默认 `TransferQueue` 对应的 `RowRemoteBatch`，另有 `RayMemoryStore` 参考实现 `ColumnRemoteBatch`），Ray 中只传递轻量引用键。下游通过 `BatchProxy` 保持切片、拼接与重复接口兼容，在消费特定字段时调用 `RemoteBatch.materialize(fields)` 按列拉取，消费完毕后调用 `drop()` 释放存储。

`ROLL` 文档记录了两处具体运维边界。第一，为了绕开 `msgpack` 单对象 4 GB 上限，默认将 `TransferQueue` `SimpleStorage` 拆分为 `num_data_storage_units: 16` 个 CPU Actor。节点需预留约 34+ CPU 核，核数不足会直接抛出 `RuntimeError` 而非挂死。第二，如果在 Agentic Env Worker 中手动提前调用 `to_remote()`，被后续过滤淘汰的样本可能漏掉 `drop()`，引发远端存储泄漏。

#### 4. `AReaL`（`inclusionAI/AReaL@7379e0d8e192`）、`Miles / Slime`（`693d7cb74c02` / `7acc88139631`）与 `OpenRLHF`（`69686e5d108a`）

`AReaL` 在分离式异步架构中通过本地/分布式 Replay Buffer 与分片张量协议 **`RTensor`**（`areal/infra/rpc/rtensor.py`）将轨迹直接从推理服务传给训练侧，省去集中式 `DataProto` 拼接。如 4.2 节所述，`RTensor` 原生支持跨样本分片别名复用。

`Miles` 与 `Slime` 基于 `DefaultDataBuffer` / `RolloutDataSourceWithBuffer` 和粘性路由组织轨迹流。共卡或同节点部署复用共享内存视图以减少拷贝。分离式大规模集群则把带宽最重的权重同步卸载到 P2P RDMA（见 [异步 RL 系统架构对比](/post/async-rl-architecture-evolution-verl-areal-roll-nemo-miles) 第 3.5 节），并在多模态侧采用单哨兵回传缩减轨迹体积。

`OpenRLHF` 的 `RemoteExperienceMaker`（`openrlhf/trainer/ppo_utils/experience_maker.py`）将切分好的 `Experience` 列表通过 `RayActorGroup.async_run_method_batch` 分发，底层依赖 Ray `ObjectRef` 与 Plasma 共享内存。该路径在中小规模纯文本训练中结构简洁，但在批次携带大型多模态张量时仍受限于 Driver 汇总与 Plasma 序列化开销。

下表汇总六大开源 RL 框架在打包表示、动态组批同步、Ray 传输平面与多模态路径上的设计：

| 框架（核验提交） | 张量容器与打包格式 | 动态组批与跨 DP 同步 | Rollout → Train 数据平面 | 多模态数据面特性 |
| :--- | :--- | :--- | :--- | :--- |
| **`verl` V1** (`10ad34e263a8`) | Jagged `NestedTensor` + 1D `rmpad`，Megatron `THD` `PackedSeqParams` | `calculate_workload` + KK LDM，`AllReduce(MAX/MIN)` 硬上限循环 + PP 首尾轻排 | `TransferQueue`（PR `#5401`：`Simple` / `Mooncake` / `Yuanrong` / `RayRDT`） | `RLHFDataset` 线程池 `run_in_executor` 解码，3D/4D M-RoPE + VLM `rmpad` / THD |
| **`NeMo-RL`** (`dcaba545448b`) | `BatchedDataDict` + Wire-Jagged `TransferQueue`，Megatron `THD` + HybridEP 预填充 | 6 种装箱算法（默认 MFFD），Driver 零 I/O `shard_meta_for_dp` + `global_forward_pad_seqlen` | `SingleControllerActor` + `TransferQueue`（`simple` / `mooncake_cpu` GDR + NVMe SSD）+ DP Leader NCCL 广播 | Energon `PackedTensor` 跨 TP 传变长边界，多模态样本按组打包 |
| **`ROLL`** (`344f0838734a`) | `DataProto` + 1D 序列打包，`mcore_adapter` THD mixin | 按 token 预算动态分批与 DP 对齐微批数 | `RemoteBatch`（PR `#463`，`RowRemoteBatch` 接 `TransferQueue`）+ 惰性 `materialize` | `rlvr_vlm` 接入 `RemoteBatch`，16 分片存储单元绕开 `msgpack` 4 GB 上限 |
| **`AReaL`** (`7379e0d8e192`) | 1D 展平打包 `seqpack.py`，Megatron Packed CP | `MicroBatchSpec` 支持 `ffd` / `kk` + `n_mbs` / `n_mbs_divisor` 对齐 | 分布式 Replay Buffer + 分片 `RTensor` RPC 直传 | **同组 `processor_cache` + `RTensor(preserve_tensor_aliases=True)` 1:G 图像去重** |
| **`Miles` / `Slime`** (`693d7cb74c02`) | Megatron `THD` + FSDP/TorchTitan `packed_sequences` | Token 预算微批 + `dp_schedule` 同会话跨步锁定 | `DefaultDataBuffer` + 共享内存 / 粘性路由（权重走 P2P RDMA） | **Rollout 仅吐单媒体哨兵**，Trainer 侧按 `grid_thws` / 音频帧数原地展开并重对齐 CP |
| **`OpenRLHF`** (`69686e5d108a`) | `--packing_samples` 1D 打包 + Ring Attention | `get_seqlen_balanced_partitions` + ZeRO-3 等微批数向上对齐 | `RemoteExperienceMaker` + Ray `ObjectRef` / Plasma Store | `mm_train_inputs_list` 随 `Experience` 经 ActorGroup 分发 |

---

## 4. 多模态 RL（图像 / 音频 / 视频）的数据面量级压力与五项工程解法

长思维链文本把数据面变成必须优化的环节，**图像、音频与视频多模态 RL** 则直接改变了单步载荷的数量级。如果沿用纯文本的 `DataProto` 传输方式跑 VLM 或 Omni RL，训练往往在第一步就会因主机 OOM、`/dev/shm` 耗尽或 CPU 序列化阻塞而中止。

### 4.1 文本与多模态的字节量级核算及 GRPO 组倍增效应

下面以原生动态分辨率 VLM（如 Qwen2.5-VL / Qwen3-VL：`patch_size=14`、`temporal_patch_size=2`、RGB 3 通道，单 patch 展平维度 $d_p = 3 \times 2 \times 14 \times 14 = 1{,}176$）和典型语音、视频规格为基准，核算单条 prompt 与单步全局 batch 的字节体积。全局 batch 按 512 条 prompt × GRPO 组采样倍数 $G = 8$（4,096 条轨迹）与 $G = 16$（8,192 条轨迹）计算，采用二进制单位（$1\text{ MiB} = 2^{20}\text{ B}$，$1\text{ GiB} = 2^{30}\text{ B}$）：

| 模态与典型规格 | 单条原始压缩体积 | 单条解码浮点张量（FP32 / BF16） | 512 Prompts × 1 份（去重后） | 512 Prompts × $G=8$（朴素复制） | 512 Prompts × $G=16$（朴素复制） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **纯文本 4K–16K token**（`int32` IDs / 8K 含 `int64`+`logp`+mask） | `16–64 KiB`（IDs） | `104 KiB`（8K 完整字段） | `0.05 GiB` | `0.41 GiB` | `0.81 GiB` |
| **音频 120 s @ 16 kHz**（FLAC/Opus vs 波形 / 128-Mel） | `~0.5–1.5 MiB` | `7.32 MiB`（波形）/ `5.86 MiB`（Mel） | `2.93–3.66 GiB` | `23.4–29.3 GiB` | `46.9–58.6 GiB` |
| **单图 1008×1008**（`grid=(1,72,72)` = 5,184 patches） | `~0.25 MiB`（JPEG） | `23.26 MiB` / `11.63 MiB` | `11.63 GiB`（FP32） / **`0.125 GiB`（JPEG）** | **`93.02 GiB`**（FP32） | **`186.05 GiB`**（FP32） |
| **高分辨率单图 2016×2016**（`grid=(1,144,144)` = 20,736 patches） | `~1.0 MiB`（JPEG） | `93.02 MiB` / `46.51 MiB` | `46.51 GiB`（FP32） / `0.50 GiB`（JPEG） | **`372.1 GiB`**（FP32） | **`744.2 GiB`**（FP32） |
| **视频 64 帧 @ 448×448**（`grid=(32,32,32)` = 32,768 patches） | `~4.0 MiB`（MP4） | `147.00 MiB` / `73.50 MiB` | `73.50 GiB`（FP32） / **`2.00 GiB`（MP4）** | **`588.00 GiB`**（FP32） | **`1,176.00 GiB`**（1.15 TiB） |
| **长视频 128 帧 @ 560×560**（`grid=(64,40,40)` = 102,400 patches） | `~10.0 MiB`（MP4） | `459.38 MiB` / `229.69 MiB` | `229.69 GiB`（FP32） / `5.00 GiB`（MP4） | **`1,837.5 GiB`**（1.79 TiB） | **`3,675.0 GiB`**（3.59 TiB） |

上表数据暴露了多模态 RL 数据面崩溃的两个直接原因。

第一，GRPO 组倍增把单步载荷从 GiB 推向 TiB。纯文本 RL 将 512 条 prompt 重复 $G=8$ 次，总流量仅 0.41 GiB。但在 64 帧 448×448 视频 RL 中，朴素的 `repeat(8)` 会把单步解码浮点张量膨胀到 **588.00 GiB**，在 $G=16$ 时达到 **1.15 TiB**，远超单机 Driver 内存和 `/dev/shm` 容量。

第二，`non_tensor_batch` 存放变长多模态对象会破坏 `pickle` 引用共享。不同样本的图像分辨率与视频帧数各不相同，`pixel_values` 与 `PIL.Image` 无法堆成固定 2D 张量。早期实现（如 `verl/utils/dataset/rl_dataset.py` 的 `collate_fn`）将 `multi_modal_data` 与 `multi_modal_inputs` 装入 `np.ndarray(dtype=object)` 放入 `non_tensor_batch`。执行 `DataProto.repeat(G)` 时，`np.repeat(val, G, axis=0)` 在 Driver 进程内只复制了 Python 对象引用。但经过 `chunk()` 切分到不同 Worker 并由 Ray RPC 或 `msgpack` 独立序列化后，跨块引用共享失效。同一张图像或视频会被独立 `pickle` 编码 $G$ 遍，迅速占满 CPU 核数、内存带宽与 Plasma 空间。

### 4.2 链路压缩：组内 1:G 去重、编码字节延迟解码与冻结编码器权衡

针对上述载荷膨胀，多模态 RL 数据面采用三项链路级改造来削减传输与内存开销。下图先在对数坐标上对比 512 Prompts × $G=8$ 场景下各级压缩的体积变化，再展示 Rollout 零像素回传与 Trainer 延迟解码的三段式数据流：

![多模态 GRPO（512 Prompts × G=8）载荷膨胀量化对比及 1:G 内容去重、零像素回传与 Trainer 延迟解码流水线](./assets/rl-multimodal-grpo-dedup-compression.svg)

#### 解法一：Prompt 级组内 1:G 引用去重

在 GRPO、RLOO 与 DAPO 中，同一 prompt 组内的 $G$ 条 response 条件依赖完全相同的输入图像、音频或视频。数据存储层与预处理层不应为每条 response 保存独立副本，而应按 `prompt_id` 或内容哈希只存 **1 份**媒体载荷，让组内 $G$ 条轨迹共享轻量引用键（`1:G` 共享）。

**`inclusionAI/AReaL`**（`tests/v2/inference_service/test_group_multimodal_transport.py`）提供了完整的工程实现。其 v2 数据代理为每个 GRPO 组维护共享 `processor_cache`，使同组 $G$ 条请求只触发 **1 次**图像预处理（`processor.call_count == unique_images`），且只向后端写入 **1 份** `RTensor` 远端分片。训练端调用 `RTensor.localize(trajectory, preserve_tensor_aliases=True)` 时，每个分片只跨网络拉取 **1 次**，并在本地把 $G$ 个样本恢复为指向同一份底层张量的引用别名。这项改造在不损失任何信息的前提下，将多模态数据面体积直接降低 $G$ 倍（$8\times\text{–}16\times$）。

#### 解法二：传递编码字节或内容寻址 URI，禁止从 Rollout 回传原始媒体

完成 1:G 去重后，512 条 64 帧视频的 FP32 `pixel_values` 仍占 73.50 GiB，而 H.264/MP4 编码字节只有 **2.00 GiB**（相差 **36.8×**）。512 张 1008×1008 图像的 FP32 `pixel_values` 占 11.63 GiB，而 JPEG 编码字节只有 **0.125 GiB**（相差 **93×**，叠加 1:G 去重比朴素 $G=8$ 方案缩减 **744×**）。如果媒体文件位于集群共享存储（如 Lustre、对象存储或分布式缓存），控制面只传递 512 条约 256 字节的 URI 或 `sample_id`，控制线载荷只有 **128 KiB**。

据此，多模态 RL 数据面需要执行两条硬约束。

第一，禁止 Rollout 把原始图像、视频或音频张量回传给 Trainer。Rollout 引擎获取编码字节或 URI 后，在本地解码并运行视觉编码器生成文本 response。向数据平面写回时，Rollout 只提交 `response_token_ids`、`rollout_log_probs`、`reward` 与 `sample_id`（以及多轮交互中新生成的视觉观测 URI）。Trainer 凭 `sample_id` 直接从共享数据集或本地缓存按需拉取编码字节，省去整段「Rollout → Data Plane → Trainer」的重媒体回传。

第二，在 Trainer 入口执行异步延迟解码（Lazy Decode）。训练器在进入 ViT 或音频编码器前向的最后时刻，由后台 CPU 线程池（或 GPU `nvJPEG` / NVIDIA DALI）将编码字节即时解码为 `pixel_values` 并立刻消费。需要注意一项并发问题：在基于 `asyncio` 的异步 AgentLoop 中，同步调用 PIL / `qwen_vl_utils` 解码和 `smart_resize` 会阻塞整个事件循环，拖慢同进程上百条并发 HTTP 请求。为此，`verl` 的 `RLHFDataset.process_vision_info`（`verl/utils/dataset/rl_dataset.py` L444–L458）显式通过 `loop.run_in_executor(None, ...)` 将解码卸载到线程池，利用 PIL 与 NumPy 释放 GIL 的特性实现并行解码。

#### 解法三：冻结与未冻结视觉/音频编码器的字节权衡

许多 VLM RL 实验冻结视觉或音频编码器（`freeze_vision_tower=True`），只更新 LLM 参数。工程师常会考虑把编码器输出的 visual embedding 缓存在数据面里直接传给 Trainer，以省去每步重跑 ViT 前向的算力。

以 Qwen2.5-VL-7B（2×2 空间合并将视觉 token 数降为 patch 数的 $1/4$，LLM 隐层维度 $D = 3{,}584$，BF16 每元素 2 字节）为例，可以精确算出两种输入的字节对比。

对于 `1008×1008` 单图（5,184 个 patch 合并为 **1,296 个视觉 token**），未冻结 ViT 必须保留或重解码 `pixel_values` 以做反向传播，体积为 `23.26 MiB`（FP32）或 `11.63 MiB`（BF16）。冻结 ViT 缓存 post-projector embedding `[1296, 3584]` BF16 占 **`8.86 MiB`**，比 FP32 `pixel_values` 小 **2.62×**、比 BF16 `pixel_values` 小 **1.31×**，但比 `0.25 MiB` 的 JPEG **大 35×**。

对于 64 帧 `448×448` 视频（32,768 个 patch 合并为 **8,192 个视觉 token**），未冻结 ViT 的 `pixel_values` 占 `147.00 MiB`（FP32）或 `73.50 MiB`（BF16）。冻结 ViT 缓存 post-projector embedding `[8192, 3584]` BF16 占 **`56.00 MiB`**，比 FP32 小 **2.62×**，但比 `4.0 MiB` 的 MP4 **大 14×**。

可见，缓存视觉特征并不总比传输编码媒体更省带宽。具体取舍取决于两个条件。

当编码器未冻结（`freeze_vision_tower=False`）时，训练必须对 ViT 或音频编码器求导，缓存特征不可用。系统必须采用「1:G 编码字节或 URI + Trainer 延迟解码 `pixel_values`」路径。

当编码器冻结（`freeze_vision_tower=True`）时，本地缓存 1:G 共享 BF16 `[N_vis, D]` 特征只在同时满足两个条件时有收益。第一，Rollout 与 Trainer **共卡或通过高速 RDMA / 同机 DRAM 池互联**。第二，同一批 prompt 在单步内被消费多次（例如多轮 PPO epoch Actor 更新、Reference 模型 `log_probs` 前向与 Critic 前向）。若跨低带宽网络且单步只过一次前向，直接传输体积小十几到几十倍的 JPEG/MP4 字节并在训练侧重跑 ViT 前向反而更快、更省内存。

### 4.3 模型输入打包与异构多模态跨 DP 负载均衡

解决链路传输之后，多模态数据进入 GPU 仍需处理两项布局与调度问题：**变分辨率 patch 打包**与**异构模态跨 DP 负载均衡**。

![变分辨率图像与视频的 Ragged Patch 展平打包、3D M-RoPE 位置注入及双阶段 All-to-All 视觉编码器跨 DP 负载均衡流程](./assets/rl-multimodal-patch-pack-and-dp-balance.svg)

#### 解法四：Ragged 多模态 Patch Packing、哨兵延迟展开与 M-RoPE 对齐

早期 VLM（如固定 336×336 切片的 LLaVA）将所有图像强行缩放到固定网格，带来分辨率失真与空间填充。原生动态分辨率架构（Qwen2.5-VL、Qwen3-VL、Kimi-VL）则将整个 micro-batch 内所有图像和视频的 patch 展平拼接为无空间填充的二维 Ragged 张量。

在视觉编码器侧，打包器将每张图的 $(1, H_i, W_i)$ 与每段视频的 $(T_i, H_i, W_i)$ 展平拼接为 `pixel_values [total_patches, d_p]`。它同时根据 `image_grid_thw` 与 `video_grid_thw` 推导出每张图或每个时间片的 `cu_seqlens_vit`，送入 ViT 的 FlashAttention varlen 算子以消除空间 PAD。

在 LLM 侧，视觉 token 经 2×2 空间合并后，按占位符位置注入已打包的 1D LLM token 流。框架同步构造多维位置编码 **M-RoPE `position_ids`**（形状为 `[3, 1, T_total]`，或在 `verl` `FSDPEngineWithLMHead` 中为 `[4, 1, T_total]`），分别编码时间、高度与宽度维度，并在每条样本 `cu_seqlens` 边界处归零重置。

开源框架中有两项实现细节值得关注。

第一是 **`Miles` 的单哨兵延迟展开**（`miles/backends/training_utils/data/multimodal.py`）。Rollout 侧对每张图像或每段音频只吐出 **1 个**媒体哨兵 token，避免采样期将 `input_ids` 膨胀为上万个重复占位符。进入 Trainer 后，`expand_multimodal_rollout_data_in_place` 根据 `grid_thws` 或 `mm_audio_num_tokens` 原地展开对应数量的视觉或音频占位符。当开启 `CP > 1` 且 `qkv_format="thd"` 时，该函数还会自动对 `rollout_log_probs` 执行重新聚合与切片对齐。

第二是 **`NeMo-RL` 的 `PackedTensor` 边界透传**（`nemo_rl/data/energon/multimodal/packing.py`）。TP 副本组广播通常不接受包含不等长张量的 Python 列表。Energon 多模态打包器使用 `PackedTensor(boundaries, dim_to_pack=0)` 将每个 pack 的变长 `cu_seqlens` 与 `cu_seqlens_padded` 封装为紧凑张量，直接通过 NCCL 广播。

#### 解法五：异构多模态动态组批与双阶段 DP 负载均衡

在混训纯文本、单图、多图、长视频与音频的多模态 RL 中，**仅按 LLM 序列长度（`seq_len`）做跨 DP 均衡会制造严重的编码器拖尾（ViT Straggler）**。例如 DP Rank 0 分到 1 条 64 帧视频加短回答（LLM 总长 8K，ViT 需处理 32,768 个 patch），而 DP Rank 1 分到 1 条纯文本 8K 轨迹（LLM 总长同样 8K，ViT patch 数为 0）。两张卡在 LLM 阶段耗时相等，但在 ViT 前向与反向期间，DP Rank 1 只能空转等待 DP Rank 0 跑完 32,768 个 patch。

现有系统采用两条互补方案处理这类异构负载。

第一条方案是**双阶段解耦重排（Encoder All-to-All Balance）**，以 `ByteDance-Seed/VeOmni`（`0ad0411835c3`，`veomni/utils/data_balance/data_balance.py` 中的 `Qwen3VLEncoderDataBalance`）为代表。它将 ViT 负载均衡与 LLM 负载均衡拆成两个独立阶段。进入视觉编码器前，`balance_data(pixel_values, grid_thw)` 汇总全 DP 组内所有图像和视频的 patch 数 $p_i = T_i \cdot H_i \cdot W_i$，按二次注意力负载 $w_i = p_i^2$ 调用 `post_mbs_balancing_greedy_without_pad` 做贪心划分，再通过一次跨 DP `All-to-All` 把 `pixel_values` 与 `grid_thw` 均摊到所有 DP 卡执行 ViT 前向。ViT 产出视觉特征（含 `deepstack_feature_lists`）后，`data_bridge()` 调用 `reverse_all_to_all_redistribution` 执行逆向 `All-to-All`，把视觉特征归还给原本持有该样本的 DP rank，继续参与已按 LLM 长度均衡好的文本前向。反向传播时，梯度沿同一逆向 `All-to-All` 自动回流到执行 ViT 前向的 GPU。

第二条方案是**静态联合代价建模（Joint Cost-Model DP Sharding）**。当集群跨节点带宽紧张或视觉编码器已冻结（无需 ViT 反向）时，Driver 可在 `shard_meta_for_dp` 或 Karmarkar-Karp 阶段直接引入联合代价函数：

$$
W_{\text{total}} = \alpha \cdot W_{\text{ViT}}(N_{\text{patch}}) + W_{\text{LLM}}(L_{\text{seq}})
$$

系数 $\alpha$ 通过离线 profiling 标定单 patch 与单 LLM token 的耗时比值。联合代价无需额外 `All-to-All` 通信，实现简单。但如果同一批次中单条超长视频的 ViT 计算量远大于常规文本微批，仍需结合双阶段 `All-to-All` 重排才能把视觉计算分摊到多张 DP 卡上。

---

## 5. 工程选型与线上排障清单

### 5.1 按负载规模选择数据面组合

并非所有 RL 任务都需要一步引入全套 RDMA 分布式存储与双阶段 `All-to-All` 重排。按负载规模可分为三类典型组合：

| 任务形态 | 推荐张量表示与打包 | 推荐 Rollout → Train 传输 | 多模态与平衡关键项 |
| :--- | :--- | :--- | :--- |
| **中小规模纯文本 RL**（$\le 32$ 卡、响应 $\le 4\text{K}$） | Flat 1D `rmpad` 或 Megatron `THD` + `use_dynamic_bsz=True` | `verl` `DataProtoFuture` / 共享内存队列（单机无跨网压力） | 开启 `same_micro_num_in_dp=True` 与全局 token-mean Loss 归一 |
| **大规模长思维链 / Agentic RL**（百卡至千卡、16K–128K） | PyTorch Jagged `NestedTensor` 贯穿传输与 `TensorDict`，引擎边界零拷贝解包 `rmpad` / `THD`（高频重复前缀场景升级 Prefix-Tree Packing） | `TransferQueue`（`Mooncake` RDMA / `RayRDT`）+ 控数分离元数据预分片（`shard_meta_for_dp`）+ DP Leader 拉取后组内 NCCL 广播 | 叠加 CP 本地先算 `log_probs`、FLOPs 二次项负载建模（`calculate_workload`）与 PP 首尾轻微批重排 |
| **多模态 RL（图像 / 音频 / 视频）** | 文本走 Jagged NJT / `THD`，视觉与音频走 Ragged `[total_patches, d_p]` + `grid_thw` + M-RoPE + 单哨兵延迟展开 | 强制 `TransferQueue` / 对象缓存 1:G 内容寻址 + 编码字节（JPEG/MP4/FLAC）延迟解码，**严禁 Rollout 回传原始像素** | Unfrozen ViT 走延迟解码 + 双阶段 `All-to-All` Encoder Balance，Frozen ViT 共卡多轮复用时评估本地 BF16 特征缓存 |

### 5.2 五类高频故障排查边界

#### 1. 开启 `use_dynamic_bsz` 后触发 NCCL Watchdog 超时挂死

优先核查 `same_micro_num_in_dp=True` 是否已在 Actor、Ref、Critic 全部角色中生效。确认 `num_micro_batches` 递增可行性循环中已跨 DP 执行 `AllReduce(MIN)`。若使用 Megatron MoE HybridEP，核查是否遗漏 `moe_hybridep_prepad_packed_inputs: true` 或 `global_forward_pad_seqlen`。

#### 2. 启用 Sequence Packing 后仍偶发单步 OOM

检查规划器是否直接采用 `ceildiv(total_seqlen, max_token_len)` 作为最终微批数，而未校验不可拆分样本引起的分区超限。若启用了 `pad_to_length` 或 `TP × CP × 2` Zigzag 对齐，确认 `sequence_length_alignment` 已在分箱前计入成本，避免事后原地补长超过 `max_token_len`。

#### 3. Ray Driver CPU 飙升、内存持续增长或 `/dev/shm` 告警

使用内存分析工具检查 `non_tensor_batch` 是否混入了大型 `object`-dtype 数组或未去重的 `PIL.Image` / `pixel_values`。确认数据面是否仍在 Driver 上执行 `DataProto.concat` 与 `repeat(G)`，而非切换至 `TransferQueue` 或 `RemoteBatch`。若使用 `ROLL` `SimpleStorage`，核对 `num_data_storage_units` 防止单对象触碰 `msgpack` 4 GB 上限。

#### 4. 多模态 Rollout 并发吞吐大幅下降与大量 HTTP 超时

排查异步事件循环中是否存在同步图像或视频解码（`PIL`、`cv2`、`smart_resize`）阻塞协程。确认解码逻辑已下放到独立线程池（`run_in_executor`）或异步预处理进程池。

#### 5. 多模态训练 GPU 利用率呈锯齿状与部分 DP 卡空转

打开 Profiler 对比各 DP rank 在 ViT 前反向与 LLM 前反向的耗时分布。如果各卡 LLM 耗时齐平而 ViT 耗时差异明显，说明仅按文本 token 均衡造成了 ViT 拖尾，需启用双阶段 `All-to-All` Encoder Data Balance 或引入联合代价权重。

---

## 参考文献

1. verl-project. **[verl: Volcano Engine Reinforcement Learning for LLMs](https://github.com/verl-project/verl)** (`main` 核验提交 `10ad34e263a8`, 2026-12-25；含 `verl/utils/tensor/seqlen_balancing.py`、`verl/utils/tensor/tensordict_utils.py`、`verl/workers/engine/fsdp/transformer_impl.py`、`verl/utils/dataset/rl_dataset.py`、`verl/protocol.py` 与 `docs/data/transfer_queue.md`). — 本文 Jagged `NestedTensor` 容器、Karmarkar-Karp 动态组批同步、线程池视觉解码与 `TransferQueue` 集成的一手源码依据。
2. NVIDIA NeMo-RL Team. **[NVIDIA-NeMo/RL: Scalable and Modular Post-Training Library](https://github.com/NVIDIA-NeMo/RL)** (`main` 核验提交 `dcaba545448b`, 2026-12-24；含 `nemo_rl/data_plane/README.md`、`nemo_rl/data_plane/preshard.py`、`docs/design-docs/sequence-packing-and-dynamic-batching.md`、`nemo_rl/data/energon/multimodal/packing.py` 与 `tests/unit/data_plane/test_codec_jagged.py`). — 本文 wire-jagged 编解码、6 种装箱算法、零 I/O `shard_meta_for_dp`、DP Leader 广播与 HybridEP 预填充的一手源码依据。
3. Alibaba ROLL Team. **[alibaba/ROLL](https://github.com/alibaba/ROLL)** (`main` 核验提交 `344f0838734a`, 2026-12-09；含 `docs_roll/docs/User Guides/Advanced Features/remote_batch_transfer.md` 与 `sequence_packing.md`)；及 Weixun Wang, Shaopan Xiong, Gengru Chen, Wei Gao, et al. **[Reinforcement Learning Optimization for Large-Scale Learning: An Efficient and User-Friendly Scaling Library (ROLL)](https://arxiv.org/abs/2506.06122)** (`arXiv:2506.06122`, 2025). — 本文 `RemoteBatch` 惰性物化抽象与 `msgpack` 4 GB 分片边界的依据。
4. inclusionAI AReaL Team. **[inclusionAI/AReaL](https://github.com/inclusionAI/AReaL)** (`main` 核验提交 `7379e0d8e192`, 2026-12-25；含 `docs/en/algorithms/sequence_packing.md`、`areal/utils/seqpack.py` 与 `tests/v2/inference_service/test_group_multimodal_transport.py`)；及 Wei Fu et al. **[AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning](https://arxiv.org/abs/2505.24298)** (`arXiv:2505.24298`, 2025). — 本文 `MicroBatchSpec`（FFD/KK）与多模态 1:G 组级 `processor_cache` / `RTensor` 别名去重的源码依据。
5. RadixArk & Miles Team. **[radixark/miles](https://github.com/radixark/miles)** (`main` 核验提交 `693d7cb74c02`, 2026-12-25；含 `miles/backends/training_utils/data/multimodal.py`)、**[THUDM/slime](https://github.com/THUDM/slime)** (`main` 核验提交 `7acc88139631`, 2026-12-18) 及 **[Miles v0.1: Production-Level Post-Training](https://arxiv.org/abs/2609.08368)** (`arXiv:2609.08368`, 2026). — 本文多模态单哨兵延迟展开、CP `log_probs` 重对齐与 `DefaultDataBuffer` 的源码依据。
6. OpenRLHF Team. **[OpenRLHF/OpenRLHF](https://github.com/OpenRLHF/OpenRLHF)** (`main` 核验提交 `69686e5d108a`, 2026-12-17；含 `openrlhf/trainer/ppo_utils/experience_maker.py`). — 本文 `--packing_samples`、ZeRO-3 等微批数对齐与 `RemoteExperienceMaker` Ray 分发的源码依据。
7. NVIDIA Megatron-LM Team. **[NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM)** (`main` 核验提交 `f1cd7f6b7405`, 2026-12-24；含 `megatron/core/packed_seq_params.py`). — 本文 `THD` 格式、`PackedSeqParams` 双 `cu_seqlens`、`seq_idx` 与动态 CP 字段的源码依据。
8. ByteDance Seed VeOmni Team. **[ByteDance-Seed/VeOmni](https://github.com/ByteDance-Seed/VeOmni)** (`main` 核验提交 `0ad0411835c3`, 2026-12-25；含 `docs/usage/data_packing_and_dyn_bsz.md` 与 `veomni/utils/data_balance/data_balance.py`). — 本文 `pad_packed_to_length`、`dyn_bsz_count_mode` 与双阶段 `Qwen3VLEncoderDataBalance` `All-to-All` 负载均衡的源码依据。
9. Zhenyu Han, Ansheng You, Haibo Wang, Kui Luo, et al. **[AsyncFlow: An Asynchronous Streaming RL Framework for Efficient LLM Post-Training](https://arxiv.org/abs/2507.01663)**. arXiv:2507.01663, 2025；及 **[Ascend/TransferQueue](https://github.com/Ascend/TransferQueue)**. — 本文控数分离与 `TransferQueue` 分布式数据管理系统的论文与开源实现依据。
10. Guangming Sheng, Chi Zhang, Zilingfeng Ye, Xibin Wu, Wang Zhang et al. **[HybridFlow: A Flexible and Efficient RLHF Framework](https://arxiv.org/abs/2409.19256)**. EuroSys 2025 / arXiv:2409.19256. — `verl` 单控制器与混合引擎架构原始论文。
11. Tri Dao. **[FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691)**. ICLR 2024 / arXiv:2307.08691. — `flash_attn_varlen_func` 与 `cu_seqlens` 变长块对角因果注意力内核基础。
12. Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge et al. **[Qwen2.5-VL Technical Report](https://arxiv.org/abs/2502.13923)**. arXiv:2502.13923, 2025. — 原生动态分辨率 patch 打包（`patch_size=14`、`temporal_patch_size=2`、2×2 空间合并）与 M-RoPE 架构参数依据。
13. Narendra Karmarkar and Richard M. Karp. **[The Differencing Method of Set Partitioning](https://www2.eecs.berkeley.edu/Pubs/TechRpts/1982/CSD-82-113.pdf)**. Technical Report UCB/CSD-82-113, UC Berkeley, 1982. — Karmarkar-Karp（LDM）多路负载均衡划分算法的理论出处。
