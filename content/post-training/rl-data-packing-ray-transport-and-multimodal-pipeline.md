---
title: "RL 训练数据面全解：序列打包、NestedTensor、Ray 跨阶段搬运与多模态流水线"
subtitle: "从变长序列压缩与 Karmarkar-Karp 跨 DP 同步出发，拆解 TransferQueue 控数分离及图像、音频、视频多模态 RL 数据面架构"
date: "2026-12-25"
updated: "2026-12-25"
category: "post-training"
keywords: ["Sequence Packing", "NestedTensor", "TransferQueue", "Ray", "多模态 RL"]
summary: "长尾响应与多模态输入把 RL 后训练瓶颈从模型算力推向数据面。本文结合 verl、NeMo-RL、ROLL、AReaL、Miles、OpenRLHF 与 VeOmni 主干源码，拆解五种张量装包表示、Dynamic Batch Size 跨 DP 同步、Ray 控数分离传输架构，以及图像/音频/视频多模态 RL 的载荷压缩与异构负载均衡解法。"
featured: false
---

在单轮短文本 RLHF 阶段，训练数据面很少成为瓶颈：一批 512 条长度相近的文本样本，用二维张量 `[B, S]` 补零拼齐，经 Ray Driver 广播给训练 Worker，总通信量不过几十 MiB，耗时远低于前反向计算。

进入长思维链推理（RLVR）、多轮 Agentic RL 与多模态（图像、音频、视频）后训练后，数据面的三个默认假设同时失效：

1. **序列长度极度长尾**：同一 batch 里既有 256 token 的短回答，也有 32K token 的长思考，二维补零矩阵会把 60% 到 90% 以上的显存、算力和序列化带宽浪费在无效 PAD 上。
2. **单控制器 Ray 传输成为瓶颈**：经典 Single-Controller 架构让全量 `DataProto` 经由 Ray Driver 做 `concat`、`repeat`、`chunk` 再写入 Plasma `/dev/shm`，Driver 内存、Python `pickle` CPU 与单机网卡很快过载。
3. **多模态载荷叠加 GRPO 组倍增**：单条高分辨率图像或 64 帧视频的解码浮点张量是纯文本的数百至数千倍；再乘上 GRPO 组采样倍数 $G = 8\text{–}16$，单个全局 batch 的原始张量体积就会冲上百 GiB 乃至 TiB，直接击穿宿主机内存与 `/dev/shm`。

下文沿「单机张量表示与打包 → 跨 DP 动态组批同步 → Ray 跨阶段搬运 → 多模态数据面改造」四层展开，所有框架机制与参数均对照 2026 年 12 月开源主干源码核验。

> [!NOTE] 与站内关联文章的分工
> - [Context Parallelism 与 Sequence Packing 下的 LogP 显存优化](/post/verl-cp-packing-logp-memory-opt)：聚焦 LM Head 之后「本地先算 `log_probs`、再跨 CP 聚合标量」及因果移位对齐；本文聚焦数据进入模型前的装包、分箱与跨阶段搬运。
> - [异步 RL 系统架构演进全景](/post/async-rl-architecture-evolution-verl-areal-roll-nemo-miles)：覆盖五大框架的异步控制流、Partial Rollout 与 staleness 采样器；本文聚焦数据平面本身如何承载变长张量与多模态大对象。
> - [Agentic RL 中的轨迹压缩与分叉](/post/agentic-rl-trajectory-compaction-branching) 与 [Harbor 与 Agentic RL 接入生态](/post/harbor-agentic-rl-harness-ecosystem)：覆盖 TITO 网关与前缀树训练；本文在 1.2 节简要对照平铺 1D 打包与前缀树打包的边界。
> - [Megatron-LM Loss 计算与梯度缩放历次演进](/post/megatron-loss-scaling-evolution-and-parallel-equivalence) 与 [PyTorch H2D/D2H 异步传输与 CPU Offload 机制](/post/pytorch-async-transfer-cpu-offload-pipeline)：分别对应本文 2.3 节的变长微批梯度归一与 3.2 节的锁页 DMA / 卸载边界。

---

## 1. 变长轨迹的数据装包与压缩谱系

### 1.1 为什么 2D Padding 在 RL 长尾分布下会失效

在传统 PyTorch 批处理中，一个包含 $B$ 条变长样本的 batch 会被补齐到批内最大长度 $S_{\max} = \max_{1 \le i \le B} L_i$，形成二维矩阵 `[B, S_max]` 并附带同形状的 `attention_mask`。有效 token 占比与填充浪费率由下式决定：

$$
\text{Waste}_{\text{pad}} = 1 - \frac{\sum_{i=1}^{B} L_i}{B \cdot S_{\max}}
$$

在 RLVR 数学/代码推理场景下，响应长度通常呈重尾分布。算两组具体数字即可看清损耗幅度：

- **4 样本微批示例**：假设一个微批含 4 条轨迹，长度分别为 `[1200, 320, 4096, 640]`。有效 token 总数为 $6{,}256$，2D 补齐后张量元素数膨胀为 $4 \times 4{,}096 = 16{,}384$，填充浪费率达到 **61.8%**。
- **32 样本长尾批示例**：假设 $B = 32$，其中 24 条短轨迹长 512 token、6 条中等轨迹长 2,048 token、1 条长轨迹长 8,192 token，另有 1 条长尾轨迹触发 32,768 token 上限。有效 token 总数为 $24 \times 512 + 6 \times 2{,}048 + 8{,}192 + 32{,}768 = 65{,}536$，而 2D 补齐矩阵体积为 $32 \times 32{,}768 = 1{,}048{,}576$，**填充浪费高达 93.75%**。

RL 轨迹还存在一项容易被忽略的布局特点：**双侧填充**。Rollout 阶段为了右对齐批量生成，往往对 `prompt` 做左填充（Left Padding），对变长 `response` 做右填充（Right Padding），结果每条样本的有效 token 夹在矩阵中段，左右两侧都是无效 PAD。即便在传统 2D 注意力里启用掩码压缩（`mask_compress`），虽然可以跳过全 PAD 尾部，但 FFN 线性层、激活保存以及中段左右交错的无效区间依然占用显存和矩阵乘算力。

### 1.2 五种张量容器与压缩表示的逐步变换对比

为了消掉这 60%–90% 以上的冗余，主流 RL 框架演进出五类层次递进的张量装包表示。下图以同一组 4 条变长轨迹为输入，对比它们在压缩变换前后的物理内存排布与元数据索引方式：

![同一个变长 RL 批次在 2D 双侧填充与 Flat 1D Packed、PyTorch Jagged NestedTensor、Megatron THD 及 Prefix-Shared 树打包五种表示下的压缩前后内存布局对比](./assets/rl-packing-before-after-layouts.svg)

#### 1. 2D Padded `TensorDict` + `attention_mask`

这是 `verl` 早期 `DataProto`（`verl/protocol.py`）与标准 PyTorch `DataLoader` 的默认形态：所有样本被强制补齐到固定 `[B, S_max]`，用布尔/整型 `attention_mask` 标记有效位。它的优势是切片、拼接、广播接口完全统一，几乎任何模型前向都能直接消费；劣势是冗余计算、显存占用以及跨进程传输字节数全部按 $B \cdot S_{\max}$ 膨胀。

下面用一组最小微批（$B = 3$，三条轨迹 `(prompt, response)` 长度分别为 `(2, 2)`、`(1, 1)`、`(3, 3)`，总计 12 个有效 token 落在 `[3, 6]` 的 18 格网格内）拆解双端填充下的单元格布局、`attention_mask` 与左填充 RoPE 所需的 masked cumsum `position_ids`：

![2D 双侧填充 TensorDict 内部结构详图：B=3 轨迹在 3×6 网格内的左填充 Prompt、右填充 Response 空洞分布，以及逐格对齐的 attention_mask 与 masked cumsum position_ids](./assets/rl-detail-2d-dual-padded.svg)

#### 2. Flat 1D Packed / Unpadded（`[1, T_total]` + `cu_seqlens` / `position_ids`）

Flat 1D Packing 通过 `unpad_input`（即 `verl` 的 `use_remove_padding` / `rmpad`、`OpenRLHF` 的 `--packing_samples`、`VeOmni` 的 `position_ids` packing）在进入模型前剥离所有 PAD token，将 $B$ 条有效序列首尾相接展平为一条长度为 $T_{\text{total}} = \sum_{i=1}^{B} L_i$ 的连续一维缓冲区 `[1, T_total]`。

展平之后，所有 FFN、LayerNorm 与投影层都在 100% 有效 token 上做稠密矩阵乘。为了防止样本 $i$ 与样本 $i+1$ 在自注意力里跨样本串联，框架同时维护两份轻量元数据：

- **`cu_seqlens`**（Cumulative Sequence Lengths，形状 `[B + 1]`，`int32`）：记录每条样本在一维缓冲区中的起止偏移（上例 4 条样本对应 `[0, 1200, 1520, 5616, 6256]`），连同 `max_seqlen` 一起传入 `flash_attn_varlen_func`，在片上分块计算块对角因果注意力；
- **`position_ids`**（逐样本归零重排）：每条样本内部位置编号各自从 `0` 重新递增（`[0..1199, 0..319, 0..4095, 0..639]`），确保 RoPE 旋转位置编码互不串扰；反向恢复回 2D 样本级输出时，则依赖打包期记录的 `indices` 执行 `pad_input`。

Flat 1D Packing 还有一项实操边界：动态总长 $T_{\text{total}}$ 每步都在变化，直接开启 `torch.compile` 或 CUDA Graph 会触发反复重编译。因此 `VeOmni`（`docs/usage/data_packing_and_dyn_bsz.md`）与 `verl`（`pad_to_length`）都提供了**打包后尾部分桶补齐（`pad_packed_to_length`）**：先把真实样本紧凑拼到一起，仅在整条 packed 序列末尾补齐到固定桶长（label 填 `IGNORE_INDEX`，`cu_seqlens` 末尾追加一个独立虚段），兼顾零内部空洞与稳定图形状。

沿用上面的 `[3, 6]` 微批例子，下图逐步追踪 `unpad_input` 提取 12 个有效 token 及其原始一维回写索引 `indices = [1, 2, 3, 4, 8, 9, 12..17]`、`cu_seqlens = [0, 4, 6, 12]`、`flash_attn_varlen_func` 内部的 12×12 块对角因果掩码，以及输出端 `pad_input` 还原、零回填直通 packed loss 和尾部分桶对齐三条路径：

![Flat 1D Packed rmpad 变换详图：从 3×6 经 unpad_input 展平为 1×12、indices 与归零 position_ids、12x12 块对角因果注意力隔离，以及 pad_input 还原、直通 packed loss 与尾部分桶补齐](./assets/rl-detail-flat-1d-rmpad.svg)

#### 3. PyTorch `NestedTensor`（Jagged Layout，`torch.jagged`）

Flat 1D Packing 虽然消除了计算期的 PAD，但把「数据张量」和「边界元数据 `cu_seqlens` / `indices`」拆成了彼此孤立的字段：只要框架里某处做了样本切片、重排或过滤，调用方就必须手动同步更新所有配套索引，极易出错；同时，在 Rollout → Train 数据面搬运期间，如果外层仍以 2D padded 格式传递，直到进入模型前向才 unpad，通信和 CPU 内存依然承受 60%–90% 的填充放大。

**PyTorch Jagged `NestedTensor`（NJT，`layout=torch.jagged`）**把 `cu_seqlens` 直接封装进了 PyTorch 一等张量类型：

- 底层物理内存仅由两块紧凑缓冲构成：连续一维数据缓冲 **`values`**（形状 `[T_total, ...]`）与前缀和偏移 **`offsets`**（形状 `[B + 1]`，`int64`，语义上等价于 `cu_seqlens`）；
- 上层逻辑形状呈现为 **`(B, j1, ...)`**（其中 `j1` 是符号化变长维度）。它可以像普通张量一样放进 `TensorDict` 执行按样本索引、拼接与切分，无需人工维护伴随 `attention_mask` 或 `cu_seqlens`。

核对 2026 年 12 月最新上游源码，NJT 已经成为两大主流框架的数据容器核心：

- **`verl` V1（`verl-project/verl@10ad34e263a8`）**：`verl/utils/tensor/tensordict_utils.py` 提供 `nested_tensor_from_tensor_list` 与 `concat_nested_tensors`，将 `input_ids`、`position_ids`、`log_probs`、`entropy` 与 `teacher_ids` 统一表示为 Jagged `NestedTensor`；进入 `FSDPEngineWithLMHead.prepare_model_inputs`（`verl/workers/engine/fsdp/transformer_impl.py`）时，直接通过 `input_ids.values().unsqueeze(0)` 与 `input_ids.offsets()` 零拷贝取出 1D 缓冲和 `packed_cu_seqlens`，算完标量 `log_probs` 后再用 `torch.nested.nested_tensor_from_jagged(log_probs, cu_seqlens)` 封装返回。
- **`NeMo-RL`（`NVIDIA-NeMo/RL@dcaba545448b`）**：在 `nemo_rl/data_plane/codec.py` 中实现了 wire-jagged 编解码层（`pack_jagged_fields`、`to_nested_by_length`、`materialize`），在写入 `TransferQueue` 边界即把变长字段压成 Jagged `NestedTensor` 传输，读取端仅在下游需要固定维度时按需还原。

工程落地时必须清楚 NJT 当前的**能力边界**：虽然 PyTorch 原生 `F.scaled_dot_product_attention` 与 `torch.compile` 已经支持 Jagged `NestedTensor`（借由 `j1` 符号形状避免重编译），但标准 NJT 目前仅支持单个变长维度，且底层自定义 Triton Kernel、FlashAttention varlen、Ulysses SP/CP、Megatron-Core 与 MoE 路由算子大多仍要求普通 dense 张量输入。因此生产框架的通用范式是：**传输、缓冲、动态组批与 `TensorDict` 切片层一律持有 Jagged `NestedTensor`，进入底层加速算子边界时零拷贝解包 `.values()` 与 `.offsets()`**。另外，从非连续视图组装 NJT 前应对各样本切片显式调用 `.contiguous()`，避免部分加速器后端因底层大存储视图触发 `values.numel()` 校验失败。

下图同样基于长度 `[4, 2, 6]` 的 12 token 示例，拆解 NJT 的逻辑视图 `(B=3, j1, D)`、底层物理 `_values` / `_offsets` / 缓存极值元数据、`__torch_dispatch__` 原生算子分发，以及 `FSDPEngine` 边界零拷贝解包与 `.contiguous()` 约束：

![PyTorch Jagged NestedTensor 内部机制详图：逻辑 (B=3, j1, D) 视图与物理连续 _values/_offsets 分离、__torch_dispatch__ 原生算子路由，以及 FSDP2/CP 边界零拷贝解包与连续性约束](./assets/rl-detail-pytorch-nested-tensor.svg)

#### 4. Megatron-Core `THD` 格式与 `PackedSeqParams`

在 Megatron-LM 与 TransformerEngine（TE）生态中，变长打包采用 **`qkv_format="thd"`**（Total tokens × Heads × Head-dim，区别于传统 `[S, B, H, D]` 的 `sbhd` 或 `[B, S, H, D]` 的 `bshd`），并由 `megatron/core/packed_seq_params.py`（核验自 `NVIDIA/Megatron-LM@f1cd7f6b7405`）中的 `PackedSeqParams` 数据类统一承载边界与并行元信息。

与简单 1D 展平不同，`THD` 在多维并行与低精度下必须引入**受控的逐样本对齐填充**：

- **双指针区分真实长度与对齐长度**：`PackedSeqParams` 同时维护真实有效偏移 `cu_seqlens_q` / `cu_seqlens_kv` 与对齐偏移 `cu_seqlens_q_padded` / `cu_seqlens_kv_padded`。
- **按并行拓扑与量化配方决定对齐模数**：开启张量并行序列并行（TP-SP）与 Contiguous CP 时，每条样本需补齐到 $\text{TP} \cdot \text{CP}$ 的倍数；开启 Megatron 默认的因果负载均衡 Zigzag CP（每条样本切为 $2 \cdot \text{CP}$ 块、头尾配对分配给各 rank）时，每条样本必须补齐到 $2 \cdot \text{TP} \cdot \text{CP}$ 的倍数；若同时启用 TE FP8 / NVFP4，还需进一步满足量化块对齐（总长对齐到 `align_size * 128`）。
- **CUDA Graph、Mamba 与 MoE HybridEP 扩展**：最新主干的 `PackedSeqParams` 在 `__post_init__` 中基于 `cu_seqlens_q_padded` 与 `total_tokens` 预计算 `seq_idx`（如 `[0,0,0,1,1,2,2,...]`）以支持 Mamba / 混合架构的 CUDA Graph 捕获，并新增 `local_cp_size`、`cp_group`、`cp_partition_mode` 支持微批级动态上下文并行；而在 MoE 专家并行下，不同 EP rank 的 packed 总长若不齐，会在通信重叠时触发卡死，因此 `NeMo-RL` 专门引入了 `moe_hybridep_prepad_packed_inputs: true`，在前向开始前一次性把各 EP rank 的 packed 长度对齐，避免在每个 MoE 层内部额外发起标量对齐通信。

以同一组有效长度 `[4, 2, 6]` 在 `TP=1, CP=2`（对齐模数 $2 \cdot \text{TP} \cdot \text{CP} = 4$）下的打包结果为例，下图完整标出了 `[T_padded=16, H, D]` 物理存储、`cu_seqlens_q = [0, 4, 6, 12]` 与 `cu_seqlens_q_padded = [0, 4, 8, 16]` 的分工，以及各样本按 4 块头尾交错落到 `CP Rank 0` 与 `CP Rank 1`（各 8 个本地 token）的切分结果：

![Megatron-Core THD 与 PackedSeqParams 详图：有效长度 4/2/6 按 2*TP*CP=4 对齐到 16 token 的双 cu_seqlens 边界、seq_idx 元数据、TE 屏蔽契约与 Zigzag CP 跨卡切分](./assets/rl-detail-megatron-thd-packedseqparams.svg)

#### 5. Prefix-Shared / Tree Packing（与平铺 1D 打包的边界）

前四种方案处理的都是「多条独立样本的平铺拼接」。但在 GRPO（同组 $G=8\text{–}16$ 条 response 共享同一长 prompt）或多轮 Agentic RL（多条分支共享数万 token 的历史前缀）下，平铺 1D 打包依然会把共享前缀重复放进序列里算 $G$ 遍或 $K$ 遍。**Prefix-Shared / Tree Packing**（如 Tree-MSA、AReaL-DTA、PrefixFlow、psRL）把共享前缀折成树结构只保留一份 token，用逻辑深度 `position_ids` 与树状因果注意力掩码保持前反向梯度严格等价，把前缀算力压到 $1/K$。该方向涉及树状掩码内核、MoE 路由重数恢复与树感知 CP，完整拆解见 [Agentic RL 中的轨迹压缩与分叉](/post/agentic-rl-trajectory-compaction-branching) 第 4.3 节；在普通单轮 RL 或共享前缀占比低于 30% 时，平铺 1D / NJT / THD 仍是吞吐与工程复杂度最均衡的默认底座。

下面以一个最小 GRPO 分组（1 条长度 4 的共享 prompt `P` 配 $G = 3$ 条 response `R0[3]`、`R1[2]`、`R2[3]`）展示平铺 20 token 到树状 12 token 的压缩细节、各分支从深度 4 重启的逻辑 `position_ids`、共享 KV 反向梯度累加等价式，以及右侧 12×12 树状因果注意力可见性掩码矩阵（蓝色共享列复用 `P` 的单份 KV，阴影区严格隔离兄弟分支）：

![Prefix-Shared 树状打包详图：GRPO 共享前缀从 20 token 压至 12 token、分支逻辑深度 position_ids、共享 KV 梯度累加等价式与 12x12 树状因果注意力可见性掩码矩阵](./assets/rl-detail-prefix-tree-packing.svg)

下表汇总五类张量装包表示的核心取舍：

| 装包表示 | 物理内存布局 | 填充浪费 | 元数据与索引方式 | 框架 / 内核兼容性 | 典型工程归属 |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **2D Padded `TensorDict`** | `[B, S_max]` 稠密矩阵 | 极高（60%–90%+） | `attention_mask [B, S_max]` | 全框架通用；无内核门槛 | 旧版 `verl DataProto`、基础原型 |
| **Flat 1D Packed (`rmpad`)** | `[1, T_total]` 连续一维 | 0%（可选尾部桶补齐） | 外部 `cu_seqlens`、`position_ids`、`indices` | FlashAttn varlen、FSDP + Ulysses；需手工同步切片 | `verl` `rmpad`、`OpenRLHF`、`VeOmni` |
| **PyTorch `NestedTensor` (NJT)** | `values [T_total]` + `offsets [B+1]` | 0% | 封装为 `(B, j1)` 一等张量对象 | 原生 `TensorDict` / SDPA / `torch.compile`；FA/CP/Megatron 需解包 `.values()` | `verl` V1、`NeMo-RL` TQ wire codec |
| **Megatron-Core `THD`** | `[T_padded, H, D]` 连续打包 | 极低（逐样本对齐 pad） | `PackedSeqParams`（双 `cu_seqlens`、`seq_idx`） | Megatron-Core、TE FP8/NVFP4、Zigzag CP、HybridEP | `verl` Megatron、`Miles`/`Slime`、`NeMo-RL` |
| **Prefix-Shared / Tree Packing** | 去重前缀 + 分支后缀平铺 | 消除 $O(K \cdot L_{\text{prefix}})$ 重复 | 树拓扑 + 逻辑 `position_ids` + 树掩码 | 需专用树注意力或 DFS 伴随缓存内核 | MiniMax Tree-MSA、AReaL-DTA、PrefixFlow |

下面这段精简 PyTorch 骨架展示了同一个 2D padded batch 如何先转为零拷贝的 Jagged `NestedTensor`，再分别对接 FSDP 1D `rmpad` 与 Megatron `THD` 逐样本对齐：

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

仅仅把 2D 矩阵压成 1D packed 序列还不够。如果在打包前仍按固定样本数（如固定 `micro_batch_size = 4`）切分 micro-batch，一旦某个微批凑巧分到 4 条 16K 的长样本（总长 64K），而相邻微批分到 4 条 512 token 的短样本（总长 2K），前者会直接触发 OOM，后者则会让其他 DP rank 干等。工程上必须把 Sequence Packing 与 **Dynamic Batch Size（按 token 预算动态组批）** 组合使用。

### 2.1 按 Token 预算动态切分与 FLOPs 负载建模

Dynamic Batch Size 的核心是把切分约束从「每微批样本数 $m$ 固定」改成「**每微批有效 token 总量不超过 `max_token_len`**」。

但只按一次项 token 长度 $\sum L_i$ 来均衡各微批或各 DP rank 的计算时间，在长序列下仍会产生明显偏差：Transformer 的 FFN 投影计算量随序列长度线性增长 $\mathcal{O}(L)$，而自注意力计算量随单条序列长度平方增长 $\mathcal{O}(L^2)$。一条 16K 序列与 16 条 1K 序列虽然总 token 数相同，前者的注意力 FLOPs 却是后者的 16 倍。

核对 `verl/utils/tensor/seqlen_balancing.py`（`verl-project/verl@10ad34e263a8`），最新主干的 `calculate_workload()` 已经引入解析 FLOPs 负载模型：优先调用已注册模型的 `FlopsCounter` 解析估计器，未注册模型则回退到显式线性项加二次项近似：

$$
W(L) = \frac{6 H}{r_{\text{full}}} \cdot L + L^2
$$

其中 $H$ 为模型隐藏维 `hidden_size`，$r_{\text{full}} \in (0, 1]$ 为混合注意力架构中全注意力层所占比例（纯全注意力模型取 $r_{\text{full}} = 1$；未提供配置时默认系数为 `24576`，对应 $H = 4096$）。

各框架在动态组批与装箱策略上也形成了清晰分野：

- **`verl`**：将 Packing 与 Dynamic Batch Size 深度耦合（`use_remove_padding=True` + `use_dynamic_bsz=True`），先按 `sequence_length_alignment` 把每条样本的对齐后成本向上取整，再以 `calculate_workload()` 作为权重，用 **Karmarkar-Karp** 算法切分微批；同时支持 `force_group_size`（保证 RM/成对样本同批）和 `get_group_balanced_partitions`（保证同一 `uid` 共享前缀的样本落在同一 DP rank）。
- **`NeMo-RL`**：在 `docs/design-docs/sequence-packing-and-dynamic-batching.md` 中把 **Sequence Packing**（多条样本拼进同一条 packed 序列）与 **Dynamic Batching**（按相近长度排序分箱、保留 2D 独立行但调小 pad）设计为互斥开关，并在 `nemo_rl/data/packing/algorithms.py` 内置 6 种装箱算法——训练期默认推荐 **Modified First Fit Decreasing（MFFD，Johnson & Garey 1985 五阶段启发式）**，Energon SFT 配方默认使用 **Balanced Greedy Knapsack**，其余提供 `FFD`、`Greedy Knapsack`、`Concatenative` 与 `First Fit Shuffle`。
- **`AReaL`**：在 `MicroBatchSpec`（`docs/en/algorithms/sequence_packing.md`）中提供 `packing_algorithm: ffd`（默认，快且适合均匀分布）与 `kk`（Karmarkar-Karp，推荐用于高 DP 度与双峰长尾分布）两种选项。
- **`VeOmni`**：除按物理总 token 数计数（`dyn_bsz_count_mode="total"`）外，还支持按参与损失的有效 token 计数（`effective`），并辅以 `dyn_bsz_physical_overflow_ratio`（默认 `1.5`）硬封顶物理长度，避免 prompt 极长、回复极短的样本把单个微批撑爆显存。

### 2.2 Karmarkar-Karp 装箱、硬上限可行性迭代与 PP 气泡重排

确定单样本负载权重后，如何把 $N$ 条样本分成 $k$ 个总负载尽可能接近的分区？朴素的贪心算法（`greedy_partition`，逐个放进当前总和最小的桶）在长短悬殊的双峰分布下容易留出较大的极差；`verl` 与 `AReaL` 均引入了 **Karmarkar-Karp 多路差分启发式（Largest Differencing Method, LDM）**：

1. 为每个元素构造一个含 $k$ 个子集的初始状态（最大子集装该元素，其余 $k-1$ 个为空），以最大最小子集差值 `spread = sets[0].sum - sets[-1].sum` 为键放入最大堆。
2. 每次从堆顶弹出差值最大的两个状态 `state0` 与 `state1`，将 `state0` 按降序排列的子集与 `state1` 按升序排列的子集一一配对合并（最大配最小，次大配次小），重新排序并压回堆中。
3. 重复合并直至堆中仅剩 1 个状态，其内部的 $k$ 个子集即为近似最优的均衡划分。

不过，把 Karmarkar-Karp 直接接到 `max_token_len` 预算上会暴露一个经典工程坑：**理论下界 $\lceil \sum L_i / \text{max\_token\_len} \rceil$ 并不保证每个分区都不超上限**。原因很简单——单条样本不可拆分（且 Karmarkar-Karp 按 $W(L)$ 均衡，与纯线性 token 和不完全重合）。假设 `max_token_len = 8192`，三条样本长度分别为 `5000, 5000, 5000`，理论下界是 $\lceil 15000 / 8192 \rceil = 2$ 个微批，但无论怎么分，2 个微批里必有一个塞进两条样本（`10000 > 8192`），进入打包前向立即触发显存溢出或断言失败。

早期实践曾靠改写带硬上限的堆划分（如 `heapq_partition_with_max`）或事后补拆微批来规避；最新 `verl` 主干（`verl/utils/tensor/seqlen_balancing.py` L508–L528）给出了更干净的全局可行性迭代：

1. 先按 `max_token_len` 扣除 `batch_length_alignment` 留出尾部对齐余量，算出初始 `num_micro_batches`。
2. 进入 `while True` 校验循环：调用 `get_seqlen_balanced_partitions(workloads, num_micro_batches, equal_size=False)`，检查本地每个分区的真实对齐 token 和是否全部满足 `<= max_token_len`。
3. 跨 DP 组做一次 `dist.all_reduce(within_limit, op=ReduceOp.MIN, group=dp_group)`。只要集群中**任意一张 DP 卡**存在超限分区，所有 DP 卡同步执行 `num_micro_batches += step`（其中 `step = num_batches_divided_by or 1`）并重算划分，直到全集群所有分区严格满足硬上限。

完成划分后，如果启用了流水线并行（PP），各微批的排列顺序还会影响 1F1B 调度的启动（warmup）和排空（cooldown）气泡。`verl` 在 `use_dynamic_bsz_balance=True` 时会对划分好的微批按总负载降序排列，再用 `micro_bsz_idx[::2][::-1] + micro_bsz_idx[1::2]` 把**较轻的微批放到序列两端、最重的微批留在中段稳态区**，直接压缩 PP 首尾暴露的空泡时长。

![Dynamic Batch Size 下的解析 FLOPs 负载建模、Karmarkar-Karp 分箱硬上限重试循环及跨 DP 微批数同步与死锁对比](./assets/rl-dynamic-bsz-kk-dp-sync.svg)

### 2.3 为什么必须同步跨 DP 微批数与全局 Token 归一化

动态组批在分布式训练下有两条不能违背的铁律：

1. **`same_micro_num_in_dp=True` 是防止 NCCL 死锁的硬门禁**：在 FSDP / ZeRO-3 / Megatron DDP 下，训练器在每个 micro-batch 内部（如 FSDP 参数 All-Gather、MoE All-to-All）以及全部 micro-batch 结束后的梯度归约点都要发起跨 DP 集合通信。如果 DP Rank 0 本地样本偏短、切出 3 个微批，而 DP Rank 1 切出 4 个微批，Rank 0 跑完第 3 个微批就会冲进步末梯度 `AllReduce` 或优化器同步点，此时 Rank 1 还在第 4 个微批的前向里等待参数 `AllGather`——**双方陷入不同集合通信算子的互等，直到 NCCL Watchdog 超时崩溃**。
   因此三大框架都把「跨 DP 统一微批数」做成了强不变量：
   - `verl`：先 `AllReduce(MAX)` 同步初始 `num_micro_batches`，叠加 `min_num_micro_batch`（PP 最小微批数）与 `roundup_divisible(..., num_batches_divided_by)`（VPP 虚拟流水线整除要求），再在可行性循环里用 `AllReduce(MIN)` 同步递增步长；此外，还会在抛 `ValueError` 前先跨 DP `AllReduce` 同步 `max_group_token_len` 与 `min_num_groups`，防止单卡提前抛异常导致其余卡卡死在下一条集合通信里。
   - `NeMo-RL`：`nemo_rl/data_plane/preshard.py` 在 Driver 侧凭 `KVBatchMeta.sequence_lengths` 一次性调用 `shard_by_batch_size(..., bin_count_multiple=DP_world)` 生成每个 DP rank 的 `micro_batch_indices` 并透传给 Worker，明确禁止 Worker 各自在本地重打包。
   - `OpenRLHF`：`openrlhf/trainer/ppo_utils/experience_maker.py` 同样将 `num_batch` 向上取整为有效 DP actor 数量的整数倍，并在源码注释中直接点明原因：ZeRO-3 参数收集要求所有 DP rank 执行完全相同次数的前向传播。
2. **动态微批必须搭配全局 Token 级 Loss 归一**：动态组批后，同一个全局 batch 里不同微批包含的样本数和有效 token 数各不相同（例如微批 1 装了 1 条 8K 长样本，微批 2 装了 8 条 1K 短样本）。如果仍沿用旧版「微批内各自求平均、步末除以微批数 $G$」，就会复现 [Megatron-LM Loss 计算与梯度缩放历次演进](/post/megatron-loss-scaling-evolution-and-parallel-equivalence) 中推导的梯度权重失衡。开启 Dynamic Batch Size 时，必须确保训练后端采用**全局有效 token 总数归一化**（Megatron `--calculate-per-token-loss` 或 DAPO `token-mean`：先累加所有 DP × 微批的逐 token 损失和，步末统一除以全局有效 token 数 $N_{\text{global}}$），并且与 CP 下「本地先算 `log_probs` 再聚标量」（见 [CP 与 Sequence Packing 下的 LogP 显存优化](/post/verl-cp-packing-logp-memory-opt)）保持同一套对齐边界。

> [!TIP] 反向起始显存峰值的一个实用工程边界
> 即使启用了 Sequence Packing 与 `max_token_len` 控峰，RL Actor 更新在反向传播刚启动时（重计算激活全部驻留显存）仍最容易触碰 HBM 上限。由于前向与反向阶段并不需要 AdamW 的一阶/二阶动量状态（共占约 $8\Psi$ 字节，对分片后仍占每卡较大比例），将 `backward` 与 `optimizer.step` 的状态生命周期解耦——前反向期间仅加载权重与 FP32 主权重，将动量留在主机锁页内存，直到真正执行 `optimizer.step` 前后再按需换入换出——可以为动态打包留出更充裕的 `max_token_len` 预算（具体异步锁页搬运与防碎片边界见 [PyTorch H2D/D2H 异步传输与 CPU Offload 机制](/post/pytorch-async-transfer-cpu-offload-pipeline)）。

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

把单卡和 DP 组内的张量装包打磨完之后，大规模集群上暴露出来的下一道墙往往不在 GPU 里，而在 **Rollout 引擎与 Trainer 引擎之间的 Ray 数据传输路径**。

### 3.1 单控制器 DataProto、Driver RPC 与 Plasma 共享内存的瓶颈拆解

早期基于 Ray 的 RL 框架（以 `verl` v0.9 之前的经典 `RayPPOTrainer` 为代表）普遍采用**控数耦合的单控制器（Single-Controller）数据流**：

1. **汇聚到单点 Driver**：几十到几百个 Rollout Worker 生成完轨迹，各自将 `DataProto`（包含 `batch: TensorDict` 与 `non_tensor_batch: dict[str, np.ndarray(dtype=object)]`）通过 Ray 返回给单个 Python Driver 进程。
2. **Driver 原地拼接、复制与切分**：Driver 对全集群轨迹执行 `DataProto.concat()`、GRPO 组扩增 `repeat(G)`、奖励与优势计算，再按训练集群 DP 拓扑执行 `chunk()`。
3. **经 Plasma Object Store 广播给训练 Worker**：Driver 把切分后的子批重新序列化并写入 Ray Plasma 对象存储（Linux 下默认挂载在 `/dev/shm`），由各训练 Worker 通过 `ray.get()` 拉取并反序列化。

集群规模超过几十张卡、或序列拉长到 16K–32K 后，这条路径会连续撞上四面墙：

- **Driver 进程内存峰值翻倍与 OOM**：`concat` 会为整个全局 batch 分配一块连续大内存，`repeat` 与 `chunk` 在序列化写入 Plasma 前又产生多份临时副本，单机 Driver 的 CPU RAM 随全局 batch size 与集群规模线性膨胀。
- **`non_tensor_batch` 触发 Python `pickle` 灾难**：对纯连续 PyTorch / NumPy 数值数组，Ray 可以通过共享内存实现近似零拷贝视图；但 `verl` 等框架的 `non_tensor_batch` 用 `np.ndarray(dtype=object)` 存放变长列表、对话历史、工具 JSON、甚至多模态图片对象。`object` 数组无法走零拷贝缓冲区，每次跨进程都必须经由 Python `pickle` 逐元素序列化与反序列化，CPU 单核耗时飙升，垃圾回收（GC）停顿动辄数秒。
- **Plasma `/dev/shm` 容量墙与序列化上限**：容器环境下的 `/dev/shm` 通常只占宿主机内存的 30%–50%（甚至默认几十 GiB），大批量写入极易触发对象溢出落盘（Object Spilling），把吞吐打回磁盘 I/O 量级；`alibaba/ROLL` 官方文档（`remote_batch_transfer.md`）还记录了另一处硬约束——底层 `msgpack` 对单个对象存在 **4 GB 上限**，大批量 `non_tensor_batch` 必须手动分片到多个存储单元才能绕开。
- **Driver 单机网卡扇入/扇出拥塞**：在训推分离的多机集群里，所有 Rollout 节点先向 Driver 所在单机汇聚，再由同一块网卡扇出给所有 Trainer 节点，数据跨网络走了两倍跳数且全部卡在单机网卡带宽上。

### 3.2 六大开源框架的现代数据平面演进

为了绕开单控制器数据瓶颈，2025 至 2026 年开源 RL 框架逐步收拢到同一条架构路线：**控制面继续保持单控制器集中编排（只传 KB 级元数据与引用键），数据面下沉为分布式 Worker-to-Worker 直传存储层**。

![传统单控制器 Ray Driver / Plasma 耦合传输瓶颈与现代控数分离 TransferQueue / RDMA / RDT 架构及 DP Leader 广播对比](./assets/rl-ray-coupled-driver-vs-transferqueue.svg)

核对六大主流仓库截至 2026 年 12 月的主干源码，可以看到各自的具体落法：

#### 1. `verl`（`verl-project/verl@10ad34e263a8`）：从 `DataProtoFuture` 到 `TransferQueue` 与 `RayRDT`

`verl` 的传输演进分三步：早期 `DataProto` 全量回 Driver → 中期引入 `DataProtoFuture`（`verl/protocol.py`）延迟传递 Ray `ObjectRef` 引用、避免无谓的中间拉取 → 2026 年 4 月通过 PR `#5401` 在 V1 主线正式集成 **`TransferQueue`**（`Ascend/TransferQueue`，源自 `AsyncFlow` 论文 `arXiv:2507.01663`）。

`TransferQueue` 将数据面抽象为一张按「行 = 样本索引、列 = 数据字段（`input_ids`、`rollout_log_probs`、`advantages` 等）」组织的分布式二维表：
- **控制面（`TransferQueueController`）**：只跟踪每个 `(sample, field)` 的生产/消费状态位图，不经手任何大张量，并允许下游通过 `Sampler`（如 `GRPOGroupNSampler`）与 `StreamingDataLoader` 按微批流式拉取；
- **数据面（可插拔 `StorageManager`）**：暴露统一 `put_data` / `get_data` / `clear_data` 异步接口，支持四种后端——分布式 CPU 内存 Actor `SimpleStorageUnit`（默认）、支持 GPU↔DRAM RDMA 的 **`MooncakeStore`**、支持 HBM/DRAM/SSD 分级的 **`Yuanrong`**，以及利用 **Ray Direct Transport（`RayRDT`）** 绕过 Plasma、直接在 Ray Actor 间走 NCCL/NIXL/RDMA 点对点传输的通道。

根据 `verl/docs/data/transfer_queue.md` 记录的实测数据：在 128 × H100 多模态后训练集群上，接入 `TransferQueue` 带来 **49.1%** 的端到端性能提升；在 32 节点 GLM-5.2 集群（Dressage）中，主节点数据面峰值内存下降 **91%**；压测层面验证了 4 节点上超过 8,192 个并发客户端稳定写入 2 TB 数据。

#### 2. `NeMo-RL`（`NVIDIA-NeMo/RL@dcaba545448b`）：`SingleControllerActor` + Wire-Jagged `TransferQueue` + DP Leader 广播

`NeMo-RL` 把「零 Driver 大张量」贯穿到了控制面与训练入口的每一环（见 `nemo_rl/data_plane/README.md` 与 `preshard.py`）：
- **写入即 Jagged 压缩**：Rollout 侧通过 `codec.pack_jagged_fields` 将变长轨迹压成 Jagged `NestedTensor` 按列写入 `TransferQueue`（支持 `simple` 与 `mooncake_cpu`，后者支持 GPUDirect RDMA staging 与内存达 80% 时自动溢出至本地 NVMe SSD），控制面仅收回轻量的 `KVBatchMeta`（`keys`、`sequence_lengths`、`tags`、`extra_info`）。
- **零 I/O 的 Driver 侧均衡预分片**：Driver 仅凭 `KVBatchMeta.sequence_lengths` 调用 `preshard.shard_meta_for_dp()` 完成各 DP rank 的长度均衡切分，并在 `extra_info` 上统一盖章 `global_forward_pad_seqlen`（防止各 DP rank 各自局部补齐导致 MoE All-to-All 或 CP 形状不一致）。
- **副本组 Leader 单点拉取 + 组内 NCCL 广播**：进入训练阶段时，每个 DP 副本组（覆盖整组 TP × CP × PP）**仅由 Rank 0 Leader 从 `TransferQueue` 按字段拉取所需列（`select_fields` 显式指定）**，再逐字段经 GPU NCCL 广播给组内其余 TP/CP/PP rank，把跨节点数据面读取流量再砍掉 $\text{TP} \times \text{CP} \times \text{PP}$ 倍。
- **数据面可观测性**：通过 `MetricsDataPlaneClient` 直接上报 `step/frac_of_step`（按最慢进程墙钟统计数据面占步时比例）与 `step/codec/{pack_s, unpack_s}`，让工程师一眼区分瓶颈在传输带宽还是编解码打包。

#### 3. `ROLL`（`alibaba/ROLL@344f0838734a`）：`RemoteBatch` 透明代理与按需物化

`ROLL` 在 PR `#463` 中引入 **`RemoteBatch`**（`docs_roll/.../remote_batch_transfer.md`），用极低侵入度改造了既有 `DataProto` 接口：调用 `DataProto.to_remote()` 将张量与非张量字段上传至后端（默认 `TransferQueue` 对应的 `RowRemoteBatch`，另有 `RayMemoryStore` 参考实现 `ColumnRemoteBatch`），Ray 中只传递轻量引用句柄；下游通过 `BatchProxy` 保持切片、拼接与重复接口兼容，仅在真正消费特定字段时调用 `RemoteBatch.materialize(fields)` 按列拉取，消费完毕调用 `drop()` 释放。

`ROLL` 文档同时给出了两处具体的生产踩坑边界：其一，为了绕开 `msgpack` 单对象 4 GB 上限，默认将 `TransferQueue` `SimpleStorage` 拆分为 `num_data_storage_units: 16` 个 CPU Actor（需预留约 34+ CPU 核，核数不足会直接启动报错而非静默挂死）；其二，如果在 Agentic Env Worker 里手动提前调用 `to_remote()`，需注意被过滤淘汰的样本可能漏掉 `drop()` 引发远端存储泄漏。

#### 4. `AReaL`（`inclusionAI/AReaL@7379e0d8e192`）、`Miles / Slime`（`693d7cb74c02` / `7acc88139631`）与 `OpenRLHF`（`69686e5d108a`）

- **`AReaL`**：在分离式异步架构中，轨迹由推理服务通过本地/分布式 Replay Buffer 与分片张量协议 **`RTensor`**（`areal/infra/rpc/rtensor.py`）直接传递给训练侧，无需经过集中式 `DataProto` 拼接；如下文 4.2 节所述，`RTensor` 还原生支持跨样本分片别名复用。
- **`Miles` / `Slime`**：基于 `DefaultDataBuffer` / `RolloutDataSourceWithBuffer` 与粘性路由组织轨迹流，共卡或同节点场景复用共享内存视图减少拷贝，分离式超大规模集群中把带宽最重的权重同步卸载到 P2P RDMA（详见 [异步 RL 系统架构演进全景](/post/async-rl-architecture-evolution-verl-areal-roll-nemo-miles) 第 3.5 节），并在多模态侧靠「单占位符回传」极小化轨迹体积。
- **`OpenRLHF`**：`RemoteExperienceMaker`（`openrlhf/trainer/ppo_utils/experience_maker.py`）将切分好的 `Experience` 列表打包并通过 `RayActorGroup.async_run_method_batch` 分发（底层依赖 Ray `ObjectRef` 与 Plasma 共享内存），在中小规模纯文本训练中实现简洁，但当 batch 携带大型多模态张量时仍受限于 Driver 汇总与 Plasma 序列化开销。

下表汇总六大开源 RL 框架在打包表示、动态组批同步、Ray 传输平面与多模态路径上的架构全景：

| 框架（核验提交） | 张量容器与打包格式 | 动态组批与跨 DP 同步 | Rollout → Train 数据平面 | 多模态数据面特性 |
| :--- | :--- | :--- | :--- | :--- |
| **`verl` V1** (`10ad34e263a8`) | Jagged `NestedTensor` + 1D `rmpad`；Megatron `THD` `PackedSeqParams` | `calculate_workload` + KK LDM；`AllReduce(MAX/MIN)` 硬上限循环 + PP 首尾轻排 | `TransferQueue`（PR `#5401`：`Simple` / `Mooncake` / `Yuanrong` / `RayRDT`） | `RLHFDataset` 线程池 `run_in_executor` 解码；3D/4D M-RoPE + VLM `rmpad` / THD |
| **`NeMo-RL`** (`dcaba545448b`) | `BatchedDataDict` + Wire-Jagged `TransferQueue`；Megatron `THD` + HybridEP 预填充 | 6 种装箱算法（默认 MFFD）；Driver 零 I/O `shard_meta_for_dp` + `global_forward_pad_seqlen` | `SingleControllerActor` + `TransferQueue`（`simple` / `mooncake_cpu` GDR + NVMe SSD）+ DP Leader NCCL 广播 | Energon `PackedTensor` 跨 TP 传变长边界；多模态样本按组打包 |
| **`ROLL`** (`344f0838734a`) | `DataProto` + 1D 序列打包；`mcore_adapter` THD mixin | 按 token 预算动态分批与 DP 对齐微批数 | `RemoteBatch`（PR `#463`，`RowRemoteBatch` 接 `TransferQueue`）+ 惰性 `materialize` | `rlvr_vlm` 接入 `RemoteBatch`；16 分片存储单元绕开 `msgpack` 4 GB 上限 |
| **`AReaL`** (`7379e0d8e192`) | 1D 展平打包 `seqpack.py`；Megatron Packed CP | `MicroBatchSpec` 支持 `ffd` / `kk` + `n_mbs` / `n_mbs_divisor` 对齐 | 分布式 Replay Buffer + 分片 `RTensor` RPC 直传 | **同组 `processor_cache` + `RTensor(preserve_tensor_aliases=True)` 1:G 图像去重** |
| **`Miles` / `Slime`** (`693d7cb74c02`) | Megatron `THD` + FSDP/TorchTitan `packed_sequences` | Token 预算微批 + `dp_schedule` 同会话跨步锁定 | `DefaultDataBuffer` + 共享内存 / 粘性路由（权重走 P2P RDMA） | **Rollout 仅吐单媒体哨兵**，Trainer 侧按 `grid_thws` / 音频帧数原地展开并重对齐 CP |
| **`OpenRLHF`** (`69686e5d108a`) | `--packing_samples` 1D 打包 + Ring Attention | `get_seqlen_balanced_partitions` + ZeRO-3 等微批数向上对齐 | `RemoteExperienceMaker` + Ray `ObjectRef` / Plasma Store | `mm_train_inputs_list` 随 `Experience` 经 ActorGroup 分发 |

---

## 4. 多模态 RL（图像 / 音频 / 视频）的数据面量级压力与五项工程解法

如果说纯文本长思维链只是把数据面从「无感」推向「需要优化」，那么**图像、音频与视频多模态 RL**则是直接改变了载荷的数量级。把纯文本的 `DataProto` 习惯原封不动搬进 VLM / Omni RL，系统往往在第一个训练步就会因为主机 OOM、Plasma 爆满或 CPU 序列化卡死而崩溃。

### 4.1 文本与多模态的字节量级核算及 GRPO 组倍增效应

以当前主流原生动态分辨率 VLM（如 Qwen2.5-VL / Qwen3-VL：`patch_size=14`、`temporal_patch_size=2`、RGB 3 通道，单个 patch 展平维度 $d_p = 3 \times 2 \times 14 \times 14 = 1{,}176$）和典型语音/视频配置为基准，直接核算**单条 prompt** 以及**单步全局 batch（512 条 prompt × GRPO 组采样倍数 $G = 8$ 共 4,096 条轨迹，或 $G = 16$ 共 8,192 条轨迹）**的精确字节体积（$1\text{ MiB} = 2^{20}\text{ B}$，$1\text{ GiB} = 2^{30}\text{ B}$）：

| 模态与典型规格 | 单条原始压缩体积 | 单条解码浮点张量（FP32 / BF16） | 512 Prompts × 1 份（去重后） | 512 Prompts × $G=8$（朴素复制） | 512 Prompts × $G=16$（朴素复制） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **纯文本 4K–16K token**（`int32` IDs / 8K 含 `int64`+`logp`+mask） | `16–64 KiB`（IDs） | `104 KiB`（8K 完整字段） | `0.05 GiB` | `0.41 GiB` | `0.81 GiB` |
| **音频 120 s @ 16 kHz**（FLAC/Opus vs 波形 / 128-Mel） | `~0.5–1.5 MiB` | `7.32 MiB`（波形）/ `5.86 MiB`（Mel） | `2.93–3.66 GiB` | `23.4–29.3 GiB` | `46.9–58.6 GiB` |
| **单图 1008×1008**（`grid=(1,72,72)` = 5,184 patches） | `~0.25 MiB`（JPEG） | `23.26 MiB` / `11.63 MiB` | `11.63 GiB`（FP32） / **`0.125 GiB`（JPEG）** | **`93.02 GiB`**（FP32） | **`186.05 GiB`**（FP32） |
| **高分辨率单图 2016×2016**（`grid=(1,144,144)` = 20,736 patches） | `~1.0 MiB`（JPEG） | `93.02 MiB` / `46.51 MiB` | `46.51 GiB`（FP32） / `0.50 GiB`（JPEG） | **`372.1 GiB`**（FP32） | **`744.2 GiB`**（FP32） |
| **视频 64 帧 @ 448×448**（`grid=(32,32,32)` = 32,768 patches） | `~4.0 MiB`（MP4） | `147.00 MiB` / `73.50 MiB` | `73.50 GiB`（FP32） / **`2.00 GiB`（MP4）** | **`588.00 GiB`**（FP32） | **`1,176.00 GiB`**（1.15 TiB） |
| **长视频 128 帧 @ 560×560**（`grid=(64,40,40)` = 102,400 patches） | `~10.0 MiB`（MP4） | `459.38 MiB` / `229.69 MiB` | `229.69 GiB`（FP32） / `5.00 GiB`（MP4） | **`1,837.5 GiB`**（1.79 TiB） | **`3,675.0 GiB`**（3.59 TiB） |

这张账本直接暴露出多模态 RL 数据面崩溃的两个根源：

1. **GRPO 组倍增把单步载荷从 GiB 推向 TiB**：在纯文本 RL 里，把 512 条 prompt 重复 $G=8$ 次送进训练，总流量只有 0.41 GiB，几乎感知不到复制代价；但在 64 帧 448×448 视频 RL 里，同样做一次朴素的 `repeat(8)`，单步解码浮点张量就会膨胀到 **588 GiB**（$G=16$ 更是达到 **1.15 TiB**），根本塞不进单机 Driver 内存和 `/dev/shm`。
2. **`non_tensor_batch` 放变长多模态对象会破坏 `pickle` 共享并打爆序列化**：因为每张图分辨率不同、每段视频帧数不同，`pixel_values` 与 `PIL.Image` 无法堆成固定 2D 张量，早期实现（如 `verl/utils/dataset/rl_dataset.py` 的 `collate_fn`）只能把 `multi_modal_data` / `multi_modal_inputs` 装进 `np.ndarray(dtype=object)` 放入 `non_tensor_batch`。当 `DataProto.repeat(G)` 执行 `np.repeat(val, G, axis=0)` 时，在 Driver 进程内部看似只复制了 Python 对象引用指针；可一旦被 `chunk()` 切分到不同 Worker 或独立序列化通过 Ray RPC / `msgpack` 发送，跨块共享失效，同一张图像或视频会被独立 `pickle` 编码 $G$ 遍，直接吃满 CPU 核数、内存带宽与 Plasma 空间。

### 4.2 链路瘦身：组内 1:G 去重、编码字节延迟解码与冻结编码器权衡

围绕上述量级账本，工业界多模态 RL 数据面沉淀出三项直接削减传输与内存开销的链路级改造。下图先从对数坐标展示 512 Prompts × $G=8$ 场景下各级压缩的体积落差，再拆解「Rollout 不回传原始像素、Trainer 延迟解码」的三段式数据流：

![多模态 GRPO（512 Prompts × G=8）载荷膨胀量化对比及 1:G 内容去重、零像素回传与 Trainer 延迟解码流水线](./assets/rl-multimodal-grpo-dedup-compression.svg)

#### 解法一：Prompt 级组内 1:G 引用去重（Group Deduplication）

GRPO / RLOO / DAPO 中，同一 prompt 组内的 $G$ 条 response 看到的是**完全相同的初始图像、音频或视频**。无论在数据存储层还是预处理层，都不应该为每条 response 保存独立副本，而是按 `prompt_id` 或内容哈希只存 **1 份**媒体载荷，组内 $G$ 条轨迹仅持有轻量引用键（`1:G` 共享）。

2026 年最新主干中，**`inclusionAI/AReaL`**（`tests/v2/inference_service/test_group_multimodal_transport.py`）给出了清晰的落地范本：在 v2 数据代理中为每个 GRPO 组维护共享的 `processor_cache`，同组 $G$ 条请求只触发 **1 次**图像预处理（`processor.call_count == unique_images`），仅向后端写入 **1 份** `RTensor` 远端分片；训练端通过 `RTensor.localize(trajectory, preserve_tensor_aliases=True)` 拉取时，每个分片只跨网拉取 **1 次**，并在本地恢复 $G$ 个样本指向同一份底层张量对象的引用别名。仅此一项就能在零信息损失下把多模态数据面体积直接砍掉 $G$ 倍（$8\times\text{–}16\times$）。

#### 解法二：传递编码字节或内容寻址 URI，严禁从 Rollout 把原始媒体传回 Trainer

即便做了 1:G 去重，512 条 64 帧视频的 FP32 `pixel_values` 仍有 73.50 GiB，而它们的 H.264/MP4 编码字节只有 **2.00 GiB**（相差 **36.8×**）；512 张 1008×1008 图像的 FP32 `pixel_values` 有 11.63 GiB，而 JPEG 编码字节只有 **0.125 GiB**（相差 **93×**，叠加 1:G 去重比朴素 $G=8$ 方案缩减 **744×**）。如果媒体本身存放在集群共享存储（如 Lustre / 对象存储 / 分布式缓存），控制面只传递 512 条约 256 字节的 URI / `sample_id`，控制线载荷更只有 **128 KiB**。

基于这个差距，生产多模态 RL 应坚持两条硬边界：

1. **禁止 Rollout 把原始图像/视频/音频张量回传给 Trainer**：Rollout 引擎拿到编码字节或 URI 后，只在本地解码并跑完视觉编码器生成文本 response，向数据平面写回时**只提交 `response_token_ids`、`rollout_log_probs`、`reward` 与 `sample_id`**（以及少量多轮交互中新生成的视觉观测 URI）。Trainer 拿到 `sample_id` 后直接从共享数据集或本地缓存按需拉取编码字节，省去「Rollout → Data Plane → Trainer」这一整段最贵的重媒体回传。
2. **在 Trainer 入口异步延迟解码（Lazy Decode）**：在进入 ViT / 音频编码器前向的最后时刻，由 CPU 后台线程池（或 GPU `nvJPEG` / NVIDIA DALI）把编码字节即时解码为 `pixel_values` 并立刻消费。需要注意一项隐蔽的并发陷阱：在基于 `asyncio` 的异步 AgentLoop 里，同步调用 PIL / `qwen_vl_utils` 解码和 `smart_resize` 会阻塞整个事件循环、饿死同进程上百条并发请求的 HTTP 套接字；`verl` 最新 `RLHFDataset.process_vision_info`（`verl/utils/dataset/rl_dataset.py` L444–L458）因此显式通过 `loop.run_in_executor(None, ...)` 把解码卸载到线程池（利用 PIL/NumPy 释放 GIL 的特性并行解码）。

#### 解法三：Frozen 与 Unfrozen 视觉/音频编码器的精确字节权衡

许多 VLM RL 实验会冻结视觉或音频编码器（`freeze_vision_tower=True`），只更新 LLM 骨干参数。此时常会冒出一个直觉问题：「既然 ViT 参数不动，能不能把编码器输出的 visual embedding 缓存在数据面里直接传给 Trainer，省掉每步重跑 ViT 前向？」

直接按上面的 `1008×1008` 图像与 `64f 448×448` 视频算清字节账（以 Qwen2.5-VL-7B 为例，2×2 空间合并后视觉 token 数降为 patch 数的 $1/4$，LLM 隐层维度 $D = 3{,}584$，BF16 每元素 2 字节）：

- **1008×1008 单图**：5,184 个 patch → 合并为 **1,296 个视觉 token**。
  - Unfrozen ViT（必须保留/重解码 `pixel_values` 做反向传播）：`23.26 MiB`（FP32）或 `11.63 MiB`（BF16）；
  - Frozen ViT 缓存 post-projector embedding `[1296, 3584]` BF16：**`8.86 MiB`**（比 FP32 `pixel_values` 小 **2.62×**，比 BF16 `pixel_values` 小 **1.31×**，但比 `0.25 MiB` 的 JPEG **大 35×**）；
- **64 帧 448×448 视频**：32,768 个 patch → 合并为 **8,192 个视觉 token**。
  - Unfrozen ViT：`147.00 MiB`（FP32）或 `73.50 MiB`（BF16）；
  - Frozen ViT 缓存 post-projector embedding `[8192, 3584]` BF16：**`56.00 MiB`**（比 FP32 小 **2.62×**，但比 `4.0 MiB` 的 MP4 **大 14×**）。

这组精确换算打破了一个常见误区——**缓存视觉特征并不总是比传原始媒体更省带宽**。真正的工程判据取决于两个条件：
- **当编码器未冻结（`freeze_vision_tower=False`）**：训练必须对 ViT / 音频编码器求导，缓存特征无用，必须走「1:G 编码字节/URI + Trainer 延迟解码 `pixel_values`」路线；
- **当编码器冻结（`freeze_vision_tower=True`）**：如果 Rollout 与 Trainer **共卡或位于高速 RDMA / 同机 DRAM 池**，且同一批 prompt 在单个步内被反复消费多次（例如 Actor 多轮 PPO epoch + Reference 模型 `log_probs` 前向 + Critic 前向），在本地缓存一份 1:G 共享的 BF16 `[N_vis, D]` 特征可以跳过重复的 ViT 前向计算；但如果跨越低带宽网络且单步仅过一次前向，直接传几十倍更小的 JPEG/MP4 字节并在训练侧即时跑一次 ViT 前向反而更快、更省内存。

### 4.3 模型输入打包与异构多模态跨 DP 负载均衡

解决了链路传输之后，多模态数据进入 GPU 还需要闯过两关：**变分辨率 patch 打包**与**异构模态跨 DP 负载均衡**。

![变分辨率图像与视频的 Ragged Patch 展平打包、3D M-RoPE 位置注入及双阶段 All-to-All 视觉编码器跨 DP 负载均衡流程](./assets/rl-multimodal-patch-pack-and-dp-balance.svg)

#### 解法四：Ragged 多模态 Patch Packing、占位符延迟展开与 M-RoPE 对齐

早期 VLM（如固定 336×336 切片的 LLaVA）强行把所有图像缩放到固定网格，产生大量分辨率失真与空间填充；现代原生动态分辨率架构（Qwen2.5-VL / Qwen3-VL / Kimi-VL）则直接把整个 micro-batch 内所有图像和视频的 patch 展平拼接为一张无空间填充的二维 Ragged 张量：

- **视觉侧 varlen 打包**：将 batch 内每张图的 $(1, H_i, W_i)$ 与每段视频的 $(T_i, H_i, W_i)$ 展平拼接为 `pixel_values [total_patches, d_p]`，并用 `image_grid_thw` / `video_grid_thw` 推导出每个时间片或每张图的 `cu_seqlens_vit`，直接送入 ViT 的 FlashAttention varlen 算子，消掉空间维 PAD。
- **LLM 侧 3D/4D M-RoPE 与占位符展开**：视觉 token 经过 2×2 空间合并后，按占位符位置注入已打包的 1D LLM token 流，同时构造多维位置编码 **M-RoPE `position_ids`**（形状 `[3, 1, T_total]` 或如 `verl` `FSDPEngineWithLMHead` 中的 `[4, 1, T_total]`，分别编码时间、高度、宽度维度，并在每条样本 `cu_seqlens` 边界处归零重置）。
- **两项值得借鉴的开源细节**：
  - **`Miles` 的单哨兵延迟展开（`miles/backends/training_utils/data/multimodal.py`）**：Rollout 侧对每张图或每段音频只吐出 **1 个**媒体哨兵 token，避免在采样期提前把 `input_ids` 膨胀成上万个重复占位符；进入 Trainer 后，再由 `expand_multimodal_rollout_data_in_place` 根据 `grid_thws` 或 `mm_audio_num_tokens` 原地展开为对应数量的视觉/音频占位符，并在开启 `CP > 1` 且 `qkv_format="thd"` 时自动对 `rollout_log_probs` 做重新聚合与切片对齐。
  - **`NeMo-RL` 的 `PackedTensor` 边界透传（`nemo_rl/data/energon/multimodal/packing.py`）**：TP 副本组广播通常拒绝传输包含不等长张量的 Python 列表，因此 Energon 多模态打包用 `PackedTensor(boundaries, dim_to_pack=0)` 将每个 pack 的变长 `cu_seqlens` 与 `cu_seqlens_padded` 封装为可经 NCCL 直接广播的紧凑张量。

#### 解法五：异构多模态动态组批与双阶段 DP 负载均衡

在混训文本、单图、多图、长视频与音频的多模态 RL 任务中，**只按 LLM 序列长度（`seq_len`）做跨 DP 负载均衡会制造严重的编码器拖尾（ViT Straggler）**。举例来说：DP Rank 0 分到 1 条 64 帧视频 + 短期回答（LLM 总长 8K，但 ViT 需处理 32,768 个 patch），DP Rank 1 分到 1 条纯文本 8K 轨迹（LLM 总长同样 8K，但 ViT patch 数为 0）。两张卡在 LLM 阶段负载完全相等，但在 ViT 前向与反向期间，DP Rank 1 只能空转等待 DP Rank 0 跑完 32,768 个 patch 的视觉编码器和梯度反传。

工业界对此演化出两条互补路线：

1. **双阶段解耦重排（Encoder All-to-All Balance）**：以 `ByteDance-Seed/VeOmni`（`0ad0411835c3`，`veomni/utils/data_balance/data_balance.py` 中的 `Qwen3VLEncoderDataBalance`）为代表，核心做法是**把 ViT 负载均衡和 LLM 负载均衡拆成两个独立阶段**：
   - 在进入视觉编码器之前，调用 `balance_data(pixel_values, grid_thw)`：汇总全 DP 组内所有图像/视频的 patch 长度 $p_i = T_i \cdot H_i \cdot W_i$，按二次注意力负载 $w_i = p_i^2$ 执行贪心负载均衡划分（`post_mbs_balancing_greedy_without_pad`），通过一次跨 DP 的 `All-to-All` 将 `pixel_values` 与 `grid_thw` 重新均摊到所有 DP 卡上执行 ViT 前向；
   - ViT 输出视觉特征（含 `deepstack_feature_lists`）后，调用 `data_bridge()` 执行一次逆向 `All-to-All`（`reverse_all_to_all_redistribution`），把视觉特征精准归还给原本持有该样本的 DP rank，继续参与原本已经按 LLM 长度均衡好的骨干网络前向；反向传播时梯度沿同一逆向 `All-to-All` 自动回流到执行 ViT 的那张卡上。
2. **静态联合代价建模（Joint Cost-Model DP Sharding）**：如果集群跨节点通信带宽较紧张、或者视觉编码器已冻结（无需 ViT 反向），也可以在 Driver 侧 `shard_meta_for_dp` / Karmarkar-Karp 阶段直接引入联合代价函数：

$$
W_{\text{total}} = \alpha \cdot W_{\text{ViT}}(N_{\text{patch}}) + W_{\text{LLM}}(L_{\text{seq}})
$$

   其中权重系数 $\alpha$ 通过离线 profiling 标定单 patch 与单 LLM token 的耗时比值。联合代价无需额外 `All-to-All` 通信，实现简单；但当同一批次中单条超长视频的 ViT 开销远大于常规文本微批时，仍需结合双阶段 `All-to-All` 重排才能把单条大视频的视觉计算分摊到多张 DP 卡上。

---

## 5. 工程选型与线上排障清单

### 5.1 按业务形态的数据面组合选型

并非所有 RL 任务都需要一步到位引入全套 RDMA 分布式存储和双阶段 `All-to-All` 重排。按当前负载形态，建议分三档演进：

| 任务形态 | 推荐张量表示与打包 | 推荐 Rollout → Train 传输 | 多模态与平衡关键项 |
| :--- | :--- | :--- | :--- |
| **中小规模纯文本 RL**（$\le 32$ 卡、响应 $\le 4\text{K}$） | Flat 1D `rmpad` 或 Megatron `THD` + `use_dynamic_bsz=True` | `verl` `DataProtoFuture` / 共享内存队列（单机无跨网压力） | 开启 `same_micro_num_in_dp=True` 与全局 token-mean Loss 归一 |
| **大规模长思维链 / Agentic RL**（百卡至千卡、16K–128K） | PyTorch Jagged `NestedTensor` 贯穿传输与 `TensorDict`；引擎边界零拷贝解包 `rmpad` / `THD`（高频重复前缀场景升级 Prefix-Tree Packing） | `TransferQueue`（`Mooncake` RDMA / `RayRDT`）+ 控数分离元数据预分片（`shard_meta_for_dp`）+ DP Leader 拉取后组内 NCCL 广播 | 叠加 CP 本地先算 `log_probs`、FLOPs 二次项负载建模（`calculate_workload`）与 PP 首尾轻微批重排 |
| **多模态 RL（图像 / 音频 / 视频）** | 文本走 Jagged NJT / `THD`；视觉/音频走 Ragged `[total_patches, d_p]` + `grid_thw` + M-RoPE + 单哨兵延迟展开 | 强制 `TransferQueue` / 对象缓存 1:G 内容寻址 + 编码字节（JPEG/MP4/FLAC）延迟解码；**严禁 Rollout 回传原始像素** | Unfrozen ViT 必走延迟解码 + 双阶段 `All-to-All` Encoder Balance；Frozen ViT 共卡多轮复用时评估本地 BF16 特征缓存 |

### 5.2 五类高频故障快速排查清单

1. **开启 `use_dynamic_bsz` 后训练随机挂死（NCCL Watchdog Timeout）**：优先核查 `same_micro_num_in_dp=True` 是否在所有角色（Actor、Ref、Critic）全部生效，以及是否在 `num_micro_batches` 递增可行性循环里跨 DP 做了 `AllReduce(MIN)`；若用 Megatron MoE HybridEP，检查是否漏配 `moe_hybridep_prepad_packed_inputs: true` 或 `global_forward_pad_seqlen`。
2. **启用 Sequence Packing 后仍偶发单步 OOM**：检查是否把 `ceildiv(total_seqlen, max_token_len)` 当成最终微批数而未校验不可拆分样本的硬上限溢出；若启用了 `pad_to_length` 或 `TP × CP × 2` Zigzag 对齐，确认 `sequence_length_alignment` 已在分箱阶段计入成本，而非事后原地扩长撑破 `max_token_len`。
3. **Ray Driver CPU 飙升、内存持续增长或 `/dev/shm` 告警**：用内存分析排查 `non_tensor_batch` 是否混入了大型 `object`-dtype 数组或未去重的 `PIL.Image` / `pixel_values`；检查是否仍在 Driver 上执行 `DataProto.concat` / `repeat(G)` 而未切到 `TransferQueue` / `RemoteBatch`；若使用 `ROLL` `SimpleStorage`，核对 `num_data_storage_units` 防止单对象触碰 `msgpack` 4 GB 上限。
4. **多模态 Rollout 并发吞吐掉底、大量 HTTP 超时**：检查事件循环里是否存在同步图像/视频解码（`PIL` / `cv2` / `smart_resize`）阻塞协程，确认已下放到独立线程池（`run_in_executor`）或异步预处理进程池。
5. **多模态训练 GPU 利用率呈锯齿状、部分 DP 卡长时间空转**：打开 Profiler 对比各 DP rank 在 ViT 前反向与 LLM 前反向的耗时分布；若 LLM 齐平而 ViT 严重参差，说明仅按文本 token 均衡了负载，需切换至双阶段 `All-to-All` Encoder Data Balance 或引入联合代价权重。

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
