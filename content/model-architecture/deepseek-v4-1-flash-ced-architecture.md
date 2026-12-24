---
title: "DeepSeek-V4.1-Flash CED 架构拆解：因果编解码、非对称激活与前缀复用"
subtitle: "从 20 层 Causal Encoder 与 20 层 Decoder 的全局 KV 投影出发，拆解 8B/16B 非对称激活、SWA Bounded Replay 与推理部署权衡"
date: "2026-12-13"
updated: "2026-12-13"
category: "model-architecture"
keywords: ["CED", "KV Cache", "CSA2", "MoE", "前缀缓存"]
summary: "面向长输入、多轮追加的 Agent 负载，DeepSeek-V4.1-Flash 引入 Causal Encoder-Decoder（CED）架构，将 40 层主干拆分为 20 层因果编码器与 20 层解码器，使 Prefill 激活降至 8B、Decode 保持 16B。本文结合 arXiv:2609.19969、官方配置与 DeepInfer / vLLM / SGLang 源码，拆解 CED 的因果掩码设计、跨层全局 KV 投影、SWA Bounded Replay 机制、训练与推理系统权衡及最小数值验证实现。"
featured: false
---

在长周期 Agent 与代码库分析工作流中，模型的推理负载通常表现为「长输入、短输出、多轮工具调用追加」。即使在 [DeepSeek-V4 混合注意力机制拆解](#/post/deepseek-v4-csa-hca-hybrid-attention) 中讨论的共享 `K = V` 底座、CSA/HCA 与稀疏索引已经压低了单步长上下文注意力的二次复杂度，传统 Decoder-only 架构在这类负载下仍面临两处结构性成本：

1. **未命中缓存的 Prefill 仍须跑满全部层数**：工具调用每返回一段代码检索结果或终端日志，传统 Decoder-only 模型都需要把全部新增输入 token 逐层送过所有 Transformer Block（含注意力与 MoE 专家），即便输入侧绝大多数 token 只需要生成供后续解码读取的 KV Cache，并不直接产生输出 logits。
2. **层间独立的 KV 依赖链阻碍持久化压缩**：只要后半段各层仍依赖自身逐层演化出的隐状态 $H_l$ 来计算全局 KV，系统就无法在推理 Prefill 时提前退出，也难以将持久化缓存进一步压低到极少数共享源层。

DeepSeek-V4.1-Flash（arXiv:2609.19969，552B 主干参数 + 196B Engram 参数，支持 1M 上下文与原生多模态输入）在模型主干层面给出了一个直接的结构解法：**Causal Encoder-Decoder（CED）**。它将 40 层主干对半划分为 20 层因果编码器（Causal Encoder）与 20 层解码器（Decoder），令解码器的全局 KV 直接由编码器顶层隐状态投影产生，使模型在 Prefill 阶段每个 token 仅激活约 **8B** 参数，Decode 阶段激活约 **16B** 参数。

前篇 [DeepSeek-V4 混合注意力机制拆解](#/post/deepseek-v4-csa-hca-hybrid-attention) 已经详述了 V4 系列的 Shared K=V 底座、Partial RoPE 与输出逆旋转、Learnable Attention Sink、分组输出投影，以及 V4.1-Flash 的 CSA2 与 FP4 主 KV 基础字节账本（$890\text{ B/token}$）。本文聚焦 **CED 架构本身**，结合 `arXiv:2609.19969` 论文源码、`deepseek-ai/DeepSeek-V4.1-Flash` 官方配置与参考推理代码，以及 `DeepInfer`、`vLLM`、`SGLang` 主干源码，系统拆解 CED 的因果拓扑、非对称算力账本、与 CSA2/HSI/SWA Bounded Replay 的耦合、训练与 EPD 推理系统落地权衡，并给出可验证的最小 NumPy 参考实现。

## 1. CED 核心拓扑与严格因果性

### 1.1 40 层主干拆分与官方配置核验

核对 HuggingFace 官方仓库 `deepseek-ai/DeepSeek-V4.1-Flash`（`config.json` 与 `inference/config.json`），其语言主干与投机草稿模块的精确层分布如下：

- **40 层语言主干（`num_hidden_layers = 40`，0-based 编号 `0..39`）**：隐藏维度 $d = 5120$，注意力查询头数 $n_h = 64$，头维度 $c = 512$，低秩查询维度 $d_c = 1280$，分组输出投影 `o_groups = 8`、`o_lora_rank = 1024`，所有层均配备局部滑动窗口注意力（`sliding_window = 128`）与 DeepSeekMoE 层（`n_routed_experts = 384`、`num_experts_per_tok = 6`、`n_shared_experts = 1`、`moe_intermediate_size = 2304`，路由激活采用 `scoring_func = "sqrtsoftplus"` 与 `routed_scaling_factor = 1.5`，专家 SwiGLU 硬裁剪阈值 `swiglu_limit = 10.0`），残差流采用 4 路并行的 Single-Pass mHC（`hc_mult = 4`）。
- **Causal Encoder（前 20 层，Layer `0..19`）**：Layer `0..1` 为纯局部 SWA（`compress_ratio = 0`）；Layer `2..19` 为 18 层压缩率 $m = 2$ 的 CSA2，均分为 3 组各 6 层（每组 `1 Full + 5 Reuse`），全局 KV 与索引键源层为 `2, 8, 14`。两处 Engram 条件记忆模块（`engram_layer_ids = [1, 14]`，总表规模 196B 参数）**全部位于编码器内部**——在 `DeepInfer` 源码中显式要求 Engram 仅存在于 producer（编码器）侧，避免在编码器到解码器的边界压实阶段跨层搬运或重查 N-gram 哈希表。
- **Decoder（后 20 层，Layer `20..39`）**：全部 20 层使用压缩率 $m = 1$（序列无损）的 CSA2，均分为 5 组各 4 层。首组（Layer `20..23`）为 `1 Full + 3 Reuse`，其余 4 组（Layer `24..39`）为 `1 Reindex + 3 Reuse`；因此解码器唯一的全局 KV 源层是 Layer `20`（与编码器合集构成 `kv_source_layer_ids = [2, 8, 14, 20]`），索引源层全集为 `index_source_layer_ids = [2, 8, 14, 20, 24, 28, 32, 36]`，HSI 候选块池源层为 `candidate_source_layer_id = 20`（`2048` 块 × 每块 `8` 位置 = $16{,}384$ 候选位置）。
- **`compress_ratios` 43 项的准确含义**：配置中 `compress_ratios` 数组长度为 43（`[0, 0, 2×18, 1×20, 0×3]`），前 40 项对应语言主干，末尾 3 个 `0` 对应 3 层 DSpark 投机草稿层（`num_nextn_predict_layers = 3`，纯 128 窗口 SWA，`dspark_block_size = 5`，读取主干 `dspark_target_layer_ids = [37, 38, 39]` 的注意力输入隐状态）。

> [!NOTE] `DeepSeek-V4.1-Flash` 与 `DeepSeek-V4.1-Flash-1017` 的配置核对
> 逐字节比对 `deepseek-ai/DeepSeek-V4.1-Flash` 与 `deepseek-ai/DeepSeek-V4.1-Flash-1017` 的 `config.json` 与 `inference/model.py`，两者模型结构与全部超参数完全一致。`1017` 是面向后训练权重的小版本迭代，提升了推理、代码与多模态 Agent 评测得分并缩短了平均输出长度。

### 1.2 为何编码器必须保持严格因果掩码

传统 T5 / BART 风格的双向编码器（Bidirectional Encoder）和 PrefixLM 都不适配多轮 Agent 推理服务：

- **双向编码器破坏流式前缀复用**：在双向注意力下，第 $i$ 个 token 的编码表示依赖序列中所有位于其后的 token $j > i$。只要多轮对话追加一轮新的工具返回，历史前缀中所有 token 的编码器隐状态和 KV Cache 就会失效，必须从第 0 个 token 起全量重算。
- **PrefixLM 仍存在轮次边界重算**：PrefixLM 对当前 prompt 内部使用双向掩码、对生成部分使用因果掩码。首轮虽然可以处理整段输入，但到了第二轮，前一轮的回复连同新追加的用户消息成为新的双向前缀，掩码形态改变仍会导致旧前缀缓存无法直接复用。

CED 的核心约束在于**编码器全程执行严格的因果下三角掩码**。在任意位置 $t$，编码器各层（Layer `0..19`）的隐状态、压缩全局 KV、局部 SWA 状态以及顶层输出 $\mathbf{H}_{L/2}^{(t)}$ 都只依赖位置 $0 \dots t$ 的历史 token。这带来两项直接收益：

1. **多轮追加的原生前缀缓存兼容性**：第 $k$ 轮新增的 token 只需从已有前缀末尾接续编码，已落盘的编码器与解码器全局 KV 保持数学有效，无需重算任何历史前缀。
2. **统一的自回归语义**：整个 40 层网络对外呈现与标准 Decoder-only 完全一致的因果语言模型接口，可直接复用现有的预训练打包、采样、KV 分页调度与多轮会话模板。

### 1.3 编码器顶层投影解码器全局 KV：一般式与 V4.1-Flash 收敛式

在 `arXiv:2609.19969` 第 2.2 节中，论文先给出了 CED 在一般意义上的全局 KV 定义：将前 $L/2$ 层作为因果编码器，对于后半段解码器中的任意层 $l > L/2$，其全局 KV 条目 $\mathbf{C}_l$ 与压缩门控打分 $\mathbf{Z}_l$ 不再从该层自身隐状态 $\mathbf{H}_l$ 计算，而是直接从编码器顶层（第 $L/2$ 层）隐状态 $\mathbf{H}_{L/2}$ 经层专属投影矩阵算出：

$$
\mathbf{C}_l = \mathbf{H}_{L/2} \mathbf{W}_l^{KV}, \qquad \mathbf{Z}_l = \mathbf{H}_{L/2} \mathbf{W}_l^{Z}, \qquad l > \frac{L}{2}
$$

当 CED 与 CSA2 结合落到 DeepSeek-V4.1-Flash 的具体 40 层结构时，实现进一步收敛（论文第 2.3.1 节与官方 `inference/model.py` 第 655–764 行）：

- 在整个 20 层解码器（0-based Layer `20..39`）中，**只有首层 Layer `20` 处于 CSA2 `Full` 模式**，其余 19 层（Layer `21..39`）均为 `Reindex` 或 `Reuse` 模式，不产生新的全局 KV。
- Layer `20` 的输入隐状态经过 `hc_pre` 与 `attn_norm` 后，本身就是编码器顶层（Layer `19` 输出）的隐状态 $\mathbf{H}_{20}$。
- 由于解码器采用无损压缩率 $m = 1$，Layer `20` 的 `Compressor` 省去了门控矩阵 $\mathbf{W}^{Z}$ 与 FP32 池化，仅做一次线性投影与归一化得到主 KV 潜向量，并同步投影出索引键 $\mathbf{K}_{20}^{I}$：

$$
\tilde{\mathbf{c}}_{20} = \mathrm{RMSNorm}\!\left(\mathbf{H}_{20}\mathbf{W}_{20}^{KV}\right) \in \mathbb{R}^{N \times 512}, \qquad \mathbf{K}_{20}^{I} = \mathrm{RoPE}\!\left(\mathrm{RMSNorm}\!\left(\tilde{\mathbf{c}}_{20}\mathbf{W}_{20}^{IK}\right)\right) \in \mathbb{R}^{N \times 128}
$$

随后 $\tilde{\mathbf{c}}_{20}$ 施加尾部 64 维 Partial RoPE 并量化为无全局缩放的 FP4（E2M1 + per-16 E4M3 scale）写入共享全局 KV Cache，$\mathbf{K}_{20}^{I}$ 量化为 MXFP4 写入共享索引键 Cache。Layer `20..39` 全部 20 个解码器层直接消费这份单一共享缓存。正因为解码器中不再有第二层需要独立投影全局 KV，V4.1-Flash 在实际前向中甚至无需向更深层传递跨层旁路张量 $\mathbf{H}_{20}$（`DeepInfer` 的 `yoco_shared_hidden_required` 在 `share-kv` 拓扑下会直接关闭跨层旁路拷贝）。

## 2. Prefill 与 Decode 的非对称执行路径与参数账本

### 2.1 为何出现 8B（Prefill）与 16B（Decode）非对称激活

CED 将全局 KV 的计算依赖截止在编码器顶层 $\mathbf{H}_{20}$，由此在推理的两个阶段构造出结构上完全不同的计算图：

![DeepSeek-V4.1-Flash CED 拓扑与 Prefill / Decode 非对称执行路径](./assets/deepseek-v4-1-flash-ced-asymmetric-flow.svg)

1. **Prefill 阶段（全量输入仅激活前 20 层，约 8B/token）**：
   - 给定长度为 $N$ 的未缓存输入序列，全部 $N$ 个 token 依次通过 20 层 Causal Encoder（Layer `0..19`），写出编码器 3 个源层（Layer `2, 8, 14`）的 $m = 2$ 全局 KV、索引键以及 20 层编码器 SWA 状态，得到顶层隐状态 $\mathbf{H}_{20} \in \mathbb{R}^{N \times 4 \times 5120}$。
   - 在编码器与解码器的交界处，Layer `20` 对**全部 $N$ 行** $\mathbf{H}_{20}$ 执行一次轻量的全局 KV 与索引键投影并写入共享缓存（对应 `vLLM` 中的 `write_batch_kv` 与 `SGLang` 中的 `write_tail_source_kv`）。
   - 进入解码器主体（Layer `20..39` 的查询投影、稀疏注意力、分组输出投影与 20 层 MoE）时，前 $N - n_{\mathrm{win}}$ 个 prompt token 既不产出新的全局 KV，也不产生首步预测 logits，因此**直接从解码器计算图中剔除**。系统仅把末尾 $n_{\mathrm{win}} = 128$ 个 token（含最后一个 prompt token）压实送入 Layer `20..39`，同步完成解码器局部 SWA 状态重建与首个输出 token 的 logits 采样。
   - 记模型总层数为 $L = 40$，当 $N \gg n_{\mathrm{win}}$ 时，Prefill 的主干计算复杂度从传统 Decoder-only 的 $\mathcal{O}(NL)$ 降至：
     $$
     \mathcal{O}\!\left(N \cdot \frac{L}{2} + n_{\mathrm{win}} \cdot \frac{L}{2}\right) \approx \mathcal{O}\!\left(\frac{NL}{2}\right)
     $$
2. **Decode 阶段（单步生成激活全部 40 层，约 16B/token）**：
   - 自回归解码每生成一个新 token $x_t$，该 token 必须**从 Layer `0` 到 Layer `39` 走完全程**：先经过 20 层 Causal Encoder 更新编码器各层 KV/SWA 缓存并产出该步的 $\mathbf{H}_{20}^{(t)}$，由 Layer `20` 追加该步的解码器全局 KV 条目 $\mathbf{C}_{20}^{(t)}$ 与索引键 $\mathbf{K}_{20}^{I,(t)}$，再经过 20 层 Decoder 与 LM Head 采样出 $x_{t+1}$。
   - 因此，Decode 阶段每个生成 token 均激活全部 40 层的注意力与 MoE 路由专家参数。

### 2.2 基于官方配置的精确参数与算力核算

根据 `deepseek-ai/DeepSeek-V4.1-Flash` 的 `config.json` 维度，可以精确核算出各段的静态参数与单 token 活跃参数量（按无偏置线性矩阵计，每层单专家 SwiGLU 参数为 $3 \times 5120 \times 2304 = 35.39\text{M}$，单层 MoE 含 384 路由专家 + 1 共享专家 + 路由器共 $13.63\text{B}$，每 token 激活 `6 + 1` 个专家约 $249.7\text{M}$；单层基础注意力含 `wq_a`/`wq_b`/`wkv`/`wo_a`/`wo_b` 与 Single-Pass mHC 投影共约 $129.0\text{M}$）：

| 模块范围 | 层数 | 总参数量 | 单 Token 活跃参数 | Prefill 阶段执行范围 | Decode 阶段执行范围 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| 词嵌入（`embed`） | — | $0.66\text{B}$ | $0.66\text{B}$ | 全量 $N$ token 查表 | 单步查表 |
| Causal Encoder（Layer `0..19`） | 20 | $275.1\text{B}$ | $7.58\text{B}$ | **全量 $N$ token 执行** | 每步执行 |
| Layer `20` 全局 KV + 索引键投影 | 边界 | $2.69\text{M}$ | $2.69\text{M}$ | **全量 $N$ token 执行** | 每步执行 |
| Decoder 主体（Layer `20..39`） | 20 | $275.1\text{B}$ | $7.58\text{B}$ | **仅尾段 $n_{\mathrm{win}}$（128）token** | 每步执行 |
| 输出头（`lm_head`） | — | $0.66\text{B}$ | $0.66\text{B}$ | 仅最后 1 个 prompt token | 每步执行 |
| **主干合计** | **40** | **$551.6\text{B}$（论文记 552B）** | **Prefill $\approx 8\text{B}$ / Decode $\approx 16\text{B}$** | 有效活跃 $7.58\text{B}$（含嵌入 $8.24\text{B}$） | 有效活跃 $15.15\text{B}$（含嵌入与头 $16.48\text{B}$） |
| 扩展：Engram 查表（Layer `1, 14`） | 2 处 | $196.6\text{B}$ | 按 N-gram 稀疏查表 | 仅编码器侧执行 | 仅编码器侧执行 |

从算力占比看，Layer `20` 对全序列 $N$ 个 token 执行全局 KV 与索引键投影（$\mathbf{W}_{20}^{KV} \in \mathbb{R}^{5120 \times 512}$ 与 $\mathbf{W}_{20}^{IK} \in \mathbb{R}^{512 \times 128}$）总共只有 **$2.69\text{M}$ 参数**，单 token 计算量仅为 $5.37\text{ MFLOPs}$，只占 20 层解码器单 token 活跃计算量（约 $15.15\text{ GFLOPs}$）的 **$0.036\%$**。CED 在交界处为解码器生成全序列无损全局 KV 的额外算力几乎可以忽略，因此长输入 Prefill 接近严格减半。

## 3. CED 与 CSA2、HSI 及 SWA Bounded Replay 的耦合

### 3.1 全局 KV 截断与局部 SWA 深度之间的张力

对比早期 YOCO（arXiv:2405.05254）把后半段 Cross-Decoder 完全做成无局部状态的纯交叉注意力，DeepSeek-V4.1-Flash 在 CED 的解码器侧保留了**每层独立的局部滑动窗口注意力（SWA，$n_{\mathrm{win}} = 128$）**——也就是说，Layer `20..39` 中每一层的 SWA KV 仍然从该层自身演化出的隐状态 $\mathbf{H}_l$ 计算，而不是共享编码器顶层的 $\mathbf{H}_{20}$。

这一取舍提升了模型在解码器侧的局部非线性深度与词法建模能力，但也带来了一个直接的工程障碍：**在 Prefill 阶段，解码器能否真正跳过前 $N - n_{\mathrm{win}}$ 个 token？**

由于第 $l$ 层在位置 $t$ 的 SWA 输出依赖第 $l - 1$ 层在位置 $[t - n_{\mathrm{win}} + 1,\, t]$ 的隐状态，局部感受野每向上走一层就会向前扩张 $n_{\mathrm{win}}$ 个位置。若要在 Prefill 末尾精确还原全部 20 层解码器的 SWA KV 状态，解码器至少需要重算最后 $(L/2) \times n_{\mathrm{win}} = 20 \times 128 = 2{,}560$ 个 prompt token。在多轮工具调用中，每轮新追加的后缀往往只有几百到上千 token，如果每轮都要把 2,560 个 token 跑满 20 层解码器，CED 省下的 Prefill 算力就会被大幅吞噬。

### 3.2 双侧 SWA Bounded Replay 与缓存解耦

论文第 2.2 节与第 3.2.2 节援引 PowerAttention（arXiv:2503.03588）的经验观察——多层堆叠 SWA 的实际有效感受野远小于理论上限 $(L/2) \cdot n_{\mathrm{win}}$——提出了 **SWA Bounded Replay**，在编码器与解码器两侧统一采用「仅重放最近 $n_{\mathrm{win}} = 128$ 个 token、并将 SWA 因果窗口截断到回放段内部」的近似恢复策略：

对于从位置 $s$ 开始的回放区间，查询位置 $i \ge s$ 仅关注如下截断窗口内的局部键：

$$
\mathcal{W}_{\mathrm{replay}}(i;\, s) = \left[\max(s,\, i - n_{\mathrm{win}} + 1),\; i\right]
$$

![双侧 SWA Bounded Replay 与 EPD 分离缓存生命周期](./assets/deepseek-v4-1-flash-ced-replay-and-epd.svg)

这套统一截断规则在系统两端各自解决了一项核心瓶颈：

1. **Decoder SWA Bounded Replay（每次 Prefill 执行，换取算力减半）**：
   - 在每次 Prefill 时，编码器跑完所有未缓存 token 并由 Layer `20` 写入全局 KV 后，解码器只取出 prompt 末尾 $n_{\mathrm{win}} = 128$ 个 token（生产引擎如 `DeepInfer` 会预留 6–12 个 token 的投机解码回溯余量，默认 `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS = 140`），按上式截断掩码运行 Layer `20..39`。
   - 重建出的解码器 SWA KV 仅用于紧随其后的 Decode 阶段，**永远不写入前缀缓存（既不进 SSD 也不进主机 DRAM）**。这样每轮多轮交互都不存在解码器 SWA 的持久化或精确 2,560-token 回算成本。
2. **Encoder SWA Bounded Replay（DRAM 缺失时兜底，换取 SSD 缓存缩至 1/8）**：
   - 在 DeepSeek-V4 的部署中，虽然只保留前缀与输出末尾两个检查点的未压缩 SWA KV，其体积仍占到持久化 SSD 缓存的近一半；且 SWA KV 的复用窗口集中在分钟级活跃会话内，与全局 KV 的 72 小时以上长尾复用特征严重错配。
   - V4.1-Flash 彻底取消了 SWA KV 的 SSD 持久化：3FS 分布式 SSD 仅存 4 个源层（Layer `2, 8, 14, 20`）的全局 KV（$890\text{ B/token}$，约为 V4-Flash $3{,}514\text{ B/token}$ 的 $1/4$）；编码器前 20 层的 SWA 状态（`state_size_to_disk` = $20 \times 134 \times 528\text{ B} = 1{,}415{,}040\text{ B} \approx 1.42\text{ MB/seq}$，其中 134 含 128 窗 + 6 个 128 边界对齐余量，528 B 为 MXFP8 SWA 格式）改放在各推理机 10% 主机 DRAM 构成的短 TTL 内存池中。
   - 当请求命中 3FS 的全局 KV 但主机 DRAM 中的编码器 SWA 已过期时，引擎仅将命中前缀的最后 $n_{\mathrm{win}} = 128$ 个 token 与新增后缀拼接送入编码器——回放段只重建编码器 SWA，**不重算也不覆盖已缓存的全局 KV**。由于不再把任何 SWA 写入 SSD，叠加全局 KV 自身的 $4\times$ 压缩，V4.1-Flash 的持久化缓存体积合计降至 V4-Flash 的约 **$1/8$**。

### 3.3 CED 拓扑下的 CSA2 与 HSI 协同

在 40 层网络中，CED 与 CSA2、HSI 围绕同一组约束协同工作：

- **编码器侧用 $m = 2$，解码器侧退回 $m = 1$**：编码器包含 3 个全局 KV 源层（`2, 8, 14`），采用 $m = 2$ 序列压缩可将编码器全局 KV 减半（$3 \times 356 / 2 = 534\text{ B/tok}$）；而解码器因 CED 已将 20 层收敛为 Layer `20` 单一源层，不再需要沿序列维度做压缩，直接保留 $m = 1$ 无损全局 KV（$356\text{ B/tok}$），把总全局 KV 稳定在 $890\text{ B/tok}$ 的同时避免深层语义压缩失真。
- **HSI 仅部署在解码器侧**：编码器每 6 层才出现一次 `Full` 索引，无需额外层级过滤；解码器有 4 个共享同一份 Layer `20` 索引键的 `Reindex` 层（Layer `24, 28, 32, 36`），由 `candidate_source_layer_id = 20` 在一次全范围打分中按每 8 个位置取最大值筛出 Top-2,048 块构成常量 $16{,}384$ 候选池，使 4 个后续 `Reindex` 层的索引复杂度从 $\mathcal{O}(L)$ 变为 $\mathcal{O}(1)$。论文图 2 实测显示，上下文从 4K 扩至 1M（$256\times$）时，V4.1-Flash 单步 Decode FLOPs 仅增加约 $25\%$。

## 4. 训练机制、实证表现与架构权衡

### 4.1 预训练数据流、跨流水线共享与后训练适配

推理阶段 CED 的非对称执行，并不意味着训练阶段跳过解码器：

- **预训练自回归全链路与梯度汇聚**：DeepSeek-V4.1-Flash 在 45T 多模态语料上预训练（固定 batch size 100.6M tokens，采用样本级注意力掩码，在 64K 长度上从头以稀疏模式起步，34T tokens 时扩至 1M，无需稠密热身）。在预训练的前向与反向传播中，每个 token 均需经过完整的 40 层（Encoder + Decoder）计算 next-token prediction 损失；反向传播时，来自解码器全部 20 层全局注意力的梯度都会通过 Layer `20` 的 $\mathbf{W}_{20}^{KV}$ 与 $\mathbf{W}_{20}^{IK}$ 汇聚回编码器顶层隐状态 $\mathbf{H}_{20}$。
- **跨 Pipeline Stage 的共享状态基础设施**：在大规模流水线并行（PP）训练下，共享同一份全局 KV 或索引的源层与消费层经常跨越不同的 PP Stage（例如编码器 6 层一组、解码器 20 层共享 Layer `20`）。论文第 3.1.2 节为此构建了三项训练运行时机制：**Shadow Indexer**（在消费 Stage 放置可执行副本、由源 Stage 逻辑持有参数并聚合梯度）、**Pipeline Payload 扩展**（将跨 Stage 共享的 KV/索引状态随现有 P2P 通信按 CP 切分传递）以及 **Micro-batch 级共享状态生命周期管理**（追踪并发 micro-batch 并在最后一个消费层反向完成后及时释放）。
- **后训练的训推一致模拟**：HSI 的 16K 候选池限制与 SWA Bounded Replay 的窗口截断均存在与全范围精确注意力的微小分布差异。DeepSeek-V4.1-Flash 在后训练阶段（标准 SFT → 异步 RL → 40+ 异构教师全词表 OPD）中显式开启了 **train-aware HSI** 与 **Decoder SWA Bounded Replay 模拟**，让模型权重主动适应截断后的局部状态分布。

### 4.2 论文实证数据与固有边界

核对 `arXiv:2609.19969` Table 1（Base 模型统一内部框架评测）与 Table 3（Max 推理模式评测），V4.1-Flash 在压低 Prefill 激活与持久化缓存的同时，基座指标接近 V4-Pro，并在多项 Agent 评测上超过前代：

| 评测维度 / 基准 | DeepSeek-V4-Flash | DeepSeek-V4-Pro | DeepSeek-V4.1-Flash |
| :--- | :---: | :---: | :---: |
| 主干参数 / 活跃参数 | 284B / 13B | 1.6T / 49B | **552B / 8B (P) · 16B (D)** |
| 全局 KV（HBM）/ 相对 V4-Flash 持久化 | $3{,}514\text{ B/tok}$ / $1\times$ | $5{,}031\text{ B/tok}$ / — | **$890\text{ B/tok}$ / $\approx 1/8\times$** |
| **Base** · MMLU-Pro (5-shot EM) | 68.3 | 73.5 | **74.1** |
| **Base** · HumanEval (0-shot Pass@1) | 69.5 | 76.8 | **79.4** |
| **Base** · GSM8K (8-shot EM) | 90.8 | 92.6 | **93.0** |
| **Base** · LongBench-V2 (1-shot EM) | 44.7 | **51.5** | 45.2 |
| **Instruct** · Codeforces Rating | 3289 | 3348 | **3471** |
| **Instruct** · DeepSWE v1.1 (Resolved) | 54.4 | 62.7 | **74.2**（1017 版 `77.0`） |
| **Instruct** · Terminal-Bench 2.1 (Pass@1) | 82.7 | 87.9 | **90.6** |

同时，需要客观区分实证证据的边界与 CED 架构引入的固有约束：

1. **论文未公开隔离 CED 的对照消融表**：`arXiv:2609.19969` 在文本中报告了 CED 与 SWA Bounded Replay「带来可忽略的质量损失」，但未单独放出「同参数量、同数据量的 CED vs Decoder-only」或「截断回放 vs 精确 2,560-token 回放」的独立数值消融表；上表中的最终提升同时包含了 45T 更高质量多模态预训练语料、Engram 与规模化 RL 合成环境的贡献。
2. **输出主导负载下收益被稀释**：CED 的 8B 激活优势集中在 Prefill 阶段。当请求进入极长思维链推理（例如短问题配数万 token 的连续 Decode 输出）时，总计算量由 16B 激活的 Decode 阶段主导，CED 相对等参 16B Decoder-only 的算力折扣会收窄，此时成本优化主要来自 FP4 全局 KV 压缩、HSI 与 DSpark 投机解码。
3. **多轮编辑与近似恢复边界**：在标准追加式多轮对话中，上一轮助手生成的每个 token 在 Decode 阶段本就走完了全部 40 层，其编码器与解码器全局 KV 已自然落盘可供下一轮复用；但如果中间历史被外部 Agent 框架做过截断、摘要或改写，变动点之后的文本仍须重新经编码器 Prefill。此外，论文第 6 节也明确指出，极端长上下文与缓存恢复边界上的 CSA2 漏选及 SWA Bounded Replay 近似误差，仍属于持续压测的鲁棒性边界。

## 5. 推理系统落地与上游开源生态核验

### 5.1 EPD 分离部署、并行策略与 Prefill 节点权重边界

对照 DeepSeek 开源推理引擎 `deepseek-ai/DeepInfer` 的部署技术问答（`doc/inference_deployment_qa.md`），CED 对大规模线上服务物理拓扑的影响集中在三个方面：

- **三段式 EPD（Vision Encoder–Prefill–Decode）分离**：视觉编码节点（E）按单 GPU 部署；Prefill 节点（P）部署在普通 8 卡机上，采用尽可能小的并行组 **`EP2–8 / DP2–8`**（Prefill 单步批量大，小 EP 减少 NVLink 通信并改善专家均衡，实测 `moe_lb` 为 `1.045–1.074`）；Decode 节点（D）部署在 64–128 卡超节点上，采用 **`EP64–128 / DP64–128`（Wide-EP）** 降低每步 MoE 专家权重 HBM 搬运压力。线上实际运行的 P 与 D 卡数比例约为 **1:1**，由于全局 KV 已被压到 $890\text{ B/tok}$，跨数据中心部署 P 与 D 所需的互连带宽预算可控制在每 8 GPU 约 400 Gbps。
- **两级存储解耦消除路由亲和冲突**：主块 KV（全局 KV + 索引键）统一存放在独立 3FS 分布式 SSD 集群（10+2 纠删码，约 100 PiB 规模，Agent 流量 TTL 72 小时、对话流量 7 天），任意 P 节点均可命中任意前缀，避免前缀亲和与负载均衡冲突；编码器前 20 层 SWA 留在产生它的机器主机 DRAM（10% 内存池，短 TTL），跨机命中经 400G VLAN 回拉，缺失则自动退化为 128-token Encoder SWA Bounded Replay。
- **Prefill 节点是否只加载 20 层 Encoder 权重？**：这是一个常见的架构误解。根据 `DeepInfer`、`vLLM` 与 `SGLang` 的实际代码，**当前生产部署中的 Prefill 节点仍然加载全部 40 层权重**。原因在于，Prefill 节点在写完 Layer `20` 全序列全局 KV 后，需要就地用末尾 $n_{\mathrm{win}}$（128 或 140）个 token 跑完 Layer `20..39` 完成 Decoder SWA Bounded Replay 并采样出首 token，再将全局 KV 与 SWA 状态一并传给 Decode 节点。理论上虽然可以把最后 128 个 token 的编码器顶层隐状态 $\mathbf{H}_{20}$ 传给 Decode 节点以让 Prefill 仅加载前 20 层权重，但那样会把 128-token 的突发 Prefill 计算注入延迟敏感的 Wide-EP Decode 批次，反而恶化 TBT 与首字延迟。

### 5.2 主流开源框架核验对照（2026-12-13）

核验截至 2026 年 12 月 13 日各上游仓库最新主干，整理 DeepSeek-V4.1-Flash CED 与 Decoder SWA Bounded Replay 的支持现状如下：

| 仓库与核验 Commit | 关键路径 / 模块 | CED 与 Bounded Replay 落地现状 |
| :--- | :--- | :--- |
| **`deepseek-ai/DeepSeek-V4.1-Flash`** (`314113f8`) | `inference/model.py`、`config.json` | 完整参考实现，包含 CSA2 三模式、HSI 16K 候选块、FP4 主 KV、Single-Pass mHC、Engram 与 DSpark；前向直接跑满 40 层，未做 Prefill 尾段截断 |
| **`deepseek-ai/DeepInfer`** (`main` @ `5393484725`) | `input_metadata/yoco.py`、`models/v4_modules/yoco.py`、`examples/yoco/` | DeepSeek 官方生产引擎；以 `n_prefill_layer < num_hidden_layers` 启用 CED 截断，支持 `mask` 与 `compact` 双模式、默认 `KEEP_TOKENS = 140`（128 窗 + 回溯余量）、CP > 1 下的「先 compact 再 zigzag CP」边界重分布与 L1/L2 等价校验 |
| **`vllm-project/vllm`** (`main` @ `267e91ff61`) | `vllm/models/deepseek_v41/decoder_replay_layers.py`、`nvidia/pipeline.py`、`transformers_utils/configs/deepseek_v41.py` | 原生支持 V4.1-Flash；`DecoderReplayLayers` 先在全批上执行 `write_batch_kv` 写 Layer `20` 全局 KV，再切换独立 `ReplayBatch`（支持独立 CUDA Graph `decoder_replay_cudagraph.py`）仅对尾窗跑解码层；`PipelineRelay` 处理跨 PP 阶段共享 KV/TopK/候选块中继 |
| **`sgl-project/sglang`** (`main` @ `4a2dd7dff5`) | `srt/models/deepseek_v4_replay_tail.py`、`deepseek_common/decoder_swa_bounded_replay.py`、`srt/configs/deepseek_v41.py` | 原生支持 V4.1-Flash；通过 `bcg_deepseek_v4_write_tail_source_kv` 在可中断 Prefill CUDA Graph 中先写源层全局 KV，再切入 `late_layer_tail` 行桶图执行解码尾窗，并在 DP 注意力下同步跨 rank 尾行数 |
| **`huggingface/transformers`** (`main` @ `70d0fc7446`) | `src/transformers/models/deepseek_v4/` | 主干目前仅有 `deepseek_v4`（`compress_ratios` 仅接受 `0/4/128`），**尚未合入 `deepseek_v41` / `DeepseekV41ForCausalLM` 原生建模代码**；因此 vLLM 与 SGLang 当前均内置了自定义 `DeepseekV41Config` 扁平化配置适配层 |

## 6. 与前序跨层 KV 与编解码架构的横向对照

下表与拓扑图将 DeepSeek-V4.1-Flash 的 CED 与标准 Encoder-Decoder（T5/BART）、PrefixLM、CLA（arXiv:2405.12981）及 YOCO（arXiv:2405.05254）逐项对照：

![标准 Encoder-Decoder、CLA、YOCO 与 DeepSeek-V4.1-Flash CED 架构拓扑对照](./assets/deepseek-v4-1-flash-ced-vs-prior-arch.svg)

| 对比维度 | 标准 Enc-Dec（T5 / BART） | PrefixLM | CLA（arXiv:2405.12981） | YOCO（arXiv:2405.05254） | DeepSeek-V4.1-Flash CED |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 编码 / 前半段掩码 | 双向全注意 | 前缀双向、生成因果 | 全程因果 | 全程因果（RetNet / SWA） | 全程因果（SWA + CSA2 $m=2$） |
| 多轮前缀缓存复用 | 不支持（追加即全失效） | 轮次边界掩码变化致失效 | 原生支持 | 原生支持 | 原生支持（含 3FS SSD 长期复用） |
| 跨层 KV 共享粒度 | 解码器交叉注意读编码终态；自注意各层独立 | 各层独立 | 相邻 2–3 层局部组共享 | 后半段全部层共享单一全局 KV | 编码器 6 层一组（3 源层）；解码器 20 层全共享 L20 单一源层 |
| Prefill 提前退出 / 跳过 | 仅跑编码器（输入不进解码器） | 须跑满全部 $L$ 层 | 须跑满全部 $L$ 层（KV 依赖链贯通顶层） | 严格提前退出（后半段无局部状态） | 编码器跑全序列 + L20 写全局 KV + 解码器仅回放尾 128 窗 |
| 解码器局部状态深度 | 每层独立因果自注意 | 每层独立因果自注意 | 每层独立 Q，组内共享 KV | 后半段无 SWA / 无局部状态 | 后半段保留每层独立 SWA（$n_{\mathrm{win}} = 128$），由 Bounded Replay 近似恢复 |
| 稀疏检索与长文缩放 | 稠密 $\mathcal{O}(N^2)$ | 稠密 $\mathcal{O}(N^2)$ | 稠密，缩显存不缩 Prefill 算力 | 线性自解码 + 稠密交叉注意 | 编码 CSA2 ($m=2$) + 解码 CSA2 ($m=1$) + HSI 16K 常量候选池 + FP4 主 KV |

对照表清晰标出了 CED 相对 YOCO 的两步关键演进：第一，编码器不再局限于 $\mathcal{O}(1)$ 状态的线性/纯滑窗结构，而是引入了带稀疏全局检索的 CSA2（$m=2$）与 Engram，提高前半段长程表示能力；第二，解码器保留了逐层独立的局部 SWA 状态以增强生成端建模深度，再用 SWA Bounded Replay 把解码器 Prefill 从理论精确的 $2{,}560$ token 压回常量 $128$ token，在不明显损伤质量的前提下拿回接近一半的 Prefill 算力节省。

## 7. 最小可验证 NumPy 参考实现与数值不变量

下面的独立 NumPy 脚本实现了一个缩微版 DeepSeek-V4.1-Flash CED（2 层 Causal Encoder：L0 纯 SWA + L1 CSA2 `Full` $m=2$；2 层 Decoder：L2 CSA2 `Full` $m=1$ 含 HSI 块级候选池 + L3 CSA2 `Reindex`，局部窗口 $n_{\mathrm{win}} = 4$），显式演示 CED Prefill 跳过、Decode 全链路执行与多轮双侧 SWA Bounded Replay，并内置五项数值不变量断言：

1. **严格因果隔离**：扰动未来位置 `[cut+1:]` 后，前缀的编码器顶层隐状态 $\mathbf{H}_{L/2}$、Layer `20` 投影出的解码器全局 KV 以及解码器输出变化严格为 `0.0`。
2. **全序列前向与「Prefill + 逐 Token 增量 Decode」严格等价**：无截断基准下，Prefill 后逐 token 增量解码与全序列一次前向的最大绝对误差 $< 10^{-5}$。
3. **精确解码回放视界验证**：当 `dec_replay_window = n_dec * window_size`（精确 SWA 跨层依赖上限）时，解码器跳过前段 token 执行，同时在最后一个 prompt token 及全部后续 Decode 步骤上与全序列前向保持 $< 10^{-5}$ 等价。
4. **Decoder SWA Bounded Replay 性质**：当 `dec_replay_window = window_size` 时，解码器在 Prefill 阶段仅执行末尾 `window_size` 个 token（跳过前 $75\%$ 的 prompt token），同时全部 $N$ 个 prompt token 写入的共享全局 KV 与全量前向**逐位一致**（最大差为 `0.0`）。
5. **多轮前缀复用与 Encoder SWA Bounded Replay**：第二轮命中第一轮前缀缓存时，与从头拼接执行同边界回放的末位输出误差 $< 10^{-5}$；模拟主机 DRAM 中编码器 SWA 丢失后触发 Encoder SWA Bounded Replay，仅重建编码器 SWA，已缓存的前缀全局 KV 保持逐位不被覆盖。

```python title="deepseek_v41_ced_reference.py"
from typing import List, Optional, Tuple

import numpy as np


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x_f32 = x.astype(np.float32)
    inv = 1.0 / np.sqrt(np.mean(x_f32 * x_f32, axis=-1, keepdims=True) + eps)
    return x_f32 * inv * weight.astype(np.float32)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    safe_m = np.where(np.isfinite(m), m, 0.0)
    e = np.where(np.isfinite(x), np.exp(x - safe_m), 0.0)
    d = np.sum(e, axis=axis, keepdims=True)
    return np.where(d > 0.0, e / np.maximum(d, 1e-30), 0.0)


def rope_tables(positions: np.ndarray, rope_dim: int, theta: float) -> Tuple[np.ndarray, np.ndarray]:
    inv_freq = 1.0 / (theta ** (np.arange(0, rope_dim, 2, dtype=np.float32) / rope_dim))
    ang = positions.astype(np.float32)[..., None] * inv_freq
    return np.cos(ang), np.sin(ang)


def apply_partial_rope(
    x: np.ndarray, cos: np.ndarray, sin: np.ndarray, inverse: bool = False
) -> np.ndarray:
    rd = cos.shape[-1] * 2
    head, tail = x[..., :-rd], x[..., -rd:]
    even, odd = tail[..., 0::2], tail[..., 1::2]
    s = -sin if inverse else sin
    out_tail = np.empty_like(tail)
    out_tail[..., 0::2] = even * cos - odd * s
    out_tail[..., 1::2] = even * s + odd * cos
    return np.concatenate([head, out_tail], axis=-1)


def select_hsi_candidates(
    scores: np.ndarray, vis_lens: np.ndarray, topk_blocks: int, block_size: int
) -> np.ndarray:
    """Blockwise max-pooling candidate filter matching DeepSeek-V4.1-Flash HSI."""
    width = scores.shape[-1]
    pad = (-width) % block_size
    padded = np.pad(scores, ((0, 0), (0, pad)), constant_values=-np.inf) if pad else scores
    blk_scores = padded.reshape(scores.shape[0], -1, block_size).max(axis=-1)
    n_blk = blk_scores.shape[-1]
    last_blk = np.maximum((vis_lens - 1) // block_size, 0)
    for t in range(scores.shape[0]):
        if vis_lens[t] > 0:
            blk_scores[t, last_blk[t]] = np.inf
    keep = np.zeros((scores.shape[0], n_blk), dtype=bool)
    k = min(topk_blocks, n_blk)
    for t in range(scores.shape[0]):
        order = np.argsort(-blk_scores[t], kind="stable")[:k]
        valid = blk_scores[t, order] > -np.inf
        keep[t, order[valid]] = True
    return np.repeat(keep, block_size, axis=-1)[:, :width]


class CSA2Layer:
    """Minimal Shared-K=V CSA2 block supporting SWA, Full(m=2/1), Reindex, and Reuse."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim: int,
        rope_dim: int,
        window_size: int,
        compress_ratio: int,
        is_kv_source: bool,
        is_index_source: bool,
        is_cand_source: bool = False,
        uses_cand: bool = False,
        idx_heads: int = 4,
        idx_dim: int = 16,
        idx_topk: int = 4,
        cand_blocks: int = 2,
        cand_block_size: int = 4,
        seed: int = 0,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.rope_dim = rope_dim
        self.window_size = window_size
        self.ratio = compress_ratio
        self.is_kv_source = is_kv_source
        self.is_index_source = is_index_source
        self.is_cand_source = is_cand_source
        self.uses_cand = uses_cand
        self.idx_heads = idx_heads
        self.idx_dim = idx_dim
        self.idx_topk = idx_topk
        self.cand_blocks = cand_blocks
        self.cand_block_size = cand_block_size
        self.scale = head_dim ** -0.5
        self.rope_theta = 160000.0 if compress_ratio > 0 else 10000.0

        s = d_model ** -0.5
        self.in_norm_w = np.ones((d_model,), dtype=np.float32)
        self.ffn_norm_w = np.ones((d_model,), dtype=np.float32)
        self.wq = rng.normal(0.0, s, (d_model, n_heads * head_dim)).astype(np.float32)
        self.wkv_swa = rng.normal(0.0, s, (d_model, head_dim)).astype(np.float32)
        self.kv_swa_norm_w = np.ones((head_dim,), dtype=np.float32)
        self.wo = rng.normal(0.0, (n_heads * head_dim) ** -0.5, (n_heads * head_dim, d_model)).astype(np.float32)
        self.attn_sink = rng.normal(-0.5, 0.1, (n_heads,)).astype(np.float32)

        self.w_up = rng.normal(0.0, s, (d_model, d_model * 2)).astype(np.float32)
        self.w_down = rng.normal(0.0, (d_model * 2) ** -0.5, (d_model * 2, d_model)).astype(np.float32)

        if is_kv_source:
            self.wkv_comp = rng.normal(0.0, s, (d_model, head_dim)).astype(np.float32)
            self.comp_norm_w = np.ones((head_dim,), dtype=np.float32)
            self.wgate_comp = (
                rng.normal(0.0, s, (d_model, head_dim)).astype(np.float32) if compress_ratio > 1 else None
            )
            self.wk_idx = rng.normal(0.0, head_dim ** -0.5, (head_dim, idx_dim)).astype(np.float32)
            self.k_idx_norm_w = np.ones((idx_dim,), dtype=np.float32)
        if is_index_source:
            self.wq_idx = rng.normal(0.0, s, (d_model, idx_heads * idx_dim)).astype(np.float32)
            self.wi_w = rng.normal(0.0, s, (d_model, idx_heads)).astype(np.float32)

    def project_global_kv(
        self, h_raw: np.ndarray, positions: np.ndarray, comp_tail: Optional[dict]
    ) -> Tuple[np.ndarray, np.ndarray, Optional[dict]]:
        """Project global KV and indexer K from h_raw (ratio=1 uses plain linear + RMSNorm)."""
        x = rms_norm(h_raw, self.in_norm_w)
        r = self.ratio
        if r == 1:
            latent = rms_norm(x @ self.wkv_comp, self.comp_norm_w)
            starts = positions
            new_tail = None
        else:
            kv = x @ self.wkv_comp
            gate = x @ self.wgate_comp
            if comp_tail is not None and comp_tail["kv"].shape[0] > 0:
                kv = np.concatenate([comp_tail["kv"], kv], axis=0)
                gate = np.concatenate([comp_tail["gate"], gate], axis=0)
                pos_all = np.concatenate([comp_tail["pos"], positions], axis=0)
            else:
                pos_all = positions
            n_blk = kv.shape[0] // r
            cut = n_blk * r
            if n_blk > 0:
                kv_b = kv[:cut].reshape(n_blk, r, self.head_dim)
                g_b = gate[:cut].reshape(n_blk, r, self.head_dim)
                pooled = np.sum(softmax(g_b, axis=1) * kv_b, axis=1)
                latent = rms_norm(pooled, self.comp_norm_w)
                starts = pos_all[:cut:r]
            else:
                latent = np.zeros((0, self.head_dim), dtype=np.float32)
                starts = np.zeros((0,), dtype=np.int64)
            new_tail = {"kv": kv[cut:], "gate": gate[cut:], "pos": pos_all[cut:]}

        if latent.shape[0] == 0:
            return (
                np.zeros((0, self.head_dim), dtype=np.float32),
                np.zeros((0, self.idx_dim), dtype=np.float32),
                new_tail,
            )
        cos_k, sin_k = rope_tables(starts, self.rope_dim, self.rope_theta)
        idx_k = rms_norm(latent @ self.wk_idx, self.k_idx_norm_w)
        idx_k = apply_partial_rope(idx_k, cos_k, sin_k, inverse=False)
        main_kv = apply_partial_rope(latent, cos_k, sin_k, inverse=False)
        return main_kv, idx_k, new_tail

    def forward(
        self,
        h: np.ndarray,
        positions: np.ndarray,
        swa_cache: Optional[np.ndarray],
        swa_pos: Optional[np.ndarray],
        shared: dict,
        swa_min_pos: int = 0,
        write_global_kv: bool = True,
        comp_tail: Optional[dict] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[dict]]:
        """Run one block on tokens at `positions`; `swa_min_pos` enforces Bounded Replay truncation."""
        x = rms_norm(h, self.in_norm_w)
        n_q = x.shape[0]
        cos_q, sin_q = rope_tables(positions, self.rope_dim, self.rope_theta)

        q = (x @ self.wq).reshape(n_q, self.n_heads, self.head_dim)
        q = apply_partial_rope(q, cos_q[:, None, :], sin_q[:, None, :], inverse=False)

        kv_new = rms_norm(x @ self.wkv_swa, self.kv_swa_norm_w)
        kv_new = apply_partial_rope(kv_new, cos_q, sin_q, inverse=False)
        if swa_cache is not None and swa_cache.shape[0] > 0:
            kv_swa_all = np.concatenate([swa_cache, kv_new], axis=0)
            pos_swa_all = np.concatenate([swa_pos, positions], axis=0)
        else:
            kv_swa_all, pos_swa_all = kv_new, positions

        lo = np.maximum(swa_min_pos, positions - self.window_size + 1)[:, None]
        swa_valid = (pos_swa_all[None, :] <= positions[:, None]) & (pos_swa_all[None, :] >= lo)

        new_tail = comp_tail
        if self.ratio > 0:
            if self.is_kv_source and write_global_kv:
                new_kv, new_ik, new_tail = self.project_global_kv(h, positions, comp_tail)
                if shared["global_kv"] is None:
                    shared["global_kv"] = new_kv
                    shared["index_k"] = new_ik
                elif new_kv.shape[0] > 0:
                    shared["global_kv"] = np.concatenate([shared["global_kv"], new_kv], axis=0)
                    shared["index_k"] = np.concatenate([shared["index_k"], new_ik], axis=0)

            g_kv, g_ik = shared["global_kv"], shared["index_k"]
            n_g = g_kv.shape[0]
            vis_lens = (positions + 1) // self.ratio
            g_causal = np.arange(n_g)[None, :] < vis_lens[:, None]

            if self.is_index_source:
                qi = (x @ self.wq_idx).reshape(n_q, self.idx_heads, self.idx_dim)
                qi = apply_partial_rope(qi, cos_q[:, None, :], sin_q[:, None, :], inverse=False)
                wi = (x @ self.wi_w) * (self.idx_dim ** -0.5) * (self.idx_heads ** -0.5)
                raw = np.einsum("thd,sd->ths", qi, g_ik)
                idx_s = np.sum(np.maximum(raw, 0.0) * wi[:, :, None], axis=1)
                idx_s = np.where(g_causal, idx_s, -np.inf)

                if self.is_cand_source and n_g > 0:
                    shared["cand_mask"] = select_hsi_candidates(
                        idx_s, vis_lens, self.cand_blocks, self.cand_block_size
                    )
                elif self.uses_cand and shared.get("cand_mask") is not None:
                    idx_s = np.where(shared["cand_mask"], idx_s, -np.inf)

                comp_valid = np.zeros_like(g_causal)
                for t in range(n_q):
                    n_vis = int(vis_lens[t])
                    if n_vis == 0:
                        continue
                    k_t = min(self.idx_topk, n_vis)
                    top = np.argsort(-idx_s[t], kind="stable")[:k_t]
                    top = top[np.isfinite(idx_s[t, top])]
                    comp_valid[t, top] = True
                shared["topk_mask"] = comp_valid
            else:
                comp_valid = shared["topk_mask"]

            kv_all = np.concatenate([kv_swa_all, g_kv], axis=0)
            valid_mask = np.concatenate([swa_valid, comp_valid], axis=1)
        else:
            kv_all, valid_mask = kv_swa_all, swa_valid

        logits = np.einsum("thd,sd->ths", q, kv_all) * self.scale
        logits = np.where(valid_mask[:, None, :], logits, -np.inf)
        sinks = np.broadcast_to(self.attn_sink[None, :, None], (n_q, self.n_heads, 1))
        probs = softmax(np.concatenate([logits, sinks], axis=-1), axis=-1)[..., :-1]

        out_h = np.einsum("ths,sd->thd", probs, kv_all)
        out_h = apply_partial_rope(out_h, cos_q[:, None, :], sin_q[:, None, :], inverse=True)
        h = h + out_h.reshape(n_q, -1) @ self.wo

        u = rms_norm(h, self.ffn_norm_w) @ self.w_up
        h = h + (u * (1.0 / (1.0 + np.exp(-u)))) @ self.w_down

        keep_n = min(kv_swa_all.shape[0], self.window_size)
        return h, kv_swa_all[-keep_n:], pos_swa_all[-keep_n:], new_tail


class MiniCEDModel:
    """Miniature DeepSeek-V4.1-Flash CED (2 Causal Encoder + 2 Decoder layers)."""

    def __init__(self, d_model: int = 32, window_size: int = 4, seed: int = 7) -> None:
        self.d_model = d_model
        self.window_size = window_size
        self.n_enc = 2
        self.n_dec = 2
        self.enc_layers: List[CSA2Layer] = [
            CSA2Layer(d_model, 4, 16, 8, window_size, 0, False, False, seed=seed + 0),
            CSA2Layer(d_model, 4, 16, 8, window_size, 2, True, True, seed=seed + 1),
        ]
        self.dec_layers: List[CSA2Layer] = [
            CSA2Layer(
                d_model, 4, 16, 8, window_size, 1, True, True,
                is_cand_source=True, cand_blocks=2, cand_block_size=4, seed=seed + 2
            ),
            CSA2Layer(
                d_model, 4, 16, 8, window_size, 1, False, True,
                uses_cand=True, seed=seed + 3
            ),
        ]

    def init_state(self) -> dict:
        return {
            "seen": 0,
            "enc_swa": [None] * self.n_enc,
            "enc_pos": [None] * self.n_enc,
            "enc_comp_tail": None,
            "enc_shared": {"global_kv": None, "index_k": None},
            "dec_swa": [None] * self.n_dec,
            "dec_pos": [None] * self.n_dec,
            "dec_shared": {"global_kv": None, "index_k": None},
            "decoder_tokens_executed": 0,
        }

    def prefill(
        self, x: np.ndarray, state: dict, dec_replay_window: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """CED Prefill: run Encoder on all N tokens, write L20 global KV for all N,
        then run Decoder only on the trailing `dec_replay_window` tokens."""
        n = x.shape[0]
        start = state["seen"]
        pos = np.arange(start, start + n, dtype=np.int64)

        # 1. Causal Encoder runs on all N tokens (8B active in V4.1-Flash).
        h = x.astype(np.float32)
        for i, layer in enumerate(self.enc_layers):
            h, swa_k, swa_p, tail = layer.forward(
                h, pos, state["enc_swa"][i], state["enc_pos"][i],
                state["enc_shared"], swa_min_pos=0, write_global_kv=True,
                comp_tail=state["enc_comp_tail"] if layer.is_kv_source else None,
            )
            state["enc_swa"][i], state["enc_pos"][i] = swa_k, swa_p
            if layer.is_kv_source:
                state["enc_comp_tail"] = tail
        h_enc = h

        # 2. First Decoder layer writes shared global KV + Indexer K for all N rows.
        new_dkv, new_dik, _ = self.dec_layers[0].project_global_kv(h_enc, pos, None)
        if state["dec_shared"]["global_kv"] is None:
            state["dec_shared"]["global_kv"] = new_dkv
            state["dec_shared"]["index_k"] = new_dik
        else:
            state["dec_shared"]["global_kv"] = np.concatenate([state["dec_shared"]["global_kv"], new_dkv], axis=0)
            state["dec_shared"]["index_k"] = np.concatenate([state["dec_shared"]["index_k"], new_dik], axis=0)

        # 3. Decoder SWA Bounded Replay: Decoder SWA is never persisted across turns;
        # rebuild from the trailing `keep` tokens with SWA truncated at `pos_dec[0]`.
        if dec_replay_window is None:
            h_dec, pos_dec, min_pos = h_enc, pos, 0
        else:
            keep = min(n, dec_replay_window)
            h_dec = h_enc[-keep:]
            pos_dec = pos[-keep:]
            min_pos = int(pos_dec[0])
            state["dec_swa"] = [None] * self.n_dec
            state["dec_pos"] = [None] * self.n_dec

        state["decoder_tokens_executed"] += h_dec.shape[0]
        for i, layer in enumerate(self.dec_layers):
            h_dec, swa_k, swa_p, _ = layer.forward(
                h_dec, pos_dec, state["dec_swa"][i], state["dec_pos"][i],
                state["dec_shared"], swa_min_pos=min_pos, write_global_kv=False,
            )
            state["dec_swa"][i], state["dec_pos"][i] = swa_k, swa_p

        state["seen"] = start + n
        return h_dec, h_enc

    def prefill_with_enc_replay(
        self, x_full: np.ndarray, hit_len: int, state: dict, dec_replay_window: int
    ) -> np.ndarray:
        """Recover missing Encoder DRAM SWA by replaying only [hit_len - W, hit_len)
        without overwriting cached 3FS global KV."""
        w = self.window_size
        replay_start = max(0, hit_len - w)
        replay_pos = np.arange(replay_start, hit_len, dtype=np.int64)

        state["enc_swa"] = [None] * self.n_enc
        state["enc_pos"] = [None] * self.n_enc
        h_rep = x_full[replay_start:hit_len].astype(np.float32)
        for i, layer in enumerate(self.enc_layers):
            h_rep, swa_k, swa_p, _ = layer.forward(
                h_rep, replay_pos, None, None,
                state["enc_shared"], swa_min_pos=replay_start, write_global_kv=False,
            )
            state["enc_swa"][i], state["enc_pos"][i] = swa_k, swa_p

        state["seen"] = hit_len
        h_dec, _ = self.prefill(x_full[hit_len:], state, dec_replay_window=dec_replay_window)
        return h_dec

    def decode_step(self, x_tok: np.ndarray, state: dict) -> np.ndarray:
        """Autoregressive 1-token Decode: runs all 4 layers (16B active in V4.1-Flash)."""
        pos = np.array([state["seen"]], dtype=np.int64)
        h = x_tok[None, :].astype(np.float32)
        for i, layer in enumerate(self.enc_layers):
            h, swa_k, swa_p, tail = layer.forward(
                h, pos, state["enc_swa"][i], state["enc_pos"][i],
                state["enc_shared"], swa_min_pos=0, write_global_kv=True,
                comp_tail=state["enc_comp_tail"] if layer.is_kv_source else None,
            )
            state["enc_swa"][i], state["enc_pos"][i] = swa_k, swa_p
            if layer.is_kv_source:
                state["enc_comp_tail"] = tail

        state["decoder_tokens_executed"] += 1
        for i, layer in enumerate(self.dec_layers):
            h, swa_k, swa_p, _ = layer.forward(
                h, pos, state["dec_swa"][i], state["dec_pos"][i],
                state["dec_shared"], swa_min_pos=0, write_global_kv=True,
            )
            state["dec_swa"][i], state["dec_pos"][i] = swa_k, swa_p

        state["seen"] += 1
        return h[0]


def verify_ced_invariants() -> None:
    rng = np.random.default_rng(2026)
    model = MiniCEDModel(d_model=32, window_size=4, seed=7)
    seq_len, prompt_len = 24, 16
    x = rng.normal(0.0, 1.0, (seq_len, 32)).astype(np.float32)

    # 1. Strict causality across Causal Encoder, Layer 20 global KV, and Decoder
    s_a, s_b = model.init_state(), model.init_state()
    out_a, enc_a = model.prefill(x, s_a, dec_replay_window=None)
    cut = 13
    x_pert = x.copy()
    x_pert[cut + 1 :] += 25.0
    out_b, enc_b = model.prefill(x_pert, s_b, dec_replay_window=None)
    assert np.max(np.abs(enc_a[: cut + 1] - enc_b[: cut + 1])) == 0.0
    assert np.max(np.abs(s_a["dec_shared"]["global_kv"][: cut + 1] - s_b["dec_shared"]["global_kv"][: cut + 1])) == 0.0
    assert np.max(np.abs(out_a[: cut + 1] - out_b[: cut + 1])) == 0.0

    # 2. Full-sequence forward == Prefill + step-by-step incremental Decode
    s_inc = model.init_state()
    out_pre, _ = model.prefill(x[:prompt_len], s_inc, dec_replay_window=None)
    dec_outs = [model.decode_step(x[t], s_inc) for t in range(prompt_len, seq_len)]
    combined = np.concatenate([out_pre, np.stack(dec_outs, axis=0)], axis=0)
    assert float(np.max(np.abs(out_a - combined))) < 1e-5

    # 3. Exact Decoder SWA replay horizon (n_dec * window_size) skips prefix with zero error
    exact_horizon = model.n_dec * model.window_size
    s_exact = model.init_state()
    out_tail, _ = model.prefill(x[:prompt_len], s_exact, dec_replay_window=exact_horizon)
    assert s_exact["decoder_tokens_executed"] == exact_horizon < prompt_len
    assert float(np.max(np.abs(out_tail[-1] - out_a[prompt_len - 1]))) < 1e-5
    dec_exact = [model.decode_step(x[t], s_exact) for t in range(prompt_len, seq_len)]
    assert float(np.max(np.abs(np.stack(dec_exact, axis=0) - out_a[prompt_len:]))) < 1e-5

    # 4. Bounded Replay (window_size=4) skips 75% of Decoder prefill; global KV is bitwise identical
    s_bnd = model.init_state()
    model.prefill(x[:prompt_len], s_bnd, dec_replay_window=model.window_size)
    assert s_bnd["decoder_tokens_executed"] == model.window_size
    assert np.max(np.abs(s_bnd["dec_shared"]["global_kv"] - s_inc["dec_shared"]["global_kv"][:prompt_len])) == 0.0

    # 5. Multi-turn prefix cache reuse & Encoder SWA Bounded Replay (cached global KV untouched)
    turn1_len = 12
    s_t1 = model.init_state()
    model.prefill(x[:turn1_len], s_t1, dec_replay_window=model.window_size)
    saved_enc_kv = s_t1["enc_shared"]["global_kv"].copy()
    saved_dec_kv = s_t1["dec_shared"]["global_kv"].copy()
    out_t2_hit, _ = model.prefill(x[turn1_len:prompt_len], s_t1, dec_replay_window=model.window_size)
    s_scratch = model.init_state()
    out_scratch, _ = model.prefill(x[:prompt_len], s_scratch, dec_replay_window=model.window_size)
    assert float(np.max(np.abs(out_t2_hit[-1] - out_scratch[-1]))) < 1e-5

    s_miss = model.init_state()
    s_miss["enc_shared"]["global_kv"] = saved_enc_kv.copy()
    s_miss["enc_shared"]["index_k"] = s_t1["enc_shared"]["index_k"][: turn1_len // 2].copy()
    s_miss["dec_shared"]["global_kv"] = saved_dec_kv.copy()
    s_miss["dec_shared"]["index_k"] = s_t1["dec_shared"]["index_k"][:turn1_len].copy()
    out_miss = model.prefill_with_enc_replay(x[:prompt_len], turn1_len, s_miss, dec_replay_window=model.window_size)
    assert out_miss.shape == (model.window_size, 32)
    assert np.max(np.abs(s_miss["enc_shared"]["global_kv"][: turn1_len // 2] - saved_enc_kv)) == 0.0
    assert np.max(np.abs(s_miss["dec_shared"]["global_kv"][:turn1_len] - saved_dec_kv)) == 0.0


if __name__ == "__main__":
    verify_ced_invariants()
```

## 参考文献

1. DeepSeek-AI. **[DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://arxiv.org/abs/2609.19969)**. arXiv:2609.19969, 2026. — 提出 CED（Causal Encoder-Decoder）架构、CSA2 三模式跨层复用、HSI 常量候选池、FP4 主 KV 缓存及双侧 SWA Bounded Replay，并报告预训练与 Agentic 评测结果。
2. DeepSeek-AI. **[DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)**（`314113f8`）与 **[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)**（`08c8657f`）HuggingFace 官方仓库. 2026. — 核对 `config.json`（40 层主干 + 3 层 DSpark、`kv_source_layer_ids`、`index_source_layer_ids`、`engram_layer_ids`）与官方参考推理代码 `inference/model.py`。
3. DeepSeek-AI. **[DeepInfer: High-performance, large-scale inference framework for DeepSeek models](https://github.com/deepseek-ai/DeepInfer)**（`main` @ `5393484725`, 2026-12-13）与 **[Inference Deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md)**. — 核对生产环境 EPD 分离配置、3FS SSD 与主机 DRAM SWA 分级存储策略、`yoco.py` 的 `mask`/`compact` 截断与 `KEEP_TOKENS = 140` 工程细节。
4. DeepSeek-AI. **[DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)**. arXiv:2606.19348, 2026. — 前代 Shared K=V 底座、CSA/HCA 混合注意力与 Zero SWA Caching 对比基线（详述见站内 [DeepSeek-V4 混合注意力机制拆解](#/post/deepseek-v4-csa-hca-hybrid-attention)）。
5. Yutao Sun, Li Dong, Yi Zhu, et al. **[You Only Cache Once: Decoder-Decoder Architectures for Language Models](https://arxiv.org/abs/2405.05254)**. NeurIPS 2024 (arXiv:2405.05254). — 提出 Self-Decoder 与 Cross-Decoder 共享单一全局 KV 的早期退出 Prefill 范式，是 CED 设计的直接思想前驱。
6. William Brandon, Mayank Mishra, Aniruddha Nrusimha, Rameswar Panda, Jonathan Ragan-Kelley. **[Reducing Transformer Key-Value Cache Size with Cross-Layer Attention](https://arxiv.org/abs/2405.12981)**. NeurIPS 2024 (arXiv:2405.12981). — 提出相邻层局部组内共享 KV 的 CLA 架构，对照说明其无法提前退出 Prefill 的结构边界。
7. Lida Chen, Dong Xu, Chenxin An, et al. **[PowerAttention: Exponentially Scaling of Receptive Fields for Effective Sparse Attention](https://arxiv.org/abs/2503.03588)**. arXiv:2503.03588, 2025. — 揭示多层 SWA 实际有效感受野远小于理论上限的经验依据，支撑 SWA Bounded Replay 的窗口截断假设。
8. vLLM Contributors. **[DeepSeek-V4.1 Decoder Replay & Pipeline Support (`vllm-project/vllm`)](https://github.com/vllm-project/vllm/tree/267e91ff61835844f255723c0b0d01224fd941df/vllm/models/deepseek_v41)**（`main` @ `267e91ff61`, 2026-12-13）. — 核对 `DecoderReplayLayers` 的 `write_batch_kv` + `ReplayBatch` 独立图回放及 `PipelineRelay` 跨阶段共享缓存中继。
9. SGLang Contributors. **[DeepSeek-V4.1 Replay Tail & Config (`sgl-project/sglang`)](https://github.com/sgl-project/sglang/blob/4a2dd7dff57c66dd9834d7f2e566fae315d12025/python/sglang/srt/models/deepseek_v4_replay_tail.py)**（`main` @ `4a2dd7dff5`, 2026-12-13）. — 核对 `bcg_deepseek_v4_write_tail_source_kv`、`late_layer_tail` 行桶 CUDA Graph 与 DP 注意力跨 rank 尾行数同步。
10. Hugging Face Transformers Contributors. **[DeepSeek-V4 Modeling (`huggingface/transformers`)](https://github.com/huggingface/transformers/tree/70d0fc7446415764ff5161cdc45bfe3d8a7995a2/src/transformers/models/deepseek_v4)**（`main` @ `70d0fc7446`, 2026-12-13）. — 核实截至当前主干仅含 V4 建模代码、尚未合入 `deepseek_v41` 原生实现。
