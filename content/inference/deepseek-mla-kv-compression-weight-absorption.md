---
title: "DeepSeek MLA 推理机制拆解：低秩 KV 压缩、解耦 RoPE 与矩阵吸收"
subtitle: "从 Decode 带宽墙与矩阵结合律出发，核验 DeepSeek-V3 维度账本、Prefill/Decode 分叉拐点及 FlashMLA、SGLang 与 vLLM 双路径实现"
date: "2026-12-20"
updated: "2026-12-20"
category: "inference"
keywords: ["MLA", "KV Cache", "FlashMLA", "SGLang", "矩阵吸收"]
summary: "Multi-Head Latent Attention（MLA）将全部头的键值联合压缩到单一低秩潜向量，配合解耦 RoPE 与矩阵结合律吸收，把 Decode 阶段的 HBM 访存从多头还原压回单份共享缓存。本文对照 DeepSeek-V2/V3 论文与 FlashMLA、SGLang、vLLM 主干源码，系统推导解耦位置编码、键值双侧吸收、Prefill 与 Decode 计算拐点及在线引擎调度策略。"
featured: false
---

自回归大语言模型在长上下文和高并发推理场景下，Decode 阶段的吞吐上限主要由 KV Cache 的显存容量与 HBM 读写带宽决定。DeepSeek-V2 提出并在 DeepSeek-V3 沿用的 **Multi-Head Latent Attention（MLA）**，通过联合低秩键值压缩把每个 token 的缓存压到单份紧凑潜向量，再借助**解耦 RoPE（Decoupled RoPE）**与**推理期矩阵吸收（Weight Absorption）**，在不展开多头 KV 矩阵的前提下直接完成多头注意力计算。

为便于核对一手实现，全文所有维度与符号统一对齐 DeepSeek-V3（671B）论文（`arXiv:2412.19437`）与官方推理代码 [`deepseek-ai/DeepSeek-V3`](https://github.com/deepseek-ai/DeepSeek-V3)（`9b4e978`，`inference/configs/config_671B.json` 与 `inference/model.py`）：隐藏维度 $d = 7168$，层数 $L = 61$，注意力头数 $n_h = 128$，单头内容键与值维度 $d_h = d_v = 128$，KV 压缩潜向量维度 $d_c = 512$，Query 压缩维度 $d_c' = 1536$，解耦 RoPE 维度 $d_h^R = 64$。内核与推理引擎实现分别核验自 [`deepseek-ai/FlashMLA`](https://github.com/deepseek-ai/FlashMLA)（Hopper/V3 兼容节点 `ba89a34` 与主干 `98cea92`，2026-12-02）、[`sgl-project/sglang`](https://github.com/sgl-project/sglang)（`a879a02`，2026-12-20）以及 [`vllm-project/vllm`](https://github.com/vllm-project/vllm)（`42c5c58`，2026-12-20）。

## 1. Decode 阶段的 KV 带宽墙：从 MHA、GQA 到低秩潜在压缩

在自回归解码的每一步中，单条请求仅产生 $S_q = 1$ 个新查询 token，却必须扫描长度为 $S_{kv}$ 的全部历史 KV Cache。从 Roofline 模型看，这一步的算术强度（Arithmetic Intensity，单位 FLOPs/Byte）决定了瓶颈落在算力还是显存带宽。

### 1.1 标准 MHA 在 Decode 阶段的算术强度瓶颈

以 128 头标准 MHA（$n_h = 128, d_h = 128$，BF16 精度每元素 2 字节）为例，单层单步解码对每个历史 token 需完成一次 $QK^\top$ 点积与一次 $PV$ 加权求和：

- **浮点运算量（每历史 token）**：$2 \times n_h \times (d_h + d_h) = 2 \times 128 \times 256 = 65{,}536\text{ FLOPs}$。
- **HBM 读取量（每历史 token）**：$2 \times n_h \times d_h \times 2\text{ B} = 65{,}536\text{ B}$（$64\text{ KiB}$）。

两者相除，标准 MHA 解码阶段的算术强度仅为 **$1.0\text{ FLOP/Byte}$**。以 NVIDIA H800 SXM5（峰值带宽 $3.35\text{ TB/s}$、降频后实测有效算力约 $865\text{ TFLOPS}$，拐点约 $258\text{ FLOPs/Byte}$）为基准，Tensor Core 超过 $99\%$ 的周期都在等待 HBM 把历史 KV 搬进片上 SRAM。更严重的是，61 层累计每 token 占用 $3.90\text{ MiB}$，单条 $128\text{K}$ 上下文请求就需要 $488\text{ GiB}$ 显存，远超单卡甚至单机显存容量，直接压缩了可并发的 batch size。

### 1.2 MHA、GQA、MQA 与 MLA 的显存与表达力权衡

为缓解 KV Cache 膨胀，MQA（Shazeer, 2019）让所有查询头共享同一组 Key 和 Value，GQA（Ainslie et al., 2023）则折中为将 $n_h$ 个查询头分为 $g$ 组共享 $g$ 组 KV。两者都通过削减 KV 头数降低缓存占用，但直接减少独立头数会收窄多头特征子空间的自由度：MQA 在大模型上常伴随质量回落，GQA 需要保留 $g = 8$ 甚至更多 KV 头才能逼近 MHA 精度。

MLA 采取低秩联合压缩路径：把输入隐状态投影到单个紧凑的 KV 潜向量 $\mathbf{c}_t^{KV} \in \mathbb{R}^{d_c}$，推理时仅落盘潜向量与一个跨头共享的 RoPE 键向量 $\mathbf{k}_t^R \in \mathbb{R}^{d_h^R}$；而在计算注意力时，每个头仍拥有各自独立的上投影矩阵 $\mathbf{W}_i^{UK}$ 与 $\mathbf{W}_i^{UV}$，从而在极小的 KV 占用下恢复多头异构表达能力。下表按 DeepSeek-V3（$n_h = 128, d_h = 128, L = 61$，BF16）同一口径对比四种注意力结构：

| 注意力结构 | 单 token 每层缓存内容 | 缓存元素数 | BF16 字节 / tok / 层 | 相对 MHA-128 压缩比 | 61 层 @ 128K 单请求容量 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **MHA（128 KV 头）** | $128 \times (\mathbf{k}_i, \mathbf{v}_i)$ | $32{,}768$ | $65{,}536\text{ B}$ | $1.0\times$ | $488.0\text{ GiB}$ |
| **GQA（8 KV 头）** | $8 \times (\mathbf{k}_g, \mathbf{v}_g)$ | $2{,}048$ | $4{,}096\text{ B}$ | $16.0\times$ | $30.5\text{ GiB}$ |
| **MLA（DeepSeek-V3）** | $[\mathbf{c}_t^{KV};\, \mathbf{k}_t^R] \in \mathbb{R}^{512+64}$ | $576$ | $1{,}152\text{ B}$ | **$56.9\times$** | **$8.58\text{ GiB}$** |
| **MQA（1 KV 头）** | $1 \times (\mathbf{k}, \mathbf{v})$ | $256$ | $512\text{ B}$ | $128.0\times$ | $3.81\text{ GiB}$ |

在 DeepSeek-V3 配置下，MLA 的单 token KV Cache 为 $576$ 个元素（等效于 $2.25$ 个标准 GQA KV 头），相对 128 头 MHA 压缩 **$56.9\times$**（节省 $98.24\%$ 显存），相对常见的 8 头 GQA 仍再压缩 **$3.56\times$**。DeepSeek-V2 论文（`arXiv:2405.04434`）在 236B 模型上也报告了相对 DeepSeek 67B 降低 $93.3\%$ KV Cache 并提升最大生成吞吐至 $5.76\times$ 的实测结果。

### 1.3 区分 Query 低秩压缩与 KV 低秩压缩的工程职责

DeepSeek-V2 与 V3 同时对 Query 侧引入了低秩压缩 $\mathbf{c}_t^Q = \mathbf{W}^{DQ}\mathbf{h}_t \in \mathbb{R}^{d_c'}$（$d_c' = 1536$），但两条压缩路径解决的是完全不同的系统瓶颈：

- **KV 低秩压缩（$d_c = 512$）面向推理 KV Cache**：$\mathbf{c}_t^{KV}$ 需要跨步常驻显存并被后续每个解码 token 反复读取，压低 $d_c$ 直接缩减推理显存占用与 HBM 读带宽。
- **Query 低秩压缩（$d_c' = 1536$）面向训练激活显存**：推理阶段 Query 用完即弃，从不写入 KV Cache；压缩 Query 的主要目的是在预训练反向传播中避免保存完整的 $n_h(d_h + d_h^R) = 24{,}576$ 维中间激活，同时将每层 Query 投影参数从 $7168 \times 24576 \approx 176.2\text{M}$ 降至 $7168 \times 1536 + 1536 \times 24576 \approx 48.8\text{M}$。

> [!IMPORTANT] 避免混淆两条低秩路径
> `q_lora_rank`（$1536$）不减少任何推理期 KV Cache 占用；它压缩的是训练阶段前向保留的激活张量与权重体积。在 DeepSeek-V3 的 `inference/model.py` 中，`q_lora_rank == 0` 分支仍保留了直连 `wq` 投影的兼容接口，而决定推理显存和带宽账本的始终是 `kv_lora_rank`（$512$）与 `qk_rope_head_dim`（$64$）。

## 2. 为什么标准 RoPE 会破坏矩阵吸收，以及解耦 RoPE 的推导

仅做低秩 KV 压缩还不够。如果推理时每一步都把历史潜向量 $\mathbf{c}_s^{KV}$ 通过 $\mathbf{W}_i^{UK}$ 与 $\mathbf{W}_i^{UV}$ 显式还原成 128 头完整键和值再送入标准注意力，临时还原矩阵本身会消耗庞大的计算量与 HBM 读写。MLA 真正让低秩压缩在推理期兑现收益的前提是**矩阵吸收**，而标准旋转位置编码（RoPE）恰好会破坏这一前提。

### 2.1 无 RoPE 时的矩阵结合律吸收

先忽略位置编码。设第 $t$ 个查询 token 的第 $i$ 头内容查询为 $\mathbf{q}_{t,i}^C = \mathbf{W}_i^{UQ}\mathbf{c}_t^Q \in \mathbb{R}^{d_h}$，第 $s$ 个历史 token 的第 $i$ 头内容键由缓存潜向量上投影得到：$\mathbf{k}_{s,i}^C = \mathbf{W}_i^{UK}\mathbf{c}_s^{KV} \in \mathbb{R}^{d_h}$（其中 $\mathbf{W}_i^{UK} \in \mathbb{R}^{d_h \times d_c}$）。二者的点积打分为：

$$
(\mathbf{q}_{t,i}^C)^\top \mathbf{k}_{s,i}^C = (\mathbf{q}_{t,i}^C)^\top \left(\mathbf{W}_i^{UK} \mathbf{c}_s^{KV}\right) = \left((\mathbf{W}_i^{UK})^\top \mathbf{q}_{t,i}^C\right)^\top \mathbf{c}_s^{KV}
$$

由于矩阵乘法满足结合律，推理引擎只需把当前步的查询 $\mathbf{q}_{t,i}^C$ 左乘 $(\mathbf{W}_i^{UK})^\top$，映射到 $d_c$ 维潜空间，即可直接与缓存中的 $\mathbf{c}_s^{KV}$ 求内积，完全跳过所有历史位置 $s \in [1, t]$ 的 Key 还原。

### 2.2 标准 RoPE 引发的代数冲突

现在给 $\mathbf{q}_{t,i}^C$ 与 $\mathbf{k}_{s,i}^C$ 施加标准 RoPE。设位置 $t$ 对应的分块正交旋转矩阵为 $\mathbf{R}_t \in \mathbb{R}^{d_h \times d_h}$，其满足相对位置恒等式 $\mathbf{R}_t^\top \mathbf{R}_s = \mathbf{R}_{s-t}$。带 RoPE 后的点积变为：

$$
\left(\mathbf{R}_t \mathbf{q}_{t,i}^C\right)^\top \left(\mathbf{R}_s \mathbf{W}_i^{UK} \mathbf{c}_s^{KV}\right) = (\mathbf{q}_{t,i}^C)^\top \mathbf{R}_t^\top \mathbf{R}_s \mathbf{W}_i^{UK} \mathbf{c}_s^{KV} = (\mathbf{q}_{t,i}^C)^\top \mathbf{R}_{s-t} \mathbf{W}_i^{UK} \mathbf{c}_s^{KV}
$$

问题直接暴露在中间项 $\mathbf{R}_{s-t} \mathbf{W}_i^{UK}$ 上：

1. 旋转矩阵 $\mathbf{R}_{s-t}$ 与权重矩阵 $\mathbf{W}_i^{UK}$ 不满足交换律，无法把 $\mathbf{W}_i^{UK}$ 跨过 $\mathbf{R}_{s-t}$ 移到左侧与 $\mathbf{q}_{t,i}^C$（或 $\mathbf{W}_i^{UQ}$）合并。
2. $\mathbf{R}_{s-t}$ 显式依赖查询位置 $t$ 与历史位置 $s$ 的相对差值 $(s - t)$，对序列中每一个历史 token $s$ 都不同，无法在查询侧提前做与 $s$ 无关的线性变换。

若强行将标准 RoPE 施加在压缩还原后的键向量上，推理引擎就只能在每步解码时对全部前缀重新计算 $\mathbf{R}_s \mathbf{W}_i^{UK} \mathbf{c}_s^{KV}$，或者放弃低秩压缩直接缓存旋转后的完整多头 Key，低秩压缩的推理收益将被完全抵消。

### 2.3 解耦 RoPE 与 DeepSeek-V3 完整前向方程组

DeepSeek-V2/V3 给出的解法是**解耦 RoPE（Decoupled RoPE）**：将注意力头拆成互不干扰的两条正交子通道。**内容通道**（每头 $d_h = 128$ 维）完全不施加 RoPE，保留纯线性结构以支持矩阵吸收；**位置通道**（$d_h^R = 64$ 维）独立施加 RoPE，并且键侧的 $\mathbf{k}_t^R$ 在全部 $128$ 个注意力头之间共享，只占单头 $64$ 维缓存。

![DeepSeek MLA 低秩 KV 压缩、解耦 RoPE 路径与单 token 缓存字节对比](./assets/mla-kv-compression-decoupled-rope.svg)

对照 DeepSeek-V3 论文（`arXiv:2412.19437`, Section 2.1, Eq. 1–11）与官方代码 `inference/model.py`，第 $t$ 个 token（隐状态 $\mathbf{h}_t \in \mathbb{R}^{d}$）的完整 MLA 前向过程如下。代码实现在潜向量 $\mathbf{c}_t^Q$ 与 $\mathbf{c}_t^{KV}$ 之后均施加了 `RMSNorm`（`q_norm` 与 `kv_norm`），且 KV Cache 落盘保存的是归一化之后的 $\mathbf{c}_t^{KV}$：

**1. KV 联合低秩压缩与共享 RoPE 键（落盘缓存路径）：**

$$
\mathbf{c}_t^{KV} = \mathrm{RMSNorm}\!\left(\mathbf{W}^{DKV} \mathbf{h}_t\right) \in \mathbb{R}^{d_c}
$$

$$
\mathbf{k}_t^R = \mathrm{RoPE}\!\left(\mathbf{W}^{KR} \mathbf{h}_t\right) \in \mathbb{R}^{d_h^R}
$$

推理期每个 token 每层仅向 KV Cache 写入拼接向量 $\tilde{\mathbf{c}}_t = [\mathbf{c}_t^{KV};\, \mathbf{k}_t^R] \in \mathbb{R}^{d_c + d_h^R} = \mathbb{R}^{576}$。

**2. 键与值的内容上投影（训练与未吸收 Prefill 路径）：**

$$
\left[\mathbf{k}_{t,1}^C;\, \mathbf{k}_{t,2}^C;\, \dots;\, \mathbf{k}_{t,n_h}^C\right] = \mathbf{k}_t^C = \mathbf{W}^{UK} \mathbf{c}_t^{KV} \in \mathbb{R}^{n_h d_h}
$$

$$
\left[\mathbf{v}_{t,1}^C;\, \mathbf{v}_{t,2}^C;\, \dots;\, \mathbf{v}_{t,n_h}^C\right] = \mathbf{v}_t^C = \mathbf{W}^{UV} \mathbf{c}_t^{KV} \in \mathbb{R}^{n_h d_v}
$$

$$
\mathbf{k}_{t,i} = \left[\mathbf{k}_{t,i}^C;\, \mathbf{k}_t^R\right] \in \mathbb{R}^{d_h + d_h^R}
$$

**3. Query 低秩压缩与解耦位置拼接：**

$$
\mathbf{c}_t^Q = \mathrm{RMSNorm}\!\left(\mathbf{W}^{DQ} \mathbf{h}_t\right) \in \mathbb{R}^{d_c'}
$$

$$
\left[\mathbf{q}_{t,1}^C;\, \dots;\, \mathbf{q}_{t,n_h}^C\right] = \mathbf{q}_t^C = \mathbf{W}^{UQ} \mathbf{c}_t^Q \in \mathbb{R}^{n_h d_h}
$$

$$
\left[\mathbf{q}_{t,1}^R;\, \dots;\, \mathbf{q}_{t,n_h}^R\right] = \mathbf{q}_t^R = \mathrm{RoPE}\!\left(\mathbf{W}^{QR} \mathbf{c}_t^Q\right) \in \mathbb{R}^{n_h d_h^R}
$$

$$
\mathbf{q}_{t,i} = \left[\mathbf{q}_{t,i}^C;\, \mathbf{q}_{t,i}^R\right] \in \mathbb{R}^{d_h + d_h^R}
$$

**4. 多头注意力聚合与输出投影：**

$$
\mathbf{o}_{t,i} = \sum_{s=1}^{t} \operatorname{Softmax}_s\!\left(\frac{\mathbf{q}_{t,i}^\top \mathbf{k}_{s,i}}{\sqrt{d_h + d_h^R}}\right) \mathbf{v}_{s,i}^C \in \mathbb{R}^{d_v}
$$

$$
\mathbf{u}_t = \mathbf{W}^O \left[\mathbf{o}_{t,1};\, \mathbf{o}_{t,2};\, \dots;\, \mathbf{o}_{t,n_h}\right] \in \mathbb{R}^{d}
$$

由于拼接向量的内积自动分解为内容项与位置项之和：

$$
\mathbf{q}_{t,i}^\top \mathbf{k}_{s,i} = (\mathbf{q}_{t,i}^C)^\top \mathbf{k}_{s,i}^C + (\mathbf{q}_{t,i}^R)^\top \mathbf{k}_s^R
$$

位置旋转被彻底隔离在 64 维子空间 $(\mathbf{q}_{t,i}^R)^\top \mathbf{k}_s^R$ 内，内容项 $(\mathbf{q}_{t,i}^C)^\top \mathbf{W}_i^{UK}\mathbf{c}_s^{KV}$ 重新具备纯粹的线性结合律。下表汇总 DeepSeek-V3（671B）单层核心张量维度与缓存状态：

| 张量 / 权重 | 符号 | DeepSeek-V3 维度 | 推理期是否写入 KV Cache | 对应 `model.py` 字段 |
| :--- | :--- | :--- | :---: | :--- |
| 输入隐状态 | $\mathbf{h}_t$ | $[S, 7168]$ | 否 | `x` |
| Query 潜向量 | $\mathbf{c}_t^Q$ | $[S, 1536]$ | 否 | `q_norm(wq_a(x))` |
| Query 内容 + RoPE | $\mathbf{q}_{t,i}^C, \mathbf{q}_{t,i}^R$ | $[S, 128, 128],\, [S, 128, 64]$ | 否 | `q_nope`, `q_pe` |
| KV 潜向量 | $\mathbf{c}_t^{KV}$ | $[S, 512]$ | **是（1024 B/tok）** | `kv_cache`（`kv_norm` 后） |
| 共享 RoPE 键 | $\mathbf{k}_t^R$ | $[S, 64]$ | **是（128 B/tok）** | `pe_cache` |
| 键值上投影权重 | $\mathbf{W}^{UK}, \mathbf{W}^{UV}$ | $[128, 128, 512],\, [128, 128, 512]$ | 权重常驻 | `wkv_b.weight` |
| 输出投影权重 | $\mathbf{W}^O$ | $[7168, 16384]$ | 权重常驻 | `wo.weight` |

> [!NOTE] Softmax 缩放系数与 YaRN 长上下文修正
> DeepSeek-V3 的基础注意力缩放因子按拼接后的完整查询键维度取 $\left(d_h + d_h^R\right)^{-1/2} = 192^{-1/2}$。在 128K 长度外推配置（`max_seq_len > original_seq_len`）下，`inference/model.py` 会按 YaRN 公式额外乘以 $m_{\text{scale}}^2$（$m_{\text{scale}} = 0.1 \cdot m \ln(\text{factor}) + 1.0$）。无论走未吸收 MHA 还是吸收态 MQA，缩放因子必须保持完全一致，不能误用吸收态维度 $576^{-1/2}$。

## 3. 推理矩阵吸收全代数推导：Key 吸收、Value 吸收与 Prefill/Decode 分叉点

解耦 RoPE 扫清了代数障碍后，推理引擎可以把整个注意力层改写为“只在潜空间与 576 维共享缓存交互”的**矩阵吸收态（Absorbed MQA-128 Mode）**。这一改写包含键侧吸收、值侧吸收，以及工程上至关重要的两个决策：为何不离线预乘权重矩阵，以及何时在展开态与吸收态之间切换。

### 3.1 Key 吸收、Value 吸收与“分步吸收 vs 离线融合”权衡

**路径一：Key 侧吸收（向 Query 侧转移 $\mathbf{W}_i^{UK}$）。** 将 $\mathbf{k}_{s,i}^C = \mathbf{W}_i^{UK}\mathbf{c}_s^{KV}$ 代入注意力打分公式并应用结合律：

$$
z_{t,s}^{(i)} = \frac{1}{\sqrt{d_h + d_h^R}} \left[ \left((\mathbf{W}_i^{UK})^\top \mathbf{q}_{t,i}^C\right)^\top \mathbf{c}_s^{KV} + (\mathbf{q}_{t,i}^R)^\top \mathbf{k}_s^R \right]
$$

令吸收后的内容查询为 $\mathbf{q}_{t,i}'^C = (\mathbf{W}_i^{UK})^\top \mathbf{q}_{t,i}^C \in \mathbb{R}^{d_c}$，并将其与位置查询拼接为 576 维查询向量 $\tilde{\mathbf{q}}_{t,i} = [\mathbf{q}_{t,i}'^C;\, \mathbf{q}_{t,i}^R] \in \mathbb{R}^{576}$。同时，所有 128 个查询头直接共享缓存中的 576 维键值条目 $\tilde{\mathbf{c}}_s = [\mathbf{c}_s^{KV};\, \mathbf{k}_s^R] \in \mathbb{R}^{576}$：

$$
z_{t,s}^{(i)} = \frac{\tilde{\mathbf{q}}_{t,i}^\top \tilde{\mathbf{c}}_s}{\sqrt{d_h + d_h^R}}
$$

**路径二：Value 侧吸收（向输出端延后 $\mathbf{W}_i^{UV}$）。** 令 Softmax 归一化权重为 $\alpha_{t,s}^{(i)} = \operatorname{Softmax}_s(z_{t,s}^{(i)})$。将 $\mathbf{v}_{s,i}^C = \mathbf{W}_i^{UV}\mathbf{c}_s^{KV}$ 代入加权求和并提出与历史位置 $s$ 无关的矩阵 $\mathbf{W}_i^{UV}$：

$$
\mathbf{o}_{t,i} = \sum_{s=1}^{t} \alpha_{t,s}^{(i)} \mathbf{W}_i^{UV} \mathbf{c}_s^{KV} = \mathbf{W}_i^{UV} \left(\sum_{s=1}^{t} \alpha_{t,s}^{(i)} \mathbf{c}_s^{KV}\right) \triangleq \mathbf{W}_i^{UV} \mathbf{o}_{t,i}'
$$

核心注意力算子先在 $512$ 维潜空间内完成加权聚合，输出 $\mathbf{o}_{t,i}' \in \mathbb{R}^{512}$；离开核心注意力后，再将每个头从 $512$ 维投影回 $128$ 维（$\mathbf{o}_{t,i} = \mathbf{W}_i^{UV}\mathbf{o}_{t,i}'$），最后经 $\mathbf{W}^O$ 映射到 $7168$ 维隐藏空间。

**为什么主流推理引擎采用“运行时分步 `bmm`”，而不做“离线权重融合”？**

许多概念示意图把矩阵吸收简化成“加载模型时离线预乘 $\mathbf{W}_i^{\text{fused}, Q} = \mathbf{W}_i^{UQ}(\mathbf{W}_i^{UK})^\top$ 与 $\mathbf{W}_i^{\text{fused}, O} = \mathbf{W}_i^O \mathbf{W}_i^{UV}$”。但在 DeepSeek-V3 的实际维度下，离线融合反而会让权重显存与 Decode 权重读取带宽膨胀 $3\times$ 以上。下表给出每层精确的参数量与单 token 乘加运算量（MACs）对比：

| 侧别与执行方式 | 矩阵乘法链路 | 每层参数量 | 相对因子 | 工程落地取舍 |
| :--- | :--- | :---: | :---: | :--- |
| **输出侧：分步执行（生产默认）** | `bmm(o', W_UV)` $[n_h, 512 \to 128]$ + `gemm(W_O)` $[16384 \to 7168]$ | $8.39\text{M} + 117.44\text{M} = \mathbf{125.83\text{M}}$ | $1.00\times$ | DeepSeek-V3 / SGLang / vLLM 统一采用，复用原有权重 |
| **输出侧：离线融合 $\mathbf{W}^O\mathbf{W}^{UV}$** | 单步 `gemm` $[65536 \to 7168]$ | $\mathbf{469.76\text{M}}$ | **$3.73\times$** | 61 层 BF16 多占约 **$42.0\text{ GB}$** 显存，FLOPs 与权重读带宽同步放大 $3.73\times$ |
| **查询侧：分步执行（生产默认）** | `gemm(c_Q, W_UQ)` $[1536 \to 16384]$ + `bmm(q_nope, W_UK^T)` $[n_h, 128 \to 512]$ | $25.17\text{M} + 8.39\text{M} = \mathbf{33.55\text{M}}$ | $1.00\times$ | 仅需在加载后对 `wkv_b` 做转置/重排视图，零权重膨胀 |
| **查询侧：离线融合 $\mathbf{W}^{UQ}(\mathbf{W}^{UK})^\top$** | 单步 `gemm` $[1536 \to 65536]$ | $\mathbf{100.66\text{M}}$ | **$3.00\times$** | 权重与 FLOPs 放大 $3.0\times$，且 Prefill 仍需额外保留原始 `wkv_b` |

核心原因在于 $d_h = 128$ 是整个低秩链路中最窄的瓶颈维（$d_c' = 1536$、$d_c = 512$、$d = 7168$ 均远大于 $d_h = 128$）。把两步低秩投影硬乘成一个稠密大矩阵，会抹掉中间 $128$ 维的秩约束，使权重体积和每步矩阵乘计算量成倍扩张。因此在生产实现中，模型加载完成后只需将 `kv_b_proj` 按头切分并预转置为 `W_UK_T` 与 `W_UV`（SGLang 命名为 `w_kc` / `w_vc`），运行时按需调用分步 `torch.bmm`，既保住低秩 FLOPs 优势，又让 Prefill 与 Decode 共享同一份权重显存。

### 3.2 为什么 Prefill 默认不吸收，而 Decode 与高前缀命中必须吸收

吸收态虽然消灭了多头 KV 还原与 HBM 大矩阵读写，但付出了一个明确代价：**核心注意力算子的每头内积维度显著变宽**。

- **未吸收态（标准 MHA）**：单头 $QK^\top$ 维度 $d_h + d_h^R = 192$，$PV$ 维度 $d_v = 128$，两者之和为 **$320$**。
- **吸收态（MQA-128）**：单头 $QK^\top$ 维度 $d_c + d_h^R = 576$（放大 $3.0\times$），$PV$ 维度 $d_c = 512$（放大 $4.0\times$），两者之和为 **$1088$**，核心注意力 FLOPs 放大 **$1088 / 320 = 3.4\times$**。

![MLA 标准未吸收态 Prefill 与矩阵吸收态 Decode / 高前缀命中双路径对照与拐点分析](./assets/mla-weight-absorption-prefill-vs-decode.svg)

设当前请求待处理的查询长度为 $S_q$，可见总 KV 长度为 $S_{kv} = C + S_q$（其中 $C$ 为已命中的前缀缓存长度）。比较两条路径的“上投影/吸收投影 + 核心注意力”总浮点运算量（以乘加计 2 FLOPs，忽略与路径无关的 $\mathbf{W}^{DQ}, \mathbf{W}^{DKV}, \mathbf{W}^{KR}, \mathbf{W}^O$）：

$$
F_{\text{MHA}} = 2 n_h (d_h + d_v) d_c S_{kv} + 2 n_h (d_h + d_h^R + d_v) S_q S_{kv} = 2 n_h S_{kv} \left(131{,}072 + 320 S_q\right)
$$

$$
F_{\text{MQA}} = 2 n_h (d_h + d_v) d_c S_q + 2 n_h (2 d_c + d_h^R) S_q S_{kv} = 2 n_h S_q \left(131{,}072 + 1088 S_{kv}\right)
$$

令 $F_{\text{MQA}} < F_{\text{MHA}}$，消去公因子 $2 n_h$ 后整理得纯 FLOPs 拐点条件：

$$
768\, S_q S_{kv} < 131{,}072\, (S_{kv} - S_q) \iff S_q < 170.7 \left(1 - \frac{S_q}{S_{kv}}\right)
$$

结合 HBM 访存带宽，这一不等式直接刻画了推理引擎的三种典型运行工况：

1. **冷启动长 Prefill（$C = 0,\; S_q = S_{kv}$）**：不等式右侧为 $0$，吸收态在投影 FLOPs 上零节省，核心注意力 FLOPs 却高出 $3.4\times$（因果三角掩码下比例同样为 $3.4\times$）。此时 GPU 处于算力受限区，**必须走未吸收 MHA 路径**。
2. **自回归 Decode（$S_q = 1,\; S_{kv} \gg 1$）**：满足 $1 \ll 170.7$，吸收态在 FLOPs 与访存两个维度上同时占优。更重要的是，吸收态让全部 $128$ 个查询头共享读取同一份 $576$ 维缓存（$1{,}152\text{ B/tok}$），按 FlashMLA 官方理论推导（`docs/20250422-new-kernel-deep-dive.md`），无 TP 切分（$h_q = 128$）时单步解码算术强度为：
   $$
   \mathrm{AI}_{\text{MQA}} = \frac{2 h_q s_q s_k (d_k + d_v)}{2 s_k d_k} = h_q s_q \cdot \frac{576 + 512}{576} \approx 241.8\, s_q \text{ FLOPs/Byte}
   $$
   相比未吸收 MHA 的约 $1.0\text{ FLOP/Byte}$ 抬升了两个数量级，直接把 Decode 注意力推到 H800 SXM5 的算力拐点（约 $258\text{ FLOPs/Byte}$）附近，使 Tensor Core 摆脱长期空转。开启 MTP（Multi-Token Prediction，$s_q \ge 2$）后，算术强度进一步突破 $480\text{ FLOPs/Byte}$，完全进入算力受限区间。
3. **Chunked Prefill 与高前缀缓存命中（$C \gg S_q$）**：多轮对话或共享系统提示词命中前缀缓存时，若新到达的增量段 $S_q$ 较小（例如 $C = 16\text{K}, S_q = 64$），走未吸收 MHA 就必须从 KV 池 gather 全部 $16\text{K}$ 潜向量并用 `kv_b_proj` 临时展开为 $1\text{ GiB}$ 级的临时 $K, V$ 张量，带来高昂的解压计算与显存带宽开销。当 $S_q$ 处于低比值区间时，**直接使用吸收态 MQA 完成 Prefill（Absorbed Extend）**可以绕过前缀解压，直接以 $1{,}152\text{ B/tok}$ 扫描已缓存前缀。

## 4. 推理内核与 Serving 引擎落地：FlashMLA、SGLang 与 vLLM

吸收态 MLA 改变了底层 Attention Kernel 的张量几何形状与访存瓶颈，也要求上层推理引擎在同一模型实例中动态维护未吸收与吸收两套执行路径。

### 4.1 吸收态 MLA 对 Attention 内核的特殊约束与 FlashMLA 设计

标准 FlashAttention-2/3 默认假设 $d_{qk} = d_v \in \{64, 128, 256\}$ 且每个 KV 头只服务少量查询头（如 GQA-8 的 1:8）。进入吸收态 MLA 后，内核面临四项非标准约束：

1. **非对称超宽头维度（$d_{qk} = 576 \neq d_v = 512$）**：$K$ 向量是 576 维 $[\mathbf{c}_s^{KV};\, \mathbf{k}_s^R]$，而 $V$ 向量直接复用前 512 维 $\mathbf{c}_s^{KV}$（零额外 HBM 搬运，但 $QK^\top$ 与 $PV$ 维度不对称）。$d_v = 512$ 意味着单个 $64 \times 512$ 的 FP32 输出累加块就要占用 $32{,}768$ 个 32 位寄存器——已达 Hopper SM 全部 $65{,}536$ 个寄存器的一半。
2. **极端 MQA-128 与算力受限调度（Seesaw Scheduling）**：在 DeepSeek 线上推理系统中，Decode 节点对注意力层采用数据并行（DP）而非张量并行（TP），单卡保留完整的 $h_q = 128$ 个查询头共享 1 份 KV，使解码核心由访存受限转为算力受限。由于单 SM 寄存器放不下两份 $64 \times 512$ 输出矩阵，FlashAttention-3 依赖双输出缓冲的 Ping-Pong 调度无法直接套用。FlashMLA（`docs/20250422-new-kernel-deep-dive.md`）提出**跷跷板调度（Seesaw Scheduling）**：把单个 $64 \times 512$ 输出矩阵沿特征维纵切为左半 $O_L$（$64 \times 256$，驻留 Warpgroup 0）和右半 $O_R$（$64 \times 256$，驻留 Warpgroup 1），每轮迭代交错推进两块 KV（$K_0, K_1$）的 WGMMA 矩阵乘与 CUDA Core 在线 Softmax 缩放；同时把单个 $64 \times 576$ 块拆成 9 次细粒度 $64 \times 64$ TMA 拷贝并与 GEMM 流水重叠，配合 `EVICT_FIRST` 缓存提示，在 H800 SXM5 上实现最高 $660\text{ TFLOPS}$（达降频峰值的约 $80\%$）与 $3{,}000\text{ GB/s}$ 有效带宽。
3. **Split-KV 分块并行与持久化 Tile 调度器**：batch size 较小但序列极长时，仅按 `(batch, head_group)` 划分无法填满 GPU 的全部 SM。FlashMLA 在进入各层解码循环前调用一次 `get_mla_metadata` 生成持久化 Tile 调度表（`tile_scheduler_metadata` 与 `num_splits`），将长序列沿 KV 维度均匀切分到所有 SM 并行计算局部输出与 `lse`，随后通过 `combine` 内核归约合并，并利用 Hopper 的 **Programmatic Dependent Launch（PDL）** 重叠 `splitkv_mla` 尾声与 `combine` 启动。
4. **Paged KV Cache 与低比特量化布局演进**：FlashMLA 原生对接页式块表（`block_table`，默认页大小 $64$ tokens），避免变长序列碎片化。在缓存精度上，针对 Hopper 架构与 DeepSeek-V3/V3.2 的版本（`ba89a34`）提供了 BF16 稠密解码与 `656 B/token` 的 FP8 稀疏布局（前 $512\text{ B}$ 为 `float8_e4m3` 潜向量，中间 $16\text{ B}$ 为 4 个 FP32 分块缩放因子，末尾 $128\text{ B}$ 保留 BF16 精度的 64 维 RoPE 键以保位置精度）。截至 2026 年 12 月最新主干（`98cea92`），FlashMLA 已转向 NVIDIA Blackwell（SM100/SM103）与 DeepSeek-V4.1 的 `head_dim = 512` 架构，推出全维度量化的 `528 B/token`（FP8 + `ue8m0` scale）与 `288 B/token`（FP4 `e2m1` + `e4m3` scale）布局，并将 Q-RoPE、核心注意力、逆向 O-RoPE 与 FP8 转换融为单一内核。

### 4.2 SGLang 与 vLLM 的双路径与前缀分块调度

上层推理框架需要在同一个服务进程中同时高效处理新到达的 Prefill、高前缀命中的 Extend 以及自回归 Decode。核验 SGLang（`a879a02`）与 vLLM（`42c5c58`）主干源码，二者均采用“权重共享 + 按工况动态路由”的架构，但在前缀命中区间的切换阈值与分块策略上各有侧重：

| 维度 | SGLang（`a879a02`） | vLLM（`42c5c58`） |
| :--- | :--- | :--- |
| **核心源码位置** | `python/sglang/srt/models/deepseek_common/attention_backend_handler.py`、`attention_forward_methods/forward_mha.py`、`forward_mla.py` | `vllm/model_executor/layers/attention/mla_attention.py`、`vllm/v1/attention/backends/mla/flashmla.py` |
| **权重预处理** | 切分 `kv_b_proj` 生成 `w_kc`（吸收键）与 `w_vc`（吸收值），保留原投影供 MHA 展开使用 | 在 `process_weights_after_loading` 中调用 `split_kv_b_proj` 预转置为 `W_UK_T` 与 `W_UV` |
| **无前缀 Prefill** | `sum_extend_prefix_lens == 0` 时走 `MHA` 或 `MHA_ONE_SHOT`（未吸收 $d_{qk}=192, d_v=128$） | 经 `split_decodes_and_prefills` 归入 `num_mha_tokens`，走 `forward_mha` |
| **Decode / 投机验证** | 全部 Decode、投机验证、CUDA Graph 捕获（`tc_piecewise` / `breakable`）与 CP 均固定走吸收态 `AttnForwardMethod.MLA` | Decode 及符合 `reorder_batch_threshold` 的短 Extend（`treat_short_extends_as_decodes`）归入 `num_mqa_tokens`，走吸收态 `forward_mqa` |
| **带前缀缓存的 Extend / Chunked Prefill** | 当 $0 < \sum\text{prefix\_len} < 8192$（`SGLANG_CHUNKED_PREFIX_CACHE_THRESHOLD`）或禁用分块前缀缓存时，直接走**吸收态 `MLA`** 跳过解压；超过阈值后切到 `MHA_ONE_SHOT`（总长 $\le 128\text{K}$）或 `MHA_CHUNKED_KV` 分块解压并 `merge_state` | 当存在前缀上下文（`chunked_context is not None`）时，`_compute_prefill_context` 将缓存潜向量分块 gather 至固定大小的 `chunked_prefill_workspace`，逐块经 `kv_b_proj` 解压并调用 `merge_attn_states` 合并局部 LSE，防止一次性展开长前缀导致 OOM |

这两套实现共同揭示了一个容易被忽略的工程事实：**Chunked Prefill 下的显存上限保护同样关键**。即使某些长前缀请求在 FLOPs 上适合走未吸收 MHA，如果把 $100\text{K}$ 历史 token 一次性通过 `kv_b_proj` 展开为 $128$ 头完整 $K, V$，仅临时缓冲区就会吃掉超过 $6\text{ GiB}$ 显存并触发 OOM。因此 SGLang 的 `MHA_CHUNKED_KV` 与 vLLM 的 `_compute_prefill_context` 都以固定大小的工作区按块解压前缀潜向量，再借助 FlashAttention 的在线 Log-Sum-Exp（LSE）归约公式把各块注意力输出无损拼接。

### 4.3 未吸收态与吸收态 MLA 核心前向对照代码

下面的精简 PyTorch 实现对照 `deepseek-ai/DeepSeek-V3` 的 `inference/model.py` 与 vLLM `mla_attention.py`，展示同一组模型权重如何分别执行未吸收 MHA Prefill 与吸收态 MQA-128 Decode，并保持输出数值严格等价：

```python title="mla_dual_mode_reference.py"
import math
import torch
import torch.nn.functional as F


def mla_dual_mode_step(
    q_nope: torch.Tensor,      # [B, S_q, H, d_h]       (e.g. d_h=128)
    q_pe: torch.Tensor,        # [B, S_q, H, d_r]       (already RoPE-applied, d_r=64)
    kv_cache: torch.Tensor,    # [B, S_kv, d_c]         (normed c_KV, d_c=512)
    pe_cache: torch.Tensor,    # [B, S_kv, d_r]         (already RoPE-applied shared k_R)
    w_uk: torch.Tensor,        # [H, d_h, d_c]          (from kv_b_proj key slice)
    w_uv: torch.Tensor,        # [H, d_v, d_c]          (from kv_b_proj value slice)
    w_o: torch.Tensor,         # [d_model, H * d_v]
    mode: str = "absorb",      # "unabsorbed" (Prefill) or "absorb" (Decode / Prefix-Hit)
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference forward comparing unabsorbed MHA vs absorbed MQA-128 MLA."""
    d_h = q_nope.shape[-1]
    d_r = q_pe.shape[-1]
    scale = 1.0 / math.sqrt(d_h + d_r)

    if mode == "unabsorbed":
        # Prefill: expand latent KV into full multi-head K_C and V_C (d_qk=192, d_v=128)
        k_nope = torch.einsum("btc,hdc->bthd", kv_cache, w_uk)
        v = torch.einsum("btc,hvc->bthv", kv_cache, w_uv)
        k_pe = pe_cache.unsqueeze(2).expand(-1, -1, q_nope.shape[2], -1)

        q = torch.cat([q_nope, q_pe], dim=-1)
        k = torch.cat([k_nope, k_pe], dim=-1)
        scores = torch.einsum("bshd,bthd->bsht", q, k) * scale
        if attn_mask is not None:
            scores = scores + attn_mask
        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        out = torch.einsum("bsht,bthv->bshv", probs, v)

    elif mode == "absorb":
        # Decode / prefix-hit extend: absorb W_UK into Q, run MQA-128 directly on 576D cache
        q_absorbed = torch.einsum("bshd,hdc->bshc", q_nope, w_uk)
        q_mqa = torch.cat([q_absorbed, q_pe], dim=-1)       # [B, S_q, H, 576]
        k_mqa = torch.cat([kv_cache, pe_cache], dim=-1)     # [B, S_kv, 576] (1 shared KV head)

        scores = torch.einsum("bshc,btc->bsht", q_mqa, k_mqa) * scale
        if attn_mask is not None:
            scores = scores + attn_mask
        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q_nope.dtype)

        # Latent weighted sum (d_v=512), then factored W_UV up-projection (avoids 3.73x fused W_O bloat)
        o_latent = torch.einsum("bsht,btc->bshc", probs, kv_cache)
        out = torch.einsum("bshc,hvc->bshv", o_latent, w_uv)

    else:
        raise ValueError(f"Unsupported mode: {mode}")

    return F.linear(out.flatten(2), w_o)
```

代码中的两次 `einsum` 清晰对应生产引擎中的核心算子映射：`torch.einsum("bshd,hdc->bshc", q_nope, w_uk)` 对应 SGLang / vLLM 中的 `torch.bmm(q_nope, W_UK_T)`，`q_mqa` 与 `k_mqa` 之间的 MQA-128 潜空间注意力对应 `flash_mla_with_kvcache`，而离开核心注意力后的 `torch.einsum("bshc,hvc->bshv", o_latent, w_uv)` 则对应分步 `torch.bmm(o_latent, W_UV)` 后再接入输出线性层 `out_proj`。

## 5. 站内延伸

MLA 的吸收态 MQA-128 结构不仅解决了稠密长上下文的 Decode 带宽墙，也是 DeepSeek 后续稀疏注意力与百万上下文架构的直接前提：

- **动态稀疏注意力如何复用吸收态 MLA**：在 [DeepSeek Sparse Attention 拆解：为什么动态稀疏注意力必须落在 MLA 的 MQA 模式下](/post/deepseek-sparse-attention-mla-kernel) 中，我们分析了 DeepSeek-V3.2 如何基于吸收态 MLA 的单槽共享 KV 缓存，使 128 个查询头共享同一份 Top-$k$ gather 流量，避免离散稀疏访问打满 HBM 带宽。
- **从潜空间吸收走向原生共享 K=V 与百万上下文**：在 [DeepSeek-V4 混合注意力机制拆解：CSA、HCA 与百万上下文 KV Cache 压缩](/post/deepseek-v4-csa-hca-hybrid-attention) 中，可以对照 DeepSeek-V4 如何进一步去掉 $\mathbf{W}^{UK}/\mathbf{W}^{UV}$ 的展开与吸收切换，直接以原生单头 `K=V` 底座叠加序列维重叠压缩。
- **前缀缓存命中如何与 MLA 双路径协作**：在 [SGLang RadixAttention 与 Radix KV Cache 机制拆解](/post/sglang-radix-kv-cache) 中，详细梳理了基数树如何在主机侧管理分页物理槽位与引用计数锁，正是它提供了上文 SGLang 根据命中前缀长度在吸收态 `MLA` 与 `MHA_CHUNKED_KV` 间切换的输入元数据。

## 参考文献

1. DeepSeek-AI. **[DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434)**. arXiv:2405.04434, 2024. — Section 2.1 首次提出 Multi-Head Latent Attention（MLA）、解耦 RoPE 与推理矩阵吸收思想。
2. DeepSeek-AI. **[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)**. arXiv:2412.19437, 2024. — Section 2.1（Equations 1–11）给出 671B 模型完整 MLA 维度配置与前向方程。
3. DeepSeek-AI. **[DeepSeek-V3 Official Inference Implementation](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/model.py)**. GitHub (`9b4e978`), 2025. — `class MLA` 给出 `naive` 未吸收态与 `absorb` 吸收态对照实现、`RMSNorm` 缓存位置及 YaRN `mscale` 修正细节。
4. Jiashi Li, Shengyu Liu, Yuanhang Sun. **[FlashMLA: Efficient MLA Decoding Kernels](https://github.com/deepseek-ai/FlashMLA)** & **[A Deep-Dive Into the New Flash MLA Kernel](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/docs/20250422-new-kernel-deep-dive.md)**. GitHub (`ba89a34` / `98cea92`), 2025–2026. — 阐明 MQA-128 算术强度分析、Hopper 寄存器约束下的 Seesaw 调度、Split-KV Tile 调度及 FP8/FP4 缓存布局演进。
5. SGLang Team. **[SGLang DeepSeek MLA Backend Handler & Forward Methods](https://github.com/sgl-project/sglang/blob/a879a021659c207322927dc82c505f5f8d6e9274/python/sglang/srt/models/deepseek_common/attention_backend_handler.py)**. GitHub (`a879a02`), 2026. — 核验 `MHA`、`MHA_ONE_SHOT`、`MHA_CHUNKED_KV` 与吸收态 `MLA` 的分流阈值与实现细节。
6. vLLM Team. **[vLLM Common MLA Attention Implementation](https://github.com/vllm-project/vllm/blob/42c5c580c7faeb5b047055389ba32fcd54f8f4dd/vllm/model_executor/layers/attention/mla_attention.py)**. GitHub (`42c5c58`), 2026. — 核验 `split_decodes_and_prefills`、`process_weights_after_loading`、`forward_mha`/`forward_mqa` 与 `_compute_prefill_context` 分块工作区 LSE 合并逻辑。
7. Noam Shazeer. **[Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150)**. arXiv:1911.02150, 2019. — 提出 Multi-Query Attention（MQA），分析自回归解码阶段 KV 访存带宽瓶颈。
8. Joshua Ainslie et al. **[GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)**. EMNLP 2023 / arXiv:2305.13245, 2023. — 提出 Grouped-Query Attention（GQA），在 MHA 与 MQA 之间建立 KV 共享与质量的折中基线。
