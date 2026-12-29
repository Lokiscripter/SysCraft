---
title: "DeepSeek-V4 混合注意力机制：CSA、HCA 与百万上下文 KV Cache 压缩"
subtitle: "共享 K=V 底座、门控压缩池化、V4-Pro 与 V4-Flash 实现对照、KV 占用核算及 V4.1-Flash 的 CSA2 演进"
date: "2026-12-11"
updated: "2026-12-29"
category: "model-architecture"
keywords: ["CSA", "HCA", "KV Cache", "稀疏注意力", "DSA"]
summary: "上下文从 128K 扩展到 1M 时，DSA 的全序列索引扫描与单请求 KV 容量成为新瓶颈。本文结合 DeepSeek-V4 与 V4.1-Flash 论文及上游源码，说明共享 K=V 底座、CSA 与 HCA 混合注意力、1M 长度下的 KV 与 FLOPs 核算，以及 V4.1-Flash 向 CSA2 的演进。"
featured: false
---

在 [DeepSeek Sparse Attention（DSA）](/post/deepseek-sparse-attention-mla-kernel) 中，我们分析了 DeepSeek-V3.2 如何把动态 Top-$k$ 稀疏注意力落在 MLA 的 MQA 吸收模式下。这一设计将核心注意力复杂度从 $O(L^2)$ 压到 $O(Lk)$。但上下文长度扩大 8 倍、从 $128\text{K}$ 推向 $1\text{M}$ 即 $1{,}048{,}576$ tokens 时，DSA 的两项线性开销重新主导了推理成本。

第一，前端索引器算力随 $L$ 线性膨胀。DSA 的 Lightning Indexer 仍须扫描全部历史位置。按 DeepSeek-V3.2 的 61 层配置（$H^I = 64, d^I = 128$）核算，$1\text{M}$ 上下文下单步解码仅索引器打分就消耗 $1{,}048\text{ GFLOPs}$ 的 FP8 算力。这超过 37B 激活主干矩阵乘（约 $74\text{ GFLOPs}$）一个数量级。

第二，全局 KV Cache 容量随 $L$ 线性膨胀。DSA 将单 token 单层缓存压至 $656 + 132 = 788\text{ B}$，但没有沿序列维度压缩。61 层合计 $48{,}068\text{ B/token}$。单条 $1\text{M}$ 请求的 KV Cache 就占用约 $50.4\text{ GB}$，折合 $46.9\text{ GiB}$，直接挤压 HBM 并发批量与磁盘前缀缓存容量。

DeepSeek-V4 对应论文 `arXiv:2606.19348`，将序列压缩与稀疏选择正交组合并在层间分工。该系列包含 1.6T 总参、49B 激活的 `DeepSeek-V4-Pro` 与 284B 总参、13B 激活的 `DeepSeek-V4-Flash`。所有层共用单头共享 `K = V` 的 MQA 底座与局部滑动窗口 SWA。在全局分支上，模型交错排布 **CSA**（Compressed Sparse Attention，`c4a`）与 **HCA**（Heavily Compressed Attention，`c128a`）。五个月后，DeepSeek-V4.1-Flash（`arXiv:2609.19969`）进一步在层维度共享 KV 与稀疏索引，演进为纯 **CSA2** 架构。

为便于对照 `DeepSeek-V4-Pro` 与 `DeepSeek-V4-Flash` 官方 `config.json` 及公开源码，下文统一采用以下符号约定：

| 符号 | 含义 | V4-Pro / V4-Flash 取值 |
| :--- | :--- | :--- |
| $d$ / $n_h$ / $n_{kv}$ / $c$ | 隐藏维度 / 查询头数 / KV 头数 / 头维度 | Pro $7168$ / $128$ / $1$ / $512$，Flash $4096$ / $64$ / $1$ / $512$ |
| $d_c$ / $d_r$ | 查询低秩维度 / 尾部 RoPE 维度 | Pro $1536$ / $64$，Flash $1024$ / $64$ |
| $g$ / $d_g$ / $n_{\mathrm{win}}$ | 输出分组数 / 每组中间维度 / 局部滑动窗口 | Pro $16$ / $1024$ / $128$，Flash $8$ / $1024$ / $128$ |
| $m$ / $n_h^I$ / $c^I$ / $k$ | CSA 压缩率 / 索引器头数 / 索引器头维 / 稀疏预算 | $4$ / $64$ / $128$ / Pro $1024$ · Flash $512$ |
| $m'$ | HCA 压缩率 | $128$ |

## 1. 注意力共享底座：Shared K=V、双侧 Partial RoPE 与分组输出

DeepSeek-V4 的三类注意力层——纯 SWA、CSA 与 HCA——共用同一套底层计算底座。这套底座面向两项工程约束：将每条 KV 槽位压成单头共享以维持 MQA 的高算术强度，以及在 $c = 512$ 宽头维度下控制位置编码泄漏与输出投影参数量。

### 1.1 Shared K=V（MQA）与 Q/KV 归一化

与 DeepSeek-V3 的 MLA 不同，DeepSeek-V4 不再通过 $\mathbf{W}^{UK}, \mathbf{W}^{UV}$ 在潜空间和展开态之间切换。每层固定只维护 **1 个共享的键值头**，对应 `num_key_value_heads = 1`。同一个 $c = 512$ 维向量同时充当注意力计算的 Key 与 Value。

对于输入隐状态 $\mathbf{h}_t \in \mathbb{R}^{d}$，查询侧保留低秩压缩路径，局部 SWA 分支单路投影出 512 维共享 KV：

$$
\mathbf{c}_t^Q = \mathrm{RMSNorm}\!\left(\mathbf{h}_t \mathbf{W}^{DQ}\right) \in \mathbb{R}^{d_c}, \qquad \tilde{\mathbf{q}}_{t,i} = \mathrm{RMSNorm}_{\text{unweighted}}\!\left(\left[\mathbf{c}_t^Q \mathbf{W}^{UQ}\right]_i\right) \in \mathbb{R}^{c}
$$

$$
\tilde{\mathbf{c}}_t^{\mathrm{SWA}} = \mathrm{RMSNorm}\!\left(\mathbf{h}_t \mathbf{W}^{KV,\mathrm{SWA}}\right) \in \mathbb{R}^{c}
$$

核对官方参考实现 `DeepSeek-V4-Pro/inference/model.py` 与 `huggingface/transformers` 的 `modeling_deepseek_v4.py`，可以看到两处归一化细节。

第一，展开后的每个查询头使用无参数 `RMSNorm`。低秩潜向量 $\mathbf{c}_t^Q$ 经过带可学习缩放权重的 `RMSNorm`，而各头查询 $\mathbf{q}_{t,i}$ 在施加 RoPE 前执行无权重 `RMSNorm`，即 `q * rsqrt(mean(q^2) + eps)`。SWA 侧的 $\tilde{\mathbf{c}}_t^{\mathrm{SWA}}$ 与压缩器输出的 $\mathbf{c}_s^{\mathrm{Comp}}$ 则各自经过带权重的 `RMSNorm(512)`。

第二，配合 Muon 优化器时省去了 QK-Clip。论文第 2.4 节指出，Query 与 KV 条目在点积前均已做 `RMSNorm`，注意力 logits 的幅值直接受控。因此训练采用 Muon 优化器时，不再需要像 Kimi K2 那样额外引入 QK-Clip 裁剪机制。

### 1.2 Partial RoPE、输出逆旋转与双频 YaRN 配置

DeepSeek-V4 对每个 $c = 512$ 维查询向量与 KV 条目，仅在最后 $d_r = 64$ 维施加交错配对（相邻奇偶维配对）的 Partial RoPE。

共享 `K = V` 会引入一项副作用。为了编码相对位置，Key 必须乘上旋转矩阵 $\mathbf{R}_{p_s}$。由于同一个向量也被用作 Value，加权求和得到的注意力输出尾部 64 维会混入历史位置的绝对旋转相位 $\mathbf{R}_{p_s}$：

$$
\mathbf{o}_{t,i}^{\mathrm{rot,raw}} = \sum_{s} \alpha_{t,s}^{(i)}\, \mathbf{R}_{p_s}\, \mathbf{c}_{s}^{\mathrm{rot}}
$$

上下文扩展到 $1\text{M}$ 后，绝对旋转角会破坏下游线性层对位置平移的泛化。DeepSeek-V4 在核心注意力输出后，对每个头 $\mathbf{o}_{t,i}$ 的尾部 64 维再施加一次位置 $-t$ 的逆旋转 $\mathbf{R}_{-t} = \mathbf{R}_{t}^\top$，对应源码中的 `apply_rotary_emb(o[..., -rd:], freqs_cis, inverse=True)`：

$$
\mathbf{o}_{t,i}^{\mathrm{rot}} = \mathbf{R}_{-t} \sum_{s} \alpha_{t,s}^{(i)}\, \mathbf{R}_{p_s}\, \mathbf{c}_{s}^{\mathrm{rot}} = \sum_{s} \alpha_{t,s}^{(i)}\, \mathbf{R}_{p_s - t}\, \mathbf{c}_{s}^{\mathrm{rot}}
$$

施加逆旋转后，注意力打分 $(\mathbf{R}_t \mathbf{q}_{t,i}^{\mathrm{rot}})^\top (\mathbf{R}_{p_s} \mathbf{c}_s^{\mathrm{rot}}) = (\mathbf{q}_{t,i}^{\mathrm{rot}})^\top \mathbf{R}_{p_s - t} \mathbf{c}_s^{\mathrm{rot}}$ 只依赖相对距离 $p_s - t$。Value 聚合后的输出尾部 64 维也严格还原为相对位置函数。

源码针对频率与位置索引区分了两套 RoPE 配置。纯 SWA 层对应 `compress_ratio = 0`，采用基础频率 $\theta = 10{,}000$ 且**不启用 YaRN 缩放**，因为其注意力范围恒定不超过 128 个局部 token。

CSA 与 HCA 层对应 `compress_ratio ∈ {4, 128}`，层内主查询、局部 SWA KV、压缩主 KV 与索引器 Q/K 共享同一套 YaRN RoPE。该配置基频为 $\theta_{\mathrm{comp}} = 160{,}000$，原始上下文长度 $65{,}536$，缩放因子 $\mathrm{factor} = 16$，覆盖 $1{,}048{,}576$ 位置。同时设置 $\beta_{\mathrm{fast}} = 32$、$\beta_{\mathrm{slow}} = 1$ 与 `attention_factor = 1.0`，不乘 YaRN 默认的 `mscale`。第 $s$ 个 0-based 压缩块分配当前窗口**首个 token 的位置** $p_s = s \cdot m$ 或 $s \cdot m'$。

### 1.3 Learnable Attention Sink 与分组输出投影

在核心注意力归一化阶段，DeepSeek-V4 为每个注意力头附加一个可学习的标量偏置 $z'_h \in \mathbb{R}$，以 FP32 存储。算子直接将 $\exp(z'_h)$ 并入 Softmax 分母，不对应任何实际 Value 向量：

$$
\alpha_{t,s}^{(h)} = \frac{\exp\!\left(z_{t,s}^{(h)}\right)}{\sum_{u \in \mathcal{V}_t} \exp\!\left(z_{t,u}^{(h)}\right) + \exp\!\left(z'_h\right)}
$$

其中 $\mathcal{V}_t$ 为查询 $t$ 可见的全部 KV 集合，即局部 SWA 与压缩分支之和。该项等价于给每个头挂接一个零值虚拟槽位，使有效注意力权重和 $\sum_{u \in \mathcal{V}_t} \alpha_{t,u}^{(h)} \in (0, 1)$ 可按需趋近于 $0$。模型在无需提取远端信息时，不必把多余概率倾倒到 BOS 或首块条目上。

输出侧则针对宽头维度引入了低秩分组分解。在 `V4-Pro` 中，单层拼接后的注意力输出维度达到 $n_h \cdot c = 128 \times 512 = 65{,}536$。若直接连接稠密矩阵 $\mathbf{W}^O \in \mathbb{R}^{65536 \times 7168}$，单层就需要 $469.8\text{M}$ 参数，61 层合计达到 $28.7\text{B}$。

DeepSeek-V4 采用**分组输出投影**（Grouped Output Projection）压缩这部分参数。它将 $n_h$ 个头均分为 $g$ 组，其中 `V4-Pro` 设 $g=16$、`V4-Flash` 设 $g=8$，每组固定为 8 头共 $4096$ 维。各组先经块对角矩阵 $\mathbf{W}^{O,a}$ 压到 $d_g = 1024$ 维，再拼接为 $g \cdot d_g$ 维经 $\mathbf{W}^{O,b}$ 映射回 $d$ 维。该分解使 `V4-Pro` 单层输出投影参数从 $469.8\text{M}$ 降至 $184.5\text{M}$，缩减 $2.55\times$。`V4-Flash` 则从 $134.2\text{M}$ 降至 $67.1\text{M}$，缩减 $2.0\times$。

## 2. CSA（Compressed Sparse Attention）：重叠压缩与压缩域稀疏检索

CSA 在推理代码与配置中常称 `c4a`，负责在长上下文中提供细粒度稀疏召回。它先把序列每 $m = 4$ 个 token 压成 1 条全局 KV 条目，再在压缩序列上运行 Lightning Indexer 与 Top-$k$ 选择。最后，引擎把选中条目与未压缩的局部 SWA 分支拼接，送入核心 MQA 注意力。

### 2.1 双流重叠门控压缩算子（$m = 4$）

直接把序列切成互不重叠的 4-token 块做池化，容易在块边界割裂跨越相邻 4 个 token 的短语或代码标识符。CSA 改为使用步长 $m = 4$、感受野 $2m = 8$ 的**双流重叠门控压缩**。

给定输入序列 $\mathbf{H} \in \mathbb{R}^{n \times d}$，CSA 先用四组线性投影生成两路候选 KV 条目 $\mathbf{C}^a, \mathbf{C}^b \in \mathbb{R}^{n \times c}$ 与两路门控打分 $\mathbf{Z}^a, \mathbf{Z}^b \in \mathbb{R}^{n \times c}$（论文公式 8–11）：

$$
\mathbf{C}^a = \mathbf{H}\mathbf{W}^{aKV},\quad \mathbf{C}^b = \mathbf{H}\mathbf{W}^{bKV},\qquad \mathbf{Z}^a = \mathbf{H}\mathbf{W}^{aZ},\quad \mathbf{Z}^b = \mathbf{H}\mathbf{W}^{bZ}
$$

模块引入两组可学习块内位置偏置 $\mathbf{B}^a, \mathbf{B}^b \in \mathbb{R}^{m \times c}$，源码称 `ape`。第 $i$ 个压缩条目 $\mathbf{C}_i^{\mathrm{Comp}} \in \mathbb{R}^c$ 融合当前窗口 $[mi,\, m(i+1)-1]$ 的 $a$ 路与前一窗口 $[m(i-1),\, mi-1]$ 的 $b$ 路，沿 $2m = 8$ 个候选位置逐通道执行 Softmax 加权求和：

$$
\left[\mathbf{S}^a_{mi:m(i+1)-1};\, \mathbf{S}^b_{m(i-1):mi-1}\right] = \operatorname{Softmax}_{\text{row}}\!\left(\left[\mathbf{Z}^a_{mi:m(i+1)-1} + \mathbf{B}^a;\; \mathbf{Z}^b_{m(i-1):mi-1} + \mathbf{B}^b\right]\right)
$$

$$
\mathbf{C}_i^{\mathrm{Comp}} = \sum_{j=mi}^{m(i+1)-1} \mathbf{S}_j^a \odot \mathbf{C}_j^a + \sum_{j=m(i-1)}^{mi-1} \mathbf{S}_j^b \odot \mathbf{C}_j^b
$$

当 $i = 0$ 时不存在前序窗口，算子将 $\mathbf{Z}^b_{-m:-1}$ 置为 $-\infty$、$\mathbf{C}^b_{-m:-1}$ 置为 $0$，使首块仅在自身 $m$ 个 token 上归一化。每个 token 的隐状态在计算相邻两块时分别走 $a$ 路与 $b$ 路。因此窗口宽度虽为 $2m = 8$，输出序列长度仍严格压缩为 $\lfloor n / m \rfloor = n / 4$。

> [!NOTE] 论文记号与官方实现中的通道拼接顺序
> 在 `DeepSeek-V4-Pro/inference/model.py` 的 `Compressor.overlap_transform` 和 `huggingface/transformers` 的 `compress_kv` 中，两路投影合并存储在宽度为 $2c$ 的张量里。**前半通道 `[:c]` 对应前序重叠窗口**（论文中的 $b$ 路），**后半通道 `[c:]` 对应当前窗口**（论文中的 $a$ 路）。压缩汇聚统一在 FP32 下完成，随后经 `RMSNorm(c)`、在起始位置 $i \cdot m$ 施加尾部 64 维 RoPE，再量化写入 KV Cache。

### 2.2 压缩域 Lightning Indexer 与 FP4 量化

获得主路径压缩 KV $\mathbf{C}^{\mathrm{Comp}} \in \mathbb{R}^{(n/m)\times c}$ 后，CSA 在压缩空间上部署 Lightning Indexer。它的打分形式沿用 DSA，针对 $1\text{M}$ 场景做了两项关键改动。

#### 独立的压缩索引键

Indexer 自带一套头维度 $c^I = 128$ 的重叠压缩器，与主压缩器同构（$m = 4$、开启重叠、`RMSNorm(128)` 与 Partial RoPE）。它将隐状态压成单头共享的压缩索引键 $\mathbf{K}^{\mathrm{IComp}} \in \mathbb{R}^{(n/m) \times c^I}$。索引查询 $\mathbf{q}_{t,1\dots n_h^I}^I$ 共 $n_h^I = 64$ 头，与主注意力共享低秩潜向量 $\mathbf{c}_t^Q$ 并经 $\mathbf{W}^{IUQ}$ 投影得到。

#### Hadamard 旋转、MXFP4 点积与 BF16 索引分

后训练引入量化感知训练（QAT）后，Indexer 的 $\mathbf{q}_{t,h}^I$ 与 $\mathbf{K}_s^{\mathrm{IComp}}$ 先经过快速 Hadamard 变换分散通道离群值。随后算子以 OCP MXFP4（E2M1，每 32 通道配 1 个 UE8M0 缩放因子）缓存、加载并计算点积。聚合权重 $\mathbf{w}_t^I = \mathbf{h}_t \mathbf{W}^w$ 乘以 $(c^I)^{-1/2} (n_h^I)^{-1/2}$ 缩放：

$$
I_{t,s} = \sum_{h=1}^{n_h^I} w_{t,h}^I \cdot \mathrm{ReLU}\!\left(\mathbf{q}_{t,h}^I \cdot \mathbf{K}_s^{\mathrm{IComp}}\right), \qquad \mathcal{C}_t^{\mathrm{SprsComp}} = \left\{\mathbf{C}_s^{\mathrm{Comp}} \;\middle|\; I_{t,s} \in \mathrm{Top}\text{-}k\!\left(I_{t,:}\right)\right\}
$$

论文第 4.2.1 节披露，把索引分 $I_{t,:}$ 从 FP32 量化到 BF16 后，Top-$k$ 选择算子提速 $2\times$，同时保持 $99.7\%$ 的 KV 条目召回率。

将索引空间压缩 $4\times$ 并叠加 FP4 运算后，单层 CSA Indexer 在 $1\text{M}$ 上下文上的等效 FP8 计算量降至 DSA 同头数 Indexer 的 $1/8$。再加上全模型只有约一半层是 CSA，整体索引计算开销降幅超过一个数量级。

### 2.3 局部 SWA 分支拼接与严格因果边界

压缩块 $\mathbf{C}_s^{\mathrm{Comp}}$ 聚合了窗口 $[sm,\, (s+1)m - 1]$ 内的全部 $m$ 个 token。如果查询 $t$ 所在的当前块尚未填满，该块就不能对 $t$ 可见，否则会引入未来 token 泄漏。在 0-based 索引下，查询位置 $t$ 可访问的压缩块必须满足**块尾不超过当前位置**：

$$
(s + 1)m - 1 \le t \quad\Longleftrightarrow\quad s < \left\lfloor \frac{t + 1}{m} \right\rfloor
$$

论文正文按 1-based 计数写作 $s < \lfloor t / m \rfloor$。在 0-based 的官方推理代码 `model.py`、`transformers` 与 `vLLM` 中，实现均严格执行 `s < (t + 1) // m`。以 $m = 4$ 为例，块 0 覆盖 token $0\dots 3$。在 $t = 0, 1, 2$ 时该块尚未闭合，Indexer 输出哨兵 `-1`。从 $t = 3$ 起块 0 闭合，变为因果可见。

这一边界也决定了为什么 CSA 与 HCA 每层都必须并接一条**未压缩的局部滑动窗口（SWA，$n_{\mathrm{win}} = 128$）分支**。局部 SWA 既补齐了当前未闭合压缩块内部（最多 $m - 1$ 或 $m' - 1$ 个 token）的因果盲区，又为近邻词法与语法依赖保留无损单 token 分辨率。进入核心 MQA 算子前，引擎将局部 SWA KV 与选中的压缩 KV 沿序列维拼接为统一序列，再共用同一套 Sink Softmax 与输出逆旋转。

![DeepSeek-V4 层间交错编排与 CSA、HCA 端到端注意力数据流对比](./assets/deepseek-v4-csa-hca-architecture.svg)

## 3. HCA（Heavily Compressed Attention）：高压缩率稠密全局上下文

如果模型只部署 CSA 稀疏层，每层在 $1\text{M}$ 上下文中至多读取 $k = 1024$（Pro）或 $512$（Flash）个 4-token 压缩块，只覆盖 $4\text{K}$ 或 $2\text{K}$ 个远端 token，完全依赖 Indexer 选点。面对跨文档摘要、全局统计或多跳线索聚合任务时，索引器一旦漏选关键片段，稀疏层就无法弥补。

### 3.1 非重叠重压缩算子（$m' = 128$）与无 Indexer 设计

HCA（`c128a`）采取相反的权衡：**以高压缩率 $m' = 128$ 换取无索引器的全量稠密覆盖**。

HCA 省去了 CSA 的双流重叠分支。算子对原始隐状态 $\mathbf{H} \in \mathbb{R}^{n \times d}$ 做单路投影 $\mathbf{C} = \mathbf{H}\mathbf{W}^{KV} \in \mathbb{R}^{n \times c}$ 与 $\mathbf{Z} = \mathbf{H}\mathbf{W}^{Z} \in \mathbb{R}^{n \times c}$，再配合单个位置偏置矩阵 $\mathbf{B} \in \mathbb{R}^{m' \times c}$，在互不重叠的 128-token 窗口上执行门控加权池化（论文公式 18–21）：

$$
\mathbf{S}_{m'i : m'(i+1)-1} = \operatorname{Softmax}_{\text{row}}\!\left(\mathbf{Z}_{m'i : m'(i+1)-1} + \mathbf{B}\right), \qquad \mathbf{C}_i^{\mathrm{Comp}} = \sum_{j=m'i}^{m'(i+1)-1} \mathbf{S}_j \odot \mathbf{C}_j
$$

序列压缩为原来的 $1/128$ 后，即使上下文达到 $1\text{M}$（$1{,}048{,}576$ tokens），全序列也仅剩 $8{,}192$ 个压缩条目。算子直接对这 $8{,}192$ 个单头共享条目执行 MQA 稠密注意力，无需维护任何 Indexer 权重、缓存或 Top-$k$ 排序算子。与 CSA 相同，HCA 层同样拼接未压缩的 128-token 局部 SWA 分支，以覆盖当前未满 128 个 token 的尾块。

### 3.2 CSA 与 HCA 机制对照

下表汇总了 DeepSeek-V4 同一套 Shared K=V 底座下，CSA 与 HCA 两种全局注意力层的核心机制差异：

| 对比维度 | CSA（Compressed Sparse Attention, `c4a`） | HCA（Heavily Compressed Attention, `c128a`） |
| :--- | :--- | :--- |
| 序列压缩率 | $m = 4$（1M → 262,144 块） | $m' = 128$（1M → 8,192 块） |
| 压缩窗口形态 | 双流重叠（感受野 $2m = 8$，步长 $4$，$C^a/C^b$） | 单流非重叠（感受野 $m' = 128$，步长 $128$） |
| 压缩器投影宽度 | `wkv`/`wgate` 各 $2c = 1024$ 维（+ 索引器压缩器 $2c^I = 256$） | `wkv`/`wgate` 各 $c = 512$ 维，无索引器 |
| 全局访问方式 | Lightning Indexer（MXFP4）打分 + Top-$k$ 稀疏读取 | 对全部已闭合压缩块直接做稠密 MQA |
| 1M 单步参与条目数 | $n_{\mathrm{win}} + k = 128 + 1024 = 1{,}152$（Pro） / $640$（Flash） | $n_{\mathrm{win}} + L/m' = 128 + 8{,}192 = 8{,}320$ |
| 单层单 token 全局 KV 均摊 | $(584 + 68) / 4 = 163.0\text{ B/tok}$ | $584 / 128 = 4.56\text{ B/tok}$ |
| 能力分工 | 细粒度检索、精确事实定位与代码符号召回 | 无遗漏全局上下文摘要与低显存粗粒度覆盖 |

## 4. 层间交错编排、KV Cache 与 1M 解码算力核算

### 4.1 V4-Pro 与 V4-Flash 的真实层编排与规格对照

核对 HuggingFace 官方 `config.json` 中的 `compress_ratios` 数组与 `transformers` 的 `DeepseekV4Config`，两个公开规格的层间编排有一处容易忽略的差别。

`DeepSeek-V4-Pro` 包含 61 层主干与 1 层 MTP，其 `compress_ratios` 为 `[128, 128, 4, 128, 4, 128, ..., 4]`，MTP 层为 `0`。前两层（Layer 0–1）直接以 **HCA** 起步，第 2 至 60 层严格按 `CSA → HCA` 交替排布，全模型共 **30 层 CSA + 31 层 HCA**，主干不含纯 SWA 层。

`DeepSeek-V4-Flash` 包含 43 层主干与 1 层 MTP，其 `compress_ratios` 为 `[0, 0, 4, 128, 4, 128, ..., 4]`，MTP 层为 `0`。前两层（Layer 0–1）以**纯 SWA** 起步，第 2 至 42 层按 `CSA → HCA` 交替排布，全模型共 **2 层纯 SWA + 21 层 CSA + 20 层 HCA**。

将 DeepSeek-V3.2（DSA）、DeepSeek-V4 两个规格与后续的 DeepSeek-V4.1-Flash（CSA2）并列对照，可以看出注意力超参的完整演进脉络：

| 规格项 | DeepSeek-V3.2 (DSA) | DeepSeek-V4-Pro | DeepSeek-V4-Flash | DeepSeek-V4.1-Flash (CSA2) |
| :--- | :---: | :---: | :---: | :---: |
| 总参数 / 激活参数 | 671B / 37B | 1.6T / 49B | 284B / 13B | 552B / 8B(P) · 16B(D) |
| 主干层数 $L$（+ MTP/DSpark） | 61（+1） | 61（+1） | 43（+1） | 40（20 Enc + 20 Dec） |
| 注意力层配比 | 61× DSA-MLA | 31× HCA + 30× CSA | 2× SWA + 21× CSA + 20× HCA | 2× SWA + 38× CSA2（仅 4 层存 KV） |
| 隐藏维度 $d$ / 头数 $n_h$ / 头维 $c$ | 7168 / 128 / 512+64 | 7168 / 128 / 512 | 4096 / 64 / 512 | 5120 / 64 / 512 |
| 局部窗口 $n_{\mathrm{win}}$ / RoPE 维 $d_r$ | 无 / 64 | 128 / 64 | 128 / 64 | 128 / 64 |
| 索引器 $n_h^I$ / $c^I$ / Top-$k$ | 64 / 128 / 2048 | 64 / 128 / 1024 | 64 / 128 / 512 | 32 / 128 / 512（+HSI 16K 池） |
| 主 KV 精度 / 索引 K 精度 | FP8+BF16 / FP8 | FP8+BF16 / MXFP4 | FP8+BF16 / MXFP4 | FP4(E2M1) / MXFP4 |

### 4.2 每 Token 全局 KV Cache 精确字节核算

结合 DeepSeek-V4 论文第 2.3.4 节与 `vllm/models/deepseek_v4/compressor.py` 的 `fp8_ds_mla` 分页布局，可以精确算出单条压缩 KV 与索引键的物理字节数。

单条主压缩 KV 条目宽 $c = 512$ 维。前 $448$ 维非 RoPE 分量采用 FP8 E4M3 存储，占 $448\text{ B}$。每 64 维一组配 7 个各占 $1\text{ B}$ 的 UE8M0 块缩放因子，加上 $1\text{ B}$ 对齐填充，共占 $8\text{ B}$。尾部 $64$ 维 RoPE 分量保留 BF16 精度，占 $128\text{ B}$。单条目合计 **$584\text{ Bytes}$**。

单条索引器压缩键条目宽 $c^I = 128$ 维，采用 MXFP4 格式。$128$ 维 E2M1 数据占 $64\text{ B}$，按每 32 维一组配备 4 个 UE8M0 缩放因子占 $4\text{ B}$。单条目合计 **$68\text{ Bytes}$**。

据此可以核算全模型随序列长度增长的**全局 KV Cache**，不含常量大小的 SWA 与尾块 State Cache。

61 层 DSA 的 DeepSeek-V3.2 每 token 占 $61 \times (656 + 132) = \mathbf{48{,}068\text{ B/token}}$，$1\text{M}$ 长度占 $50.40\text{ GB}$，即 $46.94\text{ GiB}$。

DeepSeek-V4-Pro 包含 30 层 CSA 与 31 层 HCA，每 token 的全局 KV 字节数为：

$$
\frac{30 \times (584 + 68)}{4} + \frac{31 \times 584}{128} = 4{,}890 + 141.44 = \mathbf{5{,}031.4\text{ B/token}}
$$

在 $1\text{M}$ 长度下，V4-Pro 全局 KV 占 **$5.28\text{ GB}$**，即 $4.91\text{ GiB}$，仅为 V3.2 的 **$10.5\%$**，压缩 $9.55\times$。对比同 61 层 BF16 GQA8 的 $249{,}856\text{ B/token}$，其占比仅为 **$2.01\%$**，与论文摘要「10% of KV cache vs V3.2」及第 2.3.4 节「约 2% of BF16 GQA8」吻合。

DeepSeek-V4-Flash 包含 2 层 SWA、21 层 CSA 与 20 层 HCA，每 token 的全局 KV 字节数为：

$$
\frac{21 \times (584 + 68)}{4} + \frac{20 \times 584}{128} = 3{,}423 + 91.25 = \mathbf{3{,}514.25\text{ B/token}}
$$

在 $1\text{M}$ 长度下，V4-Flash 全局 KV 占 **$3.68\text{ GB}$**，即 $3.43\text{ GiB}$，仅为 V3.2 的 **$7.3\%$**，压缩 $13.68\times$。这与 V4.1 论文图 1(b) 标注的 `3,514 B/token` 及较 V3.2 缩小 `13.7×` 精确一致。

这组字节核算同时暴露了一处结构特征。无论在 V4-Pro 还是 V4-Flash 中，CSA 层都占掉了全部全局 KV Cache 的 $97\%$ 以上：Pro 为 $4{,}890 / 5{,}031.4 = 97.2\%$，Flash 为 $3{,}423 / 3{,}514.25 = 97.4\%$。HCA 层的存储占比不到 $3\%$。这一集中分布正是后续 V4.1-Flash 转向跨层共享的主要动因。

### 4.3 1M 单 Token 解码 FLOPs 核算与长文本评测口径

下面按矩阵乘 $2 \times \text{MACs}$ 核算 $L = 1{,}048{,}576$ 位置上全模型单 token 解码的注意力算力。等效 FP8 口径沿用论文图 1 权重：主注意力 BF16 折算 $2\times$ FP8，V3.2 Indexer 原生 FP8 为 $1\times$，V4 Indexer 原生 FP4 折算 $0.5\times$ FP8。

| 模型（$L = 1\text{M}$ 单步解码） | 索引器原始 FLOPs（精度） | 核心注意力原始 FLOPs（CSA / HCA） | 全局 KV Cache（@1M） | 总单步等效 FP8 FLOPs（含激活主干） | 相对 V3.2 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **DeepSeek-V3.2（DSA, 61L）** | $1{,}048.0\text{ G}$（FP8） | $34.8\text{ G}$（Sparse MLA） | $50.40\text{ GB}$ | $\approx 1{,}157\text{–}1{,}192\text{ G}$ | $1.00\times$ |
| **DeepSeek-V4-Pro（61L）** | $128.8\text{ G}$（FP4） | $9.1\text{ G}$（CSA）+ $67.6\text{ G}$（HCA） | $5.28\text{ GB}$ | $\approx 316\text{ G}$（含 49B 主干） | **$27\%$（$\downarrow 3.7\times$）** |
| **DeepSeek-V4-Flash（43L）** | $90.2\text{ G}$（FP4） | $1.8\text{ G}$（CSA）+ $21.8\text{ G}$（HCA） | $3.68\text{ GB}$ | $\approx 118\text{ G}$（含 13B 主干） | **$10\%$（$\downarrow 9.8\times$）** |
| **DeepSeek-V4.1-Flash（40L）** | $22.0\text{ G}$（FP4, 含 HSI） | $3.2\text{ G}$（38× CSA2 + 2× SWA） | $0.93\text{ GB}$ | 论文解码曲线：4K→1M 仅增 $25\%$ | — |

在 `V4-Pro` 的 $1\text{M}$ 解码中，31 层 HCA 的稠密核心注意力消耗 $67.6\text{ G}$ BF16 FLOPs，折合 $135.2\text{ G}$ 等效 FP8。这超过了全部 30 层 CSA 索引器的 $64.4\text{ G}$ 等效 FP8 算力，因为 HCA 的条目数 $L/128 = 8{,}192$ 仍随 $L$ 线性增长。这是后续 V4.1-Flash 取消 HCA、引入层级稀疏索引器 HSI 的直接算力动因。

在质量侧，论文 Base 模型统一内部评测与 Max 推理模式的 $1\text{M}$ 上下文基准给出了对应实测结果。

在 1-shot Base 评测的 LongBench-V2 上，`DeepSeek-V3.2-Base` 得分 `40.2`，13B 激活的 `DeepSeek-V4-Flash-Base` 升至 `44.7`，`DeepSeek-V4-Pro-Base` 达到 `51.5`。

在 OpenAI MRCR 1M 的 MMR 指标与 CorpusQA 1M 的 ACC 指标统一复测下，`DeepSeek-V4-Pro-Max` 分别取得 `83.5` 与 `62.0`。该成绩高于 `Gemini-3.1-Pro-High` 的 `76.3` / `53.8`，低于 `Claude-Opus-4.6-Max` 的 `92.9` / `71.7`。论文的 MRCR 长度曲线显示，模型在 $128\text{K}$ 以内检索表现平稳，超过 $128\text{K}$ 后出现可见衰减，但在 $1\text{M}$ 处仍高于对照模型 `Gemini-3.1-Pro-High`。

## 5. 训练策略、推理缓存管理与上游开源落地

### 5.1 上下文扩展、两阶段稀疏切换与 FP4 QAT

DeepSeek-V4 论文第 3.3 节与第 4.2 节披露了与混合注意力直接相关的训练与量化配置。

#### 渐进上下文扩展与两阶段稀疏切换

`V4-Flash` 预训练 32T tokens，最大 batch size 为 75.5M tokens。`V4-Pro` 预训练 33T tokens，最大 batch size 为 94.4M tokens。两者序列长度均按 `4K → 16K → 64K → 1M` 分阶段扩展，采用样本级注意力掩码。

以 `V4-Flash` 为例，前 1T tokens 使用稠密注意力预热。切入 64K 长度时模型引入稀疏注意力：先经短阶段热身 CSA 的 Lightning Indexer，再在整个中后期保持稀疏训练。`V4-Pro` 延续相同的两阶段稀疏引入流程，仅前期稠密阶段更长。

#### 后训练 FP4 QAT 与确定性算子

后训练将混合 RL 替换为多教师全词表 On-Policy Distillation（OPD），并引入 MXFP4 QAT，同时覆盖 MoE 路由专家权重和 CSA 索引器 QK 路径。推理与 RL Rollout 直接执行原生 FP4 权重与索引器计算。训练反向则利用 FP8 E4M3 相比 FP4 E2M1 多出的 2 位指数范围，无损反量化后复用 FP8 训练管线。

针对稀疏注意力反向传播中 `atomicAdd` 引发的非确定性，训练内核为每个 SM 分配独立梯度累积缓冲，再执行全局确定性归约。解码阶段采用单 SM 与多 SM 协同的双内核设计，保持逐比特 Batch Invariance。

### 5.2 推理侧异构 KV Cache 拆分与磁盘前缀缓存

混合注意力打破了传统 PagedAttention「所有层页内 token 数与淘汰策略一致」的假设。CSA 每 4 个 token 生成 1 条压缩 KV 外加 1 条索引键，HCA 每 128 个 token 生成 1 条压缩 KV，SWA 只保留最近 128 个未压缩 token。尚未凑齐 $m$ 或 $m'$ 个的尾部 token，还必须缓存其原始压缩状态 `kv_state` 与 `score_state`。

论文第 3.5.1 节将推理侧显存拆分为两个异构池管理。

第一是按请求定长预分配的 **State Cache**。引擎把每层的 128-token SWA 窗口，以及 CSA/HCA 未闭合尾块的 FP32 压缩状态视为类似状态空间模型的定长状态。单请求 SWA 窗口在 Pro 上占约 $4.35\text{ MiB}$，在 Flash 上占约 $3.07\text{ MiB}$。未闭合尾块 FP32 状态在 Pro 上占约 $17.84\text{ MiB}$，在 Flash 上占约 $11.64\text{ MiB}$。这部分显存不随 $1\text{M}$ 上下文增长。

第二是按 $\operatorname{lcm}(m, m')$ 逻辑对齐的 **Paged KV Cache**。每个分页块覆盖 $\operatorname{lcm}(4, 128) = 128$ 个原始 token 或其整数倍。每个块内存放 $k_1 = 32$ 条 CSA 主 KV 与索引键，以及 $k_2 = 1$ 条 HCA 主 KV。稀疏注意力内核与页布局协同匹配，使不同层在同一逻辑块表下兼容不同的物理条目数。

![CSA 重叠压缩因果可见边界与推理侧 State Cache 及 Paged KV Cache 异构布局](./assets/deepseek-v4-causal-boundary-and-cache.svg)

在面向共享前缀复用的 SSD 持久化缓存上，压缩后的 CSA/HCA KV 体积小，可以直接全量落盘。命中前缀时，引擎读出所有已闭合压缩块，只重算末尾不足一整块的残留 token。存储压力主要来自每层都存在的未压缩 SWA KV，其全量体积约为压缩全局 KV 的 8 倍。论文第 3.5.2 节对比了三种落盘策略。

**Full SWA Caching** 为全部 token 持久化 SWA KV。命中时可以零重算，但写入量巨大，且命中只读取前缀末尾 $n_{\mathrm{win}}$ 个 token，SSD 写放大严重。

**Periodic Checkpointing** 每隔 $p$ 个 token 保存一份最近 $n_{\mathrm{win}}$ 个 token 的 SWA 快照。命中后加载最近快照并重算剩余尾巴，通过参数 $p$ 折中空间与算力。

**Zero SWA Caching** 完全不落盘 SWA KV。由于每层 SWA 依赖前一层最近 $n_{\mathrm{win}}$ 个 token，跨 $L$ 层精确还原需要重算前缀末尾 $n_{\mathrm{win}} \cdot L$ 个 token，例如 61 层乘 128 等于 $7{,}808$ tokens。

### 5.3 分布式训练下的 CP 跨界与变长 Sequence Packing 约束

超长上下文训练中，Context Parallelism（CP）把序列均匀切分到多个 rank，每个 rank 持有连续 $s$ 个 token。为减少 padding 浪费，一条序列通常通过 Sequence Packing 打包多个变长文档。两者叠加会给 CSA/HCA 带来两类边界冲突。

第一，压缩窗口可能跨 CP rank 截断。一个长度为 $m$ 或 $m'$ 的压缩块，以及 CSA 的重叠前窗，可能横跨 rank $i$ 末尾与 rank $i + 1$ 开头。

第二，变长打包导致各 rank 压缩产出长度不齐。同一条打包序列内不同文档必须各自独立压缩，绝不能跨文档混合 KV。每个文档末尾不足 $m$ 或 $m'$ 的残留 token 会被全局压缩器丢弃，仅由局部 SWA 覆盖。这使各 rank 实际生成的压缩条目数小于 $s / m$ 且互不相等。

DeepSeek-V4 论文第 3.4.3 节采用**两阶段 CP 通信**解决这两个约束。第一阶段，rank $i$ 只向 rank $i + 1$ 点对点发送末尾 $m$ 或 $m'$ 个未压缩 KV 条目。rank $i + 1$ 将其与本地 $s$ 个条目拼接后完成本地压缩，产出固定长度 $s/m + 1$ 的中间块并附带少量占位 padding。

第二阶段，所有 CP rank 对压缩后的条目执行 `All-Gather`。随后融合 `select-and-pad` 算子按文档边界重排结果，生成总长 $\texttt{cp\_size} \cdot (s/m)$、padding 统一沉尾的规整张量。工程实现中，结合 CP 与变长 Packing 的训练管线需要显式对齐文档切分边界，记录每个打包样本的局部起止偏移，并对压缩块索引做严格的文档内掩码隔离，防止跨样本串扰或负载倾斜。

### 5.4 上游开源框架落地核对

截至 2026 年 12 月 11 日，DeepSeek-V4 的 CSA/HCA 注意力与压缩器已在官方仓库及三大主流开源生态中落地。

#### 官方参考实现（`deepseek-ai/DeepSeek-V4-Pro/inference/`）

`model.py` 完整实现了 `Compressor`、`Indexer` 与 `Attention` 模块。其中 `Compressor` 包含 `overlap_transform` 与 decode 阶段 `kv_state`/`score_state` 增量滑窗。`Indexer` 包含 Hadamard 旋转与 FP4 模拟量化。`Attention` 实现 Shared K=V、Sink、输出逆旋转与 Grouped `wo_a`/`wo_b`。`kernel.py` 基于 TileLang 提供块级 FP8/FP4 量化、`fp8_gemm` 与带 `attn_sink` 的在线 Softmax 稀疏注意力 `sparse_attn_kernel`。

#### `huggingface/transformers`（`main` @ `62de98cebe`，2026-12-11）

`src/transformers/models/deepseek_v4/` 下的 `configuration_deepseek_v4.py` 与 `modeling_deepseek_v4.py` 原生实现了 `DeepseekV4Attention`、`DeepseekV4Compressor`、`DeepseekV4Indexer` 与 `DeepseekV4GroupedLinear`。缓存层通过 `DeepseekV4CSACache` 与 `DeepseekV4HCACache` 维护跨步增量尾缓冲。源码明确标注暂不支持 1D packed 序列压缩，并通过 `layer_types` 映射旧版 `compress_ratios`。

#### `vllm-project/vllm`（`main` @ `c10037c814`，2026-12-11）

`vllm/models/deepseek_v4/compressor.py` 与 `attention.py` 实现了 `DeepseekCompressor` 与 `CompressorStateCache`。引擎将 C4 尾状态按 `block_size=4`、C128 按 `block_size=8` 纳入 `SlidingWindowManager` 统一页表复用物理显存，并对 C128 增加 `_get_c128_boundary` 跳过未跨块边界的压缩调用。CUDA 侧对 `head_dim=512` 使用 CuTeDSL 融合压缩量化算子，Indexer 与非 CUDA 平台回退至 Triton 融合算子。该实现同时支持 584B 的 `fp8_ds_mla` 页布局与 ROCm 下的 SWA bounded replay 开关。

#### `sgl-project/sglang`（`main` @ `877d06316e`，2026-12-11）

`python/sglang/srt/models/deepseek_v4.py`、`srt/layers/attention/dsv4/{compressor.py,indexer.py}` 与 JIT CUDA 内核目录 `kernels/jit/csrc/deepseek_v4/` 完整覆盖 V4 与 V4.1 两条路线。定制内核包含专用压缩算子 `c4_v2.cuh`、`c128_v2.cuh`、`c128_online_v2.cuh`，以及 FP4 索引器 RoPE `fp4_indexer_rope.cuh`、`wo_a_fused.cuh` 与 `deepseek_v4_replay_tail.py`。

#### `deepseek-ai/FlashMLA` 与 `DeepGEMM`

`FlashMLA` 提交 `98cea9223f` 与 `DeepGEMM` 提交 `09e7d8e7ed` 聚焦底层稀疏 MLA / MQA Logits 算子以及 MegaMoE 与 Mega-mHC。两仓不包含 V4 高层 `Compressor` 模块逻辑，由 vLLM、SGLang 与 DeepSeek 内部推理栈等上层引擎组合调用。

## 6. 演进观察：从 V4（CSA + HCA）到 V4.1-Flash（CSA2）

DeepSeek-V4 发布五个月后，DeepSeek-V4.1-Flash（`arXiv:2609.19969`）将注意力架构收敛为单一方案。该模型主干参数为 552B，Prefill 激活 8B，Decode 激活 16B。它放弃了 CSA + HCA 混合路线，全网络改用纯 **CSA2**（Compressed Sparse Attention 2）。全局 KV Cache 从 V4-Flash 的 $3{,}514\text{ B/token}$ 降至 $890\text{ B/token}$，缩减 $3.95\times$，磁盘持久化 KV 压至约 $1/8$。

这次调整对应 KV 压缩的三个可乘维度。第一是**条目维度**：GQA、MLA 与 Shared K=V MQA 把单条 KV 压成单个低维向量，再叠加低精度量化。第二是**序列维度**：DeepSeek-V4 的 CSA（$m = 4$）与 HCA（$m' = 128$）重点挖掘了这一维。第三是**层维度**：DeepSeek-V4 在这一维未做压缩，30 层或 21 层 CSA 各自独立存储压缩 KV 与索引键，占掉了全局 KV 的 $97\%$ 以上。同时，HCA 层在 $1\text{M}$ 长度下仍需付出随 $L$ 线性增长的稠密算力，而磁盘侧 SWA 缓存又占去近一半持久化容量。

![DeepSeek 注意力架构四代演进与单 Token 全局 KV Cache 字节占用对比（V1 至 V4.1-Flash）](./assets/deepseek-attention-evolution-kv-budget.svg)

DeepSeek-V4.1-Flash 针对这些残余瓶颈做了四项协同改动。

#### 纯 CSA2 三模式静态跨层复用（`Full` / `Reindex` / `Reuse`）

40 层 Causal Encoder-Decoder（CED）分为 20 层 Encoder 与 20 层 Decoder，前 2 层为纯 SWA。18 层 Encoder 采用 $m = 2$ 的 CSA2，均分为 3 组各 6 层，每组按 `1 Full + 5 Reuse` 排布。20 层 Decoder 采用 $m = 1$ 的无损 CSA2，直接从第 20 层 Encoder 终态投影 KV，分为 5 组各 4 层：首组为 `1 Full + 3 Reuse`，其余 4 组为 `1 Reindex + 3 Reuse`。

全模型只有 4 个 `Full` 层生产并存储全局 KV 与索引键，即 `kv_source_layer_ids = [2, 8, 14, 20]`。`Reindex` 层复用前层全局 KV 和索引键，但重算自己的 Top-$k$。`Reuse` 层连 Top-$k$ 索引也一并复用。每层仍保留独立的 Query 与局部 SWA。

#### 压缩器与索引器简化

CSA2 取消了 CSA 的 $2m$ 重叠压缩和块内位置偏置 `ape`。索引器键直接从主 KV 线性投影获得，不再单独从隐状态运行第二套压缩器。同时，V4.1-Flash 在 64K 长度上从头以稀疏模式预训练，不再需要稠密热身阶段，并在 34T tokens 时扩至 1M。

#### 层级稀疏索引器（HSI）

Decoder 包含多个 `Reindex` 层，在 $1\text{M}$ 长度上重复全扫描代价很高。首个 Decoder `Full` 层即 Layer 20 在完成全范围打分的同时，按每 8 个位置为一块取最大索引分，选出 Top-2,048 块构成固定 $16{,}384$ 位置的共享候选池。后续 4 个 `Reindex` 层（Layer 24/28/32/36）只在这个常量 16K 候选池内打分选 Top-512。这一改动把更深层索引器开销从 $O(L)$ 限定为 $O(1)$，使 V4.1-Flash 从 4K 扩到 1M（$256\times$）时单步解码总 FLOPs 仅增加约 $1/4$。

#### FP4 主 KV Cache 与 SWA Bounded Replay

主 KV 经过 `RMSNorm(512)` 与保范 RoPE 后，通道幅值受限于 $\sqrt{512} \approx 22.6$，训练实测约 $10$。利用这一特性，V4.1-Flash 在后训练阶段对 RoPE 后的全部 512 维启用无全局缩放的 E2M1，并按每 16 通道配 1 个 E4M3 scale，单条目占 $256 + 32 = 288\text{ B}$。叠加 4 个源层与 $68\text{ B}$ 的 MXFP4 索引键，得到精确字节核算：

$$
\underbrace{3 \times \frac{288 + 68}{2}}_{\text{Encoder 3 个 Full 层 }(m=2)} + \underbrace{1 \times \frac{288 + 68}{1}}_{\text{Decoder 1 个 Full 层 }(m=1)} = 534 + 356 = \mathbf{890\text{ B/token}}
$$

在持久化侧，V4.1 放弃将 SWA KV 写入 SSD，改放入短 TTL 的主机 DRAM 池。一旦 DRAM 未命中，引擎不再执行 V4 论文中昂贵的 $L \cdot n_{\mathrm{win}}$ 精确重算，而是采用 **SWA Bounded Replay**。它仅重放前缀最后 $n_{\mathrm{win}} = 128$ 个 token 近似恢复 SWA 状态，并在后训练模拟该截断。这一组合把持久化 KV 体积压到了 V4-Flash 的约 $1/8$。

对比 V4 与 V4.1-Flash，两代方案的权衡重心发生了转移。V4 用 `CSA + HCA` 在序列维度先解决了 1M 上下文的可用性，但保留了每层独立 KV 存储、双流重叠压缩与 HCA 线性核心算力。V4.1-Flash 将压缩重心转向层间共享、FP4 量化与常量池层级索引，并在 Decoder 侧把序列压缩率退回无损的 $m = 1$。这以更小的全局 KV 占用（$890\text{ B}$ 对比 $3{,}514\text{ B}$）与更平缓的 $1\text{M}$ 解码算力曲线，取得了更优的效率与质量权衡。

## 7. 最小可验证 NumPy 参考实现与数值不变量

下面的独立脚本基于 NumPy 实现了 DeepSeek-V4 混合注意力的核心计算路径。脚本包含交错 Partial RoPE 与输出逆旋转、支持 CSA 重叠与 HCA 非重叠及逐 token 尾缓冲的 `KVCompressor`，以及压缩域 Lightning Indexer、SWA 拼接、Learnable Attention Sink 与分组输出投影。

脚本内置五项数值不变量校验：

1. 严格因果隔离：在未闭合压缩块内部截断并大幅扰动未来 token 后，前缀输出与所有因果可见索引分的变化严格为 $0$。
2. Prefill 与逐 Token 增量 Decode 等价：无论是重叠 CSA 还是非重叠 HCA，利用尾状态缓冲逐 token 解码的结果与整序列 Prefill 误差低于 $10^{-5}$。
3. 输出逆旋转的相对位置平移不变性：将位置偏移量整体平移压缩率的整数倍后，注意力权重与最终输出保持不变。
4. Sink Softmax 性质：总注意力权重严格小于 $1$，增大 `attn_sink` 会单调压低有效注意力权重和。
5. 分组输出投影参数缩减：校验块对角 `wo_a` 与 `wo_b` 参数量之和严格低于稠密 $\mathbf{W}^O$。

为突出核心公式与状态流转，最小实现采用 FP32 算术，省略了生产算子中的 YaRN 频率插值、Hadamard 变换及 FP8/MXFP4 块量化。

```python title="deepseek_v4_csa_hca_reference.py"
from typing import Optional, Tuple

import numpy as np


def rms_norm(x: np.ndarray, weight: Optional[np.ndarray] = None, eps: float = 1e-6) -> np.ndarray:
    """RMSNorm along the last axis; supports weighted and unweighted modes."""
    x_f32 = x.astype(np.float32)
    inv_rms = 1.0 / np.sqrt(np.mean(x_f32 * x_f32, axis=-1, keepdims=True) + eps)
    out = x_f32 * inv_rms
    return out if weight is None else out * weight.astype(np.float32)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax handling all -inf slices cleanly."""
    x_max = np.max(x, axis=axis, keepdims=True)
    safe_max = np.where(np.isfinite(x_max), x_max, 0.0)
    exp_x = np.where(np.isfinite(x), np.exp(x - safe_max), 0.0)
    denom = np.sum(exp_x, axis=axis, keepdims=True)
    return np.where(denom > 0.0, exp_x / np.maximum(denom, 1e-30), 0.0)


def build_rope_cos_sin(
    positions: np.ndarray, rope_dim: int, theta: float = 160000.0
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-pair cos/sin tables of shape [..., rope_dim // 2]."""
    inv_freq = 1.0 / (theta ** (np.arange(0, rope_dim, 2, dtype=np.float32) / rope_dim))
    angles = positions.astype(np.float32)[..., None] * inv_freq
    return np.cos(angles), np.sin(angles)


def apply_partial_rope(
    x: np.ndarray, cos: np.ndarray, sin: np.ndarray, inverse: bool = False
) -> np.ndarray:
    """Apply interleaved-pair Partial RoPE on the trailing rope_dim channels."""
    rope_dim = cos.shape[-1] * 2
    x_pass = x[..., :-rope_dim]
    x_rot = x[..., -rope_dim:]
    x_even = x_rot[..., 0::2]
    x_odd = x_rot[..., 1::2]
    s = -sin if inverse else sin
    y_even = x_even * cos - x_odd * s
    y_odd = x_even * s + x_odd * cos
    y_rot = np.empty_like(x_rot)
    y_rot[..., 0::2] = y_even
    y_rot[..., 1::2] = y_odd
    return np.concatenate([x_pass, y_rot], axis=-1)


class KVCompressor:
    """DeepSeek-V4 gated KV compressor supporting overlapping CSA (m=4) and non-overlapping HCA."""

    def __init__(
        self,
        d_model: int,
        head_dim: int,
        rope_dim: int,
        compress_ratio: int,
        overlap: bool,
        rng: np.random.Generator,
        rope_theta: float = 160000.0,
    ) -> None:
        self.head_dim = head_dim
        self.rope_dim = rope_dim
        self.ratio = compress_ratio
        self.overlap = overlap
        self.coff = 2 if overlap else 1
        self.rope_theta = rope_theta

        scale = d_model ** -0.5
        self.w_kv = rng.normal(0.0, scale, (d_model, self.coff * head_dim)).astype(np.float32)
        self.w_gate = rng.normal(0.0, scale, (d_model, self.coff * head_dim)).astype(np.float32)
        self.ape = rng.normal(0.0, 0.05, (compress_ratio, self.coff * head_dim)).astype(np.float32)
        self.norm_weight = np.ones((head_dim,), dtype=np.float32)

    def _finalize_block(self, raw_block: np.ndarray, start_pos: np.ndarray) -> np.ndarray:
        normed = rms_norm(raw_block, self.norm_weight)
        cos, sin = build_rope_cos_sin(start_pos, self.rope_dim, self.rope_theta)
        return apply_partial_rope(normed, cos, sin, inverse=False)

    def compress_prefill(self, h: np.ndarray, pos_offset: int = 0) -> Tuple[np.ndarray, dict]:
        """Compress a contiguous prefill sequence [L, D] and return (compressed_kv, tail_state)."""
        seq_len = h.shape[0]
        r, d = self.ratio, self.head_dim
        n_blocks = seq_len // r
        cutoff = n_blocks * r
        rem = seq_len - cutoff

        kv = h @ self.w_kv
        gate = h @ self.w_gate

        if n_blocks > 0:
            kv_b = kv[:cutoff].reshape(n_blocks, r, self.coff * d)
            gate_b = gate[:cutoff].reshape(n_blocks, r, self.coff * d) + self.ape[None, :, :]
            if self.overlap:
                # Matches official model.py & transformers: [:d] = prev window, [d:] = curr window.
                kv_win = np.zeros((n_blocks, 2 * r, d), dtype=np.float32)
                gate_win = np.full((n_blocks, 2 * r, d), -np.inf, dtype=np.float32)
                kv_win[:, r:, :] = kv_b[:, :, d:]
                gate_win[:, r:, :] = gate_b[:, :, d:]
                if n_blocks > 1:
                    kv_win[1:, :r, :] = kv_b[:-1, :, :d]
                    gate_win[1:, :r, :] = gate_b[:-1, :, :d]
            else:
                kv_win, gate_win = kv_b, gate_b

            weights = softmax(gate_win, axis=1)
            pooled = np.sum(weights * kv_win, axis=1)
            block_starts = pos_offset + np.arange(n_blocks, dtype=np.int64) * r
            compressed = self._finalize_block(pooled, block_starts)
        else:
            compressed = np.zeros((0, d), dtype=np.float32)

        tail_kv = np.zeros((self.coff * r, self.coff * d), dtype=np.float32)
        tail_gate = np.full((self.coff * r, self.coff * d), -np.inf, dtype=np.float32)
        curr_offset = r if self.overlap else 0
        if self.overlap and n_blocks > 0:
            tail_kv[:r] = kv[cutoff - r : cutoff]
            tail_gate[:r] = gate[cutoff - r : cutoff] + self.ape
        if rem > 0:
            tail_kv[curr_offset : curr_offset + rem] = kv[cutoff:]
            tail_gate[curr_offset : curr_offset + rem] = gate[cutoff:] + self.ape[:rem]

        state = {"tail_kv": tail_kv, "tail_gate": tail_gate, "seen": seq_len}
        return compressed, state

    def step_decode(self, h_tok: np.ndarray, state: dict, pos: int) -> Optional[np.ndarray]:
        """Consume one token [D] at 0-based position `pos`; emit a block when (pos + 1) % r == 0."""
        r, d = self.ratio, self.head_dim
        kv = h_tok @ self.w_kv
        gate = h_tok @ self.w_gate + self.ape[pos % r]
        curr_offset = r if self.overlap else 0
        slot = curr_offset + (pos % r)
        state["tail_kv"][slot] = kv
        state["tail_gate"][slot] = gate
        state["seen"] += 1

        if (pos + 1) % r != 0:
            return None

        if self.overlap:
            kv_win = np.concatenate(
                [state["tail_kv"][:r, :d], state["tail_kv"][r:, d:]], axis=0
            )
            gate_win = np.concatenate(
                [state["tail_gate"][:r, :d], state["tail_gate"][r:, d:]], axis=0
            )
            state["tail_kv"][:r] = state["tail_kv"][r:]
            state["tail_gate"][:r] = state["tail_gate"][r:]
        else:
            kv_win = state["tail_kv"][:r]
            gate_win = state["tail_gate"][:r]

        pooled = np.sum(softmax(gate_win, axis=0) * kv_win, axis=0)
        block_start = np.array(pos + 1 - r, dtype=np.int64)
        return self._finalize_block(pooled, block_start)


class DeepSeekV4HybridAttention:
    """Minimal single-layer DeepSeek-V4 Shared-K=V MQA supporting SWA, CSA, and HCA."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim: int,
        rope_dim: int,
        q_lora_rank: int,
        o_groups: int,
        o_lora_rank: int,
        sliding_window: int,
        compress_ratio: int,
        idx_heads: int = 4,
        idx_dim: int = 16,
        idx_topk: int = 2,
        seed: int = 0,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.rope_dim = rope_dim
        self.o_groups = o_groups
        self.o_lora_rank = o_lora_rank
        self.sliding_window = sliding_window
        self.compress_ratio = compress_ratio
        self.idx_heads = idx_heads
        self.idx_dim = idx_dim
        self.idx_topk = idx_topk
        self.scale = head_dim ** -0.5
        self.rope_theta = 160000.0 if compress_ratio > 0 else 10000.0

        self.wq_a = rng.normal(0.0, d_model ** -0.5, (d_model, q_lora_rank)).astype(np.float32)
        self.q_a_norm_w = np.ones((q_lora_rank,), dtype=np.float32)
        self.wq_b = rng.normal(0.0, q_lora_rank ** -0.5, (q_lora_rank, n_heads * head_dim)).astype(np.float32)
        self.wkv = rng.normal(0.0, d_model ** -0.5, (d_model, head_dim)).astype(np.float32)
        self.kv_norm_w = np.ones((head_dim,), dtype=np.float32)
        self.attn_sink = rng.normal(-0.5, 0.2, (n_heads,)).astype(np.float32)

        heads_per_group = n_heads // o_groups
        in_per_group = heads_per_group * head_dim
        self.wo_a = rng.normal(0.0, in_per_group ** -0.5, (o_groups, in_per_group, o_lora_rank)).astype(np.float32)
        self.wo_b = rng.normal(0.0, (o_groups * o_lora_rank) ** -0.5, (o_groups * o_lora_rank, d_model)).astype(np.float32)

        self.compressor: Optional[KVCompressor] = None
        self.idx_compressor: Optional[KVCompressor] = None
        if compress_ratio > 0:
            is_csa = compress_ratio == 4
            self.compressor = KVCompressor(
                d_model, head_dim, rope_dim, compress_ratio, overlap=is_csa, rng=rng, rope_theta=self.rope_theta
            )
            if is_csa:
                self.idx_compressor = KVCompressor(
                    d_model, idx_dim, rope_dim, compress_ratio, overlap=True, rng=rng, rope_theta=self.rope_theta
                )
                self.wiq_b = rng.normal(0.0, q_lora_rank ** -0.5, (q_lora_rank, idx_heads * idx_dim)).astype(np.float32)
                self.wi_w = rng.normal(0.0, d_model ** -0.5, (d_model, idx_heads)).astype(np.float32)

    def _project_q_and_swa_kv(
        self, h: np.ndarray, positions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cos, sin = build_rope_cos_sin(positions, self.rope_dim, self.rope_theta)
        c_q = rms_norm(h @ self.wq_a, self.q_a_norm_w)
        q = (c_q @ self.wq_b).reshape(h.shape[0], self.n_heads, self.head_dim)
        q = rms_norm(q, weight=None)  # unweighted per-head RMSNorm (q_b_norm)
        q = apply_partial_rope(q, cos[:, None, :], sin[:, None, :], inverse=False)

        kv_swa = rms_norm(h @ self.wkv, self.kv_norm_w)
        kv_swa = apply_partial_rope(kv_swa, cos, sin, inverse=False)
        return q, c_q, kv_swa, cos, sin

    def _sink_mqa_and_project(
        self,
        q: np.ndarray,
        kv_all: np.ndarray,
        valid_mask: np.ndarray,
        cos: np.ndarray,
        sin: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        logits = np.einsum("thd,sd->ths", q, kv_all) * self.scale
        logits = np.where(valid_mask[:, None, :], logits, -np.inf)

        sinks = np.broadcast_to(self.attn_sink[None, :, None], (q.shape[0], self.n_heads, 1))
        combined = np.concatenate([logits, sinks], axis=-1)
        probs = softmax(combined, axis=-1)[..., :-1]

        out_heads = np.einsum("ths,sd->thd", probs, kv_all)
        out_heads = apply_partial_rope(out_heads, cos[:, None, :], sin[:, None, :], inverse=True)

        grouped = out_heads.reshape(q.shape[0], self.o_groups, -1)
        inter = np.einsum("tgi,gio->tgo", grouped, self.wo_a)
        out = inter.reshape(q.shape[0], -1) @ self.wo_b
        return out, probs

    def forward_prefill(
        self, h: np.ndarray, pos_offset: int = 0
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        seq_len = h.shape[0]
        positions = pos_offset + np.arange(seq_len, dtype=np.int64)
        q, c_q, kv_swa, cos, sin = self._project_q_and_swa_kv(h, positions)

        t_idx = np.arange(seq_len)[:, None]
        s_idx = np.arange(seq_len)[None, :]
        swa_valid = (s_idx <= t_idx) & (s_idx >= t_idx - self.sliding_window + 1)

        idx_scores_out: Optional[np.ndarray] = None
        if self.compressor is None:
            out, probs = self._sink_mqa_and_project(q, kv_swa, swa_valid, cos, sin)
            return out, probs, None

        comp_kv, _ = self.compressor.compress_prefill(h, pos_offset=pos_offset)
        n_blocks = comp_kv.shape[0]
        complete_blocks = (np.arange(seq_len) + 1) // self.compress_ratio
        b_idx = np.arange(n_blocks)[None, :]
        comp_causal = b_idx < complete_blocks[:, None]

        if self.idx_compressor is not None:
            comp_ik, _ = self.idx_compressor.compress_prefill(h, pos_offset=pos_offset)
            q_i = (c_q @ self.wiq_b).reshape(seq_len, self.idx_heads, self.idx_dim)
            q_i = apply_partial_rope(q_i, cos[:, None, :], sin[:, None, :], inverse=False)
            w_i = (h @ self.wi_w) * (self.idx_dim ** -0.5) * (self.idx_heads ** -0.5)
            raw_dots = np.einsum("thd,sd->ths", q_i, comp_ik)
            idx_scores = np.sum(np.maximum(raw_dots, 0.0) * w_i[:, :, None], axis=1)
            idx_scores = np.where(comp_causal, idx_scores, -np.inf)
            idx_scores_out = idx_scores

            comp_valid = np.zeros_like(comp_causal)
            k_eff = min(self.idx_topk, n_blocks)
            for t in range(seq_len):
                n_vis = int(complete_blocks[t])
                if n_vis == 0 or k_eff == 0:
                    continue
                k_t = min(k_eff, n_vis)
                top_b = np.argsort(-idx_scores[t, :n_vis], kind="stable")[:k_t]
                comp_valid[t, top_b] = True
        else:
            comp_valid = comp_causal

        kv_all = np.concatenate([kv_swa, comp_kv], axis=0)
        valid_mask = np.concatenate([swa_valid, comp_valid], axis=1)
        out, probs = self._sink_mqa_and_project(q, kv_all, valid_mask, cos, sin)
        return out, probs, idx_scores_out

    def forward_step_by_step(self, h: np.ndarray, pos_offset: int = 0) -> np.ndarray:
        """Autoregressive 1-token decode using State Cache + Compressed KV Cache."""
        seq_len = h.shape[0]
        swa_buf, comp_pool, idx_pool = [], [], []
        comp_state = None
        idx_state = None
        if self.compressor is not None:
            _, comp_state = self.compressor.compress_prefill(h[:0], pos_offset=pos_offset)
        if self.idx_compressor is not None:
            _, idx_state = self.idx_compressor.compress_prefill(h[:0], pos_offset=pos_offset)

        outputs = []
        for t in range(seq_len):
            pos = pos_offset + t
            q_t, c_q_t, kv_t, cos_t, sin_t = self._project_q_and_swa_kv(
                h[t : t + 1], np.array([pos], dtype=np.int64)
            )
            swa_buf.append(kv_t[0])
            if len(swa_buf) > self.sliding_window:
                swa_buf.pop(0)
            swa_arr = np.stack(swa_buf, axis=0)

            if self.compressor is None:
                valid = np.ones((1, swa_arr.shape[0]), dtype=bool)
                out_t, _ = self._sink_mqa_and_project(q_t, swa_arr, valid, cos_t, sin_t)
                outputs.append(out_t[0])
                continue

            new_blk = self.compressor.step_decode(h[t], comp_state, pos)
            if new_blk is not None:
                comp_pool.append(new_blk)
            if self.idx_compressor is not None:
                new_ik = self.idx_compressor.step_decode(h[t], idx_state, pos)
                if new_ik is not None:
                    idx_pool.append(new_ik)

            n_vis = len(comp_pool)
            if n_vis == 0:
                kv_all = swa_arr
                valid = np.ones((1, swa_arr.shape[0]), dtype=bool)
            else:
                comp_arr = np.stack(comp_pool, axis=0)
                if self.idx_compressor is not None:
                    ik_arr = np.stack(idx_pool, axis=0)
                    q_i = (c_q_t @ self.wiq_b).reshape(1, self.idx_heads, self.idx_dim)
                    q_i = apply_partial_rope(q_i, cos_t[:, None, :], sin_t[:, None, :], inverse=False)
                    w_i = (h[t : t + 1] @ self.wi_w) * (self.idx_dim ** -0.5) * (self.idx_heads ** -0.5)
                    scores = np.sum(
                        np.maximum(np.einsum("thd,sd->ths", q_i, ik_arr), 0.0) * w_i[:, :, None],
                        axis=1,
                    )[0]
                    k_t = min(self.idx_topk, n_vis)
                    top_b = np.argsort(-scores, kind="stable")[:k_t]
                    comp_valid = np.zeros((1, n_vis), dtype=bool)
                    comp_valid[0, top_b] = True
                else:
                    comp_valid = np.ones((1, n_vis), dtype=bool)
                kv_all = np.concatenate([swa_arr, comp_arr], axis=0)
                valid = np.concatenate([np.ones((1, swa_arr.shape[0]), dtype=bool), comp_valid], axis=1)

            out_t, _ = self._sink_mqa_and_project(q_t, kv_all, valid, cos_t, sin_t)
            outputs.append(out_t[0])
        return np.stack(outputs, axis=0)


def verify_invariants() -> None:
    rng = np.random.default_rng(42)
    seq_len, d_model = 19, 32
    h = rng.normal(0.0, 1.0, (seq_len, d_model)).astype(np.float32)

    csa = DeepSeekV4HybridAttention(
        d_model=d_model, n_heads=8, head_dim=32, rope_dim=8, q_lora_rank=16,
        o_groups=2, o_lora_rank=16, sliding_window=6, compress_ratio=4,
        idx_heads=4, idx_dim=16, idx_topk=2, seed=1,
    )
    hca = DeepSeekV4HybridAttention(
        d_model=d_model, n_heads=8, head_dim=32, rope_dim=8, q_lora_rank=16,
        o_groups=2, o_lora_rank=16, sliding_window=6, compress_ratio=8, seed=2,
    )

    # 1. Strict causality (including inside an incomplete compression block)
    for name, layer in [("CSA", csa), ("HCA", hca)]:
        out_a, _, idx_a = layer.forward_prefill(h)
        cut = 10
        h_pert = h.copy()
        h_pert[cut + 1 :] += 25.0
        out_b, _, idx_b = layer.forward_prefill(h_pert)
        assert np.max(np.abs(out_a[: cut + 1] - out_b[: cut + 1])) == 0.0, f"{name} causality failed"
        if idx_a is not None and idx_b is not None:
            sub_a, sub_b = idx_a[: cut + 1], idx_b[: cut + 1]
            vis = np.isfinite(sub_a)
            assert np.array_equal(vis, np.isfinite(sub_b))
            assert np.max(np.abs(sub_a[vis] - sub_b[vis])) == 0.0

    # 2. Prefill vs step-by-step incremental Decode equivalence
    for name, layer in [("CSA", csa), ("HCA", hca)]:
        out_pre, _, _ = layer.forward_prefill(h)
        out_dec = layer.forward_step_by_step(h)
        assert float(np.max(np.abs(out_pre - out_dec))) < 1e-5, f"{name} prefill/decode mismatch"

    # 3. Output Inverse RoPE restores exact relative-position shift invariance
    out_p0, probs_p0, _ = hca.forward_prefill(h, pos_offset=0)
    out_p1, probs_p1, _ = hca.forward_prefill(h, pos_offset=64)
    assert float(np.max(np.abs(probs_p0 - probs_p1))) < 1e-5
    assert float(np.max(np.abs(out_p0 - out_p1))) < 1e-5

    # 4. Sink Softmax mass < 1 and monotonically decreases as sink logit grows
    _, probs_low, _ = csa.forward_prefill(h)
    assert float(np.max(np.sum(probs_low, axis=-1))) < 1.0
    csa.attn_sink += 4.0
    _, probs_high, _ = csa.forward_prefill(h)
    assert float(np.mean(np.sum(probs_high, axis=-1))) < float(np.mean(np.sum(probs_low, axis=-1)))

    # 5. Grouped output projection parameter reduction
    assert csa.wo_a.size + csa.wo_b.size < csa.n_heads * csa.head_dim * d_model


if __name__ == "__main__":
    verify_invariants()
```

## 参考文献

1. DeepSeek-AI. **[DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)**. arXiv:2606.19348, 2026. — 提出 CSA 与 HCA 混合注意力、Shared K=V MQA、输出逆旋转 Partial RoPE、分组输出投影、两阶段 CP 通信及异构 KV Cache 与磁盘前缀缓存设计。
2. DeepSeek-AI. **[DeepSeek-V4 Technical Documentation (Model Card)](https://fe-static.deepseek.com/chat/transparency/deepseek-V4-model-card-EN.pdf)** 与 **[DeepSeek-V4-Pro / DeepSeek-V4-Flash HuggingFace 仓库](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro)**（含 `config.json` 与 `inference/model.py`、`inference/kernel.py`）. 2026. — `compress_ratios` 真实层间排布、官方 TileLang 参考算子与增量压缩状态机的一手依据。
3. DeepSeek-AI. **[DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://arxiv.org/abs/2609.19969)** 与 **[DeepSeek-V4.1-Flash HuggingFace 仓库](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)**. arXiv:2609.19969, 2026. — 提出 CED、纯 CSA2 三模式跨层复用（`Full`/`Reindex`/`Reuse`）、层级稀疏索引器（HSI）、FP4 主 KV Cache（$890\text{ B/token}$）及 SWA Bounded Replay。
4. DeepSeek-AI. **[DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](https://arxiv.org/abs/2512.02556)**. arXiv:2512.02556, 2025. — 前代 DSA 与 Lightning Indexer 架构及 1M 对比基线（相关机制解析见站内 [DeepSeek Sparse Attention（DSA）](/post/deepseek-sparse-attention-mla-kernel)）。
5. Hugging Face Transformers Contributors. **[DeepSeek-V4 Modeling & Documentation (`huggingface/transformers`)](https://github.com/huggingface/transformers/tree/62de98cebec5c711df6a4286c052b12419661d11/src/transformers/models/deepseek_v4)**（`main` @ `62de98cebe`, 2026-12-11）. — 核对 `DeepseekV4Config`、`DeepseekV4Attention`、`DeepseekV4Compressor`、`DeepseekV4Indexer` 与 0-based 因果块掩码实现。
6. vLLM Contributors. **[DeepSeek-V4 Attention & Compressor (`vllm-project/vllm`)](https://github.com/vllm-project/vllm/tree/c10037c81424d2fd6a86b6bbed3da4a0043efdea/vllm/models/deepseek_v4)**（`main` @ `c10037c814`, 2026-12-11）. — 核对 `fp8_ds_mla` $584\text{ B}$ 物理槽位布局、`CompressorStateCache` 页共享、C128 边界跳过与 CuTeDSL/Triton 融合压缩实现。
7. SGLang Contributors. **[DeepSeek-V4 Model & JIT Kernels (`sgl-project/sglang`)](https://github.com/sgl-project/sglang/tree/877d06316efd9f719a9e22fa0a893f17ef087838/python/sglang/kernels/jit/csrc/deepseek_v4)**（`main` @ `877d06316e`, 2026-12-11）. — 核对 V4/V4.1 统一推理后端及 `c4_v2.cuh`、`c128_v2.cuh`、`fp4_indexer_rope.cuh` 等定制内核。
