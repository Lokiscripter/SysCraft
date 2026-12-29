---
title: "大模型激活函数与归一化层设计：ReLU、SwiGLU、RMSNorm 与 QK-Norm"
subtitle: "2016–2026 年主流激活函数的数学曲线与门控结构，以及 LayerNorm、RMSNorm 与四种归一化位置的工程权衡"
date: "2026-12-22"
updated: "2026-12-29"
category: "model-architecture"
keywords: ["SwiGLU", "RMSNorm", "QK-Norm", "激活函数", "归一化"]
summary: "激活函数为前馈网络引入非线性变换，归一化层约束前向激活幅值与反向梯度尺度。本文整理 2016–2026 年主流大模型论文与开源配置，说明 ReLU、GELU、SiLU、GeGLU/SwiGLU、Squared ReLU、Clamped SwiGLU 与 SiTU-GLU 的曲线与结构，并比较 LayerNorm 与 RMSNorm 的访存开销，以及 Post-Norm、Pre-Norm、Sandwich-Norm 与 QK-Norm 的位置权衡。"
featured: false
---

在单个 Transformer 层中，激活函数与归一化层占据的参数量不到总参数的 $1\%$。但这两个组件直接影响模型能否在万亿 token 上稳定收敛，也影响推理阶段的显存带宽利用率。没有激活函数，堆叠的多层线性变换会塌缩为单次矩阵乘法。缺少恰当的归一化位置，深层残差叠加和注意力点积会把激活幅值推离 BF16 或 FP8 的安全动态范围。

2017 年的原始 Transformer 采用 **ReLU + Post-LayerNorm**。到了 2024–2026 年，Llama 3/4、Qwen 3、DeepSeek-V3、Gemma 3、OLMo 2、Nemotron 3 与 Kimi K3 等开源模型均已改用 **RMSNorm** 与**门控或高稀疏激活函数**。在深层和长上下文配置中，这些模型还普遍加入 **QK-Norm** 或**输出侧归一化**。下文按时间顺序说明各代激活函数与归一化设计的数学机制和系统权衡。

## 1. 激活函数演进时间线：十年三条主线

过去十年进入主流大模型预训练的激活函数只有少数几种。按 2016 至 2026 年的时间轴梳理，各代方案沿三条工程主线演进：

![2016 至 2026 年主流大模型激活函数演进时间线](./assets/activation-evolution-timeline.svg)

2016–2019 年的第一阶段用平滑梯度解决死神经元问题。ReLU 在负半轴直接将输出和导数归零，容易导致部分通道永久失活。GELU 与 SiLU（即 Swish）在负区保留平滑下凹和非零小梯度，成为 BERT 与 GPT-2/3 时代的主要方案。

2020–2024 年的第二阶段用双路门控提升前馈网络表达能力。Shazeer 在 2020 年将 GLU 门控与 GELU、SiLU 结合，提出 GeGLU 与 SwiGLU。通过将隐藏层宽度从 $4d$ 缩至 $\frac{8}{3}d$，三矩阵门控 FFN 与两矩阵标准 FFN 保持参数量持平，并在同等算力下持续取得更低损失。2023 年之后，绝大多数开源大模型都将门控 FFN 设为默认结构。

2024–2026 年的第三阶段面向低精度训练与推理带宽，引入稀疏化和有界化设计。随着 FP8/FP4 训练和大规模 MoE 普及，工业模型分化出两条方向。一方面，NVIDIA Nemotron-H 与 Nemotron 3 重新采用两矩阵非门控的 Squared ReLU，即 $\mathrm{ReLU}^2$，利用高激活稀疏率压缩解码访存。另一方面，OpenAI `gpt-oss` 与 Moonshot Kimi K3 分别采用硬裁剪 Clamped SwiGLU 和光滑软帽 SiTU-GLU 限制乘性门控上界，防止极值通道触发数值溢出。

## 2. 主流激活函数的曲线与门控结构

分析激活函数时，需要同时观察两条曲线。前向输出 $f(x)$ 决定特征如何被筛选和缩放，一阶导数 $f'(x)$ 决定梯度能否在反向传播中顺利通过该神经元。

### 2.1 ReLU：分段线性与死神经元问题

Vaswani et al. 在 2017 年提出的原始 Transformer 以及 Meta OPT 都在 FFN 层使用 ReLU（Rectified Linear Unit）：

$$
\mathrm{ReLU}(x) = \max(0, x), \qquad \mathrm{ReLU}'(x) = \begin{cases} 1, & x > 0 \\ 0, & x < 0 \end{cases}
$$

带入具体数值即可看清它的分段行为。当 $x = 2.0$ 时，输出为 $2.0$，导数为 $1$，梯度原样回传，不发生 Sigmoid 的饱和衰减。当 $x = -2.0$ 时，输出为 $0.0$，导数为 $0$，通道完全关闭。

![ReLU 函数曲线与阶跃一阶导数](./assets/act-relu-curve.svg)

ReLU 的硬件开销极低，只需执行一次比较操作，并带来约半数元素的零激活稀疏性。但在深层 Transformer 预训练中，它有两项明显局限。

第一项局限是死神经元，即 Dying ReLU。如果一次大梯度更新把某个神经元在全部样本上的预激活值都推入 $x < 0$ 区间，该神经元的输出和导数会恒为 $0$。反向传播随后再也无法更新其权重。

第二项局限是原点不可微。一阶导数在 $x = 0$ 处从 $0$ 跳变到 $1$，局部优化曲面的平滑性弱于连续可导函数。

### 2.2 GELU：高斯概率软门控与近似公式

Hendrycks & Gimpel 在 2016 年提出 GELU（Gaussian Error Linear Unit），把神经元通断建模为依赖输入幅值的随机正则化门控。算子将输入 $x$ 乘以标准正态分布的累积分布函数 $\Phi(x) = P(X \le x)$。输入越正，$\Phi(x)$ 越接近 $1$。输入越负，$\Phi(x)$ 越接近 $0$，且过渡全程平滑：

$$
\mathrm{GELU}(x) = x \cdot \Phi(x) = \frac{x}{2}\left(1 + \operatorname{erf}\!\left(\frac{x}{\sqrt{2}}\right)\right)
$$

对上式求导可得到连续光滑的一阶导数，其中 $\phi(x) = \frac{1}{\sqrt{2\pi}}e^{-x^2/2}$ 为标准正态密度函数：

$$
\mathrm{GELU}'(x) = \Phi(x) + x \cdot \phi(x)
$$

在原点 $x = 0$ 处，GELU 输出为 $0$，导数平滑取 $\mathrm{GELU}'(0) = 0.5$。在负半轴，函数先轻微下凹并在 $x \approx -0.7518$ 处到达全局极小值 $-0.1700$，随后渐近归零。在正半轴，导数在 $x = \sqrt{2} \approx 1.4142$ 处略微超过 $1$，峰值约为 $1.1289$，随后趋近于 $1$。取 $x = -1.0$ 时，输出仍为 $-0.1587$ 且梯度非零，避免了死神经元现象。

![GELU 精确曲线与一阶导数](./assets/act-gelu-curve.svg)

早期硬件计算误差函数 $\operatorname{erf}(\cdot)$ 较慢，原论文同时给出基于 $\tanh$ 的快速近似。该实现对应 PyTorch 与 Hugging Face 配置中的 `gelu_pytorch_tanh`：

$$
\mathrm{GELU}_{\tanh}(x) = 0.5 x \left(1 + \tanh\!\left(\sqrt{\frac{2}{\pi}}\left(x + 0.044715 x^3\right)\right)\right)
$$

在 $x \in [-5, 5]$ 区间内，该近似与精确公式的最大绝对误差仅为 $4.73 \times 10^{-4}$。BERT、GPT-2、GPT-3 与 Falcon 在单路 FFN 中直接采用 GELU。Google Gemma 2 与 Gemma 3 则将其作为门控核函数嵌入 GeGLU，配置名固定为 `gelu_pytorch_tanh`。

### 2.3 SiLU 与 Swish：自门控平滑激活

Elfwing et al. 在 2017 年提出 SiLU（Sigmoid Linear Unit）。同年，Ramachandran et al. 通过神经架构搜索独立发现了 Swish 函数 $x \cdot \sigma(\beta x)$。当 $\beta = 1$ 时，两个函数完全等价：

$$
\mathrm{SiLU}(x) = x \cdot \sigma(x) = \frac{x}{1 + e^{-x}}
$$

它的一阶导数只依赖 $\sigma(x)$，反向传播可直接复用前向计算得到的中间值：

$$
\mathrm{SiLU}'(x) = \sigma(x)\bigl(1 + x(1 - \sigma(x))\bigr)
$$

把 SiLU 与 ReLU、GELU 叠放在同一坐标系中，可以看到 SiLU 同样处处平滑，原点导数为 $0.5$。与 GELU 相比，SiLU 在负半轴拥有更宽更深的非单调谷底。它在 $x \approx -1.2785$ 处达到极小值 $-0.2785$，低于 GELU 的 $-0.1700$。取几个参考点查看输出：$x = -2.0$ 时为 $-0.2384$，$x = -1.0$ 时为 $-0.2689$，$x = 1.0$ 时为 $0.7311$。

![SiLU / Swish 曲线与一阶导数](./assets/act-silu-curve.svg)

在算子实现上，SiLU 只需一次指数运算与一次倒数，省去了 `erf` 或三次多项式加 `tanh` 的计算步骤。现代大语言模型很少在两矩阵单路 FFN 中单独使用 SiLU，但广泛将其用作 **SwiGLU** 的门控核心。

### 2.4 GLU 家族：GeGLU 与 SwiGLU 的双路门控与参数对齐

ReLU、GELU 和 SiLU 都属于**逐元素单路激活**，输入向量经过一次线性升维后直接套用非线性函数。Dauphin et al. 在 2017 年的卷积语言模型中引入 **GLU**（Gated Linear Unit）。该结构将隐藏表示拆成两路：一路做线性内容投影，另一路经 Sigmoid 生成逐通道门控权重，两路通过逐元素 Hadamard 乘积 $\odot$ 合并：

$$
\mathrm{GLU}(\mathbf{x}) = \sigma(\mathbf{W}_g \mathbf{x}) \odot (\mathbf{W}_u \mathbf{x})
$$

Shazeer 在 2020 年系统评估了在 Transformer FFN 中将 Sigmoid 替换为 GELU 与 SiLU 的效果，分别得到 **GeGLU** 与 **SwiGLU**。现代 LLM 通常省略线性层偏置，对应公式如下：

$$
\mathrm{FFN}_{\mathrm{SwiGLU}}(\mathbf{x}) = \mathbf{W}_d \Bigl(\mathrm{SiLU}(\mathbf{W}_g \mathbf{x}) \odot (\mathbf{W}_u \mathbf{x})\Bigr)
$$

$$
\mathrm{FFN}_{\mathrm{GeGLU}}(\mathbf{x}) = \mathbf{W}_d \Bigl(\mathrm{GELU}(\mathbf{W}_g \mathbf{x}) \odot (\mathbf{W}_u \mathbf{x})\Bigr)
$$

双路门控允许每个 token 按上下文动态调节各通道权重，在特征维度上引入二阶乘性交互。在同等参数和计算预算下，这种结构能明显降低预训练困惑度。不过门控分支多出一个投影矩阵 $\mathbf{W}_g$。如果中间宽度保持标准 FFN 的 $4d$，总参数量和 FLOPs 会增加 $1.5\times$。

为了在**严格等价的参数量与 FLOPs** 下保持规模对齐，工程实现将门控 FFN 的中间维度 $d_{\mathrm{ff}}$ 按 $2/3$ 比例回调：

$$
2 \cdot d \cdot (4d) = 3 \cdot d \cdot d_{\mathrm{ff}} \implies d_{\mathrm{ff}} = \frac{8}{3} d \approx 2.67 d
$$

在 GPU 训练中，实现会把 $\frac{8}{3}d$ 向上取整到 128 或 256 的倍数，以对齐 Tensor Core 分块尺寸和内存边界。以 Llama 2 7B 为例，隐藏维度 $d = 4096$，理论值 $\frac{8}{3} \times 4096 \approx 10922.7$。向上对齐到 $256$ 的整数倍后，得到 $d_{\mathrm{ff}} = 11008 = 43 \times 256$。

![标准双矩阵 FFN 与 SwiGLU / GeGLU 门控三矩阵结构对比](./assets/act-glu-swiglu-geglu.svg)

在开源模型中，PaLM、Llama 1–4、Mistral/Mixtral、Qwen 2.5/3 与 DeepSeek-V2/V3 均采用 **SwiGLU**。Google 在 T5 v1.1、Gemma 1、Gemma 2 与 Gemma 3 中延续了基于 `gelu_pytorch_tanh` 的 **GeGLU**。两者的预训练收敛质量基本持平。SwiGLU 在算子融合上更简洁，只需将一次 `SiLU` 与合并后的 `W_g`/`W_u` GEMM 融合。

### 2.5 稀疏与有界激活：Squared ReLU、Clamped SwiGLU 与 SiTU-GLU

在 FP8/FP4 低精度训练、超长上下文和高稀疏 MoE 架构下，标准 SwiGLU 暴露出两类工程约束。第一，双路门控增加了小批量解码时的权重读取量，并降低了激活稀疏率。第二，两个无界正分支相乘会以二次方放大离群值。近年的工业模型围绕这两点分化出三类方案。

#### Squared ReLU（$\mathrm{ReLU}^2$）：两矩阵高稀疏 FFN

So et al. 在 2021 年的 Google Primer 中通过进化搜索发现了 Squared ReLU：

$$
\mathrm{ReLU}^2(x) = \max(0, x)^2, \qquad \frac{\mathrm{d}}{\mathrm{d}x}\mathrm{ReLU}^2(x) = 2\max(0, x)
$$

该函数在 $x \le 0$ 时严格归零，在 $0 < x < 1$ 时压制小幅噪声，在 $x > 1$ 时按二次方放大强特征。它在 $x = 0$ 处的一阶导数连续为 $0$，消除了 ReLU 在原点的导数跳变。清华大学 Zhang et al. 在 2024 年的 *ReLU² Wins* 论文中系统评估了这一函数，发现在约 $90\%$ 激活稀疏率下性能损失不到 $0.1\%$。

Squared ReLU 仅需包含 `up` 与 `down` 的**两矩阵单路结构**，省去了门控投影矩阵。NVIDIA 在 FP8 预训练的 **Nemotron-H**（`arXiv:2504.03624`）与 **Nemotron 3 Nano / Super**（`arXiv:2512.20848`、`arXiv:2601.18089`）中，都在混合 Mamba-Transformer 模块与 MoE 专家里配置了 `"mlp_hidden_act": "relu2"`。该设计同时兼顾了高稀疏度与低解码访存开销。

#### Clamped SwiGLU：非对称硬裁剪

在标准 SwiGLU 中，当门支 $g$ 与升维支 $u$ 在同一通道上同时取大正值时，乘积 $\mathrm{SiLU}(g) \cdot u \approx g \cdot u$ 按平方级增长，容易超出 FP8 或 BF16 的动态范围。

Clamped SwiGLU 在逐元素相乘之前，先在 FP32 中按阈值 $c > 0$ 对两支截断：

$$
\tilde{g} = \min(g, c), \qquad \tilde{u} = \operatorname{clip}(u, -c, c)
$$

门支只需截断上界，因为负半轴的 $\mathrm{SiLU}(g)$ 已经落在 $[-0.2785, 0)$ 区间内。线性升维支则做双侧对称截断。OpenAI 开源推理模型 **`gpt-oss`**（`arXiv:2508.10925`）在 MoE 专家中设置 `limit = 7.0` 与 `alpha = 1.702`，并在升维支加入 `+1` 残差偏置，计算式为 $\tilde{g}\cdot\sigma(1.702\tilde{g})\cdot(\tilde{u} + 1)$。`NVIDIA/Megatron-LM` 通过 `activation_func_clamp_value` 提供通用的 `clamped_swiglu` 融合算子。

#### SiTU-GLU：光滑软帽与非零纠偏梯度

硬裁剪在 $\pm c$ 处不可导，且激活落入截断区后梯度直接归零。权重因此失去把异常激活拉回安全区间的纠偏信号。Moonshot AI 在 2.78T 参数模型 **Kimi K3**（`arXiv:2607.24653`）中提出 **SiTU-GLU**，用处处光滑的缩放双曲正切 $\beta\tanh(x/\beta)$ 替代硬截断：

$$
\mathrm{SiTU\text{-}GLU}(\mathbf{x}) = \left[\beta_1 \tanh\!\left(\frac{\mathbf{W}_g \mathbf{x}}{\beta_1}\right) \odot \sigma(\mathbf{W}_g \mathbf{x})\right] \odot \left[\beta_2 \tanh\!\left(\frac{\mathbf{W}_u \mathbf{x}}{\beta_2}\right)\right]
$$

当 $x$ 接近 $0$ 时，$\beta\tanh(x/\beta) \approx x$，与标准 SwiGLU 一阶等价。当 $|x|$ 较大时，输出平滑趋近于饱和界，同时保留非零导数 $\operatorname{sech}^2(x/\beta) > 0$。Kimi K3 取 $\beta_1 = 4, \beta_2 = 25$，将单通道输出严格限制在 $[-100, 100]$ 之内。该机制与潜空间 MoE 稳定性的完整分析见 [Latent MoE 结构设计与训练稳定性分析](/post/latent-moe-architecture-and-stability)。

下图左面板对比了 $\mathrm{ReLU}$ 与 $\mathrm{ReLU}^2$ 的增长与零区稀疏特征。右面板以同通道输入 $g = u = x$ 对比了标准无界 SwiGLU、取 $c=7$ 的硬裁剪 Clamped SwiGLU，以及取 $\beta_1=4, \beta_2=25$ 的 Kimi K3 SiTU-GLU 输出曲线：

![Squared ReLU 稀疏增长与有界门控（Clamped SwiGLU / SiTU-GLU）对比](./assets/act-relu2-and-bounded-glu.svg)

### 2.6 主流激活函数指标对照

| 激活函数 | 数学形式 | FFN 矩阵数 | 负区行为 | 典型优势与局限 | 代表模型 |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **ReLU** | $\max(0, x)$ | 2 | 恒为 $0$ | 计算最简、高零激活率，但存在死神经元与原点不可微 | 原始 Transformer、OPT |
| **GELU** | $x \cdot \Phi(x)$ | 2 | 微小负谷（$-0.17$） | 处处平滑、无死神经元，需 `erf` 或 `tanh` 近似 | BERT、GPT-2/3、Falcon |
| **SiLU / Swish** | $x \cdot \sigma(x)$ | 2 | 较宽负谷（$-0.28$） | 仅需 Sigmoid、导数易复用，多作为门控组件使用 | EfficientNet、SwiGLU 基座 |
| **GeGLU** | $\mathrm{GELU}(W_g x) \odot W_u x$ | 3（$d_{\mathrm{ff}} \approx \frac{8}{3}d$） | 平滑门控 | 双路乘性表达力强，Google 体系长期沿用 | T5 v1.1、Gemma 1/2/3 |
| **SwiGLU** | $\mathrm{SiLU}(W_g x) \odot W_u x$ | 3（$d_{\mathrm{ff}} \approx \frac{8}{3}d$） | 平滑门控 | 同参数下收敛稳定，2023 年后主流默认，但无界易放大离群值 | PaLM、Llama 1–4、Qwen 2.5/3、DeepSeek-V3 |
| **Squared ReLU** | $\max(0, x)^2$ | 2 | 恒为 $0$ | 原点 $C^1$ 光滑、~90% 高稀疏，两矩阵省解码访存 | Primer、Nemotron-H、Nemotron 3 |
| **Clamped SwiGLU** | $\mathrm{SiLU}(\min(g,c)) \odot \mathrm{clip}(u,\pm c)$ | 3 | 负区保留、正区硬截断 | 直接阻断 FP8/MoE 极值溢出，但饱和区导数归零 | OpenAI `gpt-oss`、Megatron-LM |
| **SiTU-GLU** | $[\beta_1\tanh(g/\beta_1)\sigma(g)] \odot [\beta_2\tanh(u/\beta_2)]$ | 3 | 光滑有界 | 严格有界（$\le \beta_1\beta_2$），且处处保留非零纠偏梯度 | Kimi K3（2.78T LatentMoE） |

## 3. 归一化层：LayerNorm 与 RMSNorm 的访存比较

视觉 CNN 常用 BatchNorm 沿 batch 维度统计均值和方差。但在大语言模型中，输入序列长度可变，分布式训练时单卡 micro-batch 常小至 1 或 2，推理解码又需要逐 token 独立前向。沿 batch 维统计会引入训推分布错位。因此，Transformer 从一开始就采用沿**单个 token 自身特征维度 $d$** 计算统计量的 **LayerNorm**，随后转向更轻量的 **RMSNorm**。

### 3.1 LayerNorm 与 RMSNorm 公式对比

给定单个 token 的隐藏向量 $\mathbf{x} = (x_1, \dots, x_d) \in \mathbb{R}^d$。

Ba et al. 在 2016 年提出 **LayerNorm**。该算子先执行**均值中心化**（re-centering），再执行**标准差缩放**（re-scaling），最后施加两组可学习参数 $\boldsymbol{\gamma}, \boldsymbol{\beta} \in \mathbb{R}^d$：

$$
\mu = \frac{1}{d}\sum_{i=1}^{d} x_i, \qquad \sigma^2 = \frac{1}{d}\sum_{i=1}^{d} (x_i - \mu)^2, \qquad \mathrm{LayerNorm}(\mathbf{x})_i = \frac{x_i - \mu}{\sqrt{\sigma^2 + \varepsilon}} \cdot \gamma_i + \beta_i
$$

Zhang & Sennrich 在 2019 年提出 **RMSNorm**，验证了一个直接假设：LayerNorm 稳定训练的作用来自**缩放不变性**，而非均值平移不变性。它省去减均值 $\mu$ 与加偏置 $\boldsymbol{\beta}$，只保留均方根（Root Mean Square）缩放和单组增益参数 $\boldsymbol{\gamma}$：

$$
\mathrm{RMS}(\mathbf{x}) = \sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}, \qquad \mathrm{RMSNorm}(\mathbf{x})_i = \frac{x_i}{\mathrm{RMS}(\mathbf{x})} \cdot \gamma_i
$$

取 4 维向量 $\mathbf{x} = [2.0, 2.0, 4.0, 4.0]$，忽略 $\varepsilon$ 并设 $\gamma_i = 1, \beta_i = 0$，可以直观对比两者输出。

LayerNorm 先算均值 $\mu = 3.0$，中心化得到 $[-1, -1, 1, 1]$，再算方差 $\sigma^2 = 1.0$，最终输出零均值向量 $[-1.0, -1.0, 1.0, 1.0]$。

RMSNorm 直接算平方均值 $\frac{4+4+16+16}{4} = 10$，得到 $\mathrm{RMS} = \sqrt{10} \approx 3.162$，相除后输出 $[0.632, 0.632, 1.265, 1.265]$。它保留了元素符号和相对比例，仅将向量整体长度缩放到 $\sqrt{d}$ 附近。

### 3.2 RMSNorm 的硬件访存优势与实现细节

归一化层是典型的**访存受限算子**，算术强度远低于矩阵乘法。每个 Transformer 层至少调用 2 次归一化算子。启用 Sandwich-Norm 或 QK-Norm 时，单层调用次数会增至 4–6 次。

在规约计算上，LayerNorm 需要同时统计均值和方差，必须执行两遍扫描或单遍 Welford 融合规约，寄存器和指令压力更高。RMSNorm 只需对 $x_i^2$ 执行一次规约，规约工作量减半。

在参数访存上，RMSNorm 去掉了偏置 $\boldsymbol{\beta}$，前向读写权重张量减半，反向传播也省去了对 $\boldsymbol{\beta}$ 的梯度规约。

在实测表现上，Zhang & Sennrich 在 2019 年的论文中测得，RMSNorm 相比 LayerNorm 可在不同模型与后端上减少 **7%–64%** 的归一化耗时，同时保持持平的收敛精度。

下面给出最小可运行的 PyTorch 核心骨架，包含 FP32 规约精度保护与 SwiGLU FFN：

```python title="rmsnorm_swiglu_skeleton.py"
import torch
import torch.nn as nn
import torch.nn.functional as F

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * rms).type_as(x) * self.weight

class SwiGLUFFN(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
```

> [!TIP] 低精度训练中的 FP32 规约细节
> 在 BF16 或 FP16 训练中，计算平方和 `x.pow(2).mean()` 必须在 FP32 中累加，对应上述代码中的 `x.float()`。直接在半精度下累加数千维平方和会产生较大舍入误差，单个通道的离群值平方后也可能溢出并触发 `NaN`。

## 4. 归一化位置选择：Post-Norm、Pre-Norm、Sandwich-Norm 与 QK-Norm

选定 RMSNorm 之后，更关键的架构决策是**归一化层在 Transformer 块中的放置位置**。位置变化直接改写反向梯度通路、深层残差流的幅值增长规律，以及自注意力的 logit 分布。

![LayerNorm 与 RMSNorm 及四种 Transformer 归一化位置对比](./assets/norm-layernorm-rmsnorm-placement.svg)

### 4.1 Post-Norm 与 Pre-Norm：残差主干与梯度通路

2017 年原始 Transformer 与 BERT 采用 **Post-Norm**，将归一化放在残差相加**之后**：

$$
\mathbf{h}_{\mathrm{out}} = \mathrm{Norm}\bigl(\mathbf{x} + F(\mathbf{x})\bigr)
$$

每次残差相加后都会被归一化重缩，因此 Post-Norm 能严格约束每层输出方差，在浅层网络中常能学出略强的特征表示。但 Xiong et al. 在 2020 年通过平均场理论证明，初始化阶段 Post-Norm 靠近输出层的梯度极大。反向梯度必须连续穿过每一层的归一化雅可比矩阵。若不配置精细的 Learning Rate Warmup，训练容易梯度爆炸或发散。

GPT-2/3、Llama 1–3、Qwen 2.5 与 DeepSeek-V3 采用 **Pre-Norm**，将归一化移到子层分支的**输入侧**：

$$
\mathbf{h}_{\mathrm{out}} = \mathbf{x} + F\bigl(\mathrm{Norm}(\mathbf{x})\bigr)
$$

这种布局形成从词嵌入层直达最终输出的无阻挡恒等通道。反向梯度始终包含恒等项 $\mathbf{I}$，显著降低了超参调优难度，即使去掉 Warmup 也能稳定收敛。

当网络深度扩展到数十层乃至近百层时，Pre-Norm 会出现深层稀释问题。由于每层输出都以固定权重 $1$ 直接累加，残差主干范数 $\|\mathbf{h}_l\|$ 随层深近似按 $O(L)$ 增长。进入深层后，Pre-Norm 将膨胀后的主干重新拉回单位尺度，导致单层增量在总表示中的占比不断缩小，这一现象称为 PreNorm 稀释。若希望从深度聚合机制上缓解该问题，可参阅 [Attention Residuals（AttnRes）](/post/kimi-attention-residuals-attnres)。

### 4.2 Sandwich-Norm、Peri-LN 与重排输出归一化

为了同时保留 Pre-Norm 的恒等残差通路，又防止单个子层向残差主干注入过大方差，2021 年后出现了两类输出侧归一化方案。

#### Sandwich-Norm 与 Peri-LN

Ding et al. 在 2021 年的 CogView 中最早引入 Sandwich-Norm 抑制 FP16 大模型数值溢出。Google **Gemma 2 / Gemma 3** 沿用了这一布局，*Peri-LN*（`arXiv:2502.02732`）则对其做了系统理论分析。该方案在子层的输入与输出两侧均施加 RMSNorm，且两次归一化都位于残差加法**之前**：

$$
\mathbf{h}_{\mathrm{out}} = \mathbf{x} + \mathrm{RMSNorm}_{\mathrm{post}}\Bigl(F\bigl(\mathrm{RMSNorm}_{\mathrm{pre}}(\mathbf{x})\bigr)\Bigr)
$$

主残差直连通道保持完整，同时每个子层送入残差流的更新向量被约束在可控尺度内，显著压低了深层激活峰值。

#### 重排输出归一化（Reordered RMSNorm）

AllenAI 在 **OLMo 2**（`arXiv:2501.00656`）中采用了更精简的变体。它省略子层前的输入归一化，仅在 Attention 与 MLP 输出后、残差相加前施加 RMSNorm：

$$
\mathbf{h} = \mathbf{x} + \mathrm{RMSNorm}\bigl(\mathrm{Attn}(\mathbf{x})\bigr), \qquad \mathbf{h}_{\mathrm{out}} = \mathbf{h} + \mathrm{RMSNorm}\bigl(\mathrm{MLP}(\mathbf{h})\bigr)
$$

配合 QK-Norm，OLMo 2 在 7B、13B 到 32B 规模上消除了大量训练损失尖刺，即 loss spikes。

### 4.3 QK-Norm：限制注意力 logit 增长

即使主残差流保持稳定，大规模和长上下文训练仍常遇到**注意力熵塌缩**（Attention Entropy Collapse）。随着训练推进，查询 $\mathbf{Q}$ 与键 $\mathbf{K}$ 的向量模长持续增大，点积 $\mathbf{Q}\mathbf{K}^\top / \sqrt{d_k}$ 的最大 logit 会涨到数十甚至上百。此时 Softmax 把几乎全部概率质量集中到单个 token 上，输出趋近 one-hot，反向梯度骤降并可能触发低精度溢出。Softmax 数值溢出与分块稳定处理细节见 [Safe Softmax、Online Softmax 与 FlashAttention](/post/online-softmax-flashattention-tiling-and-mask-nan)。

Dehghani et al. 在 2023 年的 **ViT-22B** 中验证了 **QK-Norm** 的作用。在计算点积注意力前，算子对 $\mathbf{Q}$ 和 $\mathbf{K}$ 分别做逐头归一化：

$$
\hat{\mathbf{Q}} = \mathrm{RMSNorm}(\mathbf{Q}), \qquad \hat{\mathbf{K}} = \mathrm{RMSNorm}(\mathbf{K}), \qquad \mathrm{Attention} = \mathrm{Softmax}\!\left(\frac{\hat{\mathbf{Q}}\hat{\mathbf{K}}^\top}{\sqrt{d_k}}\right)\mathbf{V}
$$

现代 LLM 多使用 RMSNorm 实现 QK-Norm，Llama 4 等模型则采用无参数的逐头 RMSNorm。对 $\mathbf{Q}$ 与 $\mathbf{K}$ 归一化后，注意力分数仅由向量夹角和可学习缩放因子决定，从源头切断了点积随权重范数无界增长的路径。2025 年发布的 **Gemma 3** 用 QK-Norm 直接替代了 Gemma 2 的注意力 logit 软帽。**Qwen 3**、**OLMo 2** 与 **Llama 4** 也将其纳入标准注意力层，其中 Llama 4 在 `config.json` 中通过 `use_qk_norm: true` 开启该选项。

采用低秩潜空间注意力的 **DeepSeek-V3**（`arXiv:2412.19437`）则把归一化施加在压缩后的低秩潜向量上。具体实现用 `q_a_layernorm` 处理 $\mathbf{c}_t^Q$，用 `kv_a_layernorm` 处理 $\mathbf{c}_t^{KV}$，底层均执行 RMSNorm。这一设计在控制 KV Cache 体积的同时，稳定了多头还原前的输入尺度。完整机制见 [DeepSeek MLA：低秩 KV 压缩、解耦 RoPE 与矩阵吸收](/post/deepseek-mla-kv-compression-weight-absorption)。

### 4.4 2024–2026 主流大模型激活与归一化配置对照

下表汇总近年主流开源大模型的配置，均核验自官方技术报告或 Hugging Face `config.json`：

| 模型家族 | 激活函数 | 归一化算子 | 主干归一化位置 | 注意力 / 特殊归一化 |
| :--- | :--- | :--- | :--- | :--- |
| **Llama 3 / 3.1** | SwiGLU | RMSNorm | Pre-Norm | 无 QK-Norm |
| **Llama 4**（Scout 等） | SwiGLU | RMSNorm | Pre-Norm | **QK-Norm**（RoPE 层后无参逐头 RMSNorm，`use_qk_norm`） |
| **Qwen 2.5** | SwiGLU | RMSNorm | Pre-Norm | 带 QKV 偏置，无 QK-Norm |
| **Qwen 3** | SwiGLU | RMSNorm | Pre-Norm | **QK-Norm**（逐头 RMSNorm，移除 QKV 偏置） |
| **DeepSeek-V3** | SwiGLU（Dense + MoE） | RMSNorm | Pre-Norm | MLA 低秩潜向量 RMSNorm（`q_a_layernorm` / `kv_a_layernorm`） |
| **Gemma 2** | GeGLU（`gelu_pytorch_tanh`） | RMSNorm | **Sandwich-Norm**（Pre + Post） | Attention & Final Logit Soft-Capping |
| **Gemma 3** | GeGLU（`gelu_pytorch_tanh`） | RMSNorm | **Sandwich-Norm**（Pre + Post） | **QK-Norm**（替代 Gemma 2 注意力软帽） |
| **OLMo 2** | SwiGLU | RMSNorm | **Reordered Output-Norm**（仅子层输出侧） | **QK-Norm**（RMSNorm） |
| **NVIDIA Nemotron-H / 3** | **Squared ReLU**（`relu2`） | RMSNorm | Pre-Norm | 混合 Mamba-2 + Attention + MoE |
| **OpenAI `gpt-oss`** | **Clamped SwiGLU**（`limit=7.0`） | RMSNorm | Pre-Norm | 门支 $\alpha=1.702$ 硬裁剪 + 线性支 `+1` 偏移 |
| **Kimi K3**（2.78T） | **SiTU-GLU**（$\beta_1=4,\beta_2=25$） | RMSNorm | Pre-Norm + Block AttnRes | LatentMoE 上投影前 RMSNorm + 深度 Key RMSNorm |

## 5. 架构选型参考

从零搭建或改造大模型结构时，可按目标硬件与训练约束直接决策。

#### 通用稠密模型或标准 MoE 基线

优先选用 **Pre-RMSNorm + SwiGLU**，并将中间维度按 $\frac{8}{3}d$ 对齐至 128 或 256 的倍数。这一组合的算子生态最成熟，vLLM、SGLang、Megatron-LM 与 TorchTitan 均提供现成的融合内核。

#### 中大参数规模或超长上下文训练

默认开启逐头 RMSNorm 形式的 **QK-Norm**。它的额外访存开销很小，但能直接阻止注意力 logit 爆炸和熵塌缩。若模型深度超过 48 层且出现深层激活膨胀，可进一步评估 **Sandwich-Norm / Peri-LN** 或 **OLMo 2 风格输出归一化**。

#### FP8/FP4 低精度训练与高稀疏 MoE

若监控到专家 FFN 通道出现极端离群值，可启用 Megatron-LM 风格的 **Clamped SwiGLU** 快速截断上界。如果希望在封顶门控乘积幅值的同时保持全局光滑可导，可改用 **SiTU-GLU**。

#### 低延迟解码带宽优先场景

当推理瓶颈集中在权重读取，且系统计划利用激活稀疏度加速时，可评估两矩阵非门控的 **Squared ReLU**，对应配置 `relu2`。它省去一路投影权重加载，并能维持约 90% 的高激活稀疏率。

## 参考文献

1. Vaswani, A., Shazeer, N., Parmar, N., et al. **[Attention Is All You Need](https://arxiv.org/abs/1706.03762)**. NeurIPS 2017 / arXiv:1706.03762. — 确立原始 Transformer 的 ReLU FFN 与 Post-LayerNorm 基线结构。
2. Ba, J. L., Kiros, J. R., & Hinton, G. E. **[Layer Normalization](https://arxiv.org/abs/1607.06450)**. arXiv:1607.06450, 2016. — 提出沿特征维度统计均值与方差的 LayerNorm 形式。
3. Hendrycks, D., & Gimpel, K. **[Gaussian Error Linear Units (GELUs)](https://arxiv.org/abs/1606.08415)**. arXiv:1606.08415, 2016. — 提出精确高斯 CDF 门控 GELU 与 `tanh` 快速近似公式。
4. Elfwing, S., Uchibe, E., & Doya, K. **[Sigmoid-Weighted Linear Units for Neural Network Function Approximation in Reinforcement Learning](https://arxiv.org/abs/1702.03118)**. Neural Networks / arXiv:1702.03118, 2017. — 首次提出 SiLU（$x\cdot\sigma(x)$）自门控激活单元。
5. Ramachandran, P., Zoph, B., & Le, Q. V. **[Searching for Activation Functions](https://arxiv.org/abs/1710.05941)**. arXiv:1710.05941, 2017. — 通过自动搜索发现 Swish 激活函数并验证其深层平滑优势。
6. Dauphin, Y. N., Fan, A., Auli, M., & Grangier, D. **[Language Modeling with Gated Convolutional Networks](https://arxiv.org/abs/1612.08083)**. ICML 2017 / arXiv:1612.08083. — 提出门控线性单元 GLU 的双路逐元素乘积结构。
7. Shazeer, N. **[GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)**. arXiv:2002.05202, 2020. — 提出 GeGLU 与 SwiGLU，并确立 $\frac{2}{3}\times 4d$ 隐藏维度参数等价换算标准。
8. Zhang, B., & Sennrich, R. **[Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)**. NeurIPS 2019 / arXiv:1910.07467. — 提出去掉均值中心化的 RMSNorm 并报告 7%–64% 的归一化加速。
9. Xiong, R., Yang, Y., He, D., et al. **[On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745)**. ICML 2020 / arXiv:2002.04745. — 通过平均场理论证明 Post-LN 初始化梯度过大需依赖 Warmup，而 Pre-LN 梯度更平稳。
10. So, D. R., Mańke, W., Liu, H., et al. **[Primer: Searching for Efficient Transformers for Language Modeling](https://arxiv.org/abs/2109.08668)**. NeurIPS 2021 / arXiv:2109.08668. — 通过架构搜索提出 Squared ReLU（$\max(0, x)^2$）激活函数。
11. Ding, M., Yang, Z., Hong, W., et al. **[CogView: Mastering Text-to-Image Generation via Transformers](https://arxiv.org/abs/2105.13290)**. NeurIPS 2021 / arXiv:2105.13290. — 提出 Sandwich-LN，在子层输入与输出双侧施加归一化抑制深层数值溢出。
12. Dehghani, M., Djolonga, J., Mustafa, B., et al. **[Scaling Vision Transformers to 22 Billion Parameters](https://arxiv.org/abs/2302.05442)**. ICML 2023 / arXiv:2302.05442. — 提出并验证大规模注意力稳定性机制 QK-Norm。
13. Zhang, Z., Song, Y., Yu, G., et al. **[ReLU² Wins: Discovering Efficient Activation Functions for Sparse LLMs](https://arxiv.org/abs/2402.03804)**. arXiv:2402.03804, 2024. — 系统评估大模型激活稀疏性，表明 Squared ReLU 在接近 90% 稀疏度下性能损失低于 0.1%。
14. Gemma Team (Google DeepMind). **[Gemma 2: Improving Open Language Models at a Practical Size](https://arxiv.org/abs/2408.00118)** (arXiv:2408.00118, 2024) & **[Gemma 3 Technical Report](https://arxiv.org/abs/2503.19786)** (arXiv:2503.19786, 2025). — 记录 GeGLU（`gelu_pytorch_tanh`）、Sandwich-RMSNorm 与 Gemma 3 用 QK-Norm 替代注意力软帽的架构演进。
15. DeepSeek-AI. **[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)**. arXiv:2412.19437, 2024. — 记录 Pre-RMSNorm、SwiGLU 与 MLA 低秩潜空间归一化设计。
16. OLMo Team (AI2). **[2 OLMo 2 Furious](https://arxiv.org/abs/2501.00656)**. arXiv:2501.00656, 2025. — 给出重排输出侧 RMSNorm 与 QK-Norm 联合抑制损失尖刺的工程实践。
17. Kim, J., Lee, B., Park, C., et al. **[Peri-LN: Revisiting Normalization Layer in the Transformer Architecture](https://arxiv.org/abs/2502.02732)**. arXiv:2502.02732, 2025. — 形式化分析子层外围双侧归一化（Peri-LN / Sandwich-LN）对深层方差与梯度增长的约束作用。
18. NVIDIA. **[Nemotron-H: A Family of Accurate and Efficient Hybrid Mamba-Transformer Models](https://arxiv.org/abs/2504.03624)** (arXiv:2504.03624, 2025), **[Nemotron 3 Nano](https://arxiv.org/abs/2512.20848)** (arXiv:2512.20848, 2025) & **[LatentMoE](https://arxiv.org/abs/2601.18089)** (arXiv:2601.18089, 2026). — 记录 Squared ReLU（`relu2`）与 RMSNorm 在现代高效混合架构与 MoE 中的大规模应用。
19. Qwen Team. **[Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)**. arXiv:2505.09388, 2025. — 记录 Qwen3 在 Pre-RMSNorm + SwiGLU 基础上全面引入逐头 QK-Norm 并移除 QKV 偏置。
20. OpenAI. **[gpt-oss-120b & gpt-oss-20b Model Card](https://arxiv.org/abs/2508.10925)**. arXiv:2508.10925, 2025. — 记录 MoE 专家中带硬裁剪上限（`limit=7.0`）与 `+1` 偏移的 SwiGLU 变体及 Pre-RMSNorm 配置。
21. Moonshot AI. **[Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653)**. arXiv:2607.24653, 2026. — 提出光滑有界门控激活 SiTU-GLU（$\beta_1=4, \beta_2=25$）及多处潜空间与深度 Key RMSNorm 稳定化机制。
