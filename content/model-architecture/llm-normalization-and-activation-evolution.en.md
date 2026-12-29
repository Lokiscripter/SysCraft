---
title: "LLM Activation Functions and Normalization Layers: ReLU, SwiGLU, RMSNorm, and QK-Norm"
subtitle: "Curves and gated FFN structures of 2016–2026 LLM activations, plus LayerNorm vs. RMSNorm memory traffic and four placement patterns"
keywords: ["SwiGLU", "RMSNorm", "QK-Norm", "Activation Functions", "Normalization"]
summary: "Activation functions add nonlinearity to feed-forward networks, and normalization layers bound forward activations and backward gradients. Using 2016–2026 LLM papers and open-weight configs, this article covers ReLU, GELU, SiLU, GeGLU/SwiGLU, Squared ReLU, Clamped SwiGLU, and SiTU-GLU. It also compares LayerNorm and RMSNorm memory traffic, along with Post-Norm, Pre-Norm, Sandwich-Norm, and QK-Norm placement trade-offs."
sourceUpdated: "2026-12-29"
---

Inside each Transformer layer, activation functions and normalization layers hold less than $1\%$ of total parameters. Yet both components affect whether training converges stably over trillions of tokens and how efficiently inference uses memory bandwidth. Without activations, stacked linear layers collapse into a single matrix multiplication. Without proper normalization placement, deep residual sums and attention dot products push activations outside the safe range of BF16 or FP8.

The original 2017 Transformer used **ReLU + Post-LayerNorm**. By 2024–2026, open-weight LLMs such as Llama 3/4, Qwen 3, DeepSeek-V3, Gemma 3, OLMo 2, Nemotron 3, and Kimi K3 adopted **RMSNorm** and **gated or highly sparse activations**. In deep and long-context models, these designs also add **QK-Norm** or **output-side normalization**. The sections below examine the math and systems trade-offs behind each design shift in chronological order.

## 1. Activation Function Timeline: Three Engineering Threads

Over the past ten years, only a few activation functions entered mainstream LLM pre-training. Plotting 2016–2026 models on one timeline shows three clear engineering threads:

![Timeline of mainstream LLM activation functions from 2016 to 2026](./assets/activation-evolution-timeline.svg)

Phase 1 (2016–2019) replaced hard cutoffs with smooth gradients to fix dying neurons. ReLU zeroes both its output and derivative on the negative half-axis, leaving channels permanently inactive. GELU and SiLU (Swish) keep a smooth negative dip with non-zero gradients. Both became standard choices across BERT and GPT-2/3 models.

Phase 2 (2020–2024) adopted dual-branch gating for higher feed-forward expressivity. Shazeer (2020) combined GLU gating with GELU and SiLU to introduce GeGLU and SwiGLU. Scaling hidden width from $4d$ down to $\frac{8}{3}d$ keeps total parameters equal to a standard FFN. At matched compute, three-matrix gated FFNs consistently beat two-matrix FFNs and became the default across post-2023 open LLMs.

Phase 3 (2024–2026) focused on sparsity and boundedness for low-precision training and decoding bandwidth. As FP8/FP4 training and large MoE models grew common, two paths emerged. NVIDIA revived two-matrix non-gated Squared ReLU ($\mathrm{ReLU}^2$) in Nemotron-H and Nemotron 3 to raise activation sparsity and cut decoding memory traffic. Meanwhile, OpenAI `gpt-oss` and Moonshot Kimi K3 bounded multiplicative gates with hard clamping (Clamped SwiGLU) and smooth soft-capping (SiTU-GLU) to stop outlier overflow.

## 2. Curves and Gating Structures of Mainstream Activations

To analyze an activation function, inspect two curves together. The forward output $f(x)$ determines how the layer filters and scales features. The first derivative $f'(x)$ controls how gradients pass backward through the neuron.

### 2.1 ReLU: Piecewise Linearity and Dying Neurons

Both the 2017 Transformer (Vaswani et al., 2017) and Meta OPT use ReLU (Rectified Linear Unit) in their FFN layers:

$$
\mathrm{ReLU}(x) = \max(0, x), \qquad \mathrm{ReLU}'(x) = \begin{cases} 1, & x > 0 \\ 0, & x < 0 \end{cases}
$$

Concrete points show its piecewise behavior directly. At $x = 2.0$, the output is $2.0$ and the derivative is $1$, passing gradients unchanged without sigmoid saturation. At $x = -2.0$, both the output and the derivative drop to $0$, turning the channel off completely.

![ReLU activation curve and step-function first derivative](./assets/act-relu-curve.svg)

ReLU costs a single comparison in hardware and produces roughly 50% zero-activation sparsity. In deep Transformer pre-training, however, it has two well-known limitations.

The first limitation is dying neurons (Dying ReLU). If a large weight update shifts a neuron's pre-activations below $0$ across all training inputs, its output and derivative stay identically $0$. Backpropagation can no longer update that unit.

The second limitation is a non-differentiable kink at the origin. The derivative jumps discontinuously from $0$ to $1$ at $x = 0$, making the local optimization surface less smooth than continuously differentiable functions.

### 2.2 GELU: Gaussian Probabilistic Gating and Fast Approximation

Hendrycks & Gimpel (2016) proposed GELU (Gaussian Error Linear Unit) as input-dependent stochastic regularization. It multiplies input $x$ by the standard normal cumulative distribution function $\Phi(x) = P(X \le x)$. Larger positive inputs push $\Phi(x)$ toward $1$. More negative inputs push $\Phi(x)$ toward $0$, with a smooth transition everywhere:

$$
\mathrm{GELU}(x) = x \cdot \Phi(x) = \frac{x}{2}\left(1 + \operatorname{erf}\!\left(\frac{x}{\sqrt{2}}\right)\right)
$$

Differentiating gives a smooth derivative, where $\phi(x) = \frac{1}{\sqrt{2\pi}}e^{-x^2/2}$ is the standard normal PDF:

$$
\mathrm{GELU}'(x) = \Phi(x) + x \cdot \phi(x)
$$

At $x = 0$, GELU outputs $0$ and its derivative equals $\mathrm{GELU}'(0) = 0.5$. On the negative half-axis, the curve dips to a global minimum of $-0.1700$ at $x \approx -0.7518$ and then decays toward zero. On the positive side, the derivative peaks near $1.1289$ at $x = \sqrt{2} \approx 1.4142$ before approaching $1$. At $x = -1.0$, the output stays at $-0.1587$ with a non-zero gradient, which prevents dying neurons.

![Exact GELU curve and first derivative](./assets/act-gelu-curve.svg)

Because $\operatorname{erf}(\cdot)$ ran slowly on older hardware, the paper also introduced a $\tanh$ approximation. PyTorch and Hugging Face configs name this variant `gelu_pytorch_tanh`:

$$
\mathrm{GELU}_{\tanh}(x) = 0.5 x \left(1 + \tanh\!\left(\sqrt{\frac{2}{\pi}}\left(x + 0.044715 x^3\right)\right)\right)
$$

Across $x \in [-5, 5]$, this approximation stays within a maximum absolute error of $4.73 \times 10^{-4}$ of exact GELU. BERT, GPT-2, GPT-3, and Falcon used GELU directly in two-matrix FFNs. Google Gemma 2 and Gemma 3 keep it inside GeGLU as `gelu_pytorch_tanh`.

### 2.3 SiLU and Swish: Self-Gated Smooth Activation

Elfwing et al. (2017) proposed SiLU (Sigmoid Linear Unit). Ramachandran et al. (2017) independently discovered Swish ($x \cdot \sigma(\beta x)$) through neural architecture search. At $\beta = 1$, both formulas are identical:

$$
\mathrm{SiLU}(x) = x \cdot \sigma(x) = \frac{x}{1 + e^{-x}}
$$

Its derivative depends only on $\sigma(x)$, so backward kernels can reuse the forward sigmoid directly:

$$
\mathrm{SiLU}'(x) = \sigma(x)\bigl(1 + x(1 - \sigma(x))\bigr)
$$

Plotted beside ReLU and GELU, SiLU is smooth everywhere with derivative $0.5$ at the origin. On the negative half-axis, however, SiLU forms a wider and deeper non-monotonic dip. Its minimum reaches $-0.2785$ at $x \approx -1.2785$, compared to $-0.1700$ for GELU. At concrete points, $x = -2.0$ gives $-0.2384$, $x = -1.0$ gives $-0.2689$, and $x = 1.0$ gives $0.7311$.

![SiLU / Swish curve and first derivative](./assets/act-silu-curve.svg)

In kernel code, SiLU requires only one exponential and one reciprocal. It avoids `erf` and avoids a cubic polynomial plus `tanh`. Modern LLMs rarely use standalone SiLU in two-matrix FFNs, yet it forms the gating core of **SwiGLU**.

### 2.4 GLU Family: Dual-Branch Gating and Parameter Parity in GeGLU and SwiGLU

ReLU, GELU, and SiLU are **single-branch element-wise activations** applied after one linear up-projection. Dauphin et al. (2017) introduced the **Gated Linear Unit (GLU)** for convolutional language models. GLU splits the hidden state into a linear content projection and a sigmoid gate, then combines them via Hadamard product ($\odot$):

$$
\mathrm{GLU}(\mathbf{x}) = \sigma(\mathbf{W}_g \mathbf{x}) \odot (\mathbf{W}_u \mathbf{x})
$$

Shazeer (2020) tested replacing the sigmoid with GELU (**GeGLU**) and SiLU (**SwiGLU**) inside Transformer FFNs. Modern LLMs omit linear biases, giving:

$$
\mathrm{FFN}_{\mathrm{SwiGLU}}(\mathbf{x}) = \mathbf{W}_d \Bigl(\mathrm{SiLU}(\mathbf{W}_g \mathbf{x}) \odot (\mathbf{W}_u \mathbf{x})\Bigr)
$$

$$
\mathrm{FFN}_{\mathrm{GeGLU}}(\mathbf{x}) = \mathbf{W}_d \Bigl(\mathrm{GELU}(\mathbf{W}_g \mathbf{x}) \odot (\mathbf{W}_u \mathbf{x})\Bigr)
$$

Dual-branch gating lets each token modulate channels dynamically from context, adding second-order multiplicative interactions across features. At equal compute, this structure lowers pre-training perplexity. Adding $\mathbf{W}_g$, however, introduces a third weight matrix. Keeping the standard $4d$ width would raise both parameter count and FLOPs by $1.5\times$.

To keep **strict parameter and FLOP parity**, models scale the intermediate width $d_{\mathrm{ff}}$ by $2/3$:

$$
2 \cdot d \cdot (4d) = 3 \cdot d \cdot d_{\mathrm{ff}} \implies d_{\mathrm{ff}} = \frac{8}{3} d \approx 2.67 d
$$

GPU implementations round $\frac{8}{3}d$ up to a multiple of 128 or 256 to align with Tensor Core tiles and memory boundaries. In Llama 2 7B ($d = 4096$), the exact value $\frac{8}{3} \times 4096 \approx 10922.7$ rounds up to $d_{\mathrm{ff}} = 11008 = 43 \times 256$.

![Comparison of standard two-matrix FFN and three-matrix gated SwiGLU / GeGLU architectures](./assets/act-glu-swiglu-geglu.svg)

Among open-weight models, PaLM, Llama 1–4, Mistral/Mixtral, Qwen 2.5/3, and DeepSeek-V2/V3 use **SwiGLU**. Google kept **GeGLU** with `gelu_pytorch_tanh` across T5 v1.1 and Gemma 1/2/3. Pre-training quality stays virtually tied between the two. SwiGLU gives simpler kernel fusion because one `SiLU` fuses with a combined `W_g`/`W_u` GEMM.

### 2.5 Sparse and Bounded Activations: Squared ReLU, Clamped SwiGLU, and SiTU-GLU

Under FP8/FP4 training, long contexts, and high-sparsity MoE, vanilla SwiGLU hits two engineering limits. First, dual-branch gating increases weight reads during small-batch decoding and lowers activation sparsity. Second, multiplying two unbounded positive branches squares outlier magnitudes. Recent industrial models address these two limits with three variants.

#### Squared ReLU ($\mathrm{ReLU}^2$): Two-Matrix Sparse FFN

Google Primer (So et al., 2021) discovered Squared ReLU through evolutionary search:

$$
\mathrm{ReLU}^2(x) = \max(0, x)^2, \qquad \frac{\mathrm{d}}{\mathrm{d}x}\mathrm{ReLU}^2(x) = 2\max(0, x)
$$

It outputs exact zero for $x \le 0$, damps small values in $(0, 1)$, and squares strong features above $1$. Its first derivative equals $0$ continuously at $x = 0$, removing ReLU's kink. In *ReLU² Wins* (Zhang et al., 2024), researchers at Tsinghua University showed that $\mathrm{ReLU}^2$ holds roughly $90\%$ activation sparsity with under $0.1\%$ accuracy drop.

Squared ReLU uses a **two-matrix single-branch FFN** (`up` + `down`) and removes the gate matrix completely. NVIDIA sets `"mlp_hidden_act": "relu2"` in **Nemotron-H** (`arXiv:2504.03624`, FP8 pre-training) and **Nemotron 3 Nano / Super** (`arXiv:2512.20848`, `arXiv:2601.18089`). Across hybrid Mamba-Transformer blocks and MoE experts, this choice trades the third projection for high sparsity and lower decoding weight traffic.

#### Clamped SwiGLU: Asymmetric Hard Clamping

In standard SwiGLU, if the gate branch $g$ and up branch $u$ both take large positive values on the same channel, $\mathrm{SiLU}(g) \cdot u \approx g \cdot u$ grows quadratically. That product can exceed FP8 or BF16 dynamic range.

Clamped SwiGLU clips both branches in FP32 at threshold $c > 0$ before multiplication:

$$
\tilde{g} = \min(g, c), \qquad \tilde{u} = \operatorname{clip}(u, -c, c)
$$

Only the upper side of the gate needs clamping, because $\mathrm{SiLU}(g)$ already stays inside $[-0.2785, 0)$ for $g < 0$. The linear up branch is clamped symmetrically on both sides. OpenAI's open-weight reasoning model **`gpt-oss`** (`arXiv:2508.10925`) sets `limit = 7.0`, `alpha = 1.702`, and adds a `+1` residual offset on the up branch: $\tilde{g}\cdot\sigma(1.702\tilde{g})\cdot(\tilde{u} + 1)$. `NVIDIA/Megatron-LM` provides a general fused `clamped_swiglu` kernel through `activation_func_clamp_value`.

#### SiTU-GLU: Smooth Soft-Capping With Non-Zero Gradients

Hard clamping is non-differentiable at $\pm c$ and zeroes gradients past the cutoff. Once a channel saturates, weights receive no gradient signal to pull activations back into the safe range. In the 2.78T-parameter **Kimi K3** (`arXiv:2607.24653`), Moonshot AI proposed **SiTU-GLU**, replacing hard clipping with smooth scaled hyperbolic tangents $\beta\tanh(x/\beta)$:

$$
\mathrm{SiTU\text{-}GLU}(\mathbf{x}) = \left[\beta_1 \tanh\!\left(\frac{\mathbf{W}_g \mathbf{x}}{\beta_1}\right) \odot \sigma(\mathbf{W}_g \mathbf{x})\right] \odot \left[\beta_2 \tanh\!\left(\frac{\mathbf{W}_u \mathbf{x}}{\beta_2}\right)\right]
$$

Near zero, $\beta\tanh(x/\beta) \approx x$, matching standard SwiGLU to first order. At large magnitudes, the output approaches its bound smoothly while keeping a non-zero derivative $\operatorname{sech}^2(x/\beta) > 0$. Kimi K3 sets $\beta_1 = 4, \beta_2 = 25$, bounding every channel strictly inside $[-100, 100]$. See [Latent MoE Architecture Design and Training Stability](/post/latent-moe-architecture-and-stability) for the full LatentMoE stability analysis.

The left panel below contrasts $\mathrm{ReLU}$ and $\mathrm{ReLU}^2$ growth and zero-region sparsity. The right panel compares unbounded SwiGLU, hard-clamped SwiGLU ($c=7$), and Kimi K3 SiTU-GLU ($\beta_1=4, \beta_2=25$) along $g = u = x$:

![Comparison of Squared ReLU sparse growth and bounded gated activations (Clamped SwiGLU vs. SiTU-GLU)](./assets/act-relu2-and-bounded-glu.svg)

### 2.6 Comparison of Mainstream Activation Functions

| Activation | Formula | FFN Matrices | Negative Half-Axis | Key Trade-offs | Representative Models |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **ReLU** | $\max(0, x)$ | 2 | Identically $0$ | Cheapest compute and high zero sparsity, but suffers from dying neurons and a kink at $0$ | Original Transformer, OPT |
| **GELU** | $x \cdot \Phi(x)$ | 2 | Small dip ($-0.17$) | Smooth everywhere with no dying units, requires `erf` or `tanh` approximation | BERT, GPT-2/3, Falcon |
| **SiLU / Swish** | $x \cdot \sigma(x)$ | 2 | Wider dip ($-0.28$) | Needs only sigmoid with easy derivative reuse, mainly used inside SwiGLU | EfficientNet, SwiGLU core |
| **GeGLU** | $\mathrm{GELU}(W_g x) \odot W_u x$ | 3 ($d_{\mathrm{ff}} \approx \frac{8}{3}d$) | Smooth gating | Strong multiplicative expressivity, standard in Google models | T5 v1.1, Gemma 1/2/3 |
| **SwiGLU** | $\mathrm{SiLU}(W_g x) \odot W_u x$ | 3 ($d_{\mathrm{ff}} \approx \frac{8}{3}d$) | Smooth gating | Reliable quality at equal params and post-2023 default, but unbounded outliers | PaLM, Llama 1–4, Qwen 2.5/3, DeepSeek-V3 |
| **Squared ReLU** | $\max(0, x)^2$ | 2 | Identically $0$ | $C^1$ smooth at $0$, ~90% sparsity, two matrices reduce decode weight reads | Primer, Nemotron-H, Nemotron 3 |
| **Clamped SwiGLU** | $\mathrm{SiLU}(\min(g,c)) \odot \mathrm{clip}(u,\pm c)$ | 3 | Unclamped negative, hard upper cap | Stops FP8/MoE outlier overflow directly, but has zero gradient past the clamp | OpenAI `gpt-oss`, Megatron-LM |
| **SiTU-GLU** | $[\beta_1\tanh(g/\beta_1)\sigma(g)] \odot [\beta_2\tanh(u/\beta_2)]$ | 3 | Smoothly bounded | Strictly bounded ($\le \beta_1\beta_2$) with non-zero restoring gradient everywhere | Kimi K3 (2.78T LatentMoE) |

## 3. Normalization Layers: LayerNorm vs. RMSNorm Memory Traffic

Vision CNNs often use BatchNorm to compute mean and variance across the batch dimension. In LLMs, sequence lengths vary, distributed micro-batches often shrink to 1 or 2, and autoregressive decoding runs token by token. Batch-level statistics therefore create train-inference distribution mismatch. Transformers adopted **LayerNorm** along **each token's own feature dimension $d$**, and later moved to the leaner **RMSNorm**.

### 3.1 Exact Formulations of LayerNorm and RMSNorm

Consider one token's hidden vector $\mathbf{x} = (x_1, \dots, x_d) \in \mathbb{R}^d$.

**LayerNorm** (Ba et al., 2016) applies **mean re-centering**, then **standard-deviation re-scaling**, and finally two learnable affine vectors $\boldsymbol{\gamma}, \boldsymbol{\beta} \in \mathbb{R}^d$:

$$
\mu = \frac{1}{d}\sum_{i=1}^{d} x_i, \qquad \sigma^2 = \frac{1}{d}\sum_{i=1}^{d} (x_i - \mu)^2, \qquad \mathrm{LayerNorm}(\mathbf{x})_i = \frac{x_i - \mu}{\sqrt{\sigma^2 + \varepsilon}} \cdot \gamma_i + \beta_i
$$

**RMSNorm** (Zhang & Sennrich, 2019) tests a direct hypothesis: LayerNorm stabilizes training mainly through **re-scaling invariance**, not mean re-centering. Dropping mean subtraction $\mu$ and bias $\boldsymbol{\beta}$ leaves only root-mean-square scaling and one gain vector $\boldsymbol{\gamma}$:

$$
\mathrm{RMS}(\mathbf{x}) = \sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}, \qquad \mathrm{RMSNorm}(\mathbf{x})_i = \frac{x_i}{\mathrm{RMS}(\mathbf{x})} \cdot \gamma_i
$$

A 4-element vector $\mathbf{x} = [2.0, 2.0, 4.0, 4.0]$ with $\gamma_i = 1, \beta_i = 0$ (ignoring $\varepsilon$) shows the difference directly.

LayerNorm computes $\mu = 3.0$, centers the vector to $[-1, -1, 1, 1]$ with variance $\sigma^2 = 1.0$, and outputs the zero-mean vector $[-1.0, -1.0, 1.0, 1.0]$.

RMSNorm computes the mean square $\frac{4+4+16+16}{4} = 10$ and $\mathrm{RMS} = \sqrt{10} \approx 3.162$, then divides directly to output $[0.632, 0.632, 1.265, 1.265]$. It keeps signs and relative ratios intact while rescaling the vector norm near $\sqrt{d}$.

### 3.2 Why RMSNorm Runs Faster on Hardware

Normalization is a **memory-bandwidth-bound operator** with far lower arithmetic intensity than matrix multiplication. Each Transformer layer calls normalization at least twice. With Sandwich-Norm or QK-Norm enabled, each layer calls normalization 4 to 6 times.

On reduction work, LayerNorm computes both mean and variance. That takes two passes or a fused single-pass Welford reduction with higher register and instruction pressure. RMSNorm needs only one sum-of-squares reduction, cutting reduction work in half.

On parameter traffic, dropping $\boldsymbol{\beta}$ halves parameter reads and writes in the forward pass. It also removes the bias gradient reduction in the backward pass.

On measured speed, Zhang & Sennrich (2019) reported **7%–64%** lower normalization latency for RMSNorm compared to LayerNorm across models and backends, while matching convergence accuracy.

Below is a minimal runnable PyTorch implementation with FP32 reduction protection and a SwiGLU FFN:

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

> [!TIP] FP32 Reduction in Low-Precision Training
> In BF16 or FP16 training, accumulate `x.pow(2).mean()` in FP32 (as `x.float()` does above). Summing thousands of squared elements directly in half precision introduces large rounding error and can overflow into `NaN` on a single outlier channel.

## 4. Normalization Placement: Post-Norm, Pre-Norm, Sandwich-Norm, and QK-Norm

After choosing RMSNorm as the operator, the larger architectural decision is **where to place normalization inside each Transformer block**. Placement directly changes backward gradient paths, residual-stream growth across depth, and attention logit distributions.

![Comparison of LayerNorm vs. RMSNorm and four Transformer normalization placement patterns](./assets/norm-layernorm-rmsnorm-placement.svg)

### 4.1 Post-Norm vs. Pre-Norm: Residual Stream and Gradient Flow

**Post-Norm** (2017 Transformer, BERT) places normalization **after** the residual addition:

$$
\mathbf{h}_{\mathrm{out}} = \mathrm{Norm}\bigl(\mathbf{x} + F(\mathbf{x})\bigr)
$$

Because every residual sum is immediately rescaled, Post-Norm keeps layer output variance tightly bounded and can learn slightly stronger features in shallow networks. However, Xiong et al. (2020) showed via mean-field theory that Post-Norm creates large gradients near the output layer at initialization. Backward gradients must also cross every layer's normalization Jacobian, causing divergence without careful learning-rate warmup.

**Pre-Norm** (GPT-2/3, Llama 1–3, Qwen 2.5, DeepSeek-V3) moves normalization to the **input** of each sublayer branch:

$$
\mathbf{h}_{\mathrm{out}} = \mathbf{x} + F\bigl(\mathrm{Norm}(\mathbf{x})\bigr)
$$

This layout forms an unobstructed identity path from token embeddings to the final output. Backward gradients always contain the identity term $\mathbf{I}$, which simplifies optimization and lets training converge even without warmup.

At depths of dozens to ~100 layers, Pre-Norm introduces a dilution failure mode. Adding every sublayer output with unit weight causes the residual-stream norm $\|\mathbf{h}_l\|$ to grow roughly as $O(L)$ with depth. Pre-Norm then rescales that growing stream back to unit scale at deeper layers, shrinking each new layer's relative contribution (known as PreNorm dilution). For a depth-wise attention mechanism that addresses this directly, see [Attention Residuals (AttnRes)](/post/kimi-attention-residuals-attnres).

### 4.2 Sandwich-Norm, Peri-LN, and Reordered Output Normalization

To keep Pre-Norm's direct identity path while limiting the variance each sublayer adds to the residual stream, two post-2021 designs place normalization at the sublayer output.

#### Sandwich-Norm and Peri-LN

CogView (Ding et al., 2021) introduced Sandwich-Norm to prevent FP16 overflow. Google adopted it in **Gemma 2 / Gemma 3**, and *Peri-LN* (`arXiv:2502.02732`) provided its theoretical analysis. RMSNorm wraps both the input and output of each sublayer, staying strictly **before** the residual addition:

$$
\mathbf{h}_{\mathrm{out}} = \mathbf{x} + \mathrm{RMSNorm}_{\mathrm{post}}\Bigl(F\bigl(\mathrm{RMSNorm}_{\mathrm{pre}}(\mathbf{x})\bigr)\Bigr)
$$

The main residual path stays intact, while every sublayer update entering it stays bounded. This constraint sharply lowers deep activation spikes.

#### Reordered Output Normalization (Reordered RMSNorm)

AllenAI's **OLMo 2** (`arXiv:2501.00656`) uses a leaner variant. It drops the pre-sublayer norm and applies RMSNorm only to Attention and MLP outputs right before residual addition:

$$
\mathbf{h} = \mathbf{x} + \mathrm{RMSNorm}\bigl(\mathrm{Attn}(\mathbf{x})\bigr), \qquad \mathbf{h}_{\mathrm{out}} = \mathbf{h} + \mathrm{RMSNorm}\bigl(\mathrm{MLP}(\mathbf{h})\bigr)
$$

Paired with QK-Norm, OLMo 2 removed most training loss spikes across 7B, 13B, and 32B runs.

### 4.3 QK-Norm: Bounding Attention Logit Growth

Even with a stable residual stream, large-scale and long-context training often hits **Attention Entropy Collapse**. As training runs, the norms of query $\mathbf{Q}$ and key $\mathbf{K}$ vectors grow, pushing maximum dot-product logits $\mathbf{Q}\mathbf{K}^\top / \sqrt{d_k}$ into the tens or hundreds. Softmax then places nearly all probability mass on a single token (approaching one-hot outputs), shrinking gradients and risking low-precision overflow. See [From Safe Softmax and Online Softmax to FlashAttention](/post/online-softmax-flashattention-tiling-and-mask-nan) for Softmax overflow and tiled stabilization details.

Google validated **QK-Norm** in **ViT-22B** (Dehghani et al., 2023). Before dot-product attention, the layer normalizes $\mathbf{Q}$ and $\mathbf{K}$ per head:

$$
\hat{\mathbf{Q}} = \mathrm{RMSNorm}(\mathbf{Q}), \qquad \hat{\mathbf{K}} = \mathrm{RMSNorm}(\mathbf{K}), \qquad \mathrm{Attention} = \mathrm{Softmax}\!\left(\frac{\hat{\mathbf{Q}}\hat{\mathbf{K}}^\top}{\sqrt{d_k}}\right)\mathbf{V}
$$

Modern LLMs typically use RMSNorm for QK-Norm, and models such as Llama 4 use parameter-free per-head RMSNorm. Normalizing $\mathbf{Q}$ and $\mathbf{K}$ makes attention scores depend on vector angles and learned scales rather than unbounded weight norms, blocking logit blow-up at the source. In 2025, **Gemma 3** replaced Gemma 2's attention logit soft-capping directly with QK-Norm. **Qwen 3**, **OLMo 2**, and **Llama 4** (`use_qk_norm: true` in `config.json`) also adopted it as standard.

**DeepSeek-V3** (`arXiv:2412.19437`), which uses low-rank latent attention (MLA), applies RMSNorm directly to the compressed latent vectors. It places `q_a_layernorm` on $\mathbf{c}_t^Q$ and `kv_a_layernorm` on $\mathbf{c}_t^{KV}$, stabilizing input scales before multi-head up-projection while keeping KV Cache compact. See [DeepSeek MLA Inference Mechanics](/post/deepseek-mla-kv-compression-weight-absorption) for full MLA details.

### 4.4 2024–2026 Open-Weight LLM Configuration Matrix

The table below lists representative open-weight LLMs, verified from official technical reports or Hugging Face `config.json` files:

| Model Family | Activation | Norm Op | Block Placement | Attention / Specialized Norm |
| :--- | :--- | :--- | :--- | :--- |
| **Llama 3 / 3.1** | SwiGLU | RMSNorm | Pre-Norm | No QK-Norm |
| **Llama 4** (Scout, etc.) | SwiGLU | RMSNorm | Pre-Norm | **QK-Norm** (parameter-free per-head RMSNorm after RoPE, `use_qk_norm`) |
| **Qwen 2.5** | SwiGLU | RMSNorm | Pre-Norm | QKV bias, no QK-Norm |
| **Qwen 3** | SwiGLU | RMSNorm | Pre-Norm | **QK-Norm** (per-head RMSNorm, QKV bias removed) |
| **DeepSeek-V3** | SwiGLU (Dense + MoE) | RMSNorm | Pre-Norm | MLA low-rank latent RMSNorm (`q_a_layernorm` / `kv_a_layernorm`) |
| **Gemma 2** | GeGLU (`gelu_pytorch_tanh`) | RMSNorm | **Sandwich-Norm** (Pre + Post) | Attention & Final Logit Soft-Capping |
| **Gemma 3** | GeGLU (`gelu_pytorch_tanh`) | RMSNorm | **Sandwich-Norm** (Pre + Post) | **QK-Norm** (replaces Gemma 2 attention soft-capping) |
| **OLMo 2** | SwiGLU | RMSNorm | **Reordered Output-Norm** (sublayer output only) | **QK-Norm** (RMSNorm) |
| **NVIDIA Nemotron-H / 3** | **Squared ReLU** (`relu2`) | RMSNorm | Pre-Norm | Hybrid Mamba-2 + Attention + MoE |
| **OpenAI `gpt-oss`** | **Clamped SwiGLU** (`limit=7.0`) | RMSNorm | Pre-Norm | Gate $\alpha=1.702$ hard clamp + linear branch `+1` offset |
| **Kimi K3** (2.78T) | **SiTU-GLU** ($\beta_1=4,\beta_2=25$) | RMSNorm | Pre-Norm + Block AttnRes | LatentMoE pre-up-proj RMSNorm + depth-wise key RMSNorm |

## 5. Architecture Selection Checklist

When designing or modifying an LLM architecture, match the activation and normalization choices to your training and serving constraints.

#### General Dense or Standard MoE Baseline

Start with **Pre-RMSNorm + SwiGLU**, and round $d_{\mathrm{ff}} \approx \frac{8}{3}d$ up to a multiple of 128 or 256. Kernel support is the most mature here, with fused implementations across vLLM, SGLang, Megatron-LM, and TorchTitan.

#### Medium-to-Large Scale or Long-Context Training

Enable per-head RMSNorm **QK-Norm** by default. Its extra memory traffic is small, and it directly prevents attention logit blow-up and entropy collapse. Beyond ~48 layers, if deep activation growth appears, evaluate **Sandwich-Norm (Peri-LN)** or **OLMo 2-style output normalization**.

#### FP8/FP4 Training and High-Sparsity MoE

If monitoring catches extreme outlier channels in expert FFNs, Megatron-LM's **Clamped SwiGLU** caps upper bounds immediately. To bound gated products smoothly without zeroing saturated gradients, use **SiTU-GLU**.

#### Low-Latency Decoding Bandwidth Priority

When serving is bounded by weight reads and your runtime exploits activation sparsity, evaluate two-matrix non-gated **Squared ReLU (`relu2`)**. Dropping the gate matrix cuts weight traffic and retains roughly 90% activation sparsity.

## References

1. Vaswani, A., Shazeer, N., Parmar, N., et al. **[Attention Is All You Need](https://arxiv.org/abs/1706.03762)**. NeurIPS 2017 / arXiv:1706.03762. — Establishes the original Transformer baseline with ReLU FFN and Post-LayerNorm.
2. Ba, J. L., Kiros, J. R., & Hinton, G. E. **[Layer Normalization](https://arxiv.org/abs/1607.06450)**. arXiv:1607.06450, 2016. — Introduces LayerNorm computing mean and variance across the feature dimension.
3. Hendrycks, D., & Gimpel, K. **[Gaussian Error Linear Units (GELUs)](https://arxiv.org/abs/1606.08415)**. arXiv:1606.08415, 2016. — Introduces exact Gaussian CDF-gated GELU and its fast `tanh` approximation.
4. Elfwing, S., Uchibe, E., & Doya, K. **[Sigmoid-Weighted Linear Units for Neural Network Function Approximation in Reinforcement Learning](https://arxiv.org/abs/1702.03118)**. Neural Networks / arXiv:1702.03118, 2017. — First introduces the SiLU ($x\cdot\sigma(x)$) self-gated activation unit.
5. Ramachandran, P., Zoph, B., & Le, Q. V. **[Searching for Activation Functions](https://arxiv.org/abs/1710.05941)**. arXiv:1710.05941, 2017. — Discovers Swish via automated search and demonstrates its smoothness benefits in deep networks.
6. Dauphin, Y. N., Fan, A., Auli, M., & Grangier, D. **[Language Modeling with Gated Convolutional Networks](https://arxiv.org/abs/1612.08083)**. ICML 2017 / arXiv:1612.08083. — Introduces the dual-branch element-wise Gated Linear Unit (GLU).
7. Shazeer, N. **[GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)**. arXiv:2002.05202, 2020. — Introduces GeGLU and SwiGLU and establishes the $\frac{2}{3}\times 4d$ parameter-parity width scaling.
8. Zhang, B., & Sennrich, R. **[Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)**. NeurIPS 2019 / arXiv:1910.07467. — Proposes RMSNorm without mean re-centering and reports 7%–64% normalization speedups.
9. Xiong, R., Yang, Y., He, D., et al. **[On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745)**. ICML 2020 / arXiv:2002.04745. — Shows via mean-field theory why Post-LN has large initial gradients requiring warmup whereas Pre-LN gradients remain well-behaved.
10. So, D. R., Mańke, W., Liu, H., et al. **[Primer: Searching for Efficient Transformers for Language Modeling](https://arxiv.org/abs/2109.08668)**. NeurIPS 2021 / arXiv:2109.08668. — Discovers Squared ReLU ($\max(0, x)^2$) through architecture search.
11. Ding, M., Yang, Z., Hong, W., et al. **[CogView: Mastering Text-to-Image Generation via Transformers](https://arxiv.org/abs/2105.13290)**. NeurIPS 2021 / arXiv:2105.13290. — Introduces Sandwich-LN, normalizing both sublayer inputs and outputs to prevent deep numerical overflow.
12. Dehghani, M., Djolonga, J., Mustafa, B., et al. **[Scaling Vision Transformers to 22 Billion Parameters](https://arxiv.org/abs/2302.05442)**. ICML 2023 / arXiv:2302.05442. — Introduces and validates QK-Norm for large-scale attention stability.
13. Zhang, Z., Song, Y., Yu, G., et al. **[ReLU² Wins: Discovering Efficient Activation Functions for Sparse LLMs](https://arxiv.org/abs/2402.03804)**. arXiv:2402.03804, 2024. — Systematically evaluates LLM activation sparsity, showing Squared ReLU maintains <0.1% degradation near 90% sparsity.
14. Gemma Team (Google DeepMind). **[Gemma 2: Improving Open Language Models at a Practical Size](https://arxiv.org/abs/2408.00118)** (arXiv:2408.00118, 2024) & **[Gemma 3 Technical Report](https://arxiv.org/abs/2503.19786)** (arXiv:2503.19786, 2025). — Documents GeGLU (`gelu_pytorch_tanh`), Sandwich-RMSNorm, and Gemma 3's transition from attention soft-capping to QK-Norm.
15. DeepSeek-AI. **[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)**. arXiv:2412.19437, 2024. — Documents Pre-RMSNorm, SwiGLU, and MLA low-rank latent normalization.
16. OLMo Team (AI2). **[2 OLMo 2 Furious](https://arxiv.org/abs/2501.00656)**. arXiv:2501.00656, 2025. — Details combining reordered output-side RMSNorm with QK-Norm to eliminate training loss spikes.
17. Kim, J., Lee, B., Park, C., et al. **[Peri-LN: Revisiting Normalization Layer in the Transformer Architecture](https://arxiv.org/abs/2502.02732)**. arXiv:2502.02732, 2025. — Formally analyzes peripheral dual-sided sublayer normalization (Peri-LN / Sandwich-LN) for bounding deep variance and gradient growth.
18. NVIDIA. **[Nemotron-H: A Family of Accurate and Efficient Hybrid Mamba-Transformer Models](https://arxiv.org/abs/2504.03624)** (arXiv:2504.03624, 2025), **[Nemotron 3 Nano](https://arxiv.org/abs/2512.20848)** (arXiv:2512.20848, 2025) & **[LatentMoE](https://arxiv.org/abs/2601.18089)** (arXiv:2601.18089, 2026). — Documents large-scale adoption of Squared ReLU (`relu2`) and RMSNorm in modern hybrid and MoE architectures.
19. Qwen Team. **[Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)**. arXiv:2505.09388, 2025. — Documents Qwen3's adoption of per-head QK-Norm and removal of QKV bias atop Pre-RMSNorm + SwiGLU.
20. OpenAI. **[gpt-oss-120b & gpt-oss-20b Model Card](https://arxiv.org/abs/2508.10925)**. arXiv:2508.10925, 2025. — Documents the hard-clamped (`limit=7.0`) `+1`-offset SwiGLU variant and Pre-RMSNorm setup in MoE experts.
21. Moonshot AI. **[Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653)**. arXiv:2607.24653, 2026. — Introduces smooth bounded SiTU-GLU ($\beta_1=4, \beta_2=25$) alongside latent-space and depth-wise key RMSNorm stabilization.
