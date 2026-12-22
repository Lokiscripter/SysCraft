---
title: "Evolution of LLM Normalization and Activation Functions: From ReLU and SwiGLU to RMSNorm and QK-Norm"
subtitle: "A 2016–2026 timeline of LLM activation curves and gated FFNs, alongside LayerNorm vs. RMSNorm and four normalization placement patterns"
keywords: ["SwiGLU", "RMSNorm", "QK-Norm", "Activation Functions", "Normalization"]
summary: "Activation functions supply feed-forward nonlinearity, while normalization layers bound forward activation magnitudes and backward gradient scales. Drawing on 2016–2026 LLM papers and open-source model configs, this note traces ReLU, GELU, SiLU, GeGLU/SwiGLU, Squared ReLU, Clamped SwiGLU, and SiTU-GLU chronologically, and compares LayerNorm vs. RMSNorm memory traffic alongside Post-Norm, Pre-Norm, Sandwich-Norm, and QK-Norm placement trade-offs."
sourceUpdated: "2026-12-22"
---

Within each Transformer layer, activation functions and normalization layers account for less than $1\%$ of total parameters, yet they largely determine whether a model converges stably over trillions of tokens and how efficiently inference uses memory bandwidth. Without activations, stacked linear layers collapse into a single linear map; without well-placed normalization, deep residual accumulation and attention dot products quickly drive activation magnitudes outside the safe dynamic range of BF16 or FP8.

The original 2017 Transformer used **ReLU + Post-LayerNorm**. By 2024–2026, mainstream open-weight LLMs—including Llama 3/4, Qwen 3, DeepSeek-V3, Gemma 3, OLMo 2, Nemotron 3, and Kimi K3—have converged on **RMSNorm**, **gated or highly sparse activations**, and, in deep and long-context models, **QK-Norm** and **output-side normalization**. This article walks chronologically through each generation of activation and normalization designs, explaining both the underlying mathematics and the systems motivation behind every shift.

## 1. Activation Function Timeline: Three Threads Over a Decade

Over the past ten years, only a handful of activation functions have entered mainstream LLM pre-training. Plotting the 2016–2026 progression on a single timeline reveals three clear engineering threads:

![Timeline of mainstream LLM activation function evolution from 2016 to 2026](./assets/activation-evolution-timeline.svg)

1. **Phase 1 (2016–2019): Smooth gradients to fix dying neurons**. ReLU zeros out both output and derivative on the negative half-axis, leaving channels permanently inactive. GELU and SiLU (Swish) introduce a smooth negative dip with non-zero gradients, becoming the standard choices across the BERT and GPT-2/3 era.
2. **Phase 2 (2020–2024): Dual-branch gating for higher expressivity**. Shazeer (2020) paired the GLU gating structure with GELU and SiLU to introduce GeGLU and SwiGLU. Scaling the hidden width down from $4d$ to $\frac{8}{3}d$ keeps total parameters constant, and three-matrix gated FFNs consistently outperform two-matrix FFNs at equal compute—making them the default across nearly every post-2023 open LLM.
3. **Phase 3 (2024–2026): Sparsity and boundedness for low-precision training and inference bandwidth**. As FP8/FP4 training and large MoE models matured, two complementary responses emerged: NVIDIA's Nemotron-H and Nemotron 3 revived two-matrix non-gated Squared ReLU ($\mathrm{ReLU}^2$) to exploit high activation sparsity for decoding bandwidth, while OpenAI's `gpt-oss` and Moonshot's Kimi K3 bounded multiplicative gates via hard clamping (Clamped SwiGLU) and smooth soft-capping (SiTU-GLU) to curb outlier-driven numerical overflow.

## 2. Walking Through Mainstream Activation Functions

The clearest way to read an activation function is to examine two curves side by side: the forward response $f(x)$ determines how features are filtered and scaled, while the first derivative $f'(x)$ governs how gradients flow backward through the unit.

### 2.1 ReLU: Piecewise Linearity and the Dying-ReLU Problem

Both the 2017 Transformer (Vaswani et al., 2017) and Meta's OPT use ReLU (Rectified Linear Unit) in their FFN layers:

$$
\mathrm{ReLU}(x) = \max(0, x), \qquad \mathrm{ReLU}'(x) = \begin{cases} 1, & x > 0 \\ 0, & x < 0 \end{cases}
$$

Plugging in concrete numbers makes the piecewise behavior obvious: at $x = 2.0$, the output is $2.0$ and the derivative is $1$, passing gradients unchanged without sigmoid saturation; at $x = -2.0$, both output and derivative drop to $0$, shutting the channel off completely.

![ReLU activation curve and step-function first derivative](./assets/act-relu-curve.svg)

ReLU is nearly free in hardware—a single comparison—and naturally yields around 50% zero-activation sparsity. In deep Transformer pre-training, however, it carries two well-known limitations:

- **Dying ReLU**: If a large weight update pushes a neuron's pre-activations into $x < 0$ across all training examples, both its output and derivative stay identically $0$, preventing backpropagation from ever recovering that unit.
- **Non-differentiable kink at the origin**: The derivative jumps discontinuously from $0$ to $1$ at $x = 0$, leaving a less smooth optimization landscape than continuously differentiable alternatives.

### 2.2 GELU: Gaussian Probabilistic Gating and Fast Approximation

Hendrycks & Gimpel (2016) introduced GELU (Gaussian Error Linear Unit), framing activation as input-dependent stochastic regularization: multiply $x$ by the standard normal cumulative distribution function $\Phi(x) = P(X \le x)$. More positive inputs push $\Phi(x)$ toward $1$ and more negative inputs push it toward $0$, with a smooth transition everywhere:

$$
\mathrm{GELU}(x) = x \cdot \Phi(x) = \frac{x}{2}\left(1 + \operatorname{erf}\!\left(\frac{x}{\sqrt{2}}\right)\right)
$$

Differentiating gives a continuous, smooth derivative (where $\phi(x) = \frac{1}{\sqrt{2\pi}}e^{-x^2/2}$ is the standard normal PDF):

$$
\mathrm{GELU}'(x) = \Phi(x) + x \cdot \phi(x)
$$

At $x = 0$, GELU evaluates to $0$ with derivative $\mathrm{GELU}'(0) = 0.5$. On the negative half-axis, it dips gently to a global minimum of $-0.1700$ at $x \approx -0.7518$ before decaying toward zero; on the positive side, the derivative slightly overshoots $1$ (peaking near $1.1289$ at $x = \sqrt{2} \approx 1.4142$) before approaching $1$. At $x = -1.0$, the output is still $-0.1587$ with a non-zero gradient, avoiding dying neurons.

![Exact GELU curve and first derivative](./assets/act-gelu-curve.svg)

Because $\operatorname{erf}(\cdot)$ was slow on earlier hardware, the paper also introduced a $\tanh$-based approximation, known in PyTorch and Hugging Face configs as `gelu_pytorch_tanh`:

$$
\mathrm{GELU}_{\tanh}(x) = 0.5 x \left(1 + \tanh\!\left(\sqrt{\frac{2}{\pi}}\left(x + 0.044715 x^3\right)\right)\right)
$$

Over $x \in [-5, 5]$, this approximation stays within a maximum absolute error of $4.73 \times 10^{-4}$ of exact GELU. BERT, GPT-2, GPT-3, and Falcon used GELU directly in two-matrix FFNs, while Google's Gemma 2 and Gemma 3 retain it inside GeGLU under `gelu_pytorch_tanh`.

### 2.3 SiLU and Swish: Self-Gated Smooth Activation

Elfwing et al. (2017) proposed SiLU (Sigmoid Linear Unit), and Ramachandran et al. (2017) independently discovered Swish ($x \cdot \sigma(\beta x)$) via neural architecture search. At $\beta = 1$, the two are identical:

$$
\mathrm{SiLU}(x) = x \cdot \sigma(x) = \frac{x}{1 + e^{-x}}
$$

Its derivative depends only on $\sigma(x)$, allowing backward passes to reuse the forward sigmoid directly:

$$
\mathrm{SiLU}'(x) = \sigma(x)\bigl(1 + x(1 - \sigma(x))\bigr)
$$

Overlaying SiLU against ReLU and GELU shows that SiLU is likewise smooth everywhere with derivative $0.5$ at the origin, but exhibits a wider, deeper non-monotonic dip on the negative side: its minimum reaches $-0.2785$ at $x \approx -1.2785$ (compared to $-0.1700$ for GELU). For concrete reference points: $x = -2.0$ yields $-0.2384$, $x = -1.0$ yields $-0.2689$, and $x = 1.0$ yields $0.7311$.

![SiLU / Swish curve and first derivative](./assets/act-silu-curve.svg)

From a kernel standpoint, SiLU needs only one exponential and one reciprocal, avoiding `erf` or a cubic polynomial plus `tanh`. Although modern LLMs rarely deploy standalone SiLU in two-matrix FFNs, it serves as the gating core of **SwiGLU**.

### 2.4 The GLU Family: Dual-Branch Gating and Parameter Parity in GeGLU and SwiGLU

ReLU, GELU, and SiLU are all **single-branch element-wise activations** applied directly after a linear up-projection. Dauphin et al. (2017) introduced the **Gated Linear Unit (GLU)** for gated convolutional language models, splitting the hidden representation into a linear content projection and a sigmoid-gated channel mask combined via Hadamard product ($\odot$):

$$
\mathrm{GLU}(\mathbf{x}) = \sigma(\mathbf{W}_g \mathbf{x}) \odot (\mathbf{W}_u \mathbf{x})
$$

Shazeer (2020) benchmarked replacing the sigmoid with GELU (**GeGLU**) and SiLU (**SwiGLU**) inside Transformer FFNs (modern LLMs typically omit linear biases):

$$
\mathrm{FFN}_{\mathrm{SwiGLU}}(\mathbf{x}) = \mathbf{W}_d \Bigl(\mathrm{SiLU}(\mathbf{W}_g \mathbf{x}) \odot (\mathbf{W}_u \mathbf{x})\Bigr)
$$

$$
\mathrm{FFN}_{\mathrm{GeGLU}}(\mathbf{x}) = \mathbf{W}_d \Bigl(\mathrm{GELU}(\mathbf{W}_g \mathbf{x}) \odot (\mathbf{W}_u \mathbf{x})\Bigr)
$$

Dual-branch gating lets each token dynamically modulate channels based on context—introducing second-order multiplicative interactions across features and lowering pre-training perplexity at matched compute. However, adding $\mathbf{W}_g$ adds a third matrix: keeping the standard FFN width of $4d$ would inflate both parameters and FLOPs by $1.5\times$.

To maintain **strict parameter and FLOP parity**, the intermediate width $d_{\mathrm{ff}}$ is scaled by $2/3$:

$$
2 \cdot d \cdot (4d) = 3 \cdot d \cdot d_{\mathrm{ff}} \implies d_{\mathrm{ff}} = \frac{8}{3} d \approx 2.67 d
$$

On real GPUs, implementations round $\frac{8}{3}d$ up to a multiple of 128 or 256 to align with Tensor Core tile sizes and memory alignment. In Llama 2 7B ($d = 4096$), the exact value $\frac{8}{3} \times 4096 \approx 10922.7$ rounds up to the next multiple of $256$, giving $d_{\mathrm{ff}} = 11008 = 43 \times 256$.

![Comparison of standard two-matrix FFN and three-matrix gated SwiGLU / GeGLU architectures](./assets/act-glu-swiglu-geglu.svg)

Among open-weight models, **SwiGLU** became the default in PaLM, Llama 1–4, Mistral/Mixtral, Qwen 2.5/3, and DeepSeek-V2/V3, while Google kept **GeGLU** (using `gelu_pytorch_tanh`) across T5 v1.1 and Gemma 1/2/3. Pre-training quality is virtually tied, with SwiGLU offering slightly cleaner kernel fusion (a single `SiLU` fused with a combined `W_g`/`W_u` GEMM).

### 2.5 Sparsity and Boundedness: Squared ReLU, Clamped SwiGLU, and SiTU-GLU

By 2025–2026, FP8/FP4 training, long contexts, and high-sparsity MoE exposed two engineering constraints in vanilla SwiGLU: **dual-branch gating increases small-batch decoding weight reads and lowers activation sparsity**, and **multiplying two unbounded positive branches squares outlier magnitudes**. Production models have diverged along two complementary responses.

**Direction 1: Squared ReLU ($\mathrm{ReLU}^2$) for efficient inference and MoE**

Google Primer (So et al., 2021) discovered Squared ReLU via evolutionary search:

$$
\mathrm{ReLU}^2(x) = \max(0, x)^2, \qquad \frac{\mathrm{d}}{\mathrm{d}x}\mathrm{ReLU}^2(x) = 2\max(0, x)
$$

It outputs exact zero for $x \le 0$, damps small values in $(0, 1)$, quadratically amplifies strong features above $1$, and has a continuous first derivative of $0$ at $x = 0$ (removing ReLU's kink). In *ReLU² Wins* (Zhang et al., 2024), researchers at Tsinghua University showed that $\mathrm{ReLU}^2$ sustains roughly $90\%$ activation sparsity with under $0.1\%$ accuracy drop.

Crucially, Squared ReLU uses a **two-matrix single-branch FFN** (`up` + `down`), eliminating the gate matrix entirely. NVIDIA configured `"mlp_hidden_act": "relu2"` in **Nemotron-H** (`arXiv:2504.03624`, FP8 pre-training) and **Nemotron 3 Nano / Super** (`arXiv:2512.20848`, `arXiv:2601.18089`) across hybrid Mamba-Transformer blocks and MoE experts, trading a third projection for higher sparsity and lower decoding weight traffic.

**Direction 2: Bounding SwiGLU—Hard Clamping and Smooth Soft-Capping (SiTU-GLU)**

In vanilla SwiGLU, when the gate branch $g$ and up branch $u$ both take large positive values on the same channel, $\mathrm{SiLU}(g) \cdot u \approx g \cdot u$ grows quadratically and can easily breach FP8 or BF16 dynamic range. Two production mitigations are now used:

- **Asymmetric hard clamping (Clamped SwiGLU)**: Before multiplying, clamp both branches in FP32 at threshold $c > 0$:
  $$
  \tilde{g} = \min(g, c), \qquad \tilde{u} = \operatorname{clip}(u, -c, c)
  $$
  Only the upper side of the gate is clamped (since $\mathrm{SiLU}(g)$ is already bounded inside $[-0.2785, 0)$ for $g < 0$), while the linear up branch is clamped symmetrically. OpenAI's open-weight reasoning model **`gpt-oss`** (`arXiv:2508.10925`) uses `limit = 7.0`, `alpha = 1.702`, and a `+1` residual offset on the up branch: $\tilde{g}\cdot\sigma(1.702\tilde{g})\cdot(\tilde{u} + 1)$. `NVIDIA/Megatron-LM` exposes a general fused `clamped_swiglu` kernel via `activation_func_clamp_value`.
- **Smooth soft-capping (Kimi K3 SiTU-GLU)**: Hard clamps are non-differentiable at $\pm c$ and zero out gradients past the cutoff, leaving saturated weights with no restoring pull. In the 2.78T-parameter **Kimi K3** (`arXiv:2607.24653`), Moonshot AI introduced **SiTU-GLU**, replacing hard clipping with smooth scaled hyperbolic tangents $\beta\tanh(x/\beta)$:
  $$
  \mathrm{SiTU\text{-}GLU}(\mathbf{x}) = \left[\beta_1 \tanh\!\left(\frac{\mathbf{W}_g \mathbf{x}}{\beta_1}\right) \odot \sigma(\mathbf{W}_g \mathbf{x})\right] \odot \left[\beta_2 \tanh\!\left(\frac{\mathbf{W}_u \mathbf{x}}{\beta_2}\right)\right]
  $$
  Near zero, $\beta\tanh(x/\beta) \approx x$, matching vanilla SwiGLU to first order; at large magnitudes it saturates smoothly while preserving a non-zero derivative $\operatorname{sech}^2(x/\beta) > 0$. Kimi K3 sets $\beta_1 = 4, \beta_2 = 25$, strictly bounding every channel inside $[-100, 100]$ (see [Latent MoE Architecture Design and Training Stability](/post/latent-moe-architecture-and-stability) for the full LatentMoE stability analysis).

The figure below contrasts $\mathrm{ReLU}$ and $\mathrm{ReLU}^2$ growth and zero-region sparsity on the left, and compares unbounded SwiGLU, hard-clamped SwiGLU ($c=7$), and Kimi K3 SiTU-GLU ($\beta_1=4, \beta_2=25$) along $g = u = x$ on the right:

![Comparison of Squared ReLU sparse growth and bounded gated activations (Clamped SwiGLU vs. SiTU-GLU)](./assets/act-relu2-and-bounded-glu.svg)

### 2.6 Summary Comparison of Mainstream Activation Functions

| Activation | Formula | FFN Matrices | Negative Half-Axis | Key Trade-offs | Representative Models |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **ReLU** | $\max(0, x)$ | 2 | Identically $0$ | Cheapest compute, natural sparsity; dying neurons and kink at $0$ | Original Transformer, OPT |
| **GELU** | $x \cdot \Phi(x)$ | 2 | Small dip ($-0.17$) | Smooth everywhere, no dying units; needs `erf` or `tanh` approx | BERT, GPT-2/3, Falcon |
| **SiLU / Swish** | $x \cdot \sigma(x)$ | 2 | Wider dip ($-0.28$) | Only needs sigmoid, easy derivative reuse; mainly used inside SwiGLU | EfficientNet, SwiGLU core |
| **GeGLU** | $\mathrm{GELU}(W_g x) \odot W_u x$ | 3 ($d_{\mathrm{ff}} \approx \frac{8}{3}d$) | Smooth gating | Strong multiplicative expressivity; standard in Google models | T5 v1.1, Gemma 1/2/3 |
| **SwiGLU** | $\mathrm{SiLU}(W_g x) \odot W_u x$ | 3 ($d_{\mathrm{ff}} \approx \frac{8}{3}d$) | Smooth gating | Reliable quality at equal params, post-2023 default; unbounded outliers | PaLM, Llama 1–4, Qwen 2.5/3, DeepSeek-V3 |
| **Squared ReLU** | $\max(0, x)^2$ | 2 | Identically $0$ | $C^1$ smooth at $0$, ~90% sparsity, two matrices save decode bandwidth | Primer, Nemotron-H, Nemotron 3 |
| **Clamped SwiGLU** | $\mathrm{SiLU}(\min(g,c)) \odot \mathrm{clip}(u,\pm c)$ | 3 | Unclamped negative, hard upper cap | Stops FP8/MoE outlier overflow directly; zero gradient past clamp | OpenAI `gpt-oss`, Megatron-LM |
| **SiTU-GLU** | $[\beta_1\tanh(g/\beta_1)\sigma(g)] \odot [\beta_2\tanh(u/\beta_2)]$ | 3 | Smoothly bounded | Strictly bounded ($\le \beta_1\beta_2$) with non-zero restoring gradient everywhere | Kimi K3 (2.78T LatentMoE) |

## 3. Normalization Layers: Cutting Memory Traffic from LayerNorm to RMSNorm

Vision CNNs commonly rely on BatchNorm, which aggregates mean and variance across the batch dimension. In LLMs, sequence lengths vary, distributed micro-batches are often as small as 1 or 2, and autoregressive decoding runs token by token—making batch-level statistics prone to train-inference distribution mismatch. Transformers therefore adopted **LayerNorm** along **each token's own feature dimension $d$**, before moving to the leaner **RMSNorm**.

### 3.1 Exact Formulations: LayerNorm vs. RMSNorm

Given a single token's hidden vector $\mathbf{x} = (x_1, \dots, x_d) \in \mathbb{R}^d$:

**LayerNorm** (Ba et al., 2016) applies **mean re-centering**, followed by **standard-deviation re-scaling**, and finally two learnable affine vectors $\boldsymbol{\gamma}, \boldsymbol{\beta} \in \mathbb{R}^d$:

$$
\mu = \frac{1}{d}\sum_{i=1}^{d} x_i, \qquad \sigma^2 = \frac{1}{d}\sum_{i=1}^{d} (x_i - \mu)^2, \qquad \mathrm{LayerNorm}(\mathbf{x})_i = \frac{x_i - \mu}{\sqrt{\sigma^2 + \varepsilon}} \cdot \gamma_i + \beta_i
$$

**RMSNorm** (Zhang & Sennrich, 2019) starts from a simple hypothesis: LayerNorm stabilizes training primarily through **re-scaling invariance**, not re-centering invariance. Dropping both mean subtraction $\mu$ and bias $\boldsymbol{\beta}$ leaves only root-mean-square scaling and a single gain vector $\boldsymbol{\gamma}$:

$$
\mathrm{RMS}(\mathbf{x}) = \sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}, \qquad \mathrm{RMSNorm}(\mathbf{x})_i = \frac{x_i}{\mathrm{RMS}(\mathbf{x})} \cdot \gamma_i
$$

Testing a 4-element vector $\mathbf{x} = [2.0, 2.0, 4.0, 4.0]$ (ignoring $\varepsilon$, with $\gamma_i = 1, \beta_i = 0$) makes the difference immediate:

- **LayerNorm**: Computes $\mu = 3.0$, centers to $[-1, -1, 1, 1]$ with variance $\sigma^2 = 1.0$, and outputs $[-1.0, -1.0, 1.0, 1.0]$ (zero mean).
- **RMSNorm**: Computes mean square $\frac{4+4+16+16}{4} = 10$ and $\mathrm{RMS} = \sqrt{10} \approx 3.162$, dividing directly to produce $[0.632, 0.632, 1.265, 1.265]$ (preserving sign and relative ratios while rescaling the vector norm to $\sqrt{d}$).

### 3.2 Why RMSNorm Is Faster on Hardware and Became the Default

Normalization is a classic **memory-bandwidth-bound operator** whose arithmetic intensity is far below matrix multiplication. Every Transformer layer invokes normalization at least twice—and 4 to 6 times when Sandwich-Norm or QK-Norm is enabled:

- **Half the reduction work**: LayerNorm must compute both mean and variance (either two passes or a fused single-pass Welford reduction with higher register and instruction pressure); RMSNorm needs only a single sum-of-squares reduction.
- **Half the parameter traffic**: Dropping $\boldsymbol{\beta}$ halves parameter reads/writes in the forward pass and removes the bias gradient reduction in the backward pass.
- **Measured speedups at equal accuracy**: Across models and backends, Zhang & Sennrich (2019) measured **7%–64%** lower normalization latency for RMSNorm versus LayerNorm while matching convergence quality.

Below is a minimal runnable PyTorch skeleton (with FP32 reduction protection and a SwiGLU FFN):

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
> In BF16 or FP16 training, always accumulate `x.pow(2).mean()` in FP32 (via `x.float()` above). Summing thousands of squared elements directly in half precision introduces severe rounding error and can overflow into `NaN` on a single outlier channel.

## 4. Where Normalization Goes: Post-Norm, Pre-Norm, Sandwich-Norm, and QK-Norm

Once RMSNorm is chosen as the primitive, the more consequential architectural decision is **where normalization sits inside the Transformer block**. Placement directly alters backward gradient paths, residual-stream magnitude growth across depth, and attention logit distributions.

![Comparison of LayerNorm vs. RMSNorm and four Transformer normalization placement patterns](./assets/norm-layernorm-rmsnorm-placement.svg)

### 4.1 Post-Norm vs. Pre-Norm: Residual Streams and Gradient Flow

**Post-Norm (2017 Transformer, BERT)** places normalization **after** the residual addition:

$$
\mathbf{h}_{\mathrm{out}} = \mathrm{Norm}\bigl(\mathbf{x} + F(\mathbf{x})\bigr)
$$

Because every residual sum is immediately rescaled, Post-Norm keeps layer output variance tightly bounded and can yield slightly stronger representations in shallower networks. However, Xiong et al. (2020) showed via mean-field analysis that at initialization Post-Norm produces very large gradients near the output layer, while backward gradients must traverse every layer's normalization Jacobian—causing divergence without careful learning-rate warmup.

**Pre-Norm (GPT-2/3, Llama 1–3, Qwen 2.5, DeepSeek-V3)** moves normalization to the **input** of each sublayer branch:

$$
\mathbf{h}_{\mathrm{out}} = \mathbf{x} + F\bigl(\mathrm{Norm}(\mathbf{x})\bigr)
$$

This creates an unobstructed identity highway from token embeddings to the final output: backward gradients always contain the identity term $\mathbf{I}$, dramatically easing optimization and allowing stable convergence even without warmup.

At depths of dozens to ~100 layers, however, Pre-Norm introduces its own failure mode: summing each sublayer output with unit weight causes the residual-stream norm $\|\mathbf{h}_l\|$ to grow roughly as $O(L)$ with depth. Pre-Norm then rescales that growing stream back to unit scale at deeper layers, shrinking each new layer's relative contribution (known as PreNorm dilution; for a depth-wise attention alternative that addresses this directly, see [Attention Residuals (AttnRes): From Uniform Residual Accumulation to Depth-Wise Attention](/post/kimi-attention-residuals-attnres)).

### 4.2 Sandwich-Norm, Peri-LN, and Reordered Output Normalization

To retain Pre-Norm's clean identity highway while preventing individual sublayers from injecting excessive variance into the residual stream, two post-2021 designs wrap or relocate normalization to the sublayer output:

- **Sandwich-Norm / Peri-LN**: First used in CogView (Ding et al., 2021) to stop FP16 overflow, later adopted in Google's **Gemma 2 / Gemma 3**, and analyzed theoretically in *Peri-LN* (`arXiv:2502.02732`). RMSNorm is placed on both the input and output of each sublayer, staying strictly **before** the residual addition:
  $$
  \mathbf{h}_{\mathrm{out}} = \mathbf{x} + \mathrm{RMSNorm}_{\mathrm{post}}\Bigl(F\bigl(\mathrm{RMSNorm}_{\mathrm{pre}}(\mathbf{x})\bigr)\Bigr)
  $$
  The main residual path remains untouched, while every sublayer update entering it stays bounded, sharply reducing deep activation spikes.
- **Reordered Output Normalization (Reordered RMSNorm)**: AllenAI's **OLMo 2** (`arXiv:2501.00656`) takes a leaner approach—dropping the pre-sublayer norm and applying RMSNorm only to the outputs of Attention and MLP right before residual addition:
  $$
  \mathbf{h} = \mathbf{x} + \mathrm{RMSNorm}\bigl(\mathrm{Attn}(\mathbf{x})\bigr), \qquad \mathbf{h}_{\mathrm{out}} = \mathbf{h} + \mathrm{RMSNorm}\bigl(\mathrm{MLP}(\mathbf{h})\bigr)
  $$
  Paired with QK-Norm, OLMo 2 eliminated most training loss spikes across 7B, 13B, and 32B runs.

### 4.3 QK-Norm: Preventing Attention Logit Explosion

Even with a stable residual stream, large-scale and long-context training frequently suffers from **Attention Entropy Collapse**: as training progresses, the norms of query $\mathbf{Q}$ and key $\mathbf{K}$ vectors grow, pushing maximum dot-product logits $\mathbf{Q}\mathbf{K}^\top / \sqrt{d_k}$ into the tens or hundreds. Softmax then collapses nearly all probability mass onto a single token (approaching one-hot outputs), starving gradients and risking low-precision overflow (see [From Safe Softmax and Online Softmax to FlashAttention: Tiling and All-Masked NaN](/post/online-softmax-flashattention-tiling-and-mask-nan) for Softmax overflow and tiled stabilization details).

Google validated **QK-Norm** in **ViT-22B** (Dehghani et al., 2023): before dot-product attention, normalize $\mathbf{Q}$ and $\mathbf{K}$ per head (modern LLMs generally use RMSNorm; some, like Llama 4, use parameter-free per-head RMSNorm):

$$
\hat{\mathbf{Q}} = \mathrm{RMSNorm}(\mathbf{Q}), \qquad \hat{\mathbf{K}} = \mathrm{RMSNorm}(\mathbf{K}), \qquad \mathrm{Attention} = \mathrm{Softmax}\!\left(\frac{\hat{\mathbf{Q}}\hat{\mathbf{K}}^\top}{\sqrt{d_k}}\right)\mathbf{V}
$$

Normalizing $\mathbf{Q}$ and $\mathbf{K}$ makes attention scores depend on vector angles and learned scales rather than unbounded weight norms, closing off logit growth at the source. In 2025, **Gemma 3** replaced Gemma 2's attention logit soft-capping directly with QK-Norm, and **Qwen 3**, **OLMo 2**, and **Llama 4** (`use_qk_norm: true` in `config.json`) all adopted it as standard.

**DeepSeek-V3** (`arXiv:2412.19437`), which uses low-rank latent attention (MLA), applies RMSNorm directly to the compressed latent vectors (`q_a_layernorm` on $\mathbf{c}_t^Q$ and `kv_a_layernorm` on $\mathbf{c}_t^{KV}$), stabilizing scales prior to multi-head up-projection while keeping KV Cache compact (see [DeepSeek MLA Inference Mechanics: Low-Rank KV Compression, Decoupled RoPE, and Weight Absorption](/post/deepseek-mla-kv-compression-weight-absorption)).

### 4.4 2024–2026 Open-Weight LLM Reference Matrix

The table below summarizes representative open-weight LLMs (verified against official technical reports or Hugging Face `config.json` files):

| Model Family | Activation | Norm Op | Backbone Placement | Attention / Specialized Norm |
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

## 5. Architecture Selection Guide

When building or adapting an LLM backbone from scratch, the trade-offs above map cleanly to four practical scenarios:

1. **General dense or standard MoE baseline**: Default to **Pre-RMSNorm + SwiGLU** (with $d_{\mathrm{ff}} \approx \frac{8}{3}d$ rounded to a multiple of 128 or 256). Kernel support is the most mature, with production fused implementations across vLLM, SGLang, Megatron-LM, and TorchTitan.
2. **Medium-to-large scale or long-context training**: Turn on **QK-Norm** (per-head RMSNorm) by default—its memory overhead is negligible while it directly prevents attention logit blow-up and entropy collapse. Beyond ~48 layers, if deep activation growth appears, consider **Sandwich-Norm (Peri-LN)** or **OLMo 2-style output normalization**.
3. **FP8/FP4 training and high-sparsity MoE**: If monitoring reveals extreme outlier channels in expert FFNs, Megatron-LM's **Clamped SwiGLU** provides an immediate safeguard, while **SiTU-GLU** caps gated products smoothly without zeroing out saturated gradients.
4. **Low-latency decoding bandwidth priority**: When serving is bounded by weight reads and you plan to leverage activation sparsity, evaluate two-matrix non-gated **Squared ReLU (`relu2`)** to drop one projection matrix and benefit from ~90% sparsity.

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
