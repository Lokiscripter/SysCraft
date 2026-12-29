---
title: "Latent MoE Architecture Design and Training Stability"
subtitle: "Latent projections, All-to-All communication, and parameter scaling trade-offs across NVIDIA LatentMoE, Kimi K3, and Megatron-LM"
keywords: ["Latent MoE", "MoE", "All-to-All", "SwiGLU", "Megatron"]
summary: "Standard MoE layers hit HBM weight-loading and All-to-All communication limits under large expert parallelism. Using NVIDIA LatentMoE (arXiv:2601.18089), Kimi K3 (arXiv:2607.24653), and Megatron-LM source code, this note explains latent-projection boundaries and capacity trade-offs. It also compares clamped SwiGLU, SiTU-GLU, post-combine RMSNorm, and Quantile Balancing."
sourceUpdated: "2026-12-29"
---

When Mixture of Experts (MoE) models scale up, matrix multiplication rarely limits single-GPU throughput or latency. Instead, two data-movement costs dominate. During low-latency decoding, GPUs repeatedly load sparse expert weights from HBM. Under high-throughput expert parallelism (EP), `All-to-All` collectives transfer full hidden-dimension vectors across GPUs.

In *LatentMoE: Toward Optimal Accuracy per FLOP and Parameter in Mixture of Experts* (`arXiv:2601.18089`), NVIDIA introduces a latent-space routing design. Instead of sending routed tokens at full hidden width $d$, a shared down-projection maps them into a narrower latent space $\ell < d$. `All-to-All` dispatch, routed expert FFNs, and combine all run inside $\mathbb{R}^{\ell}$. A shared up-projection then maps results back to width $d$, while the router and shared experts remain at width $d$. Engineers can reinvest the saved bandwidth and communication budget into a larger total expert count $N$ and active expert count $K$.

Scaling this architecture to trillion-parameter sparse pre-training introduces new stability risks. Moonshot AI deployed **Stable LatentMoE** in *Kimi K3: Open Frontier Intelligence* (`arXiv:2607.24653`) at **2.78T total / 104.2B active parameters** with **16-of-896 routed experts**. At this scale, chained latent-space projections amplify activation magnitudes, and load balancing becomes harder across nearly a thousand experts. This article draws on `arXiv:2601.18089`, `arXiv:2607.24653`, and `NVIDIA/Megatron-LM` main commit `2906deb` (2026-12-11). It analyzes Latent MoE structural boundaries, parameter and communication trade-offs, and stability designs from hard-clamped SwiGLU to Kimi K3.

## 1. Memory Bandwidth and Communication Bottlenecks of Standard MoE at Large EP

In a standard MoE layer, the router scores each input token $\mathbf{x} \in \mathbb{R}^{d}$ and selects $K$ routed experts. Dispatch, expert FFN computation, and combine all run in the full hidden dimension $d$. This layout hits bandwidth limits in both low-latency serving and high-throughput training or inference.

### 1.1 HBM Weight-Loading Bottleneck in Low-Latency Decoding

In interactive low-latency decoding (small-batch inference), each expert receives an average of $t_{\mathrm{exp}} = \frac{t_{\mathrm{total}} \cdot K}{N}$ tokens. That count usually stays between tens and a few hundred. Consider the hardware model in `arXiv:2601.18089` for Qwen3-235B-A22B ($d=4096, m=1536, N=128, K=8$) deployed at $\mathrm{EP}=64$ on NVIDIA GB200. Each GPU provides $F=10\text{ PFLOPs}$ of peak FP4 compute and $\mathrm{BW}_{\mathrm{HBM}}=8\text{ TB/s}$ of HBM bandwidth. That gives a compute-to-bandwidth ridge point of:

$$
\frac{F}{\mathrm{BW}_{\mathrm{HBM}}} = 1250\text{ FLOPs/byte}
$$

For one expert linear weight of size $d \cdot m$ in FP4, the per-expert arithmetic intensity is:

$$
I = \frac{2 \cdot t_{\mathrm{exp}} \cdot d \cdot m}{d \cdot m + t_{\mathrm{exp}} \cdot (d + m)}
$$

Solving $I \ge 1250$ for these dimensions requires at least $t_{\mathrm{exp}} \ge 1418$ tokens per expert to become compute-bound. Small-batch decoding operates far below that threshold, so streaming expert weights from HBM dictates step latency. For a bias-free SwiGLU expert (`gate`, `up`, and `down` matrices), weight loading per active expert scales as:

$$
P_{\mathrm{exp,std}} = 3 \cdot d \cdot m
$$

Each extra active expert adds linear HBM weight traffic proportional to $d \cdot m$.

### 1.2 All-to-All Communication Overhead Under High-Throughput Large EP

When batch sizes grow large enough to make expert GEMMs compute-bound, cross-GPU EP communication becomes the main bottleneck. Suppose a rank holds $T = B \cdot S$ local tokens, and the router sends each token to $K$ experts. Standard MoE transfers full $d$-dimensional vectors in both `All-to-All` Dispatch and Combine. One-way transfer volume scales as:

$$
V_{\mathrm{A2A,std}} \propto B \cdot S \cdot K \cdot d
$$

On a per-rank amortized basis, each rank holds $N/\mathrm{EP}$ local experts and processes $t_{\mathrm{exp}}$ tokens per expert. Per-layer `All-to-All` traffic again scales with $(N/\mathrm{EP}) \cdot t_{\mathrm{exp}} \cdot d$.

Reducing both weight loading ($\propto d \cdot m$) and `All-to-All` traffic ($\propto K \cdot d$) suggests shrinking $K$, $m$, or $d$. However, the analysis in `arXiv:2601.18089` shows that these three dimensions carry unequal quality costs.

First, the effective nonlinear budget scales as $U_{\mathrm{eff}} \propto K \cdot m$. Each token's nonlinear width across its routed experts grows with $K \cdot m$. Lowering active experts $K$ or intermediate width $m$ directly cuts nonlinear capacity and reduces accuracy.

Second, the hidden dimension $d$ has an intrinsic task rank floor $r_{\mathrm{eff}}$. As long as the compressed routed interface satisfies $\ell \ge r_{\mathrm{eff}}$, the layer keeps the degrees of freedom needed for the task. Model quality drops noticeably only when $\ell < r_{\mathrm{eff}}$.

Keeping both $m$ and the residual width $d$ unchanged, Latent MoE compresses **only the sparse routed I/O interface from $d$ to $\ell = d / \alpha$**, where $\alpha = d/\ell > 1$ is the compression factor. This change reduces expert weight reads and cross-GPU traffic at the same time.

## 2. Latent MoE Architecture and Dimensionality Boundaries

Latent MoE changes only the sparse routed expert branch. The Transformer residual stream, attention layers, router, and shared experts all stay at full width $d$. The figure below compares tensor dimensions and communication paths between standard MoE and Latent MoE:

![End-to-end data flow, full-dimension router retention, and EP All-to-All communication comparison between Standard MoE and Latent MoE](./assets/latent-moe-vs-standard-moe-flow.svg)

### 2.1 Three Core Architectural Principles

#### Keep the Router at Full Width $d$

The gating router $\mathbf{W}_r \in \mathbb{R}^{N' \times d}$ always reads the uncompressed hidden state $\mathbf{x} \in \mathbb{R}^{d}$. It outputs top-$K'$ expert indices and routing weights $p_i$. Because the router adds negligible FLOPs and parameters, keeping full $d$-dimensional inputs preserves routing accuracy.

#### Down-Project Before Dispatch and Up-Project After Combine

Before `All-to-All` Dispatch, a shared bias-free down-projection $\mathbf{W}_{\downarrow} \in \mathbb{R}^{\ell \times d}$ maps every routed token into $\mathbf{z} \in \mathbb{R}^{\ell}$. EP Dispatch, local routed expert FFNs ($\ell \to m \to \ell$), EP Combine, and weighted aggregation all run inside $\mathbb{R}^{\ell}$. Back on the originating rank, a latent `RMSNorm` and a shared bias-free up-projection $\mathbf{W}_{\uparrow} \in \mathbb{R}^{d \times \ell}$ restore the vector to $\mathbb{R}^{d}$.

#### Keep Shared Experts at Full Width $d$

When a model includes shared experts (as in DeepSeek-V3, Nemotron-3, and Kimi K3), they read the original $\mathbf{x} \in \mathbb{R}^{d}$. Shared experts run independently at full width and add their output after $\mathbf{W}_{\uparrow}$. They bypass EP `All-to-All` and activate on every token. Keeping them at width $d$ adds zero cross-GPU traffic while stabilizing token-general representations.

### 2.2 Forward-Pass Formulation: Standard MoE vs. Latent MoE

For one token $\mathbf{x} \in \mathbb{R}^{d}$, let $\{E_i\}$ be the routed experts and $\mathcal{T}_K$ be the top-$K$ index set. Let $p_i$ denote normalized routing weights and $\sum_{j=1}^{N_s} E_j^{\mathrm{shared}}(\mathbf{x})$ denote the sum of shared experts.

A standard MoE layer operates entirely in $\mathbb{R}^{d}$:

$$
\mathbf{y}_{\mathrm{routed}}^{\mathrm{std}} = \sum_{i \in \mathcal{T}_{K, N}} p_i \, E_i(\mathbf{x};\, d), \qquad \mathbf{y}^{\mathrm{std}} = \mathbf{y}_{\mathrm{routed}}^{\mathrm{std}} + \sum_{j=1}^{N_s} E_j^{\mathrm{shared}}(\mathbf{x};\, d)
$$

where each routed expert maps $E_i(\cdot;\, d): \mathbb{R}^{d} \to \mathbb{R}^{d}$.

Latent MoE moves the routed branch into $\mathbb{R}^{\ell}$ ($\ell = d / \alpha$) and adds an $\ell$-dimensional `RMSNorm` after combine. This matches the Normalized LatentMoE formulation in Kimi K3 (`arXiv:2607.24653` Eq. 11):

$$
\mathbf{z} = \mathbf{W}_{\downarrow}\mathbf{x} \in \mathbb{R}^{\ell}, \qquad \mathbf{u} = \sum_{i \in \mathcal{T}_{K', N'}} p'_i \, E_i(\mathbf{z};\, \ell) \in \mathbb{R}^{\ell}
$$

$$
\mathbf{y}_{\mathrm{routed}}^{\mathrm{lat}} = \mathbf{W}_{\uparrow} \cdot \mathrm{RMSNorm}_{\ell}(\mathbf{u}), \qquad \mathbf{y}^{\mathrm{lat}} = \mathbf{y}_{\mathrm{routed}}^{\mathrm{lat}} + \sum_{j=1}^{N_s} E_j^{\mathrm{shared}}(\mathbf{x};\, d)
$$

Here $\mathbf{W}_{\downarrow} \in \mathbb{R}^{\ell \times d}$ and $\mathbf{W}_{\uparrow} \in \mathbb{R}^{d \times \ell}$ are learnable bias-free linear projections shared across all tokens in the layer. Each routed expert maps $E_i(\cdot;\, \ell): \mathbb{R}^{\ell} \to \mathbb{R}^{m} \to \mathbb{R}^{\ell}$. The router still computes weights $p'$ from the original $\mathbf{x} \in \mathbb{R}^{d}$.

### 2.3 Communication, Parameter, and Expert-Capacity Trade-offs

Compressing the routed interface from $d$ to $\ell = d / \alpha$ cuts each bias-free gated FFN expert from $3 d m$ to $3 \ell m$ parameters (a $1/\alpha$ reduction). Avoid a common mistake: **single-expert parameter count drops because the expert I/O width shrinks from $d$ to $\ell$, not because $m$ shrinks**. Keeping $m$ fixed preserves effective nonlinear width.

Using a combinatorial sparsity inequality, `arXiv:2601.18089` defines two standard budget allocation regimes. Scaling both total and active experts by $\alpha$ expands per-token expert combinations exponentially:

$$
\binom{\alpha N}{\alpha K} \ge \binom{N}{K}^{\alpha}
$$

#### Efficiency-Oriented Regime ($\ell\text{-MoE}_{\mathrm{eff}}$)

This regime compresses $d \to \ell$ and scales only total experts to $N' = \alpha N$, holding total routed parameters and active count $K$ fixed. Both `All-to-All` traffic and per-expert weight reads drop to $1/\alpha$. In the paper's experiments, validation loss matches standard MoE.

#### Accuracy-Oriented Regime ($\ell\text{-MoE}_{\mathrm{acc}}$)

The paper recommends reinvesting the $\alpha\times$ memory and communication savings into both $N' = \alpha N$ and $K' = \alpha K$. `All-to-All` traffic ($K' \ell = K d$) and weight loads of active experts return to parity with standard MoE. Meanwhile, the combination space grows to the $\alpha$-th power, and the effective nonlinear budget $K' m$ scales by $\alpha$. Across 16BT–2BA to 95BT–8BA models (and Nemotron-3 Super / Ultra), this regime improves the accuracy-vs-inference-cost Pareto frontier. Ablations confirm that $\alpha \le 4$ preserves quality at 16BT and 95BT scales, whereas compressing without expanding $N'$ degrades accuracy clearly.

Deployments can also pick an **intermediate operating point**. At $\alpha = 2$, for example, a model can double $N$ while scaling $K$ by $1.5\times$. The table below compares four configurations at illustrative dimensions ($d = 1536, \ell = 768, m = 768, \alpha = 2$, baseline $N = 128, K = 8$). Counts cover routed experts and shared latent projections only, excluding the router, shared experts, and RMSNorm:

| Metric (Single MoE Layer, Bias-Free SwiGLU) | Standard MoE ($N=128, K=8$) | $\ell\text{-MoE}_{\mathrm{eff}}$ ($N'=256, K=8$) | Intermediate Config ($N'=256, K'=12$) | $\ell\text{-MoE}_{\mathrm{acc}}$ ($N'=256, K'=16$) |
| :--- | :---: | :---: | :---: | :---: |
| Routed Expert I/O → Intermediate Dim | $1536 \to 768 \to 1536$ | $768 \to 768 \to 768$ | $768 \to 768 \to 768$ | $768 \to 768 \to 768$ |
| Single Routed Expert Params | $3{,}538{,}944$ ($3dm$) | $1{,}769{,}472$ ($1/2$) | $1{,}769{,}472$ ($1/2$) | $1{,}769{,}472$ ($1/2$) |
| Total Routed Expert Params | $452{,}984{,}832$ | $452{,}984{,}832$ (parity) | $452{,}984{,}832$ (parity) | $452{,}984{,}832$ (parity) |
| Shared Down/Up Proj Params ($2d\ell$) | $0$ | $2{,}359{,}296$ | $2{,}359{,}296$ | $2{,}359{,}296$ |
| Active Routed Params / Token (incl. Proj) | $28{,}311{,}552$ | $16{,}515{,}072$ ($-41.7\%$) | $23{,}592{,}960$ ($-16.7\%$) | $30{,}670{,}848$ ($+8.3\%$) |
| Forward Routed FLOPs / Token | $56.62\text{M}$ ($6Kdm$) | $33.03\text{M}$ ($-41.7\%$) | $47.19\text{M}$ ($-16.7\%$) | $61.34\text{M}$ ($+8.3\%$) |
| One-Way A2A Elements / Token | $12{,}288$ ($Kd$) | $6{,}144$ ($-50.0\%$) | $9{,}216$ ($-25.0\%$) | $12{,}288$ (parity) |
| Expert Combination Space | $\binom{128}{8}$ | $\binom{256}{8}$ | $\binom{256}{12}$ | $\binom{256}{16} \ge \binom{128}{8}^2$ |

Forward routed FLOPs per token use $2 \times \text{MACs}$: $6 K d m$ for standard MoE and $4 d \ell + 6 K' \ell m$ for Latent MoE. That formula matches Megatron-LM's `moe_flops` estimator verbatim. Because every token in a batch reuses the $2 d \ell$ weights of $\mathbf{W}_{\downarrow}$ and $\mathbf{W}_{\uparrow}$, their HBM load amortizes at moderate batch sizes. End-to-end memory bandwidth therefore stays near parity under $\ell\text{-MoE}_{\mathrm{acc}}$.

> [!NOTE] Analytical Scaling vs. Measured Cluster Performance
> The table reports exact structural derivations for $d=1536, \ell=768, m=768$. They quantify deterministic parameter, FLOP, and communication counts rather than measured cluster throughput or downstream accuracy. Measured gains also depend on load balance, Grouped GEMM kernel efficiency, NVLink/RDMA topology, and training hyperparameters.

### 2.4 Large-Scale Sparse Configurations: From Kimi K2 to Kimi K3 Stable LatentMoE

Public trillion-parameter model specifications show how Latent MoE trade-offs apply in practice. The table below compares standard MoE (Kimi K2), the NVIDIA LatentMoE research benchmark (`arXiv:2601.18089`), and Moonshot AI's 2.78T **Kimi K3** (`arXiv:2607.24653`):

| Architecture Spec | Kimi K2 (Standard MoE) | NVIDIA LatentMoE 95BT-8BA Benchmark | Kimi K3 (Stable LatentMoE) |
| :--- | :---: | :---: | :---: |
| Total / Active Params | 1.04T / 32.6B | 95B / 8B | **2.78T / 104.2B** (93 layers, incl. 1 dense) |
| Model Hidden Dim $d$ | 7168 | 4096 | **7168** (same as K2) |
| Latent Dim $\ell$ (Ratio $\ell / d$) | — (full $d$-dim) | 1024 ($0.25\times, \alpha=4$) | **3584 ($0.5\times, \alpha=2$)** |
| Expert Intermediate Dim $m$ | 2048 | 2688 | **3072** ($+50\%$ vs. K2) |
| Routed Experts $N$ / Active $K$ | 384 / 8 (sparsity 48) | 512 / 24 ($\ell\text{-MoE}_{\mathrm{acc}}$) | **896 / 16 (sparsity 56)** |
| Full-Width Shared Experts $N_s$ | 1 | 2 | **2** (kept at $d=7168$) |
| Expert Activation | SwiGLU | Squared-ReLU | **SiTU-GLU** ($\beta_1=4, \beta_2=25$) |
| Post-Combine Norm & Balancing | None / Aux-Loss-Free | None in original paper / Aux-Loss-Free | **Normalized LatentMoE + Quantile Balancing** |

Comparing Kimi K2 and Kimi K3 shows the scaling trade-off. K3 keeps hidden width $d = 7168$ unchanged and adds a half-width latent space $\ell = 3584$. Using that space, K3 expands routed experts from $384$ to $896$ and doubles active experts per token from $8$ to $16$ (sparsity 56). Halving the `All-to-All` vector width keeps cross-GPU traffic manageable even with twice as many active experts. Two full-width shared experts stay at $d = 7168$ for shared representations. Combined with KDA linear attention, Block AttnRes, and training recipe updates, K3 reports roughly $2.5\times$ higher scaling efficiency than K2.

Section 2.3 of the Kimi K3 report also identifies two stability failures. They appear when scaling vanilla LatentMoE to **2.8T parameters, 896 routed experts, and 56× sparsity**.

First, chained linear projections amplify activation magnitudes. The routed path chains four matrix multiplications: $\mathbf{W}_{\downarrow}$, the dual-branch expert FFN ($\mathbf{W}_g / \mathbf{W}_u \to \mathbf{W}_2$), and $\mathbf{W}_{\uparrow}$. At 2.8T scale and low precision, routed-branch activations can diverge beyond safe numerical dynamic range.

Second, fixed-step routing updates lose stability near 1,000 experts. With almost $10^3$ routed experts per layer, fixed-step auxiliary-loss-free bias updates cannot balance convergence speed against oscillation. Even mild load skew stalls EP throughput and leaves many experts under-trained.

## 3. Three Training Stability Mechanisms: From Hard Clamping to Kimi K3 Stable LatentMoE

To address both failures, recent papers and frameworks layer three mechanisms along the latent routed path. They cover **routing load balancing**, **bounded gated activations**, and **post-combine scale normalization**. The diagram below places each mechanism in the forward pass (comparing hard-clamped SwiGLU with Kimi K3's SiTU-GLU) alongside communication-capacity scaling trade-offs:

![Three Latent MoE training stability mechanisms (Quantile Balancing, hard-clamped SwiGLU vs. SiTU-GLU, Normalized LatentMoE) and communication-capacity scaling trade-offs](./assets/latent-moe-stability-and-scaling.svg)

### 3.1 Bounded Gated Activations: Clamped SwiGLU vs. Kimi K3 SiTU-GLU

In a bias-free gated FFN, the first linear layer maps $\mathbf{z} \in \mathbb{R}^{\ell}$ to a $2m$-dimensional tensor. Splitting along the last dimension produces a gate branch $\mathbf{h}_{\mathrm{gate}} = \mathbf{W}_g \mathbf{z}$ and an up branch $\mathbf{h}_{\mathrm{up}} = \mathbf{W}_u \mathbf{z}$. Standard SwiGLU computes:

$$
\mathrm{SwiGLU}(\mathbf{h}_{\mathrm{gate}}, \mathbf{h}_{\mathrm{up}}) = \mathrm{SiLU}(\mathbf{h}_{\mathrm{gate}}) \odot \mathbf{h}_{\mathrm{up}}
$$

For positive inputs, $\mathrm{SiLU}(x) = x \cdot \sigma(x) \approx x$, so both multiplicative factors are unbounded. When large positive values align in one channel, their product grows **quadratically**. In narrow latent spaces with high sparsity, each expert receives fewer tokens per step and noisier gradients. Outlier channels then risk overflowing BF16 or FP8 dynamic range.

Two approaches bound this multiplicative product: **hard clamping** and **Kimi K3's smooth soft-capping (SiTU-GLU)**.

#### Approach A: FP32 Asymmetric Hard Clamping (`gpt-oss` / Megatron `activation_func_clamp_value`)

Before computing $\mathrm{SiLU}(\cdot) \odot (\cdot)$, cast `gate` and `up` to FP32 and apply asymmetric hard clamps at threshold $c > 0$ (commonly $c = 7.0$ or $c = 10.0$):

$$
\tilde{\mathbf{g}} = \min(\mathbf{h}_{\mathrm{gate}},\, c), \qquad \tilde{\mathbf{u}} = \mathrm{clip}(\mathbf{h}_{\mathrm{up}},\, -c,\, c), \qquad \mathbf{o} = \mathrm{SiLU}(\tilde{\mathbf{g}}) \odot \tilde{\mathbf{u}}
$$

The `gate` branch clips only its upper bound ($\le c$). For $x < 0$, $\mathrm{SiLU}(x)$ already stays inside $[-0.2785, 0)$ and approaches $0$ as $x \to -\infty$. Leaving negative inputs unclamped keeps gate-closing behavior intact without zeroing negative-side gradients. In contrast, the linear `up` branch is unbounded on both sides and uses symmetric clipping to $[-c, c]$.

OpenAI's `gpt-oss` (`arXiv:2508.10925`) sets `swiglu_limit = 7.0` in its MoE experts. `NVIDIA/Megatron-LM` (`2906deb`) implements this FP32 asymmetric clamp in `clamped_swiglu` (`megatron/core/fusions/fused_bias_swiglu.py`) via `TransformerConfig.activation_func_clamp_value`.

#### Approach B: Kimi K3 Smooth Soft-Capped SiTU-GLU (arXiv:2607.24653 Eq. 12)

Hard clamping is easy to implement, but it has two mathematical limits. It is non-differentiable at $\pm c$. Worse, once an activation saturates ($g > c$ or $|u| > c$), its backward gradient becomes zero, removing the signal that pulls outlier weights back into range.

Kimi K3 introduces **Sigmoid Tanh Unit GLU (SiTU-GLU)** (`arXiv:2607.24653` Eq. 12). It replaces hard clipping with a smooth scaled hyperbolic tangent $\mathrm{softcap}(x, \beta) = \beta \tanh(x / \beta)$ on both the gate linear factor and the `up` branch:

$$
\mathrm{SiTU\text{-}GLU}(\mathbf{x}) = \left[\beta_1 \tanh\!\left(\frac{\mathbf{W}_g \mathbf{x}}{\beta_1}\right) \odot \sigma(\mathbf{W}_g \mathbf{x})\right] \odot \left[\beta_2 \tanh\!\left(\frac{\mathbf{W}_u \mathbf{x}}{\beta_2}\right)\right]
$$

Kimi K3 sets $\beta_1 = 4$ on the gate branch and $\beta_2 = 25$ on the up branch, yielding a strict smooth output bound:

$$
|\mathrm{SiTU\text{-}GLU}(\mathbf{x})| \le \beta_1 \beta_2 = 100
$$

The table below compares derivative behavior and framework support across both methods:

| Dimension | Hard-Clamped SwiGLU (Hard Clamp) | Kimi K3 SiTU-GLU (Smooth Softcap) |
| :--- | :--- | :--- |
| Gate / Up Formula | $\mathrm{SiLU}(\min(g, c)) \odot \mathrm{clip}(u, -c, c)$ | $[\beta_1 \tanh(g/\beta_1)\sigma(g)] \odot [\beta_2 \tanh(u/\beta_2)]$ |
| Near-Origin Behavior (Normal Regime) | Identical to vanilla SwiGLU | $\beta \tanh(x/\beta) = x - \frac{x^3}{3\beta^2} + \mathcal{O}(x^5)$, first-order identical to SwiGLU |
| Differentiability in Saturated Regime | Non-differentiable corners at $\pm c$, gradient is identically $0$ past threshold | Everywhere $C^\infty$ smooth, $\frac{\mathrm{d}}{\mathrm{d}x}[\beta\tanh(x/\beta)] = \operatorname{sech}^2(x/\beta) > 0$, retaining non-zero restoring gradient |
| Output Magnitude Bound | $|\mathbf{o}| \le c \cdot \mathrm{SiLU}(c) \approx c^2$ ($\approx 100$ at $c=10$) | Strictly bounded by $\beta_1 \beta_2$ ($100$ for $\beta_1=4, \beta_2=25$), with tighter gate cap curbing multiplicative growth earlier |
| Megatron-LM (`2906deb`) Support | `activation_func_clamp_value` (`clamped_swiglu`) | `activation_func_tanh_clamp_scale` + `activation_func_tanh_clamp_scale_linear` (`situ_glu` in `megatron/core/activations.py`) |

> [!WARNING] Applicability Boundaries of Activation Clamping and Soft-Capping
> 1. Setting `activation_func_clamp_value` and `activation_func_tanh_clamp_scale` together fails validation in Megatron-LM (`2906deb`). These options are mutually exclusive and apply only to gated dual-branch FFNs. Non-gated activations such as Squared-ReLU lack a `gate`/`up` split and do not use these bounds.
> 2. These bounds target expert MLP activations only. Some frameworks forward the option to shared expert MLPs, but never clamp router logits or routing probabilities $p_i$.

### 3.2 Post-Combine RMSNorm (Normalized LatentMoE): Bounding Up-Projection Input Scale

In latent space, each of the $K'$ selected experts outputs an $\ell$-dimensional vector. After `All-to-All` Combine returns outputs to the originating rank, weighted summation forms $\mathbf{u} = \sum_{i \in \mathcal{T}_{K'}} p'_i E_i(\mathbf{z}) \in \mathbb{R}^{\ell}$.

Unlike standard MoE, Latent MoE places a token-shared up-projection $\mathbf{W}_{\uparrow} \in \mathbb{R}^{d \times \ell}$ before the residual stream. As $K'$ grows and routing weights vary across tokens, the RMS magnitude of $\mathbf{u}$ drifts across steps and layers. Passing unnormalized $\mathbf{u}$ into $\mathbf{W}_{\uparrow}$ injects narrow-dimension variance into the full-width residual stream on the forward pass. On the backward pass, it also amplifies gradient oscillations across $\mathbf{W}_{\uparrow}$ and $\mathbf{W}_{\downarrow}$.

Inserting an $\ell$-dimensional `RMSNorm` after EP Combine and before $\mathbf{W}_{\uparrow}$ anchors the up-projection input to a stable scale:

$$
\mathrm{RMSNorm}_{\ell}(\mathbf{u};\, \varepsilon) = \frac{\mathbf{u}}{\sqrt{\frac{1}{\ell}\sum_{j=1}^{\ell} u_{j}^{2} + \varepsilon}} \odot \boldsymbol{\gamma}, \qquad \mathbf{y}_{\mathrm{routed}} = \mathbf{W}_{\uparrow} \cdot \mathrm{RMSNorm}_{\ell}(\mathbf{u};\, \varepsilon)
$$

Here $\boldsymbol{\gamma} \in \mathbb{R}^{\ell}$ is a learnable scale vector initialized to ones. Kimi K3 ablations at 2.8T scale (`arXiv:2607.24653` §2.3.1) validate this low-overhead `RMSNorm`. It lowers scale sensitivity before the routed branch merges with the shared branch. It also consistently improves validation loss and downstream benchmarks, motivating `moe_use_norm_before_up_proj` in Megatron-Core.

Three implementation constraints apply:

1. Place the norm after `combine_postprocess` (after weighting and summing routed outputs) and before `up_proj` ($\mathbf{W}_{\uparrow}$). Do not apply it to router inputs or replace the Transformer block Pre-Norm.
2. Set the normalization dimension to $\ell$, not $d$. This adds $\ell$ scalar parameters and zero cross-GPU communication.
3. Enable the norm only when Latent MoE is active ($0 < \ell < d$). Never turn it on without a latent projection.

### 3.3 Quantile Balancing (QB): One-Step Quantile Load Balancing at ~1,000 Experts

Auxiliary load-balancing losses inject gradients unrelated to language modeling into the router. DeepSeek-V3's auxiliary-loss-free routing decouples expert selection from gating weights using a bias vector $\mathbf{b}$ (`arXiv:2607.24653` Eq. 13):

$$
\mathbf{s}_i = \sigma(\mathbf{W}_r \mathbf{x}_i), \qquad \mathcal{T}_i = \operatorname{argtop}_k(\mathbf{s}_i + \mathbf{b}), \qquad p_{i,j} = \frac{s_{i,j}}{\sum_{r \in \mathcal{T}_i} s_{i,r}},\quad j \in \mathcal{T}_i
$$

The bias $\mathbf{b}$ changes only which experts enter top-$k$. It never enters mixing weights $p_{i,j}$ or router gradients. However, the original rule updates biases with a fixed step $b_j^{(t+1)} = b_j^{(t)} + \gamma \operatorname{sign}(\bar{\ell} - \ell_j^{(t)})$. Too small a $\gamma$ fixes skew slowly, while too large a $\gamma$ causes load oscillation. At $N' = 896$ routed experts per layer, tuning $\gamma$ becomes difficult.

Kimi K3 proposes **Quantile Balancing (QB, `arXiv:2607.24653` §2.3.3)**. It solves analytically for the next step's bias from one forward pass without a step-size hyperparameter $\gamma$.

#### Reading Per-Token Admission Cutoffs From Top-$(k+1)$

Let a global batch contain $m$ tokens and $n$ routed experts, so the target load is $q = mk / n$ tokens per expert. During the forward pass, the router runs Top-$(k+1)$ on biased scores $\mathbf{s}_i + \mathbf{b}^{(t)}$. The top $k$ experts serve as the routing assignment. The $(k+1)$-th score defines token $i$'s admission cutoff $\alpha_i^{(t)}$. Any expert must strictly exceed $\alpha_i^{(t)}$ to enter token $i$'s top-$k$, avoiding a separate token-side quantile computation.

#### Solving for Next-Step Bias via the $(1 - k/n)$ Margin Quantile

Holding the cutoffs $\alpha_i^{(t)}$ fixed, a candidate bias $\widehat{b}_j^{(t+1)}$ assigns expert $j$ this token count:

$$
\sum_{i=1}^{m} \mathbf{1}\!\left[s_{i,j} + \widehat{b}_j^{(t+1)} > \alpha_i^{(t)}\right] = \sum_{i=1}^{m} \mathbf{1}\!\left[s_{i,j} - \alpha_i^{(t)} > -\widehat{b}_j^{(t+1)}\right]
$$

To match the target load $q$ (fraction $q / m = k / n$), set $-\widehat{b}_j^{(t+1)}$ to the $(1 - k/n)$ quantile of expert $j$'s margins $\mathbf{s}_{:,j} - \boldsymbol{\alpha}^{(t)}$. Subtracting the mean across experts leaves top-$k$ ordering unchanged and yields the QB update (`arXiv:2607.24653` Eq. 14):

$$
\widehat{b}_j^{(t+1)} \leftarrow -\operatorname{quantile}_{1 - k/n}\!\left(\mathbf{s}_{:,j} - \boldsymbol{\alpha}^{(t)}\right), \qquad \mathbf{b}^{(t+1)} \leftarrow \widehat{\mathbf{b}}^{(t+1)} - \operatorname{mean}\!\left(\widehat{\mathbf{b}}^{(t+1)}\right)\mathbf{1}
$$

Pay attention to the **minus sign**. An overloaded expert has a positive margin quantile, so $-\operatorname{quantile}$ yields a negative bias that reduces load. An underloaded expert has a negative margin quantile, producing a positive bias that raises its load toward target.

#### Causality and Inference Freezing

To preserve training causality, $\mathbf{b}^{(t+1)}$ computed on step $t$ takes effect only on **step $t+1$**. The current batch never routes using biases computed from itself. At inference time, the model freezes the final biases.

#### Distributed Implementation With Additive Histograms

In large-scale pre-training, millions of margins sit across DP/EP ranks and gradient-accumulation micro-batches. Gathering all margins for an exact global quantile costs too much communication. Instead, Kimi K3 maintains a local margin histogram per expert with a few hundred bins on each rank. Every step runs **a single `all-reduce` sum over bin counts**. Because histogram counts are strictly additive regardless of data sharding, the summed histogram gives the global $(1 - k/n)$ quantile within bin-width precision at low communication cost.

## 4. Upstream Open-Source Support Verification (Megatron-LM)

Inspecting `NVIDIA/Megatron-LM` main commit `2906deb` (2026-12-11) confirms native support for NVIDIA LatentMoE and hard-clamped SwiGLU. Both Megatron-Core and Bridge models also support Kimi K3's `SiTU-GLU` and `Normalized LatentMoE`. Exact source anchors appear below:

| Mechanism / Option | Megatron-LM (`2906deb`) Config or Module | Key Implementation Details |
| :--- | :--- | :--- |
| Latent dim $\ell$ | `TransformerConfig.moe_latent_size` | Default `None`. When set, only routed experts use latent width (`use_latent_size = (moe_latent_size is not None) and is_expert` in `mlp.py`), keeping shared experts at width $d$ |
| Shared down/up proj $\mathbf{W}_{\downarrow}, \mathbf{W}_{\uparrow}$ | `MoELayer.fc1_latent_proj` / `fc2_latent_proj` (`moe_layer.py`) | Linear layers with `parallel_mode="duplicated"`. `fc1_latent_proj` runs after `route()` and before `dispatch_preprocess()`, and `fc2_latent_proj` runs after `combine_postprocess()` |
| Post-combine latent norm | `moe_use_norm_before_up_proj` → `MoELayer.fc2_norm` and `KimiK3MoELayer.routed_expert_norm` | Core builds an $\ell$-dim `TENorm` between `combine_postprocess` and `fc2_latent_proj` when `moe_latent_size` is set. `KimiK3MoELayer` (`megatron/bridge/models/kimi/kimi_k3/modeling/layers.py`) places `KimiRMSNorm` at the same point |
| Hard-clamped SwiGLU | `TransformerConfig.activation_func_clamp_value` → `clamped_swiglu` (`fused_bias_swiglu.py`) | Runs `gate.clamp(max=c)` and `up.clamp(min=-c, max=c)` in FP32. Enforces finite positive value, MoE-only use, and `glu_linear_offset == 0.0` |
| Kimi K3 SiTU-GLU | `activation_func_tanh_clamp_scale` / `activation_func_tanh_clamp_scale_linear` → `situ_glu` (`activations.py`) | Native `s * tanh(x / s) * sigmoid(x)` with decoupled linear soft-cap matching Kimi K3's $\beta_1, \beta_2$. Mutually exclusive with hard clamping |
| Router bias & FLOPs estimator | `moe_router_enable_expert_bias`, `moe_flops(...)` (`moe_layer.py`) | Kimi K3 Bridge sets `moe_router_bias_update_rate=0.0` to support external or QB updates and frozen inference bias. `moe_flops` adds `4 * tokens * hidden_size * moe_latent_size` to latent routed FLOPs |
| Shared-expert overlap boundary | `MoELayer.preprocess` (`moe_layer.py`) | `moe_shared_expert_overlap` is unsupported during training when `moe_latent_size` is set (raises `AssertionError`). At inference, only the NVLS dispatcher launches the shared expert early on full-width `hidden_states` via a side stream |

Before launching Latent MoE training in any framework, run these four checks at initialization and early steps:

1. Check routed expert weight shapes. Confirm `fc1` has shape `(2m, l)` and `fc2` has shape `(l, m)`, rather than `(2m, d)` and `(d, m)`.
2. Check latent projections and normalization. Confirm the layer attaches `down_proj` ($d \to \ell$), `up_proj` ($\ell \to d$), and an $\ell$-dimensional post-combine `RMSNorm`.
3. Check router and shared-expert width. Confirm `router.in_features == d` and shared experts keep width $d$ so neither path is compressed.
4. Monitor activation extrema, post-combine RMS, and load balance over early steps. Verify $\max(\tilde{\mathbf{g}}) \le c$ and $\max(|\tilde{\mathbf{u}}|) \le c$ for hard clamping, or $|\mathbf{o}| \le \beta_1 \beta_2$ for SiTU-GLU. Confirm `combine_norm` output RMS stays near $1.0$ and track `max_load / mean_load` after QB updates.

## 5. Minimal Verifiable PyTorch Reference Implementation and Unit Tests

The standalone reference below implements `clamped_swiglu`, `situ_glu`, `quantile_balancing_step`, `StandardMoELayer`, and `LatentMoELayer`. `quantile_balancing_step` supports both exact quantiles and distributed additive histogram estimation. You can run it on one machine to check tensor shapes, parameter and communication ratios, and all three stability mechanisms:

```python title="latent_moe_reference.py"
import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def clamped_swiglu(
    gate: torch.Tensor, up: torch.Tensor, limit: float
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Hard-clamped SwiGLU computed in FP32 (Megatron activation_func_clamp_value)."""
    g = gate.to(torch.float32).clamp(max=limit)
    u = up.to(torch.float32).clamp(min=-limit, max=limit)
    return F.silu(g) * u, g, u


def situ_glu(
    gate: torch.Tensor,
    up: torch.Tensor,
    beta1: float = 4.0,
    beta2: float = 25.0,
) -> torch.Tensor:
    """Kimi K3 SiTU-GLU in FP32: smooth output bound |f| <= beta1 * beta2."""
    g = gate.to(torch.float32)
    u = up.to(torch.float32)
    g_cap = beta1 * torch.tanh(g / beta1) * torch.sigmoid(g)
    u_cap = beta2 * torch.tanh(u / beta2)
    return g_cap * u_cap


def quantile_balancing_step(
    scores: torch.Tensor,
    bias: torch.Tensor,
    top_k: int,
    num_bins: Optional[int] = None,
    margin_range: Tuple[float, float] = (-2.0, 2.0),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One forward pass of Kimi K3 Quantile Balancing (arXiv:2607.24653 Eq. 13-14).

    Args:
        scores: Raw sigmoid router scores of shape [M, N].
        bias: Current per-expert selection bias of shape [N].
        top_k: Number of routed experts per token (k < N).
        num_bins: If set, use additive per-expert histograms (simulating all-reduce).
    Returns:
        (topk_idx, routing_probs, next_bias)
    """
    num_tokens, num_experts = scores.shape
    if not (1 <= top_k < num_experts):
        raise ValueError("Quantile Balancing requires 1 <= top_k < num_experts.")

    biased = scores + bias.unsqueeze(0)
    top_kp1_vals, top_kp1_idx = torch.topk(biased, k=top_k + 1, dim=-1)
    topk_idx = top_kp1_idx[:, :top_k]
    cutoff = top_kp1_vals[:, top_k]  # (k+1)-th biased score: alpha_i^(t)

    # Normalized routing weights use raw scores only (bias does not enter gradients).
    selected_scores = torch.gather(scores, dim=-1, index=topk_idx)
    probs = selected_scores / selected_scores.sum(dim=-1, keepdim=True).clamp(min=1e-9)

    margins = scores - cutoff.unsqueeze(-1)  # [M, N]: s_{i,j} - alpha_i^(t)
    q_level = 1.0 - (top_k / float(num_experts))

    if num_bins is None:
        q_vals = torch.quantile(margins.to(torch.float32), q=q_level, dim=0)
    else:
        lo, hi = margin_range
        edges = torch.linspace(lo, hi, steps=num_bins + 1, device=scores.device)
        width = (hi - lo) / num_bins
        bin_idx = ((margins.to(torch.float32) - lo) / width).floor().clamp(0, num_bins - 1).long()
        counts = torch.zeros(num_bins, num_experts, dtype=torch.float32, device=scores.device)
        ones = torch.ones_like(bin_idx, dtype=torch.float32)
        counts.scatter_add_(0, bin_idx, ones)
        # In distributed training, a single all-reduce sums `counts` across ranks here.
        cdf = counts.cumsum(dim=0) / float(num_tokens)
        target_bins = (cdf >= q_level).to(torch.int64).argmax(dim=0)
        q_vals = edges[target_bins] + 0.5 * width

    raw_next_bias = -q_vals
    next_bias = raw_next_bias - raw_next_bias.mean()
    return topk_idx, probs, next_bias


class RMSNorm(nn.Module):
    """Lightweight RMSNorm for latent-space post-combine stabilization."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_fp32 = x.to(torch.float32)
        rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = (x_fp32 * rms).to(orig_dtype)
        return out * self.weight


class SwiGLUExpert(nn.Module):
    """Bias-free gated FFN supporting vanilla SwiGLU, hard clamp, and Kimi K3 SiTU-GLU."""

    def __init__(
        self,
        io_dim: int,
        intermediate_dim: int,
        swiglu_limit: Optional[float] = None,
        situ_betas: Optional[Tuple[float, float]] = None,
    ) -> None:
        super().__init__()
        if swiglu_limit is not None and situ_betas is not None:
            raise ValueError("Set at most one of swiglu_limit or situ_betas.")
        if swiglu_limit is not None and (
            not math.isfinite(swiglu_limit) or swiglu_limit <= 0.0
        ):
            raise ValueError("swiglu_limit must be finite and greater than zero.")
        self.io_dim = io_dim
        self.intermediate_dim = intermediate_dim
        self.swiglu_limit = swiglu_limit
        self.situ_betas = situ_betas
        self.fc1 = nn.Linear(io_dim, 2 * intermediate_dim, bias=False)
        self.fc2 = nn.Linear(intermediate_dim, io_dim, bias=False)
        self.last_stats: Dict[str, float] = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        h = self.fc1(x)
        gate, up = torch.chunk(h.to(torch.float32), 2, dim=-1)
        if self.situ_betas is not None:
            beta1, beta2 = self.situ_betas
            act_fp32 = situ_glu(gate, up, beta1=beta1, beta2=beta2)
            if act_fp32.numel() > 0:
                self.last_stats = {"act_abs_max": float(act_fp32.abs().max().item())}
        elif self.swiglu_limit is not None:
            act_fp32, gate_c, up_c = clamped_swiglu(gate, up, self.swiglu_limit)
            if gate_c.numel() > 0:
                self.last_stats = {
                    "gate_max": float(gate_c.max().item()),
                    "up_min": float(up_c.min().item()),
                    "up_max": float(up_c.max().item()),
                }
        else:
            act_fp32 = F.silu(gate) * up
        return self.fc2(act_fp32.to(orig_dtype))


@dataclass(frozen=True)
class MoECostReport:
    single_expert_params: int
    total_routed_expert_params: int
    latent_proj_params: int
    active_routed_params_per_token: int
    dispatch_elements_per_direction: int


class StandardMoELayer(nn.Module):
    """Baseline MoE: router, dispatch/combine, and experts all operate in d-dim."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        top_k: int,
        shared_intermediate_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        if not (1 <= top_k <= num_experts):
            raise ValueError("top_k must satisfy 1 <= top_k <= num_experts.")
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Linear(hidden_size, num_experts, bias=False)
        self.experts = nn.ModuleList(
            [SwiGLUExpert(hidden_size, intermediate_size) for _ in range(num_experts)]
        )
        self.shared_expert = (
            SwiGLUExpert(hidden_size, shared_intermediate_size)
            if shared_intermediate_size is not None
            else None
        )

    def routed_cost(self, num_tokens: int) -> MoECostReport:
        single = 3 * self.hidden_size * self.intermediate_size
        total = self.num_experts * single
        active = self.top_k * single
        dispatch_elems = num_tokens * self.top_k * self.hidden_size
        return MoECostReport(single, total, 0, active, dispatch_elems)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, int]:
        orig_shape = x.shape
        x_flat = x.reshape(-1, self.hidden_size)
        logits = self.router(x_flat)
        topk_vals, topk_idx = torch.topk(logits, k=self.top_k, dim=-1)
        probs = F.softmax(topk_vals, dim=-1, dtype=torch.float32).to(x.dtype)

        y_routed = torch.zeros_like(x_flat)
        dispatch_elems = 0
        for expert_id, expert in enumerate(self.experts):
            token_ids, slot_ids = torch.where(topk_idx == expert_id)
            if token_ids.numel() == 0:
                continue
            dispatched = x_flat[token_ids]
            dispatch_elems += dispatched.numel()
            out = expert(dispatched) * probs[token_ids, slot_ids].unsqueeze(-1)
            y_routed.index_add_(0, token_ids, out)

        y = y_routed
        if self.shared_expert is not None:
            y = y + self.shared_expert(x_flat)
        return y.reshape(orig_shape), dispatch_elems


class LatentMoELayer(nn.Module):
    """Latent MoE: d-dim router & shared expert, l-dim routed dispatch/experts."""

    def __init__(
        self,
        hidden_size: int,
        latent_size: int,
        intermediate_size: int,
        num_experts: int,
        top_k: int,
        shared_intermediate_size: Optional[int] = None,
        swiglu_limit: Optional[float] = 10.0,
        situ_betas: Optional[Tuple[float, float]] = None,
        latent_combine_layernorm: bool = True,
        norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        if not (0 < latent_size < hidden_size):
            raise ValueError("latent_size must satisfy 0 < latent_size < hidden_size.")
        if not (1 <= top_k <= num_experts):
            raise ValueError("top_k must satisfy 1 <= top_k <= num_experts.")
        self.hidden_size = hidden_size
        self.latent_size = latent_size
        self.intermediate_size = intermediate_size
        self.num_experts = num_experts
        self.top_k = top_k

        # Router always reads original d-dimensional hidden states.
        self.router = nn.Linear(hidden_size, num_experts, bias=False)
        self.down_proj = nn.Linear(hidden_size, latent_size, bias=False)
        self.experts = nn.ModuleList(
            [
                SwiGLUExpert(
                    latent_size,
                    intermediate_size,
                    swiglu_limit=swiglu_limit,
                    situ_betas=situ_betas,
                )
                for _ in range(num_experts)
            ]
        )
        self.combine_norm = (
            RMSNorm(latent_size, eps=norm_eps) if latent_combine_layernorm else None
        )
        self.up_proj = nn.Linear(latent_size, hidden_size, bias=False)
        self.shared_expert = (
            SwiGLUExpert(
                hidden_size,
                shared_intermediate_size,
                swiglu_limit=swiglu_limit,
                situ_betas=situ_betas,
            )
            if shared_intermediate_size is not None
            else None
        )
        self.last_pre_up_rms: float = 0.0

    def routed_cost(self, num_tokens: int) -> MoECostReport:
        single = 3 * self.latent_size * self.intermediate_size
        total = self.num_experts * single
        proj = 2 * self.hidden_size * self.latent_size
        active = proj + self.top_k * single
        dispatch_elems = num_tokens * self.top_k * self.latent_size
        return MoECostReport(single, total, proj, active, dispatch_elems)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, int]:
        orig_shape = x.shape
        x_flat = x.reshape(-1, self.hidden_size)

        # 1. Route in original d-dim space.
        logits = self.router(x_flat)
        topk_vals, topk_idx = torch.topk(logits, k=self.top_k, dim=-1)
        probs = F.softmax(topk_vals, dim=-1, dtype=torch.float32).to(x.dtype)

        # 2. Down-project to latent space before EP All-to-All dispatch.
        z = self.down_proj(x_flat)

        # 3. Dispatch, compute experts, and combine entirely in l-dim latent space.
        y_latent = torch.zeros_like(z)
        dispatch_elems = 0
        for expert_id, expert in enumerate(self.experts):
            token_ids, slot_ids = torch.where(topk_idx == expert_id)
            if token_ids.numel() == 0:
                continue
            dispatched = z[token_ids]
            dispatch_elems += dispatched.numel()
            out = expert(dispatched) * probs[token_ids, slot_ids].unsqueeze(-1)
            y_latent.index_add_(0, token_ids, out)

        # 4. Normalize combined latent states before up-projecting back to d-dim.
        if self.combine_norm is not None:
            y_latent = self.combine_norm(y_latent)
        self.last_pre_up_rms = float(
            y_latent.to(torch.float32).pow(2).mean(dim=-1).sqrt().mean().item()
        )
        y_routed = self.up_proj(y_latent)

        # 5. Parallel shared expert operates in original d-dim space.
        y = y_routed
        if self.shared_expert is not None:
            y = y + self.shared_expert(x_flat)
        return y.reshape(orig_shape), dispatch_elems
```

The unit tests below check tensor shapes, parameter formulas, and `All-to-All` element ratios across all three scaling modes. They also compare output bounds and saturated-regime slopes between hard clamping (zero slope) and `SiTU-GLU` (strictly positive slope). Finally, the tests check post-combine `RMSNorm` scale and Quantile Balancing convergence under severe routing skew. They confirm that QB revives zero-load experts in 1 step, lowers peak imbalance below $1.2\times$ within 2 steps, and matches exact quantiles with additive histograms:

```python title="test_latent_moe.py"
import pytest
import torch

from latent_moe_reference import (
    LatentMoELayer,
    StandardMoELayer,
    clamped_swiglu,
    quantile_balancing_step,
    situ_glu,
)


def count_module_params(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def test_shapes_params_communication_and_stability() -> None:
    torch.manual_seed(0)
    batch, seq_len = 2, 16
    num_tokens = batch * seq_len
    d, latent, m = 64, 32, 32  # alpha = d / latent = 2
    n_std, k_std = 8, 2
    n_lat, k_eff, k_mid, k_acc = 16, 2, 3, 4

    x = torch.randn(batch, seq_len, d)
    std = StandardMoELayer(d, m, n_std, k_std, shared_intermediate_size=d)
    lat_eff = LatentMoELayer(
        d, latent, m, n_lat, k_eff, shared_intermediate_size=d,
        swiglu_limit=10.0, latent_combine_layernorm=True,
    )
    lat_mid = LatentMoELayer(
        d, latent, m, n_lat, k_mid, shared_intermediate_size=d,
        swiglu_limit=10.0, latent_combine_layernorm=True,
    )
    lat_acc = LatentMoELayer(
        d, latent, m, n_lat, k_acc, shared_intermediate_size=d,
        swiglu_limit=10.0, latent_combine_layernorm=True,
    )
    lat_situ = LatentMoELayer(
        d, latent, m, n_lat, k_mid, shared_intermediate_size=d,
        swiglu_limit=None, situ_betas=(4.0, 25.0), latent_combine_layernorm=True,
    )

    y_std, elems_std = std(x)
    y_eff, elems_eff = lat_eff(x)
    y_mid, elems_mid = lat_mid(x)
    y_acc, elems_acc = lat_acc(x)
    y_situ, _ = lat_situ(x)
    assert y_std.shape == y_eff.shape == y_mid.shape == y_acc.shape == y_situ.shape == (batch, seq_len, d)

    # Routed expert parameter parity & projection parameter count
    assert count_module_params(std.experts) == std.routed_cost(num_tokens).total_routed_expert_params
    assert count_module_params(lat_eff.experts) == count_module_params(std.experts)
    assert count_module_params(lat_eff.down_proj) + count_module_params(lat_eff.up_proj) == 2 * d * latent
    assert lat_eff.router.in_features == d

    # All-to-All element count ratios: alpha reduction, 0.75x intermediate, 1.0x iso-bandwidth
    assert elems_std / elems_eff == d / latent
    assert elems_mid / elems_std == (k_mid * latent) / (k_std * d)
    assert elems_acc == elems_std

    # Hard clamp vs SiTU-GLU bounds under 100x adversarial input spikes
    x_spike = torch.randn(batch, seq_len, d) * 100.0
    lat_mid(x_spike)
    for expert in lat_mid.experts:
        if expert.last_stats:
            assert expert.last_stats["gate_max"] <= 10.0 + 1e-6
            assert -10.0 - 1e-6 <= expert.last_stats["up_min"]
            assert expert.last_stats["up_max"] <= 10.0 + 1e-6
    assert abs(lat_mid.last_pre_up_rms - 1.0) < 1e-2

    lat_situ(x_spike)
    for expert in lat_situ.experts:
        if expert.last_stats:
            assert expert.last_stats["act_abs_max"] <= 100.0 + 1e-5
    assert abs(lat_situ.last_pre_up_rms - 1.0) < 1e-2

    # Configuration guards
    for bad_latent in (0, d, d + 8):
        with pytest.raises(ValueError):
            LatentMoELayer(d, bad_latent, m, n_lat, k_eff)
    with pytest.raises(ValueError):
        LatentMoELayer(d, latent, m, n_lat, k_eff, swiglu_limit=0.0)
    with pytest.raises(ValueError):
        LatentMoELayer(d, latent, m, n_lat, k_eff, swiglu_limit=10.0, situ_betas=(4.0, 25.0))


def test_situ_glu_smoothness_and_quantile_balancing() -> None:
    # 1. SiTU-GLU bound |f| <= beta1 * beta2 and non-zero saturated slope vs hard clamp
    g_large = torch.tensor([12.0, 12.1])
    u_large = torch.tensor([12.0, 12.0])
    hard_out, _, _ = clamped_swiglu(g_large, u_large, limit=10.0)
    soft_out = situ_glu(g_large, u_large, beta1=4.0, beta2=25.0)
    assert float(hard_out[1].item() - hard_out[0].item()) == 0.0  # zero slope past clamp
    assert float(soft_out[1].item() - soft_out[0].item()) > 0.0   # non-zero smooth gradient
    assert float(situ_glu(torch.tensor([1e4]), torch.tensor([1e4]), 4.0, 25.0).abs().max().item()) <= 100.0 + 1e-5

    # Near-origin parity with vanilla SwiGLU
    g_small = torch.tensor([0.1, -0.1])
    u_small = torch.tensor([0.2, 0.3])
    vanilla = torch.nn.functional.silu(g_small) * u_small
    assert float((situ_glu(g_small, u_small, 4.0, 25.0) - vanilla).abs().max().item()) < 1e-4

    # 2. Quantile Balancing revives dying experts in 1 step and converges within 2 steps
    torch.manual_seed(7)
    m_tokens, n_experts, top_k = 1024, 16, 2
    target_load = m_tokens * top_k / n_experts  # 128 tokens/expert
    skew = torch.linspace(1.5, -1.5, steps=n_experts).unsqueeze(0)
    scores = torch.sigmoid(torch.randn(m_tokens, n_experts) * 0.5 + skew)
    zero_bias = torch.zeros(n_experts)

    idx_0, _, bias_1 = quantile_balancing_step(scores, zero_bias, top_k=top_k)
    _, _, bias_1_hist = quantile_balancing_step(scores, zero_bias, top_k=top_k, num_bins=512)
    assert abs(float(bias_1.mean().item())) < 1e-5
    assert float((bias_1 - bias_1_hist).abs().max().item()) < 0.02

    idx_1, _, bias_2 = quantile_balancing_step(scores, bias_1, top_k=top_k)
    idx_2, _, _ = quantile_balancing_step(scores, bias_2, top_k=top_k)
    load_0 = torch.bincount(idx_0.reshape(-1), minlength=n_experts).to(torch.float32)
    load_1 = torch.bincount(idx_1.reshape(-1), minlength=n_experts).to(torch.float32)
    load_2 = torch.bincount(idx_2.reshape(-1), minlength=n_experts).to(torch.float32)

    assert float(load_0.min().item()) == 0.0                 # dying experts before QB
    assert float(load_0.max().item()) / target_load > 4.0    # severe initial skew
    assert float(load_1.min().item()) / target_load > 0.7    # all experts revived in 1 step
    assert float(load_2.max().item()) / target_load < 1.2    # near-uniform within 2 steps
```

## References

1. Venmugil Elango, Nidhi Bhatia, Roger Waleffe, Rasoul Shafipour, Tomer Asida, et al. **[LatentMoE: Toward Optimal Accuracy per FLOP and Parameter in Mixture of Experts](https://arxiv.org/abs/2601.18089)**. arXiv:2601.18089, 2026. — Introduces the LatentMoE architecture, memory and communication Roofline modeling, the intrinsic rank floor $r_{\mathrm{eff}}$, and the $\ell\text{-MoE}_{\mathrm{eff}}$ / $\ell\text{-MoE}_{\mathrm{acc}}$ scaling recipes.
2. Kimi Team. **[Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653)** (open-source repository: [MoonshotAI/Kimi-K3](https://github.com/MoonshotAI/Kimi-K3)). arXiv:2607.24653, 2026. — Introduces Stable LatentMoE at 2.78T total / 104.2B active parameters and 16-of-896 sparsity, covering Normalized LatentMoE (Eq. 11), SiTU-GLU (Eq. 12), and Quantile Balancing (Eqs. 13–14 and distributed histogram quantile estimation).
3. NVIDIA et al. **[NVIDIA Nemotron 3: Efficient and Open Intelligence](https://arxiv.org/abs/2512.20856)**. arXiv:2512.20856, 2025. — Reports production deployment of LatentMoE in Nemotron-3 Super and Ultra at larger scales and longer training horizons.
4. NVIDIA. **[NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM)** (`main` @ `2906deb`, 2026-12-11). — Upstream open-source reference covering `moe_latent_size`, `moe_use_norm_before_up_proj`, `activation_func_clamp_value` / `clamped_swiglu`, `activation_func_tanh_clamp_scale` / `situ_glu`, `KimiK3MoELayer`, and `moe_flops`.
5. OpenAI. **[gpt-oss-120b & gpt-oss-20b Model Card](https://arxiv.org/abs/2508.10925)**. arXiv:2508.10925, 2025. — Public engineering practice introducing `swiglu_limit` hard clamping for gated MoE expert activations.
6. DeepSeek-AI. **[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)**. arXiv:2412.19437, 2024/2025. — Reference architecture for fine-grained routed experts, full-width shared expert residual paths, and auxiliary-loss-free load balancing.
