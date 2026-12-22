---
title: "Latent MoE Architecture Design and Training Stability"
subtitle: "Latent projections, All-to-All communication, and parameter scaling trade-offs across NVIDIA LatentMoE, Kimi K3, and Megatron-LM"
keywords: ["Latent MoE", "MoE", "All-to-All", "SwiGLU", "Megatron"]
summary: "Standard MoE models face expert weight-loading and All-to-All communication bottlenecks under high expert parallelism. Drawing on NVIDIA LatentMoE (arXiv:2601.18089), Kimi K3 (arXiv:2607.24653), and Megatron-LM source code, this note details latent-projection design boundaries, communication and capacity trade-offs, and stability mechanisms including clamped SwiGLU, SiTU-GLU, post-combine RMSNorm, and Quantile Balancing."
sourceUpdated: "2026-12-11"
---

Once Mixture of Experts (MoE) models scale up, single-GPU throughput and latency are rarely limited by matrix-multiplication compute. Instead, two forms of data movement dominate: repeatedly loading sparse expert weights from HBM during low-latency decoding, and moving full hidden-dimension vectors across GPUs in `All-to-All` collectives under high-throughput expert parallelism (EP).

In *LatentMoE: Toward Optimal Accuracy per FLOP and Parameter in Mixture of Experts* (`arXiv:2601.18089`), NVIDIA introduces a hardware-algorithm co-design: instead of sending routed tokens at full model width $d$ through EP communication and expert FFNs, tokens first pass through a shared down-projection into a narrower latent space $\ell < d$. `All-to-All` dispatch, routed expert computation, and combine all run inside this $\ell$-dimensional latent space before a shared up-projection maps results back to width $d$, while the router and shared experts remain in the original $d$-dimensional space. The saved memory bandwidth and communication budget can then be reinvested into a larger total expert count $N$ and active expert count $K$ for stronger combinatorial expressivity.

Pushing this design into trillion-parameter sparse pre-training—such as Moonshot AI's **Stable LatentMoE** in *Kimi K3: Open Frontier Intelligence* (`arXiv:2607.24653`, **2.78T total / 104.2B active parameters, 16-of-896 routed experts**)—surfaces two practical training stability challenges: activation magnitude growth across chained latent-space projections, and load balancing across nearly a thousand experts. Drawing on `arXiv:2601.18089`, `arXiv:2607.24653`, and `NVIDIA/Megatron-LM` main commit `2906deb` (2026-12-11), this article breaks down the structural boundaries of Latent MoE, its parameter and communication trade-offs, and the progression from hard-clamped SwiGLU to Kimi K3's three stabilization mechanisms.

## 1. Memory Bandwidth and Communication Bottlenecks of Standard MoE at Large EP

In a standard MoE layer, each input token $\mathbf{x} \in \mathbb{R}^{d}$ is scored by the router, dispatched to its top-$K$ experts, processed by expert FFNs, and combined—all in the full hidden dimension $d$. This creates bandwidth bottlenecks in both low-latency serving and high-throughput training or inference.

### 1.1 HBM Weight-Loading Bottleneck in Low-Latency Decoding

In interactive low-latency inference (small-batch decoding), the average number of tokens routed to each expert, $t_{\mathrm{exp}} = \frac{t_{\mathrm{total}} \cdot K}{N}$, is typically only tens to a few hundred. Following the hardware model in `arXiv:2601.18089` (Qwen3-235B-A22B with $d=4096, m=1536, N=128, K=8$ deployed at $\mathrm{EP}=64$ on NVIDIA GB200, with peak per-GPU FP4 compute $F=10\text{ PFLOPs}$ and HBM bandwidth $\mathrm{BW}_{\mathrm{HBM}}=8\text{ TB/s}$), the compute-to-bandwidth ridge point is:

$$
\frac{F}{\mathrm{BW}_{\mathrm{HBM}}} = 1250\text{ FLOPs/byte}
$$

For a single expert linear weight of size $d \cdot m$ in FP4, the arithmetic intensity per expert is:

$$
I = \frac{2 \cdot t_{\mathrm{exp}} \cdot d \cdot m}{d \cdot m + t_{\mathrm{exp}} \cdot (d + m)}
$$

Solving $I \ge 1250$ with these dimensions requires $t_{\mathrm{exp}} \ge 1418$ tokens per expert to reach the compute-bound regime. Small-batch decoding operates far below this threshold, so runtime is governed by streaming expert weights out of HBM. For a bias-free SwiGLU expert (containing `gate`, `up`, and `down` matrices), the weight load per active expert scales as:

$$
P_{\mathrm{exp,std}} = 3 \cdot d \cdot m
$$

Every additional active expert increases HBM weight traffic linearly with $d \cdot m$.

### 1.2 All-to-All Communication Overhead Under High-Throughput Large EP

Once batch sizes grow large enough for expert GEMMs to become compute-bound, cross-GPU expert-parallel communication quickly becomes the dominant bottleneck. Suppose a rank holds $T = B \cdot S$ local tokens, each routed to $K$ experts. Standard MoE moves full $d$-dimensional vectors during both `All-to-All` Dispatch and Combine, so one-way transfer volume scales as:

$$
V_{\mathrm{A2A,std}} \propto B \cdot S \cdot K \cdot d
$$

Viewed on a per-rank amortized basis ($N/\mathrm{EP}$ local experts per rank, $t_{\mathrm{exp}}$ tokens per expert), per-layer `All-to-All` volume likewise scales with $(N/\mathrm{EP}) \cdot t_{\mathrm{exp}} \cdot d$.

To cut both weight loading ($\propto d \cdot m$) and `All-to-All` traffic ($\propto K \cdot d$), one might consider shrinking $K$, $m$, or $d$. However, the analysis in `arXiv:2601.18089` shows that their quality costs are asymmetric:

- **Effective nonlinear budget is governed by $U_{\mathrm{eff}} \propto K \cdot m$**: The effective nonlinear width available to each token across its routed experts scales as $K \cdot m$. Reducing the active expert count $K$ or intermediate width $m$ directly curtails nonlinear capacity and hurts accuracy.
- **Hidden dimension $d$ has an intrinsic task rank floor $r_{\mathrm{eff}}$**: As long as the compressed routed interface satisfies $\ell \ge r_{\mathrm{eff}}$, it preserves the degrees of freedom needed for the task; model quality degrades noticeably only once $\ell < r_{\mathrm{eff}}$.

Accordingly, keeping both $m$ and the backbone width $d$ intact while compressing **only the sparse routed I/O interface from $d$ to $\ell = d / \alpha$** (where $\alpha = d/\ell > 1$ is the compression factor) reduces expert weight reads and cross-GPU communication simultaneously.

## 2. Latent MoE Architecture and Dimensionality Boundaries

Latent MoE modifies only the sparse routed expert branch; it leaves the Transformer residual stream width, attention layers, router, and shared experts at full width $d$. The figure below compares tensor dimensions and communication paths between standard MoE and Latent MoE:

![End-to-end data flow, full-dimension router retention, and EP All-to-All communication comparison between Standard MoE and Latent MoE](./assets/latent-moe-vs-standard-moe-flow.svg)

### 2.1 Three Core Architectural Principles

1. **Keep the router at full width $d$**: The gating router $\mathbf{W}_r \in \mathbb{R}^{N' \times d}$ always reads the uncompressed hidden state $\mathbf{x} \in \mathbb{R}^{d}$ to produce top-$K'$ expert indices and routing weights $p_i$. Because the router contributes negligible FLOPs and parameters, keeping full $d$-dimensional inputs prevents compression from blunting routing discrimination.
2. **Down-project before Dispatch, up-project after Combine**: Prior to `All-to-All` Dispatch, all tokens pass through a shared bias-free down-projection $\mathbf{W}_{\downarrow} \in \mathbb{R}^{\ell \times d}$ into the latent space $\mathbf{z} \in \mathbb{R}^{\ell}$. From there, EP Dispatch, local routed expert FFNs ($\ell \to m \to \ell$), EP Combine, and weighted routing aggregation all execute inside $\mathbb{R}^{\ell}$. Once aggregated back on the originating rank, the latent vector passes through a latent-space `RMSNorm` and a shared bias-free up-projection $\mathbf{W}_{\uparrow} \in \mathbb{R}^{d \times \ell}$ back to $\mathbb{R}^{d}$.
3. **Keep shared experts at full width $d$**: When shared experts are present (as in DeepSeek-V3, Nemotron-3, and Kimi K3), they read the original $\mathbf{x} \in \mathbb{R}^{d}$, run independently at full width, and add their output after $\mathbf{W}_{\uparrow}$. Since shared experts bypass EP `All-to-All` and activate on every token anyway, keeping them at width $d$ adds zero cross-GPU routing traffic while anchoring token-general representations.

### 2.2 Forward-Pass Formulation: Standard MoE vs. Latent MoE

For a single token $\mathbf{x} \in \mathbb{R}^{d}$, let $\{E_i\}$ denote the routed experts, $\mathcal{T}_K$ the top-$K$ index set, $p_i$ the normalized routing weights, and $\sum_{j=1}^{N_s} E_j^{\mathrm{shared}}(\mathbf{x})$ the sum over shared experts.

A standard MoE layer stays entirely in $\mathbb{R}^{d}$:

$$
\mathbf{y}_{\mathrm{routed}}^{\mathrm{std}} = \sum_{i \in \mathcal{T}_{K, N}} p_i \, E_i(\mathbf{x};\, d), \qquad \mathbf{y}^{\mathrm{std}} = \mathbf{y}_{\mathrm{routed}}^{\mathrm{std}} + \sum_{j=1}^{N_s} E_j^{\mathrm{shared}}(\mathbf{x};\, d)
$$

where each routed expert maps $E_i(\cdot;\, d): \mathbb{R}^{d} \to \mathbb{R}^{d}$.

Latent MoE moves the routed branch into $\mathbb{R}^{\ell}$ ($\ell = d / \alpha$) and places an $\ell$-dimensional `RMSNorm` after combine (the Normalized LatentMoE formulation in Kimi K3 `arXiv:2607.24653` Eq. 11):

$$
\mathbf{z} = \mathbf{W}_{\downarrow}\mathbf{x} \in \mathbb{R}^{\ell}, \qquad \mathbf{u} = \sum_{i \in \mathcal{T}_{K', N'}} p'_i \, E_i(\mathbf{z};\, \ell) \in \mathbb{R}^{\ell}
$$

$$
\mathbf{y}_{\mathrm{routed}}^{\mathrm{lat}} = \mathbf{W}_{\uparrow} \cdot \mathrm{RMSNorm}_{\ell}(\mathbf{u}), \qquad \mathbf{y}^{\mathrm{lat}} = \mathbf{y}_{\mathrm{routed}}^{\mathrm{lat}} + \sum_{j=1}^{N_s} E_j^{\mathrm{shared}}(\mathbf{x};\, d)
$$

Here $\mathbf{W}_{\downarrow} \in \mathbb{R}^{\ell \times d}$ and $\mathbf{W}_{\uparrow} \in \mathbb{R}^{d \times \ell}$ are learnable bias-free linear projections shared across all tokens in the layer; each routed expert maps $E_i(\cdot;\, \ell): \mathbb{R}^{\ell} \to \mathbb{R}^{m} \to \mathbb{R}^{\ell}$; and the routing weights $p'$ are still computed from the original $\mathbf{x} \in \mathbb{R}^{d}$.

### 2.3 Communication, Parameter, and Expert-Capacity Trade-offs

Compressing the routed interface from $d$ to $\ell = d / \alpha$ cuts each bias-free gated FFN expert's parameter count from $3 d m$ to $3 \ell m$ (a $1/\alpha$ reduction). Note a common misconception: **single-expert parameter count drops because the expert's input and output dimensions shrink from $d$ to $\ell$, not because the intermediate width $m$ shrinks**. Preserving $m$ is what preserves effective nonlinear width.

Using a combinatorial sparsity inequality, `arXiv:2601.18089` defines two canonical budget allocation regimes. Scaling both total experts and active experts by $\alpha$ expands the per-token expert combination space exponentially:

$$
\binom{\alpha N}{\alpha K} \ge \binom{N}{K}^{\alpha}
$$

- **Efficiency-oriented regime ($\ell\text{-MoE}_{\mathrm{eff}}$)**: Compress $d \to \ell$ and scale only the total expert count $N' = \alpha N$ to hold total routed parameters constant, while keeping $K$ fixed. Both `All-to-All` traffic and per-expert weight reads drop to $1/\alpha$, with validation loss matching standard MoE in the paper's experiments.
- **Accuracy-oriented regime ($\ell\text{-MoE}_{\mathrm{acc}}$, recommended in the paper)**: Reinvest the $\alpha\times$ communication and memory savings to scale both $N' = \alpha N$ and $K' = \alpha K$. `All-to-All` traffic ($K' \ell = K d$) and active expert weight loads return to parity with standard MoE, while the combinatorial space grows to the $\alpha$-th power and the effective nonlinear budget $K' m$ scales up by $\alpha$. Across 16BT–2BA through 95BT–8BA models (and later Nemotron-3 Super / Ultra), this improves the accuracy-vs-inference-cost Pareto frontier. Ablations confirm that $\alpha \le 4$ preserves quality at 16BT and 95BT scales, whereas compressing without expanding $N'$ causes clear degradation.

In practice, deployments can also choose an **intermediate operating point** (for example, at $\alpha = 2$, doubling $N$ while scaling $K$ by $1.5\times$). The table below compares parameter counts, FLOPs, and communication elements across four configurations using illustrative dimensions ($d = 1536, \ell = 768, m = 768, \alpha = 2$, baseline $N = 128, K = 8$; counting routed experts and shared latent projections only, excluding router, shared experts, and RMSNorm):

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

Here forward routed FLOPs per token use $2 \times \text{MACs}$: $6 K d m$ for standard MoE and $4 d \ell + 6 K' \ell m$ for Latent MoE (matching Megatron-LM's `moe_flops` estimator verbatim). Because the $2 d \ell$ weights of $\mathbf{W}_{\downarrow}$ and $\mathbf{W}_{\uparrow}$ are shared across every token in a batch, their HBM load cost amortizes well at moderate batch sizes, keeping end-to-end memory bandwidth near parity under $\ell\text{-MoE}_{\mathrm{acc}}$.

> [!NOTE] Analytical Scaling vs. Measured Cluster Performance
> The figures above are exact structural derivations for the illustrative dimensions ($d=1536, \ell=768, m=768$), intended to quantify deterministic parameter, FLOP, and communication-element trade-offs rather than measured throughput or accuracy on a specific cluster. Real-world gains also depend on load balance, Grouped GEMM kernel efficiency, NVLink/RDMA topology, and training hyperparameters.

### 2.4 Large-Scale Sparse Configurations: From Kimi K2 to Kimi K3 Stable LatentMoE

Public trillion-parameter model specifications show how Latent MoE trade-offs play out in production. The table below compares standard MoE (Kimi K2), the NVIDIA LatentMoE research benchmark (`arXiv:2601.18089`), and Moonshot AI's 2.78T **Kimi K3** (`arXiv:2607.24653`):

| Architecture Spec | Kimi K2 (Standard MoE) | NVIDIA LatentMoE 95BT-8BA Benchmark | Kimi K3 (Stable LatentMoE) |
| :--- | :---: | :---: | :---: |
| Total / Active Params | 1.04T / 32.6B | 95B / 8B | **2.78T / 104.2B** (93 layers, incl. 1 dense) |
| Backbone Hidden Dim $d$ | 7168 | 4096 | **7168** (same as K2) |
| Latent Dim $\ell$ (Ratio $\ell / d$) | — (full $d$-dim) | 1024 ($0.25\times, \alpha=4$) | **3584 ($0.5\times, \alpha=2$)** |
| Expert Intermediate Dim $m$ | 2048 | 2688 | **3072** ($+50\%$ vs. K2) |
| Routed Experts $N$ / Active $K$ | 384 / 8 (sparsity 48) | 512 / 24 ($\ell\text{-MoE}_{\mathrm{acc}}$) | **896 / 16 (sparsity 56)** |
| Full-Width Shared Experts $N_s$ | 1 | 2 | **2** (kept at $d=7168$) |
| Expert Activation | SwiGLU | Squared-ReLU | **SiTU-GLU** ($\beta_1=4, \beta_2=25$) |
| Post-Combine Norm & Balancing | None / Aux-Loss-Free | None in original paper / Aux-Loss-Free | **Normalized LatentMoE + Quantile Balancing** |

Comparing Kimi K2 and Kimi K3 illustrates the design trade-off clearly: K3 holds backbone width $d = 7168$ fixed while using a half-width latent space $\ell = 3584$ to expand routed experts from $384$ to $896$ and double active experts per token from $8$ to $16$ (sparsity 56). Halving the `All-to-All` vector width keeps cross-GPU traffic manageable even with twice as many active experts, while two full-width shared experts remain at $d = 7168$ for shared representations. Together with KDA linear attention, Block AttnRes, and training recipe improvements, the Kimi K3 report notes an overall scaling efficiency improvement of roughly $2.5\times$ over K2.

At the same time, Section 2.3 of the Kimi K3 report highlights two distinct training stability issues that emerge when scaling vanilla LatentMoE to **2.8T parameters, 896 routed experts, and 56× sparsity**:

1. **Activation magnitude growth through chained linear maps**: The routed path stacks four consecutive matrix multiplications—$\mathbf{W}_{\downarrow}$, the dual-branch gated expert FFN ($\mathbf{W}_g / \mathbf{W}_u \to \mathbf{W}_2$), and $\mathbf{W}_{\uparrow}$. At 2.8T scale and low precision, routed-branch activations readily blow up beyond safe numerical dynamic range.
2. **Routing instability near 1,000 experts**: With nearly $10^3$ routed experts per layer, standard fixed-step auxiliary-loss-free bias updates struggle to balance convergence speed against oscillation; even mild skew stalls EP throughput and leaves many experts under-trained.

## 3. Three Training Stability Mechanisms: From Hard Clamping to Kimi K3 Stable LatentMoE

To address both failure modes, recent frameworks and papers layer three complementary mechanisms along the latent routed pipeline: **routing load balancing**, **bounded gated activations**, and **post-combine scale normalization**. The diagram below maps where each mechanism sits in the forward path (contrasting hard-clamped SwiGLU with Kimi K3's SiTU-GLU) alongside the communication-vs-capacity scaling trade-offs:

![Three Latent MoE training stability mechanisms (Quantile Balancing, hard-clamped SwiGLU vs. SiTU-GLU, Normalized LatentMoE) and communication-capacity scaling trade-offs](./assets/latent-moe-stability-and-scaling.svg)

### 3.1 Bounded Gated Activations: Clamped SwiGLU vs. Kimi K3 SiTU-GLU

In a bias-free gated FFN, the first projection maps $\mathbf{z} \in \mathbb{R}^{\ell}$ to a $2m$-dimensional tensor, split along the last dimension into a gate branch $\mathbf{h}_{\mathrm{gate}} = \mathbf{W}_g \mathbf{z}$ and a linear up branch $\mathbf{h}_{\mathrm{up}} = \mathbf{W}_u \mathbf{z}$. Standard SwiGLU computes:

$$
\mathrm{SwiGLU}(\mathbf{h}_{\mathrm{gate}}, \mathbf{h}_{\mathrm{up}}) = \mathrm{SiLU}(\mathbf{h}_{\mathrm{gate}}) \odot \mathbf{h}_{\mathrm{up}}
$$

On the positive half-axis, $\mathrm{SiLU}(x) = x \cdot \sigma(x) \approx x$, so both multiplicative factors are unbounded. Whenever large positive values align in the same channel, their product grows **quadratically**. In narrow latent spaces with high sparsity, each expert sees fewer tokens per step and noisier local gradients, making outlier channels prone to overflowing BF16 or FP8 dynamic range.

Two main approaches bound this multiplicative product: **hard clamping** and **Kimi K3's smooth soft-capping (SiTU-GLU)**.

#### Approach A: FP32 Asymmetric Hard Clamping (`gpt-oss` / Megatron `activation_func_clamp_value`)

Before applying $\mathrm{SiLU}(\cdot) \odot (\cdot)$, cast `gate` and `up` to FP32 and apply asymmetric hard clamps at threshold $c > 0$ (commonly $c = 7.0$ or $c = 10.0$):

$$
\tilde{\mathbf{g}} = \min(\mathbf{h}_{\mathrm{gate}},\, c), \qquad \tilde{\mathbf{u}} = \mathrm{clip}(\mathbf{h}_{\mathrm{up}},\, -c,\, c), \qquad \mathbf{o} = \mathrm{SiLU}(\tilde{\mathbf{g}}) \odot \tilde{\mathbf{u}}
$$

- **Upper-only clamp on `gate` ($\le c$)**: For $x < 0$, $\mathrm{SiLU}(x)$ is already bounded inside $[-0.2785, 0)$ and approaches $0$ as $x \to -\infty$. Leaving the negative half unclamped preserves gate-closing semantics without killing negative-side gradients.
- **Symmetric clamp on `up` ($[-c, c]$)**: The linear branch is unbounded in both directions and requires two-sided clipping.

OpenAI's `gpt-oss` (`arXiv:2508.10925`) uses `swiglu_limit = 7.0` in its MoE experts, and `NVIDIA/Megatron-LM` (`2906deb`) implements this FP32 asymmetric clamp in `clamped_swiglu` (`megatron/core/fusions/fused_bias_swiglu.py`) via `TransformerConfig.activation_func_clamp_value`.

#### Approach B: Kimi K3 Smooth Soft-Capped SiTU-GLU (arXiv:2607.24653 Eq. 12)

Hard clamping is straightforward to implement, but it has two mathematical drawbacks: it is non-differentiable at $\pm c$, and once an activation enters the saturated region ($g > c$ or $|u| > c$), its backward gradient drops identically to zero—removing the corrective signal that pulls outlier weights back into the normal operating range.

Kimi K3 introduces **Sigmoid Tanh Unit GLU (SiTU-GLU)**, replacing hard clipping with an everywhere-smooth scaled hyperbolic tangent $\mathrm{softcap}(x, \beta) = \beta \tanh(x / \beta)$ on both the Swish gate's linear factor and the `up` branch (`arXiv:2607.24653` Eq. 12):

$$
\mathrm{SiTU\text{-}GLU}(\mathbf{x}) = \left[\beta_1 \tanh\!\left(\frac{\mathbf{W}_g \mathbf{x}}{\beta_1}\right) \odot \sigma(\mathbf{W}_g \mathbf{x})\right] \odot \left[\beta_2 \tanh\!\left(\frac{\mathbf{W}_u \mathbf{x}}{\beta_2}\right)\right]
$$

Kimi K3 sets $\beta_1 = 4$ on the gate branch and $\beta_2 = 25$ on the up branch, yielding a strict smooth output bound:

$$
|\mathrm{SiTU\text{-}GLU}(\mathbf{x})| \le \beta_1 \beta_2 = 100
$$

The table below compares the derivative behavior and framework support of both approaches:

| Dimension | Hard-Clamped SwiGLU (Hard Clamp) | Kimi K3 SiTU-GLU (Smooth Softcap) |
| :--- | :--- | :--- |
| Gate / Up Formula | $\mathrm{SiLU}(\min(g, c)) \odot \mathrm{clip}(u, -c, c)$ | $[\beta_1 \tanh(g/\beta_1)\sigma(g)] \odot [\beta_2 \tanh(u/\beta_2)]$ |
| Near-Origin Behavior (Normal Regime) | Identical to vanilla SwiGLU | $\beta \tanh(x/\beta) = x - \frac{x^3}{3\beta^2} + \mathcal{O}(x^5)$; first-order identical to SwiGLU |
| Differentiability in Saturated Regime | Non-differentiable corners at $\pm c$; gradient is identically $0$ past threshold | Everywhere $C^\infty$ smooth; $\frac{\mathrm{d}}{\mathrm{d}x}[\beta\tanh(x/\beta)] = \operatorname{sech}^2(x/\beta) > 0$, retaining non-zero restoring gradient |
| Output Magnitude Bound | $|\mathbf{o}| \le c \cdot \mathrm{SiLU}(c) \approx c^2$ ($\approx 100$ at $c=10$) | Strictly bounded by $\beta_1 \beta_2$ ($100$ for $\beta_1=4, \beta_2=25$); tighter gate cap curbs multiplicative blow-up earlier |
| Megatron-LM (`2906deb`) Support | `activation_func_clamp_value` (`clamped_swiglu`) | `activation_func_tanh_clamp_scale` + `activation_func_tanh_clamp_scale_linear` (`situ_glu` in `megatron/core/activations.py`) |

> [!WARNING] Applicability Boundaries of Activation Clamping and Soft-Capping
> 1. **Mutually exclusive and gated-FFN only**: Megatron-LM (`2906deb`) forbids enabling `activation_func_clamp_value` and `activation_func_tanh_clamp_scale` simultaneously. Non-gated activations such as Squared-ReLU have no `gate`/`up` split and do not use these dual-branch bounds.
> 2. **Applies to expert MLP activations, never router scores**: Some frameworks forward this option to the shared expert MLP as well, but router logits and routing probabilities $p_i$ must never be clamped here.

### 3.2 Post-Combine RMSNorm (Normalized LatentMoE): Bounding Up-Projection Input Scale

In the latent space, each of the $K'$ selected experts produces an $\ell$-dimensional vector. After `All-to-All` Combine returns outputs to the originating rank, the routing-weighted sum forms $\mathbf{u} = \sum_{i \in \mathcal{T}_{K'}} p'_i E_i(\mathbf{z}) \in \mathbb{R}^{\ell}$.

Unlike standard MoE, Latent MoE places a token-shared up-projection $\mathbf{W}_{\uparrow} \in \mathbb{R}^{d \times \ell}$ between the combined expert output and the residual stream. As $K'$ grows and routing weight distributions fluctuate across tokens, the root-mean-square magnitude of $\mathbf{u}$ drifts across training steps and layers. Multiplying an unnormalized $\mathbf{u}$ directly by $\mathbf{W}_{\uparrow}$ injects narrow-bottleneck variance directly into the full-width residual stream on the forward pass and amplifies gradient oscillations across the bottleneck pair $\mathbf{W}_{\uparrow}$ and $\mathbf{W}_{\downarrow}$ on the backward pass.

Inserting an $\ell$-dimensional `RMSNorm` immediately after EP Combine and before $\mathbf{W}_{\uparrow}$ anchors the up-projection input to a stable scale:

$$
\mathrm{RMSNorm}_{\ell}(\mathbf{u};\, \varepsilon) = \frac{\mathbf{u}}{\sqrt{\frac{1}{\ell}\sum_{j=1}^{\ell} u_{j}^{2} + \varepsilon}} \odot \boldsymbol{\gamma}, \qquad \mathbf{y}_{\mathrm{routed}} = \mathbf{W}_{\uparrow} \cdot \mathrm{RMSNorm}_{\ell}(\mathbf{u};\, \varepsilon)
$$

where $\boldsymbol{\gamma} \in \mathbb{R}^{\ell}$ is a learnable scale vector initialized to ones. Ablations at 2.8T scale in Kimi K3 (`arXiv:2607.24653` §2.3.1) confirm that this negligible-overhead `RMSNorm` substantially reduces scale sensitivity before the routed branch merges with the full-width shared branch and consistently improves both validation loss and downstream benchmarks—directly motivating `moe_use_norm_before_up_proj` in Megatron-Core.

Three implementation constraints apply:

1. **Exact placement**: It must sit after `combine_postprocess` (once all routed expert outputs are weighted and summed) and before `up_proj` ($\mathbf{W}_{\uparrow}$). It does not touch router inputs and does not replace the Transformer block's Pre-Norm.
2. **Dimension $\ell$, not $d$**: It adds only $\ell$ scalar parameters and zero cross-GPU communication.
3. **Strict precondition**: It applies only when Latent MoE is enabled ($0 < \ell < d$); it should not be turned on independently without a latent projection.

### 3.3 Quantile Balancing (QB): One-Step Quantile Load Balancing at ~1,000 Experts

Traditional auxiliary load-balancing losses inject gradients unrelated to language modeling into the router. DeepSeek-V3's auxiliary-loss-free routing decouples expert selection from gating weights using a separate bias vector $\mathbf{b}$ (`arXiv:2607.24653` Eq. 13):

$$
\mathbf{s}_i = \sigma(\mathbf{W}_r \mathbf{x}_i), \qquad \mathcal{T}_i = \operatorname{argtop}_k(\mathbf{s}_i + \mathbf{b}), \qquad p_{i,j} = \frac{s_{i,j}}{\sum_{r \in \mathcal{T}_i} s_{i,r}},\quad j \in \mathcal{T}_i
$$

The bias $\mathbf{b}$ affects only which experts enter top-$k$, never the mixing weights $p_{i,j}$ or router gradients. However, the original aux-loss-free rule updates biases via a fixed-step heuristic $b_j^{(t+1)} = b_j^{(t)} + \gamma \operatorname{sign}(\bar{\ell} - \ell_j^{(t)})$: too small a $\gamma$ corrects skew slowly, while too large a $\gamma$ causes load oscillation. At $N' = 896$ routed experts per layer, this trade-off becomes hard to tune.

Kimi K3 proposes **Quantile Balancing (QB, `arXiv:2607.24653` §2.3.3)**, solving analytically for the next step's bias from a single forward pass with no step-size hyperparameter $\gamma$:

1. **Read per-token admission cutoffs from Top-$(k+1)$**: Let a global batch contain $m$ tokens and $n$ routed experts, giving a target load of $q = mk / n$ tokens per expert. During the forward pass, run Top-$(k+1)$ on the biased scores $\mathbf{s}_i + \mathbf{b}^{(t)}$: the top $k$ experts serve as the actual routing assignment, while the $(k+1)$-th score defines token $i$'s admission cutoff $\alpha_i^{(t)}$—any expert must strictly exceed $\alpha_i^{(t)}$ to enter token $i$'s top-$k$. This avoids computing a separate token-side quantile.
2. **Solve for next-step bias in one step via the $(1 - k/n)$ margin quantile**: Holding the cutoffs $\alpha_i^{(t)}$ fixed, a candidate bias $\widehat{b}_j^{(t+1)}$ assigns expert $j$ the following token count:
   $$
   \sum_{i=1}^{m} \mathbf{1}\!\left[s_{i,j} + \widehat{b}_j^{(t+1)} > \alpha_i^{(t)}\right] = \sum_{i=1}^{m} \mathbf{1}\!\left[s_{i,j} - \alpha_i^{(t)} > -\widehat{b}_j^{(t+1)}\right]
   $$
   To make this count equal the target load $q$ (fraction $q / m = k / n$ of tokens), set $-\widehat{b}_j^{(t+1)}$ equal to the $(1 - k/n)$ quantile of expert $j$'s margin relative to the cutoffs, $\mathbf{s}_{:,j} - \boldsymbol{\alpha}^{(t)}$. Subtracting the common mean across experts (a uniform shift does not alter top-$k$ order) gives the QB update (`arXiv:2607.24653` Eq. 14):
   $$
   \widehat{b}_j^{(t+1)} \leftarrow -\operatorname{quantile}_{1 - k/n}\!\left(\mathbf{s}_{:,j} - \boldsymbol{\alpha}^{(t)}\right), \qquad \mathbf{b}^{(t+1)} \leftarrow \widehat{\mathbf{b}}^{(t+1)} - \operatorname{mean}\!\left(\widehat{\mathbf{b}}^{(t+1)}\right)\mathbf{1}
   $$
   Note the **minus sign**: an overloaded expert has a positive margin quantile, so $-\operatorname{quantile}$ yields a negative bias that sheds load; an underloaded expert has a negative margin quantile, producing a positive bias that pulls it back toward target load.
3. **Causality and inference freezing**: To preserve training causality, $\mathbf{b}^{(t+1)}$ computed on step $t$ takes effect only on **step $t+1$**—the current batch never routes using biases derived from itself. At inference, the final biases are frozen.
4. **Distributed implementation via additive histograms**: In large-scale pre-training, millions of margins are spread across DP/EP ranks and gradient-accumulation micro-batches, making an exact global gather prohibitively expensive. Kimi K3 maintains a local per-expert margin histogram with a few hundred bins on each rank and runs **a single `all-reduce` sum over bin counts** per step. Because histogram counts are strictly additive regardless of data sharding, the summed histogram directly yields the global $(1 - k/n)$ quantile up to bin-width precision at minimal communication cost.

## 4. Upstream Open-Source Support Verification (Megatron-LM)

Checking `NVIDIA/Megatron-LM` main commit `2906deb` (2026-12-11) confirms native support not only for NVIDIA LatentMoE and hard-clamped SwiGLU, but also for Kimi K3's `SiTU-GLU` and `Normalized LatentMoE` in both Megatron-Core and Bridge models. Exact source anchors are listed below:

| Mechanism / Option | Megatron-LM (`2906deb`) Config or Module | Key Implementation Details |
| :--- | :--- | :--- |
| Latent dim $\ell$ | `TransformerConfig.moe_latent_size` | Default `None`; when set, only routed experts use latent width (`use_latent_size = (moe_latent_size is not None) and is_expert` in `mlp.py`), keeping shared experts at width $d$ |
| Shared down/up proj $\mathbf{W}_{\downarrow}, \mathbf{W}_{\uparrow}$ | `MoELayer.fc1_latent_proj` / `fc2_latent_proj` (`moe_layer.py`) | Linear layers with `parallel_mode="duplicated"`; `fc1_latent_proj` runs after `route()` and before `dispatch_preprocess()`; `fc2_latent_proj` runs after `combine_postprocess()` |
| Post-combine latent norm | `moe_use_norm_before_up_proj` → `MoELayer.fc2_norm`; `KimiK3MoELayer.routed_expert_norm` | Core constructs an $\ell$-dim `TENorm` between `combine_postprocess` and `fc2_latent_proj` when `moe_latent_size` is set; `KimiK3MoELayer` (`megatron/bridge/models/kimi/kimi_k3/modeling/layers.py`) places `KimiRMSNorm` at the same point |
| Hard-clamped SwiGLU | `TransformerConfig.activation_func_clamp_value` → `clamped_swiglu` (`fused_bias_swiglu.py`) | Runs `gate.clamp(max=c)` and `up.clamp(min=-c, max=c)` in FP32; enforces finite positive value, MoE-only, and `glu_linear_offset == 0.0` |
| Kimi K3 SiTU-GLU | `activation_func_tanh_clamp_scale` / `activation_func_tanh_clamp_scale_linear` → `situ_glu` (`activations.py`) | Native `s * tanh(x / s) * sigmoid(x)` with decoupled linear soft-cap matching Kimi K3's $\beta_1, \beta_2$; mutually exclusive with hard clamping |
| Router bias & FLOPs estimator | `moe_router_enable_expert_bias`, `moe_flops(...)` (`moe_layer.py`) | Kimi K3 Bridge sets `moe_router_bias_update_rate=0.0` (supporting external/QB updates and frozen inference bias); `moe_flops` accounts for latent routed width plus `4 * tokens * hidden_size * moe_latent_size` |
| Shared-expert overlap boundary | `MoELayer.preprocess` (`moe_layer.py`) | `moe_shared_expert_overlap` is not yet supported during training when `moe_latent_size` is set (raises `AssertionError`); at inference, only the NVLS dispatcher launches the shared expert early on full-width `hidden_states` via a side stream |

Before launching Latent MoE training in any framework, run this four-point sanity check at initialization and early steps:

1. **Verify routed expert weight shapes**: Confirm each routed expert has `fc1` of shape `(2m, l)` and `fc2` of shape `(l, m)`, not `(2m, d)` and `(d, m)`.
2. **Verify latent projections and normalization**: Confirm `down_proj` ($d \to \ell$), `up_proj` ($\ell \to d$), and the $\ell$-dimensional post-combine `RMSNorm` are attached.
3. **Verify router and shared-expert width**: Confirm `router.in_features == d` and shared experts remain at width $d$, ensuring neither routing scores nor the shared residual path were compressed by mistake.
4. **Monitor activation extrema, post-combine RMS, and load balance**: Over the first few steps, log activation extrema ($\max(\tilde{\mathbf{g}}) \le c, \max(|\tilde{\mathbf{u}}|) \le c$ for hard clamping; $|\mathbf{o}| \le \beta_1 \beta_2$ for SiTU-GLU), check that `combine_norm` output RMS stays near $1.0$, and monitor `max_load / mean_load` after QB updates.

## 5. Minimal Verifiable PyTorch Reference Implementation and Unit Tests

The standalone reference implementation below packages `clamped_swiglu`, `situ_glu`, `quantile_balancing_step` (supporting both exact quantiles and distributed additive histogram estimation), `StandardMoELayer`, and `LatentMoELayer`, allowing single-machine verification of tensor shapes, parameter and communication ratios, and all three stability mechanisms:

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

The accompanying unit tests verify input/output shapes, parameter formulas, `All-to-All` transfer ratios across all three scaling modes, bounds and saturated-regime derivatives for hard clamping vs. `SiTU-GLU` (zero slope past the hard clamp vs. strictly positive slope for `SiTU-GLU`), post-combine `RMSNorm` scale, and Quantile Balancing convergence under severe routing skew (reviving zero-load experts in 1 step, bringing peak imbalance below $1.2\times$ within 2 steps, and checking agreement between histogram and exact quantiles):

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
