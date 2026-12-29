---
title: "Muon Optimizer Theory and Distributed Design: Spectral Orthogonalization, Training-Stage Boundaries, and Full-Matrix Communication"
subtitle: "Matrix spectral-norm steepest descent, Newton-Schulz and Polar Express approximations, pre-training scaling and stability controls, low-SNR RL boundaries, and TP/DP/ZeRO communication"
keywords: ["Muon", "Newton-Schulz", "Distributed Optimizer", "Megatron", "TorchTitan"]
summary: "Muon models 2D hidden-layer weight updates as steepest descent under a spectral norm constraint and approximates the matrix sign function msign via low-precision Newton-Schulz or Polar Express iterations. This article derives the math and examines pre-training scaling, stability controls, tail noise amplification in low-SNR RL, and TP/DP/ZeRO communication designs."
sourceUpdated: "2026-12-29"
---

AdamW has long been the default optimizer for large language model pre-training. It treats every parameter entry as an independent scalar and scales each coordinate via first and second moments. That element-wise view ignores the 2D linear-operator structure of Transformer hidden weights and ties step scales to model width and aspect ratio.

Muon (MomentUm Orthogonalized by Newton-Schulz) targets 2D hidden-layer weight matrices. After computing Nesterov momentum, Muon applies approximate orthogonalization—the matrix sign function $\operatorname{msign}$—to the update matrix. Moonshot AI used Muon in Moonlight (16B total / 3B active MoE) and trillion-parameter Kimi K2. Both PyTorch TorchTitan and NVIDIA Megatron-LM also ship distributed implementations on mainline.

This article covers Muon's math, low-precision polynomial iterations, pre-training scaling, stability controls, RL regime boundaries, and TP/DP/ZeRO communication. Section 6 adds a runnable NumPy verification script. For the three-layer abstraction, double-buffered overlap, and call chain of `FlexShard` and `DistMuon` under PyTorch FSDP2, see [Decoupling FSDP2 Sharding and Matrix Orthogonalization with DistMuon and FlexShard](/post/torchtitan-fsdp2-distmuon-flexshard). All open-source references below match upstream mainline commits: `KellerJordan/Muon` (`f98f1cacc0`), `MoonshotAI/Moonlight` (`c2ad5b20c6`), `NVIDIA/Megatron-LM` (`9c48e9786a`, 2026-12-15), and `pytorch/torchtitan` (`dc6e0d7810`, 2026-12-15).

## 1. Why a Matrix-Level Optimizer: Spectral Steepest Descent and `msign`

### 1.1 A Unified Norm-Constrained View of First-Order Optimizers

Following Bernstein & Newhouse (2024) and Jianlin Su, each first-order optimizer step minimizes a linear loss approximation inside a chosen norm ball:

$$
\Delta \mathbf{W}^* = \arg\min_{\|\Delta \mathbf{W}\| \le \eta} \left\langle \mathbf{M}_t,\, \Delta \mathbf{W} \right\rangle_F
$$

Here $\mathbf{M}_t \in \mathbb{R}^{m \times n}$ is the current gradient momentum and $\langle \mathbf{A}, \mathbf{B} \rangle_F = \operatorname{tr}(\mathbf{A}^\top \mathbf{B})$ is the Frobenius inner product. The norm $\|\cdot\|$ on the constraint set fixes the update direction:

| Optimizer Family | Constraint Norm $\|\Delta \mathbf{W}\|$ | Optimal Update Direction $\Delta \mathbf{W}^* / (-\eta)$ | Geometric Meaning and Limitations |
| :--- | :--- | :--- | :--- |
| **Normalized SGD / SGDM** | Frobenius norm $\|\Delta \mathbf{W}\|_F$ | $\mathbf{M}_t / \|\mathbf{M}_t\|_F$ | Caps only the sum of squared entries. Singular directions update unevenly in proportion to raw gradient magnitudes |
| **SignSGD / AdamW** | Element-wise infinity norm $\|\Delta \mathbf{W}\|_\infty = \max_{i,j} |\Delta W_{ij}|$ | $\operatorname{sign}(\mathbf{M}_t)$ (AdamW adds per-coordinate variance normalization) | Splits a matrix into $mn$ independent scalars. Fixing $\|\Delta \mathbf{W}\|_\infty$ does not directly bound output perturbations of a hidden linear map |
| **Muon** | Matrix spectral norm (induced $L_2$ operator norm) $\|\Delta \mathbf{W}\|_2 = \sigma_{\max}(\Delta \mathbf{W})$ | $\operatorname{msign}(\mathbf{M}_t) = \mathbf{U}\mathbf{V}^\top$ | Directly bounds worst-case output perturbation $\|\Delta \mathbf{y}\|_2 \le \|\Delta \mathbf{W}\|_2 \|\mathbf{x}\|_2$ for $\mathbf{y} = \mathbf{W}\mathbf{x}$ |

For a hidden linear projection $\mathbf{y} = \mathbf{W}\mathbf{x}$, RMSNorm or LayerNorm keeps inputs $\mathbf{x}$ and outputs $\mathbf{y}$ near Euclidean spheres. A weight change $\Delta \mathbf{W}$ shifts outputs by:

$$
\|\Delta \mathbf{y}\|_2 = \|\Delta \mathbf{W}\,\mathbf{x}\|_2 \le \|\Delta \mathbf{W}\|_2 \cdot \|\mathbf{x}\|_2
$$

Equality holds when $\mathbf{x}$ aligns with the top right singular vector of $\Delta \mathbf{W}$. The tightest bound on per-step feature perturbation is therefore the spectral norm $\|\Delta \mathbf{W}\|_2$, not the element-wise $L_\infty$ or Frobenius norm.

### 1.2 Deriving $\operatorname{msign}(\mathbf{M}_t)$ from Spectral Steepest Descent

Let the reduced SVD of the momentum matrix $\mathbf{M}_t \in \mathbb{R}^{m \times n}$ be $\mathbf{M}_t = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^\top$. Here $\mathbf{U} \in \mathbb{R}^{m \times r}$ and $\mathbf{V} \in \mathbb{R}^{n \times r}$ have orthonormal columns, and $\mathbf{\Sigma} = \operatorname{diag}(\sigma_1, \dots, \sigma_r)$ with $\sigma_1 \ge \dots \ge \sigma_r > 0$.

Substitute $\mathbf{M}_t = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^\top$ into the inner product and use cyclic invariance of the trace:

$$
\left\langle \mathbf{M}_t,\, \Delta \mathbf{W} \right\rangle_F = \operatorname{tr}\!\left(\mathbf{V}\mathbf{\Sigma}\mathbf{U}^\top \Delta \mathbf{W}\right) = \operatorname{tr}\!\left(\mathbf{\Sigma}\, \mathbf{U}^\top \Delta \mathbf{W} \mathbf{V}\right) = \sum_{i=1}^{r} \sigma_i \left(\mathbf{U}^\top \Delta \mathbf{W} \mathbf{V}\right)_{ii}
$$

Because $\mathbf{U}$ and $\mathbf{V}$ have orthonormal columns, any matrix $\Delta \mathbf{W}$ with $\|\Delta \mathbf{W}\|_2 \le \eta$ satisfies $\|\mathbf{U}^\top \Delta \mathbf{W} \mathbf{V}\|_2 \le \|\Delta \mathbf{W}\|_2 \le \eta$. Every diagonal entry then satisfies $\left|(\mathbf{U}^\top \Delta \mathbf{W} \mathbf{V})_{ii}\right| \le \eta$. This gives the lower bound below, since the dual of the spectral norm is the nuclear norm $\|\mathbf{M}_t\|_* = \sum_{i=1}^r \sigma_i$:

$$
\left\langle \mathbf{M}_t,\, \Delta \mathbf{W} \right\rangle_F \ge -\eta \sum_{i=1}^{r} \sigma_i = -\eta \|\mathbf{M}_t\|_*
$$

Equality holds if and only if $(\mathbf{U}^\top \Delta \mathbf{W} \mathbf{V})_{ii} = -\eta$ for all $i = 1, \dots, r$. Among all solutions meeting this condition and $\|\Delta \mathbf{W}\|_2 \le \eta$, the minimum Frobenius-norm solution is:

$$
\Delta \mathbf{W}^* = -\eta\, \mathbf{U}\mathbf{V}^\top = -\eta\, \operatorname{msign}(\mathbf{M}_t)
$$

The matrix sign function (polar factor) has three equivalent forms:

$$
\operatorname{msign}(\mathbf{M}) = \mathbf{U}\mathbf{V}^\top = \left(\mathbf{M}\mathbf{M}^\top\right)^{-1/2} \mathbf{M} = \mathbf{M}\left(\mathbf{M}^\top \mathbf{M}\right)^{-1/2}
$$

Geometrically, $\operatorname{msign}(\mathbf{M})$ is also the nearest semi-orthogonal matrix to $\mathbf{M}$ under the Frobenius norm:

$$
\operatorname{msign}(\mathbf{M}) = \arg\min_{\mathbf{O}^\top \mathbf{O} = \mathbf{I} \;\text{or}\; \mathbf{O}\mathbf{O}^\top = \mathbf{I}} \|\mathbf{O} - \mathbf{M}\|_F
$$

It sets every nonzero singular value of $\mathbf{M}$ to $1$ while keeping the singular subspaces $(\mathbf{U}, \mathbf{V})$ unchanged.

### 1.3 Connection to Shampoo and the Geometry of Flattening Singular Values

Muon links directly to the second-order preconditioner Shampoo (Gupta et al., 2018). Shampoo tracks running gradient outer-product sums $\mathbf{L}_t = \sum_{s \le t} \mathbf{G}_s \mathbf{G}_s^\top$ and $\mathbf{R}_t = \sum_{s \le t} \mathbf{G}_s^\top \mathbf{G}_s$, and steps along $\mathbf{L}_t^{-1/4} \mathbf{G}_t \mathbf{R}_t^{-1/4}$.

Drop historical accumulation and form instantaneous preconditioners $\mathbf{L} = \mathbf{M}_t \mathbf{M}_t^\top$ and $\mathbf{R} = \mathbf{M}_t^\top \mathbf{M}_t$ from $\mathbf{M}_t = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^\top$. Substituting them into Shampoo yields:

$$
\left(\mathbf{M}_t \mathbf{M}_t^\top\right)^{-1/4} \mathbf{M}_t \left(\mathbf{M}_t^\top \mathbf{M}_t\right)^{-1/4}
= \left(\mathbf{U}\mathbf{\Sigma}^{-1/2}\mathbf{U}^\top\right)\left(\mathbf{U}\mathbf{\Sigma}\mathbf{V}^\top\right)\left(\mathbf{V}\mathbf{\Sigma}^{-1/2}\mathbf{V}^\top\right)
= \mathbf{U}\mathbf{V}^\top
= \operatorname{msign}(\mathbf{M}_t)
$$

Muon therefore equals memoryless, instantaneous Shampoo applied to Nesterov momentum. It removes the memory and compute cost of storing and inverting $m \times m$ and $n \times n$ preconditioners.

In Transformer training, hidden-layer gradients and momenta are often nearly low-rank. A few top singular directions carry most energy while long-tail directions remain small. SGD and AdamW step mainly along those top directions, whereas $\operatorname{msign}$ equalizes all active singular values and amplifies orthogonal tail updates. Moonlight (arXiv:2502.16982 §3.4) measures this effect via normalized singular value entropy (SVD Entropy):

$$
H(\sigma) = -\frac{1}{\log n} \sum_{i=1}^{n} \frac{\sigma_i^2}{\sum_{j=1}^n \sigma_j^2} \log \frac{\sigma_i^2}{\sum_{j=1}^n \sigma_j^2}
$$

At the 1.2T-token checkpoint, over $90\%$ of Moonlight's weight matrices had higher SVD entropy under Muon than under a matched AdamW baseline. The gap was widest on MoE router gating matrices, confirming that Muon updates weights across more singular directions.

## 2. Low-Precision Numerical Computation of `msign`: Newton-Schulz and Polar Express

Running exact SVD on every weight matrix each step costs $O(mn\min(m, n))$ and maps poorly to GPU Tensor Cores. Polar Express benchmarks report that calling `torch.linalg.svd` roughly doubles per-step wall-clock time. Muon works at pre-training scale because a few low-precision (BF16) GEMMs approximate $\operatorname{msign}(\mathbf{M}_t)$ well enough.

### 2.1 Quintic Odd Polynomial Iteration, Frobenius Prescaling, and Wide-Matrix Transposition

Apply an odd real polynomial $p(x) = a x + b x^3 + c x^5$ to $\mathbf{X} = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^\top$, with Gram matrix $\mathbf{A} = \mathbf{X}\mathbf{X}^\top = \mathbf{U}\mathbf{\Sigma}^2\mathbf{U}^\top$:

$$
p(\mathbf{X}) = a \mathbf{X} + b \left(\mathbf{X}\mathbf{X}^\top\right)\mathbf{X} + c \left(\mathbf{X}\mathbf{X}^\top\right)^2 \mathbf{X} = \mathbf{U}\, p(\mathbf{\Sigma})\, \mathbf{V}^\top
$$

Odd polynomials preserve $(\mathbf{U}, \mathbf{V})$ exactly and map each singular value independently via $\sigma_{k+1} = p_k(\sigma_k)$. If a sequence $p_1, \dots, p_T$ composes to $p_T \circ \dots \circ p_1(x) \approx 1$ on $[\ell, 1]$, GEMMs alone achieve approximate orthogonalization.

Implementations apply two fixed pre-transforms before iterating.

First, transpose tall matrices into wide matrices. For $\mathbf{G} \in \mathbb{R}^{m \times n}$, if $m > n$, transpose to $\mathbf{X} \in \mathbb{R}^{s \times l}$ with $s = \min(m, n)$ and $l = \max(m, n)$. This keeps the Gram matrix $\mathbf{A}_k = \mathbf{X}_k \mathbf{X}_k^\top$ at the smaller size $s \times s$ instead of $l \times l$. Transpose back after the loop finishes.

Second, prescale by the Frobenius norm. Set $\mathbf{X}_0 = \mathbf{X} / (\|\mathbf{X}\|_F + \varepsilon)$, where Keller Jordan and Moonlight use $\varepsilon = 10^{-7}$. Because $\sigma_{\max}(\mathbf{X}) \le \|\mathbf{X}\|_F$ for every matrix, this step puts all initial singular values inside $(0, 1]$ without power iterations for $\sigma_{\max}$.

Next, run $T$ quintic steps (typically $T = 5$) entirely in `bfloat16`:

$$
\mathbf{A}_k = \mathbf{X}_k \mathbf{X}_k^\top, \qquad \mathbf{B}_k = b_k \mathbf{A}_k + c_k \mathbf{A}_k^2, \qquad \mathbf{X}_{k+1} = a_k \mathbf{X}_k + \mathbf{B}_k \mathbf{X}_k
$$

### 2.2 Evolution of Polynomial Coefficients: Classical Padé, Keller Jordan, and Polar Express

Under a fixed $T = 5$ budget, four coefficient schemes $(a_k, b_k, c_k)$ have moved from local high-order convergence to global minimax optimality.

The first scheme is classical quintic Padé / Newton-Schulz. It uses fixed coefficients $(a, b, c) = (\frac{15}{8}, -\frac{10}{8}, \frac{3}{8}) = (1.875, -1.25, 0.375)$, giving $p(1)=1$ and $p'(1)=p''(1)=0$. It converges cubically near $x = 1$, but its origin slope is only $1.875$. After Frobenius prescaling, small singular values near $10^{-3}\text{--}10^{-2}$ barely grow in 5 steps.

The second scheme is Keller Jordan's fixed quintic set. `KellerJordan/Muon` (`f98f1cacc0`) uses fixed $(a, b, c) = (3.4445, -4.7750, 2.0315)$. It trades exact convergence at $x = 1$ for an origin slope of $3.4445$ so 5 steps lift small singular values faster. Outputs oscillate slightly in roughly $[0.68, 1.15]$, which the repo notes does not hurt training quality.

The third scheme uses per-step tuned coefficients (`modded-nanogpt` and numerical search). Earlier steps use steeper origin slopes (such as $a_1 = 4.0848$) to raise tail singular values quickly. The last two steps narrow the slope ($a_4 = 2.8769, a_5 = 2.8366$) to flatten oscillations. Jianlin Su analyzed per-step parameterization and numerical search in his May 2025 blog post on Newton-Schulz iterations for `msign` (Part 1, `spaces.ac.cn/archives/10922`).

The fourth scheme is Polar Express (per-step minimax optimal polynomials, arXiv:2505.16932). Amsel et al. proved that for $\min_{p_1,\dots,p_T} \max_{x \in [\ell, 1]} |1 - (p_T \circ \dots \circ p_1)(x)|$, **greedily picking the single-step minimax odd polynomial at each step is globally optimal**. Each step solves offline in FP64 via the equioscillation theorem and the Remez algorithm. Jianlin Su also derived this result in Part 2 of his series.

Polar Express also fixes two finite-precision `bfloat16` failure modes.

First is upper-bound rounding overflow (Safety Factor). BF16 machine epsilon is $\epsilon_{\text{mach}} = 2^{-8} \approx 3.91 \times 10^{-3}$. Rounding can push a singular value slightly past the current upper bound $u_t$, where the quintic polynomial diverges. Polar Express replaces all polynomials except the last with $p_t(\cdot / 1.01)$ and multiplies the initial prescaling denominator by $1.01$ for a $1\%$ margin.

Second is precision loss from non-monotonic oscillation (Cushion). When $\ell_t \ll u_t$, pure minimax polynomials oscillate sharply inside the interval and can push large singular values near $0$ or flip their sign. During offline solving, Polar Express cushions the lower bound with $\max(\ell_t, c_{\text{cushion}} u_t)$ to damp early undershoot. The paper pseudocode illustrates $u_t / 10$, while the official implementation sets $c_{\text{cushion}} \approx 0.02407$ and $\ell_1 = 10^{-3}$.

The table below compares all four 5-step sets using the Section 6 verification script. The scalar check covers $[10^{-3}, 0.99]$, matching tail scales after Frobenius prescaling. The matrix check uses an ill-conditioned $64 \times 64$ matrix with geometrically spaced singular values in $[10^{-3}, 1]$ ($\kappa = 10^3$):

| Method | 5-Step Quintic Coefficients $(a_k, b_k, c_k)$ | Max Error on $[10^{-3}, 0.99]$ $\max\|1 - p_5(x)\|$ | Tail Lift $p_5(10^{-3})$ | $64\times 64$ Matrix ($\kappa=10^3$) BF16 Singular Range / Median | Relative Frobenius Error (FP32 / BF16) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Classical Quintic NS** | Fixed $(1.875, -1.25, 0.375)$ × 5 | $0.9768$ | $0.0232$ | $[0.010, 1.001]$ / $0.316$ | $0.676$ / $0.676$ |
| **Keller Jordan** | Fixed $(3.4445, -4.7750, 2.0315)$ × 5 | $0.5295$ | $0.4705$ | $[0.177, 1.201]$ / $0.844$ | $0.312$ / $0.317$ |
| **Modded-NanoGPT** | $(4.0848,-6.8946,2.9270) \to \dots \to (2.8366,-3.0525,1.2012)$ | $0.5250$ | $0.4750$ | $[0.197, 1.146]$ / $0.991$ | $0.269$ / $0.276$ |
| **Polar Express** | Offline Remez per step ($a_1 \approx 8.29 \to a_5 \approx 2.30$, with $1.01$ safety factor) | **$0.1537$** | **$0.8463$** | **$[0.366, 1.127]$ / $0.986$** | **$0.167$ / $0.185$** |

At the same 5-step compute cost, Modded-NanoGPT keeps max error to $0.0318$ on $[0.01, 0.99]$, yet drops back to $0.475$ at $10^{-3}$. Polar Express balances error across $[10^{-3}, 0.99]$, cutting max deviation to $0.1537$. On the ill-conditioned matrix, its BF16 relative Frobenius error drops from Keller Jordan's $0.317$ to $0.185$, only $+0.018$ above FP32. Polar Express ablations also confirm that in LLM pre-training, increasing steps from $5\text{--}6$ to $30$ or exact SVD gives no extra validation loss gain.

![End-to-end Muon update pipeline and comparison of singular-value spectral mapping curves for three 5-step quintic polynomials](./assets/muon-msign-spectral-pipeline.svg)

### 2.3 FLOPs Accounting and SYRK Kernel Acceleration

Consider one linear weight of shape $m \times n$, with $s = \min(m, n)$ and $l = \max(m, n)$. Each quintic step runs three GEMMs: $\mathbf{A} = \mathbf{X}\mathbf{X}^\top$ ($2 s^2 l$ FLOPs), $\mathbf{A}^2$ ($2 s^3$ FLOPs), and $\mathbf{B}\mathbf{X}$ ($2 s^2 l$ FLOPs), totaling $2(2 s^2 l + s^3)$ FLOPs. Over $T$ steps:

$$
\text{FLOPs}_{\text{NS}} = 2 T s^2 (2l + s) \le 6 T s^2 l
$$

Over a global batch of $B_{\text{tok}}$ tokens, one forward-plus-backward pass for that layer takes $\text{FLOPs}_{\text{fwd+bwd}} = 6 B_{\text{tok}} s l$. Their ratio obeys:

$$
\frac{\text{FLOPs}_{\text{NS}}}{\text{FLOPs}_{\text{fwd+bwd}}} = \frac{2 T s^2 (2l + s)}{6 B_{\text{tok}} s l} \le \frac{T \cdot s}{B_{\text{tok}}}
$$

Typical LLM pre-training sizes show the scale of this overhead. At a medium batch ($s = 4096, B_{\text{tok}} = 4 \times 10^6, T = 5$), extra FLOPs stay at or below $\frac{5 \times 4096}{4 \times 10^6} \approx 0.51\%$. At a very large batch (such as Kimi K2 with $s = 7168, B_{\text{tok}} = 67 \times 10^6, T = 5$), extra FLOPs drop to $\approx 0.05\%$.

In addition, both $\mathbf{X}\mathbf{X}^\top$ and $\mathbf{A}^2$ output symmetric matrices. NVIDIA's `emerging_optimizers` library (wired into `NVIDIA/Megatron-LM` `9c48e9786a` via `--muon-use-syrk`) supplies a Triton symmetric rank-$k$ kernel (SYRK / `batched_tsyrk_ex`). It computes one triangle and mirrors it back, halving Gram FLOPs and cutting per-step compute from $2(2s^2 l + s^3)$ to $3 s^2 l + s^3$.

## 3. Scaling Details and Stability Control for Large-Scale LLM Pre-Training

Keller Jordan's original Muon worked well on small NanoGPT runs. Moonshot AI's studies in Moonlight (arXiv:2502.16982) and Kimi K2 (arXiv:2507.20534) showed that trillion-scale pre-training requires four extra mechanisms.

### 3.1 Match RMS Shape Scaling: Why Multiply by $0.2\sqrt{\max(A, B)}$

For any $A \times B$ matrix of rank $r \le \min(A, B)$, the exact polar factor $\mathbf{O} = \mathbf{U}_{[:,:r]}\mathbf{V}_{[:,:r]}^\top$ has squared Frobenius norm:

$$
\|\mathbf{O}\|_F^2 = \operatorname{tr}\!\left(\mathbf{O}^\top \mathbf{O}\right) = \operatorname{tr}\!\left(\mathbf{V}_{[:,:r]} \mathbf{U}_{[:,:r]}^\top \mathbf{U}_{[:,:r]} \mathbf{V}_{[:,:r]}^\top\right) = \operatorname{tr}(\mathbf{I}_r) = r
$$

Its element-wise root-mean-square (Update RMS) is therefore exact (Moonlight Appendix A, Lemma 1):

$$
\operatorname{RMS}(\mathbf{O}) = \sqrt{\frac{\|\mathbf{O}\|_F^2}{AB}} = \sqrt{\frac{r}{AB}}
$$

In nearly all training steps, momentum has full rank ($r = \min(A, B)$), so this simplifies to:

$$
\operatorname{RMS}(\mathbf{O}) = \sqrt{\frac{\min(A, B)}{AB}} = \frac{1}{\sqrt{\max(A, B)}}
$$

This creates a cross-shape imbalance. AdamW's empirical update RMS stays near $0.2\text{--}0.4$ across matrix sizes, whereas raw $\operatorname{msign}$ decays as $1/\sqrt{\max(A, B)}$. As a result:

- Wide FFN matrices (such as $[H, 4H]$) receive half the update RMS of square attention projections $[H, H]$, slowing learning.
- Narrow projections (such as split GQA/MLA KV heads) receive oversized updates and oscillate more easily.

To keep update RMS uniform across matrix shapes and reuse AdamW learning-rate and weight-decay schedules, Moonlight introduced **Match RMS scaling** (`match_rms_adamw`):

$$
\mathbf{W}_t = \mathbf{W}_{t-1} - \eta_t \left(0.2 \sqrt{\max(A, B)}\, \mathbf{O}_t + \lambda \mathbf{W}_{t-1}\right)
$$

Multiplying by $0.2\sqrt{\max(A, B)}$ anchors effective update RMS near $0.2$ for square, wide, and tall shapes alike. Major frameworks expose three scaling formulas:

| Scaling Mode | Factor $\eta_{\text{adj}} / \eta$ | Theoretical Motivation and Use Case |
| :--- | :--- | :--- |
| **`original` (Keller Jordan)** | $\sqrt{\max(1, A/B)}$ | Controls the spectral map of tall matrices (output dim $A >$ input dim $B$). Does not match AdamW step magnitudes, requiring a separate larger `lr` for Muon |
| **`match_rms_adamw` (Moonlight / Kimi)** | $0.2\sqrt{\max(A, B)}$ | Aligns update RMS across all shapes to AdamW's $\sim 0.2$, enabling direct reuse of AdamW `lr` and `weight_decay` schedules |
| **`spectral_unclamped` ($\mu$P spectral scaling)** | $\sqrt{A/B}$ | Enforces $\mu$P feature-update scaling $\|\Delta \mathbf{W}\|_2 \propto \sqrt{d_{\text{out}} / d_{\text{in}}}$ for zero-shot hyperparameter transfer across model widths |

In compute-optimal scaling runs, Moonlight (arXiv:2502.16982 §3.2) matched tuned AdamW validation loss using **roughly $52\%$ of the training FLOPs** ($\approx 2\times$ compute efficiency). Essential AI (arXiv:2505.02222) verified another benefit at large batch sizes. Past AdamW's Critical Batch Size, Muon keeps higher data efficiency and expands the Pareto frontier between wall-clock time and total compute.

### 3.2 Decoupled Weight Decay and the Weight Spectral Norm Bound

Keller Jordan's short initial runs omitted weight decay. In an 800M-parameter, 100B-token over-training run ($\approx 5\times$ Chinchilla-optimal tokens), Moonlight found that Muon without weight decay drops faster early on. However, weight and activation RMS grow toward BF16 precision limits until AdamW overtakes it later in training.

Adding AdamW-style decoupled weight decay gives:

$$
\mathbf{W}_t = (1 - \eta_t \lambda)\mathbf{W}_{t-1} - \eta_t \alpha\, \mathbf{O}_t
$$

Here $\alpha = 0.2\sqrt{\max(A, B)}$ is the shape scale factor (or $\alpha = 1$ if folded into the effective learning rate). Applying the spectral norm $\|\cdot\|_2$, the triangle inequality, and $\|\mathbf{O}_t\|_2 = 1$ yields:

$$
\|\mathbf{W}_t\|_2 \le (1 - \eta_t \lambda)\|\mathbf{W}_{t-1}\|_2 + \eta_t \alpha
$$

Unrolling under constant learning rate $\eta$ ($0 < \eta\lambda < 1$) gives a deterministic spectral norm upper bound:

$$
\|\mathbf{W}_t\|_2 \le (1 - \eta\lambda)^t \|\mathbf{W}_0\|_2 + \frac{\alpha}{\lambda}\left(1 - (1 - \eta\lambda)^t\right) \;\xrightarrow{t \to \infty}\; \frac{\alpha}{\lambda}
$$

Even if every step aligned adversarially along one singular direction, decoupled weight decay holds $\|\mathbf{W}_t\|_2$ below $\alpha / \lambda$. In practice, stochastic directions are nearly orthogonal, so steady-state weight RMS settles lower at order $\sqrt{\eta / \lambda}$. Moonlight Appendix D also notes that keeping weight decay on 1D `RMSNorm` gains $\gamma$ helps prevent runaway residual-stream activation RMS in deep models.

### 3.3 Parameter Grouping Boundaries and Splitting Fused Projections

Muon targets only dense 2D hidden weights, so pre-training runs use a hybrid Muon + AdamW split:

| Parameter Category | Recommended Optimizer | Engineering and Mathematical Rationale |
| :--- | :---: | :--- |
| Attention Q/K/V/O projections, MLP weights, MoE expert weights & router gates | **Muon** | Dense 2D linear operators where spectral norm bounds directly control feature perturbation. MoE routers benefit from higher SVD entropy |
| Token Embedding tables | **AdamW** | Sparsely updated per token under a Zipf frequency distribution. Applying global `msign` across the full vocabulary couples rare and frequent token subspaces |
| LM Head output projection | **AdamW** | Output dimension equals vocabulary size $V$ with gradient variances spanning orders of magnitude. Per-coordinate adaptive step sizes are more stable |
| 1D parameters (Biases, RMSNorm / LayerNorm $\gamma$) | **AdamW** | 1D vectors have no 2D singular values |
| Higher-D conv kernels (e.g., 4D Conv) | **Muon (reshaped if needed)** | If used, flatten trailing dims to `[C_out, C_in * kH * kW]` before `msign` and reshape back |

Another critical detail is **whether fused linear projections should split before `msign`**. For GEMM throughput, frameworks concatenate $W_Q, W_K, W_V$ into `[3H, H]`, fuse SwiGLU Gate and Up into `[2 d_ff, H]`, or fuse MLA `wkv_a` into `[d_kv_lora + d_rope, H]`.

Passing a concatenated tensor into `msign` causes two side effects. First, singular vectors of distinct projections couple inside $\mathbf{X}\mathbf{X}^\top$. Second, Match RMS computes $\max(A, B)$ on the concatenated shape, shifting each submatrix's effective step size. Frameworks therefore support logical splitting:

- `NVIDIA/Megatron-LM` (`9c48e9786a`) exposes `split_qkv=True` (logical Q/K/V splits) and `split_qkv_per_head=True` (per-head splits) in `TensorParallelMuon`.
- `pytorch/torchtitan` (`dc6e0d7810`) uses `BlockShard(dim=0, block_sizes=(...))` in `DistMuon` to declare uneven blocks for `wkv_a` (such as `(512, 64)`), `wq_b`, and `wkv_b`, orthogonalizing and scaling each block independently.

### 3.4 Attention Logit Explosion, MuonClip (QK-Clip), and Architectural Counterparts

Even with weight decay and Match RMS, larger Muon runs triggered **attention logit explosion** more often than AdamW. This occurred in both a 9B-active / 53B-total MoE and 1.04T-parameter Kimi K2. Maximum dot-product scores $\max_{i,j} \frac{1}{\sqrt{d}} \mathbf{Q}_i^h (\mathbf{K}_j^h)^\top$ on individual heads exceeded $1000$ early in training, causing Softmax saturation, gradient spikes, and divergence.

Standard mitigations hit limits under Multi-head Latent Attention (MLA). Logit soft-capping clips forward outputs without curbing weight growth. Standard QK-Norm normalizes full per-head Key vectors, which MLA avoids materializing during weight-absorption inference. Kimi K2 (arXiv:2507.20534 §2.1) addressed this with **MuonClip (Muon + QK-Clip)** in two steps.

#### Step 1: Track Per-Head Max Logits in Forward

Without changing forward or backward math, the runtime records each attention head $h$'s global max score across the batch. Ranks aggregate this scalar with `AllReduce(MAX)` over DP/CP (see `megatron/core/optimizer/qk_clip.py`):

$$
S_{\max}^h = \frac{1}{\sqrt{d}} \max_{\mathbf{X} \in B} \max_{i, j} \mathbf{Q}_i^h \left(\mathbf{K}_j^h\right)^\top
$$

#### Step 2: Rescale Outlier Heads After the Optimizer Step

After the update, the optimizer computes $\gamma_h = \min(1, \tau / S_{\max}^h)$ only for heads exceeding threshold $\tau$ ($\tau = 100$ in Kimi K2), leaving healthy heads unchanged.

Under standard MHA, the optimizer rescales that head's Q and K weights with balance factor $\alpha$ (default $0.5$):

$$
\mathbf{W}_q^h \leftarrow \gamma_h^{\alpha}\, \mathbf{W}_q^h, \qquad \mathbf{W}_k^h \leftarrow \gamma_h^{1-\alpha}\, \mathbf{W}_k^h
$$

Under MLA, the optimizer scales only head-private projections and **leaves the shared RoPE Key branch $\mathbf{W}_{kr}$ untouched** so healthy heads stay unaffected:

$$
\mathbf{W}_{qc}^h \leftarrow \sqrt{\gamma_h}\, \mathbf{W}_{qc}^h, \qquad \mathbf{W}_{kc}^h \leftarrow \sqrt{\gamma_h}\, \mathbf{W}_{kc}^h, \qquad \mathbf{W}_{qr}^h \leftarrow \gamma_h\, \mathbf{W}_{qr}^h
$$

On the next step, both content and RoPE dot products for head $h$ scale by $\gamma_h$, pulling the max logit back near $\tau$. Across Kimi K2's 15.5T-token run, max logits stayed below $100$ early on. After roughly $30\%$ of steps, logits settled into a safe band with zero loss spikes.

DeepSeek-V4 offers an architectural contrast (see [DeepSeek-V4 Hybrid Attention: CSA, HCA, and Million-Token KV Cache Compression](/post/deepseek-v4-csa-hca-hybrid-attention)). It replaces classic MLA latent expansion with a single-head shared `K = V` base. It then applies parameter-free `RMSNorm` to per-head expanded Queries and weighted `RMSNorm` to shared KV. Both dot-product inputs are norm-bounded structurally, so Muon training needs no QK-Clip hook. QK-Clip is an optimizer-side patch with zero architectural changes and zero inference cost. Weightless Query RMSNorm instead builds norm control into a clean-slate architecture.

### 3.5 Extensions: Singular Value Clipping (`mclip`) via `msign` and Streaming Power Iteration

When QK-Clip fires, it multiplies an entire head matrix by $\gamma_h$, shrinking normal singular values alongside outlier ones. Direct **singular value clipping (`mclip`)** truncates only singular values above an upper bound and leaves the rest unchanged:

$$
\operatorname{mclip}_{[0, 1]}(\mathbf{M}) = \mathbf{U}\, \min(\mathbf{\Sigma}, 1)\, \mathbf{V}^\top
$$

In his two-part analysis (`spaces.ac.cn/archives/11006`, `11024`), Jianlin Su applied the scalar identity $\min(x, 1) = \frac{1}{2}[x + 1 - (x - 1)\operatorname{sign}(x - 1)]$ to express `mclip` using GEMMs and `msign`. Part 2 then removed nested `msign` truncation errors. Because `mclip` caps large singular values without lifting tiny tail values to $1$, it is also useful in low-SNR post-training (Section 4.3).

Deriving `mclip` also exposes a structural limit of Newton-Schulz iteration: **it specializes tightly to $\operatorname{msign}$**. Extending it to arbitrary spectral functions $f(\mathbf{\Sigma})$, spectral-ball projections, or manifold retractions requires new algebraic identities or custom polynomials. To address this limit, Jianlin Su's 2026 series on streaming power iteration for Muon (`spaces.ac.cn/archives/11654` onward) amortizes SVD across training steps. Momentum drifts slowly between consecutive steps, so it caches the prior singular subspace as a warm start. Each step then runs a few power iterations with fast QR, such as shifted Cholesky QR. This approximates the full SVD at tractable cost and supports general spectral optimizers.

## 4. Regime Boundaries: Why Muon Fits Pre-Training but Often Destabilizes RL

Muon speeds up pre-training convergence and delivers roughly $2\times$ compute efficiency. Porting the same default recipe straight into reinforcement learning (RL, such as PPO, GRPO, or RLVR) often causes policy drift, KL spikes, or accuracy collapse. This difference stems from structural gaps between pre-training and RL in gradient signal-to-noise ratio (SNR), effective rank, and update magnitude stability.

### 4.1 Mathematical Mechanism: Spectral Whitening and Tail Noise Amplification at Low SNR

Decompose the current momentum matrix into true optimization signal plus stochastic estimation noise:

$$
\mathbf{M}_t = \mathbf{S}_t + \mathbf{E}_t = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^\top = \sum_{i=1}^{r} \sigma_i \mathbf{u}_i \mathbf{v}_i^\top
$$

Spectral steepest descent yields $\operatorname{msign}(\mathbf{M}_t) = \mathbf{U}\mathbf{V}^\top = \sum_{i=1}^{r} (\sigma_i^{-1} \cdot \sigma_i) \mathbf{u}_i \mathbf{v}_i^\top$. It scales the $i$-th singular component by $1/\sigma_i$, equalizing every nonzero singular value to $1$ (**uniform spectral whitening**). That single operation produces opposite outcomes in pre-training and RL.

#### Pre-Training Regime: High SNR and Dense Supervision

Global pre-training batches span millions to tens of millions of tokens, and every token gives a dense cross-entropy gradient. Per-step gradient SNR, $\operatorname{SNR}(\mathbf{G}) := \|\mathbb{E}[\mathbf{G}]\|_F^2 / \mathbb{E}[\|\mathbf{G} - \mathbb{E}[\mathbf{G}]\|_F^2]$, is high. Medium and small singular values $\sigma_i$ mostly represent ill-conditioned yet genuine long-tail features. Scaling by $1/\sigma_i$ acts as spectral preconditioning, breaks top-direction dominance, raises weight SVD entropy, and speeds loss reduction.

#### RL Regime: Low SNR and Sparse Low-Rank Signal

Outcome-reward post-training (GRPO, PPO, RLVR) supplies far sparser supervision. Fan et al. (arXiv:2605.19282 §4 & Appendix C) derived and measured the per-step gradient SNR gap between SFT and GRPO, identifying three variance amplifiers.

First is trajectory-level sparse supervision and degenerate groups. Dense per-token cross-entropy collapses into one scalar trajectory reward. When prompts are too hard ($p \to 0$) or too easy ($p \to 1$), identical group rewards drive advantages to zero and cut effective SNR by $\kappa_g(p) \approx p(1-p)$.

Second is off-policy importance-sampling variance inflation. As policy $\pi_\theta$ drifts from sampling policy $\pi_{\mathrm{old}}$, gradient variance scales by $(1 + \chi^2)$, where $\chi^2 = \mathbb{E}_{\pi_{\mathrm{old}}}[r_{i,t}^2] - 1$.

Third is policy-ratio clipping attenuating signal. At PPO/GRPO clipping fraction $\alpha$, effective SNR shrinks by another factor of $(1 - \alpha)$.

At low SNR, the true policy gradient $\mathbf{S}_t$ is sparse and concentrates in a few leading singular directions (low-rank). Medium-to-small tail singular values mostly contain Monte Carlo rollout variance and advantage noise $\mathbf{E}_t$. Multiplying by $1/\sigma_i$ lifts noise-dominated tail subspaces to equal weight with the true signal. Even 5-step Newton-Schulz or Polar Express keeps steep origin slopes ($a_1 \in [3.44, 8.29]$, lifting $10^{-3}$ values up to $0.47\text{--}0.85$ in Section 2.2) designed for pre-training. Despite finite decay near zero, they still amplify mid-tail noise heavily.

Diagnostics from Ruan et al. (arXiv:2607.16169) on Qwen2.5-1.5B GRPO confirm this directly. Raw momentum before preconditioning is low-rank under both AdamW and Muon. AdamW's applied update keeps a normalized stable rank $\bar{r}_{\mathrm{st}}(\mathbf{X}) = \|\mathbf{X}\|_F^2 / (\|\mathbf{X}\|_2^2 \min(m, n))$ of **$0.015$**, while Muon flattens it to **$0.585\text{--}0.635$**, spreading update energy across tail directions.

The Section 6 script builds a controlled $64 \times 64$ matrix $\mathbf{M} = \mathbf{S} + \mathbf{E}$ to compare both regimes. The pre-training state has high rank and high SNR ($r=56$, singular values in $[0.2, 4.0]$, $\mathrm{SNR}=25$). The sparse RL state has low rank and low SNR ($r=4$, singular values $[4.0, 2.5, 1.8, 1.2]$, $\mathrm{SNR}=1.0$):

| Spectral Mapping Operator | Pre-Training $\cos(\mathbf{D}, \operatorname{msign}(\mathbf{S}))$ | Pre-Training Noise Subspace Energy | RL $\cos(\mathbf{D}, \mathbf{S})$ | RL Noise Subspace Energy | Spectral Behavior |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Raw momentum $\mathbf{M}$** | $0.754$ | $0.8\%$ | $0.711$ | $49.4\%$ | Preserves original singular values, leaving pre-training tail suppressed |
| **Exact $\operatorname{msign}$ (SVD)** | **$0.858$** | $17.9\%$ | **$0.218$** | **$94.6\%$** | Uniformly flattens to $1$. Over $90\%$ of RL update energy falls into noise subspace |
| **5-step NS (Keller Jordan)** | $0.848$ | $17.0\%$ | $0.199$ | $95.1\%$ | Steep origin slope similarly amplifies tail noise |
| **5-step NS (Polar Express)** | **$0.860$** | $16.7\%$ | $0.216$ | $94.5\%$ | Near-optimal in pre-training, but amplifies low-SNR noise just like exact `msign` |
| **Singular clipping `mclip` ($\tau=2.0$)** | $0.818$ | $1.3\%$ | $0.538$ | $68.4\%$ | Caps oversized singular values without boosting small tail values to $1$ |
| **High-Pass NS (Pion, 2+3 steps)** | $0.328$ | $0.1\%$ | **$0.907$** | **$10.3\%$** | Actively suppresses tail noise, but discards real long-tail features in pre-training |

The reversal across regimes is clear. In pre-training, `msign` and 5-step Polar Express raise cosine alignment with $\operatorname{msign}(\mathbf{S})$ from $0.754$ to $0.860$ while keeping noise bounded. In sparse RL, the same operators cut alignment with $\mathbf{S}$ from $0.711$ to $0.199\text{--}0.218$ and raise noise-subspace energy from $49.4\%$ to $94.5\%\text{--}95.1\%$. High-Pass NS reverses the pattern again: it drops RL noise energy to $10.3\%$ but pulls pre-training alignment down to $0.328$. Pre-training and RL place opposite requirements on tail singular values.

### 4.2 Magnitude Stripping and Missing Per-Coordinate Variance Damping vs. AdamW

Alongside tail noise amplification, two other differences between Muon and AdamW become critical during RL.

First, Muon lacks per-coordinate second-moment variance damping. AdamW maintains an exponential moving average of squared gradients $\mathbf{v}_t$, scaling down oscillating coordinates via $1/(\sqrt{\mathbf{v}_t} + \epsilon)$. Muon drops the second moment to save memory, so high-variance coordinates get no per-element historical damping.

Second, Muon strips raw gradient magnitude completely. When many RL prompt groups degenerate (all pass or all fail) or carry weak advantages, the true gradient norm shrinks on its own. AdamW shrinks its effective update whenever $|\mathbf{m}_t| \ll \sqrt{\mathbf{v}_t}$. By contrast, Muon's $\operatorname{msign}(\mathbf{M}_t)$ with Match RMS pins every step's spectral norm near $1$ and element-wise RMS near $0.2$. The optimizer still takes a full-sized step even when the batch advantage signal is tiny and noise dominates.

RL policies are sensitive to KL divergence, output entropy, and formatting rules such as structured tags and tool-call syntax. Repeatedly applying fixed-magnitude, spectrally whitened noise updates easily triggers KL spikes, entropy collapse, or format breakdown.

### 4.3 Pre-Training to Post-Training Handoffs, Empirical Evidence, and Selection Boundaries

Across recent papers and frontier model reports, Muon does not fail unconditionally in post-training and RL. Instead, it operates only inside clear boundary conditions.

#### Optimizer Mismatch Between Pre-Training and Fine-Tuning

Moonlight (arXiv:2502.16982 §3.5, Tables 6–7) ablated all four Pre-Training × SFT optimizer pairings on Moonlight-1.2T (`tulu-3-sft-mixture`, 2 epochs). `Muon-PT + Muon-SFT` scored highest overall: MMLU `55.7`, HumanEval `57.3`, MBPP `55.6`, and GSM8K `68.0`. Switching optimizers across stages hurt consistently. `AdamW-PT + Muon-SFT` dropped to `62.1` on GSM8K versus `64.6` for `AdamW-PT + AdamW-SFT`, and `Muon-PT + AdamW-SFT` dropped to `50.2` on MMLU.

Switching to Muon for SFT on AdamW-pretrained `Qwen2.5-7B` also trailed AdamW across all four benchmarks: MMLU `70.8` vs. `71.4`, HumanEval `77.4` vs. `79.3`, MBPP `71.6` vs. `71.9`, and GSM8K `85.8` vs. `89.8`. Jianlin Su (`spaces.ac.cn/archives/10739`, `11416`) links this gap to parameter geometry. Muon's full-rank orthogonal updates produce higher-effective-rank weights, whereas AdamW checkpoints have lower effective rank, creating friction during mid-stream switches.

#### Disclosed Practices in Frontier Model Reports

Kimi K2 (arXiv:2507.20534 §3.2.4) pre-trained with MuonClip and **explicitly kept Muon in both SFT and RL**. That setup combined three strong stabilizers. Its base checkpoint came from Muon pre-training, avoiding AdamW → Muon mismatch. Its RL objective added a quadratic log-ratio regularizer $\left(r(x, y_i) - \bar{r}(x) - \tau \log\frac{\pi_\theta(y_i|x)}{\pi_{\mathrm{old}}(y_i|x)}\right)^2$ ($\tau > 0$) to limit policy drift. It also mixed in a dense **PTX auxiliary loss** on high-quality text, countering sparse reward noise alongside length budgets and temperature decay.

DeepSeek-V4 (arXiv:2606.19348), DeepSeek-V4.1-Flash (arXiv:2609.19969), and Kimi K3 (arXiv:2607.24653) all disclose Muon variants in **pre-training**. DeepSeek-V4 uses mixed-NS Muon. DeepSeek-V4.1-Flash applies Head-wise Muon on Queries and Sinkhorn-balanced updates on embeddings and the LM head. Kimi K3 uses Per-Head Muon plus QK-Clip. However, **none of the three publicly discloses** whether RL keeps Muon or switches back to AdamW.

#### Targeted RL Evidence: Pion and Agentic RL

Fan et al. (arXiv:2605.19282) tested GRPO and GMPO across 8 settings on AdamW-pretrained Qwen3-1.7B and 4B (MATH500 and GSM8K). Default Muon **collapsed in every run** with validation accuracy falling near $0$, while AdamW climbed steadily. The authors proposed **Pion**, replacing uniform whitening with two-stage **High-Pass NS**: $k_p$ promotion steps with $f_p(\sigma) = 1.875\sigma - 1.25\sigma^3 + 0.375\sigma^5$ followed by $k_s$ suppression steps with $f_s(\sigma) = 2.5\sigma^3 - 1.5\sigma^5$. Because $f_s'(0) = 0$ removes the linear origin term, leading singular values stay near $1$ while noisy tail values contract toward $0$. Optional per-head application preserves attention head specialization. At identical iteration cost, Pion eliminated collapse and beat AdamW across all 8 settings. Its low-pass ablation (`LPMuon`) failed to train, confirming that tail suppression drives the fix.

Ruan et al. (arXiv:2607.16169) tested GRPO, GiGPO, and GraphGPO with Qwen2.5-Instruct (0.5B–3B) on ALFWorld and WebShop transfer. Their results show Muon does not always diverge in RL. Under a shared low-variance KL penalty ($0.01$) and PPO clipping, high-LR Muon with Keller Jordan fan-in scaling used `lr` $3 \times 10^{-5}$. That gave a hidden update RMS $3.53\times$ larger than the AdamW $10^{-6}$ baseline, staying stable and raising late success rates while optimization headroom remained ample.

Yet the limits were sharp. Heuristic $10\times$ low-LR Muon ($10^{-5}$) gave inconsistent gains, and tuned-LR AdamW nearly matched high-LR Muon on 3B GraphGPO. **Under a full-budget RMS-matched control equalizing Muon's hidden update size to AdamW, Muon's gain disappeared or reversed** (GiGPO late success rate $0.255$ vs. AdamW $0.384$, normalized AUC $0.096$ vs. $0.153$). The gain came from the larger effective step size tolerated under fan-in scaling, not from uniform whitening outperforming AdamW at low SNR.

#### Truncated and Clipped Spectral Alternatives: POME and `mclip` / MuCon

POME (Liu et al., arXiv:2510.06627) leaves the training loop unchanged and applies truncated SVD post-hoc to the weight delta $\Delta\mathbf{W} = \mathbf{W}_{\mathrm{ft}} - \mathbf{W}_{\mathrm{pre}}$. It equalizes dominant directions and discards noisy tail singular values. POME improved Qwen2.5-Math-7B and 72B RLHF by $+0.7$ and $+0.8$ on average. It also raised Dr.GRPO by $+2.1$ average (AIME24 $43.3\% \to 46.7\%$), confirming that post-training tails are mostly noise.

`mclip` (Jianlin Su) and MuCon (Albert Yi, arXiv:2605.26459) replace $\operatorname{msign}$ with $\operatorname{mclip}_\tau(\mathbf{M}) = \mathbf{U}\operatorname{diag}(\min(\sigma_i, \tau))\mathbf{V}^\top$, the Frobenius projection onto $\{\mathbf{X}: \|\mathbf{X}\|_2 \le \tau\}$. It caps singular values above $\tau$ without lifting small values $\sigma_i \le \tau$. `MuCon` also notes that SVD-free matrix-function approximations become ill-conditioned near threshold $\tau$, so deployment still needs boundary regularization or stabilized spectral primitives.

> [!TIP] Practical Selection Guide: Pre-Training vs. RL Optimizer Boundaries
> - Default to AdamW in RL when starting from an AdamW-pretrained base (most open weights) or running single-turn RLVR with small batches and high-variance sparse rewards.
> - When testing Muon or spectral optimizers in RL, prefer continuing from a Muon-pretrained base checkpoint.
> - Enable explicit KL regularization and tight ratio clipping, increase effective rollout batch size, filter zero-advantage degenerate groups, and mix in a dense PTX or SFT auxiliary loss where applicable.
> - Split attention projections per head (`Per-Head`) and track clipping fraction, policy entropy, and format compliance on a small validation set instead of reusing pre-training LR ratios.
> - Prefer spectral operators that avoid lifting small tail singular values, such as Pion's High-Pass NS, `mclip` / MuCon, or post-hoc truncation via POME.

## 5. Distributed Muon Communication Architectures and Load Balancing

On one GPU or small-scale DDP, Muon fits in a few dozen lines of code. Under N-D parallelism (TP + PP + EP + DP/ZeRO-1/FSDP), the tension between parameter sharding and global orthogonalization governs system design.

### 5.1 Global Matrix Coupling: Why Newton-Schulz Cannot Run on Local Shards

Distributed frameworks (ZeRO-1, FSDP2, TP) shard parameters, gradients, and optimizer states across GPUs so per-GPU memory scales down linearly. AdamW works directly on local shards because every operation is strictly element-wise.

Muon's $\operatorname{msign}(\mathbf{M})$ is a **global nonlinear matrix operator**. Rows and columns couple tightly through both the Frobenius norm $\|\mathbf{M}\|_F$ and the Gram product $\mathbf{X}\mathbf{X}^\top$. Splitting $\mathbf{M}$ row-wise across $P$ shards $\mathbf{M}_0, \dots, \mathbf{M}_{P-1}$ does not commute with `msign`:

$$
\operatorname{msign}\!\left(\begin{bmatrix} \mathbf{M}_0 \\ \vdots \\ \mathbf{M}_{P-1} \end{bmatrix}\right) \;\neq\; \begin{bmatrix} \operatorname{msign}(\mathbf{M}_0) \\ \vdots \\ \operatorname{msign}(\mathbf{M}_{P-1}) \end{bmatrix}
$$

The Section 6 numerical check quantifies this error. Splitting a $128 \times 128$ matrix into 4 row shards and running local 5-step Polar Express yields a **$52.5\%$ relative Frobenius error** against full-matrix NS. Global orthogonality error also rises from $0.172$ to $0.903$. Distributed Muon must therefore keep sharded storage while orthogonalizing each full logical matrix with low communication and zero redundant compute.

### 5.2 Four Tensor Parallelism (TP) Execution Modes

Tensor Parallelism shards 2D linear weights across the TP group (row-sharded ColumnParallel, column-sharded RowParallel). Verified against `NVIDIA/Megatron-LM` (`9c48e9786a`, `megatron/core/optimizer/emerging_optimizers.py` and `layer_sharded_muon.py`), mainline provides four TP modes:

| TP Mode | Collective & Frequency | Mathematical Equivalence | Compute Redundancy | Typical Use Case |
| :--- | :--- | :---: | :---: | :--- |
| **`blockwise`** | Zero TP communication | **Approximate** (local NS per shard) | None | TP slices align with independent logical blocks (e.g., GQA head groups), or extreme bandwidth limits |
| **`duplicated`** | 1 TP `AllGather` per parameter (BF16) | **Exact** | $\text{TP}\times$ redundant (every TP rank runs full NS) | Small/medium matrices on high-bandwidth intra-node NVLink, simplest path |
| **`distributed`** | $T$ `AllReduce`s on the $s \times s$ Gram matrix | **Exact** | Local matmuls sharded, $s \times s$ reduction shared | Extreme aspect ratios ($l \gg s$) where $T \cdot 2s^2$ bytes is smaller than one $s \cdot l$ `AllGather` |
| **`layer_sharded`** (`LayerShardedMuon`) | Bidirectional `all_to_all` (gather to Home Rank → scatter back) | **Exact** | **Zero redundancy** (1 GPU runs NS per matrix) | Large TP or `GTP_remat × TP` domains to eliminate $\text{TP}\times$ duplicate NS work |

Under `tp_mode="auto"`, Megatron-LM runs an analytical cost model (`_select_tp_mode`) comparing compute-plus-communication time of `duplicated` versus `distributed` for each shape $(m, n)$:

- `duplicated` transfers $m n \cdot \text{elem\_size} \cdot \frac{\text{TP}-1}{\text{TP}}$ bytes and runs full $T$-step NS on every rank.
- `distributed` transfers $T \cdot 2 n^2 \cdot \text{elem\_size} \cdot \frac{\text{TP}-1}{\text{TP}}$ bytes ($T$ Gram reductions along short side $n$) while sharding local matmuls by $m / \text{TP}$.

Over lower-bandwidth inter-node links, the model prefers single-shot `AllGather` (`duplicated`) to avoid multi-round latency. Inside NVLink with very wide matrices, it favors `distributed`. When many matrices exist and eliminating duplicate compute matters most, `LayerShardedMuon` uses bidirectional `All-to-All` to assign weights across TP Home Ranks.

### 5.3 Full-Matrix Reconstruction and Owner Assignment under DDP, ZeRO-1, and FSDP

Across single-node DDP, ZeRO-1, FSDP2, and HSDP, distributed Muon follows four primary architectures.

#### Approach 1: Parameter-Level Owner Rotation in Pure DDP (`KellerJordan/Muon`)

In unsharded DDP, backward `AllReduce` leaves full gradients on every DP rank. Running NS for every parameter on every rank wastes $P\times$ compute. `KellerJordan/Muon` (`muon.py`) avoids this in under 20 lines. It sorts Muon parameters by descending size and steps through batches of $P$. Rank $r$ updates momentum and runs NS only for parameter $\text{base} + r$, then a `dist.all_gather` syncs updated weights across ranks. This removes $(P-1)/P$ duplicate compute, though each rank still stores full parameters and momentum ($O(\Psi)$ memory).

#### Approach 2: Flat-Buffer ZeRO-1 and Moonlight Distributed Muon

At tens to hundreds of billions of parameters, ZeRO-1 must shard main weights and optimizer states across $P$ DP ranks ($O(\Psi / P)$ memory). Because Muon keeps only one momentum buffer instead of AdamW's two moments, optimizer state memory drops by half.

Classic Megatron-style `DistributedOptimizer` packs parameters into a contiguous 1D flat buffer and slices it uniformly by byte offset across $P$ ranks. That layout adds zero overhead for AdamW, but **shard boundaries often cut through 2D matrices**, splitting one logical weight across two or more DP ranks.

Moonlight (arXiv:2502.16982 §2.3 & Alg. 1) proposed ZeRO-1 **Distributed Muon** in four steps:

1. Run standard ZeRO-1 `Reduce-Scatter` on FP32 gradients, update local momentum shards, and cast them to BF16.
2. Run a **BF16 `Gather`** along DP for split matrices to rebuild full 2D momentum tensors.
3. Run 5-step BF16 Newton-Schulz, slice out local weight ranges, and apply decoupled weight decay and parameter steps.
4. Run standard ZeRO-1 `All-Gather` on the updated parameters.

Under FP32 ZeRO-1 accounting, AdamW moves $4\text{ B}$ (gradient Reduce-Scatter) $+ 4\text{ B}$ (parameter All-Gather) $= 8\text{ B}$ per parameter. Distributed Muon adds at most $2\text{ B}$ of BF16 `Gather` on cross-boundary weights, bounding total communication within **$(1, 1.25]\times$** of ZeRO-1 AdamW.

Flat-buffer reconstruction has two practical limits to watch.

First is redundant compute. If every shard holder of a split matrix runs `Gather` and full NS independently before dropping non-local rows, duplicate NS work reappears.

Second is exposed sync and straggler skew. Running a blocking `AllGather`, assigning ranks by naive modulo (`batch_idx % dp_size`), and following with a blocking `Broadcast` exposes all communication on the critical path. When matrix sizes vary, faster ranks stall at `Broadcast` waiting for the slowest rank.

#### Approach 3: Persistent Full-Matrix Ownership (Megatron-LM `LayerWiseDistributedOptimizer` and `TensorAtomic`)

To avoid boundary splits and redundant compute together, `NVIDIA/Megatron-LM` (`9c48e9786a`, `layer_wise_optimizer.py` and `megatron_fsdp/src/docs/muon.md`) provides whole-matrix buffer alignment. Before DDP allocates buffers, `tag_params_for_buffer_routing` separates 2D Muon weights from non-Muon parameters. Embeddings, biases, and norms stay in the byte-sliced `DistributedOptimizer`, while 2D Muon matrices enter whole-tensor-aligned LayerWise buffers.

Each full matrix's gradient, momentum, and FP32 main weight reside persistently on one DP owner rank. The optimizer step then runs with zero cross-rank communication, zero duplicate NS work, and zero temporary gather buffers. The cost is slightly uneven segment lengths in forward/backward `AllGather` and `Reduce-Scatter`, bounded by greedy whole-tensor bin packing. This mode also requires single-instance DP ownership (`num_distributed_optimizer_instances == 1`).

#### Approach 4: Storage-Compute Decoupling and Async Pipelining (Megatron `MFSDP v2 FsdpMuon` and TorchTitan `DistMuon + FlexShard`)

The fourth design preserves balanced row or block sharding during forward and backward (`RowAtomic` / `BlockAtomic` or FSDP2 `Shard(0)`), decoupling the compute layout only during `optimizer.step()`.

In Megatron `MFSDP v2 FsdpMuon`, matrices contained on one rank run locally with zero communication. Only for split matrices does `owner_planning.py` greedily elect one compute owner among shard holders by estimated NS FLOPs. Async P2P `Gather` and `Scatter` move only remote pieces. A sliding window (`num_groups_in_flight`) overlaps the next `Gather` and prior `Scatter` with current NS compute.

In TorchTitan `DistMuon` + `FlexShard`, construction time assigns `Owned()` compute owners—or whole logical blocks via `BlockShard`—greedily in descending order of per-matrix NS FLOPs $T \cdot s^2(2l + s)$. At runtime, `Bucket`s drive a two-stream, double-buffered pipeline using bidirectional packed `all_to_all_single` (`storage → compute` and `compute → storage`) for steady-state three-way overlap, freeing temporary buffers at step end. See [Decoupling FSDP2 Sharding and Matrix Orthogonalization with DistMuon and FlexShard](/post/torchtitan-fsdp2-distmuon-flexshard) for the full call chain and timeline.

![Comparison of full-matrix reconstruction, balanced owner assignment, and communication flows for distributed Muon across TP and DP/ZeRO dimensions](./assets/muon-distributed-comm-patterns.svg)

The table below compares all four distributed Muon designs (for DP degree $P$ and total 2D parameter count $\Psi$):

| Comparison Dimension | Pure DDP Owner Rotation (`KellerJordan/Muon`) | Flat-Buffer ZeRO-1 (Moonlight Alg.) | Persistent Full-Matrix Ownership (Megatron `LayerWise` / `TensorAtomic`) | Storage-Compute Decoupling (Megatron `MFSDP FsdpMuon` / TorchTitan `FlexShard`) |
| :--- | :--- | :--- | :--- | :--- |
| **Resident optimizer memory** | $O(\Psi)$ (full copy per GPU) | $O(\Psi / P)$ (1 momentum buffer, half of AdamW) | $O(\Psi / P)$ (whole-matrix bin packing, slight slack) | $O(\Psi / P)$ (strictly even, temp buffers freed at step end) |
| **Optimizer-step collectives** | Post-update weight `AllGather` | BF16 `Gather` on split params (total comm $\le 1.25\times$ AdamW) | **Zero comm** (full matrix resident on owner) | Async P2P `Gather/Scatter` or bidirectional packed `all_to_all_single` |
| **NS compute redundancy** | Zero | Depends on deduplication, redundant if every shard holder runs NS | **Zero** | **Zero** (greedy load balancing by NS FLOPs) |
| **Forward/backward balance** | Perfectly symmetric | Perfectly symmetric (uniform byte slicing) | Mild skew (bounded by largest single matrix) | Perfectly symmetric (persistent shards unchanged) |
| **Overlap & N-D support** | Simple serial, 1D DP only | Manual interleaving of Gather and NS | No intra-step overlap needed, requires single DP instance | Built-in multi-slot / in-flight pipelining, native TP/EP/uneven-block support |

#### Practical Add-Ons: Batched NS and HSDP Replicate-Domain Deduplication

Two framework-agnostic optimizations complement any of the architectures above.

First is batched NS for same-shape weights. Matching linear layers across Transformer blocks (such as `wo` across layers or MoE expert tensors `[E, R, C]`) share identical shapes. Looping over matrices incurs $O(N)$ small-GEMM launches and underutilizes Tensor Cores. Stacking same-shape matrices into 3D `[B, R, C]` tensors and calling `torch.baddbmm` or batched SYRK kernels reduces launches to $O(1)$ and raises Tensor Core utilization. Bucket batches by an element cap to prevent transient OOM spikes.

Second is state and compute deduplication across the HSDP Replicate Domain. Under Hybrid Sharded Data Parallelism (HSDP = intra-node `shard` × inter-node `replicate`), $R$ cross-node replicas hold identical model shards. Keeping FP32 main weights, momentum, and NS on every replica wastes $R\times$ memory and compute. Greedily assign one owner per parameter in the `replicate` domain to hold FP32 main weights and optimizer state. All ranks still reduce gradients to preserve global `grad_norm` semantics. Running Muon only on that owner and syncing updated low-precision weights via packed `Broadcast` shrinks replicate-domain main-weight memory and NS compute to $1/R$.

## 6. Minimal Verifiable Python / NumPy Reference Implementation

The standalone script below needs only `numpy` and runs without a GPU or cluster. It reproduces and asserts six numerical properties:

1. Compare four 5-step quintic polynomials against exact SVD in FP32 and simulated BF16 on an ill-conditioned $64 \times 64$ matrix ($\kappa = 10^3$).
2. Verify that raw `msign` RMS matches $1/\sqrt{\max(A, B)}$ across `[64, 64]`, `[64, 256]`, `[256, 64]`, and `[16, 64]`, and aligns near $\approx 0.20$ after Match RMS scaling.
3. Verify that decoupled weight decay bounds $\|\mathbf{W}_t\|_2$ at the theoretical limit $\alpha / \lambda$ under adversarial fixed-direction updates.
4. Verify that per-head MLA QK-Clip scales both content and RoPE dot products by $\gamma_h = \tau / S_{\max}^h$ only on outlier heads while leaving healthy heads unchanged.
5. Verify that 4-way row-sharded local NS on a $128 \times 128$ matrix diverges by $52.5\%$ relative Frobenius error from full-matrix NS and degrades orthogonality.
6. Compare raw momentum, exact `msign`, 5-step NS, `mclip`, and Pion High-Pass NS on cosine alignment and noise energy across high-SNR pre-training and low-SNR RL regimes.

```python title="muon_reference_verify.py"
"""Minimal NumPy verification of Muon math, NS/Polar Express, Match-RMS, QK-Clip, sharded NS error, and RL low-SNR noise amplification."""

from __future__ import annotations

import math
import numpy as np

# 1. Verified 5-step quintic polynomial coefficient sets
CLASSICAL_NS5 = [(1.875, -1.25, 0.375)] * 5
KELLER_JORDAN_NS5 = [(3.4445, -4.7750, 2.0315)] * 5
MODDED_NANOGPT_NS5 = [
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
]
# Polar Express (arXiv:2505.16932, Listing 1) degree-5 coeffs for l=1e-3, T=5
_PE_RAW = [
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
]
POLAR_EXPRESS_5 = [
    (a / 1.01, b / (1.01**3), c / (1.01**5)) for a, b, c in _PE_RAW[:-1]
] + [_PE_RAW[-1]]
# Pion High-Pass NS (arXiv:2605.19282, Eqs. 7-8): 2 Promotion + 3 Suppression steps
PION_HIGH_PASS_5 = [(1.875, -1.25, 0.375)] * 2 + [(0.0, 2.5, -1.5)] * 3


def to_bf16_sim(x: np.ndarray) -> np.ndarray:
    """Round float32 array to IEEE bfloat16 via round-to-nearest-even."""
    u32 = np.asarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> 16) & np.uint32(1)
    rounded = (u32 + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def exact_msign_svd(mat: np.ndarray, tol: float = 1e-7) -> np.ndarray:
    """Exact matrix sign function U V^T via reduced SVD."""
    u, s, vt = np.linalg.svd(mat.astype(np.float64), full_matrices=False)
    mask = s > tol * (s[0] if s.size else 1.0)
    return (u[:, mask] @ vt[mask, :]).astype(np.float32)


def exact_mclip_svd(mat: np.ndarray, tau: float = 1.0) -> np.ndarray:
    """Exact singular-value clipping U diag(min(sigma, tau)) V^T via SVD."""
    u, s, vt = np.linalg.svd(mat.astype(np.float64), full_matrices=False)
    return (u @ np.diag(np.minimum(s, tau)) @ vt).astype(np.float32)


def poly_msign(
    mat: np.ndarray,
    coeffs: list[tuple[float, float, float]],
    *,
    bf16: bool = False,
    norm_safety: float = 1.0,
    eps: float = 1e-7,
) -> np.ndarray:
    """Quintic polynomial iteration for msign(M) with wide-matrix transpose."""
    cast = to_bf16_sim if bf16 else (lambda a: a.astype(np.float32, copy=False))
    x = cast(mat.astype(np.float32, copy=True))
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    denom = float(np.linalg.norm(x)) * norm_safety + eps
    x = cast(x / denom)
    for a, b, c in coeffs:
        gram = cast(x @ x.T)
        gram2 = cast(gram @ gram)
        b_mat = cast(b * gram + c * gram2)
        x = cast(a * x + cast(b_mat @ x))
    return x.T if transposed else x


def muon_step_match_rms(
    w: np.ndarray,
    grad: np.ndarray,
    mom: np.ndarray,
    *,
    lr: float = 1e-3,
    weight_decay: float = 0.1,
    beta: float = 0.95,
    nesterov: bool = True,
    matched_rms: float = 0.2,
    coeffs: list[tuple[float, float, float]] = POLAR_EXPRESS_5,
    norm_safety: float = 1.01,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single Muon update with Moonlight Match-RMS scaling and decoupled weight decay."""
    mom_new = beta * mom + (1.0 - beta) * grad
    ns_in = (1.0 - beta) * grad + beta * mom_new if nesterov else mom_new
    orth = poly_msign(ns_in, coeffs, bf16=True, norm_safety=norm_safety)
    rows, cols = w.shape
    scale = matched_rms * math.sqrt(max(rows, cols))
    scaled_update = scale * orth
    w_new = w * (1.0 - lr * weight_decay) - lr * scaled_update
    return w_new, mom_new, scaled_update


def qk_clip_mla(
    w_qc: np.ndarray,
    w_kc: np.ndarray,
    w_qr: np.ndarray,
    s_max_per_head: np.ndarray,
    tau: float = 100.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-head MLA QK-Clip (Kimi K2 Alg. 1): scale unshared Q/K weights when S_max^h > tau."""
    w_qc_out, w_kc_out, w_qr_out = w_qc.copy(), w_kc.copy(), w_qr.copy()
    for h, s_max in enumerate(s_max_per_head):
        if s_max > tau:
            gamma = tau / float(s_max)
            w_qc_out[h] *= math.sqrt(gamma)
            w_kc_out[h] *= math.sqrt(gamma)
            w_qr_out[h] *= gamma
    return w_qc_out, w_kc_out, w_qr_out


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Frobenius cosine similarity between two matrices."""
    return float(np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def noise_subspace_energy(d: np.ndarray, u_sig: np.ndarray, v_sig: np.ndarray) -> float:
    """Fraction of squared Frobenius norm falling outside the true signal subspace."""
    proj = (u_sig @ (u_sig.T @ d @ v_sig)) @ v_sig.T
    perp = d - proj
    return float(np.sum(perp**2) / (np.sum(d**2) + 1e-12))


def verify_all() -> None:
    rng = np.random.default_rng(2026)

    # 1. Ill-conditioned 64x64 matrix (sigma in [1e-3, 1])
    u, _ = np.linalg.qr(rng.standard_normal((64, 64)))
    v, _ = np.linalg.qr(rng.standard_normal((64, 64)))
    mat = (u @ np.diag(np.geomspace(1.0, 1e-3, 64)) @ v.T).astype(np.float32)
    ref = exact_msign_svd(mat)

    err_kj = float(np.linalg.norm(poly_msign(mat, KELLER_JORDAN_NS5, bf16=True) - ref) / np.linalg.norm(ref))
    err_pe = float(
        np.linalg.norm(poly_msign(mat, POLAR_EXPRESS_5, bf16=True, norm_safety=1.01) - ref)
        / np.linalg.norm(ref)
    )
    assert err_pe < err_kj < 0.35
    print(f"[PASS] BF16 msign rel_frob_err: KellerJordan={err_kj:.3f}, PolarExpress={err_pe:.3f}")

    # 2. Match-RMS consistency across shapes
    for shape in [(64, 64), (64, 256), (256, 64), (16, 64)]:
        w = rng.standard_normal(shape).astype(np.float32) * 0.02
        g = rng.standard_normal(shape).astype(np.float32)
        raw_rms = float(np.sqrt(np.mean(exact_msign_svd(g) ** 2)))
        assert abs(raw_rms - 1.0 / math.sqrt(max(shape))) < 1e-6
        _, _, upd = muon_step_match_rms(w, g, np.zeros_like(w))
        matched_rms = float(np.sqrt(np.mean(upd**2)))
        assert 0.17 < matched_rms < 0.23
        print(f"[PASS] shape={shape}: raw_rms={raw_rms:.4f}, match_rms={matched_rms:.4f}")

    # 3. Decoupled weight decay spectral norm upper bound
    w = rng.standard_normal((32, 32)).astype(np.float32) * 0.02
    lr, wd, alpha = 0.05, 0.2, 0.2 * math.sqrt(32)
    fixed_dir = exact_msign_svd(rng.standard_normal((32, 32)).astype(np.float32))
    for _ in range(1500):
        w = w * (1.0 - lr * wd) - lr * alpha * fixed_dir
    w_spec = float(np.linalg.norm(w, ord=2))
    assert abs(w_spec - alpha / wd) < 1e-3
    print(f"[PASS] Weight decay spectral bound: ||W||_2={w_spec:.4f} == alpha/wd={alpha / wd:.4f}")

    # 4. Per-head MLA QK-Clip
    w_qc = rng.standard_normal((4, 32, 32)).astype(np.float32)
    w_kc = rng.standard_normal((4, 32, 32)).astype(np.float32)
    w_qr = rng.standard_normal((4, 16, 16)).astype(np.float32)
    s_max = np.array([45.0, 250.0, 88.0, 400.0], dtype=np.float32)
    w_qc2, w_kc2, w_qr2 = qk_clip_mla(w_qc, w_kc, w_qr, s_max, tau=100.0)
    assert np.allclose(w_qc2[0], w_qc[0]) and np.allclose(w_qc2[2], w_qc[2])
    c_ratio = float(np.linalg.norm(w_qc2[1] @ w_kc2[1].T) / np.linalg.norm(w_qc[1] @ w_kc[1].T))
    r_ratio = float(np.linalg.norm(w_qr2[1]) / np.linalg.norm(w_qr[1]))
    assert abs(c_ratio - 0.4) < 1e-5 and abs(r_ratio - 0.4) < 1e-5
    print(f"[PASS] MLA QK-Clip head 1: content_scale={c_ratio:.4f}, rotary_scale={r_ratio:.4f}")

    # 5. Sharded local NS != Full-matrix NS
    g_full = rng.standard_normal((128, 128)).astype(np.float32)
    full_ns = poly_msign(g_full, POLAR_EXPRESS_5, norm_safety=1.01)
    local_ns = np.concatenate(
        [poly_msign(s, POLAR_EXPRESS_5, norm_safety=1.01) for s in np.split(g_full, 4, axis=0)],
        axis=0,
    )
    rel_err = float(np.linalg.norm(local_ns - full_ns) / np.linalg.norm(full_ns))
    orth_full = float(np.linalg.norm(full_ns.T @ full_ns - np.eye(128)) / math.sqrt(128))
    orth_local = float(np.linalg.norm(local_ns.T @ local_ns - np.eye(128)) / math.sqrt(128))
    assert rel_err > 0.4 and orth_local > 4.0 * orth_full
    print(
        f"[PASS] 4-way row-sharded local NS vs full NS: rel_frob_err={rel_err:.3f}, "
        f"orth_err(full)={orth_full:.3f} vs orth_err(sharded)={orth_local:.3f}"
    )

    # 6. Pre-training high-SNR dense vs RL low-SNR sparse noise amplification
    rng_snr = np.random.default_rng(2026)
    u_all, _ = np.linalg.qr(rng_snr.standard_normal((64, 64)))
    v_all, _ = np.linalg.qr(rng_snr.standard_normal((64, 64)))

    # Regime A: Pre-training (rank=56 ill-conditioned signal, SNR=25)
    u_pt, v_pt = u_all[:, :56], v_all[:, :56]
    s_pt = (u_pt @ np.diag(np.geomspace(4.0, 0.2, 56)) @ v_pt.T).astype(np.float32)
    e_pt = rng_snr.standard_normal((64, 64)).astype(np.float32)
    e_pt *= float(np.linalg.norm(s_pt) / (math.sqrt(25.0) * np.linalg.norm(e_pt)))
    m_pt = s_pt + e_pt
    s_pt_orth = exact_msign_svd(s_pt)
    pt_raw_cos = cosine_sim(m_pt, s_pt_orth)
    pt_pe_cos = cosine_sim(poly_msign(m_pt, POLAR_EXPRESS_5, norm_safety=1.01), s_pt_orth)
    pt_hp_cos = cosine_sim(poly_msign(m_pt, PION_HIGH_PASS_5), s_pt_orth)
    assert pt_pe_cos > pt_raw_cos and pt_hp_cos < 0.4

    # Regime B: RL sparse (rank=4 signal, SNR=1.0)
    u_rl, v_rl = u_all[:, :4], v_all[:, :4]
    s_rl = (u_rl @ np.diag(np.array([4.0, 2.5, 1.8, 1.2])) @ v_rl.T).astype(np.float32)
    e_rl = rng_snr.standard_normal((64, 64)).astype(np.float32)
    e_rl *= float(np.linalg.norm(s_rl) / np.linalg.norm(e_rl))
    m_rl = s_rl + e_rl

    rl_msign = exact_msign_svd(m_rl)
    rl_pe = poly_msign(m_rl, POLAR_EXPRESS_5, norm_safety=1.01)
    rl_mclip = exact_mclip_svd(m_rl, tau=2.0)
    rl_hp = poly_msign(m_rl, PION_HIGH_PASS_5)

    assert cosine_sim(rl_msign, s_rl) < 0.25 and noise_subspace_energy(rl_msign, u_rl, v_rl) > 0.9
    assert cosine_sim(rl_pe, s_rl) < 0.25 and noise_subspace_energy(rl_pe, u_rl, v_rl) > 0.9
    assert cosine_sim(rl_mclip, s_rl) > 2.0 * cosine_sim(rl_msign, s_rl)
    assert noise_subspace_energy(rl_mclip, u_rl, v_rl) < noise_subspace_energy(rl_msign, u_rl, v_rl) - 0.2
    assert cosine_sim(rl_hp, s_rl) > 0.85 and noise_subspace_energy(rl_hp, u_rl, v_rl) < 0.15
    print(
        f"[PASS] Pretrain cos(D,msign(S)): raw={pt_raw_cos:.3f}, PolarExpress={pt_pe_cos:.3f}, PionHP={pt_hp_cos:.3f}"
    )
    print(
        f"[PASS] RL low-SNR cos(D,S) / noise_energy: raw={cosine_sim(m_rl, s_rl):.3f}/{noise_subspace_energy(m_rl, u_rl, v_rl):.3f}, "
        f"msign={cosine_sim(rl_msign, s_rl):.3f}/{noise_subspace_energy(rl_msign, u_rl, v_rl):.3f}, "
        f"mclip={cosine_sim(rl_mclip, s_rl):.3f}/{noise_subspace_energy(rl_mclip, u_rl, v_rl):.3f}, "
        f"PionHP={cosine_sim(rl_hp, s_rl):.3f}/{noise_subspace_energy(rl_hp, u_rl, v_rl):.3f}"
    )


if __name__ == "__main__":
    verify_all()
```

## References

1. Keller Jordan, Yuchen Jin, Vlado Boza, Jiacheng You, Franz Cesista, Laker Newhouse, Jeremy Bernstein. **[Muon: An optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/)**. Blog Post, Dec 2024; official code **[`KellerJordan/Muon` @ `f98f1cacc0`](https://github.com/KellerJordan/Muon/tree/f98f1cacc0)**. — Introduces the Muon algorithm, 5-step quintic Newton-Schulz coefficients, FLOPs analysis, and parameter-level owner rotation for pure DDP.
2. Jingyuan Liu, Jianlin Su, Xingcheng Yao, et al. **[Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982)**. arXiv:2502.16982, 2025; companion repository **[`MoonshotAI/Moonlight` @ `c2ad5b20c6`](https://github.com/MoonshotAI/Moonlight/tree/c2ad5b20c6)**. — Demonstrates Muon's 2× pre-training compute efficiency and introduces decoupled weight decay, Match RMS scaling ($0.2\sqrt{\max(A, B)}$), SVD entropy analysis, pre-training-to-SFT optimizer handoff ablations (§3.5), and ZeRO-1 Distributed Muon.
3. Noah Amsel, David Persson, Christopher Musco, Robert M. Gower. **[The Polar Express: Optimal Matrix Sign Methods and Their Application to the Muon Algorithm](https://arxiv.org/abs/2505.16932)**. arXiv:2505.16932 (ICLR 2026), 2025. — Proves global optimality of greedy per-step minimax odd polynomial composition and introduces the $1.01$ safety factor and lower-bound cushion for BF16 stability.
4. Essential AI: Ishaan Shah, Anthony M. Polloreno, Karl Stratos, et al. **[Practical Efficiency of Muon for Pretraining](https://arxiv.org/abs/2505.02222)**. arXiv:2505.02222, 2025. — Analyzes Muon's sustained data efficiency beyond the Critical Batch Size and its integration with $\mu$P.
5. Kimi Team. **[Kimi K2: Open Agentic Intelligence](https://arxiv.org/abs/2507.20534)**. arXiv:2507.20534, 2025. — Introduces MuonClip and per-head MLA QK-Clip stability control during trillion-parameter MoE pre-training (15.5T tokens), and reports continuing Muon in SFT and RL alongside quadratic $\tau$-KL regularization and a PTX auxiliary loss.
6. Chongyu Fan, Gaowen Liu, Mingyi Hong, Ramana Rao Kompella, Sijia Liu. **[Rethinking Muon Beyond Pretraining: Spectral Failures and High-Pass Remedies for VLA and RLVR](https://arxiv.org/abs/2605.19282)**. arXiv:2605.19282, 2026. — Derives and measures the per-step gradient SNR gap between SFT and GRPO, exposes tail noise amplification and policy collapse under default Muon in RLVR, and proposes the two-stage High-Pass NS alternative Pion.
7. Kai Ruan, Jinghao Lin, Zihe Huang, Ziqi Zhou, Qianshan Wei, Xuan Wang, Hao Sun. **[When Does Muon Help Agentic Reinforcement Learning?](https://arxiv.org/abs/2607.16169)**. arXiv:2607.16169, 2026. — Maps the effective step-size regime, singular-value flattening, and full-budget RMS-matched control boundaries of fan-in Muon in sparse-reward agentic RL (ALFWorld / WebShop).
8. Yong Liu, Di Fu, Yang Luo, Zirui Zhu, Minhao Cheng, Cho-Jui Hsieh, Yang You. **[POME: Post Optimization Model Edit via Muon-style Projection](https://arxiv.org/abs/2510.06627)**. arXiv:2510.06627, 2025. — Applies truncated SVD post-hoc to fine-tuning weight deltas $\Delta\mathbf{W}$ to equalize leading directions and discard noisy tail singular values, validating offline spectral denoising on RLHF and Dr.GRPO models.
9. Albert Yi. **[MuCon: Clipped Muon Updates for LLM Training](https://arxiv.org/abs/2605.26459)**. arXiv:2605.26459, 2026. — Studies the MuCon variant replacing polar factor `msign` with singular value clipping $\operatorname{MClip}_\tau$, analyzing ill-conditioning of SVD-free matrix-function approximations near the clipping threshold.
10. DeepSeek-AI. **[DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)** (arXiv:2606.19348, 2026) and **[DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://arxiv.org/abs/2609.19969)** (arXiv:2609.19969, 2026); Kimi Team. **[Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653)** (arXiv:2607.24653, 2026). — Public engineering disclosures of mixed-NS Muon, Head-wise / Per-Head Muon, and Sinkhorn-balanced updates in frontier-scale pre-training.
11. Jianlin Su. **[Notes on the Muon Optimizer: From Vectors to Matrices](https://spaces.ac.cn/archives/10592)** (2024, in Chinese), **[Muon Sequel: Why Did We Choose to Try Muon?](https://spaces.ac.cn/archives/10739)** (2025, in Chinese), **[A Practical Guide to the Muon Optimizer: Quick Start and Key Details](https://spaces.ac.cn/archives/11416)** (2025, in Chinese). Scientific Spaces. — Analyzes spectral steepest descent, weight-decay equilibrium, RMS alignment, parameter partitioning, and effective-rank mismatch between pre-training and fine-tuning.
12. Jianlin Su. **[Newton-Schulz Iteration for the msign Operator (Part 1)](https://spaces.ac.cn/archives/10922)** / **[(Part 2)](https://spaces.ac.cn/archives/10996)** (2025, in Chinese), **[Computing Singular Value Clipping mclip via msign (Part 1)](https://spaces.ac.cn/archives/11006)** / **[(Part 2)](https://spaces.ac.cn/archives/11024)** (2025, in Chinese), **[Implementing Muon via Streaming Power Iteration: 1. First Look](https://spaces.ac.cn/archives/11654)** (2026, in Chinese). Scientific Spaces. — Covers quintic polynomial coefficient optimization, building `mclip` from `msign`, and streaming power iteration extensions.
13. NVIDIA Megatron-LM Team. **[`NVIDIA/Megatron-LM` Optimizer & MFSDP Muon Source (`9c48e9786a`)](https://github.com/NVIDIA/Megatron-LM/tree/9c48e9786a/megatron/core/optimizer)**. GitHub Repository, 2026. — Upstream implementation verified for `TensorParallelMuon` (`blockwise`/`duplicated`/`distributed`/`auto`), `LayerShardedMuon`, `LayerWiseDistributedOptimizer`, `qk_clip.py`, and `MFSDP v2 FsdpMuon`.
14. PyTorch / TorchTitan Team. **[`pytorch/torchtitan` FlexShard & DistMuon Source (`dc6e0d7810`)](https://github.com/pytorch/torchtitan/tree/dc6e0d7810/torchtitan/distributed/flex_shard)**. GitHub Repository, 2026. — Reference implementation for FSDP2 storage-compute decoupling and `BlockShard`/`Owned` double-buffered pipelining (for a detailed discussion on this site, see [Decoupling FSDP2 Sharding and Matrix Orthogonalization with DistMuon and FlexShard](/post/torchtitan-fsdp2-distmuon-flexshard)).
