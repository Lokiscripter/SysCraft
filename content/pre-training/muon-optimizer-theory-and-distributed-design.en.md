---
title: "Muon Optimizer Theory and Distributed Design: From Spectral Orthogonalization to Large-Scale Pre-Training Communication"
subtitle: "From matrix spectral-norm steepest descent and Newton-Schulz polynomial approximations to large-scale pre-training scaling, low-SNR RL regime boundaries, and TP/DP/ZeRO full-matrix communication patterns"
keywords: ["Muon", "Newton-Schulz", "Distributed Optimizer", "Megatron", "TorchTitan"]
summary: "Muon formulates 2D hidden-layer weight updates as steepest descent under a spectral norm constraint, approximating the matrix sign function msign via low-precision Newton-Schulz or Polar Express iterations. This article breaks down its mathematical derivation, pre-training scaling and stability controls, tail noise amplification boundaries in low-SNR RL, and TP/DP/ZeRO distributed communication architectures."
sourceUpdated: "2026-12-15"
---

AdamW has long been the default optimizer for large language model pre-training. It treats every parameter entry as an independent scalar, adapting per-coordinate step sizes via first and second moments. This element-wise view ignores the 2D linear-operator structure of Transformer hidden weights and introduces scaling behavior coupled to model width and aspect ratio.

Muon (MomentUm Orthogonalized by Newton-Schulz) targets 2D hidden-layer weight matrices by applying approximate orthogonalization—the matrix sign function $\operatorname{msign}$—to the Nesterov momentum update. From Moonshot AI's Moonlight (16B total / 3B active MoE) and the trillion-parameter Kimi K2 to mainline integrations in PyTorch TorchTitan and NVIDIA Megatron-LM, Muon has progressed from single-node experiments to ultra-large-scale distributed pre-training.

This article walks through five parts in sequence—mathematical formulation, low-precision numerical iteration, large-scale pre-training scaling and stability control, regime boundaries between pre-training and RL, and distributed communication architectures—and closes with a runnable NumPy verification script. For the three-layer abstraction, double-buffered pipeline overlap, and source call chain of `FlexShard` and `DistMuon` under PyTorch FSDP2, see the companion post [When FSDP2 Meets Muon: How TorchTitan's DistMuon Decouples Storage and Compute via FlexShard](#/post/torchtitan-fsdp2-distmuon-flexshard); those runtime details are not repeated here. All open-source implementations referenced below are verified against upstream mainline commits: `KellerJordan/Muon` (`f98f1cacc0`), `MoonshotAI/Moonlight` (`c2ad5b20c6`), `NVIDIA/Megatron-LM` (`9c48e9786a`, 2026-12-15), and `pytorch/torchtitan` (`dc6e0d7810`, 2026-12-15).

## 1. Why a Matrix-Level Optimizer: Spectral Steepest Descent and `msign`

### 1.1 A Unified Norm-Constrained View of First-Order Optimizers

Following the matrix steepest-descent framework of Bernstein & Newhouse (2024) and Jianlin Su, each update step of a first-order optimizer can be written as minimizing a first-order linear approximation of the loss within a chosen norm ball:

$$
\Delta \mathbf{W}^* = \arg\min_{\|\Delta \mathbf{W}\| \le \eta} \left\langle \mathbf{M}_t,\, \Delta \mathbf{W} \right\rangle_F
$$

where $\mathbf{M}_t \in \mathbb{R}^{m \times n}$ is the current gradient momentum and $\langle \mathbf{A}, \mathbf{B} \rangle_F = \operatorname{tr}(\mathbf{A}^\top \mathbf{B})$ is the Frobenius inner product. The norm $\|\cdot\|$ chosen for the constraint set directly determines the update direction:

| Optimizer Family | Constraint Norm $\|\Delta \mathbf{W}\|$ | Optimal Update Direction $\Delta \mathbf{W}^* / (-\eta)$ | Geometric Meaning and Limitations |
| :--- | :--- | :--- | :--- |
| **Normalized SGD / SGDM** | Frobenius norm $\|\Delta \mathbf{W}\|_F$ | $\mathbf{M}_t / \|\mathbf{M}_t\|_F$ | Caps only the sum of squared entries; singular directions update unevenly in proportion to raw gradient magnitudes |
| **SignSGD / AdamW** | Element-wise infinity norm $\|\Delta \mathbf{W}\|_\infty = \max_{i,j} |\Delta W_{ij}|$ | $\operatorname{sign}(\mathbf{M}_t)$ (AdamW adds per-coordinate variance normalization) | Splits a matrix into $mn$ independent scalars; fixing $\|\Delta \mathbf{W}\|_\infty$ does not directly bound output perturbations of a hidden linear map |
| **Muon** | Matrix spectral norm (induced $L_2$ operator norm) $\|\Delta \mathbf{W}\|_2 = \sigma_{\max}(\Delta \mathbf{W})$ | $\operatorname{msign}(\mathbf{M}_t) = \mathbf{U}\mathbf{V}^\top$ | Directly bounds worst-case output perturbation $\|\Delta \mathbf{y}\|_2 \le \|\Delta \mathbf{W}\|_2 \|\mathbf{x}\|_2$ for $\mathbf{y} = \mathbf{W}\mathbf{x}$ |

For a hidden linear projection $\mathbf{y} = \mathbf{W}\mathbf{x}$, input activations $\mathbf{x}$ and output activations $\mathbf{y}$ lie near Euclidean spheres under RMSNorm / LayerNorm. The output shift induced by a weight update $\Delta \mathbf{W}$ obeys:

$$
\|\Delta \mathbf{y}\|_2 = \|\Delta \mathbf{W}\,\mathbf{x}\|_2 \le \|\Delta \mathbf{W}\|_2 \cdot \|\mathbf{x}\|_2
$$

Equality holds when $\mathbf{x}$ aligns with the top right singular vector of $\Delta \mathbf{W}$. Thus, the tightest measure for controlling per-step feature perturbation is the matrix spectral norm $\|\Delta \mathbf{W}\|_2$, rather than the element-wise $L_\infty$ or Frobenius norm.

### 1.2 Deriving $\operatorname{msign}(\mathbf{M}_t)$ from Spectral Steepest Descent

Let the reduced SVD of the momentum matrix $\mathbf{M}_t \in \mathbb{R}^{m \times n}$ be $\mathbf{M}_t = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^\top$, where $\mathbf{U} \in \mathbb{R}^{m \times r}$ and $\mathbf{V} \in \mathbb{R}^{n \times r}$ have orthonormal columns, and $\mathbf{\Sigma} = \operatorname{diag}(\sigma_1, \dots, \sigma_r)$ with $\sigma_1 \ge \dots \ge \sigma_r > 0$.

Substituting $\mathbf{M}_t = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^\top$ into the objective inner product and applying cyclic invariance of the trace gives:

$$
\left\langle \mathbf{M}_t,\, \Delta \mathbf{W} \right\rangle_F = \operatorname{tr}\!\left(\mathbf{V}\mathbf{\Sigma}\mathbf{U}^\top \Delta \mathbf{W}\right) = \operatorname{tr}\!\left(\mathbf{\Sigma}\, \mathbf{U}^\top \Delta \mathbf{W} \mathbf{V}\right) = \sum_{i=1}^{r} \sigma_i \left(\mathbf{U}^\top \Delta \mathbf{W} \mathbf{V}\right)_{ii}
$$

Because $\mathbf{U}$ and $\mathbf{V}$ have orthonormal columns, any matrix $\Delta \mathbf{W}$ with $\|\Delta \mathbf{W}\|_2 \le \eta$ satisfies $\|\mathbf{U}^\top \Delta \mathbf{W} \mathbf{V}\|_2 \le \|\Delta \mathbf{W}\|_2 \le \eta$, so every diagonal entry satisfies $\left|(\mathbf{U}^\top \Delta \mathbf{W} \mathbf{V})_{ii}\right| \le \eta$. This yields the lower bound (reflecting that the dual norm of the spectral norm is the nuclear norm $\|\mathbf{M}_t\|_* = \sum_{i=1}^r \sigma_i$):

$$
\left\langle \mathbf{M}_t,\, \Delta \mathbf{W} \right\rangle_F \ge -\eta \sum_{i=1}^{r} \sigma_i = -\eta \|\mathbf{M}_t\|_*
$$

Equality is attained if and only if $(\mathbf{U}^\top \Delta \mathbf{W} \mathbf{V})_{ii} = -\eta$ for all $i = 1, \dots, r$. Among all solutions satisfying this condition and $\|\Delta \mathbf{W}\|_2 \le \eta$, the minimum Frobenius-norm solution is:

$$
\Delta \mathbf{W}^* = -\eta\, \mathbf{U}\mathbf{V}^\top = -\eta\, \operatorname{msign}(\mathbf{M}_t)
$$

where the matrix sign function (polar factor) can be written equivalently as:

$$
\operatorname{msign}(\mathbf{M}) = \mathbf{U}\mathbf{V}^\top = \left(\mathbf{M}\mathbf{M}^\top\right)^{-1/2} \mathbf{M} = \mathbf{M}\left(\mathbf{M}^\top \mathbf{M}\right)^{-1/2}
$$

Geometrically, $\operatorname{msign}(\mathbf{M})$ is also the nearest semi-orthogonal matrix to $\mathbf{M}$ under the Frobenius norm:

$$
\operatorname{msign}(\mathbf{M}) = \arg\min_{\mathbf{O}^\top \mathbf{O} = \mathbf{I} \;\text{or}\; \mathbf{O}\mathbf{O}^\top = \mathbf{I}} \|\mathbf{O} - \mathbf{M}\|_F
$$

It normalizes every nonzero singular value of the momentum matrix to $1$ while leaving the left and right singular subspaces $(\mathbf{U}, \mathbf{V})$ intact.

### 1.3 Connection to Shampoo and the Geometry of Flattening the Singular Spectrum

Muon has a direct algebraic connection to the second-order preconditioner Shampoo (Gupta et al., 2018). Shampoo maintains running left and right gradient outer-product accumulators $\mathbf{L}_t = \sum_{s \le t} \mathbf{G}_s \mathbf{G}_s^\top$ and $\mathbf{R}_t = \sum_{s \le t} \mathbf{G}_s^\top \mathbf{G}_s$, updating along $\mathbf{L}_t^{-1/4} \mathbf{G}_t \mathbf{R}_t^{-1/4}$.

Dropping historical accumulation and taking the instantaneous preconditioners of the current momentum $\mathbf{M}_t = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^\top$—namely $\mathbf{L} = \mathbf{M}_t \mathbf{M}_t^\top$ and $\mathbf{R} = \mathbf{M}_t^\top \mathbf{M}_t$—reduces the Shampoo update directly to:

$$
\left(\mathbf{M}_t \mathbf{M}_t^\top\right)^{-1/4} \mathbf{M}_t \left(\mathbf{M}_t^\top \mathbf{M}_t\right)^{-1/4}
= \left(\mathbf{U}\mathbf{\Sigma}^{-1/2}\mathbf{U}^\top\right)\left(\mathbf{U}\mathbf{\Sigma}\mathbf{V}^\top\right)\left(\mathbf{V}\mathbf{\Sigma}^{-1/2}\mathbf{V}^\top\right)
= \mathbf{U}\mathbf{V}^\top
= \operatorname{msign}(\mathbf{M}_t)
$$

In other words, Muon is equivalent to applying memoryless, instantaneous Shampoo to Nesterov momentum—eliminating the memory and compute overhead of storing and inverting $m \times m$ and $n \times n$ preconditioner matrices.

In actual Transformer training, hidden-layer gradients and momenta are often nearly low-rank: the top few singular directions hold most of the energy while long-tail directions are drowned out. SGD and AdamW still step predominantly along the leading directions, whereas $\operatorname{msign}$ equalizes all active singular values and amplifies updates along orthogonal tail directions. The Moonlight paper (arXiv:2502.16982 §3.4) quantifies this with normalized singular value entropy (SVD Entropy):

$$
H(\sigma) = -\frac{1}{\log n} \sum_{i=1}^{n} \frac{\sigma_i^2}{\sum_{j=1}^n \sigma_j^2} \log \frac{\sigma_i^2}{\sum_{j=1}^n \sigma_j^2}
$$

At the 1.2T-token pre-training checkpoint, more than $90\%$ of weight matrices in Moonlight exhibited higher SVD entropy under Muon than under an identically configured AdamW baseline, with the gap widest on MoE router gating matrices—confirming that Muon keeps updating weights across a broader set of singular directions.

## 2. Low-Precision Numerical Computation of `msign`: Newton-Schulz and Polar Express

Running exact SVD on every weight matrix at every step costs $O(mn\min(m, n))$ and maps poorly to GPU Tensor Cores (Polar Express benchmarks report that calling `torch.linalg.svd` roughly doubles per-step wall-clock time). Muon is practical at pre-training scale because a handful of low-precision (BF16) matrix multiplications can approximate $\operatorname{msign}(\mathbf{M}_t)$ accurately enough.

### 2.1 Quintic Odd Polynomial Iteration, Frobenius Prescaling, and Wide-Matrix Transposition

For any odd real polynomial $p(x) = a x + b x^3 + c x^5$ applied to $\mathbf{X} = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^\top$ with Gram matrix $\mathbf{A} = \mathbf{X}\mathbf{X}^\top = \mathbf{U}\mathbf{\Sigma}^2\mathbf{U}^\top$:

$$
p(\mathbf{X}) = a \mathbf{X} + b \left(\mathbf{X}\mathbf{X}^\top\right)\mathbf{X} + c \left(\mathbf{X}\mathbf{X}^\top\right)^2 \mathbf{X} = \mathbf{U}\, p(\mathbf{\Sigma})\, \mathbf{V}^\top
$$

Odd polynomials preserve the left and right singular vectors $(\mathbf{U}, \mathbf{V})$ exactly while mapping each singular value independently via $\sigma_{k+1} = p_k(\sigma_k)$. Constructing polynomials $p_1, \dots, p_T$ whose composition $p_T \circ \dots \circ p_1(x)$ approximates $1$ on $[\ell, 1]$ allows approximate orthogonalization using nothing but GEMMs.

Practical implementations apply two standard pre-transforms:

1. **Wide-matrix transposition**: Given $\mathbf{G} \in \mathbb{R}^{m \times n}$, if $m > n$, transpose to $\mathbf{X} \in \mathbb{R}^{s \times l}$ (where $s = \min(m, n)$ is the short side and $l = \max(m, n)$ is the long side) so the Gram matrix $\mathbf{A}_k = \mathbf{X}_k \mathbf{X}_k^\top$ stays at the smaller size $s \times s$ rather than $l \times l$, then transpose back after iteration.
2. **Frobenius norm prescaling**: Set $\mathbf{X}_0 = \mathbf{X} / (\|\mathbf{X}\|_F + \varepsilon)$ (Keller Jordan and Moonlight use $\varepsilon = 10^{-7}$). Because $\sigma_{\max}(\mathbf{X}) \le \|\mathbf{X}\|_F$ for every matrix, this cheap normalization guarantees all initial singular values fall inside the convergence interval $(0, 1]$ without running power iterations to estimate $\sigma_{\max}$.

Then $T$ steps (typically $T = 5$) of quintic iteration execute entirely in `bfloat16`:

$$
\mathbf{A}_k = \mathbf{X}_k \mathbf{X}_k^\top, \qquad \mathbf{B}_k = b_k \mathbf{A}_k + c_k \mathbf{A}_k^2, \qquad \mathbf{X}_{k+1} = a_k \mathbf{X}_k + \mathbf{B}_k \mathbf{X}_k
$$

### 2.2 Evolution of Polynomial Coefficients: Classical Padé, Keller Jordan, and Polar Express

Under a fixed $T = 5$ compute budget, the choice of coefficients $(a_k, b_k, c_k)$ has evolved through four generations, moving from local high-order convergence to global minimax optimality:

1. **Classical quintic Padé / Newton-Schulz**: Uses fixed coefficients $(a, b, c) = (\frac{15}{8}, -\frac{10}{8}, \frac{3}{8}) = (1.875, -1.25, 0.375)$, satisfying $p(1)=1$ and $p'(1)=p''(1)=0$. It achieves cubic local convergence near $x = 1$, but its slope at the origin is only $1.875$—after Frobenius prescaling, small singular values (around $10^{-3}\text{--}10^{-2}$) barely move in 5 steps.
2. **Keller Jordan fixed quintic coefficients**: `KellerJordan/Muon` (`f98f1cacc0`) selects fixed $(a, b, c) = (3.4445, -4.7750, 2.0315)$, deliberately trading exact convergence at $x = 1$ for a steeper origin slope of $3.4445$ so 5 iterations rapidly lift small singular values. Mapped outputs oscillate slightly within roughly $[0.68, 1.15]$, which the reference documentation notes does not hurt training quality.
3. **Per-step tuned coefficients (`modded-nanogpt` / numerical search)**: Allows each of the 5 steps to use distinct coefficients—steeper initial slopes (e.g., $a_1 = 4.0848$) pull up tail singular values quickly, while the last two steps narrow the slope ($a_4 = 2.8769, a_5 = 2.8366$) to flatten oscillations. Jianlin Su systematically analyzed per-step parameterization and numerical coefficient search in his May 2025 blog post on Newton-Schulz iterations for `msign` (Part 1, `spaces.ac.cn/archives/10922`).
4. **Polar Express (per-step minimax optimal polynomials, arXiv:2505.16932)**: Amsel et al. proved that for minimizing worst-case composite approximation error $\min_{p_1,\dots,p_T} \max_{x \in [\ell, 1]} |1 - (p_T \circ \dots \circ p_1)(x)|$, **greedily solving for the single-step minimax odd polynomial at each step is globally optimal** (each step is solved offline in FP64 via the equioscillation theorem and the Remez algorithm; Jianlin Su also walked through this derivation in Part 2 of his series).

Polar Express also resolves two numerical pitfalls specific to finite `bfloat16` precision:

- **Upper-bound rounding overflow (Safety Factor)**: BF16 machine epsilon is $\epsilon_{\text{mach}} = 2^{-8} \approx 3.91 \times 10^{-3}$; rounding errors can push individual singular values slightly above the current upper bound $u_t$, where the quintic polynomial diverges rapidly. Polar Express replaces all polynomials except the last with $p_t(\cdot / 1.01)$ and multiplies the initial prescaling denominator by $1.01$, providing a $1\%$ safety margin.
- **Precision loss from non-monotonic oscillation (Cushion)**: When $\ell_t \ll u_t$, pure minimax polynomials oscillate violently inside the interval and can drive larger singular values near $0$ or even flip their sign. During offline solving, Polar Express cushions the lower bound via $\max(\ell_t, c_{\text{cushion}} u_t)$ ($u_t / 10$ in the paper's pseudocode; $c_{\text{cushion}} \approx 0.02407$, $\ell_1 = 10^{-3}$ in the official implementation) to damp early undershoot.

The table below compares all four 5-step coefficient sets using the Section 6 verification script across both the scalar interval $[10^{-3}, 0.99]$ (the regime tail singular values land in after Frobenius prescaling) and an ill-conditioned $64 \times 64$ matrix (geometrically spaced singular values on $[10^{-3}, 1]$, condition number $\kappa = 10^3$):

| Method | 5-Step Quintic Coefficients $(a_k, b_k, c_k)$ | Max Error on $[10^{-3}, 0.99]$ $\max\|1 - p_5(x)\|$ | Tail Lift $p_5(10^{-3})$ | $64\times 64$ Matrix ($\kappa=10^3$) BF16 Singular Range / Median | Relative Frobenius Error (FP32 / BF16) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Classical Quintic NS** | Fixed $(1.875, -1.25, 0.375)$ × 5 | $0.9768$ | $0.0232$ | $[0.010, 1.001]$ / $0.316$ | $0.676$ / $0.676$ |
| **Keller Jordan** | Fixed $(3.4445, -4.7750, 2.0315)$ × 5 | $0.5295$ | $0.4705$ | $[0.177, 1.201]$ / $0.844$ | $0.312$ / $0.317$ |
| **Modded-NanoGPT** | $(4.0848,-6.8946,2.9270) \to \dots \to (2.8366,-3.0525,1.2012)$ | $0.5250$ | $0.4750$ | $[0.197, 1.146]$ / $0.991$ | $0.269$ / $0.276$ |
| **Polar Express** | Offline Remez per step ($a_1 \approx 8.29 \to a_5 \approx 2.30$, with $1.01$ safety factor) | **$0.1537$** | **$0.8463$** | **$[0.366, 1.127]$ / $0.986$** | **$0.167$ / $0.185$** |

At the exact same 5-step compute cost, Modded-NanoGPT flattens oscillations very tightly on $[0.01, 0.99]$ (max error $0.0318$), yet still falls back to $0.475$ at $10^{-3}$. Polar Express balances error globally for $\ell = 10^{-3}$, cutting worst-case deviation across $[10^{-3}, 0.99]$ to $0.1537$ and lowering BF16 relative Frobenius error on the ill-conditioned matrix from Keller Jordan's $0.317$ to $0.185$ (only $+0.018$ above FP32). Ablations in the Polar Express paper also confirm that in LLM pre-training, pushing beyond $5\text{--}6$ iterations to $30$ steps or exact SVD yields no further validation loss improvement.

![End-to-end Muon update pipeline and comparison of singular-value spectral mapping curves for three 5-step quintic polynomials](./assets/muon-msign-spectral-pipeline.svg)

### 2.3 FLOPs Accounting and SYRK Kernel Acceleration

For a single linear weight of shape $m \times n$ ($s = \min(m, n)$, $l = \max(m, n)$), each quintic step executes three GEMMs: $\mathbf{A} = \mathbf{X}\mathbf{X}^\top$ ($2 s^2 l$ FLOPs), $\mathbf{A}^2$ ($2 s^3$ FLOPs), and $\mathbf{B}\mathbf{X}$ ($2 s^2 l$ FLOPs), totaling $2(2 s^2 l + s^3)$ FLOPs. Over $T$ steps:

$$
\text{FLOPs}_{\text{NS}} = 2 T s^2 (2l + s) \le 6 T s^2 l
$$

For the same layer in one forward-plus-backward pass over a global batch of $B_{\text{tok}}$ tokens, matrix multiplication FLOPs are $\text{FLOPs}_{\text{fwd+bwd}} = 6 B_{\text{tok}} s l$. Their ratio obeys the upper bound:

$$
\frac{\text{FLOPs}_{\text{NS}}}{\text{FLOPs}_{\text{fwd+bwd}}} = \frac{2 T s^2 (2l + s)}{6 B_{\text{tok}} s l} \le \frac{T \cdot s}{B_{\text{tok}}}
$$

Plugging in realistic LLM pre-training numbers puts the overhead in perspective:

- **Medium batch ($s = 4096, B_{\text{tok}} = 4 \times 10^6, T = 5$)**: Extra FLOPs are at most $\frac{5 \times 4096}{4 \times 10^6} \approx 0.51\%$;
- **Very large batch (e.g., Kimi K2, $s = 7168, B_{\text{tok}} = 67 \times 10^6, T = 5$)**: Extra FLOPs fall to $\approx 0.05\%$.

Furthermore, both $\mathbf{X}\mathbf{X}^\top$ and $\mathbf{A}^2$ produce symmetric matrices. NVIDIA's `emerging_optimizers` library (wired into `NVIDIA/Megatron-LM` `9c48e9786a` via `--muon-use-syrk`) supplies a Triton-based symmetric rank-$k$ update kernel (SYRK / `batched_tsyrk_ex`) that computes only one triangle and mirrors it back, halving the FLOPs of both Gram multiplications and cutting per-step compute from $2(2s^2 l + s^3)$ down to $3 s^2 l + s^3$.

## 3. Scaling Details and Stability Control for Large-Scale LLM Pre-Training

Keller Jordan's original Muon performed well on small NanoGPT runs, but Moonshot AI's scaling studies in Moonlight (arXiv:2502.16982) and Kimi K2 (arXiv:2507.20534) showed that scaling to billions or trillions of parameters and trillions of tokens requires four additional mechanisms.

### 3.1 Match RMS Shape Scaling: Why Multiply by $0.2\sqrt{\max(A, B)}$

For any $A \times B$ matrix of rank $r \le \min(A, B)$, the squared Frobenius norm of its exact polar factor $\mathbf{O} = \mathbf{U}_{[:,:r]}\mathbf{V}_{[:,:r]}^\top$ is:

$$
\|\mathbf{O}\|_F^2 = \operatorname{tr}\!\left(\mathbf{O}^\top \mathbf{O}\right) = \operatorname{tr}\!\left(\mathbf{V}_{[:,:r]} \mathbf{U}_{[:,:r]}^\top \mathbf{U}_{[:,:r]} \mathbf{V}_{[:,:r]}^\top\right) = \operatorname{tr}(\mathbf{I}_r) = r
$$

Its element-wise root-mean-square (Update RMS) is therefore exact (Moonlight Appendix A, Lemma 1):

$$
\operatorname{RMS}(\mathbf{O}) = \sqrt{\frac{\|\mathbf{O}\|_F^2}{AB}} = \sqrt{\frac{r}{AB}}
$$

In nearly all training steps the momentum matrix is full rank ($r = \min(A, B)$), simplifying to:

$$
\operatorname{RMS}(\mathbf{O}) = \sqrt{\frac{\min(A, B)}{AB}} = \frac{1}{\sqrt{\max(A, B)}}
$$

This creates a cross-shape imbalance: AdamW's empirical per-step update RMS stays consistently around $0.2\text{--}0.4$ regardless of matrix dimensions, whereas raw $\operatorname{msign}$ decays as $1/\sqrt{\max(A, B)}$. As a result:

- Wide FFN matrices (e.g., $[H, 4H]$) receive half the update RMS of square attention projections $[H, H]$, slowing their learning;
- Narrow projections (such as split GQA/MLA KV heads) receive oversized updates and oscillate more easily.

To keep update RMS consistent across every matrix shape—and directly reuse learning-rate and weight-decay schedules tuned for AdamW—Moonlight introduced **Match RMS scaling** (`match_rms_adamw`):

$$
\mathbf{W}_t = \mathbf{W}_{t-1} - \eta_t \left(0.2 \sqrt{\max(A, B)}\, \mathbf{O}_t + \lambda \mathbf{W}_{t-1}\right)
$$

Multiplying by $0.2\sqrt{\max(A, B)}$ anchors the effective update RMS near $0.2$ whether $(A, B)$ is square, wide, or tall. The three common scaling formulas across major frameworks compare as follows:

| Scaling Mode | Factor $\eta_{\text{adj}} / \eta$ | Theoretical Motivation and Use Case |
| :--- | :--- | :--- |
| **`original` (Keller Jordan)** | $\sqrt{\max(1, A/B)}$ | Controls the spectral map of tall matrices (output dim $A >$ input dim $B$); does not match AdamW step magnitudes, requiring a separate larger `lr` for Muon |
| **`match_rms_adamw` (Moonlight / Kimi)** | $0.2\sqrt{\max(A, B)}$ | Aligns update RMS across all shapes to AdamW's $\sim 0.2$, enabling direct reuse of AdamW `lr` and `weight_decay` schedules |
| **`spectral_unclamped` ($\mu$P spectral scaling)** | $\sqrt{A/B}$ | Enforces $\mu$P feature-update scaling $\|\Delta \mathbf{W}\|_2 \propto \sqrt{d_{\text{out}} / d_{\text{in}}}$ for zero-shot hyperparameter transfer across model widths |

In compute-optimal scaling comparisons, Moonlight (arXiv:2502.16982 §3.2) measured that Muon reaches the same validation loss as tuned AdamW using **roughly $52\%$ of the training FLOPs** ($\approx 2\times$ compute efficiency). Essential AI (arXiv:2505.02222) further demonstrated Muon's value at very large batch sizes: past AdamW's Critical Batch Size, Muon preserves higher data efficiency, pushing out the Pareto frontier between training wall-clock time and total compute.

### 3.2 Decoupled Weight Decay and the Weight Spectral Norm Bound

Keller Jordan's initial short runs omitted weight decay. In an 800M-parameter / 100B-token over-training experiment ($\approx 5\times$ Chinchilla-optimal tokens), Moonlight observed that Muon without weight decay drops faster early on, but weight and activation RMS grow steadily toward BF16 precision limits until AdamW overtakes it in mid-to-late training.

Adding AdamW-style decoupled weight decay produces the recursion:

$$
\mathbf{W}_t = (1 - \eta_t \lambda)\mathbf{W}_{t-1} - \eta_t \alpha\, \mathbf{O}_t
$$

where $\alpha = 0.2\sqrt{\max(A, B)}$ is the shape scale factor (or $\alpha = 1$ if absorbed into the effective learning rate). Taking the spectral norm $\|\cdot\|_2$ on both sides and applying the triangle inequality with $\|\mathbf{O}_t\|_2 = 1$:

$$
\|\mathbf{W}_t\|_2 \le (1 - \eta_t \lambda)\|\mathbf{W}_{t-1}\|_2 + \eta_t \alpha
$$

Unrolling under constant learning rate $\eta$ ($0 < \eta\lambda < 1$) yields a deterministic upper bound on the weight spectral norm:

$$
\|\mathbf{W}_t\|_2 \le (1 - \eta\lambda)^t \|\mathbf{W}_0\|_2 + \frac{\alpha}{\lambda}\left(1 - (1 - \eta\lambda)^t\right) \;\xrightarrow{t \to \infty}\; \frac{\alpha}{\lambda}
$$

Even if every single update aligned adversarially along the exact same singular direction, decoupled weight decay strictly bounds $\|\mathbf{W}_t\|_2$ below $\alpha / \lambda$ (in practice, stochastic directions are nearly orthogonal, so steady-state weight RMS settles even lower, scaling as $\sqrt{\eta / \lambda}$). Moonlight Appendix D also notes that keeping weight decay enabled on 1D `RMSNorm` gain parameters $\gamma$ helps prevent runaway residual-stream activation RMS in deep networks.

### 3.3 Parameter Grouping Boundaries and Splitting Fused Projections

Muon applies only to dense 2D hidden-layer weights; modern pre-training runs almost always use a hybrid "Muon + AdamW" setup:

| Parameter Category | Recommended Optimizer | Engineering and Mathematical Rationale |
| :--- | :---: | :--- |
| Attention Q/K/V/O projections, MLP weights, MoE expert weights & router gates | **Muon** | Dense 2D linear operators where spectral norm bounds directly control feature perturbation; MoE routers benefit from higher SVD entropy |
| Token Embedding tables | **AdamW** | Sparsely updated per token under a Zipf frequency distribution; applying global `msign` across the full vocabulary couples rare and frequent token subspaces |
| LM Head output projection | **AdamW** | Output dimension equals vocabulary size $V$ with gradient variances spanning orders of magnitude; per-coordinate adaptive step sizes are more stable |
| 1D parameters (Biases, RMSNorm / LayerNorm $\gamma$) | **AdamW** | 1D vectors have no 2D singular spectrum |
| Higher-D conv kernels (e.g., 4D Conv) | **Muon (reshaped if needed)** | If used, flatten trailing dims to `[C_out, C_in * kH * kW]` before `msign` and reshape back |

Another easily overlooked detail is **whether fused linear projections should be split prior to `msign`**. To improve forward/backward GEMM efficiency, frameworks routinely concatenate $W_Q, W_K, W_V$ into a single `[3H, H]` tensor, fuse SwiGLU Gate and Up into `[2 d_ff, H]`, or fuse MLA `wkv_a` into `[d_kv_lora + d_rope, H]`.

Feeding a concatenated tensor directly into `msign` causes two side effects: first, singular vectors of semantically distinct projections couple inside $\mathbf{X}\mathbf{X}^\top$; second, $\max(A, B)$ in Match RMS is computed on the concatenated shape, altering each logical submatrix's effective step size. Production frameworks therefore support logical splitting:

- `NVIDIA/Megatron-LM` (`9c48e9786a`) exposes `split_qkv=True` (splitting into logical Q/K/V projections) and finer-grained `split_qkv_per_head=True` (splitting per attention head) in `TensorParallelMuon`;
- `pytorch/torchtitan` (`dc6e0d7810`) uses `BlockShard(dim=0, block_sizes=(...))` in `DistMuon` to declare uneven logical blocks for `wkv_a` (e.g., `(512, 64)`), `wq_b`, and `wkv_b`, orthogonalizing and shape-scaling each logical block independently.

### 3.4 Attention Logit Explosion, MuonClip (QK-Clip), and Architectural Counterparts

Even with weight decay and Match RMS in place, scaling Muon further (to a 9B-active / 53B-total MoE and the 1.04T-parameter Kimi K2) exposed **attention logit explosion** more frequently than AdamW: maximum dot-product scores $\max_{i,j} \frac{1}{\sqrt{d}} \mathbf{Q}_i^h (\mathbf{K}_j^h)^\top$ on individual heads rapidly climbed past $1000$ early in training, causing Softmax saturation, gradient spikes, and divergence.

Conventional mitigations run into limits under Multi-head Latent Attention (MLA): logit soft-capping clips forward outputs without curbing weight growth, while standard QK-Norm requires normalizing full per-head Key vectors, which MLA avoids materializing during weight-absorption inference. Kimi K2 (arXiv:2507.20534 §2.1) addressed this with **MuonClip (Muon + QK-Clip)**:

1. **Track per-head max logits in forward**: Without altering forward or backward math, record each attention head $h$'s global max score across the batch (via `AllReduce(MAX)` over DP/CP; see `megatron/core/optimizer/qk_clip.py`):
   $$
   S_{\max}^h = \frac{1}{\sqrt{d}} \max_{\mathbf{X} \in B} \max_{i, j} \mathbf{Q}_i^h \left(\mathbf{K}_j^h\right)^\top
   $$
2. **Rescale only outlier heads after the optimizer step**: Compute $\gamma_h = \min(1, \tau / S_{\max}^h)$ only for heads exceeding threshold $\tau$ ($\tau = 100$ in Kimi K2), leaving healthy heads untouched.
   - **Standard MHA**: Rescale the head's Q and K weights according to balance factor $\alpha$ (default $0.5$):
     $$
     \mathbf{W}_q^h \leftarrow \gamma_h^{\alpha}\, \mathbf{W}_q^h, \qquad \mathbf{W}_k^h \leftarrow \gamma_h^{1-\alpha}\, \mathbf{W}_k^h
     $$
   - **MLA**: Scale only head-private projections, **leaving the cross-head shared RoPE Key branch $\mathbf{W}_{kr}$ untouched** so healthy heads are unaffected:
     $$
     \mathbf{W}_{qc}^h \leftarrow \sqrt{\gamma_h}\, \mathbf{W}_{qc}^h, \qquad \mathbf{W}_{kc}^h \leftarrow \sqrt{\gamma_h}\, \mathbf{W}_{kc}^h, \qquad \mathbf{W}_{qr}^h \leftarrow \gamma_h\, \mathbf{W}_{qr}^h
     $$

On the next step, both content and RoPE dot products for head $h$ scale strictly by $\gamma_h$, pulling the maximum logit back near $\tau$. Across Kimi K2's 15.5T-token pre-training run, max logits stayed below $100$ early on, naturally settled into a safe band after roughly $30\%$ of steps, and produced zero loss spikes.

DeepSeek-V4 offers an instructive architectural contrast (see [DeepSeek-V4 Hybrid Attention Mechanism Breakdown](#/post/deepseek-v4-csa-hca-hybrid-attention)): after moving away from classic MLA latent expansion toward a single-head shared `K = V` base, it applies parameter-free `RMSNorm` to per-head expanded Queries and weighted `RMSNorm` to shared KV. Because both vectors entering the dot product are norm-bounded structurally, training with Muon requires no QK-Clip hook. The two approaches represent distinct systems tradeoffs: QK-Clip is an optimizer-side stability patch with zero architectural changes and zero inference overhead, whereas weightless Query RMSNorm builds norm control natively into a clean-slate architecture.

### 3.5 Extensions: Singular Value Clipping (`mclip`) via `msign` and Streaming Power Iteration

When triggered, QK-Clip multiplies an entire head's weight matrix by a uniform scalar $\gamma_h$, shrinking normal singular values alongside outlier ones. A sharper formulation is direct **singular value clipping (`mclip`)**, which truncates only singular values above an upper bound while leaving all others untouched:

$$
\operatorname{mclip}_{[0, 1]}(\mathbf{M}) = \mathbf{U}\, \min(\mathbf{\Sigma}, 1)\, \mathbf{V}^\top
$$

In his two-part analysis on computing `mclip` via `msign` (`spaces.ac.cn/archives/11006`, `11024`), Jianlin Su used the scalar identity $\min(x, 1) = \frac{1}{2}[x + 1 - (x - 1)\operatorname{sign}(x - 1)]$ to express `mclip` using matrix multiplications and `msign`, and then removed nested `msign` truncation errors in Part 2. Because `mclip` caps outlier singular values without boosting tiny tail singular values up to $1$, this property is also directly useful in low-SNR post-training (Section 4.3).

However, deriving `mclip` also exposes a structural limitation of Newton-Schulz polynomial iteration: **it is tightly specialized to the single function $\operatorname{msign}$**. Extending it to arbitrary spectral functions $f(\mathbf{\Sigma})$, spectral-ball projections, or manifold retractions requires intricate algebraic identities or custom polynomials. Addressing this boundary, Jianlin Su's 2026 series on streaming power iteration for Muon (`spaces.ac.cn/archives/11654` onward) proposes amortizing SVD across training steps: exploiting the slow drift of momentum matrices between consecutive steps, it caches the previous singular subspace as a warm start and runs only a few power iterations with fast QR (such as shifted Cholesky QR) per step—explicitly approximating the full SVD at tractable cost and opening the door to general spectral optimizers.

## 4. Regime Boundaries: Why Muon Fits Pre-Training but Often Destabilizes RL

While Muon delivers faster loss convergence and roughly $2\times$ compute efficiency in large-scale pre-training, porting the exact same recipe straight into reinforcement learning (RL, such as PPO / GRPO / RLVR) frequently leads to policy drift, KL spikes, or accuracy collapse. This contrast is not merely hyperparameter sensitivity; it stems from structural differences in gradient signal-to-noise ratio (SNR), effective rank, and update magnitude stability between pre-training and RL.

### 4.1 Mathematical Mechanism: Spectral Whitening and Tail Noise Amplification at Low SNR

Decompose the current momentum matrix into true optimization signal plus stochastic estimation noise:

$$
\mathbf{M}_t = \mathbf{S}_t + \mathbf{E}_t = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^\top = \sum_{i=1}^{r} \sigma_i \mathbf{u}_i \mathbf{v}_i^\top
$$

The spectral steepest-descent update $\operatorname{msign}(\mathbf{M}_t) = \mathbf{U}\mathbf{V}^\top = \sum_{i=1}^{r} (\sigma_i^{-1} \cdot \sigma_i) \mathbf{u}_i \mathbf{v}_i^\top$ scales the $i$-th singular component by $1/\sigma_i$, equalizing every nonzero singular value to $1$ (**uniform spectral whitening**). The exact same operator behaves oppositely across the two regimes:

- **Pre-training (high SNR, dense supervision)**: Global batches span millions to tens of millions of tokens, and every token provides a dense cross-entropy gradient. Per-step gradient SNR, $\operatorname{SNR}(\mathbf{G}) := \|\mathbb{E}[\mathbf{G}]\|_F^2 / \mathbb{E}[\|\mathbf{G} - \mathbb{E}[\mathbf{G}]\|_F^2]$, is high, so medium and small singular values $\sigma_i$ largely represent ill-conditioned but genuine long-tail features. Rescaling by $1/\sigma_i$ acts as spectral preconditioning, breaking the dominance of the top few directions, raising weight SVD entropy, and accelerating loss reduction.
- **RL (low SNR, sparse low-rank signal)**: Outcome-reward post-training (GRPO / PPO / RLVR) supplies far sparser supervision. Fan et al. (arXiv:2605.19282 §4 & Appendix C) derived and measured the per-step gradient SNR gap between SFT and GRPO, identifying three variance amplifiers:
  1. **Trajectory-level sparse supervision and degenerate groups**: Dense per-token cross-entropy collapses into a scalar trajectory reward; when prompts are too hard (success rate $p \to 0$) or too easy ($p \to 1$), identical within-group rewards drive advantages to zero and effective SNR drops as $\kappa_g(p) \approx p(1-p)$;
  2. **Off-policy importance-sampling variance inflation**: As policy $\pi_\theta$ drifts from sampling policy $\pi_{\mathrm{old}}$, gradient variance scales by $(1 + \chi^2)$, where $\chi^2 = \mathbb{E}_{\pi_{\mathrm{old}}}[r_{i,t}^2] - 1$;
  3. **Policy-ratio clipping attenuating signal**: At PPO/GRPO clipping fraction $\alpha$, effective SNR shrinks by another factor of $(1 - \alpha)$.

In this low-SNR regime, the true policy gradient $\mathbf{S}_t$ is sparse and concentrated in a few leading singular directions (low-rank), whereas medium-to-small tail singular values are dominated by Monte Carlo rollout variance and advantage noise $\mathbf{E}_t$. Scaling by $1/\sigma_i$ promotes noise-dominated tail subspaces to equal footing with the true signal. Even 5-step Newton-Schulz or Polar Express—despite finite polynomial decay at near-zero singular values—relies on steep origin slopes ($a_1 \in [3.44, 8.29]$, lifting $10^{-3}$ singular values up to $0.47\text{--}0.85$ as seen in Section 2.2) designed for pre-training, and therefore still amplifies tail noise heavily.

Update-spectrum diagnostics from Ruan et al. (arXiv:2607.16169) on Qwen2.5-1.5B GRPO confirm this directly: raw momentum before preconditioning is low-rank under both AdamW and Muon, yet AdamW's applied update retains a normalized stable rank $\bar{r}_{\mathrm{st}}(\mathbf{X}) = \|\mathbf{X}\|_F^2 / (\|\mathbf{X}\|_2^2 \min(m, n))$ of only **$0.015$**, whereas Muon flattens it to **$0.585\text{--}0.635$**, spreading update energy across a wide band of tail directions.

The Section 6 reference script constructs a controlled $64 \times 64$ matrix $\mathbf{M} = \mathbf{S} + \mathbf{E}$ comparing a high-rank, high-SNR pre-training regime ($r=56$, ill-conditioned singular values in $[0.2, 4.0]$, $\mathrm{SNR}=25$) against a low-rank, low-SNR sparse RL regime ($r=4$, singular values $[4.0, 2.5, 1.8, 1.2]$, $\mathrm{SNR}=1.0$):

| Spectral Mapping Operator | Pre-Training $\cos(\mathbf{D}, \operatorname{msign}(\mathbf{S}))$ | Pre-Training Noise Subspace Energy | RL $\cos(\mathbf{D}, \mathbf{S})$ | RL Noise Subspace Energy | Spectral Behavior |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Raw momentum $\mathbf{M}$** | $0.754$ | $0.8\%$ | $0.711$ | $49.4\%$ | Preserves original spectrum; pre-training tail stays suppressed |
| **Exact $\operatorname{msign}$ (SVD)** | **$0.858$** | $17.9\%$ | **$0.218$** | **$94.6\%$** | Uniformly flattens to $1$; over $90\%$ of RL update energy falls into noise subspace |
| **5-step NS (Keller Jordan)** | $0.848$ | $17.0\%$ | $0.199$ | $95.1\%$ | Steep origin slope similarly amplifies tail noise |
| **5-step NS (Polar Express)** | **$0.860$** | $16.7\%$ | $0.216$ | $94.5\%$ | Near-optimal in pre-training, but amplifies low-SNR noise just like exact `msign` |
| **Singular clipping `mclip` ($\tau=2.0$)** | $0.818$ | $1.3\%$ | $0.538$ | $68.4\%$ | Caps oversized singular values without boosting small tail values to $1$ |
| **High-Pass NS (Pion, 2+3 steps)** | $0.328$ | $0.1\%$ | **$0.907$** | **$10.3\%$** | Actively suppresses tail noise, but discards real long-tail features in pre-training |

The reversal across regimes is stark. In the pre-training regime, `msign` and 5-step Polar Express raise cosine alignment with the ideal preconditioned direction $\operatorname{msign}(\mathbf{S})$ from $0.754$ to $0.860$ while keeping noise energy bounded. In the low-rank sparse RL regime, the exact same operators drop alignment with the true signal $\mathbf{S}$ from $0.711$ down to $0.199\text{--}0.218$ and push noise-subspace energy from $49.4\%$ up to $94.5\%\text{--}95.1\%$. Conversely, High-Pass NS cuts RL noise energy to $10.3\%$ but degrades pre-training alignment to $0.328$—showing that pre-training and RL place genuinely opposite demands on tail singular values.

### 4.2 Magnitude Stripping and Missing Per-Coordinate Variance Damping vs. AdamW

Alongside spectral tail amplification, two other structural differences between Muon and AdamW are magnified during RL:

1. **No per-coordinate second-moment variance damping**: AdamW tracks an exponential moving average of squared gradients $\mathbf{v}_t$, automatically scaling down noisy, oscillating coordinates via $1/(\sqrt{\mathbf{v}_t} + \epsilon)$. Muon drops the second moment to save memory, leaving high-variance coordinates without per-element historical damping.
2. **Complete stripping of raw gradient magnitude**: In RL batches where many prompt groups degenerate (all pass or all fail) or advantages are weak, the true gradient norm naturally shrinks. When $|\mathbf{m}_t| \ll \sqrt{\mathbf{v}_t}$, AdamW shrinks its effective update automatically. By contrast, Muon's $\operatorname{msign}(\mathbf{M}_t)$ (with Match RMS) locks every step's spectral norm near $1$ and element-wise RMS near $0.2$—taking a full-sized step regardless of how weak the batch's advantage signal is or how much noise it contains.

Because RL policies are highly sensitive to KL divergence, output entropy, and formatting constraints (such as structured tags and tool-call syntax), repeatedly injecting fixed-magnitude, spectrally whitened noise updates easily triggers KL spikes, entropy collapse, or format breakdown.

### 4.3 Pre-Training to Post-Training Handoffs, Empirical Evidence, and Selection Boundaries

Across recent papers and frontier model technical reports, Muon in post-training and RL is not a blanket failure—it works only inside clear boundary conditions:

1. **Pre-training to fine-tuning optimizer mismatch (Moonlight & Jianlin Su)**:
   Moonlight (arXiv:2502.16982 §3.5, Tables 6–7) ablated all four "Pre-Training × SFT" optimizer pairings on Moonlight-1.2T (`tulu-3-sft-mixture`, 2 epochs): `Muon-PT + Muon-SFT` scored highest overall (MMLU `55.7` / HumanEval `57.3` / MBPP `55.6` / GSM8K `68.0`), while switching optimizers across stages consistently hurt (`AdamW-PT + Muon-SFT` dropped to `62.1` on GSM8K vs. `64.6` for `AdamW-PT + AdamW-SFT`; `Muon-PT + AdamW-SFT` dropped to `50.2` on MMLU). Switching to Muon for SFT on the AdamW-pretrained `Qwen2.5-7B` also trailed AdamW across all four benchmarks (MMLU `70.8` vs. `71.4`, HumanEval `77.4` vs. `79.3`, MBPP `71.6` vs. `71.9`, GSM8K `85.8` vs. `89.8`). Jianlin Su (`spaces.ac.cn/archives/10739`, `11416`) attributes this to parameter geometry: Muon's full-rank orthogonal updates cultivate higher-effective-rank weights, whereas AdamW-pretrained checkpoints have lower effective rank, creating friction when switching mid-stream.
2. **Disclosed practices in frontier model technical reports**:
   - **Kimi K2 (arXiv:2507.20534 §3.2.4)**: Pre-trained with MuonClip and **explicitly continued using Muon in both SFT and RL**. Notably, it paired this with three strong stabilizers: a Muon-pretrained base (avoiding AdamW → Muon mismatch), a quadratic log-ratio regularizer $\left(r(x, y_i) - \bar{r}(x) - \tau \log\frac{\pi_\theta(y_i|x)}{\pi_{\mathrm{old}}(y_i|x)}\right)^2$ ($\tau > 0$) constraining policy drift, and a dense **PTX auxiliary loss** on high-quality text (offsetting sparse reward noise with per-token cross-entropy gradients) alongside length budgets and temperature decay.
   - **DeepSeek-V4 (arXiv:2606.19348), DeepSeek-V4.1-Flash (arXiv:2609.19969), and Kimi K3 (arXiv:2607.24653)**: All three reports explicitly disclose Muon variants in **pre-training** (mixed-NS Muon in DeepSeek-V4; Head-wise Muon on Queries and Sinkhorn-balanced updates on embeddings/LM head in DeepSeek-V4.1-Flash; Per-Head Muon + QK-Clip in Kimi K3), while **none of the three publicly discloses** whether RL keeps Muon or switches back to AdamW.
3. **Targeted RL empirical boundaries (Pion and Agentic RL studies)**:
   - **Single-turn RLVR collapse and High-Pass remedy (Fan et al., arXiv:2605.19282)**: Across 8 GRPO and GMPO settings on AdamW-pretrained Qwen3-1.7B / 4B (MATH500 and GSM8K), default Muon **collapsed in every run** (validation accuracy falling near $0$) while AdamW climbed steadily. The authors introduced **Pion**, replacing uniform whitening with a two-stage **High-Pass NS**: $k_p$ promotion steps using $f_p(\sigma) = 1.875\sigma - 1.25\sigma^3 + 0.375\sigma^5$ followed by $k_s$ suppression steps using $f_s(\sigma) = 2.5\sigma^3 - 1.5\sigma^5$. Because $f_s'(0) = 0$ removes the linear origin term, leading singular values anchor near $1$ while noisy tail singular values contract toward $0$, with optional per-head application preserving attention head specialization. At identical iteration cost, Pion eliminated collapse and outperformed AdamW across all 8 settings; its inverted low-pass ablation (`LPMuon`) failed to train, confirming that tail suppression is the decisive factor.
   - **Operating region in sparse-reward Agentic RL (Ruan et al., arXiv:2607.16169)**: Evaluating GRPO / GiGPO / GraphGPO with Qwen2.5-Instruct (0.5B–3B) on ALFWorld (and WebShop transfer) showed that Muon does not diverge unconditionally in RL. Under a shared low-variance KL penalty ($0.01$) and PPO clipping, high-LR Muon with Keller Jordan fan-in scaling ($3 \times 10^{-5}$, yielding hidden-layer update RMS $3.53\times$ larger than the AdamW $10^{-6}$ baseline) stayed stable and improved late-stage success rate while optimization headroom remained ample. Yet the boundary was equally clear: heuristic $10\times$-scaled low-LR Muon ($10^{-5}$) gave inconsistent gains; tuned-LR AdamW nearly matched high-LR Muon on 3B GraphGPO; and **under a full-budget RMS-matched control equalizing Muon's hidden-layer update magnitude to AdamW, Muon's advantage vanished or reversed** (GiGPO late success rate $0.255$ vs. AdamW $0.384$; normalized AUC $0.096$ vs. $0.153$). The gain was tied to the larger effective step size tolerated under fan-in scaling rather than an inherent superiority of uniform spectral whitening at low SNR.
4. **Truncated and clipped spectral alternatives (POME and `mclip` / MuCon)**:
   - **POME (Liu et al., arXiv:2510.06627)** leaves the training loop untouched and instead applies truncated SVD post-hoc to the weight delta $\Delta\mathbf{W} = \mathbf{W}_{\mathrm{ft}} - \mathbf{W}_{\mathrm{pre}}$—equalizing dominant directions while discarding noise-dominated tail singular values—yielding consistent gains on Qwen2.5-Math-7B / 72B RLHF ($+0.7 / +0.8$ average) and Dr.GRPO ($+2.1$ average, AIME24 $43.3\% \to 46.7\%$), corroborating from the weight-delta perspective that post-training tails are mostly noise.
   - **`mclip` (Jianlin Su) and MuCon (Albert Yi, arXiv:2605.26459)** replace $\operatorname{msign}$ with $\operatorname{mclip}_\tau(\mathbf{M}) = \mathbf{U}\operatorname{diag}(\min(\sigma_i, \tau))\mathbf{V}^\top$ (Frobenius projection onto the spectral ball $\{\mathbf{X}: \|\mathbf{X}\|_2 \le \tau\}$), capping only singular values above $\tau$ without boosting small values $\sigma_i \le \tau$. However, `MuCon` also notes that SVD-free matrix-function approximations become ill-conditioned for singular values near the threshold $\tau$, still requiring boundary regularization or stabilized spectral primitives in practice.

> [!TIP] Practical Selection Guide: Pre-Training vs. RL Optimizer Boundaries
> - **Safe default (switch back to AdamW for RL)**: If your base model was pre-trained with AdamW (most open-weight checkpoints), or if your workload is single-turn RLVR with small batches and high-variance sparse rewards, default to AdamW in RL to avoid optimizer mismatch and tail noise amplification.
> - **If testing Muon or spectral optimizers in RL, pair four safeguards**: (1) prefer continuing from a Muon-pretrained base; (2) enable explicit KL regularization and tight ratio clipping, enlarge effective rollout batches, filter zero-advantage degenerate groups, and mix in a dense PTX / SFT auxiliary loss where applicable; (3) split attention projections per head (`Per-Head`) and track clipping fraction, policy entropy, and format compliance on a small validation split rather than reusing pre-training LR ratios; (4) favor spectral operators that do not boost small tail singular values (such as Pion's High-Pass NS, `mclip` / MuCon, or post-hoc truncation via POME).

## 5. Distributed Muon Communication Architectures and Load Balancing

On a single GPU or small-scale DDP, Muon takes only a few dozen lines of code. Once training scales to N-D parallelism (TP + PP + EP + DP/ZeRO-1/FSDP), the tension between parameter sharding and global orthogonalization dominates system design.

### 5.1 Global Matrix Coupling: Why Newton-Schulz Cannot Run on Local Shards

Distributed training frameworks (ZeRO-1, FSDP2, TP) shard parameters, gradients, and optimizer states across GPUs so per-GPU memory scales down linearly with parallelism. AdamW composes effortlessly with sharding because every operation is strictly element-wise.

Muon's $\operatorname{msign}(\mathbf{M})$ is a **global nonlinear matrix operator** whose rows and columns couple tightly through both the Frobenius norm $\|\mathbf{M}\|_F$ and the Gram product $\mathbf{X}\mathbf{X}^\top$. Splitting $\mathbf{M}$ row-wise across $P$ shards $\mathbf{M}_0, \dots, \mathbf{M}_{P-1}$ does not commute with `msign`:

$$
\operatorname{msign}\!\left(\begin{bmatrix} \mathbf{M}_0 \\ \vdots \\ \mathbf{M}_{P-1} \end{bmatrix}\right) \;\neq\; \begin{bmatrix} \operatorname{msign}(\mathbf{M}_0) \\ \vdots \\ \operatorname{msign}(\mathbf{M}_{P-1}) \end{bmatrix}
$$

The Section 6 numerical check confirms this: splitting a $128 \times 128$ matrix into 4 row shards, running 5-step Polar Express locally on each shard, and concatenating the outputs yields a **$52.5\%$ relative Frobenius error** against full-matrix orthogonalization, pushing global orthogonality error from $0.172$ up to $0.903$. The goal of distributed Muon is therefore clear: preserve low-memory sharded storage while orthogonalizing each complete logical matrix with minimal communication and zero redundant compute.

### 5.2 Four Tensor Parallelism (TP) Execution Modes

When Tensor Parallelism shards 2D linear layers (row-sharded ColumnParallel, column-sharded RowParallel), each logical matrix is split across the TP group. Verified against `NVIDIA/Megatron-LM` (`9c48e9786a`, `megatron/core/optimizer/emerging_optimizers.py` and `layer_sharded_muon.py`), upstream mainline provides four TP modes:

| TP Mode | Collective & Frequency | Mathematical Equivalence | Compute Redundancy | Typical Use Case |
| :--- | :--- | :---: | :---: | :--- |
| **`blockwise`** | Zero TP communication | **Approximate** (local NS per shard) | None | TP slices align with independent logical blocks (e.g., GQA head groups), or extreme bandwidth limits |
| **`duplicated`** | 1 TP `AllGather` per parameter (BF16) | **Exact** | $\text{TP}\times$ redundant (every TP rank runs full NS) | Small/medium matrices on high-bandwidth intra-node NVLink; simplest path |
| **`distributed`** | $T$ `AllReduce`s on the $s \times s$ Gram matrix | **Exact** | Local matmuls sharded; $s \times s$ reduction shared | Extreme aspect ratios ($l \gg s$) where $T \cdot 2s^2$ bytes is smaller than one $s \cdot l$ `AllGather` |
| **`layer_sharded`** (`LayerShardedMuon`) | Bidirectional `all_to_all` (gather to Home Rank → scatter back) | **Exact** | **Zero redundancy** (1 GPU runs NS per matrix) | Large TP or `GTP_remat × TP` domains to eliminate $\text{TP}\times$ duplicate NS work |

Under `tp_mode="auto"`, Megatron-LM runs an analytical cost model (`_select_tp_mode`) comparing total compute-plus-communication time of `duplicated` vs. `distributed` for each weight shape $(m, n)$:

- `duplicated` transfers $m n \cdot \text{elem\_size} \cdot \frac{\text{TP}-1}{\text{TP}}$ bytes and computes full $T$-step NS on every rank;
- `distributed` transfers $T \cdot 2 n^2 \cdot \text{elem\_size} \cdot \frac{\text{TP}-1}{\text{TP}}$ bytes ($T$ Gram reductions along the short side $n$) while sharding the large local multiplications by $m / \text{TP}$.

Over lower-bandwidth inter-node links, the model favors single-shot `AllGather` (`duplicated`) to avoid multi-round latency; inside NVLink with very wide matrices, it leans toward `distributed`. When enough parameters exist and eliminating duplicate compute is paramount, `LayerShardedMuon` uses bidirectional `All-to-All` to route distinct matrices to different TP Home Ranks in parallel.

### 5.3 Full-Matrix Reconstruction and Owner Assignment under DDP, ZeRO-1, and FSDP

Across data-parallel paradigms—from single-node DDP to ZeRO-1, FSDP2, and HSDP—distributed Muon has evolved into four primary architectures:

#### Approach 1: Parameter-Level Owner Rotation in Pure DDP (`KellerJordan/Muon`)

In unsharded DDP, every DP rank already holds full gradients after backward `AllReduce`. Running NS on all parameters on every rank wastes $P\times$ compute. `KellerJordan/Muon` (`muon.py`) solves this in under 20 lines: sort Muon parameters by descending size, process them in batches of $P$, assign rank $r$ exclusively to update momentum and run NS on parameter $\text{base} + r$, and finish with a `dist.all_gather` to synchronize updated weights across ranks. This eliminates $(P-1)/P$ redundant compute, though every rank still stores full parameters and momentum ($O(\Psi)$ memory).

#### Approach 2: Flat-Buffer ZeRO-1 and Moonlight Distributed Muon

At tens to hundreds of billions of parameters, ZeRO-1 sharding of main weights and optimizer states across $P$ DP ranks is mandatory ($O(\Psi / P)$ memory; unlike AdamW's two moments, Muon keeps only one momentum buffer, halving optimizer state memory).

Classic Megatron-style `DistributedOptimizer` packs parameters into a contiguous 1D flat buffer and slices it uniformly by byte offset across $P$ DP ranks. This has zero overhead for AdamW, but **shard boundaries frequently cut right through the middle of 2D matrices**, splitting a single logical weight across two or more adjacent DP ranks.

Moonlight (arXiv:2502.16982 §2.3 & Alg. 1) introduced ZeRO-1-based **Distributed Muon**:

1. After backward, run standard ZeRO-1 `Reduce-Scatter` on FP32 gradients; each rank updates its local momentum shard and casts it to BF16.
2. For any logical matrix split across DP boundaries, execute a **BF16 `Gather`** along DP to reconstruct the full 2D momentum matrix.
3. Run 5-step BF16 Newton-Schulz, slice out the update portion corresponding to the local main-weight range, and apply decoupled weight decay and the parameter step.
4. Run standard ZeRO-1 `All-Gather` on updated parameters.

Under standard FP32 ZeRO-1 communication accounting, AdamW transfers $4\text{ B}$ (gradient Reduce-Scatter) $+ 4\text{ B}$ (parameter All-Gather) $= 8\text{ B}$ per parameter. Distributed Muon adds at most $2\text{ B}$ of BF16 `Gather` for cross-boundary parameters, bounding total communication strictly within **$(1, 1.25]\times$** of ZeRO-1 AdamW.

In practice, flat-buffer reconstruction has two notable pitfalls to manage:

- **Redundant compute risk**: If a split matrix spans multiple DP ranks and every shard holder runs `Gather` and full NS independently before discarding non-local rows, duplicate NS work creeps right back in.
- **Exposed sync and straggler skew**: Running a blocking `AllGather` round, assigning compute ranks by naive modulo (`batch_idx % dp_size`), and following with a blocking `Broadcast` exposes all communication on the optimizer critical path; whenever matrix sizes vary widely, faster ranks sit idle at `Broadcast` waiting for the slowest rank.

#### Approach 3: Persistent Full-Matrix Ownership vs. Storage-Compute Decoupling (Megatron-LM and TorchTitan)

To eliminate boundary splits, redundant compute, and exposed communication simultaneously, Megatron-LM and TorchTitan pursue two distinct architectural paths:

1. **Whole-matrix alignment and persistent ownership (Megatron-LM `LayerWiseDistributedOptimizer` & `TensorAtomic`)**:
   In `NVIDIA/Megatron-LM` (`9c48e9786a`, `layer_wise_optimizer.py` and `megatron_fsdp/src/docs/muon.md`), `tag_params_for_buffer_routing` separates 2D Muon weights from non-Muon parameters before DDP buffer allocation: embeddings, biases, and norms stay in the classic byte-sliced `DistributedOptimizer`, whereas 2D Muon matrices enter whole-tensor-aligned LayerWise buffers where each full matrix's gradient, momentum, and FP32 main weight live persistently on a single DP owner rank. The optimizer step then needs zero cross-rank communication, zero redundant NS compute, and zero temporary gather buffers. The tradeoff is slightly uneven per-rank segment lengths during forward/backward `AllGather` and `Reduce-Scatter` (bounded by greedy whole-tensor bin packing), plus a requirement for single-instance DP ownership (`num_distributed_optimizer_instances == 1`).
2. **Storage-compute decoupling + FLOPs-greedy owner assignment + async pipeline overlap (Megatron `MFSDP v2 FsdpMuon` & TorchTitan `DistMuon + FlexShard`)**:
   The alternative keeps perfectly balanced row/block sharding for forward and backward (`RowAtomic` / `BlockAtomic` or FSDP2 `Shard(0)`), decoupling the compute layout transiently during `optimizer.step()`:
   - **Megatron `MFSDP v2 FsdpMuon`**: Parameters contained entirely on one rank run locally with zero communication; only for split matrices does `owner_planning.py` greedily elect a single compute owner among shard holders by estimated NS FLOPs, move remote pieces via async P2P `Gather` / `Scatter`, and use a sliding window (`num_groups_in_flight`) to overlap the next group's `Gather` and previous group's `Scatter` with current NS compute.
   - **TorchTitan `DistMuon` + `FlexShard`**: At construction time, assigns `Owned()` compute owners—or whole logical blocks via `BlockShard`—greedily in descending order of per-matrix NS FLOPs $T \cdot s^2(2l + s)$. At runtime, it packs parameters into `Bucket`s and drives a two-stream, double-buffered pipeline using bidirectional packed `all_to_all_single` (`storage → compute` and `compute → storage`) for steady-state three-way compute-comm overlap, freeing temporary buffers immediately at step end (see [TorchTitan FSDP2 + DistMuon + FlexShard Breakdown](#/post/torchtitan-fsdp2-distmuon-flexshard) for the full call chain and timeline).

![Comparison of full-matrix reconstruction, balanced owner assignment, and communication flows for distributed Muon across TP and DP/ZeRO dimensions](./assets/muon-distributed-comm-patterns.svg)

The table below summarizes the system tradeoffs across all four distributed Muon designs (for DP degree $P$ and total 2D parameter count $\Psi$):

| Comparison Dimension | Pure DDP Owner Rotation (`KellerJordan/Muon`) | Flat-Buffer ZeRO-1 (Moonlight Alg.) | Persistent Full-Matrix Ownership (Megatron `LayerWise` / `TensorAtomic`) | Storage-Compute Decoupling (Megatron `MFSDP FsdpMuon` / TorchTitan `FlexShard`) |
| :--- | :--- | :--- | :--- | :--- |
| **Resident optimizer memory** | $O(\Psi)$ (full copy per GPU) | $O(\Psi / P)$ (1 momentum buffer, half of AdamW) | $O(\Psi / P)$ (whole-matrix bin packing, slight slack) | $O(\Psi / P)$ (strictly even; temp buffers freed at step end) |
| **Optimizer-step collectives** | Post-update weight `AllGather` | BF16 `Gather` on split params (total comm $\le 1.25\times$ AdamW) | **Zero comm** (full matrix resident on owner) | Async P2P `Gather/Scatter` or bidirectional packed `all_to_all_single` |
| **NS compute redundancy** | Zero | Depends on deduplication; redundant if every shard holder runs NS | **Zero** | **Zero** (greedy load balancing by NS FLOPs) |
| **Forward/backward balance** | Perfectly symmetric | Perfectly symmetric (uniform byte slicing) | Mild skew (bounded by largest single matrix) | Perfectly symmetric (persistent shards unchanged) |
| **Overlap & N-D support** | Simple serial, 1D DP only | Manual interleaving of Gather and NS | No intra-step overlap needed; requires single DP instance | Built-in multi-slot / in-flight pipelining; native TP/EP/uneven-block support |

#### Practical Add-Ons: Batched NS and HSDP Replicate-Domain Deduplication

Orthogonal to the communication architecture above, two framework-agnostic optimizations consistently help:

1. **Batched NS for same-shape weights**: Matching linear layers across Transformer blocks (e.g., `wo` across layers, or MoE expert tensors `[E, R, C]`) share identical shapes. Looping over individual matrices incurs $O(N)$ small-GEMM launch overhead and underutilizes Tensor Cores. Stacking same-shape matrices into 3D `[B, R, C]` tensors and running `torch.baddbmm` (or batched SYRK kernels) cuts launch overhead to $O(1)$ and raises Tensor Core utilization—bucketing by an element cap per batch to avoid transient OOM spikes.
2. **State and compute deduplication across the HSDP Replicate Domain**: Under Hybrid Sharded Data Parallelism (HSDP = intra-node `shard` × inter-node `replicate`), $R$ cross-node replicas hold identical model parameter shards. Letting every replica maintain its own FP32 main weights, momentum, and NS execution wastes $R\times$ memory and compute. Greedily assigning a single owner per parameter within the `replicate` domain to hold FP32 main weights and optimizer state (while still reducing gradients across all ranks to preserve global `grad_norm` semantics), running Muon only on that owner, and syncing updated low-precision weights via packed `Broadcast` shrinks both replicate-domain main-weight memory and NS compute to $1/R$.

## 6. Minimal Verifiable Python / NumPy Reference Implementation

The standalone script below depends only on `numpy` and runs without a GPU or cluster. It reproduces and asserts all six core numerical properties discussed in this article:

1. **5-step polynomial `msign` accuracy (FP32 and simulated BF16)**: Compares classical Padé, Keller Jordan, Modded-NanoGPT, and Polar Express against exact SVD on an ill-conditioned $64 \times 64$ matrix ($\kappa = 10^3$);
2. **Match RMS cross-shape consistency**: Verifies that raw `msign` RMS matches $1/\sqrt{\max(A, B)}$ exactly across `[64, 64]`, `[64, 256]`, `[256, 64]`, and `[16, 64]`, and aligns uniformly near $\approx 0.20$ after multiplying by $0.2\sqrt{\max(A, B)}$;
3. **Decoupled weight decay spectral norm bound**: Verifies that under worst-case adversarial updates along a fixed direction, $\|\mathbf{W}_t\|_2$ converges precisely to the theoretical limit $\alpha / \lambda$;
4. **Per-head MLA QK-Clip scaling**: Verifies that only outlier heads scale both content and RoPE dot-product magnitudes by $\gamma_h = \tau / S_{\max}^h$, leaving healthy heads untouched;
5. **Counterexample for shard-local NS**: Quantifies that row-splitting a $128 \times 128$ matrix into 4 shards and running local NS yields a $52.5\%$ relative Frobenius error against full-matrix NS and degrades global orthogonality severely;
6. **Pre-training high-SNR vs. RL low-SNR tail noise amplification**: Constructs $\mathbf{M} = \mathbf{S} + \mathbf{E}$ and compares cosine signal alignment and noise-subspace energy across raw momentum, exact `msign`, 5-step NS (Keller Jordan / Polar Express), `mclip`, and Pion High-Pass NS in both regimes.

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

## 7. References

1. Keller Jordan, Yuchen Jin, Vlado Boza, Jiacheng You, Franz Cesista, Laker Newhouse, Jeremy Bernstein. **[Muon: An optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/)**. Blog Post, Dec 2024; official code **[`KellerJordan/Muon` @ `f98f1cacc0`](https://github.com/KellerJordan/Muon/tree/f98f1cacc0)**. — Introduces the Muon algorithm, 5-step quintic Newton-Schulz coefficients, FLOPs analysis, and parameter-level owner rotation for pure DDP.
2. Jingyuan Liu, Jianlin Su, Xingcheng Yao, et al. **[Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982)**. arXiv:2502.16982, 2025; companion repository **[`MoonshotAI/Moonlight` @ `c2ad5b20c6`](https://github.com/MoonshotAI/Moonlight/tree/c2ad5b20c6)**. — Demonstrates Muon's 2× pre-training compute efficiency and introduces decoupled weight decay, Match RMS scaling ($0.2\sqrt{\max(A, B)}$), SVD entropy analysis, pre-training-to-SFT optimizer handoff ablations (§3.5), and ZeRO-1 Distributed Muon.
3. Noah Amsel, David Persson, Christopher Musco, Robert M. Gower. **[The Polar Express: Optimal Matrix Sign Methods and Their Application to the Muon Algorithm](https://arxiv.org/abs/2505.16932)**. arXiv:2505.16932 (ICLR 2026), 2025. — Proves global optimality of greedy per-step minimax odd polynomial composition and introduces the $1.01$ safety factor and lower-bound cushion for BF16 stability.
4. Essential AI: Ishaan Shah, Anthony M. Polloreno, Karl Stratos, et al. **[Practical Efficiency of Muon for Pretraining](https://arxiv.org/abs/2505.02222)**. arXiv:2505.02222, 2025. — Analyzes Muon's sustained data efficiency beyond the Critical Batch Size and its integration with $\mu$P.
5. Kimi Team. **[Kimi K2: Open Agentic Intelligence](https://arxiv.org/abs/2507.20534)**. arXiv:2507.20534, 2025. — Introduces MuonClip and per-head MLA QK-Clip stability control during trillion-parameter MoE pre-training (15.5T tokens), and reports continuing Muon in SFT and RL alongside quadratic $\tau$-KL regularization and a PTX auxiliary loss.
6. Chongyu Fan, Gaowen Liu, Mingyi Hong, Ramana Rao Kompella, Sijia Liu. **[Rethinking Muon Beyond Pretraining: Spectral Failures and High-Pass Remedies for VLA and RLVR](https://arxiv.org/abs/2605.19282)**. arXiv:2605.19282, 2026. — Derives and measures the per-step gradient SNR gap between SFT and GRPO, exposes tail noise amplification and policy collapse under default Muon in RLVR, and proposes the two-stage High-Pass NS alternative Pion.
7. Kai Ruan, Jinghao Lin, Zihe Huang, Ziqi Zhou, Qianshan Wei, Xuan Wang, Hao Sun. **[When Does Muon Help Agentic Reinforcement Learning?](https://arxiv.org/abs/2607.16169)**. arXiv:2607.16169, 2026. — Maps the effective step-size regime, update-spectrum flattening, and full-budget RMS-matched control boundaries of fan-in Muon in sparse-reward agentic RL (ALFWorld / WebShop).
8. Yong Liu, Di Fu, Yang Luo, Zirui Zhu, Minhao Cheng, Cho-Jui Hsieh, Yang You. **[POME: Post Optimization Model Edit via Muon-style Projection](https://arxiv.org/abs/2510.06627)**. arXiv:2510.06627, 2025. — Applies truncated SVD post-hoc to fine-tuning weight deltas $\Delta\mathbf{W}$ to equalize leading directions and discard noisy tail singular values, validating offline spectral denoising on RLHF and Dr.GRPO models.
9. Albert Yi. **[MuCon: Clipped Muon Updates for LLM Training](https://arxiv.org/abs/2605.26459)**. arXiv:2605.26459, 2026. — Studies the MuCon variant replacing polar factor `msign` with singular value clipping $\operatorname{MClip}_\tau$, analyzing ill-conditioning of SVD-free matrix-function approximations near the clipping threshold.
10. DeepSeek-AI. **[DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)** (arXiv:2606.19348, 2026) and **[DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://arxiv.org/abs/2609.19969)** (arXiv:2609.19969, 2026); Kimi Team. **[Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653)** (arXiv:2607.24653, 2026). — Public engineering disclosures of mixed-NS Muon, Head-wise / Per-Head Muon, and Sinkhorn-balanced updates in frontier-scale pre-training.
11. Jianlin Su. **[Notes on the Muon Optimizer: From Vectors to Matrices](https://spaces.ac.cn/archives/10592)** (2024, in Chinese), **[Muon Sequel: Why Did We Choose to Try Muon?](https://spaces.ac.cn/archives/10739)** (2025, in Chinese), **[A Practical Guide to the Muon Optimizer: Quick Start and Key Details](https://spaces.ac.cn/archives/11416)** (2025, in Chinese). Scientific Spaces. — Analyzes spectral steepest descent, weight-decay equilibrium, RMS alignment, parameter partitioning, and effective-rank mismatch between pre-training and fine-tuning.
12. Jianlin Su. **[Newton-Schulz Iteration for the msign Operator (Part 1)](https://spaces.ac.cn/archives/10922)** / **[(Part 2)](https://spaces.ac.cn/archives/10996)** (2025, in Chinese), **[Computing Singular Value Clipping mclip via msign (Part 1)](https://spaces.ac.cn/archives/11006)** / **[(Part 2)](https://spaces.ac.cn/archives/11024)** (2025, in Chinese), **[Implementing Muon via Streaming Power Iteration: 1. First Look](https://spaces.ac.cn/archives/11654)** (2026, in Chinese). Scientific Spaces. — Covers quintic polynomial coefficient optimization, building `mclip` from `msign`, and streaming power iteration extensions.
13. NVIDIA Megatron-LM Team. **[`NVIDIA/Megatron-LM` Optimizer & MFSDP Muon Source (`9c48e9786a`)](https://github.com/NVIDIA/Megatron-LM/tree/9c48e9786a/megatron/core/optimizer)**. GitHub Repository, 2026. — Upstream implementation verified for `TensorParallelMuon` (`blockwise`/`duplicated`/`distributed`/`auto`), `LayerShardedMuon`, `LayerWiseDistributedOptimizer`, `qk_clip.py`, and `MFSDP v2 FsdpMuon`.
14. PyTorch / TorchTitan Team. **[`pytorch/torchtitan` FlexShard & DistMuon Source (`dc6e0d7810`)](https://github.com/pytorch/torchtitan/tree/dc6e0d7810/torchtitan/distributed/flex_shard)**. GitHub Repository, 2026. — Reference implementation for FSDP2 storage-compute decoupling and `BlockShard`/`Owned` double-buffered pipelining (for a detailed breakdown on this site, see [When FSDP2 Meets Muon: How TorchTitan's DistMuon Decouples Storage and Compute via FlexShard](#/post/torchtitan-fsdp2-distmuon-flexshard)).
