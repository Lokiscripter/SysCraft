---
title: "logprob, Dual Importance Ratios, GRPO Variants, and Bitwise Alignment in LLM RL"
subtitle: "Policy gradient derivation and distributed logprob semantics, DAPO/GSPO/SAPO/CISPO/DPPO/CPPO trust regions, TIS/MIS/RS/IcePop/KPop corrections, and bitwise alignment boundaries"
keywords: ["GRPO", "Importance Sampling", "Off-Policy", "Train-Infer Consistency", "CISPO"]
summary: "Derives token-level logprob and unbiased baselines from the policy gradient theorem, defines distributed logprob semantics, and factors the total probability ratio into train-inference mismatch and policy update terms. Uses this split to compare GRPO/DAPO/GSPO/SAPO/CISPO/DPPO/CPPO trust regions, TIS/MIS/RS/IcePop/KPop correction curves, and bitwise alignment limits."
sourceUpdated: "2026-12-29"
---

In long chain-of-thought reasoning, sparse Mixture-of-Experts (MoE), and asynchronous multi-turn agent post-training, two independent sources separate the sampling distribution from the update distribution. First, inference engines and training frameworks differ in numeric formats and kernel implementations. Second, multi-step sample reuse and asynchronous weight staleness separate the old policy from the current policy. Inspecting one combined probability ratio hides whether gradient divergence comes from a large policy step or from engine mismatch.

The optimization chain in LLM RL starts with the per-token log-probability (`logprob`) derived from the policy gradient theorem. Sections 1 and 2 derive `logprob`, unbiased baselines, distributed `logprob` semantics, and the dual importance ratio split. Sections 3 through 6 compare GRPO variants, train-inference mismatch corrections, and bitwise alignment boundaries.

---

## 1. Policy Gradient Derivation and `logprob`: Mathematical Origin and System Semantics

### 1.1 Why RL Losses Require `logprob`: Deriving the Policy Gradient Theorem

Supervised fine-tuning (SFT) uses fixed offline target sequences $y^* = (y_1^*, \dots, y_T^*)$. It minimizes token-level cross-entropy $-\sum_{t=1}^{T} \log \pi_\theta(y_t^* \mid x, y_{<t}^*)$. Because prefixes and labels come from a static dataset, gradients propagate directly through Softmax and logits to weights $\theta$.

Reinforcement learning optimizes a different objective. The policy must maximize expected return over trajectories sampled from itself. In single-turn LLM outcome supervision, this objective equals the terminal reward of the full response. Let $\tau = (s_1, a_1, \dots, s_T, a_T, s_{T+1})$ denote a trajectory, $P_\theta(\tau)$ its probability, and $R(\tau)$ its scalar return:

$$
J(\theta) = \mathbb{E}_{\tau \sim P_\theta(\tau)}\big[R(\tau)\big] = \sum_{\tau} P_\theta(\tau)\, R(\tau)
$$

In autoregressive language models, state $s_t = (x, y_{<t})$ holds the prompt and generated prefix. Action $a_t = y_t$ is the token emitted at step $t$. In single-turn text generation, transitions are deterministic concatenation, so $P_\theta(y \mid x) = \prod_{t=1}^{T} \pi_\theta(y_t \mid x, y_{<t})$. In multi-turn agent or tool-calling loops, trajectory probability also includes external sandbox or tool observation transitions:

$$
P_\theta(\tau) = p(s_1) \prod_{t=1}^{T} \pi_\theta(a_t \mid s_t)\, P_{\mathrm{env}}(s_{t+1} \mid s_t, a_t)
$$

Two barriers block direct backpropagation through $J(\theta)$. First, sampling a discrete token $y_t \sim \pi_\theta(\cdot \mid x, y_{<t})$ is non-differentiable and cuts gradient flow. Second, the reward function $R(\tau)$ (such as a math verifier, unit test suite, or external script) and environment transitions $P_{\mathrm{env}}$ are usually black-box, non-differentiable, or unknown. The policy gradient theorem (Williams, 1992 and Sutton et al., 1999) bypasses both barriers in four steps and introduces `logprob`.

First, assume $R(\tau)$ depends on $\theta$ only indirectly through the sampled trajectory $\tau$. Push the gradient inside the finite-horizon discrete sum (or integral for continuous action spaces):

$$
\nabla_\theta J(\theta) = \sum_{\tau} \nabla_\theta P_\theta(\tau)\, R(\tau)
$$

At this stage, the weight before $R(\tau)$ is the probability gradient $\nabla_\theta P_\theta(\tau)$, not a probability distribution. Monte Carlo sampling cannot estimate this sum directly, and enumerating all $|\mathcal{V}|^T$ trajectories is intractable.

Second, apply the **Log-Derivative Trick** (the score-function identity). For every trajectory with $P_\theta(\tau) > 0$, multiply and divide by $P_\theta(\tau)$. Substitute $\frac{\nabla_\theta P_\theta(\tau)}{P_\theta(\tau)} = \nabla_\theta \log P_\theta(\tau)$ to restore a probability weight:

$$
\nabla_\theta J(\theta)
= \sum_{\tau} P_\theta(\tau)\,\frac{\nabla_\theta P_\theta(\tau)}{P_\theta(\tau)}\, R(\tau)
= \sum_{\tau} P_\theta(\tau)\,\nabla_\theta \log P_\theta(\tau)\, R(\tau)
= \mathbb{E}_{\tau \sim P_\theta(\tau)}\!\left[\nabla_\theta \log P_\theta(\tau)\, R(\tau)\right]
$$

The gradient is now an expectation under $P_\theta(\tau)$. The trainer can draw rollout trajectories from the current policy to obtain an unbiased Monte Carlo estimate.

Third, take the natural logarithm of $P_\theta(\tau)$ to convert the trajectory product into a sum:

$$
\log P_\theta(\tau)
= \log p(s_1) + \sum_{t=1}^{T} \log \pi_\theta(a_t \mid s_t) + \sum_{t=1}^{T} \log P_{\mathrm{env}}(s_{t+1} \mid s_t, a_t)
$$

Neither the initial prompt distribution $p(s_1)$ nor environment transitions $P_{\mathrm{env}}(s_{t+1} \mid s_t, a_t)$ depend on $\theta$. Their derivatives vanish: $\nabla_\theta \log p(s_1) = \mathbf{0}$ and $\nabla_\theta \log P_{\mathrm{env}}(\cdot) = \mathbf{0}$. Every unknown environment term drops out, leaving only the `logprob` gradients of model actions:

$$
\nabla_\theta J(\theta)
= \mathbb{E}_{\tau \sim P_\theta(\tau)}\!\left[\left(\sum_{t=1}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t)\right) R(\tau)\right]
$$

For autoregressive LLM generation ($s_t = (x, y_{<t})$ and $a_t = y_t$), this simplifies to:

$$
\nabla_\theta J(\theta)
= \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)}\!\left[\left(\sum_{t=1}^{T} \nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t})\right) R(x, y)\right]
$$

This result defines token masking in multi-turn agent RL. Tool outputs and environment observations come from $P_{\mathrm{env}}$ and carry zero gradient with respect to $\theta$. Frameworks therefore set `response_mask = 1` only on model-generated tokens and mask prompt and environment tokens.

Fourth, convert the gradient expression into a scalar loss for automatic differentiation. PyTorch and Megatron run gradient descent to minimize a loss, while RL maximizes $J(\theta)$. Given $N$ rollouts $\{(x_i, y_i)\}_{i=1}^{N}$ with scalar weights $A_{i,t}$ (equal to $R(x_i, y_i)$ in vanilla REINFORCE), define the **surrogate loss**:

$$
\mathcal{L}_{\mathrm{PG}}(\theta)
= -\frac{1}{N}\sum_{i=1}^{N}\sum_{t=1}^{T_i} \operatorname{sg}\!\big[A_{i,t}\big]\,\log \pi_\theta(y_{i,t} \mid x_i, y_{i,<t})
$$

Here $\operatorname{sg}[\cdot]$ denotes stop-gradient (`.detach()`), blocking gradients into reward or advantage estimates. Differentiating $\mathcal{L}_{\mathrm{PG}}(\theta)$ produces $-\widehat{\nabla_\theta J(\theta)}$, so minimizing it follows the estimated ascent direction of $J(\theta)$. The numeric value of $\mathcal{L}_{\mathrm{PG}}(\theta)$ does not measure model quality. It can oscillate or rise even while policy reward climbs. Its only role is generating the policy gradient during backpropagation.

Compare $\mathcal{L}_{\mathrm{PG}}(\theta)$ with SFT cross-entropy $\mathcal{L}_{\mathrm{SFT}}(\theta) = -\frac{1}{N}\sum_{i,t}\log \pi_\theta(y_{i,t}^* \mid x_i, y_{i,<t}^*)$. SFT is the special case with offline targets and constant weight $A_{i,t} \equiv +1$, lifting every demonstration token's `logprob`. RL applies signed weights $A_{i,t}$ to self-sampled rollouts. Positive $A_{i,t}$ raises `logprob`, while negative $A_{i,t}$ lowers it. That sign flip also creates the negative-advantage diffusion noise analyzed in Section 2.3.

### 1.2 Unbiased Baseline Variance Reduction and Advantage: From REINFORCE to PPO / GRPO

Using raw returns $R(\tau)$ in the policy gradient (vanilla REINFORCE) is unbiased but has two major defects in LLM training. First, Monte Carlo variance is high because returns vary widely across prompts and stochastic rollouts. Second, non-negative verifiers (such as $R \in [0.4, 0.9]$ or binary $0/1$) give every nonzero trajectory a positive weight. Updates push up `logprob` for both strong and mediocre responses, relying on Softmax normalization to squeeze weaker actions down. That reduces signal-to-noise ratio and slows convergence.

Subtracting a **baseline** shifts the learning signal from absolute return to performance relative to average. Fix the prefix $(x, y_{<t})$ at step $t$ and pick any baseline $b(x, y_{<t})$ independent of action $y_t$ (often prompt-only $b(x)$ under outcome rewards). Under strict on-policy sampling $y_t \sim \pi_\theta(\cdot \mid x, y_{<t})$, the baseline adds zero to the expected gradient:

$$
\begin{aligned}
\mathbb{E}_{y_t \sim \pi_\theta(\cdot \mid x, y_{<t})}\!\left[\nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t})\, b(x, y_{<t})\right]
&= b(x, y_{<t}) \sum_{y_t \in \mathcal{V}} \pi_\theta(y_t \mid x, y_{<t})\,\frac{\nabla_\theta \pi_\theta(y_t \mid x, y_{<t})}{\pi_\theta(y_t \mid x, y_{<t})} \\
&= b(x, y_{<t})\,\nabla_\theta\!\left(\sum_{y_t \in \mathcal{V}} \pi_\theta(y_t \mid x, y_{<t})\right) \\
&= b(x, y_{<t})\,\nabla_\theta(1) = \mathbf{0}
\end{aligned}
$$

Taking the outer expectation over prefixes $(x, y_{<t})$ still yields zero. Replacing $R$ with $R - b$ preserves an unbiased expected gradient while centering weights near zero to cut variance. This zero-mean proof requires one strict condition: the sampling distribution must match the differentiated policy ($y_t \sim \pi_\theta$). When train-inference mismatch or staleness makes $q \neq \pi_\theta$, $\mathbb{E}_{y_t \sim q}[\nabla_\theta \log \pi_\theta] \neq \mathbf{0}$. Zero-mean centering fails and creates cumulative Mean-Score Drift (see [Score Centering](/post/score-centering-off-policy-rl-gradient) Section 1).

By causality, action $a_t$ affects only current and future return $G_t = \sum_{k=t}^{T} \gamma^{k-t} r_k$, not past rewards $r_1, \dots, r_{t-1}$. Past rewards contribute zero expected gradient at step $t$. Subtracting state value $V^\pi(s_t)$ from action value $Q^\pi(s_t, a_t)$ defines the **Advantage function**:

$$
A^\pi(s_t, a_t) = Q^\pi(s_t, a_t) - V^\pi(s_t), \qquad
\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim P_\theta(\tau)}\!\left[\sum_{t=1}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, A^\pi(s_t, a_t)\right]
$$

$A^\pi(s_t, a_t)$ measures how much better $a_t$ performs than the average action at $s_t$. Positive values raise `logprob`, and negative values suppress it. LLM RL uses two main families to construct low-variance baselines.

The first family is **Actor-Critic / PPO** (Schulman et al., 2015, 2017). The system trains a separate Critic network $V_\phi(s_t)$ as a per-token baseline. It computes $A_t$ via temporal-difference errors $\delta_t = r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t)$ and Generalized Advantage Estimation (GAE). Accurate value predictions keep variance low, but the Critic doubles trainable parameter and optimizer memory. Under sparse terminal rewards on long chains of thought, Critic bootstrapping also introduces bias.

The second family is **critic-free group baselines / GRPO** (DeepSeekMath). For each prompt $x$, the system samples $G$ trajectories $\{y_1, \dots, y_G\}$ and computes group mean reward $\bar{R}_G = \frac{1}{G}\sum_{j=1}^{G} R_j$. It normalizes by group standard deviation $\sigma_G$ to obtain $\hat{A}_i = (R_i - \bar{R}_G) / (\sigma_G + \delta)$. Removing the Critic eliminates its memory and compute cost. For the exact $\frac{G-1}{G}$ identity linking $\bar{R}_G$ and the unbiased leave-one-out RLOO baseline $\bar{R}_{-i}$, see [GRPO Algorithm Mechanics and Implementation](/post/grpo-algorithm-mechanics) Section 3.

![End-to-end derivation flow from policy gradient theorem to logprob, unbiased baseline variance reduction, surrogate loss, and off-policy importance sampling](./assets/rl-policy-gradient-to-logprob-flow.svg)

Under on-policy sampling ($y \sim \pi_\theta$), the derivation is complete. The Log-Derivative Trick removes non-differentiable sampling and unknown environment transitions via `logprob`, while baselines cut variance and assign signed weights. Once a system reuses rollouts across mini-batches or delegates sampling to a separate inference engine, on-policy sampling breaks. The gradient must then add Section 2's importance ratio $\frac{\pi_\theta}{\mu_{\theta_{\mathrm{old}}}} = \exp(\log \pi_\theta - \log \mu_{\theta_{\mathrm{old}}})$. First, Sections 1.3 and 1.4 specify how distributed trainers compute `logprob` stably and track its four snapshots.

### 1.3 Numerically Stable `logprob`, Vocab Parallelism, and Sampling Semantics

Given prompt $x$ and prefix $y_{<t} = (y_1, \dots, y_{t-1})$, policy $\pi_\theta$ emits full-vocabulary logits $\mathbf{z}_t \in \mathbb{R}^{|\mathcal{V}|}$ at step $t$. Softmax maps those logits to probabilities. The **log-probability (`logprob`)** of sampled token $y_t$ is:

$$
\log \pi_\theta(y_t \mid x, y_{<t}) = z_{t, y_t} - \log \sum_{v \in \mathcal{V}} \exp(z_{t, v})
$$

Discrete probabilities satisfy $0 < \pi_\theta(y_t \mid x, y_{<t}) \le 1$, so token-level `logprob` is always $\le 0$. Values near $0$ reflect high confidence, and values toward $-\infty$ indicate low probability. The sequence log-likelihood of response $y = (y_1, \dots, y_T)$ equals the sum of token log-probabilities:

$$
\log \pi_\theta(y \mid x) = \sum_{t=1}^{T} \log \pi_\theta(y_t \mid x, y_{<t})
$$

In RL codebases, distinguish two tensor shapes that often share the name `log_probs`. Full-vocabulary `log_softmax` outputs have shape `[B, S, V]`. Gathering by sampled token IDs (`labels`) produces target-token `logprob` of shape `[B, S]`, or `[B, R]` after slicing to the response span.

Operating in log space rather than raw probability $p$ yields two numerical benefits beyond Section 1.1. First, it prevents long-sequence floating-point underflow. Multiplying thousands of probabilities $\prod_{t=1}^T p_t$ underflows to zero in low precision, whereas summing `logprob` stays in range and directly gives $\mathrm{NLL} = -\frac{1}{T}\sum_t \log p_t$ and $\mathrm{PPL} = e^{\mathrm{NLL}}$. Second, it stabilizes ratios and KL calculations. Code evaluates $\exp(\log p - \log q)$ with pre-`exp` clamping (such as `clamp(-20, 20)`) instead of dividing two tiny floats.

On a single GPU, compute target-token `logprob` with max-subtracted `log_softmax` (Log-Sum-Exp), not `softmax` followed by `log`. Computing `softmax` first underflows small tail probabilities to $0$ in low precision, creating $-\infty$ at `log(0)` and corrupting backward gradients. Autoregressive logits at position $t$ predict token $t+1$. Align logits and labels with a one-position shift so the final prompt position predicts the first response token, and mask prompt, observation, and padding positions via `response_mask`.

Under Tensor Parallelism (TP) with vocabulary sharding, each GPU holds a local `[B, S, V / tp]` logit slice. Calling `all_gather` to rebuild the full vocabulary costs $O(B \cdot S \cdot V)$ communication and peak memory. Megatron-Core and `verl` use `vocab_parallel_cross_entropy`, exploiting the identity that one-hot cross-entropy equals $-\log P(y_t)$ and replacing full-vocab gathers with three $O(B \cdot S)$ scalar reductions:

1. Each rank finds its local logit maximum, then `all_reduce(MAX)` returns the global maximum $m = \max_v z_v$.
2. Each rank computes $\hat{z}_v = z_v - m$. The rank owning target token $y_t$ extracts $\hat{z}_{y_t}$, other ranks contribute $0$, and `all_reduce(SUM)` collects the target logit.
3. Each rank accumulates local $\sum \exp(\hat{z}_v)$, and `all_reduce(SUM)` returns the global denominator $S$.
4. Forward returns $-(\log S - \hat{z}_{y_t}) = \log P(y_t)$ and caches normalized probabilities inside the fused kernel. Backward computes $\mathrm{softmax} - \mathbf{e}_{y_t}$ locally with zero cross-rank communication.

> [!WARNING] Temperature Scaling and Top-p / Top-k Truncation Mismatch
> The sampling transformation layer introduces hidden semantic drift. Inference engines often divide logits by temperature $T$, then apply `top-p` or `top-k` truncation with renormalization. If the trainer scales temperature over the full vocabulary without truncation, or if the inference engine logs pre-truncation `logprob` while sampling from the truncated distribution, the two sides follow different distributions. Because this discrepancy comes from sampler definitions rather than kernel numerics, bitwise determinism cannot remove it. Align temperature across engines and verify whether `rollout_log_prob` matches the pre- or post-truncation distribution.

### 1.4 Four `logprob` Tensors in LLM RL and Two Anchoring Modes

Distributed RL frameworks such as `verl` track up to four per-token `logprob` tensors per iteration. All four have shape `[B, R]` and apply only over valid response positions:

| Variable | Mathematical Notation | Source & Weight Version | Role |
| :--- | :--- | :--- | :--- |
| **`rollout_log_prob`** | $\log \mu_{\theta_{\mathrm{old}}}(y_t \mid x, y_{<t})$ | Recorded by inference engine (vLLM / SGLang) during sampling with $\theta_{\mathrm{old}}$ | Represents true sampling distribution $\mu$, driving $\rho_t^{\mathrm{mismatch}}$ or serving as the Bypass anchor |
| **`old_log_prob`** | $\log \pi_{\theta_{\mathrm{old}}}(y_t \mid x, y_{<t})$ | Recomputed by trainer (FSDP / Megatron) under $\theta_{\mathrm{old}}$ before updates (`no_grad`) | Same-engine anchor for computing policy update ratio $r_t^{\mathrm{policy}}$ in Decoupled mode |
| **`cur_log_prob`** | $\log \pi_\theta(y_t \mid x, y_{<t})$ | Computed live by trainer during each mini-batch forward (with gradients) | Constructs current policy update ratio and backward gradient $\nabla_\theta \log \pi_\theta$ |
| **`ref_log_prob`** | $\log \pi_{\mathrm{ref}}(y_t \mid x, y_{<t})$ | Forward pass on frozen reference model (typically SFT checkpoint, `no_grad`) | Computes reference KL penalty (such as Schulman $k_3$, often disabled in DAPO-style runs) |

Based on whether the trainer recomputes `old_log_prob`, `verl`'s Rollout Correction architecture defines two anchoring modes.

In **Decoupled mode (three-policy)**, the system maintains $\mu_{\theta_{\mathrm{old}}} \to \pi_{\theta_{\mathrm{old}}} \to \pi_\theta$. It corrects engine discrepancy via $\pi_{\theta_{\mathrm{old}}} / \mu_{\theta_{\mathrm{old}}}$ and applies PPO / GRPO clipping to $\pi_\theta / \pi_{\theta_{\mathrm{old}}}$. This isolates the two error sources at the cost of one extra old-weight forward pass.

In **Bypass mode (two-policy)**, the system sets `old_log_prob = rollout_log_prob` directly. Skipping trainer old-weight recomputation anchors the objective straight to $\mu_{\theta_{\mathrm{old}}}$. This saves one full forward pass and meets the behavior-distribution anchoring required by DPPO and CPPO.

---

## 2. Importance Sampling and the Dual Importance Ratio Decomposition

### 2.1 Why LLM RL Rarely Stays Strictly On-Policy

The policy gradient theorem in Section 1 requires trajectories drawn from the exact policy $\pi_\theta$ under differentiation. In LLM post-training, generating long chains of thought or multi-turn tool rollouts often takes over `70%` of wall-clock time. Systems amortize rollout cost in two ways. They split one rollout batch into multiple mini-batches for multi-step or multi-epoch updates, or they run asynchronous pipelines where workers keep sampling from older weights. Rollout and training also run on separate engines.

Whenever sampling distribution $q$ differs from target distribution $p_\theta$, training is **off-policy**. Under support condition $p_\theta \ll q$, **Importance Sampling (IS)** reweights samples by the density ratio to recover an unbiased expectation under the target distribution:

$$
\mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\big[f(x, y)\big]
= \mathbb{E}_{y \sim \mu_{\theta_{\mathrm{old}}}(\cdot \mid x)}\!\left[
\frac{\pi_\theta(y \mid x)}{\mu_{\theta_{\mathrm{old}}}(y \mid x)}\, f(x, y)
\right]
$$

### 2.2 The Dual Importance Ratio Decomposition

In Decoupled three-policy mode, introducing the trainer-recomputed distribution $\pi_{\theta_{\mathrm{old}}}$ under $\theta_{\mathrm{old}}$ factors the total token probability ratio into two independent multipliers:

$$
\frac{\pi_\theta(y_t \mid x, y_{<t})}{\mu_{\theta_{\mathrm{old}}}(y_t \mid x, y_{<t})}
\;=\;
\underbrace{
\frac{\pi_{\theta_{\mathrm{old}}}(y_t \mid x, y_{<t})}{\mu_{\theta_{\mathrm{old}}}(y_t \mid x, y_{<t})}
}_{\rho_t^{\mathrm{mismatch}}\text{ (train-infer mismatch ratio)}}
\;\times\;
\underbrace{
\frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_{\theta_{\mathrm{old}}}(y_t \mid x, y_{<t})}
}_{r_t^{\mathrm{policy}}\text{ (policy update ratio)}}
$$

The left factor is the **train-infer mismatch ratio $\rho_t^{\mathrm{mismatch}}$**. Both sides nominally load identical weights $\theta_{\mathrm{old}}$. In asynchronous pipelines, comparing the current training snapshot against a stale rollout snapshot mixes weight staleness into this ratio. Same-weight discrepancies come from numeric formats (FP8 / FP4 vs. BF16), GEMM tiling, FlashAttention reduction order, tensor or vocabulary sharding, and MoE discrete routing flips. Even in synchronous single-step training ($\theta = \theta_{\mathrm{old}}$), this ratio deviates from `1` without bitwise alignment.

The right factor is the **policy update ratio $r_t^{\mathrm{policy}}$**. The training engine computes both numerator and denominator internally. Divergence comes from multi-mini-batch updates, multi-epoch reuse, or async weight staleness, measuring the real step from $\theta_{\mathrm{old}}$ to $\theta$.

![Dual importance ratio decomposition map: train-inference mismatch correction methods on the left, policy trust-region algorithms on the right](./assets/rl-two-ratio-decomposition-map.svg)

In Bypass two-policy mode, the trainer skips $\pi_{\theta_{\mathrm{old}}}$ recomputation and merges both factors into $\pi_\theta / \mu_{\theta_{\mathrm{old}}}$. Every clip or filter then operates directly against behavior policy $\mu_{\theta_{\mathrm{old}}}$.

### 2.3 Four Failure Modes of Naive Token-Level Ratios in Long CoT and MoE

In theory, the sequence importance weight equals the product $\prod_{t=1}^{T} w_t$ over all tokens. On long sequences, product variance grows exponentially with length, and effective sample size (ESS) collapses onto a few outlier trajectories. Frameworks therefore use token-level ratio proxies, which show four failure modes under long chains of thought and MoE.

The first failure mode is **optimization-vs.-reward granularity mismatch**. Outcome rewards assign one scalar to the full sequence. Token-level ratios form only a first-order approximation around $\pi_\theta \approx \mu_{\theta_{\mathrm{old}}}$ (see [Routing Replay (R2 / R3) in MoE Reinforcement Learning](/post/moe-rl-routing-replay-r2-r3) Section 1). As drift grows, this first-order error compounds across thousands of tokens.

The second failure mode is **scale blindness in ratio space**. The ratio $r_t = p / p_{\mathrm{old}}$ depends heavily on denominator scale $p_{\mathrm{old}}$. A rare exploration token rising from $10^{-5}$ to $10^{-3}$ moves only $0.00099$ probability mass yet yields $r_t = 100$, so clipping drops it. Conversely, a high-confidence token falling from $0.99$ to $0.80$ moves $0.19$ probability mass yet has $r_t = 0.808$, passing straight through a $[0.8, 1.2]$ clip window.

The third failure mode is **vocabulary-wide diffusion noise under negative advantages**. Softmax `logprob` has gradient $\nabla_{\mathbf{z}_t} \log p_{y_t} = \mathbf{e}_{y_t} - \mathbf{p}$. Positive advantage ($\hat{A} > 0$) raises the single sampled token's logit. Negative advantage ($\hat{A} < 0$) lowers the sampled token while lifting unsampled tokens in proportion to $\mathbf{p}$. Large negative updates on confident tokens, or non-zero mean score drift from mismatch ratios (see [Score Centering](/post/score-centering-off-policy-rl-gradient) Section 1), trigger entropy collapse or reward crashes.

The fourth failure mode is **MoE discrete Top-$k$ routing flips**. Deep MoE gating scores are discontinuous at the Top-$k$ boundary. A $10^{-3}$ numeric difference flips active experts on borderline tokens, cascading through residual layers into heavy-tailed ratio spikes.

---

## 3. Constraining the Policy Update Ratio: Mainstream GRPO Variants

Between 2024 and 2026, algorithms targeting $r_t^{\mathrm{policy}}$ (and the combined ratio in Bypass mode) explored five design axes. These span symmetric hard clipping (GRPO), asymmetric clipping and length normalization (DAPO), sequence geometric-mean alignment (GSPO), smooth soft gating and weight caps (SAPO / CISPO), and probability-space divergence with prefix budgets (DPPO / CPPO).

### 3.1 Comparison of Mainstream GRPO Variants

| Algorithm | Lab & Notable Models | Metric Form | Trust Region & Out-of-Bound Gradient | Loss Aggregation | Core Problem Addressed |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **GRPO** | DeepSeek (DeepSeekMath / R1) | Token ratio $r_{i,t}$ | Symmetric hard clip $[1-\varepsilon, 1+\varepsilon]$, **zeroes gradient** out of bounds | Per-sequence mean, then group mean | Removes Critic memory and GAE bootstrap bias |
| **DAPO** | ByteDance Seed | Token ratio $r_{i,t}$ | Asymmetric hard clip $[1-\varepsilon_{\mathrm{low}}, 1+\varepsilon_{\mathrm{high}}]$ (Clip-Higher), zeroes out of bounds | Normalized by total valid tokens in group | Entropy collapse, zero-advantage empty groups, long-sequence gradient dilution, truncation noise |
| **GSPO** | Alibaba Qwen (Qwen3) | Sequence geometric-mean ratio $s_i(\theta)$ | Sequence-level hard clip $[1-\varepsilon, 1+\varepsilon]$, **zeroes entire sequence** out of bounds | Sequence-level mean | Aligns optimization unit with reward unit and cuts long-CoT and MoE token variance |
| **SAPO** | Alibaba Qwen (Qwen3-VL) | Token ratio $r_{i,t}$ | Asymmetric-temperature Sigmoid soft gate ($\tau_{\mathrm{neg}} > \tau_{\mathrm{pos}}$), **decays smoothly without hitting zero** | Group mean (locally approximates sequence-level consistency) | Avoids discarding all signal via hard clipping and dampens high negative-sample variance |
| **CISPO** | MiniMax (MiniMax-M1 / M4) | Token ratio $r_{i,t}$ | $\operatorname{sg}[\operatorname{clip}(r_{i,t})]$ (M4 keeps one-sided upper bound $c$ only), **caps weight without zeroing gradient** | Normalized by total valid tokens in group | Preserves rare reflection tokens and long-horizon exploration (requires low train-infer mismatch) |
| **DPPO** | Sea AI Lab & NUS | Per-token Binary-KL / Binary-TV | Probability-space divergence mask + safe-direction exemption + loose TIS cap $C$ | Token or sequence level (requires Bypass anchored to $\mu$) | Fixes ratio-clipping scale blindness, admitting rare tokens while blocking confident jumps |
| **CPPO** | Tencent Hunyuan | Position-weighted Binary-TV + prefix cumulative budget | Dynamic effective threshold $c_t$ shrinking with prefix drift + safe-direction exemption | Token / `seq-mean-token-sum-norm` | Prevents early-token drift from cascading down autoregressive chains |

### 3.2 GRPO and DAPO: Critic-Free RL and Long-CoT Fixes

DeepSeekMath (`arXiv:2402.03300`) and DeepSeek-R1 (`arXiv:2501.12948`) popularized critic-free group-relative advantage estimation. See [GRPO Algorithm Mechanics and Implementation](/post/grpo-algorithm-mechanics) for objective derivations, group variance properties, and Schulman $k_3$ KL. ByteDance Seed's **DAPO** (`arXiv:2503.14476`) identified four bottlenecks in vanilla GRPO on long chain-of-thought reasoning and added four changes.

First, **Clip-Higher (Asymmetric Clipping)** splits symmetric $\varepsilon$ into $\varepsilon_{\mathrm{low}}$ and $\varepsilon_{\mathrm{high}}$ (typically $\varepsilon_{\mathrm{low}}=0.2$ and $\varepsilon_{\mathrm{high}}=0.28$). Raising the upper bound lets low-probability exploration tokens grow under positive advantages, delaying entropy collapse. Keeping the lower bound tight limits negative penalties.

Second, **Token-Level Policy Gradient Loss** fixes length dilution. Vanilla GRPO averages each response by $\frac{1}{|o_i|}$ before averaging across the group. That dilutes per-token weight in long responses and under-penalizes verbose repetition. DAPO normalizes uniformly by total valid group tokens $\frac{1}{\sum_{i=1}^G |o_i|}$.

Third, **Dynamic Sampling** removes zero-gradient groups. When all $G$ responses for a prompt are uniformly correct or incorrect, group standard deviation is $0$ and advantages vanish. DAPO oversamples and filters out `0%` and `100%` accuracy groups so every batch carries non-zero task gradients.

Fourth, DAPO **drops the reference KL penalty and adds a soft overlong penalty**. Long-CoT training requires moving far from the SFT checkpoint. DAPO removes explicit KL regularization and applies a linear soft length penalty across buffer zone $L_{\mathrm{cache}}$ near max length $L_{\max}$:

$$
R_{\mathrm{length}}(y) =
\begin{cases}
0, & |y| \le L_{\max} - L_{\mathrm{cache}} \\
\dfrac{(L_{\max} - L_{\mathrm{cache}}) - |y|}{L_{\mathrm{cache}}}, & L_{\max} - L_{\mathrm{cache}} < |y| \le L_{\max} \\
-1, & |y| > L_{\max}
\end{cases}
$$

### 3.3 GSPO and SAPO: Sequence Geometric Mean and Smooth Soft Gating

Qwen's **GSPO (Group Sequence Policy Optimization, `arXiv:2507.18071`)** aligns optimization granularity with sequence-level outcome rewards. To stop raw products $\prod_t r_{i,t}$ from exploding with length, GSPO replaces token ratios with the length-normalized geometric mean sequence ratio:

$$
s_i(\theta)
= \left(\frac{\pi_\theta(y_i \mid x)}{\pi_{\theta_{\mathrm{old}}}(y_i \mid x)}\right)^{\frac{1}{|y_i|}}
= \exp\!\left(\frac{1}{|y_i|}\sum_{t=1}^{|y_i|} \log \frac{\pi_\theta(y_{i,t} \mid x, y_{i,<t})}{\pi_{\theta_{\mathrm{old}}}(y_{i,t} \mid x, y_{i,<t})}\right)
$$

It then clips directly at the sequence level:

$$
\mathcal{J}_{\mathrm{GSPO}}(\theta)
= \mathbb{E}_{x,\,\{y_i\}_{i=1}^G \sim \pi_{\theta_{\mathrm{old}}}}
\left[\frac{1}{G}\sum_{i=1}^{G} \min\!\Big(s_i(\theta)\hat{A}_i,\; \operatorname{clip}\big(s_i(\theta), 1-\varepsilon, 1+\varepsilon\big)\hat{A}_i\Big)\right]
$$

$s_i(\theta)$ equals the inverse perplexity ratio between new and old policies on $y_i$. Sharing one scalar weight $s_i(\theta)$ across every token smooths single-token MoE routing noise, making GSPO steadier than vanilla GRPO on MoE models. Because sequence geometric means vary much less than token ratios, GSPO clip thresholds sit near $10^{-4}$ instead of PPO's $0.2$.

GSPO remains all-or-nothing. A few drifted tokens pushing $s_i(\theta)$ past the bound zero out gradients for every remaining on-policy token in that trajectory. Qwen's **SAPO (Soft Adaptive Policy Optimization, `arXiv:2511.20347`)** replaces hard clipping with a smooth differentiable Sigmoid gate:

$$
\mathcal{J}_{\mathrm{SAPO}}(\theta)
= \mathbb{E}_{x,\,\{y_i\}_{i=1}^G \sim \pi_{\theta_{\mathrm{old}}}}
\left[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|y_i|}\sum_{t=1}^{|y_i|} f_{i,t}\big(r_{i,t}(\theta)\big)\,\hat{A}_{i,t}\right]
$$

$$
f_{i,t}(r) = \frac{4}{\tau_{i,t}}\,\sigma\!\big(\tau_{i,t}(r - 1)\big), \qquad
\tau_{i,t} =
\begin{cases}
\tau_{\mathrm{pos}}, & \hat{A}_{i,t} > 0 \\
\tau_{\mathrm{neg}}, & \hat{A}_{i,t} \le 0
\end{cases}
$$

Differentiating $f_{i,t}(r)$ yields gradient weight $f'_{i,t}(r) = 4\sigma(\tau_{i,t}(r-1))\big(1-\sigma(\tau_{i,t}(r-1))\big) \in (0, 1]$. The weight equals $1$ at $r = 1$ and decays smoothly along a bell curve without dropping to zero. Asymmetric temperatures $\tau_{\mathrm{neg}} > \tau_{\mathrm{pos}}$ (typically $\tau_{\mathrm{pos}}=1.0, \tau_{\mathrm{neg}}=1.05$) damp noisy negative-advantage tokens faster. Under small steps and low intra-sequence variance, SAPO locally approximates sequence-consistent updates and trains both MoE and dense models (such as Qwen3-VL) stably without routing replay.

### 3.4 CISPO: Capping Weights Without Zeroing Gradients

**CISPO (Clipped Importance Sampling-weight Policy Optimization)** was introduced in MiniMax-M1 (`arXiv:2506.13585`) and used across 28 domain specialists in MiniMax-M4 (`arXiv:2612.11484`). CISPO leaves the gradient path unclipped and caps only the stop-gradient IS weight:

$$
\mathcal{J}_{\mathrm{CISPO}}(\theta)
= \mathbb{E}_{x,\,\{y_i\}_{i=1}^G \sim \pi_{\mathrm{old}}}
\left[\frac{1}{\sum_{i=1}^G |y_i|}
\sum_{i=1}^{G}\sum_{t=1}^{|y_i|}
\operatorname{sg}\!\Big[\operatorname{clip}\big(r_{i,t}(\theta),\, 1-\varepsilon_{\mathrm{low}}^{\mathrm{IS}},\, 1+\varepsilon_{\mathrm{high}}^{\mathrm{IS}}\big)\Big]\,
\hat{A}_{i,t}\,\log \pi_\theta(y_{i,t} \mid x, y_{i,<t})\right]
$$

MiniMax-M4 removes the lower bound and keeps only one-sided upper cap $\operatorname{sg}[\min(r_{i,t}(\theta), c)]$. PPO and DAPO zero out gradients once reflection tokens (like `Wait` or `However`) exceed $1 + \varepsilon$. CISPO caps weight magnitude while keeping the gradient direction active. As discussed in [MiniMax-M4 Post-Training and RL Architecture](/post/minimax-m4-rl-mopd-forge) Section 2.1, CISPO relies on **low train-inference mismatch and low weight staleness**. On an unaligned high-staleness async stack, it can diverge faster than hard-clipped objectives.

### 3.5 DPPO (Binary-KL / Binary-TV): Moving from Ratio Space Back to Probability Divergence Space

Sea AI Lab and NUS designed **DPPO (Divergence Proximal Policy Optimization, `arXiv:2602.04879`)** around TRPO's original constraint: directly bounding divergence $D(\mu \| \pi_\theta)$ between old and new distributions. PPO ratio clipping is only a single-sample ratio proxy. It causes Section 2.3's pathology of over-constraining rare tokens while under-constraining confident tokens.

Full-vocabulary divergence requires storing or communicating full-vocab probabilities, which exceeds memory budgets. DPPO collapses the vocabulary at each sampled position into a Bernoulli distribution (sampled token $y_t$ versus all other tokens). Writing $p = \pi_\theta(y_t \mid x, y_{<t})$ and $p_{\mathrm{old}} = \mu(y_t \mid x, y_{<t})$, DPPO adds a **directional divergence mask $M_t \in \{0, 1\}$** to truncated-IS REINFORCE:

$$
\mathcal{L}_{\mathrm{DPPO}}(\theta)
= -\mathbb{E}\Big[\operatorname{sg}\!\big(\min(r_t,\, C)\big)\,\hat{A}_t\,\log \pi_\theta(y_t \mid x, y_{<t})\, M_t\Big]
$$

The first variant, **Binary-KL (`dppo_kl`)**, evaluates Bernoulli KL divergence:

$$
D_{\mathrm{KL}}^B(p_{\mathrm{old}} \| p)
= p_{\mathrm{old}} \log\frac{p_{\mathrm{old}}}{p}
+ (1 - p_{\mathrm{old}}) \log\frac{1 - p_{\mathrm{old}} + \epsilon}{1 - p + \epsilon}
$$

Because divergence is unsigned, DPPO exempts safe updates moving back toward behavior policy $\mu$:

$$
M_t^{\mathrm{KL}} =
\begin{cases}
\mathbf{1}\!\left[D_{\mathrm{KL}}^B \le \delta_{\mathrm{high}}\right] \lor \mathbf{1}\!\left[p \le p_{\mathrm{old}}\right], & \hat{A}_t > 0 \\
\mathbf{1}\!\left[D_{\mathrm{KL}}^B \le \delta_{\mathrm{low}}\right] \lor \mathbf{1}\!\left[p \ge p_{\mathrm{old}}\right], & \hat{A}_t \le 0
\end{cases}
$$

With typical threshold $\delta \approx 0.05$, Binary-KL reacts strongly to steep drops on high-probability tokens (especially negative updates suppressing confident tokens), favoring stability.

The second variant, **Binary-TV (`dppo_tv`)**, checks signed probability shift $\Delta_t = p - p_{\mathrm{old}}$, which matches binary total variation in scale:

$$
M_t^{\mathrm{TV}} =
\begin{cases}
\mathbf{1}\!\left[\Delta_t \le \delta_{\mathrm{high}}\right], & \hat{A}_t > 0 \\
\mathbf{1}\!\left[\Delta_t \ge -\delta_{\mathrm{low}}\right], & \hat{A}_t \le 0
\end{cases}
$$

With typical threshold $\delta \approx 0.15\text{–}0.20$, it directly bounds absolute probability mass moved. When a rare token jumps from $10^{-5}$ to $10^{-3}$, $\Delta_t \approx 10^{-3} \ll 0.15$, so the exploration signal stays active.

Three deployment rules govern DPPO. First, **enable Bypass mode so the trust region anchors to sampling distribution $\mu$**. Anchoring to trainer-recomputed $\pi_{\theta_{\mathrm{old}}}$ misses train-infer mismatch. Second, **raise the inner TIS cap $C$ (such as $C \ge 20$)** instead of keeping PPO dual-clip's default `3.0`, which throttles rare exploration tokens. Third, never copy PPO's `0.2` or GSPO's `3e-4` thresholds onto DPPO-KL.

### 3.6 CPPO: Cumulative Prefix-Divergence Budget for Autoregressive Chains

Even with Binary-TV or Binary-KL, a uniform per-token threshold treats token 5 and token 5000 as independent with equal budgets. Tencent Hunyuan's **CPPO (Cumulative Prefix-divergence Policy Optimization, `arXiv:2606.10968`, upstream `verl` PR #6731)** addresses prefix asymmetry in autoregressive decoding. Early-token drift shifts every downstream conditional distribution and compounds step-level errors down the chain.

CPPO keeps DPPO-TV's loss and safe-direction exemption. It replaces static threshold $\delta$ with a **dynamic threshold $c_t$ set by position weights and a cumulative prefix budget**. The trainer computes this mask under `no_grad` in four steps:

1. Compute token-level Binary-TV and linearly decaying position weights. For token $\mathrm{pos}_t \in \{1, \dots, R\}$ in valid length $R$, assign higher weight early and lower weight late ($w_t \in [w_{\min}, 1]$, default $w_{\min} = 0.8$):
   $$
   D_t = \left|\pi_\theta(y_t \mid x, y_{<t}) - \mu(y_t \mid x, y_{<t})\right|, \qquad
   w_t = w_{\min} + (1 - w_{\min}) \cdot \frac{R - \mathrm{pos}_t}{\max(R - 1,\, 1)}
   $$
2. Accumulate weighted divergence $Z_t = w_t D_t$ causally along strictly prior positions $1, \dots, t-1$ (zero at position 1):
   $$
   S_{t-1} = \sum_{i < t} Z_i, \qquad W_{t-1} = \sum_{i < t} w_i
   $$
3. Calibrate the per-step budget from each sequence's $q$-quantile divergence (defaults: $q = 0.9, k = 1.0, \delta_{b,\min} = 0.02$). Deduct spent prefix divergence to obtain $c_t$, capped at static $\delta$:
   $$
   \delta_b^{\mathrm{seq}} = \operatorname{clamp}\!\Big(k \cdot \operatorname{quantile}_q(D_{1:T}),\; \delta_{b,\min},\; 5\,\delta_{b,\min}\Big), \qquad
   c_t = \min\!\Big(\delta,\; \delta + \delta_b^{\mathrm{seq}} W_{t-1} - S_{t-1}\Big)
   $$
4. Apply the directional retention rule with $r_t = \pi_\theta(y_t \mid x, y_{<t}) / \mu(y_t \mid x, y_{<t})$. Updates moving back toward $\mu$ stay active, while outward updates must fit inside remaining budget:
   $$
   \operatorname{keep}(t) \iff \hat{A}_t(r_t - 1) \le 0 \;\lor\; Z_t \le c_t
   $$

CPPO adds zero extra forward passes and replaces DPPO-TV's mask function directly. Setting $w_{\min} = 1.0$ yields pure prefix-budget DPPO-TV. Relaxing $\delta_{b,\min}$ so $c_t \equiv \delta$ recovers standard DPPO-TV.

---

## 4. Correcting the Train-Inference Mismatch Ratio: TIS, MIS, RS, IcePop, and KPop

Next, examine the left factor $\rho_t^{\mathrm{mismatch}} = \pi_{\theta_{\mathrm{old}}} / \mu_{\theta_{\mathrm{old}}}$ (or $\pi_\theta / \mu_{\theta_{\mathrm{old}}}$ in Bypass mode). In mid-2025, Yao et al. (*Your Efficient RL Framework Secretly Brings You Off-Policy RL Training*) showed that pairing vLLM / SGLang rollout with FSDP / Megatron training causes off-policy drift even under synchronous single-step updates. Liu, Li et al. (*When Speed Kills Stability*) then characterized this collapse via $D_{\mathrm{TV}}$ (directional bias) and $\chi^2$ divergence (variance explosion). Five composable remedies—**TIS, MIS, RS, IcePop, and KPop**—now sit in `verl`'s `rollout_correction` module.

The figure below compares all five across three views. The left panel plots token-level weight curves $w(\rho_t)$ and cutoff points. Upper right shows sequence geometric-mean rejection sampling (RS). Lower right compares KPop's symmetric binary-KL region against IcePop's fixed ratio cone in $(p_{\mathrm{roll}}, p_{\mathrm{train}})$ space.

![Comparison of TIS, MIS, RS, IcePop, and KPop effective weight curves, sequence geometric-mean filtering, and probability-space acceptance regions](./assets/rl-tis-mis-rs-icepop-kpop-curves.svg)

### 4.1 TIS, MIS, and RS: Capping, Zeroing, and Sequence Rejection Sampling

Inside `verl`'s `rollout_correction` pipeline, the trainer computes $\log \rho_t = \log \pi_{\mathrm{train}}(y_t) - \log \mu_{\mathrm{rollout}}(y_t)$, clamps it to `[-20, 20]`, and routes it through three orthogonal operations.

#### TIS (Truncated Importance Sampling)

TIS caps the importance weight from above with $w_t^{\mathrm{TIS}} = \operatorname{sg}[\min(\rho_t, C)]$ (typically $C = 2.0$). On the left panel's reddish-brown curve, $w = \rho_t$ for $\rho_t \le C$ and flattens at $C$ for $\rho_t > C$. Gradient direction stays intact while magnitude is bounded. TIS keeps **100% sample utilization**, trading small truncation bias for lower second moments in throughput-focused async RL. Because Sequence-TIS (capping $\prod_t \rho_t$) suffers high variance on long sequences, production stacks usually pick **Token-TIS**.

#### MIS (Masked Importance Sampling)

Under heavier mismatch or staleness, capping outlier weights at $C$ can still leave wrong-direction gradients active. On the left panel's muted-green curve, MIS tracks $w = \rho_t$ for $\rho_t \le C$ and **drops to `0`** for $\rho_t > C$. It discards outlier tokens or full sequences, trading minor sample loss for tail safety.

#### RS (Rejection Sampling) and Token Veto

RS updates the binary `response_mask` directly. It keeps only samples inside a two-sided interval $[\tau_{\mathrm{low}}, \tau_{\mathrm{high}}]$ (often symmetric $[1/\varepsilon, \varepsilon]$) and composes orthogonally with token IS weights.

- Token-RS filters token by token and leaves holes inside sequences.
- Sequence-RS checks the product ratio $\exp(\sum_t \log \rho_t)$ per trajectory and is overly sensitive on long sequences.
- Geometric-RS (`geo_rs`, upper-right panel) evaluates sequence geometric-mean ratio $\bar{\rho}_{\mathrm{geo}} = \exp\!\big(\frac{1}{T}\sum_t \log \rho_t\big)$. It keeps (`mask = 1`) or drops (`mask = 0`) the full trajectory without length-exponential blow-up.
- Token Veto acts as an independent circuit breaker alongside IS and RS. If any single token in a sequence hits an extreme low ratio (such as $\rho_t < 10^{-4}$), the system drops the entire trajectory to block garbled rollouts.

For monitoring, second-moment **$\chi^2$ divergence** detects IS variance blow-up earlier than mean `kl`:

$$
\chi^2_{\mathrm{token}} = \mathbb{E}\big[\rho_t^2\big] - 1, \qquad
\widehat{D}_{\mathrm{KL}}^{(k_3)} = \mathbb{E}\big[\rho_t - \log \rho_t - 1\big]
$$

Token-TIS variance stays controlled while $\chi^2_{\mathrm{token}} < 1$. When $\chi^2_{\mathrm{token}} \gg 1$, a few outliers dominate the weight distribution. Enable Geometric-RS or Token Veto, or reduce async weight staleness instead of raising $C$.

### 4.2 IcePop and KPop: From Fixed Two-Sided Ratio Windows to Symmetric Binary-KL Filtering

During RL training of the trillion-parameter MoE model **Ring-1T** (`arXiv:2510.18855`), Ant Group (inclusionAI) saw vanilla GRPO suffer gradient-norm spikes and reward collapse near step 200 on long chains of thought. They proposed **IcePop**, which separates train-infer mismatch ratio $k_{i,t} = \pi_{\mathrm{train}}(y_{i,t}) / \pi_{\mathrm{infer}}(y_{i,t})$ from policy ratio $r_{i,t}$ and adds an outer two-sided hard mask (two-sided Token-MIS):

$$
\mathcal{M}_{\mathrm{IcePop}}(k_{i,t}) =
\begin{cases}
k_{i,t}, & k_{i,t} \in [\alpha, \beta] \quad (\text{default } \alpha = 0.5,\; \beta = 5.0) \\
0, & \text{otherwise}
\end{cases}
$$

On the left panel's blue curve, IcePop preserves $w = \rho_t$ inside $[\alpha, \beta]$ and zeroes both $\rho_t < \alpha$ and $\rho_t > \beta$. Whenever the two engines disagree beyond a fixed multiple, IcePop isolates that token as numerical divergence or an MoE routing flip.

In follow-up work **KPop** (*Taming Training–Inference Mismatch in Reinforcement Learning with Adaptive Masking Regions*, 2026, deployed on Ring-2.6-1T), Ant Group and NUS exposed a shared blind spot in IcePop and standard MIS: **a fixed ratio window $[\alpha, \beta]$ ignores absolute probability scale**.

KPop keeps the outer IS weight $\rho_t = p_{\mathrm{train}} / p_{\mathrm{roll}}$, but replaces the ratio window with a **symmetric binary KL divergence** gate on the sampled token:

$$
\operatorname{keep}_{\mathrm{KPop}}(t) \iff
\max\!\Big(
D_{\mathrm{KL}}^B(p_{\mathrm{train}} \| p_{\mathrm{roll}}),\;
D_{\mathrm{KL}}^B(p_{\mathrm{roll}} \| p_{\mathrm{train}})
\Big) \le \phi
$$

Here $D_{\mathrm{KL}}^B(a \| b) = a \log \frac{a}{b} + (1 - a)\log\frac{1-a}{1-b}$. A second-order Taylor expansion around $p_{\mathrm{train}} \approx p_{\mathrm{roll}} \approx p$ gives:

$$
D_{\mathrm{KL}}^B \approx \frac{p}{2(1 - p)}\,(\log \rho)^2
$$

The scale factor $\frac{p}{2(1-p)}$ increases steeply with $p$ and explains the lower-right panel's geometry. On low-probability exploration tokens (such as $p = 0.01$), the factor is about `0.005`. Multi-fold fluctuations in $\rho$ still yield tiny binary KL, so KPop accepts a wider zone than IcePop's wedge and keeps rare exploration tokens. On high-confidence tokens (such as $p = 0.90$), the factor jumps nearly three orders of magnitude to `4.5`. IcePop's wedge still lets $p_{\mathrm{train}}$ fall to `0.45`, while KPop hugs the diagonal tightly (permitting only `[0.76, 0.98]` at $\phi = 0.08$) and blocks confident mismatch.

> [!IMPORTANT] Two Engineering Constraints for Implementing and Composing KPop
> 1. Always reject non-finite values: if bad `logprob` inputs or probabilities near `0` or `1` yield `NaN` or `Inf` in either binary-KL direction, the gate must output `reject` and log `bad_kl_ratio`. Never replace non-finite KL with `0` by default, or corrupt tokens will pass as zero-mismatch.
> 2. Do not stack KPop with DPPO or CPPO: KPop applies **symmetric** binary-KL rejection regardless of update direction. DPPO and CPPO exempt safe updates moving back toward the behavior policy. Stacking them lets KPop erase that exemption while double-weighting outer IS ratios on top of internal TIS.

### 4.3 Complementary Roles Across Three Other Mismatch-Correction Tracks

Alongside multiplicative weighting and filtering, Syscrafts's post-training series covers three complementary tracks:

| Track | Representative Method & Article | Mechanism | Best-Fit Scenario |
| :--- | :--- | :--- | :--- |
| **Multiplicative Weighting / Filtering** | TIS / MIS / RS / IcePop / KPop (Section 4 here) | Caps $\rho_t$ or hard-filters via fixed ratio window or symmetric binary KL | Minimal code intrusion, zero extra forward pass, standard open-source baseline |
| **Distribution-Aligned Resampling** | [Selective Importance Sampling (SIS)](/post/selective-importance-sampling-off-policy-rl) | Per-token rejection sampling via Top-$K$ local envelopes turns accepted tokens into weight-1 on-policy samples and passes the rest to downstream IS/clipping | Avoids wasting samples, handles high weight staleness with low bias, and composes with DPPO / CPPO |
| **Additive Gradient Debiasing** | [Score Centering (SC)](/post/score-centering-off-policy-rl-gradient) | Subtracts the sampling distribution's expected score $\bar{s}_q(h_t)$ at each prefix $h_t$, eliminating mean score drift | Orthogonal to multiplicative IS and patches residual cross-step feedback drift after clipping/masking |
| **Sparse Structure Locking** | [MoE Routing Replay (R2 / R3)](/post/moe-rl-routing-replay-r2-r3) | Captures discrete Top-$k$ expert IDs from rollout or old policy and replays them during training forward and backward | Targets discrete routing flips in deep sparse MoE models and cuts cascading error at the source |

---

## 5. Bitwise Train-Inference Alignment: Current State, Engineering Value, and Boundaries

Algorithmic corrections patch gradients while tolerating engine mismatch. From late 2025 through 2026, a complementary systems approach matured: **using batch-invariant deterministic kernels and shared train-infer operators so inference and training emit bitwise-identical `logprob` values under identical weights**.

### 5.1 Three Nested Concepts and Root Causes of Nondeterminism

Engineering discussions often conflate determinism, batch invariance, and full-model train-infer consistency. These three properties are strictly nested.

At the base sits **single-operator determinism**. Running the exact same tensor inputs and shapes repeatedly on the same hardware produces bitwise-identical outputs.

One level up sits **Batch Invariance**. Even if batch size, request ordering, or effective length changes under chunked prefill or Automatic Prefix Caching (APC) hits, any token with identical preceding context produces bitwise-identical output. Full prefill on a fresh prompt and incremental tail prefill after a cache hit must match bit for bit on shared tail tokens.

At the top sits **full-model bitwise train-inference alignment**. It spans both the inference engine (continuous batching, Paged/Radix KV cache, decode graphs) and training framework (sequence packing, activation recomputation, distributed sharding). Same-weight forward passes satisfy `train-infer KL == 0` with zero max per-token probability difference.

Thinking Machines Lab (Horace He et al., Sept 2025, *Defeating Nondeterminism in LLM Inference*) showed that most modern LLM forward kernels avoid nondeterministic atomic adds and repeat identically at fixed shapes. Consistency breaks when **kernels switch tiling and reduction order as runtime shapes change**. Because floating-point addition is non-associative ($(a + b) + c \neq a + (b + c)$), four runtime optimizations alter accumulation order for the same token:

- Dynamic Split-K / Stream-K GEMM partitioning: varying batch size makes GEMM dispatch pick different $K$-axis splits or cross-CTA reductions.
- Sequence-length kernel thresholds in Norms and Softmax: different sequence lengths pick kernel templates with different reduction block sizes or compensation steps.
- Attention Split-KV and KV-cache layout differences: prefill, chunked prefill, and decode partition KV blocks along different reduction boundaries.
- Address-dependent memory access: some sparse or paged attention kernels traverse KV blocks in physical page-address order, making reduction order vary with allocator state.

### 5.2 Open-Source Ecosystem and Frontier Implementations

Batch-invariant kernels and bitwise alignment have moved from prototypes into open-source inference libraries and large-scale RL stacks.

On the open-source side, Thinking Machines Lab released `batch_invariant_ops` covering three reduction families. It adapts RMSNorm (single-block per-row data-parallel reduction), Matmul (fixed tiling without dynamic Split-K / Stream-K), and Attention (fixed Split-KV tile size and deterministic KV write order). At temperature $0$, this ran 1,000 repeats with zero divergence at ~`20%` kernel overhead. **vLLM**, **SGLang**, and **FlashInfer** then merged deterministic attention and batch-invariant modes for opt-in use.

For 1M-context sparse MoE RL, **DeepSeek-V4** (`arXiv:2606.19348`) pairs native FP4 rollout weights with custom batch-invariant kernels covering CSA/HCA hybrid attention and MoE routing blocks. This achieves `train-infer KL = 0` on forward passes. To protect training speed, the system enforces bitwise parity only on forward passes and keeps fast proxy kernels on backward passes.

**MiniMax-M4 / Forge V2.0** (`arXiv:2612.11484` §5.4) enables bitwise alignment by default on its 2.74T model under an "inference-first" rule. For heavy runtime-dominant kernels (like `MegaMoE`), training calls inference kernels directly. For lightweight ops (like `RMSNorm`), inference mirrors training kernels alongside `split-k=1` GEMMs and fixed-tree TP All-Reduce. Measurements (see [MiniMax-M4 Post-Training and RL Architecture](/post/minimax-m4-rl-mopd-forge) Section 5.4) show `97.25%` inference efficiency and `87.50%` training efficiency. Zeroing same-weight numerical mismatch costs only `4.36%` end-to-end throughput.

### 5.3 What Bitwise Alignment Solves and What It Cannot Solve

Mapped onto the dual importance ratio plane, both the payoff and limits of bitwise alignment are clear:

![Applicability boundaries of bitwise train-inference alignment and modern layered RL architecture](./assets/rl-bitwise-boundary-evolution.svg)

Bitwise alignment solves four same-weight engine problems.

First, it **zeroes Step-0 $\rho_t^{\mathrm{mismatch}}$ under identical weights**. Removing cross-engine numeric divergence lets mismatch-sensitive, non-stopping objectives like CISPO train stably over long horizons with minimal IS tuning.

Second, it **eliminates APC-hit and chunked-prefill prefix drift**. Cache hits and full prefills emit identical activations and logits in multi-turn agent loops and shared-prefix group rollouts.

Third, in synchronous single-step RL where $\mu_{\theta_{\mathrm{old}}} \equiv \pi_{\theta_{\mathrm{old}}}$ holds bitwise, the trainer reuses `rollout_log_prob` directly. That **eliminates `old_log_prob` recomputation** and removes same-weight MoE boundary routing flips.

Fourth, it **isolates debugging variables**. When reward drops or entropy collapses, engineers can rule out framework numeric drift and reduction order immediately and inspect hyperparameters, rewards, or data.

By contrast, four structural drift sources stay outside bitwise alignment's reach.

First is **weight staleness in async and semi-async pipelines ($\theta_{\mathrm{roll}} \neq \theta_{\mathrm{train}}$)**. To keep GPUs utilized, large RL systems (including Forge V2.0's sliding window and fully async frameworks) let rollout workers sample from weights $1\text{–}k$ steps behind. Once weight versions differ, $r_t^{\mathrm{policy}} \neq 1$ persists even with bitwise kernels.

Second is **multi-mini-batch and multi-epoch sample reuse** in strictly synchronous RL. Weights change starting from mini-batch 2, so training still requires a policy trust region.

Third is **heterogeneous precision, speculative decoding, and cross-repo maintenance**. Many teams pair FP8 / FP4 / INT4 KV-cache inference with BF16 training or speculative draft models. Maintaining full-model bitwise parity across fast-moving open-source stacks (vLLM / SGLang + `verl`) adds ongoing cross-repo sync work on top of `5%–20%` kernel overhead.

Fourth is **sampler truncation bias and cross-model distillation**. Renormalization shifts from `top-p` / `top-k` truncation belong to sampler semantics, not forward kernels. In multi-teacher on-policy distillation (MOPD, see [From On-Policy Distillation to Multi-Teacher MOPD](/post/mopd-multi-teacher-on-policy-distillation)), teacher and student weights differ intentionally. That distribution gap is the learning signal itself and cannot be aligned away.

---

## 6. Engineering Selection Matrix and Layered Composition Rules

Given the algorithmic trade-offs and system boundaries above, teams can choose their stack based on engineering resources and model architecture:

| Team & System Profile | Recommended Low-Level Layer (for $\rho_t^{\mathrm{mismatch}}$) | Recommended Trust Region (for $r_t^{\mathrm{policy}}$) | Core Trade-Off |
| :--- | :--- | :--- | :--- |
| **Vertically integrated frontier lab** (unified model & kernel stack) | End-to-end low-bit QAT + inference-first bitwise alignment (`< 5%` end-to-end cost) | CISPO or SAPO + tight semi-async window control | Upfront kernel investment buys simple objectives and clear attribution |
| **Open-source multi-model platform** (vLLM / SGLang + `verl`) | Align temperature & truncation semantics, enable MoE R3 as needed, and pair with Token-TIS / KPop or SIS + Score Centering | DAPO (solid baseline) or DPPO-KL / CPPO (Bypass mode, preferred under high staleness) | Avoids full-stack bitwise maintenance and lets the algorithm layer absorb residual mismatch and async staleness |
| **High-sparsity MoE long-CoT RL** | R3 routing replay or KPop symmetric binary KL (do not mix KPop with DPPO/CPPO), plus Geometric-RS / Token Veto | GSPO / SAPO or DPPO-KL (`clip_ratio_c >= 20`) | Prioritizes suppressing discrete routing jumps and confident negative variance without dropping rare exploration tokens |

In production, four layered composition rules govern training stability and maintenance cost.

#### Separate System Alignment from Algorithmic Trust Regions

Bitwise alignment clears same-weight engine noise for `< 5%` throughput cost, handling the left factor $\rho_t^{\mathrm{mismatch}}$. Algorithmic trust regions handle async weight staleness, multi-step reuse, and exploration-exploitation trade-offs, handling the right factor $r_t^{\mathrm{policy}}$. Both layers address distinct error sources and complement each other.

#### Share Forward Kernels and Quantization Contracts Across Stages

DeepSeek-V4 and MiniMax-M4 carry unified block-scaled low-bit QAT and shared forward kernels from pre-training or mid-training onward. This avoids patching BF16-to-FP4/FP8 mismatch during post-training. Training forward, RL rollout, and online serving operate under one numerical contract.

#### Favor Scale-Aware and Directional Trust Regions

GRPO and IcePop rely on fixed ratio intervals that ignore probability scale and zero out-of-bound gradients. Under sparse MoE or high weight staleness, prefer binary divergence gates (DPPO / KPop), causal prefix budgets (CPPO), smooth asymmetric soft gating (SAPO), or additive debiasing (Score Centering). These constraints account for both probability scale and update direction.

#### Lower Gradient Variance with Dense Online Supervision

Sparse terminal rewards over tens of thousands of tokens inflate policy-gradient variance and amplify sensitivity to tiny numerical mismatches. Multi-teacher on-policy distillation (MOPD) and Hybrid OPD + RLVR provide dense per-token feedback. Reducing variance at the supervision source lets low-variance trust regions scale steadily with compute.

---

## References

1. Ronald J. Williams. **[Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning](https://doi.org/10.1007/BF00992696)**. Machine Learning, 8(3–4):229–256, 1992. — Introduces REINFORCE and the log-derivative trick, laying the foundation for model-free policy gradients and baseline variance reduction (Sections 1.1–1.2).
2. Richard S. Sutton, David A. McAllester, Satinder P. Singh, and Yishay Mansour. **[Policy Gradient Methods for Reinforcement Learning with Function Approximation](https://proceedings.neurips.cc/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html)**. NeurIPS 1999. — Establishes the Policy Gradient Theorem, showing that policy gradients do not depend on derivatives of environment transition dynamics (Section 1.1).
3. John Schulman, Philipp Moritz, Sergey Levine, Michael Jordan, and Pieter Abbeel. **[High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438)**. arXiv:1506.02438, 2015. — Introduces Generalized Advantage Estimation (GAE), establishing low-variance Critic-based value baselines $V_\phi$ (Section 1.2).
4. John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov. **[Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)**. arXiv:1707.06347, 2017. — Introduces the PPO-Clip trust-region surrogate objective based on importance sampling ratio clipping (Sections 1.2 and 2–3).
5. Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Mingchuan Zhang, Y. K. Li, Y. Wu, and Daya Guo. **[DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)**. arXiv:2402.03300, 2024. — Introduces GRPO and group-relative advantage estimation, the starting point of the critic-free policy gradient lineage covered here.
6. DeepSeek-AI. **[DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948)**. arXiv:2501.12948, 2025. — Demonstrates large-scale GRPO scaling on long chain-of-thought RL with verifiable rewards.
7. Qiying Yu, Zheng Zhang, Ruofei Zhu, Yufeng Yuan, Xiaochen Zuo, Yu Yue, et al. (ByteDance Seed & Tsinghua AIR). **[DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476)**. arXiv:2503.14476, 2025. — Introduces Clip-Higher, token-level policy gradient loss, dynamic sampling, and soft overlong penalties (Section 3.2).
8. MiniMax Team. **[MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention](https://arxiv.org/abs/2506.13585)**. arXiv:2506.13585, 2025. — Introduces CISPO with stop-gradient clipped importance weights (Section 3.4).
9. Chujie Zheng, Shixuan Liu, Mingze Li, Xiong-Hui Chen, Bowen Yu, Chang Gao, Kai Dang, Yuqiong Liu, Rui Men, An Yang, Jingren Zhou, and Junyang Lin (Qwen Team). **[Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071)**. arXiv:2507.18071, 2025. — Introduces sequence geometric-mean ratio clipping in GSPO (Section 3.3).
10. Chang Gao, Chujie Zheng, Xiong-Hui Chen, Kai Dang, Shixuan Liu, Bowen Yu, An Yang, Shuai Bai, Jingren Zhou, and Junyang Lin (Qwen Team). **[Soft Adaptive Policy Optimization](https://arxiv.org/abs/2511.20347)**. arXiv:2511.20347, 2025. — Introduces SAPO with smooth asymmetric-temperature Sigmoid gating (Section 3.3).
11. Penghui Qi, Xiangxin Zhou, Zichen Liu, Tianyu Pang, Chao Du, Min Lin, and Wee Sun Lee (Sea AI Lab & NUS). **[Rethinking the Trust Region in LLM Reinforcement Learning](https://arxiv.org/abs/2602.04879)**. arXiv:2602.04879, 2026. — Analyzes probability-scale defects in ratio clipping and proposes Binary-KL / Binary-TV divergence trust regions in DPPO (Section 3.5).
12. Renjie Mao, Xiangxin Zhou, Lvfang Tao, Yixin Ding, Yu Shi, Yongguang Lin, Yuheng Wu, Honglin Zhu, Qian Qiu, and Wenxi Zhu (Tencent Hunyuan). **[Beyond Uniform Token-Level Trust Region in LLM Reinforcement Learning](https://arxiv.org/abs/2606.10968)**. arXiv:2606.10968, 2026. — Proposes position-weighted cumulative prefix-divergence budgets in CPPO (upstream implementation in [`verl-project/verl#6731`](https://github.com/verl-project/verl/pull/6731); Section 3.6).
13. Feng Yao, Liyuan Liu, Dinghuai Zhang, Chengyu Dong, Jingbo Shang, and Jianfeng Gao. **[Your Efficient RL Framework Secretly Brings You Off-Policy RL Training](https://fengyao.notion.site/off-policy-rl)**. Technical Blog, 2025. — Exposes hidden off-policy drift from decoupled inference and training engines and introduces Token-TIS correction (Section 4.1).
14. Jiacai Liu, Yingru Li, Yuqian Fu, Jiawei Wang, Qian Liu, and Yu Shen. **[When Speed Kills Stability: Demystifying RL Collapse from the Training-Inference Mismatch](https://yingru.notion.site/When-Speed-Kills-Stability-Demystifying-RL-Collapse-from-the-Inference-Training-Mismatch-271211a558b7808d8b12d403fd15edda)**. Technical Blog, 2025. — Characterizes train-inference collapse via $D_{\mathrm{TV}}$ and $\chi^2$ divergence and introduces MIS (Section 4.1).
15. verl Contributors. **[Rollout Correction in verl](https://verl.readthedocs.io/en/latest/algo/rollout_corr.html)**. verl Official Documentation, 2025–2026. — Defines Decoupled and Bypass modes plus composable `rollout_is` / `rollout_rs` / Token Veto pipelines (Sections 1.4 and 4.1).
16. Ling Team (inclusionAI / Ant Group). **[Every Step Evolves: Scaling Reinforcement Learning for Trillion-Scale Thinking Model](https://arxiv.org/abs/2510.18855)**. arXiv:2510.18855, 2025. — Introduces IcePop two-sided cross-engine ratio masking on trillion-parameter MoE Ring-1T (Section 4.2).
17. Jia Guo, Yan Sun, Zhenyu Huang, Zihao Wang, Zujie Wen, Zhiqiang Zhang, Jun Zhou, and Stanley Kok (Ant Group & NUS). **[KPop: Taming Training–Inference Mismatch in Reinforcement Learning with Adaptive Masking Regions](https://ringtech.notion.site/kpop)**. Technical Report, 2026. — Proposes symmetric binary-KL adaptive filtering KPop (deployed on Ring-2.6-1T; Section 4.2).
18. Horace He and Thinking Machines Lab. **[Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)**. Thinking Machines Lab Blog, 2025. — Identifies dynamic batch-size reduction order as the root cause of inference nondeterminism and introduces batch-invariant RMSNorm / Matmul / Attention kernels (Sections 5.1–5.2).
19. DeepSeek-AI. **[DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)**. arXiv:2606.19348, 2026. — Details native FP4 rollout alignment, custom batch-invariant kernels, and the "bitwise forward + proxy backward" trade-off (Section 5.2).
20. MiniMax Team. **[MiniMax-M4 Technical Report](https://arxiv.org/abs/2612.11484)**. arXiv:2612.11484, 2026. — Details CISPO, end-to-end FP4 QAT, and Forge V2.0 inference-first bitwise alignment (`95.64%` end-to-end efficiency) on a 2.74T model (Sections 3.4 and 5.2).
