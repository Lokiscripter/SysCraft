---
title: "From logprob and Importance Sampling to Train-Inference Consistency: GRPO Variants and Bitwise Alignment"
subtitle: "Deriving logprob and advantage baselines from policy gradients, then mapping DAPO/GSPO/SAPO/CISPO/DPPO/CPPO, TIS/MIS/RS/IcePop/KPop, and bitwise alignment boundaries through the dual importance ratio"
keywords: ["GRPO", "Importance Sampling", "Off-Policy", "Train-Infer Consistency", "CISPO"]
summary: "Why does LLM RL post-training build its loss around logprob, and why do gradients frequently destabilize? Starting from the policy gradient theorem and unbiased baseline variance reduction, this article derives logprob and its distributed computation, factors the total probability ratio into train-inference mismatch and policy update terms, and analyzes mainstream GRPO variants, TIS/MIS/RS/IcePop/KPop correction curves, and bitwise alignment boundaries."
sourceUpdated: "2026-12-29"
---

The optimization chain in LLM reinforcement learning (RL) post-training begins with the per-token log-probability (`logprob`) introduced by the policy gradient theorem, and hinges in production on the importance ratio built from it.

Across long chain-of-thought reasoning, sparse Mixture-of-Experts (MoE), and asynchronous multi-turn agent pipelines, divergence between the sampling distribution and the update distribution arises from two independent sources: numerical and implementation differences between inference and training engines, and policy lag from multi-step sample reuse or asynchronous weight staleness. Looking at a single combined ratio makes it hard to tell whether gradient blow-up came from an overly large policy step or mismatched engine numerics.

This article starts from the policy gradient theorem to explain why RL losses rely on `logprob` and advantage baselines, then details numerically stable `logprob` computation, vocabulary parallelism, and the four tracked `logprob` tensors. Section 2 uses the dual importance ratio decomposition to split existing remedies into two tracks. Section 3 examines mainstream GRPO variants that constrain the policy update ratio (GRPO, DAPO, GSPO, SAPO, CISPO, DPPO, CPPO). Section 4 analyzes methods that correct the train-inference mismatch ratio (TIS, MIS, RS, IcePop, KPop) along with their weighting curves. Sections 5 and 6 examine the state, boundaries, and engineering selection of bitwise train-inference alignment.

---

## 1. From Policy Gradient Derivation to `logprob`: Mathematical Origin and System Semantics

### 1.1 Why RL Losses Require `logprob`: Deriving the Policy Gradient Theorem

Supervised fine-tuning (SFT) operates on fixed offline target sequences $y^* = (y_1^*, \dots, y_T^*)$, minimizing token-level cross-entropy $-\sum_{t=1}^{T} \log \pi_\theta(y_t^* \mid x, y_{<t}^*)$. Because both prefixes and labels come from a static dataset, gradients propagate directly through Softmax and logits back to network weights $\theta$.

Reinforcement learning optimizes a different objective: maximizing expected return over trajectories sampled from the policy itself. Denoting a trajectory by $\tau = (s_1, a_1, \dots, s_T, a_T, s_{T+1})$, its probability under policy $\pi_\theta$ by $P_\theta(\tau)$, and its scalar return by $R(\tau)$, the objective is:

$$
J(\theta) = \mathbb{E}_{\tau \sim P_\theta(\tau)}\big[R(\tau)\big] = \sum_{\tau} P_\theta(\tau)\, R(\tau)
$$

Mapped to autoregressive language models, state $s_t = (x, y_{<t})$ is the prompt plus generated prefix, and action $a_t = y_t$ is the token emitted at step $t$. In single-turn text generation, transitions are deterministic concatenation, so trajectory probability expands into $P_\theta(y \mid x) = \prod_{t=1}^{T} \pi_\theta(y_t \mid x, y_{<t})$. In multi-turn agent or tool-calling workflows, trajectory probability also includes external sandbox or tool observation transitions:

$$
P_\theta(\tau) = p(s_1) \prod_{t=1}^{T} \pi_\theta(a_t \mid s_t)\, P_{\mathrm{env}}(s_{t+1} \mid s_t, a_t)
$$

Two barriers block standard backpropagation through $J(\theta)$. First, drawing a discrete token $y_t \sim \pi_\theta(\cdot \mid x, y_{<t})$ from the vocabulary distribution is non-differentiable, cutting off gradient flow. Second, the reward function $R(\tau)$ (such as a math verifier, unit test suite, or external evaluator) and environment dynamics $P_{\mathrm{env}}$ are typically black-box, non-differentiable, or completely unknown. The policy gradient theorem (Williams, 1992; Sutton et al., 1999) bypasses both barriers in four steps—and this is where `logprob` enters the loss.

First, assuming $R(\tau)$ does not depend explicitly on $\theta$ (depending on $\theta$ only indirectly through the sampled trajectory $\tau$), push the gradient inside the finite-horizon discrete sum (replacing $\sum_\tau$ with $\int d\tau$ for continuous action spaces):

$$
\nabla_\theta J(\theta) = \sum_{\tau} \nabla_\theta P_\theta(\tau)\, R(\tau)
$$

At this point the sum is weighted by the probability gradient $\nabla_\theta P_\theta(\tau)$ rather than a probability distribution, so Monte Carlo sampling cannot estimate it directly, while enumerating all $|\mathcal{V}|^T$ trajectories is intractable.

Second, apply the **Log-Derivative Trick** (also known as the score-function identity). For every trajectory with $P_\theta(\tau) > 0$, multiply and divide by $P_\theta(\tau)$ and use $\frac{\nabla_\theta P_\theta(\tau)}{P_\theta(\tau)} = \nabla_\theta \log P_\theta(\tau)$ to restore the probability weight:

$$
\nabla_\theta J(\theta)
= \sum_{\tau} P_\theta(\tau)\,\frac{\nabla_\theta P_\theta(\tau)}{P_\theta(\tau)}\, R(\tau)
= \sum_{\tau} P_\theta(\tau)\,\nabla_\theta \log P_\theta(\tau)\, R(\tau)
= \mathbb{E}_{\tau \sim P_\theta(\tau)}\!\left[\nabla_\theta \log P_\theta(\tau)\, R(\tau)\right]
$$

The gradient is now back in the form of an expectation under $P_\theta(\tau)$, which can be estimated without bias by drawing rollout trajectories from the current policy.

Third, take the natural logarithm of $P_\theta(\tau)$ to turn the trajectory product into a sum:

$$
\log P_\theta(\tau)
= \log p(s_1) + \sum_{t=1}^{T} \log \pi_\theta(a_t \mid s_t) + \sum_{t=1}^{T} \log P_{\mathrm{env}}(s_{t+1} \mid s_t, a_t)
$$

When differentiating with respect to $\theta$, neither the initial prompt distribution $p(s_1)$ nor environment transition dynamics $P_{\mathrm{env}}(s_{t+1} \mid s_t, a_t)$ depend on $\theta$, so $\nabla_\theta \log p(s_1) = \mathbf{0}$ and $\nabla_\theta \log P_{\mathrm{env}}(\cdot) = \mathbf{0}$. Every unknown environment term drops out automatically, leaving only the log-probability gradients of the model's own actions:

$$
\nabla_\theta J(\theta)
= \mathbb{E}_{\tau \sim P_\theta(\tau)}\!\left[\left(\sum_{t=1}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t)\right) R(\tau)\right]
$$

Specialized to autoregressive LLM generation ($s_t = (x, y_{<t})$, $a_t = y_t$), this becomes:

$$
\nabla_\theta J(\theta)
= \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)}\!\left[\left(\sum_{t=1}^{T} \nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t})\right) R(x, y)\right]
$$

This derivation also explains token masking in multi-turn agent RL: tool outputs and environment observations appended to the context come from $P_{\mathrm{env}}$ with zero gradient with respect to $\theta$, so training frameworks set `response_mask = 1` strictly on model-generated tokens and mask out prompt and environment tokens.

Fourth, translate the gradient expression into a scalar objective for automatic differentiation. Frameworks like PyTorch and Megatron run gradient descent (minimizing a scalar loss), whereas RL maximizes $J(\theta)$. Given $N$ sampled rollouts $\{(x_i, y_i)\}_{i=1}^{N}$ with scalar weights $A_{i,t}$ (equal to $R(x_i, y_i)$ in vanilla REINFORCE), construct the surrogate loss:

$$
\mathcal{L}_{\mathrm{PG}}(\theta)
= -\frac{1}{N}\sum_{i=1}^{N}\sum_{t=1}^{T_i} \operatorname{sg}\!\big[A_{i,t}\big]\,\log \pi_\theta(y_{i,t} \mid x_i, y_{i,<t})
$$

Here $\operatorname{sg}[\cdot]$ denotes stop-gradient (`.detach()`), blocking gradients from flowing into reward or advantage estimates. Differentiating $\mathcal{L}_{\mathrm{PG}}(\theta)$ yields $-\widehat{\nabla_\theta J(\theta)}$, so minimizing it steps along the estimated ascent direction of $J(\theta)$. Note that the scalar magnitude of $\mathcal{L}_{\mathrm{PG}}(\theta)$ does not track model quality—it can fluctuate or increase even as return improves; its sole job is generating the policy gradient during backpropagation.

Comparing $\mathcal{L}_{\mathrm{PG}}(\theta)$ against SFT cross-entropy $\mathcal{L}_{\mathrm{SFT}}(\theta) = -\frac{1}{N}\sum_{i,t}\log \pi_\theta(y_{i,t}^* \mid x_i, y_{i,<t}^*)$ exposes a direct structural link: SFT is the special case with fixed offline targets and constant weight $A_{i,t} \equiv +1$, pushing up the `logprob` of every demonstration token. RL replaces the constant $+1$ with signed weights $A_{i,t}$ on self-sampled rollouts—lifting `logprob` when $A_{i,t} > 0$ and suppressing it when $A_{i,t} < 0$. That sign flip is also the source of the vocabulary-wide diffusion noise under negative advantages examined in Section 2.3.

### 1.2 Unbiased Baseline Variance Reduction and Advantage: From REINFORCE to PPO / GRPO

Plugging raw returns $R(\tau)$ directly into the policy gradient (vanilla REINFORCE) is unbiased in expectation, yet suffers two major drawbacks in LLM training. First, Monte Carlo variance is high because trajectory returns span wide ranges across prompts and stochastic rollouts, making finite-batch gradients noisy. Second, when a reward model or verifier produces strictly non-negative scores (such as $R \in [0.4, 0.9]$ or binary $0/1$), every nonzero rollout receives a positive coefficient: updates push up the `logprob` of both strong and mediocre responses, relying solely on relative magnitudes under Softmax normalization to squeeze down weaker actions, which hurts signal-to-noise ratio and slows convergence.

Subtracting a **baseline** reframes the gradient signal from absolute return to relative performance above or below average. At step $t$, fix the prefix $(x, y_{<t})$ and choose any baseline $b(x, y_{<t})$ that **does not depend on the current action $y_t$** (under outcome supervision, often a prompt-only baseline $b(x)$). Under strict on-policy sampling $y_t \sim \pi_\theta(\cdot \mid x, y_{<t})$, the baseline's expected gradient contribution is identically zero:

$$
\begin{aligned}
\mathbb{E}_{y_t \sim \pi_\theta(\cdot \mid x, y_{<t})}\!\left[\nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t})\, b(x, y_{<t})\right]
&= b(x, y_{<t}) \sum_{y_t \in \mathcal{V}} \pi_\theta(y_t \mid x, y_{<t})\,\frac{\nabla_\theta \pi_\theta(y_t \mid x, y_{<t})}{\pi_\theta(y_t \mid x, y_{<t})} \\
&= b(x, y_{<t})\,\nabla_\theta\!\left(\sum_{y_t \in \mathcal{V}} \pi_\theta(y_t \mid x, y_{<t})\right) \\
&= b(x, y_{<t})\,\nabla_\theta(1) = \mathbf{0}
\end{aligned}
$$

Taking the outer expectation over prefixes $(x, y_{<t})$ still yields zero. Replacing $R$ with $R - b$ therefore keeps the expected gradient strictly unbiased while centering weights around zero and cutting estimator variance. One boundary condition matters here: this zero-expectation proof relies on the sampling distribution matching the differentiated policy ($y_t \sim \pi_\theta$). Once train-inference mismatch or async staleness causes $q \neq \pi_\theta$, $\mathbb{E}_{y_t \sim q}[\nabla_\theta \log \pi_\theta] \neq \mathbf{0}$, breaking zero-mean centering and creating cumulative Mean-Score Drift (see [Score Centering](/post/score-centering-off-policy-rl-gradient) Section 1).

By causality, action $a_t$ can only affect present and future rewards $G_t = \sum_{k=t}^{T} \gamma^{k-t} r_k$, not past rewards $r_1, \dots, r_{t-1}$ (whose expected gradient contribution at step $t$ is likewise zero). Subtracting state value $V^\pi(s_t)$ from action value $Q^\pi(s_t, a_t)$ defines the **Advantage function**:

$$
A^\pi(s_t, a_t) = Q^\pi(s_t, a_t) - V^\pi(s_t), \qquad
\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim P_\theta(\tau)}\!\left[\sum_{t=1}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, A^\pi(s_t, a_t)\right]
$$

$A^\pi(s_t, a_t)$ measures how much better $a_t$ performs than the policy's average action at $s_t$, driving `logprob` up when positive and down when negative. Around low-variance baseline construction, LLM RL has converged on two mainstream families.

The first is **Actor-Critic / PPO** (Schulman et al., 2015, 2017), which trains a separate value network (Critic) $V_\phi(s_t)$ as a per-token baseline and computes $A_t$ via temporal-difference errors $\delta_t = r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t)$ and Generalized Advantage Estimation (GAE). Accurate value predictions keep variance low, at the cost of doubling trainable model and optimizer static memory and introducing Critic bootstrap bias under sparse terminal rewards.

The second is **critic-free group baselines / GRPO** (DeepSeekMath). For each prompt $x$, the system samples $G$ trajectories $\{y_1, \dots, y_G\}$, takes the group mean reward $\bar{R}_G = \frac{1}{G}\sum_{j=1}^{G} R_j$ as an empirical baseline, and normalizes by group standard deviation $\sigma_G$ to form $\hat{A}_i = (R_i - \bar{R}_G) / (\sigma_G + \delta)$. Removing the Critic saves its full training memory and compute; for the exact $\frac{G-1}{G}$ algebraic relationship between the self-inclusive mean $\bar{R}_G$ and the unbiased leave-one-out RLOO baseline $\bar{R}_{-i}$, see [GRPO Algorithm Mechanics and Implementation](/post/grpo-algorithm-mechanics) Section 3.

![End-to-end derivation flow from policy gradient theorem to logprob, unbiased baseline variance reduction, surrogate loss, and off-policy importance sampling](./assets/rl-policy-gradient-to-logprob-flow.svg)

Under on-policy sampling ($y \sim \pi_\theta$), the chain is complete: RL losses center on $\log \pi_\theta$ because the Log-Derivative Trick removes non-differentiable sampling and unknown environment transitions via `logprob`, while baselines and advantages cut variance and supply signed update directions. The moment rollouts are reused across multiple mini-batches or generated by a separate inference engine, on-policy sampling no longer holds and the gradient must be upgraded to Section 2's importance ratio $\frac{\pi_\theta}{\mu_{\theta_{\mathrm{old}}}} = \exp(\log \pi_\theta - \log \mu_{\theta_{\mathrm{old}}})$. Before turning to that upgrade, Sections 1.3 and 1.4 lay out how distributed RL systems compute `logprob` stably and track its four policy snapshots.

### 1.3 Numerically Stable `logprob`, Vocab Parallelism, and Sampling Semantics

In an autoregressive language model, given prompt $x$ and generated prefix $y_{<t} = (y_1, \dots, y_{t-1})$, policy $\pi_\theta$ emits full-vocabulary unnormalized scores (logits) $\mathbf{z}_t \in \mathbb{R}^{|\mathcal{V}|}$ at step $t$, converted to probabilities via Softmax. The **log-probability (`logprob`)** of sampled token $y_t$ is:

$$
\log \pi_\theta(y_t \mid x, y_{<t}) = z_{t, y_t} - \log \sum_{v \in \mathcal{V}} \exp(z_{t, v})
$$

Because discrete probabilities satisfy $0 < \pi_\theta(y_t \mid x, y_{<t}) \le 1$, token-level `logprob` is always $\le 0$: values near $0$ indicate high confidence, while values heading toward $-\infty$ indicate low probability. The sequence log-likelihood of a complete response $y = (y_1, \dots, y_T)$ is the sum of its token log-probabilities:

$$
\log \pi_\theta(y \mid x) = \sum_{t=1}^{T} \log \pi_\theta(y_t \mid x, y_{<t})
$$

When reading RL codebases, distinguish two tensor shapes often sharing the name `log_probs`: full-vocabulary `log_softmax` outputs have shape `[B, S, V]`, whereas gathering by sampled token IDs (`labels`) produces target-token `logprob` of shape `[B, S]` (or `[B, R]` sliced to the response span). Beyond the policy-gradient requirement proved in Section 1.1, staying in log space rather than raw probability $p$ yields two direct numerical benefits: first, it prevents long-sequence floating-point underflow—multiplying thousands of small probabilities $\prod_{t=1}^T p_t$ rapidly underflows to zero in low precision, whereas summing log-probabilities keeps dynamic range stable and directly gives negative log-likelihood ($\mathrm{NLL} = -\frac{1}{T}\sum_t \log p_t$) and perplexity ($\mathrm{PPL} = e^{\mathrm{NLL}}$); second, it stabilizes ratios and KL calculations via exponentiated log differences $\exp(\log p - \log q)$ with pre-`exp` clamping (e.g., `clamp(-20, 20)`) instead of dividing two tiny floats.

On a single GPU, target-token `logprob` must use max-subtracted `log_softmax` (Log-Sum-Exp) rather than `softmax` followed by `log`; the latter underflows small tail probabilities to $0$ in low precision, producing $-\infty$ at `log(0)` and corrupting backward gradients. Because autoregressive logits at position $t$ predict token $t+1$, logits and labels require a one-position shift (the final prompt position predicts the first response token), with `response_mask` zeroing out prompt, environment observation, and padding positions.

Under Tensor Parallelism (TP) with vocabulary sharding, each GPU holds only a local `[B, S, V / tp]` logit slice. Calling `all_gather` to reconstruct the full vocabulary incurs $O(B \cdot S \cdot V)$ communication and peak memory. Megatron-Core and `verl` instead use `vocab_parallel_cross_entropy`, exploiting the identity that cross-entropy against a one-hot target equals $-\log P(y_t)$ (negating it yields `logprob`) and replacing full-vocab gathers with three $O(B \cdot S)$ scalar reductions:

1. Each rank computes its local logit maximum, then `all_reduce(MAX)` yields the global maximum $m = \max_v z_v$.
2. Subtract $m$ locally ($\hat{z}_v = z_v - m$); the rank owning target token $y_t$ extracts $\hat{z}_{y_t}$ while other ranks contribute $0$, and `all_reduce(SUM)` broadcasts the target logit.
3. Each rank accumulates local $\sum \exp(\hat{z}_v)$, and `all_reduce(SUM)` yields the global partition function $S$.
4. Forward returns $-(\log S - \hat{z}_{y_t}) = \log P(y_t)$ while caching normalized probabilities inside the fused op; backward computes $\mathrm{softmax} - \mathbf{e}_{y_t}$ locally with zero cross-rank communication.

> [!WARNING] Temperature Scaling and Top-p / Top-k Truncation Mismatch
> The sampling transformation layer easily introduces silent semantic drift. Inference engines commonly divide logits by temperature $T$ and then apply `top-p` or `top-k` truncation with renormalization. If the trainer applies temperature scaling over the full vocabulary without truncation—or if the inference engine returns pre-truncation `logprob` while sampling from the truncated distribution—the two sides follow systematically different distributions. Because this discrepancy stems from sampler definitions rather than kernel numerics, bitwise determinism cannot remove it. Always align temperature across engines and verify whether `rollout_log_prob` corresponds to the pre- or post-truncation distribution.

### 1.4 Four `logprob` Tensors in LLM RL and Two Anchoring Modes

Distributed RL frameworks such as `verl` maintain up to four per-token `logprob` tensors per iteration, each of shape `[B, R]` and active over valid response positions:

| Variable | Mathematical Notation | Source & Weight Version | Role |
| :--- | :--- | :--- | :--- |
| **`rollout_log_prob`** | $\log \mu_{\theta_{\mathrm{old}}}(y_t \mid x, y_{<t})$ | Recorded by inference engine (vLLM / SGLang) during sampling with $\theta_{\mathrm{old}}$ | Represents true sampling distribution $\mu$; drives $\rho_t^{\mathrm{mismatch}}$ or serves as the Bypass anchor |
| **`old_log_prob`** | $\log \pi_{\theta_{\mathrm{old}}}(y_t \mid x, y_{<t})$ | Recomputed by trainer (FSDP / Megatron) under $\theta_{\mathrm{old}}$ before updates (`no_grad`) | Same-engine anchor for computing policy update ratio $r_t^{\mathrm{policy}}$ in Decoupled mode |
| **`cur_log_prob`** | $\log \pi_\theta(y_t \mid x, y_{<t})$ | Computed live by trainer during each mini-batch forward (with gradients) | Constructs current policy update ratio and backward gradient $\nabla_\theta \log \pi_\theta$ |
| **`ref_log_prob`** | $\log \pi_{\mathrm{ref}}(y_t \mid x, y_{<t})$ | Forward pass on frozen reference model (typically SFT starting point, `no_grad`) | Computes reference KL penalty (e.g., Schulman $k_3$; often disabled in DAPO-style runs) |

Depending on whether `old_log_prob` is recomputed on the training side, `verl`'s Rollout Correction architecture separates into two anchoring modes. In **Decoupled mode (three-policy)**, the system maintains $\mu_{\theta_{\mathrm{old}}} \to \pi_{\theta_{\mathrm{old}}} \to \pi_\theta$, correcting engine discrepancy via $\pi_{\theta_{\mathrm{old}}} / \mu_{\theta_{\mathrm{old}}}$ and applying PPO / GRPO clipping on $\pi_\theta / \pi_{\theta_{\mathrm{old}}}$; this isolates the two error sources at the cost of one extra old-weight forward pass in the trainer. In **Bypass mode (two-policy)**, the system sets `old_log_prob = rollout_log_prob` directly, skipping trainer old-weight recomputation and anchoring the objective straight to sampling distribution $\mu_{\theta_{\mathrm{old}}}$, which saves a full forward pass and satisfies the behavior-distribution anchoring required by DPPO and CPPO.

---

## 2. Importance Sampling and the Dual Importance Ratio Decomposition

### 2.1 Why LLM RL Rarely Stays Strictly On-Policy

The policy gradient theorem derived in Section 1 assumes trajectories are drawn from the exact policy $\pi_\theta$ being differentiated. In LLM post-training, however, generating long chains of thought or multi-turn tool rollouts routinely consumes over `70%` of wall-clock time. Systems amortize rollout cost in two ways: splitting one rollout batch into multiple mini-batches for multi-step or multi-epoch updates, and running asynchronous or semi-asynchronous pipelines where rollout workers keep sampling from older weights while the trainer updates. On top of that, rollout and training run on separate engines.

Whenever sampling distribution $q$ differs from target distribution $p_\theta$, training is **off-policy**. Provided support condition $p_\theta \ll q$ holds, **Importance Sampling (IS)** reweights samples by the density ratio to recover an unbiased expectation under the target distribution:

$$
\mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\big[f(x, y)\big]
= \mathbb{E}_{y \sim \mu_{\theta_{\mathrm{old}}}(\cdot \mid x)}\!\left[
\frac{\pi_\theta(y \mid x)}{\mu_{\theta_{\mathrm{old}}}(y \mid x)}\, f(x, y)
\right]
$$

### 2.2 The Dual Importance Ratio Decomposition

In Decoupled three-policy mode, introducing the trainer-recomputed distribution $\pi_{\theta_{\mathrm{old}}}$ under old weights $\theta_{\mathrm{old}}$ factors the total token-level probability ratio into two independent multipliers:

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

The left factor, the **train-infer mismatch ratio $\rho_t^{\mathrm{mismatch}}$**, is nominally evaluated on identical weights $\theta_{\mathrm{old}}$ (in async pipelines, comparing the current training snapshot directly against a stale rollout snapshot mixes weight staleness into this ratio). Discrepancies come from numeric formats (FP8 / FP4 vs. BF16), GEMM tiling and FlashAttention reduction order, tensor or vocabulary sharding, and MoE discrete routing flips. Even in strict single-step synchronous training ($\theta = \theta_{\mathrm{old}}$), this ratio stays off `1` unless low-level bitwise alignment is enforced.

The right factor, the **policy update ratio $r_t^{\mathrm{policy}}$**, is computed purely inside the training engine. Divergence arises from multi-mini-batch updates, multi-epoch reuse, or async queue weight staleness, measuring the actual step taken from $\theta_{\mathrm{old}}$ to $\theta$.

![Dual importance ratio decomposition map: train-inference mismatch correction methods on the left, policy trust-region algorithms on the right](./assets/rl-two-ratio-decomposition-map.svg)

In Bypass two-policy mode, $\pi_{\theta_{\mathrm{old}}}$ recomputation is skipped and both factors collapse into one combined ratio $\pi_\theta / \mu_{\theta_{\mathrm{old}}}$, so every clip or filter operates directly against behavior policy $\mu_{\theta_{\mathrm{old}}}$.

### 2.3 Four Failure Modes of Naive Token-Level Ratios in Long CoT and MoE

In theory, the sequence importance weight is the product $\prod_{t=1}^{T} w_t$ over all tokens. On long sequences, product variance grows exponentially with length and effective sample size (ESS) collapses onto a handful of outlier trajectories. Mainstream frameworks therefore substitute token-level ratio proxies, which expose four failure modes under long chain-of-thought and MoE.

The first is **optimization-vs.-reward granularity mismatch**. Outcome rewards provide a single scalar for the whole sequence, whereas token-level ratios form only a first-order approximation to the sequence objective around $\pi_\theta \approx \mu_{\theta_{\mathrm{old}}}$ (derivation in [Routing Replay (R2 / R3) in MoE Reinforcement Learning](/post/moe-rl-routing-replay-r2-r3) Section 1). Once drift builds up, first-order approximation error compounds across thousands of tokens.

The second is **scale blindness in ratio space**. The ratio $r_t = p / p_{\mathrm{old}}$ depends heavily on the magnitude of $p_{\mathrm{old}}$. A rare exploration token rising from $10^{-5}$ to $10^{-3}$ shifts only $0.00099$ probability mass yet yields $r_t = 100$, triggering clipping and getting dropped. Conversely, a high-confidence token dropping from $0.99$ to $0.80$ moves $0.19$ probability mass yet has $r_t = 0.808$, slipping straight past a standard $[0.8, 1.2]$ clip window.

The third is **vocabulary-wide diffusion noise under negative advantages**. Softmax log-probability has gradient $\nabla_{\mathbf{z}_t} \log p_{y_t} = \mathbf{e}_{y_t} - \mathbf{p}$. Positive advantage ($\hat{A} > 0$) concentrates upward push on the single sampled token; negative advantage ($\hat{A} < 0$) suppresses the sampled token while lifting unsampled tokens in proportion to $\mathbf{p}$. Large negative updates on high-confidence tokens—or non-zero mean score drift induced by mismatch ratios (see [Score Centering](/post/score-centering-off-policy-rl-gradient) Section 1)—readily trigger entropy collapse or reward crashes.

The fourth is **MoE discrete Top-$k$ routing flips**. Deep MoE gating scores are discontinuous across the Top-$k$ boundary. A $10^{-3}$-scale numerical difference flips active experts on borderline tokens, cascading through residual layers into heavy-tailed ratio spikes.

---

## 3. Constraining the Policy Update Ratio: Evolution of Mainstream GRPO Variants

From 2024 to 2026, algorithmic advances targeting $r_t^{\mathrm{policy}}$ (and the combined ratio in Bypass mode) moved through five stages: symmetric hard clipping (GRPO) → asymmetric clipping and length-normalization fixes (DAPO) → sequence-level geometric mean alignment (GSPO) → smooth soft gating and gradient-preserving caps (SAPO / CISPO) → probability-space divergence and prefix-budget trust regions (DPPO / CPPO).

### 3.1 Comparison of Mainstream GRPO Variants

| Algorithm | Lab & Notable Models | Metric Form | Trust Region & Out-of-Bound Gradient | Loss Aggregation | Core Problem Addressed |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **GRPO** | DeepSeek (DeepSeekMath / R1) | Token ratio $r_{i,t}$ | Symmetric hard clip $[1-\varepsilon, 1+\varepsilon]$; **zeroes gradient** out of bounds | Per-sequence mean, then group mean | Removes Critic memory and GAE bootstrap bias |
| **DAPO** | ByteDance Seed | Token ratio $r_{i,t}$ | Asymmetric hard clip $[1-\varepsilon_{\mathrm{low}}, 1+\varepsilon_{\mathrm{high}}]$ (Clip-Higher); zeroes out of bounds | Normalized by total valid tokens in group | Entropy collapse, zero-advantage empty groups, long-sequence gradient dilution, truncation noise |
| **GSPO** | Alibaba Qwen (Qwen3) | Sequence geometric-mean ratio $s_i(\theta)$ | Sequence-level hard clip $[1-\varepsilon, 1+\varepsilon]$; **zeroes entire sequence** out of bounds | Sequence-level mean | Aligns optimization unit with reward unit; reduces long-CoT and MoE token variance |
| **SAPO** | Alibaba Qwen (Qwen3-VL) | Token ratio $r_{i,t}$ | Asymmetric-temperature Sigmoid soft gate ($\tau_{\mathrm{neg}} > \tau_{\mathrm{pos}}$); **decays smoothly, never hits zero** | Group mean (locally approximates sequence-level consistency) | Avoids discarding all signal via hard clipping; tames high variance on negative samples |
| **CISPO** | MiniMax (MiniMax-M1 / M4) | Token ratio $r_{i,t}$ | $\operatorname{sg}[\operatorname{clip}(r_{i,t})]$ (M4 keeps one-sided upper bound $c$ only); **caps weight without zeroing gradient** | Normalized by total valid tokens in group | Preserves rare reflection tokens and long-horizon exploration (requires low train-infer mismatch) |
| **DPPO** | Sea AI Lab & NUS | Per-token Binary-KL / Binary-TV | Probability-space divergence mask + safe-direction exemption + loose TIS cap $C$ | Token or sequence level (requires Bypass anchored to $\mu$) | Fixes ratio-clipping scale blindness; admits rare tokens while blocking high-confidence jumps |
| **CPPO** | Tencent Hunyuan | Position-weighted Binary-TV + prefix cumulative budget | Dynamic effective threshold $c_t$ shrinking with prefix drift + safe-direction exemption | Token / `seq-mean-token-sum-norm` | Prevents early-token drift from cascading down autoregressive chains |

### 3.2 GRPO and DAPO: Critic-Free RL and Long-CoT Fixes

DeepSeekMath (`arXiv:2402.03300`) and DeepSeek-R1 (`arXiv:2501.12948`) popularized critic-free group-relative advantage estimation (see [GRPO Algorithm Mechanics and Implementation](/post/grpo-algorithm-mechanics) for objective derivations, group variance properties, and Schulman $k_3$ KL). ByteDance Seed's **DAPO** (`arXiv:2503.14476`) identified four bottlenecks when applying vanilla GRPO to long chain-of-thought reasoning and introduced four targeted changes.

First, **Clip-Higher (Asymmetric Clipping)** splits symmetric $\varepsilon$ into $\varepsilon_{\mathrm{low}}$ and $\varepsilon_{\mathrm{high}}$ (typically $\varepsilon_{\mathrm{low}}=0.2, \varepsilon_{\mathrm{high}}=0.28$). Loosening the upper bound gives low-probability exploration tokens room to grow under positive advantages, delaying entropy collapse while keeping the lower bound tight on negative updates.

Second, **Token-Level Policy Gradient Loss** fixes length dilution. Vanilla GRPO averages each response by $\frac{1}{|o_i|}$ before averaging across the group, diluting per-token gradient weight in long responses and under-penalizing verbose repetition. DAPO normalizes uniformly by total valid group tokens $\frac{1}{\sum_{i=1}^G |o_i|}$.

Third, **Dynamic Sampling** removes zero-gradient groups. When all $G$ responses for a prompt are uniformly correct or incorrect, group standard deviation is $0$, producing all-zero advantages and wasted compute. DAPO oversamples and filters out 0% and 100% accuracy groups so every training batch carries non-zero task gradients.

Fourth, DAPO **drops the reference KL penalty and adds a soft overlong penalty**. Long-CoT training requires moving substantially away from the SFT checkpoint, so DAPO removes explicit KL regularization and applies a linear soft length penalty over a buffer zone $L_{\mathrm{cache}}$ near max length $L_{\max}$:

$$
R_{\mathrm{length}}(y) =
\begin{cases}
0, & |y| \le L_{\max} - L_{\mathrm{cache}} \\
\dfrac{(L_{\max} - L_{\mathrm{cache}}) - |y|}{L_{\mathrm{cache}}}, & L_{\max} - L_{\mathrm{cache}} < |y| \le L_{\max} \\
-1, & |y| > L_{\max}
\end{cases}
$$

### 3.3 GSPO and SAPO: Sequence Geometric Mean and Smooth Soft Gating

Qwen's **GSPO (Group Sequence Policy Optimization, `arXiv:2507.18071`)** aligns optimization granularity with sequence-level outcome rewards. To prevent raw products $\prod_t r_{i,t}$ from exploding exponentially with length, GSPO replaces token ratios with the length-normalized geometric mean sequence ratio:

$$
s_i(\theta)
= \left(\frac{\pi_\theta(y_i \mid x)}{\pi_{\theta_{\mathrm{old}}}(y_i \mid x)}\right)^{\frac{1}{|y_i|}}
= \exp\!\left(\frac{1}{|y_i|}\sum_{t=1}^{|y_i|} \log \frac{\pi_\theta(y_{i,t} \mid x, y_{i,<t})}{\pi_{\theta_{\mathrm{old}}}(y_{i,t} \mid x, y_{i,<t})}\right)
$$

and clips directly at the sequence level:

$$
\mathcal{J}_{\mathrm{GSPO}}(\theta)
= \mathbb{E}_{x,\,\{y_i\}_{i=1}^G \sim \pi_{\theta_{\mathrm{old}}}}
\left[\frac{1}{G}\sum_{i=1}^{G} \min\!\Big(s_i(\theta)\hat{A}_i,\; \operatorname{clip}\big(s_i(\theta), 1-\varepsilon, 1+\varepsilon\big)\hat{A}_i\Big)\right]
$$

$s_i(\theta)$ equals the inverse perplexity ratio between new and old policies on $y_i$. Sharing one scalar weight $s_i(\theta)$ across every token in the sequence smooths out single-token MoE routing noise, making GSPO notably steadier than vanilla GRPO on MoE models. Because sequence geometric means fluctuate far less than single-token ratios, GSPO clip thresholds sit around $10^{-4}$ rather than PPO's $0.2$.

GSPO remains all-or-nothing: a few severely drifted tokens pulling $s_i(\theta)$ past the boundary zero out gradients for every remaining near-on-policy token in the trajectory. Qwen's **SAPO (Soft Adaptive Policy Optimization, `arXiv:2511.20347`)** replaces hard clipping with a smooth differentiable Sigmoid gate:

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

Differentiating $f_{i,t}(r)$ gives an effective gradient weight $f'_{i,t}(r) = 4\sigma(\tau_{i,t}(r-1))\big(1-\sigma(\tau_{i,t}(r-1))\big) \in (0, 1]$: equal to $1$ at $r = 1$ and decaying smoothly along a bell curve without dropping abruptly to zero. Asymmetric temperatures $\tau_{\mathrm{neg}} > \tau_{\mathrm{pos}}$ (typically $\tau_{\mathrm{pos}}=1.0, \tau_{\mathrm{neg}}=1.05$) damp noisy negative-advantage tokens faster. Under small steps and low intra-sequence variance, SAPO locally approximates sequence-consistent updates, training stably on both MoE and dense models (such as Qwen3-VL) even without routing replay.

### 3.4 CISPO: Capping Weights Without Zeroing Gradients

Introduced in MiniMax-M1 (`arXiv:2506.13585`) and carried into all 28 domain specialists in MiniMax-M4 (`arXiv:2612.11484`), **CISPO (Clipped Importance Sampling-weight Policy Optimization)** never clips the gradient path inside the objective—it only caps the stop-gradient IS weight:

$$
\mathcal{J}_{\mathrm{CISPO}}(\theta)
= \mathbb{E}_{x,\,\{y_i\}_{i=1}^G \sim \pi_{\mathrm{old}}}
\left[\frac{1}{\sum_{i=1}^G |y_i|}
\sum_{i=1}^{G}\sum_{t=1}^{|y_i|}
\operatorname{sg}\!\Big[\operatorname{clip}\big(r_{i,t}(\theta),\, 1-\varepsilon_{\mathrm{low}}^{\mathrm{IS}},\, 1+\varepsilon_{\mathrm{high}}^{\mathrm{IS}}\big)\Big]\,
\hat{A}_{i,t}\,\log \pi_\theta(y_{i,t} \mid x, y_{i,<t})\right]
$$

MiniMax-M4 drops the lower bound altogether, retaining only a one-sided upper cap $\operatorname{sg}[\min(r_{i,t}(\theta), c)]$. Unlike PPO / DAPO, which zero out gradients once key reflection tokens (like `Wait` or `However`) exceed $1 + \varepsilon$, CISPO caps only the magnitude while keeping the gradient direction intact. As noted in [MiniMax-M4 Post-Training and RL Architecture](/post/minimax-m4-rl-mopd-forge) Section 2.1, CISPO's non-stopping behavior relies on **low train-inference mismatch and low weight staleness**; dropped directly onto an unaligned, high-staleness async stack, it can diverge faster than hard-clipped objectives.

### 3.5 DPPO (Binary-KL / Binary-TV): Moving from Ratio Space Back to Probability Divergence Space

Sea AI Lab and NUS's **DPPO (Divergence Proximal Policy Optimization, `arXiv:2602.04879`)** returns to TRPO's original premise: directly bounding divergence $D(\mu \| \pi_\theta)$ between old and new distributions. PPO's ratio clip is merely a single-sample ratio proxy, creating the Section 2.3 pathology of over-constraining rare tokens while under-constraining high-confidence tokens.

Full-vocabulary divergence is too memory- and communication-heavy to track per token. DPPO collapses the vocabulary at each sampled position into a binary Bernoulli distribution (sampled token $y_t$ vs. all other tokens). Writing $p = \pi_\theta(y_t \mid x, y_{<t})$ and $p_{\mathrm{old}} = \mu(y_t \mid x, y_{<t})$, DPPO adds a **directional divergence mask $M_t \in \{0, 1\}$** on top of truncated-IS REINFORCE:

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

Because divergence itself is unsigned, DPPO explicitly exempts safe updates moving back toward behavior policy $\mu$:

$$
M_t^{\mathrm{KL}} =
\begin{cases}
\mathbf{1}\!\left[D_{\mathrm{KL}}^B \le \delta_{\mathrm{high}}\right] \lor \mathbf{1}\!\left[p \le p_{\mathrm{old}}\right], & \hat{A}_t > 0 \\
\mathbf{1}\!\left[D_{\mathrm{KL}}^B \le \delta_{\mathrm{low}}\right] \lor \mathbf{1}\!\left[p \ge p_{\mathrm{old}}\right], & \hat{A}_t \le 0
\end{cases}
$$

With typical threshold $\delta \approx 0.05$, Binary-KL reacts sharply to steep drops on high-probability tokens (especially negative updates suppressing confident tokens), favoring stability.

The second variant, **Binary-TV (`dppo_tv`)**, checks the signed probability shift $\Delta_t = p - p_{\mathrm{old}}$ (equivalent in scale to binary total variation):

$$
M_t^{\mathrm{TV}} =
\begin{cases}
\mathbf{1}\!\left[\Delta_t \le \delta_{\mathrm{high}}\right], & \hat{A}_t > 0 \\
\mathbf{1}\!\left[\Delta_t \ge -\delta_{\mathrm{low}}\right], & \hat{A}_t \le 0
\end{cases}
$$

With typical threshold $\delta \approx 0.15\text{–}0.20$, it bounds absolute probability mass moved directly. When a rare token jumps from $10^{-5}$ to $10^{-3}$, $\Delta_t \approx 10^{-3} \ll 0.15$, so the exploration signal stays active.

Three practical rules govern DPPO deployment: (1) **enable Bypass mode so the trust region anchors directly to sampling distribution $\mu$**—anchoring to trainer-recomputed $\pi_{\theta_{\mathrm{old}}}$ misses train-infer mismatch; (2) **raise the inner TIS cap $C$ (e.g., $C \ge 20$)** instead of keeping PPO dual-clip's default `3.0`, which otherwise throttles rare exploration tokens; and (3) never transplant PPO's `0.2` or GSPO's `3e-4` thresholds onto DPPO-KL.

### 3.6 CPPO: Cumulative Prefix-Divergence Budget for Autoregressive Chains

Even with Binary-TV or Binary-KL, a uniform per-token threshold treats token 5 and token 5000 as independent with identical budgets. Tencent Hunyuan's **CPPO (Cumulative Prefix-divergence Policy Optimization, `arXiv:2606.10968`, upstream `verl` PR #6731)** observes that autoregressive generation is asymmetric along the prefix: early-token drift shifts every downstream conditional context, compounding step-level errors along the chain.

CPPO keeps DPPO-TV's loss structure and safe-direction exemption, replacing static threshold $\delta$ with a **dynamic threshold $c_t$ governed by position weights and a cumulative prefix budget** (computed entirely under `no_grad`) in four steps:

1. Compute token-level Binary-TV and linearly decaying position weights. For token $\mathrm{pos}_t \in \{1, \dots, R\}$ in valid length $R$, assign higher weight early and lower weight late ($w_t \in [w_{\min}, 1]$, default $w_{\min} = 0.8$):
   $$
   D_t = \left|\pi_\theta(y_t \mid x, y_{<t}) - \mu(y_t \mid x, y_{<t})\right|, \qquad
   w_t = w_{\min} + (1 - w_{\min}) \cdot \frac{R - \mathrm{pos}_t}{\max(R - 1,\, 1)}
   $$
2. Accumulate weighted divergence $Z_t = w_t D_t$ causally along strictly prior positions $1, \dots, t-1$ (zero at position 1):
   $$
   S_{t-1} = \sum_{i < t} Z_i, \qquad W_{t-1} = \sum_{i < t} w_i
   $$
3. Calibrate the per-step budget from each sequence's own $q$-quantile divergence (defaults: $q = 0.9, k = 1.0, \delta_{b,\min} = 0.02$) and deduct prefix divergence already spent (capped at static $\delta$):
   $$
   \delta_b^{\mathrm{seq}} = \operatorname{clamp}\!\Big(k \cdot \operatorname{quantile}_q(D_{1:T}),\; \delta_{b,\min},\; 5\,\delta_{b,\min}\Big), \qquad
   c_t = \min\!\Big(\delta,\; \delta + \delta_b^{\mathrm{seq}} W_{t-1} - S_{t-1}\Big)
   $$
4. Apply the directional retention rule. With $r_t = \pi_\theta(y_t \mid x, y_{<t}) / \mu(y_t \mid x, y_{<t})$, updates moving back toward $\mu$ are always kept while outward updates must fit within remaining budget:
   $$
   \operatorname{keep}(t) \iff \hat{A}_t(r_t - 1) \le 0 \;\lor\; Z_t \le c_t
   $$

CPPO adds zero extra forward passes and drops straight into DPPO-TV's mask slot. Setting $w_{\min} = 1.0$ recovers a pure prefix-budget DPPO-TV; relaxing $\delta_{b,\min}$ so $c_t \equiv \delta$ recovers standard DPPO-TV exactly.

---

## 4. Correcting the Train-Inference Mismatch Ratio: TIS, MIS, RS, IcePop, and KPop

Turning to the left factor of the dual decomposition, $\rho_t^{\mathrm{mismatch}} = \pi_{\theta_{\mathrm{old}}} / \mu_{\theta_{\mathrm{old}}}$ (or the combined ratio $\pi_\theta / \mu_{\theta_{\mathrm{old}}}$ in Bypass mode): in mid-2025, Yao et al. (*Your Efficient RL Framework Secretly Brings You Off-Policy RL Training*) demonstrated that even under synchronous single-step updates, pairing vLLM / SGLang rollout with FSDP / Megatron training introduces hidden off-policy drift severe enough to crash runs. Liu, Li et al. (*When Speed Kills Stability*) then characterized this failure via $D_{\mathrm{TV}}$ (directional bias) and $\chi^2$ divergence (variance explosion). Five composable remedies—**TIS, MIS, RS, IcePop, and KPop**—now anchor `verl`'s `rollout_correction` module.

The figure below contrasts all five across three views: token-level effective weight curves $w(\rho_t)$ on the left, sequence-level geometric-mean rejection sampling (RS) at upper right, and KPop's symmetric binary-KL acceptance region versus IcePop's fixed ratio cone in $(p_{\mathrm{roll}}, p_{\mathrm{train}})$ space at lower right.

![Comparison of TIS, MIS, RS, IcePop, and KPop effective weight curves, sequence geometric-mean filtering, and probability-space acceptance regions](./assets/rl-tis-mis-rs-icepop-kpop-curves.svg)

### 4.1 TIS, MIS, and RS: Capping, Zeroing, and Sequence Rejection Sampling

Inside `verl`'s `rollout_correction` pipeline, the log ratio $\log \rho_t = \log \pi_{\mathrm{train}}(y_t) - \log \mu_{\mathrm{rollout}}(y_t)$ is computed, clamped to `[-20, 20]`, and routed through three orthogonal operations.

The first is **TIS (Truncated Importance Sampling)**, which caps the weight from above via $w_t^{\mathrm{TIS}} = \operatorname{sg}[\min(\rho_t, C)]$ (typically $C = 2.0$). As shown by the reddish-brown curve on the left panel, $w = \rho_t$ for $\rho_t \le C$ and flattens at $C$ for $\rho_t > C$, keeping the gradient direction while bounding magnitude. TIS preserves **100% sample utilization**, trading small truncation bias for lower second moments—well suited to throughput-focused async RL. Because Sequence-TIS (capping $\prod_t \rho_t$) suffers extreme variance on long sequences, production stacks generally use **Token-TIS**.

The second is **MIS (Masked Importance Sampling)**. Under heavier mismatch or staleness, even capping outlier weights at $C$ can leave wrong-direction gradients active. Shown by the muted-green curve on the left panel, MIS tracks $w = \rho_t$ for $\rho_t \le C$ and **drops discontinuously to `0`** for $\rho_t > C$, discarding outlier tokens (or full sequences) to trade slight sample loss for tail safety.

The third is **RS (Rejection Sampling) and Token Veto**, which directly modifies the binary `response_mask`, keeping only samples inside a two-sided interval $[\tau_{\mathrm{low}}, \tau_{\mathrm{high}}]$ (often symmetric $[1/\varepsilon, \varepsilon]$), composable orthogonally with token IS weights:

- **Token-RS**: Filters token by token, leaving holes inside sequences.
- **Sequence-RS**: Evaluates the product ratio $\exp(\sum_t \log \rho_t)$ per trajectory; overly sensitive on long sequences.
- **Geometric-RS (`geo_rs`)**: Shown in the upper-right panel, computes the sequence geometric-mean ratio $\bar{\rho}_{\mathrm{geo}} = \exp\!\big(\frac{1}{T}\sum_t \log \rho_t\big)$, keeping (`mask = 1`) or dropping (`mask = 0`) the whole trajectory while avoiding length-exponential blow-up.
- **Token Veto (Safety Breaker)**: An independent circuit breaker alongside IS and RS; if *any* single token in a sequence exhibits an extreme low ratio (e.g., $\rho_t < 10^{-4}$), the entire trajectory is vetoed to stop cross-mode garbled rollouts from poisoning gradients.

For monitoring, the second-moment **$\chi^2$ divergence** catches IS variance blow-up much earlier than mean `kl`:

$$
\chi^2_{\mathrm{token}} = \mathbb{E}\big[\rho_t^2\big] - 1, \qquad
\widehat{D}_{\mathrm{KL}}^{(k_3)} = \mathbb{E}\big[\rho_t - \log \rho_t - 1\big]
$$

As a rule of thumb, Token-TIS variance stays controlled while $\chi^2_{\mathrm{token}} < 1$. Once $\chi^2_{\mathrm{token}} \gg 1$, a handful of outliers dominate the weight distribution—enable Geometric-RS / Token Veto or cut async staleness rather than blindly raising $C$.

### 4.2 IcePop and KPop: From Fixed Two-Sided Ratio Windows to Symmetric Binary-KL Filtering

During RL training of the trillion-parameter MoE model **Ring-1T** (`arXiv:2510.18855`), Ant Group (inclusionAI) observed vanilla GRPO suffering gradient-norm spikes and reward collapse around step 200 on long chains of thought. They introduced **IcePop**, separating the train-infer mismatch ratio $k_{i,t} = \pi_{\mathrm{train}}(y_{i,t}) / \pi_{\mathrm{infer}}(y_{i,t})$ from the policy update ratio $r_{i,t}$ and applying an outer two-sided hard mask (a two-sided Token-MIS):

$$
\mathcal{M}_{\mathrm{IcePop}}(k_{i,t}) =
\begin{cases}
k_{i,t}, & k_{i,t} \in [\alpha, \beta] \quad (\text{default } \alpha = 0.5,\; \beta = 5.0) \\
0, & \text{otherwise}
\end{cases}
$$

Shown by the blue curve on the left panel, IcePop keeps $w = \rho_t$ inside $[\alpha, \beta]$ and zeroes out both $\rho_t < \alpha$ and $\rho_t > \beta$. Whenever the two engines disagree on a token's probability beyond a fixed multiple, that token is treated as contaminated by numerical divergence or MoE routing flips and zeroed out.

In follow-up work **KPop** (*Taming Training–Inference Mismatch in Reinforcement Learning with Adaptive Masking Regions*, 2026, deployed on Ring-2.6-1T), Ant Group and NUS pointed out that IcePop and standard MIS share the same blind spot: **a fixed ratio window $[\alpha, \beta]$ ignores absolute probability scale**.

KPop retains the outer IS weight $\rho_t = p_{\mathrm{train}} / p_{\mathrm{roll}}$ but replaces the fixed ratio window with a **symmetric binary KL divergence** gate on the sampled token:

$$
\operatorname{keep}_{\mathrm{KPop}}(t) \iff
\max\!\Big(
D_{\mathrm{KL}}^B(p_{\mathrm{train}} \| p_{\mathrm{roll}}),\;
D_{\mathrm{KL}}^B(p_{\mathrm{roll}} \| p_{\mathrm{train}})
\Big) \le \phi
$$

where $D_{\mathrm{KL}}^B(a \| b) = a \log \frac{a}{b} + (1 - a)\log\frac{1-a}{1-b}$. A second-order Taylor expansion around $p_{\mathrm{train}} \approx p_{\mathrm{roll}} \approx p$ yields:

$$
D_{\mathrm{KL}}^B \approx \frac{p}{2(1 - p)}\,(\log \rho)^2
$$

The scale factor $\frac{p}{2(1-p)}$ increases steeply with $p$, directly explaining the geometry in the lower-right panel: on low-probability exploration tokens (e.g., $p = 0.01$), the factor is only ~`0.005`, so multi-fold fluctuations in $\rho$ still yield tiny binary KL and KPop keeps a wider acceptance zone than IcePop's wedge, preserving rare exploration tokens; on high-confidence tokens (e.g., $p = 0.90$), the factor jumps nearly three orders of magnitude to `4.5`, where IcePop's fixed wedge still permits $p_{\mathrm{train}}$ to drop to `0.45` while KPop hugs the diagonal tightly (e.g., permitting only `[0.76, 0.98]` at $\phi = 0.08$), blocking high-confidence mismatch directly.

> [!IMPORTANT] Two Engineering Constraints for Implementing and Composing KPop
> 1. Always reject non-finite values: if malformed `logprob` inputs or probabilities near `0`/`1` produce `NaN` or `Inf` in either direction of binary KL, the gate must explicitly output `reject` and track `bad_kl_ratio`. Never silently replace non-finite KL with `0`, which would treat corrupt tokens as zero-mismatch and let them through.
> 2. Do not stack KPop with DPPO or CPPO: KPop applies **symmetric** binary-KL rejection regardless of update direction, whereas DPPO and CPPO rely on exempting safe updates back toward the behavior policy. Stacking them lets KPop erase DPPO/CPPO's safe-direction exemption while double-weighting outer IS ratios on top of the algorithm's internal TIS.

### 4.3 Complementary Roles Across Three Other Mismatch-Correction Tracks

Alongside multiplicative weighting and filtering, Syscrafts's post-training series covers three complementary tracks:

| Track | Representative Method & Article | Mechanism | Best-Fit Scenario |
| :--- | :--- | :--- | :--- |
| **Multiplicative Weighting / Filtering** | TIS / MIS / RS / IcePop / KPop (Section 4 here) | Caps $\rho_t$ or hard-filters via fixed ratio window or symmetric binary KL | Minimal code intrusion, zero extra forward pass; standard open-source baseline |
| **Distribution-Aligned Resampling** | [Selective Importance Sampling (SIS)](/post/selective-importance-sampling-off-policy-rl) | Per-token rejection sampling via Top-$K$ local envelopes turns accepted tokens into weight-1 on-policy samples, passing the rest to downstream IS/clipping | Avoids wasting samples; handles high weight staleness with low bias; composes with DPPO / CPPO |
| **Additive Gradient Debiasing** | [Score Centering (SC)](/post/score-centering-off-policy-rl-gradient) | Subtracts the sampling distribution's expected score $\bar{s}_q(h_t)$ at each prefix $h_t$, eliminating mean score drift | Orthogonal to multiplicative IS; patches residual cross-step feedback drift left after clipping/masking |
| **Sparse Structure Locking** | [MoE Routing Replay (R2 / R3)](/post/moe-rl-routing-replay-r2-r3) | Captures discrete Top-$k$ expert IDs from rollout or old policy and replays them during training forward and backward | Targets discrete routing flips in deep sparse MoE models, cutting cascading error at the source |

---

## 5. Bitwise Train-Inference Alignment: Current State, Engineering Value, and Boundaries

Algorithmic corrections patch gradients while tolerating engine mismatch. From late 2025 through 2026, a complementary systems track matured: **using batch-invariant deterministic kernels and shared train-infer operators so inference and training produce bitwise-identical `logprob` values under identical weights**.

### 5.1 Three Nested Concepts and Root Causes of Nondeterminism

Discussions frequently conflate determinism, batch invariance, and full-model train-infer consistency, which are strictly nested. At the base sits **single-operator determinism**, where running the exact same tensor inputs and shapes repeatedly on the same hardware produces bitwise-identical outputs. One level up sits **Batch Invariance**: even when batch size changes, request order in a batch changes, or effective length shifts due to chunked prefill or Automatic Prefix Caching (APC) hits, any token with identical preceding context yields bitwise-identical output—for instance, full prefill on a fresh prompt and incremental tail prefill after a prefix-cache hit must match bit for bit on shared tail tokens. At the top sits **full-model bitwise train-inference alignment**, spanning both the inference engine (continuous batching, Paged/Radix KV cache, decode graphs) and training framework (sequence packing, activation recomputation, distributed sharding) so same-weight forward passes satisfy `train-infer KL == 0` with zero max per-token probability difference.

Thinking Machines Lab (Horace He et al., Sept 2025, *Defeating Nondeterminism in LLM Inference*) showed that most modern LLM forward kernels do not rely on nondeterministic atomic adds and are already repeatable at fixed shapes. What breaks consistency is **kernels dynamically changing tiling and reduction order as runtime shapes vary**. Because floating-point addition is non-associative ($(a + b) + c \neq a + (b + c)$), four common runtime optimizations alter accumulation order for the same token:

- Dynamic Split-K / Stream-K GEMM partitioning: varying batch size causes GEMM dispatch to select different $K$-axis splits or cross-CTA reductions.
- Sequence-length kernel thresholds in Norms and Softmax: different sequence lengths pick different kernel templates with varying reduction block sizes or compensation steps.
- Attention Split-KV and KV-cache layout differences: prefill, chunked prefill, and decode partition KV blocks along different reduction boundaries.
- Address-dependent memory access: certain sparse or paged attention kernels traverse KV blocks in physical page-address order, causing reduction order to drift with allocator state.

### 5.2 Open-Source Ecosystem and Frontier Implementations

Batch-invariant kernels and bitwise alignment have moved from research prototypes into mainstream inference engines and frontier RL stacks.

On the open-source side, Thinking Machines Lab released `batch_invariant_ops`, adapting three reduction families: RMSNorm (single-block per-row data-parallel reduction), Matmul (fixed tiling without dynamic Split-K / Stream-K), and Attention (fixed Split-KV tile size and deterministic KV write order). At temperature $0$, this ran 1,000 repeats with zero divergence at ~`20%` kernel overhead. **vLLM**, **SGLang**, and **FlashInfer** subsequently merged deterministic attention and batch-invariant execution modes for opt-in use in open-source RL stacks.

For 1M-context sparse MoE RL, **DeepSeek-V4** (`arXiv:2606.19348`) pairs native FP4 rollout weights with a custom batch-invariant kernel library (covering CSA/HCA hybrid attention and MoE routing blocks) to achieve `train-infer KL = 0` on forward passes. To preserve training speed, bitwise alignment is enforced only on the forward pass while backward retains fast proxy kernels rather than chasing bitwise-exact quantized derivatives.

**MiniMax-M4 / Forge V2.0** (`arXiv:2612.11484` §5.4) makes bitwise alignment the default for its 2.74T model under an "inference-first" principle: for runtime-dominant heavy kernels (such as `MegaMoE`), training directly calls inference kernels; for lightweight ops that take negligible inference time (such as `RMSNorm`), inference mirrors training implementations, paired with `split-k=1` GEMMs and fixed-tree TP All-Reduce. Measurements (detailed in [MiniMax-M4 Post-Training and RL Architecture](/post/minimax-m4-rl-mopd-forge) Section 5.4) show `97.25%` inference efficiency and `87.50%` training efficiency—only `4.36%` end-to-end throughput cost to zero out same-weight numerical mismatch.

### 5.3 What Bitwise Alignment Solves—and What It Cannot Solve

Mapped back onto the dual importance ratio plane, both the payoff and the limits of bitwise alignment are clear:

![Applicability boundaries of bitwise train-inference alignment and modern layered RL architecture](./assets/rl-bitwise-boundary-evolution.svg)

Bitwise alignment addresses four same-weight engine issues. First, it **zeroes Step-0 $\rho_t^{\mathrm{mismatch}}$ under identical weights**, removing cross-engine numeric divergence so mismatch-sensitive, non-stopping objectives like CISPO can run long-horizon training reliably with far less IS tuning. Second, it **eliminates APC-hit and chunked-prefill prefix drift**, ensuring cache hits and full prefills produce identical activations and logits in multi-turn agent loops and shared-prefix group rollouts. Third, in synchronous single-step RL where $\mu_{\theta_{\mathrm{old}}} \equiv \pi_{\theta_{\mathrm{old}}}$ holds bitwise, the trainer reuses `rollout_log_prob` directly, **eliminating `old_log_prob` recomputation** and removing same-weight MoE boundary routing flips. Fourth, it **isolates debugging variables**: when reward drops or entropy collapses, teams can rule out framework numerical drift and communication reduction order immediately and focus on hyperparameters, rewards, or data.

By contrast, four structural sources of drift remain outside bitwise alignment's reach. The primary limit is **weight staleness in async / semi-async pipelines ($\theta_{\mathrm{roll}} \neq \theta_{\mathrm{train}}$)**: to keep GPU utilization high, large-scale RL systems (including Forge V2.0's sliding window and fully async frameworks) allow rollout workers to sample from weights $1\text{–}k$ steps behind, leaving $r_t^{\mathrm{policy}} \neq 1$ even with bitwise kernels. Second, **multi-mini-batch and multi-epoch sample reuse** in strictly synchronous RL still changes model weights starting from mini-batch 2, requiring a policy trust region. Third, **heterogeneous precision, speculative decoding, and cross-repo maintenance** remain practical constraints: many stacks pair low-bit inference (FP8 / FP4 / INT4 KV cache) with BF16 training or speculative draft models, and maintaining full-model bitwise parity across fast-moving open-source stacks (vLLM / SGLang + `verl`) adds ongoing cross-repo kernel synchronization cost on top of `5%–20%` throughput overhead. Fourth, **sampler truncation bias and cross-model distillation** sit outside forward-kernel alignment: renormalization shifts from `top-p` / `top-k` truncation belong to sampler semantics, while in multi-teacher on-policy distillation (MOPD; see [From On-Policy Distillation to Multi-Teacher MOPD](/post/mopd-multi-teacher-on-policy-distillation)), teacher and student weights are intentionally different—the distribution gap *is* the learning signal and neither should nor can be aligned away.

---

## 6. Engineering Selection Matrix and Emerging Directions

Given the algorithmic trade-offs and system boundaries above, teams can choose their stack based on engineering resources and model architecture:

| Team & System Profile | Recommended Low-Level Layer (for $\rho_t^{\mathrm{mismatch}}$) | Recommended Trust Region (for $r_t^{\mathrm{policy}}$) | Core Trade-Off |
| :--- | :--- | :--- | :--- |
| **Vertically integrated frontier lab** (unified model & kernel stack) | End-to-end low-bit QAT + inference-first bitwise alignment (`< 5%` end-to-end cost) | CISPO or SAPO + tight semi-async window control | Upfront kernel investment buys simple objectives and clear attribution |
| **Open-source multi-model platform** (vLLM / SGLang + `verl`) | Align temperature & truncation semantics; enable MoE R3 as needed; pair with Token-TIS / KPop or SIS + Score Centering | DAPO (solid baseline) or DPPO-KL / CPPO (Bypass mode, preferred under high staleness) | Avoids full-stack bitwise maintenance; lets the algorithm layer absorb residual mismatch and async staleness |
| **High-sparsity MoE long-CoT RL** | R3 routing replay or KPop symmetric binary KL (do not mix KPop with DPPO/CPPO); enable Geometric-RS / Token Veto | GSPO / SAPO or DPPO-KL (`clip_ratio_c >= 20`) | Prioritizes suppressing discrete routing jumps and high-confidence negative variance without discarding rare exploration tokens |

Across 2025–2026 public work, post-training RL is converging on four concrete engineering practices spanning numerical consistency and trust-region design.

First, systems are pairing low-level alignment with algorithmic trust regions as two distinct layers. Bitwise alignment clears same-weight engine noise for `< 5%` throughput tax, while algorithmic trust regions handle async weight staleness, multi-step reuse, and exploration-exploitation trade-offs. Each layer targets a separate factor in the dual ratio.

Second, unified train-infer kernels and end-to-end low-precision QAT are moving earlier in the pipeline. DeepSeek-V4 and MiniMax-M4 carry unified block-scaled low-bit QAT and shared forward kernels from pre-training or mid-training onward—avoiding BF16-to-FP4/FP8 mismatch patches during post-training by putting training forward, RL rollout, and serving on one numerical contract.

Third, trust-region metrics are shifting from fixed ratios to probability-space divergences. GRPO and IcePop rely on fixed ratio intervals that ignore probability scale and hard-zero out-of-bound gradients. DPPO and KPop introduce binary divergences, CPPO adds causal prefix budgets, SAPO uses smooth asymmetric soft gating, and Score Centering adds additive debiasing—moving toward scale-aware, smooth, directional constraints.

Fourth, supervision is expanding toward denser online feedback. Sparse terminal rewards over tens of thousands of tokens inflate policy-gradient variance and amplify sensitivity to tiny numerical mismatches. Multi-teacher on-policy distillation (MOPD) and Hybrid OPD + RLVR supply dense per-token feedback, cutting variance at the supervision source so low-variance trust regions scale steadily with compute.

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
