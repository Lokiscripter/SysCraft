---
title: "Score Centering: Eliminating Mean-Score Drift Under Train-Inference Mismatch and Async RL"
subtitle: "Mean-Score Drift math, Top-k tail rescaling, sampler-learner KL regularization, and distributed implementations in verl and Megatron-Core"
keywords: ["Score Centering", "Off-Policy", "GRPO", "verl", "Policy Gradient"]
summary: "Quantization, kernel differences, and async staleness push the sampler distribution away from the training policy, creating Mean-Score Drift at every intermediate prefix. This article derives additive Score Centering, Top-k tail rescaling, and Monte Carlo estimation. It also defines combination rules with importance sampling and sampler-learner KL, plus distributed implementations in verl and Megatron-Core."
sourceUpdated: "2026-12-29"
---

In LLM RL post-training, low-precision or async inference engines generate rollouts, while high-precision frameworks update parameters. Even when both sides load identical weights, the sampler distribution $q(\cdot \mid h_t)$ still diverges from the learner policy $p_\theta(\cdot \mid h_t)$. Four factors drive this gap: FP8 / INT8 / INT4 KV Cache quantization, attention and GEMM reduction differences, sparse MoE routing divergence, and async weight staleness.

Standard pipelines handle this shift with multiplicative Importance Sampling (IS) plus ratio clipping or masking. Examples include TIS, MIS (IcePop), PPO-Clip, and [Selective Importance Sampling (SIS)](/post/selective-importance-sampling-off-policy-rl), which tightens the bias upper bound via rejection sampling first. *Score Centering Stabilizes Off-policy Reinforcement Learning* (`arXiv:2609.20807`) shows that truncating or masking outlier ratios breaks the zero-mean condition and restores Mean-Score Drift. To solve this issue, the authors propose an orthogonal additive correction called **Score Centering (SC)**.

First, separate three distinct concepts. **Score Centering is neither a reward baseline nor GRPO's group-wise advantage centering.** A reward baseline subtracts a scalar mean reward. Score Centering acts at each generation prefix $h_t = (x, y_{<t})$. It subtracts the expected score vector under sampler $q$ from the policy gradient vector, canceling the drift independent of token quality.

## 1. Why Train-Inference Mismatch Induces Mean-Score Drift

### 1.1 Breakdown of the On-Policy Zero-Mean Identity

Fix the current generation prefix $h_t = (x, y_{<t})$. For candidate token $v$ in vocabulary $\mathcal{V}$, write $p_v := p_\theta(v \mid h_t)$ for the learner probability and $q_v := q(v \mid h_t)$ for the sampler probability. Define the score function for token $v$ as the parameter gradient of its log-probability:

$$
s_v := \nabla_\theta \log p_\theta(v \mid h_t)
$$

When training is strictly on-policy ($q = p_\theta$), the expected score vector over the vocabulary equals zero:

$$
\mathbb{E}_{v \sim p_\theta(\cdot \mid h_t)}[s_v]
= \sum_{v \in \mathcal{V}} p_v \frac{\nabla_\theta p_v}{p_v}
= \nabla_\theta \sum_{v \in \mathcal{V}} p_v
= \nabla_\theta 1 = \mathbf{0}
$$

This identity ensures two properties. Under a constant task reward, the expected on-policy gradient equals zero at every prefix. Subtracting any baseline $b(h_t)$ that depends only on prefix $h_t$ also adds zero gradient bias.

Under train-inference mismatch (TIM) or async weight staleness, $q \neq p_\theta$. The sampler draws token $y_t$ from $q$, while the trainer differentiates through $p_\theta$. The expected score vector under $q$ is then nonzero in general:

$$
\bar{s}_q(h_t)
:= \mathbb{E}_{v \sim q(\cdot \mid h_t)}[s_v]
= \sum_{v \in \mathcal{V}} q_v \nabla_\theta \log p_v
= -\nabla_\theta H\big(q(\cdot \mid h_t),\, p_\theta(\cdot \mid h_t)\big)
= -\nabla_\theta D_{\mathrm{KL}}\big(q(\cdot \mid h_t) \,\|\, p_\theta(\cdot \mid h_t)\big)
\neq \mathbf{0}
$$

Because $\nabla_\theta q = \mathbf{0}$, $\bar{s}_q(h_t)$ equals the negative gradient of cross-entropy loss with sampler $q$ as the teacher. Equivalently, it equals the negative gradient of forward KL divergence $D_{\mathrm{KL}}(q \| p_\theta)$. In softmax logit space with logits $\mathbf{z}_t \in \mathbb{R}^{|\mathcal{V}|}$ and $\nabla_{\mathbf{z}_t} \log p_v = \mathbf{e}_v - \mathbf{p}_\theta$, this nonzero mean becomes:

$$
\bar{s}_{q,\mathbf{z}}(h_t) = \mathbb{E}_{v \sim q}[\mathbf{e}_v - \mathbf{p}_\theta] = \mathbf{q} - \mathbf{p}_\theta \neq \mathbf{0}
$$

### 1.2 Covariance Decomposition and the Feedback Amplification Loop

Let $A$ denote the advantage or reward weight at position $t$. Under outcome supervision, the full trajectory shares one scalar $A$. Applying the covariance identity $\mathbb{E}[AB] = \mathbb{E}[A]\mathbb{E}[B] + \operatorname{Cov}(A, B)$ at fixed prefix $h_t$ splits the uncorrected policy gradient expectation into two terms:

$$
\mathbb{E}_q\!\big[A\, s_{y_t} \mid h_t\big]
= \underbrace{\mathbb{E}_q[A \mid h_t]\;\bar{s}_q(h_t)}_{\text{Mean-Score Drift}}
\;+\;
\underbrace{\operatorname{Cov}_q(A,\, s_{y_t} \mid h_t)}_{\text{Learning Signal}}
$$

The first term is the drift term $\mathbb{E}_q[A \mid h_t]\,\bar{s}_q(h_t)$. It depends only on the prefix conditional mean advantage $V^q(h_t) := \mathbb{E}_q[A \mid h_t]$ and the distribution gap $\bar{s}_q(h_t)$, not on relative token quality. The second term is the learning signal $\operatorname{Cov}_q(A, s_{y_t} \mid h_t)$. It measures the covariance between candidate token choices at $h_t$ and the final reward, so only this term separates better tokens from worse ones.

Offline SFT handles data from an entirely different model, yet online RL breaks under small numerical shifts. Section 3 of `arXiv:2609.20807` confirms this contrast on Qwen3-1.7B on Countdown. In offline training, only non-negative $+1/0$ rewards remain stable. In online TIM training, $+1/0$ collapses earliest while group-centered rewards stay stable longer. The drift sign and online feedback loop explain this behavior.

On positive-value prefixes ($V^q(h_t) > 0$), gradient ascent follows $+\,V^q(h_t)\big(-\nabla_\theta D_{\mathrm{KL}}(q \| p_\theta)\big)$. This update distills learner $p_\theta$ toward biased sampler $q$ with weight $V^q(h_t)$. Offline distillation keeps a fixed teacher and converges to the MLE solution. In online RL, the sampler is a biased copy of the learner. Each weight sync shifts the teacher along with the student, so bias compounds across steps.

On negative-value prefixes ($V^q(h_t) < 0$), the drift flips sign to $+\,|V^q(h_t)|\big(+\nabla_\theta D_{\mathrm{KL}}(q \| p_\theta)\big)$. Gradient ascent maximizes $D_{\mathrm{KL}}(q \| p_\theta)$ and pushes $p_\theta$ away from the sampler support. A larger $D_{\mathrm{KL}}(q \| p_\theta)$ increases $\|\bar{s}_q(h_t)\|$ on the next step, triggering gradient spikes, entropy collapse, and a sharp drop in reward.

GRPO centers group advantages to zero at the root prompt $x$ ($t=0$), as detailed in [GRPO Algorithm Mechanics and Engineering Implementation](/post/grpo-algorithm-mechanics). Root centering reduces drift magnitude compared to raw $+1/0$ rewards, but drift arises at every intermediate prefix $h_t$ ($t > 0$). Prefixes on a valid reasoning path satisfy $V^q(h_t) > 0$, while prefixes after a critical error satisfy $V^q(h_t) < 0$. Drift therefore stays nonzero on the intermediate prefixes that carry learning signal.

### 1.3 Minimal Numerical Example: Why Equal-Reward Tokens Drift Toward the Sampler

Consider a prefix $h$ followed only by two synonymous conjunctions, $a$ and $b$ (such as `'therefore'` and `'thus'`). Both continuations yield the exact same $75\%$ success rate. Suppose the learner gives them equal probability, while quantization or staleness biases the sampler toward $a$:

$$
p(a \mid h) = p(b \mid h) = 0.5, \qquad q(a \mid h) = 0.75,\quad q(b \mid h) = 0.25
$$

Assume a group of 32 trajectories contains 16 successes and 16 failures, giving group-centered advantages $A \in \{+1, -1\}$ with group mean $0$. Sixteen trajectories pass through prefix $h$, with 12 successes and 4 failures. The conditional mean advantage at $h$ is $V^q(h) = (12 - 4)/16 = 0.5 > 0$. Choosing either $a$ or $b$ yields the same conditional expected advantage of $0.75(+1) + 0.25(-1) = 0.5$.

Hold $z_b$ fixed and differentiate with respect to logit $z_a$:

$$
s_a = \frac{\partial \log p_a}{\partial z_a} = 1 - p_a = +0.5, \qquad s_b = \frac{\partial \log p_b}{\partial z_a} = -p_a = -0.5
$$

Now compute the conditional expectation of the uncorrected policy gradient with respect to $z_a$:

- Token $a$ appears 12 times (9 right, 3 wrong), contributing $\frac{9 - 3}{16} \times (+0.5) = +0.1875$.
- Token $b$ appears 4 times (3 right, 1 wrong), contributing $\frac{3 - 1}{16} \times (-0.5) = -0.0625$.
- The two terms sum to $\mathbb{E}_q[A s \mid h] = +0.125 > 0$.

Check this against the decomposition. We get $\bar{s}_q(h) = 0.75 \times 0.5 + 0.25 \times (-0.5) = +0.25$, drift $V^q(h)\,\bar{s}_q(h) = 0.5 \times 0.25 = +0.125$, and covariance signal $\operatorname{Cov}_q(A, s \mid h) = 0$. Even though $a$ and $b$ have equal success rates and zero-mean group advantage, the uncorrected gradient still pushes $p_\theta$ toward the sampler bias.

## 2. Score Centering Derivation and Sampler Trust Regions

### 2.1 Additive Debiasing Formula and Scalar Surrogate Loss

Score Centering applies a deterministic correction at every generation position $h_t$. It subtracts the expected score vector under sampler $q$ from the sampled token's score vector:

$$
\tilde{s}_{y_t} := s_{y_t} - \bar{s}_q(h_t) = \nabla_\theta \log p_\theta(y_t \mid h_t) - \sum_{v \in \mathcal{V}} q(v \mid h_t)\,\nabla_\theta \log p_\theta(v \mid h_t)
$$

This centered score vector satisfies two properties. First, the conditional expected drift equals zero: $\mathbb{E}_{y_t \sim q}[\tilde{s}_{y_t} \mid h_t] = \bar{s}_q(h_t) - \bar{s}_q(h_t) = \mathbf{0}$. Second, the covariance learning signal stays intact:

$$
\mathbb{E}_{y_t \sim q}\!\big[A\,\tilde{s}_{y_t} \mid h_t\big]
= \mathbb{E}_q[A \mid h_t]\,\underbrace{\mathbb{E}_q[\tilde{s}_{y_t} \mid h_t]}_{=\,\mathbf{0}} + \operatorname{Cov}_q(A, \tilde{s}_{y_t} \mid h_t)
= \operatorname{Cov}_q(A, s_{y_t} \mid h_t)
$$

Revisit the conjunction example in §1.3. We obtain $\tilde{s}_a = 0.5 - 0.25 = +0.25$ and $\tilde{s}_b = -0.5 - 0.25 = -0.75$, giving $\mathbb{E}_q[A\tilde{s} \mid h] = \frac{6 \times 0.25 + 2 \times (-0.75)}{16} = 0$. The spurious sampler preference cancels out. When $p_\theta = q$, $\bar{s}_q = \mathbf{0}$ and Score Centering becomes an exact no-op.

In an autograd framework, wrapping $q$ with `stop_gradient` ($\operatorname{sg}[\cdot]$) yields an equivalent scalar minimization surrogate loss:

$$
\mathcal{L}_t^{\mathrm{SC}}(\theta)
= -A_t \left(\log p_\theta(y_t \mid h_t) - \sum_{v \in \mathcal{V}} \operatorname{sg}\big[q(v \mid h_t)\big]\,\log p_\theta(v \mid h_t)\right)
$$

Taking $-\nabla_\theta \mathcal{L}_t^{\mathrm{SC}}(\theta)$ recovers $A_t(s_{y_t} - \bar{s}_q)$. In logit space, the learner probability $\mathbf{p}_\theta$ cancels algebraically:

$$
-\nabla_{\mathbf{z}_t}\mathcal{L}_t^{\mathrm{SC}}(\theta)
= A_t \big((\mathbf{e}_{y_t} - \mathbf{p}_\theta) - (\mathbf{q} - \mathbf{p}_\theta)\big)
= A_t \big(\mathbf{e}_{y_t} - \mathbf{q}(\cdot \mid h_t)\big)
$$

![Mean-Score Drift formation under train-inference mismatch and the additive debiasing mechanism of Score Centering](./assets/score-centering-drift-mechanism.svg)

The table below separates three mechanisms that engineers often conflate:

| Mechanism | Target & Form | Effect On-Policy | Effect Off-Policy ($q \neq p_\theta$) | Requires Critic |
| :--- | :--- | :--- | :--- | :---: |
| **Reward Baseline / GRPO Group Centering** | Scalar advantage $A_i = R_i - \bar{R}_{\text{group}}$ | Reduces variance and preserves expected direction | Centers only the root prompt and leaves intermediate-prefix drift | No (a state-value baseline $V^q(h_t)$ does) |
| **Importance Sampling (IS / TIS / MIS)** | Stochastic multiplicative weight $w(r_{y_t}) s_{y_t}$ | Identically $1$ (no-op) | Exact IS removes bias with exploding variance, while clipping or masking restores drift | No |
| **Score Centering (SC)** | Deterministic additive correction $s_{y_t} - \mathbb{E}_q[s_v]$ | Identically $0$ (no-op) | Eliminates mean drift at every prefix while preserving $\operatorname{Cov}_q(A, s_{y_t})$ | No |

> [!NOTE] Relationship to an Exact State-Value Baseline
> An oracle per-prefix critic $V^q(h_t) = \mathbb{E}_q[A \mid h_t]$ used as $A - V^q(h_t)$ would also zero out the drift in expectation. In long chain-of-thought tasks, however, training an accurate token-level critic is expensive and adds bootstrapping error. Score Centering sums explicitly over the discrete next-token vocabulary and achieves the same zero-drift expected update without a critic.

### 2.2 Orthogonal Composition with Importance Sampling (Weighted Score Centering)

Exact untruncated importance weights $r_v = p_v / q_v$ also satisfy $\mathbb{E}_q[r_v s_v] = \sum_v p_v s_v = \mathbf{0}$. However, their variance scales with the $\chi^2$-divergence and spikes on rare tokens where $q_v \approx 0$. Training stacks therefore wrap $r_v$ in a clipping or masking rule $w_v = f(r_v)$.

Three weighting rules are common. TIS (Truncated IS) sets $f_{\mathrm{TIS}}(r) = \min(r, C)$ with paper default $C = 2.0$. MIS or IcePop (Masked IS) sets $f_{\mathrm{MIS}}(r) = r \cdot \mathbb{I}[r \in [C_{\min}, C_{\max}]]$ with paper default $[0.5, 5.0]$. PPO-Clip uses $w = r$ inside the unclipped region for the advantage sign, and $w = 0$ outside the clipped or dual-clip boundary.

Whenever $f(r) \neq r$, the weighted mean score $\sum_v q_v w_v s_v$ becomes nonzero again and drift returns. Conversely, pure Score Centering removes drift, but its remaining signal is $\operatorname{Cov}_q(A, s_{y_t})$ rather than $\operatorname{Cov}_{p_\theta}(A, s_{y_t})$. Under high async staleness, this covariance mismatch can slow or break convergence.

IS is multiplicative and SC is additive, so the two compose orthogonally. Apply the truncated or masked weight $w_v = f(r_v)$ first, then subtract the expectation of that weighted score under $q$ (`arXiv:2609.20807` Eq. 9):

$$
g_t^{\mathrm{WSC}}(\theta)
= A_t \left(w_{y_t}\, s_{y_t} - \sum_{v \in \mathcal{V}} q_v\, w_v\, s_v\right)
$$

The corresponding scalar minimization surrogate loss is:

$$
\mathcal{L}_t^{\mathrm{WSC}}(\theta)
= -A_t \left(\operatorname{sg}[w_{y_t}]\,\log p_\theta(y_t \mid h_t) - \sum_{v \in \mathcal{V}} \operatorname{sg}[q_v w_v]\,\log p_\theta(v \mid h_t)\right)
$$

Both limiting cases confirm consistency. Setting $f(r) \equiv 1$ recovers pure Score Centering. Setting $f(r) = r$ (untruncated exact IS) yields $q_v w_v = p_v$, so the centering term $\sum_v p_v s_v = \mathbf{0}$ disappears.

This composition decouples variance control from drift removal. TIS, MIS, and PPO-Clip cap outlier ratio variance and pull covariance toward $p_\theta$, while Score Centering cancels residual weighted drift.

### 2.3 Loss of Logit Self-Saturation and Sampler–Learner KL Regularization

Look back at the logit-space ascent direction for pure SC from §2.1:

$$
-\nabla_{\mathbf{z}_t}\mathcal{L}_t^{\mathrm{SC}}(\theta) = A_t(\mathbf{e}_{y_t} - \mathbf{q})
$$

The learner probability $\mathbf{p}_\theta$ cancels from the right-hand side. Over long horizons or multi-step async updates, this causes a side effect: **loss of softmax self-saturation**.

In a standard on-policy gradient $A_t(\mathbf{e}_{y_t} - \mathbf{p}_\theta)$, raising $p_\theta(y_t)$ to $0.99$ drops the push factor $1 - p_\theta(y_t)$ to $0.01$. Under pure SC, $p_\theta(y_t)$ can move far above stale $q(y_t)$, yet the update keeps pushing at constant rate $1 - q(y_t)$ on that stale batch. The learner policy can then overshoot and diverge from behavior policy $q$.

Substituting $\mathbb{E}_{v \sim q}[\log p_\theta(v \mid h_t)] = -D_{\mathrm{KL}}(q \| p_\theta) - H(q)$ into $\mathcal{L}_t^{\mathrm{SC}}(\theta)$ clarifies the sign difference between SC and KL regularization:

$$
\mathcal{L}_t^{\mathrm{SC}}(\theta)
= -A_t \log p_\theta(y_t \mid h_t)
\;-\; A_t\, D_{\mathrm{KL}}\big(\operatorname{sg}[q(\cdot \mid h_t)] \,\|\, p_\theta(\cdot \mid h_t)\big)
+ \mathrm{const}(\theta)
$$

> [!WARNING] Distinguishing the Advantage-Signed SC Term from Unweighted KL Regularization
> The $-A_t D_{\mathrm{KL}}(q \| p_\theta)$ term flips sign with the advantage. When $A_t > 0$ it pushes away from $q$ to cancel implicit distillation, and when $A_t < 0$ it pulls toward $q$ to cancel reverse-KL repulsion. Because this term removes drift rather than forming a trust region, add an unweighted always-positive Sampler–Learner KL penalty under high staleness.

To restore a trust region under high async staleness, two public follow-ups add an **unweighted, always-positive Sampler–Learner KL penalty** on top of SC. Both anchor $p_\theta$ to the live sampler $q$ without keeping a static reference model $\pi_{\mathrm{ref}}$.

#### Regularized Score Centering (RSC, `arXiv:2611.21791`)

RSC adds a reverse KL penalty $\beta D_{\mathrm{KL}}(p_\theta(\cdot \mid h_t) \| q(\cdot \mid h_t))$ to SC or SC + TIS. Under a fixed per-token log-ratio radius constraint, unregularized SC requires radius $r = O(1/H)$ to bound ratios on sequences of length $H$. Convergence rounds then grow linearly with sequence length as $O(H\log(N/\epsilon))$.

Adding reverse KL constrains policy distance directly in the objective and removes this linear horizon penalty. As a result, RSC achieves higher sample efficiency on long-horizon agent benchmarks including AppWorld, BabyAI, WebShop, and async SWE.

#### Tinker `StableReinforce` (Thinking Machines Lab Public Docs)

Tinker's `loss_fn="stable_reinforce"` enables server-side provenance tracking via `record_stability_info=True` during sampling. During training, it adds an unweighted forward KL term $\beta \widehat{D}_{\mathrm{KL}}(q \| p_\theta)$ with default `kl_coeff = 0.01` and no reference model. It exposes two single-sample estimators.

The default `k1` estimator computes $\widehat{D}_{\mathrm{KL}} = \log q(y_t) - \log p_\theta(y_t)$ with gradient $-\beta \nabla_\theta \log p_\theta(y_t)$. Its constant weight avoids blowup when $q(y_t)$ is tiny, fitting aggressive quantization and high staleness.

The `k3` estimator (Schulman estimator) sets $r_t = p_\theta(y_t) / q(y_t)$ and computes $\widehat{D}_{\mathrm{KL}} = r_t - 1 - \log r_t \ge 0$, with gradient $\beta(r_t - 1)\nabla_\theta \log p_\theta(y_t)$. Its single-step gradient variance vanishes at $p_\theta = q$, but the linear $r_t$ factor amplifies gradients rapidly whenever $p_\theta \gg q$.

Note the evidence boundary. Tinker's public docs specify the API and equations for `record_stability_info=True`, `SampledProvenanceSpan`, and Sampler–Learner KL (`k1` and `k3`). They **do not publish the exact approximation algorithm for its server-side debiasing term**.

## 3. Tractable Approximations: Top-k Tail Rescaling and Monte Carlo Estimation

### 3.1 Full-Vocabulary Storage Bottleneck and Top-k + Tail Cancellation

Exact full-vocabulary Score Centering exceeds practical memory and network budgets. Section 6.1 of `arXiv:2609.20807` quantifies this cost. For Qwen3's $152\text{K}$ vocabulary, storing full-vocabulary FP32 log-probabilities takes about `608 KB` per token. Shipping sampler distributions for `1024` trajectories of `32K` tokens each would require about **`20 TB`** of memory and bandwidth.

The paper solves this bottleneck with **Top-$k$ + Tail rescaling**. At each decoding step, the inference engine returns only the top-$k$ token set $H$ (default $k = 128$) with **un-renormalized** log-probabilities $\log q_v$. It also returns the scalar $\log q_{y_t}$ for the actually sampled token $y_t$, even when $y_t \notin H$. For the unrecorded tail $T = \mathcal{V} \setminus H$, the approximate distribution $\hat{q}$ borrows the learner's tail shape scaled by tail-mass ratio $\rho$:

$$
\hat{q}_v =
\begin{cases}
q_v, & v \in H \\
\rho\, p_v, & v \in T
\end{cases}
\qquad
\rho = \frac{\max\!\big(1 - \sum_{v \in H} q_v,\; \varepsilon\big)}{\max\!\big(1 - \sum_{v \in H} p_v,\; \varepsilon\big)}
$$

Here $\varepsilon = 10^{-6}$ prevents division by zero. Every tail token in $T$ shares the constant importance ratio $\hat{r}_v = p_v / \hat{q}_v = 1/\rho$. Let $\alpha := \rho\, f(1/\rho)$ denote the effective tail scaling factor. Using the learner zero-mean identity $\sum_{v \in T} p_v s_v = -\sum_{v \in H} p_v s_v$, the full-vocabulary expectation collapses to a sum over the $k$ head tokens (`arXiv:2609.20807` Eq. 11–12):

$$
\begin{aligned}
\mathbb{E}_{\hat{q}}[\hat{w}_{y_t} s_{y_t}]
&= \sum_{v \in H} q_v w_v s_v + \alpha \sum_{v \in T} p_v s_v \\
&= \sum_{v \in H} q_v w_v s_v + \alpha \left(\underbrace{\sum_{v \in \mathcal{V}} p_v s_v}_{=\,\mathbf{0}} - \sum_{v \in H} p_v s_v\right) \\
&= \sum_{v \in H} \big(q_v w_v - \alpha\, p_v\big)\, s_v
\end{aligned}
$$

The resulting Top-$k$ + Tail scalar surrogate loss is:

$$
\mathcal{L}_t^{\mathrm{WSC\text{-}top}k}(\theta)
= -A_t \left(\operatorname{sg}[w_{y_t}]\,\log p_\theta(y_t \mid h_t) - \sum_{v \in H} \operatorname{sg}\big[q_v w_v - \alpha\, p_v\big]\,\log p_\theta(v \mid h_t)\right)
$$

> [!TIP] Division-Free Numerically Safe Formulation for SC + TIS
> Under TIS ($f(r) = \min(r, C)$), computing $1/\rho$ and $p_v / q_v$ directly risks overflow at tiny probabilities. Use the equivalent form:
> $$\alpha = \rho \min\!\left(\frac{1}{\rho},\, C\right) = \min(\rho C,\, 1), \qquad q_v w_v = q_v \min\!\left(\frac{p_v}{q_v},\, C\right) = \min(p_v,\, C q_v)$$
> This form avoids both divisions and bounds $\alpha \in [0, 1]$. As $C \to \infty$, $\alpha \to 1$ and $q_v w_v \to p_v$, driving the residual to zero. The official repo [`martin-marek/score-centering`](https://github.com/martin-marek/score-centering) (commit `fdca22b`, `losses.py`) similarly works in log space via `log_mass(log_p, log_q, ...)` to compute $\log(q \cdot w(p/q))$ safely.

Sections 6.4 and 6.1 of `arXiv:2609.20807` report two empirical checks on accuracy and overhead. At $k = 128$, the head covers over `99.9%` of sampler probability mass on average. Even in the harshest 30B INT8 W/A + INT4 KV run, average coverage reaches `99.45%` and the worst batch reaches `95.8%`. Both $k = 32$ and $k = 128$ match exact full-vocabulary SC across all tested runs.

For runtime cost, the authors use a custom JAX decoder with 32-step ring-buffer compression (`models/topk.py`). Total runtime overhead for $k = 128$ stays within `1%` of baseline on both 0.6B and 30B models on matched hardware. Note that this `< 1%` figure was not re-benchmarked on vLLM or SGLang. Production throughput depends on each engine's top-$k$ serialization and network path.

### 3.2 Truncated Sampling Support Alignment and Independent Monte Carlo (MC-M) Estimation

Top-$k$ + Tail assumes the inference engine does not truncate the sampling space (`top_p = 1.0, top_k = -1`). Under that condition, the learner's full-vocabulary distribution models the tail. Once decoding enables `top_p < 1.0` or finite `top_k`, sampler probability outside truncated support $S$ equals $0$, and a full-vocabulary tail model introduces bias. Two engineering designs resolve this mismatch.

#### Path A: Complete-Support Receipt and Renormalization (`verl` Implementation)

Open-source [`verl-project/verl`](https://github.com/verl-project/verl) (verified at main commit `6e278ed7f1`, `verl/trainer/ppo/score_centering.py`) avoids heuristics based on head mass near 1. Instead, the inference engine emits a per-token boolean receipt named `rollout_support_complete`.

When vLLM or SGLang 1.0.0 confirms that the returned candidates cover the entire truncated support $S$, training runs `score_centering_support_correction`. It renormalizes the learner onto $S$ as $p^S = p / p(S)$ and computes the exact residual $\operatorname{sg}[q w - (\sum_S q w)p^S]\log p^S$. It also subtracts $\log p(S)$ from the sampled token's log-probability. Without a complete-support receipt, training falls back to standard Top-$k$ + Tail and never treats a partial list as complete.

#### Path B: Independent Shadow-Sample Monte Carlo Estimation (MC-$M$)

In `arXiv:2611.21791` (RSC), the authors avoid shipping top-$k$ probability vectors altogether. At each prefix $h_t$, the sampler draws $M$ auxiliary shadow tokens $b_{t,1}, \dots, b_{t,M} \stackrel{\text{i.i.d.}}{\sim} q_{\mathrm{eff}}(\cdot \mid h_t)$ from the same truncated distribution, **strictly independent** of $y_t$. This gives an unbiased estimator:

$$
\mathcal{L}_t^{\mathrm{SC\text{-}MC\text{-}}M}(\theta)
= -A_t \left(\log p_\theta(y_t \mid h_t) - \frac{1}{M}\sum_{m=1}^{M} \log p_\theta(b_{t,m} \mid h_t)\right)
$$

Expanding $\log p_\theta(v \mid h_t) = z_{t,v} - \log Z(\mathbf{z}_t)$ cancels the log partition function $\log Z(\mathbf{z}_t)$ exactly:

$$
\log p_\theta(y_t \mid h_t) - \frac{1}{M}\sum_{m=1}^{M} \log p_\theta(b_{t,m} \mid h_t)
= z_{t, y_t} - \frac{1}{M}\sum_{m=1}^{M} z_{t, b_{t,m}}
$$

For pure SC, MC-$M$ offers three system properties. First, it has zero bias under any `top_p`, `top_k`, or `min_p` truncation without mask replay. Second, each token ships only $M$ integer IDs (`4M` bytes, such as `32 B/token` at $M=8$ versus `1024 B/token` for Top-128). Third, the pure SC term needs no full-vocabulary softmax.

The trade-off is extra Monte Carlo variance. Given conditional score covariance $\Sigma_q$, conditional variance rises by $\frac{\mathbb{E}[A_t^2 \mid h_t]}{M}\Sigma_q$, inflating total variance by roughly $1 + 1/M$ (about $12.5\%$ at $M = 8$). Adding $q_v$-dependent TIS or MIS weights also requires shipping the shadow tokens' sampling probabilities.

> [!WARNING] Independence Constraint for MC-$M$
> Shadow samples $b_{t,1:M}$ must be conditionally independent of both $y_t$ and trajectory advantage $A_t$. If code accidentally sets $b_{t,1} = y_t$, the difference shrinks to $\frac{M-1}{M}\big(\log p_\theta(y_t) - \frac{1}{M-1}\sum_{m \ge 2}\log p_\theta(b_{t,m})\big)$, creating a $1 - 1/M$ gradient scaling bias (zero gradient at $M=1$). Draw shadow tokens independently and store them separately from $y_t$.

| Dimension | Exact Full-Vocab SC | Top-$k$ + Tail (`arXiv:2609.20807`) | Independent Shadow MC-$M$ (`arXiv:2611.21791`) |
| :--- | :--- | :--- | :--- |
| **Per-token return payload** | $|\mathcal{V}| \times 4\text{ B} \approx 608\text{ KB}$ ($152\text{K}$ vocab) | $8k\text{ B}$ (`~1 KB` at $k=128$, `~256 B` at $k=32$) | $4M\text{ B}$ (IDs only, `32 B` at $M=8$, `128 B` at $M=32$) |
| **Mathematical bias** | Strictly $0$ | Tiny tail approximation bias, truncated sampling requires support alignment | Strictly $0$ under full vocab and arbitrary truncated sampling |
| **Gradient variance** | Baseline ($1.0\times$) | Baseline (deterministic head sum) | Roughly $(1 + 1/M)\times$ (converges to baseline as $M$ grows) |
| **Learner-side vocab cost** | Full-vocab softmax + backward | Full-vocab normalization for $\log Z$ (memory bounded via sequence chunking) | $\log Z$ cancels in pure SC, standard CE only for main term when adding KL or TIS |
| **Composition with TIS / MIS** | Native | Native zero-variance support (computes $w_v$ directly from head $q_v$) | Requires also returning shadow $\log q(b_{t,m})$ |

## 4. Open-Source RL Stack Integration: verl, Megatron-Core, and ChunkLoss

Integrating Score Centering into a distributed RL engine solves three engineering tasks. The engine must ship the sampler payload, reduce sparse log-probs across tensor-parallel (TP) vocabulary shards, and bound FP32 vocabulary memory.

![Top-k tail rescaling approximation and Vocab-Parallel chunked forward/backward integration dataflow](./assets/score-centering-topk-vocab-parallel-flow.svg)

### 4.1 Communication and Memory Analysis: Vocab-Parallel Sparse Log-Probs and Sequence Chunking

In Megatron-LM and Megatron-Core, the LM head outputs vocabulary-sharded logits of shape `[N, V_local]`, where $V_{\text{local}} = |\mathcal{V}|/\text{TP}$. Running a plain `log_softmax` on the full sequence before gathering top-$k$ tokens forces autograd to hold the entire FP32 probability table through backward. At $N = 32{,}768$ and $V_{\text{local}} = 37{,}984$ ($V=151{,}936,\ \text{TP}=4$), a single FP32 tensor takes **`4.64 GiB`**.

#### Bounded FP32 Workspace and 3-AR Forward / 0-AR Backward

[`verl-project/verl`](https://github.com/verl-project/verl) adds a chunked autograd operator `_TopKLogProbsFromLogits` in `verl/trainer/ppo/score_centering.py` (PR `#8010`, merged in `8718ca30a3`, main `6e278ed7f1`). This operator bounds both FP32 memory and TP communication.

Forward slices the sequence in blocks of `TOPK_LOG_PROB_CHUNK_SIZE = 4096`. For each chunk, the operator upcasts local logits to FP32, reduces them, and frees the temporary buffer right away. Backward retains only the low-precision `logits`, `token_ids`, and 2 scalars per row (`maxima` and `denominators`), capping extra FP32 workspace at `chunk_size × V_local × 4 B`.

Each forward chunk runs 3 small TP all-reduces. First, a `MAX` all-reduce finds global row maximum $m$. Second, a `SUM` all-reduce gathers the $k$ target logits across shards, zeroing entries outside each rank. Third, a `SUM` all-reduce computes global denominator $Z = \sum_v \exp(z_v - m)$ and produces replicated `train_head_log_probs` on every TP rank.

Backward iterates over the same sequence chunks and recomputes local probabilities $p_{\text{local}}$ from saved `(maxima, denominators)`. Because upstream gradients $g \in \mathbb{R}^{N_{\text{chunk}} \times k}$ match across TP ranks, each rank computes its local shard gradient in place with zero communication:

$$
\frac{\partial \mathcal{L}}{\partial z_{\text{local}}}
= -p_{\text{local}} \sum_{j=1}^{k} g_j + \operatorname{scatter\_add}\!\big(g_{\text{owned}}\big)
$$

#### Coordinating with RL ChunkLoss

Some trainers also adopt [RL ChunkLoss Design and Implementation](/post/rl-chunkloss-design) to eliminate raw BF16 `logits` on the last PP stage. Both chunking strategies combine directly.

Under ChunkLoss Level 1 (chunked forward), run the LM head and `score_centering_logits_processor` inside each `hidden_states` chunk. Emit scalar `log_probs` and `sc_correction` per chunk and concatenate along the sequence axis.

Under ChunkLoss Level 2 (two-pass early backward), Bypass Score Centering loss has the form $\mathcal{L} = f(\boldsymbol{\ell}, \mathbf{c}_{\mathrm{sc}})$. Pass A runs `no_grad` chunked forward to collect scalar `log_probs` and `sc_correction`, then wraps both as synthetic leaves. Running unmodified `ppo_loss` backward on those leaves yields per-token coefficients `(coeff_logp, coeff_sc)`. Pass B recomputes `hidden_chunk → logits_chunk → (logp, sc_correction)` per chunk with gradients, calls backward on $\sum (c_t^\ell \hat{\ell}_t + c_t^{\mathrm{sc}} \hat{c}_{\mathrm{sc},t})$, and frees all chunk vocabulary tensors immediately.

### 4.2 Open-Source Ecosystem Support and Engineering Checklist

Several open-source LLM RL frameworks have merged Score Centering around the Top-$k$ + Tail baseline from `arXiv:2609.20807`:

| Open-Source Project | Verified Reference | Core Implementation & Configuration Features |
| :--- | :--- | :--- |
| **`martin-marek/score-centering`** | commit `fdca22b` | Official JAX reference. `losses.py` checkpoints `hidden` in `chunk=128` blocks and supports pure SC plus arbitrary ratio-based IS. `models/topk.py` uses a 32-step ring buffer for two-stage local+global exact top-$k$ collection. |
| **`verl-project/verl`** | PR `#8010` (`8718ca30a3`)<br />main `6e278ed7f1` | V1 Trainer Bypass mode includes `bypass_pg_sc`, `bypass_pg_token_tis_sc`, `bypass_pg_token_icepop_sc`, and `bypass_ppo_clip_sc`. Supports FSDP / VeOmni / Megatron, `vLLM` and `SGLang 1.0.0`, automatic support alignment via `rollout_support_complete`, Triton/TileLang fused kernels, and `topk_log_probs=128`. |
| **`THUDM/slime`** | PR `#2405` (`4c4adbbf3d`) | Integrates Score Centering into Megatron-LM + SGLang, supporting TIS composition and skipping rollout-tensor loads on non-final PP stages. |
| **`PrimeIntellect-ai/prime-rl`** | PR `#4176` (`735496e36f`) | Combines bounded sampling mask replay with IcePop + Score Centering for large-scale async MoE RL training. |

Before enabling Score Centering in a distributed job, verify four configuration and monitoring checks:

1. Enforce Bypass two-policy mode (`bypass_mode=true`). Score Centering cancels mismatch against actual sampler $q$, so never substitute learner-replayed `old_log_probs` for $q$.
2. Disable local renormalization on Top-$k$ outputs. The inference engine must return raw `topk_log_probs` normalized over the full vocabulary or full sampling support. Applying `softmax` over just the $k$ returned tokens forces $1 - \sum_{v\in H} q_v \equiv 0$ and breaks tail rescaling.
3. Require `temperature > 0` and verify `label` shift alignment. Very small temperatures degenerate to greedy decoding in SGLang. Confirm that sampler top-$k$ for response token $r$ aligns strictly to logit row `prompt_len - 1 + r`.
4. Monitor core metrics continuously. Watch `sc_sampler_head_mass` (expect `> 0.99` at $k=128$, while `> 1.0001` indicates duplicate token IDs or wrong normalization). Compare it with `sc_train_head_mass`: a large gap points to shift misalignment, unaligned truncation, or severe TIM. Also log `sc_support_aligned`, `sc_sampler_tail_mass`, `tis/capped_fraction`, and live `sampler_trainer_kl`.

## 5. Method Comparison, Published Results, and Limitations

### 5.1 Comparison with Mainstream Off-Policy RL Stabilization Methods

| Method | Correction Form | Eliminates Mean-Score Drift? | Variance & Extra Payload | Applicable Regime & Composition |
| :--- | :--- | :---: | :--- | :--- |
| **Standard GRPO / PPO** | Multiplicative ratio + asymmetric clipping | No (clipping and intermediate prefixes break zero mean) | No extra top-$k$ payload | Synchronous or very mild TIM |
| **TIS / MIS (IcePop)** | Truncated or interval-masked multiplicative IS | No (truncation or masking reintroduces drift) | No extra top-$k$ payload, bounded variance | Light-to-moderate TIM, pair with SC |
| **[SIS](/post/selective-importance-sampling-off-policy-rl)** | Token-level rejection sampling on the multiplicative path (tightens cumulative log-deviation $D_{\mathrm{SIS}} \le D$) | No (rejected branch still uses clipped IS) | Needs Proposal Top-$K$ ($K \approx 10$) | Multi-mini-batch reuse and medium-to-high staleness, orthogonal to additive SC |
| **Pure Score Centering** | Additive subtraction of $\mathbb{E}_q[s_v]$ (Top-$k$ + Tail or MC-$M$) | **Yes** (exact or near-zero) | $8k$ B/tok (Top-$k$) or $4M$ B/tok (MC-$M$) | Aggressive quantization (FP4/INT4 KV), kernel discrepancies, light-to-moderate async |
| **SC + TIS / MIS** | Multiplicative weighting followed by additive centering $\mathbb{E}_q[w_v s_v]$ | **Yes** | Same as above | **Default baseline for heavy async staleness** and mixed quantization mismatch |
| **RSC / StableReinforce** | SC (+ optional TIS) + unweighted Sampler–Learner KL | **Yes** (plus restores trust region) | Same as above (no static $\pi_{\mathrm{ref}}$ memory) | Long-horizon multi-turn Agentic RL and high-staleness async pipelines |

### 5.2 Summary of Published Empirical Results

In **`arXiv:2609.20807`**, all compared methods share one base objective to isolate each correction term. The base uses group-centered REINFORCE without group std division or PPO clipping, 8 responses per prompt, SGD with learning rate $10^{-2}$, and SC default $k = 128$.

The first experiment tests controlled weight perturbations on Qwen3-0.6B-Instruct on Countdown (3 seeds, held-out validation). Fixed Gaussian noise $\Delta\theta \sim \mathcal{N}(0, \sigma^2)$ with $\sigma \in \{0.01, 0.02, 0.05\}$ is injected into sampler weights. As $\sigma$ increases, baselines collapse progressively earlier. DPPO collapses around steps 160, 80, and 20, while TIS collapses around steps 180 and 40 at the two higher noise levels. At $\sigma = 0.05$, only SC and its compositions with TIS or MIS stay stable.

The second experiment tests quantization and extreme staleness on Qwen3-0.6B-Instruct on Countdown (3 seeds, training sample accuracy). With INT8 quantization (weights, activations, KV) on the sampler and BF16 on the learner, pure SC, SC + TIS, and SC + MIS perform best. When sampler weights sync only **once every 64 training steps**, SC + TIS and SC + MIS outperform both pure SC and pure IS. Under heavy staleness, IS corrects residual covariance mismatch while SC clears truncation drift.

The third experiment evaluates 30B MoE progressive quantization on Qwen3-30B-A3B-Base on INTELLECT-2 math (max length 1024, without MoE Router Replay, smoothed training sample accuracy):

| Sampler Quantization Config | Published Observation Around Step 800 (Training Sample Accuracy) |
| :--- | :--- |
| **FP8 W/A + FP8 KV** (1 seed) | Mild mismatch where uncorrected PG also stays stable at roughly `58%`, with strong methods close together |
| **FP8 W/A + FP4 KV** (3–5 seeds for main methods) | PG collapses within 200 steps and MIS collapses later, while **SC (`~52%`)** and TIS (`~51%`) stay stable |
| **INT8 W/A + INT4 KV** (3–4 seeds for main methods) | **SC reaches `~30%`**, TIS reaches `~12%`, and all other methods finish below `5%` |

In the follow-up work **`arXiv:2611.21791` (RSC)**, pairing SC + TIS with reverse KL regularization tops all 6 long-horizon agent and async SWE benchmarks. It improves AppWorld by `14.3%` and reaches `9.9×` the strongest baseline on BabyAI.

### 5.3 Limitations and Boundaries

Consider five boundaries before deploying Score Centering.

First, the sampler carries an extra engineering contract. The inference engine must return per-step top-$k$ candidates (with `rollout_support_complete` receipts) or independent shadow samples. This adds cross-process serialization, buffering, and sequence-alignment complexity.

Second, pure SC does not change the covariance sampling distribution. When staleness reaches tens of steps, $\operatorname{Cov}_q(A, s)$ diverges from $\operatorname{Cov}_{p_\theta}(A, s)$. Pure SC degrades on its own and must pair with TIS, MIS, or Sampler–Learner KL.

Third, additive debiasing cannot recover zero-support regions. If quantization damage or policy collapse prevents the sampler from generating high-reward trajectories, SC only stops drift from hurting current capability. It cannot replace exploration or higher-precision sampling.

Fourth, pure SC lacks logit self-saturation. Under high staleness or large step sizes, the policy can overshoot relative to the sampler. Pair it with unweighted Sampler–Learner KL (`kl_coeff` often starting near `0.01`) or frequent weight syncs.

Fifth, the original paper's experiments act as a proxy. The main ablations in `arXiv:2609.20807` combine short sequences (512 or 1024) with amplified mismatch to proxy mild mismatch over long runs. Long chain-of-thought training should still prioritize precision alignment, frequent weight syncs, and MoE Router Replay where needed.

## 6. Minimal Verifiable Reference Implementation and Numerical Tests

### 6.1 PyTorch Core Primitives (Top-k + Tail, MC-M, and Chunked Vocab-Parallel)

The standalone module below implements three core primitives. `topk_score_centering_loss` handles pure SC and division-free SC + TIS with strict gradient isolation. `mc_score_centering_loss` implements shadow-sample $\log Z$ cancellation plus `k1`/`k3` unweighted forward KL. `VocabParallelTopKLogProbs` implements `verl`'s sequence-chunked 3-AR forward / 0-AR backward autograd operator.

```python title="score_centering_core.py"
from __future__ import annotations

import math
from typing import Literal

import torch
import torch.distributed as dist


def topk_score_centering_loss(
    logp: torch.Tensor,          # [B, T] learner log_prob for sampled token y_t (requires_grad)
    logq: torch.Tensor,          # [B, T] sampler log_prob for y_t (required even if y_t not in top-k)
    head_logp: torch.Tensor,     # [B, T, K] learner log_prob for sampler's top-K candidates (requires_grad)
    head_logq: torch.Tensor,     # [B, T, K] un-renormalized sampler top-K log_prob
    advantages: torch.Tensor,    # [B, T] advantage A_t
    response_mask: torch.Tensor, # [B, T] valid response token mask
    tis_cap: float | None = 2.0, # None -> pure SC; positive finite -> division-free SC + TIS
    eps: float = 1e-6,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Top-K + Tail Score Centering (pure SC and SC + TIS, computed in FP32/FP64)."""
    if tis_cap is not None and (not math.isfinite(tis_cap) or tis_cap <= 0.0):
        raise ValueError(f"tis_cap must be positive and finite or None, got {tis_cap}")
    if not (0.0 < eps < 1.0):
        raise ValueError(f"eps must be in (0, 1), got {eps}")

    valid = response_mask > 0
    dtype = torch.float64 if logp.dtype == torch.float64 else torch.float32
    lp = logp.to(dtype).masked_fill(~valid, 0.0)
    lq = logq.detach().to(dtype).masked_fill(~valid, 0.0)
    adv = advantages.detach().to(dtype).masked_fill(~valid, 0.0)
    hp = head_logp.to(dtype).masked_fill(~valid.unsqueeze(-1), 0.0)
    hq = head_logq.detach().to(dtype).masked_fill(~valid.unsqueeze(-1), 0.0)

    valid_tokens = valid.float().sum().clamp_min(1.0)
    metrics: dict[str, float] = {}

    # 1. Detached weight on main term: 1 for pure SC; min(p/q, C) for SC + TIS
    if tis_cap is None:
        weight = torch.ones_like(lp)
    else:
        log_ratio = lp.detach() - lq
        weight = log_ratio.clamp_max(math.log(tis_cap)).exp()
        metrics["tis/weight_mean"] = (weight.masked_fill(~valid, 0.0).sum() / valid_tokens).item()
        metrics["tis/capped_fraction"] = (
            ((log_ratio > math.log(tis_cap)) & valid).float().sum() / valid_tokens
        ).item()

    # 2. Compute head residual strictly under no_grad so gradients never enter rho / alpha / residual
    with torch.no_grad():
        p_head = hp.exp().masked_fill(~valid.unsqueeze(-1), 0.0)
        q_head = hq.exp().masked_fill(~valid.unsqueeze(-1), 0.0)
        p_mass = p_head.sum(dim=-1)
        q_mass = q_head.sum(dim=-1)
        if ((p_mass > 1.0001) & valid).any() or ((q_mass > 1.0001) & valid).any():
            raise ValueError("Head probability mass > 1.0001; check duplicate IDs or renormalization.")

        rho = (1.0 - q_mass).clamp_min(eps) / (1.0 - p_mass).clamp_min(eps)
        if tis_cap is None:
            residual = q_head - rho.unsqueeze(-1) * p_head
        else:
            # Division-free form: alpha = min(rho * C, 1), q_v * w_v = min(p_v, C * q_v)
            alpha = (rho * tis_cap).clamp_max(1.0)
            qw = torch.minimum(p_head, tis_cap * q_head)
            residual = qw - alpha.unsqueeze(-1) * p_head
        residual = residual.masked_fill(~valid.unsqueeze(-1), 0.0)

    # 3. L = -A * (sg[w_y] * log p(y) - sum_{v in H} sg[residual_v] * log p(v))
    correction = (residual * hp).sum(dim=-1)
    per_token_loss = (-adv * weight * lp + adv * correction).masked_fill(~valid, 0.0)

    metrics["sc/sampler_head_mass"] = (q_mass.masked_fill(~valid, 0.0).sum() / valid_tokens).item()
    metrics["sc/train_head_mass"] = (p_mass.masked_fill(~valid, 0.0).sum() / valid_tokens).item()
    metrics["sc/correction_abs_mean"] = (
        correction.detach().abs().masked_fill(~valid, 0.0).sum() / valid_tokens
    ).item()
    return per_token_loss, metrics


def mc_score_centering_loss(
    sampled_logits: torch.Tensor,   # [B, T] raw logit of sampled token (requires_grad)
    shadow_logits: torch.Tensor,    # [B, T, M] raw logits of M independent shadow samples (requires_grad)
    advantages: torch.Tensor,       # [B, T]
    response_mask: torch.Tensor,    # [B, T]
    logp: torch.Tensor | None = None,
    logq: torch.Tensor | None = None,
    kl_coeff: float = 0.01,
    kl_estimator: Literal["k1", "k3"] = "k1",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Independent shadow-sample MC-M Score Centering + optional unweighted Sampler-Learner forward KL."""
    if kl_coeff < 0.0:
        raise ValueError(f"kl_coeff must be >= 0, got {kl_coeff}")

    valid = response_mask > 0
    dtype = torch.float64 if sampled_logits.dtype == torch.float64 else torch.float32
    adv = advantages.detach().to(dtype).masked_fill(~valid, 0.0)
    z_y = sampled_logits.to(dtype).masked_fill(~valid, 0.0)
    z_b_mean = shadow_logits.to(dtype).mean(dim=-1).masked_fill(~valid, 0.0)

    # Log partition function log Z(z_t) cancels exactly in (z_y - mean(z_b))
    total_loss = -adv * (z_y - z_b_mean)
    valid_tokens = valid.float().sum().clamp_min(1.0)
    metrics: dict[str, float] = {
        "sc/mc_logit_gap_abs_mean": (
            (z_y - z_b_mean).detach().abs().masked_fill(~valid, 0.0).sum() / valid_tokens
        ).item(),
    }

    if kl_coeff > 0.0:
        if logp is None or logq is None:
            raise ValueError("logp and logq are required when kl_coeff > 0.")
        lp = logp.to(dtype).masked_fill(~valid, 0.0)
        lq = logq.detach().to(dtype).masked_fill(~valid, 0.0)
        log_r = (lp - lq).clamp(-20.0, 20.0)
        if kl_estimator == "k1":
            kl_term = -log_r
        elif kl_estimator == "k3":
            kl_term = torch.expm1(log_r) - log_r
        else:
            raise ValueError(f"Unsupported kl_estimator: {kl_estimator!r}")
        total_loss = total_loss + kl_coeff * kl_term
        metrics["kl/sampler_learner"] = (
            kl_term.detach().masked_fill(~valid, 0.0).sum() / valid_tokens
        ).item()

    return total_loss.masked_fill(~valid, 0.0), metrics


class VocabParallelTopKLogProbs(torch.autograd.Function):
    """Chunked VocabParallel sparse log-prob op (3 all-reduces forward, 0 backward)."""

    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,          # [N, V_local]
        token_ids: torch.Tensor,       # [N, K] global token IDs
        chunk_size: int = 4096,
        tp_group: dist.ProcessGroup | None = None,
    ) -> torch.Tensor:
        n, vocab_local = logits.shape
        world = dist.get_world_size(tp_group) if tp_group is not None else 1
        rank = dist.get_rank(tp_group) if tp_group is not None else 0
        vocab_start = rank * vocab_local
        chunk_size = chunk_size if chunk_size > 0 else max(n, 1)

        ids = token_ids.long()
        if ((ids < 0) | (ids >= vocab_local * world)).any():
            raise ValueError("Token ID outside global vocabulary range.")

        out = torch.empty(ids.shape, device=logits.device, dtype=torch.float32)
        maxima = torch.empty((n, 1), device=logits.device, dtype=torch.float32)
        denoms = torch.empty((n, 1), device=logits.device, dtype=torch.float32)

        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            work = logits[start:end].to(dtype=torch.float32, copy=True)
            row_max = work.max(dim=-1, keepdim=True).values
            if world > 1:
                dist.all_reduce(row_max, op=dist.ReduceOp.MAX, group=tp_group)

            local_ids = ids[start:end] - vocab_start
            owned = (local_ids >= 0) & (local_ids < vocab_local)
            safe_ids = local_ids.clamp(0, vocab_local - 1)
            gathered = work.gather(-1, safe_ids).masked_fill(~owned, 0.0)
            if world > 1:
                dist.all_reduce(gathered, op=dist.ReduceOp.SUM, group=tp_group)

            work.sub_(row_max).exp_()
            denom = work.sum(dim=-1, keepdim=True)
            if world > 1:
                dist.all_reduce(denom, op=dist.ReduceOp.SUM, group=tp_group)

            out[start:end] = (gathered - row_max) - denom.log()
            maxima[start:end] = row_max
            denoms[start:end] = denom
            del work

        ctx.save_for_backward(logits, ids, maxima, denoms)
        ctx.chunk_size = chunk_size
        ctx.vocab_start = vocab_start
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        logits, ids, maxima, denoms = ctx.saved_tensors
        n, vocab_local = logits.shape
        grad_logits = torch.empty_like(logits)

        for start in range(0, n, ctx.chunk_size):
            end = min(start + ctx.chunk_size, n)
            work = logits[start:end].to(dtype=torch.float32, copy=True)
            work.sub_(maxima[start:end]).exp_().div_(denoms[start:end])

            g = grad_output[start:end].float()
            work.mul_(-g.sum(dim=-1, keepdim=True))
            local_ids = ids[start:end] - ctx.vocab_start
            owned = (local_ids >= 0) & (local_ids < vocab_local)
            safe_ids = local_ids.clamp(0, vocab_local - 1)
            work.scatter_add_(-1, safe_ids, g.masked_fill(~owned, 0.0))
            grad_logits[start:end] = work.to(logits.dtype)
            del work

        return grad_logits, None, None, None
```

### 6.2 Offline Verification of Numerical Invariants (CPU-Only / Pure NumPy)

The standalone script below builds a controlled mismatched distribution $q \neq p_\theta$. It verifies four mathematical invariants without PyTorch or a GPU:

1. Under constant positive ($A \equiv +1.0$) and negative ($A \equiv -3.0$) rewards, standard policy gradients show large Mean-Score Drift (`> 0.1`). Exact Score Centering and SC + TIS drive expected drift to zero (`< 1e-12`).
2. Top-$k$ + Tail gradient error decreases monotonically with $k$ and reaches zero at $k = V$. It beats naive tail-dropping truncation at every $k < V$.
3. Central finite differences match analytic backprop elementwise. The backward gradient of $\mathcal{L}^{\mathrm{WSC\text{-}top}k}$ equals $A\big(w(r_{y_t}) s_{y_t} - \sum_{v \in H}(q_v w_v - \alpha p_v) s_v\big)$.
4. Simulating `TP = 4` sharding with 3-AR forward and 0-AR backward matches the single-rank full-vocabulary reference exactly.

<details><summary>Expand full NumPy numerical verification script (runnable directly via python3 verify_score_centering.py)</summary>

```python title="verify_score_centering.py"
from __future__ import annotations

import numpy as np


def log_softmax(z: np.ndarray) -> np.ndarray:
    m = np.max(z, axis=-1, keepdims=True)
    shifted = z - m
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def wsc_topk_loss_and_grad(
    z_train: np.ndarray,
    logq_all: np.ndarray,
    y_idx: int,
    head_ids: np.ndarray,
    advantage: float,
    tis_cap: float | None = None,
    eps: float = 1e-6,
    with_tail_model: bool = True,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return (scalar loss, exact backprop gradient w.r.t. z_train, direct analytic score gradient)."""
    logp_all = log_softmax(z_train)
    p_all = np.exp(logp_all)
    q_all = np.exp(logq_all)

    # Detached weight and residual coefficients (treated strictly as constants)
    if tis_cap is None:
        w_y = 1.0
    else:
        w_y = float(np.exp(min(logp_all[y_idx] - logq_all[y_idx], np.log(tis_cap))))

    p_head = p_all[head_ids]
    q_head = q_all[head_ids]
    if with_tail_model:
        rho = max(1.0 - float(q_head.sum()), eps) / max(1.0 - float(p_head.sum()), eps)
        if tis_cap is None:
            residual = q_head - rho * p_head
        else:
            alpha = min(rho * tis_cap, 1.0)
            residual = np.minimum(p_head, tis_cap * q_head) - alpha * p_head
    else:
        # Control baseline: naive truncation dropping the tail (breaks zero-mean identity)
        if tis_cap is None:
            residual = q_head
        else:
            residual = np.minimum(p_head, tis_cap * q_head)

    # 1. Stop-gradient scalar loss L = -A * (w_y * log p(y) - sum_{v in H} residual_v * log p(v))
    correction = float(np.sum(residual * logp_all[head_ids]))
    loss = -advantage * (w_y * float(logp_all[y_idx]) - correction)

    # 2. Backprop dL/dz through scalar loss (using d(log p_v)/dz = e_v - p)
    #    dL/d(logp_v) is -A * w_y at y_idx and adds +A * residual on head_ids
    d_logp = np.zeros_like(z_train)
    d_logp[y_idx] += -advantage * w_y
    np.add.at(d_logp, head_ids, advantage * residual)
    grad_from_loss = d_logp - float(np.sum(d_logp)) * p_all

    # 3. Compute descent direction directly from analytic score formula:
    #    -A * (w_y * s_y - sum_{v in H} residual_v * s_v)
    eye = np.eye(z_train.shape[0], dtype=np.float64)
    scores = eye - p_all[None, :]  # scores[v] = d(log p_v)/dz
    analytic_ascent = advantage * (w_y * scores[y_idx] - np.sum(residual[:, None] * scores[head_ids], axis=0))
    grad_analytic = -analytic_ascent

    return loss, grad_from_loss, grad_analytic


def verify_all() -> None:
    rng = np.random.default_rng(2026)
    V = 64
    z_train = rng.normal(0.0, 1.5, size=V)
    # Simulate severe quantization or stale-policy shift: q != p_theta
    z_samp = z_train + rng.normal(0.0, 0.8, size=V)
    logq_all = log_softmax(z_samp)
    q_all = np.exp(logq_all)
    all_ids = np.arange(V)

    # --- Check 1: Under constant positive/negative rewards, standard PG drifts while exact SC & SC+TIS hit 0 ---
    for adv in (+1.0, -3.0):
        # Standard PG (no centering)
        p_all = np.exp(log_softmax(z_train))
        pg_expected_grad = np.zeros(V)
        for y in range(V):
            e_y = np.zeros(V)
            e_y[y] = 1.0
            pg_expected_grad += q_all[y] * (-adv * (e_y - p_all))
        pg_drift = float(np.max(np.abs(pg_expected_grad)))
        assert pg_drift > 0.05, f"Expected non-zero PG drift, got {pg_drift}"

        for tis_cap in (None, 2.0):
            sc_expected_grad = np.zeros(V)
            for y in range(V):
                _, g_loss, g_analytic = wsc_topk_loss_and_grad(
                    z_train, logq_all, y, all_ids, advantage=adv, tis_cap=tis_cap
                )
                assert np.max(np.abs(g_loss - g_analytic)) < 1e-13
                sc_expected_grad += q_all[y] * g_loss
            sc_drift = float(np.max(np.abs(sc_expected_grad)))
            assert sc_drift < 1e-12, f"Expected zero SC drift (cap={tis_cap}), got {sc_drift}"

    # --- Check 2: Top-k + Tail error converges monotonically with k and beats naive tail-dropping ---
    sorted_ids = np.argsort(-q_all)
    tail_errors: list[float] = []
    for k in (4, 16, 32, V):
        head = sorted_ids[:k]
        exp_grad_tail = np.zeros(V)
        exp_grad_naive = np.zeros(V)
        for y in range(V):
            _, g_t, _ = wsc_topk_loss_and_grad(z_train, logq_all, y, head, advantage=1.0, tis_cap=2.0, with_tail_model=True)
            _, g_n, _ = wsc_topk_loss_and_grad(z_train, logq_all, y, head, advantage=1.0, tis_cap=2.0, with_tail_model=False)
            exp_grad_tail += q_all[y] * g_t
            exp_grad_naive += q_all[y] * g_n
        err_tail = float(np.linalg.norm(exp_grad_tail))
        err_naive = float(np.linalg.norm(exp_grad_naive))
        tail_errors.append(err_tail)
        if k < V:
            assert err_tail < err_naive, f"Tail model should beat naive truncation at k={k}"
    assert all(tail_errors[i] >= tail_errors[i + 1] - 1e-12 for i in range(len(tail_errors) - 1))
    assert tail_errors[-1] < 1e-12

    # --- Check 3: Central finite differences validate backprop gradient of stop-gradient scalar loss ---
    head_k = sorted_ids[:16]
    y_test = int(sorted_ids[20])  # Intentionally pick a tail token outside top-k
    _, g_loss, g_analytic = wsc_topk_loss_and_grad(
        z_train, logq_all, y_test, head_k, advantage=-1.5, tis_cap=2.0
    )
    assert np.max(np.abs(g_loss - g_analytic)) < 1e-13

    # Freeze detached coefficients and run finite differences on the scalar loss to verify autograd equivalence
    logp0 = log_softmax(z_train)
    p0 = np.exp(logp0)
    w_y_fixed = float(np.exp(min(logp0[y_test] - logq_all[y_test], np.log(2.0))))
    rho0 = max(1.0 - float(q_all[head_k].sum()), 1e-6) / max(1.0 - float(p0[head_k].sum()), 1e-6)
    alpha0 = min(rho0 * 2.0, 1.0)
    res_fixed = np.minimum(p0[head_k], 2.0 * q_all[head_k]) - alpha0 * p0[head_k]

    def frozen_loss(z: np.ndarray) -> float:
        lp = log_softmax(z)
        return -(-1.5) * (w_y_fixed * float(lp[y_test]) - float(np.sum(res_fixed * lp[head_k])))

    h_step = 1e-6
    g_fd = np.zeros(V)
    for i in range(V):
        e = np.zeros(V)
        e[i] = h_step
        g_fd[i] = (frozen_loss(z_train + e) - frozen_loss(z_train - e)) / (2.0 * h_step)
    assert np.max(np.abs(g_fd - g_loss)) < 1e-8

    # --- Check 4: Simulate TP=4 vocab-sharded 3-AR forward + 0-AR backward vs single-rank reference ---
    tp = 4
    v_local = V // tp
    shards = [z_train[r * v_local : (r + 1) * v_local] for r in range(tp)]
    # 3-AR forward: global max, gathered head logits, global denom
    global_max = max(float(np.max(s)) for s in shards)
    gathered = np.zeros(len(head_k), dtype=np.float64)
    denom = 0.0
    for r, s in enumerate(shards):
        local_ids = head_k - r * v_local
        owned = (local_ids >= 0) & (local_ids < v_local)
        safe = np.clip(local_ids, 0, v_local - 1)
        gathered += np.where(owned, s[safe], 0.0)
        denom += float(np.sum(np.exp(s - global_max)))
    tp_head_logp = (gathered - global_max) - np.log(denom)
    assert np.max(np.abs(tp_head_logp - logp0[head_k])) < 1e-13

    # 0-AR backward
    grad_out = rng.normal(0.0, 1.0, size=len(head_k))
    grad_shards = []
    for r, s in enumerate(shards):
        p_local = np.exp(s - global_max) / denom
        g_local = -p_local * float(np.sum(grad_out))
        local_ids = head_k - r * v_local
        owned = (local_ids >= 0) & (local_ids < v_local)
        np.add.at(g_local, local_ids[owned], grad_out[owned])
        grad_shards.append(g_local)
    tp_grad = np.concatenate(grad_shards)
    ref_d_logp = np.zeros(V)
    np.add.at(ref_d_logp, head_k, grad_out)
    ref_grad = ref_d_logp - float(np.sum(ref_d_logp)) * p0
    assert np.max(np.abs(tp_grad - ref_grad)) < 1e-13

    print(
        "PASS: zero-drift (<1e-12), top-k monotonic convergence "
        f"{[round(x, 6) for x in tail_errors]}, FD/analytic match, and TP=4 equivalence verified."
    )


if __name__ == "__main__":
    verify_all()
```

</details>

## References

1. Martin Marek, Max Ryabinin. **[Score Centering Stabilizes Off-policy Reinforcement Learning](https://arxiv.org/abs/2609.20807)**. arXiv:2609.20807, 2026. — Identifies the Mean-Score Drift feedback mechanism under train-inference mismatch and introduces additive Score Centering, Top-$k$ + Tail rescaling, and orthogonal composition with TIS / MIS.
2. Martin Marek. **[martin-marek/score-centering](https://github.com/martin-marek/score-centering)** (commit `fdca22b`). GitHub, 2026. — Official JAX reference implementation featuring log-space `log_mass` in `losses.py`, sequence-chunked recomputation, and distributed ring-buffer top-$k$ collection in `models/topk.py`.
3. Hao Bai, Chenlu Ye, Xuanchang Zhang, Aviral Kumar, Tong Zhang. **[Regularized Score Centering](https://arxiv.org/abs/2611.21791)**. arXiv:2611.21791, 2026. — Adds reverse KL regularization on top of Score Centering (RSC) to eliminate linear horizon scaling of convergence rounds, validated with independent shadow-sample Monte Carlo estimation on long-horizon agent and async SWE benchmarks.
4. Thinking Machines Lab. **[StableReinforce (Alpha) — Tinker Documentation](https://tinker-docs.thinkingmachines.ai/tinker/losses/stable-reinforce/)**. Tinker SDK Docs, 2026. — Documents `loss_fn="stable_reinforce"`, `record_stability_info=True` sampling provenance, and reference-free Sampler–Learner forward KL regularization (`k1` / `k3` estimators).
5. verl Contributors. **[verl-project/verl: Score Centering for Bypass-Mode RL](https://github.com/verl-project/verl/pull/8010)** (PR `#8010` / `verl/trainer/ppo/score_centering.py`, commit `6e278ed7f1`). GitHub, 2026. — Open-source distributed implementation covering chunked Vocab-Parallel sparse log-probs, automatic vLLM/SGLang truncated-sampling support alignment, and TIS / IcePop / PPO-Clip combinations.
6. THUDM. **[THUDM/slime: Support Score Centering](https://github.com/THUDM/slime/pull/2405)** (PR `#2405`). GitHub, 2026. — Score Centering integration for the Megatron-LM + SGLang stack.
7. Prime Intellect. **[PrimeIntellect-ai/prime-rl: Bounded Sampling Replay with IcePop Score Centering](https://github.com/PrimeIntellect-ai/prime-rl/pull/4176)** (PR `#4176`). GitHub, 2026. — Truncated sampling mask replay paired with IcePop Score Centering for large-scale asynchronous MoE RL.
8. Guangming Sheng, Chi Zhang, Zilingfeng Ye, et al. **[HybridFlow: A Flexible and Efficient RLHF Framework](https://arxiv.org/abs/2409.19256)**. EuroSys 2025 / arXiv:2409.19256, 2024. — Distributed RL architecture baseline for `verl`, defining the Bypass and Decoupled off-policy correction framework.
