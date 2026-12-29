---
title: "GRPO Algorithm Mechanics and Implementation: Critic-Free Advantage Estimation and k3 KL Constraints"
subtitle: "Group-relative advantage statistics, asymmetric clipping bounds, Schulman k3 KL derivation, and structural biases in the original objective"
keywords: ["GRPO", "PPO", "Policy Gradient", "KL Divergence"]
summary: "GRPO replaces PPO's Critic network with group-sampled baselines under the same prompt and moves the KL penalty from the reward into the loss function. This article derives the GRPO objective, group-advantage statistical boundaries, asymmetric clip behavior, the value-vs-gradient split in Schulman's k3 KL estimator, and an FP32-safe PyTorch implementation."
sourceUpdated: "2026-12-29"
---

In RL post-training for LLMs, classic RLHF-PPO hits two coupled bottlenecks: **doubled model and optimizer memory**, and **value-estimation bias under sparse terminal rewards**. Math reasoning and code generation provide feedback only at the end of a sequence (outcome reward). Keeping a per-token Critic at the same scale as the Actor increases memory and compute cost, while early baseline errors and GAE bootstrapping bias distort policy updates.

**GRPO (Group Relative Policy Optimization)**, introduced in DeepSeekMath, drops the standalone Critic. For each prompt, it samples $G$ trajectories in parallel, builds a baseline from their group-relative rewards, and moves the KL penalty from the reward into the policy loss. This article derives GRPO's mechanics, statistical boundaries, and single-step tensor implementation.

## 1. From PPO to GRPO: What Dropping the Critic Saves

Comparing classic RLHF-PPO against original GRPO shows two structural changes. First, group-level normalization replaces the Value Model and GAE path. Second, log-probabilities from the frozen Reference Model leave the per-token reward and enter the Actor loss directly as a KL regularizer.

![Architecture comparison between PPO and GRPO: critic-free design, group-normalized advantage, and loss-side KL constraint](./assets/grpo-vs-ppo-architecture.svg)

Engineers often describe GRPO's memory gain as "cutting memory in half." Strictly speaking, that applies to **unsharded static memory of trainable models**, excluding forward activations, KV cache, frozen models, and weight-sync peaks. Under mixed precision (BF16 weights and gradients, FP32 master weights, Adam first/second moments, or $18N$ bytes if gradients stay in FP32), one trainable $N$-parameter model takes roughly **$16N$ bytes** ($2N + 2N + 4N + 8N$). A frozen model in BF16 inference occupies only ~$2N$ bytes:

| Dimension | Typical RLHF-PPO Setup | Original GRPO Setup |
| :--- | :--- | :--- |
| Trainable static state (unsharded) | Actor + same-sized Critic, ~$32N$ bytes | Actor only, ~$16N$ bytes |
| Advantage & baseline construction | Per-token $V_\phi(q, o_{<t})$ with GAE($\gamma, \lambda$) | Group-normalized rewards over $G$ rollouts for the same prompt |
| KL constraint placement | Folded into per-token reward $r_t = R_{\text{eos}}\mathbf{1}[t=T] - \beta \log \frac{\pi_\theta}{\pi_{\text{ref}}}$ before GAE | Subtracted as $-\beta\widehat{D}_{\text{KL}}$ in maximized objective $\mathcal{J}$ (added as $+\beta\widehat{D}_{\text{KL}}$ in minimized loss $\mathcal{L}=-\mathcal{J}$) |
| Primary compute trade-off | Usually 1 trajectory per prompt, updates both Actor and Critic | Samples $G$ trajectories per prompt, rollout generation dominates wall time under long chain-of-thought |

Dropping the Critic removes roughly half of trainable static parameter and optimizer memory, plus all Critic forward and backward compute. When a rule-based verifier (such as math answer checks or unit tests) replaces a neural Reward Model, one frozen model drops out as well.

In exchange, GRPO samples $G$ trajectories per prompt during rollout (commonly $G \in [8, 64]$). With prefix caching enabled in vLLM or SGLang, all $G$ trajectories share prompt-prefill KV cache whenever the weight version matches, the prompt prefix is identical, and the cache hits. The $G$ decode branches still run independently, and new weight versions typically require redoing prefill. This trades manageable inference overhead for lower training memory and a simpler stack.

> [!IMPORTANT] Engineering Significance of Moving KL to the Loss
> Both standard RLHF-PPO and original DeepSeekMath GRPO apply **both** probability-ratio clipping and a KL penalty relative to $\pi_{\text{ref}}$. The difference is where KL enters. Folding signed per-token log-ratio penalties into PPO rewards $r_t$ before GAE shifts the return distribution the Value Model must fit. Moving KL into the loss keeps rewards purely about task outcomes and stops KL noise from distorting group advantage normalization.

## 2. The GRPO Objective and Tensor Dataflow

For a query $q \sim P(Q)$, GRPO samples $G$ trajectories $\{o_1, \dots, o_G\}$ from behavior policy $\pi_{\theta_{\text{old}}}$ and maximizes $\mathcal{J}_{\text{GRPO}}(\theta)$ (minimizing $\mathcal{L}_{\text{GRPO}}(\theta) = -\mathcal{J}_{\text{GRPO}}(\theta)$ via gradient descent):

$$
\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}_{q \sim P(Q),\, \{o_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}(\cdot \mid q)} \left[ \frac{1}{G} \sum_{i=1}^{G} \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \left( \min\left( r_{i,t}(\theta)\hat{A}_{i,t},\; \operatorname{clip}\big(r_{i,t}(\theta), 1-\varepsilon, 1+\varepsilon\big)\hat{A}_{i,t} \right) - \beta \widehat{D}_{i,t} \right) \right]
$$

To prevent symbol collisions between rewards and probability ratios, this article fixes six symbols:

- $R_i$ denotes the scalar task reward for trajectory $i$.
- $r_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}$ denotes the per-token importance sampling ratio at token $t$ of trajectory $i$.
- $\hat{A}_{i,t}$ denotes the group-relative advantage at token $t$ of trajectory $i$ (under outcome supervision, $\hat{A}_{i,t} = \hat{A}_i$ across the whole response).
- $\varepsilon$ denotes the trust-region clip threshold (commonly $0.2$).
- $\beta$ denotes the KL regularization coefficient.
- $\widehat{D}_{i,t}$ denotes the per-token Schulman k3 KL sample estimate between $\pi_\theta$ and reference policy $\pi_{\text{ref}}$.

Mapping this objective onto a single-step training tensor graph (batch size $B$, group size $G$, max completion length $T$) gives the data dependencies below:

![Tensor dataflow and objective computation graph for a single GRPO training step](./assets/grpo-objective-dataflow.svg)

Two implementation details require attention.

First is aligning `old_logprobs` semantics. Multi-step updates need $\log \pi_{\theta_{\text{old}}}$, which can come directly from the rollout engine or from a trainer forward pass on the old weights. Trainer recomputation is valid only if weight versions, sampling temperature, and `top-p` / `top-k` truncation match rollout and numerical mismatch stays bounded. Frameworks such as verl also separate rollout logprobs, proximal old logprobs, and current logprobs under async or mismatched runs.

Second is masking and reduction granularity. The trainer computes $\mathcal{J}_{\text{clip}}$ and $\widehat{D}_{\text{KL}}(k_3)$ per token over `[B, G, T]`, then applies `response_mask` to zero out prompt and padding positions. Original GRPO averages per response via $\frac{1}{|o_i|}$, whereas DAPO averages globally over all valid tokens.

## 3. Group-Relative Advantage: Why Raw Rewards Fail and Where the Statistical Boundaries Lie

### 3.1 The Role of a Baseline and the Self-Inclusive Mean Subtlety

Plugging uncentered raw rewards $R_i$ directly into REINFORCE, $\nabla_\theta \mathcal{J}(\theta) = \mathbb{E}_{o \sim \pi_\theta}\big[R(q, o)\,\nabla_\theta \log \pi_\theta(o \mid q)\big]$, is unbiased in expectation, yet causes two failures in LLM training. First, when every reward in a batch is positive (for example, Reward Model outputs in $[0.4, 0.9]$), every unclipped trajectory gets a positive weight. Weaker samples receive no direct negative pressure, hurting gradient signal-to-noise ratio under shared parameters and softmax normalization. Second, differing reward means and scales across prompts inflate gradient variance.

By the policy gradient theorem, subtracting any baseline $b(q)$ that **depends only on prompt $q$ and is conditionally independent of trajectory $o_i$** keeps the expected gradient strictly unbiased:

$$
\mathbb{E}_{o \sim \pi_\theta(\cdot \mid q)} \big[ b(q)\,\nabla_\theta \log \pi_\theta(o \mid q) \big] = b(q) \sum_o \pi_\theta(o \mid q) \frac{\nabla_\theta \pi_\theta(o \mid q)}{\pi_\theta(o \mid q)} = b(q)\,\nabla_\theta \underbrace{\sum_o \pi_\theta(o \mid q)}_{= 1} = 0
$$

One statistical detail is often missed: GRPO's group mean $\bar{R}_q = \frac{1}{G}\sum_{j=1}^G R_j$ **includes trajectory $i$'s own reward $R_i$**. It is not independent of $o_i$ and cannot directly invoke the identity above. Factoring out the self term gives the exact relation:

$$
R_i - \bar{R}_q = R_i - \frac{1}{G}\sum_{j=1}^{G} R_j = \frac{G-1}{G}\left(R_i - \bar{R}_{-i}\right), \qquad \bar{R}_{-i} = \frac{1}{G-1}\sum_{j \ne i} R_j
$$

When $G > 1$ and the $G$ trajectories are drawn i.i.d., the leave-one-out mean $\bar{R}_{-i}$ (**RLOO**, REINFORCE Leave-One-Out) is strictly independent of $o_i$ and satisfies the unbiased-baseline theorem. Thus, in **on-policy REINFORCE without std division or length normalization**, subtracting $\bar{R}_q$ scales the expected reward gradient by exactly $\frac{G-1}{G}$ without changing direction. Once GRPO divides by sample-dependent $\sigma_q$, averages per sequence by $\frac{1}{|o_i|}$, and adds clipping, it stops being an unbiased estimator of the expected-reward gradient. It acts instead as a practical surrogate tuned for lower variance and stable scaling.

### 3.2 Group Normalization and Supervision Granularity

Under outcome supervision (DeepSeekMath §4.1.2), GRPO standardizes rewards within each group and broadcasts that scalar to every valid response token:

$$
\hat{A}_{i,t} = \hat{A}_i = \frac{R_i - \bar{R}_q}{\sigma_q + \delta}, \qquad \bar{R}_q = \frac{1}{G}\sum_{j=1}^G R_j,\quad \sigma_q = \sqrt{\frac{1}{G}\sum_{j=1}^G (R_j - \bar{R}_q)^2}
$$

Here $\delta$ prevents division by zero (for example, `1e-8`). Under process supervision with a process reward model (DeepSeekMath §4.1.3), the trainer pools step-level rewards across all trajectories in the group and normalizes them by their joint mean and std. Token $t$'s advantage $\hat{A}_{i,t}$ is then the sum of normalized rewards from all steps ending at $\text{index}(j) \ge t$.

Consider binary verifiable rewards (`1` correct, `0` wrong) with $G=4$. If 1 trajectory passes and 3 fail, $\bar{R}_q = 0.25$ and population std $\sigma_q \approx 0.433$. The passing trajectory gets $\hat{A} \approx +1.73$, and each failed trajectory gets $\hat{A} \approx -0.58$. Group advantages sum to $0$, and each trajectory multiplies its own score vector $\nabla_\theta \log \pi_\theta$ to form the parameter update.

> [!WARNING] Zero-Std Degeneracy
> When a prompt is too hard (all $G$ wrong) or too easy (all $G$ right), every sample has $R_i - \bar{R}_q = 0$ and all surrogate advantages $\hat{A}_i$ vanish. Task gradients drop to zero after paying full rollout and forward costs, though the KL term still produces gradients when $\beta > 0$. As accuracy climbs on verifiable reasoning tasks, all-correct groups shrink the effective task-gradient batch size. **DAPO** uses Dynamic Sampling to drop groups with accuracy $0$ or $1$ and maintain gradient density (for continuous rewards, filter by reward spread rather than binary accuracy).

## 4. Importance Sampling and Asymmetric Clipping: Prerequisites and Failure Modes

### 4.1 Why Importance Sampling Is Needed

Rollout generation is expensive in LLM RL. Trainers collect one batch under $\pi_{\theta_{\text{old}}}$, then split it into mini-batches for multiple gradient updates ($K$ epochs, often multiple optimizer steps per epoch). The equality $\pi_\theta = \pi_{\theta_{\text{old}}}$ holds only before the first update (assuming exact train-inference consistency). From the second step onward, parameters have changed while samples still come from $\pi_{\theta_{\text{old}}}$.

Under support coverage $\pi_\theta \ll \pi_{\theta_{\text{old}}}$, trajectory-level importance sampling corrects the distribution shift without bias:

$$
\mathbb{E}_{o \sim \pi_\theta(\cdot \mid q)}[f(o)] = \mathbb{E}_{o \sim \pi_{\theta_{\text{old}}}(\cdot \mid q)}\!\left[ \frac{\pi_\theta(o \mid q)}{\pi_{\theta_{\text{old}}}(o \mid q)}\, f(o) \right]
$$

For autoregressive sequences, the trajectory ratio is the product $\prod_{t=1}^{|o_i|} \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}$, whose variance can grow exponentially with length. PPO and GRPO instead apply a **per-token surrogate ratio** $r_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}$ over old prefixes. Under fixed advantages and an unclipped local objective, its first-order gradient at $\theta = \theta_{\text{old}}$ matches the on-policy surrogate while avoiding product variance explosion. Later work like **GSPO** explores sequence-level geometric-mean ratios to curb token-level variance on MoE models.

### 4.2 Ratio Direction and Off-Policy Breakdown

By definition, $r_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}$. When $r_{i,t} > 1$, the current policy $\pi_\theta$ assigns higher probability to that token given the prefix than the sampling policy did. When $r_{i,t} < 1$, $\pi_\theta$ assigns lower probability than the sampling policy did.

Once $\pi_\theta$ drifts far from $\pi_{\theta_{\text{old}}}$, finite-sample importance weighting degrades quickly even when absolute continuity holds. Two effects drive this failure.

First, weight variance grows with chi-squared divergence. The weight variance equals $\operatorname{Var}_{\pi_{\text{old}}}(r) = \mathbb{E}_{\pi_{\text{old}}}[r^2] - 1 = D_{\chi^2}(\pi_\theta \| \pi_{\theta_{\text{old}}})$ (full gradient variance further couples advantages and score vectors). If a token rises from $\pi_{\theta_{\text{old}}} = 0.01$ to $\pi_\theta = 0.80$, its ratio hits $80$, letting a few outliers dominate the batch gradient. Note that $r_{i,t} \approx 1$ on one sampled token does not imply the two policies agree across the vocabulary.

Second, support coverage fails. High-reward regions rarely sampled by $\pi_{\theta_{\text{old}}}$ provide little learning signal from stale data.

### 4.3 Behavior of the Asymmetric Pessimistic Lower-Bound Clip ($\min$)

GRPO uses PPO's pessimistic lower-bound surrogate $\tilde{J}_{i,t} = \min\big(r_{i,t}\hat{A}_i,\; \operatorname{clip}(r_{i,t}, 1-\varepsilon, 1+\varepsilon)\hat{A}_i\big)$. **The $\min$ operator does not clip $r_{i,t}$ symmetrically on both sides. It applies a one-sided asymmetric clip whose active boundary flips with the sign of $\hat{A}_i$**:

| Advantage Sign | Ratio Region | Active Branch | $\frac{\partial \tilde{J}_{i,t}}{\partial r_{i,t}}$ (unweighted per-token surrogate) | Optimization Meaning |
| :--- | :--- | :--- | :--- | :--- |
| $\hat{A}_i > 0$ (positive) | $r_{i,t} > 1 + \varepsilon$ | Clipped $(1+\varepsilon)\hat{A}_i$ | **$0$ (cut off)** | Probability already rose past threshold, stop pushing higher |
| $\hat{A}_i > 0$ (positive) | $r_{i,t} < 1 - \varepsilon$ | Unclipped $r_{i,t}\hat{A}_i$ | **$\hat{A}_i > 0$ (active)** | Good token probability dropped, keep gradient to pull it back up |
| $\hat{A}_i < 0$ (negative) | $r_{i,t} < 1 - \varepsilon$ | Clipped $(1-\varepsilon)\hat{A}_i$ | **$0$ (cut off)** | Probability already fell past threshold, stop pushing lower |
| $\hat{A}_i < 0$ (negative) | $r_{i,t} > 1 + \varepsilon$ | Unclipped $r_{i,t}\hat{A}_i$ | **$\hat{A}_i < 0$ (active)** | Bad token probability rose, keep gradient to push it back down |

Be explicit about what clipping **does not guarantee**. It removes the incentive to move further in the advantage direction, yet **places no hard cap on gradient step size**. For example, when $\hat{A}_i < 0$ and $r_{i,t} > 1+\varepsilon$, the unclipped branch stays active with $\frac{\partial \tilde{J}_{i,t}}{\partial \log \pi_\theta} = r_{i,t}\hat{A}_i$, which can still be large. Clipping also neither constrains unsampled actions nor implies a global KL bound.

During multi-step updates, large drift pushes many tokens into the zero-gradient region or creates outlier gradients. Beyond capping `ppo_epochs` and async staleness, teams can monitor **approximate KL between $\pi_\theta$ and $\pi_{\theta_{\text{old}}}$ or upper quantiles of $r_{i,t}$** and stop the mini-epoch early above a threshold. This short-horizon check is separate from long-horizon regularization against $\pi_{\text{ref}}$.

## 5. Schulman's k3 KL Estimator: Value, Gradient, and Ratio Orientation

First, keep the two anchor policies distinct. $\pi_{\theta_{\text{old}}}$ is the short-term behavior policy that generated the rollout batch, defines $r_{i,t}$, and is constrained by clipping and update step counts. $\pi_{\text{ref}}$ is the long-term reference policy initialized from SFT or base weights and frozen within an update round to limit drift from the base language distribution. Outer loops in DeepSeekMath Algorithm 1 and DeepSeek-R1-Zero refresh $\pi_{\text{ref}}$ periodically.

GRPO adopts John Schulman's **k3 estimator** for per-token KL regularization (DeepSeekMath Eq. 4):

$$
\widehat{D}_{i,t} = u_{i,t} - \log u_{i,t} - 1, \qquad u_{i,t} = \frac{\pi_{\text{ref}}(o_{i,t} \mid q, o_{i,<t})}{\pi_\theta(o_{i,t} \mid q, o_{i,<t})} = \exp\big(\log \pi_{\text{ref}} - \log \pi_\theta\big)
$$

Analyzing k3 requires separating properties of the estimated value from properties of the gradient obtained by direct backpropagation.

#### Pointwise Non-Negativity and Variance Bounds

By convexity ($\log u \le u - 1$ for $u > 0$), $\widehat{D}_{i,t} \ge 0$ always holds, with equality iff $\pi_\theta(o_{i,t} \mid q, o_{i,<t}) = \pi_{\text{ref}}(o_{i,t} \mid q, o_{i,<t})$. When the two policies stay close ($u \approx 1$, where $\widehat{D}_{i,t} \approx \frac{1}{2}(\log u)^2$ versus naive $k_1 = \log\frac{\pi_\theta}{\pi_{\text{ref}}} = -\log u$), k3 typically exhibits lower value variance. However, on outlier tokens where $\pi_\theta \ll \pi_{\text{ref}}$ ($u \gg 1$), k3's heavy tail can exceed $k_1$'s variance, and lower value variance does not automatically mean lower gradient noise.

#### Unbiased Value Estimator for a Fixed Prefix

Given a fixed prefix, compatible support, no numerical clipping, and on-policy tokens $o_{i,t} \sim \pi_\theta(\cdot \mid q, o_{i,<t})$, we have $\mathbb{E}_{o_{i,t} \sim \pi_\theta}[u_{i,t}] = \sum_x \pi_\theta(x)\frac{\pi_{\text{ref}}(x)}{\pi_\theta(x)} = 1$. Taking the expectation yields:

$$
\mathbb{E}_{o_{i,t} \sim \pi_\theta}\!\left[\widehat{D}_{i,t}\right] = 1 - \mathbb{E}_{o_{i,t} \sim \pi_\theta}\!\left[\log\frac{\pi_{\text{ref}}}{\pi_\theta}\right] - 1 = \mathbb{E}_{o_{i,t} \sim \pi_\theta}\!\left[\log\frac{\pi_\theta}{\pi_{\text{ref}}}\right] = D_{\text{KL}}\big(\pi_\theta \| \pi_{\text{ref}}\big)
$$

#### Direct Backpropagation Gives the Reverse-KL Gradient

Treating sampled tokens as constants and differentiating with respect to $\theta$ gives $\nabla_\theta \widehat{D}_{i,t} = (1 - u_{i,t})\nabla_\theta \log \pi_\theta(o_{i,t} \mid q, o_{i,<t})$. Taking expectation under a fixed prefix and $o_{i,t} \sim \pi_\theta$ (using $\mathbb{E}_{\pi_\theta}[\nabla_\theta \log \pi_\theta] = 0$):

$$
\mathbb{E}_{o_{i,t} \sim \pi_\theta}\!\left[\nabla_\theta \widehat{D}_{i,t}\right] = -\mathbb{E}_{o_{i,t} \sim \pi_\theta}\!\left[\frac{\pi_{\text{ref}}}{\pi_\theta}\nabla_\theta \log \pi_\theta\right] = -\mathbb{E}_{o_{i,t} \sim \pi_{\text{ref}}}\!\left[\nabla_\theta \log \pi_\theta\right] = \nabla_\theta D_{\text{KL}}\big(\pi_{\text{ref}} \| \pi_\theta\big)
$$

Thus, **k3's expected value is $D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$, while direct backpropagation on fixed samples gives the expected gradient of $D_{\text{KL}}(\pi_{\text{ref}} \| \pi_\theta)$**. This omits the score-function term from differentiating the sampling distribution $\pi_\theta$. In full sequence objectives, length weighting and multi-step off-policy sampling add further deviation.

> [!WARNING] Real Consequences of Inverting the Ratio and Numerical Implementation Tips
> A common bug is writing k3 as $v - \log v - 1$ with $v = \frac{\pi_\theta}{\pi_{\text{ref}}}$. Its pointwise derivative $\nabla_\theta (v - \log v - 1) = (v - 1)\nabla_\theta \log \pi_\theta$ shares the **same sign** as $(1 - u)\nabla_\theta \log \pi_\theta$ whether $\pi_\theta > \pi_{\text{ref}}$ or $\pi_\theta < \pi_{\text{ref}}$, so it does not flip direction pointwise. The actual bug is that **both the expected objective and gradient weighting become distorted**. Under samples from $\pi_\theta$, the expectation no longer equals $D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$, and when $\pi_\theta \gg \pi_{\text{ref}}$ the penalty weight blows up linearly as $\pi_\theta/\pi_{\text{ref}}$ while shrinking in the opposite regime.
>
> In code, always write `log_u = ref_logprobs - cur_logprobs`, compute `torch.expm1(log_u) - log_u` in **FP32** to avoid cancellation near zero, and clamp extreme log-differences against overflow. Note that `exp(20)` overflows to `inf` in FP16, so KL and ratio math must not run in FP16.

In hyperparameter tuning, $\beta$ depends strongly on the task and reward structure. **DeepSeek-R1-Zero** used a very small $\beta = 0.001$ on verifiable reasoning tasks, while **DAPO** set $\beta = 0$ so long chain-of-thought exploration is not anchored to the initial SFT distribution. Under multi-mini-batch off-policy updates where samples come from $\pi_{\theta_{\text{old}}} \ne \pi_\theta$, uncorrected k3 carries off-policy bias, and adding clipped importance weights still does not guarantee strict unbiasedness.

## 6. Numerically Safe PyTorch Implementation and Known Biases in Original GRPO

The `compute_grpo_loss` function below shows a minimal implementation covering mixed-precision safety, `NaN`-safe padding cleanup, empty-response handling, and both reduction modes:

```python title="grpo_loss.py"
import torch


def compute_grpo_loss(
    cur_logprobs: torch.Tensor,   # [B, G, T], per-token logprobs from current policy pi_theta (with grad)
    old_logprobs: torch.Tensor,   # [B, G, T], per-token logprobs from behavior policy pi_old
    ref_logprobs: torch.Tensor,   # [B, G, T], per-token logprobs from frozen reference policy pi_ref
    rewards: torch.Tensor,        # [B, G],    terminal scalar reward R_i per trajectory
    response_mask: torch.Tensor,  # [B, G, T], 1/True for valid response tokens, 0/False for prompt & padding
    clip_eps_low: float = 0.2,
    clip_eps_high: float = 0.2,   # Can be raised for DAPO Clip-Higher (e.g., 0.28)
    kl_beta: float = 0.04,
    adv_eps: float = 1e-8,
    log_diff_clamp: float = 20.0, # FP32 overflow guard (clamping truncates gradients beyond range)
    token_level_norm: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute single-step scalar GRPO loss in FP32 for statistics, exp, and masked reduction."""
    mask_bool = response_mask > 0
    mask = mask_bool.to(dtype=torch.float32)
    seq_lens = mask.sum(dim=-1)          # [B, G]
    valid_seq = seq_lens > 0             # [B, G]
    if not valid_seq.any():
        raise ValueError("Batch contains no valid response tokens.")

    # Explicitly detach upstream constants and cast to FP32 to prevent FP16 exp/sum overflow and adv_eps underflow
    cur_lp = cur_logprobs.float()
    old_lp = old_logprobs.detach().float()
    ref_lp = ref_logprobs.detach().float()
    rew = rewards.detach().float()

    # 1. Compute group mean and population std over valid trajectories; zero out empty, G_valid <= 1, or equal-reward groups
    #    Note: FP32 mean rounding on e.g. [0.9, 0.9, 0.9] can reach ~6e-8, so threshold both range and std explicitly
    valid_count = valid_seq.float().sum(dim=-1, keepdim=True)  # [B, 1]
    safe_count = valid_count.clamp_min(1.0)
    r_valid = torch.where(valid_seq, rew, torch.zeros_like(rew))
    mean_r = r_valid.sum(dim=-1, keepdim=True) / safe_count
    sq_diff = torch.where(valid_seq, (rew - mean_r) ** 2, torch.zeros_like(rew))
    std_r = (sq_diff.sum(dim=-1, keepdim=True) / safe_count).sqrt()

    r_max = torch.where(valid_seq, rew, torch.full_like(rew, float("-inf"))).amax(dim=-1, keepdim=True)
    r_min = torch.where(valid_seq, rew, torch.full_like(rew, float("inf"))).amin(dim=-1, keepdim=True)
    has_signal = valid_seq & (valid_count > 1.0) & ((r_max - r_min) > 1e-6) & (std_r > 1e-6)
    advantages = torch.where(
        has_signal,
        (rew - mean_r) / (std_r + adv_eps),
        torch.zeros_like(rew),
    ).unsqueeze(-1)  # [B, G, 1]

    # 2. Sanitize padded positions before subtraction so (-inf) - (-inf) cannot produce NaN leaking through * mask
    zeros = torch.zeros_like(cur_lp)
    cur_safe = torch.where(mask_bool, cur_lp, zeros)
    old_safe = torch.where(mask_bool, old_lp, zeros)
    ref_safe = torch.where(mask_bool, ref_lp, zeros)

    # 3. Per-token importance sampling ratio and asymmetric pessimistic lower-bound clip
    log_ratio = (cur_safe - old_safe).clamp(-log_diff_clamp, log_diff_clamp)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps_low, 1.0 + clip_eps_high)
    surrogate = torch.minimum(ratio * advantages, clipped_ratio * advantages)

    # 4. Schulman k3 KL: u = pi_ref / pi_theta, using expm1(log_u) - log_u to reduce near-zero cancellation
    if kl_beta > 0.0:
        log_u = (ref_safe - cur_safe).clamp(-log_diff_clamp, log_diff_clamp)
        kl_k3 = torch.expm1(log_u) - log_u
    else:
        kl_k3 = zeros

    per_token_loss = -(surrogate - kl_beta * kl_k3) * mask

    # 5. Reduction: original GRPO averages each response by 1/|o_i|, then averages equally over groups and valid prompts
    valid_tokens = mask.sum().clamp_min(1.0)
    if token_level_norm:
        # In multi-GPU DP, all-reduce global valid token counts first to weight tokens equally across ranks
        loss = per_token_loss.sum() / valid_tokens
    else:
        seq_loss = torch.where(
            valid_seq,
            per_token_loss.sum(dim=-1) / seq_lens.clamp_min(1.0),
            torch.zeros_like(seq_lens),
        )
        valid_prompt = valid_count.squeeze(-1) > 0
        prompt_loss = torch.where(
            valid_prompt,
            seq_loss.sum(dim=-1) / safe_count.squeeze(-1),
            torch.zeros_like(safe_count.squeeze(-1)),
        )
        loss = prompt_loss.sum() / valid_prompt.float().sum()

    with torch.no_grad():
        clipped = ((ratio > 1.0 + clip_eps_high) & (advantages > 0)) | (
            (ratio < 1.0 - clip_eps_low) & (advantages < 0)
        )
        multi_sample_groups = valid_count.squeeze(-1) > 1.0
        zero_std_frac = (
            (std_r.squeeze(-1)[multi_sample_groups] < 1e-6).float().mean().item()
            if multi_sample_groups.any()
            else 0.0
        )
        metrics = {
            "loss": loss.item(),
            "kl_ref_mean": (kl_k3 * mask).sum().item() / valid_tokens.item(),  # 0 when kl_beta=0 (skipped)
            "clip_frac": (clipped.float() * mask).sum().item() / valid_tokens.item(),
            "zero_std_frac": zero_std_frac,  # fraction of valid groups with std < 1e-6
        }
    return loss, metrics
```

When trained on long chain-of-thought tasks, three structural biases in the original DeepSeekMath GRPO objective emerge. **DAPO** and **Dr. GRPO** target these three biases directly:

| Source of Bias in Original GRPO | Underlying Mechanism & Symptom | Representative Engineering Fix |
| :--- | :--- | :--- |
| **Length Bias** | Dividing each response by $\frac{1}{|o_i|}$ before group averaging gives shorter positive responses higher per-token weight, while **longer wrong answers get smaller per-token penalties**, encouraging verbose errors | **DAPO** switches to global equal-weight token averaging (removes per-response $\frac{1}{|o_i|}$ dilution, though the denominator still depends on batch length and requires global valid-token sync across ranks), **Dr. GRPO** normalizes by a fixed max-length constant |
| **Difficulty Bias** | Dividing by group $\sigma_q$ reweights prompts by difficulty (for binary rewards at fixed $G$, the smallest non-zero population std is $\frac{\sqrt{G-1}}{G}$, amplifying near-all-pass or near-all-fail mixed groups, while overall difficulty weighting also depends on mixed-group occurrence rate) | **Dr. GRPO** removes std division and uses $\hat{A}_i = R_i - \bar{R}_q$ directly |
| **Suppressed Low-Probability Exploration** | A symmetric upper clip $1+\varepsilon$ grants absolute probability headroom of only $\varepsilon \pi_{\theta_{\text{old}}}$, giving rare exploratory tokens tiny absolute gains and often accelerating policy entropy collapse in DAPO experiments | **DAPO** uses asymmetric **Clip-Higher** (e.g., $\varepsilon_{\text{low}}=0.2, \varepsilon_{\text{high}}=0.28$), empirically preserving policy entropy and exploration |

When debugging GRPO runs, track four signals separately. Watch `zero_std_frac` for prompt difficulty imbalance, and track `clip_frac` plus approximate $\pi_\theta$-vs-$\pi_{\theta_{\text{old}}}$ KL for single-batch off-policy drift. Track `kl_ref_mean` for long-horizon reference drift, and split mean response lengths by positive versus negative outcomes to catch length hacking early.

## References

1. Zhihong Shao, Peiyi Wang, Qihao Zhu, et al. **[DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)**. arXiv:2402.03300, 2024. — Introduces the GRPO objective, group-normalized advantage estimation under outcome/process supervision, and loss-side k3 KL regularization.
2. DeepSeek-AI. **[DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948)**. arXiv:2501.12948, 2025. — Large-scale verifiable reasoning practice with GRPO, including DeepSeek-R1-Zero hyperparameters and periodic $\pi_{\text{ref}}$ refresh.
3. John Schulman. **[Approximating KL Divergence](http://joschu.net/blog/kl-approx.html)**. Personal Blog, 2020. — Derives unbiasedness and variance properties of Monte Carlo KL estimators $k_1$, $k_2$, and $k_3$.
4. John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, Oleg Klimov. **[Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)**. arXiv:1707.06347, 2017. — Introduces importance-ratio clipping and the pessimistic lower-bound surrogate objective (PPO-Clip).
5. John Schulman, Philipp Moritz, Sergey Levine, Michael Jordan, Pieter Abbeel. **[High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438)**. arXiv:1506.02438, 2015. — Generalized Advantage Estimation (GAE), the Critic-based advantage baseline in classic PPO.
6. Long Ouyang, Jeff Wu, Xu Jiang, et al. **[Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)**. NeurIPS 2022 / arXiv:2203.02155, 2022. — Established the standard RLHF-PPO convention of folding per-token KL penalties into the reward.
7. Arash Ahmadian, Chris Cremer, Matthias Gallé, et al. **[Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs](https://arxiv.org/abs/2402.14740)**. ACL 2024 / arXiv:2402.14740, 2024. — Analyzes unbiasedness and variance properties of leave-one-out baselines (RLOO) in LLM RL.
8. Qiying Yu, Zheng Zhang, Ruofei Zhu, et al. **[DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476)**. arXiv:2503.14476, 2025. — Proposes Clip-Higher, Dynamic Sampling, token-level policy gradient loss, and removing KL ($\beta = 0$) to address original GRPO limitations.
9. Zichen Liu, Changyu Chen, Wenjun Li, et al. **[Understanding R1-Zero-Like Training: A Critical Perspective](https://arxiv.org/abs/2503.20783)**. arXiv:2503.20783, 2025. — Diagnoses length bias and std-based difficulty bias in original GRPO and proposes std-free, constant-length-normalized Dr. GRPO.
10. Chujie Zheng, Shixuan Liu, Mingze Li, et al. (Qwen Team). **[Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071)**. arXiv:2507.18071, 2025. — Proposes sequence-level geometric-mean importance ratios (GSPO) to curb token-level IS variance in MoE and related settings.
11. Guangming Sheng, Chi Zhang, Zilingfeng Ye, et al. **[HybridFlow: A Flexible and Efficient RLHF Framework](https://arxiv.org/abs/2409.19256)**. EuroSys 2025 / arXiv:2409.19256, 2024. — Open-source implementation at [verl-project/verl](https://github.com/verl-project/verl), covering distributed PPO/GRPO and separation of rollout, old, and current logprobs.
