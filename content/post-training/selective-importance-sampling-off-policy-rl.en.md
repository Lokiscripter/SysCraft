---
title: "Selective Importance Sampling (SIS): Tightening Off-Policy RL Gradient Bias via Rejection Sampling"
subtitle: "Top-K envelope approximation, gradient error bounds, two-layer correction and Decoupled/Bypass modes in verl, ChunkLoss integration, and PyTorch primitives"
keywords: ["SIS", "GRPO", "verl", "Off-Policy", "Policy Gradient"]
summary: "Sample reuse and async rollouts cause off-policy drift in LLM RL, where standard importance sampling with clipping discards high-shift learning signal to stay stable. This article derives token-level rejection sampling and Top-K envelope bounds in SIS. It then details two-layer correction, Decoupled and Bypass modes, and ChunkLoss integration in verl."
sourceUpdated: "2026-12-29"
---

In LLM RL post-training, generating long chains of thought or running multi-turn tool calls dominates step latency. To raise cluster throughput, training systems combine sample reuse (splitting one rollout batch across sequential mini-batches) with async rollout pipelines. Whenever the behavior policy lags behind the target policy being updated, training becomes off-policy.

Standard setups combine Importance Sampling (IS) with ratio clipping in the policy gradient. On long sequences or under high staleness, that pairing oscillates between exploding variance and discarded learning signal. *Turning Off-Policy Tokens On-Policy: A Plug-in Approach for Improving LLM Alignment* (`arXiv:2607.04728`) proposes **Selective Importance Sampling (SIS)** to change the order of operations. It first converts a subset of tokens into exact on-policy samples via rejection sampling (setting effective weight to $1$). Only the remaining rejected tokens pass to standard IS and clipping.

This article derives the math and theoretical boundaries of SIS using [`verl-project/verl`](https://github.com/verl-project/verl) (main commit `24385f9`, 2026-12-09) and vLLM / SGLang. It covers two-layer off-policy gap decomposition, three policies and three Top-K concepts, Decoupled vs. Bypass integration, and ChunkLoss coordination.

## 1. The IS + Clip Dilemma in Async and Multi-Step Reuse RL

In autoregressive generation, take prompt $x$ and full response $y = (y_1, \dots, y_T)$ sampled from behavior policy $\pi_{\mathrm{prop}}$. An unbiased estimate of the expected gradient under current policy $\pi_\theta$ requires the sequence-level importance ratio:

$$
w(\theta) = \prod_{t=1}^{T} w_t(\theta), \qquad w_t(\theta) = \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_{\mathrm{prop}}(y_t \mid x, y_{<t})}
$$

Applying this ratio directly to large-scale long-sequence training creates three direct bottlenecks:

| Issue | Mathematical & Systems Root Cause | Direct Training Impact |
| :--- | :--- | :--- |
| **Sequence-level product variance explosion** | Multiplying $T$ per-token ratios amplifies or shrinks small per-step shifts exponentially across thousands of tokens | A few outlier trajectories dominate the batch gradient and Effective Sample Size (ESS) drops toward zero |
| **Bias from token-level surrogates** | Frameworks replace full product $w(\theta)$ with per-token weights $w_t(\theta)$. Whenever $w_t \not\approx 1$, the gap grows with cumulative shift | Deeper async staleness and multi-step reuse push the surrogate gradient further from the true policy gradient |
| **Signal loss from ratio clipping** | PPO / GRPO / DAPO zero out gradients for same-sign samples outside $[1-\varepsilon_{\mathrm{low}},\, 1+\varepsilon_{\mathrm{high}}]$ (see [GRPO Algorithm Mechanics and Engineering Implementation](/post/grpo-algorithm-mechanics)) | Suppressing high-shift tokens prevents collapse, but also clips away high-value exploratory signal |

Variants such as DAPO asymmetric Clip-Higher, GSPO sequence-level geometric-mean ratios, and CISPO clipped weights all change how trainers use $w_t(\theta)$. As long as most tokens still have $w_t \neq 1$, cumulative token-level surrogate bias persists. SIS acts before clipping and aggregation by shrinking the fraction of off-policy tokens first.

## 2. Core SIS Mechanism, Top-K Envelopes, and Theoretical Bounds

### 2.1 Token-Level Rejection Sampling: Turning Off-Policy Tokens On-Policy

Classical rejection sampling draws from a target distribution $p$ using samples already drawn from a proposal distribution $q$. If a constant $M$ satisfies $p(v) \le M q(v)$ across the support, accepting each sample $v \sim q$ with probability $\frac{p(v)}{M q(v)}$ ensures accepted samples follow $p$ exactly.

SIS applies this rule independently at each autoregressive decoding step. The proposal distribution is the older policy $\pi_{\mathrm{prop}}(\cdot \mid x, y_{<t})$ that generated the batch: replayed anchor $\pi_{\mathrm{old}}$ in three-policy mode, or inference $\pi_{\mathrm{rollout}}$ in Bypass two-policy mode. The target distribution is the current policy $\pi_\theta(\cdot \mid x, y_{<t})$.

At position $t$ for fixed prefix $x, y_{<t}$, the exact envelope constant is the maximum probability ratio over vocabulary $\mathcal{V}$ (paper Eq. 7):

$$
M_t = \max_{v \in \mathcal{V}} \frac{\pi_\theta(v \mid x, y_{<t})}{\pi_{\mathrm{prop}}(v \mid x, y_{<t})}
$$

For sampled token $y_t$, draw an independent Bernoulli indicator with acceptance probability $p_t^{\mathrm{acc}} = w_t(\theta) / M_t$ (paper Eq. 8):

$$
z_t \sim \mathrm{Bernoulli}\!\left(\frac{w_t(\theta)}{M_t}\right)
$$

Next, define the modified per-token importance weight (paper Eq. 10):

$$
\widetilde{w}_t(\theta) =
\begin{cases}
1, & z_t = 1 \quad \text{(accepted: turn on-policy, drop IS correction)} \\
w_t(\theta), & z_t = 0 \quad \text{(rejected: keep raw IS for downstream clipping/aggregation)}
\end{cases}
$$

**Proposition 1 (Exact on-policy property of the accepted branch, paper Eq. 9)**: Given fixed prefix $x, y_{<t}$ and $y_t \sim \pi_{\mathrm{prop}}(\cdot \mid x, y_{<t})$, Bayes' rule yields:

$$
\mathbb{P}(y_t = v \mid z_t = 1) = \frac{\pi_{\mathrm{prop}}(v \mid x, y_{<t}) \cdot \frac{\pi_\theta(v \mid x, y_{<t})}{M_t\,\pi_{\mathrm{prop}}(v \mid x, y_{<t})}}{\sum_{u \in \mathcal{V}} \pi_{\mathrm{prop}}(u \mid x, y_{<t}) \cdot \frac{\pi_\theta(u \mid x, y_{<t})}{M_t\,\pi_{\mathrm{prop}}(u \mid x, y_{<t})}} = \pi_\theta(v \mid x, y_{<t}), \qquad \forall\, v \in \mathcal{V}
$$

This establishes an exact boundary: **acceptance is neither sample dropping nor heuristic filtering**. Accepted tokens follow $\pi_\theta$ conditioned on the prefix, so setting their weight to $1$ introduces zero conditional distribution bias. Rejected tokens keep $w_t(\theta)$, so every token stays in training and no rollout compute is wasted.

![Token-level rejection sampling and Top-K envelope estimation pipeline in SIS](./assets/sis-rejection-sampling-flow.svg)

### 2.2 Local Top-K Envelope Approximation and Low-Overhead Execution

Modern LLMs have vocabularies $|\mathcal{V}|$ near $10^5$. Caching full-vocabulary proposal probabilities in every batch to compute exact $M_t$ exceeds practical memory and communication budgets.

At most positions, probability mass concentrates on a small head of candidates. SIS therefore computes a local envelope over the proposal's Top-$K$ set $\mathcal{V}_K = \mathrm{TopK}(\pi_{\mathrm{prop}}(\cdot \mid x, y_{<t}), K)$ (paper Algorithm 1):

$$
\widehat{M}_t = \max_{v \in \mathcal{V}_K} \frac{\pi_\theta(v \mid x, y_{<t})}{\pi_{\mathrm{prop}}(v \mid x, y_{<t})}
$$

Algorithm 1 enforces a strict set-membership rule. Position $t$ can be accepted with probability $\min\!\big(1,\, w_t(\theta)/\widehat{M}_t\big)$ only when $y_t \in \mathcal{V}_K$. Whenever $y_t \notin \mathcal{V}_K$, the algorithm forces $z_t = 0$ and keeps raw ratio $w_t(\theta)$.

> [!WARNING] Always Check Set Membership Explicitly by Token ID
> Do not skip the $y_t \in \mathcal{V}_K$ check even if $w_t \le \widehat{M}_t$. The constant $\widehat{M}_t$ is valid only on $\mathcal{V}_K$, so a tail token with $w_t \le \widehat{M}_t$ violates the truncated rejection-sampling identity. Check exact token ID membership between `sis_topk_token_ids` and `sampled_token_ids`.

**Proposition 2 (Total-variation error bound of Top-$K$ approximation)**: Under Algorithm 1, accepted tokens follow the target distribution conditioned on $\mathcal{V}_K$, namely $\hat{\pi}_\theta(v \mid x, y_{<t}) = \pi_\theta(v \mid x, y_{<t},\, v \in \mathcal{V}_K)$. Its total-variation distance to true target $\pi_\theta$ equals the target policy's tail mass outside $\mathcal{V}_K$:

$$
D_{\mathrm{TV}}\!\left(\hat{\pi}_\theta(\cdot \mid x, y_{<t}) \,\|\, \pi_\theta(\cdot \mid x, y_{<t})\right) = \xi_K = \sum_{v \notin \mathcal{V}_K} \pi_\theta(v \mid x, y_{<t})
$$

SIS **adds zero extra model forward passes**. On the proposal side, the trainer extracts Top-$K$ token IDs and log-probabilities during existing old-policy replay, or directly from inference decoding in Bypass mode.

On the target side, the actor update cross-entropy path already outputs normalized $\log \pi_\theta(y_t)$. Recover the log partition function directly:

$$
\log Z_t = \mathrm{logit}_\theta(y_t) - \log \pi_\theta(y_t)
$$

Then run one $O(B \cdot T \cdot K)$ `gather` on current `logits` using the cached Top-$K$ indices and subtract $\log Z_t$. This gives exact $\log \pi_\theta(v_k)$ without a second full-vocabulary `log_softmax`.

### 2.3 Why It Works: Cumulative Log-Deviation and Gradient Error Bounds

Let $s_t = \nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t})$ denote the per-token score function. Compare two gradient estimators:

- True sequence-level off-policy gradient: $g_{\mathrm{seq}} = A(x, y)\left(\prod_{j=1}^{T} w_j(\theta)\right)\sum_{t=1}^{T} s_t$.
- Practical token-level surrogate gradient: $g_{\mathrm{tok}} = A(x, y)\sum_{t=1}^{T} w_t(\theta)\, s_t$.

Their norm gap $E = \|g_{\mathrm{seq}} - g_{\mathrm{tok}}\|$ measures the gradient bias from token-level approximation.

**Theorem 1 (Error bounded exponentially by cumulative log-deviation, paper Eq. 13)**: For a sequence of length $T$, define cumulative log-importance deviation as $D = \sum_{t=1}^{T} |\log w_t(\theta)|$. Then:

$$
E \le |A(x, y)|\,\big(e^{D} - 1\big)\sum_{t=1}^{T}\|s_t\|
$$

The proof factors the weight gap as $\prod_{j} w_j - w_t = w_t\big(\prod_{j \neq t} w_j - 1\big)$ and applies $|e^{u} - 1| \le e^{|u|} - 1$. The bound grows exponentially in $D$. On long sequences or under high staleness, small per-token shifts sum into a large $D$ and distort the token-level surrogate.

**Proposition 3 (SIS strictly tightens the upper bound, paper Eq. 14)**: Replacing $w_t(\theta)$ with $\widetilde{w}_t(\theta)$ sets $|\log \widetilde{w}_t(\theta)| = |\log 1| = 0$ on every accepted position, reducing cumulative log-deviation to:

$$
D_{\mathrm{SIS}} = \sum_{t=1}^{T} |\log \widetilde{w}_t(\theta)| = \sum_{t=1}^{T}(1 - z_t)\,|\log w_t(\theta)| \le D
$$

Because $u \mapsto e^u - 1$ increases monotonically, this yields:

$$
E_{\mathrm{SIS}} \le |A(x, y)|\,\big(e^{D_{\mathrm{SIS}}} - 1\big)\sum_{t=1}^{T}\|s_t\| \le |A(x, y)|\,\big(e^{D} - 1\big)\sum_{t=1}^{T}\|s_t\|
$$

Standard token-level IS accumulates error at every token. SIS zeroes out the log-deviation of accepted tokens via rejection sampling, compressing $D$ directly inside the exponent.

### 2.4 Theoretical Boundaries and Published Empirical Results

Keep four theoretical assumptions and boundaries in mind before deploying SIS.

First, SIS is not globally unbiased. Only the accepted branch follows $\pi_\theta$ (exactly, or conditioned on $\mathcal{V}_K$) given the prefix. Rejected tokens still use token-level IS, so the full estimator stays biased with a **strictly tighter error upper bound**.

Second, trajectory prefixes still come from the old policy. Proposition 1 holds for a fixed prefix $y_{<t}$, while prefixes themselves come from $\pi_{\mathrm{prop}}$. Under severe drift where early trajectory distributions shift sharply, SIS cannot create support in unexplored regions.

Third, the bound assumes bounded score norms. Theorem 1 is a worst-case bound assuming bounded $\|s_t\|$. Rare tail tokens with large score norms still need downstream ratio clipping or gradient norm clipping to cap updates.

Fourth, truncated sampling requires matching supports. If inference enables `top_k` or `top_p` truncation without reproducing that support in training, $\pi_{\mathrm{prop}}$ and $\pi_\theta$ use different normalizing denominators, distorting both $w_t$ and $\widehat{M}_t$.

In `arXiv:2607.04728v2`, the authors test dense models (Qwen3-8B-Base, Qwen3-14B-Base, Llama-3.2-3B-Instruct) and a MoE model (Qwen3-30B-A3B-Base) on FSDP + vLLM. Adding SIS to GRPO, DAPO, and GSPO (replacing only the importance ratio under fixed hyperparameters) produces these results:

| Model & Benchmark | Baseline Algorithm | Baseline Avg | + SIS Avg | Absolute $\Delta$ |
| :--- | :--- | :---: | :---: | :---: |
| Qwen3-8B-Base · Math Reasoning (4-task avg) | GRPO | `49.05` | `52.59` | `+3.54` |
| Qwen3-8B-Base · Math Reasoning (4-task avg) | DAPO | `51.24` | `55.14` | `+3.90` |
| Qwen3-8B-Base · Math Reasoning (4-task avg) | GSPO | `52.44` | `53.54` | `+1.10` |
| Qwen3-30B-A3B-Base (MoE) · Math Reasoning | GRPO | `51.29` | `57.66` | `+6.37` |
| Qwen3-30B-A3B-Base (MoE) · Math Reasoning | DAPO | `53.34` | `58.12` | `+4.78` (paper table prints `+4.76` from per-task rounding) |
| Qwen3-8B-Base · Agentic Search (6-task avg) | DAPO | `44.59` | `47.64` | `+3.05` |
| Qwen3-14B-Base · Agentic Search (6-task avg) | DAPO | `48.11` | `49.86` | `+1.75` |

Section 4 and Appendix D of `arXiv:2607.04728v2` add four engineering ablations.

In Table 2 (Qwen3-8B-Base Math), unclipped pure SIS (`51.81`, `+5.63%` over GRPO at `49.05`) beats DAPO Clip-Higher (`51.24`). DAPO + SIS reaches `55.14` (`+12.4%` over GRPO), ahead of GSPO (`52.44`) and CISPO (`54.44`).

In Table 8 and Fig. 4, scaling single-batch reuse steps $N$ from $4$ to $16$ keeps SIS above baseline across every staleness level. On Qwen3-30B-A3B-Base MoE, vanilla DAPO hits entropy collapse and gradient spikes, while SIS plus Rollout Routing Replay (R3) yields the best stability and score.

In Table 3 and Appendix D.3, sweeping $K \in \{10, 50, 100\}$ shifts average score by at most ~1 point. On 8×A800-80GB with Qwen3-8B-Base (batch 512, 8 responses per prompt, length 4096), SIS adds ~`5.2 s` per step (~`1%` of `465–499 s`). Runtime stays nearly flat across $K=10/50/100$, so larger $K$ mainly raises buffer memory.

In §4.4 and Appendix D.2, acceptance rates stay high on math reasoning and above `0.6` on Agentic Search despite multi-turn tool-use drift. Accepted tokens skew toward core math reasoning tokens (such as `frac`), while rejected ones skew toward formatting artifacts and stray symbols. This selectivity emerges from the ratio test without manual rules.

## 3. Engineering Integration in Open-Source `verl` + `vLLM`/`SGLang`

Integrating SIS into a distributed RL framework rarely fails on the rejection formula itself. Real integration bugs come from multi-policy semantics, Top-K data plumbing, and loss-hook placement. The design below uses the `Rollout Correction` and policy-loss architecture in open-source [`verl-project/verl`](https://github.com/verl-project/verl) (main commit `24385f9`, 2026-12-09).

### 3.1 Orthogonal Decomposition of the Two-Layer Off-Policy Gap

In distributed RL, total mismatch between learner policy $\pi_\theta$ and inference sampler $\pi_{\mathrm{rollout}}$ comes from two distinct physical sources. Introducing the frozen replay anchor $\pi_{\mathrm{old}}$ factors the total importance ratio orthogonally into two layers:

$$
\frac{\pi_\theta}{\pi_{\mathrm{rollout}}}
\;=\;
\underbrace{\frac{\pi_\theta}{\pi_{\mathrm{old}}}}_{\text{Inner Gap: multi-mini-batch updates \& async staleness (SIS)}}
\;\times\;
\underbrace{\frac{\pi_{\mathrm{old}}}{\pi_{\mathrm{rollout}}}}_{\text{Outer Gap: train-infer precision / MoE routing mismatch (Rollout Correction)}}
$$

In `verl`, these two layers have separate responsibilities and execution points.

Outer Rollout Correction (`verl/trainer/ppo/rollout_corr_helper.py`) handles train-inference numerical and backend differences in $\pi_{\mathrm{old}} / \pi_{\mathrm{rollout}}$. In Decoupled mode, this ratio stays static across the batch. The Trainer calls `compute_rollout_correction_and_add_to_batch` in `verl/trainer/ppo/v1/trainer_base.py` to compute `rollout_is_weights` once (token/sequence **TIS** or `"lower_upper"` two-sided **IcePop**). It also generates optional rejection-sampling masks (**RS**, such as `token_k1`, `geo_mean_k1`, or `seq_mean_k3`).

Inner SIS runs inside Actor Loss Forward and handles the dynamic drift in $\pi_\theta / \pi_{\mathrm{prop}}$ across mini-batch gradient steps. Because $\pi_\theta$ updates at every step, the Trainer cannot precompute $w_t$ or $\widehat{M}_t$ statically. **SIS acceptance sampling and ratio replacement must run inside the Actor policy loss forward pass.**

Configure SIS as its own independent switch (such as `algorithm.sis`), not as an enum under `rollout_is`. The two layers do not replace each other and compose orthogonally.

![Two-layer off-policy gap decomposition and verl Decoupled (three-policy) vs. Bypass (two-policy) dataflow comparison](./assets/sis-three-policy-modes.svg)

### 3.2 Three Policies × Three Top-K Concepts: Keeping Semantics Separate

Most integration bugs stem from two conflations: mixing up different old policies, and conflating three unrelated `top_k` parameters. The two tables below separate both sets:

| Policy | Corresponding `verl` Tensor | Where Produced & Meaning | Role in SIS |
| :--- | :--- | :--- | :--- |
| $\pi_{\mathrm{rollout}}$ | `rollout_log_probs` | Behavior policy during inference engine (vLLM / SGLang) decoding | Proposal in Bypass mode |
| $\pi_{\mathrm{old}}$ | `old_log_probs` | Frozen anchor replayed by the training engine via `compute_log_prob` | Proposal in Decoupled (Non-Bypass) mode |
| $\pi_\theta$ | Actor forward `log_probs` | Current policy being updated across mini-batches | Always the Target |

Independent of policy roles are three separate Top-K mechanisms:

| Top-K Type | Config & Stage | Physical Role | Relationship & Constraints |
| :--- | :--- | :--- | :--- |
| **1. Inference sampling truncation `top_k` / `top_p`** | Rollout engine `SamplingParams` | Restricts the candidate vocabulary during decoding | Independent of SIS. If enabled (`top_k > 0` or `top_p < 1.0`), training must align to the same support |
| **2. Support-alignment mask Top-K** | Training replay & update forward (Sampling Support Mask) | Reproduces truncated inference support on training logits to align denominators | Must cover inference support. If enabled, compute SIS Top-K on the **masked, renormalized distribution** |
| **3. SIS envelope estimation Top-K** | `algorithm.sis.top_k` (default `10`) | Defines $\mathcal{V}_K$ to estimate local envelope $\widehat{M}_t$ | Affects only error $\xi_K$ and cache memory, without altering the sampling space |

**Why must Proposal Top-K be cached in the batch while Target Top-K is not?**

Standard `old_log_probs` and `rollout_log_probs` are scalar `[B, T]` tensors holding only the sampled token $y_t$, so top-$K$ candidates cannot be reconstructed later. The batch therefore adds three Proposal-side tensors:

- `sis_topk_token_ids` (`[B, T, K]`, `int64`): Proposal Top-$K$ candidate token IDs per response position.
- `sis_topk_proposal_log_probs` (`[B, T, K]`, `float32`): Proposal log-probabilities at those candidate IDs.
- `sis_topk_lengths` (`[B, T]`, `int32`): Valid Top-$K$ count per position, handling EOS, short engine outputs, and zero-filled non-generation turns.

Target policy $\pi_\theta$ Top-$K$ log-probabilities never enter the batch. During Actor forward, gather transiently from current `logits` using `sis_topk_token_ids`, subtract $\log Z_t$, and free immediately.

### 3.3 Adapting Decoupled (Three-Policy) vs. Bypass (Two-Policy) Modes

In `verl/trainer/ppo/v1/trainer_base.py` (`_compute_old_log_prob`) and `verl/trainer/ppo/core_algos.py` (`compute_policy_loss_bypass_mode`), `verl` splits off-policy execution into Decoupled and Bypass modes. SIS adapts to each path separately.

#### Mode A: Decoupled (Non-Bypass Three-Policy Mode)

1. `trainer_base.py` calls `actor_rollout_wg.compute_log_prob(batch)` to compute `old_log_probs`. Extract Top-$K$ from the same `logits` into `sis_topk_*` (on the masked distribution if support alignment is active), requiring no extra inference top-logprobs.
2. When `rollout_is` (Token/Seq TIS or IcePop) and `rollout_rs` are enabled, the Trainer computes static `rollout_is_weights` and updated `response_mask` for $\pi_{\mathrm{old}} / \pi_{\mathrm{rollout}}$ as usual.
3. Inside `ppo_loss` (`verl/workers/utils/losses.py`), call `compute_sis_acceptance` and pass `sis_accepted` into `compute_policy_loss_vanilla` (PPO / GRPO / DAPO) or `compute_policy_loss_gspo` to replace the log-ratio. Static outer `rollout_is_weights` still multiply `pg_losses` outside without double counting.

#### Mode B: Bypass (Direct Two-Policy Mode)

With `bypass_mode=True`, `trainer_base.py` skips `compute_log_prob` replay and sets `data["old_log_probs"] = data.pop("rollout_log_probs")`. The stack uses two policies ($\pi_{\mathrm{rollout}}$ and $\pi_\theta$), so the SIS Proposal switches to $\pi_{\mathrm{rollout}}$ with two changes.

First, the inference backend must return Proposal Top-$K$ during decoding. For vLLM, pass positive integer `k` in `SamplingParams(logprobs=k)` and read `output.logprobs` (`token_id -> Logprob` dicts containing the sampled token plus up to `k` candidates per OpenAI semantics). For SGLang, set `"return_logprob": True, "top_logprobs_num": k, "logprob_start_len": -1` and parse `[logprob, token_id, token_text]` lists from `meta_info["output_top_logprobs"]`. When support-alignment masking is also active, request $\max(K_{\mathrm{sis}}, K_{\mathrm{mask}})$ candidates once while keeping batch fields separate. Without masking, prefer compact array serialization over per-token Python dicts so $O(B \cdot T \cdot K)$ serialization does not bottleneck CPU time.

Second, dispatch by `loss_type` to prevent double counting in `compute_policy_loss_bypass_mode`. Under `loss_type="ppo_clip"`, `verl` passes `rollout_is_weights=None` because PPO's internal ratio $\pi_\theta / \pi_{\mathrm{rollout}}$ already applies IS. Pass `sis_accepted` into `compute_policy_loss_vanilla` to substitute the internal log-ratio while keeping `effective_mask` from online RS filtering. Under `loss_type="reinforce"`, `compute_policy_loss_reinforce` optimizes $-\mathbb{E}[w_{\mathrm{is}} \cdot \log \pi_\theta \cdot A]$ and has no internal PPO ratio. Build detached `rollout_is_weights` via `compute_sis_reinforce_weights` ($1$ on accepted tokens, truncated $w_t$ on rejected tokens), and never multiply an outer raw ratio on top.

### 3.4 Why Log-Ratio Replacement Must Happen Inside the Policy Loss

Two common shortcuts break gradients or algorithm semantics: multiplying `pg_losses` by a post-hoc factor, or hardcoding `ratio = 1.0` on accepted positions.

#### Preserving the Gradient Path on Accepted Tokens (Paper Eq. 40)

An accepted on-policy token needs forward weight $\widetilde{w}_t = 1$, yet backward must still differentiate through $\log \pi_\theta(y_t)$. Hardcoding `1.0` or `ratio.detach()` zeroes the gradient and discards high-confidence samples. Use straight-through stop-gradient in log space instead:

$$
\log \widetilde{w}_t(\theta) =
\begin{cases}
\log \pi_\theta(y_t) - \mathrm{sg}\big[\log \pi_\theta(y_t)\big], & z_t = 1 \\
\log \pi_\theta(y_t) - \mathrm{sg}\big[\log \pi_{\mathrm{prop}}(y_t)\big], & z_t = 0
\end{cases}
$$

When $z_t = 1$, forward evaluates to $\log \widetilde{w}_t = 0$ and $\exp(\log \widetilde{w}_t) = 1$, while backward gives $\frac{\partial \exp(\log \widetilde{w}_t)}{\partial \log \pi_\theta} = 1$. This recovers the exact on-policy gradient $\hat{A}_t \nabla_\theta \log \pi_\theta(y_t)$.

#### Aligning Clipping Bounds and Sequence Aggregation

In **GRPO / DAPO** (`compute_policy_loss_vanilla`), plugging $\log \widetilde{w}_{i,t}$ into `ratio = torch.exp(...)` keeps accepted tokens at `ratio == 1`. Those tokens stay inside $[1-\varepsilon_{\mathrm{low}},\, 1+\varepsilon_{\mathrm{high}}]$ without tripping clipping, while rejected tokens keep the asymmetric pessimistic bound (paper Eq. 15 and Eq. 39):

$$
\mathcal{J}_{\mathrm{GRPO}}^{\mathrm{SIS}}(\theta) = \mathbb{E}_{x \sim \mathcal{D},\, \{y_i\}_{i=1}^G \sim \pi_{\mathrm{prop}}} \left[ \frac{1}{G}\sum_{i=1}^{G}\frac{1}{|y_i|}\sum_{t=1}^{|y_i|} \min\!\Big(\widetilde{w}_{i,t}(\theta)\hat{A}_i,\; \mathrm{clip}\big(\widetilde{w}_{i,t}(\theta), 1-\varepsilon, 1+\varepsilon\big)\hat{A}_i\Big) - \beta \widehat{D}_{\mathrm{KL}}(\pi_\theta \| \pi_{\mathrm{ref}}) \right]
$$

In **GSPO** (`compute_policy_loss_gspo`), the sequence geometric-mean ratio computes `negative_approx_kl_seq = sum(log_ratio * mask) / seq_lens`. Substituting before the sum makes accepted tokens contribute $0$ to the sequence mean (paper Eq. 40) and shrinks sequence drift. Post-hoc reweighting cannot undo high-drift contamination already folded into the geometric mean.

#### Separating Raw and Adjusted Drift Metrics

Keep logging `actor/ppo_kl` from unedited `raw_log_ratio = log_prob - old_log_prob` so it tracks physical policy drift. Log `actor/sis_adjusted_ppo_kl` separately to monitor residual shift on rejected tokens.

## 4. Systems Boundaries, ChunkLoss Integration, and Production Observability

### 4.1 Coordinating with RL ChunkLoss and Parallel Sharding

For large vocabularies ($128\text{K}$–$256\text{K}$) and long chains of thought, the last pipeline stage uses chunked LM heads to avoid full-`logits` OOM. See [RL ChunkLoss Design and Implementation](/post/rl-chunkloss-design) for the full design. SIS composes orthogonally with ChunkLoss and adds minimal overhead under Level 2 (two-pass early backward).

#### Decoupled Replay with ChunkLoss Level 1

During Decoupled replay (`compute_log_prob`, `forward_only=True`), enable ChunkLoss Level 1. Run the LM head chunk by chunk, compute each chunk's `old_log_probs` and Proposal Top-$K$ (`sis_topk_token_ids` and `sis_topk_proposal_log_probs`), and concatenate along the sequence axis. Full-sequence vocabulary `logits` are never materialized.

#### Actor Training with ChunkLoss Level 2

In Pass A (`no_grad` chunked forward plus leaf-gradient extraction), pass `sis_topk_token_ids` through `logits_processor_args` and chunk it alongside packed `hidden_states`. Inside each chunk, recover $\log Z_t = \mathrm{logit}_\theta(y_t) - \log \pi_\theta(y_t)$ to run an $O(s_{\mathrm{chunk}} \cdot K)$ gather, then free `logits_chunk` immediately. After concatenating and unpacking `log_probs` and `sis_topk_target_log_probs`, run `compute_sis_acceptance` under `no_grad` to obtain `sis_accepted`. Next, run `ppo_loss` (with `apply_sis_log_ratio`) on synthetic leaf `leaf_log_probs` and call backward for per-token coefficients `coeff_logp`.

In Pass B (chunked recompute plus early backward), constant `coeff_logp` already encodes the `sis_accepted` branches and gradient rules. Accepted tokens receive on-policy coefficients, while rejected tokens receive clipped IS coefficients. **Pass B runs only the minimal differentiable `logp_entropy_fn` subgraph, with no repeated Top-K gather or SIS test.**

#### Mutual Exclusion with `use_fused_kernels`

`verl`'s fused linear cross-entropy kernels (`verl/workers/engine/fused_lm_head.py` and Triton/Liger backends) reduce directly to scalar `log_probs` without exposing vocabulary `logits` for gathering. Enabling both `algorithm.sis.enable=True` and `use_fused_kernels=True` must fail fast during config validation and route the user to the non-fused or ChunkLoss path.

#### Megatron TP / PP Vocabulary-Parallel Gather

When TP shards the vocabulary, Target Top-$K$ gather maps global `sis_topk_token_ids` onto each rank's local range `[vocab_start, vocab_end)`. Each rank gathers owned logits, zeroes unowned entries, and runs one lightweight TP `all_reduce` (`B × T × K × 4 B`) to assemble full Top-$K$ logits. The last PP stage broadcasts results only if downstream stages require them.

### 4.2 Multi-Turn Agent Alignment and Fail-Fast Guards

In multi-turn tool-use (Agentic RL) trajectories, model generation turns alternate with environment and tool observation turns. Observation turns have no decoding step and no Top-$K$ distribution. Enforce three alignment rules:

- Set `sis_topk_lengths = 0` alongside `response_mask = 0` on all non-inference turns, prompts, and trailing padding.
- Apply sequence concatenation, shifting, and truncation identically across `token_ids`, `response_mask`, and all `sis_topk_*` tensors so an off-by-one shift never breaks ID matching.
- Zero out invalid slots before subtracting to form `topk_log_ratio` and `raw_log_ratio`, preventing `(-inf) - (-inf) = NaN` from leaking through masks.

Add four **Fail-Fast** checks at startup and data ingress so training never falls back to plain IS unnoticed:

| Trigger Condition | Recommended Action | Risk Prevented |
| :--- | :--- | :--- |
| `algorithm.sis.enable=True` and `top_k <= 0` | Raise `ValueError` at startup | No valid envelope set, leaving $\widehat{M}_t$ undefined |
| Truncated inference sampling (`top_k > 0` or `top_p < 1.0`) without support-alignment masking | Raise `ValueError` at startup | Mismatched train-inference supports distort both envelope and ratio |
| `algorithm.sis.enable=True` and `use_fused_kernels=True` | Raise `ValueError` at startup | Fused LM head does not materialize logits for Target Top-$K$ gather |
| Batch missing `sis_topk_token_ids` / `sis_topk_proposal_log_probs` / `sis_topk_lengths` | Raise `KeyError` / `ValueError` at runtime ingress | Prevents unnoticed fallback to non-SIS training when upstream drops fields |

### 4.3 Core Monitoring Metrics and Debugging Reference

Log SIS metrics under `sis/` (detached inside `compute_sis_acceptance`) and read them alongside `verl`'s native `actor/*` and `rollout_corr/*` panels:

| Metric | Definition & Scope | Healthy Range & Troubleshooting |
| :--- | :--- | :--- |
| `sis/accept_ratio` | Fraction of valid response tokens with $z_t = 1$ | Primary health indicator. Often `0.85–0.95` on math and `0.55–0.85` on multi-turn agents. A sustained drop signals growing staleness, wider MoE routing drift, or a small `top_k` |
| `sis/in_vk_ratio` | Fraction of valid tokens satisfying $y_t \in \mathcal{V}_K$ | Low values indicate poor Top-$K$ coverage or index misalignment. Check padding and shift alignment before raising `sis.top_k` |
| `sis/m_hat_mean` | Mean clamped $\widehat{M}_t$ across valid tokens | Ideally near `1`. Because it averages per-position maxima, single-step spikes are normal heavy-tail behavior, so watch the moving trend |
| `sis/tilde_w_mean` / `max` | Mean and batch max of modified weight $\widetilde{w}_t$ | Mean hovers near `1`, and the max comes only from rejected tokens. If persistently high, inspect outer `rollout_is_threshold` (TIS / IcePop) or cut reuse steps |
| `sis/log_imp_dev_mean` vs `sis/log_imp_dev_sis_mean` | Valid-token mean of $|\log w_t|$ ($D$) vs $(1-z_t)|\log w_t|$ ($D_{\mathrm{SIS}}$) | Logged together on the same step with no extra run. The second must stay strictly smaller, and the gap measures deviation removed by SIS |
| `actor/sis_adjusted_ppo_kl` vs `actor/ppo_kl` | Residual KL approximation from rejected tokens vs raw drift KL | Together show whether policy drift is too fast and how much shift SIS absorbs |

> [!TIP] Tuning Priority When Coexisting with Outer TIS / IcePop / RS
> When running SIS alongside outer Rollout Correction (Token-TIS or IcePop + RS), watch `rollout_corr/rollout_rs_masked_fraction` with `sis/accept_ratio`. If outer masking and inner rejection leave too few effective tokens, relax outer `rollout_is_threshold` or `rollout_rs_threshold` or cut async staleness before increasing `sis.top_k`.

## 5. Minimal Verifiable PyTorch Reference Implementation

The standalone module below provides three core SIS primitives. `compute_sis_acceptance` handles FP32 log-space envelope estimation, exact ID checks, variable-length Top-K masking, and metric logging. `apply_sis_log_ratio` handles gradient-safe ratio replacement for GRPO, DAPO, GSPO, and Bypass PPO-Clip. `compute_sis_reinforce_weights` builds double-counting-safe effective weights for Bypass REINFORCE.

```python title="sis_core.py"
from __future__ import annotations

import torch


@torch.no_grad()
def compute_sis_acceptance(
    sampled_token_ids: torch.Tensor,            # [B, T], int64: sampled response token IDs
    target_log_probs: torch.Tensor,             # [B, T], current policy pi_theta log-prob at y_t
    proposal_log_probs: torch.Tensor,           # [B, T], proposal (pi_old or pi_rollout) log-prob at y_t
    sis_topk_token_ids: torch.Tensor,           # [B, T, K], int64: proposal Top-K candidate token IDs
    sis_topk_proposal_log_probs: torch.Tensor,  # [B, T, K], proposal log-probs on Top-K candidates
    sis_topk_target_log_probs: torch.Tensor,    # [B, T, K], target log-probs gathered at those Top-K IDs
    sis_topk_lengths: torch.Tensor,             # [B, T], int32/int64: valid Top-K count (0 for non-inference turns)
    response_mask: torch.Tensor,                # [B, T], bool/0-1: valid response token mask
    log_ratio_clamp: float = 20.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Run token-level SIS rejection sampling in FP32 log space; return detached accept mask and metrics."""
    if sis_topk_token_ids.ndim != 3 or sis_topk_token_ids.shape[-1] <= 0:
        raise ValueError("sis_topk_token_ids must have shape [B, T, K] with K > 0.")
    bsz, seq_len, top_k = sis_topk_token_ids.shape
    expected_2d = (bsz, seq_len)
    if (
        sampled_token_ids.shape != expected_2d
        or target_log_probs.shape != expected_2d
        or proposal_log_probs.shape != expected_2d
        or sis_topk_lengths.shape != expected_2d
        or response_mask.shape != expected_2d
    ):
        raise ValueError("Shape mismatch among 2D SIS input tensors.")
    if (
        sis_topk_proposal_log_probs.shape != (bsz, seq_len, top_k)
        or sis_topk_target_log_probs.shape != (bsz, seq_len, top_k)
    ):
        raise ValueError("Shape mismatch among 3D Top-K log-prob tensors.")

    mask_bool = response_mask > 0
    k_idx = torch.arange(top_k, device=sis_topk_token_ids.device)
    valid_k_mask = k_idx.view(1, 1, top_k) < sis_topk_lengths.unsqueeze(-1)
    has_valid_k = sis_topk_lengths > 0

    # 1. Strictly check by token ID whether y_t belongs to proposal Top-K set V_K
    in_vk = ((sis_topk_token_ids == sampled_token_ids.unsqueeze(-1)) & valid_k_mask).any(dim=-1)
    eligible = mask_bool & has_valid_k & in_vk

    # 2. Sanitize invalid slots before subtracting to avoid (-inf) - (-inf) NaNs; compute log(M_hat_t) in FP32
    zeros_3d = torch.zeros_like(sis_topk_target_log_probs, dtype=torch.float32)
    tgt_topk_safe = torch.where(valid_k_mask, sis_topk_target_log_probs.float(), zeros_3d)
    prop_topk_safe = torch.where(valid_k_mask, sis_topk_proposal_log_probs.float(), zeros_3d)
    topk_log_ratio = tgt_topk_safe - prop_topk_safe
    neg_inf = torch.full_like(topk_log_ratio, float("-inf"))
    log_m_hat_raw = torch.where(valid_k_mask, topk_log_ratio, neg_inf).amax(dim=-1)
    zeros_2d = torch.zeros_like(log_m_hat_raw)
    safe_log_m_hat = torch.where(
        mask_bool & has_valid_k,
        log_m_hat_raw.clamp(-log_ratio_clamp, log_ratio_clamp),
        zeros_2d,
    )

    # 3. Acceptance probability p_acc = 1[y_t in V_K] * min(1, exp(log w_t - log M_hat_t))
    tgt_safe = torch.where(mask_bool, target_log_probs.float(), zeros_2d)
    prop_safe = torch.where(mask_bool, proposal_log_probs.float(), zeros_2d)
    raw_log_ratio = tgt_safe - prop_safe
    log_accept_prob = (raw_log_ratio - safe_log_m_hat).clamp(max=0.0)
    accept_prob = torch.where(eligible, torch.exp(log_accept_prob).clamp(0.0, 1.0), zeros_2d)

    # 4. Bernoulli draw (strictly under no_grad so randomness never enters autograd)
    sis_accepted = (torch.rand_like(accept_prob) < accept_prob) & eligible

    # 5. Monitoring metrics (aggregated over valid response tokens only)
    mask_f = mask_bool.float()
    valid_tokens = mask_f.sum().clamp(min=1.0)
    safe_raw_log_ratio = raw_log_ratio.clamp(-log_ratio_clamp, log_ratio_clamp)
    raw_w = torch.exp(safe_raw_log_ratio)
    tilde_w = torch.where(sis_accepted, torch.ones_like(raw_w), raw_w)
    sis_adj_log_ratio = torch.where(sis_accepted, zeros_2d, safe_raw_log_ratio)

    abs_dev = safe_raw_log_ratio.abs()
    abs_dev_sis = torch.where(sis_accepted, zeros_2d, abs_dev)
    masked_tilde_w = torch.where(mask_bool, tilde_w, zeros_2d)

    metrics = {
        "sis/accept_ratio": (sis_accepted.float() * mask_f).sum().item() / valid_tokens.item(),
        "sis/in_vk_ratio": (in_vk.float() * mask_f).sum().item() / valid_tokens.item(),
        "sis/m_hat_mean": (torch.exp(safe_log_m_hat) * mask_f).sum().item() / valid_tokens.item(),
        "sis/tilde_w_mean": (tilde_w * mask_f).sum().item() / valid_tokens.item(),
        "sis/tilde_w_max": masked_tilde_w.amax().item() if mask_bool.any() else 0.0,
        "sis/log_imp_dev_mean": (abs_dev * mask_f).sum().item() / valid_tokens.item(),
        "sis/log_imp_dev_sis_mean": (abs_dev_sis * mask_f).sum().item() / valid_tokens.item(),
        "actor/sis_adjusted_ppo_kl": (-sis_adj_log_ratio * mask_f).sum().item() / valid_tokens.item(),
    }
    return sis_accepted, metrics


def apply_sis_log_ratio(
    log_prob: torch.Tensor,      # [B, T], current policy log pi_theta(y_t) (requires_grad)
    old_log_prob: torch.Tensor,  # [B, T], proposal policy log pi_prop(y_t)
    sis_accepted: torch.Tensor,  # [B, T], bool, detached
) -> torch.Tensor:
    """Build SIS-adjusted effective log-ratio inside the policy loss (paper Eq. 40).

    - Accepted branch: log_prob - sg[log_prob], forward == 0 (ratio == 1), backward d/d(log_prob) == 1;
    - Rejected branch: log_prob - sg[old_log_prob], keeping the original importance ratio.
    """
    on_policy_log_ratio = log_prob - log_prob.detach()
    off_policy_log_ratio = log_prob - old_log_prob.detach()
    return torch.where(sis_accepted, on_policy_log_ratio, off_policy_log_ratio)


def compute_sis_reinforce_weights(
    log_prob: torch.Tensor,
    rollout_log_prob: torch.Tensor,
    sis_accepted: torch.Tensor,
    response_mask: torch.Tensor,
    is_threshold: float = 2.0,
    log_ratio_clamp: float = 20.0,
) -> torch.Tensor:
    """Bypass + REINFORCE mode (no internal PPO ratio): construct detached effective weights without double counting."""
    with torch.no_grad():
        mask_bool = response_mask > 0
        zeros = torch.zeros_like(log_prob, dtype=torch.float32)
        tgt_safe = torch.where(mask_bool, log_prob.float(), zeros)
        prop_safe = torch.where(mask_bool, rollout_log_prob.float(), zeros)
        log_ratio = (tgt_safe - prop_safe).clamp(-log_ratio_clamp, log_ratio_clamp)
        truncated_w = torch.exp(log_ratio).clamp(max=is_threshold)
        eff_w = torch.where(sis_accepted, torch.ones_like(truncated_w), truncated_w)
        return torch.where(mask_bool, eff_w, zeros)
```

<details><summary>Expand numerical invariant and boundary unit tests (verifies accepted-branch gradient, tail rejection, non-inference turn padding, and D_SIS ≤ D)</summary>

```python title="test_sis_core.py"
import math
import torch

from sis_core import (
    apply_sis_log_ratio,
    compute_sis_acceptance,
    compute_sis_reinforce_weights,
)


def test_sis_invariants() -> None:
    torch.manual_seed(42)

    # Construct 5 position types: [0] identical dist (must accept), [1] shifted candidate,
    # [2] outside V_K (must reject), [3] Agent non-inference turn (topk_len=0, must reject),
    # [4] Padding (with -inf to guard against NaN)
    sampled_ids = torch.tensor([[10, 20, 99, 30, 0]], dtype=torch.long)
    target_lp = torch.tensor([[-0.5, -1.2, -2.0, -0.8, float("-inf")]], dtype=torch.float32)
    proposal_lp = torch.tensor([[-0.5, -0.9, -1.8, -0.6, float("-inf")]], dtype=torch.float32)
    topk_ids = torch.tensor([[[10, 11, 12], [20, 21, 22], [31, 32, 33], [30, 31, 32], [0, 1, 2]]])
    topk_prop = torch.tensor([[
        [-0.5, -1.5, -2.0],
        [-0.9, -1.1, -2.5],
        [-0.4, -1.2, -2.0],
        [-0.6, -1.0, -2.0],
        [float("-inf"), float("-inf"), float("-inf")],
    ]])
    topk_tgt = torch.tensor([[
        [-0.5, -1.5, -2.0],
        [-1.2, -0.5, -2.5],
        [-0.2, -1.2, -2.0],
        [-0.8, -1.0, -2.0],
        [float("-inf"), float("-inf"), float("-inf")],
    ]])
    topk_lens = torch.tensor([[3, 3, 3, 0, 0]], dtype=torch.int32)
    resp_mask = torch.tensor([[1, 1, 1, 1, 0]], dtype=torch.bool)

    accepted, metrics = compute_sis_acceptance(
        sampled_ids, target_lp, proposal_lp,
        topk_ids, topk_prop, topk_tgt, topk_lens, resp_mask,
    )
    assert bool(accepted[0, 0]) is True
    assert bool(accepted[0, 2]) is False  # y_t not in V_K
    assert bool(accepted[0, 3]) is False  # non-inference turn (topk_len=0)
    assert bool(accepted[0, 4]) is False  # padding
    assert all(math.isfinite(v) for v in metrics.values())
    assert metrics["sis/log_imp_dev_sis_mean"] <= metrics["sis/log_imp_dev_mean"] + 1e-12

    # Verify forward ratio and backward gradient invariants of apply_sis_log_ratio
    lp_grad = torch.tensor([[-0.5, -1.2, -2.0, -0.8, 0.0]], requires_grad=True)
    old_lp = torch.tensor([[-0.5, -0.9, -1.8, -0.6, 0.0]])
    forced_acc = torch.tensor([[True, False, False, False, False]])
    adv = torch.tensor([[1.5, 2.0, -1.0, 0.5, 0.0]])

    eff_ratio = torch.exp(apply_sis_log_ratio(lp_grad, old_lp, forced_acc))
    assert math.isclose(eff_ratio[0, 0].item(), 1.0, abs_tol=1e-6)
    assert math.isclose(eff_ratio[0, 1].item(), math.exp(-0.3), rel_tol=1e-6)

    loss = (-(eff_ratio * adv) * resp_mask.float()).sum()
    loss.backward()
    assert lp_grad.grad is not None
    assert math.isclose(lp_grad.grad[0, 0].item(), -1.5, abs_tol=1e-6)
    assert math.isclose(lp_grad.grad[0, 1].item(), -math.exp(-0.3) * 2.0, rel_tol=1e-6)

    rf_w = compute_sis_reinforce_weights(lp_grad, old_lp, forced_acc, resp_mask, is_threshold=2.0)
    assert math.isclose(rf_w[0, 0].item(), 1.0, abs_tol=1e-6)
    assert math.isclose(rf_w[0, 1].item(), math.exp(-0.3), rel_tol=1e-6)
    assert rf_w[0, 4].item() == 0.0
```

</details>

## References

1. Yu Li, Xiuyu Li, Mingyang Yi, Jiaxing Wang, Liangxu Zhang, Zhaolong Xing, Zhen Chen. **[Turning Off-Policy Tokens On-Policy: A Plug-in Approach for Improving LLM Alignment](https://arxiv.org/abs/2607.04728)**. arXiv:2607.04728v2, 2026. — Introduces Selective Importance Sampling (SIS), Top-$K$ envelope approximation (Algorithm 1), Propositions 1–3, Theorem 1, the stop-gradient substitution form (Eq. 40), and dense/MoE evaluations.
2. Zhihong Shao, Peiyi Wang, Qihao Zhu, et al. **[DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)**. arXiv:2402.03300, 2024. — Introduces the GRPO objective and group-relative advantage estimation, a primary baseline for SIS plug-in integration.
3. Qiying Yu, Zheng Zhang, Ruofei Zhu, et al. **[DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476)**. arXiv:2503.14476, 2025. — Proposes Clip-Higher, Dynamic Sampling, and Token-Level Loss, which yield additive gains when paired with SIS.
4. Chujie Zheng, Shixuan Liu, Mingze Li, et al. (Qwen Team). **[Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071)**. arXiv:2507.18071, 2025. — Proposes sequence-level geometric-mean importance ratios (GSPO), informing the analysis of log-ratio replacement prior to sequence aggregation.
5. Guangming Sheng, Chi Zhang, Zilingfeng Ye, et al. **[HybridFlow: A Flexible and Efficient RLHF Framework](https://arxiv.org/abs/2409.19256)** & **[verl-project/verl](https://github.com/verl-project/verl)**. EuroSys 2025 / GitHub (source audit based on main commit `24385f9`, 2026-12-09). — Source reference for Decoupled/Bypass dual modes and Rollout Correction across `verl/trainer/ppo/core_algos.py`, `rollout_corr_helper.py`, `v1/trainer_base.py`, and `workers/utils/losses.py`.
6. Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, et al. **[Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)** & **[vLLM Documentation](https://docs.vllm.ai/)**. SOSP 2023. — Specification source for vLLM's inference-side Top-$K$ log-probability interface `SamplingParams(logprobs=k)`.
7. Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, et al. **[SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104)** & **[SGLang Documentation](https://docs.sglang.ai/)**. NeurIPS 2024. — Specification source for SGLang's inference-side Top-$K$ log-probability interface (`return_logprob` and `top_logprobs_num`).
