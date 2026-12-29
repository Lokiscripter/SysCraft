---
title: "Asynchronous RL System Architectures Compared: verl, AReaL, ROLL, NeMo-RL, and Miles"
subtitle: "Straggler bubbles, colocated partial-rollout asynchrony, Bypass Mode, Missing Old Logits repair, and execution flows across five open-source frameworks"
keywords: ["Async RL", "verl", "Off-Policy", "GRPO", "Train-Infer Consistency"]
summary: "Long chain-of-thought reasoning and multi-turn agentic RL create rollout tail latencies that stall synchronous colocated training behind a few slow trajectories. This article compares colocated partial-rollout asynchrony with disaggregated full asynchrony, explains Bypass Mode and Missing Old Logits repair for multi-version trajectories, and compares verl, AReaL, ROLL, NeMo-RL, and Miles against upstream source code."
sourceUpdated: "2026-12-29"
---

In LLM reinforcement learning (RLHF, RLVR, and agentic RL), rollout generation accounts for $70\%$ to $90\%$ of step wall-clock time. Once responses scale from hundreds of tokens to tens of thousands of reasoning tokens, or require multi-turn tool calls and container sandboxes, synchronous colocated training stalls on long-tail bubbles and cluster scaling limits.

Five open-source frameworks address this bottleneck with distinct designs: `verl`, `AReaL`, `ROLL`, `NeMo-RL`, and `Miles` (forked from `Slime`). This article quantifies straggler bubbles, explains colocated partial-rollout asynchrony, staleness flow control, Bypass Mode, and Missing Old Logits repair, compares each framework's upstream execution flow, and concludes with GPU sizing and debugging checks.

## 1. Why Synchronous Colocated RL Stalls on Long-Tail Workloads

### 1.1 Three Orthogonal Axes and the Four-Quadrant Deployment Matrix

Evaluating async RL architectures requires keeping physical placement, execution ordering, and policy alignment distinct.

The first axis is **Colocated vs. Disaggregated**, which defines physical resource placement. Colocated systems time-slice one GPU pool between training and inference. Disaggregated systems assign separate GPU pools to rollout and training and exchange trajectories and weights over the network.

The second axis is **Synchronous vs. Asynchronous**, which defines execution ordering. Synchronous loops block step $k+1$ rollout until step $k$ training and weight updates finish. Asynchronous loops allow trajectory generation to cross single-step batch boundaries, either through concurrent pools or through colocated watermark over-provisioning with cross-step partial rollout continuation.

The third axis is **On-Policy vs. Off-Policy**, which defines distributional alignment between the behavior policy $\pi_{\text{rollout}}$ and the updated policy $\pi_\theta$. Asynchronous execution always introduces off-policy lag, whereas off-policy drift does not require asynchrony. For instance, synchronous colocated GRPO already goes off-policy on the second mini-batch inside a single global step.

| Placement Topology | Synchronous (Barrier-Blocked) | Asynchronous (Cross-Step Streaming / Concurrent) |
| :--- | :--- | :--- |
| **Colocated (Time-Sliced)** | High per-GPU utilization on short prompts with zero lag ($\tau=0$), but weak large-cluster scaling from tail stalls and offload overhead | **Approximate partial-rollout asynchrony** (e.g., `verl` `colocate_async`): training and inference alternate in time, while watermark over-provisioning, batch cutoff, and cross-version resume flatten straggler tails without static GPU splitting |
| **Disaggregated (Dedicated Pools)** | Severe mutual idle waiting across pools, rarely used in practice | **Disaggregated full asynchrony**: independent rollout and trainer scaling with true compute overlap and high cluster throughput, requiring backpressure flow control, cross-cluster weight sync, and off-policy correction |

### 1.2 Quantifying Straggler Bubbles and Four Asynchronous Regimes

The direct cause of synchronous colocated stalls is the **straggler bubble**. Let a global batch hold $N$ trajectories with individual generation times $T_i$, training time $T_{\text{train}}$, and weight reshard/offload switching overhead $T_{\text{reshard}}$. Under a synchronous barrier, the slowest trajectory dictates step latency:

$$
T_{\text{step}}^{\text{sync}} = \max_{1 \le i \le N} T_i + T_{\text{train}} + T_{\text{reshard}}
$$

Let $\bar{T} = \frac{1}{N}\sum_{i=1}^{N} T_i$ be the mean generation time and $T_{\max} = \max_i T_i$ the tail latency. Even when all requests launch concurrently, inference pool utilization during rollout cannot exceed $\bar{T} / T_{\max}$. The resulting idle tail bubble fraction is:

$$
\text{Bubble}_{\text{tail}} = 1 - \frac{\bar{T}}{T_{\max}}
$$

In long-CoT math reasoning and sandboxed coding tasks, median responses often sit around $2\text{K}$–$4\text{K}$ tokens while a few hard prompts reach $32\text{K}$ tokens or multi-minute environment timeouts. When $T_{\max}$ reaches $5\times$–$10\times$ $\bar{T}$, over $80\%$ of rollout GPUs wait for the final few trajectories. **Adding more colocated GPUs cannot shorten autoregressive decode latency for one straggler sequence.** It only leaves more GPUs idle together.

![Execution timelines and idle bubble comparison across Synchronous Colocated, One-Step Off-Policy, and Fully Async Partial Rollout](./assets/async-rl-paradigm-evolution.svg)

Current RL systems use four architectures to reduce these bubbles.

The first is the **Synchronous Colocated Baseline**. One shared pool runs Rollout → Reshard → Train serially with zero staleness ($\tau = 0$), absorbing full tail bubbles and offload pauses.

The second is **Colocated Asynchrony** (approximate partial rollout, such as `verl` `colocate_async`). One shared GPU pool still alternates between Rollout and Train, while rollout holds a multi-batch in-flight watermark (such as `watermark_batches = 2`). Once one full training batch finishes, the controller aborts remaining long-tail requests, retains their prefixes and per-token `rollout_log_probs`, runs training, and resumes unfinished sequences under updated weights.

The third is **One-Step Off-Policy Disaggregation**. Separate rollout and trainer pools overlap step $k+1$ generation with step $k$ training. This requires minimal code changes and hides $T_{\text{train}}$, yet batch-level tail barriers remain and lag stays fixed at one step.

The fourth is **Fully Asynchronous Disaggregated Streaming with Partial Rollout**. Rollout workers stream finished samples or groups into a data plane while trainers consume mini-batches and sync weights periodically. At weight-sync boundaries, engines abort long in-flight traces, keep generated prefixes, and resume via KV prefill under newer weights. This removes both batch-tail barriers and serial rollout-train waiting.

### 1.3 How Colocated Asynchrony Works: Approximate Partial Rollout

Engineers encountering `verl` V1's `colocate_async` often ask how a single GPU pool counts as asynchronous. Because training and inference share the same GPUs, forward/backward passes and autoregressive decoding cannot overlap on hardware. Yet `colocate_async` often approaches disaggregated full-async throughput on long-CoT workloads.

The timeline explains why: **colocated asynchrony is an approximate partial-rollout mechanism**. Instead of hiding $T_{\text{train}}$ behind a dedicated rollout pool, it pairs watermark over-provisioning, immediate batch cutoff, and cross-step partial rollout continuation. Each step's rollout wait drops from the 100th-percentile maximum down toward the median of the over-provisioned pool.

```mermaid
%% caption: Colocated async (colocate_async) cycle: watermark over-provisioning and batch cutoff realize approximate partial-rollout asynchrony
flowchart LR
    A["1. Watermark Over-Provisioning<br/>Keep W × B groups in flight (e.g. 2B)<br/>Active weights v_k"] --> B{"B groups finished?"}
    B -- "No: refill freed slots" --> A
    B -- "Yes: cut off tail immediately" --> C["2. Abort & Sleep<br/>Retain unfinished prefixes & per-token log_probs<br/>Release inference KV cache"]
    C --> D["3. Colocated Train Step<br/>Update actor on ready B groups<br/>Weights v_k → v_k+1"]
    D --> E["4. Wake & Weight Sync<br/>Wake hybrid replicas with v_k+1<br/>Rebuild prefix KV via prefill"]
    E --> F["5. Cross-Version Resume & Refill<br/>Finish prior stragglers under v_k+1<br/>Combine with new prompts for next batch B"]
    F --> B
```

Order statistics quantify this gain directly. Suppose one training step requires $B$ prompt groups. Under synchronous colocated execution, rollout dispatches $B$ groups and blocks until the slowest finishes ($T_{(B:B)}$), leaving most GPUs idle during the tail. Under colocated asynchrony, rollout keeps $M = W \cdot B$ groups in flight (typically $W = 2$). The moment the fastest $B$ groups finish, the controller issues `abort` and switches to training. Per-step rollout time drops from the batch maximum $T_{(B:B)}$ to the order statistic $T_{(B:WB)}$ (near the median $T_{\text{p50}}$ at $W = 2$), spreading multi-minute stragglers across multiple steps.

`verl`'s official 4-node Qwen3.5-35B-A3B benchmark (DAPO-Math-17k, max response length $32\text{K}$, 150 steps) confirms this effect. On the same 4-node budget, synchronous `sync` takes $22.79\text{ h}$ at $12{,}053\text{ tok/s}$. **`colocate_async` on 4 hybrid nodes cuts runtime to $14.72\text{ h}$ ($-35.4\%$) and lifts throughput to $18{,}852\text{ tok/s}$ ($+56.4\%$)**. That nearly matches `separate_async` on 2 trainer plus 2 rollout nodes ($14.10\text{ h}$ at $18{,}829\text{ tok/s}$).

Three structural properties distinguish colocated asynchrony from disaggregated full async.

First, speedup comes from cutting the straggler tail rather than overlapping training with rollout. The loop remains serial (`Rollout cutoff → Sleep/Switch → Train → Wake/Update`). When $T_{\text{train}}$ consumes a large share of step time (very large batches or multiple PPO epochs), colocated async cannot hide training. When rollout takes $75\%$–$90\%$ of wall-clock time, however, cutting the tail recovers most of the lost utilization without static GPU split tuning.

Second, rollout cannot outpace training without bound. In `colocate_async`, inference replicas wake only while the trainer blocks inside `sample()`. Once $B$ groups finish, inference sleeps immediately, so no extra `max_outstanding_batches` cap is needed as in `separate_async`.

Third, colocated async still produces multi-version stitched trajectories that break trainer-side `old_log_prob`. Even though weights synchronize every step (`parameter_sync_step = 1`), aborted stragglers span multiple checkpoints $v_k \to v_{k+1} \to \dots$ (`trajectory_spans >= 2`). Once partial rollout is enabled in either colocated or disaggregated mode, one trajectory no longer comes from one checkpoint. That makes **Bypass Mode** and **Missing Old Logits** (Section 2.4) mandatory considerations.

## 2. Four Core Design Axes of Asynchronous RL Systems

Although the five open-source frameworks differ in control planes and transports, all of them solve four problems: staleness flow control, partial rollout assembly, weight synchronization transport, and off-policy `old_log_prob` correction across multi-version trajectories.

### 2.1 Decoupling, Flow Control, and Staleness Bounds

Decoupling generation from training exposes two opposite failure modes.

The first failure mode is strict FIFO head-of-line blocking. If the trainer waits for every prompt group from step $k$ before advancing, one stuck sandbox or slow sequence blocks completed groups from steps $k+1$ and $k+2$.

The second failure mode is unbounded rollout lookahead and host memory exhaustion. In disaggregated pools without trainer backpressure, a faster rollout fleet dispatches epochs continuously. Queues fill with stale trajectories that exhaust host RAM and destabilize policy updates.

Async systems pair a **sample-level consumption window** with a **version-level backpressure gate**.

For sample consumption, systems use an **Expandable Watermark Sliding Window**. The controller assigns each dispatched prompt group a monotonic watermark ID and tracks a contiguous consumed cursor $\text{cursor}$ plus a sparse consumed set. Under normal flow, the trainer picks ready groups inside $[\text{cursor}+1,\; \text{cursor}+1+\alpha G)$ ($G$ is groups per step, $\alpha \approx 1.2$). When unconsumed groups inside the window fall below $G$ (structural starvation), the window expands rightward up to the highest dispatched watermark. This bypasses slow groups without oscillating until the straggler finishes and advances the cursor.

For version backpressure, define staleness as $\tau = v_{\text{train}} - v_{\text{rollout}}$, where $v_{\text{train}}$ is the live trainer version and $v_{\text{rollout}}$ is the sampling version. Whether enforced via a multi-upstream frontier $\text{frontier} = \min(\text{source}, \text{capability}, \text{training})$ or via in-flight watermarks and `max_off_policy_threshold` (as in `AReaL` and `verl`), the gate keeps every trained trace within $\tau \le \tau_{\max}$. On violation, it applies an explicit policy: **drop/retry** or **blocking wait**.

### 2.2 Partial Rollout and Multi-Version Trajectory Assembly

Relaxing batch order does not address ultra-long sequences still decoding at a weight-sync or colocated-switch boundary. Waiting for in-flight requests reintroduces tail stalls. Canceling and discarding them wastes compute and creates **length bias**, skewing updates toward short responses and weakening long reasoning.

**Partial Rollout (interruptible pause-and-resume)** resolves both issues:

1. At weight sync (or when colocated async fills a batch), the controller sends `abort` or `pause_generation` to inference servers.
2. Inference engines retain each unfinished trace's generated tokens and per-token log-probabilities $\log \mu_{\text{rollout}}^{(v_k)}(a_t \mid s_t)$, then flush old KV cache entries.
3. The trainer updates parameters and pushes new weights $v_{k+1}$ to the inference fleet.
4. Inference engines rebuild KV caches over the retained prefix via prefill, continue decoding under $v_{k+1}$, and log $\log \mu_{\text{rollout}}^{(v_{k+1})}(a_t \mid s_t)$ for the new segment.

One fast prefill pass avoids minutes of tail waits and preserves long-chain samples. Because one trajectory can now cross multiple weight versions (`trajectory_spans > 1`), the trainer must keep per-token `rollout_log_probs` instead of assuming one static checkpoint.

### 2.3 Weight Synchronization Transports: Full NCCL, Sparse Delta, and P2P RDMA

Colocated runs sync weights inside one node. Disaggregated async clusters must transfer tens of billions to a trillion parameters (especially for MoE models) across inter-node fabrics, where weight sync itself can become the bottleneck. Current frameworks use four transport paths.

The first is **Single-Sender Full Broadcast** (All-Gather + Rank-0 NCCL). The trainer gathers full tensors and broadcasts the entire model from rank 0 to every rollout worker. It is simple to implement, but rank 0's link limits bandwidth and every worker receives the full model even when TP/PP/EP needs only a shard.

The second is **Shard-Local Sparse Delta Sync** (`delta_sharded`). Under typical RL learning rates, $97\%$–$99\%$ of BF16 weight bytes remain unchanged between consecutive steps. Each trainer rank diffs its local shard against a pinned-CPU snapshot and sends only changed `(position, value)` pairs losslessly, cutting transfer volume by an order of magnitude.

The third is **Sharded Point-to-Point Direct Write** (`sharded_p2p` or P2P RDMA). This removes trainer-side all-gather and cross-cluster NCCL groups. Each rollout worker advertises its `RolloutLayout` (TP/PP/EP ownership), and trainer ranks write matching slices directly into rollout staging buffers via NIXL/UCX or RDMA. On Qwen3-235B-A22B, `verl`'s `sharded_p2p` cuts sync time from $21.7\text{ s}$ (full NCCL) to $6.35\text{ s}$. `Miles` uses P2P RDMA to refit trillion-parameter models in seconds.

The fourth is **Intra-Node Zero-Copy** (CUDA IPC). In colocated or hybrid-switch deployments, `torch_memory_saver` or CUDA IPC handles pass GPU weight pointers directly without host staging.

### 2.4 Multi-Version Trajectories and Bypass Mode: Missing Old Logits and Repair Methods

A frequent algorithmic error in async RL (both `colocate_async` and disaggregated full async) is keeping the synchronous habit of recomputing `old_log_prob` with a trainer forward pass.

In synchronous on-policy RL, one frozen checkpoint generates the entire batch. A trainer forward pass at least matches that checkpoint version, leaving only inference-vs-training kernel differences. Once **Partial Rollout** is active, that assumption fails.

First, one trajectory contains segments from multiple weight versions. Tokens $1\dots m$ come from inference distribution $\mu_{v_k}$ under weights $v_k$, while resumed tokens $m+1\dots T$ come from $\mu_{v_{k+1}}$ (or even $v_{k+2}$).

Second, a single trainer forward pass produces inaccurate `old_log_prob` values. When the trajectory reaches the trainer, the actor holds one newer checkpoint $v_{\text{async}}$ (or live $\theta$) while earlier weights $v_k$ have been overwritten. Evaluating the stitched trace under one newer checkpoint cannot recover each segment's true sampling distribution and mixes engine mismatch with policy lag.

Therefore, for multi-version stitched trajectories, only the per-token `rollout_log_probs` ($\mu_{\text{old}}$) logged by the inference engine during generation are exact behavior probabilities.

![Multi-version partial rollout trajectory assembly and Decoupled vs Bypass three-policy off-policy correction](./assets/async-rl-staleness-three-policy-correction.svg)

Guan et al. formalize this failure mode in ***Missing Old Logits in Asynchronous Agentic RL: Semantic Mismatch and Repair Methods for Off-Policy Correction*** (`arXiv:2605.12070`, 2026) as the **Missing Old Logits** problem.

The ideal decoupled formulation for heterogeneous RL (see [Logprobs, Importance Sampling, and Train-Infer Consistency](/post/rl-importance-ratio-grpo-variants-consistency) and [Selective Importance Sampling (SIS)](/post/selective-importance-sampling-off-policy-rl)) uses three policies. Let $\mu_{\text{old}}$ be the inference policy at version $\text{old}$, let $\pi_{\text{old}}$ be the trainer policy at that **same version $\text{old}$**, and let $\pi_\theta$ be the current trainable policy. The total importance ratio factors into two distinct terms:

$$
r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\mu_{\text{old}}(a_t \mid s_t)} = \underbrace{\frac{\pi_{\text{old}}(a_t \mid s_t)}{\mu_{\text{old}}(a_t \mid s_t)}}_{r_d\text{ (same-version train-infer discrepancy)}} \times \underbrace{\frac{\pi_\theta(a_t \mid s_t)}{\pi_{\text{old}}(a_t \mid s_t)}}_{r_s\text{ (same-engine policy staleness)}}
$$

Because $r_d$ and $r_s$ control separate error sources, the unified Masked Importance Sampling (MIS) view applies different constraints to each:

$$
\mathrm{MIS}_t = \underbrace{M_{[1/c,\, c]}(r_d)}_{\text{strict symmetric mask for numerical mismatch}} \cdot \underbrace{\Big(\mathbb{I}\{\hat{A}_t \ge 0\}\mathbb{I}\{r_s \le 1+\epsilon_{\text{high}}\} + \mathbb{I}\{\hat{A}_t < 0\}\mathbb{I}\{r_s \ge 1-\epsilon_{\text{low}}\}\Big)}_{\text{advantage-sign-dependent asymmetric PPO clipping}}
$$

Under async updates and partial rollouts, the historical trainer logits $\pi_{\text{old}}$ are missing. Many decoupled implementations substitute the available trainer forward pass $\pi_{\text{async}}$ (with $\theta \ge \text{async} \ge \text{old}$). Although $(\pi_{\text{async}} / \mu_{\text{old}}) \cdot (\pi_\theta / \pi_{\text{async}}) = \pi_\theta / \mu_{\text{old}}$ holds algebraically, **both factors lose their intended semantics (semantic entanglement)**.

First, $r_d^{\text{proxy}} = \pi_{\text{async}} / \mu_{\text{old}}$ mixes engine mismatch with multi-step policy drift, worst on early partial-rollout segments. A strict symmetric mask $M_{[1/c, c]}$ then rejects valid stale tokens, or engineers loosen $c$ and admit numerical noise. Second, $r_s^{\text{proxy}} = \pi_\theta / \pi_{\text{async}}$ understates true staleness and collapses to $1$ on the first mini-batch, disabling PPO's asymmetric trust-region clip. **Proposition 1** in `arXiv:2605.12070` also proves that probability interpolation proxies (`linear_prox`: $\pi_{\text{prox}} = \alpha \mu_{\text{old}} + (1-\alpha)\pi_\theta$, or log-linear interpolation as in A-3PO) only re-parameterize the clipping bounds of $r_t(\theta) = \pi_\theta / \mu_{\text{old}}$ rather than recovering $\pi_{\text{old}}$.

```mermaid
%% caption: How multi-version partial rollouts trigger Missing Old Logits and the three engineering repair paths
flowchart TD
    T["Multi-Version Partial Rollout Trajectory<br/>Seg 1: μ(v_k) logged rollout_logp + Seg 2: μ(v_k+1)"] --> Q{"How to construct old_log_prob?"}
    Q -- "Legacy: recompute π_async on trainer" --> F["Missing Old Logits Entanglement<br/>r_d mixes staleness, r_s understates lag<br/>Extra forward pass + CPU weight swaps"]
    Q -- "Practical Default: Bypass Mode" --> B["Anchor π_old ≡ μ_old (rollout_log_probs)<br/>Skip inaccurate trainer old_logp pass<br/>Apply Clip / TIS / CISPO on r = π_θ / μ_old"]
    Q -- "Exact Recovery (arXiv:2605.12070)" --> E["Recover True Historical π_old<br/>1) Snapshot version switching<br/>2) Dedicated old-logit model overlap<br/>3) Pre-sync interrupt & compute"]
    Q -- "Low-Cost Approx (arXiv:2605.12070)" --> W["Revised PPO-EWMA<br/>Staleness-aware decay β_prox ≈ W/(W+2)<br/>Auto-reset θ_prox ← θ when ρ_t below τ"]
```

#### Bypass Mode: Anchoring Directly on `rollout_log_probs`

In `colocate_async` and multi-version partial-rollout pipelines, **Bypass Mode** (`bypass_mode=True` or `use_rollout_log_probs=True`) is the practical default. One trainer checkpoint cannot compute exact $\pi_{\text{old}}$ across multi-version segments. Recomputing `old_log_prob` wastes a full no-grad forward pass—plus $N$ `save_model_to_cpu` and $2(N-1)$ `restore_model_from_cpu` weight swaps across $N$ mini-batches in `verl` `separate_async`—while producing entangled ratios.

**Bypass Mode** sets $\pi_{\text{old}} \equiv \mu_{\text{old}} = \pi_{\text{rollout}}$ and skips the inaccurate trainer pass. The denominator stays faithful to each segment's recorded sampling distribution. The trainer feeds $r_t(\theta) = \pi_\theta(a_t \mid s_t) / \mu_{\text{old}}(a_t \mid s_t)$ directly into PPO/GRPO clipping, TIS/RS, CISPO, or [Score Centering](/post/score-centering-off-policy-rl-gradient), paired with [Rollout Routing Replay (R3)](/post/moe-rl-routing-replay-r2-r3) for MoE models.

> [!IMPORTANT]
> Reusing `rollout_log_probs` as the denominator (Bypass Mode) does **not** remove the trainer's differentiable forward pass. The trainer still runs one full forward pass to compute the numerator $\log \pi_\theta(a_t \mid s_t)$ with gradients. Bypass Mode skips only the extra no-grad forward pass for inaccurate $\pi_{\text{old}}$ and CPU weight snapshot swaps, while keeping the denominator anchored to the true sampling distribution.

#### Three Exact Strategies to Recover Historical Old Logits

Bypass Mode merges discrepancy masking ($r_d$) and staleness clipping ($r_s$) into one ratio $r_t(\theta)$ under one threshold. To restore strict separation without semantic entanglement, `arXiv:2605.12070` evaluates three exact acquisition strategies for true $\pi_{\text{old}}$.

The first strategy is snapshot-based version tracking. Host RAM retains historical weight snapshots, and the trainer reloads each segment's exact generating version to compute true $\pi_{\text{old}}$. Accuracy is highest, but I/O and memory costs are steep. On Qwen3-30B-A3B, it consumes $76.4\text{ GB}$ of CPU RAM, adds $14.2\text{ s}$ per switch, and adds $150\text{ s}$ of extra runtime.

The second strategy is a dedicated old-logit model. A forward-only actor partition overlaps old-logit evaluation with gradient updates. Net speedup depends strongly on the GPU split: the paper reports $-6.8\%$ runtime at a $1:2$ split, versus $+7.17\%$ overhead at $1:3$.

The third strategy is synchronization via partial rollout interruption. Right before weights advance from $v \to v+1$, the scheduler interrupts rollout workers and temporarily repurposes those GPUs via Ray to compute exact $\pi_v$ on partial prefixes before overwriting $v$. This avoids snapshot storage at the cost of sync pauses and reconfiguration overhead.

#### Low-Cost Approximate Decoupling: Revised PPO-EWMA

As a lower-cost alternative, `arXiv:2605.12070` introduces **Revised PPO-EWMA**. It maintains an exponentially weighted moving average parameter anchor $\theta_{\text{prox}}^{(t)}$ as $\pi_{\text{prox}}$, setting $r_d = \pi_{\text{prox}}/\mu_{\text{old}}$ and $r_s = \pi_\theta/\pi_{\text{prox}}$.

Two async refinements stabilize the anchor. First, a staleness-window decay $\beta_{\text{prox}} \approx W_{\text{stale}} / (W_{\text{stale}} + 2)$ centers $\theta_{\text{prox}}$ near the middle of the asynchronous version window. Second, when active Train-Infer Mask retention $\rho_t$ drops below $\tau$ (default $\tau = 0.9$), the trainer resets $\theta_{\text{prox}}^{(t)} \leftarrow \theta^{(t)}$ to stop token retention from collapsing. On Qwen3-4B and Qwen3-30B-A3B across $\tau^2$-Bench and VitaBench, Revised PPO-EWMA outperforms naive Decoupled PPO ($\pi_{\text{async}}$) and `linear_prox` while approaching Snapshot accuracy. On 30B MoE, it uses $15.2\text{ GB}$ of CPU RAM (vs. $76.4\text{ GB}$) and adds $34\text{ s}$ (vs. $150\text{ s}$).

The table below compares all four `old_log_prob` strategies under partial rollout:

| Strategy | Denominator / Anchor Construction | Multi-Version Semantic Fidelity | Extra Memory & Compute Cost | Best-Fit Regime |
| :--- | :--- | :--- | :--- | :--- |
| **Trainer Recompute $\pi_{\text{async}}$ (Naive Decoupled)** | Recompute `old_logp` with current or window-start trainer weights | **Corrupted** (Missing Old Logits entangles $r_d$ and $r_s$) | High (extra no-grad forward + CPU weight swaps) | Strictly synchronous $\tau=0$ only, **avoid under async partial rollout** |
| **Bypass Mode (2-Policy Anchor)** | $\pi_{\text{old}} \equiv \mu_{\text{old}}$ (direct `rollout_log_probs`) | **Exact behavior probabilities**, shares one constraint for $r_d \cdot r_s$ | **Lowest (zero extra forward, zero snapshot swaps)** | **Default choice for `colocate_async` and high-throughput full async** |
| **Revised PPO-EWMA (Approx. Decoupled)** | EWMA weights $\theta_{\text{prox}}$ ($\beta \approx \frac{W}{W+2}$ + mask auto-reset) | Tracks version-window center, preserves dual-constraint benefits | Moderate-low (single lightweight proxy, no multi-version reloads) | High-staleness agentic RL / MoE where separate $r_d$ and $r_s$ tuning matters |
| **Exact Old-Logit Recovery (Snapshot / Dedicated / Interrupt)** | Recompute exact $\pi_{\text{old}}$ per segment's true historical version $v_k$ | **Exact** (restores ideal two-factor decomposition) | Very high (host RAM snapshots / GPU partition / sync stalls) | Controlled baselines and high-sensitivity algorithmic ablations |

In **Decoupled three-policy mode** (with exact $\pi_{\text{old}}$ or PPO-EWMA $\pi_{\text{prox}}$ as $\pi_{\text{anchor}}$), combining truncated importance sampling (TIS) and rejection-sampling mask $M_t \in \{0, 1\}$ gives:

$$
w_t = \min\!\left(\frac{\pi_{\text{anchor}}(a_t \mid s_t)}{\mu_{\text{old}}(a_t \mid s_t)},\; C_{\max}\right), \qquad r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\text{anchor}}(a_t \mid s_t)}
$$

$$
\mathcal{L}_{\text{async}}(\theta) = -\mathbb{E}\!\left[M_t \cdot \mathrm{sg}(w_t) \cdot \min\!\big(r_t(\theta)\hat{A}_t,\; \mathrm{clip}(r_t(\theta), 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}})\hat{A}_t\big)\right]
$$

In **Bypass two-policy mode** (`old_logp=None`, setting $\pi_{\text{anchor}} \equiv \mu_{\text{old}}$), $w_t \equiv 1$ and $r_t(\theta) = \pi_\theta(a_t \mid s_t) / \mu_{\text{old}}(a_t \mid s_t)$ enters the clipped surrogate directly. The minimal PyTorch snippet below implements both modes with exact gradient and mask boundaries:

```python title="async_rollout_correction_loss.py"
import torch


def async_ppo_loss(
    new_logp: torch.Tensor,
    rollout_logp: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    old_logp: torch.Tensor | None = None,
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    tis_cap: float = 2.0,
    rs_bounds: tuple[float, float] = (0.5, 2.0),
) -> torch.Tensor:
    """Compute decoupled (3-policy) or bypass (2-policy) async PPO/GRPO loss."""
    # Bypass mode (old_logp is None): anchor directly on rollout_logp to avoid
    # Missing Old Logits corruption across multi-version partial rollouts.
    anchor_logp = rollout_logp.detach() if old_logp is None else old_logp.detach()
    # Importance ratio between behavior policy and proximal anchor (stop-grad)
    log_is = (anchor_logp - rollout_logp.detach()).clamp(-20.0, 20.0)
    is_ratio = torch.exp(log_is)
    is_weight = is_ratio.clamp(max=tis_cap)

    # Rejection-sampling mask excludes extreme off-policy tokens
    rs_low, rs_high = rs_bounds
    valid_mask = response_mask * (is_ratio >= rs_low) * (is_ratio <= rs_high)

    # Policy update ratio carries gradients exclusively through new_logp
    log_ratio = (new_logp - anchor_logp).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    surr1 = ratio * advantages
    surr2 = ratio.clamp(1.0 - clip_low, 1.0 + clip_high) * advantages

    token_loss = -is_weight * torch.minimum(surr1, surr2)
    denom = valid_mask.sum().clamp_min(1.0)
    return (token_loss * valid_mask).sum() / denom
```

## 3. Architecture and Execution Flows of Five Open-Source Async RL Frameworks

Based on upstream `main` snapshots verified in December 2026, the subsections below trace each framework's control plane, data plane, partial rollout mechanism, and weight synchronization path.

### 3.1 verl: From One-Step Off and Fully Async to V1 TransferQueue Async

`verl` (`volcengine/verl`) progressed through four async stages.

First, PRs `#1138` and `#2124` introduced Async Servers and `AgentLoop`. They replaced blocking SPMD generation with async HTTP/AsyncLLM servers and added `AgentLoopBase` / `AgentLoopManager` for multi-turn tool calls and request-level balancing inside the colocated loop.

Second, PR `#2231` added One-Step Off-Policy disaggregation. It split rollout and training onto separate pools with a one-step offset, hiding training latency behind the next rollout while keeping batch-level straggler stalls.

Third, PR `#2981` added V0 `fully_async_policy` (now archived in `verl-recipe`). It split execution into `Rollouter`, `MessageQueue`, `Trainer`, and `ParameterSynchronizer`, exposing four regimes via three knobs:

- `trigger_parameter_sync_step = 1, staleness_threshold = 0` runs a disaggregated on-policy pipeline.
- `trigger_parameter_sync_step > 1, staleness_threshold = 0` runs streaming multi-mini-batch local updates with start and end boundary waits.
- `staleness_threshold > 0, partial_rollout = False` pre-generates stale samples to remove initial waits while still draining active tasks at sync time.
- `staleness_threshold > 0, partial_rollout = True` aborts in-flight rollouts at sync time and resumes them afterward, removing active-tail waits.

Fourth, PR `#5401` (`docs/advance/v1_async_trainer.md`) unified async training into `verl.trainer.main_ppo` on `main`. **TransferQueue** replaces V0 `MessageQueue` for distributed tensor storage, removing driver host-memory and serialization bottlenecks.

![verl V1 asynchronous execution flow across AgentLoopManagerTQ, FullyAsyncLLMServerClient, StreamingDataloaderAsync, TransferQueue, Rollout Correction, and CheckpointEngine](./assets/async-rl-verl-flow.svg)

Four mechanisms define `verl`'s V1 async trainer.

First, it unifies `colocate_async` and `separate_async` with hybrid GPU lending. `colocate_async` runs colocated watermark over-provisioning and partial rollout with `parameter_sync_step = 1` and no static pool split. Under `separate_async`, setting `hybrid_rollout.enable_switch=True` lets idle trainer GPUs activate hybrid rollout replicas between steps and return to training once ready groups pass `switch_threshold_ratio`.

Second, a dedicated CPU Ray actor (`StreamingDataloaderAsync`) runs the control plane. It manages `StatefulDataLoader` and TransferQueue metadata while tracking unfinished session slots (`watermark_batches`). Under `colocate_async`, rollout runs only while `sample()` blocks and cannot outpace training. Under `separate_async`, `max_outstanding_batches` caps unconsumed groups to stop host memory overflow and wasted evictions.

Third, `FullyAsyncLLMServerClient` handles partial rollout and rollout correction. On abort, it keeps generated tokens and log-probs and resumes via KV prefill under newer weights. `max_off_policy_threshold` (default `8` model versions) pairs with `max_off_policy_strategy` (`drop` to evict stale groups or `wait` to pause sampling). If `separate_async` recomputes $\pi_{\text{old}}$ on the trainer across $N$ mini-batches, it runs $N$ `save_model_to_cpu` and $2(N-1)$ `restore_model_from_cpu` calls. Enabling `algorithm.rollout_correction.bypass_mode=True` skips those CPU swaps and avoids Missing Old Logits entanglement (Section 2.4).

Fourth, a pluggable `CheckpointEngine` supports full `nccl`, shard-local sparse `delta_sharded`, and zero-all-gather `sharded_p2p` over NIXL/HIXL.

```yaml title="verl_v1_separate_async.yaml"
trainer:
  v1:
    trainer_mode: separate_async    # sync | colocate_async | separate_async
    mini_batch_mode: fixed_sample
    separate_async:
      parameter_sync_step: 4        # train_batch_size = 4 * ppo_mini_batch_size
      watermark_batches: 2          # steady-state in-flight session target
      max_outstanding_batches: 4    # cap queued + in-flight groups (< threshold)
      hybrid_rollout:
        enable_switch: true         # lend trainer GPUs to rollout when idle
        switch_threshold_ratio: 0.4
    sampler:
      max_off_policy_threshold: 8
      max_off_policy_strategy: drop # drop | wait
actor_rollout_ref:
  rollout:
    checkpoint_engine:
      backend: sharded_p2p          # nccl | delta_sharded | sharded_p2p
algorithm:
  rollout_correction:
    bypass_mode: true               # anchor pi_old = pi_rollout (skip old_logp fwd)
```

### 3.2 AReaL: Staleness-Aware Controller, Interruptible Partial Rollout, and Decoupled PPO

`AReaL` (`inclusionAI/AReaL`, paper `arXiv:2505.24298`) was an early open-source system to combine disaggregated full asynchrony, interruptible multi-version partial rollout, and decoupled PPO on large-scale reasoning workloads.

![AReaL fully asynchronous architecture connecting StalenessManager, RolloutController, interruptible pause-resume inference workers, Replay Buffer, and Decoupled PPO TrainController](./assets/async-rl-areal-flow.svg)

In upstream source (`areal/infra/controller/rollout_controller.py`, `areal/infra/staleness_manager.py`, `areal/engine/sglang_remote.py`), three components govern execution.

The first component is the dual-constraint admission gate `StalenessManager`. Before submitting work, `RolloutController` queries `StalenessManager.get_capacity()`, enforcing both max concurrency $C_{\max}$ and max staleness $\eta$ (`max_staleness`):

$$
C = \min\!\Big(C_{\max} - N_{\text{run}},\;\; (\eta + v + 1) B - (N_{\text{acc}} + N_{\text{run}})\Big)
$$

Here $v$ is the active inference weight version, $B$ is `consumer_batch_size`, and $N_{\text{run}}, N_{\text{acc}}$ are running and accepted rollout counts. This bound keeps accepted samples within lag $\eta$ when the trainer consumes them. Upstream also defines `on_version_recovered(version)`: on checkpoint resume, $v$ jumps from $0$ to the restored version, so `accepted` must initialize to $v \cdot B$ to prevent a burst of $v \cdot B$ extra submissions.

The second component is interruptible pause-resume inference (`RemoteInfEngine`). When `TrainController` finishes an update and starts weight broadcast (NCCL or `awex`), inference servers call `pause_generation()` or `abort_all_requests()`. They retain unfinished sequences' generated tokens and per-token `log_probs`. After new weights land, servers rebuild KV caches via prefill and continue decoding. One long trace can span $v_k, v_{k+1}, \dots$ with zero wasted tokens and zero tail waiting.

The third component is the Replay Buffer paired with Decoupled PPO. Completed traces enter the replay buffer for asynchronous consumption by `TrainController`. To stabilize updates over multi-version traces, `AReaL` separates the behavior policy $\pi_{\text{behav}}$ (recorded during rollout) from the proximal policy $\pi_{\text{prox}}$ (trainer window anchor). It applies clipped importance weights on $\pi_{\text{prox}} / \pi_{\text{behav}}$ while keeping PPO trust-region clipping on $\pi_\theta / \pi_{\text{prox}}$.

```python title="areal_staleness_gate.py"
from dataclasses import dataclass


@dataclass
class RolloutCounters:
    running: int = 0
    accepted: int = 0


class StalenessGate:
    """Minimal mirror of AReaL's StalenessManager admission formula."""

    def __init__(self, max_concurrent: int, consumer_bs: int, max_staleness: int) -> None:
        self.max_concurrent = max(1, max_concurrent)
        self.consumer_bs = max(1, consumer_bs)
        self.max_staleness = max_staleness
        self.stats = RolloutCounters()

    def on_version_recovered(self, version: int) -> None:
        # Prevent submission bursts when resuming from checkpoint version > 0
        self.stats.accepted = version * self.consumer_bs

    def get_capacity(self, current_version: int) -> int:
        concurrency_cap = self.max_concurrent - self.stats.running
        in_system = self.stats.accepted + self.stats.running
        staleness_cap = (self.max_staleness + current_version + 1) * self.consumer_bs - in_system
        return min(concurrency_cap, staleness_cap)
```

### 3.3 ROLL and ROLL Flash: Sample-Level Streaming and Multi-Env Agentic Pools

`ROLL` (`alibaba/ROLL`, paper `arXiv:2506.06122`) and **ROLL Flash** (`arXiv:2510.11345`) target fine-grained asynchronous scheduling across RLVR reasoning and multi-environment agentic RL. Instead of scheduling whole batches as atomic units, ROLL lowers asynchrony to individual prompts and individual environment instances.

![ROLL and ROLL Flash asynchronous flow connecting multi-environment TrajEnvManager pools, LLM Proxy, transactional ReplayBuffer, sample filtering, RemoteBatch, and flexible placement trainers](./assets/async-rl-roll-flow.svg)

Upstream modules (`roll/distributed/scheduler/generate_scheduler.py`, `roll/pipeline/agentic/env_manager/traj_env_manager.py`, `docs_roll/.../async_training.md`) rest on four design choices.

First, `TrajEnvManager` runs barrier-free loops per environment instance. Coding, game, GUI, and tool tasks show wide episode variance. `ROLL` runs an independent `run_rollout_loop()` per environment with zero cross-environment barriers, partitioning heterogeneous types via `tags`, `num_groups_partition`, and `max_env_num_per_worker`. The only difference between sync and async modes is whether `TrajEnvManager` exits or keeps running after `rollout_scheduler.get_batch()` returns.

Second, `GenerateScheduler` embeds a transactional epoch `ReplayBuffer`. It groups running and completed `ExperienceItem` entries into `ItemsGroup` buckets keyed by `start_step`. Explicit operations (`begin()`, `commit()`, `abort()`, `advance_step()`, and `gc()`) follow one knob, `async_generation_ratio`: $0$ runs synchronously, while integer $r_{\text{async}} \ge 1$ generates $r_{\text{async}}$ steps ahead and garbage-collects older epochs.

Third, a dedicated `RewardScheduler` overlaps reward evaluation with generation, while `rollout_filtering` drops zero-variance or malformed groups per sample. Since mid-2026 (PR `#463`), ROLL also integrates `TransferQueue` through a `RemoteBatch` abstraction compatible with `DataProto`.

Fourth, roles (`actor_train`, `actor_infer`, `reward`) declare explicit GPU lists via `device_mapping`, making colocated vs. disaggregated placement declarative. On the trainer side, `pg_variant` switches across `tis`, `cispo`, `topr`, `kimi15`, and `ppo` alongside MoE router replay.

```yaml title="roll_flash_async_agentic.yaml"
async_generation_ratio: 1           # 0 = sync; >= 1 enables ahead async rollout
rollout_batch_size: 128
adv_estimator: grpo
pg_variant: cispo                   # vanilla | tis | cispo | topr | ppo

train_env_manager:
  max_env_num_per_worker: 16
  num_env_groups: 128
  group_size: 8
  tags: [FrozenLake, Sokoban]
  num_groups_partition: [64, 64]

actor_train:
  strategy_args: { strategy_name: megatron_train }
  device_mapping: "list(range(0, 16))"
actor_infer:
  strategy_args: { strategy_name: sglang }
  device_mapping: "list(range(16, 24))"
```

### 3.4 NeMo-RL: SingleControllerActor, TransferQueue Data Plane, and Pluggable Samplers

NVIDIA's `NeMo-RL` (`NVIDIA-NeMo/RL`) refactored its early `async_grpo` path into **`SingleControllerActor` plus a `TransferQueue (TQ)` Data Plane**. Control metadata stays centralized on one driver, while bulk tensor transfers run directly between workers and distributed storage.

![NeMo-RL SingleControllerActor architecture decoupling metadata orchestration from TransferQueue bulk storage, pluggable PromptGroupSampler policies, disaggregated vLLM generation, and Megatron/AutoModel training](./assets/async-rl-nemo-rl-flow.svg)

Inspecting `nemo_rl/data_plane/README.md`, `nemo_rl/algorithms/single_controller.py`, and `nemo_rl/algorithms/async_utils/staleness_sampler.py` shows four core mechanisms.

First, `DataPlaneClient` enforces strict control/data separation. `SingleControllerActor` runs concurrent Rollout and Train pumps without pulling bulk tensors onto the driver. Disaggregated async vLLM engines (with optional PD disaggregation) stream through `RolloutReassembler` and write jagged `(sample_key, field)` columns into `TransferQueue` (`simple`, `mooncake_cpu` RDMA + GDR, or `nixl`, plus optional NVMe SSD offload). The controller holds only lightweight `KVBatchMeta` handles (`keys`, unpadded `sequence_lengths`, and `tags` for filter-without-fetch).

Second, the driver performs zero-I/O length-balanced sharding and cross-rank padding alignment. Using `KVBatchMeta.sequence_lengths`, it calls `preshard.shard_meta_for_dp()` to balance packed sequences across DP ranks without reading TQ payloads. It also stamps a uniform `global_forward_pad_seqlen` in `extra_info` so MoE all-to-all and context-parallel collectives never hang on shape mismatches. Each DP replica leader then fetches its columns from TQ and broadcasts them to TP/CP/PP peers.

Third, NeMo-RL encapsulates admission, selection, and eviction inside a pluggable `PromptGroupSampler` protocol (extensible via `module:ClassName`) with five built-in policies:

| Sampler Class | Admission (Rollout Pump) | Selection (Train Pump) | Eviction & Straggler Policy | Best-Fit Scenario |
| :--- | :--- | :--- | :--- | :--- |
| `InOrderSampler` | Gated (one dispatch batch per step) | Exact `target_step == v_train` match | Keyed on `target_step` | Deterministic ablations and strict step alignment |
| `WeightFifoSampler` | Gated lookahead window | Drains oldest in-window `start_weight` first | Evicts outside weight window | Strict weight-version FIFO consumption |
| `ReadyFirstSampler` | Gated (up to $\tau_{\max}$ batches ahead) | Mixed-version ready-first selection | Evicts stale groups, bypasses slow versions | High throughput with hard admission lag bound |
| `WindowedSampler` | **Ungated** continuous over-sampling | Any ready group in $[v_{\text{train}}-\tau_{\max}, v_{\text{train}}]$ | Evicts aged groups and clears DP rows | Abundant inference capacity targeting minimal wait |
| `QueueRecycleSampler` | Prefetches next batch (Miles-style) | Completion-order FIFO dequeue | Strict age rejection at dequeue + prompt retry | High utilization without dropping hard prompts |

Fourth, `nccl-reshard-refit` pushes updated weights from Megatron-Core or AutoModel back to vLLM workers. `MetricsDataPlaneClient` reports cluster-wide `frac_of_step`, per-op (`put`, `get`, `clear`) latency histograms, and jagged codec time so engineers can verify whether the data plane limits step time.

```yaml title="nemo_rl_single_controller_tq.yaml"
data_plane:
  enabled: true
  impl: transfer_queue
  backend: mooncake_cpu             # simple | mooncake_cpu
  storage_capacity: 1000000
  mooncake_cpu:
    use_gdr: true                   # GPUDirect RDMA staging
    ssd_offload:
      enabled: true
      offload_threshold: 0.8

async_rl:
  enabled: true
  sampler:
    name: ready_first               # in_order | weight_fifo | ready_first | windowed | queue_recycle
    max_staleness_versions: 2
```

### 3.5 Miles (and Slime Lineage): SGLang Sticky Routing, Continuous Pools, and Trillion-Scale P2P Sync

`Miles` (`radixark/miles`, technical report `arXiv:2609.08368`) forked from `Slime` (`THUDM/slime`). It expanded Slime's three-module layout into a fully asynchronous RL stack for trillion-parameter MoE models and multi-turn agentic sandboxes.

`Slime` separated three components: the Training System (`RayTrainGroup` wrapping `MegatronTrainRayActor` or `FSDPTrainRayActor`), the Data Buffer (`RolloutDataSourceWithBuffer` managing `Sample` states and partial-sample re-buffering), and the Rollout System (`RolloutManager`, the `SGLangEngine` fleet, and SGLang Router). In Slime's original `train_async.py`, asynchrony overlapped one prefetched `rollout_manager.generate.remote(rollout_id + 1)` call with training, still waiting on `ray.get()` before calling `update_weights()`. `Miles` replaces that pattern with **`FullyAsyncRolloutFn` (`--fully-async`)**, sticky routing, two-stage filtering, and P2P RDMA transfers.

![Miles (Slime lineage) fully asynchronous flow across Miles/SGLang sticky router, SGLang engine fleet with TITO and R3, FullyAsyncRolloutFn, DefaultDataBuffer, RayTrainGroup, and P2P RDMA weight transfer](./assets/async-rl-miles-flow.svg)

Five mechanisms define `Miles`'s async pipeline.

First, `FullyAsyncRolloutFn` pairs a persistent asyncio task `_worker_loop()` with `SubmissionScheduler` (defaulting to sample-level backfill) to keep `rollout_batch_size` groups continuously in flight. Each training step calls `_drain()` on completed groups, compressing wall-clock step time from $T_{\text{rollout}} + T_{\text{train}}$ toward $\max(T_{\text{rollout}}, T_{\text{train}})$.

Second, `DefaultDataBuffer` separates put-time checks from get-time checks. On `put()`, it immediately drops deterministic rejections (`ABORTED` groups, missing-reward groups, and `--dynamic-sampling-filter-path` failures). On `get()`, it checks `--max-weight-staleness` against the trainer's live `weight_version` and passes stale or aborted groups to `--async-unused-samples-handler` (`drop` or `retry` into `_retry_buffer`). Multi-policy runs use `DefaultMultiDataBuffer` for per-policy buffers.

Third, `MilesRouter` provides sticky SGLang routing and in-place recovery for multi-turn agent sandboxes (see [Harbor and Agentic RL Integration](/post/harbor-agentic-rl-harness-ecosystem) and [Trajectory Compaction and Branching in Agentic RL](/post/agentic-rl-trajectory-compaction-branching)). It maintains RadixAttention prefix-cache affinity while running health probes. Workers that fail consecutive checks move to `dead_workers` and recover in place without restarting the job.

Fourth, end-to-end Token-in-Token-out (TITO) eliminates detokenize/retokenize drift across multi-turn agent loops. SGLang records `rollout_routed_experts` for trainer-side Rollout Routing Replay (R3) alongside MXFP8/NVFP4 recipes and Score Centering.

Fifth, Miles adds P2P RDMA weight transfer alongside Slime's colocated CUDA IPC / tensor copy and distributed NCCL broadcast. P2P RDMA updates trillion-parameter MoE models across disaggregated clusters in seconds, then calls `flush_cache()` to clear stale KV entries.

## 4. Framework Comparison and Engineering Selection Guide

The matrix below compares all five frameworks across identical architectural dimensions:

| Dimension | `verl` (V1 `main`) | `AReaL` | `ROLL` / `ROLL Flash` | `NeMo-RL` (SC + TQ) | `Miles` (`Slime` Lineage) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Controller Topology** | `V1 Async Trainer` + CPU actor `StreamingDataloaderAsync` | `RolloutController` + `StalenessManager` + `TrainController` | `GenerateScheduler` / `TrajEnvManager` (barrier-free envs) | `SingleControllerActor` driving concurrent Rollout/Train pumps | `train_async` + persistent `FullyAsyncRolloutFn` coroutine |
| **Data Plane / Queue** | `TransferQueue` (`Simple` / `Mooncake` / `RayRDT`), replacing V0 `MessageQueue` | In-memory / distributed Replay Buffer | Transactional `ReplayBuffer` (`ItemsGroup`) + TQ `RemoteBatch` | `DataPlaneClient` + `TransferQueue` (`Simple` / `Mooncake` / `NIXL` + SSD) | `DefaultDataBuffer` / `DefaultMultiDataBuffer` (pluggable) |
| **Partial Rollout** | Built-in `FullyAsyncLLMServerClient` abort-retain + KV prefill resume (colocated & separate) | Native `pause_generation()` / `abort` across weight versions | Per-env independent loops + sample-level oversampling/filter | `RolloutReassembler` cut-rows & abort recovery + streaming assembly | Abort/cancel recycling + sample-level backfill (`retry` / `drop`) |
| **Staleness Control** | `watermark_batches` + `max_outstanding_batches` + `max_off_policy_threshold` (`drop`/`wait`) | Exact admission formula $(\eta+v+1)B - (N_{\text{acc}}+N_{\text{run}})$ | `async_generation_ratio` + `advance_step` epoch GC | 5 pluggable `PromptGroupSampler`s (`InOrder` / `WeightFifo` / `ReadyFirst` / `Windowed` / `QueueRecycle`) | `--max-weight-staleness` at dequeue + capacity factor + `retry`/`drop` |
| **Weight Sync Transport** | `CheckpointEngine`: `NCCL`, `delta_sharded` (sparse), `sharded_p2p` (NIXL/HIXL) | Distributed NCCL / `awex` async weight exchange | Distributed NCCL / colocated in-place update | `nccl-reshard-refit` sharded refit | P2P RDMA (1T params in seconds), NCCL, colocated CUDA IPC |
| **Train / Infer Backends** | Train: FSDP / Megatron, Infer: vLLM / SGLang | Train: FSDP / Megatron, Infer: SGLang / vLLM | Train: Megatron / FSDP / DeepSpeed, Infer: vLLM / SGLang | Train: Megatron-Core / AutoModel, Infer: vLLM (with PD disagg) | Train: Megatron-LM / FSDP2 / TorchTitan, Infer: SGLang + Miles Router |
| **Best-Fit Workloads** | General research & production needing unified colocated/disaggregated/hybrid modes | Ultra-long CoT reasoning with heavy tail latency and high async concurrency | Heterogeneous multi-env agentic RL and streaming RLVR mixes | Large NVIDIA clusters needing custom samplers and data-plane telemetry | Frontier-scale MoE, sticky multi-turn agent sandboxes, MXFP8/NVFP4 RL |

> [!NOTE] Shared Primitives Across Multiple Repositories
> Two underlying mechanisms now appear across multiple frameworks. First, `verl`, `NeMo-RL`, and `ROLL` all separate control and data planes via `TransferQueue` to remove driver memory bottlenecks. Second, `verl` (`sharded_p2p` and `delta_sharded`) and `Miles` (P2P RDMA) both replace rank-0 full-model broadcast with zero-all-gather sharded transfers.

### 4.1 Choosing Between Sync, Colocated Async, One-Step Off, and Full Async

Choose the execution regime based on cluster size, tail ratio, and training time share.

Stay **Synchronous Colocated** on small clusters ($\le 32$ GPUs) with short responses ($\le 4\text{K}$ tokens) and mild tail ratios ($T_{\max} / \bar{T} < 2$). Time-slicing avoids cross-pool bandwidth tuning and preserves strict on-policy stability.

Start with **Colocated Async** (`verl` `colocate_async` with `watermark_batches = 2` and `bypass_mode = true`) on 1–8 nodes when rollout takes $75\%$–$90\%$ of wall time and $T_{\max} / \bar{T} \ge 3$. This mode typically delivers $30\%$–$40\%$ end-to-end speedup without static GPU split tuning.

Validate **One-Step Off Disaggregation** when $T_{\text{train}}$ rises to $20\%$–$40\%$ of step time and you want to hide training compute first with fixed 1-step lag (`async_generation_ratio: 1` or `max_staleness = 1`).

Move to **Disaggregated Full Async with Partial Rollout** at hundreds to thousands of GPUs, $16\text{K}$–$64\text{K}$ token chains, or sandboxed agents with $T_{\max} / \bar{T} \ge 4$ where single-pool switch and offload pauses become limiting. If response lengths drift mid-run and unbalance the static GPU ratio, enable adaptive lending (`verl`'s `hybrid_rollout.enable_switch`) or re-balance rollout/trainer allocations from step wait metrics.

### 4.2 GPU Pool Sizing and Debugging Async Staleness Collapse

Peak throughput in a disaggregated async cluster occurs when steady-state production and consumption rates match:

$$
\frac{N_{\text{rollout}}}{T_{\text{rollout}}^{(1)}} \approx \frac{N_{\text{train}}}{T_{\text{train}}^{(1)}}
$$

Here $T_{\text{rollout}}^{(1)}$ and $T_{\text{train}}^{(1)}$ are single-GPU equivalent times to produce and consume one global batch. Because response lengths typically shrink early and expand later during RL, **rollout pools usually claim $60\%$–$80\%$ of total GPUs**, buffered by a modest watermark (such as `watermark_batches = 2`) to absorb variance.

When a colocated-async or full-async RL run shows reward plateauing, entropy collapse, or gradient-norm spikes, inspect four items in order:

1. Verify `bypass_mode` and Missing Old Logits. With partial rollout or `colocate_async`, anchor directly on `rollout_log_probs` (`bypass_mode=True`) or use Revised PPO-EWMA / exact recovery (`arXiv:2605.12070`). Never recompute `old_log_prob` with one $\pi_{\text{async}}$ checkpoint, and inspect quantiles of `abs(logp_train - logp_rollout)`.
2. Track realized staleness and version span. Monitor mean staleness, worst-case staleness (`trajectory_staleness_worst`), and per-trajectory version span (`trajectory_spans`). If worst-case staleness exceeds `max_staleness` (typical safe band: $1$–$4$ steps), check for loose admission caps (`max_outstanding_batches`) or uncalibrated counters after checkpoint resume.
3. Check length bias and rejection rates. When dropping stale groups (`drop`) instead of using partial rollout, compare average lengths of dropped vs. trained traces. Monitor RS / Train-Infer Mask retention $\rho_t$: if active retention falls below $0.9$ ($> 10\%$ tokens dropped), tighten staleness bounds, reset lagged reference anchors, or lower the learning rate.
4. Isolate MoE routing and low-precision drift. On MoE or FP8/FP4 runs, check single-step train-infer KL divergence at $\tau_{\max}=0$ first. Enable R3 (Router Replay), TIS/RS correction, and Score Centering as needed, then raise $\tau_{\max}$ gradually from $1$ to $2$–$4$.

## References

1. Volcengine verl Team. **[volcengine/verl: Volcano Engine Reinforcement Learning for LLMs](https://github.com/volcengine/verl)** (`main` verified commit `fd999d4aafc2`, 2026-12-23; including `docs/advance/v1_async_trainer.md`, `docs/advance/delta_weight_sync.md`, `docs/advance/sharded_p2p_weight_sync.md`, `docs/data/transfer_queue.md`, `docs/algo/rollout_corr.md`, and PRs #2231 / #2981 / #5401). — Primary source for `verl`'s async evolution, V1 `colocate_async` / `separate_async` and `TransferQueue` trainer, hybrid GPU lending, and sharded weight sync.
2. Wei Fu, Jiaxuan Gao, Xujie Shen, Chen Zhu, et al. **[AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning](https://arxiv.org/abs/2505.24298)**. arXiv:2505.24298, 2025; and repository **[inclusionAI/AReaL](https://github.com/inclusionAI/AReaL)** (`main` verified commit `16b011499d77`, 2026-12-23). — Source for `AReaL`'s staleness capacity equation, interruptible pause-resume partial rollout, and decoupled PPO objective.
3. Weixun Wang, Shaopan Xiong, Gengru Chen, Wei Gao, et al. **[Reinforcement Learning Optimization for Large-Scale Learning: An Efficient and User-Friendly Scaling Library (ROLL)](https://arxiv.org/abs/2506.06122)**. arXiv:2506.06122, 2025; Han Lu, Zichen Liu, Shaopan Xiong, Yancheng He, et al. **[Part II: ROLL Flash -- Accelerating RLVR and Agentic Training with Asynchrony](https://arxiv.org/abs/2510.11345)**. arXiv:2510.11345, 2025; and repository **[alibaba/ROLL](https://github.com/alibaba/ROLL)** (`main` verified commit `344f0838734a`, 2026-12-09). — Source for `ROLL` and `ROLL Flash` transactional replay buffer, barrier-free multi-environment scheduling, and `RemoteBatch` design.
4. NVIDIA NeMo-RL Team. **[NVIDIA-NeMo/RL: Scalable and Modular Post-Training Library](https://github.com/NVIDIA-NeMo/RL)** (`main` verified commit `3b6b87495a66`, 2026-12-23; including `nemo_rl/data_plane/README.md`, `nemo_rl/algorithms/single_controller.py`, and `nemo_rl/algorithms/async_utils/staleness_sampler.py`). — Primary source for `NeMo-RL`'s single-controller dual-pump orchestration, `TransferQueue` data plane, and five pluggable `PromptGroupSampler` policies.
5. RadixArk & Miles Team. **[Miles v0.1: Production-Level Post-Training](https://arxiv.org/abs/2609.08368)**. arXiv:2609.08368, 2026; repository **[radixark/miles](https://github.com/radixark/miles)** (`main` verified commit `55a4cbd6a952`, 2026-12-23) and upstream **[THUDM/slime](https://github.com/THUDM/slime)** (`main` verified commit `7acc88139631`, 2026-12-18). — Source for `Miles`'s evolution from `Slime`, `FullyAsyncRolloutFn`, `DefaultDataBuffer`, sticky routing, and trillion-scale P2P RDMA weight sync.
6. Zhenyu Han, Ansheng You, Haibo Wang, Kui Luo, et al. **[AsyncFlow: An Asynchronous Streaming RL Framework for Efficient LLM Post-Training](https://arxiv.org/abs/2507.01663)**. arXiv:2507.01663, 2025. — Foundational paper for control/data-plane disaggregation and the `TransferQueue` streaming data system.
7. Yinmin Zhong, Zili Zhang, Xiaoniu Song, Hanpeng Hu, et al. **[StreamRL: Scalable, Heterogeneous, and Elastic RL for LLMs with Disaggregated Stream Generation](https://arxiv.org/abs/2504.15930)**. arXiv:2504.15930, 2025. — Early disaggregated stream generation and elastic heterogeneous RL architecture reference.
8. Yingru Li, Jiacai Liu, Jiawei Xu, Yuxuan Tong, Ziniu Li, et al. **[Trust Region Masking for Long-Horizon LLM Reinforcement Learning](https://arxiv.org/abs/2512.23075)**. arXiv:2512.23075, 2025. — Theoretical basis for three-policy factorization, truncated importance sampling (TIS), and rejection sampling (RS) in `verl`'s Rollout Correction framework.
9. Zhong Guan, Yongjian Guo, Haoran Sun, Wen Huang, Shuai Di, Likang Wu, Xiong Jun Wu, Hongke Zhao. **[Missing Old Logits in Asynchronous Agentic RL: Semantic Mismatch and Repair Methods for Off-Policy Correction](https://arxiv.org/abs/2605.12070)**. arXiv:2605.12070, 2026. — Core paper basis for Section 2.4's Missing Old Logits semantic entanglement analysis, interpolation-proxy re-parameterization (Proposition 1), three exact old-logit acquisition strategies, and Revised PPO-EWMA.
