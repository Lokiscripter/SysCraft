---
title: "Asynchronous RL Systems Architecture Panorama: verl, AReaL, ROLL, NeMo-RL, and Miles"
subtitle: "From straggler bubbles, colocated approximate partial-rollout asynchrony, Bypass Mode, and Missing Old Logits repair to per-framework async execution flows"
keywords: ["Async RL", "verl", "Off-Policy", "GRPO", "Train-Infer Consistency"]
summary: "Long chain-of-thought reasoning and multi-turn agentic RL create severe rollout tail latencies that stall synchronous colocated training behind a few slow trajectories. This note analyzes the progression from colocated approximate partial-rollout asynchrony to disaggregated full asynchrony, explains why multi-version trajectories require Bypass Mode and Missing Old Logits repair, and dissects verl, AReaL, ROLL, NeMo-RL, and Miles against their latest upstream implementations."
sourceUpdated: "2026-12-23"
---

In LLM reinforcement learning (RLHF, RLVR, and agentic RL), rollout generation routinely accounts for $70\%$ to $90\%$ of wall-clock step time. Once responses scale from a few hundred tokens to tens of thousands of reasoning tokens, or involve multi-turn tool calls and containerized sandboxes, synchronous colocated RL quickly stalls on long-tail bubbles and cluster scaling limits.

Over the past year, the open-source ecosystem has converged around five representative asynchronous RL architectures: `verl`, `AReaL`, `ROLL`, `NeMo-RL`, and `Miles` (evolved from `Slime`). This note breaks down straggler bubbles, the approximate partial-rollout nature of colocated asynchrony, staleness flow control, and Bypass Mode / Missing Old Logits correction for multi-version trajectories, then examines each framework's live upstream execution flow and closes with a comparison matrix and selection guide.

## 1. Why Synchronous Colocated RL Stalls on Long-Tail Workloads

### 1.1 Three Orthogonal Axes and the Four-Quadrant Deployment Matrix

Before comparing frameworks, three orthogonal axes must be kept distinct:

- **Colocated vs. Disaggregated**: Physical resource placement. Colocated systems time-slice the same GPU pool between training and inference; disaggregated systems dedicate separate GPU pools to rollout and training and exchange trajectories and weights over the network.
- **Synchronous vs. Asynchronous**: Execution ordering. Synchronous loops block step $k+1$ rollout until step $k$ training and weight updates finish; asynchronous loops allow trajectory generation to span across single-step batch boundaries (either via concurrent rollout/trainer pools or via colocated watermark over-provisioning plus cross-step partial rollout continuation).
- **On-Policy vs. Off-Policy**: Distributional alignment between the behavior policy $\pi_{\text{rollout}}$ and the updated policy $\pi_\theta$. Asynchrony always introduces off-policy lag, whereas off-policy drift does not require asynchrony—for instance, synchronous colocated GRPO already goes off-policy on the second mini-batch inside a single global step.

| Placement Topology | Synchronous (Barrier-Blocked) | Asynchronous (Cross-Step Streaming / Concurrent) |
| :--- | :--- | :--- |
| **Colocated (Time-Sliced)** | High per-GPU utilization on short prompts, zero lag ($\tau=0$); weak scaling on large clusters due to long-tail stalls and offload overhead | **Approximate partial-rollout asynchrony** (e.g., `verl` `colocate_async`): training and inference still alternate in time, yet watermark over-provisioning + batch cutoff + cross-version resume flatten straggler tails without static GPU splitting |
| **Disaggregated (Dedicated Pools)** | Severe mutual idle waiting across pools; rarely used in production | **Disaggregated full asynchrony**: independent rollout/trainer scaling with true compute overlap and high large-cluster throughput; requires backpressure flow control, cross-cluster weight sync, and off-policy correction |

### 1.2 Quantifying Straggler Bubbles and Architectural Evolution Stages

The primary bottleneck in synchronous colocated RL is the **straggler bubble**. Let a global batch contain $N$ trajectories with individual generation times $T_i$, training time $T_{\text{train}}$, and weight reshard/offload switching overhead $T_{\text{reshard}}$. Under a synchronous barrier, step latency is dictated by the slowest trajectory:

$$
T_{\text{step}}^{\text{sync}} = \max_{1 \le i \le N} T_i + T_{\text{train}} + T_{\text{reshard}}
$$

Let $\bar{T} = \frac{1}{N}\sum_{i=1}^{N} T_i$ be the mean generation time and $T_{\max} = \max_i T_i$ the tail latency. Even when all requests launch concurrently, the upper bound on inference pool utilization during rollout is $\bar{T} / T_{\max}$, leaving an idle tail bubble fraction of:

$$
\text{Bubble}_{\text{tail}} = 1 - \frac{\bar{T}}{T_{\max}}
$$

In long-CoT math reasoning and sandboxed coding tasks, median responses often sit around $2\text{K}$–$4\text{K}$ tokens while a handful of hard prompts hit $32\text{K}$ tokens or multi-minute environment timeouts. When $T_{\max}$ reaches $5\times$–$10\times$ $\bar{T}$, more than $80\%$ of rollout GPUs sit idle waiting for the final few trajectories. Crucially, **adding more colocated GPUs cannot shorten autoregressive decode latency for a single straggler sequence**—it only leaves more GPUs waiting together.

![Execution timelines and idle bubble comparison across Synchronous Colocated, One-Step Off-Policy, and Fully Async Partial Rollout](./assets/async-rl-paradigm-evolution.svg)

Production RL systems have progressed through four stages to eliminate these bubbles:

1. **Synchronous Colocated Baseline**: Serial Rollout → Reshard → Train over one shared pool. Zero policy staleness ($\tau = 0$), but full exposure to straggler bubbles and offload/reload pauses.
2. **Colocated Asynchrony (Approximate Partial Rollout, e.g., `verl` `colocate_async`)**: Keeps a single shared GPU pool alternating between Rollout and Train, while maintaining a multi-batch in-flight watermark (such as `watermark_batches = 2`). As soon as one full training batch finishes, remaining long-tail requests are aborted with their prefixes and per-token `rollout_log_probs` preserved, the pool switches to training, and interrupted sequences resume under the updated weights.
3. **One-Step Off-Policy Disaggregation**: Splits GPUs into rollout and trainer pools so step $k+1$ generation overlaps step $k$ training. Minimal code intrusion hides $T_{\text{train}}$, yet batch-level tail barriers remain and lag is locked to one step.
4. **Fully Asynchronous Disaggregated Streaming with Partial Rollout**: Rollout workers continuously emit completed samples or prompt groups into a data plane while trainers consume mini-batches and push weight updates. Long trajectories still running at a weight-sync boundary are aborted with their generated prefix retained and resumed under newer weights via KV prefill, eliminating both batch-tail barriers and serial rollout-train waiting.

### 1.3 Colocated Asynchrony: Essentially an Approximate Partial Rollout Regime

Engineers encountering colocated asynchrony (such as `verl` V1's `colocate_async`) for the first time often ask: when training and inference share the exact same physical GPUs—so forward/backward passes and autoregressive decoding cannot execute concurrently on the hardware—why does it count as "asynchronous", and why can it match disaggregated full-async throughput on long-CoT workloads?

Tracing the timeline reveals the answer: **colocated asynchrony is essentially an approximate partial-rollout form of asynchrony**. It does not hide $T_{\text{train}}$ behind a separate rollout pool; instead, it uses **watermark over-provisioning + immediate cutoff once a batch is ready + cross-step partial rollout continuation** to compress each step's rollout wait from the 100th-percentile batch maximum down toward the median of the over-provisioned pool.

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

Order statistics capture this gain directly. Let each training step require $B$ prompt groups:
- Under **synchronous colocated** execution, rollout dispatches exactly $B$ groups and blocks until the slowest one finishes ($T_{(B:B)}$), leaving most GPUs idle during the tail.
- Under **colocated asynchrony**, rollout keeps $M = W \cdot B$ groups in flight (typically $W = 2$). The moment the fastest $B$ groups complete, the controller issues `abort` and switches to training. Per-step rollout latency drops from the batch maximum $T_{(B:B)}$ to the order statistic $T_{(B:WB)}$ (roughly the median $T_{\text{p50}}$ when $W = 2$), amortizing multi-minute straggler completions across consecutive steps.

`verl`'s official 4-node Qwen3.5-35B-A3B benchmark (DAPO-Math-17k, max response length $32\text{K}$, 150 steps) illustrates this clearly: on the same 4-node budget, synchronous colocated `sync` takes $22.79\text{ h}$ ($12{,}053\text{ tok/s}$), whereas **`colocate_async` on 4 hybrid nodes drops runtime to $14.72\text{ h}$ ($-35.4\%$, $18{,}852\text{ tok/s}$, $+56.4\%$)**—nearly identical to `separate_async` on 2 trainer + 2 standalone rollout nodes ($14.10\text{ h}$ / $18{,}829\text{ tok/s}$).

Three structural properties distinguish colocated asynchrony and connect it directly to off-policy correction:

1. **Speedup comes from tail flattening, not compute overlap**: The loop remains serial (`Rollout cutoff → Sleep/Switch → Train → Wake/Update`). When $T_{\text{train}}$ takes a large fraction of step time (very large batches or multiple PPO epochs), colocated async cannot hide training behind rollout; however, when rollout dominates $75\%$–$90\%$ of wall time, cutting off the straggler tail captures most of the available speedup while avoiding static rollout/trainer GPU split tuning.
2. **No unbounded rollout lookahead**: Because inference replicas only run while the trainer blocks inside `sample()`, rollout can never outpace training—removing the need for an extra `max_outstanding_batches` backpressure cap as in `separate_async`.
3. **Multi-version stitched trajectories still arise, immediately triggering `old_log_prob` inaccuracy**: Even though weights are synchronized on every step (`parameter_sync_step = 1`), aborted long-tail trajectories are stitched across multiple weight versions $v_k \to v_{k+1} \to \dots$ (`trajectory_spans >= 2`). **Once partial rollout is active—whether in colocated async or disaggregated async—a single trajectory no longer originates from one checkpoint**, bringing **Bypass Mode** and **Missing Old Logits** (Section 2.4) front and center.

## 2. Four Core Design Axes of Asynchronous RL Systems

Although the five open-source frameworks differ in control planes and communication stacks, all of them solve the same four engineering problems: staleness flow control, partial rollout assembly, weight synchronization transport, and off-policy `old_log_prob` correction for multi-version trajectories.

### 2.1 Decoupling, Flow Control, and Staleness Bounds

Once generation and training run concurrently, two opposite failure modes appear immediately:

- **Strict FIFO Head-of-Line Blocking**: If the trainer insists on receiving every prompt group from step $k$ before advancing, a single stuck sandbox or straggler trajectory blocks already-completed groups from steps $k+1$ and $k+2$.
- **Unbounded Rollout Lookahead and Memory Blowup**: In disaggregated deployments without backpressure from trainer consumption, a faster rollout fleet dispatches epochs indefinitely, exhausting host memory and filling the queue with overly stale trajectories that destabilize policy updates.

Production systems pair a **sample-level consumption window** with a **version-level backpressure gate**:

- **Expandable Watermark Sliding Window**: Each dispatched prompt group receives a monotonically increasing watermark ID, tracked by a contiguous consumed cursor $\text{cursor}$ and a sparse set of out-of-order consumed IDs. Under normal flow, the trainer selects ready groups inside $[\text{cursor}+1,\; \text{cursor}+1+\alpha G)$ (where $G$ is groups per step and $\alpha \approx 1.2$). When unconsumed groups inside the window drop below $G$ (structural starvation), the window expands rightward—capped at the highest dispatched watermark to prevent empty expansion—bypassing the straggler without oscillating until the straggler finishes and advances the cursor.
- **Staleness Backpressure Gate**: Define trajectory staleness as $\tau = v_{\text{train}} - v_{\text{rollout}}$, where $v_{\text{train}}$ is the live trainer version and $v_{\text{rollout}}$ is the policy version that generated the sample. Whether enforced through a multi-upstream progress frontier $\text{frontier} = \min(\text{source}, \text{capability}, \text{training})$ or through in-flight session watermarks and `max_off_policy_threshold` (as in `AReaL` and `verl`), the goal is to enforce $\tau \le \tau_{\max}$ and specify an explicit policy on violation—either **drop/retry** or **blocking wait**.

### 2.2 Partial Rollout and Multi-Version Trajectory Assembly

Relaxing batch order alone does not solve what happens when a single ultra-long sequence is still decoding at a weight-sync or colocated-switch boundary. Waiting for all in-flight requests to finish reintroduces tail stalls; canceling and discarding unfinished requests wastes long-chain compute and induces **length bias**, biasing updates toward short completions and eroding deep reasoning capability.

**Partial Rollout (interruptible pause-and-resume)** resolves this trade-off:

1. At weight-sync time (or when colocated async collects a ready batch), the controller issues an `abort` or `pause_generation` signal to inference servers.
2. Inference engines retain each unfinished trajectory's **generated tokens and per-token sampling log-probabilities** $\log \mu_{\text{rollout}}^{(v_k)}(a_t \mid s_t)$ while flushing stale KV cache entries.
3. The trainer updates parameters and pushes new weights $v_{k+1}$ to the inference fleet.
4. Inference engines reconstruct KV cache over the retained prefix via prefill and continue decoding under $v_{k+1}$, recording $\log \mu_{\text{rollout}}^{(v_{k+1})}(a_t \mid s_t)$ for the new segment.

A single relatively cheap prefill pass replaces minutes of tail stalls and zero-waste long-chain recovery. Because one trajectory can now span multiple weight versions (`trajectory_spans > 1`), the trainer must preserve per-token behavior `rollout_log_probs` rather than treating the trajectory as coming from one stationary checkpoint.

### 2.3 Weight Synchronization Transports: Full NCCL to Sparse Delta and P2P RDMA

In colocated runs, weight synchronization happens within a node; in disaggregated async clusters, weights must traverse inter-node fabrics across tens of billions to a trillion parameters (especially for MoE models). Four transport mechanisms now define the landscape:

1. **Single-Sender Full Broadcast (All-Gather + Rank-0 NCCL)**: The trainer all-gathers full tensors and broadcasts the entire model from rank 0 to every rollout worker. Simple to implement, but bottlenecked by rank 0's link and wasteful when rollout workers under TP/PP/EP only load a subset of layers or experts.
2. **Shard-Local Sparse Delta Sync (`delta_sharded`)**: Under typical RL learning rates, over $97\%$–$99\%$ of BF16 weight bytes remain bit-identical step-over-step. Each trainer rank diffs its local shard against a pinned-CPU snapshot and gathers only changed `(position, value)` pairs losslessly, cutting wire volume by an order of magnitude across model sizes.
3. **Sharded Point-to-Point Direct Write (`sharded_p2p` / P2P RDMA)**: Eliminates trainer-side all-gather and cross-cluster NCCL groups altogether. Each rollout worker advertises its `RolloutLayout` (TP/PP/EP ownership), and every trainer rank writes its matching slices directly into rollout staging buffers over NIXL/UCX or RDMA. On Qwen3-235B-A22B, `verl`'s `sharded_p2p` cuts sync time from $21.7\text{ s}$ (full NCCL) to $6.35\text{ s}$, while `Miles` uses P2P RDMA to refit trillion-parameter models in seconds.
4. **Intra-Node Zero-Copy (CUDA IPC)**: For colocated or hybrid-switch deployments, handles from `torch_memory_saver` or CUDA IPC transfer weights directly across GPU memory without host staging.

### 2.4 Why Multi-Version Trajectories Need Bypass Mode: Missing Old Logits and the Repair Spectrum

The most common algorithmic failure in async RL—across **both colocated async (`colocate_async`) and disaggregated full async**—is keeping the synchronous default of recomputing `old_log_prob` via a trainer forward pass.

In synchronous on-policy RL, every token in the batch is sampled from one frozen checkpoint, so trainer recomputation at least matches the generating weight version (leaving only numerical/kernel discrepancy between inference and training engines). Once **Partial Rollout** is enabled, that premise breaks down completely:

- **One trajectory is stitched from multiple weight versions**: Tokens $1\dots m$ are sampled from inference distribution $\mu_{v_k}$ under weights $v_k$, while post-resume tokens $m+1\dots T$ are generated under $\mu_{v_{k+1}}$ (or even $v_{k+2}$).
- **A single trainer-side forward pass for `old_log_prob` is inherently inaccurate**: When the trajectory reaches the trainer, the actor holds a single newer weight snapshot $v_{\text{async}}$ (or live $\theta$), while earlier checkpoints like $v_k$ have already been overwritten. Running one trainer forward pass over a multi-version stitched trajectory cannot reproduce the true per-segment behavior distribution and conflates engine discrepancy with policy staleness.
- **Consequently, for multi-version stitched trajectories, only the per-token `rollout_log_probs` ($\mu_{\text{old}}$) captured live by the inference engine during each segment's generation are exact.**

![Multi-version partial rollout trajectory assembly and Decoupled vs Bypass three-policy off-policy correction](./assets/async-rl-staleness-three-policy-correction.svg)

Guan et al. formalize this exact failure mode in ***Missing Old Logits in Asynchronous Agentic RL: Semantic Mismatch and Repair Methods for Off-Policy Correction*** (`arXiv:2605.12070`, 2026) as the **Missing Old Logits** problem.

Under the ideal decoupled off-policy formulation for heterogeneous systems (see [Logprobs, Importance Sampling, and Train-Infer Consistency](/post/rl-importance-ratio-grpo-variants-consistency) and [Selective Importance Sampling (SIS)](/post/selective-importance-sampling-off-policy-rl)), let $\mu_{\text{old}}$ be the inference-side rollout policy at version $\text{old}$, let $\pi_{\text{old}}$ be the training-side forward policy at that **same historical version $\text{old}$**, and let $\pi_\theta$ be the current trainable policy. The total importance ratio ideally factorizes into two semantically distinct terms:

$$
r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\mu_{\text{old}}(a_t \mid s_t)} = \underbrace{\frac{\pi_{\text{old}}(a_t \mid s_t)}{\mu_{\text{old}}(a_t \mid s_t)}}_{r_d\text{ (same-version train-infer discrepancy)}} \times \underbrace{\frac{\pi_\theta(a_t \mid s_t)}{\pi_{\text{old}}(a_t \mid s_t)}}_{r_s\text{ (same-engine policy staleness)}}
$$

Because $r_d$ and $r_s$ control different error sources, they require distinct constraints in the unified Masked Importance Sampling (MIS) view:

$$
\mathrm{MIS}_t = \underbrace{M_{[1/c,\, c]}(r_d)}_{\text{strict symmetric mask for numerical mismatch}} \cdot \underbrace{\Big(\mathbb{I}\{\hat{A}_t \ge 0\}\mathbb{I}\{r_s \le 1+\epsilon_{\text{high}}\} + \mathbb{I}\{\hat{A}_t < 0\}\mathbb{I}\{r_s \ge 1-\epsilon_{\text{low}}\}\Big)}_{\text{advantage-sign-dependent asymmetric PPO clipping}}
$$

**Under asynchronous updates and partial rollouts, however, the required historical training-side logits $\pi_{\text{old}}$ are missing.** When existing decoupled implementations substitute the available trainer-side forward pass $\pi_{\text{async}}$ (with $\theta \ge \text{async} \ge \text{old}$) for the missing $\pi_{\text{old}}$:

- Although the product $(\pi_{\text{async}} / \mu_{\text{old}}) \cdot (\pi_\theta / \pi_{\text{async}}) = \pi_\theta / \mu_{\text{old}}$ remains algebraically identical, **both factors lose their intended semantics (semantic entanglement)**:
  - $r_d^{\text{proxy}} = \pi_{\text{async}} / \mu_{\text{old}}$ mixes engine numerical mismatch with multi-step policy drift (most severely on earlier partial-rollout segments), causing a strict symmetric mask $M_{[1/c, c]}$ to falsely reject valid stale tokens—or forcing loose thresholds that admit noisy tokens;
  - $r_s^{\text{proxy}} = \pi_\theta / \pi_{\text{async}}$ understates true staleness and collapses identically to $1$ on the first mini-batch, nullifying PPO's asymmetric trust-region clip;
- **Proposition 1** in `arXiv:2605.12070` further proves that probability-space interpolation proxies (`linear_prox`: $\pi_{\text{prox}} = \alpha \mu_{\text{old}} + (1-\alpha)\pi_\theta$, or token-wise log-linear interpolation as in A-3PO) merely re-parameterize the effective clipping boundaries of the single total ratio $r_t(\theta) = \pi_\theta / \mu_{\text{old}}$ rather than recovering $\pi_{\text{old}}$.

```mermaid
%% caption: How multi-version partial rollouts trigger Missing Old Logits and the three engineering repair paths
flowchart TD
    T["Multi-Version Partial Rollout Trajectory<br/>Seg 1: μ(v_k) logged rollout_logp + Seg 2: μ(v_k+1)"] --> Q{"How to construct old_log_prob?"}
    Q -- "Legacy: recompute π_async on trainer" --> F["Missing Old Logits Entanglement<br/>r_d mixes staleness, r_s understates lag<br/>Extra forward pass + CPU weight swaps"]
    Q -- "Practical Default: Bypass Mode" --> B["Anchor π_old ≡ μ_old (rollout_log_probs)<br/>Skip inaccurate trainer old_logp pass<br/>Apply Clip / TIS / CISPO on r = π_θ / μ_old"]
    Q -- "Exact Recovery (arXiv:2605.12070)" --> E["Recover True Historical π_old<br/>1) Snapshot version switching<br/>2) Dedicated old-logit model overlap<br/>3) Pre-sync interrupt & compute"]
    Q -- "Low-Cost Approx (arXiv:2605.12070)" --> W["Revised PPO-EWMA<br/>Staleness-aware decay β_prox ≈ W/(W+2)<br/>Auto-reset θ_prox ← θ when ρ_t below τ"]
```

This analysis makes clear **why Bypass Mode is strongly preferred in `colocate_async` and multi-version partial-rollout pipelines**, and where more elaborate repair methods fit:

1. **Why Bypass Mode (`bypass_mode=True` / `use_rollout_log_probs=True`) is the default practical choice**:
   Because one trainer checkpoint cannot compute exact $\pi_{\text{old}}$ across multi-version segments, recomputing `old_log_prob` on the trainer wastes a full no-grad forward pass—plus $N$ `save_model_to_cpu` and $2(N-1)$ `restore_model_from_cpu` weight swaps across $N$ mini-batches in `verl` `separate_async`—only to produce semantically entangled ratios. **Bypass Mode** sets $\pi_{\text{old}} \equiv \mu_{\text{old}} = \pi_{\text{rollout}}$, skipping the inaccurate trainer pass so the denominator stays strictly faithful to each segment's recorded sampling distribution, and feeds $r_t(\theta) = \pi_\theta(a_t \mid s_t) / \mu_{\text{old}}(a_t \mid s_t)$ directly into PPO/GRPO clipping, TIS/RS, CISPO, or [Score Centering](/post/score-centering-off-policy-rl-gradient) (paired with [Rollout Routing Replay (R3)](/post/moe-rl-routing-replay-r2-r3) for MoE models).

> [!IMPORTANT]
> Reusing `rollout_log_probs` directly as the denominator (Bypass Mode) does **not** eliminate the trainer's differentiable forward pass. The trainer still runs a full forward pass to compute the numerator $\log \pi_\theta(a_t \mid s_t)$ with gradients; what it skips is the extra no-grad forward pass for an inaccurate $\pi_{\text{old}}$ and CPU weight snapshot swaps, while keeping the denominator anchored to the true per-segment sampling distribution.

2. **What if you also need strict separation between discrepancy masking ($r_d$) and staleness clipping ($r_s$)?**
   Bypass Mode folds $r_d$ and $r_s$ into a single total ratio $r_t(\theta)$ governed by one threshold. `arXiv:2605.12070` evaluates two systematic routes beyond Bypass for restoring decoupled correction:
   - **Route A — Three Exact Old-Logit Acquisition Strategies**:
     1. *Snapshot-based version tracking*: Retain historical weight snapshots in host RAM and reload each segment's exact generating version to compute true $\pi_{\text{old}}$. Highest fidelity, but heavy I/O and memory cost—on Qwen3-30B-A3B it requires $76.4\text{ GB}$ CPU storage, $14.2\text{ s}$ switch latency, and $150\text{ s}$ extra time.
     2. *Dedicated old-logit model*: Partition a dedicated forward-only actor to overlap old-logit computation with gradient updates; net speedup depends strongly on the GPU split ratio ($-6.8\%$ at $1:2$, vs. $+7.17\%$ overhead at $1:3$).
     3. *Synchronization via partial rollout interruption*: Right before weights advance from $v \to v+1$, interrupt rollout workers and temporarily repurpose those GPUs via Ray to evaluate exact $\pi_v$ on the returned partial prefixes before $v$ is overwritten. Avoids snapshot memory at the cost of synchronization stalls and reconfiguration overhead.
   - **Route B — Low-Cost Approximate Decoupling via Revised PPO-EWMA**:
     Maintains an exponentially-weighted moving average parameter anchor $\theta_{\text{prox}}^{(t)}$ as $\pi_{\text{prox}}$ ($r_d = \pi_{\text{prox}}/\mu_{\text{old}},\; r_s = \pi_\theta/\pi_{\text{prox}}$) with two async-aware refinements: (1) a staleness-window decay $\beta_{\text{prox}} \approx W_{\text{stale}} / (W_{\text{stale}} + 2)$ that centers $\theta_{\text{prox}}$ near the middle of the asynchronous version window; and (2) an automatic reset $\theta_{\text{prox}}^{(t)} \leftarrow \theta^{(t)}$ whenever the active Train-Infer Mask fraction $\rho_t$ drops below $\tau$ (default $\tau = 0.9$), preventing reference lag from collapsing token retention. On Qwen3-4B and Qwen3-30B-A3B across $\tau^2$-Bench and VitaBench, Revised PPO-EWMA consistently outperforms naive Decoupled PPO ($\pi_{\text{async}}$) and `linear_prox` while approaching Snapshot accuracy at a fraction of the cost ($15.2\text{ GB}$ vs. $76.4\text{ GB}$ CPU memory; $34\text{ s}$ vs. $150\text{ s}$ extra time on 30B MoE).

The table below summarizes the trade-offs across all four `old_log_prob` strategies under partial rollout:

| Strategy | Denominator / Anchor Construction | Multi-Version Semantic Fidelity | Extra Memory & Compute Cost | Best-Fit Regime |
| :--- | :--- | :--- | :--- | :--- |
| **Trainer Recompute $\pi_{\text{async}}$ (Naive Decoupled)** | Recompute `old_logp` with current / window-start trainer weights | **Corrupted** (Missing Old Logits entangles $r_d$ and $r_s$) | High (extra no-grad forward + CPU weight swaps) | Strictly synchronous $\tau=0$ only; **avoid under async partial rollout** |
| **Bypass Mode (2-Policy Anchor)** | $\pi_{\text{old}} \equiv \mu_{\text{old}}$ (direct `rollout_log_probs`) | **Exact behavior probabilities**; shares one constraint for $r_d \cdot r_s$ | **Lowest (zero extra forward, zero snapshot swaps)** | **Default choice for `colocate_async` and high-throughput full async** |
| **Revised PPO-EWMA (Approx. Decoupled)** | EWMA weights $\theta_{\text{prox}}$ ($\beta \approx \frac{W}{W+2}$ + mask auto-reset) | Tracks version-window center; preserves dual-constraint benefits | Moderate-low (single lightweight proxy, no multi-version reloads) | High-staleness agentic RL / MoE where separate $r_d$ and $r_s$ tuning matters |
| **Exact Old-Logit Recovery (Snapshot / Dedicated / Interrupt)** | Recompute exact $\pi_{\text{old}}$ per segment's true historical version $v_k$ | **Exact** (restores ideal two-factor decomposition) | Very high (host RAM snapshots / GPU partition / sync stalls) | Controlled baselines and high-sensitivity algorithmic ablations |

In **Decoupled three-policy mode** (using exact $\pi_{\text{old}}$ or PPO-EWMA $\pi_{\text{prox}}$ as $\pi_{\text{anchor}}$), combining truncated importance sampling (TIS) with a token- or sequence-level rejection-sampling mask $M_t \in \{0, 1\}$ yields:

$$
w_t = \min\!\left(\frac{\pi_{\text{anchor}}(a_t \mid s_t)}{\mu_{\text{old}}(a_t \mid s_t)},\; C_{\max}\right), \qquad r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\text{anchor}}(a_t \mid s_t)}
$$

$$
\mathcal{L}_{\text{async}}(\theta) = -\mathbb{E}\!\left[M_t \cdot \mathrm{sg}(w_t) \cdot \min\!\big(r_t(\theta)\hat{A}_t,\; \mathrm{clip}(r_t(\theta), 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}})\hat{A}_t\big)\right]
$$

Switching to **Bypass two-policy mode** (`old_logp=None`, setting $\pi_{\text{anchor}} \equiv \mu_{\text{old}}$) reduces $w_t \equiv 1$ and places $r_t(\theta) = \pi_\theta(a_t \mid s_t) / \mu_{\text{old}}(a_t \mid s_t)$ directly inside the clipped surrogate. The minimal PyTorch snippet below shows the exact gradient boundaries and masking logic for both modes:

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

## 3. Deep Dive Into Five Open-Source Async RL Frameworks

Based on upstream `main` snapshots verified in December 2026, the subsections below trace each framework's control plane, data plane, partial rollout mechanism, and weight synchronization path.

### 3.1 verl: From One-Step Off and Fully Async to V1 TransferQueue Async

`verl` (`volcengine/verl`) exhibits the clearest architectural progression from a synchronous single-controller loop to a control/data-disaggregated streaming engine:

1. **Async Servers and `AgentLoop` (PR #1138 / #2124)**: Replaced blocking SPMD generation with async HTTP/AsyncLLM servers and introduced `AgentLoopBase` / `AgentLoopManager` for multi-turn tool loops and request-level load balancing without changing the colocated training loop.
2. **One-Step Off-Policy (PR #2231)**: Separated rollout and training onto distinct resource pools with a one-step pipeline offset, hiding training latency behind the next rollout batch while still blocking on batch-level stragglers.
3. **V0 `fully_async_policy` (PR #2981, now archived in `verl-recipe`)**: Decoupled execution into `Rollouter`, `MessageQueue`, `Trainer`, and `ParameterSynchronizer`, exposing four operating regimes via three knobs:
   - `trigger_parameter_sync_step = 1, staleness_threshold = 0`: disaggregated on-policy pipeline;
   - `trigger_parameter_sync_step > 1, staleness_threshold = 0`: streaming multi-mini-batch local updates with start/end boundary waits;
   - `staleness_threshold > 0, partial_rollout = False`: pre-generates stale samples to remove initial waits while still draining active tasks at sync time;
   - `staleness_threshold > 0, partial_rollout = True`: aborts in-flight rollouts at sync time and resumes them afterward, removing active-tail waits.
4. **Mainline V1 Async Trainer + `TransferQueue` (PR #5401 and `docs/advance/v1_async_trainer.md`)**: On current `main`, V0 `MessageQueue` recipes are superseded by the unified `verl.trainer.main_ppo` V1 trainer, where **TransferQueue** replaces the single-controller message queue to eliminate host-memory and serialization bottlenecks.

![verl V1 asynchronous execution flow across AgentLoopManagerTQ, FullyAsyncLLMServerClient, StreamingDataloaderAsync, TransferQueue, Rollout Correction, and CheckpointEngine](./assets/async-rl-verl-flow.svg)

Four engineering mechanisms define `verl`'s V1 async trainer:

- **Unified Async Modes with Hybrid GPU Lending**: Supports both `colocate_async` (colocated watermark over-provisioning + partial-rollout approximate async with `parameter_sync_step = 1` and no static pool split) and `separate_async` (dedicated rollout and trainer pools). Enabling `hybrid_rollout.enable_switch=True` under `separate_async` allows idle trainer GPUs to spin up hybrid rollout replicas between steps and help fill the buffer, reclaiming them automatically once ready groups cross the adaptive `switch_threshold_ratio`.
- **CPU Control Plane (`StreamingDataloaderAsync`)**: A dedicated CPU Ray actor manages `StatefulDataLoader` and TransferQueue metadata, sizing concurrency in unfinished session slots (`watermark_batches`). Under `colocate_async`, rollout only runs while `sample()` blocks so it cannot outpace training; under `separate_async`, `max_outstanding_batches` caps unconsumed groups so fast rollout pools cannot flood host memory or waste compute on evicted groups.
- **Built-In Partial Rollout and Bypass / Decoupled Correction**: `FullyAsyncLLMServerClient` retains completed tokens and log-probs on abort and resumes via KV prefill under newer weights. `max_off_policy_threshold` (default `8` model versions) pairs with `max_off_policy_strategy` (`drop` to evict stale groups or `wait` to pause sampling until threshold-reaching in-flight groups finish). If `separate_async` recomputes $\pi_{\text{old}}$ on the trainer, preserving a single window $\pi_{\text{old}}$ across $N$ mini-batches requires $N$ `save_model_to_cpu` and $2(N-1)$ `restore_model_from_cpu` calls—whereas enabling `algorithm.rollout_correction.bypass_mode=True` skips those CPU weight swaps and avoids the Missing Old Logits semantic corruption analyzed in Section 2.4.
- **Pluggable `CheckpointEngine`**: Supports full `nccl`, shard-local lossless sparse `delta_sharded`, and zero-all-gather `sharded_p2p` over NIXL/HIXL.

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

`AReaL` (`inclusionAI/AReaL`, paper `arXiv:2505.24298`) established the canonical blueprint for combining fully asynchronous disaggregated execution, interruptible multi-version partial rollout, and a decoupled PPO objective on large-scale reasoning tasks.

![AReaL fully asynchronous architecture connecting StalenessManager, RolloutController, interruptible pause-resume inference workers, Replay Buffer, and Decoupled PPO TrainController](./assets/async-rl-areal-flow.svg)

In the live upstream implementation (`areal/infra/controller/rollout_controller.py`, `areal/infra/staleness_manager.py`, `areal/engine/sglang_remote.py`), three mechanisms govern the loop:

- **Dual-Constraint Admission Gate (`StalenessManager`)**: Rather than saturating inference workers blindly, `RolloutController` queries `StalenessManager.get_capacity()` before every submission, binding both maximum concurrency $C_{\max}$ and maximum off-policy staleness $\eta$ (`max_staleness`):

$$
C = \min\!\Big(C_{\max} - N_{\text{run}},\;\; (\eta + v + 1) B - (N_{\text{acc}} + N_{\text{run}})\Big)
$$

  Here $v$ is the inference engine's active weight version, $B$ is `consumer_batch_size`, and $N_{\text{run}}, N_{\text{acc}}$ are the running and accepted rollout counts. Enforcing this admission bound ensures that accepted trajectories stay within lag $\eta$ by the time the trainer consumes them. Upstream code also includes `on_version_recovered(version)`: on checkpoint resume, $v$ jumps from $0$ to the restored version, so `accepted` must be initialized to $v \cdot B$ to prevent a burst of $v \cdot B$ extra submissions.
- **Interruptible Pause-Resume Inference (`RemoteInfEngine`)**: When `TrainController` finishes an update and initiates distributed weight broadcast (NCCL or `awex`), inference servers invoke `pause_generation()` / `abort_all_requests()`, preserving every unfinished sequence's generated tokens and per-token `log_probs`. After the new weights land, servers reconstruct KV caches over the retained prefix via prefill and resume decoding—allowing a single long reasoning trace to span $v_k, v_{k+1}, \dots$ with zero wasted tokens and zero tail waiting.
- **Replay Buffer and Decoupled PPO**: Completed trajectories enter the replay buffer for asynchronous consumption by `TrainController`. To stabilize updates over multi-version off-policy traces, `AReaL` decouples the behavior policy $\pi_{\text{behav}}$ (recorded by rollout workers) from the proximal policy $\pi_{\text{prox}}$ (trainer window anchor), applying clipped importance correction on $\pi_{\text{prox}} / \pi_{\text{behav}}$ while preserving standard PPO trust-region clipping on $\pi_\theta / \pi_{\text{prox}}$.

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

`ROLL` (`alibaba/ROLL`, paper `arXiv:2506.06122`) and its asynchronous extension **ROLL Flash** (`arXiv:2510.11345`) target fine-grained asynchronous execution across both RLVR reasoning and multi-environment agentic RL. Rather than scheduling whole batches as atomic units, ROLL lowers asynchrony to the **individual prompt/sample** and **individual environment instance** level.

![ROLL and ROLL Flash asynchronous flow connecting multi-environment TrajEnvManager pools, LLM Proxy, transactional ReplayBuffer, sample filtering, RemoteBatch, and flexible placement trainers](./assets/async-rl-roll-flow.svg)

Upstream modules (`roll/distributed/scheduler/generate_scheduler.py`, `roll/pipeline/agentic/env_manager/traj_env_manager.py`, `docs_roll/.../async_training.md`) highlight four design choices:

- **Barrier-Free Environment-Granularity Loops (`TrajEnvManager`)**: Multi-turn agent workloads (coding, games, GUI, tool execution) suffer extreme per-episode variance. `ROLL` runs an independent `run_rollout_loop()` per environment instance with zero cross-environment barriers, partitioning heterogeneous environment types across workers via `tags`, `num_groups_partition`, and `max_env_num_per_worker`. The sole behavioral difference between sync and async modes is whether `TrajEnvManager` exits or keeps running after `rollout_scheduler.get_batch()` returns.
- **Transactional Epoch `ReplayBuffer`**: Inside `GenerateScheduler`, `ReplayBuffer` organizes running and completed `ExperienceItem` entries into `ItemsGroup` buckets keyed by `start_step`. It exposes explicit lifecycle operations—`begin()`, `commit()`, `abort()`, and `advance_step()` / `gc()`—governed by a single lookahead knob `async_generation_ratio` ($0$ for synchronous execution; integer $r_{\text{async}} \ge 1$ for generating $r_{\text{async}}$ steps ahead while garbage-collecting older epochs).
- **Streaming Rewards, Sample Filtering, and `TransferQueue` Integration**: A dedicated `RewardScheduler` overlaps reward evaluation with generation, while `rollout_filtering` drops zero-variance or malformed groups at sample granularity. Since mid-2026 (`PR #463`), ROLL also integrates `TransferQueue` via a `RemoteBatch` abstraction compatible with its existing `DataProto` contract.
- **Flexible Placement and Off-Policy Variants**: Roles (`actor_train`, `actor_infer`, `reward`) declare explicit GPU assignments via `device_mapping`, making colocated vs. disaggregated switching purely declarative. On the training side, `pg_variant` natively switches across `tis`, `cispo`, `topr`, `kimi15`, and `ppo` alongside MoE router replay.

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

NVIDIA's `NeMo-RL` (`NVIDIA-NeMo/RL`) refactored its early `async_grpo` path into a **`SingleControllerActor` + `TransferQueue (TQ)` Data Plane** architecture built around one clear separation: **centralized metadata orchestration with fully distributed worker-to-worker bulk tensor transfer**.

![NeMo-RL SingleControllerActor architecture decoupling metadata orchestration from TransferQueue bulk storage, pluggable PromptGroupSampler policies, disaggregated vLLM generation, and Megatron/AutoModel training](./assets/async-rl-nemo-rl-flow.svg)

Inspecting `nemo_rl/data_plane/README.md`, `nemo_rl/algorithms/single_controller.py`, and `nemo_rl/algorithms/async_utils/staleness_sampler.py` reveals four architectural pillars:

- **Strict Control/Data Plane Separation (`DataPlaneClient`)**: `SingleControllerActor` coordinates concurrent Rollout and Train pumps without ever pulling bulk tensors onto the driver. Disaggregated async vLLM engines (with optional PD disaggregation) stream through `RolloutReassembler` and write jagged `(sample_key, field)` columns into `TransferQueue` (supporting `simple`, `mooncake_cpu` RDMA + GDR, and `nixl` backends, plus NVMe SSD offload). The controller retains only compact `KVBatchMeta` handles (`keys`, unpadded `sequence_lengths`, and primitive `tags` for filter-without-fetch).
- **Zero-I/O Length-Balanced Sharding and Cross-Rank Padding Alignment**: Using `KVBatchMeta.sequence_lengths`, the driver runs `preshard.shard_meta_for_dp()` to balance packed sequence loads across DP ranks with zero TQ I/O, and stamps a uniform `global_forward_pad_seqlen` in `extra_info` so cross-rank collectives (MoE all-to-all, context parallelism) never hang on mismatched sequence shapes. Only each DP replica group's leader fetches columns from TQ and broadcasts them to its TP/CP/PP peers.
- **Five Built-In Pluggable `PromptGroupSampler` Policies**: Rather than scattering gating, selection, and eviction flags across multiple loops, NeMo-RL encapsulates the entire off-policy contract inside `PromptGroupSampler` (extensible via `module:ClassName`) with five built-in implementations:

| Sampler Class | Admission (Rollout Pump) | Selection (Train Pump) | Eviction & Straggler Policy | Best-Fit Scenario |
| :--- | :--- | :--- | :--- | :--- |
| `InOrderSampler` | Gated (one dispatch batch per step) | Exact `target_step == v_train` match | Keyed on `target_step` | Deterministic ablations and strict step alignment |
| `WeightFifoSampler` | Gated lookahead window | Drains oldest in-window `start_weight` first | Evicts outside weight window | Strict weight-version FIFO consumption |
| `ReadyFirstSampler` | Gated (up to $\tau_{\max}$ batches ahead) | Mixed-version ready-first selection | Evicts stale groups; bypasses slow versions | High throughput with hard admission lag bound |
| `WindowedSampler` | **Ungated** continuous over-sampling | Any ready group in $[v_{\text{train}}-\tau_{\max}, v_{\text{train}}]$ | Evicts aged groups and clears DP rows | Abundant inference capacity targeting minimal wait |
| `QueueRecycleSampler` | Prefetches next batch (Miles-style) | Completion-order FIFO dequeue | Strict age rejection at dequeue + prompt retry | High utilization without dropping hard prompts |

- **Reshard Refit and Per-Op Observability**: After Megatron-Core or AutoModel updates $\theta$, `nccl-reshard-refit` pushes weights back to vLLM workers. `MetricsDataPlaneClient` aggregates cluster-wide `frac_of_step`, per-op (`put`/`get`/`clear`) latency histograms, and jagged codec time so engineers can verify whether the data plane actually bounds step time.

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

`Miles` (`radixark/miles`, technical report `arXiv:2609.08368`) forked from `Slime` (`THUDM/slime`) and evolved Slime's clean three-module design into an enterprise-scale async RL stack targeting trillion-parameter MoE models and multi-turn agentic sandboxes.

`Slime` established the clean separation of:
- **Training System** (`RayTrainGroup` wrapping `MegatronTrainRayActor` or `FSDPTrainRayActor`),
- **Data Buffer** (`RolloutDataSourceWithBuffer` managing `Sample` states and partial-sample re-buffering),
- **Rollout System** (`RolloutManager` + `SGLangEngine` fleet + SGLang Router).

In Slime's original `train_async.py`, asynchrony overlapped one prefetched `rollout_manager.generate.remote(rollout_id + 1)` call with training, still synchronizing via `ray.get()` before `update_weights()`. `Miles` extends this foundation into **`FullyAsyncRolloutFn` (`--fully-async`)** with production-grade routing, filtering, and P2P transfer:

![Miles (Slime lineage) fully asynchronous flow across Miles/SGLang sticky router, SGLang engine fleet with TITO and R3, FullyAsyncRolloutFn, DefaultDataBuffer, RayTrainGroup, and P2P RDMA weight transfer](./assets/async-rl-miles-flow.svg)

Five engineering choices characterize `Miles`'s async pipeline:

- **Persistent Background Producer and Sample-Level Backfill (`FullyAsyncRolloutFn` + `SubmissionScheduler`)**: A long-lived asyncio task `_worker_loop()` paired with `SubmissionScheduler` (defaulting to sample-level backfill) keeps `rollout_batch_size` groups continuously in flight. Each training iteration simply calls `_drain()` on already-completed groups, compressing wall-clock iteration time from $T_{\text{rollout}} + T_{\text{train}}$ toward $\max(T_{\text{rollout}}, T_{\text{train}})$.
- **Two-Stage Filtering Buffer (`DefaultDataBuffer`)**: Cleanly separates put-time from get-time decisions:
  - **On `put()`**: Immediately drops deterministic rejections (`ABORTED` groups, missing-reward groups, and `--dynamic-sampling-filter-path` failures);
  - **On `get()`**: Checks `--max-weight-staleness` against the trainer's live `weight_version`, routing stale or aborted groups to `--async-unused-samples-handler` (`drop` or `retry` into `_retry_buffer`). Multi-policy runs compose per-policy buffers via `DefaultMultiDataBuffer`.
- **Sticky SGLang Routing and In-Place Fault Tolerance (`MilesRouter`)**: Critical for multi-turn agent harnesses and container sandboxes (see [Harbor and the Agentic RL Ecosystem](/post/harbor-agentic-rl-harness-ecosystem) and [Trajectory Compaction and Branching in Agentic RL](/post/agentic-rl-trajectory-compaction-branching)), the router preserves RadixAttention prefix-cache affinity while running continuous health checks. Workers failing consecutive probes are quarantined into `dead_workers` and recovered in place without restarting the run.
- **TITO and MoE R3 Numerical Alignment**: End-to-end Token-in-Token-out (TITO) eliminates detokenize/retokenize drift across multi-turn agent loops, while SGLang captures `rollout_routed_experts` for trainer-side Rollout Routing Replay (R3) alongside MXFP8/NVFP4 recipes and score centering.
- **Trillion-Parameter P2P RDMA Weight Transfer**: Alongside Slime's colocated CUDA IPC / tensor copy and distributed NCCL broadcast, Miles implements P2P RDMA refit that updates trillion-parameter MoE models across disaggregated clusters in seconds, followed by `flush_cache()` to invalidate stale KV entries.

## 4. Master Framework Comparison and Engineering Selection Guide

Comparing all five frameworks along identical architectural dimensions clarifies both where the ecosystem is converging and where each tool remains specialized:

| Dimension | `verl` (V1 Mainline) | `AReaL` | `ROLL` / `ROLL Flash` | `NeMo-RL` (SC + TQ) | `Miles` (`Slime` Lineage) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Controller Topology** | `V1 Async Trainer` + CPU actor `StreamingDataloaderAsync` | `RolloutController` + `StalenessManager` + `TrainController` | `GenerateScheduler` / `TrajEnvManager` (barrier-free envs) | `SingleControllerActor` driving concurrent Rollout/Train pumps | `train_async` + persistent `FullyAsyncRolloutFn` coroutine |
| **Data Plane / Queue** | `TransferQueue` (`Simple` / `Mooncake` / `RayRDT`), replacing V0 `MessageQueue` | In-memory / distributed Replay Buffer | Transactional `ReplayBuffer` (`ItemsGroup`) + TQ `RemoteBatch` | `DataPlaneClient` + `TransferQueue` (`Simple` / `Mooncake` / `NIXL` + SSD) | `DefaultDataBuffer` / `DefaultMultiDataBuffer` (pluggable) |
| **Partial Rollout** | Built-in `FullyAsyncLLMServerClient` abort-retain + KV prefill resume (colocated & separate) | Native `pause_generation()` / `abort` across weight versions | Per-env independent loops + sample-level oversampling/filter | `RolloutReassembler` cut-rows & abort recovery + streaming assembly | Abort/cancel recycling + sample-level backfill (`retry` / `drop`) |
| **Staleness Control** | `watermark_batches` + `max_outstanding_batches` + `max_off_policy_threshold` (`drop`/`wait`) | Exact admission formula $(\eta+v+1)B - (N_{\text{acc}}+N_{\text{run}})$ | `async_generation_ratio` + `advance_step` epoch GC | 5 pluggable `PromptGroupSampler`s (`InOrder` / `WeightFifo` / `ReadyFirst` / `Windowed` / `QueueRecycle`) | `--max-weight-staleness` at dequeue + capacity factor + `retry`/`drop` |
| **Weight Sync Transport** | `CheckpointEngine`: `NCCL`, `delta_sharded` (sparse), `sharded_p2p` (NIXL/HIXL) | Distributed NCCL / `awex` async weight exchange | Distributed NCCL / colocated in-place update | `nccl-reshard-refit` sharded refit | P2P RDMA (1T params in seconds), NCCL, colocated CUDA IPC |
| **Train / Infer Backends** | Train: FSDP / Megatron; Infer: vLLM / SGLang | Train: FSDP / Megatron; Infer: SGLang / vLLM | Train: Megatron / FSDP / DeepSpeed; Infer: vLLM / SGLang | Train: Megatron-Core / AutoModel; Infer: vLLM (with PD disagg) | Train: Megatron-LM / FSDP2 / TorchTitan; Infer: SGLang + Miles Router |
| **Best-Fit Workloads** | General research & production needing unified colocated/disaggregated/hybrid modes | Ultra-long CoT reasoning with heavy tail latency and high async concurrency | Heterogeneous multi-env agentic RL and streaming RLVR mixes | Large NVIDIA clusters needing custom samplers and data-plane telemetry | Frontier-scale MoE, sticky multi-turn agent sandboxes, MXFP8/NVFP4 RL |

> [!TIP]
> **Two infrastructure primitives are converging across frameworks**: first, **control/data-plane disaggregation via `TransferQueue`**, now shared by `verl`, `NeMo-RL`, and `ROLL` to remove driver memory bottlenecks; second, **zero-all-gather P2P or sparse sharded weight sync** (`verl`'s `sharded_p2p` / `delta_sharded` and `Miles`'s P2P RDMA) to eliminate rank-0 broadcast bottlenecks at frontier MoE scale.

### 4.1 Choosing Between Sync, Colocated Async, One-Step Off, and Full Async

Not every post-training run warrants full disaggregated asynchrony. Follow this progression based on cluster scale, tail severity, and training share:

1. **Stay Synchronous Colocated**: Small clusters ($\le 32$ GPUs), short responses ($\le 4\text{K}$ tokens), and mild tail ratio ($T_{\max} / \bar{T} < 2$). Time-slicing avoids cross-pool bandwidth tuning and preserves strict on-policy stability.
2. **Start with Colocated Async (`colocate_async`, Approximate Partial Rollout)**: When rollout dominates $75\%$–$90\%$ of wall time and tail ratios reach $T_{\max} / \bar{T} \ge 3$ on small-to-medium clusters (1–8 nodes), enabling `verl` `colocate_async` (with `watermark_batches = 2` and `bypass_mode = true`) captures $30\%$–$40\%$ end-to-end speedup with minimal operational friction and no static GPU split tuning.
3. **Validate One-Step Off Disaggregation**: When $T_{\text{train}}$ rises to $20\%$–$40\%$ of step time and you want to hide training compute first with minimal 1-step lag (`async_generation_ratio: 1` / `max_staleness = 1`).
4. **Move to Disaggregated Full Async with Partial Rollout**: At hundreds to thousands of GPUs, $16\text{K}$–$64\text{K}$ token reasoning chains, or sandboxed agentic workloads with $T_{\max} / \bar{T} \ge 4$ where single-pool switch/offload pauses become limiting. If response lengths drift mid-run and unbalance the static GPU ratio, enable adaptive lending (`verl`'s `hybrid_rollout.enable_switch`) or re-balance rollout/trainer allocations from step wait metrics.

### 4.2 GPU Pool Sizing and Debugging Async Staleness Collapse

Peak throughput in a disaggregated async cluster occurs when steady-state production and consumption rates match:

$$
\frac{N_{\text{rollout}}}{T_{\text{rollout}}^{(1)}} \approx \frac{N_{\text{train}}}{T_{\text{train}}^{(1)}}
$$

where $T_{\text{rollout}}^{(1)}$ and $T_{\text{train}}^{(1)}$ are single-GPU equivalent times to produce and consume one global batch. Because response lengths typically contract early and expand later during RL, **rollout pools usually claim $60\%$–$80\%$ of total GPUs**, buffered by a modest in-flight watermark (such as `watermark_batches = 2`) to absorb variance.

When a colocated-async or full-async RL run exhibits reward plateauing, entropy collapse, or gradient-norm spikes, audit four items in order:

1. **Verify `bypass_mode` and Missing Old Logits**: Whenever partial rollout is enabled (including `colocate_async`), confirm that training anchors directly on per-token `rollout_log_probs` (`bypass_mode=True`) or explicitly deploys Revised PPO-EWMA / exact old-logit recovery from `arXiv:2605.12070`—never recompute `old_log_prob` on a multi-version stitched trajectory using a single newer trainer checkpoint $\pi_{\text{async}}$; inspect quantiles of `abs(logp_train - logp_rollout)`.
2. **Track Realized Staleness and Version Span**: Monitor mean staleness, worst-case staleness (`trajectory_staleness_worst`), and within-trajectory version span (`trajectory_spans`). If worst-case staleness drifts above `max_staleness` (typical safe band: $1$–$4$ steps), check for missing admission caps (`max_outstanding_batches`) or uncalibrated counters after checkpoint resume.
3. **Check Length Bias and Rejection Rates**: When dropping stale groups (`drop`) instead of using partial rollout, compare average lengths of dropped vs. trained trajectories; also monitor RS / Train-Infer Mask retention $\rho_t$—if active retention drops below $0.9$ ($> 10\%$ tokens dropped), tighten staleness bounds, reset lagged reference anchors, or lower the learning rate.
4. **Isolate MoE Routing and Low-Precision Drift**: On MoE or FP8/FP4 runs, verify single-step train-infer KL divergence at $\tau_{\max}=0$ first, enable R3 (Router Replay), TIS/RS correction, and Score Centering as needed, and only then relax $\tau_{\max}$ gradually from $1$ to $2$–$4$.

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
