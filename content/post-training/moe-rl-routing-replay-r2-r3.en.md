---
title: "Routing Replay (R2 / R3) in MoE Reinforcement Learning: Mathematical Root Causes, Bias Trade-Offs, and Train-Inference Engineering"
subtitle: "R2/R3 mechanics, gating gradient flow, and distributed implementation across verl, Megatron, vLLM, SGLang, and slime under discrete Top-k flips"
keywords: ["Router Replay", "MoE", "Train-Infer Consistency", "verl", "Off-Policy"]
summary: "MoE models are sensitive to train-inference numerical drift and policy staleness in RL post-training, where small gating perturbations trigger discrete Top-k switches and raise importance-sampling variance. This article derives R2 and R3 mechanics, router gradient flow, and bias-variance trade-offs, and examines distributed implementations in Megatron-LM, verl, vLLM, SGLang, and slime."
sourceUpdated: "2026-12-29"
---

In RL post-training for Mixture-of-Experts (MoE) LLMs, vLLM or SGLang generates rollout trajectories while Megatron-LM or FSDP/VeOmni updates model weights. Both sides may load the exact same checkpoint. Even then, low-precision formats (FP8/BF16), reduction order, and parallel sharding create small numerical differences. Each router amplifies those differences at its discrete Top-$k$ boundary.

In a dense model, a $10^{-3}$ single-layer discrepancy typically causes only a small continuous probability shift. In a deep MoE model, the same perturbation can switch active experts for some tokens in early layers. The residual stream compounds those switches across layers. Training and inference log-probabilities then diverge sharply, importance sampling (IS) ratios spike, and runs hit entropy collapse or reward drops.

To suppress this sparse-routing mismatch, RL systems use two **Routing Replay** methods. **Vanilla Routing Replay (R2)** records old-policy routing inside the training engine and replays it across multi-step updates to remove staleness-driven expert drift. **Rollout Routing Replay (R3)** records the active expert IDs during inference sampling and replays them during training forward and activation-recomputation backward passes. R3 directly closes discrete routing divergence between training and inference.

Within Syscrafts's post-training series, this article complements [GRPO Algorithm Mechanics](/post/grpo-algorithm-mechanics), [Selective Importance Sampling (SIS)](/post/selective-importance-sampling-off-policy-rl), [Score Centering](/post/score-centering-off-policy-rl-gradient), and [Bitwise Train-Inference Alignment in MiniMax-M4 and Forge V2.0](/post/minimax-m4-rl-mopd-forge). Those articles cover loss clipping, rejection sampling, gradient centering, and deterministic kernels. This article focuses on alignment, optimization bias, and distributed implementation at the **MoE sparse routing layer**.

## 1. Theoretical Root Cause: Why Token-Level Surrogates Fail on MoE

### 1.1 First-Order Approximation of the Sequence Objective and Dual-Source Error Decomposition

Let $\theta$ be the model parameters and $\pi_\theta$ be the training-engine policy distribution. Let $\mu_{\theta_{\mathrm{old}}}$ be the inference-engine policy using older weights $\theta_{\mathrm{old}}$. Given a prompt $x \sim \mathcal{D}$, a response $y = (y_1, \dots, y_{|y|})$, and a sequence-level scalar reward $R(x, y)$, the true RL objective maximizes expected sequence reward:

$$
\mathcal{J}^{\mathrm{seq}}(\theta)
= \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)}\big[R(x, y)\big]
= \mathbb{E}_{x \sim \mathcal{D},\, y \sim \mu_{\theta_{\mathrm{old}}}(\cdot \mid x)}\!\left[
\frac{\pi_\theta(y \mid x)}{\mu_{\theta_{\mathrm{old}}}(y \mid x)}\, R(x, y)
\right]
$$

Differentiating with respect to $\theta$ yields the exact sequence-level importance-sampled policy gradient:

$$
\nabla_\theta \mathcal{J}^{\mathrm{seq}}(\theta)
= \mathbb{E}_{x \sim \mathcal{D},\, y \sim \mu_{\theta_{\mathrm{old}}}(\cdot \mid x)}\!\left[
\frac{\pi_\theta(y \mid x)}{\mu_{\theta_{\mathrm{old}}}(y \mid x)}\, R(x, y)
\sum_{t=1}^{|y|} \nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t})
\right]
$$

On long chain-of-thought rollouts, the sequence ratio $\frac{\pi_\theta(y \mid x)}{\mu_{\theta_{\mathrm{old}}}(y \mid x)} = \prod_{t=1}^{|y|} \frac{\pi_\theta(y_t \mid x, y_{<t})}{\mu_{\theta_{\mathrm{old}}}(y_t \mid x, y_{<t})}$ explodes or vanishes exponentially with sequence length. Direct optimization becomes numerically unstable. REINFORCE, PPO, and [GRPO](/post/grpo-algorithm-mechanics) therefore use a token-level surrogate objective:

$$
\mathcal{J}^{\mathrm{token}}(\theta)
= \mathbb{E}_{x \sim \mathcal{D},\, y \sim \mu_{\theta_{\mathrm{old}}}(\cdot \mid x)}\!\left[
\sum_{t=1}^{|y|}
\operatorname{sg}\!\left[
\frac{\pi_\theta(y_t \mid x, y_{<t})}{\mu_{\theta_{\mathrm{old}}}(y_t \mid x, y_{<t})}
\right]
R(x, y)\, \log \pi_\theta(y_t \mid x, y_{<t})
\right]
$$

Here $\operatorname{sg}[\cdot]$ denotes stop-gradient. *Stabilizing Reinforcement Learning with LLMs: Formulation and Practices* (`arXiv:2512.01374`) shows that **$\mathcal{J}^{\mathrm{token}}(\theta)$ is a first-order approximation to $\mathcal{J}^{\mathrm{seq}}(\theta)$ around $\pi_\theta \approx \mu_{\theta_{\mathrm{old}}}$**. Differentiating gives:

$$
\nabla_\theta \mathcal{J}^{\mathrm{token}}(\theta)
= \mathbb{E}_{x \sim \mathcal{D},\, y \sim \mu_{\theta_{\mathrm{old}}}(\cdot \mid x)}\!\left[
\sum_{t=1}^{|y|}
\frac{\pi_\theta(y_t \mid x, y_{<t})}{\mu_{\theta_{\mathrm{old}}}(y_t \mid x, y_{<t})}\,
R(x, y)\, \nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t})
\right]
$$

The identity $\nabla_\theta \mathcal{J}^{\mathrm{token}}(\theta) = \nabla_\theta \mathcal{J}^{\mathrm{seq}}(\theta)$ holds strictly if and only if $\pi_\theta = \mu_{\theta_{\mathrm{old}}}$, where every ratio equals $1$. Once the two policies diverge, the approximation error grows with sequence length. Introduce $\pi_{\theta_{\mathrm{old}}}$, the policy recomputed by the training engine on $\theta_{\mathrm{old}}$, to factor each token-level IS ratio into two terms:

$$
\frac{\pi_\theta(y_t \mid x, y_{<t})}{\mu_{\theta_{\mathrm{old}}}(y_t \mid x, y_{<t})}
= \underbrace{\frac{\pi_{\theta_{\mathrm{old}}}(y_t \mid x, y_{<t})}{\mu_{\theta_{\mathrm{old}}}(y_t \mid x, y_{<t})}}_{\text{Training-Inference Discrepancy}}
\;\times\;
\underbrace{\frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_{\theta_{\mathrm{old}}}(y_t \mid x, y_{<t})}}_{\text{Policy Staleness}}
$$

This factorization separates two independent error sources.

The first source is training-inference discrepancy ($\pi_{\theta_{\mathrm{old}}} / \mu_{\theta_{\mathrm{old}}}$). Both engines load identical weights. However, floating-point formats (FP8 vs. BF16), GEMM tiling, FlashAttention variants, and parallel reduction order produce different logits on identical inputs. Even under strict single-step on-policy updates ($\theta = \theta_{\mathrm{old}}$), this ratio still differs from $1$.

The second source is policy staleness ($\pi_\theta / \pi_{\theta_{\mathrm{old}}}$). The trainer splits one rollout batch into multiple mini-batches for multi-step updates, or an async pipeline consumes trajectories from older checkpoints. Both patterns move current weights $\theta$ away from $\theta_{\mathrm{old}}$.

### 1.2 Residual Cascading of Discrete Top-k Switches in MoE

Writing sparse expert routing explicitly inside the conditional probability exposes the non-smooth discontinuity unique to MoE. At token position $t$, denote the active expert index sets across all $L$ MoE layers as $e^{\mu}_{\mathrm{old}, t}$ (inference), $e^{\pi}_{\mathrm{old}, t}$ (old training policy), and $e^{\pi}_{t}$ (current training policy):

$$
\frac{\pi_\theta(y_t \mid x, y_{<t})}{\mu_{\theta_{\mathrm{old}}}(y_t \mid x, y_{<t})}
= \underbrace{
\frac{\pi_{\theta_{\mathrm{old}}}\!\left(y_t \mid x, y_{<t},\, e^{\pi}_{\mathrm{old}, t}\right)}
{\mu_{\theta_{\mathrm{old}}}\!\left(y_t \mid x, y_{<t},\, e^{\mu}_{\mathrm{old}, t}\right)}
}_{\text{train-infer numerical + routing discrepancy}}
\;\times\;
\underbrace{
\frac{\pi_\theta\!\left(y_t \mid x, y_{<t},\, e^{\pi}_{t}\right)}
{\pi_{\theta_{\mathrm{old}}}\!\left(y_t \mid x, y_{<t},\, e^{\pi}_{\mathrm{old}, t}\right)}
}_{\text{parameter staleness + expert drift}}
$$

At each MoE layer $\ell$, the router projects the normalized hidden state $h_t^{(\ell)}$ linearly into gating scores $g_t^{(\ell)} = W_{\mathrm{gate}}^{(\ell)} h_t^{(\ell)} \in \mathbb{R}^{E}$. It then applies the discrete $\operatorname{TopK}(\cdot, k)$ operator to select $k$ experts. This operator is discontinuous whenever the $k$-th and $(k+1)$-th expert scores sit close together.

First, a small numerical perturbation triggers an initial flip. Suppose BF16 rounding or parallel reduction order introduces a $10^{-3}$ gating logit difference between training and inference. If the margin between the $k$-th and $(k+1)$-th scores is smaller than that difference, the token switches experts at layer $\ell$ ($e^{\pi, (\ell)}_{\mathrm{old}, t} \neq e^{\mu, (\ell)}_{\mathrm{old}, t}$).

Second, residual connections cascade that flip across deeper layers. Replacing one expert at layer $\ell$ shifts the residual output $h_t^{(\ell+1)}$ by a finite jump proportional to the difference between the two expert outputs. That jump is typically an order of magnitude larger than the initial numerical noise, so it triggers further flips across layers $\ell+1, \dots, L$.

Third, both error sources compound during training. Measurements in *Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers* (`arXiv:2510.11370`) confirm that MoE routing diverges between training and inference (and across batch splits) even on identical inputs and weights. During multi-step off-policy updates, changes to $W_{\mathrm{gate}}$ add a second layer of flips ($e^{\pi}_{t} \neq e^{\pi}_{\mathrm{old}, t}$). The effective subnetwork jumps across many tokens and breaks the first-order approximation regime.

## 2. R2 and R3 Mechanics: Error Sources Removed and Costs Incurred

Routing Replay overrides the discrete expert indices chosen by $\operatorname{TopK}$ during forward and backward passes. The model therefore computes conditional probabilities along a fixed subnetwork path. Depending on which side records the indices and when training replays them, systems use **R2** or **R3**.

![Scope and bias-variance trade-off comparison across dynamic routing, Vanilla Routing Replay (R2), and Rollout Routing Replay (R3)](./assets/moe-routing-mismatch-r2-r3-mechanism.svg)

### 2.1 Side-by-Side Comparison of the Three Routing Modes

| Dimension | No Replay (Dynamic Routing) | Vanilla Routing Replay (R2) | Rollout Routing Replay (R3) |
| :--- | :--- | :--- | :--- |
| **Origin / Systematization** | Standard PPO / GRPO | GSPO baseline (`arXiv:2507.18071`), systematic analysis in `arXiv:2512.01374` | `arXiv:2510.11370` (Ma et al.), systematic analysis in `arXiv:2512.01374` |
| **Rollout Routing** | Dynamic inference routing $e^{\mu}_{\mathrm{old}, t}$ | Dynamic inference routing $e^{\mu}_{\mathrm{old}, t}$ (not returned) | Dynamic inference routing $e^{\mu}_{\mathrm{old}, t}$, captured and returned as `[T-1, L, K]` |
| **Training `old_log_prob` Pass** | Dynamic training routing $e^{\pi}_{\mathrm{old}, t}$ | Dynamic training routing $e^{\pi}_{\mathrm{old}, t}$ with **`RECORD`** caching | Executes **`REPLAY_FORWARD`**, forcing inference routing $e^{\mu}_{\mathrm{old}, t}$ |
| **Actor Update Forward / Recompute Backward** | Dynamic training routing $e^{\pi}_{t}$ | Executes **`REPLAY_FORWARD` / `REPLAY_BACKWARD`**, replaying $e^{\pi}_{\mathrm{old}, t}$ | Executes **`REPLAY_FORWARD` / `REPLAY_BACKWARD`**, replaying $e^{\mu}_{\mathrm{old}, t}$ |
| **Eliminated Error Factor** | None | Eliminates routing flips from **policy staleness** ($e^{\pi}_{t} \equiv e^{\pi}_{\mathrm{old}, t}$) | Eliminates routing flips from both **train-infer mismatch** and **policy staleness** ($e^{\pi}_{\mathrm{old}, t} = e^{\pi}_{t} \equiv e^{\mu}_{\mathrm{old}, t}$) |
| **Residual Distribution Gap** | Train-infer numerical + train-infer routing + parameter staleness + routing staleness | Train-infer numerical + **train-infer routing** + continuous parameter staleness | Train-infer numerical (continuous ops only) + continuous parameter staleness |
| **Added System Complexity** | None | Training-engine changes only (no inference engine or trajectory transport changes) | Requires inference engine `routed_experts` return plus end-to-end Buffer/Packing/CP/SP/PP alignment |
| **Optimization Bias Introduced** | None (but very high variance) | Introduced only during multi-step off-policy updates ($\theta \neq \theta_{\mathrm{old}}$) | Locks inference experts from Step 0 (bias grows faster under severe train-infer shift or high staleness) |

The factorization in Section 1 defines the exact boundary between R2 and R3.

R2 removes multi-step staleness flips, not train-inference mismatch. Under strict single-step on-policy training (syncing weights after 1 mini-batch), no multi-step staleness ($\theta \neq \theta_{\mathrm{old}}$) exists, so R2 has almost no effect. Under multi-mini-batch or multi-epoch off-policy training, R2 locks the trainer's initial $e^{\pi}_{\mathrm{old}, t}$ across later steps. However, it cannot close the initial gap between inference routing $e^{\mu}_{\mathrm{old}, t}$ and training routing $e^{\pi}_{\mathrm{old}, t}$.

R3 closes both train-inference routing gaps and multi-step staleness flips. The inference engine sends the exact expert path $e^{\mu}_{\mathrm{old}, t}$ back to the trainer. Even at Step 0, the trainer activates the same expert set as rollout, cutting train-inference KL and tail IS spikes.

Experiments on a 30B MoE model (hundreds of thousands of GPU hours) in `arXiv:2512.01374` confirm this boundary. Under strict on-policy schedules, basic policy gradients with IS correction and R3 already train stably. Once multi-step off-policy updates are enabled for throughput, pairing ratio clipping with Routing Replay is necessary to prevent staleness-driven instability.

### 2.2 Common Misconception: R2 and R3 Do Not Freeze Router Gating Gradients

Engineers often describe Routing Replay as "freezing the router," which is inaccurate. **R2 and R3 lock only the discrete expert indices `top_indices`. They do not block backward gradients to the gating weights $W_{\mathrm{gate}}$.**

In `NVIDIA/Megatron-LM` main branch [`megatron/core/transformer/moe/router_replay.py`](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/moe/router_replay.py) and [`moe_utils.py`](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/moe/moe_utils.py), the replay forward path takes two lines:

```python title="megatron/core/transformer/moe/router_replay.py (excerpt)"
elif self.router_replay_action == RouterReplayAction.REPLAY_FORWARD:
    top_indices = self.target_topk_idx.to(scores.device)
    # Skip torch.topk; gather probabilities directly from current differentiable scores using replayed indices
    probs = scores.gather(1, top_indices)
    return probs, top_indices
```

The trainer still computes `scores` live from $W_{\mathrm{gate}}$ inside the autograd graph. `scores.gather(1, top_indices)` replaces only the index lookup with an external constant. Exact gradient coverage on $W_{\mathrm{gate}}$ depends on the gating formulation:

| Gating Configuration (Megatron-LM `moe_utils.py`) | Replay Forward Path | Backward Gradient Coverage on $W_{\mathrm{gate}}$ |
| :--- | :--- | :--- |
| **`softmax` + `use_pre_softmax=True`** | Apply `softmax` over all expert logits to get `scores`, then `gather(scores, top_indices)` | **All $E$ expert columns receive gradients** (via the global softmax Jacobian pushing selected vs. unselected experts competitively) |
| **`softmax` + `use_pre_softmax=False`** (Post-Softmax) | First `gather(logits, top_indices)`, then apply `softmax` only across the $k$ selected experts | **Only the $k$ replayed expert columns receive gating gradients**, while the remaining $E-k$ columns get `0` |
| **`sigmoid`** (e.g., DeepSeek-V3 style) | `scores = sigmoid(logits)`, bypass `scores + expert_bias` ranking, directly `gather(scores, top_indices)` and normalize | **Only the $k$ replayed expert columns receive gating gradients**, while the remaining $E-k$ columns get `0` |

> [!IMPORTANT] Where Do the Blocked Gradients Actually Come From?
> Across all three configurations, $W_{\mathrm{gate}}$ still receives valid gradients and updates for the next rollout round. Routing Replay blocks only the **expert MLP weight gradients for experts that $\pi_\theta$ would newly select ($e \in e^{\pi}_t \setminus e^{\mathrm{replay}}_t$)**. Under post-softmax or sigmoid routing, it also blocks gating gradients for those newly preferred experts. That is the exact physical source of replay bias.

### 2.3 Bias-Variance Trade-Off, Failure Boundaries, and 2026 Research

Locking discrete expert paths is a classic **bias-variance trade-off**.

#### Bias Boundaries Across Low- and High-Staleness Regimes

In the low-staleness regime (Step 0 or a few mini-batches), true routing change rates remain low. Most flips come from numerical jitter rather than policy updates. R3 removes severe variance from discrete jumps while adding negligible bias.

In the high-staleness or severe train-inference shift regime (large steps, multi-epoch runs, deeply asynchronous RL), $\theta$ moves further from $\theta_{\mathrm{old}}$. The current policy $\pi_\theta$ natively prefers new experts at more token positions. Continuing to force stale $e^{\mu}_{\mathrm{old}, t}$ causes two failure modes.

First, gradient direction bias grows. Newly preferred experts receive zero MLP weight updates. Cosine similarity between the replay gradient and the true $\nabla_\theta \log \pi_\theta$ drops monotonically as the flip rate rises.

Second, extreme weight-index mismatch appears. At rare positions, the old inference expert's live gating probability in the trainer drops near zero. Calling `gather` on that stale index distorts normalized combination weights and routes gradients into an expert branch the policy has nearly abandoned.

#### Selective Filtering (RDC) and Predictive Replay (PR2)

Two 2026 research lines address this static-replay bias ceiling through trajectory filtering and router prediction.

*Router Drift Control* (`arXiv:2610.21682`) measures the gradient bias from dropping newly selected training experts under R3. Instead of unconditional replay, it uses rollout-to-training routing divergence as an off-policy staleness signal. The trainer rejects high-drift trajectories at the sequence level and keeps native routing with unbiased gradients on low-drift samples. In async RL, RDC + TIS beats R3 alone by **4.5 percentage points** on AIME 2024/2025.

*PR2: Predictive Routing Replay* (`arXiv:2606.00395`) attaches a lightweight evolution predictor to each router. The inference engine selects rollout routes using predicted short-horizon router drift, and the trainer replays those routes. This keeps train-inference routing aligned while directing gradients toward emerging experts ahead of time.

#### Replay-Trace-Driven Dynamic Load Balancing

Once a system captures full `[T, L, K]` routing traces for R3, the trainer knows exact per-expert token loads before each micro-batch starts. It no longer relies on historical step heuristics. *ReLibra* (`arXiv:2605.08639`), *RoutePack* (`arXiv:2608.12146`), and Rollout-Driven EPLB in [MiniMax Forge V2.0 §5.4](/post/minimax-m4-rl-mopd-forge) use this trace for cross-node expert placement and intra-node hot-expert replication. These methods deliver **15%–60%** MoE training throughput gains.

## 3. End-to-End Engineering: From Rollout Capture to Distributed Replay in Megatron, verl, and slime

Scaling R3 to hundred- or thousand-GPU RL clusters is not difficult because of the two lines of `scores.gather(1, top_indices)`. The hard part is **keeping the index contract aligned across the inference engine, trajectory buffer, and 4D-parallel trainer**. One extra token, one miscounted dense layer, or one misaligned Context Parallel split maps wrong expert IDs onto the whole sequence. Training then crashes earlier than it would without R3.

![MoE R3 end-to-end dataflow: inference routed_experts capture, trajectory packing, and Megatron/verl distributed replay pipeline](./assets/moe-r3-rollout-trainer-pipeline.svg)

### 3.1 Inference-Side Capture: Tensor Layouts and Prefix Caching Constraints in vLLM and SGLang

Both vLLM and SGLang support expert routing capture on their main branches, with distinct output contracts and cache rules.

#### vLLM Route Capture (`--enable-return-routed-experts` / `AuxOutputConfig`)

With `--enable-return-routed-experts` enabled, vLLM returns logical expert IDs in `CompletionOutput.routed_experts` (offline) or base64-encoded `.npy` payloads (HTTP `/v1/*completions`, `/inference/v1/generate`). The array shape is **`(num_tokens - 1 - routed_experts_prompt_start, num_layer_visits, num_experts_per_tok)`**. It uses `uint8` when $E \le 256$ and `uint16` when $E > 256$.

The output has one fewer row than the total token count (`len - 1`). The final sampled token never enters another forward pass, so it has no routing record. The trainer must append a dummy row when assembling the full sequence. For example, `verl`'s `router_replay_utils.py` appends an all-zero row whenever `route_len == input_len - 1`, and `response_mask` masks that final position out of the loss.

Current vLLM main (`docs/training/rollout_artifacts/routed_experts.md`) **requires Prefix Caching to be enabled**, reversing earlier versions that required disabling it. `aux_output_connector` caches routing rows in TP Rank 0 host memory keyed by KV block hash. Multi-turn agents use `routed_experts_prompt_start` to skip client-held prefixes and use consistent-hash session affinity to avoid cross-replica recomputation. Large async clusters can write routing rows to shared object storage (such as Mooncake) via `object_key_prefix`, then reuse prefix routes across GRPO groups or branched trajectories through `cache_salt` and `AuxSampleReleaser`.

Hybrid multi-KV-group models combining Gated Delta Net and full attention (such as Qwen3.5) require vLLM `>= 0.22.0` for correct buffer sizing. `verl` PR `#6922` enforces this version check at startup. With `compact_layers: true`, dense layers occupy no rows. Otherwise, dense layers store `0` rows indexed by absolute `decoder_layer`.

#### SGLang Route Capture (`--enable-return-routed-experts`)

SGLang enables capture via `--enable-return-routed-experts` and the per-request `return_routed_experts` flag. `RoutedExpertsCapturer` in `python/sglang/srt/state_capturer/routed_experts.py` allocates fused shared-expert columns on device (`device_topk_size = topk_size + num_shared_columns`). When copying to host buffers and user outputs, it slices the columns down to `[:topk_size]`. Under DP-Attention or disaggregated All-to-All backends, it gathers local DP-rank rows across the attention-TP group with `attn_tp_all_gather_into_tensor` before readout (PR `#48691`).

When PP > 1, each stage passes its layer routing rows alongside activations via `PP_ROUTED_EXPERTS_KEY` to the next stage. The I/O rank then assembles the complete layer dimension. SGLang also reuses initial routing records when a session re-prefills (PR `#46209`), preserving route consistency across multi-turn trajectories.

### 3.2 Routing Metadata Overhead: Storage Format, Memory Footprint, and KV Cache Share

Each sequence of length $T$ stores `[T - 1, L_moe, K]` logical expert IDs. Compact unsigned integers (`uint8` at 1 byte for $E \le 256$, `uint16` at 2 bytes for $E > 256$) reduce memory by **4–8x** compared to PyTorch's default `int64` index dtype (8 bytes):

| Model & Storage Format | Bytes per Token | Single 32K Sequence | Single 128K Sequence | Global 8M-Token RL Batch |
| :--- | :---: | :---: | :---: | :---: |
| **Qwen3-30B-A3B** (48 layers, 128 experts, $K=8$, `uint8`) | `384 B/tok` | `12.00 MiB` | `48.00 MiB` | `3.00 GiB` |
| **DeepSeek-V3** (58 MoE layers, 256 experts, $K=8$, `uint8`) | `464 B/tok` | `14.50 MiB` | `58.00 MiB` | `3.62 GiB` |
| **64-layer 384-expert MoE** ($K=8$, `uint16`) | `1024 B/tok` | `32.00 MiB` | `128.00 MiB` | `8.00 GiB` |
| **64-layer MoE uncompressed `int64`** (PyTorch default index dtype) | `4096 B/tok` | `128.00 MiB` | `512.00 MiB` | **`32.00 GiB`** |

Comparing against KV cache puts this size in context. On Qwen3-30B-A3B, BF16 KV cache uses roughly `96 KiB/tok`, whereas `uint8` routing indices use `384 B/tok`. That is **only `0.4%` of KV cache volume**, matching vLLM documentation. Keeping indices in `uint8`/`uint16` through inference and transport, and casting to `int64`/`int32` inside each training layer right before `gather`, keeps host memory low. The common memory mistake is copying full-batch, all-layer `int64` tensors onto every Pipeline Stage's HBM ahead of time.

### 3.3 Training Kernel Hook: Megatron-LM Native `RouterReplay` State Machine

Early `verl` releases monkey-patched `TopKRouter.routing` at runtime via `router_replay_patch.py`. Current `NVIDIA/Megatron-LM` main builds native `RouterReplay` into `megatron/core/transformer/moe/router_replay.py`, enabled by `TransformerConfig.moe_enable_routing_replay=True`.

#### Three-State Machine (`RouterReplayAction`)

`RouterReplay` coordinates recording, forward replay, and recomputed backward replay through three states.

- `RECORD` runs standard `default_compute_topk` and saves `top_indices` into `recorded_topk_idx` for R2's `old_log_prob` pass.
- `REPLAY_FORWARD` reads `target_topk_idx`, runs `scores.gather(1, top_indices)` on differentiable `scores`, and pushes that tensor onto `replay_backward_list` during `set_target_indices`.
- `REPLAY_BACKWARD` serves activation recomputation (such as `recompute_granularity=full` or selective `moe` recompute). When backward reruns MoE routing, it pops micro-batch indices FIFO via `replay_backward_list.pop(0)` so recomputed backward paths match forward token-for-token.

#### CUDA Graph Static Buffers and Chunked Recomputation

For CUDA Graphs and async scheduling, Megatron-LM PR `#7310` binds contiguous static GPU buffers across all MoE layers via `set_global_static_buffers`. Under async recording, it allocates a double buffer `[2, max_tokens, num_layers, topk]` to prevent D2H copy races.

For ultra-long chunked sequences and selective MoE recomputation, PR `#8463` introduces `ChunkedRouterReplay`. When one layer calls `MoELayer.forward` multiple times across chunks, the single-call assumption fails with row-count mismatches. `ChunkedRouterReplay` binds each chunk's token slice directly to `MoELayer.forward(replay_topk_idx=...)`. Even if autograd recomputes checkpointed chunks out of order, every chunk replays its exact route.

### 3.4 Distributed Alignment: Engineering Differences Between verl (Megatron / VeOmni) and slime

When feeding global `[T, L, K]` routing indices into a cluster with Sequence Packing (THD), TP/SP, CP, EP, and PP/VPP, every framework must hold one invariant. **Packing, padding, quantization alignment, and sharding of the routing-index tensor must match `input_ids` identically.**

#### verl (Megatron and VeOmni Engines)

The details below are verified against `verl` main commit `91b5caeb` (2026-12-15). Training engines share one config, `RouterReplayConfig(mode="disabled" | "R2" | "R3")`, set under `actor.megatron.router_replay.mode` or `actor.veomni.router_replay.mode`. R3 mode also sets `rollout.enable_rollout_routing_replay=True`.

On Megatron (`verl/workers/engine/megatron/utils/router_replay_utils.py`), `set_router_replay_data` reuses the model's exact `preprocess_thd_engine`, `quant_align_size`, and `_context_parallel_layout`. It syncs both `zigzag` and `contiguous` CP layouts (see [LogP Memory Optimization Under CP and Sequence Packing](/post/verl-cp-packing-logp-memory-opt)), then scatters rows across SP ranks via `scatter_to_sequence_parallel_region`. R2 recording runs the inverse `gather_from_sequence_parallel_region` (`merge_router_topk_indices`) to rebuild the full sequence.

Under Interleaved 1F1B (VPP), each GPU alternates across non-contiguous virtual pipeline stages. `reorder_and_merge_vpp_layers` reads Megatron's `get_schedule_table` to rebuild the `(microbatch_id, model_chunk_id)` map and reassemble chunks in physical layer order. `iter_model_routers` visits only `TopKRouter` modules under `decoder`. It handles hybrid dense/MoE layers via `is_moe_layer` (VeOmni added absolute `decoder_layer` indexing in PR `#9200`) and skips MTP layers whose numbering restarts at 1.

When multi-turn tool calls (PR `#8721`) or partial prefix hits leave some tokens without rollout routes, `get_replay_topk` falls back per token using `replay_mask`:

```python title="verl/workers/engine/megatron/patch/router_replay_patch.py (excerpt)"
if replay_mask is not None:
    _, native_indices = default_compute_topk(scores, topk, num_groups=num_groups, group_topk=group_topk)
    indices = torch.where(replay_mask.to(scores.device).bool().unsqueeze(-1), indices, native_indices)
return scores.gather(1, indices), indices
```

On the VeOmni/FSDP engine (`verl/workers/engine/veomni/utils/router_replay.py`), unrecorded padding or tail rows arrive as all zeros. The engine falls back to native routing whenever a top-$k$ row contains duplicate expert IDs, so it explicitly rejects `topk=1`.

#### THUDM/slime

The details below are verified against `THUDM/slime` main commit `8ec3d9ed` (2026-12-04). Before training starts, `validate_routed_experts_tensor` in `slime/utils/routed_experts.py` runs three checks. It checks shape `(len(tokens) - 1, num_layers, topk)`, detects all-zero layers from missed SGLang PP gathers or prefix-cache holes (allowing only tiny counts of all-layer missing rows), and casts to `int64` to verify every expert ID lies strictly in `[0, num_experts - 1]` (preventing `uint8` wraparound at 256 experts).

For ultra-long sequences and large batches, `slime` stores `routed_experts` on disk through `TensorRef`. `RoutedExpertsMicrobatchPrefetcher` reads only the rows owned by the local CP/TP rank in a background thread pool per micro-batch window. On the host, it compacts non-contiguous layer views into pinned CPU memory so PP stages do not pin the full all-layer tensor through view references. At the end of every step, `RoutingReplay.assert_all_consumed()` verifies that forward and recomputed backward pop counts match.

`slime/utils/routing_replay.py` also aligns Top-$k$ column ordering. SGLang's deterministic biased Top-$k$ calls `torch.topk(..., sorted=False)`, whereas Megatron defaults to `sorted=True`. Summing BF16 activations in different column orders during MoE combine creates small rounding differences even for the same expert set, so the bridge aligns `sorted=False`.

The table below summarizes R2/R3 interfaces and capabilities across all five upstream projects:

| Open-Source Project (Verified Revision) | Role | Core Config / Interface | Key Engineering Features |
| :--- | :--- | :--- | :--- |
| **`vllm-project/vllm`** (`main`, PR `#28284` / `#33013` / `#71296`) | Rollout capture | `--enable-return-routed-experts`, `AuxOutputConfig`, `routed_experts_prompt_start` | Prefix-caching-bound host row store, `uint8`/`uint16`, Mooncake shared object store + `cache_salt` reuse |
| **`sgl-project/sglang`** (`main`, `bed301a5` / PR `#46209` / `#48691`) | Rollout capture | `--enable-return-routed-experts`, request field `return_routed_experts` | `RoutedExpertsCapturer`, shared-expert column trimming, DP-Attention/A2A restore, PP relay & re-prefill reuse |
| **`NVIDIA/Megatron-LM`** (`main`, PR `#7310` / `#8463`) | Training kernel | `TransformerConfig.moe_enable_routing_replay`, `RouterReplay`, `ChunkedRouterReplay` | 3-state machine (`RECORD` / `REPLAY_FORWARD` / `REPLAY_BACKWARD`), preserved gating gradients, double-buffered static GPU buffers & chunked recompute |
| **`verl-project/verl`** (`main` `91b5caeb`) | RL orchestration | `actor.<engine>.router_replay.mode` (`R2`/`R3`), `rollout.enable_rollout_routing_replay` | Megatron & VeOmni dual engines, THD + CP (`zigzag`/`contiguous`) + SP + VPP alignment, `replay_mask` partial fallback |
| **`THUDM/slime`** (`main` `8ec3d9ed`) | RL orchestration | `--use-rollout-routing-replay`, `RoutingReplay`, `validate_routed_experts_tensor` | Strict integrity validation, disk `TensorRef` async prefetching, PP layer view compaction, consumption-count assertions & `sorted=False` order alignment |

## 4. Integration With Other Post-Training Stability Methods and Selection Boundaries

Train-inference mismatch and off-policy drift span the full RL stack, and each method acts at a distinct layer. The table below maps how Routing Replay composes with other stabilization techniques in this series:

| Stabilization Approach | Operating Layer | Primary Error Source Addressed | Typical Cost / Side Effects | Composition with R2 / R3 |
| :--- | :--- | :--- | :--- | :--- |
| **Bitwise Train-Inference Alignment** (e.g., [Forge V2.0 §5.4](/post/minimax-m4-rl-mopd-forge), Batch-Invariant Kernels, FP16 `arXiv:2510.26788`) | Low-level kernels & FP format | Eliminates Step-0 train-infer numerical diff (and Step-0 routing flips along with it) | High custom-kernel maintenance, ~4%–15% end-to-end throughput cost (FP16 requires overflow scaling care) | Full-stack bitwise alignment removes the need for Step-0 R3, while multi-step off-policy may still evaluate R2 |
| **Routing Replay (R2 / R3)** | MoE routing layer | Eliminates non-smooth probability jumps from discrete Top-$k$ expert switches | Requires capturing/aligning `[T-1, L, K]` metadata, adds gradient bias under high staleness | **Structural alignment layer for MoE RL**, composes orthogonally with all downstream loss/gradient methods |
| **Sequence-Level IS & Clipping** (GSPO, CISPO, TIS, MIS, IcePop) | Policy loss layer | Suppresses heavy-tailed IS ratios and exploding gradients on low-probability tokens | Truncation/masking breaks zero-mean condition or discards useful off-policy signal | `arXiv:2512.01374` shows **Clip + R2/R3** are complementary under multi-step off-policy, pair with RDC filtering at very high staleness |
| **Selective Importance Sampling ([SIS](/post/selective-importance-sampling-off-policy-rl))** | Sample-weighting layer | Converts in-envelope off-policy tokens into exact on-policy samples via Top-$K$ rejection sampling | Requires caching/sending vocab Top-$K$ probabilities, relies on close proposal-target support | **Strong synergy**: R3 suppresses MoE routing-flip spikes first, directly raising SIS acceptance rates |
| **Score Centering ([SC](/post/score-centering-off-policy-rl-gradient))** | Gradient debiasing layer | Additively removes mean score drift left by residual mismatch and clipping | Requires computing expected score under the sampling distribution (or Top-$K$ rescaled proxy) | **Orthogonal stacking**: R3 removes discrete routing spikes while SC removes continuous-op and staleness mean drift |

When deploying MoE RL on the open-source stack (`verl` / `slime` + `vLLM` / `SGLang` + `Megatron-LM`), follow these four steps in order:

1. Log train-infer `k3_KL` and `p99 |r - 1|`, and set `router_dtype=fp32` (`verl`'s Qwen3-30B-A3B recipe sets `moe_router_dtype=fp32`). Keeping BF16 gating amplifies single-layer routing noise.
2. Enable R3 for synchronous or lightly off-policy runs (1–4 mini-batches). Once vLLM/SGLang and trainer hooks are ready, R3 curbs Step-0 mismatch and intra-step drift for under 0.5% of KV-cache host memory, costing less than custom bitwise kernels.
3. Enable trainer-only R2 with loss-side corrections when the inference stack cannot change. If older servers lack `return_routed_experts` or disaggregated prefix transfer costs too much, use R2 for multi-step stability and pair it with TIS/MIS, SIS, or Score Centering for Step-0 drift.
4. Watch native routing flip rates under deep async staleness and avoid locking R3 blindly. High flip rates accumulate gradient bias. Shorten weight-sync intervals, add drift filtering (such as RDC) or relax replay, and let SIS and Score Centering correct residual off-policy bias.

## References

1. Wenhan Ma, Hailin Zhang, Liang Zhao, Yifan Song, Yudong Wang, Zhifang Sui, and Fuli Luo. **[Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers](https://arxiv.org/abs/2510.11370)**. arXiv:2510.11370, 2025. — Proposes Rollout Routing Replay (R3) and analyzes MoE train-inference routing divergence and alignment.
2. Chujie Zheng, Kai Dang, Bowen Yu, Mingze Li, Huiqiang Jiang, Junrong Lin, et al. **[Stabilizing Reinforcement Learning with LLMs: Formulation and Practices](https://arxiv.org/abs/2512.01374)**. arXiv:2512.01374, 2025. — Formulates token-level objectives as first-order approximations of sequence objectives, introduces the dual-source mismatch/staleness decomposition, and systematically compares R2 vs. R3 on a 30B MoE model.
3. Chujie Zheng, Shixuan Liu, Mingze Li, Xiong-Hui Chen, Bowen Yu, Chang Gao, et al. **[Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071)**. arXiv:2507.18071, 2025. — Introduces sequence-level importance ratios (GSPO) and first discusses Vanilla Routing Replay (R2) as a stabilization baseline for MoE GRPO.
4. Liangyao Jin, Zhixin Wang, Liming Liu, Mingjun Zhang, Zhengzhou Zhu, Fangcheng Fu, et al. **[Router Drift Control: Mitigating Off-Policy Degradation in Mixture-of-Experts Reinforcement Learning](https://arxiv.org/abs/2610.21682)**. arXiv:2610.21682, 2026. — Quantifies the gradient bias induced by R3 dropping newly selected training experts and proposes sequence-level routing drift filtering (RDC).
5. Daize Dong, Junlin Chen, Haolong Jia, Jiang Liu, Jiawei Wu, Huanwei Di, et al. **[PR2: Predictive Routing Replay for MoE-Based LLM Reinforcement Learning](https://arxiv.org/abs/2606.00395)**. arXiv:2606.00395, 2026. — Addresses router staleness in static replay via short-horizon predictive routing replay.
6. Chao Jin, Xinming Wei, Yinmin Zhong, Chengxu Yang, Bingyang Wu, Ruidong Zhu, et al. **[ReLibra: Routing-Replay-Guided Load Balancing for MoE Training in Reinforcement Learning](https://arxiv.org/abs/2605.08639)**. arXiv:2605.08639, 2026. — Leverages known R3 routing traces for micro-batch cross-node expert placement and intra-node hot-expert replication.
7. Penghui Qi, Zichen Liu, Xiangxin Zhou, Tianyu Pang, Chao Du, Wee Sun Lee, and Min Lin. **[Defeating the Training-Inference Mismatch via FP16](https://arxiv.org/abs/2510.26788)**. arXiv:2510.26788, 2025. — Analyzes BF16 mantissa rounding as a driver of train-inference mismatch and evaluates FP16 alignment.
8. NVIDIA Megatron-LM Team. **[Megatron-LM `router_replay.py` & `moe_utils.py`](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/moe/router_replay.py)**. GitHub (verified against main including PR `#7310`, PR `#8463`), 2026. — Native `RouterReplay`, `ChunkedRouterReplay`, and differentiable gating replay via `scores.gather(1, top_indices)`.
9. verl Team. **[verl Router Replay Examples & Megatron/VeOmni Implementation](https://github.com/verl-project/verl/tree/main/examples/router_replay)**. GitHub (verified against main commit `91b5caeb`), 2026. — `RouterReplayConfig` (R2/R3), THD/CP/SP/VPP distributed alignment, and `replay_mask` partial fallback.
10. vLLM Team. **[Routed Experts Return (MoE Routing Replay / R3)](https://github.com/vllm-project/vllm/blob/main/docs/training/rollout_artifacts/routed_experts.md)**. GitHub (PR `#28284` / `#33013` / `#71296`), 2026. — Specification for `--enable-return-routed-experts`, Prefix Caching host row storage, and Mooncake shared object store reuse.
11. SGLang Team. **[SGLang `RoutedExpertsCapturer`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/state_capturer/routed_experts.py)**. GitHub (commit `bed301a5`, PR `#46209` / `#48691`), 2026. — Inference-side route capture, shared-expert column trimming, DP-Attention/A2A reconstruction, and PP relay.
12. THUDM slime Team. **[slime `routing_replay.py` & `routed_experts.py`](https://github.com/THUDM/slime/blob/main/slime/utils/routing_replay.py)**. GitHub (verified against main commit `8ec3d9ed`), 2026. — Integrity validation, disk `TensorRef` lazy prefetching, PP view compaction, and `sorted=False` column-order alignment.
