---
title: "DeepSeek MTP vs. DSpark Speculative Decoding: Chained Autoregressive and Block Diffusion Mechanics"
subtitle: "Serial drafting latency, sequential chained MTP, DFlash single-pass block diffusion, DSpark semi-autoregressive refinement, and confidence-scheduled verification"
keywords: ["Speculative Decoding", "MTP", "Block Diffusion", "DSpark", "SGLang"]
summary: "Conventional speculative decoding and DeepSeek MTP still draft token by token, so drafting latency scales linearly with draft length. Based on the DeepSeek-V3, DFlash, and DSpark papers and upstream SGLang and vLLM codebases, this article compares chained MTP, single-pass block diffusion, semi-autoregressive sequential refinement, and prefix-survival dynamic verification scheduling."
sourceUpdated: "2026-12-29"
---

During autoregressive decoding, generating one token streams the entire model's weights from HBM into on-chip compute units. At low to moderate concurrency, memory bandwidth limits throughput and leaves Tensor Cores idle. **Speculative decoding** uses a cheap drafter to propose $K$ candidate tokens in advance. The target model then runs one parallel forward pass to verify all $K + 1$ positions, emitting multiple tokens for nearly the same memory transfer cost.

Speculative methods differ across three axes: draft generation, draft attachment, and verification window scheduling. **DeepSeek MTP (Multi-Token Prediction)** builds sequential prediction modules inside the target model and drafts token by token along a causal chain. **DFlash** uses discrete masked **block diffusion**. It injects multi-layer target hidden states as context KV into a small drafter to emit an entire block in one forward pass. **DSpark** adds a compact sequential refinement head atop DFlash's parallel draft trunk. It also pairs a confidence head with empirical throughput curves to schedule verification lengths dynamically.

This article compares both routes using the DeepSeek-V3, DFlash, and DSpark papers. It also verifies upstream [`sgl-project/sglang`](https://github.com/sgl-project/sglang) (`371db3c`, 2026-12-10) and [`vllm-project/vllm`](https://github.com/vllm-project/vllm) (`a1c1b8a`, 2026-12-10), covering mechanics, mathematical boundaries, and production trade-offs.

## 1. Lossless Foundations of Speculative Decoding and the Serial Drafting Bottleneck

### 1.1 How Rejection Sampling Preserves the Target Distribution Exactly

Let $p(\cdot \mid x_{<t})$ denote the target model's conditional distribution given prefix $x_{<t}$, and let $q(\cdot \mid x_{<t})$ denote the draft distribution. After the drafter proposes $K$ candidate tokens $\hat{y}_1, \dots, \hat{y}_K$, the target model computes all $K + 1$ exact distributions $p_1, \dots, p_{K+1}$ in one parallel pass.

Under **speculative rejection sampling** (Leviathan et al., Chen et al.), the verifier inspects each draft token $\hat{y}_j$ in order from $j = 1$ to $K$:

1. Draw $u_j \sim \mathcal{U}(0, 1)$. Accept $\hat{y}_j$ and advance to position $j + 1$ if this condition holds:
   $$
   u_j \le \min\!\left(1,\; \frac{p_j(\hat{y}_j)}{q_j(\hat{y}_j)}\right)
   $$
2. On the first rejection at position $j$, discard $\hat{y}_j, \dots, \hat{y}_K$. Sample a corrective token $y_j$ from the normalized residual distribution and end the round:
   $$
   p'_j(x) = \frac{\max\!\left(0,\; p_j(x) - q_j(x)\right)}{\sum_{v \in \mathcal{V}} \max\!\left(0,\; p_j(v) - q_j(v)\right)}
   $$
3. If all $K$ draft tokens pass, the target model has already computed $p_{K+1}$. Sample one bonus token $y_{K+1} \sim p_{K+1}$.

This rule guarantees that every position's marginal output distribution equals $p_j(x)$ with zero quality loss. Let $\alpha_i$ be the conditional acceptance probability at draft offset $i$. The expected tokens emitted per verification step is:

$$
\mathbb{E}[N_{\text{out}}] = 1 + \sum_{j=1}^{K} \prod_{i=1}^{j} \alpha_i
$$

When per-position acceptance probability stays constant at $\alpha$, this simplifies to the geometric sum $\frac{1 - \alpha^{K+1}}{1 - \alpha}$.

### 1.2 Why Serial Drafting Latency Caps Speedup

One speculative step takes the sum of drafting time and target verification time:

$$
T_{\text{step}}(K) = T_{\text{draft}}(K) + T_{\text{verify}}(K + 1)
$$

In the memory-bandwidth-bound regime, target verification evaluates $K + 1$ tokens in one parallel pass. $T_{\text{verify}}(K + 1)$ therefore grows slowly for modest $K$. Traditional speculative methods still draft **autoregressively in series**, including standalone draft models, the EAGLE family, and multi-step unrolled MTP. Each proposed token needs its own forward pass, so $T_{\text{draft}}(K) \approx K \cdot t_{\text{draft}}$ grows linearly with $K$.

Extending the draft window to $K = 7$ or $K = 15$ triggers repeated small-kernel launches and draft weight reads. Those serial costs erase the parallel verification speedup. Block diffusion speculative decoding targets this serial drafting bottleneck directly.

## 2. DeepSeek MTP: Built-In Sequential Multi-Token Prediction

### 2.1 How DeepSeek MTP Diverges from Meta MTP, Medusa, and EAGLE

Before DeepSeek-V3, multi-token prediction and feature-level drafting followed three distinct approaches.

**Original Meta MTP** (Gloeckle et al., 2024) attaches $n$ independent parallel output heads onto a shared Transformer trunk to predict $t_{i+1}, \dots, t_{i+n}$ simultaneously. This provides denser supervision during pre-training. Without causal links between heads, however, independent predictions lose token-to-token coherence on longer suffixes.

**Medusa** (Cai et al., 2024) attaches multiple independent MLP heads to the top hidden states of a frozen target model. At inference, the engine uses Tree Attention to verify multiple candidate paths at once and offset joint-distribution mismatch across heads.

**EAGLE and EAGLE-3** (Li et al., 2024, 2025) move autoregressive drafting to the feature level. They feed target hidden states and shifted token embeddings into one lightweight draft layer. At inference, the engine loops that layer serially for $K$ steps over one shared draft KV Cache. Per-step cost stays low, yet drafting still requires $\mathcal{O}(K)$ serial passes.

### 2.2 Architecture and Mathematical Formulation of DeepSeek-V3 Sequential MTP

DeepSeek-V3 introduces **sequential Multi-Token Prediction (MTP)** during pre-training, keeping an intact causal chain at every depth $k \in \{1, \dots, D\}$. The base model and all MTP modules share the token embedding matrix $\operatorname{Emb}(\cdot)$ and output projection head $\operatorname{OutHead}(\cdot)$. Each MTP module $k$ adds only two `RMSNorm` layers, one linear projection $M_k \in \mathbb{R}^{d \times 2d}$, and one Transformer block $\operatorname{TRM}_k$.

For a sequence of length $T$ at position $i$, module $k$ takes the previous depth's hidden state $\mathbf{h}_i^{k-1}$. When $k = 1$, $\mathbf{h}_i^0$ is the final output of the base model. Module $k$ normalizes $\mathbf{h}_i^{k-1}$ and the embedding of token $t_{i+k}$, concatenates them, and projects back to hidden dimension $d$:

$$
\mathbf{h'}_i^k = M_k \left[\operatorname{RMSNorm}(\mathbf{h}_i^{k-1}) \; ; \; \operatorname{RMSNorm}(\operatorname{Emb}(t_{i+k}))\right]
$$

Next, $\operatorname{TRM}_k$ processes the sliced sequence $\mathbf{h'}_{1:T-k}^k$, and the shared output head produces the vocabulary distribution at position $i + k + 1$:

$$
\mathbf{h}_{1:T-k}^k = \operatorname{TRM}_k\!\left(\mathbf{h'}_{1:T-k}^k\right), \qquad P_{i+k+1}^k = \operatorname{OutHead}(\mathbf{h}_i^k)
$$

During training, the trainer computes cross-entropy loss $\mathcal{L}_{\text{MTP}}^k$ at each depth $k$ and averages them with weight $\lambda$. Because an end-of-sequence token is appended, valid target labels span positions $2 + k$ through $T + 1$:

$$
\mathcal{L}_{\text{MTP}}^k = -\frac{1}{T}\sum_{i=2+k}^{T+1} \log P_i^k[t_i], \qquad \mathcal{L}_{\text{MTP}} = \frac{\lambda}{D}\sum_{k=1}^{D} \mathcal{L}_{\text{MTP}}^k
$$

Chaining the base representation with the previous token embedding pushes the base model to plan ahead during pre-training. It also avoids the local mode fragmentation seen in independent parallel heads.

### 2.3 Inference Self-Speculation, Multi-Step Unrolling, and PD Disaggregation Overhead

When speculative decoding is disabled at inference, serving engines drop the MTP modules and keep only the base weights. When enabled, MTP needs no external draft model or separate draft checkpoint. It trains jointly with the base model on the full pre-training corpus. In the DeepSeek-V3 Technical Report, the $D = 1$ production setup hits an 85%–90% acceptance rate on the second token, raising TPS by roughly 1.8×.

Extending MTP beyond $K = 1$ draft tokens follows two options, and both remain serial.

#### Cascaded Multi-Module MTP ($D = K$ Separate MTP Modules)

Each MTP module holds its own weights and KV Cache. During prefill, the base model must finish producing $\mathbf{h}^0$ before modules $1 \to \cdots \to K$ prefill in sequence. Scheduling overhead and KV memory fragmentation grow with $K$, which is a main reason DeepSeek-V3 ships with $D = 1$ in production.

#### Single-Module Autoregressive Unrolling (Reusing MTP-1 for $K$ Steps)

SGLang and vLLM commonly load one MTP layer (SGLang routes the `NEXTN` alias to its `EAGLE` worker). The engine feeds each step's output hidden state and sampled token back into that same layer $K$ times. This keeps only one draft KV Cache, yet still executes $K$ serial draft passes with $\mathcal{O}(K)$ latency.

In **prefill-decode disaggregation (PD disaggregation)** deployments, MTP adds cross-node handoff cost. Running MTP prefill on the prefill (P) node requires mounting `OutHead` there to sample the first token for $\operatorname{Emb}(t_{i+1})$. The P node must then transfer base KV, MTP KV, and the initial draft to the decode (D) node. Deferring MTP prefill to the D node instead forces the P node to send all final base hidden states across the network, raising inter-node bandwidth.

## 3. Why DFlash and DSpark Are Called "Diffusion-Based Speculation"

Two related systems are often conflated in terminology. Strictly speaking, **DFlash** (Chen et al., 2026) introduced **block diffusion** speculative decoding. **DSpark** (Cheng et al., 2026) keeps DFlash's parallel block-diffusion trunk and adds a semi-autoregressive sequential refinement head plus confidence-scheduled verification. Both are grouped as "diffusion-based speculation" because their drafting stage uses the parallel denoising method of discrete masked diffusion.

![Architectural comparison of DeepSeek MTP chained serial drafting vs. DFlash/DSpark block diffusion and semi-autoregressive drafting](./assets/mtp-vs-block-diffusion-drafting.svg)

### 3.1 Target Feature KV Injection and Single-Pass Block Diffusion Drafting (DFlash)

Continuous diffusion models for images need dozens of iterative denoising steps. Porting that loop to text drafting would run slower than autoregressive decoding. DFlash draws on **masked block diffusion** instead and finishes drafting in a **single forward pass** using two mechanisms.

#### Passive Target Context KV Injection

DFlash uses a small standalone draft network, such as a 5-layer Transformer. Instead of re-encoding historical context tokens inside the drafter, it extracts hidden states from evenly spaced layers of the frozen target model. It concatenates those states, maps them through a linear projection and `RMSNorm`, and injects them as passive Keys and Values ($K_{\text{ctx}}, V_{\text{ctx}}$) into every draft layer. Historical context enters only as KV and never as queries, sharply lowering draft attention compute.

#### Bidirectional Parallel Denoising Over an Anchor + `[MASK]` Block

Let block size be $B$, containing 1 clean **anchor token** from the previous verification step followed by $\gamma = B - 1$ `[MASK]` placeholders. Inside the drafter, these $B$ positions run **non-causal (bidirectional) attention** over the block while cross-attending to $K_{\text{ctx}}, V_{\text{ctx}}$. One forward pass outputs hidden representations $\mathbf{H}_{1:\gamma}$ and candidate tokens for all $\gamma$ slots at once.

DFlash is called "diffusion-based speculation" not for multi-step Gaussian denoising at inference. Instead, it drops the intra-block causal mask and denoises an all-`[MASK]` block in parallel. Draft forward count drops from $\mathcal{O}(K)$ to $\mathcal{O}(1)$, keeping drafting latency nearly flat at block lengths of 8 or 16. The DFlash paper reports over 6× lossless speedup across multiple target models and tasks, up to 2.5× faster than the autoregressive drafting baseline EAGLE-3.

### 3.2 Structural Weakness of Pure Parallel Block Diffusion: Conditional Independence and Suffix Decay

Removing serial drafting introduces a statistical error. Predicting all $\gamma$ masked positions simultaneously in one pass assumes conditional independence among block tokens given history $x$:

$$
q(y_1, y_2, \dots, y_\gamma \mid x) = \prod_{j=1}^{\gamma} q_j(y_j \mid x)
$$

Natural language and code contain frequent local multi-modal branches. Suppose a prefix can continue with either `in order to` or `so that`. Position 1 may sample `in` while position 2, blind to `in`, independently samples `that`. The target model immediately rejects `in that`. As offset $j$ increases, these **multi-modal collisions** compound and cut acceptance rates across later slots. The DSpark paper names this drop **suffix decay**.

## 4. DSpark's Semi-Autoregressive Evolution and Confidence-Scheduled Verification

Pure parallel block diffusion faces two practical limits. First, conditional independence causes suffix decay. Second, verifying a fixed long block across all requests under high concurrency wastes GPU compute on trailing tokens likely to fail. DSpark (Cheng et al., 2026) addresses the first limit in the model and the second in the scheduler.

### 4.1 Semi-Autoregressive Architecture: Repairing Intra-Block Dependencies with a Compact Sequential Head

Returning to full Transformer layers for token-by-token drafting restores $\mathcal{O}(K)$ latency. Ignoring intra-block dependencies leaves suffix decay unresolved. DSpark adopts a **semi-autoregressive** design split into two stages.

#### Parallel Trunk for Block Feature Extraction ($\mathcal{O}(1)$ Pass)

The drafter keeps DFlash-style target KV injection and a non-causal block-diffusion trunk. One forward pass computes contextual representations $\mathbf{H}_{1:\gamma}$ for all $\gamma$ candidate slots.

#### Lightweight Sequential Refinement Head

DSpark stacks a low-cost sequential module atop the trunk output. Options include a low-rank Markov logit refinement head, a gated sequential layer, or a compact RNN head. Upstream SGLang's `dspark_config.py` supports `vanilla`, `gated`, `rnn`, and `rnn_hidden` types along with `--markov-rank`. Scanning left to right for $j = 1, \dots, \gamma$, the head combines prior sampled draft tokens $\hat{y}_{<j}$ with $\mathbf{H}_j$ to output refined distributions $q(\hat{y}_j \mid \mathbf{H}_j, \hat{y}_{<j})$.

Multi-layer attention and context KV reads still run once, while the sequential scan stays inside a narrow head. End-to-end drafting overhead stays small, local phrasing aligns onto one coherent branch, and suffix acceptance rates rise.

### 4.2 Confidence Head and Load-Aware Dynamic Verification Budgeting (Confidence-Scheduled Verification)

Even with refined drafts, predictability varies widely across requests and token positions. Boilerplate code or repeated phrases may stay near-certain for 6 tokens, while open-ended reasoning can diverge at token 2. Verifying a static block length for every request at high concurrency causes heavy **verification waste**.

![Comparison of static verification length vs. DSpark global top-budget dynamic pruning and Roofline throughput trade-offs](./assets/dspark-confidence-dynamic-budgeting.svg)

DSpark adds a compact **Confidence Head** to the drafter. For each request $r \in \{1, \dots, R\}$ and draft offset $i \in \{1, \dots, \gamma\}$, it predicts the conditional acceptance probability $c_{r,i} \in [0, 1]$. Deployments can add per-position temperature scaling (STS) to calibrate probability bias. From these estimates, the scheduler defines the cumulative **prefix survival probability** at offset $j$:

$$
a_{r,j} = \prod_{i=1}^{j} c_{r,i}
$$

$a_{r,j}$ is the joint probability that draft tokens $1$ through $j - 1$ pass verification and token $j$ is accepted as well. If the scheduler verifies the first $l_r \in \{0, \dots, \gamma\}$ draft tokens for request $r$, it submits $l_r + 1$ positions including the anchor to the target model. That request's expected accepted output is:

$$
\mathbb{E}[\text{accepted}_r(l_r)] = 1 + \sum_{j=1}^{l_r} a_{r,j}
$$

Next, DSpark pairs these survival scores with an empirically profiled hardware curve **$\operatorname{SPS}(N_{\text{verify}})$ (Steps Per Second)**. This curve measures target step rate when verifying $N_{\text{verify}} = R + B$ total tokens across the batch, where $B = \sum_{r=1}^{R} l_r$ is the batch draft verification budget. On every step, the scheduler maximizes expected system throughput:

$$
\max_{B} \; \operatorname{SPS}(R + B) \cdot \sum_{r=1}^{R} \left(1 + \sum_{j=1}^{l_r(B)} a_{r,j}\right)
$$

Because $c_{r,i} \in [0, 1]$, every request's survival sequence $a_{r,1} \ge a_{r,2} \ge \cdots \ge a_{r,\gamma}$ is **monotonically non-increasing**. For any total budget $B$, the scheduler sorts all $(r, j)$ slots across the batch by descending $a_{r,j}$ and takes the top $B$ slots. Those selected slots always form a valid contiguous prefix $1, \dots, l_r(B)$ for every request and achieve the exact maximum expected accepted tokens for budget $B$.

> [!IMPORTANT] Dual-Regime Adaptation Through the Roofline Lens
> At low concurrency (memory-bandwidth-bound regime), streaming target weights dominates step latency, so extra verify tokens barely reduce $\operatorname{SPS}(R + B)$. The optimizer assigns a large budget $B$ and keeps wide verification windows to maximize single-user TPS.
>
> At high concurrency (compute-bound regime), total batch verify tokens cross the Roofline compute knee. GEMM and attention compute saturate, and $\operatorname{SPS}(R + B)$ drops steeply with $B$. Static long-window verification burns FLOPs on tail slots with survival probability below 0.2 and collapses throughput. DSpark tightens $B$, trims low-survival tails on high-entropy requests first, and directs compute to predictable requests to hold the throughput-latency Pareto frontier.

On live DeepSeek-V4 production traffic, the DSpark paper reports **60%–85%** higher single-user speed over a mature MTP-1 baseline at matched cluster throughput. It also opens high-concurrency operating points under strict interactive latency constraints that static speculation could not reach.

## 5. Three-Axis Comparison and Upstream Serving Engine Implementations

### 5.1 Core Mechanism Comparison Table

The table below compares DeepSeek MTP, EAGLE-3, DFlash, and DSpark across drafting method, weight and KV management, and verification scheduling:

| Dimension | DeepSeek MTP | EAGLE-3 | DFlash | DSpark |
| :--- | :--- | :--- | :--- | :--- |
| **Drafting method** | Built-in sequential chained autoregressive (single- or multi-step serial unrolling) | Feature-level autoregressive (single model looped $K$ steps serially) | Non-causal block diffusion, emitting an entire block in one pass | **Semi-autoregressive**: parallel block-diffusion trunk + lightweight sequential refinement head |
| **Draft forward complexity** | $\mathcal{O}(K)$ serial | $\mathcal{O}(K)$ serial | $\mathcal{O}(1)$ parallel | $\mathcal{O}(1)$ trunk + compact sequential head scan |
| **Intra-block dependency** | Full causal chain with no independence error | Full causal chain | Conditional independence with clear suffix decay | Sequential refinement head restores local dependencies and reduces suffix decay |
| **Weights & KV management** | Jointly trained with base model, zero external model, shares Emb/OutHead | Standalone single-layer draft weights with 1 draft KV Cache | Standalone lightweight drafter (e.g., 5 layers), requires multi-layer target hidden KV injection | Standalone lightweight drafter + refinement head + Confidence Head, requires target KV injection |
| **Verification window scheduling** | Fixed static length (e.g., MTP-1 always verifies 1 draft) | Typically fixed depth or static tree topology | Fixed block size $B$ verified in parallel | **Confidence-Scheduled Ragged Verify**, dynamically pruned per request using SPS curves |
| **High-concurrency compute profile** | MTP-1 adds minimal verify load and stays steady, but caps single-stream speedup | Long chains or large trees waste compute when compute-bound | Fixed long blocks incur clear verification waste at high concurrency | Automatically prunes low-survival tails, balancing low-concurrency speed and high-concurrency throughput |

### 5.2 Upstream Mainline Verification in SGLang and vLLM

As of **2026-12-10**, both major open-source serving engines natively include MTP, DFlash, and DSpark in their speculative decoding stacks.

#### SGLang (`sgl-project/sglang`, mainline `371db3c`)

In `python/sglang/srt/speculative/spec_info.py`, `SpeculativeAlgorithm` defines `EAGLE`, `EAGLE3`, `FROZEN_KV_MTP`, `DFLASH`, and `DSPARK`. `NEXTN` remains a compatibility alias routing to `EAGLE` for DeepSeek MTP. `is_dflash_family()` groups `DFLASH` and `DSPARK`, enabling `uses_block_verify()` (block verification), `supports_ragged_verify()` (per-request variable-length verification), and `supports_decode_radix_cache()`. On disaggregated decode nodes, DSpark works alongside SGLang's radix tree prefix cache. See [SGLang RadixAttention and Radix KV Cache: Design and Implementation](/post/sglang-radix-kv-cache) for tree structure and path locking.

The `dspark_components/` package contains the full DSpark scheduler. `TargetHiddenKvInjector` in `dspark_kv_inject.py` writes prefill and decode target hidden states into the draft pool. It supports shared physical slot IDs with the target model, independent virtual IDs, and sliding-window ring buffers. In `dspark_schedule.py`, `compute_sort_survival` (`torch.cumprod`) and `ScheduleVerifyLensTopk` run survival multiplication, `survival_eps` filtering, and top-budget truncation on device. Backends include Triton GPU, NPU, and an exact CPU reference.

`dspark_sps.py` and `dspark_planner.py` implement `SpsCostTable` and the `(bs, total_tokens)`-factored `SpsAdditiveCostTable` lookup models with two practical controls. First, `--speculative-dspark-confidence-sts-path` loads per-position temperature scaling tables for confidence calibration. Second, under `RaggedVerifyMode.COMPACT` CUDA Graph capture, `plans_verify_budget()` checks if pruned batch tokens stay in the full block's graph bucket (`_compact_graph_tier`). At `bs=1`, for instance, trimming still replays the same graph size with padding instead of real drafts. The planner therefore skips pruning and verifies the full block.

#### vLLM (`vllm-project/vllm`, mainline `a1c1b8a`)

`SpeculativeMethod` in `vllm/config/speculative.py` distinguishes `MTPModelTypes`, `DFlashModelTypes` (`dflash`), and `DSparkModelTypes` (`dspark`). `MTPModelTypes` covers nearly 30 native MTP architectures, including `deepseek_mtp`, `qwen3_next_mtp`, `gemma4_mtp`, and `glm5_next_mtp`.

The model executor provides dedicated `dspark` and `dflash` paths for DeepSeek-V4, Qwen3, and Gemma 4. Examples include `vllm/models/deepseek_v4/nvidia/dspark.py`, `vllm/model_executor/models/qwen3_dspark.py`, and `vllm/model_executor/models/gemma4_dspark.py`, paired with sparse MLA kernels built for non-causal block-diffusion attention.

### 5.3 Production Selection Guidelines

| Workload & Hardware Profile | Recommended Route | Engineering Rationale |
| :--- | :--- | :--- |
| **Low-concurrency interactive chat, code completion, low TPOT / high single-user TPS** | **DSpark** (runner-up: DFlash) | Single-pass block diffusion removes $\mathcal{O}(K)$ draft latency and the sequential refinement head extends acceptance length. In the memory-bandwidth-bound regime, the scheduler keeps wide verification windows for maximum single-stream speedup |
| **Medium-to-high concurrency, tight GPU memory, minimal ops and zero extra training** | **DeepSeek MTP (MTP-1)** | Ships natively with the target checkpoint with no external draft weights or hidden-state KV injection pipeline. Verifying 1 fixed draft token minimally perturbs high-concurrency compute, making it a dependable baseline |
| **High-concurrency large batches with strict interactive latency SLAs** | **DSpark** | Static long-block speculation suffers verification waste and throughput collapse here. DSpark combines its Confidence Head, SPS curve, and ragged verification to trim low-survival tails, protecting both interactivity and cluster throughput |

## 6. Minimal Verifiable Reference Implementation: Lossless Rejection Sampling and Dynamic Budget Scheduling

The standalone script `dspark_budget_sim.py` uses only the Python standard library to implement both core mechanisms with built-in invariant checks:

1. `speculative_verify_step` runs exact $\min(1, p/q)$ acceptance and residual resampling, then analytically confirms that the single-step marginal matches $p$ within $10^{-12}$.
2. `optimize_batch_budget` compares static verification windows with DSpark global top-budget pruning, mirroring SGLang's `dspark_schedule.py` and `dspark_planner.py` across low-concurrency (memory-bound) and high-concurrency (compute-bound) workloads.

```python title="dspark_budget_sim.py"
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Sequence


def speculative_verify_step(
    target_probs: Sequence[Sequence[float]],
    draft_probs: Sequence[Sequence[float]],
    draft_tokens: Sequence[int],
    rng: random.Random,
) -> list[int]:
    """Lossless rejection-sampling verification for speculative decoding.

    Args:
        target_probs: Target distributions of length K + 1: [p_1, ..., p_{K+1}].
        draft_probs: Draft distributions of length K: [q_1, ..., q_K].
        draft_tokens: Proposed draft token IDs of length K.
        rng: Random number generator.

    Returns:
        Emitted tokens for this step, with length in [1, K + 1].
    """
    k = len(draft_tokens)
    assert len(draft_probs) == k and len(target_probs) == k + 1

    accepted: list[int] = []
    for j in range(k):
        tok = draft_tokens[j]
        p_j = target_probs[j]
        q_j = draft_probs[j]
        q_tok = max(q_j[tok], 1e-12)
        accept_prob = min(1.0, p_j[tok] / q_tok)

        if rng.random() <= accept_prob:
            accepted.append(tok)
            continue

        # First rejection: resample from normalized residual norm(max(0, p_j - q_j))
        residual = [max(0.0, p - q) for p, q in zip(p_j, q_j)]
        z = sum(residual)
        if z <= 0.0:
            # Numerical fallback (theoretically only when p_j == q_j, which never rejects)
            probs = p_j
        else:
            probs = [r / z for r in residual]
        resampled = _sample_categorical(probs, rng)
        accepted.append(resampled)
        return accepted

    # All K draft tokens accepted; sample the (K + 1)-th bonus token
    bonus = _sample_categorical(target_probs[k], rng)
    accepted.append(bonus)
    return accepted


def _sample_categorical(probs: Sequence[float], rng: random.Random) -> int:
    r = rng.random()
    acc = 0.0
    for idx, prob in enumerate(probs):
        acc += prob
        if r <= acc:
            return idx
    return len(probs) - 1


def analytical_marginal_after_rejection(
    p: Sequence[float], q: Sequence[float]
) -> list[float]:
    """Analytically compute the output marginal of one rejection-sampling step to verify exact losslessness."""
    residual = [max(0.0, pi - qi) for pi, qi in zip(p, q)]
    reject_mass = sum(residual)  # equals 1 - sum_x min(p(x), q(x))
    out: list[float] = []
    for pi, qi, ri in zip(p, q, residual):
        direct_accept = qi * min(1.0, pi / max(qi, 1e-12))
        via_resample = reject_mass * (ri / reject_mass) if reject_mass > 0.0 else 0.0
        out.append(direct_accept + via_resample)
    return out


def compute_prefix_survival(confidences: Sequence[Sequence[float]]) -> list[list[float]]:
    """Compute per-request cumulative prefix survival probabilities a_{r,j} = prod_{i<=j} c_{r,i}."""
    survival: list[list[float]] = []
    for row in confidences:
        prod = 1.0
        s_row: list[float] = []
        for c in row:
            assert 0.0 <= c <= 1.0, f"Invalid confidence: {c}"
            prod *= c
            s_row.append(prod)
        survival.append(s_row)
    return survival


def schedule_ragged_verify_lens(
    survival_probs: Sequence[Sequence[float]],
    budget: int,
    survival_eps: float = 0.0,
) -> list[int]:
    """Globally select the top-budget slots by descending prefix survival to form valid contiguous prefixes."""
    num_reqs = len(survival_probs)
    lens = [0] * num_reqs
    if budget <= 0 or num_reqs == 0:
        return lens

    candidates: list[tuple[float, int, int]] = []
    for r, row in enumerate(survival_probs):
        for j, prob in enumerate(row):
            if prob >= survival_eps:
                candidates.append((prob, r, j))

    # Sort by descending survival; break ties by position then request index to preserve deterministic prefixes
    candidates.sort(key=lambda item: (-item[0], item[2], item[1]))
    for _prob, r, _j in candidates[:budget]:
        lens[r] += 1
    return lens


@dataclass(frozen=True)
class RooflineSpsModel:
    """Simplified Roofline step-rate model (Steps Per Second vs total_verify_tokens).

    Below knee_tokens execution is memory-bandwidth-bound and step latency rises slowly;
    above knee_tokens execution turns compute-bound and step latency rises linearly with verify tokens.
    """

    base_step_ms: float = 12.0
    knee_tokens: int = 32
    mem_slope_ms_per_tok: float = 0.04
    compute_slope_ms_per_tok: float = 0.45

    def sps(self, total_verify_tokens: int) -> float:
        mem_part = min(total_verify_tokens, self.knee_tokens) * self.mem_slope_ms_per_tok
        comp_part = max(0, total_verify_tokens - self.knee_tokens) * self.compute_slope_ms_per_tok
        step_sec = (self.base_step_ms + mem_part + comp_part) / 1000.0
        return 1.0 / step_sec


def evaluate_plan(
    survival_probs: Sequence[Sequence[float]],
    verify_lens: Sequence[int],
    hw: RooflineSpsModel,
) -> tuple[float, float]:
    """Return (expected effective system TPS, mean accepted tokens per request)."""
    num_reqs = len(survival_probs)
    total_verify_tokens = sum(l + 1 for l in verify_lens)
    expected_tokens = sum(
        1.0 + sum(survival_probs[r][: verify_lens[r]]) for r in range(num_reqs)
    )
    tps = hw.sps(total_verify_tokens) * expected_tokens
    return tps, expected_tokens / num_reqs


def optimize_batch_budget(
    confidences: Sequence[Sequence[float]],
    hw: RooflineSpsModel,
    survival_eps: float = 0.01,
) -> tuple[int, list[int], float]:
    """Search for the optimal batch draft verification budget B given the hardware SPS curve."""
    survival = compute_prefix_survival(confidences)
    max_budget = sum(len(row) for row in survival)

    best_budget = 0
    best_lens = [0] * len(survival)
    best_tps = -1.0

    for budget in range(max_budget + 1):
        lens = schedule_ragged_verify_lens(survival, budget, survival_eps=survival_eps)
        tps, _ = evaluate_plan(survival, lens, hw)
        if tps > best_tps:
            best_tps = tps
            best_budget = budget
            best_lens = lens

    return best_budget, best_lens, best_tps


def _run_self_checks() -> None:
    # 1. Verify exact analytical losslessness of speculative rejection sampling
    p = [0.55, 0.25, 0.15, 0.05]
    q = [0.30, 0.45, 0.15, 0.10]
    marginal = analytical_marginal_after_rejection(p, q)
    for pi, mi in zip(p, marginal):
        assert math.isclose(pi, mi, abs_tol=1e-12), f"Lossless check failed: {pi} vs {mi}"

    rng = random.Random(42)
    out = speculative_verify_step([p, p, p], [q, q], [0, 1], rng)
    assert 1 <= len(out) <= 3

    hw = RooflineSpsModel()

    # 2. Low concurrency (memory-bound, Batch=2): keep wide windows to use spare bandwidth
    low_batch_conf = [
        [0.97, 0.96, 0.95, 0.92, 0.91, 0.88],
        [0.92, 0.83, 0.71, 0.52, 0.39, 0.36],
    ]
    low_survival = compute_prefix_survival(low_batch_conf)
    low_b, low_lens, low_dspark_tps = optimize_batch_budget(low_batch_conf, hw)
    low_static_tps, _ = evaluate_plan(low_survival, [6, 6], hw)
    assert sum(low_lens) == low_b and low_dspark_tps >= low_static_tps

    # 3. High concurrency (compute-bound, Batch=12 mixed difficulty): prune low-survival tails
    high_batch_conf = (
        [[0.97, 0.96, 0.95, 0.92, 0.91, 0.88]] * 4
        + [[0.92, 0.83, 0.71, 0.52, 0.39, 0.36]] * 4
        + [[0.61, 0.36, 0.36, 0.38, 0.33, 0.50]] * 4
    )
    high_survival = compute_prefix_survival(high_batch_conf)
    high_b, high_lens, high_dspark_tps = optimize_batch_budget(high_batch_conf, hw)
    high_static_tps, _ = evaluate_plan(high_survival, [6] * len(high_batch_conf), hw)
    high_mtp1_tps, _ = evaluate_plan(high_survival, [1] * len(high_batch_conf), hw)

    assert high_b < 6 * len(high_batch_conf), "High batch should prune tail slots"
    assert high_dspark_tps > high_static_tps, "DSpark must beat static long block at high batch"
    assert high_dspark_tps > high_mtp1_tps, "DSpark ragged budget should beat uniform MTP-1"

    print(
        f"[Low Batch=2]   Static(L=6)={low_static_tps:.1f} TPS | "
        f"DSpark(B={low_b}, lens={low_lens})={low_dspark_tps:.1f} TPS"
    )
    print(
        f"[High Batch=12] Static(L=6)={high_static_tps:.1f} TPS | "
        f"MTP-1(L=1)={high_mtp1_tps:.1f} TPS | "
        f"DSpark(B={high_b}, lens={high_lens})={high_dspark_tps:.1f} TPS"
    )


if __name__ == "__main__":
    _run_self_checks()
```

Running this script shows the regime split directly. At low concurrency (`Batch=2`), the system sits in the memory-bandwidth-bound regime and keeps nearly all draft slots to maximize accepted tokens per step. When concurrency reaches `Batch=12` beyond the Roofline compute knee, static `L=6` verification lowers throughput because total verify tokens grow too large. DSpark dynamic pruning keeps only high-survival slots, directs compute toward predictable requests, and beats both static long blocks and uniform MTP-1.

## References

1. Yaniv Leviathan, Matan Kalman, Yossi Matias. **[Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)**. ICML 2023 / arXiv:2211.17192, 2023. — Establishes the lossless rejection-sampling framework and expected speedup analysis for speculative decoding.
2. Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, John Jumper. **[Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318)**. arXiv:2302.01318, 2023. — Concurrently introduces lossless speculative sampling and validates throughput gains on large language models.
3. Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D. Lee, Deming Chen, Tri Dao. **[Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://arxiv.org/abs/2401.10774)**. ICML 2024 / arXiv:2401.10774, 2024. — Proposes attaching independent decoding heads to a frozen base model with Tree Attention verification.
4. Yuhui Li, Fangyun Wei, Chao Zhang, Hongyang Zhang. **[EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](https://arxiv.org/abs/2401.15077)**. ICML 2024 / arXiv:2401.15077, 2024; and **[EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](https://arxiv.org/abs/2503.01840)**. arXiv:2503.01840, 2025. — Introduces feature-level autoregressive drafting and multi-layer feature fusion, representing a strong serial drafting baseline.
5. Fabian Gloeckle, Badr Youbi Idrissi, Baptiste Rozière, David Lopez-Paz, Gabriel Synnaeve. **[Better & Faster Large Language Models via Multi-token Prediction](https://arxiv.org/abs/2404.19737)**. ICML 2024 / arXiv:2404.19737, 2024. — Meta's original independent parallel multi-head MTP training method, contrasted with DeepSeek's sequential chained design.
6. DeepSeek-AI et al. **[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)**. arXiv:2412.19437, 2024. — Introduces sequential MTP modules with an intact causal chain, shared embedding/output heads, and inference self-speculation results (85%–90% acceptance rate, ~1.8× TPS gain).
7. Jian Chen, Yesheng Liang, Zhijian Liu. **[DFlash: Block Diffusion for Flash Speculative Decoding](https://arxiv.org/abs/2602.06036)**. arXiv:2602.06036, 2026. — Introduces single-pass parallel drafting via discrete masked block diffusion and target context KV injection.
8. Xin Cheng, Xingkai Yu, Chenze Shao, Jiashi Li, et al. (Peking University & DeepSeek-AI). **[DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation](https://arxiv.org/abs/2607.05147)**. arXiv:2607.05147, 2026. — Introduces the semi-autoregressive block-diffusion trunk with lightweight sequential refinement, prefix-survival confidence head, and load-aware verification scheduling.
9. SGLang Team. **[sgl-project/sglang — `speculative/` & `dspark_components/` Source (`371db3c`)](https://github.com/sgl-project/sglang/tree/371db3c1e15260ebc39ac9b74c71bf67fc28300d/python/sglang/srt/speculative)**. GitHub Repository, verified 2026-12-10. — Upstream SGLang baseline verified in this article, covering `spec_info.py`, `dspark_components/`, and Triton `dspark_schedule.py`.
10. vLLM Team. **[vllm-project/vllm — `speculative.py` & DSpark/DFlash/MTP Models (`a1c1b8a`)](https://github.com/vllm-project/vllm/blob/a1c1b8a0166baf6364a48a3df705a2cabd86bb70/vllm/config/speculative.py)**. GitHub Repository, verified 2026-12-10. — Upstream vLLM baseline verified in this article, covering `MTPModelTypes`, `DFlashModelTypes`, and `DSparkModelTypes`.
