---
title: "From DeepSeek MTP to DSpark: Chained Autoregressive vs. Block Diffusion Speculative Decoding"
subtitle: "Dissecting the serial drafting bottleneck, sequential chained MTP, DFlash single-pass block diffusion, DSpark semi-autoregressive refinement, and confidence-scheduled verification"
keywords: ["Speculative Decoding", "MTP", "Block Diffusion", "DSpark", "SGLang"]
summary: "Conventional speculative decoding and DeepSeek MTP still unroll drafts token by token, causing drafting latency to grow linearly with draft length. Grounded in the DeepSeek-V3, DFlash, and DSpark papers along with upstream SGLang and vLLM codebases, this article compares chained MTP, single-pass block diffusion drafting, semi-autoregressive sequential refinement, and prefix-survival dynamic verification scheduling."
sourceUpdated: "2026-12-10"
---

During autoregressive decoding, generating a single token requires streaming the entire model's weights from HBM into on-chip compute units. At low to moderate concurrency, this process is heavily memory-bandwidth-bound, leaving Tensor Cores largely idle. **Speculative decoding** exploits this slack by using a cheap drafter to propose $K$ candidate tokens in advance, then running the target LLM once in parallel to verify all $K + 1$ positions—yielding multiple tokens for nearly the same memory-transfer cost.

In practice, speculative architectures diverge sharply across three axes: how drafts are generated, how draft modules attach to the target model, and how verification windows are scheduled. **DeepSeek MTP (Multi-Token Prediction)** builds sequential prediction modules directly into the target model, drafting along a causal chain one token at a time. **DFlash** introduces discrete masked **block diffusion**, injecting multi-layer target hidden states as context KV into a lightweight drafter to generate an entire block in one pass. **DSpark** builds on DFlash's parallel backbone by adding a lightweight sequential refinement head and pairing a confidence head with empirical hardware throughput curves to dynamically schedule verification lengths.

Drawing on the DeepSeek-V3, DFlash, and DSpark papers together with upstream [`sgl-project/sglang`](https://github.com/sgl-project/sglang) (`371db3c`, 2026-12-10) and [`vllm-project/vllm`](https://github.com/vllm-project/vllm) (`a1c1b8a`, 2026-12-10), this article unpacks the mechanics, mathematical limits, and production trade-offs of both routes.

## 1. Lossless Foundations of Speculative Decoding and the Serial Drafting Bottleneck

### 1.1 How Rejection Sampling Preserves the Target Distribution Exactly

Let $p(\cdot \mid x_{<t})$ denote the target model's conditional token distribution given prefix $x_{<t}$, and let $q(\cdot \mid x_{<t})$ denote the draft distribution. After the drafter proposes $K$ candidate tokens $\hat{y}_1, \dots, \hat{y}_K$, the target model computes all $K + 1$ exact distributions $p_1, \dots, p_{K+1}$ in a single parallel forward pass.

Under **speculative rejection sampling** (Leviathan et al.; Chen et al.), the verifier inspects each draft token $\hat{y}_j$ sequentially from $j = 1$ to $K$:

1. **Accept by probability ratio**: draw $u_j \sim \mathcal{U}(0, 1)$; if
   $$
   u_j \le \min\!\left(1,\; \frac{p_j(\hat{y}_j)}{q_j(\hat{y}_j)}\right)
   $$
   accept $\hat{y}_j$ and advance to position $j + 1$.
2. **Residual resampling on first rejection**: upon the first rejection at position $j$, discard $\hat{y}_j, \dots, \hat{y}_K$, draw a corrective token $y_j$ from the normalized residual distribution, and end the round:
   $$
   p'_j(x) = \frac{\max\!\left(0,\; p_j(x) - q_j(x)\right)}{\sum_{v \in \mathcal{V}} \max\!\left(0,\; p_j(v) - q_j(v)\right)}
   $$
3. **Bonus token on full acceptance**: if all $K$ draft tokens pass, the target model has already computed $p_{K+1}$, so sample one additional token $y_{K+1} \sim p_{K+1}$.

This rule guarantees that the marginal output distribution at every position matches $p_j(x)$ identically, with zero quality degradation. Writing $\alpha_i$ for the conditional acceptance probability at draft offset $i$, the expected number of tokens emitted per verification step is:

$$
\mathbb{E}[N_{\text{out}}] = 1 + \sum_{j=1}^{K} \prod_{i=1}^{j} \alpha_i
$$

When per-position acceptance probability is roughly constant at $\alpha$, this reduces to the geometric sum $\frac{1 - \alpha^{K+1}}{1 - \alpha}$.

### 1.2 Why Serial Drafting Latency Caps Speedup

End-to-end latency for one speculative step is the sum of drafting time and target verification time:

$$
T_{\text{step}}(K) = T_{\text{draft}}(K) + T_{\text{verify}}(K + 1)
$$

In the memory-bandwidth-bound regime, target verification evaluates $K + 1$ tokens in one parallel pass, so $T_{\text{verify}}(K + 1)$ rises slowly for modest $K$. Traditional speculative methods—standalone draft models, the EAGLE family, and multi-step unrolled MTP—still draft **autoregressively in series**: each proposed token requires its own forward pass, so $T_{\text{draft}}(K) \approx K \cdot t_{\text{draft}}$ grows linearly with draft length $K$.

Push the draft window longer (say $K = 7$ or $K = 15$) to seek higher tokens per step, and serial drafting piles up repeated small-kernel launches and draft weight reads that quickly erase the parallel verification gain. Breaking this serial drafting bottleneck is the central motivation behind block diffusion speculative decoding.

## 2. DeepSeek MTP: Built-In Sequential Multi-Token Prediction

### 2.1 How DeepSeek MTP Diverges from Meta MTP, Medusa, and EAGLE

Before DeepSeek-V3, multi-token prediction and feature-level drafting had taken three distinct directions:

- **Original Meta MTP** (Gloeckle et al., 2024): attaches $n$ **independent** parallel output heads atop a shared Transformer backbone to predict $t_{i+1}, \dots, t_{i+n}$ simultaneously. While this provides denser supervision during pre-training, the lack of causal chaining between heads weakens multi-token coherence over longer suffixes.
- **Medusa** (Cai et al., 2024): adds multiple independent MLP heads onto the top hidden states of a frozen target model and uses Tree Attention at inference to verify multiple candidate combinations at once, compensating for joint-distribution mismatch across independent heads.
- **EAGLE / EAGLE-3** (Li et al., 2024; 2025): shifts autoregressive drafting to the feature level, feeding target hidden states together with shifted token embeddings into a single lightweight draft layer. At inference, that single layer runs sequentially for $K$ steps over a shared draft KV Cache—effective, yet still $\mathcal{O}(K)$ serial drafting.

### 2.2 Architecture and Mathematical Formulation of DeepSeek-V3 Sequential MTP

DeepSeek-V3 introduces **sequential Multi-Token Prediction (MTP)** during pre-training, preserving an intact causal chain across every prediction depth $k \in \{1, \dots, D\}$. The backbone and all MTP modules share the token embedding matrix $\operatorname{Emb}(\cdot)$ and output projection head $\operatorname{OutHead}(\cdot)$; each MTP module $k$ adds only two `RMSNorm` layers, a linear projection $M_k \in \mathbb{R}^{d \times 2d}$, and a single Transformer block $\operatorname{TRM}_k$.

For a sequence of length $T$ at position $i$, the $k$-th MTP module normalizes and concatenates the previous depth's hidden state $\mathbf{h}_i^{k-1}$ (for $k = 1$, the final backbone output $\mathbf{h}_i^0$) with the embedding of token $t_{i+k}$, then projects back to hidden dimension $d$:

$$
\mathbf{h'}_i^k = M_k \left[\operatorname{RMSNorm}(\mathbf{h}_i^{k-1}) \; ; \; \operatorname{RMSNorm}(\operatorname{Emb}(t_{i+k}))\right]
$$

The sliced sequence $\mathbf{h'}_{1:T-k}^k$ then passes through $\operatorname{TRM}_k$, and the shared output head produces the vocabulary distribution for position $i + k + 1$:

$$
\mathbf{h}_{1:T-k}^k = \operatorname{TRM}_k\!\left(\mathbf{h'}_{1:T-k}^k\right), \qquad P_{i+k+1}^k = \operatorname{OutHead}(\mathbf{h}_i^k)
$$

During training, cross-entropy loss $\mathcal{L}_{\text{MTP}}^k$ is computed at each depth $k$ (with an end-of-sequence token appended so valid target labels span $2 + k$ through $T + 1$) and averaged with weight $\lambda$:

$$
\mathcal{L}_{\text{MTP}}^k = -\frac{1}{T}\sum_{i=2+k}^{T+1} \log P_i^k[t_i], \qquad \mathcal{L}_{\text{MTP}} = \frac{\lambda}{D}\sum_{k=1}^{D} \mathcal{L}_{\text{MTP}}^k
$$

Chaining the backbone representation with the previous token's embedding at every depth encourages the backbone to plan ahead during pre-training while avoiding the local mode fragmentation seen in independent parallel heads.

### 2.3 Inference Self-Speculation, Multi-Step Unrolling, and PD Disaggregation Overhead

At inference, serving engines can simply discard the MTP modules if speculative decoding is disabled. When enabled, MTP offers a clean operational advantage—zero external draft models—because it is jointly optimized with the backbone on the full pre-training corpus with no separate draft checkpoint to maintain. In the DeepSeek-V3 Technical Report, the production $D = 1$ configuration achieves an 85%–90% acceptance rate on the second predicted token, lifting end-to-end generation throughput (TPS) by roughly 1.8×.

Extending MTP beyond $K = 1$ draft tokens follows one of two paths, neither of which escapes serial drafting:

- **Cascaded multi-module MTP ($D = K$ separate MTP modules)**: each module maintains its own weights and KV Cache. During prefill, the backbone must finish producing $\mathbf{h}^0$ before modules $1 \to \cdots \to K$ can prefill in sequence, increasing scheduling complexity and KV memory fragmentation with $K$. This is a key reason DeepSeek-V3 ships with $D = 1$ in production.
- **Single-module autoregressive unrolling (reusing MTP-1 for $K$ iterations)**: in SGLang (where the `NEXTN` alias routes to the `EAGLE` worker) and vLLM, engines commonly load a single MTP layer and feed each step's output hidden state and sampled token back into the same layer $K$ times. This keeps only one draft KV Cache, yet still runs $K$ serial draft passes with $\mathcal{O}(K)$ latency.

In **prefill-decode disaggregation (PD disaggregation)** deployments, MTP also complicates cross-node handoff: if MTP prefill runs on the prefill (P) node, the P node must mount `OutHead` to sample the first token so it can form $\operatorname{Emb}(t_{i+1})$, then transfer backbone KV, MTP KV, and the initial draft to the decode (D) node. Deferring MTP prefill to the D node instead forces the P node to send the entire sequence's final backbone hidden states over the network, inflating inter-node bandwidth.

## 3. Why DFlash and DSpark Are Called "Diffusion-Based Speculation"

Before comparing mechanisms, it helps to clear up a common conflation of terminology: strictly speaking, **DFlash** (Chen et al., 2026) formally introduced **block diffusion** speculative decoding, while **DSpark** (Cheng et al., 2026) inherits DFlash's parallel block-diffusion backbone and adds a semi-autoregressive sequential refinement head plus confidence-scheduled verification. Both are often grouped as "diffusion-style speculation" because their drafting stage adopts the parallel denoising paradigm of discrete masked diffusion.

![Architectural comparison of DeepSeek MTP chained serial drafting vs. DFlash/DSpark block diffusion and semi-autoregressive drafting](./assets/mtp-vs-block-diffusion-drafting.svg)

### 3.1 Target Feature KV Injection and Single-Pass Block Diffusion Drafting (DFlash)

Continuous diffusion models used for image generation require dozens of iterative denoising steps; porting that directly to text drafting would run slower than autoregressive decoding. DFlash draws instead from **masked block diffusion** and compresses drafting into a **single forward pass**, built around two mechanisms:

1. **Passive target context KV injection**: DFlash uses a small standalone draft network (for example, a 5-layer Transformer). Rather than re-encoding historical context tokens through the drafter, it extracts hidden states from several evenly spaced layers of the frozen target model, concatenates and maps them through a linear projection and `RMSNorm` into the draft hidden space, and injects them as passive Keys and Values ($K_{\text{ctx}}, V_{\text{ctx}}$) into every draft layer. Historical context serves only as KV—never as queries—sharply reducing draft attention compute.
2. **Bidirectional parallel denoising over an anchor + `[MASK]` block**: let block size be $B$, consisting of 1 clean **anchor token** emitted by the target model on the previous verification round followed by $\gamma = B - 1$ `[MASK]` placeholders. Inside the drafter, these $B$ positions run **non-causal (bidirectional) attention** over the block while cross-attending to the injected target context $K_{\text{ctx}}, V_{\text{ctx}}$. In one forward pass, the drafter simultaneously outputs hidden representations $\mathbf{H}_{1:\gamma}$ and candidate tokens for all $\gamma$ positions.

DFlash is therefore called "diffusion-based speculation" not because it runs multi-step Gaussian denoising at inference, but because it removes the intra-block causal mask and denoises a full `[MASK]` block into candidate tokens in parallel via bidirectional attention. Draft forward count drops from $\mathcal{O}(K)$ to $\mathcal{O}(1)$, keeping drafting latency nearly flat even at block lengths of 8 or 16. The DFlash paper reports over 6× lossless speedup across multiple target models and tasks—up to 2.5× faster than the autoregressive drafting baseline EAGLE-3.

### 3.2 Structural Weakness of Pure Parallel Block Diffusion: Conditional Independence and Suffix Decay

Eliminating serial drafting latency introduces a different statistical error. Predicting all $\gamma$ masked positions simultaneously in one pass implicitly assumes conditional independence among block tokens given the history $x$:

$$
q(y_1, y_2, \dots, y_\gamma \mid x) = \prod_{j=1}^{\gamma} q_j(y_j \mid x)
$$

Natural language and code contain frequent local multi-modal branches. After a prefix that could continue with either `in order to` or `so that`, position 1 might sample `in` while position 2—blind to `in`—independently samples `that`, producing `in that`, which the target model immediately rejects. As intra-block offset $j$ grows, these **multi-modal collisions** compound and acceptance rate drops sharply across later positions—a phenomenon the DSpark paper terms **suffix decay**.

## 4. DSpark's Semi-Autoregressive Evolution and Confidence-Scheduled Verification

Pure parallel block diffusion faces two practical issues: suffix decay from conditional independence, and wasted verification compute under high concurrency when every request verifies a fixed-length block regardless of whether its trailing tokens are likely to survive. DSpark (Cheng et al., 2026) addresses each problem at the model and scheduler layers respectively.

### 4.1 Semi-Autoregressive Architecture: Repairing Intra-Block Dependencies with a Tiny Sequential Head

Falling back to full Transformer layers for token-by-token drafting brings back $\mathcal{O}(K)$ latency; ignoring intra-block dependencies leaves suffix decay intact. DSpark takes a middle ground with a **semi-autoregressive** structure:

1. **Parallel backbone for block feature extraction ($\mathcal{O}(1)$ pass)**: keeps DFlash-style target KV injection and a non-causal block-diffusion backbone to produce contextual representations $\mathbf{H}_{1:\gamma}$ for all $\gamma$ draft slots in one forward pass.
2. **Lightweight sequential refinement head**: stacks a very cheap sequential module on top of the backbone output—such as a low-rank Markov logit refinement head, a gated sequential layer, or a compact RNN head (upstream SGLang's `dspark_config.py` supports `vanilla`, `gated`, `rnn`, and `rnn_hidden` variants along with `--markov-rank`). Scanning left to right for $j = 1, \dots, \gamma$, this head folds previously sampled draft tokens $\hat{y}_{<j}$ into $\mathbf{H}_j$ to emit refined conditional distributions $q(\hat{y}_j \mid \mathbf{H}_j, \hat{y}_{<j})$.

Because the heavy multi-layer attention and context KV reads execute only once, and the sequential scan runs exclusively through a narrow head, end-to-end drafting overhead stays negligible while local phrasing and syntax snap onto a single coherent branch, raising acceptance rates across the suffix.

### 4.2 Confidence Head and Load-Aware Dynamic Verification Budgeting (Confidence-Scheduled Verification)

Even with higher-quality drafts, predictability varies widely across requests and decoding steps: boilerplate code or repetitive phrasing may stay near-certain for 6 tokens ahead, whereas open-ended reasoning or branch points can diverge by token 2. Verifying a static block length across all requests under high concurrency leads to substantial **verification waste**.

![Comparison of static verification length vs. DSpark global top-budget dynamic pruning and Roofline throughput trade-offs](./assets/dspark-confidence-dynamic-budgeting.svg)

DSpark adds a lightweight **Confidence Head** to the drafter that directly estimates the conditional acceptance probability $c_{r,i} \in [0, 1]$ for every request $r \in \{1, \dots, R\}$ and draft offset $i \in \{1, \dots, \gamma\}$ (in deployment, per-position temperature scaling, STS, can calibrate probability bias). From this, the scheduler defines the cumulative **prefix survival probability** at position $j$:

$$
a_{r,j} = \prod_{i=1}^{j} c_{r,i}
$$

This quantity represents the joint probability that draft tokens $1$ through $j - 1$ all pass verification and token $j$ is accepted as well. If the scheduler chooses to verify the first $l_r \in \{0, \dots, \gamma\}$ draft tokens for request $r$ (submitting $l_r + 1$ positions including the anchor to the target model), the request's expected accepted output is:

$$
\mathbb{E}[\text{accepted}_r(l_r)] = 1 + \sum_{j=1}^{l_r} a_{r,j}
$$

DSpark then pairs these survival estimates with an empirically profiled hardware throughput curve **$\operatorname{SPS}(N_{\text{verify}})$ (Steps Per Second)** measuring target step rate when verifying $N_{\text{verify}} = R + B$ total tokens across the batch (where $B = \sum_{r=1}^{R} l_r$ is the batch-wide extra draft verification budget). At every step, the scheduler solves for the budget maximizing expected system throughput:

$$
\max_{B} \; \operatorname{SPS}(R + B) \cdot \sum_{r=1}^{R} \left(1 + \sum_{j=1}^{l_r(B)} a_{r,j}\right)
$$

This formulation yields a clean algorithmic property: since $c_{r,i} \in [0, 1]$, each request's survival sequence $a_{r,1} \ge a_{r,2} \ge \cdots \ge a_{r,\gamma}$ is automatically **monotonically non-increasing**. For any total budget $B$, sorting all $(r, j)$ slots across the batch in descending order of $a_{r,j}$ and taking the top $B$ slots is **guaranteed to select a valid contiguous prefix** $1, \dots, l_r(B)$ within every request—and strictly achieves the maximum expected accepted tokens possible for budget $B$.

> [!IMPORTANT] Dual-Regime Adaptation Through the Roofline Lens
> - **Low concurrency (memory-bandwidth-bound regime)**: streaming target weights dominates step time, so verifying extra tokens barely lowers $\operatorname{SPS}(R + B)$. The optimizer naturally allocates a generous budget $B$, keeping longer verification windows to maximize single-user generation speed (TPS).
> - **High concurrency (compute-bound regime)**: once total batch verification tokens cross the Roofline compute knee, GEMM and attention compute saturate and $\operatorname{SPS}(R + B)$ falls steeply with $B$. Static long-window verification burns FLOPs on tail slots with survival probability below 0.2, causing system throughput to collapse. DSpark tightens $B$, trimming low-survival tails on high-entropy requests first and concentrating compute on high-certainty requests to preserve the throughput-latency Pareto frontier.

According to the DSpark paper, deploying this stack on live DeepSeek-V4 production traffic improves single-user generation speed by **60%–85%** over a mature MTP-1 baseline at matched cluster throughput, while unlocking high-concurrency operating points under strict interactive latency budgets that static speculation could not reach.

## 5. Three-Axis Comparison and Upstream Serving Engine Implementations

### 5.1 Core Mechanism Comparison Table

The table below compares DeepSeek MTP, EAGLE-3, DFlash, and DSpark across drafting paradigm, weight/KV management, and verification scheduling:

| Dimension | DeepSeek MTP | EAGLE-3 | DFlash | DSpark |
| :--- | :--- | :--- | :--- | :--- |
| **Drafting paradigm** | Built-in sequential chained autoregressive (single- or multi-step serial unrolling) | Feature-level autoregressive (single model looped $K$ steps serially) | Non-causal block diffusion, emitting an entire block in one pass | **Semi-autoregressive**: parallel block-diffusion backbone + lightweight sequential refinement head |
| **Draft forward complexity** | $\mathcal{O}(K)$ serial | $\mathcal{O}(K)$ serial | $\mathcal{O}(1)$ parallel | $\mathcal{O}(1)$ backbone + tiny sequential head scan |
| **Intra-block dependency** | Full causal chain; no independence error | Full causal chain | Conditional independence; clear suffix decay | Sequential refinement head restores local dependencies and mitigates suffix decay |
| **Weights & KV management** | Jointly trained with backbone, zero external model; shares Emb/OutHead | Standalone single-layer draft weights; 1 draft KV Cache | Standalone lightweight drafter (e.g., 5 layers); requires multi-layer target hidden KV injection | Standalone lightweight drafter + refinement head + Confidence Head; requires target KV injection |
| **Verification window scheduling** | Fixed static length (e.g., MTP-1 always verifies 1 draft) | Typically fixed depth or static tree topology | Fixed block size $B$ verified in parallel | **Confidence-Scheduled Ragged Verify**, dynamically pruned per request using SPS curves |
| **High-concurrency compute profile** | MTP-1 adds minimal verify load and stays steady, but caps single-stream speedup | Long chains or large trees waste compute when compute-bound | Fixed long blocks incur clear verification waste at high concurrency | Automatically prunes low-survival tails, balancing low-concurrency speed and high-concurrency throughput |

### 5.2 Upstream Mainline Verification in SGLang and vLLM

As of **2026-12-10**, both major open-source serving engines natively include MTP, DFlash, and DSpark in their speculative decoding stacks:

1. **SGLang (`sgl-project/sglang`, mainline `371db3c`)**:
   - **Unified algorithm abstraction**: `SpeculativeAlgorithm` in `python/sglang/srt/speculative/spec_info.py` defines `EAGLE` (with `NEXTN` kept as a compatibility alias routing to `EAGLE` for DeepSeek MTP), `EAGLE3`, `FROZEN_KV_MTP`, `DFLASH`, and `DSPARK`. `is_dflash_family()` groups `DFLASH` and `DSPARK` together, enabling `uses_block_verify()` (block verification), `supports_ragged_verify()` (per-request variable-length verification), and `supports_decode_radix_cache()`—allowing DSpark to work alongside SGLang's radix tree prefix cache on disaggregated decode nodes (see [SGLang RadixAttention and Radix KV Cache Mechanics](#/post/sglang-radix-kv-cache) for tree structure and path locking).
   - **Full DSpark scheduling components (`dspark_components/`)**:
     - `TargetHiddenKvInjector` in `dspark_kv_inject.py` writes prefill and decode target hidden states into the draft pool, supporting shared physical slot IDs with the target model, independent virtual IDs, or sliding-window ring buffers.
     - `compute_sort_survival` (`torch.cumprod`) and `ScheduleVerifyLensTopk` in `dspark_schedule.py` (with Triton GPU, NPU, and exact CPU reference implementations) execute survival multiplication, `survival_eps` filtering, and global top-budget truncation on device.
     - `dspark_sps.py` and `dspark_planner.py` implement `SpsCostTable` and the `(bs, total_tokens)`-factored `SpsAdditiveCostTable` lookup models, along with two practical engineering details: `--speculative-dspark-confidence-sts-path` loads per-position temperature scaling tables for confidence calibration, and under compact CUDA Graph capture (`RaggedVerifyMode.COMPACT`), `plans_verify_budget()` checks whether pruning total batch tokens would still land in the same CUDA Graph bucket (`_compact_graph_tier`) as the full block. At `bs=1`, for example, trimming the budget replays the exact same graph size while replacing real draft tokens with padding, so the planner skips pruning and verifies the full block.
2. **vLLM (`vllm-project/vllm`, mainline `a1c1b8a`)**:
   - `SpeculativeMethod` in `vllm/config/speculative.py` similarly distinguishes `MTPModelTypes` (spanning nearly 30 native MTP architectures including `deepseek_mtp`, `qwen3_next_mtp`, `gemma4_mtp`, and `glm5_next_mtp`), `DFlashModelTypes` (`dflash`), and `DSparkModelTypes` (`dspark`).
   - The model executor ships dedicated `dspark` and `dflash` execution paths for DeepSeek-V4, Qwen3, and Gemma 4 (such as `vllm/models/deepseek_v4/nvidia/dspark.py`, `vllm/model_executor/models/qwen3_dspark.py`, and `vllm/model_executor/models/gemma4_dspark.py`), including specialized sparse MLA kernels tailored to non-causal block-diffusion attention.

### 5.3 Production Selection Guidelines

| Workload & Hardware Profile | Recommended Route | Engineering Rationale |
| :--- | :--- | :--- |
| **Low-concurrency interactive chat, code completion, low TPOT / high single-user TPS** | **DSpark** (runner-up: DFlash) | Single-pass block diffusion eliminates $\mathcal{O}(K)$ draft latency and the sequential refinement head extends expected acceptance length; in the memory-bandwidth-bound regime the scheduler keeps wide verification windows for maximum single-stream speedup |
| **Medium-to-high concurrency, tight GPU memory, minimal ops and zero extra training** | **DeepSeek MTP (MTP-1)** | Ships natively with the target checkpoint with no external draft weights or hidden-state KV injection pipeline; verifying 1 fixed draft token minimally perturbs high-concurrency compute, making it a dependable baseline |
| **High-concurrency large batches with strict interactive latency SLAs** | **DSpark** | Static long-block speculation suffers verification waste and throughput collapse here; DSpark pairs its Confidence Head, SPS curve, and ragged verification to trim low-survival tails, protecting both interactivity and cluster throughput |

## 6. Minimal Verifiable Reference Implementation: Lossless Rejection Sampling and Dynamic Budget Scheduling

The standalone Python script `dspark_budget_sim.py` below uses only the standard library to demonstrate both core mechanisms with built-in invariant checks:

1. **Lossless speculative rejection verification (`speculative_verify_step`)**: runs exact $\min(1, p/q)$ acceptance and residual resampling, and analytically verifies that the single-step output marginal matches $p$ within $10^{-12}$.
2. **Static window vs. DSpark global top-budget pruning (`optimize_batch_budget`)**: mirrors SGLang's `dspark_schedule.py` and `dspark_planner.py`, comparing effective system throughput across low-concurrency (memory-bandwidth-bound) and high-concurrency (compute-bound) workloads.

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

Running this script illustrates the regime split directly: at low concurrency (`Batch=2`), the system sits in the memory-bandwidth-bound regime and retains almost all draft slots to maximize accepted tokens per step. Once concurrency climbs to `Batch=12` past the Roofline compute knee, static `L=6` verification drags throughput down with excessive verify tokens, whereas DSpark's dynamic pruning keeps only high-survival slots, directs compute toward predictable requests, and outperforms both static long blocks and uniform MTP-1.

## References

1. Yaniv Leviathan, Matan Kalman, Yossi Matias. **[Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)**. ICML 2023 / arXiv:2211.17192, 2023. — Establishes the lossless rejection-sampling framework and expected speedup analysis for speculative decoding.
2. Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, John Jumper. **[Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318)**. arXiv:2302.01318, 2023. — Concurrently introduces lossless speculative sampling and validates throughput gains on large language models.
3. Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D. Lee, Deming Chen, Tri Dao. **[Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://arxiv.org/abs/2401.10774)**. ICML 2024 / arXiv:2401.10774, 2024. — Proposes attaching independent decoding heads to a frozen backbone with Tree Attention verification.
4. Yuhui Li, Fangyun Wei, Chao Zhang, Hongyang Zhang. **[EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](https://arxiv.org/abs/2401.15077)**. ICML 2024 / arXiv:2401.15077, 2024; and **[EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](https://arxiv.org/abs/2503.01840)**. arXiv:2503.01840, 2025. — Introduces feature-level autoregressive drafting and multi-layer feature fusion, representing a strong serial drafting baseline.
5. Fabian Gloeckle, Badr Youbi Idrissi, Baptiste Rozière, David Lopez-Paz, Gabriel Synnaeve. **[Better & Faster Large Language Models via Multi-token Prediction](https://arxiv.org/abs/2404.19737)**. ICML 2024 / arXiv:2404.19737, 2024. — Meta's original independent parallel multi-head MTP training method, contrasted with DeepSeek's sequential chained design.
6. DeepSeek-AI et al. **[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)**. arXiv:2412.19437, 2024. — Introduces sequential MTP modules with an intact causal chain, shared embedding/output heads, and inference self-speculation results (85%–90% acceptance rate, ~1.8× TPS gain).
7. Jian Chen, Yesheng Liang, Zhijian Liu. **[DFlash: Block Diffusion for Flash Speculative Decoding](https://arxiv.org/abs/2602.06036)**. arXiv:2602.06036, 2026. — Introduces single-pass parallel drafting via discrete masked block diffusion and target context KV injection.
8. Xin Cheng, Xingkai Yu, Chenze Shao, Jiashi Li, et al. (Peking University & DeepSeek-AI). **[DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation](https://arxiv.org/abs/2607.05147)**. arXiv:2607.05147, 2026. — Introduces the semi-autoregressive block-diffusion backbone with lightweight sequential refinement, prefix-survival confidence head, and load-aware verification scheduling.
9. SGLang Team. **[sgl-project/sglang — `speculative/` & `dspark_components/` Source (`371db3c`)](https://github.com/sgl-project/sglang/tree/371db3c1e15260ebc39ac9b74c71bf67fc28300d/python/sglang/srt/speculative)**. GitHub Repository, verified 2026-12-10. — Upstream SGLang baseline verified in this article, covering `spec_info.py`, `dspark_components/`, and Triton `dspark_schedule.py`.
10. vLLM Team. **[vllm-project/vllm — `speculative.py` & DSpark/DFlash/MTP Models (`a1c1b8a`)](https://github.com/vllm-project/vllm/blob/a1c1b8a0166baf6364a48a3df705a2cabd86bb70/vllm/config/speculative.py)**. GitHub Repository, verified 2026-12-10. — Upstream vLLM baseline verified in this article, covering `MTPModelTypes`, `DFlashModelTypes`, and `DSparkModelTypes`.
