---
title: "DeepSeek Sparse Attention Explained: Why Dynamic Sparse Attention Requires MLA in MQA Mode"
subtitle: "From HBM bandwidth and arithmetic intensity to the Lightning Indexer, shared-latent Top-k selection, four-stage sparse migration, and open-source kernels"
keywords: ["DSA", "MLA", "Sparse Attention", "Lightning Indexer", "FlashMLA"]
summary: "Applying dynamic Top-k sparse attention independently per head on standard MHA causes scattered HBM gathers that saturate memory bandwidth. Starting from a Roofline memory budget, this article analyzes how DeepSeek-V3.2-Exp instantiates DeepSeek Sparse Attention (DSA) in MLA's MQA mode, covering the FP8 Lightning Indexer, two-stage KL-aligned training with gradient decoupling, and FlashMLA/DeepGEMM kernel implementations."
sourceUpdated: "2026-12-11"
---

Long-context attention acceleration currently evolves along two primary tracks. One is **linear attention**—exemplified by [KDA and Gated DeltaNet](#/post/kda-chunkwise-hardware-efficiency)—which compresses past context into a fixed-size state matrix. The other is **fine-grained dynamic sparse attention**, represented by **DeepSeek Sparse Attention (DSA)** in DeepSeek-V3.2-Exp, which preserves a lossless historical cache and dynamically selects only the top-$k$ most relevant past tokens per query for core attention.

Two common misconceptions show up in discussions of DSA. First, reducing core attention complexity from $O(L^2)$ to $O(Lk)$ is sometimes described as an "exponential speedup"—in reality, it is a quadratic-to-linear polynomial reduction (roughly $L/k$), and the front-end scorer itself remains $O(L^2)$. Second, DSA is often treated as a Top-$k$ filter simply bolted onto standard attention. Attaching per-token dynamic Top-$k$ directly to standard Multi-Head Attention (MHA) amplifies HBM traffic through scattered gathers, making it difficult to convert FLOP savings into end-to-end speedup.

DSA realizes end-to-end gains in GPU inference and long-context training through three co-designed mechanisms: instantiating sparse selection inside **MLA (Multi-Head Latent Attention) in MQA (Multi-Query Attention) absorbed mode** to share HBM loads across heads; building a lightweight **Lightning Indexer** using **FP8 + ReLU + single shared key head**; and smoothly migrating an existing dense model to sparsity via **Dense Warm-up → Sparse Training** continued pre-training with `detach`-based gradient decoupling.

To align with the official DeepSeek-V3.2-Exp (671B) release (`config_671B_v3.2.json`), this article uses the following notation and dimensions throughout: hidden dimension $d = 7168$, main attention heads $H = 128$, query low-rank compression dimension $d_q' = 1536$, KV latent dimension $d_c = 512$, non-positional query/key dimension $d_h^C = 128$, decoupled RoPE dimension $d_r = 64$, value dimension $d_v = 128$, indexer heads $H^I = 64$, indexer head dimension $d^I = 128$, and selected past tokens per query $k = 2048$. In a causal sequence, query token $t$ may attend to past positions $s \le t$.

## 1. Why Dynamic Sparse Attention Must Run in MLA's MQA Mode

The performance of sparse attention cannot be judged from FLOP counts alone. During autoregressive decoding and long-context sparse retrieval, GPU Tensor Cores are typically limited by HBM bandwidth rather than multiply-accumulate throughput.

### 1.1 The Scattered Gather Memory Bottleneck in MHA and GQA

Suppose we dynamically pick $k = 2048$ past tokens per query in standard MHA with $H = 128$ heads. Even if every head happens to select the exact same tokens, BF16 storage requires moving $128 \times (192 + 128) \times 2 = 81{,}920\text{ B}$ (80 KiB) per past token, or about $160\text{ MiB}$ of HBM reads per decode step for $2048$ tokens. If each attention head runs Top-$k$ independently, their KV addresses diverge, preventing asynchronous copy units (such as TMA on Hopper/Blackwell) from reusing a single KV tile in on-chip shared memory (SRAM) across query heads. Per-head arithmetic intensity drops to roughly $1\text{ FLOP/Byte}$, leaving Tensor Cores mostly idle.

At the kernel level, **for dynamic fine-grained sparse attention to saturate Tensor Cores, each KV entry loaded from HBM into SRAM must be shared across as many query heads as possible** (Yuan et al., 2025; Shazeer, 2019).

### 1.2 MLA's Two Execution Modes and MQA Weight Absorption

MLA, introduced in DeepSeek-V2, compresses each past token's key-value information into a cross-head shared low-rank latent vector $\mathbf{c}_s^{KV} \in \mathbb{R}^{d_c}$ and a shared decoupled RoPE key vector $\mathbf{k}_s^R \in \mathbb{R}^{d_r}$. For main attention computation, MLA has two mathematically equivalent execution modes with sharply different memory profiles:

1. **MHA Expanded Mode**: Up-projection matrices $\mathbf{W}_i^{UK} \in \mathbb{R}^{d_h^C \times d_c}$ and $\mathbf{W}_i^{UV} \in \mathbb{R}^{d_v \times d_c}$ materialize per-head keys $\mathbf{k}_{s,i}^C = \mathbf{W}_i^{UK} \mathbf{c}_s^{KV}$ and values $\mathbf{v}_{s,i}^C = \mathbf{W}_i^{UV} \mathbf{c}_s^{KV}$. This mode uses fewer FLOPs during dense short-sequence prefill (total per-head $QK^\top + PV$ inner dimension $d_h^C + d_r + d_v = 320$), but expands the KV footprint back to multi-head size.
2. **MQA Absorbed Mode**: Using associativity of linear projections, $\mathbf{W}_i^{UK}$ is absorbed into the query side up front and $\mathbf{W}_i^{UV}$ is deferred until after the attention-weighted sum:
   $$
   (\mathbf{q}_{t,i}^C)^\top \mathbf{k}_{s,i}^C = (\mathbf{q}_{t,i}^C)^\top \mathbf{W}_i^{UK} \mathbf{c}_s^{KV} = \left((\mathbf{W}_i^{UK})^\top \mathbf{q}_{t,i}^C\right)^\top \mathbf{c}_s^{KV} \triangleq (\mathbf{q}_{t,i}^A)^\top \mathbf{c}_s^{KV}
   $$
   $$
   \mathbf{o}_{t,i} = \sum_{s \in S_t} \alpha_{t,s}^{(i)} \mathbf{W}_i^{UV} \mathbf{c}_s^{KV} = \mathbf{W}_i^{UV} \left(\sum_{s \in S_t} \alpha_{t,s}^{(i)} \mathbf{c}_s^{KV}\right) \triangleq \mathbf{W}_i^{UV} \mathbf{o}_{t,i}^C
   $$

In absorbed MQA mode, each past token $s$ occupies only **1 shared slot** (`num_heads_k = 1`) in the KV Cache:

$$
\tilde{\mathbf{c}}_s = \left[\mathbf{c}_s^{KV};\, \mathbf{k}_s^R\right] \in \mathbb{R}^{d_c + d_r} = \mathbb{R}^{512 + 64}
$$

In DeepSeek-V3.2's FP8 sparse layout (the `656 Bytes/token` format in FlashMLA), each entry consists of three contiguous segments: the first 512 bytes hold `float8_e4m3`-quantized $\mathbf{c}_s^{KV}$, the middle 16 bytes hold four `float32` block scales (one scale per 128 channels), and the final 128 bytes hold the 64-dimensional RoPE key $\mathbf{k}_s^R$ in `bfloat16`.

Instantiating DSA in this MQA mode lets all $H = 128$ main query heads share a single Top-$k$ index set $S_t$. The kernel gathers the $2048$ compressed entries from HBM only once ($2048 \times 656\text{ B} = 1.28\text{ MiB}$) and feeds them on-chip to all 128 query heads simultaneously for both $QK^\top$ and $PV$ GEMMs. Single-step decode arithmetic intensity jumps from $\approx 1\text{ FLOP/Byte}$ in MHA to $\approx 425\text{ FLOP/Byte}$, moving sparse retrieval out of the memory-bandwidth-bound regime and back into high-throughput Tensor Core utilization.

![End-to-end forward computation and memory dataflow of DeepSeek Sparse Attention in MLA MQA mode](./assets/dsa-lightning-indexer-mla-flow.svg)

> [!NOTE] Why Short-Sequence Prefill Switches Back to Masked MHA Mode
> Absorbed MQA expands the per-head inner product dimension from $d_h^C + d_r + d_v = 320$ to $2 d_c + d_r = 1088$ (a $3.4\times$ increase). When the context length $L$ is short (e.g., a few thousand tokens, close to or smaller than $k = 2048$), sequence-dimension pruning cannot offset this channel-dimension expansion. DeepSeek-V3.2-Exp therefore simulates DSA with masked MHA during short-sequence prefill, and switches to the MQA sparse kernel for long-sequence prefill and all decode steps.

## 2. Why the Lightning Indexer Is Cheap Enough

Fine-grained sparse selection lowers core attention complexity to $O(Lk)$, but choosing which past tokens enter $S_t$ still requires a front-end scorer to evaluate relevance between query $t$ and every past position $s \le t$. If the scorer is too heavy, it eats up the long-sequence speedup.

### 2.1 Scoring Formula and Four Layers of Cost Reduction

DeepSeek-V3.2-Exp's **Lightning Indexer** defines the index score between query position $t$ and past position $s$ ($s \le t$) as:

$$
I_{t,s} = \sum_{j=1}^{H^I} w_{t,j}^I \cdot \mathrm{ReLU}\!\left(\mathbf{q}_{t,j}^I \cdot \mathbf{k}_s^I\right)
$$

where $\mathbf{q}_{t,j}^I \in \mathbb{R}^{d^I}$ is linearly projected from the compressed query latent $\mathbf{c}_t^Q$, while $\mathbf{k}_s^I \in \mathbb{R}^{d^I}$ and the per-head dynamic scalar aggregation weights $w_{t,j}^I \in \mathbb{R}$ are projected from input hidden states $\mathbf{h}_s, \mathbf{h}_t$.

Although this formula remains $O(L^2)$ asymptotically, four engineering reductions push its wall-clock cost down to a small fraction of dense main attention:

1. **MQA key sharing inside the indexer**: Notice that $\mathbf{k}_s^I$ has **no head index $j$**. All $H^I = 64$ indexer query heads share a single $d^I = 128$-dimensional key vector. Each past token takes only 128 bytes (FP8 activations) plus a 4-byte scale ($132\text{ B/token}$ total) in the indexer cache—far smaller than the main KV Cache.
2. **Small head count and narrow inner dimension**: Compared to absorbed MQA main attention (128 heads, 576-dim $QK^\top$ plus 512-dim $PV$, totaling 1088 dimensions), the indexer uses only $H^I = 64$ heads, $d^I = 128$-dim dot products, and no Value weighted sum. Full-sequence scoring requires only $64 \times 128 / (128 \times 1088) \approx 5.9\%$ of the MACs of dense MQA main attention.
3. **ReLU instead of Softmax**: Softmax requires full-sequence max reductions, exponentiation, and global normalization, adding synchronization overhead in low-precision tiled kernels. ReLU is a purely elementwise clamp at zero—inherently non-negative with no exponential overflow—that fuses directly with $w_{t,j}^I$ accumulation in registers to produce the scalar score $I_{t,s}$.
4. **Hadamard rotation + native FP8 Tensor Core execution**: In the official `DeepSeek-V3.2-Exp` implementation, $\mathbf{q}_{t,j}^I$ and $\mathbf{k}_s^I$ pass through a fast Hadamard transform (`rotate_activation`) before FP8 block quantization to spread outlier channels evenly across all 128 dimensions, then execute on Tensor Cores via `DeepGEMM`'s specialized FP8 MQA Logits kernel (at $2\times$ the peak throughput of BF16).

### 2.2 Fine-Grained Token Selection and Implementation Pitfalls

Given the score vector $I_{t,:}$, the selector picks the top-$k$ past positions within the causal range $s \le t$ to form $S_t$, then feeds the corresponding compressed KV entries into core MQA attention:

$$
S_t = \left\{ s \le t \;\middle|\; I_{t,s} \in \mathrm{Top}\text{-}k(I_{t,:}) \right\}, \qquad \mathbf{u}_t = \mathrm{Attn}\!\left(\mathbf{h}_t,\, \left\{\tilde{\mathbf{c}}_s \mid s \in S_t\right\}\right)
$$

Checking the official DeepSeek-V3.2-Exp inference code (`inference/model.py`) highlights three pitfalls that frequently trip up custom kernel reproductions:

> [!WARNING] Three Precision-Critical Details When Reproducing the Indexer
> 1. **Opposite RoPE layout relative to main MLA**: The indexer applies partial RoPE only to the first 64 dimensions using a **non-interleaved layout (`interleaved=False`, pairing the first half with the second half)**, whereas main MLA uses an **interleaved layout (`interleaved=True`, pairing adjacent even/odd dimensions)**. DeepSeek explicitly patched this layout mismatch in its early reference inference code on November 17, 2025; mixing the two causes immediate long-context accuracy degradation.
> 2. **Key normalization and weight precision**: $\mathbf{k}_s^I$ must pass through `LayerNorm(128)` (`k_norm`) before RoPE. The aggregation weights $w_{t,j}^I$ are projected from FP32 hidden states and scaled by $(H^I)^{-1/2}$ along with the quantization scale and $(d^I)^{-1/2}$.
> 3. **Index consistency under multi-GPU tensor parallelism**: Under TP/SP inference, although main attention heads are sharded across GPUs, the Top-$k$ index set $S_t$ must be identical on every rank (the official implementation replicates full indexer computation or verifies agreement); otherwise different head groups attend to different context subsets.

## 3. Phased Training Evolution and Gradient Decoupling

Pre-training a sparse-attention model of hundreds of billions of parameters from scratch is expensive. In practice, both DeepSeek-V3.2 and GLM-5 follow a four-stage **smooth migration from a dense MLA base**: **Stage 0 (Dense Base) → Stage 1 (Dense Warm-up for LI only) → Stage 2 (Sparse Training with decoupled gradients) → Stage 3 (Sparse Post-Training)**.

![Four-stage DSA lifecycle training roadmap showing the dense-to-sparse transition, freeze boundaries for backbone and Lightning Indexer, and published DeepSeek-V3.2 and GLM-5 recipes](./assets/dsa-phased-training-roadmap.svg)

The table below summarizes attention form, parameter freeze boundaries, loss objectives, and published training scales for DeepSeek-V3.2 and GLM-5 across all four stages:

| Training Stage | Attention Form | Backbone Parameters | Lightning Indexer | Loss & Gradient Boundary | Published Scale (DeepSeek-V3.2 / GLM-5) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Stage 0: Dense Base** | Full-sequence dense MLA ($O(L^2)$) | Trainable (pre-training & context extension) | Not yet attached | Standard $\mathcal{L}_{\mathrm{LM}}$ | DeepSeek-V3.1-Terminus (128K); end of GLM-5 744B Mid-Training |
| **Stage 1: Dense Warm-up** | **Full-sequence dense MLA retained** | **All Frozen** | **Trainable alone** (cold-start ranking) | Full-sequence $\mathcal{L}_{\text{warm-up}}^I$ (KL distillation) only, no CE loss | V3.2: 1,000 steps, $16\times 128\text{K}$ (2.1B tok), $\text{lr}=10^{-3}$; GLM-5: 1,000 steps, $14\times 202{,}752$ (2.84B tok), $\text{lr}=5\times 10^{-3}$ |
| **Stage 2: Sparse Training** | **Switched to Top-$k$ sparse MLA** ($k=2048$) | **Unfrozen & trainable** | **Trainable, with `detach`ed inputs** | Backbone receives $\mathcal{L}_{\mathrm{LM}}$ only; LI receives $S_t$-only $\mathcal{L}_{\text{sparse}}^I$ | V3.2: 15,000 steps, $480\times 128\text{K}$ (943.7B tok), $\text{lr}=7.3\times 10^{-6}$; GLM-5: 20B tok on 744B base (150B tok in GLM-4.7-Flash ablation) |
| **Stage 3: Post-Training** | **Top-$k$ sparse MLA retained** (matches inference) | SFT / specialist distillation + full RL updates | V3.2 keeps sparse routing (freeze policy undisclosed); GLM-5 freezes LI by default in RL | SFT loss / GRPO policy gradient | V3.2: Specialist Distillation + Mixed GRPO; GLM-5: Async RL + deterministic `torch.topk` |

### 3.1 Why You Cannot Skip Dense Warm-up and Jump Straight to Sparse Attention

Switching a newly inserted Lightning Indexer straight into Top-$k$ sparse mode while unfreezing the backbone immediately causes two failures:

1. **Cold-start truncation of critical context**: A randomly initialized indexer in a 128K sequence effectively samples 2,048 random positions (under $1.6\%$ of the sequence). High-weight tokens carrying core semantics are discarded, distorting main attention outputs and causing language modeling loss to spike.
2. **Corrupted gradients into backbone representations**: If the backbone is unfrozen at this point, backpropagation pushes well-trained Q/K/V projections to compensate for randomly truncated context, degrading the long-range representations built in Stage 0.

Public recipes therefore treat **Stage 1 (dense attention + frozen backbone + indexer-only warm-up)** as a mandatory prerequisite: align the indexer's ranking distribution with main attention under untruncated dense forward passes before crossing the `Dense → Sparse` boundary.

### 3.2 Stage 1 and Stage 2 KL Alignment and `detach` Gradient Decoupling

Across both stages of continued pre-training, DeepSeek-V3.2-Exp and DeepSeek-V3.2 reuse the same data distribution as the DeepSeek-V3.1-Terminus 128K context extension. Comparing the computation graphs and gradient flows of Stage 1 and Stage 2 clarifies how optimization stays stable:

![Comparison of two-stage DSA continued pre-training (Dense Warm-up vs. Sparse Training) and detach-based gradient decoupling](./assets/dsa-two-stage-training-kl.svg)

**Stage 1: Dense Warm-up (frozen backbone, full-sequence KL distillation)**. The main model runs full dense attention with all backbone parameters frozen, updating only the Lightning Indexer. For each query position $t$, attention weights across all $H$ main heads over positions $1 \dots t$ are summed across heads and $L_1$-normalized along the sequence dimension to construct the target distribution $p_{t,:} \in \mathbb{R}^t$:

$$
\tilde{p}_{t,s} = \sum_{i=1}^{H} \alpha_{t,s}^{(i)}, \qquad p_{t,s} = \frac{\tilde{p}_{t,s}}{\sum_{r=1}^{t} \tilde{p}_{t,r}}
$$

The indexer is trained solely to minimize forward KL divergence (main attention as teacher, indexer as student):

$$
\mathcal{L}_{\text{warm-up}}^I = \sum_{t} D_{\mathrm{KL}}\!\left(p_{t,:} \,\|\, \mathrm{Softmax}(I_{t,:})\right)
$$

This stage is inexpensive: DeepSeek-V3.2 trains for 1,000 steps at learning rate $10^{-3}$ (16 sequences of 128K per step, roughly **2.1B tokens** total) to warm up the indexer's ranking behavior.

**Stage 2: Sparse Training (Top-$k$ enabled with `detach`-ed inputs)**. After warm-up, training switches to sparse mode: fine-grained Top-$k$ selection ($k = 2048$) is enabled, all backbone and indexer parameters are unfrozen, and training runs for 15,000 steps at learning rate $7.3 \times 10^{-6}$ (480 sequences of 128K per step, totaling **943.7B tokens**).

The key mechanism here is **strict dual-objective gradient decoupling**, rather than attempting to backpropagate language modeling gradients through the discrete sparse selector:

1. **Why main-task gradients do not flow into the indexer**: Top-$k$ index selection is piecewise constant and non-differentiable. Forcing gradients from $\mathcal{L}_{\mathrm{LM}}$ back into the indexer via Straight-Through Estimators or Gumbel relaxations causes language modeling and ranking signals to tug against each other on the shared representations $\mathbf{h}_t$ and $\mathbf{c}_t^Q$, destabilizing training.
2. **Explicit `detach` cuts the graph**: Inputs fed into the indexer are explicitly detached from the backbone graph during the forward pass, isolating the two optimization paths:
   - **Backbone parameters** receive gradients solely from the cross-entropy language modeling loss $\mathcal{L}_{\mathrm{LM}}$, adapting the model to predict over sparse contexts $S_t$.
   - **Indexer parameters** receive gradients solely from the KL alignment loss over the selected set $S_t$ (with teacher distribution $p_{t,S_t}$ likewise detached from main attention):
     $$
     \mathcal{L}_{\text{sparse}}^I = \sum_{t} D_{\mathrm{KL}}\!\left(p_{t,S_t} \,\|\, \mathrm{Softmax}(I_{t,S_t})\right)
     $$

Because Stage 2 computes KL divergence only over the $k = 2048$ selected tokens in $S_t$, it avoids materializing the full $O(L^2)$ attention matrix. Summing and $L_1$-normalizing main attention weights on $S_t$ directly yields $p_{t,S_t}$, continuously calibrating the indexer's relative ranking among top candidates.

### 3.3 Stage 3: Post-Training Sparsity Consistency and Benchmark Parity

After continued pre-training, DeepSeek-V3.2-Exp and DeepSeek-V3.2 keep the exact same sparse attention mode and $k = 2048$ setting throughout post-training—covering **Specialist Distillation** across math, coding, reasoning, agentic search, and software engineering, as well as single-stage **Mixed GRPO** combining reasoning, agentic tasks, and human alignment (the DeepSeek-V3.2 paper does not specify whether indexer weights are frozen during post-training).

In the DeepSeek-V3.2-Exp technical report's controlled post-training comparison against DeepSeek-V3.1-Terminus, model quality holds steady after adding DSA: MMLU-Pro is 85.0 (vs. 85.0 for V3.1-Terminus), AIME 2025 is 89.3 (vs. 88.4), SWE Verified is 67.8 (vs. 68.4), and BrowseComp is 40.1 (vs. 38.5). At the same time, official H800 cluster cost measurements (priced at 2 USD per GPU-hour) show large reductions in per-million-token inference cost at 128K context for both prefill and decode compared to the dense baseline.

### 3.4 Public Follow-Up Practice: GLM-5 Ablations and RL Freezing Strategy

Zhipu's **GLM-5 technical report** (February 2026; 744B total / 40B active MoE, `arXiv:2602.15763`) independently reproduced and validated this phased DSA migration pipeline, contributing two notable empirical findings:

1. **Separating the contributions of Stage 1 and Stage 2**: On the MLA-based `GLM-4.7-Flash`, the GLM-5 team ran controlled ablations with 1,000 steps of Stage 1 warm-up (frozen backbone, batch size 16) followed by 150B tokens of Stage 2 sparse training. On RULER, **switching to sparse inference right after Stage 1 alone** was nearly lossless from 4K to 64K (97.51 vs. 97.44 at 4K; 84.05 vs. 85.34 at 64K), with degradation concentrated at 128K (79.21 → 71.35). **Adding Stage 2 sparse training** recovered 128K to 78.86 (within 0.35 points) and slightly exceeded the dense baseline at 16K/32K/64K. On the full 744B GLM-5 model starting from the end of mid-training, 1,000 steps of Dense Warm-up (14 sequences of 202,752 tokens per step, peak $\text{lr} = 5\times 10^{-3}$) plus just **20B tokens** of sparse adaptation matched dense MLA on 128K benchmarks (MQ-NIAH-128k 100.0 vs. 100.0, MV-NIAH-128k 97.0 vs. 95.5, SQuAD-128k 86.0 vs. 79.7) and subsequent SFT loss curves. Once Stage 1 warm-up is solid, the token budget required for Stage 2 adaptation is much smaller than training from scratch and can be scaled to model size and base maturity.
2. **Freezing LI and using deterministic Top-$k$ in large-scale RL (Stage 3)**: In its *DSA RL insights* section, the GLM-5 report documents two lessons from running RL with DSA:
   - **Freeze Lightning Indexer weights by default**: Freezing LI parameters during RL saves training compute and prevents indexer instability from shifting Top-$k$ selections during policy updates.
   - **Train-inference consistency requires deterministic Top-$k$**: MoE models in RL commonly use routing replay to cache the small set of active expert IDs per token and align training with inference. With DSA selecting $k = 2048$ past positions per token, caching and communicating 2,048 indices per token across engines is prohibitively expensive in memory and bandwidth. GLM-5 observed that non-deterministic CUDA/TileLang Top-$k$ operators between inference and training caused slight selection divergence that triggered entropy collapse and performance breakdown within just a few RL steps; switching the training engine to deterministic `torch.topk` mitigated the train-inference mismatch and restored RL stability.

## 4. Complexity, HBM Traffic, and Open-Source Kernel Stack Accounting

### 4.1 Exact Compute and HBM Traffic Comparison ($L = 128\text{K}, k = 2048$)

To quantify what DSA actually saves, the table below accounts for **single-layer, single-query-token decode** compute and HBM reads—along with full-sequence 128K causal prefill core FLOPs—under the exact DeepSeek-V3.2-Exp 671B configuration ($H = 128, d_c = 512, d_r = 64, H^I = 64, d^I = 128, L = 131{,}072, k = 2048$):

| Scheme (Single Layer, 671B Config) | Asymptotic Complexity (Full Seq) | Decode FLOPs / Token ($L=128\text{K}$) | Decode HBM Read / Token ($L=128\text{K}$) | Decode Arithmetic Intensity (BS=1) | 128K Causal Prefill FLOPs |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Standard MHA (BF16)** | $O(L^2)$ | $10.74\text{ GFLOPs}$ | $10.00\text{ GiB}$ | $\approx 1.0\text{ FLOP/B}$ | $703.7\text{ TFLOPs}$ |
| **Dense MLA (MQA FP8)** | $O(L^2)$ | $36.51\text{ GFLOPs}$ | $82.0\text{ MiB}$ | $\approx 425\text{ FLOP/B}$ | $703.7\text{ TFLOPs}$ (MHA mode) |
| **DSA: Lightning Indexer (FP8)** | $O(L^2)$ | $2.15\text{ GFLOPs}$ (FP8) | $16.5\text{ MiB}$ | $\approx 124\text{ FLOP/B}$ | $140.7\text{ TFLOPs}$ (FP8) |
| **DSA: Core Sparse MLA (FP8)** | $O(Lk)$ | $0.57\text{ GFLOPs}$ | $1.28\text{ MiB}$ | $\approx 425\text{ FLOP/B}$ | $74.8\text{ TFLOPs}$ |
| **DSA Total (Indexer + Core)** | $O(L^2)_{\text{idx}} + O(Lk)_{\text{core}}$ | **$2.72\text{ GFLOPs}$** ($\downarrow 13.4\times$) | **$17.78\text{ MiB}$** ($\downarrow 4.6\times$) | $124\text{–}425\text{ FLOP/B}$ | **$215.5\text{ TFLOPs}$** (incl. FP8) |

This accounting highlights two non-obvious engineering facts:

1. **At 128K decode, the Lightning Indexer accounts for most of DSA's remaining cost**: Core sparse MLA uses just $0.57\text{ GFLOPs}$ and $1.28\text{ MiB}$ of HBM traffic ($64\times$ lower than Dense MLA on both), while the full-sequence indexer consumes $2.15\text{ GFLOPs}$ and $16.5\text{ MiB}$. Pushing indexer scoring and Top-$k$ selection into high-throughput fused FP8/FP4 kernels therefore directly governs DSA's end-to-end speedup ceiling.
2. **Complementarity with linear attention (KDA / GDN)**: Contrasted with our [KDA hardware efficiency analysis](#/post/kda-chunkwise-hardware-efficiency), the two long-context paradigms exhibit distinct hardware trade-offs:

| Dimension | Linear Attention (e.g., KDA / GDN) | Fine-Grained Dynamic Sparse Attention (DSA) |
| :--- | :--- | :--- |
| **State representation** | Fixed-size lossy state matrix $\mathbf{S}_t \in \mathbb{R}^{d_k \times d_v}$ | Lossless compressed latent KV Cache $[\mathbf{c}_s^{KV}; \mathbf{k}_s^R]$ + indexer key $\mathbf{k}_s^I$ |
| **Decode memory traffic / step** | $O(1)$ (constant state matrix, independent of $L$) | $O(L)_{\text{idx}} + O(k)_{\text{core}}$ (linear with tiny constant, $132\text{ B/tok}$) |
| **Exact long-range retrieval** | Constrained by fixed state capacity; industry often mixes 3:1 with full attention | Exact recall of arbitrary past positions via Top-$k$; no layer mixing required |
| **Retrofit cost on existing models** | Large structural gap; usually requires pre-training from scratch or heavy distillation | Smoothly migrates from existing dense MLA checkpoints via two-stage continued pre-training |

### 4.2 Upstream Open-Source Kernel and Serving Stack Status

As of December 2026, DSA's indexer kernels, sparse MLA backends, and distributed scheduling have landed across four major open-source repositories:

- **`deepseek-ai/DeepGEMM`** (verified `main` @ `09e7d8e7ed`, 2026-11-26): Provides fused MQA Logits kernels built specifically for the Lightning Indexer, fusing $\mathbf{q}_{t,j}^I \cdot \mathbf{k}_s^I$, ReLU activation, per-head scaling $w_{t,j}^I$, and cross-head reduction into a single kernel. Hopper (SM90) provides `sm90_fp8_mqa_logits.cuh` (non-paged prefill) and `sm90_fp8_paged_mqa_logits.cuh` (paged decode); Blackwell (SM100) extends this with `fp8_fp4_mqa_logits` and `fp8_fp4_paged_mqa_logits`, supporting packed `UE8M0` scales and sparse metadata scheduling.
- **`deepseek-ai/FlashMLA`** (verified `main` @ `98cea9223f`, 2026-12-02): Provides token-level sparse MLA kernels `flash_mla_sparse_fwd` (prefill) and `flash_mla_with_kvcache` (decode), enforcing `num_heads_k = 1` and accepting `indices` plus variable `topk_length` to skip invalid work. Note that FlashMLA `main` shifted on 2026-09-30 toward newer hardware (SM100 and Ascend 950 NPU) with updated 528B/288B cache layouts; for running DeepSeek-V3.2's classic `656 Bytes/token` format on Hopper (SM90), official guidance pins commit `ba89a3466e`.
- **`sgl-project/sglang`** (verified `main` @ `9f2ac72f7e`, 2026-12-11): Maintains a full DSA backend in `python/sglang/srt/layers/attention/dsa/` and `python/sglang/kernels/jit/csrc/dsa/`, including `dsa_indexer.py`, prefill CUDA Graph support (`dsa_prefill_cuda_graph.py`), fused index cache storage (`fused_store_index_cache.cuh`), `litetopk_prefill` candidate selection, and Decode Context Parallelism distributed Top-$k$ merging (`dsa_dcp.py`, `dcp_fused_topk.cuh`) for ultra-long contexts.
- **`vllm-project/vllm`** (verified `main` @ `479741e5b4`, 2026-12-11): Wraps the Lightning Indexer, DeepGEMM `fp8_fp4_mqa_logits` / `fp8_fp4_paged_mqa_logits` calls, Radix Top-$k$ selection (`deep_select_topk`), and fused `fused_mqa_topk.py` under `vllm/model_executor/layers/sparse_attn_indexer.py` and `vllm/model_executor/kernels/attention/dsa/`; core sparse attention adapts across GPU generations via `flashattn_mla_sparse.py` and `flashinfer_mla_sparse.py` under `vllm/v1/attention/backends/mla/`.

## 5. Minimal Verifiable PyTorch Reference Implementation and Numerical Invariants

The standalone script below implements the MQA key-shared `LightningIndexer`, the absorbed cross-head shared-gather `SparseMLAAttention`, and the Stage 1 / Stage 2 KL alignment loss, with three built-in numerical invariant checks:

1. **Dense equivalence at $k = L$**: When the selection budget equals the sequence length, the sparse path matches full dense MQA-MLA output exactly.
2. **Strict causal isolation**: Perturbing input hidden states at any future position $s > t$ produces zero change in indexer scores and attention outputs at prefix positions $\le t$.
3. **Strict Stage 2 gradient decoupling**: Backpropagating the language modeling loss $\mathcal{L}_{\mathrm{LM}}$ leaves all `indexer` parameter gradients as `None`; backpropagating the selected-set KL loss $\mathcal{L}^I$ leaves all main MLA parameter gradients as `None` while giving `indexer` finite non-zero gradients.

(To keep the algorithm and gradient boundaries clear, this minimal reference omits production details such as non-interleaved partial RoPE, Hadamard rotation, and blockwise FP8 quantization.)

```python title="dsa_mla_reference.py"
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LightningIndexer(nn.Module):
    """Minimal reference implementation of the DSA Lightning Indexer (MQA key-shared)."""

    def __init__(self, d_model: int, q_lora_rank: int, n_heads: int, head_dim: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.scale = (head_dim ** -0.5) * (n_heads ** -0.5)

        self.wq_idx = nn.Linear(q_lora_rank, n_heads * head_dim, bias=False)
        self.wk_idx = nn.Linear(d_model, head_dim, bias=False)
        self.k_norm = nn.LayerNorm(head_dim)
        self.w_proj = nn.Linear(d_model, n_heads, bias=False)

    def forward(
        self,
        h: torch.Tensor,
        c_q: torch.Tensor,
        topk: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = h.shape
        q_i = self.wq_idx(c_q).view(bsz, seq_len, self.n_heads, self.head_dim)
        # Single key head shared across all H^I indexer heads: [B, L, d^I]
        k_i = self.k_norm(self.wk_idx(h))
        w_i = self.w_proj(h.float()) * self.scale  # [B, L, H^I]

        # I_{t,s} = sum_{j=1}^{H^I} w_{t,j}^I * ReLU(q_{t,j}^I . k_s^I)
        dots = torch.einsum("bthd,bsd->bths", q_i.float(), k_i.float())
        scores = (F.relu(dots) * w_i.unsqueeze(-1)).sum(dim=2)  # [B, L, L]

        causal_invalid = torch.triu(
            torch.ones(seq_len, seq_len, device=h.device, dtype=torch.bool),
            diagonal=1,
        )
        scores = scores.masked_fill(causal_invalid.unsqueeze(0), float("-inf"))

        k_eff = min(topk, seq_len)
        topk_indices = scores.topk(k_eff, dim=-1).indices  # [B, L, k_eff]
        return scores, topk_indices


class SparseMLAAttention(nn.Module):
    """Absorbed MQA-mode MLA with shared Top-k latent gather and Stage 1/2 support."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        q_lora_rank: int,
        kv_lora_rank: int,
        d_nope: int,
        d_rope: int,
        d_v: int,
        idx_heads: int,
        idx_dim: int,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.kv_lora_rank = kv_lora_rank
        self.d_nope = d_nope
        self.d_rope = d_rope
        self.d_v = d_v
        self.softmax_scale = (d_nope + d_rope) ** -0.5

        self.wq_a = nn.Linear(d_model, q_lora_rank, bias=False)
        self.wq_b = nn.Linear(q_lora_rank, n_heads * (d_nope + d_rope), bias=False)
        self.wkv_a = nn.Linear(d_model, kv_lora_rank + d_rope, bias=False)
        self.w_uk = nn.Parameter(torch.randn(n_heads, d_nope, kv_lora_rank) * (d_nope ** -0.5))
        self.w_uv = nn.Parameter(torch.randn(n_heads, d_v, kv_lora_rank) * (kv_lora_rank ** -0.5))
        self.wo = nn.Linear(n_heads * d_v, d_model, bias=False)

        self.indexer = LightningIndexer(d_model, q_lora_rank, idx_heads, idx_dim)

    def forward(
        self,
        h: torch.Tensor,
        topk: int,
        dense: bool = False,
        detach_indexer: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = h.shape
        c_q = self.wq_a(h)
        q_full = self.wq_b(c_q).view(bsz, seq_len, self.n_heads, self.d_nope + self.d_rope)
        q_c, q_r = torch.split(q_full, [self.d_nope, self.d_rope], dim=-1)

        # Absorb W^{UK} into query: q_{t,i}^A = (W_i^{UK})^T q_{t,i}^C -> [B, L, H, d_c]
        q_a = torch.einsum("bthd,hdc->bthc", q_c, self.w_uk)
        q_absorbed = torch.cat([q_a, q_r], dim=-1)  # [B, L, H, d_c + d_r]

        # Single shared KV latent + decoupled RoPE key per token (num_heads_k = 1)
        kv_entry = self.wkv_a(h)  # [B, L, d_c + d_r]
        c_kv = kv_entry[..., : self.kv_lora_rank]

        # Detach indexer inputs in Stage 2 so LM gradients never enter the indexer
        idx_h = h.detach() if detach_indexer else h
        idx_cq = c_q.detach() if detach_indexer else c_q
        index_scores, topk_indices = self.indexer(idx_h, idx_cq, topk=topk)

        causal_invalid = torch.triu(
            torch.ones(seq_len, seq_len, device=h.device, dtype=torch.bool),
            diagonal=1,
        )

        if dense:
            logits = torch.einsum("bthd,bsd->bths", q_absorbed, kv_entry) * self.softmax_scale
            logits = logits.masked_fill(causal_invalid[None, :, None, :], float("-inf"))
            attn_probs = F.softmax(logits, dim=-1, dtype=torch.float32).to(h.dtype)
            o_latent = torch.einsum("bths,bsc->bthc", attn_probs, c_kv)
        else:
            # Shared gather once across all H query heads: [B, L, k_eff, d_c + d_r]
            k_eff = topk_indices.size(-1)
            flat_idx = topk_indices.reshape(bsz, seq_len * k_eff)
            gathered_kv = kv_entry.gather(
                1, flat_idx.unsqueeze(-1).expand(-1, -1, self.kv_lora_rank + self.d_rope)
            ).view(bsz, seq_len, k_eff, self.kv_lora_rank + self.d_rope)
            gathered_c_kv = gathered_kv[..., : self.kv_lora_rank]

            # Guard padding indices when t + 1 < k_eff
            q_pos = torch.arange(seq_len, device=h.device).view(1, seq_len, 1)
            invalid_sel = topk_indices > q_pos

            logits = torch.einsum("bthd,btkd->bthk", q_absorbed, gathered_kv) * self.softmax_scale
            logits = logits.masked_fill(invalid_sel.unsqueeze(2), float("-inf"))
            attn_probs = F.softmax(logits, dim=-1, dtype=torch.float32).to(h.dtype)
            o_latent = torch.einsum("bthk,btkc->bthc", attn_probs, gathered_c_kv)

        # Deferred up-projection: o_{t,i} = W_i^{UV} o_{t,i}^C
        o_heads = torch.einsum("bthc,hvc->bthv", o_latent, self.w_uv)
        out = self.wo(o_heads.reshape(bsz, seq_len, self.n_heads * self.d_v))
        return out, attn_probs, index_scores, topk_indices


def compute_indexer_kl_loss(
    attn_probs: torch.Tensor,
    index_scores: torch.Tensor,
    topk_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Stage 1 (topk_indices=None): D_KL(p_{t,:} || Softmax(I_{t,:}))
    Stage 2 (topk_indices set):  D_KL(p_{t,S_t} || Softmax(I_{t,S_t}))
    """
    p_sum = attn_probs.detach().float().sum(dim=2)
    p_target = p_sum / p_sum.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    if topk_indices is None:
        log_q = F.log_softmax(index_scores.float(), dim=-1)
        valid = torch.isfinite(index_scores)
    else:
        sel_scores = index_scores.gather(-1, topk_indices).float()
        q_pos = torch.arange(index_scores.size(1), device=index_scores.device).view(1, -1, 1)
        valid = topk_indices <= q_pos
        sel_scores = sel_scores.masked_fill(~valid, float("-inf"))
        log_q = F.log_softmax(sel_scores, dim=-1)

    log_q_safe = torch.where(valid, log_q, torch.zeros_like(log_q))
    p_safe = torch.where(valid, p_target, torch.zeros_like(p_target))
    log_p_safe = torch.where(p_safe > 0, p_safe.clamp_min(1e-12).log(), torch.zeros_like(p_safe))
    return (p_safe * (log_p_safe - log_q_safe)).sum(dim=-1).mean()


def verify_invariants() -> None:
    torch.manual_seed(42)
    bsz, seq_len, d_model = 2, 16, 64
    model = SparseMLAAttention(
        d_model=d_model, n_heads=8, q_lora_rank=32, kv_lora_rank=24,
        d_nope=16, d_rope=8, d_v=16, idx_heads=4, idx_dim=16,
    )
    h = torch.randn(bsz, seq_len, d_model, requires_grad=True)

    # 1. Exact equivalence when k == L
    out_dense, _, _, _ = model(h, topk=seq_len, dense=True)
    out_sparse_full, _, _, _ = model(h, topk=seq_len, dense=False)
    assert (out_dense - out_sparse_full).abs().max().item() < 1e-5

    # 2. Strict causality: future perturbations do not affect prefix [:, :cut+1]
    cut = 7
    h_pert = h.detach().clone()
    h_pert[:, cut + 1 :, :] += 10.0
    out_a, _, scores_a, _ = model(h.detach(), topk=4, dense=False)
    out_b, _, scores_b, _ = model(h_pert, topk=4, dense=False)
    tril = torch.tril(torch.ones(cut + 1, cut + 1, dtype=torch.bool))
    assert (out_a[:, : cut + 1] - out_b[:, : cut + 1]).abs().max().item() == 0.0
    assert (scores_a[:, : cut + 1, : cut + 1][:, tril] - scores_b[:, : cut + 1, : cut + 1][:, tril]).abs().max().item() == 0.0

    # 3. Stage 2 gradient decoupling: LM loss never updates indexer; KL loss never updates backbone
    model.zero_grad()
    out, probs, idx_scores, topk_idx = model(h, topk=6, dense=False, detach_indexer=True)
    out.pow(2).mean().backward()
    assert all(p.grad is None for p in model.indexer.parameters())

    model.zero_grad()
    out, probs, idx_scores, topk_idx = model(h, topk=6, dense=False, detach_indexer=True)
    kl_loss = compute_indexer_kl_loss(probs, idx_scores, topk_indices=topk_idx)
    kl_loss.backward()
    assert all(p.grad is None for n, p in model.named_parameters() if not n.startswith("indexer."))
    assert all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in model.indexer.parameters())


if __name__ == "__main__":
    verify_invariants()
```

## References

1. DeepSeek-AI. **[DeepSeek-V3.2-Exp: Boosting Long-Context Efficiency with DeepSeek Sparse Attention](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/DeepSeek_V3_2.pdf)**. DeepSeek-AI Technical Report & Reference Implementation (`deepseek-ai/DeepSeek-V3.2-Exp`, commit `87e509a2e5`), 2025. — Primary source for the DSA architecture prototype, Lightning Indexer scoring formula, MLA MQA-mode instantiation, two-stage continued pre-training hyperparameters, and the 2025-11-17 non-interleaved RoPE layout fix.
2. DeepSeek-AI, Aixin Liu, Aoxue Mei, Bangcai Lin, et al. **[DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](https://arxiv.org/abs/2512.02556)**. arXiv:2512.02556, 2025. — Full DeepSeek-V3.2 paper covering DSA sparse architecture, phased continued pre-training recipes, large-scale RL, and agentic task synthesis pipelines.
3. GLM-5 Team, Aohan Zeng, Xin Lv, Zhenyu Hou, et al. **[GLM-5: from Vibe Coding to Agentic Engineering](https://arxiv.org/abs/2602.15763)**. arXiv:2602.15763, 2026. — Public reproduction of DSA Dense Warm-up → Sparse Adaptation (including GLM-4.7-Flash RULER ablations), along with RL practices for freezing the Lightning Indexer by default and switching to deterministic `torch.topk` to address train-inference selection mismatch.
4. DeepSeek-AI, Aixin Liu, Bei Feng, Bin Wang, et al. **[DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434)**. arXiv:2405.04434, 2024. — Original paper for Multi-Head Latent Attention (MLA), joint low-rank KV compression, decoupled RoPE, and weight absorption.
5. Jingyang Yuan, Huazuo Gao, Damai Dai, et al. **[Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention](https://arxiv.org/abs/2502.11089)**. ACL 2025 (arXiv:2502.11089). — Hardware-alignment analysis explaining why GPU sparse attention kernels require sharing each loaded KV entry across query heads.
6. Noam Shazeer. **[Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150)**. arXiv:1911.02150, 2019. — Original Multi-Query Attention (MQA) paper analyzing how single key-value head sharing relieves decode memory-bandwidth bottlenecks.
7. DeepSeek-AI. **[FlashMLA: Efficient Multi-head Latent Attention Kernels](https://github.com/deepseek-ai/FlashMLA)** (`main` commit `98cea9223f`, 2026-12-02; V3.2 Hopper 656B layout commit `ba89a3466e`). — Primary source for token-level sparse MLA prefill/decode kernel interfaces and FP8 compressed KV cache byte layouts.
8. DeepSeek-AI. **[DeepGEMM: Clean and Efficient BLAS Kernel Library on GPU](https://github.com/deepseek-ai/DeepGEMM)** (`main` commit `09e7d8e7ed`, 2026-11-26). — Fused `fp8_mqa_logits` and `fp8_fp4_paged_mqa_logits` kernels for the Lightning Indexer on Hopper and Blackwell.
9. SGLang & vLLM Contributors. **[SGLang DSA Backend](https://github.com/sgl-project/sglang)** (`9f2ac72f7e`, 2026-12-11) and **[vLLM Sparse Attention Indexer](https://github.com/vllm-project/vllm)** (`479741e5b4`, 2026-12-11). — Production serving integrations of the DSA Indexer, Radix Top-$k$, DCP distributed index merging, and sparse MLA backends.
