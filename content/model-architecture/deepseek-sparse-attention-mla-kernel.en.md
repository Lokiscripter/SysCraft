---
title: "DeepSeek Sparse Attention (DSA) in MLA's MQA Mode: Memory Constraints and Kernels"
subtitle: "Lightning Indexer design, shared-latent Top-k selection, the shift from sparse migration to direct from-scratch training, and open-source kernels"
keywords: ["DSA", "MLA", "Sparse Attention", "Lightning Indexer", "FlashMLA"]
summary: "Applying dynamic Top-k sparse attention independently per head on standard MHA causes scattered HBM gathers that saturate memory bandwidth. Using Roofline memory analysis, this note explains how DeepSeek-V3.2 instantiates DSA in MLA's MQA mode, covering the FP8 Lightning Indexer, two-stage sparse migration, the engineering conditions for training directly with sparse attention from scratch, and FlashMLA/DeepGEMM kernels."
sourceUpdated: "2026-12-28"
---

Long-context attention acceleration currently evolves along two primary tracks. One is **linear attention**—exemplified by [KDA and Gated DeltaNet](/post/kda-chunkwise-hardware-efficiency)—which compresses past context into a fixed-size state matrix. The other is **fine-grained dynamic sparse attention**, represented by **DeepSeek Sparse Attention (DSA)** in DeepSeek-V3.2-Exp, which preserves a lossless historical cache and dynamically selects only the top-$k$ most relevant past tokens per query for core attention.

Two common misconceptions show up in discussions of DSA. First, reducing core attention complexity from $O(L^2)$ to $O(Lk)$ is sometimes described as an "exponential speedup"—in reality, it is a quadratic-to-linear polynomial reduction (roughly $L/k$), and the front-end scorer itself remains $O(L^2)$. Second, DSA is often treated as a Top-$k$ filter bolted onto standard attention. Attaching per-token dynamic Top-$k$ directly to standard Multi-Head Attention (MHA) amplifies HBM traffic through scattered gathers, making it difficult to convert FLOP savings into end-to-end speedup.

DSA delivers end-to-end gains in GPU inference and long-context training through three mechanisms: instantiating sparse selection inside **MLA (Multi-Head Latent Attention) in MQA (Multi-Query Attention) absorbed mode** to share HBM loads across heads; building a lightweight **Lightning Indexer** using **FP8 + ReLU + single shared key head**; and evolving its training pipeline from early **Dense Warm-up → Sparse Training** continued pre-training migration toward direct native sparse pre-training from scratch once long-context parity is verified.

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

## 3. Phased Sparse Migration, Gradient Decoupling, and Direct From-Scratch Training

At the scale of hundreds of billions of parameters, the initial open question for DSA was whether sparse retrieval could match dense MLA on long-context benchmarks and large-scale reinforcement learning. Committing tens of trillions of tokens to a from-scratch pre-training run before verifying parity carried excessive risk, so DeepSeek-V3.2 and GLM-5 both adopted a four-stage **continued pre-training migration from an existing dense MLA base**: **Stage 0 (Dense Base) → Stage 1 (Dense Warm-up for LI only) → Stage 2 (Sparse Training with decoupled gradients) → Stage 3 (Sparse Post-Training)**. Once this migration confirmed quality parity, newer models shifted toward training directly with sparse attention within a single pre-training run (detailed in Section 3.5).

![Four-stage DSA lifecycle training roadmap showing the dense-to-sparse transition, freeze boundaries for backbone and Lightning Indexer, and published DeepSeek-V3.2 and GLM-5 recipes](./assets/dsa-phased-training-roadmap.svg)

The table below summarizes attention form, parameter freeze boundaries, loss objectives, and published training scales for DeepSeek-V3.2 and GLM-5 across all four migration stages:

| Training Stage | Attention Form | Backbone Parameters | Lightning Indexer | Loss & Gradient Boundary | Published Scale (DeepSeek-V3.2 / GLM-5) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Stage 0: Dense Base** | Full-sequence dense MLA ($O(L^2)$) | Trainable (pre-training & context extension) | Not yet attached | Standard $\mathcal{L}_{\mathrm{LM}}$ | DeepSeek-V3.1-Terminus (128K); end of GLM-5 744B Mid-Training |
| **Stage 1: Dense Warm-up** | **Full-sequence dense MLA retained** | **All Frozen** | **Trainable alone** (cold-start ranking) | Full-sequence $\mathcal{L}_{\text{warm-up}}^I$ (KL distillation) only, no CE loss | V3.2: 1,000 steps, $16\times 128\text{K}$ (2.1B tok), $\text{lr}=10^{-3}$; GLM-5: 1,000 steps, $14\times 202{,}752$ (2.84B tok), $\text{lr}=5\times 10^{-3}$ |
| **Stage 2: Sparse Training** | **Switched to Top-$k$ sparse MLA** ($k=2048$) | **Unfrozen & trainable** | **Trainable, with `detach`ed inputs** | Backbone receives $\mathcal{L}_{\mathrm{LM}}$ only; LI receives $S_t$-only $\mathcal{L}_{\text{sparse}}^I$ | V3.2: 15,000 steps, $480\times 128\text{K}$ (943.7B tok), $\text{lr}=7.3\times 10^{-6}$; GLM-5: 20B tok on 744B base (150B tok in GLM-4.7-Flash ablation) |
| **Stage 3: Post-Training** | **Top-$k$ sparse MLA retained** (matches inference) | SFT / specialist distillation + full RL updates | V3.2 keeps sparse routing (freeze policy undisclosed); GLM-5 freezes LI by default in RL | SFT loss / GRPO policy gradient | V3.2: Specialist Distillation + Mixed GRPO; GLM-5: Async RL + deterministic `torch.topk` |

### 3.1 Why Long-Context Sparse Migration Cannot Skip Dense Warm-up

During long-context continued pre-training migration ($L \gg k$), switching a newly inserted, randomly initialized Lightning Indexer straight into hard Top-$k$ mode while unfreezing the backbone immediately causes two failures. First, a randomly initialized indexer in a 128K sequence effectively samples 2,048 random positions (under $1.6\%$ of the sequence), discarding high-weight tokens carrying core semantics, distorting main attention outputs, and causing language modeling loss to spike. Second, if the backbone is unfrozen at this point, backpropagation pushes converged Q/K/V projections to compensate for randomly truncated context, degrading the long-range representations built in Stage 0.

Public migration recipes therefore treat **Stage 1 (dense attention + frozen backbone + indexer-only warm-up)** as a mandatory prerequisite: align the indexer's ranking distribution with main attention under untruncated dense forward passes before crossing the `Dense → Sparse` boundary. Note that this constraint applies to bolting a random indexer onto a converged dense checkpoint at $L \gg k$; how from-scratch pre-training avoids building a separate full dense MLA base first is covered in Section 3.5.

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

This stage enforces strict dual-objective gradient decoupling instead of pushing language modeling gradients through the discrete sparse selector. Top-$k$ index selection is piecewise constant and non-differentiable; forcing gradients from $\mathcal{L}_{\mathrm{LM}}$ back into the indexer via Straight-Through Estimators or Gumbel relaxations causes language modeling and ranking signals to tug against each other on the shared representations $\mathbf{h}_t$ and $\mathbf{c}_t^Q$, destabilizing training. Inputs fed into the indexer are therefore explicitly detached from the backbone graph during the forward pass so the two optimization paths stay isolated: backbone parameters receive gradients solely from the cross-entropy language modeling loss $\mathcal{L}_{\mathrm{LM}}$ to adapt to sparse contexts $S_t$, while indexer parameters receive gradients solely from the KL alignment loss over the selected set $S_t$ (with teacher distribution $p_{t,S_t}$ likewise detached from main attention):

$$
\mathcal{L}_{\text{sparse}}^I = \sum_{t} D_{\mathrm{KL}}\!\left(p_{t,S_t} \,\|\, \mathrm{Softmax}(I_{t,S_t})\right)
$$

Because Stage 2 computes KL divergence only over the $k = 2048$ selected tokens in $S_t$, it avoids materializing the full $O(L^2)$ attention matrix. Summing and $L_1$-normalizing main attention weights on $S_t$ directly yields $p_{t,S_t}$, continuously calibrating the indexer's relative ranking among top candidates.

### 3.3 Stage 3: Post-Training Sparsity Consistency and Benchmark Parity

After continued pre-training, DeepSeek-V3.2-Exp and DeepSeek-V3.2 keep the exact same sparse attention mode and $k = 2048$ setting throughout post-training—covering **Specialist Distillation** across math, coding, reasoning, agentic search, and software engineering, as well as single-stage **Mixed GRPO** combining reasoning, agentic tasks, and human alignment (the DeepSeek-V3.2 paper does not specify whether indexer weights are frozen during post-training).

In the DeepSeek-V3.2-Exp technical report's controlled post-training comparison against DeepSeek-V3.1-Terminus, model quality holds steady after adding DSA: MMLU-Pro is 85.0 (vs. 85.0 for V3.1-Terminus), AIME 2025 is 89.3 (vs. 88.4), SWE Verified is 67.8 (vs. 68.4), and BrowseComp is 40.1 (vs. 38.5). At the same time, official H800 cluster cost measurements (priced at 2 USD per GPU-hour) show large reductions in per-million-token inference cost at 128K context for both prefill and decode compared to the dense baseline.

### 3.4 Public Follow-Up Practice: GLM-5 Ablations and RL Freezing Strategy

Zhipu's **GLM-5 technical report** (February 2026; 744B total / 40B active MoE, `arXiv:2602.15763`) independently reproduced and validated this phased DSA migration pipeline, adding two empirical findings.

The first isolates the separate contributions of Stage 1 and Stage 2. On the MLA-based `GLM-4.7-Flash`, the GLM-5 team ran controlled ablations with 1,000 steps of Stage 1 warm-up (frozen backbone, batch size 16) followed by 150B tokens of Stage 2 sparse training. On RULER, switching to sparse inference right after Stage 1 alone was nearly lossless from 4K to 64K (97.51 vs. 97.44 at 4K; 84.05 vs. 85.34 at 64K), with degradation concentrated at 128K (79.21 → 71.35). Adding Stage 2 sparse training recovered 128K to 78.86 (within 0.35 points) and slightly exceeded the dense baseline at 16K/32K/64K. On the full 744B GLM-5 model starting from the end of mid-training, 1,000 steps of Dense Warm-up (14 sequences of 202,752 tokens per step, peak $\text{lr} = 5\times 10^{-3}$) plus just **20B tokens** of sparse adaptation matched dense MLA on 128K benchmarks (MQ-NIAH-128k 100.0 vs. 100.0, MV-NIAH-128k 97.0 vs. 95.5, SQuAD-128k 86.0 vs. 79.7) and subsequent SFT loss curves. Once Stage 1 warm-up is solid, the token budget required for Stage 2 adaptation is much smaller than training from scratch and can be scaled to model size and base maturity.

The second covers freezing the Lightning Indexer and enforcing deterministic Top-$k$ in Stage 3 RL. In its *DSA RL insights* section, the GLM-5 report notes that freezing LI weights by default during RL saves training compute and prevents indexer instability from shifting Top-$k$ selections during policy updates. Furthermore, unlike MoE models that rely on routing replay to cache a handful of active expert IDs per token, DSA selects $k = 2048$ past positions per token, making per-token index caching and cross-engine transfer prohibitively expensive in memory and bandwidth. GLM-5 observed that non-deterministic CUDA/TileLang Top-$k$ operators between inference and training caused slight selection divergence that triggered entropy collapse and performance breakdown within a few RL steps; switching the training engine to deterministic `torch.topk` mitigated the train-inference mismatch and restored RL stability.

### 3.5 From Dense-First Migration to Direct Sparse Pre-Training: Conditions and Engineering Routes

Once DeepSeek-V3.2 and GLM-5 verified that DSA matches dense MLA across long-context benchmarks and large-scale RL, an obvious engineering question follows: do next-generation models still need to train a full dense MLA base before running post-hoc sparse CPT, or can they pre-train directly with sparse attention from the start?

Before examining the training schedules, one architectural boundary should be stated explicitly: **skipping a full dense MLA base in favor of training directly with DSA eliminates the two-phase "full dense pre-training → post-hoc sparse CPT" workflow, not the MLA foundation itself.** Regardless of which step sparsity turns on, DSA's GPU speedups in inference and long-context training still depend on each past token living in a single shared compressed KV slot—either absorbed MQA-MLA (see [DeepSeek MLA Inference Mechanics](/post/deepseek-mla-kv-compression-weight-absorption)) or the native single-head Shared `K = V` base introduced in DeepSeek-V4 (see [DeepSeek-V4 Hybrid Attention Architecture](/post/deepseek-v4-csa-hca-hybrid-attention))—so all 128 query heads reuse one Top-$k$ gather. The shift is about *when* sparsity enters pre-training, not discarding compressed single-slot KV storage.

**Why early deployments used CPT migration, and the Step-0 hard Top-$k$ obstacle.** DeepSeek-V3.2 (`arXiv:2512.02556`, Section 2.1.1) started from the already 128K-extended DeepSeek-V3.1-Terminus base, and GLM-5 (`arXiv:2602.15763`, Section 2.1) explicitly notes that introducing DSA via continued pre-training avoided the high cost of training from scratch. Before sparse scaling behavior was proven at the 671B–744B scale, betting tens of millions of GPU-hours on an unverified sparse pre-training run risked unrecoverable regressions in 128K retrieval or RL; migrating an existing checkpoint with under 1T tokens (V3.2) or 20B tokens (GLM-5) validated short-context, long-context, and RL parity at a fraction of that cost. From an optimization standpoint, simultaneously initializing both the backbone and an independent Lightning Indexer randomly at Step 0 under hard Top-$k$ with $L \gg k$ hits a "random teacher + random student" deadlock: hard Top-$k$ is piecewise constant, so the indexer cannot take gradients from $\mathcal{L}_{\mathrm{LM}}$ and relies on KL distillation from the cross-head main attention distribution $p_{t,:}$. At Step 0, the random backbone produces near-uniform noise, giving the indexer no useful ranking target, while the random indexer discards over $95\%$ of past tokens—starving backbone representations and creating blind heads whose dropped positions never receive attention weight or gradient, making specialized copying and induction heads hard to form.

With sparse parity established, published papers and frontier training runs have converged on three engineering routes that avoid training a full dense MLA checkpoint before post-hoc CPT:

![Evolution from dense-first CPT migration to direct sparse pre-training across three generations, alongside the 671B single-layer causal training compute break-even curve at L* = 14.0K](./assets/dsa-from-scratch-training-routes.svg)

**Route 1: Embed a short-context natural dense phase ($L \le k$) or brief dense prefix inside a single from-scratch run, then stay sparse through context extension.** From-scratch pre-training typically starts at short sequence lengths such as $L = 2\text{K}$ or $4\text{K}$. For standard DSA, whenever the active sequence length satisfies $L \le k$ (or early steps set $k \ge L$), Top-$k$ selection reduces mathematically to exact full causal attention (`k_eff = min(k, L) = L`, verified by numerical invariant #1 in Section 5). Within that regime, the backbone sees zero truncation noise while the Lightning Indexer can attach early and calibrate online via detached KL divergence against exact dense attention. As the curriculum extends context length (`4K → 16K → 64K → 128K → 1M`), the indexer is already calibrated and the run enters native sparse pre-training without ever maintaining a separate full dense base plus post-hoc CPT. DeepSeek-V4 (`arXiv:2606.19348`, Section 4.2.2) implements this single-run transition directly: `DeepSeek-V4-Flash` (32T tokens, scaling `4K → 16K → 64K → 1M`) runs dense attention only for the first **1T tokens** ($\approx 3.1\%$ of total pre-training), runs a brief Lightning Indexer warm-up when entering `64K`, and trains with sparse CSA for the remaining $\approx 97\%$ of pre-training through `1M` (`DeepSeek-V4-Pro`, 33T tokens, follows the same single-run workflow with a longer initial dense segment).

**Route 2: Drop dense warm-up altogether and train sparsely from Step 0 using a permanent local branch.** DeepSeek-V4.1-Flash (`arXiv:2609.19969`, Section 1 & Section 4.2.2) pushed this one step further: the 552B model was **trained from scratch on 45T multimodal tokens with sparse attention (CSA2) at a 64K sequence length, with zero dense attention warm-up stages**, before extending to `1M` at 34T tokens. Two structural choices make Step-0 sparsity stable here (see [DeepSeek-V4.1-Flash CED Architecture](/post/deepseek-v4-1-flash-ced-architecture)): every CSA2 layer pairs its sparse global branch with an uncompressed 128-token local Sliding Window Attention (SWA) branch (plus two pure-SWA bottom layers), ensuring uninterrupted local gradient flow at Step 0 before global indexing converges; and indexer keys are projected directly from main KV rather than from a separate heavy compressor, reducing representation drift during cold start.

**Route 3: Remove the auxiliary KL indexer and train block-level native sparsity end-to-end from Step 0 (NSA and MoBA).** Instead of pairing an independent indexer with KL distillation, another family of from-scratch designs derives routing directly from differentiable attention branches or parameter-free key summaries.

DeepSeek's earlier **NSA (Native Sparse Attention, `arXiv:2502.11089`, ACL 2025)** splits each layer into three parallel branches with independent KV projections—coarse-grained token compression (block size $l = 32$, stride $d = 16$), fine-grained block selection (block size $l' = 64$, selecting $n = 16$ blocks while always keeping the initial block and 2 local blocks), and a local sliding window ($w = 512$)—combined by learned gates. Selection block importance scores $\mathbf{p}_t^{\text{slc}}$ are derived directly from the compression branch's Softmax attention weights $\mathbf{p}_t^{\text{cmp}}$ (Section 3.3, Eqs. 8–9), eliminating both an auxiliary indexer and KL loss so gradients propagate end-to-end from Step 0. On a 27B/3B-active MoE model trained from scratch on 270B tokens at 8K plus 32K extension, NSA matched or beat Full Attention in training loss and downstream scores; in Section 6.1's 3B ablation, both KL-supervised auxiliary block selection and parameter-free min-max heuristics (even with a 1,000-step full-attention cold start) yielded worse training loss than NSA.

Moonshot AI's **MoBA (Mixture of Block Attention, `arXiv:2502.13189`)** introduces zero extra routing parameters, scoring each historical block via the inner product $\langle \mathbf{q}, \mathrm{mean\_pool}(\mathbf{K}[I_i]) \rangle$ and unconditionally routing to the current causal block (analogous to shared experts in MoE). Because it shares the exact parameter set of full attention, MoBA supports both Step-0 sparse pre-training and on-the-fly switching to full attention. In Section 3.2 (1.5B models, 30B tokens, 32K context), training for $90\%$ of tokens with MoBA followed by $10\%$ with full attention matched full attention's trailing position-wise loss with no loss spike at the switch; switching the top few layers to full attention during SFT also mitigated sparse-gradient degradation caused by prompt loss masking.

In trade-off terms, NSA and MoBA select contiguous blocks (64 to 2,048 tokens) tailored to GQA/MHA FlashAttention tile layouts, whereas DSA performs token-level selection over MLA's single-slot MQA latent cache—achieving higher KV compression and finer single-token recall, while requiring either a short dense prefix ($L \le k$ / $L < L^*$) or a local SWA anchor to stabilize cold start. The table below summarizes the four paradigms:

| Training Paradigm & Representative Models | When Sparsity Starts | Routing Granularity & KV Base | Cold-Start & Gradient Mechanism | Trade-Offs & Fit |
| :--- | :--- | :--- | :--- | :--- |
| **Post-Hoc CPT Migration**<br>(DeepSeek-V3.2 / GLM-5) | After a full dense long-context base | Token-level · MLA MQA single slot | Frozen-backbone Stage 1 KL warm-up + Stage 2 `detach` joint training | Low-risk verification and retrofit on existing dense checkpoints; pays full dense pre-training upfront |
| **Single-Run + Short Dense Prefix**<br>(DeepSeek-V4 / $L \le k$ schedule) | Dense at 4K–16K, sparse from 64K onward | Token / 4-tok · MLA or Shared K=V | No truncation while $L \le k$ (or short dense prefix), brief LI warm-up at 64K | Aligns with short-context throughput while avoiding quadratic cost across >90% of long-context tokens |
| **Zero-Warm-up Native Sparse**<br>(DeepSeek-V4.1-Flash CSA2) | Step 0 directly at 64K | 2-tok / 1-tok · Shared K=V + layer sharing | Permanent 128-token local SWA anchors Step-0 gradients; indexer K projected from main KV | Simplest schedule; requires initial sequence length above $L^*$ and a local anchor branch |
| **Indexer-Free Native Sparse**<br>(NSA / MoBA) | Step 0 sparse (MoBA can switch dense) | Block-level (64 / 2048 tok) · GQA / MHA | NSA derives scores from compression branch end-to-end; MoBA uses parameter-free block mean keys | No KL distillation or extra indexer weights; coarser block granularity aligned to GQA/MHA tiles |

**Four engineering criteria and the training compute break-even length $L^*$.** Even after a team decides to skip training a full dense MLA base, four concrete constraints govern when and how sparse execution is turned on.

First is the **empirical parity gate**. A multi-trillion-token pre-training run leaves little room for architectural regressions; only after CPT runs such as V3.2 and GLM-5 demonstrate parity with dense MLA on long-context retrieval (RULER, NIAH, LongBench) and large-scale RL does making sparse attention the default pre-training backbone become viable.

Second is the **training compute break-even length $L^*$**, which explains why short-context stages (`4K`–`8K`) typically still execute dense FlashMLA. Using Section 4.1's 671B dimensions ($H = 128, d_h^C = 128, d_r = 64, d_v = 128, d_c = 512, H^I = 64, d^I = 128, k = 2048$), unabsorbed dense MHA has total per-head inner dimension $d_h^C + d_r + d_v = 320$, giving causal forward attention compute:

$$
F_{\text{Dense-MHA}}(L) = H(d_h^C + d_r + d_v) L^2 = 40{,}960\, L^2
$$

In absorbed MQA mode, DSA expands the core per-head inner dimension to $2 d_c + d_r = 1088$ across $Lk - k^2/2$ exact causal pairs, while the FP8 Lightning Indexer performs $H^I d^I L^2 = 8{,}192\, L^2$ causal scoring FLOPs. Discounting FP8 by its $2\times$ Tensor Core peak throughput relative to BF16 gives BF16-equivalent DSA compute:

$$
F_{\text{DSA, BF16-eq}}(L) \approx \frac{1}{2} H^I d^I L^2 + 2 H(2 d_c + d_r)\!\left(Lk - \frac{k^2}{2}\right) = 4{,}096\, L^2 + 278{,}528\!\left(Lk - \frac{k^2}{2}\right)
$$

Setting $F_{\text{DSA, BF16-eq}}(L) = F_{\text{Dense-MHA}}(L)$ yields a BF16-equivalent break-even length of **$L^* \approx 14.0\text{K}$** (or **$L^* \approx 15.9\text{K}$** in raw FLOPs without the $2\times$ FP8 factor). Evaluating standard pre-training sequence lengths makes the crossover concrete: at $L = 4\text{K}$ and $8\text{K}$, DSA requires $1.82\text{ TFLOPs}$ and $4.36\text{ TFLOPs}$—**$2.65\times$** and **$1.59\times$ more** compute than unabsorbed dense MHA ($0.69\text{ TFLOPs}$ and $2.75\text{ TFLOPs}$)—before even counting Top-$k$ sorting, discrete KV gathers, and sparse backward gradient accumulation. At $L = 16\text{K}$ compute is roughly even ($9.86$ vs. $11.00\text{ TFLOPs}$, ratio $0.90\times$) and kernel scheduling overhead still offsets theoretical gains. Clear wall-clock savings appear at $L = 32\text{K}$ ($1.95\times$ compute reduction), widen at $L = 64\text{K}$ ($3.23\times$ reduction), and reach $4.87\times$ at $128\text{K}$. This arithmetic explains why DeepSeek-V4 keeps dense attention through `4K → 16K` and flips to sparse at `64K`, and why DeepSeek-V4.1-Flash starts directly at `64K` rather than `4K`.

Third is **cold-start routing and blind-head protection**. When a from-scratch run retains an independent Lightning Indexer, input `detach` isolation remains necessary so language modeling gradients and KL ranking gradients do not fight over shared hidden states. Equally important is pairing it with at least one cold-start anchor—either an early $L \le k$ / short dense prefix so the indexer calibrates before truncation begins, or an unconditional local SWA / current-block branch (as in CSA2, NSA, and MoBA) so uncalibrated early selections never sever local gradient flow or starve specialized copying heads.

Fourth is **operator and distribution continuity across sequence stages**. When a run uses unabsorbed dense MHA (FlashAttention or dense FlashMLA) at short lengths and switches to absorbed MQA sparse kernels at 64K+, the two attention formulations are mathematically identical (Section 1.2 and [DeepSeek MLA Inference Mechanics](/post/deepseek-mla-kv-compression-weight-absorption)). The only distributional shift comes from Top-$k$ truncation itself, which a brief indexer warm-up and coordinated learning-rate schedule can absorb without destabilizing training.

## 4. Complexity, HBM Traffic Analysis, and Open-Source Kernel Stack

### 4.1 Exact Compute and HBM Traffic Comparison (128K Context, k = 2048)

To quantify what DSA actually saves, the table below accounts for **single-layer, single-query-token decode** compute and HBM reads—along with full-sequence 128K causal prefill core FLOPs—under the exact DeepSeek-V3.2-Exp 671B configuration ($H = 128, d_c = 512, d_r = 64, H^I = 64, d^I = 128, L = 131{,}072, k = 2048$):

| Scheme (Single Layer, 671B Config) | Asymptotic Complexity (Full Seq) | Decode FLOPs / Token ($L=128\text{K}$) | Decode HBM Read / Token ($L=128\text{K}$) | Decode Arithmetic Intensity (BS=1) | 128K Causal Prefill FLOPs |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Standard MHA (BF16)** | $O(L^2)$ | $10.74\text{ GFLOPs}$ | $10.00\text{ GiB}$ | $\approx 1.0\text{ FLOP/B}$ | $703.7\text{ TFLOPs}$ |
| **Dense MLA (MQA FP8)** | $O(L^2)$ | $36.51\text{ GFLOPs}$ | $82.0\text{ MiB}$ | $\approx 425\text{ FLOP/B}$ | $703.7\text{ TFLOPs}$ (MHA mode) |
| **DSA: Lightning Indexer (FP8)** | $O(L^2)$ | $2.15\text{ GFLOPs}$ (FP8) | $16.5\text{ MiB}$ | $\approx 124\text{ FLOP/B}$ | $140.7\text{ TFLOPs}$ (FP8) |
| **DSA: Core Sparse MLA (FP8)** | $O(Lk)$ | $0.57\text{ GFLOPs}$ | $1.28\text{ MiB}$ | $\approx 425\text{ FLOP/B}$ | $74.8\text{ TFLOPs}$ |
| **DSA Total (Indexer + Core)** | $O(L^2)_{\text{idx}} + O(Lk)_{\text{core}}$ | **$2.72\text{ GFLOPs}$** ($\downarrow 13.4\times$) | **$17.78\text{ MiB}$** ($\downarrow 4.6\times$) | $124\text{–}425\text{ FLOP/B}$ | **$215.5\text{ TFLOPs}$** (incl. FP8) |

This breakdown highlights two engineering characteristics. First, at 128K decode, the Lightning Indexer accounts for most of DSA's remaining cost: core sparse MLA uses just $0.57\text{ GFLOPs}$ and $1.28\text{ MiB}$ of HBM traffic ($64\times$ lower than Dense MLA on both), while the full-sequence indexer consumes $2.15\text{ GFLOPs}$ and $16.5\text{ MiB}$. Pushing indexer scoring and Top-$k$ selection into high-throughput fused FP8/FP4 kernels therefore directly governs DSA's end-to-end speedup ceiling.

Second, contrasted with our [KDA hardware efficiency analysis](/post/kda-chunkwise-hardware-efficiency), fine-grained dynamic sparse attention (DSA) and linear attention (KDA / GDN) present complementary hardware and training trade-offs:

| Dimension | Linear Attention (e.g., KDA / GDN) | Fine-Grained Dynamic Sparse Attention (DSA) |
| :--- | :--- | :--- |
| **State representation** | Fixed-size lossy state matrix $\mathbf{S}_t \in \mathbb{R}^{d_k \times d_v}$ | Lossless compressed latent KV Cache $[\mathbf{c}_s^{KV}; \mathbf{k}_s^R]$ + indexer key $\mathbf{k}_s^I$ |
| **Decode memory traffic / step** | $O(1)$ (constant state matrix, independent of $L$) | $O(L)_{\text{idx}} + O(k)_{\text{core}}$ (linear with small constant, $132\text{ B/tok}$) |
| **Exact long-range retrieval** | Constrained by fixed state capacity; industry often mixes 3:1 with full attention | Exact recall of arbitrary past positions via Top-$k$; no layer mixing required |
| **Pre-training & retrofit cost** | Large structural gap; usually requires pre-training from scratch or heavy distillation | Supports both low-cost two-stage CPT migration from dense MLA and direct from-scratch sparse pre-training once parity is verified |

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
5. Jingyang Yuan, Huazuo Gao, Damai Dai, et al. **[Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention](https://arxiv.org/abs/2502.11089)**. ACL 2025 (arXiv:2502.11089). — Hardware-alignment analysis explaining why GPU sparse attention kernels share each loaded KV entry across query heads, plus the three-branch end-to-end from-scratch architecture and Section 6.1 auxiliary-loss ablations.
6. Enzhe Lu, Zhejun Jiang, Jingyuan Liu, et al. **[MoBA: Mixture of Block Attention for Long-Context LLMs](https://arxiv.org/abs/2502.13189)**. arXiv:2502.13189, 2025. — Parameter-free block-level sparse attention using block mean-key inner products, demonstrating from-scratch training and lossless hybrid switching with full attention.
7. DeepSeek-AI. **[DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)**. arXiv:2606.19348, 2026. — Section 4.2.2 details single-run 32T/33T-token pre-training with a short initial dense prefix (1T tokens on V4-Flash) followed by sparse attention from 64K through 1M.
8. DeepSeek-AI. **[DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://arxiv.org/abs/2609.19969)**. arXiv:2609.19969, 2026. — Sections 1 and 4.2.2 report training CSA2 sparse attention from scratch on 45T tokens at 64K context with zero dense warm-up stages.
9. Noam Shazeer. **[Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150)**. arXiv:1911.02150, 2019. — Original Multi-Query Attention (MQA) paper analyzing how single key-value head sharing relieves decode memory-bandwidth bottlenecks.
10. DeepSeek-AI. **[FlashMLA: Efficient Multi-head Latent Attention Kernels](https://github.com/deepseek-ai/FlashMLA)** (`main` commit `98cea9223f`, 2026-12-02; V3.2 Hopper 656B layout commit `ba89a3466e`). — Primary source for token-level sparse MLA prefill/decode kernel interfaces and FP8 compressed KV cache byte layouts.
11. DeepSeek-AI. **[DeepGEMM: Clean and Efficient BLAS Kernel Library on GPU](https://github.com/deepseek-ai/DeepGEMM)** (`main` commit `09e7d8e7ed`, 2026-11-26). — Fused `fp8_mqa_logits` and `fp8_fp4_paged_mqa_logits` kernels for the Lightning Indexer on Hopper and Blackwell.
12. SGLang & vLLM Contributors. **[SGLang DSA Backend](https://github.com/sgl-project/sglang)** (`9f2ac72f7e`, 2026-12-11) and **[vLLM Sparse Attention Indexer](https://github.com/vllm-project/vllm)** (`479741e5b4`, 2026-12-11). — Production serving integrations of the DSA Indexer, Radix Top-$k$, DCP distributed index merging, and sparse MLA backends.
