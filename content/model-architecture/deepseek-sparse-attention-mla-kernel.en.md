---
title: "DeepSeek Sparse Attention (DSA) in MLA's MQA Mode: Memory Constraints and Kernels"
subtitle: "Lightning Indexer, shared-latent Top-k selection, sparse migration to direct from-scratch training, and open-source kernels"
keywords: ["DSA", "MLA", "Sparse Attention", "Lightning Indexer", "FlashMLA"]
summary: "Per-head dynamic Top-k selection on standard MHA triggers scattered HBM gathers that saturate memory bandwidth. Using Roofline analysis, this note explains how DeepSeek-V3.2 runs DSA in MLA's absorbed MQA mode. It covers the FP8 Lightning Indexer, two-stage sparse migration, conditions for direct sparse pre-training, and FlashMLA/DeepGEMM kernels."
sourceUpdated: "2026-12-29"
---

Long-context attention acceleration follows two main approaches. One is **linear attention** (such as [KDA and Gated DeltaNet](/post/kda-chunkwise-hardware-efficiency)), which compresses past context into a fixed-size state matrix. The other is **fine-grained dynamic sparse attention**, represented by **DeepSeek Sparse Attention (DSA)** in DeepSeek-V3.2-Exp. DSA keeps a lossless historical cache and selects only the top-$k$ most relevant past tokens per query for core attention.

Two misconceptions appear often in DSA discussions. First, reducing core attention complexity from $O(L^2)$ to $O(Lk)$ is not an "exponential speedup". It is a quadratic-to-linear polynomial reduction of roughly $L/k$, and the front-end scorer remains $O(L^2)$. Second, DSA is not a Top-$k$ filter bolted onto standard attention. Adding per-token dynamic Top-$k$ to standard Multi-Head Attention (MHA) causes scattered HBM gathers that block end-to-end speedup.

DSA reaches real GPU speedups in inference and long-context training through three design choices. First, it instantiates sparse selection inside **MLA (Multi-Head Latent Attention) in MQA (Multi-Query Attention) absorbed mode** to share HBM loads across heads. Second, it runs a lightweight **Lightning Indexer** built on **FP8 + ReLU + a single shared key head**. Third, its training workflow moved from early **Dense Warm-up → Sparse Training** continued pre-training to direct sparse pre-training once quality parity held.

To match the official DeepSeek-V3.2-Exp (671B) release (`config_671B_v3.2.json`), this note uses one fixed set of symbols. Main attention uses hidden width $d = 7168$, head count $H = 128$, query low-rank width $d_q' = 1536$, and KV latent width $d_c = 512$. Per-head widths are non-positional $d_h^C = 128$, decoupled RoPE $d_r = 64$, and value $d_v = 128$. The indexer uses $H^I = 64$ heads, head width $d^I = 128$, and $k = 2048$ selected past tokens per query. In a causal sequence, query $t$ may attend only to positions $s \le t$.

## 1. Dynamic Sparse Attention and MLA's MQA Memory Pattern

FLOP counts alone do not predict sparse-attention speed. During autoregressive decoding and long-context sparse retrieval, HBM bandwidth usually limits GPU Tensor Cores before multiply-accumulate compute does.

### 1.1 Scattered Gather Memory Bottleneck in MHA and GQA

Suppose we pick $k = 2048$ past tokens per query in standard MHA with $H = 128$ heads. Even if all heads select the exact same tokens, BF16 storage transfers $128 \times (192 + 128) \times 2 = 81{,}920\text{ B}$ (80 KiB) per past token. Reading $2048$ tokens then costs about $160\text{ MiB}$ of HBM traffic per decode step.

When each head runs Top-$k$ independently, their KV addresses diverge. Asynchronous copy units (such as Hopper and Blackwell TMA) cannot reuse one KV tile in on-chip SRAM across query heads. Per-head arithmetic intensity falls to roughly $1\text{ FLOP/Byte}$, leaving Tensor Cores mostly idle.

At the kernel level, keeping Tensor Cores busy under dynamic sparse attention requires one rule. As many query heads as possible must share each KV entry loaded from HBM into SRAM (Yuan et al., 2025 and Shazeer, 2019).

### 1.2 MLA's Two Execution Modes and MQA Weight Absorption

MLA, introduced in DeepSeek-V2, packs each past token's KV state into two cross-head shared vectors. They are a low-rank latent $\mathbf{c}_s^{KV} \in \mathbb{R}^{d_c}$ and a decoupled RoPE key $\mathbf{k}_s^R \in \mathbb{R}^{d_r}$. Main attention can run in two mathematically identical modes with different memory profiles.

In **MHA Expanded Mode**, up-projections $\mathbf{W}_i^{UK} \in \mathbb{R}^{d_h^C \times d_c}$ and $\mathbf{W}_i^{UV} \in \mathbb{R}^{d_v \times d_c}$ materialize per-head keys $\mathbf{k}_{s,i}^C = \mathbf{W}_i^{UK} \mathbf{c}_s^{KV}$ and values $\mathbf{v}_{s,i}^C = \mathbf{W}_i^{UV} \mathbf{c}_s^{KV}$. This mode uses fewer FLOPs during dense short-sequence prefill because the per-head $QK^\top + PV$ inner width is $d_h^C + d_r + d_v = 320$. However, it expands the KV cache back to multi-head size.

In **MQA Absorbed Mode**, matrix associativity absorbs $\mathbf{W}_i^{UK}$ into the query side up front and defers $\mathbf{W}_i^{UV}$ until after the weighted sum:

$$
(\mathbf{q}_{t,i}^C)^\top \mathbf{k}_{s,i}^C = (\mathbf{q}_{t,i}^C)^\top \mathbf{W}_i^{UK} \mathbf{c}_s^{KV} = \left((\mathbf{W}_i^{UK})^\top \mathbf{q}_{t,i}^C\right)^\top \mathbf{c}_s^{KV} \triangleq (\mathbf{q}_{t,i}^A)^\top \mathbf{c}_s^{KV}
$$

$$
\mathbf{o}_{t,i} = \sum_{s \in S_t} \alpha_{t,s}^{(i)} \mathbf{W}_i^{UV} \mathbf{c}_s^{KV} = \mathbf{W}_i^{UV} \left(\sum_{s \in S_t} \alpha_{t,s}^{(i)} \mathbf{c}_s^{KV}\right) \triangleq \mathbf{W}_i^{UV} \mathbf{o}_{t,i}^C
$$

In absorbed MQA mode, each past token $s$ takes only **1 shared slot** (`num_heads_k = 1`) in the KV Cache:

$$
\tilde{\mathbf{c}}_s = \left[\mathbf{c}_s^{KV};\, \mathbf{k}_s^R\right] \in \mathbb{R}^{d_c + d_r} = \mathbb{R}^{512 + 64}
$$

DeepSeek-V3.2 stores this slot in FlashMLA's `656 Bytes/token` FP8 sparse layout using three contiguous segments. The first 512 bytes hold `float8_e4m3`-quantized $\mathbf{c}_s^{KV}$. The middle 16 bytes store four `float32` block scales (one per 128 channels). The final 128 bytes store the 64-dimensional RoPE key $\mathbf{k}_s^R$ in `bfloat16`.

Running DSA in absorbed MQA mode lets all $H = 128$ main query heads share one Top-$k$ index set $S_t$. The kernel gathers the $2048$ compressed entries from HBM once ($2048 \times 656\text{ B} = 1.28\text{ MiB}$). All 128 query heads reuse those on-chip entries for both $QK^\top$ and $PV$ GEMMs. Single-step decode arithmetic intensity rises from $\approx 1\text{ FLOP/Byte}$ in MHA to $\approx 425\text{ FLOP/Byte}$, putting sparse retrieval in the high-throughput Tensor Core regime.

![End-to-end forward computation and memory dataflow of DeepSeek Sparse Attention in MLA MQA mode](./assets/dsa-lightning-indexer-mla-flow.svg)

> [!NOTE] Why Short-Sequence Prefill Switches Back to Masked MHA Mode
> Absorbed MQA increases the per-head inner dimension from $d_h^C + d_r + d_v = 320$ to $2 d_c + d_r = 1088$ ($3.4\times$). When context length $L$ is short (a few thousand tokens, near or below $k = 2048$), token pruning cannot offset that channel expansion. DeepSeek-V3.2-Exp therefore runs masked MHA for short-sequence prefill and uses the MQA sparse kernel for long prefill and all decode steps.

## 2. Lightning Indexer Compute Cost and Implementation Details

Fine-grained selection lowers core attention complexity to $O(Lk)$. Still, a front-end scorer must compare query $t$ against every past position $s \le t$ to build $S_t$. If that scorer runs slowly, its cost erases the core attention savings.

### 2.1 Scoring Formula and Compute Cost Reduction

DeepSeek-V3.2-Exp's **Lightning Indexer** computes the index score between query $t$ and past position $s$ ($s \le t$) as:

$$
I_{t,s} = \sum_{j=1}^{H^I} w_{t,j}^I \cdot \mathrm{ReLU}\!\left(\mathbf{q}_{t,j}^I \cdot \mathbf{k}_s^I\right)
$$

Here $\mathbf{q}_{t,j}^I \in \mathbb{R}^{d^I}$ projects linearly from the compressed query latent $\mathbf{c}_t^Q$. Both $\mathbf{k}_s^I \in \mathbb{R}^{d^I}$ and the per-head dynamic scalar weights $w_{t,j}^I \in \mathbb{R}$ project from hidden states $\mathbf{h}_s$ and $\mathbf{h}_t$.

Although this scorer remains $O(L^2)$, the implementation shrinks its constant factor across four axes: memory layout, width, activation, and precision.

First, the indexer also uses MQA key sharing. Because $\mathbf{k}_s^I$ has no head index $j$, all $H^I = 64$ query heads share one $d^I = 128$-dim key. Each past token takes 128 bytes of FP8 activations plus a 4-byte scale ($132\text{ B/token}$), much smaller than the main KV Cache.

Second, the indexer shrinks inner dimensions sharply. Absorbed MQA main attention runs 128 heads over 576-dim $QK^\top$ and 512-dim $PV$ (1088 dims total). The indexer runs only $H^I = 64$ heads, $d^I = 128$-dim dot products, and no Value weighted sum. Full-sequence scoring takes only $64 \times 128 / (128 \times 1088) \approx 5.9\%$ of dense MQA main-attention MACs.

Third, the indexer replaces Softmax with ReLU. Softmax needs full-sequence max reductions, exponentiation, and global normalization, adding synchronization to tiled low-precision kernels. ReLU clamps negatives to zero with no exponential overflow. The kernel fuses ReLU with $w_{t,j}^I$ scaling in registers to output $I_{t,s}$.

Fourth, the indexer uses rotated FP8 Tensor Core compute. In official `DeepSeek-V3.2-Exp`, $\mathbf{q}_{t,j}^I$ and $\mathbf{k}_s^I$ pass through a fast Hadamard transform (`rotate_activation`) before FP8 block quantization. That rotation spreads channel outliers evenly across all 128 dimensions. `DeepGEMM`'s FP8 MQA Logits kernel then runs scoring at $2\times$ the peak throughput of BF16.

### 2.2 Fine-Grained Token Selection and Reproduction Details

From score vector $I_{t,:}$, the selector picks the top-$k$ causal positions ($s \le t$) as $S_t$ and passes those compressed KV entries to core MQA attention:

$$
S_t = \left\{ s \le t \;\middle|\; I_{t,s} \in \mathrm{Top}\text{-}k(I_{t,:}) \right\}, \qquad \mathbf{u}_t = \mathrm{Attn}\!\left(\mathbf{h}_t,\, \left\{\tilde{\mathbf{c}}_s \mid s \in S_t\right\}\right)
$$

Inspecting the official DeepSeek-V3.2-Exp inference code (`inference/model.py`) reveals three details that custom kernels must match:

> [!WARNING] Three Precision-Critical Details When Reproducing the Indexer
> 1. The indexer uses the opposite RoPE layout from main MLA. It applies partial RoPE to the first 64 dims in a **non-interleaved layout (`interleaved=False`, pairing first and second halves)**. Main MLA uses an **interleaved layout (`interleaved=True`, pairing adjacent even/odd dims)**. DeepSeek patched this mismatch in its reference inference code on November 17, 2025. Mixing layouts causes immediate long-context accuracy loss.
> 2. Apply `LayerNorm(128)` (`k_norm`) to $\mathbf{k}_s^I$ before RoPE. Project aggregation weights $w_{t,j}^I$ from FP32 hidden states, then scale by $(H^I)^{-1/2}$, the quantization scale, and $(d^I)^{-1/2}$.
> 3. Keep the Top-$k$ index set $S_t$ identical across all ranks under TP/SP inference. Main attention heads shard across GPUs, but the official code replicates indexer compute or verifies agreement. Divergent indices split the context seen by different head groups.

## 3. Phased Sparse Migration, Gradient Decoupling, and Direct From-Scratch Training

At hundreds of billions of parameters, the early question for DSA was whether sparse retrieval matches dense MLA on long-context benchmarks and large-scale RL. Betting tens of trillions of tokens on a from-scratch run before proving parity carried too much risk. DeepSeek-V3.2 and GLM-5 therefore started with a four-stage **continued pre-training migration from a dense MLA base**. The sequence runs **Stage 0 (Dense Base) → Stage 1 (LI Dense Warm-up) → Stage 2 (Decoupled Sparse Training) → Stage 3 (Sparse Post-Training)**. Once migration confirmed quality parity, newer models shifted to direct sparse pre-training within one run (Section 3.5).

![Four-stage DSA lifecycle training roadmap showing the dense-to-sparse transition, freeze boundaries for the main model and Lightning Indexer, and published DeepSeek-V3.2 and GLM-5 recipes](./assets/dsa-phased-training-roadmap.svg)

The table below lists the attention mode, freeze boundaries, loss targets, and published scales for DeepSeek-V3.2 and GLM-5 across all four stages:

| Training Stage | Attention Form | Main Model Parameters | Lightning Indexer | Loss & Gradient Boundary | Published Scale (DeepSeek-V3.2 / GLM-5) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Stage 0: Dense Base** | Full-sequence dense MLA ($O(L^2)$) | Trainable (pre-training & context extension) | Not yet attached | Standard $\mathcal{L}_{\mathrm{LM}}$ | DeepSeek-V3.1-Terminus (128K), end of GLM-5 744B Mid-Training |
| **Stage 1: Dense Warm-up** | **Full-sequence dense MLA retained** | **All Frozen** | **Trainable alone** (cold-start ranking) | Full-sequence $\mathcal{L}_{\text{warm-up}}^I$ (KL distillation) only, no CE loss | V3.2: 1,000 steps, $16\times 128\text{K}$ (2.1B tok), $\text{lr}=10^{-3}$. GLM-5: 1,000 steps, $14\times 202{,}752$ (2.84B tok), $\text{lr}=5\times 10^{-3}$ |
| **Stage 2: Sparse Training** | **Switched to Top-$k$ sparse MLA** ($k=2048$) | **Unfrozen & trainable** | **Trainable, with `detach`ed inputs** | Main model receives $\mathcal{L}_{\mathrm{LM}}$ only, LI receives $S_t$-only $\mathcal{L}_{\text{sparse}}^I$ | V3.2: 15,000 steps, $480\times 128\text{K}$ (943.7B tok), $\text{lr}=7.3\times 10^{-6}$. GLM-5: 20B tok on 744B base (150B tok in GLM-4.7-Flash ablation) |
| **Stage 3: Post-Training** | **Top-$k$ sparse MLA retained** (matches inference) | SFT / specialist distillation + full RL updates | V3.2 keeps sparse routing (freeze policy undisclosed), GLM-5 freezes LI by default in RL | SFT loss / GRPO policy gradient | V3.2: Specialist Distillation + Mixed GRPO. GLM-5: Async RL + deterministic `torch.topk` |

### 3.1 Role of Dense Warm-up in Long-Context Sparse Migration

During long-context continued pre-training migration ($L \gg k$), turning on hard Top-$k$ for a random Lightning Indexer while unfreezing the main model causes two failures.

First, a random indexer in a 128K sequence picks 2,048 random positions (under $1.6\%$ of the context). Dropping key high-weight tokens distorts main attention outputs and spikes language modeling loss.

Second, if main-model weights are unfrozen, gradients force converged Q/K/V projections to fit randomly truncated contexts. That corrupts the long-range representations trained in Stage 0.

Public migration recipes therefore make **Stage 1 (dense attention + frozen main model + indexer-only warm-up)** mandatory. The indexer aligns its ranking to dense main attention before sparse truncation begins. This rule applies to adding a random indexer onto a converged checkpoint at $L \gg k$. Section 3.5 explains how from-scratch runs skip building a separate full dense MLA base.

### 3.2 Stage 1 and Stage 2 KL Alignment and `detach` Gradient Decoupling

In both continued pre-training stages, DeepSeek-V3.2-Exp and DeepSeek-V3.2 reuse the DeepSeek-V3.1-Terminus 128K context-extension data distribution. The diagram below compares the computation graphs and gradient flows of Stage 1 and Stage 2:

![Comparison of two-stage DSA continued pre-training (Dense Warm-up vs. Sparse Training) and detach-based gradient decoupling](./assets/dsa-two-stage-training-kl.svg)

#### Stage 1: Dense Warm-up (Frozen Main Model and Full-Sequence KL Distillation)

The main model runs full dense attention with all main parameters frozen, updating only the Lightning Indexer. For each query $t$, the trainer sums main attention weights across all $H$ heads over positions $1 \dots t$ and $L_1$-normalizes along the sequence to build target distribution $p_{t,:} \in \mathbb{R}^t$:

$$
\tilde{p}_{t,s} = \sum_{i=1}^{H} \alpha_{t,s}^{(i)}, \qquad p_{t,s} = \frac{\tilde{p}_{t,s}}{\sum_{r=1}^{t} \tilde{p}_{t,r}}
$$

The indexer minimizes forward KL divergence alone, using main attention as teacher and the indexer as student:

$$
\mathcal{L}_{\text{warm-up}}^I = \sum_{t} D_{\mathrm{KL}}\!\left(p_{t,:} \,\|\, \mathrm{Softmax}(I_{t,:})\right)
$$

This warm-up is cheap. DeepSeek-V3.2 runs 1,000 steps at learning rate $10^{-3}$ with 16 sequences of 128K per step (about **2.1B tokens** total) to initialize indexer ranking.

#### Stage 2: Sparse Training (Top-$k$ Selection With Detached Inputs)

After warm-up, training switches to sparse mode with fine-grained Top-$k$ selection ($k = 2048$). All main-model and indexer weights unfreeze. DeepSeek-V3.2 trains for 15,000 steps at learning rate $7.3 \times 10^{-6}$ with 480 sequences of 128K per step (**943.7B tokens** total).

Stage 2 enforces strict dual-objective gradient decoupling instead of pushing language modeling gradients through the discrete selector. Top-$k$ selection is piecewise constant and non-differentiable. Forcing $\mathcal{L}_{\mathrm{LM}}$ gradients into the indexer via Straight-Through Estimators or Gumbel relaxations makes language modeling and ranking signals conflict on shared states $\mathbf{h}_t$ and $\mathbf{c}_t^Q$, destabilizing training.

During the forward pass, inputs to the indexer are explicitly detached from the main computation graph. Main-model weights receive gradients only from cross-entropy loss $\mathcal{L}_{\mathrm{LM}}$ to adapt to sparse contexts $S_t$. Indexer weights receive gradients only from KL loss over $S_t$, while teacher distribution $p_{t,S_t}$ is detached from main attention:

$$
\mathcal{L}_{\text{sparse}}^I = \sum_{t} D_{\mathrm{KL}}\!\left(p_{t,S_t} \,\|\, \mathrm{Softmax}(I_{t,S_t})\right)
$$

Computing KL only over the $k = 2048$ tokens in $S_t$ avoids materializing the full $O(L^2)$ attention matrix. Summing and $L_1$-normalizing main attention weights on $S_t$ gives $p_{t,S_t}$ directly, continuously calibrating indexer rankings among top candidates.

### 3.3 Stage 3: Post-Training Sparsity Consistency and Benchmark Parity

After continued pre-training, DeepSeek-V3.2-Exp and DeepSeek-V3.2 keep the same sparse mode and $k = 2048$ throughout post-training. Post-training covers **Specialist Distillation** across math, coding, reasoning, agentic search, and software engineering, plus single-stage **Mixed GRPO** combining reasoning, agentic tasks, and human alignment. The DeepSeek-V3.2 paper does not state whether indexer weights are frozen during post-training.

Under controlled post-training comparisons in the DeepSeek-V3.2-Exp report, DSA matches DeepSeek-V3.1-Terminus in quality. MMLU-Pro scores 85.0 vs. 85.0, and AIME 2025 reaches 89.3 vs. 88.4. SWE Verified reaches 67.8 vs. 68.4, while BrowseComp rises to 40.1 vs. 38.5. On H800 clusters (priced at 2 USD per GPU-hour), both prefill and decode per-million-token inference costs at 128K drop sharply compared to the dense baseline.

### 3.4 GLM-5 Ablations and RL Freezing Strategy

Zhipu's **GLM-5 technical report** (February 2026, 744B total / 40B active MoE, `arXiv:2602.15763`) reproduced this phased DSA migration and added two empirical results.

The first result separates the gains of Stage 1 and Stage 2. On MLA-based `GLM-4.7-Flash`, the team ran 1,000 steps of Stage 1 warm-up with a frozen main model and batch size 16. They then ran 150B tokens of Stage 2 sparse training. On RULER, sparse inference right after Stage 1 stayed near-lossless from 4K to 64K. Scores reached 97.51 vs. 97.44 at 4K and 84.05 vs. 85.34 at 64K. Degradation concentrated at 128K (79.21 → 71.35). Adding Stage 2 recovered 128K to 78.86 (a 0.35-point gap) and slightly beat dense MLA at 16K, 32K, and 64K.

On the 744B GLM-5 model from mid-training end, the team ran 1,000 steps of Dense Warm-up. Each step used 14 sequences of 202,752 tokens at peak $\text{lr} = 5\times 10^{-3}$, followed by **20B tokens** of sparse adaptation. That recipe matched dense MLA on 128K benchmarks and later SFT loss curves. Scores reached 100.0 vs. 100.0 on MQ-NIAH-128k, 97.0 vs. 95.5 on MV-NIAH-128k, and 86.0 vs. 79.7 on SQuAD-128k. Once Stage 1 warm-up succeeds, Stage 2 needs far fewer tokens than from-scratch training and scales to base maturity.

The second result covers freezing the Lightning Indexer and enforcing deterministic Top-$k$ in Stage 3 RL. In *DSA RL insights*, the GLM-5 report states that RL freezes LI weights by default. Freezing saves training compute and stops indexer drift from shifting Top-$k$ selections during policy updates.

Unlike MoE routing replay, which caches a few expert IDs per token, DSA selects $k = 2048$ past positions per token. Caching and transferring 2,048 indices per token across engines costs too much memory and bandwidth. GLM-5 found that non-deterministic CUDA or TileLang Top-$k$ kernels caused small selection mismatches between inference and training, triggering entropy collapse within a few RL steps. Switching the training engine to deterministic `torch.topk` reduced that mismatch and stabilized RL training.

### 3.5 From Dense-First Migration to Direct Sparse Pre-Training: Conditions and Engineering Routes

Once DeepSeek-V3.2 and GLM-5 proved parity on long-context benchmarks and large-scale RL, a practical question followed. Can newer models skip training a full dense MLA base and pre-train directly with sparse attention?

Direct DSA pre-training skips the two-phase "full dense pre-training → post-hoc sparse CPT" workflow, not the MLA KV foundation. Whenever sparsity activates, GPU speedups still require one shared compressed KV slot per past token. That slot can use absorbed MQA-MLA ([DeepSeek MLA Inference Mechanics](/post/deepseek-mla-kv-compression-weight-absorption)). It can also use DeepSeek-V4's single-head Shared `K = V` base ([DeepSeek-V4 Hybrid Attention Architecture](/post/deepseek-v4-csa-hca-hybrid-attention)). In both cases, all 128 query heads reuse one Top-$k$ gather. The change is *when* sparsity starts, not abandoning single-slot compressed KV storage.

#### Why Early Deployments Used CPT Migration and the Step-0 Top-$k$ Obstacle

DeepSeek-V3.2 (`arXiv:2512.02556`, Section 2.1.1) started from the 128K-extended DeepSeek-V3.1-Terminus checkpoint. GLM-5 (`arXiv:2602.15763`, Section 2.1) also notes that continued pre-training avoided the cost of training from scratch. Before sparse scaling held at 671B–744B scale, committing tens of millions of GPU-hours risked unrecoverable regressions in 128K retrieval or RL. Migrating a checkpoint with under 1T tokens (V3.2) or 20B tokens (GLM-5) verified short-context, long-context, and RL parity at much lower cost.

From an optimization view, random Step-0 initialization under hard Top-$k$ ($L \gg k$) hits a "random teacher + random student" deadlock. This happens when both the main model and an independent Lightning Indexer start random. Because hard Top-$k$ is piecewise constant, the indexer takes no $\mathcal{L}_{\mathrm{LM}}$ gradient and relies on KL distillation from main attention $p_{t,:}$. At Step 0, the random main model outputs near-uniform noise, giving the indexer no ranking signal. Meanwhile, the random indexer drops over $95\%$ of past tokens, starving main representations and creating blind heads. Dropped positions get neither attention weight nor gradient, blocking specialized copying and induction heads from forming.

With sparse parity established, published work now follows three direct from-scratch routes that avoid building a full dense MLA base first:

![Comparison of three training routes from dense-first CPT migration to direct sparse pre-training, alongside the 671B single-layer causal training compute break-even curve at L* = 14.0K](./assets/dsa-from-scratch-training-routes.svg)

#### Route 1: Single-Run Pre-Training With a Short Dense Phase ($L \le k$) or Brief Dense Prefix

From-scratch pre-training usually starts at short sequences such as $L = 2\text{K}$ or $4\text{K}$. In standard DSA, whenever $L \le k$ (or early steps set $k \ge L$), Top-$k$ selection reduces mathematically to exact full causal attention (`k_eff = min(k, L) = L`, checked in Section 5 invariant #1).

In that regime, the main model sees zero truncation noise. The Lightning Indexer can attach early and calibrate online via detached KL divergence against exact dense attention. When the curriculum extends length (`4K → 16K → 64K → 128K → 1M`), the indexer is already calibrated. Training enters native sparse mode in one run with no separate dense base or post-hoc CPT.

DeepSeek-V4 (`arXiv:2606.19348`, Section 4.2.2) implements this single-run transition. `DeepSeek-V4-Flash` trains on 32T tokens along `4K → 16K → 64K → 1M`, using dense attention only for the first **1T tokens** ($\approx 3.1\%$). Upon reaching `64K`, a brief warm-up calibrates CSA's Lightning Indexer, and sparse CSA handles the remaining $\approx 97\%$ of tokens through `1M`. `DeepSeek-V4-Pro` (33T tokens) uses the same single-run flow with a slightly longer initial dense prefix.

#### Route 2: Dropping Dense Warm-Up With a Permanent Local Branch From Step 0

DeepSeek-V4.1-Flash (`arXiv:2609.19969`, Section 1 & Section 4.2.2) removes dense warm-up completely. The 552B model **trained from scratch on 45T multimodal tokens with sparse CSA2 at 64K context and zero dense warm-up stages**. At 34T tokens, training extended to `1M`.

Two architectural choices stabilize Step-0 sparsity (see [DeepSeek-V4.1-Flash CED Architecture](/post/deepseek-v4-1-flash-ced-architecture)). First, every CSA2 layer pairs its sparse global branch with an uncompressed 128-token local Sliding Window Attention (SWA) branch, alongside two pure-SWA bottom layers. Even at Step 0 before global indexing converges, SWA keeps local gradient flow intact. Second, indexer keys project directly from main KV rather than a separate compressor, reducing cold-start representation drift.

#### Route 3: Block-Level Native Sparse Training Without an Auxiliary KL Indexer (NSA and MoBA)

Instead of an independent indexer with KL distillation, another family of from-scratch designs derives sparse routing from differentiable branches or parameter-free key summaries.

DeepSeek's **NSA (Native Sparse Attention, `arXiv:2502.11089`, ACL 2025)** splits each layer into three parallel branches with independent KV projections and learned gating. First is coarse token compression ($l = 32$, stride $d = 16$). Second is fine block selection ($l' = 64$, $n = 16$ blocks including the initial block and 2 local blocks). Third is a local sliding window ($w = 512$). Selection scores $\mathbf{p}_t^{\text{slc}}$ aggregate directly from the compression branch's Softmax weights $\mathbf{p}_t^{\text{cmp}}$ (Section 3.3, Eqs. 8–9). Without an auxiliary indexer or KL loss, gradients flow end-to-end from Step 0. On a 27B/3B-active MoE trained on 270B tokens at 8K plus 32K extension, NSA matched or beat Full Attention in loss and downstream metrics. In Section 6.1's 3B ablation, KL-supervised block selection and min-max heuristics had worse loss than NSA, even after a 1,000-step dense cold start.

Moonshot AI's **MoBA (Mixture of Block Attention, `arXiv:2502.13189`)** adds zero routing parameters. It scores each past block by inner product $\langle \mathbf{q}, \mathrm{mean\_pool}(\mathbf{K}[I_i]) \rangle$ and always includes the current causal block (like shared experts in MoE). Because it shares the exact weights of full attention, MoBA supports Step-0 sparse pre-training and on-the-fly switching to full attention. Section 3.2 tests 1.5B models on 30B tokens at 32K context. Training $90\%$ with MoBA then $10\%$ with full attention matched full attention's trailing loss without a switch spike. Switching top layers to full attention during SFT also eased sparse-gradient degradation from prompt loss masking.

In trade-off terms, NSA and MoBA select contiguous 64- to 2,048-token blocks tailored to GQA/MHA FlashAttention tiles. DSA selects individual tokens over MLA's single-slot MQA latent cache, improving KV compression and fine single-token recall. Because DSA adds an independent indexer, from-scratch runs need either a short dense prefix ($L \le k$ or $L < L^*$) or a local SWA anchor at cold start. The table below summarizes all four training routes:

| Training Route & Representative Models | When Sparsity Starts | Routing Granularity & KV Base | Cold-Start & Gradient Mechanism | Trade-Offs & Fit |
| :--- | :--- | :--- | :--- | :--- |
| **Post-Hoc CPT Migration**<br>(DeepSeek-V3.2 / GLM-5) | After a full dense long-context base | Token-level · MLA MQA single slot | Frozen main-model Stage 1 KL warm-up + Stage 2 `detach` joint training | Low-risk verification and retrofit on existing dense checkpoints, pays full dense pre-training upfront |
| **Single-Run + Short Dense Prefix**<br>(DeepSeek-V4 / $L \le k$ schedule) | Dense at 4K–16K, sparse from 64K onward | Token / 4-tok · MLA or Shared K=V | No truncation while $L \le k$ (or short dense prefix), brief LI warm-up at 64K | Aligns with short-context throughput while avoiding quadratic cost across >90% of long-context tokens |
| **Zero-Warm-up Native Sparse**<br>(DeepSeek-V4.1-Flash CSA2) | Step 0 directly at 64K | 2-tok / 1-tok · Shared K=V + layer sharing | Permanent 128-token local SWA anchors Step-0 gradients, indexer K projected from main KV | Simplest schedule, requires initial sequence length above $L^*$ and a local anchor branch |
| **Indexer-Free Native Sparse**<br>(NSA / MoBA) | Step 0 sparse (MoBA can switch dense) | Block-level (64 / 2048 tok) · GQA / MHA | NSA derives scores from compression branch end-to-end, MoBA uses parameter-free block mean keys | No KL distillation or extra indexer weights, coarser block granularity aligned to GQA/MHA tiles |

#### Four Engineering Criteria and the Training Compute Break-Even Length $L^*$

Even when a team decides to skip a full dense MLA base, four constraints govern when and how sparsity activates.

First is the **empirical parity gate**. Multi-trillion-token pre-training leaves almost no room for architectural regressions. CPT runs like V3.2 and GLM-5 must first confirm parity with dense MLA on long-context retrieval (RULER, NIAH, LongBench) and RL. Only then do teams make sparse attention the default pre-training architecture.

Second is the **training compute break-even length $L^*$**, explaining why short stages (`4K`–`8K`) still run dense FlashMLA. Using Section 4.1's 671B dimensions ($H = 128, d_h^C = 128, d_r = 64, d_v = 128, d_c = 512, H^I = 64, d^I = 128, k = 2048$), unabsorbed dense MHA has per-head inner width $d_h^C + d_r + d_v = 320$ and causal forward compute:

$$
F_{\text{Dense-MHA}}(L) = H(d_h^C + d_r + d_v) L^2 = 40{,}960\, L^2
$$

In absorbed MQA mode, DSA expands core per-head inner width to $2 d_c + d_r = 1088$ across $Lk - k^2/2$ causal pairs. Meanwhile, the FP8 Lightning Indexer performs $H^I d^I L^2 = 8{,}192\, L^2$ scoring FLOPs. Scaling FP8 by its $2\times$ peak throughput over BF16 gives BF16-equivalent DSA compute:

$$
F_{\text{DSA, BF16-eq}}(L) \approx \frac{1}{2} H^I d^I L^2 + 2 H(2 d_c + d_r)\!\left(Lk - \frac{k^2}{2}\right) = 4{,}096\, L^2 + 278{,}528\!\left(Lk - \frac{k^2}{2}\right)
$$

Solving $F_{\text{DSA, BF16-eq}}(L) = F_{\text{Dense-MHA}}(L)$ yields a BF16-equivalent break-even length of **$L^* \approx 14.0\text{K}$**. Without the $2\times$ FP8 discount, the raw FLOPs break-even sits at **$L^* \approx 15.9\text{K}$**.

Standard pre-training lengths make this crossover concrete. At $L = 4\text{K}$ and $8\text{K}$, DSA takes $1.82\text{ TFLOPs}$ and $4.36\text{ TFLOPs}$. That is **$2.65\times$** and **$1.59\times$ more** compute than dense MHA ($0.69\text{ TFLOPs}$ and $2.75\text{ TFLOPs}$). Adding Top-$k$ sorting, discrete gathers, and sparse backward accumulation makes short-context MQA sparsity slower in wall-clock time.

At $L = 16\text{K}$, compute nearly ties ($9.86$ vs. $11.00\text{ TFLOPs}$, ratio $0.90\times$), and kernel scheduling overhead absorbs most gains. Clear wall-clock savings emerge at $L = 32\text{K}$ ($1.95\times$ compute drop), widen at $64\text{K}$ ($3.23\times$), and reach $4.87\times$ at $128\text{K}$. This explains why DeepSeek-V4 stays dense across `4K → 16K` and switches at `64K`, and why DeepSeek-V4.1-Flash starts directly at `64K`.

Third is **cold-start routing and blind-head protection**. Any from-scratch run keeping an independent Lightning Indexer still requires input `detach` isolation so LM and KL gradients do not conflict on shared states. It also needs a cold-start anchor. One option is an early $L \le k$ or short dense prefix before truncation begins. Another option is a permanent local SWA or current-block branch (as in CSA2, NSA, and MoBA) that preserves local gradient flow.

Fourth is **operator and distribution continuity across sequence stages**. Unabsorbed dense MHA (FlashAttention or dense FlashMLA) at short lengths is mathematically identical to absorbed MQA sparse kernels at 64K+. See Section 1.2 and [DeepSeek MLA Inference Mechanics](/post/deepseek-mla-kv-compression-weight-absorption) for the derivation. The only distributional shift comes from Top-$k$ truncation itself. A brief indexer warm-up and matched learning-rate schedule keep switching loss spikes minimal.

## 4. Complexity, HBM Traffic Analysis, and Open-Source Kernel Stack

### 4.1 Exact Compute and HBM Traffic Comparison (128K Context, k = 2048)

The table below calculates **single-layer, single-query-token decode** compute and HBM reads, plus 128K causal prefill core FLOPs, under DeepSeek-V3.2-Exp 671B ($H = 128, d_c = 512, d_r = 64, H^I = 64, d^I = 128, L = 131{,}072, k = 2048$):

| Scheme (Single Layer, 671B Config) | Asymptotic Complexity (Full Seq) | Decode FLOPs / Token ($L=128\text{K}$) | Decode HBM Read / Token ($L=128\text{K}$) | Decode Arithmetic Intensity (BS=1) | 128K Causal Prefill FLOPs |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Standard MHA (BF16)** | $O(L^2)$ | $10.74\text{ GFLOPs}$ | $10.00\text{ GiB}$ | $\approx 1.0\text{ FLOP/B}$ | $703.7\text{ TFLOPs}$ |
| **Dense MLA (MQA FP8)** | $O(L^2)$ | $36.51\text{ GFLOPs}$ | $82.0\text{ MiB}$ | $\approx 425\text{ FLOP/B}$ | $703.7\text{ TFLOPs}$ (MHA mode) |
| **DSA: Lightning Indexer (FP8)** | $O(L^2)$ | $2.15\text{ GFLOPs}$ (FP8) | $16.5\text{ MiB}$ | $\approx 124\text{ FLOP/B}$ | $140.7\text{ TFLOPs}$ (FP8) |
| **DSA: Core Sparse MLA (FP8)** | $O(Lk)$ | $0.57\text{ GFLOPs}$ | $1.28\text{ MiB}$ | $\approx 425\text{ FLOP/B}$ | $74.8\text{ TFLOPs}$ |
| **DSA Total (Indexer + Core)** | $O(L^2)_{\text{idx}} + O(Lk)_{\text{core}}$ | **$2.72\text{ GFLOPs}$** ($\downarrow 13.4\times$) | **$17.78\text{ MiB}$** ($\downarrow 4.6\times$) | $124\text{–}425\text{ FLOP/B}$ | **$215.5\text{ TFLOPs}$** (incl. FP8) |

Two engineering facts stand out from these numbers. First, at 128K decode, the Lightning Indexer dominates DSA's remaining cost. Core sparse MLA takes only $0.57\text{ GFLOPs}$ and $1.28\text{ MiB}$ of HBM traffic ($64\times$ below Dense MLA on both), while the full-sequence indexer consumes $2.15\text{ GFLOPs}$ and $16.5\text{ MiB}$. Fusing indexer scoring and Top-$k$ selection into fast FP8/FP4 kernels therefore controls DSA's end-to-end speedup ceiling.

Second, DSA and linear attention (KDA / GDN) present complementary hardware and training trade-offs. Compare the table below with our [KDA hardware efficiency analysis](/post/kda-chunkwise-hardware-efficiency):

| Dimension | Linear Attention (e.g., KDA / GDN) | Fine-Grained Dynamic Sparse Attention (DSA) |
| :--- | :--- | :--- |
| **State representation** | Fixed-size lossy state matrix $\mathbf{S}_t \in \mathbb{R}^{d_k \times d_v}$ | Lossless compressed latent KV Cache $[\mathbf{c}_s^{KV}; \mathbf{k}_s^R]$ + indexer key $\mathbf{k}_s^I$ |
| **Decode memory traffic / step** | $O(1)$ (constant state matrix, independent of $L$) | $O(L)_{\text{idx}} + O(k)_{\text{core}}$ (linear with small constant, $132\text{ B/tok}$) |
| **Exact long-range retrieval** | Constrained by fixed state capacity, industry often mixes 3:1 with full attention | Exact recall of arbitrary past positions via Top-$k$, no layer mixing required |
| **Pre-training & retrofit cost** | Large structural gap, usually requires pre-training from scratch or heavy distillation | Supports both low-cost two-stage CPT migration from dense MLA and direct from-scratch sparse pre-training once parity is verified |

### 4.2 Upstream Open-Source Kernels and Serving Integrations

As of December 2026, four open-source repositories implement DSA indexer kernels, sparse MLA backends, and distributed scheduling.

#### `deepseek-ai/DeepGEMM`

Verified `main` (`09e7d8e7ed`, 2026-11-26) provides fused MQA Logits kernels for the Lightning Indexer. Each kernel fuses $\mathbf{q}_{t,j}^I \cdot \mathbf{k}_s^I$, ReLU, per-head $w_{t,j}^I$ scaling, and cross-head reduction. Hopper (SM90) ships `sm90_fp8_mqa_logits.cuh` for non-paged prefill and `sm90_fp8_paged_mqa_logits.cuh` for paged decode. Blackwell (SM100) adds `fp8_fp4_mqa_logits` and `fp8_fp4_paged_mqa_logits` with packed `UE8M0` scales and sparse metadata scheduling.

#### `deepseek-ai/FlashMLA`

Verified `main` (`98cea9223f`, 2026-12-02) ships token-level sparse MLA kernels `flash_mla_sparse_fwd` (prefill) and `flash_mla_with_kvcache` (decode). Both enforce `num_heads_k = 1` and accept `indices` with variable `topk_length` to skip invalid work. On 2026-09-30, FlashMLA `main` moved toward SM100 and Ascend 950 NPU with updated 528B/288B cache layouts. To run DeepSeek-V3.2's original `656 Bytes/token` format on Hopper (SM90), official guidance pins commit `ba89a3466e`.

#### `sgl-project/sglang`

Verified `main` (`9f2ac72f7e`, 2026-12-11) maintains a full DSA backend under `python/sglang/srt/layers/attention/dsa/` and `python/sglang/kernels/jit/csrc/dsa/`. Key components include `dsa_indexer.py`, prefill CUDA Graph support (`dsa_prefill_cuda_graph.py`), fused index cache writes (`fused_store_index_cache.cuh`), and `litetopk_prefill`. For ultra-long contexts, SGLang adds distributed Top-$k$ merging for Decode Context Parallelism (`dsa_dcp.py` and `dcp_fused_topk.cuh`).

#### `vllm-project/vllm`

Verified `main` (`479741e5b4`, 2026-12-11) wraps the Lightning Indexer under `vllm/model_executor/layers/sparse_attn_indexer.py` and `vllm/model_executor/kernels/attention/dsa/`. That path calls DeepGEMM's `fp8_fp4_mqa_logits` and `fp8_fp4_paged_mqa_logits`, Radix Top-$k$ (`deep_select_topk`), and fused `fused_mqa_topk.py`. Core sparse attention adapts across GPU generations via `flashattn_mla_sparse.py` and `flashinfer_mla_sparse.py` under `vllm/v1/attention/backends/mla/`.

## 5. Minimal Verifiable PyTorch Reference Implementation and Numerical Invariants

The script below implements MQA key-shared `LightningIndexer`, absorbed shared-gather `SparseMLAAttention`, and the Stage 1 / Stage 2 KL loss. It runs three built-in numerical invariant checks:

1. Check dense equivalence at $k = L$. When the selection budget equals sequence length, sparse and dense MQA-MLA outputs match.
2. Check strict causal isolation. Perturbing input hidden states at any future position $s > t$ produces zero change in scores or outputs at positions $\le t$.
3. Check Stage 2 gradient decoupling. Backpropagating $\mathcal{L}_{\mathrm{LM}}$ leaves all `indexer` parameter gradients as `None`. Backpropagating selected-set KL loss $\mathcal{L}^I$ leaves all main MLA gradients as `None` while giving `indexer` finite non-zero gradients.

To keep algorithm and gradient boundaries clear, this minimal script omits non-interleaved partial RoPE, Hadamard rotation, and blockwise FP8 quantization.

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
