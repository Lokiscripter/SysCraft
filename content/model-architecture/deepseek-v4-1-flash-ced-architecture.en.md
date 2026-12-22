---
title: "DeepSeek-V4.1-Flash CED Architecture Explained: Causal Encoder-Decoder, Asymmetric Activation, and Prefix Reuse"
subtitle: "From 20-layer Causal Encoder and 20-layer Decoder global KV projection to 8B/16B asymmetric activation, SWA Bounded Replay, and serving trade-offs"
keywords: ["CED", "KV Cache", "CSA2", "MoE", "Prefix Caching"]
summary: "Targeting long-input, multi-turn agentic workloads, DeepSeek-V4.1-Flash introduces the Causal Encoder-Decoder (CED) architecture, splitting its 40-layer backbone into a 20-layer Causal Encoder and a 20-layer Decoder to cut prefill activation to 8B while keeping decode at 16B. Drawing on arXiv:2609.19969, official configs, and DeepInfer/vLLM/SGLang source code, this article unpacks CED's causal masking, cross-layer global KV projection, SWA Bounded Replay, training/serving trade-offs, and a minimal numerical reference."
sourceUpdated: "2026-12-13"
---

In long-horizon agentic and codebase-analysis workflows, inference traffic is typically characterized by long inputs, short outputs, and multi-turn appends from tool calls. Even after the shared `K = V` backbone, CSA/HCA, and sparse indexing discussed in [DeepSeek-V4 Hybrid Attention Explained](#/post/deepseek-v4-csa-hca-hybrid-attention) compress quadratic long-context attention overhead, standard Decoder-only architectures still carry two structural costs under this workload:

1. **Uncached prefill must still run every layer**: Whenever a tool call returns code search results or terminal logs, a standard Decoder-only model pushes every new input token through every Transformer block (both attention and MoE experts), even though almost all input tokens only need to produce KV Cache entries for subsequent decoding rather than output logits.
2. **Per-layer KV dependency chains block deeper cache compression**: As long as layers in the second half of the network compute their own global KV from layer-specific evolving hidden states $H_l$, the engine cannot exit prefill early or collapse persistent cache storage down to just a few shared source layers.

DeepSeek-V4.1-Flash (arXiv:2609.19969; 552B backbone parameters + 196B Engram parameters, supporting 1M context and native multimodal inputs) addresses this directly at the backbone level with **Causal Encoder-Decoder (CED)**. It splits its 40-layer backbone evenly into a 20-layer Causal Encoder and a 20-layer Decoder, projecting the Decoder's global KV directly from the top hidden state of the Encoder. As a result, each token activates roughly **8B** parameters during prefill and **16B** parameters during decode.

Our previous post, [DeepSeek-V4 Hybrid Attention Explained](#/post/deepseek-v4-csa-hca-hybrid-attention), covered the V4 series' Shared K=V foundation, Partial RoPE with output inverse rotation, Learnable Attention Sink, grouped output projection, and V4.1-Flash's CSA2 and FP4 main KV byte budget ($890\text{ B/token}$). This article focuses on **the CED architecture itself**. Combining the `arXiv:2609.19969` paper, official `deepseek-ai/DeepSeek-V4.1-Flash` configs and reference code, and upstream `DeepInfer`, `vLLM`, and `SGLang` implementations, we break down CED's causal topology, asymmetric compute budget, interaction with CSA2/HSI/SWA Bounded Replay, training and EPD serving trade-offs, and a verifiable minimal NumPy reference.

## 1. CED Core Topology and Strict Causality

### 1.1 40-Layer Backbone Split and Official Configuration Verification

Inspecting `config.json` and `inference/config.json` in the official HuggingFace repository `deepseek-ai/DeepSeek-V4.1-Flash` gives the exact layer layout for both the language backbone and the speculative draft module:

- **40-layer language backbone (`num_hidden_layers = 40`, 0-based `0..39`)**: Hidden size $d = 5120$, query heads $n_h = 64$, head dimension $c = 512$, low-rank query dimension $d_c = 1280$, grouped output projection with `o_groups = 8` and `o_lora_rank = 1024`. Every layer includes local sliding-window attention (`sliding_window = 128`) and a DeepSeekMoE block (`n_routed_experts = 384`, `num_experts_per_tok = 6`, `n_shared_experts = 1`, `moe_intermediate_size = 2304`, routing activation `scoring_func = "sqrtsoftplus"` with `routed_scaling_factor = 1.5`, and expert SwiGLU hard clipping `swiglu_limit = 10.0`), connected via a 4-stream Single-Pass mHC residual stream (`hc_mult = 4`).
- **Causal Encoder (first 20 layers, Layers `0..19`)**: Layers `0..1` are pure local SWA (`compress_ratio = 0`). Layers `2..19` are 18 CSA2 layers at compression ratio $m = 2$, divided into 3 groups of 6 layers (`1 Full + 5 Reuse` per group), with global KV and index-key source layers at `2, 8, 14`. Both Engram conditional memory modules (`engram_layer_ids = [1, 14]`, 196B total table parameters) **sit strictly inside the Encoder**—`DeepInfer` explicitly requires Engram to live only on the producer (Encoder) side so N-gram hash lookups never need to be carried across or re-queried at the encoder-decoder compaction boundary.
- **Decoder (last 20 layers, Layers `20..39`)**: All 20 layers run CSA2 at compression ratio $m = 1$ (lossless along the sequence), split into 5 groups of 4 layers. The first group (Layers `20..23`) is `1 Full + 3 Reuse`, and the remaining 4 groups (Layers `24..39`) are `1 Reindex + 3 Reuse`. Thus Layer `20` is the Decoder's sole global KV source layer (giving full `kv_source_layer_ids = [2, 8, 14, 20]`), `index_source_layer_ids = [2, 8, 14, 20, 24, 28, 32, 36]`, and `candidate_source_layer_id = 20` produces the HSI candidate block pool (`2048` blocks × `8` positions = $16{,}384$ candidate positions).
- **What the 43 entries in `compress_ratios` mean**: The config array `compress_ratios` has 43 elements (`[0, 0, 2×18, 1×20, 0×3]`). The first 40 correspond to the language backbone, and the trailing three `0`s correspond to 3 DSpark speculative draft layers (`num_nextn_predict_layers = 3`, pure 128-window SWA, `dspark_block_size = 5`, reading attention-input hidden states from `dspark_target_layer_ids = [37, 38, 39]`).

> [!NOTE] Config Check: `DeepSeek-V4.1-Flash` vs. `DeepSeek-V4.1-Flash-1017`
> Comparing `config.json` and `inference/model.py` byte-for-byte between `deepseek-ai/DeepSeek-V4.1-Flash` and `deepseek-ai/DeepSeek-V4.1-Flash-1017` confirms identical model architecture and hyperparameters. `1017` is a minor post-training checkpoint update that improves reasoning, coding, and multimodal agent scores while shortening average output length.

### 1.2 Why the Encoder Must Maintain Strict Causal Masking

Neither classic bidirectional encoders (T5/BART) nor PrefixLM fit multi-turn agent serving:

- **Bidirectional encoders break streaming prefix reuse**: Under bidirectional attention, token $i$'s encoded state depends on every later token $j > i$. Appending a single new tool result in a multi-turn session invalidates the Encoder hidden states and KV Cache of the entire preceding prefix, forcing full recomputation from token 0.
- **PrefixLM still recomputes across turn boundaries**: PrefixLM applies bidirectional masking within the current prompt and causal masking during generation. While the first turn processes one contiguous prompt, on the second turn the prior assistant response plus the new user message become a new bidirectional prefix—changing the mask shape and invalidating the old prefix cache.

CED's core invariant is that **the Encoder enforces a strict lower-triangular causal mask everywhere**. At any position $t$, every Encoder layer's (Layers `0..19`) hidden states, compressed global KV, local SWA state, and top output $\mathbf{H}_{L/2}^{(t)}$ depend exclusively on past tokens $0 \dots t$. This yields two immediate properties:

1. **Native multi-turn prefix cache compatibility**: New tokens appended in turn $k$ simply resume encoding from the end of the cached prefix, leaving persisted Encoder and Decoder global KV mathematically valid with zero prefix recomputation.
2. **Unified autoregressive interface**: Externally, the full 40-layer network exposes the exact same causal LM interface as a standard Decoder-only model, reusing existing pre-training packing, sampling, paged KV scheduling, and multi-turn chat templates.

### 1.3 Projecting Decoder Global KV from the Top Encoder Layer: General Form vs. V4.1-Flash

Section 2.2 of `arXiv:2609.19969` first states CED in general form: given an $L/2$-layer Causal Encoder, for any Decoder layer $l > L/2$, its global KV entries $\mathbf{C}_l$ and compression gate scores $\mathbf{Z}_l$ are computed not from layer $l$'s own hidden state $\mathbf{H}_l$, but directly from the top Encoder layer's output $\mathbf{H}_{L/2}$ via per-layer projections:

$$
\mathbf{C}_l = \mathbf{H}_{L/2} \mathbf{W}_l^{KV}, \qquad \mathbf{Z}_l = \mathbf{H}_{L/2} \mathbf{W}_l^{Z}, \qquad l > \frac{L}{2}
$$

When CED is paired with CSA2 in DeepSeek-V4.1-Flash's 40-layer topology, this formulation simplifies further (paper Section 2.3.1 and official `inference/model.py` lines 655–764):

- Across all 20 Decoder layers (0-based Layers `20..39`), **only the first layer, Layer `20`, runs in CSA2 `Full` mode**; the remaining 19 layers (Layers `21..39`) are `Reindex` or `Reuse` and generate no new global KV.
- Layer `20`'s input hidden state—after `hc_pre` and `attn_norm`—is literally the top Encoder output $\mathbf{H}_{20}$ (from Layer `19`).
- Because the Decoder uses lossless compression ratio $m = 1$, Layer `20`'s `Compressor` drops the gate projection $\mathbf{W}^{Z}$ and FP32 pooling entirely, running just a linear projection plus normalization to produce the main KV latent and projecting indexer keys $\mathbf{K}_{20}^{I}$ directly from it:

$$
\tilde{\mathbf{c}}_{20} = \mathrm{RMSNorm}\!\left(\mathbf{H}_{20}\mathbf{W}_{20}^{KV}\right) \in \mathbb{R}^{N \times 512}, \qquad \mathbf{K}_{20}^{I} = \mathrm{RoPE}\!\left(\mathrm{RMSNorm}\!\left(\tilde{\mathbf{c}}_{20}\mathbf{W}_{20}^{IK}\right)\right) \in \mathbb{R}^{N \times 128}
$$

Next, $\tilde{\mathbf{c}}_{20}$ receives trailing 64-dim Partial RoPE, is quantized to scale-free FP4 (E2M1 + per-16 E4M3 scale), and is written to the shared global KV Cache, while $\mathbf{K}_{20}^{I}$ is quantized to MXFP4 and written to the shared index-key cache. All 20 Decoder layers (`20..39`) read directly from this single shared cache. Because no deeper Decoder layer projects global KV independently, V4.1-Flash does not even need to carry a cross-layer bypass tensor $\mathbf{H}_{20}$ deeper into the network (`DeepInfer` disables `yoco_shared_hidden_required` under the `share-kv` topology).

## 2. Asymmetric Execution Paths and Parameter Accounting for Prefill vs. Decode

### 2.1 Why Prefill Activates 8B While Decode Activates 16B

By cutting off global KV dependencies at the top Encoder hidden state $\mathbf{H}_{20}$, CED creates two structurally distinct computation graphs across inference phases:

![DeepSeek-V4.1-Flash CED topology and asymmetric execution paths for Prefill and Decode](./assets/deepseek-v4-1-flash-ced-asymmetric-flow.svg)

1. **Prefill phase (all input tokens run only the first 20 layers, $\approx 8\text{B}$/token)**:
   - Given an uncached input sequence of length $N$, all $N$ tokens traverse the 20-layer Causal Encoder (Layers `0..19`), writing the Encoder's 3 source layers' ($2, 8, 14$) $m = 2$ global KV, index keys, and 20-layer Encoder SWA states to produce $\mathbf{H}_{20} \in \mathbb{R}^{N \times 4 \times 5120}$.
   - At the Encoder-Decoder boundary, Layer `20` runs its lightweight global KV and index-key projection over **all $N$ rows** of $\mathbf{H}_{20}$ and writes the shared cache (`write_batch_kv` in `vLLM`, `write_tail_source_kv` in `SGLang`).
   - Entering the Decoder body (query projections, sparse attention, grouped output projections, and 20 MoE layers across Layers `20..39`), the first $N - n_{\mathrm{win}}$ prompt tokens produce neither new global KV nor first-step output logits, so they are **pruned from the Decoder graph**. Only the trailing $n_{\mathrm{win}} = 128$ tokens (ending at the last prompt token) are compacted into Layers `20..39` to rebuild Decoder local SWA states and sample the first output token.
   - With $L = 40$ total layers and $N \gg n_{\mathrm{win}}$, prefill backbone compute drops from Decoder-only's $\mathcal{O}(NL)$ to:
     $$
     \mathcal{O}\!\left(N \cdot \frac{L}{2} + n_{\mathrm{win}} \cdot \frac{L}{2}\right) \approx \mathcal{O}\!\left(\frac{NL}{2}\right)
     $$
2. **Decode phase (each generated token runs all 40 layers, $\approx 16\text{B}$/token)**:
   - Each newly generated token $x_t$ must **traverse the full stack from Layer `0` through Layer `39`**: first passing through the 20-layer Causal Encoder to update Encoder KV/SWA caches and compute $\mathbf{H}_{20}^{(t)}$, then appending Decoder global KV $\mathbf{C}_{20}^{(t)}$ and index key $\mathbf{K}_{20}^{I,(t)}$ at Layer `20`, and finally running all 20 Decoder layers plus the LM head to sample $x_{t+1}$.
   - Every decode token therefore activates attention and routed MoE experts across all 40 layers.

### 2.2 Exact Parameter and Compute Accounting from Official Config

Using the dimensions in `deepseek-ai/DeepSeek-V4.1-Flash/config.json`, we can compute static and per-token active parameters precisely (counting bias-free linear weights: each SwiGLU expert has $3 \times 5120 \times 2304 = 35.39\text{M}$ params; each MoE layer has 384 routed experts + 1 shared expert + router totaling $13.63\text{B}$, with `6 + 1` active experts at $\approx 249.7\text{M}$/token; each attention layer's `wq_a`/`wq_b`/`wkv`/`wo_a`/`wo_b` plus Single-Pass mHC projections total $\approx 129.0\text{M}$):

| Module Scope | Layers | Total Params | Active Params / Token | Prefill Scope | Decode Scope |
| :--- | :---: | :---: | :---: | :--- | :--- |
| Token Embedding (`embed`) | — | $0.66\text{B}$ | $0.66\text{B}$ | All $N$ tokens | Single step |
| Causal Encoder (Layers `0..19`) | 20 | $275.1\text{B}$ | $7.58\text{B}$ | **All $N$ tokens** | Every step |
| Layer `20` Global KV + Index-Key Proj | Boundary | $2.69\text{M}$ | $2.69\text{M}$ | **All $N$ tokens** | Every step |
| Decoder Body (Layers `20..39`) | 20 | $275.1\text{B}$ | $7.58\text{B}$ | **Trailing $n_{\mathrm{win}}$ (128) tokens only** | Every step |
| Output Head (`lm_head`) | — | $0.66\text{B}$ | $0.66\text{B}$ | Last prompt token only | Every step |
| **Backbone Total** | **40** | **$551.6\text{B}$ (paper: 552B)** | **Prefill $\approx 8\text{B}$ / Decode $\approx 16\text{B}$** | Active $7.58\text{B}$ ($8.24\text{B}$ w/ embed) | Active $15.15\text{B}$ ($16.48\text{B}$ w/ embed & head) |
| Extension: Engram Tables (Layers `1, 14`) | 2 | $196.6\text{B}$ | Sparse N-gram lookup | Encoder side only | Encoder side only |

Looking at compute share, Layer `20`'s full-sequence projection ($\mathbf{W}_{20}^{KV} \in \mathbb{R}^{5120 \times 512}$ and $\mathbf{W}_{20}^{IK} \in \mathbb{R}^{512 \times 128}$) totals only **$2.69\text{M}$ parameters** and $5.37\text{ MFLOPs}$ per token—just **$0.036\%$** of the 20-layer Decoder's active compute ($\approx 15.15\text{ GFLOPs}$/token). Producing lossless full-sequence global KV at the boundary is essentially free, so long-input prefill compute drops almost cleanly in half.

## 3. Coupling CED with CSA2, HSI, and SWA Bounded Replay

### 3.1 Tension Between Global KV Cutoff and Local SWA Depth

Unlike earlier YOCO (arXiv:2405.05254), whose Cross-Decoder contains pure cross-attention with no per-layer local state, DeepSeek-V4.1-Flash retains **per-layer local Sliding Window Attention (SWA, $n_{\mathrm{win}} = 128$)** inside its Decoder—meaning each layer in `20..39` still computes its local SWA KV from its own evolving hidden state $\mathbf{H}_l$, not from $\mathbf{H}_{20}$.

That design improves local nonlinear depth and lexical modeling on the Decoder side, but introduces a direct engineering conflict: **can the Decoder really skip the first $N - n_{\mathrm{win}}$ prompt tokens during prefill?**

Because layer $l$'s SWA output at position $t$ depends on layer $l - 1$'s hidden states over $[t - n_{\mathrm{win}} + 1,\, t]$, the local receptive field expands backward by $n_{\mathrm{win}}$ per layer. Reconstructing exact SWA KV states across all 20 Decoder layers at the end of prefill would require recomputing the last $(L/2) \times n_{\mathrm{win}} = 20 \times 128 = 2{,}560$ prompt tokens. In multi-turn tool-use workflows where each appended turn is only a few hundred to a couple thousand tokens, running 2,560 tokens through all 20 Decoder layers every turn would eat up much of CED's prefill savings.

### 3.2 Two-Sided SWA Bounded Replay and Cache Decoupling

Citing PowerAttention (arXiv:2503.03588)—which observed empirically that the effective receptive field of stacked SWA layers is far narrower than the theoretical bound $(L/2) \cdot n_{\mathrm{win}}$—Sections 2.2 and 3.2.2 of `arXiv:2609.19969` introduce **SWA Bounded Replay**. Both the Encoder and Decoder apply one uniform approximate recovery rule: replay only the trailing $n_{\mathrm{win}} = 128$ tokens and clamp the SWA causal window to the start of the replay segment.

For a replay segment starting at position $s$, query position $i \ge s$ attends only to local keys in:

$$
\mathcal{W}_{\mathrm{replay}}(i;\, s) = \left[\max(s,\, i - n_{\mathrm{win}} + 1),\; i\right]
$$

![Two-sided SWA Bounded Replay and EPD-disaggregated cache lifecycle](./assets/deepseek-v4-1-flash-ced-replay-and-epd.svg)

This single truncation rule solves a separate bottleneck on each side of the system:

1. **Decoder SWA Bounded Replay (runs on every prefill to halve prefill compute)**:
   - After the Encoder processes all uncached tokens and Layer `20` writes global KV, the Decoder extracts only the final $n_{\mathrm{win}} = 128$ prompt tokens (production engines like `DeepInfer` keep 6–12 extra tokens as rollback margin for speculative decoding, defaulting to `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS = 140`) and executes Layers `20..39` under the truncated mask above.
   - Rebuilt Decoder SWA KV is kept only for the immediately following decode phase and is **never written to prefix cache (neither SSD nor host DRAM)**. Multi-turn requests therefore incur zero Decoder SWA persistence overhead and never pay the 2,560-token exact replay cost.
2. **Encoder SWA Bounded Replay (DRAM-miss fallback that shrinks SSD cache to 1/8)**:
   - Even in DeepSeek-V4, storing just two uncompressed SWA KV checkpoints (prefix tail and output tail) still consumed nearly half of persistent SSD cache capacity, while SWA's reuse lifetime (minutes within active sessions) clashed sharply with global KV's 72+ hour long-tail reuse.
   - V4.1-Flash removes SWA KV from SSD entirely. The 3FS distributed SSD cluster stores only global KV for the 4 source layers (`2, 8, 14, 20`, totaling $890\text{ B/token}$, about $1/4$ of V4-Flash's $3{,}514\text{ B/token}$). Encoder SWA state across Layers `0..19` (`state_size_to_disk` = $20 \times 134 \times 528\text{ B} = 1{,}415{,}040\text{ B} \approx 1.42\text{ MB/seq}$, where 134 covers 128 window slots + 6 slots for 128-boundary alignment and 528 B is the MXFP8 SWA layout) moves into a short-TTL pool occupying 10% of host DRAM per inference node.
   - When a request hits global KV on 3FS but misses expired Encoder SWA in host DRAM, the engine concatenates the last $n_{\mathrm{win}} = 128$ tokens of the matched prefix with the new suffix and runs them through the Encoder: the replay segment rebuilds Encoder SWA **without recomputing or overwriting cached global KV**. Combining zero SSD SWA persistence with $4\times$ smaller global KV reduces total persisted cache footprint to roughly **$1/8$** that of V4-Flash.

### 3.3 Co-Design of CSA2 and HSI Under CED

Across the 40-layer stack, CED, CSA2, and HSI reinforce each other around the same constraints:

- **$m = 2$ in the Encoder, $m = 1$ in the Decoder**: The Encoder has 3 global KV source layers (`2, 8, 14`), so $m = 2$ sequence compression cuts Encoder global KV in half ($3 \times 356 / 2 = 534\text{ B/tok}$). Because CED already collapses all 20 Decoder layers onto a single source layer (`20`), the Decoder needs no sequence compression at all—retaining lossless $m = 1$ global KV ($356\text{ B/tok}$) holds total global KV at $890\text{ B/tok}$ while avoiding deep semantic compression loss.
- **HSI deployed on the Decoder side only**: The Encoder runs a `Full` index only once every 6 layers and needs no hierarchical filter. The Decoder has 4 `Reindex` layers (`24, 28, 32, 36`) sharing Layer `20`'s index keys; `candidate_source_layer_id = 20` max-pools its full-range scores in 8-position blocks to pick Top-2,048 blocks ($16{,}384$ constant candidate positions), lowering the 4 downstream `Reindex` layers from $\mathcal{O}(L)$ to $\mathcal{O}(1)$. Paper Figure 2 shows that scaling context $256\times$ from 4K to 1M increases V4.1-Flash single-step decode FLOPs by only about $25\%$.

## 4. Training Pipeline, Empirical Results, and Architectural Trade-Offs

### 4.1 Pre-Training Flow, Cross-Pipeline Sharing, and Post-Training Adaptation

CED's asymmetric prefill execution during inference does not mean training skips the Decoder:

- **Full autoregressive pre-training and gradient convergence**: DeepSeek-V4.1-Flash pre-trains on 45T multimodal tokens (fixed batch size 100.6M tokens, sample-level attention masking, starting directly in sparse mode at 64K without dense warm-up and extending to 1M at 34T tokens). In pre-training forward and backward passes, every token runs through all 40 layers (Encoder + Decoder) for next-token prediction; during backpropagation, global-attention gradients from all 20 Decoder layers converge through Layer `20`'s $\mathbf{W}_{20}^{KV}$ and $\mathbf{W}_{20}^{IK}$ back into the top Encoder hidden state $\mathbf{H}_{20}$.
- **Cross-pipeline-stage shared-state runtime**: Under large-scale pipeline parallelism (PP), source layers and consumer layers sharing global KV or indices frequently reside on different PP stages (e.g., 6-layer Encoder groups and 20 Decoder layers sharing Layer `20`). Paper Section 3.1.2 introduces three runtime mechanisms: **Shadow Indexer** (placing executable indexer replicas on consumer stages while keeping logical parameters and gradient aggregation on the source stage), **Pipeline Payload Extension** (piggybacking CP-sharded KV and index states onto existing P2P transfers), and **Micro-batch Shared-State Lifecycle Management** (tracking concurrent micro-batches and freeing shared buffers as soon as the final consumer stage finishes backward).
- **Train-inference aligned post-training**: Both HSI's 16K candidate pool and SWA Bounded Replay's window truncation introduce slight distribution shifts relative to full exact attention. During post-training (standard SFT → asynchronous RL → full-vocabulary multi-teacher on-policy distillation from 40+ heterogeneous teachers), DeepSeek-V4.1-Flash explicitly enables **train-aware HSI** and **Decoder SWA Bounded Replay simulation**, letting model weights adapt to the truncated local state distribution.

### 4.2 Empirical Results and Inherent Boundaries

Checking Table 1 (unified internal base evaluations) and Table 3 (Max reasoning mode) in `arXiv:2609.19969`, V4.1-Flash approaches V4-Pro on base metrics and surpasses prior generations on agentic benchmarks despite lower prefill activation and drastically smaller persistent cache:

| Evaluation / Benchmark | DeepSeek-V4-Flash | DeepSeek-V4-Pro | DeepSeek-V4.1-Flash |
| :--- | :---: | :---: | :---: |
| Backbone Params / Active Params | 284B / 13B | 1.6T / 49B | **552B / 8B (P) · 16B (D)** |
| Global KV (HBM) / Persisted vs. V4-Flash | $3{,}514\text{ B/tok}$ / $1\times$ | $5{,}031\text{ B/tok}$ / — | **$890\text{ B/tok}$ / $\approx 1/8\times$** |
| **Base** · MMLU-Pro (5-shot EM) | 68.3 | 73.5 | **74.1** |
| **Base** · HumanEval (0-shot Pass@1) | 69.5 | 76.8 | **79.4** |
| **Base** · GSM8K (8-shot EM) | 90.8 | 92.6 | **93.0** |
| **Base** · LongBench-V2 (1-shot EM) | 44.7 | **51.5** | 45.2 |
| **Instruct** · Codeforces Rating | 3289 | 3348 | **3471** |
| **Instruct** · DeepSWE v1.1 (Resolved) | 54.4 | 62.7 | **74.2** (1017: `77.0`) |
| **Instruct** · Terminal-Bench 2.1 (Pass@1) | 82.7 | 87.9 | **90.6** |

At the same time, it is worth noting three objective boundaries of both the published evidence and the CED architecture:

1. **No isolated CED ablation table in the paper**: While `arXiv:2609.19969` states in prose that CED and SWA Bounded Replay introduce "negligible quality degradation," it does not publish a parameter- and data-matched ablation comparing CED vs. Decoder-only or Bounded Replay vs. exact 2,560-token replay. The end-to-end gains above also reflect 45T tokens of stronger multimodal pre-training data, Engram, and scaled RL synthesis environments.
2. **Diluted gains on decode-dominated workloads**: CED's 8B activation savings occur during prefill. On long chain-of-thought requests (short prompt followed by tens of thousands of decode tokens), total compute is dominated by 16B-active decoding, narrowing CED's compute discount relative to a matched 16B Decoder-only model—there, cost savings come primarily from FP4 global KV compression, HSI, and DSpark speculative decoding.
3. **Mid-history edits and approximate-recovery edge cases**: In append-only multi-turn conversations, every assistant token generated during decode already ran all 40 layers, so its Encoder and Decoder global KV are naturally cached for the next turn. If an external agent framework truncates, summarizes, or edits earlier history, everything after the edit point must still be re-prefilled through the Encoder. Section 6 of the paper also notes that CSA2 retrieval misses and SWA Bounded Replay approximation errors at extreme context lengths and cache-recovery boundaries remain active stress-testing frontiers.

## 5. Serving System Integration and Upstream Open-Source Verification

### 5.1 EPD Disaggregation, Parallelism, and Prefill Weight Boundaries

Reviewing the deployment Q&A (`doc/inference_deployment_qa.md`) in DeepSeek's open-source inference engine `deepseek-ai/DeepInfer`, CED reshapes production serving topology in three concrete ways:

- **Three-stage EPD (Vision Encoder–Prefill–Decode) disaggregation**: Vision Encoder nodes (E) run on single GPUs. Prefill nodes (P) run on standard 8-GPU servers using small parallelism groups **`EP2–8 / DP2–8`** (large prefill batch sizes benefit from small EP to minimize NVLink traffic and improve expert load balance, measuring `moe_lb` of `1.045–1.074`). Decode nodes (D) run on 64–128 GPU supernodes with **`EP64–128 / DP64–128` (Wide-EP)** to shrink per-step MoE weight HBM loads. Production P:D GPU ratio sits near **1:1**, and because global KV is only $890\text{ B/tok}$, cross-datacenter P-to-D interconnect bandwidth stays around 400 Gbps per 8 GPUs.
- **Two-tier storage eliminates prefix-affinity vs. load-balancing conflicts**: Main block KV (global KV + index keys) lives on an independent 3FS distributed SSD cluster (10+2 erasure coding, ~100 PiB scale, 72-hour TTL for agent traffic and 7-day TTL for chat), allowing any P node to hit any prefix without sticky routing. Encoder SWA state across Layers `0..19` stays in the originating host's DRAM (10% memory pool, short TTL), fetched over a 400G VLAN on cross-node hits or automatically falling back to 128-token Encoder SWA Bounded Replay on misses.
- **Do Prefill nodes load only the 20 Encoder layers?** This is a common misconception. In `DeepInfer`, `vLLM`, and `SGLang`, **production Prefill nodes still load all 40 layers**. After Layer `20` writes full-sequence global KV, the Prefill node runs Layers `20..39` locally on the trailing $n_{\mathrm{win}}$ (128 or 140) tokens to execute Decoder SWA Bounded Replay and sample the first token, then ships both global KV and SWA states to the Decode node. Shipping the last 128 tokens' $\mathbf{H}_{20}$ states to Decode nodes instead would allow 20-layer Prefill nodes in theory, but injecting 128-token prefill bursts into latency-sensitive Wide-EP Decode batches hurts both TBT and TTFT.

### 5.2 Upstream Open-Source Framework Verification (2026-12-13)

Auditing upstream repositories as of December 13, 2026 summarizes production support for DeepSeek-V4.1-Flash CED and Decoder SWA Bounded Replay:

| Repository & Verified Commit | Key Paths / Modules | CED & Bounded Replay Status |
| :--- | :--- | :--- |
| **`deepseek-ai/DeepSeek-V4.1-Flash`** (`314113f8`) | `inference/model.py`, `config.json` | Complete reference implementation with three-mode CSA2, HSI 16K candidate pool, FP4 main KV, Single-Pass mHC, Engram, and DSpark; runs all 40 layers directly without prefill tail truncation |
| **`deepseek-ai/DeepInfer`** (`main` @ `5393484725`) | `input_metadata/yoco.py`, `models/v4_modules/yoco.py`, `examples/yoco/` | Official production engine; enables CED truncation via `n_prefill_layer < num_hidden_layers`, supports both `mask` and `compact` modes, defaults to `KEEP_TOKENS = 140` (128 window + rollback margin), handles "compact then zigzag CP" redistribution for CP > 1, and includes L1/L2 equivalence checks |
| **`vllm-project/vllm`** (`main` @ `267e91ff61`) | `vllm/models/deepseek_v41/decoder_replay_layers.py`, `nvidia/pipeline.py`, `transformers_utils/configs/deepseek_v41.py` | Native V4.1-Flash support; `DecoderReplayLayers` runs `write_batch_kv` on the full batch for Layer `20` global KV, then switches to a dedicated `ReplayBatch` (with standalone CUDA Graphs in `decoder_replay_cudagraph.py`) to run Decoder layers on the tail window only; `PipelineRelay` handles cross-PP-stage KV/TopK/candidate relays |
| **`sgl-project/sglang`** (`main` @ `4a2dd7dff5`) | `srt/models/deepseek_v4_replay_tail.py`, `deepseek_common/decoder_swa_bounded_replay.py`, `srt/configs/deepseek_v41.py` | Native V4.1-Flash support; writes source-layer global KV via `bcg_deepseek_v4_write_tail_source_kv` inside chunkable prefill CUDA Graphs, switches to `late_layer_tail` row-bucketed graphs for the Decoder tail window, and syncs tail row counts across ranks under DP attention |
| **`huggingface/transformers`** (`main` @ `70d0fc7446`) | `src/transformers/models/deepseek_v4/` | Mainline only contains `deepseek_v4` (`compress_ratios` accepts only `0/4/128`) and **has not yet merged native `deepseek_v41` / `DeepseekV41ForCausalLM` modeling code**; both vLLM and SGLang therefore bundle custom flattened `DeepseekV41Config` adapters |

## 6. Comparison with Prior Cross-Layer KV and Encoder-Decoder Architectures

The diagram and table below compare DeepSeek-V4.1-Flash CED side-by-side against standard Encoder-Decoder (T5/BART), PrefixLM, CLA (arXiv:2405.12981), and YOCO (arXiv:2405.05254):

![Architectural topology comparison of standard Encoder-Decoder, CLA, YOCO, and DeepSeek-V4.1-Flash CED](./assets/deepseek-v4-1-flash-ced-vs-prior-arch.svg)

| Dimension | Standard Enc-Dec (T5 / BART) | PrefixLM | CLA (arXiv:2405.12981) | YOCO (arXiv:2405.05254) | DeepSeek-V4.1-Flash CED |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Encoder / first-half mask | Bidirectional full attention | Bidirectional prefix, causal gen | Fully causal | Fully causal (RetNet / SWA) | Fully causal (SWA + CSA2 $m=2$) |
| Multi-turn prefix cache reuse | Unsupported (append invalidates all) | Invalidated at turn boundary | Native support | Native support | Native support (w/ long-TTL 3FS SSD) |
| Cross-layer KV sharing | Decoder cross-attn reads encoder top; self-attn per layer | Per layer | Local groups of 2–3 adjacent layers | All second-half layers share one global KV | Encoder: 6-layer groups (3 sources); Decoder: all 20 layers share L20 |
| Prefill early exit / skip | Encoder only (inputs skip decoder) | Must run all $L$ layers | Must run all $L$ layers (KV chain reaches top) | Strict early exit (no decoder local state) | Full Encoder + L20 global KV write + Decoder tail-128 replay |
| Decoder local state depth | Per-layer causal self-attention | Per-layer causal self-attention | Per-layer Q, group-shared KV | No SWA / no local state in second half | Per-layer SWA ($n_{\mathrm{win}} = 128$), recovered via Bounded Replay |
| Sparse retrieval & long context | Dense $\mathcal{O}(N^2)$ | Dense $\mathcal{O}(N^2)$ | Dense (saves memory, not prefill FLOPs) | Linear self-decoder + dense cross-attn | Enc CSA2 ($m=2$) + Dec CSA2 ($m=1$) + HSI 16K pool + FP4 main KV |

The comparison pinpoints two concrete advances CED makes over YOCO. First, the Encoder is no longer restricted to $\mathcal{O}(1)$-state linear or pure sliding-window layers; adding sparse global CSA2 ($m=2$) and Engram strengthens long-range representations in the first half. Second, the Decoder preserves per-layer local SWA for deeper generative modeling, then uses SWA Bounded Replay to collapse Decoder prefill from the exact $2{,}560$-token horizon down to a constant $128$ tokens—reclaiming nearly half of prefill compute without noticeable quality loss.

## 7. Minimal Verifiable NumPy Reference Implementation and Numerical Invariants

The standalone NumPy script below implements a miniature DeepSeek-V4.1-Flash CED (2-layer Causal Encoder: L0 pure SWA + L1 CSA2 `Full` $m=2$; 2-layer Decoder: L2 CSA2 `Full` $m=1$ with HSI block candidate pool + L3 CSA2 `Reindex`, local window $n_{\mathrm{win}} = 4$). It explicitly demonstrates CED prefill skipping, full-stack decoding, and multi-turn two-sided SWA Bounded Replay, verifying five numerical invariants:

1. **Strict causal isolation**: Perturbing future tokens `[cut+1:]` produces exactly `0.0` change in prefix top Encoder hidden states $\mathbf{H}_{L/2}$, Layer `20` Decoder global KV, and Decoder outputs.
2. **Exact equivalence between full-sequence forward and Prefill + incremental Decode**: Without replay truncation, prefill followed by token-by-token decode matches full-sequence forward within max absolute error $< 10^{-5}$.
3. **Exact Decoder replay horizon**: Setting `dec_replay_window = n_dec * window_size` (the exact cross-layer SWA dependency bound) lets the Decoder skip early prefix tokens while matching full-sequence forward within $< 10^{-5}$ on the last prompt token and all subsequent decode steps.
4. **Decoder SWA Bounded Replay properties**: Setting `dec_replay_window = window_size` runs the Decoder on only the trailing `window_size` tokens during prefill (skipping $75\%$ of prompt tokens), while the shared global KV written for all $N$ prompt tokens stays **bitwise identical** (`0.0` max diff) to full forward.
5. **Multi-turn prefix reuse and Encoder SWA Bounded Replay**: Turn 2 hitting Turn 1's cached prefix matches a from-scratch bounded-replay run within $< 10^{-5}$ at the final token; simulating host DRAM Encoder SWA eviction triggers Encoder SWA Bounded Replay that restores SWA while leaving cached prefix global KV bitwise untouched.

```python title="deepseek_v41_ced_reference.py"
from typing import List, Optional, Tuple

import numpy as np


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x_f32 = x.astype(np.float32)
    inv = 1.0 / np.sqrt(np.mean(x_f32 * x_f32, axis=-1, keepdims=True) + eps)
    return x_f32 * inv * weight.astype(np.float32)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    safe_m = np.where(np.isfinite(m), m, 0.0)
    e = np.where(np.isfinite(x), np.exp(x - safe_m), 0.0)
    d = np.sum(e, axis=axis, keepdims=True)
    return np.where(d > 0.0, e / np.maximum(d, 1e-30), 0.0)


def rope_tables(positions: np.ndarray, rope_dim: int, theta: float) -> Tuple[np.ndarray, np.ndarray]:
    inv_freq = 1.0 / (theta ** (np.arange(0, rope_dim, 2, dtype=np.float32) / rope_dim))
    ang = positions.astype(np.float32)[..., None] * inv_freq
    return np.cos(ang), np.sin(ang)


def apply_partial_rope(
    x: np.ndarray, cos: np.ndarray, sin: np.ndarray, inverse: bool = False
) -> np.ndarray:
    rd = cos.shape[-1] * 2
    head, tail = x[..., :-rd], x[..., -rd:]
    even, odd = tail[..., 0::2], tail[..., 1::2]
    s = -sin if inverse else sin
    out_tail = np.empty_like(tail)
    out_tail[..., 0::2] = even * cos - odd * s
    out_tail[..., 1::2] = even * s + odd * cos
    return np.concatenate([head, out_tail], axis=-1)


def select_hsi_candidates(
    scores: np.ndarray, vis_lens: np.ndarray, topk_blocks: int, block_size: int
) -> np.ndarray:
    """Blockwise max-pooling candidate filter matching DeepSeek-V4.1-Flash HSI."""
    width = scores.shape[-1]
    pad = (-width) % block_size
    padded = np.pad(scores, ((0, 0), (0, pad)), constant_values=-np.inf) if pad else scores
    blk_scores = padded.reshape(scores.shape[0], -1, block_size).max(axis=-1)
    n_blk = blk_scores.shape[-1]
    last_blk = np.maximum((vis_lens - 1) // block_size, 0)
    for t in range(scores.shape[0]):
        if vis_lens[t] > 0:
            blk_scores[t, last_blk[t]] = np.inf
    keep = np.zeros((scores.shape[0], n_blk), dtype=bool)
    k = min(topk_blocks, n_blk)
    for t in range(scores.shape[0]):
        order = np.argsort(-blk_scores[t], kind="stable")[:k]
        valid = blk_scores[t, order] > -np.inf
        keep[t, order[valid]] = True
    return np.repeat(keep, block_size, axis=-1)[:, :width]


class CSA2Layer:
    """Minimal Shared-K=V CSA2 block supporting SWA, Full(m=2/1), Reindex, and Reuse."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim: int,
        rope_dim: int,
        window_size: int,
        compress_ratio: int,
        is_kv_source: bool,
        is_index_source: bool,
        is_cand_source: bool = False,
        uses_cand: bool = False,
        idx_heads: int = 4,
        idx_dim: int = 16,
        idx_topk: int = 4,
        cand_blocks: int = 2,
        cand_block_size: int = 4,
        seed: int = 0,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.rope_dim = rope_dim
        self.window_size = window_size
        self.ratio = compress_ratio
        self.is_kv_source = is_kv_source
        self.is_index_source = is_index_source
        self.is_cand_source = is_cand_source
        self.uses_cand = uses_cand
        self.idx_heads = idx_heads
        self.idx_dim = idx_dim
        self.idx_topk = idx_topk
        self.cand_blocks = cand_blocks
        self.cand_block_size = cand_block_size
        self.scale = head_dim ** -0.5
        self.rope_theta = 160000.0 if compress_ratio > 0 else 10000.0

        s = d_model ** -0.5
        self.in_norm_w = np.ones((d_model,), dtype=np.float32)
        self.ffn_norm_w = np.ones((d_model,), dtype=np.float32)
        self.wq = rng.normal(0.0, s, (d_model, n_heads * head_dim)).astype(np.float32)
        self.wkv_swa = rng.normal(0.0, s, (d_model, head_dim)).astype(np.float32)
        self.kv_swa_norm_w = np.ones((head_dim,), dtype=np.float32)
        self.wo = rng.normal(0.0, (n_heads * head_dim) ** -0.5, (n_heads * head_dim, d_model)).astype(np.float32)
        self.attn_sink = rng.normal(-0.5, 0.1, (n_heads,)).astype(np.float32)

        self.w_up = rng.normal(0.0, s, (d_model, d_model * 2)).astype(np.float32)
        self.w_down = rng.normal(0.0, (d_model * 2) ** -0.5, (d_model * 2, d_model)).astype(np.float32)

        if is_kv_source:
            self.wkv_comp = rng.normal(0.0, s, (d_model, head_dim)).astype(np.float32)
            self.comp_norm_w = np.ones((head_dim,), dtype=np.float32)
            self.wgate_comp = (
                rng.normal(0.0, s, (d_model, head_dim)).astype(np.float32) if compress_ratio > 1 else None
            )
            self.wk_idx = rng.normal(0.0, head_dim ** -0.5, (head_dim, idx_dim)).astype(np.float32)
            self.k_idx_norm_w = np.ones((idx_dim,), dtype=np.float32)
        if is_index_source:
            self.wq_idx = rng.normal(0.0, s, (d_model, idx_heads * idx_dim)).astype(np.float32)
            self.wi_w = rng.normal(0.0, s, (d_model, idx_heads)).astype(np.float32)

    def project_global_kv(
        self, h_raw: np.ndarray, positions: np.ndarray, comp_tail: Optional[dict]
    ) -> Tuple[np.ndarray, np.ndarray, Optional[dict]]:
        """Project global KV and indexer K from h_raw (ratio=1 uses plain linear + RMSNorm)."""
        x = rms_norm(h_raw, self.in_norm_w)
        r = self.ratio
        if r == 1:
            latent = rms_norm(x @ self.wkv_comp, self.comp_norm_w)
            starts = positions
            new_tail = None
        else:
            kv = x @ self.wkv_comp
            gate = x @ self.wgate_comp
            if comp_tail is not None and comp_tail["kv"].shape[0] > 0:
                kv = np.concatenate([comp_tail["kv"], kv], axis=0)
                gate = np.concatenate([comp_tail["gate"], gate], axis=0)
                pos_all = np.concatenate([comp_tail["pos"], positions], axis=0)
            else:
                pos_all = positions
            n_blk = kv.shape[0] // r
            cut = n_blk * r
            if n_blk > 0:
                kv_b = kv[:cut].reshape(n_blk, r, self.head_dim)
                g_b = gate[:cut].reshape(n_blk, r, self.head_dim)
                pooled = np.sum(softmax(g_b, axis=1) * kv_b, axis=1)
                latent = rms_norm(pooled, self.comp_norm_w)
                starts = pos_all[:cut:r]
            else:
                latent = np.zeros((0, self.head_dim), dtype=np.float32)
                starts = np.zeros((0,), dtype=np.int64)
            new_tail = {"kv": kv[cut:], "gate": gate[cut:], "pos": pos_all[cut:]}

        if latent.shape[0] == 0:
            return (
                np.zeros((0, self.head_dim), dtype=np.float32),
                np.zeros((0, self.idx_dim), dtype=np.float32),
                new_tail,
            )
        cos_k, sin_k = rope_tables(starts, self.rope_dim, self.rope_theta)
        idx_k = rms_norm(latent @ self.wk_idx, self.k_idx_norm_w)
        idx_k = apply_partial_rope(idx_k, cos_k, sin_k, inverse=False)
        main_kv = apply_partial_rope(latent, cos_k, sin_k, inverse=False)
        return main_kv, idx_k, new_tail

    def forward(
        self,
        h: np.ndarray,
        positions: np.ndarray,
        swa_cache: Optional[np.ndarray],
        swa_pos: Optional[np.ndarray],
        shared: dict,
        swa_min_pos: int = 0,
        write_global_kv: bool = True,
        comp_tail: Optional[dict] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[dict]]:
        """Run one block on tokens at `positions`; `swa_min_pos` enforces Bounded Replay truncation."""
        x = rms_norm(h, self.in_norm_w)
        n_q = x.shape[0]
        cos_q, sin_q = rope_tables(positions, self.rope_dim, self.rope_theta)

        q = (x @ self.wq).reshape(n_q, self.n_heads, self.head_dim)
        q = apply_partial_rope(q, cos_q[:, None, :], sin_q[:, None, :], inverse=False)

        kv_new = rms_norm(x @ self.wkv_swa, self.kv_swa_norm_w)
        kv_new = apply_partial_rope(kv_new, cos_q, sin_q, inverse=False)
        if swa_cache is not None and swa_cache.shape[0] > 0:
            kv_swa_all = np.concatenate([swa_cache, kv_new], axis=0)
            pos_swa_all = np.concatenate([swa_pos, positions], axis=0)
        else:
            kv_swa_all, pos_swa_all = kv_new, positions

        lo = np.maximum(swa_min_pos, positions - self.window_size + 1)[:, None]
        swa_valid = (pos_swa_all[None, :] <= positions[:, None]) & (pos_swa_all[None, :] >= lo)

        new_tail = comp_tail
        if self.ratio > 0:
            if self.is_kv_source and write_global_kv:
                new_kv, new_ik, new_tail = self.project_global_kv(h, positions, comp_tail)
                if shared["global_kv"] is None:
                    shared["global_kv"] = new_kv
                    shared["index_k"] = new_ik
                elif new_kv.shape[0] > 0:
                    shared["global_kv"] = np.concatenate([shared["global_kv"], new_kv], axis=0)
                    shared["index_k"] = np.concatenate([shared["index_k"], new_ik], axis=0)

            g_kv, g_ik = shared["global_kv"], shared["index_k"]
            n_g = g_kv.shape[0]
            vis_lens = (positions + 1) // self.ratio
            g_causal = np.arange(n_g)[None, :] < vis_lens[:, None]

            if self.is_index_source:
                qi = (x @ self.wq_idx).reshape(n_q, self.idx_heads, self.idx_dim)
                qi = apply_partial_rope(qi, cos_q[:, None, :], sin_q[:, None, :], inverse=False)
                wi = (x @ self.wi_w) * (self.idx_dim ** -0.5) * (self.idx_heads ** -0.5)
                raw = np.einsum("thd,sd->ths", qi, g_ik)
                idx_s = np.sum(np.maximum(raw, 0.0) * wi[:, :, None], axis=1)
                idx_s = np.where(g_causal, idx_s, -np.inf)

                if self.is_cand_source and n_g > 0:
                    shared["cand_mask"] = select_hsi_candidates(
                        idx_s, vis_lens, self.cand_blocks, self.cand_block_size
                    )
                elif self.uses_cand and shared.get("cand_mask") is not None:
                    idx_s = np.where(shared["cand_mask"], idx_s, -np.inf)

                comp_valid = np.zeros_like(g_causal)
                for t in range(n_q):
                    n_vis = int(vis_lens[t])
                    if n_vis == 0:
                        continue
                    k_t = min(self.idx_topk, n_vis)
                    top = np.argsort(-idx_s[t], kind="stable")[:k_t]
                    top = top[np.isfinite(idx_s[t, top])]
                    comp_valid[t, top] = True
                shared["topk_mask"] = comp_valid
            else:
                comp_valid = shared["topk_mask"]

            kv_all = np.concatenate([kv_swa_all, g_kv], axis=0)
            valid_mask = np.concatenate([swa_valid, comp_valid], axis=1)
        else:
            kv_all, valid_mask = kv_swa_all, swa_valid

        logits = np.einsum("thd,sd->ths", q, kv_all) * self.scale
        logits = np.where(valid_mask[:, None, :], logits, -np.inf)
        sinks = np.broadcast_to(self.attn_sink[None, :, None], (n_q, self.n_heads, 1))
        probs = softmax(np.concatenate([logits, sinks], axis=-1), axis=-1)[..., :-1]

        out_h = np.einsum("ths,sd->thd", probs, kv_all)
        out_h = apply_partial_rope(out_h, cos_q[:, None, :], sin_q[:, None, :], inverse=True)
        h = h + out_h.reshape(n_q, -1) @ self.wo

        u = rms_norm(h, self.ffn_norm_w) @ self.w_up
        h = h + (u * (1.0 / (1.0 + np.exp(-u)))) @ self.w_down

        keep_n = min(kv_swa_all.shape[0], self.window_size)
        return h, kv_swa_all[-keep_n:], pos_swa_all[-keep_n:], new_tail


class MiniCEDModel:
    """Miniature DeepSeek-V4.1-Flash CED (2 Causal Encoder + 2 Decoder layers)."""

    def __init__(self, d_model: int = 32, window_size: int = 4, seed: int = 7) -> None:
        self.d_model = d_model
        self.window_size = window_size
        self.n_enc = 2
        self.n_dec = 2
        self.enc_layers: List[CSA2Layer] = [
            CSA2Layer(d_model, 4, 16, 8, window_size, 0, False, False, seed=seed + 0),
            CSA2Layer(d_model, 4, 16, 8, window_size, 2, True, True, seed=seed + 1),
        ]
        self.dec_layers: List[CSA2Layer] = [
            CSA2Layer(
                d_model, 4, 16, 8, window_size, 1, True, True,
                is_cand_source=True, cand_blocks=2, cand_block_size=4, seed=seed + 2
            ),
            CSA2Layer(
                d_model, 4, 16, 8, window_size, 1, False, True,
                uses_cand=True, seed=seed + 3
            ),
        ]

    def init_state(self) -> dict:
        return {
            "seen": 0,
            "enc_swa": [None] * self.n_enc,
            "enc_pos": [None] * self.n_enc,
            "enc_comp_tail": None,
            "enc_shared": {"global_kv": None, "index_k": None},
            "dec_swa": [None] * self.n_dec,
            "dec_pos": [None] * self.n_dec,
            "dec_shared": {"global_kv": None, "index_k": None},
            "decoder_tokens_executed": 0,
        }

    def prefill(
        self, x: np.ndarray, state: dict, dec_replay_window: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """CED Prefill: run Encoder on all N tokens, write L20 global KV for all N,
        then run Decoder only on the trailing `dec_replay_window` tokens."""
        n = x.shape[0]
        start = state["seen"]
        pos = np.arange(start, start + n, dtype=np.int64)

        # 1. Causal Encoder runs on all N tokens (8B active in V4.1-Flash).
        h = x.astype(np.float32)
        for i, layer in enumerate(self.enc_layers):
            h, swa_k, swa_p, tail = layer.forward(
                h, pos, state["enc_swa"][i], state["enc_pos"][i],
                state["enc_shared"], swa_min_pos=0, write_global_kv=True,
                comp_tail=state["enc_comp_tail"] if layer.is_kv_source else None,
            )
            state["enc_swa"][i], state["enc_pos"][i] = swa_k, swa_p
            if layer.is_kv_source:
                state["enc_comp_tail"] = tail
        h_enc = h

        # 2. First Decoder layer writes shared global KV + Indexer K for all N rows.
        new_dkv, new_dik, _ = self.dec_layers[0].project_global_kv(h_enc, pos, None)
        if state["dec_shared"]["global_kv"] is None:
            state["dec_shared"]["global_kv"] = new_dkv
            state["dec_shared"]["index_k"] = new_dik
        else:
            state["dec_shared"]["global_kv"] = np.concatenate([state["dec_shared"]["global_kv"], new_dkv], axis=0)
            state["dec_shared"]["index_k"] = np.concatenate([state["dec_shared"]["index_k"], new_dik], axis=0)

        # 3. Decoder SWA Bounded Replay: Decoder SWA is never persisted across turns;
        # rebuild from the trailing `keep` tokens with SWA truncated at `pos_dec[0]`.
        if dec_replay_window is None:
            h_dec, pos_dec, min_pos = h_enc, pos, 0
        else:
            keep = min(n, dec_replay_window)
            h_dec = h_enc[-keep:]
            pos_dec = pos[-keep:]
            min_pos = int(pos_dec[0])
            state["dec_swa"] = [None] * self.n_dec
            state["dec_pos"] = [None] * self.n_dec

        state["decoder_tokens_executed"] += h_dec.shape[0]
        for i, layer in enumerate(self.dec_layers):
            h_dec, swa_k, swa_p, _ = layer.forward(
                h_dec, pos_dec, state["dec_swa"][i], state["dec_pos"][i],
                state["dec_shared"], swa_min_pos=min_pos, write_global_kv=False,
            )
            state["dec_swa"][i], state["dec_pos"][i] = swa_k, swa_p

        state["seen"] = start + n
        return h_dec, h_enc

    def prefill_with_enc_replay(
        self, x_full: np.ndarray, hit_len: int, state: dict, dec_replay_window: int
    ) -> np.ndarray:
        """Recover missing Encoder DRAM SWA by replaying only [hit_len - W, hit_len)
        without overwriting cached 3FS global KV."""
        w = self.window_size
        replay_start = max(0, hit_len - w)
        replay_pos = np.arange(replay_start, hit_len, dtype=np.int64)

        state["enc_swa"] = [None] * self.n_enc
        state["enc_pos"] = [None] * self.n_enc
        h_rep = x_full[replay_start:hit_len].astype(np.float32)
        for i, layer in enumerate(self.enc_layers):
            h_rep, swa_k, swa_p, _ = layer.forward(
                h_rep, replay_pos, None, None,
                state["enc_shared"], swa_min_pos=replay_start, write_global_kv=False,
            )
            state["enc_swa"][i], state["enc_pos"][i] = swa_k, swa_p

        state["seen"] = hit_len
        h_dec, _ = self.prefill(x_full[hit_len:], state, dec_replay_window=dec_replay_window)
        return h_dec

    def decode_step(self, x_tok: np.ndarray, state: dict) -> np.ndarray:
        """Autoregressive 1-token Decode: runs all 4 layers (16B active in V4.1-Flash)."""
        pos = np.array([state["seen"]], dtype=np.int64)
        h = x_tok[None, :].astype(np.float32)
        for i, layer in enumerate(self.enc_layers):
            h, swa_k, swa_p, tail = layer.forward(
                h, pos, state["enc_swa"][i], state["enc_pos"][i],
                state["enc_shared"], swa_min_pos=0, write_global_kv=True,
                comp_tail=state["enc_comp_tail"] if layer.is_kv_source else None,
            )
            state["enc_swa"][i], state["enc_pos"][i] = swa_k, swa_p
            if layer.is_kv_source:
                state["enc_comp_tail"] = tail

        state["decoder_tokens_executed"] += 1
        for i, layer in enumerate(self.dec_layers):
            h, swa_k, swa_p, _ = layer.forward(
                h, pos, state["dec_swa"][i], state["dec_pos"][i],
                state["dec_shared"], swa_min_pos=0, write_global_kv=True,
            )
            state["dec_swa"][i], state["dec_pos"][i] = swa_k, swa_p

        state["seen"] += 1
        return h[0]


def verify_ced_invariants() -> None:
    rng = np.random.default_rng(2026)
    model = MiniCEDModel(d_model=32, window_size=4, seed=7)
    seq_len, prompt_len = 24, 16
    x = rng.normal(0.0, 1.0, (seq_len, 32)).astype(np.float32)

    # 1. Strict causality across Causal Encoder, Layer 20 global KV, and Decoder
    s_a, s_b = model.init_state(), model.init_state()
    out_a, enc_a = model.prefill(x, s_a, dec_replay_window=None)
    cut = 13
    x_pert = x.copy()
    x_pert[cut + 1 :] += 25.0
    out_b, enc_b = model.prefill(x_pert, s_b, dec_replay_window=None)
    assert np.max(np.abs(enc_a[: cut + 1] - enc_b[: cut + 1])) == 0.0
    assert np.max(np.abs(s_a["dec_shared"]["global_kv"][: cut + 1] - s_b["dec_shared"]["global_kv"][: cut + 1])) == 0.0
    assert np.max(np.abs(out_a[: cut + 1] - out_b[: cut + 1])) == 0.0

    # 2. Full-sequence forward == Prefill + step-by-step incremental Decode
    s_inc = model.init_state()
    out_pre, _ = model.prefill(x[:prompt_len], s_inc, dec_replay_window=None)
    dec_outs = [model.decode_step(x[t], s_inc) for t in range(prompt_len, seq_len)]
    combined = np.concatenate([out_pre, np.stack(dec_outs, axis=0)], axis=0)
    assert float(np.max(np.abs(out_a - combined))) < 1e-5

    # 3. Exact Decoder SWA replay horizon (n_dec * window_size) skips prefix with zero error
    exact_horizon = model.n_dec * model.window_size
    s_exact = model.init_state()
    out_tail, _ = model.prefill(x[:prompt_len], s_exact, dec_replay_window=exact_horizon)
    assert s_exact["decoder_tokens_executed"] == exact_horizon < prompt_len
    assert float(np.max(np.abs(out_tail[-1] - out_a[prompt_len - 1]))) < 1e-5
    dec_exact = [model.decode_step(x[t], s_exact) for t in range(prompt_len, seq_len)]
    assert float(np.max(np.abs(np.stack(dec_exact, axis=0) - out_a[prompt_len:]))) < 1e-5

    # 4. Bounded Replay (window_size=4) skips 75% of Decoder prefill; global KV is bitwise identical
    s_bnd = model.init_state()
    model.prefill(x[:prompt_len], s_bnd, dec_replay_window=model.window_size)
    assert s_bnd["decoder_tokens_executed"] == model.window_size
    assert np.max(np.abs(s_bnd["dec_shared"]["global_kv"] - s_inc["dec_shared"]["global_kv"][:prompt_len])) == 0.0

    # 5. Multi-turn prefix cache reuse & Encoder SWA Bounded Replay (cached global KV untouched)
    turn1_len = 12
    s_t1 = model.init_state()
    model.prefill(x[:turn1_len], s_t1, dec_replay_window=model.window_size)
    saved_enc_kv = s_t1["enc_shared"]["global_kv"].copy()
    saved_dec_kv = s_t1["dec_shared"]["global_kv"].copy()
    out_t2_hit, _ = model.prefill(x[turn1_len:prompt_len], s_t1, dec_replay_window=model.window_size)
    s_scratch = model.init_state()
    out_scratch, _ = model.prefill(x[:prompt_len], s_scratch, dec_replay_window=model.window_size)
    assert float(np.max(np.abs(out_t2_hit[-1] - out_scratch[-1]))) < 1e-5

    s_miss = model.init_state()
    s_miss["enc_shared"]["global_kv"] = saved_enc_kv.copy()
    s_miss["enc_shared"]["index_k"] = s_t1["enc_shared"]["index_k"][: turn1_len // 2].copy()
    s_miss["dec_shared"]["global_kv"] = saved_dec_kv.copy()
    s_miss["dec_shared"]["index_k"] = s_t1["dec_shared"]["index_k"][:turn1_len].copy()
    out_miss = model.prefill_with_enc_replay(x[:prompt_len], turn1_len, s_miss, dec_replay_window=model.window_size)
    assert out_miss.shape == (model.window_size, 32)
    assert np.max(np.abs(s_miss["enc_shared"]["global_kv"][: turn1_len // 2] - saved_enc_kv)) == 0.0
    assert np.max(np.abs(s_miss["dec_shared"]["global_kv"][:turn1_len] - saved_dec_kv)) == 0.0


if __name__ == "__main__":
    verify_ced_invariants()
```

## References

1. DeepSeek-AI. **[DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://arxiv.org/abs/2609.19969)**. arXiv:2609.19969, 2026. — Introduces the CED (Causal Encoder-Decoder) architecture, three-mode CSA2 cross-layer reuse, HSI constant candidate pool, FP4 main KV cache, and two-sided SWA Bounded Replay, alongside pre-training and agentic evaluations.
2. DeepSeek-AI. **[DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)** (`314113f8`) and **[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)** (`08c8657f`) HuggingFace Official Repositories. 2026. — Verified `config.json` (40 backbone layers + 3 DSpark layers, `kv_source_layer_ids`, `index_source_layer_ids`, `engram_layer_ids`) and official reference code `inference/model.py`.
3. DeepSeek-AI. **[DeepInfer: High-performance, large-scale inference framework for DeepSeek models](https://github.com/deepseek-ai/DeepInfer)** (`main` @ `5393484725`, 2026-12-13) and **[Inference Deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md)**. — Verified production EPD disaggregation settings, tiered 3FS SSD vs. host DRAM SWA storage, and `yoco.py` `mask`/`compact` truncation with `KEEP_TOKENS = 140`.
4. DeepSeek-AI. **[DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)**. arXiv:2606.19348, 2026. — Prior-generation Shared K=V foundation, CSA/HCA hybrid attention, and Zero SWA Caching baseline (detailed in [DeepSeek-V4 Hybrid Attention Explained](#/post/deepseek-v4-csa-hca-hybrid-attention)).
5. Yutao Sun, Li Dong, Yi Zhu, et al. **[You Only Cache Once: Decoder-Decoder Architectures for Language Models](https://arxiv.org/abs/2405.05254)**. NeurIPS 2024 (arXiv:2405.05254). — Proposes the early-exit prefill paradigm sharing a single global KV between Self-Decoder and Cross-Decoder, a direct precursor to CED.
6. William Brandon, Mayank Mishra, Aniruddha Nrusimha, Rameswar Panda, Jonathan Ragan-Kelley. **[Reducing Transformer Key-Value Cache Size with Cross-Layer Attention](https://arxiv.org/abs/2405.12981)**. NeurIPS 2024 (arXiv:2405.12981). — Introduces Cross-Layer Attention (CLA) sharing KV within local groups of adjacent layers, illustrating why per-group KV chains cannot exit prefill early.
7. Lida Chen, Dong Xu, Chenxin An, et al. **[PowerAttention: Exponentially Scaling of Receptive Fields for Effective Sparse Attention](https://arxiv.org/abs/2503.03588)**. arXiv:2503.03588, 2025. — Empirical basis showing stacked SWA effective receptive fields are much smaller than the theoretical upper bound, supporting SWA Bounded Replay's window truncation assumption.
8. vLLM Contributors. **[DeepSeek-V4.1 Decoder Replay & Pipeline Support (`vllm-project/vllm`)](https://github.com/vllm-project/vllm/tree/267e91ff61835844f255723c0b0d01224fd941df/vllm/models/deepseek_v41)** (`main` @ `267e91ff61`, 2026-12-13). — Verified `DecoderReplayLayers` (`write_batch_kv` + standalone `ReplayBatch` graphs) and `PipelineRelay` cross-stage shared cache relaying.
9. SGLang Contributors. **[DeepSeek-V4.1 Replay Tail & Config (`sgl-project/sglang`)](https://github.com/sgl-project/sglang/blob/4a2dd7dff57c66dd9834d7f2e566fae315d12025/python/sglang/srt/models/deepseek_v4_replay_tail.py)** (`main` @ `4a2dd7dff5`, 2026-12-13). — Verified `bcg_deepseek_v4_write_tail_source_kv`, `late_layer_tail` row-bucketed CUDA Graphs, and cross-rank tail row syncing under DP attention.
10. Hugging Face Transformers Contributors. **[DeepSeek-V4 Modeling (`huggingface/transformers`)](https://github.com/huggingface/transformers/tree/70d0fc7446415764ff5161cdc45bfe3d8a7995a2/src/transformers/models/deepseek_v4)** (`main` @ `70d0fc7446`, 2026-12-13). — Confirmed mainline currently includes V4 modeling only and has not yet merged native `deepseek_v41` code.
