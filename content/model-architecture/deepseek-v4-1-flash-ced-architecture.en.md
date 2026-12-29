---
title: "DeepSeek-V4.1-Flash CED Architecture: Causal Encoder-Decoder, Asymmetric Activation, and Prefix Reuse"
subtitle: "Global KV projection from a 20-layer Causal Encoder to a 20-layer Decoder, 8B/16B asymmetric activation, SWA Bounded Replay, and serving trade-offs"
keywords: ["CED", "KV Cache", "CSA2", "MoE", "Prefix Caching"]
summary: "For long-input, multi-turn agent workloads, DeepSeek-V4.1-Flash uses the Causal Encoder-Decoder (CED) architecture. It splits the 40-layer language stack into a 20-layer Causal Encoder and a 20-layer Decoder, lowering prefill activation to 8B while keeping decode at 16B. Based on arXiv:2609.19969, official configs, and DeepInfer, vLLM, and SGLang source code, this article details CED causal masking, cross-layer global KV projection, SWA Bounded Replay, training and serving trade-offs, and a minimal NumPy reference."
sourceUpdated: "2026-12-29"
---

Long-horizon agent and codebase-analysis workloads pair long inputs with short outputs and multi-turn tool appends. [DeepSeek-V4 Hybrid Attention](/post/deepseek-v4-csa-hca-hybrid-attention) shows how a shared `K = V` base, CSA/HCA, and sparse indexing cut quadratic long-context attention overhead. Under these workloads, standard Decoder-only models still carry two structural costs.

First, uncached prefill still runs every layer. Each tool call returns code search results or terminal logs. A Decoder-only model pushes every new input token through all Transformer blocks, including attention and MoE experts. Almost all input tokens only produce KV Cache entries for later decoding and never emit output logits.

Second, per-layer KV dependencies prevent deeper cache compression. Because every upper layer computes global KV from its own evolving hidden state $H_l$, the engine cannot exit prefill early. It also cannot shrink persistent storage down to a few shared source layers.

DeepSeek-V4.1-Flash (`arXiv:2609.19969`) addresses both limits with the **Causal Encoder-Decoder (CED)** architecture. The model contains 552B language parameters plus 196B Engram parameters, supports 1M context, and accepts native multimodal inputs. It divides its 40-layer stack into a 20-layer Causal Encoder and a 20-layer Decoder. The Decoder projects its global KV directly from the top Encoder hidden state. Each token activates about **8B** parameters during prefill and **16B** parameters during decode.

Our companion post, [DeepSeek-V4 Hybrid Attention](/post/deepseek-v4-csa-hca-hybrid-attention), covers the Shared K=V base, Partial RoPE with output inverse rotation, Learnable Attention Sink, and grouped output projection. It also details V4.1-Flash's CSA2 and FP4 main KV byte budget of $890\text{ B/token}$. This article focuses on **the CED architecture itself**. The analysis draws from `arXiv:2609.19969`, `deepseek-ai/DeepSeek-V4.1-Flash` official configs and code, and mainline `DeepInfer`, `vLLM`, and `SGLang`. Below, we cover CED causal topology, asymmetric compute accounting, coupling with CSA2, HSI, and SWA Bounded Replay, training and EPD serving trade-offs, and a verifiable NumPy reference.

## 1. CED Core Topology and Strict Causality

### 1.1 40-Layer Stack Split and Official Configuration Verification

Inspecting `config.json` and `inference/config.json` in `deepseek-ai/DeepSeek-V4.1-Flash` gives the exact layer layout for the language stack and the speculative draft module.

#### 40-Layer Language Stack Dimensions

The language stack has 40 layers (`num_hidden_layers = 40`), indexed `0..39`. Hidden size is $d = 5120$, with $n_h = 64$ query heads, head dimension $c = 512$, and low-rank query dimension $d_c = 1280$. Grouped output projection uses `o_groups = 8` and `o_lora_rank = 1024`.

Every layer includes local sliding-window attention (`sliding_window = 128`) and a DeepSeekMoE block. Each MoE layer has `n_routed_experts = 384`, `num_experts_per_tok = 6`, `n_shared_experts = 1`, and `moe_intermediate_size = 2304`. Routing uses `scoring_func = "sqrtsoftplus"` with `routed_scaling_factor = 1.5`, and expert SwiGLU clips activations at `swiglu_limit = 10.0`. Layers connect through a 4-stream Single-Pass mHC residual path (`hc_mult = 4`).

#### Causal Encoder (Layers `0..19`)

The first 20 layers form the Causal Encoder. Layers `0..1` use pure local SWA (`compress_ratio = 0`). Layers `2..19` run 18 CSA2 layers at compression ratio $m = 2$, divided into 3 groups of 6 layers. Each group uses `1 Full + 5 Reuse`, placing global KV and index-key source layers at Layers `2, 8, 14`.

Both Engram conditional memory modules sit at `engram_layer_ids = [1, 14]` with 196B total table parameters. They live **strictly inside the Encoder**. `DeepInfer` requires Engram to stay on the producer (Encoder) side. This prevents moving or re-querying N-gram hash tables across the encoder-decoder compaction boundary.

#### Decoder (Layers `20..39`)

The last 20 layers form the Decoder. All 20 layers run lossless CSA2 at compression ratio $m = 1$, split into 5 groups of 4 layers. The first group (Layers `20..23`) runs `1 Full + 3 Reuse`. The other 4 groups (Layers `24..39`) run `1 Reindex + 3 Reuse`.

Layer `20` is therefore the sole global KV source inside the Decoder. Across the full model, `kv_source_layer_ids = [2, 8, 14, 20]` and `index_source_layer_ids = [2, 8, 14, 20, 24, 28, 32, 36]`. Layer `20` also serves as `candidate_source_layer_id = 20` for HSI, picking `2048` blocks of `8` positions for $16{,}384$ candidate positions.

#### The 43 Entries in `compress_ratios`

The `compress_ratios` array contains 43 entries: `[0, 0, 2×18, 1×20, 0×3]`. The first 40 entries configure the language layers. The trailing three `0`s configure 3 DSpark speculative draft layers (`num_nextn_predict_layers = 3`). These draft layers use pure 128-window SWA with `dspark_block_size = 5` and read attention-input hidden states from `dspark_target_layer_ids = [37, 38, 39]`.

> [!NOTE] Config Check: `DeepSeek-V4.1-Flash` vs. `DeepSeek-V4.1-Flash-1017`
> Comparing `config.json` and `inference/model.py` byte-for-byte between `deepseek-ai/DeepSeek-V4.1-Flash` and `deepseek-ai/DeepSeek-V4.1-Flash-1017` confirms identical architecture and hyperparameters. `1017` is a post-training checkpoint update that improves reasoning, coding, and multimodal agent scores while shortening average output length.

### 1.2 Why the Encoder Must Maintain Strict Causal Masking

Neither classic bidirectional encoders (T5 and BART) nor PrefixLM fit multi-turn agent serving.

Bidirectional encoders break streaming prefix reuse. Under bidirectional attention, token $i$'s hidden state depends on every later token $j > i$. Appending a new tool result in a multi-turn session invalidates Encoder hidden states and KV Cache for the entire prefix. The engine must recompute from token 0.

PrefixLM still triggers recomputation at turn boundaries. It applies bidirectional masking inside the current prompt and causal masking during generation. On turn 1, the prompt forms one contiguous block. On turn 2, the prior assistant reply and the new user message merge into a new bidirectional prefix. Changing the mask invalidates the cached prefix.

CED requires **a strict lower-triangular causal mask across all Encoder layers**. At position $t$, Layers `0..19` compute hidden states, compressed global KV, local SWA states, and the top output $\mathbf{H}_{L/2}^{(t)}$ using only tokens $0 \dots t$.

This invariant gives two direct advantages. First, it preserves native multi-turn prefix cache compatibility. New tokens in turn $k$ resume encoding right after the cached prefix, keeping persisted Encoder and Decoder global KV mathematically valid with zero recomputation. Second, the 40-layer network exposes the same causal LM interface as a Decoder-only model. Serving stacks reuse existing pre-training packing, sampling, paged KV scheduling, and chat templates.

### 1.3 Projecting Decoder Global KV from the Top Encoder Layer: General Form vs. V4.1-Flash

Section 2.2 of `arXiv:2609.19969` first states CED in general form. The first $L/2$ layers act as a Causal Encoder. For any Decoder layer $l > L/2$, the model computes global KV entries $\mathbf{C}_l$ and compression gate scores $\mathbf{Z}_l$ from the top Encoder output $\mathbf{H}_{L/2}$, not from layer $l$'s own hidden state $\mathbf{H}_l$:

$$
\mathbf{C}_l = \mathbf{H}_{L/2} \mathbf{W}_l^{KV}, \qquad \mathbf{Z}_l = \mathbf{H}_{L/2} \mathbf{W}_l^{Z}, \qquad l > \frac{L}{2}
$$

Pairing CED with CSA2 in DeepSeek-V4.1-Flash simplifies this form further (paper Section 2.3.1 and `inference/model.py` lines 655–764). Across all 20 Decoder layers (0-based Layers `20..39`), **only Layer `20` runs in CSA2 `Full` mode**. The remaining 19 layers (Layers `21..39`) run in `Reindex` or `Reuse` mode and generate no new global KV.

After `hc_pre` and `attn_norm`, Layer `20`'s input hidden state equals the top Encoder output $\mathbf{H}_{20}$ from Layer `19`. Because the Decoder uses lossless ratio $m = 1$, Layer `20`'s `Compressor` omits the gate matrix $\mathbf{W}^{Z}$ and FP32 pooling. It runs one linear projection and normalization for the main KV latent, then projects indexer keys $\mathbf{K}_{20}^{I}$ directly from that latent:

$$
\tilde{\mathbf{c}}_{20} = \mathrm{RMSNorm}\!\left(\mathbf{H}_{20}\mathbf{W}_{20}^{KV}\right) \in \mathbb{R}^{N \times 512}, \qquad \mathbf{K}_{20}^{I} = \mathrm{RoPE}\!\left(\mathrm{RMSNorm}\!\left(\tilde{\mathbf{c}}_{20}\mathbf{W}_{20}^{IK}\right)\right) \in \mathbb{R}^{N \times 128}
$$

Next, the layer applies trailing 64-dim Partial RoPE to $\tilde{\mathbf{c}}_{20}$ and quantizes it to scale-free FP4 (E2M1 plus per-16 E4M3 scale) for the shared global KV Cache. It quantizes $\mathbf{K}_{20}^{I}$ to MXFP4 for the shared index-key cache. All 20 Decoder layers (`20..39`) read this single shared cache. Because no deeper layer projects global KV independently, V4.1-Flash never carries a cross-layer bypass tensor $\mathbf{H}_{20}$ deeper into the network. `DeepInfer` disables `yoco_shared_hidden_required` under its `share-kv` topology.

## 2. Asymmetric Execution Paths and Parameter Accounting for Prefill vs. Decode

### 2.1 Why Prefill Activates 8B While Decode Activates 16B

Cutting off global KV dependencies at $\mathbf{H}_{20}$ yields two distinct computation graphs for prefill and decode.

![DeepSeek-V4.1-Flash CED topology and asymmetric execution paths for Prefill and Decode](./assets/deepseek-v4-1-flash-ced-asymmetric-flow.svg)

#### Prefill Phase: Full Input Activates Only the First 20 Layers (≈8B/token)

For an uncached input sequence of length $N$, all $N$ tokens pass through the 20-layer Causal Encoder (Layers `0..19`). The Encoder writes $m = 2$ global KV and index keys at source layers `2, 8, 14`, updates 20-layer Encoder SWA states, and emits $\mathbf{H}_{20} \in \mathbb{R}^{N \times 4 \times 5120}$.

At the Encoder-Decoder boundary, Layer `20` projects global KV and index keys over **all $N$ rows** of $\mathbf{H}_{20}$ and writes the shared cache. This step maps to `write_batch_kv` in `vLLM` and `write_tail_source_kv` in `SGLang`.

Before entering the Decoder body (query projections, sparse attention, grouped output projections, and 20 MoE layers across `20..39`), the engine **prunes the first $N - n_{\mathrm{win}}$ prompt tokens**. Those earlier tokens produce neither new global KV nor first-step output logits. Only the trailing $n_{\mathrm{win}} = 128$ tokens (ending at the final prompt token) enter Layers `20..39` to rebuild Decoder local SWA states and sample the first output token.

With $L = 40$ total layers and $N \gg n_{\mathrm{win}}$, prefill compute drops from Decoder-only's $\mathcal{O}(NL)$ to:

$$
\mathcal{O}\!\left(N \cdot \frac{L}{2} + n_{\mathrm{win}} \cdot \frac{L}{2}\right) \approx \mathcal{O}\!\left(\frac{NL}{2}\right)
$$

#### Decode Phase: Each Generated Token Activates All 40 Layers (≈16B/token)

Each generated token $x_t$ must **traverse every layer from Layer `0` to Layer `39`**. First, it runs through the 20-layer Causal Encoder to update Encoder KV and SWA caches and produce $\mathbf{H}_{20}^{(t)}$. Next, Layer `20` appends Decoder global KV $\mathbf{C}_{20}^{(t)}$ and index key $\mathbf{K}_{20}^{I,(t)}$. Finally, the token passes through all 20 Decoder layers and the LM head to sample $x_{t+1}$.

Every decode token therefore activates attention and routed MoE experts across all 40 layers.

### 2.2 Exact Parameter and Compute Accounting from Official Config

Using the dimensions in `deepseek-ai/DeepSeek-V4.1-Flash/config.json`, we count bias-free linear weights precisely. Each SwiGLU expert holds $3 \times 5120 \times 2304 = 35.39\text{M}$ parameters. Each MoE layer combines 384 routed experts, 1 shared expert, and a router for $13.63\text{B}$ total parameters, activating `6 + 1` experts at $\approx 249.7\text{M}$ per token. Each attention block (`wq_a`/`wq_b`/`wkv`/`wo_a`/`wo_b`) plus Single-Pass mHC projections totals $\approx 129.0\text{M}$.

| Module Scope | Layers | Total Params | Active Params / Token | Prefill Scope | Decode Scope |
| :--- | :---: | :---: | :---: | :--- | :--- |
| Token Embedding (`embed`) | — | $0.66\text{B}$ | $0.66\text{B}$ | All $N$ tokens | Single step |
| Causal Encoder (Layers `0..19`) | 20 | $275.1\text{B}$ | $7.58\text{B}$ | **All $N$ tokens** | Every step |
| Layer `20` Global KV + Index-Key Proj | Boundary | $2.69\text{M}$ | $2.69\text{M}$ | **All $N$ tokens** | Every step |
| Decoder Body (Layers `20..39`) | 20 | $275.1\text{B}$ | $7.58\text{B}$ | **Trailing $n_{\mathrm{win}}$ (128) tokens only** | Every step |
| Output Head (`lm_head`) | — | $0.66\text{B}$ | $0.66\text{B}$ | Last prompt token only | Every step |
| **Language Stack Total** | **40** | **$551.6\text{B}$ (paper: 552B)** | **Prefill $\approx 8\text{B}$ / Decode $\approx 16\text{B}$** | Active $7.58\text{B}$ ($8.24\text{B}$ w/ embed) | Active $15.15\text{B}$ ($16.48\text{B}$ w/ embed & head) |
| Extension: Engram Tables (Layers `1, 14`) | 2 | $196.6\text{B}$ | Sparse N-gram lookup | Encoder side only | Encoder side only |

Layer `20`'s full-sequence projection uses only $\mathbf{W}_{20}^{KV} \in \mathbb{R}^{5120 \times 512}$ and $\mathbf{W}_{20}^{IK} \in \mathbb{R}^{512 \times 128}$. Together they contain **$2.69\text{M}$ parameters** and cost $5.37\text{ MFLOPs}$ per token. That equals just **$0.036\%$** of the 20-layer Decoder's active compute ($\approx 15.15\text{ GFLOPs}$ per token). Because boundary KV projection costs almost nothing, long-input prefill compute drops by nearly half.

## 3. Coupling CED with CSA2, HSI, and SWA Bounded Replay

### 3.1 Tension Between Global KV Cutoff and Local SWA Depth

In earlier YOCO (`arXiv:2405.05254`), the Cross-Decoder uses pure cross-attention with no per-layer local state. By contrast, DeepSeek-V4.1-Flash keeps **per-layer local Sliding Window Attention (SWA, $n_{\mathrm{win}} = 128$)** inside its Decoder. Each layer in `20..39` computes its local SWA KV from its own hidden state $\mathbf{H}_l$, rather than from $\mathbf{H}_{20}$.

Retaining local SWA strengthens Decoder nonlinear depth and lexical modeling, yet raises a direct conflict: **can the Decoder really skip the first $N - n_{\mathrm{win}}$ prompt tokens during prefill?**

Layer $l$'s SWA output at position $t$ depends on layer $l - 1$'s hidden states over $[t - n_{\mathrm{win}} + 1,\, t]$. The local receptive field expands backward by $n_{\mathrm{win}}$ at each layer. Reconstructing exact SWA KV states across all 20 Decoder layers would require recomputing the last $(L/2) \times n_{\mathrm{win}} = 20 \times 128 = 2{,}560$ prompt tokens. In multi-turn tool-use sessions, each appended suffix is often only a few hundred to a thousand tokens. Running 2,560 tokens through all 20 Decoder layers on every turn would offset most of CED's prefill savings.

### 3.2 Two-Sided SWA Bounded Replay and Cache Decoupling

PowerAttention (`arXiv:2503.03588`) showed empirically that stacked SWA layers have a much narrower effective receptive field than the theoretical bound $(L/2) \cdot n_{\mathrm{win}}$. Building on this finding, Sections 2.2 and 3.2.2 of `arXiv:2609.19969` introduce **SWA Bounded Replay**. Both the Encoder and Decoder apply one uniform approximate rule: replay only the trailing $n_{\mathrm{win}} = 128$ tokens and clamp the SWA causal window to the replay segment start.

For a replay segment starting at position $s$, query position $i \ge s$ attends only to local keys in:

$$
\mathcal{W}_{\mathrm{replay}}(i;\, s) = \left[\max(s,\, i - n_{\mathrm{win}} + 1),\; i\right]
$$

![Two-sided SWA Bounded Replay and EPD-disaggregated cache lifecycle](./assets/deepseek-v4-1-flash-ced-replay-and-epd.svg)

This truncation rule resolves one bottleneck on each side of the model.

#### Decoder SWA Bounded Replay: Halving Prefill Compute

On every prefill, the Encoder processes all uncached tokens and Layer `20` writes global KV. The Decoder then takes only the final $n_{\mathrm{win}} = 128$ prompt tokens and runs Layers `20..39` under the truncated mask above. Production engines like `DeepInfer` add 6–12 rollback tokens for speculative decoding, defaulting to `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS = 140`.

The engine uses the rebuilt Decoder SWA KV only for the immediate decode phase and **never persists it to SSD or host DRAM**. Multi-turn sessions therefore pay zero Decoder SWA storage cost and avoid the 2,560-token exact replay.

#### Encoder SWA Bounded Replay: DRAM-Miss Recovery and 1/8 SSD Footprint

In DeepSeek-V4 deployments, saving just two uncompressed SWA KV checkpoints (prefix tail and output tail) still consumed nearly half of persistent SSD cache capacity. Also, SWA reuse happens over minutes within active sessions, clashing with global KV's 72+ hour long-tail reuse.

V4.1-Flash stops persisting SWA KV to SSD. The 3FS distributed SSD cluster stores only global KV for the 4 source layers (`2, 8, 14, 20`). That takes $890\text{ B/token}$, about $1/4$ of V4-Flash's $3{,}514\text{ B/token}$. Encoder SWA state across Layers `0..19` moves into a short-TTL pool occupying 10% of host DRAM per inference node. Its per-sequence size `state_size_to_disk` is $20 \times 134 \times 528\text{ B} = 1{,}415{,}040\text{ B} \approx 1.42\text{ MB/seq}$. Here 134 covers 128 window slots plus 6 alignment slots, and 528 B is the MXFP8 SWA layout.

When a request hits 3FS global KV but misses expired Encoder SWA in host DRAM, the engine concatenates the last $n_{\mathrm{win}} = 128$ matched prefix tokens with the new suffix. The Encoder replays this segment to rebuild Encoder SWA **without recomputing or overwriting cached global KV**. Dropping SSD SWA persistence alongside $4\times$ smaller global KV shrinks persisted cache volume to roughly **$1/8$** that of V4-Flash.

### 3.3 Coupling CSA2 and HSI Under CED

Across the 40-layer stack, CED, CSA2, and HSI divide work around the same memory and compute bounds.

First, the Encoder uses $m = 2$ while the Decoder stays at $m = 1$. Because the Encoder has 3 global KV source layers (`2, 8, 14`), $m = 2$ sequence compression halves Encoder global KV to $3 \times 356 / 2 = 534\text{ B/tok}$. Because CED already collapses all 20 Decoder layers onto Layer `20`, the Decoder keeps lossless $m = 1$ global KV at $356\text{ B/tok}$. Combined global KV stays at $890\text{ B/tok}$ without deep sequence compression loss.

Second, HSI runs only on the Decoder side. The Encoder runs a `Full` index once every 6 layers and needs no hierarchical filter. The Decoder has 4 `Reindex` layers (`24, 28, 32, 36`) sharing Layer `20`'s index keys. `candidate_source_layer_id = 20` max-pools its full-range scores in 8-position blocks to pick Top-2,048 blocks, forming a constant $16{,}384$-position pool. That reduces the 4 downstream `Reindex` layers from $\mathcal{O}(L)$ to $\mathcal{O}(1)$. Paper Figure 2 shows that scaling context $256\times$ from 4K to 1M increases single-step decode FLOPs by only about $25\%$.

## 4. Training Pipeline, Empirical Results, and Architectural Trade-Offs

### 4.1 Pre-Training Flow, Cross-Pipeline Sharing, and Post-Training Adaptation

CED's asymmetric prefill during inference does not mean training skips the Decoder.

#### Full Autoregressive Pre-Training and Gradient Convergence

DeepSeek-V4.1-Flash pre-trains on 45T multimodal tokens at a fixed batch size of 100.6M tokens with sample-level attention masking. Training starts directly in sparse mode at 64K context without dense warm-up and extends to 1M at 34T tokens.

During pre-training forward and backward passes, every token runs through all 40 layers (Encoder and Decoder) for next-token prediction. During backpropagation, global-attention gradients from all 20 Decoder layers converge through Layer `20`'s $\mathbf{W}_{20}^{KV}$ and $\mathbf{W}_{20}^{IK}$ back into $\mathbf{H}_{20}$.

#### Cross-Pipeline-Stage Shared-State Runtime

Under large-scale pipeline parallelism (PP), source layers and consumer layers often live on different PP stages. Examples include 6-layer Encoder groups and the 20 Decoder layers sharing Layer `20`. Paper Section 3.1.2 introduces three runtime mechanisms for this layout.

The first is **Shadow Indexer**, which places executable indexer replicas on consumer stages while keeping logical parameters and gradient aggregation on the source stage. The second is **Pipeline Payload Extension**, which attaches CP-sharded KV and index states to existing P2P transfers. The third is **Micro-batch Shared-State Lifecycle Management**, which tracks concurrent micro-batches and frees shared buffers once the last consumer stage completes backward.

#### Train-Inference Aligned Post-Training

Both HSI's 16K candidate pool and SWA Bounded Replay's window truncation slightly shift attention distributions relative to exact full-range attention. Post-training runs standard SFT, asynchronous RL, and full-vocabulary on-policy distillation from 40+ heterogeneous teachers. Across post-training, the pipeline enables **train-aware HSI** and **Decoder SWA Bounded Replay simulation** so model weights adapt to truncated local states.

### 4.2 Empirical Results and Inherent Boundaries

Table 1 (unified internal base evaluations) and Table 3 (Max reasoning mode) in `arXiv:2609.19969` report end-to-end scores. Despite lower prefill activation and smaller persistent cache, V4.1-Flash nears V4-Pro on base tasks and exceeds prior models on agent benchmarks:

| Evaluation / Benchmark | DeepSeek-V4-Flash | DeepSeek-V4-Pro | DeepSeek-V4.1-Flash |
| :--- | :---: | :---: | :---: |
| Language Params / Active Params | 284B / 13B | 1.6T / 49B | **552B / 8B (P) · 16B (D)** |
| Global KV (HBM) / Persisted vs. V4-Flash | $3{,}514\text{ B/tok}$ / $1\times$ | $5{,}031\text{ B/tok}$ / — | **$890\text{ B/tok}$ / $\approx 1/8\times$** |
| **Base** · MMLU-Pro (5-shot EM) | 68.3 | 73.5 | **74.1** |
| **Base** · HumanEval (0-shot Pass@1) | 69.5 | 76.8 | **79.4** |
| **Base** · GSM8K (8-shot EM) | 90.8 | 92.6 | **93.0** |
| **Base** · LongBench-V2 (1-shot EM) | 44.7 | **51.5** | 45.2 |
| **Instruct** · Codeforces Rating | 3289 | 3348 | **3471** |
| **Instruct** · DeepSWE v1.1 (Resolved) | 54.4 | 62.7 | **74.2** (1017: `77.0`) |
| **Instruct** · Terminal-Bench 2.1 (Pass@1) | 82.7 | 87.9 | **90.6** |

Three objective boundaries apply to both the published evidence and the CED design.

First, the paper publishes no isolated CED ablation table. `arXiv:2609.19969` reports in prose that CED and SWA Bounded Replay cause "negligible quality degradation". However, it omits a parameter- and data-matched ablation comparing CED against Decoder-only, or Bounded Replay against exact 2,560-token replay. The end-to-end gains above also reflect 45T stronger multimodal tokens, Engram, and scaled RL synthesis environments.

Second, decode-dominated workloads dilute CED's compute discount. CED saves active parameters only during prefill. On long chain-of-thought requests with a short prompt and tens of thousands of decode tokens, 16B-active decoding dominates total compute. Compared with a matched 16B Decoder-only model, cost reductions then come mainly from FP4 global KV compression, HSI, and DSpark speculative decoding.

Third, history edits and approximate recovery have clear limits. In append-only multi-turn chats, every assistant token already runs all 40 layers during decode, so its Encoder and Decoder global KV stay cached for the next turn. If an external agent framework truncates, summarizes, or edits earlier turns, the Encoder must still re-prefill every token after the edit point. Paper Section 6 also notes that CSA2 retrieval misses and SWA Bounded Replay errors at extreme context lengths and cache-recovery boundaries remain active stress-testing frontiers.

## 5. Serving System Integration and Upstream Open-Source Verification

### 5.1 EPD Disaggregation, Parallelism, and Prefill Weight Boundaries

Reviewing `doc/inference_deployment_qa.md` in `deepseek-ai/DeepInfer` shows how CED shapes production serving topology in three concrete ways.

#### Three-Stage EPD Disaggregation and Parallelism

Production serving separates Vision Encoder (E), Prefill (P), and Decode (D) nodes. Vision Encoder nodes run on single GPUs. Prefill nodes run on standard 8-GPU servers with small parallelism groups **`EP2–8 / DP2–8`**. Because prefill batches are large, small EP limits NVLink traffic and keeps expert balance tight, measuring `moe_lb` at `1.045–1.074`.

Decode nodes run on 64–128 GPU supernodes using **`EP64–128 / DP64–128` (Wide-EP)** to reduce per-step MoE weight HBM loads. Production clusters maintain roughly a **1:1** P-to-D GPU ratio. Because global KV occupies only $890\text{ B/tok}$, cross-datacenter P-to-D interconnect bandwidth stays near 400 Gbps per 8 GPUs.

#### Two-Tier Storage and Load-Balanced Routing

Main block KV (global KV plus index keys) lives on an independent 3FS distributed SSD cluster. The cluster uses 10+2 erasure coding at ~100 PiB scale, with a 72-hour TTL for agent traffic and a 7-day TTL for chat. Any P node can read any prefix, avoiding conflicts between prefix affinity and load balancing.

Encoder SWA states for Layers `0..19` stay in the originating host's DRAM inside a short-TTL 10% memory pool. Cross-node hits fetch SWA over a 400G VLAN. On a DRAM miss, the engine falls back automatically to 128-token Encoder SWA Bounded Replay.

#### Why Prefill Nodes Still Load All 40 Layers

A common misconception is that Prefill nodes load only the 20 Encoder layers. In `DeepInfer`, `vLLM`, and `SGLang`, **production Prefill nodes still load all 40 layers**.

After Layer `20` writes full-sequence global KV, the Prefill node runs Layers `20..39` locally on the trailing $n_{\mathrm{win}}$ (128 or 140) tokens. This executes Decoder SWA Bounded Replay and samples the first token before shipping both global KV and SWA states to the Decode node. Shipping the last 128 tokens' $\mathbf{H}_{20}$ states to Decode nodes would allow 20-layer Prefill nodes in theory. In practice, injecting 128-token prefill bursts into latency-sensitive Wide-EP Decode batches degrades both TBT and TTFT.

### 5.2 Upstream Open-Source Framework Verification (2026-12-13)

Auditing upstream repositories as of December 13, 2026 summarizes support for DeepSeek-V4.1-Flash CED and Decoder SWA Bounded Replay:

| Repository & Verified Commit | Key Paths / Modules | CED & Bounded Replay Status |
| :--- | :--- | :--- |
| **`deepseek-ai/DeepSeek-V4.1-Flash`** (`314113f8`) | `inference/model.py`, `config.json` | Complete reference implementation with three-mode CSA2, HSI 16K candidate pool, FP4 main KV, Single-Pass mHC, Engram, and DSpark. Runs all 40 layers directly without prefill tail truncation |
| **`deepseek-ai/DeepInfer`** (`main` @ `5393484725`) | `input_metadata/yoco.py`, `models/v4_modules/yoco.py`, `examples/yoco/` | Official production engine. Enables CED truncation via `n_prefill_layer < num_hidden_layers`, supports `mask` and `compact` modes, defaults to `KEEP_TOKENS = 140` (128 window + rollback margin), handles "compact then zigzag CP" redistribution for CP > 1, and includes L1/L2 equivalence checks |
| **`vllm-project/vllm`** (`main` @ `267e91ff61`) | `vllm/models/deepseek_v41/decoder_replay_layers.py`, `nvidia/pipeline.py`, `transformers_utils/configs/deepseek_v41.py` | Native V4.1-Flash support. `DecoderReplayLayers` runs `write_batch_kv` on the full batch for Layer `20` global KV, then switches to a dedicated `ReplayBatch` (with standalone CUDA Graphs in `decoder_replay_cudagraph.py`) for the tail window only. `PipelineRelay` handles cross-PP-stage KV/TopK/candidate relays |
| **`sgl-project/sglang`** (`main` @ `4a2dd7dff5`) | `srt/models/deepseek_v4_replay_tail.py`, `deepseek_common/decoder_swa_bounded_replay.py`, `srt/configs/deepseek_v41.py` | Native V4.1-Flash support. Writes source-layer global KV via `bcg_deepseek_v4_write_tail_source_kv` inside chunkable prefill CUDA Graphs, switches to `late_layer_tail` row-bucketed graphs for the Decoder tail window, and syncs tail row counts across ranks under DP attention |
| **`huggingface/transformers`** (`main` @ `70d0fc7446`) | `src/transformers/models/deepseek_v4/` | Mainline includes only `deepseek_v4` (`compress_ratios` accepts only `0/4/128`) and **has not yet merged native `deepseek_v41` / `DeepseekV41ForCausalLM` modeling code**. Both vLLM and SGLang therefore bundle custom flattened `DeepseekV41Config` adapters |

## 6. Comparison with Prior Cross-Layer KV and Encoder-Decoder Architectures

The diagram and table below compare DeepSeek-V4.1-Flash CED against standard Encoder-Decoder (T5/BART), PrefixLM, CLA (`arXiv:2405.12981`), and YOCO (`arXiv:2405.05254`):

![Architectural topology comparison of standard Encoder-Decoder, CLA, YOCO, and DeepSeek-V4.1-Flash CED](./assets/deepseek-v4-1-flash-ced-vs-prior-arch.svg)

| Dimension | Standard Enc-Dec (T5 / BART) | PrefixLM | CLA (arXiv:2405.12981) | YOCO (arXiv:2405.05254) | DeepSeek-V4.1-Flash CED |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Encoder / first-half mask | Bidirectional full attention | Bidirectional prefix, causal gen | Fully causal | Fully causal (RetNet / SWA) | Fully causal (SWA + CSA2 $m=2$) |
| Multi-turn prefix cache reuse | Unsupported (append invalidates all) | Invalidated at turn boundary | Native support | Native support | Native support (w/ long-TTL 3FS SSD) |
| Cross-layer KV sharing | Decoder cross-attn reads encoder top, self-attn per layer | Per layer | Local groups of 2–3 adjacent layers | All second-half layers share one global KV | Encoder: 6-layer groups (3 sources), Decoder: all 20 layers share L20 |
| Prefill early exit / skip | Encoder only (inputs skip decoder) | Must run all $L$ layers | Must run all $L$ layers (KV chain reaches top) | Strict early exit (no decoder local state) | Full Encoder + L20 global KV write + Decoder tail-128 replay |
| Decoder local state depth | Per-layer causal self-attention | Per-layer causal self-attention | Per-layer Q, group-shared KV | No SWA / no local state in second half | Per-layer SWA ($n_{\mathrm{win}} = 128$), recovered via Bounded Replay |
| Sparse retrieval & long context | Dense $\mathcal{O}(N^2)$ | Dense $\mathcal{O}(N^2)$ | Dense (saves memory, not prefill FLOPs) | Linear self-decoder + dense cross-attn | Enc CSA2 ($m=2$) + Dec CSA2 ($m=1$) + HSI 16K pool + FP4 main KV |

The comparison shows two concrete changes CED introduces over YOCO. First, the Encoder no longer restricts itself to $\mathcal{O}(1)$-state linear or pure sliding-window layers. Adding sparse global CSA2 ($m=2$) and Engram strengthens long-range representations in the first half. Second, the Decoder keeps per-layer local SWA for deeper generative modeling. SWA Bounded Replay cuts Decoder prefill from $2{,}560$ tokens to a constant $128$ tokens, reclaiming nearly half of prefill compute without noticeable quality loss.

## 7. Minimal Verifiable NumPy Reference Implementation and Numerical Invariants

The standalone NumPy script below implements a miniature DeepSeek-V4.1-Flash CED with local window $n_{\mathrm{win}} = 4$. The 2-layer Causal Encoder pairs L0 pure SWA with L1 CSA2 `Full` ($m=2$). The 2-layer Decoder pairs L2 CSA2 `Full` ($m=1$, with an HSI block candidate pool) with L3 CSA2 `Reindex`.

The script demonstrates CED prefill skipping, full-stack decoding, and multi-turn two-sided SWA Bounded Replay. It asserts five numerical invariants:

1. Strict causal isolation: perturbing future tokens `[cut+1:]` yields exactly `0.0` change in prefix top Encoder hidden states $\mathbf{H}_{L/2}$, Layer `20` Decoder global KV, and Decoder outputs.
2. Equivalence between full-sequence forward and Prefill plus incremental Decode: without replay truncation, prefill followed by token-by-token decode matches full forward within $< 10^{-5}$.
3. Exact Decoder replay horizon: set `dec_replay_window = n_dec * window_size`, the exact cross-layer SWA dependency bound. The Decoder skips early prefix tokens yet matches full forward within $< 10^{-5}$ on the last prompt token and all decode steps.
4. Decoder SWA Bounded Replay properties: set `dec_replay_window = window_size` so the Decoder runs only the trailing `window_size` tokens during prefill (skipping $75\%$ of prompt tokens). Shared global KV for all $N$ prompt tokens remains bitwise identical (`0.0` max diff) to full forward.
5. Multi-turn prefix reuse and Encoder SWA Bounded Replay: Turn 2 hitting Turn 1's cached prefix matches a from-scratch bounded-replay run within $< 10^{-5}$ at the final token. Simulating host DRAM Encoder SWA eviction triggers Encoder SWA Bounded Replay that rebuilds SWA while leaving cached prefix global KV bitwise untouched.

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
2. DeepSeek-AI. **[DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)** (`314113f8`) and **[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)** (`08c8657f`) HuggingFace Official Repositories. 2026. — Verified `config.json` (40 language layers + 3 DSpark layers, `kv_source_layer_ids`, `index_source_layer_ids`, `engram_layer_ids`) and official reference code `inference/model.py`.
3. DeepSeek-AI. **[DeepInfer: High-performance, large-scale inference framework for DeepSeek models](https://github.com/deepseek-ai/DeepInfer)** (`main` @ `5393484725`, 2026-12-13) and **[Inference Deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md)**. — Verified production EPD disaggregation settings, tiered 3FS SSD vs. host DRAM SWA storage, and `yoco.py` `mask`/`compact` truncation with `KEEP_TOKENS = 140`.
4. DeepSeek-AI. **[DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)**. arXiv:2606.19348, 2026. — Prior-generation Shared K=V base, CSA/HCA hybrid attention, and Zero SWA Caching baseline (detailed in [DeepSeek-V4 Hybrid Attention](/post/deepseek-v4-csa-hca-hybrid-attention)).
5. Yutao Sun, Li Dong, Yi Zhu, et al. **[You Only Cache Once: Decoder-Decoder Architectures for Language Models](https://arxiv.org/abs/2405.05254)**. NeurIPS 2024 (arXiv:2405.05254). — Proposes the early-exit prefill design sharing a single global KV between Self-Decoder and Cross-Decoder, a direct precursor to CED.
6. William Brandon, Mayank Mishra, Aniruddha Nrusimha, Rameswar Panda, Jonathan Ragan-Kelley. **[Reducing Transformer Key-Value Cache Size with Cross-Layer Attention](https://arxiv.org/abs/2405.12981)**. NeurIPS 2024 (arXiv:2405.12981). — Introduces Cross-Layer Attention (CLA) sharing KV within local groups of adjacent layers, illustrating why per-group KV chains cannot exit prefill early.
7. Lida Chen, Dong Xu, Chenxin An, et al. **[PowerAttention: Exponentially Scaling of Receptive Fields for Effective Sparse Attention](https://arxiv.org/abs/2503.03588)**. arXiv:2503.03588, 2025. — Empirical basis showing stacked SWA effective receptive fields are much smaller than the theoretical upper bound, supporting SWA Bounded Replay's window truncation assumption.
8. vLLM Contributors. **[DeepSeek-V4.1 Decoder Replay & Pipeline Support (`vllm-project/vllm`)](https://github.com/vllm-project/vllm/tree/267e91ff61835844f255723c0b0d01224fd941df/vllm/models/deepseek_v41)** (`main` @ `267e91ff61`, 2026-12-13). — Verified `DecoderReplayLayers` (`write_batch_kv` + standalone `ReplayBatch` graphs) and `PipelineRelay` cross-stage shared cache relaying.
9. SGLang Contributors. **[DeepSeek-V4.1 Replay Tail & Config (`sgl-project/sglang`)](https://github.com/sgl-project/sglang/blob/4a2dd7dff57c66dd9834d7f2e566fae315d12025/python/sglang/srt/models/deepseek_v4_replay_tail.py)** (`main` @ `4a2dd7dff5`, 2026-12-13). — Verified `bcg_deepseek_v4_write_tail_source_kv`, `late_layer_tail` row-bucketed CUDA Graphs, and cross-rank tail row syncing under DP attention.
10. Hugging Face Transformers Contributors. **[DeepSeek-V4 Modeling (`huggingface/transformers`)](https://github.com/huggingface/transformers/tree/70d0fc7446415764ff5161cdc45bfe3d8a7995a2/src/transformers/models/deepseek_v4)** (`main` @ `70d0fc7446`, 2026-12-13). — Confirmed mainline currently includes V4 modeling only and has not yet merged native `deepseek_v41` code.
