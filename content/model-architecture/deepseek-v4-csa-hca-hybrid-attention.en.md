---
title: "DeepSeek-V4 Hybrid Attention: CSA, HCA, and Million-Token KV Cache Compression"
subtitle: "Shared K=V base, gated compression pooling, V4-Pro and V4-Flash implementations, KV and FLOP accounting, and the shift to CSA2 in V4.1-Flash"
keywords: ["CSA", "HCA", "KV Cache", "Sparse Attention", "DSA"]
summary: "Scaling context from 128K to 1M tokens turns DSA's full-sequence index scan and per-request KV size into new bottlenecks. Based on the DeepSeek-V4 and V4.1-Flash papers and upstream codebases, this article details the Shared K=V base, CSA and HCA hybrid attention, 1M-context KV and FLOP accounting, and the shift to CSA2."
sourceUpdated: "2026-12-29"
---

In [DeepSeek Sparse Attention (DSA)](/post/deepseek-sparse-attention-mla-kernel), DeepSeek-V3.2 runs dynamic Top-$k$ sparse attention inside MLA's absorbed MQA mode. That lowers core attention complexity from $O(L^2)$ to $O(Lk)$. Scaling context $8\times$ further from $128\text{K}$ to $1\text{M}$ ($1{,}048{,}576$ tokens) causes two linear DSA costs to dominate serving again.

First, indexer compute grows linearly with $L$. DSA's Lightning Indexer scans every past position. Under DeepSeek-V3.2's 61-layer configuration ($H^I = 64, d^I = 128$), one decode step at $1\text{M}$ context spends $1{,}048\text{ GFLOPs}$ (FP8) on indexing alone. That exceeds the 37B active model GEMMs ($\approx 74\text{ GFLOPs}$) by an order of magnitude.

Second, global KV Cache size grows linearly with $L$. DSA shrinks each token to $656 + 132 = 788\text{ B/layer}$, without compressing along the sequence axis. Across 61 layers, one token takes $48{,}068\text{ B}$. A single $1\text{M}$ request occupies about $50.4\text{ GB}$ ($46.9\text{ GiB}$) of KV Cache, crowding out HBM batch concurrency and SSD prefix cache capacity.

DeepSeek-V4 (`arXiv:2606.19348`) combines sequence compression with sparse selection and splits roles across depth. The release spans `DeepSeek-V4-Pro` (1.6T total / 49B active) and `DeepSeek-V4-Flash` (284B total / 13B active). Every layer shares a single-head `K = V` MQA base and a local Sliding Window Attention (SWA) branch. Across depth, the model interleaves **CSA** (Compressed Sparse Attention, `c4a`) and **HCA** (Heavily Compressed Attention, `c128a`). Five months later, DeepSeek-V4.1-Flash (`arXiv:2609.19969`) adds cross-layer KV and index sharing, moving to a pure **CSA2** design.

To match `DeepSeek-V4-Pro` and `DeepSeek-V4-Flash` official `config.json` files and upstream code, this article uses uniform notation throughout:

| Symbol | Meaning | V4-Pro / V4-Flash Value |
| :--- | :--- | :--- |
| $d$ / $n_h$ / $n_{kv}$ / $c$ | Hidden size / query heads / KV heads / head dim | Pro $7168$ / $128$ / $1$ / $512$, Flash $4096$ / $64$ / $1$ / $512$ |
| $d_c$ / $d_r$ | Query low-rank dim / trailing RoPE dim | Pro $1536$ / $64$, Flash $1024$ / $64$ |
| $g$ / $d_g$ / $n_{\mathrm{win}}$ | Output groups / per-group bottleneck / local SWA window | Pro $16$ / $1024$ / $128$, Flash $8$ / $1024$ / $128$ |
| $m$ / $n_h^I$ / $c^I$ / $k$ | CSA ratio / indexer heads / indexer dim / sparse budget | $4$ / $64$ / $128$ / Pro $1024$ · Flash $512$ |
| $m'$ | HCA compression ratio | $128$ |

## 1. Shared Attention Base: Shared K=V, Two-Sided Partial RoPE, and Grouped Output

All three layer types in DeepSeek-V4—pure SWA, CSA, and HCA—share one low-level attention base. First, collapsing each KV slot to one shared head keeps MQA arithmetic intensity high. Second, the layout limits positional phase leakage and output projection size at $c = 512$.

### 1.1 Shared K=V (MQA) and Q/KV Normalization

Unlike DeepSeek-V3's MLA, DeepSeek-V4 no longer uses $\mathbf{W}^{UK}$ and $\mathbf{W}^{UV}$ to switch between latent and expanded states. Every layer keeps exactly **1 shared key-value head** (`num_key_value_heads = 1`). The same $c = 512$-dimensional vector serves as both Key and Value.

Given hidden state $\mathbf{h}_t \in \mathbb{R}^{d}$, queries follow a low-rank projection path, and local SWA projects one 512-dim shared KV vector:

$$
\mathbf{c}_t^Q = \mathrm{RMSNorm}\!\left(\mathbf{h}_t \mathbf{W}^{DQ}\right) \in \mathbb{R}^{d_c}, \qquad \tilde{\mathbf{q}}_{t,i} = \mathrm{RMSNorm}_{\text{unweighted}}\!\left(\left[\mathbf{c}_t^Q \mathbf{W}^{UQ}\right]_i\right) \in \mathbb{R}^{c}
$$

$$
\tilde{\mathbf{c}}_t^{\mathrm{SWA}} = \mathrm{RMSNorm}\!\left(\mathbf{h}_t \mathbf{W}^{KV,\mathrm{SWA}}\right) \in \mathbb{R}^{c}
$$

Inspecting `DeepSeek-V4-Pro/inference/model.py` and `huggingface/transformers` (`modeling_deepseek_v4.py`) shows two normalization details.

First, per-head queries use parameter-free `RMSNorm`. The low-rank latent $\mathbf{c}_t^Q$ passes through weighted `RMSNorm`, while expanded per-head queries $\mathbf{q}_{t,i}$ apply unweighted `RMSNorm` (`q * rsqrt(mean(q^2) + eps)`) before RoPE. Both SWA $\tilde{\mathbf{c}}_t^{\mathrm{SWA}}$ and compressed entries $\mathbf{c}_s^{\mathrm{Comp}}$ pass through weighted `RMSNorm(512)`.

Second, training with Muon requires no QK-Clip. Paper Section 2.4 notes that normalizing both Query and KV with `RMSNorm` before dot products bounds logit magnitudes directly. This removes the need for Kimi K2-style QK-Clip when training with the Muon optimizer.

### 1.2 Partial RoPE, Output Inverse Rotation, and Dual-Frequency YaRN Config

DeepSeek-V4 applies interleaved-pair Partial RoPE (pairing adjacent even and odd channels) only to the trailing $d_r = 64$ dimensions of each $c = 512$-dim query and KV entry.

Sharing `K = V` creates one side effect. Each Key needs rotation by $\mathbf{R}_{p_s}$ to encode relative position. Because the same rotated vector acts as Value, the trailing 64 channels of raw attention output inherit absolute rotation phases $\mathbf{R}_{p_s}$:

$$
\mathbf{o}_{t,i}^{\mathrm{rot,raw}} = \sum_{s} \alpha_{t,s}^{(i)}\, \mathbf{R}_{p_s}\, \mathbf{c}_{s}^{\mathrm{rot}}
$$

At $1\text{M}$ context, absolute rotation phases hurt translational generalization in downstream linear layers. DeepSeek-V4 applies an inverse rotation $\mathbf{R}_{-t} = \mathbf{R}_{t}^\top$ to the trailing 64 channels of each head's output right after core attention, matching `apply_rotary_emb(o[..., -rd:], freqs_cis, inverse=True)`:

$$
\mathbf{o}_{t,i}^{\mathrm{rot}} = \mathbf{R}_{-t} \sum_{s} \alpha_{t,s}^{(i)}\, \mathbf{R}_{p_s}\, \mathbf{c}_{s}^{\mathrm{rot}} = \sum_{s} \alpha_{t,s}^{(i)}\, \mathbf{R}_{p_s - t}\, \mathbf{c}_{s}^{\mathrm{rot}}
$$

After inverse rotation, attention logits $(\mathbf{R}_t \mathbf{q}_{t,i}^{\mathrm{rot}})^\top (\mathbf{R}_{p_s} \mathbf{c}_s^{\mathrm{rot}}) = (\mathbf{q}_{t,i}^{\mathrm{rot}})^\top \mathbf{R}_{p_s - t} \mathbf{c}_s^{\mathrm{rot}}$ depend only on relative offset $p_s - t$. The Value-aggregated output's trailing 64 channels also depend strictly on $p_s - t$.

The codebase uses two RoPE frequency setups. Pure SWA layers (`compress_ratio = 0`) use base frequency $\theta = 10{,}000$ with **no YaRN scaling**, since attention never spans more than 128 local tokens.

CSA and HCA layers (`compress_ratio ∈ {4, 128}`) share one YaRN RoPE setup across main queries, local SWA KV, compressed main KV, and indexer Q/K. Parameters are $\theta_{\mathrm{comp}} = 160{,}000$, original context $65{,}536$, and $\mathrm{factor} = 16$ covering $1{,}048{,}576$ positions. The config sets $\beta_{\mathrm{fast}} = 32$, $\beta_{\mathrm{slow}} = 1$, and `attention_factor = 1.0`, omitting YaRN's default `mscale`. Each 0-based compressed block $s$ receives its window's **starting token position** $p_s = s \cdot m$ or $s \cdot m'$.

### 1.3 Learnable Attention Sink and Grouped Output Projection

During core attention normalization, DeepSeek-V4 attaches one learnable FP32 scalar sink logit $z'_h \in \mathbb{R}$ per head. The kernel adds $\exp(z'_h)$ directly into the Softmax denominator without any backing Value vector:

$$
\alpha_{t,s}^{(h)} = \frac{\exp\!\left(z_{t,s}^{(h)}\right)}{\sum_{u \in \mathcal{V}_t} \exp\!\left(z_{t,u}^{(h)}\right) + \exp\!\left(z'_h\right)}
$$

Here $\mathcal{V}_t$ is the union of visible local SWA and compressed KV entries for query $t$. This term acts like a zero-valued virtual slot per head. Effective attention mass $\sum_{u \in \mathcal{V}_t} \alpha_{t,u}^{(h)} \in (0, 1)$ can drop toward $0$ when no distant context is needed, avoiding surplus mass on BOS or early blocks.

Wide heads motivate a low-rank grouped output factorization. In `V4-Pro`, concatenated head outputs span $n_h \cdot c = 128 \times 512 = 65{,}536$ channels. A dense $\mathbf{W}^O \in \mathbb{R}^{65536 \times 7168}$ would take $469.8\text{M}$ parameters per layer, or $28.7\text{B}$ across 61 layers.

DeepSeek-V4 introduces **Grouped Output Projection** to shrink this matrix. It splits $n_h$ heads into $g$ equal groups (`V4-Pro` uses $g=16$ and `V4-Flash` uses $g=8$), keeping 8 heads or 4096 dims per group. A block-diagonal $\mathbf{W}^{O,a}$ projects each group to $d_g = 1024$, and $\mathbf{W}^{O,b}$ maps the concatenated $g \cdot d_g$ vector back to $d$. Output projection parameters fall from $469.8\text{M}$ to $184.5\text{M}$ ($2.55\times$) in `V4-Pro` and from $134.2\text{M}$ to $67.1\text{M}$ ($2.0\times$) in `V4-Flash`.

## 2. CSA (Compressed Sparse Attention): Overlapping Compression and Compressed-Domain Sparse Retrieval

CSA (`c4a` in configs and inference code) provides fine-grained sparse recall over long contexts. It compresses every $m = 4$ tokens into 1 global KV entry and runs a Lightning Indexer with Top-$k$ selection in compressed space. Before core MQA attention, the engine concatenates the selected entries with uncompressed local SWA.

### 2.1 Dual-Stream Overlapping Gated Compressor ($m = 4$)

Splitting a sequence into non-overlapping 4-token blocks can cut phrases or code identifiers at block boundaries. CSA instead applies a **dual-stream overlapping gated compressor** with stride $m = 4$ and receptive field $2m = 8$.

Given $\mathbf{H} \in \mathbb{R}^{n \times d}$, four linear projections produce two candidate KV streams $\mathbf{C}^a, \mathbf{C}^b \in \mathbb{R}^{n \times c}$ and two gate score streams $\mathbf{Z}^a, \mathbf{Z}^b \in \mathbb{R}^{n \times c}$ (paper Eqs. 8–11):

$$
\mathbf{C}^a = \mathbf{H}\mathbf{W}^{aKV},\quad \mathbf{C}^b = \mathbf{H}\mathbf{W}^{bKV},\qquad \mathbf{Z}^a = \mathbf{H}\mathbf{W}^{aZ},\quad \mathbf{Z}^b = \mathbf{H}\mathbf{W}^{bZ}
$$

The module adds learnable intra-block positional biases $\mathbf{B}^a, \mathbf{B}^b \in \mathbb{R}^{m \times c}$, named `ape` in code. Compressed block $i$ ($\mathbf{C}_i^{\mathrm{Comp}} \in \mathbb{R}^c$) merges stream $a$ over $[mi,\, m(i+1)-1]$ with stream $b$ over $[m(i-1),\, mi-1]$ using channel-wise Softmax pooling across all $2m = 8$ positions:

$$
\left[\mathbf{S}^a_{mi:m(i+1)-1};\, \mathbf{S}^b_{m(i-1):mi-1}\right] = \operatorname{Softmax}_{\text{row}}\!\left(\left[\mathbf{Z}^a_{mi:m(i+1)-1} + \mathbf{B}^a;\; \mathbf{Z}^b_{m(i-1):mi-1} + \mathbf{B}^b\right]\right)
$$

$$
\mathbf{C}_i^{\mathrm{Comp}} = \sum_{j=mi}^{m(i+1)-1} \mathbf{S}_j^a \odot \mathbf{C}_j^a + \sum_{j=m(i-1)}^{mi-1} \mathbf{S}_j^b \odot \mathbf{C}_j^b
$$

At $i = 0$ there is no prior window, so setting $\mathbf{Z}^b_{-m:-1} = -\infty$ and $\mathbf{C}^b_{-m:-1} = 0$ restricts normalization to the block's own $m$ tokens. Each token feeds two consecutive blocks via streams $a$ and $b$. Output length therefore remains strictly $\lfloor n / m \rfloor = n / 4$ despite the $2m = 8$ receptive field.

> [!NOTE] Paper Notation vs. Channel Concatenation Order in Official Code
> In `DeepSeek-V4-Pro/inference/model.py` (`Compressor.overlap_transform`) and `huggingface/transformers` (`compress_kv`), both streams live in one $2c$-wide tensor. **The first half `[:c]` holds the preceding overlapping window** (stream $b$), and **the second half `[c:]` holds the current window** (stream $a$). Pooling always runs in FP32, followed by `RMSNorm(c)`, trailing 64-dim RoPE at start position $i \cdot m$, and quantization into KV Cache.

### 2.2 Compressed-Domain Lightning Indexer and FP4 Quantization

On top of $\mathbf{C}^{\mathrm{Comp}} \in \mathbb{R}^{(n/m)\times c}$, CSA deploys a Lightning Indexer in compressed space. It keeps DSA's scoring form while adding two changes for $1\text{M}$ context.

#### Dedicated Compressed Index Keys

The indexer owns a separate overlapping compressor of width $c^I = 128$, using the same $m = 4$ overlap, `RMSNorm(128)`, and Partial RoPE. It produces single-head shared compressed index keys $\mathbf{K}^{\mathrm{IComp}} \in \mathbb{R}^{(n/m) \times c^I}$. Indexer queries $\mathbf{q}_{t,1\dots n_h^I}^I$ ($n_h^I = 64$) project from the main attention's shared low-rank latent $\mathbf{c}_t^Q$ via $\mathbf{W}^{IUQ}$.

#### Hadamard Rotation, MXFP4 Dot Products, and BF16 Index Scores

After post-training QAT, $\mathbf{q}_{t,h}^I$ and $\mathbf{K}_s^{\mathrm{IComp}}$ pass through fast Hadamard rotation to spread channel outliers. The kernel caches, loads, and dot-multiplies them in OCP MXFP4 (E2M1 with one UE8M0 scale per 32 channels). Aggregation weights $\mathbf{w}_t^I = \mathbf{h}_t \mathbf{W}^w$ scale by $(c^I)^{-1/2} (n_h^I)^{-1/2}$:

$$
I_{t,s} = \sum_{h=1}^{n_h^I} w_{t,h}^I \cdot \mathrm{ReLU}\!\left(\mathbf{q}_{t,h}^I \cdot \mathbf{K}_s^{\mathrm{IComp}}\right), \qquad \mathcal{C}_t^{\mathrm{SprsComp}} = \left\{\mathbf{C}_s^{\mathrm{Comp}} \;\middle|\; I_{t,s} \in \mathrm{Top}\text{-}k\!\left(I_{t,:}\right)\right\}
$$

Paper Section 4.2.1 reports that quantizing scores $I_{t,:}$ from FP32 to BF16 speeds up Top-$k$ selection by $2\times$ while preserving $99.7\%$ KV entry recall.

Combining $4\times$ sequence compression with FP4 QK lowers a single CSA layer's effective FP8 indexer compute at $1\text{M}$ context to $1/8$ that of DSA. Because only about half of all layers are CSA, total indexing compute drops by more than an order of magnitude.

### 2.3 Local SWA Concatenation and Strict Causal Boundary

Compressed block $\mathbf{C}_s^{\mathrm{Comp}}$ pools all $m$ tokens in $[sm,\, (s+1)m - 1]$. An incomplete block containing query $t$ cannot be visible to $t$ without leaking future tokens. Under 0-based indexing, query $t$ attends only to **closed blocks** whose last token does not exceed $t$:

$$
(s + 1)m - 1 \le t \quad\Longleftrightarrow\quad s < \left\lfloor \frac{t + 1}{m} \right\rfloor
$$

The paper writes $s < \lfloor t / m \rfloor$ using 1-based positions. In 0-based code across official `model.py`, `transformers`, and `vLLM`, implementations strictly enforce `s < (t + 1) // m`. For $m = 4$, block 0 spans tokens $0\dots 3$. It stays closed out at $t = 0, 1, 2$ with sentinel `-1`, and becomes causally visible at $t = 3$.

This boundary explains why every CSA and HCA layer attaches an **uncompressed local SWA ($n_{\mathrm{win}} = 128$) branch**. Local SWA covers the causal blind spot inside the currently open block (up to $m - 1$ or $m' - 1$ tokens) and preserves single-token resolution for local syntax. Before core MQA, the engine concatenates local SWA KV and selected compressed KV along the sequence axis so they share Sink Softmax and inverse rotation.

![DeepSeek-V4 layer interleaving and end-to-end attention dataflow comparison between CSA and HCA](./assets/deepseek-v4-csa-hca-architecture.svg)

## 3. HCA (Heavily Compressed Attention): Dense Global Context at High Compression

With CSA layers alone, each layer reads at most $k = 1024$ (Pro) or $512$ (Flash) 4-token blocks at $1\text{M}$ context. That covers only $4\text{K}$ or $2\text{K}$ distant tokens and relies entirely on indexer selection. On cross-document summarization, global statistics, or multi-hop aggregation, sparse layers cannot recover a key passage missed by the indexer.

### 3.1 Non-Overlapping Heavy Compressor ($m' = 128$) Without an Indexer

HCA (`c128a`) takes the opposite trade-off: **high $m' = 128$ compression in exchange for dense, indexer-free full-context coverage**.

HCA removes CSA's dual-stream overlap. It applies single-stream projections $\mathbf{C} = \mathbf{H}\mathbf{W}^{KV} \in \mathbb{R}^{n \times c}$ and $\mathbf{Z} = \mathbf{H}\mathbf{W}^{Z} \in \mathbb{R}^{n \times c}$ with one bias $\mathbf{B} \in \mathbb{R}^{m' \times c}$ for gated Softmax pooling over non-overlapping 128-token windows (paper Eqs. 18–21):

$$
\mathbf{S}_{m'i : m'(i+1)-1} = \operatorname{Softmax}_{\text{row}}\!\left(\mathbf{Z}_{m'i : m'(i+1)-1} + \mathbf{B}\right), \qquad \mathbf{C}_i^{\mathrm{Comp}} = \sum_{j=m'i}^{m'(i+1)-1} \mathbf{S}_j \odot \mathbf{C}_j
$$

Compressing sequence length by $128\times$ leaves only $8{,}192$ entries even at $1\text{M}$ ($1{,}048{,}576$ tokens). Running dense MQA across $8{,}192$ single-head slots requires no indexer weights, index cache, or Top-$k$ operator. Like CSA, HCA concatenates an uncompressed 128-token local SWA branch to cover the incomplete tail block.

### 3.2 Side-by-Side Comparison of CSA and HCA

The table below contrasts both global attention mechanisms built on DeepSeek-V4's Shared K=V base:

| Dimension | CSA (Compressed Sparse Attention, `c4a`) | HCA (Heavily Compressed Attention, `c128a`) |
| :--- | :--- | :--- |
| Compression ratio | $m = 4$ (1M → 262,144 blocks) | $m' = 128$ (1M → 8,192 blocks) |
| Compression window | Dual-stream overlapping (RF $2m = 8$, stride $4$, $C^a/C^b$) | Single-stream non-overlapping (RF $m' = 128$, stride $128$) |
| Compressor projection width | `wkv`/`wgate`: $2c = 1024$ (+ indexer compressor $2c^I = 256$) | `wkv`/`wgate`: $c = 512$, no indexer |
| Global access pattern | Lightning Indexer (MXFP4) + Top-$k$ sparse gather | Dense MQA across all closed compressed blocks |
| Entries attended per step @1M | $n_{\mathrm{win}} + k = 128 + 1024 = 1{,}152$ (Pro) / $640$ (Flash) | $n_{\mathrm{win}} + L/m' = 128 + 8{,}192 = 8{,}320$ |
| Amortized global KV / layer / tok | $(584 + 68) / 4 = 163.0\text{ B/tok}$ | $584 / 128 = 4.56\text{ B/tok}$ |
| Functional role | Fine-grained retrieval, exact facts, code symbol recall | Exhaustive global summary & low-memory coarse coverage |

## 4. Layer Interleaving, KV Cache Budget, and 1M Decode Compute Accounting

### 4.1 Verified Layer Schedules and Specs for V4-Pro vs. V4-Flash

Checking `compress_ratios` in the official HuggingFace `config.json` files and `DeepseekV4Config` in `transformers` shows one scheduling difference between the two V4 models.

`DeepSeek-V4-Pro` has 61 main layers plus 1 MTP layer, with `compress_ratios` set to `[128, 128, 4, 128, 4, 128, ..., 4]` and `0` for MTP. Layers 0–1 start directly with **HCA**, and Layers 2–60 alternate `CSA → HCA`. The stack totals **30 CSA + 31 HCA** with zero pure-SWA layers.

`DeepSeek-V4-Flash` has 43 main layers plus 1 MTP layer, with `compress_ratios` set to `[0, 0, 4, 128, 4, 128, ..., 4]` and `0` for MTP. Layers 0–1 start with **pure SWA**, and Layers 2–42 alternate `CSA → HCA`. The stack totals **2 pure SWA + 21 CSA + 20 HCA**.

Placing DeepSeek-V3.2 (DSA), both DeepSeek-V4 models, and DeepSeek-V4.1-Flash (CSA2) side by side shows the progression of attention hyperparameters:

| Spec | DeepSeek-V3.2 (DSA) | DeepSeek-V4-Pro | DeepSeek-V4-Flash | DeepSeek-V4.1-Flash (CSA2) |
| :--- | :---: | :---: | :---: | :---: |
| Total / Active Params | 671B / 37B | 1.6T / 49B | 284B / 13B | 552B / 8B(P) · 16B(D) |
| Model Layers $L$ (+ MTP/DSpark) | 61 (+1) | 61 (+1) | 43 (+1) | 40 (20 Enc + 20 Dec) |
| Layer Mix | 61× DSA-MLA | 31× HCA + 30× CSA | 2× SWA + 21× CSA + 20× HCA | 2× SWA + 38× CSA2 (only 4 store KV) |
| Hidden $d$ / Heads $n_h$ / Dim $c$ | 7168 / 128 / 512+64 | 7168 / 128 / 512 | 4096 / 64 / 512 | 5120 / 64 / 512 |
| Local Window $n_{\mathrm{win}}$ / RoPE $d_r$ | None / 64 | 128 / 64 | 128 / 64 | 128 / 64 |
| Indexer $n_h^I$ / $c^I$ / Top-$k$ | 64 / 128 / 2048 | 64 / 128 / 1024 | 64 / 128 / 512 | 32 / 128 / 512 (+HSI 16K pool) |
| Main KV / Index K Precision | FP8+BF16 / FP8 | FP8+BF16 / MXFP4 | FP8+BF16 / MXFP4 | FP4(E2M1) / MXFP4 |

### 4.2 Exact Per-Token Global KV Cache Byte Budget

Cross-checking DeepSeek-V4 Section 2.3.4 against the `fp8_ds_mla` paged layout in `vllm/models/deepseek_v4/compressor.py` yields exact physical slot sizes.

Each main compressed KV entry spans $c = 512$ channels. The first 448 non-RoPE channels use FP8 E4M3 and take $448\text{ B}$. Seven 1-byte UE8M0 block scales (one per 64 dims) plus $1\text{ B}$ alignment padding take $8\text{ B}$. The trailing 64 RoPE channels stay in BF16 taking $128\text{ B}$. One entry totals **$584\text{ Bytes}$**.

Each indexer compressed key entry spans $c^I = 128$ channels in MXFP4. E2M1 weights take $64\text{ B}$, and four UE8M0 scales (one per 32 dims) take $4\text{ B}$. One entry totals **$68\text{ Bytes}$**.

Summing sequence-scaling **global KV Cache** across all layers excludes constant-size SWA and tail-block State Cache.

DeepSeek-V3.2 with 61 DSA layers takes $61 \times (656 + 132) = \mathbf{48{,}068\text{ B/token}}$. At $1\text{M}$ context, that occupies $50.40\text{ GB}$, or $46.94\text{ GiB}$.

DeepSeek-V4-Pro with 30 CSA and 31 HCA layers takes:

$$
\frac{30 \times (584 + 68)}{4} + \frac{31 \times 584}{128} = 4{,}890 + 141.44 = \mathbf{5{,}031.4\text{ B/token}}
$$

At $1\text{M}$ context, V4-Pro global KV uses **$5.28\text{ GB}$**, or $4.91\text{ GiB}$. That is **$10.5\%$** of V3.2, a $9.55\times$ reduction. It also equals **$2.01\%$** of a 61-layer BF16 GQA8 model ($249{,}856\text{ B/token}$), matching the paper's "10% of KV cache vs V3.2" and "~2% of BF16 GQA8" figures.

DeepSeek-V4-Flash with 2 SWA, 21 CSA, and 20 HCA layers takes:

$$
\frac{21 \times (584 + 68)}{4} + \frac{20 \times 584}{128} = 3{,}423 + 91.25 = \mathbf{3{,}514.25\text{ B/token}}
$$

At $1\text{M}$ context, V4-Flash global KV uses **$3.68\text{ GB}$**, or $3.43\text{ GiB}$, which is **$7.3\%$** of V3.2 ($13.68\times$ smaller). This matches the exact `3,514 B/token` and `13.7×` reduction vs. V3.2 reported in V4.1 Figure 1(b).

This byte breakdown exposes one clear imbalance. Across both V4-Pro and V4-Flash, CSA layers consume over $97\%$ of all global KV Cache: $4{,}890 / 5{,}031.4 = 97.2\%$ in Pro and $3{,}423 / 3{,}514.25 = 97.4\%$ in Flash. HCA accounts for under $3\%$. That concentration directly motivated cross-layer sharing in V4.1-Flash.

### 4.3 1M Single-Token Decode FLOPs Budget and Long-Context Benchmarks

The table below counts $2 \times \text{MACs}$ for single-token decode at $L = 1{,}048{,}576$ across the full model. Equivalent FP8 totals follow paper Figure 1 weights: BF16 core attention is $2\times$ FP8, V3.2 FP8 indexer is $1\times$, and V4 FP4 indexer is $0.5\times$.

| Model ($L = 1\text{M}$ Single Decode Step) | Raw Indexer FLOPs (Precision) | Raw Core Attention FLOPs (CSA / HCA) | Global KV Cache (@1M) | Total Eq-FP8 FLOPs (incl. Active Model) | Relative to V3.2 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **DeepSeek-V3.2 (DSA, 61L)** | $1{,}048.0\text{ G}$ (FP8) | $34.8\text{ G}$ (Sparse MLA) | $50.40\text{ GB}$ | $\approx 1{,}157\text{–}1{,}192\text{ G}$ | $1.00\times$ |
| **DeepSeek-V4-Pro (61L)** | $128.8\text{ G}$ (FP4) | $9.1\text{ G}$ (CSA) + $67.6\text{ G}$ (HCA) | $5.28\text{ GB}$ | $\approx 316\text{ G}$ (w/ 49B active) | **$27\%$ ($\downarrow 3.7\times$)** |
| **DeepSeek-V4-Flash (43L)** | $90.2\text{ G}$ (FP4) | $1.8\text{ G}$ (CSA) + $21.8\text{ G}$ (HCA) | $3.68\text{ GB}$ | $\approx 118\text{ G}$ (w/ 13B active) | **$10\%$ ($\downarrow 9.8\times$)** |
| **DeepSeek-V4.1-Flash (40L)** | $22.0\text{ G}$ (FP4, w/ HSI) | $3.2\text{ G}$ (38× CSA2 + 2× SWA) | $0.93\text{ GB}$ | Paper curve: only $+25\%$ from 4K→1M | — |

At $1\text{M}$ decode on `V4-Pro`, the 31 HCA layers spend $67.6\text{ G}$ BF16 FLOPs, equal to $135.2\text{ G}$ eq-FP8. That exceeds all 30 CSA indexers combined ($64.4\text{ G}$ eq-FP8), because HCA's $L/128 = 8{,}192$ entries still scale linearly with $L$. That linear tail is why V4.1-Flash drops HCA and introduces the Hierarchical Sparse Indexer (HSI).

Unified internal base evaluations and Max-mode 1M context benchmarks in the paper report quality scores alongside these cost reductions.

On LongBench-V2 (1-shot Base), `DeepSeek-V3.2-Base` scores `40.2`, `DeepSeek-V4-Flash-Base` (13B active) rises to `44.7`, and `DeepSeek-V4-Pro-Base` reaches `51.5`.

On OpenAI MRCR 1M (MMR) and CorpusQA 1M (ACC) under uniform re-evaluation, `DeepSeek-V4-Pro-Max` scores `83.5` and `62.0`. It places ahead of `Gemini-3.1-Pro-High` at `76.3` / `53.8` and behind `Claude-Opus-4.6-Max` at `92.9` / `71.7`. The paper's MRCR length curve stays flat up to $128\text{K}$ and decays noticeably past $128\text{K}$, while remaining above `Gemini-3.1-Pro-High` at $1\text{M}$.

## 5. Training Strategy, Inference Cache Management, and Upstream Implementations

### 5.1 Context Extension, Two-Stage Sparsity Switch, and FP4 QAT

Sections 3.3 and 4.2 of the DeepSeek-V4 paper detail the training and quantization choices tied directly to hybrid attention.

#### Staged Context Extension and Two-Stage Sparsity Switch

`V4-Flash` pre-trains on 32T tokens at a max batch size of 75.5M tokens. `V4-Pro` pre-trains on 33T tokens at a max batch size of 94.4M tokens. Both extend sequence length across `4K → 16K → 64K → 1M` using sample-level attention masking.

On `V4-Flash`, the first 1T tokens run dense attention. Upon entering 64K, a short warm-up trains the CSA Lightning Indexers before sparse training runs for the rest of the schedule. `V4-Pro` follows the same two-stage transition with a longer initial dense phase.

#### Post-Training FP4 QAT and Deterministic Kernels

Post-training replaces mixed RL with full-vocabulary multi-teacher on-policy distillation (OPD) and introduces MXFP4 QAT across MoE routed expert weights and the CSA indexer QK path. Inference and RL rollout execute native FP4 weights and indexer dot products. Backward passes exploit FP8 E4M3's two extra exponent bits over FP4 E2M1 to dequantize losslessly onto the FP8 training pipeline.

To avoid `atomicAdd` non-determinism during sparse attention backward, training kernels allocate per-SM gradient accumulation buffers followed by deterministic global reduction. Decoding uses dual single-SM and multi-SM kernels to maintain bitwise batch invariance.

### 5.2 Heterogeneous Serving KV Cache Split and Disk Prefix Caching

Hybrid attention breaks classic PagedAttention's assumption that every layer stores the same tokens per page with one eviction policy. CSA emits 1 compressed KV plus 1 index key per 4 tokens, and HCA emits 1 compressed KV per 128 tokens. SWA keeps only the latest 128 uncompressed tokens. Incomplete trailing blocks under $m$ or $m'$ must also retain raw compression states `kv_state` and `score_state`.

Paper Section 3.5.1 splits GPU memory into two heterogeneous pools.

The first pool is **State Cache**, allocated at a fixed size per request. It holds every layer's 128-token SWA window ($\approx 4.35\text{ MiB}$ for Pro, $3.07\text{ MiB}$ for Flash) and incomplete CSA/HCA tail-block FP32 states ($\approx 17.84\text{ MiB}$ for Pro, $11.64\text{ MiB}$ for Flash). Like SSM state, this allocation does not grow toward $1\text{M}$.

The second pool is **Paged KV Cache**, logically aligned to $\operatorname{lcm}(m, m')$. Each logical page covers $\operatorname{lcm}(4, 128) = 128$ raw tokens or an integer multiple. One page holds $k_1 = 32$ CSA main KV and index-key entries alongside $k_2 = 1$ HCA main KV entry. Sparse attention kernels and page layouts align so all layers share one logical block table despite differing physical entry counts.

![CSA overlapping compression causal visibility boundary and serving-side heterogeneous State Cache and Paged KV Cache layout](./assets/deepseek-v4-causal-boundary-and-cache.svg)

For SSD-backed prefix caching, compressed CSA/HCA KV is small enough to persist in full. On a prefix hit, the engine loads all closed blocks and recomputes only the incomplete tail tokens. Storage pressure comes from per-layer uncompressed SWA KV, whose full footprint is roughly $8\times$ larger than compressed global KV. Paper Section 3.5.2 evaluates three persistence policies.

**Full SWA Caching** persists SWA KV for every token. It avoids recomputation on hits, yet creates heavy SSD write amplification even though hits only read the trailing $n_{\mathrm{win}}$ tokens.

**Periodic Checkpointing** saves one $n_{\mathrm{win}}$-token SWA snapshot every $p$ tokens. Hits load the nearest snapshot and recompute the remaining tail, trading space against compute through $p$.

**Zero SWA Caching** never persists SWA KV. Because each layer's SWA depends on the previous layer's last $n_{\mathrm{win}}$ tokens, exact recovery across $L$ layers must recompute the last $n_{\mathrm{win}} \cdot L$ prefix tokens, such as $61 \times 128 = 7{,}808$ tokens.

### 5.3 Cross-Rank Context Parallelism and Variable-Length Sequence Packing Constraints

In ultra-long-context training, Context Parallelism (CP) shards sequences evenly across ranks, giving each rank $s$ contiguous tokens. Sequence packing also concatenates variable-length documents to eliminate padding waste. Combining both creates two boundary hazards for CSA and HCA.

First, compression windows can straddle CP ranks. An $m$- or $m'$-token block, together with CSA's overlapping lookback window, can span the end of rank $i$ and the start of rank $i + 1$.

Second, packing produces uneven compressed lengths across ranks. Packed documents must compress independently without mixing KV across boundaries. Incomplete tails shorter than $m$ or $m'$ at each document's end drop out of global KV and stay covered by local SWA. Each rank therefore emits fewer than $s / m$ compressed entries, with mismatched counts across ranks.

DeepSeek-V4 Section 3.4.3 resolves both issues with **two-phase CP communication**. In Phase 1, rank $i$ sends only its trailing $m$ or $m'$ uncompressed KV entries point-to-point to rank $i + 1$. Rank $i + 1$ concatenates them with its local $s$ tokens and compresses locally into a fixed-length $s/m + 1$ intermediate tensor with minor placeholder padding.

In Phase 2, all CP ranks run `All-Gather` over compressed entries. A fused `select-and-pad` kernel repacks valid blocks by document boundaries into a regular tensor of length $\texttt{cp\_size} \cdot (s/m)$ with tail padding. Pipelines pairing CP and packing must align document cuts and track local sample start and end offsets. They must also enforce intra-document masks over compressed block indices to prevent cross-document leakage or load skew.

### 5.4 Upstream Open-Source Framework Verification

As of December 11, 2026, DeepSeek-V4's CSA/HCA attention and compressors have landed in the official release and three major open-source stacks.

#### Official Reference (`deepseek-ai/DeepSeek-V4-Pro/inference/`)

`model.py` implements `Compressor`, `Indexer`, and `Attention`. `Compressor` includes `overlap_transform` and incremental `kv_state`/`score_state` decode buffers. `Indexer` adds Hadamard rotation and simulated FP4 quantization, while `Attention` implements Shared K=V, Sink, output inverse rotation, and Grouped `wo_a`/`wo_b`. `kernel.py` uses TileLang for blockwise FP8/FP4 quantization, `fp8_gemm`, and Online Softmax `sparse_attn_kernel` with `attn_sink`.

#### `huggingface/transformers` (`main` @ `62de98cebe`, 2026-12-11)

`src/transformers/models/deepseek_v4/configuration_deepseek_v4.py` and `modeling_deepseek_v4.py` provide native `DeepseekV4Attention`, `DeepseekV4Compressor`, `DeepseekV4Indexer`, and `DeepseekV4GroupedLinear`. `DeepseekV4CSACache` and `DeepseekV4HCACache` maintain incremental tail buffers. The reference notes that 1D packed compression is not supported yet and maps legacy `compress_ratios` through `layer_types`.

#### `vllm-project/vllm` (`main` @ `c10037c814`, 2026-12-11)

`vllm/models/deepseek_v4/compressor.py` and `attention.py` implement `DeepseekCompressor` and `CompressorStateCache`. C4 tail states (`block_size=4`) and C128 states (`block_size=8`) share `SlidingWindowManager` page tables, while `_get_c128_boundary` skips compression unless a 128-token boundary is crossed. CUDA runs CuTeDSL fused compression and quantization kernels for `head_dim=512`, while the indexer and non-CUDA targets fall back to Triton. The stack also supports the 584B `fp8_ds_mla` layout and a ROCm SWA bounded replay toggle.

#### `sgl-project/sglang` (`main` @ `877d06316e`, 2026-12-11)

`python/sglang/srt/models/deepseek_v4.py`, `srt/layers/attention/dsv4/{compressor.py,indexer.py}`, and JIT CUDA kernels under `kernels/jit/csrc/deepseek_v4/` cover both V4 and V4.1. Dedicated kernels include `c4_v2.cuh`, `c128_v2.cuh`, `c128_online_v2.cuh`, `fp4_indexer_rope.cuh`, `wo_a_fused.cuh`, and `deepseek_v4_replay_tail.py`.

#### `deepseek-ai/FlashMLA` and `DeepGEMM`

`FlashMLA` (`98cea9223f`) and `DeepGEMM` (`09e7d8e7ed`) focus on low-level sparse MLA/MQA logits kernels, MegaMoE, and Mega-mHC. High-level V4 `Compressor` logic lives in upper serving engines: vLLM, SGLang, and DeepSeek's internal stack.

## 6. Evolution Notes: From V4 (CSA + HCA) to V4.1-Flash (CSA2)

Five months after DeepSeek-V4, DeepSeek-V4.1-Flash (`arXiv:2609.19969`) unified attention into one design. With 552B language parameters (8B prefill / 16B decode active), it drops the CSA + HCA mix for pure **CSA2** (Compressed Sparse Attention 2). Global KV Cache drops from V4-Flash's $3{,}514\text{ B/token}$ to $890\text{ B/token}$ ($3.95\times$ smaller), and SSD persisted cache drops to roughly $1/8$.

This shift follows the three multiplicative axes of KV compression. First is **entry size**, where GQA, MLA, and Shared K=V MQA shrink each token's KV into one narrow, low-bit vector. Second is **sequence length**, targeted by DeepSeek-V4's CSA ($m = 4$) and HCA ($m' = 128$). Third is **layer sharing**, which V4 left untouched. All 30 or 21 CSA layers stored independent KV and index keys, consuming over $97\%$ of global KV. Meanwhile, HCA still incurred linear-in-$L$ dense compute at $1\text{M}$, and SWA took nearly half of SSD persistence capacity.

![Four-generation DeepSeek attention evolution and per-token global KV Cache byte budgets from V1 through V4.1-Flash](./assets/deepseek-attention-evolution-kv-budget.svg)

DeepSeek-V4.1-Flash targets those residual bottlenecks with four coordinated changes.

#### Three-Mode Static Cross-Layer Reuse in Pure CSA2 (`Full` / `Reindex` / `Reuse`)

The 40-layer Causal Encoder-Decoder (CED) splits into 20 Encoder and 20 Decoder layers, starting with 2 pure SWA layers. The 18 Encoder CSA2 layers use $m = 2$ in 3 groups of 6 (`1 Full + 5 Reuse`). The 20 Decoder layers run lossless $m = 1$ CSA2 projecting KV from Encoder Layer 20. They form 5 groups of 4: `1 Full + 3 Reuse` for the first group, and `1 Reindex + 3 Reuse` for the other 4 groups.

Only 4 `Full` layers (`kv_source_layer_ids = [2, 8, 14, 20]`) produce and store global KV and index keys. `Reindex` layers reuse upstream global KV and index keys while recomputing Top-$k$. `Reuse` layers reuse Top-$k$ indices as well, while every layer keeps its own queries and local SWA.

#### Simpler Compressor and Indexer

CSA2 drops CSA's $2m$ overlapping compression and intra-block `ape` biases. It projects index keys directly from the main KV latent instead of running a second hidden-state compressor. V4.1-Flash also pre-trains sparsely from scratch at 64K without a dense warm-up phase and extends to 1M at 34T tokens.

#### Hierarchical Sparse Indexer (HSI)

Running full $1\text{M}$ scans at every Decoder `Reindex` layer is expensive. Layer 20, the first Decoder `Full` layer, max-pools its full-range scores in 8-position blocks to pick Top-2,048 blocks, yielding $16{,}384$ shared candidates. The 4 downstream `Reindex` layers (Layers 24/28/32/36) score only inside that constant 16K pool to pick Top-512. This bounds deeper indexer complexity to $O(1)$ and holds total single-step decode FLOPs growth to about $+25\%$ across a $256\times$ jump from 4K to 1M.

#### FP4 Main KV Cache and SWA Bounded Replay

`RMSNorm(512)` plus norm-preserving RoPE bounds main KV magnitudes below $\sqrt{512} \approx 22.6$, measuring roughly $10$ in training. V4.1-Flash therefore quantizes all 512 post-RoPE dims in post-training to scale-free E2M1 with one E4M3 scale per 16 channels, taking $256 + 32 = 288\text{ B/entry}$. Across 4 source layers plus $68\text{ B}$ MXFP4 index keys, the exact byte total is:

$$
\underbrace{3 \times \frac{288 + 68}{2}}_{\text{3 Encoder Full layers }(m=2)} + \underbrace{1 \times \frac{288 + 68}{1}}_{\text{1 Decoder Full layer }(m=1)} = 534 + 356 = \mathbf{890\text{ B/token}}
$$

For persistence, V4.1 stops writing SWA KV to SSD and places it in a short-TTL host DRAM pool instead. On a miss, it replaces V4's expensive $L \cdot n_{\mathrm{win}}$ exact recomputation with **SWA Bounded Replay**, replaying only the trailing $n_{\mathrm{win}} = 128$ prefix tokens (simulated in post-training). Persisted KV volume drops to roughly $1/8$ of V4-Flash.

Comparing V4 against V4.1-Flash shows a clear shift in priorities. V4 proved million-token feasibility along the sequence axis via `CSA + HCA`, while keeping independent per-layer KV storage, overlapping compressors, and linear-cost HCA core attention. V4.1-Flash shifts compression to cross-layer sharing, FP4 quantization, and constant-pool hierarchical indexing. Relaxing Decoder sequence compression back to lossless $m = 1$ yields a smaller global KV footprint ($890\text{ B}$ vs. $3{,}514\text{ B}$) and a flatter $1\text{M}$ decode compute curve.

## 7. Minimal Verifiable NumPy Reference Implementation and Numerical Invariants

The standalone NumPy script below implements DeepSeek-V4's core hybrid attention path. It covers interleaved Partial RoPE with output inverse rotation and a `KVCompressor` supporting overlapping CSA, non-overlapping HCA, and incremental tail buffers. It also implements the compressed-domain Lightning Indexer, SWA concatenation, Learnable Attention Sink, and grouped output projection.

The script asserts five numerical invariants:

1. Strict causal isolation: perturbing future tokens even inside an incomplete compression block produces exactly $0$ change in prefix outputs and all causally visible index scores.
2. Equivalence between Prefill and incremental Decode: for both overlapping CSA and non-overlapping HCA, token-by-token decoding with tail buffers matches full-sequence prefill within $< 10^{-5}$.
3. Relative-position shift invariance from output inverse RoPE: shifting position offsets by any integer multiple of the compression ratio leaves attention weights and final outputs invariant.
4. Sink Softmax properties: total attention weight stays strictly below $1$ and decreases monotonically as `attn_sink` increases.
5. Grouped output projection parameter reduction: block-diagonal `wo_a` plus `wo_b` strictly uses fewer parameters than a dense $\mathbf{W}^O$.

To keep core equations readable, this minimal reference runs in FP32. It omits production YaRN interpolation, Hadamard transforms, and FP8/MXFP4 block quantization.

```python title="deepseek_v4_csa_hca_reference.py"
from typing import Optional, Tuple

import numpy as np


def rms_norm(x: np.ndarray, weight: Optional[np.ndarray] = None, eps: float = 1e-6) -> np.ndarray:
    """RMSNorm along the last axis; supports weighted and unweighted modes."""
    x_f32 = x.astype(np.float32)
    inv_rms = 1.0 / np.sqrt(np.mean(x_f32 * x_f32, axis=-1, keepdims=True) + eps)
    out = x_f32 * inv_rms
    return out if weight is None else out * weight.astype(np.float32)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax handling all -inf slices cleanly."""
    x_max = np.max(x, axis=axis, keepdims=True)
    safe_max = np.where(np.isfinite(x_max), x_max, 0.0)
    exp_x = np.where(np.isfinite(x), np.exp(x - safe_max), 0.0)
    denom = np.sum(exp_x, axis=axis, keepdims=True)
    return np.where(denom > 0.0, exp_x / np.maximum(denom, 1e-30), 0.0)


def build_rope_cos_sin(
    positions: np.ndarray, rope_dim: int, theta: float = 160000.0
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-pair cos/sin tables of shape [..., rope_dim // 2]."""
    inv_freq = 1.0 / (theta ** (np.arange(0, rope_dim, 2, dtype=np.float32) / rope_dim))
    angles = positions.astype(np.float32)[..., None] * inv_freq
    return np.cos(angles), np.sin(angles)


def apply_partial_rope(
    x: np.ndarray, cos: np.ndarray, sin: np.ndarray, inverse: bool = False
) -> np.ndarray:
    """Apply interleaved-pair Partial RoPE on the trailing rope_dim channels."""
    rope_dim = cos.shape[-1] * 2
    x_pass = x[..., :-rope_dim]
    x_rot = x[..., -rope_dim:]
    x_even = x_rot[..., 0::2]
    x_odd = x_rot[..., 1::2]
    s = -sin if inverse else sin
    y_even = x_even * cos - x_odd * s
    y_odd = x_even * s + x_odd * cos
    y_rot = np.empty_like(x_rot)
    y_rot[..., 0::2] = y_even
    y_rot[..., 1::2] = y_odd
    return np.concatenate([x_pass, y_rot], axis=-1)


class KVCompressor:
    """DeepSeek-V4 gated KV compressor supporting overlapping CSA (m=4) and non-overlapping HCA."""

    def __init__(
        self,
        d_model: int,
        head_dim: int,
        rope_dim: int,
        compress_ratio: int,
        overlap: bool,
        rng: np.random.Generator,
        rope_theta: float = 160000.0,
    ) -> None:
        self.head_dim = head_dim
        self.rope_dim = rope_dim
        self.ratio = compress_ratio
        self.overlap = overlap
        self.coff = 2 if overlap else 1
        self.rope_theta = rope_theta

        scale = d_model ** -0.5
        self.w_kv = rng.normal(0.0, scale, (d_model, self.coff * head_dim)).astype(np.float32)
        self.w_gate = rng.normal(0.0, scale, (d_model, self.coff * head_dim)).astype(np.float32)
        self.ape = rng.normal(0.0, 0.05, (compress_ratio, self.coff * head_dim)).astype(np.float32)
        self.norm_weight = np.ones((head_dim,), dtype=np.float32)

    def _finalize_block(self, raw_block: np.ndarray, start_pos: np.ndarray) -> np.ndarray:
        normed = rms_norm(raw_block, self.norm_weight)
        cos, sin = build_rope_cos_sin(start_pos, self.rope_dim, self.rope_theta)
        return apply_partial_rope(normed, cos, sin, inverse=False)

    def compress_prefill(self, h: np.ndarray, pos_offset: int = 0) -> Tuple[np.ndarray, dict]:
        """Compress a contiguous prefill sequence [L, D] and return (compressed_kv, tail_state)."""
        seq_len = h.shape[0]
        r, d = self.ratio, self.head_dim
        n_blocks = seq_len // r
        cutoff = n_blocks * r
        rem = seq_len - cutoff

        kv = h @ self.w_kv
        gate = h @ self.w_gate

        if n_blocks > 0:
            kv_b = kv[:cutoff].reshape(n_blocks, r, self.coff * d)
            gate_b = gate[:cutoff].reshape(n_blocks, r, self.coff * d) + self.ape[None, :, :]
            if self.overlap:
                # Matches official model.py & transformers: [:d] = prev window, [d:] = curr window.
                kv_win = np.zeros((n_blocks, 2 * r, d), dtype=np.float32)
                gate_win = np.full((n_blocks, 2 * r, d), -np.inf, dtype=np.float32)
                kv_win[:, r:, :] = kv_b[:, :, d:]
                gate_win[:, r:, :] = gate_b[:, :, d:]
                if n_blocks > 1:
                    kv_win[1:, :r, :] = kv_b[:-1, :, :d]
                    gate_win[1:, :r, :] = gate_b[:-1, :, :d]
            else:
                kv_win, gate_win = kv_b, gate_b

            weights = softmax(gate_win, axis=1)
            pooled = np.sum(weights * kv_win, axis=1)
            block_starts = pos_offset + np.arange(n_blocks, dtype=np.int64) * r
            compressed = self._finalize_block(pooled, block_starts)
        else:
            compressed = np.zeros((0, d), dtype=np.float32)

        tail_kv = np.zeros((self.coff * r, self.coff * d), dtype=np.float32)
        tail_gate = np.full((self.coff * r, self.coff * d), -np.inf, dtype=np.float32)
        curr_offset = r if self.overlap else 0
        if self.overlap and n_blocks > 0:
            tail_kv[:r] = kv[cutoff - r : cutoff]
            tail_gate[:r] = gate[cutoff - r : cutoff] + self.ape
        if rem > 0:
            tail_kv[curr_offset : curr_offset + rem] = kv[cutoff:]
            tail_gate[curr_offset : curr_offset + rem] = gate[cutoff:] + self.ape[:rem]

        state = {"tail_kv": tail_kv, "tail_gate": tail_gate, "seen": seq_len}
        return compressed, state

    def step_decode(self, h_tok: np.ndarray, state: dict, pos: int) -> Optional[np.ndarray]:
        """Consume one token [D] at 0-based position `pos`; emit a block when (pos + 1) % r == 0."""
        r, d = self.ratio, self.head_dim
        kv = h_tok @ self.w_kv
        gate = h_tok @ self.w_gate + self.ape[pos % r]
        curr_offset = r if self.overlap else 0
        slot = curr_offset + (pos % r)
        state["tail_kv"][slot] = kv
        state["tail_gate"][slot] = gate
        state["seen"] += 1

        if (pos + 1) % r != 0:
            return None

        if self.overlap:
            kv_win = np.concatenate(
                [state["tail_kv"][:r, :d], state["tail_kv"][r:, d:]], axis=0
            )
            gate_win = np.concatenate(
                [state["tail_gate"][:r, :d], state["tail_gate"][r:, d:]], axis=0
            )
            state["tail_kv"][:r] = state["tail_kv"][r:]
            state["tail_gate"][:r] = state["tail_gate"][r:]
        else:
            kv_win = state["tail_kv"][:r]
            gate_win = state["tail_gate"][:r]

        pooled = np.sum(softmax(gate_win, axis=0) * kv_win, axis=0)
        block_start = np.array(pos + 1 - r, dtype=np.int64)
        return self._finalize_block(pooled, block_start)


class DeepSeekV4HybridAttention:
    """Minimal single-layer DeepSeek-V4 Shared-K=V MQA supporting SWA, CSA, and HCA."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim: int,
        rope_dim: int,
        q_lora_rank: int,
        o_groups: int,
        o_lora_rank: int,
        sliding_window: int,
        compress_ratio: int,
        idx_heads: int = 4,
        idx_dim: int = 16,
        idx_topk: int = 2,
        seed: int = 0,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.rope_dim = rope_dim
        self.o_groups = o_groups
        self.o_lora_rank = o_lora_rank
        self.sliding_window = sliding_window
        self.compress_ratio = compress_ratio
        self.idx_heads = idx_heads
        self.idx_dim = idx_dim
        self.idx_topk = idx_topk
        self.scale = head_dim ** -0.5
        self.rope_theta = 160000.0 if compress_ratio > 0 else 10000.0

        self.wq_a = rng.normal(0.0, d_model ** -0.5, (d_model, q_lora_rank)).astype(np.float32)
        self.q_a_norm_w = np.ones((q_lora_rank,), dtype=np.float32)
        self.wq_b = rng.normal(0.0, q_lora_rank ** -0.5, (q_lora_rank, n_heads * head_dim)).astype(np.float32)
        self.wkv = rng.normal(0.0, d_model ** -0.5, (d_model, head_dim)).astype(np.float32)
        self.kv_norm_w = np.ones((head_dim,), dtype=np.float32)
        self.attn_sink = rng.normal(-0.5, 0.2, (n_heads,)).astype(np.float32)

        heads_per_group = n_heads // o_groups
        in_per_group = heads_per_group * head_dim
        self.wo_a = rng.normal(0.0, in_per_group ** -0.5, (o_groups, in_per_group, o_lora_rank)).astype(np.float32)
        self.wo_b = rng.normal(0.0, (o_groups * o_lora_rank) ** -0.5, (o_groups * o_lora_rank, d_model)).astype(np.float32)

        self.compressor: Optional[KVCompressor] = None
        self.idx_compressor: Optional[KVCompressor] = None
        if compress_ratio > 0:
            is_csa = compress_ratio == 4
            self.compressor = KVCompressor(
                d_model, head_dim, rope_dim, compress_ratio, overlap=is_csa, rng=rng, rope_theta=self.rope_theta
            )
            if is_csa:
                self.idx_compressor = KVCompressor(
                    d_model, idx_dim, rope_dim, compress_ratio, overlap=True, rng=rng, rope_theta=self.rope_theta
                )
                self.wiq_b = rng.normal(0.0, q_lora_rank ** -0.5, (q_lora_rank, idx_heads * idx_dim)).astype(np.float32)
                self.wi_w = rng.normal(0.0, d_model ** -0.5, (d_model, idx_heads)).astype(np.float32)

    def _project_q_and_swa_kv(
        self, h: np.ndarray, positions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cos, sin = build_rope_cos_sin(positions, self.rope_dim, self.rope_theta)
        c_q = rms_norm(h @ self.wq_a, self.q_a_norm_w)
        q = (c_q @ self.wq_b).reshape(h.shape[0], self.n_heads, self.head_dim)
        q = rms_norm(q, weight=None)  # unweighted per-head RMSNorm (q_b_norm)
        q = apply_partial_rope(q, cos[:, None, :], sin[:, None, :], inverse=False)

        kv_swa = rms_norm(h @ self.wkv, self.kv_norm_w)
        kv_swa = apply_partial_rope(kv_swa, cos, sin, inverse=False)
        return q, c_q, kv_swa, cos, sin

    def _sink_mqa_and_project(
        self,
        q: np.ndarray,
        kv_all: np.ndarray,
        valid_mask: np.ndarray,
        cos: np.ndarray,
        sin: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        logits = np.einsum("thd,sd->ths", q, kv_all) * self.scale
        logits = np.where(valid_mask[:, None, :], logits, -np.inf)

        sinks = np.broadcast_to(self.attn_sink[None, :, None], (q.shape[0], self.n_heads, 1))
        combined = np.concatenate([logits, sinks], axis=-1)
        probs = softmax(combined, axis=-1)[..., :-1]

        out_heads = np.einsum("ths,sd->thd", probs, kv_all)
        out_heads = apply_partial_rope(out_heads, cos[:, None, :], sin[:, None, :], inverse=True)

        grouped = out_heads.reshape(q.shape[0], self.o_groups, -1)
        inter = np.einsum("tgi,gio->tgo", grouped, self.wo_a)
        out = inter.reshape(q.shape[0], -1) @ self.wo_b
        return out, probs

    def forward_prefill(
        self, h: np.ndarray, pos_offset: int = 0
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        seq_len = h.shape[0]
        positions = pos_offset + np.arange(seq_len, dtype=np.int64)
        q, c_q, kv_swa, cos, sin = self._project_q_and_swa_kv(h, positions)

        t_idx = np.arange(seq_len)[:, None]
        s_idx = np.arange(seq_len)[None, :]
        swa_valid = (s_idx <= t_idx) & (s_idx >= t_idx - self.sliding_window + 1)

        idx_scores_out: Optional[np.ndarray] = None
        if self.compressor is None:
            out, probs = self._sink_mqa_and_project(q, kv_swa, swa_valid, cos, sin)
            return out, probs, None

        comp_kv, _ = self.compressor.compress_prefill(h, pos_offset=pos_offset)
        n_blocks = comp_kv.shape[0]
        complete_blocks = (np.arange(seq_len) + 1) // self.compress_ratio
        b_idx = np.arange(n_blocks)[None, :]
        comp_causal = b_idx < complete_blocks[:, None]

        if self.idx_compressor is not None:
            comp_ik, _ = self.idx_compressor.compress_prefill(h, pos_offset=pos_offset)
            q_i = (c_q @ self.wiq_b).reshape(seq_len, self.idx_heads, self.idx_dim)
            q_i = apply_partial_rope(q_i, cos[:, None, :], sin[:, None, :], inverse=False)
            w_i = (h @ self.wi_w) * (self.idx_dim ** -0.5) * (self.idx_heads ** -0.5)
            raw_dots = np.einsum("thd,sd->ths", q_i, comp_ik)
            idx_scores = np.sum(np.maximum(raw_dots, 0.0) * w_i[:, :, None], axis=1)
            idx_scores = np.where(comp_causal, idx_scores, -np.inf)
            idx_scores_out = idx_scores

            comp_valid = np.zeros_like(comp_causal)
            k_eff = min(self.idx_topk, n_blocks)
            for t in range(seq_len):
                n_vis = int(complete_blocks[t])
                if n_vis == 0 or k_eff == 0:
                    continue
                k_t = min(k_eff, n_vis)
                top_b = np.argsort(-idx_scores[t, :n_vis], kind="stable")[:k_t]
                comp_valid[t, top_b] = True
        else:
            comp_valid = comp_causal

        kv_all = np.concatenate([kv_swa, comp_kv], axis=0)
        valid_mask = np.concatenate([swa_valid, comp_valid], axis=1)
        out, probs = self._sink_mqa_and_project(q, kv_all, valid_mask, cos, sin)
        return out, probs, idx_scores_out

    def forward_step_by_step(self, h: np.ndarray, pos_offset: int = 0) -> np.ndarray:
        """Autoregressive 1-token decode using State Cache + Compressed KV Cache."""
        seq_len = h.shape[0]
        swa_buf, comp_pool, idx_pool = [], [], []
        comp_state = None
        idx_state = None
        if self.compressor is not None:
            _, comp_state = self.compressor.compress_prefill(h[:0], pos_offset=pos_offset)
        if self.idx_compressor is not None:
            _, idx_state = self.idx_compressor.compress_prefill(h[:0], pos_offset=pos_offset)

        outputs = []
        for t in range(seq_len):
            pos = pos_offset + t
            q_t, c_q_t, kv_t, cos_t, sin_t = self._project_q_and_swa_kv(
                h[t : t + 1], np.array([pos], dtype=np.int64)
            )
            swa_buf.append(kv_t[0])
            if len(swa_buf) > self.sliding_window:
                swa_buf.pop(0)
            swa_arr = np.stack(swa_buf, axis=0)

            if self.compressor is None:
                valid = np.ones((1, swa_arr.shape[0]), dtype=bool)
                out_t, _ = self._sink_mqa_and_project(q_t, swa_arr, valid, cos_t, sin_t)
                outputs.append(out_t[0])
                continue

            new_blk = self.compressor.step_decode(h[t], comp_state, pos)
            if new_blk is not None:
                comp_pool.append(new_blk)
            if self.idx_compressor is not None:
                new_ik = self.idx_compressor.step_decode(h[t], idx_state, pos)
                if new_ik is not None:
                    idx_pool.append(new_ik)

            n_vis = len(comp_pool)
            if n_vis == 0:
                kv_all = swa_arr
                valid = np.ones((1, swa_arr.shape[0]), dtype=bool)
            else:
                comp_arr = np.stack(comp_pool, axis=0)
                if self.idx_compressor is not None:
                    ik_arr = np.stack(idx_pool, axis=0)
                    q_i = (c_q_t @ self.wiq_b).reshape(1, self.idx_heads, self.idx_dim)
                    q_i = apply_partial_rope(q_i, cos_t[:, None, :], sin_t[:, None, :], inverse=False)
                    w_i = (h[t : t + 1] @ self.wi_w) * (self.idx_dim ** -0.5) * (self.idx_heads ** -0.5)
                    scores = np.sum(
                        np.maximum(np.einsum("thd,sd->ths", q_i, ik_arr), 0.0) * w_i[:, :, None],
                        axis=1,
                    )[0]
                    k_t = min(self.idx_topk, n_vis)
                    top_b = np.argsort(-scores, kind="stable")[:k_t]
                    comp_valid = np.zeros((1, n_vis), dtype=bool)
                    comp_valid[0, top_b] = True
                else:
                    comp_valid = np.ones((1, n_vis), dtype=bool)
                kv_all = np.concatenate([swa_arr, comp_arr], axis=0)
                valid = np.concatenate([np.ones((1, swa_arr.shape[0]), dtype=bool), comp_valid], axis=1)

            out_t, _ = self._sink_mqa_and_project(q_t, kv_all, valid, cos_t, sin_t)
            outputs.append(out_t[0])
        return np.stack(outputs, axis=0)


def verify_invariants() -> None:
    rng = np.random.default_rng(42)
    seq_len, d_model = 19, 32
    h = rng.normal(0.0, 1.0, (seq_len, d_model)).astype(np.float32)

    csa = DeepSeekV4HybridAttention(
        d_model=d_model, n_heads=8, head_dim=32, rope_dim=8, q_lora_rank=16,
        o_groups=2, o_lora_rank=16, sliding_window=6, compress_ratio=4,
        idx_heads=4, idx_dim=16, idx_topk=2, seed=1,
    )
    hca = DeepSeekV4HybridAttention(
        d_model=d_model, n_heads=8, head_dim=32, rope_dim=8, q_lora_rank=16,
        o_groups=2, o_lora_rank=16, sliding_window=6, compress_ratio=8, seed=2,
    )

    # 1. Strict causality (including inside an incomplete compression block)
    for name, layer in [("CSA", csa), ("HCA", hca)]:
        out_a, _, idx_a = layer.forward_prefill(h)
        cut = 10
        h_pert = h.copy()
        h_pert[cut + 1 :] += 25.0
        out_b, _, idx_b = layer.forward_prefill(h_pert)
        assert np.max(np.abs(out_a[: cut + 1] - out_b[: cut + 1])) == 0.0, f"{name} causality failed"
        if idx_a is not None and idx_b is not None:
            sub_a, sub_b = idx_a[: cut + 1], idx_b[: cut + 1]
            vis = np.isfinite(sub_a)
            assert np.array_equal(vis, np.isfinite(sub_b))
            assert np.max(np.abs(sub_a[vis] - sub_b[vis])) == 0.0

    # 2. Prefill vs step-by-step incremental Decode equivalence
    for name, layer in [("CSA", csa), ("HCA", hca)]:
        out_pre, _, _ = layer.forward_prefill(h)
        out_dec = layer.forward_step_by_step(h)
        assert float(np.max(np.abs(out_pre - out_dec))) < 1e-5, f"{name} prefill/decode mismatch"

    # 3. Output Inverse RoPE restores exact relative-position shift invariance
    out_p0, probs_p0, _ = hca.forward_prefill(h, pos_offset=0)
    out_p1, probs_p1, _ = hca.forward_prefill(h, pos_offset=64)
    assert float(np.max(np.abs(probs_p0 - probs_p1))) < 1e-5
    assert float(np.max(np.abs(out_p0 - out_p1))) < 1e-5

    # 4. Sink Softmax mass < 1 and monotonically decreases as sink logit grows
    _, probs_low, _ = csa.forward_prefill(h)
    assert float(np.max(np.sum(probs_low, axis=-1))) < 1.0
    csa.attn_sink += 4.0
    _, probs_high, _ = csa.forward_prefill(h)
    assert float(np.mean(np.sum(probs_high, axis=-1))) < float(np.mean(np.sum(probs_low, axis=-1)))

    # 5. Grouped output projection parameter reduction
    assert csa.wo_a.size + csa.wo_b.size < csa.n_heads * csa.head_dim * d_model


if __name__ == "__main__":
    verify_invariants()
```

## References

1. DeepSeek-AI. **[DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)**. arXiv:2606.19348, 2026. — Introduces CSA and HCA hybrid attention, Shared K=V MQA, output inverse-rotation Partial RoPE, grouped output projection, two-phase CP communication, and heterogeneous KV Cache / disk prefix caching designs.
2. DeepSeek-AI. **[DeepSeek-V4 Technical Documentation (Model Card)](https://fe-static.deepseek.com/chat/transparency/deepseek-V4-model-card-EN.pdf)** and **[DeepSeek-V4-Pro / DeepSeek-V4-Flash HuggingFace Repositories](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro)** (including `config.json`, `inference/model.py`, and `inference/kernel.py`). 2026. — Primary source for exact `compress_ratios` layer schedules, official TileLang reference kernels, and incremental compression state machines.
3. DeepSeek-AI. **[DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://arxiv.org/abs/2609.19969)** and **[DeepSeek-V4.1-Flash HuggingFace Repository](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)**. arXiv:2609.19969, 2026. — Introduces CED, three-mode pure CSA2 cross-layer reuse (`Full`/`Reindex`/`Reuse`), Hierarchical Sparse Indexer (HSI), FP4 main KV Cache ($890\text{ B/token}$), and SWA Bounded Replay.
4. DeepSeek-AI. **[DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](https://arxiv.org/abs/2512.02556)**. arXiv:2512.02556, 2025. — Prior-generation DSA and Lightning Indexer baseline at 1M context (detailed in [DeepSeek Sparse Attention (DSA)](/post/deepseek-sparse-attention-mla-kernel)).
5. Hugging Face Transformers Contributors. **[DeepSeek-V4 Modeling & Documentation (`huggingface/transformers`)](https://github.com/huggingface/transformers/tree/62de98cebec5c711df6a4286c052b12419661d11/src/transformers/models/deepseek_v4)** (`main` @ `62de98cebe`, 2026-12-11). — Verified `DeepseekV4Config`, `DeepseekV4Attention`, `DeepseekV4Compressor`, `DeepseekV4Indexer`, and 0-based causal block masking.
6. vLLM Contributors. **[DeepSeek-V4 Attention & Compressor (`vllm-project/vllm`)](https://github.com/vllm-project/vllm/tree/c10037c81424d2fd6a86b6bbed3da4a0043efdea/vllm/models/deepseek_v4)** (`main` @ `c10037c814`, 2026-12-11). — Verified `fp8_ds_mla` $584\text{ B}$ physical slot layout, `CompressorStateCache` page sharing, C128 boundary skipping, and CuTeDSL/Triton fused compression kernels.
7. SGLang Contributors. **[DeepSeek-V4 Model & JIT Kernels (`sgl-project/sglang`)](https://github.com/sgl-project/sglang/tree/877d06316efd9f719a9e22fa0a893f17ef087838/python/sglang/kernels/jit/csrc/deepseek_v4)** (`main` @ `877d06316e`, 2026-12-11). — Verified unified V4/V4.1 serving backend and specialized kernels including `c4_v2.cuh`, `c128_v2.cuh`, and `fp4_indexer_rope.cuh`.
