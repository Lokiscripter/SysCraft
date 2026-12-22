---
title: "DeepSeek MLA Inference Mechanics: Low-Rank KV Compression, Decoupled RoPE, and Weight Absorption"
subtitle: "From the decode bandwidth wall and matrix associativity to DeepSeek-V3's dimension ledger, the prefill/decode crossover point, and dual-path implementations in FlashMLA, SGLang, and vLLM"
keywords: ["MLA", "KV Cache", "FlashMLA", "SGLang", "Weight Absorption"]
summary: "Multi-Head Latent Attention (MLA) jointly compresses all attention heads' keys and values into a single low-rank latent vector, pairing decoupled RoPE with associative weight absorption so decode HBM traffic collapses back to a single shared cache. Grounded in the DeepSeek-V2/V3 papers and upstream FlashMLA, SGLang, and vLLM implementations, this article derives decoupled positional encoding, two-sided key/value absorption, the prefill-versus-decode FLOPs crossover, and online serving dispatch strategies."
sourceUpdated: "2026-12-20"
---

In long-context, high-concurrency serving of autoregressive LLMs, decode throughput is bounded primarily by KV Cache memory footprint and HBM read/write bandwidth. **Multi-Head Latent Attention (MLA)**, introduced in DeepSeek-V2 and carried forward in DeepSeek-V3, jointly compresses each token's keys and values into a single compact low-rank latent vector, then combines **decoupled RoPE** with inference-time **weight absorption** to compute multi-head attention directly without materializing full multi-head KV matrices.

For direct cross-checking against primary sources, all dimensions and symbols below follow the DeepSeek-V3 (671B) paper (`arXiv:2412.19437`) and official inference code [`deepseek-ai/DeepSeek-V3`](https://github.com/deepseek-ai/DeepSeek-V3) (`9b4e978`, `inference/configs/config_671B.json` and `inference/model.py`): hidden dimension $d = 7168$, number of layers $L = 61$, attention heads $n_h = 128$, per-head content key/value dimension $d_h = d_v = 128$, KV latent dimension $d_c = 512$, query compression dimension $d_c' = 1536$, and decoupled RoPE dimension $d_h^R = 64$. Kernel and serving engine details are verified against [`deepseek-ai/FlashMLA`](https://github.com/deepseek-ai/FlashMLA) (Hopper/V3-compatible commit `ba89a34` and mainline `98cea92`, 2026-12-02), [`sgl-project/sglang`](https://github.com/sgl-project/sglang) (`a879a02`, 2026-12-20), and [`vllm-project/vllm`](https://github.com/vllm-project/vllm) (`42c5c58`, 2026-12-20).

## 1. The Decode KV Bandwidth Wall: From MHA and GQA to Low-Rank Latent Compression

At each autoregressive decoding step, a single request produces only $S_q = 1$ new query token yet must scan all $S_{kv}$ historical entries in the KV Cache. Through the Roofline model, the step's arithmetic intensity (in FLOPs/Byte) determines whether execution is compute-bound or memory-bandwidth-bound.

### 1.1 Arithmetic Intensity Bottleneck of Standard MHA During Decode

Consider standard 128-head MHA ($n_h = 128, d_h = 128$, BF16 at 2 bytes per element). For a single layer and single decode step, each cached historical token requires one $QK^\top$ dot product and one $PV$ weighted accumulation:

- **Floating-point operations (per historical token)**: $2 \times n_h \times (d_h + d_h) = 2 \times 128 \times 256 = 65{,}536\text{ FLOPs}$.
- **HBM read volume (per historical token)**: $2 \times n_h \times d_h \times 2\text{ B} = 65{,}536\text{ B}$ ($64\text{ KiB}$).

Dividing the two yields a decode arithmetic intensity of just **$1.0\text{ FLOP/Byte}$**. On an NVIDIA H800 SXM5 ($3.35\text{ TB/s}$ peak HBM bandwidth, roughly $865\text{ TFLOPS}$ sustained effective compute after frequency throttling, ridge point around $258\text{ FLOPs/Byte}$), Tensor Cores spend over $99\%$ of cycles stalled waiting for HBM to stream historical KV entries into on-chip SRAM. Worse still, across 61 layers each token consumes $3.90\text{ MiB}$, meaning a single $128\text{K}$-context request requires $488\text{ GiB}$ of KV memory—far beyond a single GPU and even a single node—severely capping concurrent batch size.

### 1.2 Memory-Expressivity Trade-Offs Across MHA, GQA, MQA, and MLA

To curb KV Cache growth, MQA (Shazeer, 2019) shares a single Key/Value head across all query heads, while GQA (Ainslie et al., 2023) partitions $n_h$ query heads into $g$ groups sharing $g$ KV heads. Both cut cache size by reducing KV head count, but trimming independent KV heads directly narrows the representational freedom of multi-head subspaces: MQA often degrades quality at large scale, and GQA typically retains $g = 8$ or more KV heads to stay close to MHA quality.

MLA takes a joint low-rank compression path instead: it projects the input hidden state down to a single compact KV latent vector $\mathbf{c}_t^{KV} \in \mathbb{R}^{d_c}$, caching only that latent vector plus a single cross-head shared RoPE key $\mathbf{k}_t^R \in \mathbb{R}^{d_h^R}$. During attention computation, each head still has its own independent up-projection matrices $\mathbf{W}_i^{UK}$ and $\mathbf{W}_i^{UV}$, preserving heterogeneous multi-head expressivity at a fraction of the KV footprint. The table below compares all four attention variants under DeepSeek-V3's dimensions ($n_h = 128, d_h = 128, L = 61$, BF16):

| Attention Variant | Cached Payload per Token per Layer | Cached Elements | BF16 Bytes / tok / Layer | Compression vs. MHA-128 | 61 Layers @ 128K Single-Request Size |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **MHA (128 KV heads)** | $128 \times (\mathbf{k}_i, \mathbf{v}_i)$ | $32{,}768$ | $65{,}536\text{ B}$ | $1.0\times$ | $488.0\text{ GiB}$ |
| **GQA (8 KV heads)** | $8 \times (\mathbf{k}_g, \mathbf{v}_g)$ | $2{,}048$ | $4{,}096\text{ B}$ | $16.0\times$ | $30.5\text{ GiB}$ |
| **MLA (DeepSeek-V3)** | $[\mathbf{c}_t^{KV};\, \mathbf{k}_t^R] \in \mathbb{R}^{512+64}$ | $576$ | $1{,}152\text{ B}$ | **$56.9\times$** | **$8.58\text{ GiB}$** |
| **MQA (1 KV head)** | $1 \times (\mathbf{k}, \mathbf{v})$ | $256$ | $512\text{ B}$ | $128.0\times$ | $3.81\text{ GiB}$ |

Under DeepSeek-V3's configuration, MLA stores $576$ elements per token per layer (equivalent to $2.25$ standard GQA KV heads), achieving **$56.9\times$** compression over 128-head MHA ($98.24\%$ memory reduction) and still **$3.56\times$** smaller than 8-head GQA. In the DeepSeek-V2 paper (`arXiv:2405.04434`), the 236B model likewise reduced KV Cache size by $93.3\%$ and raised maximum generation throughput by $5.76\times$ relative to DeepSeek 67B.

### 1.3 Separating the Engineering Roles of Query vs. KV Low-Rank Compression

DeepSeek-V2 and V3 also apply low-rank compression on the query side, $\mathbf{c}_t^Q = \mathbf{W}^{DQ}\mathbf{h}_t \in \mathbb{R}^{d_c'}$ ($d_c' = 1536$), but the two low-rank paths target completely different system bottlenecks:

- **KV low-rank compression ($d_c = 512$) targets inference KV Cache**: $\mathbf{c}_t^{KV}$ stays resident across decoding steps and is re-read by every subsequent token, so reducing $d_c$ directly lowers inference memory consumption and HBM read traffic.
- **Query low-rank compression ($d_c' = 1536$) targets training activation memory**: queries are discarded immediately after each inference step and never enter the KV Cache. Compressing queries primarily avoids saving the full $n_h(d_h + d_h^R) = 24{,}576$-dimensional intermediate activation for backpropagation during pre-training, while also shrinking per-layer query projection parameters from $7168 \times 24576 \approx 176.2\text{M}$ down to $7168 \times 1536 + 1536 \times 24576 \approx 48.8\text{M}$.

> [!IMPORTANT] Do Not Conflate the Two Low-Rank Paths
> `q_lora_rank` ($1536$) saves zero bytes of inference KV Cache; it compresses forward activations retained during training and reduces query projection parameter count. In DeepSeek-V3's `inference/model.py`, the `q_lora_rank == 0` branch still keeps a direct `wq` projection path, whereas the inference KV memory and bandwidth ledger is governed solely by `kv_lora_rank` ($512$) and `qk_rope_head_dim` ($64$).

## 2. Why Standard RoPE Breaks Weight Absorption, and How Decoupled RoPE Solves It

Low-rank KV compression alone is not enough. If an inference engine explicitly expands historical latents $\mathbf{c}_s^{KV}$ back into 128-head keys and values through $\mathbf{W}_i^{UK}$ and $\mathbf{W}_i^{UV}$ at every decode step before running standard attention, materializing those expanded matrices consumes heavy compute and HBM traffic. MLA's real inference win depends on **weight absorption**—and standard Rotary Position Embedding (RoPE) breaks the algebraic property that makes absorption possible.

### 2.1 Associative Weight Absorption Without RoPE

Ignore positional encoding for a moment. Let the $i$-th head's content query for token $t$ be $\mathbf{q}_{t,i}^C = \mathbf{W}_i^{UQ}\mathbf{c}_t^Q \in \mathbb{R}^{d_h}$, and let the $i$-th head's content key for historical token $s$ be up-projected from the cached latent as $\mathbf{k}_{s,i}^C = \mathbf{W}_i^{UK}\mathbf{c}_s^{KV} \in \mathbb{R}^{d_h}$ (with $\mathbf{W}_i^{UK} \in \mathbb{R}^{d_h \times d_c}$). Their dot-product logit is:

$$
(\mathbf{q}_{t,i}^C)^\top \mathbf{k}_{s,i}^C = (\mathbf{q}_{t,i}^C)^\top \left(\mathbf{W}_i^{UK} \mathbf{c}_s^{KV}\right) = \left((\mathbf{W}_i^{UK})^\top \mathbf{q}_{t,i}^C\right)^\top \mathbf{c}_s^{KV}
$$

Because matrix multiplication is associative, the engine only needs to left-multiply the current query $\mathbf{q}_{t,i}^C$ by $(\mathbf{W}_i^{UK})^\top$—mapping it into the $d_c$-dimensional latent space—and take dot products directly against the cached $\mathbf{c}_s^{KV}$, skipping key expansion for every historical position $s \in [1, t]$.

### 2.2 The Algebraic Conflict Introduced by Standard RoPE

Now apply standard RoPE to both $\mathbf{q}_{t,i}^C$ and $\mathbf{k}_{s,i}^C$. Let $\mathbf{R}_t \in \mathbb{R}^{d_h \times d_h}$ denote the block-diagonal orthogonal rotation matrix at position $t$, which obeys the relative-position identity $\mathbf{R}_t^\top \mathbf{R}_s = \mathbf{R}_{s-t}$. The rotated dot product becomes:

$$
\left(\mathbf{R}_t \mathbf{q}_{t,i}^C\right)^\top \left(\mathbf{R}_s \mathbf{W}_i^{UK} \mathbf{c}_s^{KV}\right) = (\mathbf{q}_{t,i}^C)^\top \mathbf{R}_t^\top \mathbf{R}_s \mathbf{W}_i^{UK} \mathbf{c}_s^{KV} = (\mathbf{q}_{t,i}^C)^\top \mathbf{R}_{s-t} \mathbf{W}_i^{UK} \mathbf{c}_s^{KV}
$$

The middle product $\mathbf{R}_{s-t} \mathbf{W}_i^{UK}$ breaks absorption for two reasons:

1. The rotation matrix $\mathbf{R}_{s-t}$ and weight matrix $\mathbf{W}_i^{UK}$ do not commute, so $\mathbf{W}_i^{UK}$ cannot be moved across $\mathbf{R}_{s-t}$ to merge into $\mathbf{q}_{t,i}^C$ (or $\mathbf{W}_i^{UQ}$).
2. $\mathbf{R}_{s-t}$ depends explicitly on the relative offset $(s - t)$ between query position $t$ and each historical position $s$; because it varies across $s$, it cannot be pre-applied on the query side independently of $s$.

Applying standard RoPE directly to up-projected keys would force the engine either to recompute $\mathbf{R}_s \mathbf{W}_i^{UK} \mathbf{c}_s^{KV}$ over the entire prefix at every decode step, or to abandon low-rank compression and cache full rotated multi-head keys—wiping out MLA's inference savings.

### 2.3 Decoupled RoPE and DeepSeek-V3's Complete Forward Equations

DeepSeek-V2 and V3 resolve this conflict via **decoupled RoPE**: each attention head is split into two orthogonal sub-channels. The **content channel** ($d_h = 128$ per head) receives no RoPE at all, preserving pure linearity for weight absorption; the **positional channel** ($d_h^R = 64$) applies RoPE independently, and on the key side $\mathbf{k}_t^R$ is shared across all $128$ attention heads, adding only a single 64-dimensional vector per token to the cache.

![DeepSeek MLA low-rank KV compression, decoupled RoPE pathways, and per-token KV Cache byte comparison](./assets/mla-kv-compression-decoupled-rope.svg)

Following the DeepSeek-V3 paper (`arXiv:2412.19437`, Section 2.1, Eq. 1–11) and official `inference/model.py`, the full MLA forward pass for token $t$ (hidden state $\mathbf{h}_t \in \mathbb{R}^{d}$) is written below. In code, `RMSNorm` (`q_norm` and `kv_norm`) is applied right after both latents $\mathbf{c}_t^Q$ and $\mathbf{c}_t^{KV}$, and it is the post-norm $\mathbf{c}_t^{KV}$ that is stored in the KV Cache:

**1. Joint KV low-rank compression and shared RoPE key (cached path):**

$$
\mathbf{c}_t^{KV} = \mathrm{RMSNorm}\!\left(\mathbf{W}^{DKV} \mathbf{h}_t\right) \in \mathbb{R}^{d_c}
$$

$$
\mathbf{k}_t^R = \mathrm{RoPE}\!\left(\mathbf{W}^{KR} \mathbf{h}_t\right) \in \mathbb{R}^{d_h^R}
$$

At inference time, each token writes only the concatenated vector $\tilde{\mathbf{c}}_t = [\mathbf{c}_t^{KV};\, \mathbf{k}_t^R] \in \mathbb{R}^{d_c + d_h^R} = \mathbb{R}^{576}$ per layer into the KV Cache.

**2. Key and value content up-projections (training and unabsorbed prefill path):**

$$
\left[\mathbf{k}_{t,1}^C;\, \mathbf{k}_{t,2}^C;\, \dots;\, \mathbf{k}_{t,n_h}^C\right] = \mathbf{k}_t^C = \mathbf{W}^{UK} \mathbf{c}_t^{KV} \in \mathbb{R}^{n_h d_h}
$$

$$
\left[\mathbf{v}_{t,1}^C;\, \mathbf{v}_{t,2}^C;\, \dots;\, \mathbf{v}_{t,n_h}^C\right] = \mathbf{v}_t^C = \mathbf{W}^{UV} \mathbf{c}_t^{KV} \in \mathbb{R}^{n_h d_v}
$$

$$
\mathbf{k}_{t,i} = \left[\mathbf{k}_{t,i}^C;\, \mathbf{k}_t^R\right] \in \mathbb{R}^{d_h + d_h^R}
$$

**3. Query low-rank compression and decoupled positional concatenation:**

$$
\mathbf{c}_t^Q = \mathrm{RMSNorm}\!\left(\mathbf{W}^{DQ} \mathbf{h}_t\right) \in \mathbb{R}^{d_c'}
$$

$$
\left[\mathbf{q}_{t,1}^C;\, \dots;\, \mathbf{q}_{t,n_h}^C\right] = \mathbf{q}_t^C = \mathbf{W}^{UQ} \mathbf{c}_t^Q \in \mathbb{R}^{n_h d_h}
$$

$$
\left[\mathbf{q}_{t,1}^R;\, \dots;\, \mathbf{q}_{t,n_h}^R\right] = \mathbf{q}_t^R = \mathrm{RoPE}\!\left(\mathbf{W}^{QR} \mathbf{c}_t^Q\right) \in \mathbb{R}^{n_h d_h^R}
$$

$$
\mathbf{q}_{t,i} = \left[\mathbf{q}_{t,i}^C;\, \mathbf{q}_{t,i}^R\right] \in \mathbb{R}^{d_h + d_h^R}
$$

**4. Multi-head attention aggregation and output projection:**

$$
\mathbf{o}_{t,i} = \sum_{s=1}^{t} \operatorname{Softmax}_s\!\left(\frac{\mathbf{q}_{t,i}^\top \mathbf{k}_{s,i}}{\sqrt{d_h + d_h^R}}\right) \mathbf{v}_{s,i}^C \in \mathbb{R}^{d_v}
$$

$$
\mathbf{u}_t = \mathbf{W}^O \left[\mathbf{o}_{t,1};\, \mathbf{o}_{t,2};\, \dots;\, \mathbf{o}_{t,n_h}\right] \in \mathbb{R}^{d}
$$

Because the dot product of concatenated vectors splits cleanly into content and positional sums:

$$
\mathbf{q}_{t,i}^\top \mathbf{k}_{s,i} = (\mathbf{q}_{t,i}^C)^\top \mathbf{k}_{s,i}^C + (\mathbf{q}_{t,i}^R)^\top \mathbf{k}_s^R
$$

positional rotation stays isolated inside the 64-dimensional subspace $(\mathbf{q}_{t,i}^R)^\top \mathbf{k}_s^R$, restoring pure linear associativity to the content term $(\mathbf{q}_{t,i}^C)^\top \mathbf{W}_i^{UK}\mathbf{c}_s^{KV}$. The table below summarizes DeepSeek-V3 (671B) per-layer tensor shapes and cache residency:

| Tensor / Weight | Symbol | DeepSeek-V3 Shape | Written to KV Cache? | Corresponding `model.py` Field |
| :--- | :--- | :--- | :---: | :--- |
| Input hidden state | $\mathbf{h}_t$ | $[S, 7168]$ | No | `x` |
| Query latent | $\mathbf{c}_t^Q$ | $[S, 1536]$ | No | `q_norm(wq_a(x))` |
| Query content + RoPE | $\mathbf{q}_{t,i}^C, \mathbf{q}_{t,i}^R$ | $[S, 128, 128],\, [S, 128, 64]$ | No | `q_nope`, `q_pe` |
| KV latent | $\mathbf{c}_t^{KV}$ | $[S, 512]$ | **Yes (1024 B/tok)** | `kv_cache` (post-`kv_norm`) |
| Shared RoPE key | $\mathbf{k}_t^R$ | $[S, 64]$ | **Yes (128 B/tok)** | `pe_cache` |
| KV up-projection weights | $\mathbf{W}^{UK}, \mathbf{W}^{UV}$ | $[128, 128, 512],\, [128, 128, 512]$ | Resident weight | `wkv_b.weight` |
| Output projection weight | $\mathbf{W}^O$ | $[7168, 16384]$ | Resident weight | `wo.weight` |

> [!NOTE] Softmax Scaling Factor and YaRN Long-Context Adjustment
> DeepSeek-V3's base attention scale uses the concatenated query/key dimension $\left(d_h + d_h^R\right)^{-1/2} = 192^{-1/2}$. Under 128K context extension (`max_seq_len > original_seq_len`), `inference/model.py` additionally multiplies by YaRN's $m_{\text{scale}}^2$ (where $m_{\text{scale}} = 0.1 \cdot m \ln(\text{factor}) + 1.0$). Both unabsorbed MHA and absorbed MQA must use this exact same scale—never $576^{-1/2}$ from the absorbed width.

## 3. Full Algebraic Derivation of Inference Weight Absorption: Key Absorption, Value Absorption, and the Prefill/Decode Crossover

With decoupled RoPE clearing the algebraic obstacle, an inference engine can rewrite the entire attention layer into **absorbed MQA-128 mode**, operating directly on the 576-dimensional shared cache in latent space. This rewrite involves both key-side and value-side absorption, along with two critical engineering decisions: why engines avoid offline weight fusion, and when to switch between unabsorbed and absorbed execution.

### 3.1 Key Absorption, Value Absorption, and Factored `bmm` vs. Offline Weight Fusion

**Path 1: Key-side absorption (shifting $\mathbf{W}_i^{UK}$ onto the query side).** Substitute $\mathbf{k}_{s,i}^C = \mathbf{W}_i^{UK}\mathbf{c}_s^{KV}$ into the attention logit and regroup by associativity:

$$
z_{t,s}^{(i)} = \frac{1}{\sqrt{d_h + d_h^R}} \left[ \left((\mathbf{W}_i^{UK})^\top \mathbf{q}_{t,i}^C\right)^\top \mathbf{c}_s^{KV} + (\mathbf{q}_{t,i}^R)^\top \mathbf{k}_s^R \right]
$$

Define the absorbed content query $\mathbf{q}_{t,i}'^C = (\mathbf{W}_i^{UK})^\top \mathbf{q}_{t,i}^C \in \mathbb{R}^{d_c}$ and concatenate it with the positional query to form a 576-dimensional query vector $\tilde{\mathbf{q}}_{t,i} = [\mathbf{q}_{t,i}'^C;\, \mathbf{q}_{t,i}^R] \in \mathbb{R}^{576}$. All 128 query heads now attend directly to the single shared 576-dimensional cache entry $\tilde{\mathbf{c}}_s = [\mathbf{c}_s^{KV};\, \mathbf{k}_s^R] \in \mathbb{R}^{576}$:

$$
z_{t,s}^{(i)} = \frac{\tilde{\mathbf{q}}_{t,i}^\top \tilde{\mathbf{c}}_s}{\sqrt{d_h + d_h^R}}
$$

**Path 2: Value-side absorption (deferring $\mathbf{W}_i^{UV}$ to the output side).** Let $\alpha_{t,s}^{(i)} = \operatorname{Softmax}_s(z_{t,s}^{(i)})$ be the normalized attention weights. Substituting $\mathbf{v}_{s,i}^C = \mathbf{W}_i^{UV}\mathbf{c}_s^{KV}$ into the weighted sum allows factoring out $\mathbf{W}_i^{UV}$, which does not depend on historical position $s$:

$$
\mathbf{o}_{t,i} = \sum_{s=1}^{t} \alpha_{t,s}^{(i)} \mathbf{W}_i^{UV} \mathbf{c}_s^{KV} = \mathbf{W}_i^{UV} \left(\sum_{s=1}^{t} \alpha_{t,s}^{(i)} \mathbf{c}_s^{KV}\right) \triangleq \mathbf{W}_i^{UV} \mathbf{o}_{t,i}'
$$

The core attention kernel computes the weighted sum directly in the $512$-dimensional latent space, producing $\mathbf{o}_{t,i}' \in \mathbb{R}^{512}$. Immediately afterward, each head projects from $512$ back down to $128$ ($\mathbf{o}_{t,i} = \mathbf{W}_i^{UV}\mathbf{o}_{t,i}'$), followed by $\mathbf{W}^O$ back to the $7168$-dimensional model hidden space.

**Why do production engines use runtime factored `bmm` instead of offline weight fusion?**

Many conceptual diagrams depict weight absorption as pre-multiplying $\mathbf{W}_i^{\text{fused}, Q} = \mathbf{W}_i^{UQ}(\mathbf{W}_i^{UK})^\top$ and $\mathbf{W}_i^{\text{fused}, O} = \mathbf{W}_i^O \mathbf{W}_i^{UV}$ at model load time. Under DeepSeek-V3's actual dimensions, however, offline fusion inflates weight memory and decode weight-read bandwidth by more than $3\times$. The table below compares per-layer parameter counts and per-token multiply-accumulate counts (MACs):

| Side & Execution Mode | Matrix Multiplication Chain | Params per Layer | Relative Factor | Production Trade-Off |
| :--- | :--- | :---: | :---: | :--- |
| **Output side: factored (production default)** | `bmm(o', W_UV)` $[n_h, 512 \to 128]$ + `gemm(W_O)` $[16384 \to 7168]$ | $8.39\text{M} + 117.44\text{M} = \mathbf{125.83\text{M}}$ | $1.00\times$ | Standard in DeepSeek-V3, SGLang, and vLLM; reuses original weights |
| **Output side: offline fused $\mathbf{W}^O\mathbf{W}^{UV}$** | Single `gemm` $[65536 \to 7168]$ | $\mathbf{469.76\text{M}}$ | **$3.73\times$** | Adds ~**$42.0\text{ GB}$** in BF16 across 61 layers; inflates FLOPs and weight reads by $3.73\times$ |
| **Query side: factored (production default)** | `gemm(c_Q, W_UQ)` $[1536 \to 16384]$ + `bmm(q_nope, W_UK^T)` $[n_h, 128 \to 512]$ | $25.17\text{M} + 8.39\text{M} = \mathbf{33.55\text{M}}$ | $1.00\times$ | Only transposes/reshapes `wkv_b` views at load time; zero weight bloat |
| **Query side: offline fused $\mathbf{W}^{UQ}(\mathbf{W}^{UK})^\top$** | Single `gemm` $[1536 \to 65536]$ | $\mathbf{100.66\text{M}}$ | **$3.00\times$** | Inflates weights and FLOPs by $3.0\times$, and prefill still needs the original `wkv_b` |

The reason is straightforward: $d_h = 128$ is the narrowest bottleneck in the chain ($d_c' = 1536$, $d_c = 512$, and $d = 7168$ are all much larger than $d_h = 128$). Multiplying two low-rank factors into a single dense matrix destroys that rank-128 bottleneck, multiplying both weight footprint and per-step GEMM cost. Production engines therefore split and transpose `kv_b_proj` after loading into `W_UK_T` and `W_UV` (named `w_kc` and `w_vc` in SGLang) and invoke runtime `torch.bmm`, preserving low-rank FLOPs while sharing a single weight copy across prefill and decode.

### 3.2 Why Prefill Defaults to Unabsorbed MHA While Decode and High-Prefix-Hit Extend Require Absorption

Absorbed mode eliminates multi-head KV materialization and massive HBM traffic, but at a clear cost: **the inner-product width of the core attention kernel grows substantially**.

- **Unabsorbed (standard MHA)**: per-head $QK^\top$ width is $d_h + d_h^R = 192$ and $PV$ width is $d_v = 128$, totaling **$320$**.
- **Absorbed (MQA-128)**: per-head $QK^\top$ width is $d_c + d_h^R = 576$ ($3.0\times$ wider) and $PV$ width is $d_c = 512$ ($4.0\times$ wider), totaling **$1088$**—an increase of **$1088 / 320 = 3.4\times$** in core attention FLOPs.

![Comparison of unabsorbed MHA prefill vs. absorbed MQA-128 decode and high-prefix-hit paths with crossover analysis](./assets/mla-weight-absorption-prefill-vs-decode.svg)

Let $S_q$ be the number of new query tokens to process and $S_{kv} = C + S_q$ the total visible KV length (where $C$ is the matched prefix cache length). Comparing the combined "up-projection / absorption projection + core attention" FLOPs of both paths (counting each MAC as 2 FLOPs and omitting path-invariant $\mathbf{W}^{DQ}, \mathbf{W}^{DKV}, \mathbf{W}^{KR}, \mathbf{W}^O$):

$$
F_{\text{MHA}} = 2 n_h (d_h + d_v) d_c S_{kv} + 2 n_h (d_h + d_h^R + d_v) S_q S_{kv} = 2 n_h S_{kv} \left(131{,}072 + 320 S_q\right)
$$

$$
F_{\text{MQA}} = 2 n_h (d_h + d_v) d_c S_q + 2 n_h (2 d_c + d_h^R) S_q S_{kv} = 2 n_h S_q \left(131{,}072 + 1088 S_{kv}\right)
$$

Setting $F_{\text{MQA}} < F_{\text{MHA}}$ and canceling $2 n_h$ yields the pure-FLOPs crossover condition:

$$
768\, S_q S_{kv} < 131{,}072\, (S_{kv} - S_q) \iff S_q < 170.7 \left(1 - \frac{S_q}{S_{kv}}\right)
$$

Combined with HBM bandwidth constraints, this inequality cleanly characterizes three operating regimes in serving engines:

1. **Cold long prefill ($C = 0,\; S_q = S_{kv}$)**: the right-hand side is $0$. Absorbed mode saves zero projection FLOPs while paying $3.4\times$ higher core attention FLOPs (the same $3.4\times$ ratio holds under causal triangular masking). Because long prefill is compute-bound, engines **must take the unabsorbed MHA path**.
2. **Autoregressive decode ($S_q = 1,\; S_{kv} \gg 1$)**: $1 \ll 170.7$, so absorbed mode wins on both FLOPs and memory traffic. More importantly, all $128$ query heads now share a single $576$-dimensional cache read ($1{,}152\text{ B/tok}$). Following FlashMLA's official analysis (`docs/20250422-new-kernel-deep-dive.md`), without tensor parallelism ($h_q = 128$), single-step decode arithmetic intensity becomes:
   $$
   \mathrm{AI}_{\text{MQA}} = \frac{2 h_q s_q s_k (d_k + d_v)}{2 s_k d_k} = h_q s_q \cdot \frac{576 + 512}{576} \approx 241.8\, s_q \text{ FLOPs/Byte}
   $$
   Compared with roughly $1.0\text{ FLOP/Byte}$ for unabsorbed MHA, arithmetic intensity jumps by two orders of magnitude—pushing decode attention right up to the H800 SXM5 compute ridge point (~$258\text{ FLOPs/Byte}$) and bringing Tensor Cores out of starvation. With MTP (Multi-Token Prediction, $s_q \ge 2$), arithmetic intensity exceeds $480\text{ FLOPs/Byte}$, crossing firmly into the compute-bound regime.
3. **Chunked prefill and high-prefix-hit extend ($C \gg S_q$)**: when multi-turn dialogue or shared system prompts hit the prefix cache with a short new suffix $S_q$ (for instance, $C = 16\text{K}, S_q = 64$), taking unabsorbed MHA forces the engine to gather all $16\text{K}$ cached latents and expand them through `kv_b_proj` into $1\text{ GiB}$-scale temporary $K, V$ buffers—incurring heavy decompression compute and memory bandwidth. At low $S_q / S_{kv}$ ratios, running **absorbed MQA for extend (Absorbed Extend)** bypasses prefix decompression entirely and streams the cached prefix at $1{,}152\text{ B/tok}$.

## 4. Kernel and Serving Engine Implementations: FlashMLA, SGLang, and vLLM

Absorbed MLA reshapes the geometry and bottleneck profile of the attention kernel, and it requires serving frameworks to maintain both unabsorbed and absorbed execution paths dynamically within the same model instance.

### 4.1 Non-Standard Kernel Constraints of Absorbed MLA and FlashMLA's Design

Standard FlashAttention-2/3 kernels assume symmetric head dimensions $d_{qk} = d_v \in \{64, 128, 256\}$ and modest query-to-KV head ratios (such as 8:1 for GQA-8). Absorbed MLA introduces four non-standard hardware constraints:

1. **Asymmetric ultra-wide head dimensions ($d_{qk} = 576 \neq d_v = 512$)**: $K$ is the 576-dimensional vector $[\mathbf{c}_s^{KV};\, \mathbf{k}_s^R]$, whereas $V$ reuses the first 512 dimensions $\mathbf{c}_s^{KV}$ in place (zero extra HBM movement, but asymmetric $QK^\top$ vs. $PV$ shapes). With $d_v = 512$, a single $64 \times 512$ FP32 output accumulator tile alone requires $32{,}768$ 32-bit registers—half of the $65{,}536$ registers available on an entire Hopper SM.
2. **Extreme MQA-128 and compute-bound Seesaw Scheduling**: in DeepSeek's production serving stack, decode nodes apply data parallelism (DP) rather than tensor parallelism (TP) to attention layers, keeping all $h_q = 128$ query heads on each GPU sharing one KV head so decode shifts from memory-bandwidth-bound to compute-bound. Because an SM's register file cannot hold two $64 \times 512$ output accumulators, FlashAttention-3's double-buffered ping-pong schedule does not fit. FlashMLA (`docs/20250422-new-kernel-deep-dive.md`) introduces **Seesaw Scheduling**: it splits the $64 \times 512$ output accumulator vertically into left half $O_L$ ($64 \times 256$, resident in Warpgroup 0) and right half $O_R$ ($64 \times 256$, resident in Warpgroup 1), interleaving WGMMA matrix multiplies and CUDA Core Online Softmax rescaling across two KV tiles ($K_0, K_1$) each iteration. Each $64 \times 576$ tile is further broken into nine fine-grained $64 \times 64$ TMA loads overlapped with GEMM stages and tagged with `EVICT_FIRST` cache hints, reaching up to $660\text{ TFLOPS}$ (~$80\%$ of throttled peak) and $3{,}000\text{ GB/s}$ effective HBM bandwidth on H800 SXM5.
3. **Split-KV parallelism and persistent tile scheduling**: at small batch sizes with long sequences, partitioning solely over `(batch, head_group)` underutilizes GPU SMs. Before entering the layer loop, FlashMLA invokes `get_mla_metadata` once to build a persistent tile schedule (`tile_scheduler_metadata` and `num_splits`), evenly splitting long KV sequences across all SMs to compute partial outputs and `lse` values, then merging them via a `combine` kernel while leveraging Hopper's **Programmatic Dependent Launch (PDL)** to overlap the tail of `splitkv_mla` with `combine` startup.
4. **Paged KV Cache and low-bit quantization layout evolution**: FlashMLA natively consumes a paged `block_table` (default page size $64$ tokens) to prevent variable-length memory fragmentation. For Hopper and DeepSeek-V3/V3.2 (`ba89a34`), it provides both BF16 dense decode and a `656 B/token` FP8 sparse layout (first $512\text{ B}$ as `float8_e4m3` latent, middle $16\text{ B}$ as four FP32 block scales, trailing $128\text{ B}$ kept in BF16 for the 64-dimensional RoPE key to preserve positional accuracy). On mainline as of December 2026 (`98cea92`), FlashMLA has moved toward NVIDIA Blackwell (SM100/SM103) and DeepSeek-V4.1's `head_dim = 512` architecture, introducing fully quantized `528 B/token` (FP8 + `ue8m0` scales) and `288 B/token` (FP4 `e2m1` + `e4m3` scales) layouts while fusing Q-RoPE, core attention, inverse O-RoPE, and FP8 conversion into a single kernel.

### 4.2 Dual-Path and Chunked-Prefix Dispatch in SGLang and vLLM

Serving frameworks must handle cold prefill, high-prefix-hit extend, and autoregressive decode efficiently inside one process. Inspecting upstream SGLang (`a879a02`) and vLLM (`42c5c58`), both adopt a "shared weights + workload-based dynamic dispatch" design, with distinct thresholds and chunking mechanics for prefix-cached extends:

| Dimension | SGLang (`a879a02`) | vLLM (`42c5c58`) |
| :--- | :--- | :--- |
| **Core source paths** | `python/sglang/srt/models/deepseek_common/attention_backend_handler.py`, `attention_forward_methods/forward_mha.py`, `forward_mla.py` | `vllm/model_executor/layers/attention/mla_attention.py`, `vllm/v1/attention/backends/mla/flashmla.py` |
| **Weight preprocessing** | Splits `kv_b_proj` into `w_kc` (absorbed key) and `w_vc` (absorbed value) while retaining the original projection for MHA expansion | Calls `split_kv_b_proj` inside `process_weights_after_loading` to pre-transpose `W_UK_T` and `W_UV` |
| **Prefix-free prefill** | Dispatches to `MHA` or `MHA_ONE_SHOT` (unabsorbed $d_{qk}=192, d_v=128$) when `sum_extend_prefix_lens == 0` | Routes via `split_decodes_and_prefills` into `num_mha_tokens` and runs `forward_mha` |
| **Decode / speculative verification** | All decodes, speculative verification, CUDA Graph capture (`tc_piecewise` / `breakable`), and CP always take absorbed `AttnForwardMethod.MLA` | Routes decodes and short extends matching `reorder_batch_threshold` (`treat_short_extends_as_decodes`) into `num_mqa_tokens` via absorbed `forward_mqa` |
| **Prefix-cached extend / chunked prefill** | When $0 < \sum\text{prefix\_len} < 8192$ (`SGLANG_CHUNKED_PREFIX_CACHE_THRESHOLD`) or chunked prefix caching is disabled, runs **absorbed `MLA`** directly to skip decompression; above the threshold switches to `MHA_ONE_SHOT` (total length $\le 128\text{K}$) or `MHA_CHUNKED_KV` with chunked expansion and `merge_state` | When cached prefix context is present (`chunked_context is not None`), `_compute_prefill_context` gathers cached latents chunk by chunk into a bounded `chunked_prefill_workspace`, expands each chunk through `kv_b_proj`, and combines partial LSE states via `merge_attn_states` to avoid OOM from full prefix expansion |

Both implementations highlight an easily overlooked systems constraint: **bounding temporary memory during chunked prefill is just as important as FLOPs optimality**. Even when a long-prefix request favors unabsorbed MHA by FLOPs count, expanding $100\text{K}$ historical tokens through `kv_b_proj` into full 128-head $K, V$ tensors in one shot would allocate over $6\text{ GiB}$ of temporary workspace and trigger OOM. SGLang's `MHA_CHUNKED_KV` and vLLM's `_compute_prefill_context` therefore decompress cached prefix latents in fixed-size workspace chunks and merge chunk outputs losslessly via FlashAttention's online Log-Sum-Exp (LSE) reduction.

### 4.3 Reference Implementation Comparing Unabsorbed and Absorbed MLA Forward Passes

The compact PyTorch reference below mirrors `inference/model.py` in `deepseek-ai/DeepSeek-V3` and `mla_attention.py` in vLLM, showing how the exact same weights execute both unabsorbed MHA prefill and absorbed MQA-128 decode with numerically identical outputs:

```python title="mla_dual_mode_reference.py"
import math
import torch
import torch.nn.functional as F


def mla_dual_mode_step(
    q_nope: torch.Tensor,      # [B, S_q, H, d_h]       (e.g. d_h=128)
    q_pe: torch.Tensor,        # [B, S_q, H, d_r]       (already RoPE-applied, d_r=64)
    kv_cache: torch.Tensor,    # [B, S_kv, d_c]         (normed c_KV, d_c=512)
    pe_cache: torch.Tensor,    # [B, S_kv, d_r]         (already RoPE-applied shared k_R)
    w_uk: torch.Tensor,        # [H, d_h, d_c]          (from kv_b_proj key slice)
    w_uv: torch.Tensor,        # [H, d_v, d_c]          (from kv_b_proj value slice)
    w_o: torch.Tensor,         # [d_model, H * d_v]
    mode: str = "absorb",      # "unabsorbed" (Prefill) or "absorb" (Decode / Prefix-Hit)
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference forward comparing unabsorbed MHA vs absorbed MQA-128 MLA."""
    d_h = q_nope.shape[-1]
    d_r = q_pe.shape[-1]
    scale = 1.0 / math.sqrt(d_h + d_r)

    if mode == "unabsorbed":
        # Prefill: expand latent KV into full multi-head K_C and V_C (d_qk=192, d_v=128)
        k_nope = torch.einsum("btc,hdc->bthd", kv_cache, w_uk)
        v = torch.einsum("btc,hvc->bthv", kv_cache, w_uv)
        k_pe = pe_cache.unsqueeze(2).expand(-1, -1, q_nope.shape[2], -1)

        q = torch.cat([q_nope, q_pe], dim=-1)
        k = torch.cat([k_nope, k_pe], dim=-1)
        scores = torch.einsum("bshd,bthd->bsht", q, k) * scale
        if attn_mask is not None:
            scores = scores + attn_mask
        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        out = torch.einsum("bsht,bthv->bshv", probs, v)

    elif mode == "absorb":
        # Decode / prefix-hit extend: absorb W_UK into Q, run MQA-128 directly on 576D cache
        q_absorbed = torch.einsum("bshd,hdc->bshc", q_nope, w_uk)
        q_mqa = torch.cat([q_absorbed, q_pe], dim=-1)       # [B, S_q, H, 576]
        k_mqa = torch.cat([kv_cache, pe_cache], dim=-1)     # [B, S_kv, 576] (1 shared KV head)

        scores = torch.einsum("bshc,btc->bsht", q_mqa, k_mqa) * scale
        if attn_mask is not None:
            scores = scores + attn_mask
        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q_nope.dtype)

        # Latent weighted sum (d_v=512), then factored W_UV up-projection (avoids 3.73x fused W_O bloat)
        o_latent = torch.einsum("bsht,btc->bshc", probs, kv_cache)
        out = torch.einsum("bshc,hvc->bshv", o_latent, w_uv)

    else:
        raise ValueError(f"Unsupported mode: {mode}")

    return F.linear(out.flatten(2), w_o)
```

Each `einsum` maps cleanly to the core operators in production engines: `torch.einsum("bshd,hdc->bshc", q_nope, w_uk)` corresponds to `torch.bmm(q_nope, W_UK_T)` in SGLang and vLLM; the latent-space MQA-128 attention between `q_mqa` and `k_mqa` maps to `flash_mla_with_kvcache`; and `torch.einsum("bshc,hvc->bshv", o_latent, w_uv)` corresponds to the factored post-attention `torch.bmm(o_latent, W_UV)` feeding into `out_proj`.

## 5. Related Reading

Absorbed MQA-128 MLA does more than break the dense decode bandwidth wall—it is also the architectural foundation behind DeepSeek's later sparse attention and million-token context designs:

- **How dynamic sparse attention builds on absorbed MLA**: [DeepSeek Sparse Attention: Why Dynamic Sparse Attention Must Run in MLA's MQA Mode](/post/deepseek-sparse-attention-mla-kernel) explains how DeepSeek-V3.2 leverages absorbed MLA's single-slot shared KV cache so all 128 query heads share one Top-$k$ gather stream rather than saturating HBM with scattered reads.
- **From latent absorption to native shared K=V and million-token context**: [DeepSeek-V4 Hybrid Attention: CSA, HCA, and Million-Token KV Cache Compression](/post/deepseek-v4-csa-hca-hybrid-attention) contrasts how DeepSeek-V4 drops $\mathbf{W}^{UK}/\mathbf{W}^{UV}$ expansion-versus-absorption switching altogether in favor of a native single-head `K=V` base paired with overlapping sequence compression.
- **How prefix cache hits coordinate with MLA's dual execution paths**: [SGLang RadixAttention and Radix KV Cache Mechanics](/post/sglang-radix-kv-cache) details how the host-side radix tree manages paged physical slots and reference-counted path locks—supplying the exact prefix-hit metadata SGLang uses to choose between absorbed `MLA` and `MHA_CHUNKED_KV`.

## References

1. DeepSeek-AI. **[DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434)**. arXiv:2405.04434, 2024. — Section 2.1 introduces Multi-Head Latent Attention (MLA), decoupled RoPE, and inference-time weight absorption.
2. DeepSeek-AI. **[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)**. arXiv:2412.19437, 2024. — Section 2.1 (Equations 1–11) specifies the full 671B MLA dimensions and forward equations.
3. DeepSeek-AI. **[DeepSeek-V3 Official Inference Implementation](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/model.py)**. GitHub (`9b4e978`), 2025. — `class MLA` provides side-by-side `naive` unabsorbed and `absorb` absorbed paths, `RMSNorm` cache placement, and YaRN `mscale` adjustments.
4. Jiashi Li, Shengyu Liu, Yuanhang Sun. **[FlashMLA: Efficient MLA Decoding Kernels](https://github.com/deepseek-ai/FlashMLA)** & **[A Deep-Dive Into the New Flash MLA Kernel](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/docs/20250422-new-kernel-deep-dive.md)**. GitHub (`ba89a34` / `98cea92`), 2025–2026. — Details MQA-128 arithmetic intensity analysis, Seesaw Scheduling under Hopper register limits, Split-KV tile scheduling, and FP8/FP4 cache layout evolution.
5. SGLang Team. **[SGLang DeepSeek MLA Backend Handler & Forward Methods](https://github.com/sgl-project/sglang/blob/a879a021659c207322927dc82c505f5f8d6e9274/python/sglang/srt/models/deepseek_common/attention_backend_handler.py)**. GitHub (`a879a02`), 2026. — Reference for dispatch thresholds and implementation details across `MHA`, `MHA_ONE_SHOT`, `MHA_CHUNKED_KV`, and absorbed `MLA`.
6. vLLM Team. **[vLLM Common MLA Attention Implementation](https://github.com/vllm-project/vllm/blob/42c5c580c7faeb5b047055389ba32fcd54f8f4dd/vllm/model_executor/layers/attention/mla_attention.py)**. GitHub (`42c5c58`), 2026. — Reference for `split_decodes_and_prefills`, `process_weights_after_loading`, `forward_mha`/`forward_mqa`, and chunked-workspace LSE merging in `_compute_prefill_context`.
7. Noam Shazeer. **[Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150)**. arXiv:1911.02150, 2019. — Introduces Multi-Query Attention (MQA) and analyzes the KV memory-bandwidth bottleneck in autoregressive decoding.
8. Joshua Ainslie et al. **[GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)**. EMNLP 2023 / arXiv:2305.13245, 2023. — Introduces Grouped-Query Attention (GQA), establishing a quality-versus-KV-sharing baseline between MHA and MQA.
