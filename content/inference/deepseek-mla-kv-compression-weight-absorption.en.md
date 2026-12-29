---
title: "DeepSeek MLA Inference Mechanics: Low-Rank KV Compression, Decoupled RoPE, and Weight Absorption"
subtitle: "Decode memory bandwidth limits, matrix associativity, DeepSeek-V3 tensor dimensions, the prefill/decode crossover point, and dual-path execution in FlashMLA, SGLang, and vLLM"
keywords: ["MLA", "KV Cache", "FlashMLA", "SGLang", "Weight Absorption"]
summary: "Multi-Head Latent Attention (MLA) jointly compresses keys and values from all heads into one low-rank latent vector, pairing decoupled RoPE with associative weight absorption so decode reads one shared cache. Based on the DeepSeek-V2/V3 papers and upstream FlashMLA, SGLang, and vLLM codebases, this article derives decoupled positional encoding, two-sided key/value absorption, the prefill-versus-decode FLOPs crossover, and online dispatch strategies."
sourceUpdated: "2026-12-29"
---

In long-context, high-concurrency LLM serving, decode throughput is bounded primarily by KV Cache footprint and HBM bandwidth. DeepSeek-V2 introduced **Multi-Head Latent Attention (MLA)**, and DeepSeek-V3 retains it. MLA compresses each token's keys and values into a single low-rank latent vector. It then pairs **decoupled RoPE** with inference-time **weight absorption** to run multi-head attention without materializing full multi-head KV matrices.

All dimensions and symbols below follow the DeepSeek-V3 (671B) paper (`arXiv:2412.19437`) and official inference repository [`deepseek-ai/DeepSeek-V3`](https://github.com/deepseek-ai/DeepSeek-V3) (`9b4e978`, `inference/configs/config_671B.json` and `inference/model.py`). The model uses hidden dimension $d = 7168$, $L = 61$ layers, $n_h = 128$ attention heads, per-head content key/value width $d_h = d_v = 128$, KV latent dimension $d_c = 512$, query compression dimension $d_c' = 1536$, and decoupled RoPE dimension $d_h^R = 64$. Kernel code is verified against [`deepseek-ai/FlashMLA`](https://github.com/deepseek-ai/FlashMLA) (Hopper/V3-compatible commit `ba89a34` and mainline `98cea92`, 2026-12-02). Serving dispatch is verified against [`sgl-project/sglang`](https://github.com/sgl-project/sglang) (`a879a02`, 2026-12-20) and [`vllm-project/vllm`](https://github.com/vllm-project/vllm) (`42c5c58`, 2026-12-20).

## 1. The Decode KV Bandwidth Bottleneck: From MHA and GQA to Low-Rank Latent Compression

At each decode step, one request generates only $S_q = 1$ query token but must read all $S_{kv}$ historical KV Cache entries. In the Roofline model, arithmetic intensity (FLOPs/Byte) determines whether the step is compute-bound or memory-bandwidth-bound.

### 1.1 Arithmetic Intensity Bottleneck of Standard MHA During Decode

Consider standard 128-head MHA with $n_h = 128$, $d_h = 128$, and BF16 at 2 bytes per element. In one layer and one decode step, each historical token needs one $QK^\top$ dot product and one $PV$ weighted sum.

Floating-point work per historical token equals $2 \times n_h \times (d_h + d_h) = 2 \times 128 \times 256 = 65{,}536\text{ FLOPs}$. HBM read traffic per historical token equals $2 \times n_h \times d_h \times 2\text{ B} = 65{,}536\text{ B}$ ($64\text{ KiB}$).

Dividing the two gives a decode arithmetic intensity of **$1.0\text{ FLOP/Byte}$**. On an NVIDIA H800 SXM5, peak HBM bandwidth is $3.35\text{ TB/s}$, throttled effective compute is roughly $865\text{ TFLOPS}$, and the ridge point sits near $258\text{ FLOPs/Byte}$. Tensor Cores stall for over $99\%$ of cycles while waiting for HBM loads. Across 61 layers, each token takes $3.90\text{ MiB}$, so one $128\text{K}$-context request needs $488\text{ GiB}$ of KV memory. That exceeds a single GPU or node and caps concurrent batch size.

### 1.2 Memory-Expressivity Trade-Offs Across MHA, GQA, MQA, and MLA

To reduce KV Cache size, MQA (Shazeer, 2019) shares one Key/Value head across all query heads. GQA (Ainslie et al., 2023) divides $n_h$ query heads into $g$ groups that share $g$ KV heads. Cutting independent KV heads shrinks cache memory, yet narrows multi-head representational subspaces. MQA often loses quality at large scale, while GQA typically keeps $g = 8$ or more KV heads to stay near MHA quality.

MLA uses joint low-rank compression instead. It projects the hidden state down to one compact KV latent vector $\mathbf{c}_t^{KV} \in \mathbb{R}^{d_c}$ and caches only that latent vector plus a shared RoPE key $\mathbf{k}_t^R \in \mathbb{R}^{d_h^R}$. During attention, every head still applies its own up-projection matrices $\mathbf{W}_i^{UK}$ and $\mathbf{W}_i^{UV}$, preserving heterogeneous multi-head capacity with a small KV footprint. The table below compares all four variants under DeepSeek-V3's dimensions ($n_h = 128, d_h = 128, L = 61$, BF16):

| Attention Variant | Cached Payload per Token per Layer | Cached Elements | BF16 Bytes / tok / Layer | Compression vs. MHA-128 | 61 Layers @ 128K Single-Request Size |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **MHA (128 KV heads)** | $128 \times (\mathbf{k}_i, \mathbf{v}_i)$ | $32{,}768$ | $65{,}536\text{ B}$ | $1.0\times$ | $488.0\text{ GiB}$ |
| **GQA (8 KV heads)** | $8 \times (\mathbf{k}_g, \mathbf{v}_g)$ | $2{,}048$ | $4{,}096\text{ B}$ | $16.0\times$ | $30.5\text{ GiB}$ |
| **MLA (DeepSeek-V3)** | $[\mathbf{c}_t^{KV};\, \mathbf{k}_t^R] \in \mathbb{R}^{512+64}$ | $576$ | $1{,}152\text{ B}$ | **$56.9\times$** | **$8.58\text{ GiB}$** |
| **MQA (1 KV head)** | $1 \times (\mathbf{k}, \mathbf{v})$ | $256$ | $512\text{ B}$ | $128.0\times$ | $3.81\text{ GiB}$ |

In DeepSeek-V3, MLA stores $576$ elements per token per layer, matching $2.25$ standard GQA KV heads. This compresses KV Cache by **$56.9\times$** over 128-head MHA ($98.24\%$ memory reduction) and remains **$3.56\times$** smaller than 8-head GQA. In the DeepSeek-V2 paper (`arXiv:2405.04434`), the 236B model cut KV Cache size by $93.3\%$ and raised maximum generation throughput by $5.76\times$ over DeepSeek 67B.

### 1.3 Separating the Engineering Roles of Query vs. KV Low-Rank Compression

DeepSeek-V2 and V3 also compress queries via $\mathbf{c}_t^Q = \mathbf{W}^{DQ}\mathbf{h}_t \in \mathbb{R}^{d_c'}$ with $d_c' = 1536$. The two low-rank paths target separate system bottlenecks.

KV low-rank compression ($d_c = 512$) reduces inference KV Cache size. Because $\mathbf{c}_t^{KV}$ stays resident across decoding steps and every later token reads it, lowering $d_c$ directly cuts memory footprint and HBM read traffic.

Query low-rank compression ($d_c' = 1536$) targets training activation memory. Inference discards queries right after each step and never writes them to the KV Cache. Compressing queries avoids saving the full $n_h(d_h + d_h^R) = 24{,}576$-dimensional intermediate activation during backpropagation. It also shrinks per-layer query projection parameters from $7168 \times 24576 \approx 176.2\text{M}$ to $7168 \times 1536 + 1536 \times 24576 \approx 48.8\text{M}$.

> [!IMPORTANT] Do Not Conflate the Two Low-Rank Paths
> Setting `q_lora_rank` to $1536$ saves zero bytes of inference KV Cache. It compresses training activations and query projection weights. In DeepSeek-V3's `inference/model.py`, the `q_lora_rank == 0` branch keeps a direct `wq` projection, whereas inference KV memory and bandwidth depend solely on `kv_lora_rank` ($512$) and `qk_rope_head_dim` ($64$).

## 2. Why Standard RoPE Breaks Weight Absorption, and How Decoupled RoPE Solves It

Low-rank KV compression alone is not enough. Suppose an engine expands cached latents $\mathbf{c}_s^{KV}$ into 128-head keys and values via $\mathbf{W}_i^{UK}$ and $\mathbf{W}_i^{UV}$ at each decode step. Materializing those expanded matrices consumes heavy compute and HBM bandwidth. MLA realizes its inference savings through **weight absorption**, which standard Rotary Position Embedding (RoPE) breaks.

### 2.1 Associative Weight Absorption Without RoPE

Ignore positional encoding first. Let token $t$'s content query for head $i$ be $\mathbf{q}_{t,i}^C = \mathbf{W}_i^{UQ}\mathbf{c}_t^Q \in \mathbb{R}^{d_h}$. Historical token $s$'s content key up-projects from the cached latent as $\mathbf{k}_{s,i}^C = \mathbf{W}_i^{UK}\mathbf{c}_s^{KV} \in \mathbb{R}^{d_h}$, where $\mathbf{W}_i^{UK} \in \mathbb{R}^{d_h \times d_c}$. Their dot product is:

$$
(\mathbf{q}_{t,i}^C)^\top \mathbf{k}_{s,i}^C = (\mathbf{q}_{t,i}^C)^\top \left(\mathbf{W}_i^{UK} \mathbf{c}_s^{KV}\right) = \left((\mathbf{W}_i^{UK})^\top \mathbf{q}_{t,i}^C\right)^\top \mathbf{c}_s^{KV}
$$

By matrix associativity, the engine multiplies only the current query $\mathbf{q}_{t,i}^C$ on the left by $(\mathbf{W}_i^{UK})^\top$ into the $d_c$-dimensional latent space. It then computes dot products directly against cached $\mathbf{c}_s^{KV}$ and skips key expansion for all historical positions $s \in [1, t]$.

### 2.2 The Algebraic Conflict Introduced by Standard RoPE

Now apply standard RoPE to both $\mathbf{q}_{t,i}^C$ and $\mathbf{k}_{s,i}^C$. Let $\mathbf{R}_t \in \mathbb{R}^{d_h \times d_h}$ be the block-diagonal orthogonal rotation matrix at position $t$, satisfying $\mathbf{R}_t^\top \mathbf{R}_s = \mathbf{R}_{s-t}$. The rotated dot product becomes:

$$
\left(\mathbf{R}_t \mathbf{q}_{t,i}^C\right)^\top \left(\mathbf{R}_s \mathbf{W}_i^{UK} \mathbf{c}_s^{KV}\right) = (\mathbf{q}_{t,i}^C)^\top \mathbf{R}_t^\top \mathbf{R}_s \mathbf{W}_i^{UK} \mathbf{c}_s^{KV} = (\mathbf{q}_{t,i}^C)^\top \mathbf{R}_{s-t} \mathbf{W}_i^{UK} \mathbf{c}_s^{KV}
$$

The middle product $\mathbf{R}_{s-t} \mathbf{W}_i^{UK}$ breaks absorption for two reasons:

1. $\mathbf{R}_{s-t}$ and $\mathbf{W}_i^{UK}$ do not commute, so $\mathbf{W}_i^{UK}$ cannot move across $\mathbf{R}_{s-t}$ to merge into $\mathbf{q}_{t,i}^C$ or $\mathbf{W}_i^{UQ}$.
2. $\mathbf{R}_{s-t}$ depends on the relative offset $(s - t)$ and varies across every historical position $s$. The engine cannot pre-apply it on the query side independently of $s$.

Standard RoPE on up-projected keys leaves two poor choices. The engine must either recompute $\mathbf{R}_s \mathbf{W}_i^{UK} \mathbf{c}_s^{KV}$ over the full prefix every step, or cache full rotated multi-head keys. Either option erases MLA's inference savings.

### 2.3 Decoupled RoPE and DeepSeek-V3's Complete Forward Equations

DeepSeek-V2 and V3 solve this conflict with **decoupled RoPE**, splitting each attention head into two orthogonal sub-channels. The **content channel** ($d_h = 128$ per head) omits RoPE completely so weight absorption stays linear. The **positional channel** ($d_h^R = 64$) applies RoPE independently, and all $128$ heads share one key vector $\mathbf{k}_t^R$, adding just 64 elements per token to the cache.

![DeepSeek MLA low-rank KV compression, decoupled RoPE pathways, and per-token KV Cache byte comparison](./assets/mla-kv-compression-decoupled-rope.svg)

Following the DeepSeek-V3 paper (`arXiv:2412.19437`, Section 2.1, Eq. 1–11) and official `inference/model.py`, the equations below define the full MLA forward pass for token $t$ with hidden state $\mathbf{h}_t \in \mathbb{R}^{d}$. In code, `RMSNorm` (`q_norm` and `kv_norm`) runs immediately after $\mathbf{c}_t^Q$ and $\mathbf{c}_t^{KV}$, and the KV Cache stores post-norm $\mathbf{c}_t^{KV}$.

#### 1. Joint KV Low-Rank Compression and Shared RoPE Key (Cached Path)

$$
\mathbf{c}_t^{KV} = \mathrm{RMSNorm}\!\left(\mathbf{W}^{DKV} \mathbf{h}_t\right) \in \mathbb{R}^{d_c}
$$

$$
\mathbf{k}_t^R = \mathrm{RoPE}\!\left(\mathbf{W}^{KR} \mathbf{h}_t\right) \in \mathbb{R}^{d_h^R}
$$

At inference time, each token writes only the concatenated vector $\tilde{\mathbf{c}}_t = [\mathbf{c}_t^{KV};\, \mathbf{k}_t^R] \in \mathbb{R}^{d_c + d_h^R} = \mathbb{R}^{576}$ per layer into the KV Cache.

#### 2. Key and Value Content Up-Projections (Training and Unabsorbed Prefill Path)

$$
\left[\mathbf{k}_{t,1}^C;\, \mathbf{k}_{t,2}^C;\, \dots;\, \mathbf{k}_{t,n_h}^C\right] = \mathbf{k}_t^C = \mathbf{W}^{UK} \mathbf{c}_t^{KV} \in \mathbb{R}^{n_h d_h}
$$

$$
\left[\mathbf{v}_{t,1}^C;\, \mathbf{v}_{t,2}^C;\, \dots;\, \mathbf{v}_{t,n_h}^C\right] = \mathbf{v}_t^C = \mathbf{W}^{UV} \mathbf{c}_t^{KV} \in \mathbb{R}^{n_h d_v}
$$

$$
\mathbf{k}_{t,i} = \left[\mathbf{k}_{t,i}^C;\, \mathbf{k}_t^R\right] \in \mathbb{R}^{d_h + d_h^R}
$$

#### 3. Query Low-Rank Compression and Decoupled Positional Concatenation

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

#### 4. Multi-Head Attention Aggregation and Output Projection

$$
\mathbf{o}_{t,i} = \sum_{s=1}^{t} \operatorname{Softmax}_s\!\left(\frac{\mathbf{q}_{t,i}^\top \mathbf{k}_{s,i}}{\sqrt{d_h + d_h^R}}\right) \mathbf{v}_{s,i}^C \in \mathbb{R}^{d_v}
$$

$$
\mathbf{u}_t = \mathbf{W}^O \left[\mathbf{o}_{t,1};\, \mathbf{o}_{t,2};\, \dots;\, \mathbf{o}_{t,n_h}\right] \in \mathbb{R}^{d}
$$

The dot product of concatenated vectors splits into separate content and positional sums:

$$
\mathbf{q}_{t,i}^\top \mathbf{k}_{s,i} = (\mathbf{q}_{t,i}^C)^\top \mathbf{k}_{s,i}^C + (\mathbf{q}_{t,i}^R)^\top \mathbf{k}_s^R
$$

Positional rotation stays confined to the 64-dimensional subspace $(\mathbf{q}_{t,i}^R)^\top \mathbf{k}_s^R$, restoring linear associativity to $(\mathbf{q}_{t,i}^C)^\top \mathbf{W}_i^{UK}\mathbf{c}_s^{KV}$. The table below lists DeepSeek-V3 (671B) per-layer tensor shapes and cache residency:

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
> DeepSeek-V3 sets its base attention scale from the concatenated query/key width: $\left(d_h + d_h^R\right)^{-1/2} = 192^{-1/2}$. Under 128K extension (`max_seq_len > original_seq_len`), `inference/model.py` multiplies by YaRN's $m_{\text{scale}}^2$, where $m_{\text{scale}} = 0.1 \cdot m \ln(\text{factor}) + 1.0$. Both unabsorbed MHA and absorbed MQA must use this exact scale, never $576^{-1/2}$.

## 3. Algebraic Derivation of Inference Weight Absorption: Key Absorption, Value Absorption, and the Prefill/Decode Crossover

With decoupled RoPE clearing the algebraic block, serving engines can run attention in **absorbed MQA-128 mode** directly over the 576-dimensional shared cache. This rewrite combines key absorption and value absorption. It also requires two engineering decisions: why engines avoid offline weight fusion, and when to switch between unabsorbed and absorbed execution.

### 3.1 Key Absorption, Value Absorption, and Factored `bmm` vs. Offline Weight Fusion

#### Key-Side Absorption: Shifting $\mathbf{W}_i^{UK}$ Onto the Query Side

Substitute $\mathbf{k}_{s,i}^C = \mathbf{W}_i^{UK}\mathbf{c}_s^{KV}$ into the attention logit and regroup by associativity:

$$
z_{t,s}^{(i)} = \frac{1}{\sqrt{d_h + d_h^R}} \left[ \left((\mathbf{W}_i^{UK})^\top \mathbf{q}_{t,i}^C\right)^\top \mathbf{c}_s^{KV} + (\mathbf{q}_{t,i}^R)^\top \mathbf{k}_s^R \right]
$$

Define the absorbed content query $\mathbf{q}_{t,i}'^C = (\mathbf{W}_i^{UK})^\top \mathbf{q}_{t,i}^C \in \mathbb{R}^{d_c}$ and concatenate it with $\mathbf{q}_{t,i}^R$ to form $\tilde{\mathbf{q}}_{t,i} = [\mathbf{q}_{t,i}'^C;\, \mathbf{q}_{t,i}^R] \in \mathbb{R}^{576}$. All 128 query heads now attend directly to one shared 576-dimensional cache entry $\tilde{\mathbf{c}}_s = [\mathbf{c}_s^{KV};\, \mathbf{k}_s^R] \in \mathbb{R}^{576}$:

$$
z_{t,s}^{(i)} = \frac{\tilde{\mathbf{q}}_{t,i}^\top \tilde{\mathbf{c}}_s}{\sqrt{d_h + d_h^R}}
$$

#### Value-Side Absorption: Deferring $\mathbf{W}_i^{UV}$ to the Output Side

Let $\alpha_{t,s}^{(i)} = \operatorname{Softmax}_s(z_{t,s}^{(i)})$ denote the normalized attention weights. Substituting $\mathbf{v}_{s,i}^C = \mathbf{W}_i^{UV}\mathbf{c}_s^{KV}$ lets us factor $\mathbf{W}_i^{UV}$ out of the sum over historical positions $s$:

$$
\mathbf{o}_{t,i} = \sum_{s=1}^{t} \alpha_{t,s}^{(i)} \mathbf{W}_i^{UV} \mathbf{c}_s^{KV} = \mathbf{W}_i^{UV} \left(\sum_{s=1}^{t} \alpha_{t,s}^{(i)} \mathbf{c}_s^{KV}\right) \triangleq \mathbf{W}_i^{UV} \mathbf{o}_{t,i}'
$$

The core attention kernel runs its weighted sum in the $512$-dimensional latent space to produce $\mathbf{o}_{t,i}' \in \mathbb{R}^{512}$. After attention, each head projects from $512$ down to $128$ via $\mathbf{o}_{t,i} = \mathbf{W}_i^{UV}\mathbf{o}_{t,i}'$, and $\mathbf{W}^O$ maps back to the $7168$-dimensional hidden space.

#### Runtime Factored `bmm` vs. Offline Weight Fusion

Many diagrams draw absorption as offline weight pre-multiplication: $\mathbf{W}_i^{\text{fused}, Q} = \mathbf{W}_i^{UQ}(\mathbf{W}_i^{UK})^\top$ and $\mathbf{W}_i^{\text{fused}, O} = \mathbf{W}_i^O \mathbf{W}_i^{UV}$. Under DeepSeek-V3's dimensions, offline fusion expands weight memory and decode weight-read bandwidth by over $3\times$. The table below compares per-layer parameter counts and per-token multiply-accumulate counts (MACs):

| Side & Execution Mode | Matrix Multiplication Chain | Params per Layer | Relative Factor | Production Trade-Off |
| :--- | :--- | :---: | :---: | :--- |
| **Output side: factored (production default)** | `bmm(o', W_UV)` $[n_h, 512 \to 128]$ + `gemm(W_O)` $[16384 \to 7168]$ | $8.39\text{M} + 117.44\text{M} = \mathbf{125.83\text{M}}$ | $1.00\times$ | Standard in DeepSeek-V3, SGLang, and vLLM, reusing original weights |
| **Output side: offline fused $\mathbf{W}^O\mathbf{W}^{UV}$** | Single `gemm` $[65536 \to 7168]$ | $\mathbf{469.76\text{M}}$ | **$3.73\times$** | Adds ~**$42.0\text{ GB}$** in BF16 across 61 layers and raises FLOPs and weight reads by $3.73\times$ |
| **Query side: factored (production default)** | `gemm(c_Q, W_UQ)` $[1536 \to 16384]$ + `bmm(q_nope, W_UK^T)` $[n_h, 128 \to 512]$ | $25.17\text{M} + 8.39\text{M} = \mathbf{33.55\text{M}}$ | $1.00\times$ | Only transposes or reshapes `wkv_b` views at load time with zero weight bloat |
| **Query side: offline fused $\mathbf{W}^{UQ}(\mathbf{W}^{UK})^\top$** | Single `gemm` $[1536 \to 65536]$ | $\mathbf{100.66\text{M}}$ | **$3.00\times$** | Inflates weights and FLOPs by $3.0\times$, while prefill still needs original `wkv_b` |

The cause is rank geometry. $d_h = 128$ is the narrowest dimension in the chain, whereas $d_c' = 1536$, $d_c = 512$, and $d = 7168$ are much wider. Multiplying two low-rank factors into one dense matrix erases that rank-128 bottleneck and multiplies both weight size and GEMM FLOPs. Production engines instead split and transpose `kv_b_proj` at load time into `W_UK_T` and `W_UV` (`w_kc` and `w_vc` in SGLang) and run `torch.bmm` at runtime. This keeps low-rank FLOPs intact and shares one weight copy across prefill and decode.

### 3.2 Why Prefill Defaults to Unabsorbed MHA While Decode and High-Prefix-Hit Extend Require Absorption

Absorbed mode avoids multi-head KV expansion and heavy HBM reads, but it widens the inner-product dimensions inside core attention.

In unabsorbed standard MHA, per-head $QK^\top$ width is $d_h + d_h^R = 192$ and $PV$ width is $d_v = 128$, totaling **$320$**. In absorbed MQA-128, $QK^\top$ width grows $3.0\times$ to $d_c + d_h^R = 576$ and $PV$ width grows $4.0\times$ to $d_c = 512$, totaling **$1088$**. Core attention FLOPs therefore rise by **$1088 / 320 = 3.4\times$**.

![Comparison of unabsorbed MHA prefill vs. absorbed MQA-128 decode and high-prefix-hit paths with crossover analysis](./assets/mla-weight-absorption-prefill-vs-decode.svg)

Let $S_q$ be the new query length and $S_{kv} = C + S_q$ the total visible KV length, where $C$ is the matched prefix cache length. Below we compare total FLOPs for up-projection or absorption plus core attention, counting each MAC as 2 FLOPs and omitting path-invariant $\mathbf{W}^{DQ}, \mathbf{W}^{DKV}, \mathbf{W}^{KR}, \mathbf{W}^O$:

$$
F_{\text{MHA}} = 2 n_h (d_h + d_v) d_c S_{kv} + 2 n_h (d_h + d_h^R + d_v) S_q S_{kv} = 2 n_h S_{kv} \left(131{,}072 + 320 S_q\right)
$$

$$
F_{\text{MQA}} = 2 n_h (d_h + d_v) d_c S_q + 2 n_h (2 d_c + d_h^R) S_q S_{kv} = 2 n_h S_q \left(131{,}072 + 1088 S_{kv}\right)
$$

Setting $F_{\text{MQA}} < F_{\text{MHA}}$ and canceling $2 n_h$ gives the pure-FLOPs crossover condition:

$$
768\, S_q S_{kv} < 131{,}072\, (S_{kv} - S_q) \iff S_q < 170.7 \left(1 - \frac{S_q}{S_{kv}}\right)
$$

Together with HBM bandwidth limits, this inequality defines three serving regimes.

#### Cold Long Prefill ($C = 0,\; S_q = S_{kv}$)

Here the right-hand side equals $0$. Absorbed mode saves zero projection FLOPs while paying $3.4\times$ higher core attention FLOPs, and the same $3.4\times$ ratio holds under causal triangular masking. Because long prefill is compute-bound, engines must run the unabsorbed MHA path.

#### Autoregressive Decode ($S_q = 1,\; S_{kv} \gg 1$)

Because $1 \ll 170.7$, absorbed mode wins on both FLOPs and memory traffic. All $128$ query heads now share a single $576$-dimensional cache read of $1{,}152\text{ B/tok}$. Following FlashMLA's analysis (`docs/20250422-new-kernel-deep-dive.md`), without tensor parallelism ($h_q = 128$), single-step decode arithmetic intensity becomes:

$$
\mathrm{AI}_{\text{MQA}} = \frac{2 h_q s_q s_k (d_k + d_v)}{2 s_k d_k} = h_q s_q \cdot \frac{576 + 512}{576} \approx 241.8\, s_q \text{ FLOPs/Byte}
$$

Arithmetic intensity rises by two orders of magnitude over unabsorbed MHA (~$1.0\text{ FLOP/Byte}$). Decode attention reaches the H800 SXM5 ridge point (~$258\text{ FLOPs/Byte}$) and puts Tensor Cores to work. With MTP (Multi-Token Prediction, $s_q \ge 2$), arithmetic intensity exceeds $480\text{ FLOPs/Byte}$, moving firmly into the compute-bound regime.

#### Chunked Prefill and High-Prefix-Hit Extend ($C \gg S_q$)

Consider multi-turn chat or shared system prompts with a short new suffix $S_q$, such as $C = 16\text{K}$ and $S_q = 64$. Unabsorbed MHA must gather all $16\text{K}$ cached latents and expand them via `kv_b_proj` into $1\text{ GiB}$-scale temporary $K, V$ buffers. That decompression consumes heavy compute and HBM bandwidth. At low $S_q / S_{kv}$ ratios, running **absorbed MQA for extend (Absorbed Extend)** skips decompression and streams the cached prefix at $1{,}152\text{ B/tok}$.

## 4. Kernel and Serving Engine Implementations: FlashMLA, SGLang, and vLLM

Absorbed MLA changes both the tensor geometry and bottleneck profile of the attention kernel. Serving frameworks must also switch dynamically between unabsorbed and absorbed paths inside the same model instance.

### 4.1 Non-Standard Kernel Constraints of Absorbed MLA and FlashMLA's Design

Standard FlashAttention-2/3 kernels assume symmetric head widths $d_{qk} = d_v \in \{64, 128, 256\}$ and modest query-to-KV head ratios such as 8:1 for GQA-8. Absorbed MLA introduces four non-standard hardware constraints.

#### Asymmetric Ultra-Wide Head Dimensions ($d_{qk} = 576 \neq d_v = 512$)

In absorbed mode, $K$ is the 576-dimensional vector $[\mathbf{c}_s^{KV};\, \mathbf{k}_s^R]$, while $V$ reuses the first 512 dimensions $\mathbf{c}_s^{KV}$ in place. This avoids extra HBM loads but makes $QK^\top$ and $PV$ asymmetric. With $d_v = 512$, one $64 \times 512$ FP32 output accumulator tile alone occupies $32{,}768$ 32-bit registers, half of the $65{,}536$ registers on an entire Hopper SM.

#### Extreme MQA-128 and Compute-Bound Seesaw Scheduling

In DeepSeek's serving stack, decode nodes use data parallelism (DP) instead of tensor parallelism (TP) for attention layers. Keeping all $h_q = 128$ query heads on one GPU sharing one KV head shifts decode from memory-bound to compute-bound. Because an SM register file cannot hold two $64 \times 512$ output accumulators, FlashAttention-3's double-buffered ping-pong schedule does not fit.

FlashMLA (`docs/20250422-new-kernel-deep-dive.md`) solves this with **Seesaw Scheduling**. It splits the $64 \times 512$ output accumulator vertically into left half $O_L$ ($64 \times 256$, Warpgroup 0) and right half $O_R$ ($64 \times 256$, Warpgroup 1). Each iteration interleaves WGMMA matrix multiplies and CUDA Core Online Softmax rescaling across two KV tiles ($K_0, K_1$). The kernel also breaks each $64 \times 576$ tile into nine $64 \times 64$ TMA loads overlapped with GEMM stages and tagged with `EVICT_FIRST` hints. On H800 SXM5, this reaches up to $660\text{ TFLOPS}$ (~$80\%$ of throttled peak) and $3{,}000\text{ GB/s}$ effective HBM bandwidth.

#### Split-KV Parallelism and Persistent Tile Scheduling

At small batch sizes with long sequences, partitioning only across `(batch, head_group)` leaves SMs idle. Before the layer loop, FlashMLA calls `get_mla_metadata` once to build a persistent schedule (`tile_scheduler_metadata` and `num_splits`). The kernel splits long KV sequences evenly across all SMs to compute partial outputs and `lse` values, then merges them in a `combine` kernel. Hopper's **Programmatic Dependent Launch (PDL)** overlaps the tail of `splitkv_mla` with `combine` startup.

#### Paged KV Cache and Low-Bit Quantization Layout Evolution

FlashMLA natively reads a paged `block_table` (default page size $64$ tokens) to prevent variable-length memory fragmentation. For Hopper and DeepSeek-V3/V3.2 (`ba89a34`), it provides BF16 dense decode and a `656 B/token` FP8 sparse layout. That layout stores $512\text{ B}$ of `float8_e4m3` latent, $16\text{ B}$ for four FP32 block scales, and $128\text{ B}$ in BF16 for the 64-dimensional RoPE key to preserve positional accuracy.

On mainline as of December 2026 (`98cea92`), FlashMLA targets NVIDIA Blackwell (SM100/SM103) and DeepSeek-V4.1's `head_dim = 512` design. It adds fully quantized `528 B/token` (FP8 + `ue8m0` scales) and `288 B/token` (FP4 `e2m1` + `e4m3` scales) layouts. The kernel also fuses Q-RoPE, core attention, inverse O-RoPE, and FP8 conversion into one pass.

### 4.2 Dual-Path and Chunked-Prefix Dispatch in SGLang and vLLM

Serving engines must handle cold prefill, high-prefix-hit extend, and autoregressive decode in one process. Both upstream SGLang (`a879a02`) and vLLM (`42c5c58`) share one weight copy and dispatch dynamically by workload, with distinct thresholds and chunking rules for prefix-cached extends:

| Dimension | SGLang (`a879a02`) | vLLM (`42c5c58`) |
| :--- | :--- | :--- |
| **Core source paths** | `python/sglang/srt/models/deepseek_common/attention_backend_handler.py`, `attention_forward_methods/forward_mha.py`, `forward_mla.py` | `vllm/model_executor/layers/attention/mla_attention.py`, `vllm/v1/attention/backends/mla/flashmla.py` |
| **Weight preprocessing** | Splits `kv_b_proj` into `w_kc` (absorbed key) and `w_vc` (absorbed value) while retaining the original projection for MHA expansion | Calls `split_kv_b_proj` inside `process_weights_after_loading` to pre-transpose `W_UK_T` and `W_UV` |
| **Prefix-free prefill** | Dispatches to `MHA` or `MHA_ONE_SHOT` (unabsorbed $d_{qk}=192, d_v=128$) when `sum_extend_prefix_lens == 0` | Routes via `split_decodes_and_prefills` into `num_mha_tokens` and runs `forward_mha` |
| **Decode / speculative verification** | All decodes, speculative verification, CUDA Graph capture (`tc_piecewise` / `breakable`), and CP always take absorbed `AttnForwardMethod.MLA` | Routes decodes and short extends matching `reorder_batch_threshold` (`treat_short_extends_as_decodes`) into `num_mqa_tokens` via absorbed `forward_mqa` |
| **Prefix-cached extend / chunked prefill** | When $0 < \sum\text{prefix\_len} < 8192$ (`SGLANG_CHUNKED_PREFIX_CACHE_THRESHOLD`) or chunked prefix caching is disabled, runs **absorbed `MLA`** directly to skip decompression. Above the threshold, switches to `MHA_ONE_SHOT` (total length $\le 128\text{K}$) or `MHA_CHUNKED_KV` with chunked expansion and `merge_state` | When cached prefix context is present (`chunked_context is not None`), `_compute_prefill_context` gathers cached latents chunk by chunk into a bounded `chunked_prefill_workspace`, expands each chunk through `kv_b_proj`, and combines partial LSE states via `merge_attn_states` to avoid OOM from full prefix expansion |

Both designs show that **bounding temporary workspace memory during chunked prefill matters as much as FLOPs optimality**. Even when FLOPs favor unabsorbed MHA, expanding $100\text{K}$ cached tokens through `kv_b_proj` into 128-head $K, V$ tensors in one shot allocates over $6\text{ GiB}$ and causes OOM. SGLang's `MHA_CHUNKED_KV` and vLLM's `_compute_prefill_context` therefore expand cached prefixes in fixed-size chunks. They then merge chunk outputs losslessly with FlashAttention's online Log-Sum-Exp (LSE) reduction.

### 4.3 Reference Implementation Comparing Unabsorbed and Absorbed MLA Forward Passes

The compact PyTorch reference below mirrors `inference/model.py` in `deepseek-ai/DeepSeek-V3` and `mla_attention.py` in vLLM. It runs both unabsorbed MHA prefill and absorbed MQA-128 decode from the same weights with numerically identical outputs:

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

Each `einsum` maps directly to a production engine operator. `torch.einsum("bshd,hdc->bshc", q_nope, w_uk)` maps to `torch.bmm(q_nope, W_UK_T)` in SGLang and vLLM. Latent-space MQA-128 attention between `q_mqa` and `k_mqa` maps to `flash_mla_with_kvcache`. Finally, `torch.einsum("bshc,hvc->bshv", o_latent, w_uv)` maps to the factored post-attention `torch.bmm(o_latent, W_UV)` before `out_proj`.

## 5. Related Reading

Absorbed MQA-128 MLA relieves the dense decode bandwidth bottleneck and also serves as the prerequisite for DeepSeek's sparse attention and million-token context architectures:

- [DeepSeek Sparse Attention (DSA) in MLA's MQA Mode: Memory Constraints and Kernels](/post/deepseek-sparse-attention-mla-kernel). Explains how DeepSeek-V3.2 reuses absorbed MLA's shared KV slot so 128 query heads share one Top-$k$ gather stream without saturating HBM bandwidth.
- [DeepSeek-V4 Hybrid Attention: CSA, HCA, and Million-Token KV Cache Compression](/post/deepseek-v4-csa-hca-hybrid-attention). Contrasts how DeepSeek-V4 drops $\mathbf{W}^{UK}/\mathbf{W}^{UV}$ mode switching for a native single-head `K=V` base with overlapping sequence compression.
- [SGLang RadixAttention and Radix KV Cache: Design and Implementation](/post/sglang-radix-kv-cache). Details host-side radix-tree slot management and reference-counted locks, which supply prefix-hit metadata for choosing between absorbed `MLA` and `MHA_CHUNKED_KV`.

## References

1. DeepSeek-AI. **[DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434)**. arXiv:2405.04434, 2024. — Section 2.1 introduces Multi-Head Latent Attention (MLA), decoupled RoPE, and inference-time weight absorption.
2. DeepSeek-AI. **[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)**. arXiv:2412.19437, 2024. — Section 2.1 (Equations 1–11) specifies the full 671B MLA dimensions and forward equations.
3. DeepSeek-AI. **[DeepSeek-V3 Official Inference Implementation](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/model.py)**. GitHub (`9b4e978`), 2025. — `class MLA` provides side-by-side `naive` unabsorbed and `absorb` absorbed paths, `RMSNorm` cache placement, and YaRN `mscale` adjustments.
4. Jiashi Li, Shengyu Liu, Yuanhang Sun. **[FlashMLA: Efficient MLA Decoding Kernels](https://github.com/deepseek-ai/FlashMLA)** & **[A Deep-Dive Into the New Flash MLA Kernel](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/docs/20250422-new-kernel-deep-dive.md)**. GitHub (`ba89a34` / `98cea92`), 2025–2026. — Details MQA-128 arithmetic intensity analysis, Seesaw Scheduling under Hopper register limits, Split-KV tile scheduling, and FP8/FP4 cache layout evolution.
5. SGLang Team. **[SGLang DeepSeek MLA Backend Handler & Forward Methods](https://github.com/sgl-project/sglang/blob/a879a021659c207322927dc82c505f5f8d6e9274/python/sglang/srt/models/deepseek_common/attention_backend_handler.py)**. GitHub (`a879a02`), 2026. — Reference for dispatch thresholds and implementation details across `MHA`, `MHA_ONE_SHOT`, `MHA_CHUNKED_KV`, and absorbed `MLA`.
6. vLLM Team. **[vLLM Common MLA Attention Implementation](https://github.com/vllm-project/vllm/blob/42c5c580c7faeb5b047055389ba32fcd54f8f4dd/vllm/model_executor/layers/attention/mla_attention.py)**. GitHub (`42c5c58`), 2026. — Reference for `split_decodes_and_prefills`, `process_weights_after_loading`, `forward_mha`/`forward_mqa`, and chunked-workspace LSE merging in `_compute_prefill_context`.
7. Noam Shazeer. **[Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150)**. arXiv:1911.02150, 2019. — Introduces Multi-Query Attention (MQA) and analyzes the KV memory-bandwidth bottleneck in autoregressive decoding.
8. Joshua Ainslie et al. **[GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)**. EMNLP 2023 / arXiv:2305.13245, 2023. — Introduces Grouped-Query Attention (GQA), establishing a quality-versus-KV-sharing baseline between MHA and MQA.
