---
title: "From Safe Softmax and Online Softmax to FlashAttention: Tiled Reordering and All-Masked NaN Boundaries"
subtitle: "Starting from GPU memory intuition and hand-worked toy examples to derive Online Softmax, FlashAttention-1/2/3 tiling and backward recomputation, and verify NaN guards for all-(-inf) masked rows"
keywords: ["FlashAttention", "Online Softmax", "Memory Optimization", "CUDA", "Numerical Stability"]
summary: "Standard Attention hits a memory wall on long sequences because row-wise Softmax normalization forces O(N²) intermediate matrices back to HBM. Starting from GPU memory intuition and concrete numerical walkthroughs, this post derives Safe Softmax, Online Softmax, and FlashAttention-1/2/3 tiling and recomputation, then checks upstream source code to unpack all-(-inf) masked row NaN boundaries and safe wrappers."
sourceUpdated: "2026-12-21"
---

Plain matrix multiplication (GEMM) easily saturates GPU compute, yet swapping GEMM for standard Attention causes throughput to drop sharply on long sequences. The only extra ingredient between them is a row-wise Softmax, but that single operator breaks a cleanly tileable computation into multiple memory round trips—forcing the kernel to write and re-read $N \times N$ intermediate score and probability matrices in global memory (HBM).

The algorithmic path around this bottleneck is clean and sequential: **Safe Softmax** eliminates exponential overflow, **Online Softmax** fuses the max-finding and denominator passes into a single running recurrence, and **FlashAttention** embeds that online rescaling directly inside the tiled matrix loop so intermediate scores and probabilities stay in fast on-chip SRAM and get consumed in place. This post starts from hardware intuition and 3–4 number hand-worked examples, builds up to full tiled Attention, backward recomputation, and the three generations of FlashAttention, and finishes by checking upstream source code on a common production failure mode: all-masked rows triggering `NaN`.

> [!NOTE] Notation Conventions and Source Verification Baseline
> Unless stated otherwise, equations are written for a single attention head with sequence length $N$ ($N_q, N_k$ when asymmetric), head dimension $d$, input matrices $Q, K, V \in \mathbb{R}^{N \times d}$, and scaling factor $\tau = 1/\sqrt{d}$. The attention score matrix is $S = \tau Q K^\top \in \mathbb{R}^{N \times N}$, the probability matrix is $P = \operatorname{softmax}(S) \in \mathbb{R}^{N \times N}$, and the output is $O = P V \in \mathbb{R}^{N \times d}$.
>
> All kernel guards and framework behaviors cited here were verified against upstream main-branch snapshots: [`Dao-AILab/flash-attention`](https://github.com/Dao-AILab/flash-attention) (`csrc/flash_attn/src/softmax.h`, `csrc/flash_attn/src/flash_bwd_kernel.h`, `hopper/softmax.h`, commit `0d037635`, 2026-12-18) and [`pytorch/pytorch`](https://github.com/pytorch/pytorch) (`aten/src/ATen/native/transformers/attention.cpp`, `tools/autograd/derivatives.yaml`, `aten/src/ATen/native/transformers/cuda/mem_eff_attention/kernel_forward.h`, commit `010e007f`, 2026-12-21).

---

## 1. Why Attention Bottlenecks on Memory Traffic While GEMM Does Not

### 1.1 Building Hardware Intuition First: Fast Compute, Slow Data Movement

Before reading FlashAttention equations, one basic hardware fact explains almost everything: **GPU compute throughput and GPU memory bandwidth differ by orders of magnitude**.

You can picture a GPU as two distinct tiers:

- **On-chip workbench (SRAM / Shared Memory + Registers)**: Right next to the compute units with enormous bandwidth (tens of TB/s), but tiny capacity—only tens of megabytes across the entire chip.
- **Off-chip warehouse (HBM global memory)**: Holds tens of gigabytes of weights and activations, but transfers data an order of magnitude slower (2–3 TB/s).

Compute units can execute hundreds of multiply-adds in the time it takes to fetch one byte from HBM. If a kernel dumps intermediate values back to HBM after a few arithmetic steps and loads them again in the next step, the Tensor Cores spend most of their time waiting on memory. Comparing two common training GPUs illustrates the gap:

| Memory Tier | Location & Sharing Scope | A100 SXM4 (80 GB) | H100 SXM5 (80 GB) | Management |
| :--- | :--- | :--- | :--- | :--- |
| Registers | Inside each SM, thread-private | 256 KB / SM (27 MB total) | 256 KB / SM (33 MB total) | Compiler-allocated |
| Shared Memory (SRAM) | Inside each SM, shared per thread block | 192 KB / SM (108 SMs ≈ 20 MB, ~19 TB/s) | 256 KB / SM (132 SMs ≈ 33 MB, up to 228 KB configurable, ~33 TB/s) | Programmer-managed |
| L2 Cache | Chip-wide on-chip cache | 40 MB | 50 MB | Hardware-managed |
| Global Memory (HBM) | Off-chip stacked memory, chip-wide | 80 GB HBM2e, 2.04 TB/s (40 GB SKU: 1.56 TB/s) | 80 GB HBM3, 3.35 TB/s | Explicit kernel load/store |
| Host DRAM | CPU main memory | Hundreds of GB to TB via PCIe/NVLink | Hundreds of GB to TB via PCIe/NVLink | Explicit H2D / D2H copy |

To tell whether an operator is bottlenecked by data movement or by math, we measure its **arithmetic intensity**:

$$
\text{Arithmetic Intensity} = \frac{\text{Floating-Point Operations (FLOPs)}}{\text{HBM Traffic (Bytes)}}
$$

Dividing peak compute by HBM bandwidth defines the Roofline ridge point:

- **A100 SXM4 (80 GB)**: Dense FP16/BF16 Tensor Core peak $312\text{ TFLOPS}$, HBM2e bandwidth $2.04\text{ TB/s}$, ridge point $\approx 153\text{ FLOPs/Byte}$ (40 GB SKU at $1.56\text{ TB/s}$ has a ridge point of $\approx 201\text{ FLOPs/Byte}$).
- **H100 SXM5 (80 GB)**: Dense FP16/BF16 Tensor Core peak $989\text{ TFLOPS}$, HBM3 bandwidth $3.35\text{ TB/s}$, pushing the ridge point up to $\approx 295\text{ FLOPs/Byte}$.

Below this threshold, an operator is **memory-bandwidth-bound**—adding compute units yields no speedup. Above it, the operator is **compute-bound**, and Tensor Cores can run near full utilization. On H100, a kernel must perform nearly 300 floating-point operations for every byte moved from HBM just to keep the math units fed.

### 1.2 Doing the Memory Math: Why Adding Softmax Stalls the Kernel

Plain matrix multiplication $C = A B$ ($A \in \mathbb{R}^{M \times K}, B \in \mathbb{R}^{K \times N}$) is strictly additive. Every output tile $C_{ij}$ splits cleanly into partial sums along the reduction dimension $K$:

$$
C_{ij} = \sum_{k} A_{ik} B_{kj}
$$

Once a thread block loads a $128 \times 128$ tile of $A_{ik}$ and $B_{kj}$ into SRAM, every element gets reused across $128$ multiply-adds. Loading a single tile pair costs $2 \times 128^2 \times 2\text{ Bytes} = 64\text{ KiB}$ (FP16) while performing $2 \times 128^3 \approx 4.19\text{M}$ FLOPs—already $64\text{ FLOPs/Byte}$ for one tile, and larger tiles with register reuse push well past the Roofline ridge point. Remove Softmax from Attention and compute just $(Q K^\top) V$, and the same tiled accumulation applies without ever materializing an $N \times N$ intermediate matrix in HBM.

Adding row-wise Softmax breaks this additivity. Under the textbook definition, computing probability $P_{ij}$ requires seeing all $N$ scores $S_{i, 1 \dots N}$ in row $i$ first so you can find the row maximum and the exponential sum denominator. Standard PyTorch / CUDA implementations therefore split Attention into three separate kernels and materialize two $N \times N$ matrices in HBM:

1. **Score GEMM**: Read $Q, K$ from HBM ($2Nd$), compute $S = \tau Q K^\top$, and write $S$ back to HBM ($N^2$).
2. **Row-wise Softmax**: Read $S$ from HBM ($N^2$ if fused on-chip, or $3N^2$ for multi-pass Safe Softmax when rows exceed on-chip memory), compute $P$, and write $P$ back to HBM ($N^2$). Softmax performs only a handful of scalar ops per element—arithmetic intensity under $2\text{ FLOPs/Byte}$—making it strictly HBM-bound.
3. **Output GEMM**: Read $P, V$ from HBM ($N^2 + Nd$), compute $O = P V$, and write $O$ back to HBM ($Nd$).

Plugging in typical LLM parameters makes the overhead concrete: take sequence length $N = 8192$, head dimension $d = 128$, $32$ heads, and FP16/BF16 (2 bytes per element):

- One $Q, K, V$, or $O$ matrix for a single head: $N d = 1{,}048{,}576$ elements = **$2\text{ MiB}$**.
- One $S$ or $P$ matrix for a single head: $N^2 = 67{,}108{,}864$ elements = **$128\text{ MiB}$**—**$64\times$** larger than $Q$.
- Across 32 heads, storing $S$ and $P$ alone consumes **$8\text{ GiB}$** for a single layer.
- Even with an on-chip fused Softmax reading $S$ once, single-head forward HBM traffic reaches $4Nd + 4N^2 = 520\text{ MiB}$; across 32 heads that is **$16.25\text{ GiB}$** moved, of which **$16\text{ GiB}$** goes purely into writing and reading $S$ and $P$ (rising to **$24.25\text{ GiB}$** if Softmax runs as three unfused passes).

At $32\text{K}$ or $128\text{K}$ context, the quadratic $N^2$ term rapidly exhausts both HBM capacity and bandwidth. Keeping $S$ and $P$ entirely inside on-chip SRAM requires breaking Softmax's blocking dependence on full-row global statistics.

---

## 2. Walking Through Concrete Numbers: Naive, Safe, and Online Softmax

### 2.1 Why Naive Softmax Overflows and How Safe Softmax Fixes It

Given a score vector $\mathbf{x} = (x_1, \dots, x_N)$ of length $N$, the raw definition (Naive Softmax) is:

$$
y_j = \frac{e^{x_j}}{\sum_{k=1}^{N} e^{x_k}}
$$

Evaluating this formula directly overflows almost immediately in half precision. Take a 3-element example: $\mathbf{x} = [100, 102, 101]$.

- The largest finite FP16 number is only $65{,}504$, so any $x_j > \ln(65504) \approx 11.09$ overflows $e^{x_j}$ to `inf`.
- For $\mathbf{x} = [100, 102, 101]$, even $e^{100} \approx 2.69 \times 10^{43}$ exceeds FP32's ceiling ($\approx 3.40 \times 10^{38}$). All three exponentials become `inf`, and division yields `inf / inf = NaN`.
- Even BF16 (dynamic range up to $\approx 3.39 \times 10^{38}$) overflows whenever an input exceeds $\ln(3.39 \times 10^{38}) \approx 88.7$.

**Safe Softmax** uses the shift invariance of the exponential function: first compute the row maximum $m = \max_{1 \le k \le N} x_k$, then subtract $m$ from every entry:

$$
y_j = \frac{e^{x_j - m}}{\sum_{k=1}^{N} e^{x_k - m}}
$$

This multiplies numerator and denominator by the constant $e^{-m}$, leaving the mathematical output unchanged. Returning to $\mathbf{x} = [100, 102, 101]$:

1. Find the max: $m = \max(100, 102, 101) = 102$.
2. Shift by $102$: $[-2, 0, -1]$, so every exponent is $\le 0$.
3. Exponentiate and sum: $e^{-2} \approx 0.1353$, $e^{0} = 1.0000$, $e^{-1} \approx 0.3679$, giving denominator $\ell \approx 1.5032$.
4. Normalize: $[0.0900, 0.6652, 0.2447]$.

After subtracting $m$, every exponential lies in $(0, 1]$, completely eliminating overflow. As long as at least one entry is finite, the maximum produces $e^0 = 1$, guaranteeing $\ell \ge 1$ and preventing simultaneous underflow to zero.

The cost of Safe Softmax is an extra global pass. When $N$ exceeds on-chip storage, the algorithm makes three passes over global memory:

1. **Pass 1 (read)**: Scan $x_1 \dots x_N$ to find global maximum $m$.
2. **Pass 2 (read)**: Scan $x_1 \dots x_N$ again to accumulate $\ell = \sum_{k=1}^{N} e^{x_k - m}$.
3. **Pass 3 (read + write)**: Read $x_1 \dots x_N$ a third time to compute $y_j = e^{x_j - m} / \ell$ and write it out.

Every element incurs 3 global reads and 1 global write (4 memory accesses total), creating heavy memory traffic.

### 2.2 Online Softmax: Computing the Denominator in One Pass Before Seeing Every Value

A natural question comes up immediately: **if every exponential must subtract the row-wide maximum $m$, how can you compute the denominator before reaching the last element?**

**Online Softmax** (Milakov and Gimelshein, `arXiv:1805.02867`) solves this directly: **maintain a running denominator scaled to the largest value seen so far; whenever a strictly larger value arrives, multiply the old denominator by the single correction factor $e^{m_{\text{old}} - m_{\text{new}}}$ to rebase it onto the new maximum, with no need to re-read earlier elements.**

Why does multiplying by $e^{m_{\text{old}} - m_{\text{new}}}$ work? Every term in the old denominator has the form $e^{x_k - m_{\text{old}}}$, so multiplying by $e^{m_{\text{old}} - m_{\text{new}}}$ cancels $m_{\text{old}}$ inside the exponent:

$$
e^{x_k - m_{\text{old}}} \cdot e^{m_{\text{old}} - m_{\text{new}}} = e^{x_k - m_{\text{new}}}
$$

Let us walk through 4 concrete numbers, $\mathbf{x} = [1.0, 3.0, 2.0, 4.0]$, starting from $m_0 = -\infty, \ell_0 = 0$:

| Step $j$ | Input $x_j$ | Max Update $m_{\text{old}} \to m_{\text{new}}$ | Rescale Factor $\alpha = e^{m_{\text{old}} - m_{\text{new}}}$ | New Term $e^{x_j - m_{\text{new}}}$ | Updated Denominator $\ell_j = \ell_{j-1}\cdot\alpha + e^{x_j - m_{\text{new}}}$ |
| :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | $1.0$ | $-\infty \to 1.0$ | $0$ (initial baseline) | $e^{1.0-1.0} = 1.0000$ | $\ell_1 = 1.0000$ |
| 2 | $3.0$ | $1.0 \to 3.0$ (updated) | $e^{1.0-3.0} = e^{-2} \approx 0.1353$ | $e^{3.0-3.0} = 1.0000$ | $\ell_2 = 1.0000 \times 0.1353 + 1.0000 = 1.1353$ |
| 3 | $2.0$ | $3.0 \to 3.0$ (unchanged) | $e^{3.0-3.0} = 1.0000$ | $e^{2.0-3.0} = e^{-1} \approx 0.3679$ | $\ell_3 = 1.1353 \times 1.0000 + 0.3679 = 1.5032$ |
| 4 | $4.0$ | $3.0 \to 4.0$ (updated) | $e^{3.0-4.0} = e^{-1} \approx 0.3679$ | $e^{4.0-4.0} = 1.0000$ | $\ell_4 = 1.5032 \times 0.3679 + 1.0000 = 1.5530$ |

Cross-check against standard Safe Softmax: with $m = 4.0$,

$$
\ell = e^{1.0-4.0} + e^{3.0-4.0} + e^{2.0-4.0} + e^{4.0-4.0} = e^{-3} + e^{-1} + e^{-2} + e^{0} \approx 0.0498 + 0.3679 + 0.1353 + 1.0000 = 1.5530
$$

They match exactly. In general form, scanning $j = 1, \dots, N$ maintains only two scalars $m_j$ and $\ell_j$ (initialized to $m_0 = -\infty, \ell_0 = 0$):

$$
m_j = \max(m_{j-1},\, x_j)
$$

$$
\ell_j = \ell_{j-1} \cdot e^{m_{j-1} - m_j} + e^{x_j - m_j}
$$

Induction proves exact equivalence to Safe Softmax:

- **Base case ($j = 1$)**: $m_1 = x_1$ and $\ell_1 = 1 = \sum_{k=1}^{1} e^{x_k - m_1}$ (in code, initialize $\ell_1 = 1$ directly rather than evaluating $0 \cdot e^{-\infty}$).
- **Inductive step**: Assuming $\ell_{j-1} = \sum_{k=1}^{j-1} e^{x_k - m_{j-1}}$, substituting into step $j$ gives:

$$
\ell_j = \left(\sum_{k=1}^{j-1} e^{x_k - m_{j-1}}\right) e^{m_{j-1} - m_j} + e^{x_j - m_j} = \sum_{k=1}^{j-1} e^{x_k - m_j} + e^{x_j - m_j} = \sum_{k=1}^{j} e^{x_k - m_j}
$$

Because $m_j \ge m_{j-1}$ and $m_j \ge x_j$ at every step, neither exponent ever exceeds $0$, preserving Safe Softmax's overflow immunity.

Even better, this recurrence is **associative**. Split a row into two segments, compute local statistics $(m^{(1)}, \ell^{(1)})$ and $(m^{(2)}, \ell^{(2)})$ independently, and merge them symmetrically:

$$
m = \max\!\left(m^{(1)},\, m^{(2)}\right), \qquad \ell = \ell^{(1)} e^{m^{(1)} - m} + \ell^{(2)} e^{m^{(2)} - m}
$$

This lets GPU threads process disjoint slices in parallel before reducing, and directly opens the door to tiled Attention.

The table below compares memory traffic across the three Softmax algorithms:

| Algorithm | Overflow-Safe | Input Passes | Global Memory Ops per Element | Hardware & Engineering Impact |
| :--- | :--- | :---: | :---: | :--- |
| Naive Softmax | No (overflows for $x > 11.09$ in FP16) | 2 passes | 3 (2 reads, 1 write) | Unusable for LLM training or inference |
| Safe Softmax | Yes (subtracts global max $m$) | 3 passes | 4 (3 reads, 1 write) | Numerically safe, high memory redundancy on long rows |
| Online Softmax | Yes (tracks monotonic $m_j$) | 2 passes | 3 (2 reads, 1 write) | ~1.3× speedup standalone, up to ~5× fused with Top-K (`arXiv:1805.02867`); breaks cross-block sequential dependency |

For standalone Softmax, Online Softmax still needs a second read pass to emit the probability vector $y_j$. Attention, however, never needs $P$ materialized—only the weighted sum $O = P V$. Placing the weighted accumulation of $V$ inside the same rescaling loop eliminates that second global pass altogether.

---

## 3. Embedding Online Softmax into Tiled Attention: FlashAttention Derivation and Evolution

### 3.1 A Tiny Example First: 1 Query Row Facing 2 KV Blocks

Before writing full matrix indices, let us reuse those exact four scores in a minimal "1 Query row + 2 KV blocks" walkthrough. To keep mental math easy, let each Value be a 1D scalar ($d = 1$; in real $d = 128$ heads, every feature dimension performs the identical scalar multiply-add):

- **Block 1 (first two tokens)**: scores $s^{(1)} = [1.0, 3.0]$, values $v^{(1)} = [2, 1]$.
- **Block 2 (last two tokens)**: scores $s^{(2)} = [2.0, 4.0]$, values $v^{(2)} = [3, 4]$.

![Step-by-step hand walkthrough of FlashAttention tiled rescaling for a single Query row across two KV blocks](./assets/flashattention-two-block-walkthrough.svg)

Follow the three steps illustrated above:

1. **Step 1 (Process Block 1, establish initial baseline)**:
   - Local max of Block 1: $m^{(1)} = \max(1.0, 3.0) = 3.0$.
   - Unnormalized weights relative to $3.0$: $\tilde{P}^{(1)} = [e^{1.0-3.0}, e^{3.0-3.0}] = [e^{-2}, 1] \approx [0.1353, 1.0000]$.
   - Local denominator sum: $\ell^{(1)} = e^{-2} + 1 \approx 1.1353$.
   - Local **unnormalized weighted sum**: $\tilde{O}^{(1)} = e^{-2}\cdot 2 + 1\cdot 1 \approx 1.2707$.
   - Notice we **do not divide by $\ell^{(1)}$ yet**—just keep $(m^{(1)}, \ell^{(1)}, \tilde{O}^{(1)})$ in on-chip SRAM.

2. **Step 2 (Process Block 2, discover new max and rescale jointly)**:
   - Block 2's local max is $4.0$, updating the running max to $m^{(2)} = \max(3.0, 4.0) = 4.0$.
   - Raising the baseline from $3.0$ to $4.0$ yields the correction factor:
     $$
     \alpha = e^{3.0 - 4.0} = e^{-1} \approx 0.3679
     $$
   - Block 2 evaluates its own local weights against the new baseline $4.0$: $\tilde{P}^{(2)} = [e^{2.0-4.0}, e^{4.0-4.0}] = [e^{-2}, 1] \approx [0.1353, 1.0000]$, with local sum $1.1353$ and weighted contribution $\tilde{P}^{(2)} v^{(2)} = e^{-2}\cdot 3 + 1\cdot 4 \approx 4.4060$.
   - **Key step**: Multiply both the old denominator $\ell^{(1)}$ and the old unnormalized accumulator $\tilde{O}^{(1)}$ by $\alpha$ to rebase them onto $4.0$, then add Block 2's contribution directly:
     $$
     \ell^{(2)} = \alpha \ell^{(1)} + 1.1353 \approx 0.3679 \times 1.1353 + 1.1353 = 0.4177 + 1.1353 = 1.5530
     $$
     $$
     \tilde{O}^{(2)} = \alpha \tilde{O}^{(1)} + 4.4060 \approx 0.3679 \times 1.2707 + 4.4060 = 0.4675 + 4.4060 = 4.8735
     $$
   - Without ever re-reading Block 1's scores or values, Block 1's weights have been rebased exactly to $e^{-3}$ and $e^{-1}$.

3. **Step 3 (Divide by the denominator once at the end)**:
   - After scanning every KV block, perform a single final division:
     $$
     O = \frac{\tilde{O}^{(2)}}{\ell^{(2)}} \approx \frac{4.8735}{1.5530} \approx 3.1381
     $$
   - Also record one scalar log-partition function (Log-Sum-Exp, LSE) for the backward pass:
     $$
     L = m^{(2)} + \ln \ell^{(2)} \approx 4.0 + \ln(1.5530) \approx 4.4402
     $$

Verify against full-sequence Safe Softmax: the full probabilities for $[1.0, 3.0, 2.0, 4.0]$ are $[0.0321, 0.2369, 0.0871, 0.6439]$, and taking the dot product with $[2, 1, 3, 4]$ yields $0.0321\times 2 + 0.2369\times 1 + 0.0871\times 3 + 0.6439\times 4 \approx 3.1381$—identical to the tiled result.

This tiny example also demonstrates the value of **FlashAttention-2's Deferred Rescaling**: in FlashAttention-1, every inner-loop step divided by $\ell^{(j)}$ to keep $O^{(j)}$ normalized, then multiplied back by $\ell^{(j-1)}$ on the next block before rescaling. Deferring division to the very end is mathematically identical while removing scalar divisions and round-trip rescalings from every inner iteration.

### 3.2 Generalizing to Matrix Tiling: Algorithm Flow and Exactness Proof

Once the 1-row, 2-block walkthrough clicks, replacing scalars with row vectors and 2 blocks with $T_c$ matrix tiles yields the complete FlashAttention-2 forward algorithm.

![Memory access evolution from standard Safe Softmax and Online Softmax to FlashAttention-2 tiled execution](./assets/softmax-to-flashattention-tiling.svg)

First, map each symbol clearly:

- $Q_i \in \mathbb{R}^{B_r \times d}$: the $i$-th Query row block ($B_r$ rows held on-chip in the outer loop), with $T_r = \lceil N / B_r \rceil$ blocks total.
- $K_j, V_j \in \mathbb{R}^{B_c \times d}$: the $j$-th Key/Value column block ($B_c$ rows streamed in the inner loop), with $T_c = \lceil N / B_c \rceil$ blocks total.
- $m_i^{(j)} \in \mathbb{R}^{B_r}$: running row-wise maximum across the first $j$ KV blocks.
- $\ell_i^{(j)} \in \mathbb{R}^{B_r}$: running row-wise denominator scaled relative to $m_i^{(j)}$.
- $\tilde{O}_i^{(j)} \in \mathbb{R}^{B_r \times d}$: unnormalized numerator accumulator for the output block.

Under FlashAttention-2's **outer-$Q$, inner-$KV$** schedule, the outer loop pins one $Q_i$ block in on-chip SRAM / registers and initializes $m_i^{(0)} = -\infty$, $\ell_i^{(0)} = \mathbf{0}$, and $\tilde{O}_i^{(0)} = \mathbf{0}$. The inner loop streams $K_j, V_j$ into SRAM for $j = 1, \dots, T_c$ and executes four steps:

1. **Compute tile scores on-chip**: $S_{ij} = \tau Q_i K_j^\top \in \mathbb{R}^{B_r \times B_c}$ (applying causal or sliding-window masks directly here by setting masked entries to $-\infty$).
2. **Update row maxima and rescaling factors**:
   $$
   \tilde{m}_{ij} = \operatorname{rowmax}(S_{ij}), \qquad m_i^{(j)} = \max\!\left(m_i^{(j-1)},\, \tilde{m}_{ij}\right), \qquad \alpha_{ij} = \exp\!\left(m_i^{(j-1)} - m_i^{(j)}\right)
   $$
3. **Compute local unnormalized weights and update denominator**:
   $$
   \tilde{P}_{ij} = \exp\!\left(S_{ij} - m_i^{(j)}\right), \qquad \ell_i^{(j)} = \alpha_{ij} \odot \ell_i^{(j-1)} + \operatorname{rowsum}(\tilde{P}_{ij})
   $$
4. **Rescale old numerator and accumulate current $V_j$ contribution**:
   $$
   \tilde{O}_i^{(j)} = \operatorname{diag}(\alpha_{ij}) \tilde{O}_i^{(j-1)} + \tilde{P}_{ij} V_j
   $$

After all $T_c$ KV blocks complete, perform a single normalization and write final $O_i$ plus scalar log-sum-exp $L_i$ back to HBM:

$$
O_i = \operatorname{diag}\!\left(\ell_i^{(T_c)}\right)^{-1} \tilde{O}_i^{(T_c)}, \qquad L_i = m_i^{(T_c)} + \log \ell_i^{(T_c)}
$$

Why is this tiled algorithm completely exact? Maintaining the invariant $\tilde{O}_i^{(j)} = \sum_{b=1}^{j} \exp(S_{ib} - m_i^{(j)}) V_b$ across blocks and substituting into Step 4 cancels the old maximum $m_i^{(j-1)}$ directly:

$$
\tilde{O}_i^{(j)} = \operatorname{diag}\!\left(e^{m_i^{(j-1)} - m_i^{(j)}}\right) \sum_{b=1}^{j-1} e^{S_{ib} - m_i^{(j-1)}} V_b + e^{S_{ij} - m_i^{(j)}} V_j = \sum_{b=1}^{j} e^{S_{ib} - m_i^{(j)}} V_b
$$

At $j = T_c$, dividing by $\ell_i^{(T_c)} = \sum_{b=1}^{T_c} \operatorname{rowsum}(\exp(S_{ib} - m_i^{(T_c)}))$ recovers the exact row-wise $\operatorname{softmax}(S_i) V$. Numerical differences between FlashAttention and standard Attention come solely from floating-point non-associativity (typically $\sim 10^{-3}$ in BF16 and $\sim 10^{-4}$ in FP16)—there is no low-rank approximation and no sparse pruning.

At the CUDA kernel level, `Dao-AILab/flash-attention` (`softmax.h`) avoids calling natural-base `expf` directly. Instead, it folds $\log_2 e$ into the attention scale upfront and computes $\exp(x - m)$ as `exp2f(x * scale_log2 - m * scale_log2)`, allowing the compiler to emit a single fused multiply-add (`FFMA`) followed by the hardware special function unit's base-2 exponential instruction (`MUFU.EX2`) for lower instruction latency.

In terms of memory complexity, FlashAttention-1 (`arXiv:2205.14135`, Theorem 2) proves that for on-chip SRAM capacity $M$, choosing block sizes $B_c = \lceil M / (4d) \rceil$ and $B_r = \min(\lceil M / (4d) \rceil, d)$ reduces total HBM traffic to $\Theta(N^2 d^2 / M)$. Under FlashAttention-2's outer-$Q$, inner-$KV$ schedule, $Q$ is read once ($Nd$), $O$ is written once ($Nd$), and $K, V$ are each read $T_r = \lceil N / B_r \rceil$ times ($2 N^2 d / B_r$), giving $2Nd + 2N^2 d / B_r$ total HBM transfers. Because $S$ and $P$ live exclusively in SRAM and registers and are never written to HBM, peak activation memory drops from $O(N^2)$ to $O(N)$.

The concise PyTorch reference below mirrors the four-step tiled update, deferred rescaling, and all-masked row guard:

```python title="flash_attention_v2_ref.py"
import math
import torch


def flash_attention_v2_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    block_q: int = 64,
    block_kv: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-head tiled Online Softmax forward with deferred rescaling."""
    n_q, d = q.shape
    n_k = k.shape[0]
    scale = 1.0 / math.sqrt(d)

    out = torch.empty((n_q, d), device=q.device, dtype=q.dtype)
    lse = torch.empty((n_q,), device=q.device, dtype=torch.float32)

    for i in range(0, n_q, block_q):
        q_tile = q[i : i + block_q].float()  # [Br, d], stays on-chip
        br = q_tile.shape[0]
        m_i = torch.full((br,), float("-inf"), device=q.device, dtype=torch.float32)
        l_i = torch.zeros((br,), device=q.device, dtype=torch.float32)
        o_acc = torch.zeros((br, d), device=q.device, dtype=torch.float32)

        for j in range(0, n_k, block_kv):
            k_tile = k[j : j + block_kv].float()  # [Bc, d]
            v_tile = v[j : j + block_kv].float()  # [Bc, d]

            s_ij = (q_tile @ k_tile.transpose(-2, -1)) * scale
            if attn_mask is not None:
                s_ij = s_ij + attn_mask[i : i + br, j : j + k_tile.shape[0]]

            m_tile = s_ij.max(dim=-1).values
            m_new = torch.maximum(m_i, m_tile)

            # Guard -inf - (-inf) when a row has seen only masked keys so far
            m_new_safe = torch.where(torch.isneginf(m_new), torch.zeros_like(m_new), m_new)
            alpha = torch.exp(m_i - m_new_safe)
            p_tilde = torch.exp(s_ij - m_new_safe.unsqueeze(-1))

            l_i = alpha * l_i + p_tilde.sum(dim=-1)
            o_acc = alpha.unsqueeze(-1) * o_acc + p_tilde @ v_tile
            m_i = m_new

        # Deferred rescaling: divide by l_i once at the end; guard zero-sum rows
        empty_row = (l_i == 0.0) | torch.isnan(l_i)
        inv_l = torch.where(empty_row, torch.zeros_like(l_i), 1.0 / l_i)
        out[i : i + br] = (o_acc * inv_l.unsqueeze(-1)).to(q.dtype)
        lse[i : i + br] = torch.where(
            empty_row,
            torch.full_like(m_i, float("inf")),
            m_i + torch.log(l_i.clamp_min(1e-38)),
        )

    return out, lse
```

### 3.3 Backward Pass: Why Doing More Compute Runs Faster

A common puzzle on first reading the FlashAttention paper is the backward pass: **if forward discards the probability matrix $P$ and backward recomputes $QK^\top$ from scratch, total FLOPs go up—so why does wall-clock time go down?**

The answer is the same hardware asymmetry from Section 1: **running one extra on-chip GEMM is much cheaper than writing an $N \times N$ matrix out to HBM and reading it back.**

First, look at how a single saved scalar reconstructs $P$ cleanly. Given upstream gradient $dO \in \mathbb{R}^{N \times d}$, the standard Attention backward equations are:

$$
dV = P^\top dO, \qquad dP = dO \, V^\top
$$

$$
D_i = \sum_{j=1}^{N} P_{ij} dP_{ij}, \qquad dS_{ij} = P_{ij} \left(dP_{ij} - D_i\right)
$$

$$
dQ = \tau \, dS \, K, \qquad dK = \tau \, dS^\top Q
$$

FlashAttention relies on two algebraic identities so that forward only needs to store $O \in \mathbb{R}^{N \times d}$ and one scalar per row, $L_i = m_i + \log \ell_i \in \mathbb{R}^{N}$ (FlashAttention-1 stored $m_i$ and $\ell_i$ separately; FlashAttention-2 folded them into $L_i$):

1. **One-line reconstruction of $P_{ij}$**: Pulling the denominator inside the exponential gives
   $$
   P_{ij} = \frac{e^{S_{ij} - m_i}}{\ell_i} = \exp(S_{ij} - m_i - \log \ell_i) = \exp(S_{ij} - L_i)
   $$
   Test this on the Section 3.1 example: with $L \approx 4.4402$, evaluating $\exp(s_k - 4.4402)$ on $[1.0, 3.0, 2.0, 4.0]$ immediately recovers $[0.0321, 0.2369, 0.0871, 0.6439]$—no row-max pass and no row-sum pass required.
2. **Eliminating $P$ from $D_i$ using $O_i$**: Expanding $D_i$ gives
   $$
   D_i = \sum_{j=1}^{N} P_{ij} (dO_i^\top V_j) = dO_i^\top \left(\sum_{j=1}^{N} P_{ij} V_j\right) = dO_i^\top O_i = \operatorname{rowsum}(dO_i \odot O_i)
   $$
   A lightweight pre-pass scans $O$ and $dO$ to compute $D \in \mathbb{R}^{N}$ before the main backward kernel starts, removing any cross-tile dependency on $P_{i, \cdot}$ when computing $dS_{ij}$.

Comparing compute and memory makes the trade-off obvious: standard Attention backward executes 4 GEMMs ($dV, dP, dQ, dK$), whereas FlashAttention adds one on-chip recomputation of $S_{ij} = \tau Q_i K_j^\top$ for 5 GEMMs—a ~25% FLOP increase in backward (~17% combined across forward + backward, 7 vs. 6 GEMMs). In exchange, it eliminates reading $P$ and reading/writing $dP$ and $dS$ in HBM. On high-TFLOPS GPUs, trading cheap compute for expensive memory traffic cuts both memory footprint and wall-clock latency at once.

### 3.4 From FlashAttention-1 to FlashAttention-3: Breaking Down Each Generation's Hardware Bottleneck

Across all three generations, FlashAttention followed a straightforward engineering loop: profile where the previous kernel leaves hardware underutilized, then redesign around that bottleneck.

1. **FlashAttention-1 (2022, Ampere A100) — what it solved and what remained**:
   - **Solved**: Eliminated $O(N^2)$ HBM materialization of $S$ and $P$, breaking the memory and bandwidth wall for exact long-context Attention.
   - **Remaining bottlenecks**: Achieved only ~25%–40% FP16 Tensor Core utilization on A100 for four reasons: the outer-$KV$, inner-$Q$ loop read and wrote $O_i$ to HBM on every inner step; every inner tile paid a scalar division; thread-block parallelism only covered `(batch, heads)`, under-occupying SMs at small batch / long sequence, while the 4 warps per block used Split-K and had to synchronize through shared memory to accumulate $O_i$; and causal masking still wasted work on completely masked upper-triangular tiles.

2. **FlashAttention-2 (2023, Ampere / Ada) — four targeted fixes**:
   - **Outer-$Q$, inner-$KV$ loop**: Pins $Q_i$ and $\tilde{O}_i$ on-chip so $O_i$ writes to HBM only once at loop exit.
   - **Deferred rescaling**: Drops per-tile scalar division, dividing by $\ell_i$ once at the end and storing a single scalar $L_i$. Because A100's FP16 Tensor Core peak ($312\text{ TFLOPS}$) is $16\times$ its FP32 scalar peak ($19.5\text{ TFLOPS}$), every non-matmul scalar instruction removed directly improves throughput.
   - **Sequence-length parallelism + Split-Q**: Parallelizes across Query blocks to saturate all SMs, and switches intra-block warps to Split-Q so each warp owns disjoint $Q$ rows with zero shared-memory reduction conflicts.
   - **Skipping causal upper-triangular blocks**: Completely skips strictly masked upper-triangular tiles and skips per-element mask checks on fully valid lower-triangular tiles, cutting compute and traffic roughly in half. Utilization on A100 rose to 50%–73%.

3. **FlashAttention-3 (2024, Hopper H100) — adapting to Hopper asynchrony and FP8**:
   - **Previous bottleneck**: Running FlashAttention-2 directly on Hopper H100 dropped utilization back to ~35%. With H100's much higher compute peak, having the same threads run "load $K, V$ → compute $QK^\top$ → compute Softmax → compute $PV$" sequentially left Tensor Cores stalling on memory loads and SFU exponentials.
   - **Core redesign**: Exploits Hopper's asynchronous **TMA (Tensor Memory Accelerator)** copy engine and asynchronous **WGMMA** matrix instructions via **Warp Specialization**—splitting each thread block into dedicated Producer warps (data movement) and Consumer warpgroups (compute), paired with **ping-pong interleaved scheduling** across two consumer warpgroups. While one warpgroup drives Tensor Core `WGMMA`, the other evaluates Softmax `MUFU.EX2` on the SFU, and producers prefetch $K_{j+1}, V_{j+1}$ into SRAM over TMA. Overlapping all three hardware pipelines lifted H100 FP16 utilization to ~75% (~740 TFLOPS). Under FP8, combining block-wise quantization with **Incoherent Processing** reduced outlier error by ~2.6× while approaching 1.2 PFLOPS.

The table below compares all three generations side by side:

| Dimension | FlashAttention-1 (2022, Ampere) | FlashAttention-2 (2023, Ampere / Ada) | FlashAttention-3 (2024, Hopper H100) |
| :--- | :--- | :--- | :--- |
| Primary Hardware Target | Eliminate $O(N^2)$ HBM traffic for intermediate matrices | Cut non-GEMM scalar overhead; raise SM occupancy and warp efficiency | Hide HBM copy and SFU Softmax latency; unlock Hopper async units & FP8 |
| Loop Nesting | Outer $K_j, V_j$, inner $Q_i$ (reads/writes $O_i$ to HBM every inner iteration) | **Outer $Q_i$, inner $K_j, V_j$** ($O_i$ stays on-chip; written to HBM once at end) | Keeps outer-$Q$, inner-$KV$ with ping-pong inter-warpgroup scheduling |
| Rescaling & Scalar Cost | Divides by $\ell_i^{(j)}$ every inner step; saves both $(m_i, \ell_i)$ | **Deferred Rescaling** (single final division); saves single scalar $L_i$ | Overlaps Softmax scalar work asynchronously with `WGMMA` |
| Parallelism & Warp Split | `(batch, heads)` grid only; intra-block **Split-K** (4 warps sync via shared memory for $O_i$) | Adds Query-block sequence parallelism; intra-block **Split-Q** (disjoint $Q$ rows, zero shared-memory write conflicts) | **Warp Specialization**: Producer warps issue async TMA loads; Consumer warpgroups run `WGMMA` + Softmax |
| Causal Mask Optimization | Iterates all blocks, doing wasted math or masking on upper triangle | **Skips strictly masked upper-triangular blocks**; skips mask checks on full lower-triangular blocks (~2× less work) | Keeps block skipping and adds persistent kernels for SM load balancing |
| Precision & Achieved Utilization | ~25%–40% peak FP16 on A100 | 50%–73% peak FP16 on A100; ~35% peak on H100 | ~75% peak FP16 on H100 (~740 TFLOPS); FP8 block quantization + **Incoherent Processing** cuts error ~2.6×, approaching 1.2 PFLOPS |

---

## 4. The All-Masked Row Numerical Boundary: 0/0 NaN Triggers and Framework Differences

Even with the tiled math solid, one edge case accounts for a disproportionate share of production crashes: **a Query row whose keys are all masked out**.

![NaN propagation paths for all-(-inf) masked rows compared against upstream kernel safety guards](./assets/attention-all-masked-nan-guard.svg)

### 4.1 Two Failure Modes Seen in a 3-Token Example

Take a minimal 3-key row where Query row $i$ cannot attend to any of the 3 keys:

- **Approach A (additive $-\infty$ mask)**: The row scores become $[-\infty, -\infty, -\infty]$.
  - Safe Softmax computes the row max: $m_i = -\infty$.
  - Subtracting the max at every position hits the undefined IEEE-754 operation `(-inf) - (-inf) = NaN`.
  - Exponentiating gives $e^{\text{NaN}} = \text{NaN}$, turning the entire probability row into `NaN`.
  - Under Naive Softmax, $e^{-\infty} = 0$ hits `0.0 / 0.0 = NaN`. Under an unguarded Online Softmax, scanning all-masked tiles leaves $m_i = -\infty, \ell_i = 0$, immediately producing `NaN` either in inter-block $\exp((-\infty) - (-\infty))$ or in final `0.0 / 0.0`.

- **Approach B (finite large negative mask `-1e4`)**: The row scores become $[-10000, -10000, -10000]$.
  - Many codebases switch to `-1e4` expecting to avoid `NaN`. Plugging it into Safe Softmax exposes the bug immediately:
  - Row max is $m_i = -10000$;
  - Subtracting the max yields $[0, 0, 0]$;
  - Exponentiating gives $[e^0, e^0, e^0] = [1, 1, 1]$, normalizing to **$[1/3, 1/3, 1/3]$**!

This 3-token example contrasts both failure modes sharply: $-\infty$ crashes training with `NaN`; `-1e4` looks fine when **some** keys are valid (the valid keys set a normal maximum so $e^{-10000 - m_i}$ underflows to $0$), yet when an **entire row is masked**, Safe Softmax raises no error and silently emits a uniform $1/N$ distribution—mixing forbidden padding or future tokens equally into hidden states and backpropagating bogus gradients into masked Keys/Values. Worse still, writing `-1e9` into an FP16 tensor exceeds FP16's limit (`65504`), silently casting it to `-inf` and bringing `NaN` right back.

Once a single forward row becomes `NaN`, training collapse is practically irreversible. Even if downstream cross-entropy loss multiplies that row by `0` via `valid_mask`, IEEE-754 dictates `0.0 * NaN = NaN`, poisoning the entire batch loss. Even if forward skips that row's loss, backward GEMMs $dV = P^\top dO$ and $dK = \tau dS^\top Q$ broadcast a single row's `NaN` across every Key/Value column gradient, corrupting $W_Q, W_K, W_V$ and AdamW's first/second moments (`exp_avg`, `exp_avg_sq`), ruining every subsequent step until checkpoint rollback.

In production systems, all-masked rows creep in via four recurring scenarios:

1. **Left padding combined with causal masking**: In batched decoder inference or RL rollouts with variable-length prompts, left-padding tokens sit at indices earlier than the first valid token; intersecting the causal mask with the padding mask leaves those padding rows with zero visible valid keys.
2. **Sliding window boundary out-of-range**: Intersecting a sliding-window mask with padding or chunk boundaries can leave query positions whose window contains no valid keys.
3. **Empty slices or pad rows in variable-length sequence packing**: After data cleaning or truncation, a sample with zero valid length produces an entirely masked row.
4. **Custom sparse or block masks omitting the diagonal**: Constructing structured masks that inadvertently mask out a query's own diagonal position.

### 4.2 Upstream Source Verification: Behavior Across `F.softmax`, PyTorch SDPA, and FlashAttention

Low-level kernels do not handle all-$-\infty$ rows identically. On the exact same model, changing how a mask is passed (e.g., from `is_causal=True` to an explicit float `attn_mask`) or moving to another GPU architecture switches PyTorch SDPA's backend dispatch—turning a previously masked-over bug into an immediate `NaN` crash.

Checking upstream main-branch source code shows how each path behaves on all-$-\infty$ rows:

| Operator / Backend Path | Verified Source Location | All-`-inf` Row Forward | All-`-inf` Row Backward | Finite Large Negative (e.g., `-1e4`) |
| :--- | :--- | :--- | :--- | :--- |
| Manual `F.softmax(S, dim=-1)` | Standard Safe Softmax | Outputs `NaN` | `NaN` gradients poison weights | **Uniform `1/N` leakage** |
| PyTorch SDPA `MATH` | `attention.cpp:770,1022`; `derivatives.yaml:2972` | Calls `at::_safe_softmax`, zeroes `all(isneginf)` rows via `where_out` | `_softmax_backward_data` reuses zeroed `result`; gradient is `0.0` | `isneginf` is false; **still leaks `1/N`** |
| PyTorch SDPA `MEM_EFFICIENT` (CUTLASS) | `mem_eff_attention/kernel_forward.h:1185-1195,1273-1288` | Replaces `mi == -inf` with `0` in-tile to guard `exp2f(-inf - (-inf))`; finalize sets `s_prime = 1, mi = 0` -> output `0`, `lse = 0` | $S_{ij} = -\infty$ minus `lse = 0` stays $-\infty \implies P_{ij} = 0$; safe gradients (assuming masked $K, V$ hold no `NaN`) | **Uniform `1/N` leakage** |
| `Dao-AILab/flash-attention` FA2 | `csrc/flash_attn/src/softmax.h:76,156,178-181`; `flash_bwd_kernel.h:411-416,536` | Replaces `max == -INFINITY` with `0.f` in-tile; finalize checks `sum == 0.f \|\| sum != sum`, keeps output `0`, writes `lse = Split ? -INFINITY : INFINITY` | Non-split path uses `lse = +INFINITY`, recomputing $P_{ij} = \exp(S_{ij} - (+\infty)) = 0$; no `NaN` in fwd or bwd | Supports built-in mask semantics only; external finite negatives bypass `-inf` guards |
| `Dao-AILab/flash-attention` FA3 | `hopper/softmax.h:78,118,144,151` | Same in-tile `-INFINITY` guard; `finalize` checks `sum == 0.f \|\| sum != sum` and forces `inv_sum = 0.f` to zero output | Paired with `finalize` and backward recomputation guards to zero gradients | Same as above |

Two details in the upstream source are easy to overlook:

1. **Why does FlashAttention-2 set `lse` to `+INFINITY` on the non-Split path, but `-INFINITY` on the Split path inside `normalize_softmax_lse`?**
   Inspect `csrc/flash_attn/src/softmax.h:178-180`:
   ```cpp title="Dao-AILab/flash-attention/csrc/flash_attn/src/softmax.h"
   float sum = row_sum(mi);
   float inv_sum = (sum == 0.f || sum != sum) ? 1.f : 1.f / sum;
   lse(mi) = (sum == 0.f || sum != sum)
       ? (Split ? -INFINITY : INFINITY)
       : row_max(mi) * softmax_scale + __logf(sum);
   ```
   - `sum != sum` uses IEEE-754's property that `NaN` is never equal to itself, catching both zero sums and stray `NaN` in one check.
   - **Non-Split path (standard training backward)** recomputes $P_{ij} = \exp(S_{ij} - L_i)$ (see `flash_bwd_kernel.h:536`). Setting $L_i = +\infty$ for empty or out-of-bounds rows ensures that whether recomputed $S_{ij}$ is finite or $-\infty$, $S_{ij} - (+\infty) = -\infty$ and $\exp(-\infty) = 0$. Setting $L_i = -\infty$ instead would immediately trigger `(-inf) - (-inf) = NaN` whenever $S_{ij} = -\infty$.
   - **Split path (FlashDecoding multi-split KV)** reduces partial LSE values across splits via `logaddexp`. There, $-\infty$ is the additive identity (`logaddexp(-inf, x) = x`), ensuring empty KV splits do not corrupt non-empty splits.

2. **PyTorch SDPA backend dispatch pitfall**:
   Passing an explicit float or boolean `attn_mask` to `F.scaled_dot_product_attention` automatically disables the `FLASH_ATTENTION` backend and falls back to `MEM_EFFICIENT` or `MATH`. If application code replaces boolean or $-\infty$ masks with `-1e4` for compatibility with older PyTorch versions or custom ops, even the `MATH` backend's `isneginf()` check inside `at::_safe_softmax` stops firing.

### 4.3 Engineering Defense Checklist and Safe Wrapper Pattern

When handling custom attention masks in training frameworks or inference engines, follow these three defensive rules rather than patching outputs afterward with `torch.nan_to_num`:

1. **Never rely on `torch.nan_to_num(out, nan=0.0)` during training**: If `softmax` already produced `NaN` in forward, backpropagation through `nan_to_num` and `softmax` still multiplies `0 * NaN = NaN` along the gradient chain.
2. **Sentinel unmasking in forward + output zeroing**: Before calling Attention, detect all-masked rows, temporarily unmask a single sentinel position (e.g., key index `0`) for those rows so Softmax stays well-defined with finite gradients, and then zero out those rows with `torch.where`. Because both branches fed into `torch.where` are finite, masked rows receive an exact `0.0` gradient—neither `NaN` nor uniform weight leakage.
3. **Keep masked `K` / `V` regions free of dirty `NaN`s**: On `MEM_EFFICIENT` or manual `P @ V` paths, even when $P_{ij} = 0$, an uninitialized `NaN` sitting in $V_j$ still produces `0.0 * NaN = NaN` and corrupts the whole output row.

```python title="safe_masked_sdpa.py"
import torch
import torch.nn.functional as F


def safe_masked_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    keep_mask: torch.Tensor,
) -> torch.Tensor:
    """Backend-agnostic SDPA wrapper safe against all-masked query rows.

    Args:
        q: [B, H, L_q, D]
        k: [B, H, L_k, D]
        v: [B, H, L_k, D]
        keep_mask: bool tensor broadcastable to [B, H, L_q, L_k], True = visible.
    """
    all_masked = ~keep_mask.any(dim=-1, keepdim=True)  # [..., L_q, 1]
    if not all_masked.any():
        return F.scaled_dot_product_attention(q, k, v, attn_mask=keep_mask)

    # Unmask key index 0 for all-masked rows so softmax stays finite in fwd & bwd
    safe_mask = keep_mask.clone()
    safe_mask[..., 0:1] = safe_mask[..., 0:1] | all_masked

    out = F.scaled_dot_product_attention(q, k, v, attn_mask=safe_mask)
    # Both branches are finite -> backward receives exact 0.0 gradient on masked rows
    return torch.where(all_masked, torch.zeros_like(out), out)
```

> [!TIP] When Extra Mask Checks Can Be Skipped
> If your workload strictly uses standard right-aligned causal masking (`is_causal=True` with $N_q \le N_k$, where every query sees at least itself), or varlen packing where every sample has length $\ge 1$, all-masked rows cannot occur—use the native FlashAttention path directly without allocating `safe_mask`. As soon as left padding, sliding windows, or arbitrary sparse topologies enter the picture, add this guard at the mask-construction layer.

---

## 5. Further Reading

Online Softmax and tiled SRAM reuse form the shared foundation of modern long-context attention kernels, on top of which architectures and parallel systems push memory and communication boundaries further:

- **KV bandwidth compression during autoregressive decode**: FlashAttention removes $O(N^2)$ intermediate traffic in training and prefill, while decode ($N_q = 1$) bottlenecks on repeatedly reading historical KV cache; see [DeepSeek MLA Inference Mechanics: Low-Rank KV Compression, Decoupled RoPE, and Weight Absorption](/post/deepseek-mla-kv-compression-weight-absorption).
- **Dynamic sparse attention and hardware-shared memory access**: How MLA's absorbed mode compresses Top-$k$ scattered sampling back into high-reuse SRAM reads; see [DeepSeek Sparse Attention Explained: Why Dynamic Sparse Attention Must Run in MLA's MQA Mode](/post/deepseek-sparse-attention-mla-kernel).
- **Chunkwise matrixization for linear attention**: Dropping Softmax in favor of channel-wise forget gating over fixed-size states, and pulling recurrence back onto Tensor Core GEMMs via chunkwise parallelism and WY/UT transforms; see [Why KDA Runs as Fast as GDN: Channel-Wise Gating, DPLR Specialization, and Chunkwise Parallel Kernel Analysis](/post/kda-chunkwise-hardware-efficiency).
- **Multi-GPU sequence parallelism for ultra-long contexts**: Extending single-GPU tiled attention across clusters via Ulysses and Ring Attention when million-token activations outgrow a single GPU even with FlashAttention; see [Backward Pass Derivation for Collective Communication and DeepSpeed-Ulysses Sequence Parallelism](/post/collective-comm-autograd-and-ulysses).

---

## References

1. Maxim Milakov, Natalia Gimelshein. **[Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867)**. arXiv:1805.02867, 2018. — Introduces the Online Softmax recurrence merging max and denominator passes, reducing global scans from 3 to 2 and reporting standalone and fused Top-K speedups.
2. Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré. **[FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)**. NeurIPS 2022 / arXiv:2205.14135, 2022. — Introduces IO-aware exact Attention with HBM/SRAM tiling, Online Softmax, backward recomputation, and the $\Theta(N^2 d^2 / M)$ HBM access complexity proof.
3. Tri Dao. **[FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691)**. ICLR 2024 / arXiv:2307.08691, 2023. — Introduces outer-$Q$, inner-$KV$ loop reordering, deferred rescaling, single-scalar $L_i$ storage, Split-Q warp partitioning, and causal block skipping.
4. Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao. **[FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://arxiv.org/abs/2407.08608)**. NeurIPS 2024 / arXiv:2407.08608, 2024. — Targets Hopper with async TMA and WGMMA pipelines, Warp Specialization, ping-pong scheduling, and FP8 Incoherent Processing.
5. Dao-AILab. **[flash-attention: `csrc/flash_attn/src/softmax.h`, `flash_bwd_kernel.h` & `hopper/softmax.h`](https://github.com/Dao-AILab/flash-attention/blob/0d0376354223/csrc/flash_attn/src/softmax.h)**. GitHub (commit `0d037635`), 2026-12-18. — Verifies FA2/FA3 in-tile `-INFINITY` substitution, `sum == 0.f || sum != sum` guards, `Split ? -INFINITY : INFINITY` semantics, and backward `exp2` recomputation.
6. PyTorch Team. **[pytorch: `aten/src/ATen/native/transformers/attention.cpp`, `derivatives.yaml` & `cuda/mem_eff_attention/kernel_forward.h`](https://github.com/pytorch/pytorch/blob/010e007f6112/aten/src/ATen/native/transformers/attention.cpp)**. GitHub (commit `010e007f`), 2026-12-21. — Verifies `at::_safe_softmax` zeroing and backward rules in SDPA `MATH`, plus `mi`/`s_prime`/`lse` guards for all-masked rows in `MEM_EFFICIENT`.
