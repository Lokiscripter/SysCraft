---
title: "DeepSeek-V3 Auxiliary-Loss-Free Load Balancing: Dynamic Bias Updates and Megatron-LM Implementation"
subtitle: "From gradient interference in standard auxiliary losses to dynamic bias decoupling, distributed updates, Node-Limited routing, and Megatron-LM internals"
keywords: ["MoE", "Load Balancing", "DeepSeek-V3", "Auxiliary-Loss-Free", "Megatron"]
summary: "Standard MoE auxiliary losses inject interfering gradients into the router. Drawing on arXiv:2408.15664, the DeepSeek-V3 report, and upstream Megatron-LM source code, this article unpacks dynamic bias decoupling, global step updates, Node-Limited routing, and scaling limits at near-thousand-expert counts."
sourceUpdated: "2026-12-18"
---

Large-scale Mixture-of-Experts (MoE) models split each feed-forward network into dozens or hundreds of sparse experts, activating only a few per token. Router assignments directly determine both training throughput and model quality: when tokens pile onto a small subset of experts, under-trained experts waste parameters, and overloaded ranks stall every step under Expert Parallelism (EP).

Conventional MoE training adds an auxiliary load balancing loss alongside the language modeling objective, using backpropagation to push router assignments toward uniformity. That approach injects gradients unrelated to—or actively conflicting with—the primary task into router parameters, forcing an ongoing trade-off between balanced load and model accuracy.

To break that trade-off, Wang et al. introduced the auxiliary-loss-free load balancing strategy in *Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts* (arXiv:2408.15664), which was then validated at 671B scale in the *DeepSeek-V3 Technical Report* (arXiv:2412.19437). Combining both papers with upstream `NVIDIA/Megatron-LM` (`main` commit `9271659`, 2026-12-17), this article walks through the full design in order: problem origin, decoupling mechanism, closed-loop updates and companion constraints, and framework implementation plus scaling boundaries.

## 1. Problem Origin: Routing Collapse and Auxiliary-Loss Gradient Interference

### 1.1 Two Bottlenecks Caused by Load Imbalance

A standard sparse MoE layer computes expert affinity scores for each input token $\mathbf{u}_t \in \mathbb{R}^{d}$ and selects the top-$K$ routed experts for feed-forward execution. Without balancing constraints, positive feedback rapidly amplifies initial skew: experts that receive more tokens early get richer gradient updates, improve faster, and attract even more tokens.

This skew imposes both algorithmic and systems costs:

1. **Routing collapse**: Tokens concentrate on a handful of popular experts while cold experts rarely receive enough training signal, collapsing effective model capacity into a smaller sub-network.
2. **Distributed straggler stalls**: Under EP, different GPUs hold disjoint subsets of experts, and `All-to-All` Dispatch, Grouped GEMM, and Combine all impose synchronization barriers. Especially in dropless training—where no capacity factor truncates overflow—the most heavily loaded GPU dictates communication and compute latency for the entire layer.

To quantify per-layer load balance, arXiv:2408.15664 defines Maximal Violation ($\mathrm{MaxVio}$):

$$
\mathrm{MaxVio} = \frac{\max_{i} c_i - \bar{c}}{\bar{c}}
$$

where $c_i$ is the number of tokens routed to expert $i$ and $\bar{c} = \frac{1}{N} \sum_{i=1}^{N} c_i$ is the ideal uniform load. Values closer to $0$ indicate better balance; statistics collected across a full validation set give $\mathrm{MaxVio}_{\mathrm{global}}$, while single-batch statistics give $\mathrm{MaxVio}_{\mathrm{batch}}$.

### 1.2 Gradient Term and Dilemma of Standard Auxiliary Losses

The classic auxiliary load balancing loss from Switch Transformer (arXiv:2101.03961) and GShard is:

$$
\mathcal{L}_{\mathrm{aux}} = \alpha N \sum_{i=1}^{N} f_i P_i
$$

where $N$ is the number of routed experts and $\alpha$ is the loss weight. For a batch of $T$ tokens activating $K$ experts per token, letting $p_{i,t} = \mathrm{Softmax}_i(\mathbf{z}_t)$ denote the Softmax routing probabilities from router logits $\mathbf{z}_t \in \mathbb{R}^{N}$:

$$
f_i = \frac{1}{KT} \sum_{t=1}^{T} \mathbf{1}\!\left(\text{token } t \text{ selects expert } i\right), \qquad P_i = \frac{1}{T} \sum_{t=1}^{T} p_{i,t}
$$

(Note: arXiv:2408.15664 and the DeepSeek-V3 paper fold the factor $N$ into $f_i$, writing $f_i = \frac{N}{KT}\sum_{t=1}^{T}\mathbf{1}(\cdot)$ and $\mathcal{L}_{\mathrm{Balance}} = \alpha \sum_{i=1}^{N} f_i P_i$, which is mathematically identical.)

Because the indicator $\mathbf{1}(\cdot)$ is non-differentiable, $f_i$ is treated as a constant during backpropagation, and gradients flow back to router logits $z_{j,t}$ solely through $P_i$:

$$
\frac{\partial \mathcal{L}_{\mathrm{aux}}}{\partial z_{j,t}} = \frac{\alpha N}{T} \sum_{i=1}^{N} f_i \frac{\partial p_{i,t}}{\partial z_{j,t}} = \frac{\alpha N}{T} \, p_{j,t}\!\left(f_j - \sum_{i=1}^{N} p_{i,t} f_i\right)
$$

This expression directly explains why auxiliary loss hurts quality: router parameters receive total gradient $\frac{\partial \mathcal{L}_{\mathrm{LM}}}{\partial z_{j,t}} + \frac{\partial \mathcal{L}_{\mathrm{aux}}}{\partial z_{j,t}}$. Whenever expert $j$'s load fraction $f_j$ exceeds the probability-weighted average $\sum_i p_{i,t} f_i$, the auxiliary gradient pushes down expert $j$'s logit for **every token in the batch**—even tokens that semantically belong on expert $j$.

Consequently, choosing $\alpha$ traps training in a rigid trade-off:

- **$\alpha$ too large**: Balancing gradients overwhelm language modeling gradients, pushing routing away from semantic optima and raising validation perplexity.
- **$\alpha$ too small**: Balancing pressure fails to counter positive feedback, resulting in routing collapse and spiking $\mathrm{MaxVio}$.

Another auxiliary-loss-free family is Expert Choice (arXiv:2202.09368), where each expert selects a fixed number of top-$C$ tokens from a sequence or chunk. While it guarantees strict balance, it violates autoregressive causality: whether an earlier token gets chosen depends on scores of later tokens in the same sequence. Appendix D of arXiv:2408.15664 proves that a single Expert Choice layer with sparsity ratio $R = K/N$ leaks at least $K \log_2 \frac{1-R}{R}$ bits per token (over 50 bits/token in a 9-layer, top-2-of-16 setup), producing artificially low training loss and degrading generalization.

| Load Balancing Method | Expert Load Balance | Interfering Router Gradients | Future-Token Leakage |
| :--- | :---: | :---: | :---: |
| Strong auxiliary loss (large $\alpha$) | Balanced | Strong interference | None |
| Weak auxiliary loss (small $\alpha$) | Imbalanced | Weak interference | None |
| Expert Choice (experts pick tokens) | Strictly balanced | None | Present |
| Auxiliary-Loss-Free (dynamic bias) | Balanced | None | None |

## 2. Core Mechanism: Decoupling Route Selection from Output Weighting

### 2.1 Dynamic Bias Enters Selection Only, Never Output Weighting

Built on DeepSeekMoE (fine-grained routed experts plus shared experts), DeepSeek-V3's auxiliary-loss-free strategy splits "which experts are selected" and "how much weight each selected expert receives" into two separate paths.

Let $\mathbf{u}_t \in \mathbb{R}^{d}$ be the MoE layer input for token $t$, with $N_s$ shared experts, $N_r$ routed experts, and centroid vector $\mathbf{e}_i \in \mathbb{R}^{d}$ for routed expert $i$. DeepSeek-V3 (arXiv:2412.19437, Eqs. 12–16) defines the forward pass as:

$$
s_{i,t} = \mathrm{Sigmoid}\!\left(\mathbf{u}_t^{\top}\mathbf{e}_i\right)
$$

$$
g'_{i,t} = \begin{cases}
s_{i,t}, & s_{i,t} + b_i \in \mathrm{Topk}\!\left(\{s_{j,t} + b_j \mid 1 \le j \le N_r\},\, K_r\right) \\
0, & \text{otherwise}
\end{cases}
$$

$$
g_{i,t} = \frac{g'_{i,t}}{\sum_{j=1}^{N_r} g'_{j,t}}, \qquad \mathbf{h}'_t = \mathbf{u}_t + \sum_{i=1}^{N_s}\mathrm{FFN}^{(s)}_i(\mathbf{u}_t) + \sum_{i=1}^{N_r} g_{i,t}\,\mathrm{FFN}^{(r)}_i(\mathbf{u}_t)
$$

In practice, the normalized routing weights $g_{i,t}$ are also multiplied by a constant `routed_scaling_factor` ($2.5$ in DeepSeek-V3) to balance the output magnitude of the routed branch against the shared-expert branch.

Two constraints in these equations make load balancing possible without degrading accuracy:

1. **Bias $b_i$ enters `TopK` index selection only and never contaminates weights $g_{i,t}$**: After picking $K_r$ expert indices using $s_{i,t} + b_i$, the router gathers the corresponding original unbiased $s_{i,t}$ scores before normalizing. Thus $b_i$ only adjusts how easily an expert crosses the Top-$K_r$ threshold, without distorting its weighted contribution to the residual stream.
2. **Bias $b_i$ sits outside the backward graph**: $b_i$ is not a differentiable parameter updated by gradient descent. Router centroids $\mathbf{e}_i$ receive gradients purely from the main language modeling loss (plus the tiny sequence-level safeguard covered in Section 3.3).

> [!WARNING] Implementation Check: Add Bias to Sigmoid Scores, Not Raw Logits
> Many secondary write-ups mistakenly write the selection step as `logits + expert_bias`. Checking arXiv:2408.15664 Eq. (3), arXiv:2412.19437 Eq. (16), and `topk_routing_with_score_function` in `NVIDIA/Megatron-LM`, the canonical implementation computes `scores = sigmoid(logits.float())` first, then adds `scores_for_routing = scores + expert_bias` inside the bounded $(0, 1)$ interval. Because $s_{i,t} \in (0, 1)$ has a fixed scale, a single step size $\gamma = 0.001$ retains consistent meaning across layers; adding bias to unbounded logits breaks step-size calibration whenever logit variance differs across depth.

The diagram below contrasts gradient interference in standard auxiliary losses against the decoupled selection-and-weighting paths in Auxiliary-Loss-Free routing:

![Comparison of interfering gradients in standard auxiliary loss versus decoupled selection and weighting in Auxiliary-Loss-Free routing](./assets/aux-loss-free-routing-decoupling.svg)

### 2.2 Why Switch to Sigmoid Gating with Post-Selection Normalization

While DeepSeek-V2 still used Softmax gating, arXiv:2408.15664 and DeepSeek-V3 switch to Sigmoid gating followed by local normalization over the selected Top-$K_r$ experts. That change works hand-in-hand with dynamic bias:

- **Eliminates zero-sum competition across all experts**: Softmax normalizes exponentially across all $N_r$ experts, so raising one expert's logit depresses every other expert's score and reinforces winner-take-all dynamics. Sigmoid maps each expert independently into $(0, 1)$, so one expert's affinity does not suppress others.
- **Reduces coupling sensitivity under bias adjustments**: Appendix C of arXiv:2408.15664 shows that under Softmax gating, the score margin between any two experts depends on all other experts, making fixed-step bias harder to stabilize (requiring a linear rule $b_i + \gamma e_i$) and yielding higher validation perplexity than the Sigmoid baseline at matched load balance.
- **Local post-selection normalization stabilizes output scale**: Computing $g_{i,t} = g'_{i,t} / \sum_j g'_{j,t}$ solely over the $K_r$ chosen experts preserves independent scoring during selection while keeping routed weights summing to $1$ (before `routed_scaling_factor`), preventing activation magnitude drift.

The table below summarizes published ablations from arXiv:2408.15664 (1B / 3B) and arXiv:2412.19437 §4.5.2 (15.7B / 228.7B), showing the accuracy and load-balancing gains from eliminating auxiliary-loss gradient interference:

| Model Scale & Training Tokens | Method | Validation Metric (Lower Is Better) | Load Balance / Downstream Benchmarks |
| :--- | :--- | :---: | :--- |
| 1B MoE (top-6 of 64, 100B tokens, arXiv:2408.15664) | Aux-Loss ($\alpha=10^{-3}$) | PPL `9.56` | $\mathrm{MaxVio}_{\mathrm{global}} = 0.72$ |
| 1B MoE (top-6 of 64, 100B tokens, arXiv:2408.15664) | Auxiliary-Loss-Free ($\gamma=10^{-3}$) | **PPL `9.50`** | **$\mathrm{MaxVio}_{\mathrm{global}} = 0.04$** |
| 3B MoE (top-6 of 64, 200B tokens, arXiv:2408.15664) | Aux-Loss ($\alpha=10^{-3}$) | PPL `7.97` | $\mathrm{MaxVio}_{\mathrm{global}} = 0.52$ |
| 3B MoE (top-6 of 64, 200B tokens, arXiv:2408.15664) | Auxiliary-Loss-Free ($\gamma=10^{-3}$) | **PPL `7.92`** | **$\mathrm{MaxVio}_{\mathrm{global}} = 0.04$** |
| 15.7B / 2.4B active (1.33T tokens, DeepSeek-V3 Table 5) | Pure Aux-Loss vs. Aux-Loss-Free | Pile BPB `0.727 → 0.724` | BBH `37.3 → 39.3`, GSM8K `27.1 → 29.6` |
| 228.7B / 20.9B active (578B tokens, DeepSeek-V3 Table 5) | Pure Aux-Loss vs. Aux-Loss-Free | Pile BPB `0.656 → 0.652` | HumanEval `40.2 → 46.3`, GSM8K `70.7 → 74.5`, MATH `37.2 → 39.6` |

## 3. Closed-Loop Dynamic Updates, Distributed Synchronization, and Companion Constraints

### 3.1 Single-Step Closed-Loop Timing: Micro-Batch Accumulation and Global-Batch Sync

To preserve autoregressive causality, the bias $\mathbf{b}^{(t)}$ used at training step $t$ must come exclusively from statistics of prior steps, never from the current sequence or current batch's future tokens. In large-scale distributed training with gradient accumulation and multi-dimensional parallelism, each global batch runs a four-step loop:

1. **Per-micro-batch local accumulation**: During each micro-batch forward pass, the router counts how many tokens were routed to each expert on the local rank and accumulates them into `local_tokens_per_expert` under `torch.no_grad()`.
2. **Cross-rank reduction at global-batch boundary**: After all micro-batches finish forward/backward passes and gradient synchronization completes, every MoE layer's `local_tokens_per_expert` on the process is stacked into a `[num_moe_layers, num_experts]` tensor and summed in a single batched `All-Reduce` to obtain global counts $c_i$.
3. **Compute violation and apply fixed-step sign update**: Compute the per-layer expected mean $\bar{c} = \frac{1}{N_r} \sum_{i=1}^{N_r} c_i$ and load error $e_i = \bar{c} - c_i$, then update using the sign rule:
   $$
   b_i^{(t+1)} = b_i^{(t)} + \gamma \cdot \mathrm{sign}(e_i)
   $$
   Overloaded experts ($c_i > \bar{c}$, $e_i < 0$) lose $\gamma$ to lower their selection rate on the next step; underloaded experts ($c_i < \bar{c}$, $e_i > 0$) gain $\gamma$ to attract more tokens.
4. **Zero local counters**: Reset `local_tokens_per_expert` to zero across all MoE layers for the next global batch. The updated $\mathbf{b}^{(t+1)}$ takes effect in the next step's forward pass.

Two subtle distributed-training details deserve explicit clarification:

- **Why not update biases after every micro-batch?** First, individual micro-batches have high domain variance, causing biases to jitter with sampling noise. Second, per-micro-batch updates multiply `All-Reduce` frequency by the gradient accumulation factor and break consistency between the initial forward pass and activation recomputation within the same global batch.
- **Why does `All-Reduce` span `TP × DP × CP` instead of `DP × CP` alone?** Ranks across DP and CP process distinct samples or sequence shards and must be summed. When Sequence Parallelism (SP) is enabled, ranks within the TP group also hold distinct sequence slices, so the router only observes local slice tokens and TP must be included (`tp_dp_cp_group`). Even when SP is disabled (all TP ranks see the same tokens), summing across TP scales both $c_i$ and the total count by `TP`, leaving $\mathrm{sign}(\bar{c} - c_i)$ completely unchanged—so one process group handles both configurations cleanly.

As for why fixed sign steps $\gamma \cdot \mathrm{sign}(e_i)$ outperform proportional updates $b_i + \gamma e_i$ or multiplicative biases $s_{i,t} \cdot b_i$, Section 4.3 of arXiv:2408.15664 ablates all three at 1B scale: linear updates yield PPL `9.51`–`9.53` across $\gamma \in \{10^{-2}, 10^{-3}, 10^{-4}\}$ and multiplicative bias yields `9.52`–`9.54`, both slightly worse than additive sign steps (`9.50`). Sign updates are also invariant to global batch size scaling, making hyperparameters easier to transfer across cluster scales.

The diagram below illustrates the single-global-batch accumulation, cross-rank reduction, update, and reset loop, along with late-stage freezing and the sequence-wise safeguard:

![Closed-loop per-step dynamic bias accumulation, distributed reduction, update, reset, and late-stage freezing schedule](./assets/aux-loss-free-megatron-update-loop.svg)

### 3.2 Numerical Precision Protection and Late-Stage Freezing ($\gamma = 0.001 \to 0$)

Under BF16/FP8 mixed-precision training, two numerical edge cases routinely break bias updates:

1. **`expert_bias` must stay in FP32**: BF16 has only 7 mantissa bits. Once $|b_i| \ge 0.25$, the spacing between adjacent representable numbers (ULP) reaches $2^{-9} \approx 0.00195$, which already exceeds $\gamma = 0.001$. If a mixed-precision wrapper (such as Megatron's `Float16Module`) casts `expert_bias` to BF16, single-step increments of $\pm 0.001$ round to zero and load balancing silently stops working. Likewise, `local_tokens_per_expert` should accumulate in `int64` to avoid precision loss at large global batch sizes.
2. **Freeze biases by setting $\gamma = 0$ at the end of training**: Step-size ablations in arXiv:2408.15664 show that too small a $\gamma$ ($0.0001$) converges slowly early on, whereas too large a $\gamma$ ($0.01$) oscillates late in training as signs flip back and forth. DeepSeek-V3 (arXiv:2412.19437 §4.2) specifies an explicit schedule across its 14.8T-token pre-training run:
   - **First 14.3T tokens**: Set $\gamma = 0.001$ to track data distribution shifts and maintain global balance.
   - **Final 500B tokens** (two constant low-LR annealing phases: $2.2 \times 10^{-5}$ for 333B tokens and $7.3 \times 10^{-6}$ for 167B tokens): Set $\gamma = 0.0$ to freeze `expert_bias`. Freezing lets routers and experts settle under stationary selection boundaries and prevents late-training routing jitter from carrying into deployment.

### 3.3 Complementary Sequence-Wise Auxiliary Loss Safeguard

Because Auxiliary-Loss-Free collects statistics over the global batch, it enforces **batch-wise** balance. Section 4.5.3 of the DeepSeek-V3 report notes that batch-wise balancing is less restrictive than classic sequence-wise auxiliary loss: instead of forcing tokens inside every individual sequence to spread evenly across all experts, it allows experts to specialize across domains such as math, code, and multiple languages. Controlled 1B and 3B ablations in DeepSeek-V3 confirm that batch-wise auxiliary loss and Auxiliary-Loss-Free achieve identical validation loss (1B: `2.253` vs. `2.258` for seq-wise; 3B: `2.080` vs. `2.085` for seq-wise), showing that relaxing per-sequence uniformity is itself a major source of quality gains.

Pure batch-wise balancing carries one edge-case risk, however: if a single long sequence is highly repetitive (e.g., boilerplate code or templates), the global batch average can look balanced while that single sequence collapses onto a tiny subset of experts. To guard against this, DeepSeek-V3 (arXiv:2412.19437 Eqs. 17–20) retains a tiny Complementary Sequence-Wise Balance Loss:

$$
\mathcal{L}_{\mathrm{Bal}} = \alpha \sum_{i=1}^{N_r} f_i P_i, \qquad f_i = \frac{N_r}{K_r T}\sum_{t=1}^{T}\mathbf{1}\!\left(s_{i,t} \in \mathrm{Topk}\!\left(\{s_{j,t} \mid 1 \le j \le N_r\},\, K_r\right)\right)
$$

$$
s'_{i,t} = \frac{s_{i,t}}{\sum_{j=1}^{N_r} s_{j,t}}, \qquad P_i = \frac{1}{T}\sum_{t=1}^{T} s'_{i,t}
$$

Three implementation details govern this safeguard:

- **Tiny coefficient $\alpha = 0.0001$**: One to two orders of magnitude smaller than conventional auxiliary losses—just enough to prevent extreme per-sequence collapse without competing with language modeling gradients.
- **Computed from unbiased affinities $s_{i,t}$**: Both the indicator in Eq. (18) and the normalized scores in Eq. (19) use raw $s_{i,t}$ without $b_i$, preventing dynamic biases from leaking into auxiliary-loss gradients.
- **Serving-time handling of domain shift**: Because batch-wise balancing encourages domain specialization, single-domain traffic spikes in online inference can still create hot experts; DeepSeek-V3 deploys Redundant Experts in serving to absorb domain skew.

### 3.4 Composing with Group-Limited and Node-Limited Routing

When experts are distributed across multiple nodes, expert-level balance alone is insufficient: if one token's 8 selected experts land on 8 different nodes, inter-node InfiniBand (IB) traffic bottlenecks `All-to-All`. DeepSeek-V3 composes Auxiliary-Loss-Free directly with **Node-Limited Routing** (generally called Group-Limited TopK) in the selection path:

1. Compute biased selection scores: $\tilde{s}_{i,t} = \mathrm{Sigmoid}(\mathbf{u}_t^{\top}\mathbf{e}_i) + b_i$.
2. Partition the $N_r$ experts by physical topology into `num_groups` equal groups (equal to the number of EP nodes in Node-Limited mode, or EP GPUs in DeepSeek-V2's Device-Limited mode).
3. Within each group, sum the top $K_r / M$ biased scores to form the group score, where $M = \text{group\_topk}$ is the maximum number of groups a token may visit.
4. Select the top-$M$ groups and mask out all experts in unselected groups with $-\infty$.
5. Run final Top-$K_r$ over the remaining candidates, then gather the **original unbiased Sigmoid scores** $s_{i,t}$ at those indices and normalize.

In DeepSeek-V3 (671B, 256 routed experts, EP=64 across 8 nodes with 32 experts per node), this uses `num_groups = 8`, `group_topk = 4`, and `topk = 8`: each group sums its top $8 / 4 = 2$ scores, bounding every token to at most 4 nodes. That ratio matches the cluster interconnect hierarchy: H800 intra-node NVLink bandwidth (160 GB/s) is roughly $3.2\times$ inter-node IB bandwidth (50 GB/s). Capping cross-node fan-out at 4 and forwarding within destination nodes over NVLink keeps inter-node IB traffic within the overlap budget of DualPipe's communication-computation overlap. Crucially, because group scoring operates on $\tilde{s}_{i,t} = s_{i,t} + b_i$, underloaded node groups naturally see their biases $b_i$ climb until their group scores recover, preventing permanent starvation.

## 4. Upstream Megatron-LM Implementation and Scaling Boundaries

### 4.1 Megatron-LM Mainline Configuration and Source Anchors

In upstream `NVIDIA/Megatron-LM` (`main` commit `9271659`, 2026-12-17), DeepSeek-V3-style Auxiliary-Loss-Free load balancing, complementary sequence-wise auxiliary loss, and Group-Limited Routing are all supported natively in Megatron-Core:

| Mechanism / Parameter | Megatron-LM (`9271659`) Config | Source Anchor & Constraints |
| :--- | :--- | :--- |
| Enable dynamic expert bias | `moe_router_enable_expert_bias=True` | `transformer_config.py` validates `moe_router_score_function` is `"sigmoid"` or `"sqrtsoftplus"`; disallows `"softmax"` |
| Bias update step $\gamma$ | `moe_router_bias_update_rate=1e-3` | Defaults to `1e-3` (matching DeepSeek-V3); set to `0.0` or `router.frozen_expert_bias = True` to freeze late in training |
| Gating score function | `moe_router_score_function="sigmoid"` | `moe_utils.py::topk_routing_with_score_function`, forces FP32 for `sigmoid` and Top-$K$ normalization |
| Routed scaling factor | `moe_router_topk_scaling_factor=2.5` | Multiplied after local Top-$K$ normalization (`2.5` in DeepSeek-V3) |
| Router numerical precision | `moe_router_dtype="fp32"` | Keeps router projection and expert combination in FP32; `expert_bias` is further guarded by `_maintain_float32_expert_bias()` |
| Group / Node-limited routing | `moe_router_num_groups=8`, `moe_router_group_topk=4` | `moe_utils.py::group_limited_topk`, sums top `topk // group_topk` per group as group score |
| Complementary seq-wise loss | `moe_router_load_balancing_type="seq_aux_loss"`, `moe_aux_loss_coeff=1e-4` | `router.py::_apply_seq_aux_loss` computes independently from unbiased `compute_routing_scores_for_aux_loss`; use `"none"` for pure aux-free |
| Global bias sync & update | `finalize_model_grads()` → `_update_router_expert_bias()` | `finalize_model_grads.py` fuses all MoE layers into one `all_reduce` across `tp_dp_cp_group` after grad sync, then `reset_model_temporary_tensors()` zeroes counters |

### 4.2 Walkthrough of Key Code Paths

In Megatron-Core, the Auxiliary-Loss-Free lifecycle spans three files: `moe_utils.py` handles decoupled routing and global bias math, `router.py` guards FP32 buffers and accumulates micro-batch counts, and `finalize_model_grads.py` executes the batched cross-layer sync at the global-batch boundary.

#### 1. Decoupled Selection/Weighting and Group-Limited TopK (`moe_utils.py`)

The distilled excerpt below reflects `group_limited_topk` and `topk_routing_with_score_function` in `NVIDIA/Megatron-LM` (`9271659`):

```python title="megatron/core/transformer/moe/moe_utils.py (commit 9271659, excerpt)"
from typing import Optional, Tuple
import torch


def group_limited_topk(
    scores: torch.Tensor,
    topk: int,
    num_tokens: int,
    num_experts: int,
    num_groups: int,
    group_topk: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # Sum top-(topk // group_topk) scores per group as the group score (DeepSeek-V3: 8/4 = top-2)
    group_scores = (
        scores.view(num_tokens, num_groups, -1)
        .topk(topk // group_topk, dim=-1)[0]
        .sum(dim=-1)
    )
    group_idx = torch.topk(group_scores, k=group_topk, dim=-1, sorted=False)[1]
    group_mask = torch.zeros_like(group_scores)
    group_mask.scatter_(1, group_idx, 1)

    score_mask = (
        group_mask.unsqueeze(-1)
        .expand(num_tokens, num_groups, num_experts // num_groups)
        .reshape(num_tokens, -1)
    )
    masked_scores = scores.masked_fill(~score_mask.bool(), float("-inf"))
    probs, top_indices = torch.topk(masked_scores, k=topk, dim=-1)
    return probs, top_indices


def sigmoid_routing_with_expert_bias(
    logits: torch.Tensor,
    topk: int,
    expert_bias: Optional[torch.Tensor] = None,
    num_groups: Optional[int] = None,
    group_topk: Optional[int] = None,
    scaling_factor: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    num_tokens, num_experts = logits.shape
    scores = torch.sigmoid(logits.float())

    if expert_bias is not None:
        # Selection path: bias is added to Sigmoid scores solely to choose Top-K indices
        scores_for_routing = scores + expert_bias.float()
        if group_topk:
            _, top_indices = group_limited_topk(
                scores_for_routing, topk, num_tokens, num_experts, num_groups, group_topk
            )
        else:
            _, top_indices = torch.topk(scores_for_routing, k=topk, dim=1)
        # Weighting path: gather original unbiased Sigmoid scores at the selected indices
        scores = torch.gather(scores, dim=1, index=top_indices)
    else:
        scores, top_indices = torch.topk(scores, k=topk, dim=1)

    probs = scores / (scores.sum(dim=-1, keepdim=True) + 1e-20) if topk > 1 else scores
    if scaling_factor:
        probs = probs * scaling_factor
    return probs.type_as(logits), top_indices
```

#### 2. FP32 Bias Guard and Micro-Batch Accumulation (`router.py`)

Inside `TopKRouter`, `local_tokens_per_expert` is registered as a non-persistent `int64` buffer (`persistent=False`, excluded from checkpoints), while `expert_bias` is a persistent `float32` buffer saved in checkpoints for resume and inference loading. The snippet below shows precision protection and CUDA-Graph-safe accumulation:

```python title="megatron/core/transformer/moe/router.py (commit 9271659, excerpt)"
from typing import Optional
import torch


def maintain_float32_expert_bias(router: torch.nn.Module) -> None:
    # Float16Module casts floating-point buffers under mixed precision; restore FP32 before forward and checkpoint I/O
    if hasattr(router, "expert_bias") and router.expert_bias is not None:
        if router.expert_bias.dtype != torch.float32:
            router.expert_bias.data = router.expert_bias.data.to(torch.float32)


def accumulate_local_tokens(
    router: torch.nn.Module,
    routing_map: torch.Tensor,
    padding_mask: Optional[torch.Tensor] = None,
) -> None:
    # Accumulate only during training with grad enabled to prevent double-counting on eval or activation recomputation
    if router.enable_expert_bias and torch.is_grad_enabled():
        with torch.no_grad():
            if routing_map.dtype != torch.bool:
                # Fixed-shape counting avoids host sync from nonzero(), preserving CUDA Graph compatibility
                expert_indices = routing_map.reshape(-1).to(torch.long)
                token_counts = torch.ones_like(
                    expert_indices, dtype=router.local_tokens_per_expert.dtype
                )
                if padding_mask is not None:
                    flat_mask = padding_mask.reshape(-1)
                    valid = (~flat_mask).unsqueeze(-1).expand(-1, routing_map.shape[-1])
                    token_counts = token_counts * valid.reshape(-1).to(token_counts.dtype)
                invalid_routes = expert_indices < 0
                expert_indices = expert_indices.masked_fill(invalid_routes, 0)
                token_counts = token_counts.masked_fill(invalid_routes, 0)
                router.local_tokens_per_expert.scatter_add_(0, expert_indices, token_counts)
            else:
                if padding_mask is not None:
                    routing_map = routing_map & (~padding_mask.reshape(-1)).unsqueeze(-1)
                router.local_tokens_per_expert += routing_map.sum(dim=0)
```

Notice the `torch.is_grad_enabled()` guard: under activation checkpointing, only one of the initial forward and recomputation passes runs with gradients enabled (while evaluation runs under `torch.no_grad()`), so this single check prevents both double-counting micro-batches and polluting counts during evaluation.

#### 3. Cross-Layer Fused Sync and Exact Integer Sign Comparison (`finalize_model_grads.py` & `moe_utils.py`)

Once `finalize_model_grads()` finishes DP, SP, and embedding gradient reductions, Megatron-Core gathers all active, unfrozen MoE routers, updates their biases via a single batched `all_reduce`, and zeroes all local counters:

```python title="megatron/core/distributed/finalize_model_grads.py & moe_utils.py (commit 9271659, excerpt)"
from typing import List, Optional
import torch


def get_updated_expert_bias(
    tokens_per_expert: torch.Tensor,
    expert_bias: torch.Tensor,
    expert_bias_update_rate: float,
    tp_dp_cp_group: Optional[torch.distributed.ProcessGroup] = None,
) -> torch.Tensor:
    with torch.no_grad():
        torch.distributed.all_reduce(tokens_per_expert, group=tp_dp_cp_group)
        num_experts = tokens_per_expert.shape[-1]
        total_tokens = tokens_per_expert.sum(dim=-1, keepdim=True)
        # Use exact integer multiply instead of float division: c_i < total / N <=> c_i * N < total
        update_direction = torch.sign(total_tokens - tokens_per_expert * num_experts)
        return (
            expert_bias
            + update_direction.to(dtype=expert_bias.dtype) * expert_bias_update_rate
        )


def update_router_expert_bias(
    model_chunks: List[torch.nn.Module],
    update_rate: float,
    tp_dp_cp_group: Optional[torch.distributed.ProcessGroup] = None,
) -> None:
    tokens_list, bias_list = [], []
    for chunk in model_chunks:
        for module in chunk.modules():
            # Skip dense layers, frozen-bias layers, and eval-mode teachers in online distillation
            if (
                hasattr(module, "expert_bias")
                and module.training
                and module.expert_bias is not None
                and not getattr(module, "frozen_expert_bias", False)
            ):
                tokens_list.append(module.local_tokens_per_expert)
                bias_list.append(module.expert_bias)

    if not bias_list:
        return

    stacked_tokens = torch.stack(tokens_list, dim=0)
    stacked_bias = torch.stack(bias_list, dim=0)
    updated_bias = get_updated_expert_bias(
        stacked_tokens, stacked_bias, update_rate, tp_dp_cp_group=tp_dp_cp_group
    )
    for bias, new_bias in zip(bias_list, updated_bias):
        bias.copy_(new_bias)
    for tokens in tokens_list:
        tokens.zero_()
```

Two neat engineering details stand out here:

- **Single stacked `all_reduce` across all layers**: With 58 MoE layers, calling `all_reduce` per layer incurs 58 small-tensor collective launch overheads; stacking into `[num_moe_layers, num_experts]` syncs every layer in one collective.
- **Exact integer sign check**: Evaluating `total_tokens - tokens_per_expert * num_experts` entirely in `int64` avoids floating-point rounding noise from `total / N` that could otherwise trigger spurious $\pm \gamma$ jitter on perfectly balanced experts.

During production runs, three metrics are worth tracking continuously: per-layer $\mathrm{MaxVio}_{\mathrm{batch}}$ (which should stay low after warm-up, e.g., below `0.2–0.3`; sustained values above `0.5` point to accidental BF16 casting or too small a $\gamma$), the standard deviation and min/max range of `expert_bias` (to ensure biases do not diverge monotonically), and—if complementary sequence-wise loss is enabled—verifying that its magnitude stays far below the primary language modeling loss.

### 4.3 Scaling Boundary: From Fixed-Step Bias to Quantile Balancing

Auxiliary-Loss-Free works reliably at 64 to 256 routed experts, yet it remains a first-order sign controller: $b_i \leftarrow b_i + \gamma \cdot \mathrm{sign}(\bar{c} - c_i)$ uses only error direction, discards error magnitude, and shares a single $\gamma$ across every layer.

As architectures push toward nearly a thousand experts and higher sparsity—such as Kimi K3's 896 routed experts with top-16 activation (sparsity ratio 56)—fixed-step trial-and-error begins to hit its limits. Expected per-expert load drops to $K/N \approx 1.8\%$, sharpening sensitivity to tiny bias shifts: too small a $\gamma$ leaves cold experts lagging behind equilibrium for many steps, while too large a $\gamma$ causes persistent overshoot and load oscillation around equilibrium.

Following the same principle of decoupling selection from output weighting, Kimi K3 introduces **Quantile Balancing (QB)**: the forward pass runs Top-$(K+1)$ to read each token's $(K+1)$-th admission threshold $\alpha_i$, then uses a single `all_reduce` over distributed additive histograms to estimate the $(1 - K/N)$ quantile of every expert's margin $s_{i,j} - \alpha_i$, solving analytically for the next bias in one step without tuning $\gamma$. Upstream `NVIDIA/Megatron-LM` (`9271659`) already implements `_update_router_expert_bias_with_quantile` side-by-side with DeepSeek-V3's `moe_router_enable_expert_bias` in the same `finalize_model_grads.py` and `moe_utils.py`. For the full derivation of Quantile Balancing, distributed histogram estimation, and its interaction with near-thousand-expert models, see [Latent MoE Architecture and Training Stability Analysis](/post/latent-moe-architecture-and-stability).

## References

1. Lean Wang, Huazuo Gao, Chenggang Zhao, Xu Sun, Damai Dai. **[Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/abs/2408.15664)**. arXiv:2408.15664, 2024. — Introduces Auxiliary-Loss-Free dynamic bias updates, the $\mathrm{MaxVio}$ metric, step-size and update-rule ablations, and the future-token leakage analysis of Expert Choice.
2. DeepSeek-AI. **[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)**. arXiv:2412.19437, 2024. — Source for Section 2–3 details on normalized Sigmoid gating, complementary sequence-wise balance loss ($\alpha=0.0001$), Node-Limited Routing, the $\gamma=0.001$ (first 14.3T tokens) to $\gamma=0$ (final 500B tokens) schedule, and 15.7B/228.7B ablations.
3. William Fedus, Barret Zoph, Noam Shazeer. **[Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961)**. JMLR 2022 / arXiv:2101.03961, 2021. — Canonical definition of the standard MoE auxiliary load balancing loss $\mathcal{L}_{\mathrm{aux}} = \alpha N \sum_i f_i P_i$.
4. Yanqi Zhou, Tao Lei, Hanxiao Liu, Nan Du, Yanping Huang, Vincent Zhao, Andrew M. Dai, Zhifeng Chen, Quoc V. Le, James Laudon. **[Mixture-of-Experts with Expert Choice Routing](https://arxiv.org/abs/2202.09368)**. NeurIPS 2022 / arXiv:2202.09368, 2022. — Expert-picks-tokens routing scheme serving as the causality contrast for auxiliary-loss-free methods.
5. NVIDIA. **[Megatron-LM (`router.py`, `moe_utils.py`, `finalize_model_grads.py`)](https://github.com/NVIDIA/Megatron-LM/tree/92716597b685888ba06158362f931e46a83f7533)**. Commit `9271659`, 2026-12-17. — Upstream open-source implementation reference verified in Section 4.
6. Syscrafts. **[Latent MoE Architecture and Training Stability Analysis](/post/latent-moe-architecture-and-stability)**. 2026. — Follow-up reading on how Kimi K3 Quantile Balancing extends dynamic bias updates to near-thousand-expert MoE models.
