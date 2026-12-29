---
title: "DeepSeek-V3 Auxiliary-Loss-Free Load Balancing: Dynamic Bias Updates and Megatron-LM Implementation"
subtitle: "Gradient interference in auxiliary losses, decoupled bias routing, distributed step updates, Node-Limited routing, and Megatron-LM code paths"
keywords: ["MoE", "Load Balancing", "DeepSeek-V3", "Auxiliary-Loss-Free", "Megatron"]
summary: "Standard MoE auxiliary losses inject interfering gradients into the router. Using arXiv:2408.15664, the DeepSeek-V3 report, and upstream Megatron-LM source code, this article covers decoupled bias routing, global step updates, Node-Limited routing, and scaling limits near a thousand experts."
sourceUpdated: "2026-12-29"
---

Large-scale Mixture-of-Experts (MoE) models split each feed-forward network into dozens or hundreds of sparse experts and activate only a few per token. Router assignments control both training throughput and model quality. When tokens pile onto a few experts, idle experts waste capacity and overloaded GPUs stall every Expert Parallelism (EP) step.

Standard MoE training adds an auxiliary load balancing loss beside the language modeling objective, using backpropagation to push routing toward uniformity. That loss injects gradients unrelated to or conflicting with the main task into router weights. Training must then trade off balanced load against model accuracy.

To remove this conflict, Wang et al. proposed the auxiliary-loss-free strategy in *Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts* (arXiv:2408.15664). The DeepSeek team later validated it at 671B scale in the *DeepSeek-V3 Technical Report* (arXiv:2412.19437). Using both papers and upstream `NVIDIA/Megatron-LM` (`main` commit `9271659`, 2026-12-17), this article covers decoupled routing, closed-loop distributed updates, Megatron-Core code paths, and scaling limits near a thousand experts.

## 1. Routing Collapse and Auxiliary-Loss Gradient Interference

### 1.1 Two Bottlenecks Caused by Load Imbalance

A sparse MoE layer computes expert affinity scores for each input token $\mathbf{u}_t \in \mathbb{R}^{d}$ and routes it to the top-$K$ experts. Without balancing constraints, positive feedback amplifies early skew quickly. Experts that receive more tokens early get richer gradient updates, improve faster, and attract even more tokens.

This load skew creates two direct costs.

The first cost is routing collapse. Tokens cluster onto a few popular experts while cold experts rarely get enough training signal, shrinking effective model capacity into a smaller sub-network.

The second cost is distributed straggler stalls. Under EP, each GPU holds a disjoint subset of experts, and `All-to-All` Dispatch, Grouped GEMM, and Combine all require synchronization barriers. In dropless training without a capacity factor to drop overflow, the busiest GPU dictates communication and compute latency for the whole layer.

To measure per-layer load balance, arXiv:2408.15664 defines Maximal Violation ($\mathrm{MaxVio}$):

$$
\mathrm{MaxVio} = \frac{\max_{i} c_i - \bar{c}}{\bar{c}}
$$

Here $c_i$ is the number of tokens routed to expert $i$, and $\bar{c} = \frac{1}{N} \sum_{i=1}^{N} c_i$ is the ideal uniform load. Values closer to $0$ indicate tighter balance. Statistics collected over a full validation set yield $\mathrm{MaxVio}_{\mathrm{global}}$, while single-batch statistics yield $\mathrm{MaxVio}_{\mathrm{batch}}$.

### 1.2 Gradient Term and Trade-Off of Standard Auxiliary Losses

Switch Transformer (arXiv:2101.03961) and GShard use the classic auxiliary load balancing loss:

$$
\mathcal{L}_{\mathrm{aux}} = \alpha N \sum_{i=1}^{N} f_i P_i
$$

Here $N$ is the number of routed experts and $\alpha$ is the loss weight. For a batch of $T$ tokens activating $K$ experts per token, let $\mathbf{z}_t \in \mathbb{R}^{N}$ be router logits and $p_{i,t} = \mathrm{Softmax}_i(\mathbf{z}_t)$ be Softmax probabilities:

$$
f_i = \frac{1}{KT} \sum_{t=1}^{T} \mathbf{1}\!\left(\text{token } t \text{ selects expert } i\right), \qquad P_i = \frac{1}{T} \sum_{t=1}^{T} p_{i,t}
$$

Note that arXiv:2408.15664 and the DeepSeek-V3 paper absorb $N$ into $f_i$, writing $f_i = \frac{N}{KT}\sum_{t=1}^{T}\mathbf{1}(\cdot)$ and $\mathcal{L}_{\mathrm{Balance}} = \alpha \sum_{i=1}^{N} f_i P_i$. Both forms are mathematically identical.

Because the indicator $\mathbf{1}(\cdot)$ is non-differentiable, backpropagation treats $f_i$ as constant. Gradients reach router logits $z_{j,t}$ solely through $P_i$:

$$
\frac{\partial \mathcal{L}_{\mathrm{aux}}}{\partial z_{j,t}} = \frac{\alpha N}{T} \sum_{i=1}^{N} f_i \frac{\partial p_{i,t}}{\partial z_{j,t}} = \frac{\alpha N}{T} \, p_{j,t}\!\left(f_j - \sum_{i=1}^{N} p_{i,t} f_i\right)
$$

This derivative shows why auxiliary losses hurt accuracy. Router parameters receive the sum $\frac{\partial \mathcal{L}_{\mathrm{LM}}}{\partial z_{j,t}} + \frac{\partial \mathcal{L}_{\mathrm{aux}}}{\partial z_{j,t}}$. Whenever expert $j$'s load $f_j$ exceeds the probability-weighted mean $\sum_i p_{i,t} f_i$, the auxiliary term lowers expert $j$'s logit for **every token in the batch**. It pushes down even tokens that semantically belong on expert $j$.

Choosing $\alpha$ therefore forces a rigid trade-off. If $\alpha$ is too large, balancing gradients override language modeling gradients and raise validation perplexity. If $\alpha$ is too small, balancing pressure cannot stop positive feedback, so routing collapses and $\mathrm{MaxVio}$ spikes.

Expert Choice (arXiv:2202.09368) avoids auxiliary losses by letting each expert pick a fixed top-$C$ set of tokens from a sequence or chunk. That guarantees strict balance but breaks autoregressive causality, because whether an earlier token gets selected depends on scores of later tokens in the same sequence. Appendix D of arXiv:2408.15664 proves that a single Expert Choice layer with sparsity ratio $R = K/N$ leaks at least $K \log_2 \frac{1-R}{R}$ bits per token. In a 9-layer top-2-of-16 setup, leakage exceeds 50 bits per token, creating artificially low training loss and weaker generalization.

| Load Balancing Method | Expert Load Balance | Interfering Router Gradients | Future-Token Leakage |
| :--- | :---: | :---: | :---: |
| Strong auxiliary loss (large $\alpha$) | Balanced | Strong interference | None |
| Weak auxiliary loss (small $\alpha$) | Imbalanced | Weak interference | None |
| Expert Choice (experts pick tokens) | Strictly balanced | None | Present |
| Auxiliary-Loss-Free (dynamic bias) | Balanced | None | None |

## 2. Decoupling Route Selection From Output Weighting

### 2.1 Dynamic Bias Enters Selection Only, Never Output Weighting

Built on DeepSeekMoE (fine-grained routed experts plus shared experts), DeepSeek-V3's Auxiliary-Loss-Free strategy splits route selection and output weighting into two separate paths.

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

Implementations also multiply normalized routing weights $g_{i,t}$ by a constant `routed_scaling_factor` ($2.5$ in DeepSeek-V3) to align the routed branch's output scale with the shared-expert branch.

Two constraints in these equations keep accuracy intact while balancing load.

First, bias $b_i$ enters `TopK` index selection only and never enters output weights $g_{i,t}$. After selecting $K_r$ expert indices from $s_{i,t} + b_i$, the router gathers the original unbiased scores $s_{i,t}$ at those indices before normalizing. Bias $b_i$ shifts how easily an expert passes the Top-$K_r$ cutoff without altering its weight in the residual sum.

Second, bias $b_i$ sits outside the backward graph. Gradient descent never updates $b_i$. Router centroids $\mathbf{e}_i$ receive gradients solely from the main language modeling loss (plus the tiny sequence-level term described in Section 3.3).

> [!WARNING] Implementation Check: Add Bias to Sigmoid Scores, Not Raw Logits
> Many secondary write-ups mistakenly write the selection step as `logits + expert_bias`. Checking arXiv:2408.15664 Eq. (3), arXiv:2412.19437 Eq. (16), and `topk_routing_with_score_function` in `NVIDIA/Megatron-LM`, the standard implementation computes `scores = sigmoid(logits.float())` first. It then adds `scores_for_routing = scores + expert_bias` inside the bounded $(0, 1)$ range. Because $s_{i,t} \in (0, 1)$ has a fixed scale, a single step size $\gamma = 0.001$ keeps consistent meaning across layers. Adding bias to unbounded logits breaks step-size calibration whenever logit variance differs across depth.

The diagram below contrasts gradient interference in standard auxiliary losses against the decoupled selection and weighting paths in Auxiliary-Loss-Free routing:

![Comparison of interfering gradients in standard auxiliary loss versus decoupled selection and weighting in Auxiliary-Loss-Free routing](./assets/aux-loss-free-routing-decoupling.svg)

### 2.2 Switching to Sigmoid Gating With Post-Selection Normalization

DeepSeek-V2 used Softmax gating, whereas arXiv:2408.15664 and DeepSeek-V3 switch to Sigmoid gating followed by local normalization over the selected Top-$K_r$ experts. That change supports dynamic bias in three ways.

First, Sigmoid removes zero-sum competition across all experts. Softmax normalizes exponentially over all $N_r$ experts, so raising one expert's logit depresses every other expert's score and reinforces concentration. Sigmoid maps each expert independently into $(0, 1)$, so one expert's affinity does not suppress others.

Second, independent scores lower coupling sensitivity during bias updates. Appendix C of arXiv:2408.15664 shows that under Softmax gating, the score margin between any two experts depends on all other experts. Stabilizing Softmax required switching to a proportional rule $b_i + \gamma e_i$, and still produced higher validation perplexity than the Sigmoid baseline at equal load balance.

Third, local post-selection normalization stabilizes output scale. Computing $g_{i,t} = g'_{i,t} / \sum_j g'_{j,t}$ over only the $K_r$ chosen experts preserves independent scoring during selection. At the same time, routed weights still sum to $1$ before `routed_scaling_factor`, preventing activation magnitude drift.

The table below lists ablations from arXiv:2408.15664 (1B / 3B) and arXiv:2412.19437 §4.5.2 (15.7B / 228.7B). Both show better accuracy and load balance once auxiliary-loss gradient interference is removed:

| Model Scale & Training Tokens | Method | Validation Metric (Lower Is Better) | Load Balance / Downstream Benchmarks |
| :--- | :--- | :---: | :--- |
| 1B MoE (top-6 of 64, 100B tokens, arXiv:2408.15664) | Aux-Loss ($\alpha=10^{-3}$) | PPL `9.56` | $\mathrm{MaxVio}_{\mathrm{global}} = 0.72$ |
| 1B MoE (top-6 of 64, 100B tokens, arXiv:2408.15664) | Auxiliary-Loss-Free ($\gamma=10^{-3}$) | **PPL `9.50`** | **$\mathrm{MaxVio}_{\mathrm{global}} = 0.04$** |
| 3B MoE (top-6 of 64, 200B tokens, arXiv:2408.15664) | Aux-Loss ($\alpha=10^{-3}$) | PPL `7.97` | $\mathrm{MaxVio}_{\mathrm{global}} = 0.52$ |
| 3B MoE (top-6 of 64, 200B tokens, arXiv:2408.15664) | Auxiliary-Loss-Free ($\gamma=10^{-3}$) | **PPL `7.92`** | **$\mathrm{MaxVio}_{\mathrm{global}} = 0.04$** |
| 15.7B / 2.4B active (1.33T tokens, DeepSeek-V3 Table 5) | Pure Aux-Loss vs. Aux-Loss-Free | Pile BPB `0.727 → 0.724` | BBH `37.3 → 39.3`, GSM8K `27.1 → 29.6` |
| 228.7B / 20.9B active (578B tokens, DeepSeek-V3 Table 5) | Pure Aux-Loss vs. Aux-Loss-Free | Pile BPB `0.656 → 0.652` | HumanEval `40.2 → 46.3`, GSM8K `70.7 → 74.5`, MATH `37.2 → 39.6` |

## 3. Closed-Loop Dynamic Updates, Distributed Sync, and Companion Constraints

### 3.1 Single-Step Closed-Loop Timing: Micro-Batch Accumulation and Global-Batch Sync

To keep autoregressive causality intact, the bias $\mathbf{b}^{(t)}$ at step $t$ must depend only on prior steps. It never reads future tokens from the current sequence or batch. In distributed training with gradient accumulation and multi-dimensional parallelism, each global batch runs four steps:

1. On each micro-batch forward pass, count local tokens per expert and add them into `local_tokens_per_expert` under `torch.no_grad()`.
2. After micro-batch forward, backward, and gradient sync finish, stack all MoE layers' `local_tokens_per_expert` into `[num_moe_layers, num_experts]`. Run one `All-Reduce` sum to obtain global counts $c_i$.
3. Compute the per-layer mean $\bar{c} = \frac{1}{N_r} \sum_{i=1}^{N_r} c_i$ and load error $e_i = \bar{c} - c_i$, then apply the sign update:
   $$
   b_i^{(t+1)} = b_i^{(t)} + \gamma \cdot \mathrm{sign}(e_i)
   $$
   Overloaded experts ($c_i > \bar{c}$, $e_i < 0$) subtract $\gamma$ to lower selection rate on the next step. Underloaded experts ($c_i < \bar{c}$, $e_i > 0$) add $\gamma$ to attract more tokens.
4. Zero `local_tokens_per_expert` across all MoE layers for the next global batch. Apply $\mathbf{b}^{(t+1)}$ on the next forward pass.

#### Why Biases Update Once per Global Batch

Individual micro-batches carry high domain variance, so updating biases after every micro-batch causes jitter from sampling noise. Frequent updates also multiply `All-Reduce` calls by the gradient accumulation count. They also break consistency between the initial forward pass and activation recomputation inside the same global batch.

#### Why All-Reduce Spans TP × DP × CP

Ranks across DP and CP process different samples or sequence shards and must be summed. When Sequence Parallelism (SP) is enabled, ranks inside the TP group also hold distinct sequence slices. The router sees only local slice tokens, so `All-Reduce` must include TP (`tp_dp_cp_group`). Even with SP disabled, where all TP ranks observe identical tokens, summing across TP scales both $c_i$ and the total count by `TP`. That scaling leaves $\mathrm{sign}(\bar{c} - c_i)$ unchanged, so one process group supports both modes.

Section 4.3 of arXiv:2408.15664 ablates update rules at 1B scale. Additive sign steps $\gamma \cdot \mathrm{sign}(e_i)$ reach PPL `9.50`. Proportional updates $b_i + \gamma e_i$ yield `9.51`–`9.53` across $\gamma \in \{10^{-2}, 10^{-3}, 10^{-4}\}$, and multiplicative biases $s_{i,t} \cdot b_i$ yield `9.52`–`9.54`. Sign steps also stay invariant to global batch size scaling, making hyperparameters easier to reuse across cluster sizes.

The diagram below shows the single-global-batch accumulation, distributed reduction, update, and reset loop, along with late-stage freezing and the sequence-wise loss:

![Closed-loop per-step dynamic bias accumulation, distributed reduction, update, reset, and late-stage freezing schedule](./assets/aux-loss-free-megatron-update-loop.svg)

### 3.2 Numerical Precision Protection and Late-Stage Freezing ($\gamma = 0.001 \to 0$)

Under BF16/FP8 mixed-precision training, two numerical and scheduling constraints keep bias updates working.

#### Keeping `expert_bias` in FP32

BF16 provides only 7 mantissa bits. Once $|b_i| \ge 0.25$, the gap between adjacent representable numbers (ULP) reaches $2^{-9} \approx 0.00195$, which exceeds $\gamma = 0.001$. If a mixed-precision wrapper such as Megatron's `Float16Module` casts `expert_bias` to BF16, $\pm 0.001$ updates round to zero and load balancing stops working. Similarly, `local_tokens_per_expert` must accumulate in `int64` to avoid precision loss at large global batch sizes.

#### Freezing Biases With $\gamma = 0$ at the End of Training

Step-size ablations in arXiv:2408.15664 show that $\gamma = 0.0001$ converges slowly early on, while $\gamma = 0.01$ oscillates late in training as signs flip back and forth. DeepSeek-V3 (arXiv:2412.19437 §4.2) defines a two-stage schedule across its 14.8T-token pre-training run.

During the first 14.3T tokens, the trainer sets $\gamma = 0.001$ to track data distribution shifts and maintain global balance.

The final 500B tokens run two constant low-LR annealing phases: $2.2 \times 10^{-5}$ for 333B tokens and $7.3 \times 10^{-6}$ for 167B tokens. During this phase, the trainer sets $\gamma = 0.0$ to freeze `expert_bias`. Freezing lets routers and experts converge under fixed selection boundaries and prevents late-training routing jitter from carrying into serving.

### 3.3 Complementary Sequence-Wise Auxiliary Loss

Because Auxiliary-Loss-Free collects counts across the global batch, it enforces **batch-wise** balance. Section 4.5.3 of the DeepSeek-V3 report notes that batch-wise balancing imposes a looser constraint than classic sequence-wise auxiliary loss. It does not force every sequence to spread evenly across all experts. Experts can instead specialize across math, code, and multiple languages. Controlled 1B and 3B ablations in DeepSeek-V3 show that batch-wise auxiliary loss and Auxiliary-Loss-Free reach identical validation loss (1B: `2.253` vs. `2.258` for seq-wise, 3B: `2.080` vs. `2.085` for seq-wise). Relaxing per-sequence uniformity is itself a major source of the quality gain.

Pure batch-wise balancing still carries one edge-case risk. Suppose one long sequence repeats boilerplate code or templates. The global batch average can look balanced while that single sequence collapses onto a tiny set of experts. To prevent this collapse, DeepSeek-V3 (arXiv:2412.19437 Eqs. 17–20) adds a tiny Complementary Sequence-Wise Balance Loss:

$$
\mathcal{L}_{\mathrm{Bal}} = \alpha \sum_{i=1}^{N_r} f_i P_i, \qquad f_i = \frac{N_r}{K_r T}\sum_{t=1}^{T}\mathbf{1}\!\left(s_{i,t} \in \mathrm{Topk}\!\left(\{s_{j,t} \mid 1 \le j \le N_r\},\, K_r\right)\right)
$$

$$
s'_{i,t} = \frac{s_{i,t}}{\sum_{j=1}^{N_r} s_{j,t}}, \qquad P_i = \frac{1}{T}\sum_{t=1}^{T} s'_{i,t}
$$

Three implementation details govern this complementary loss.

First, the weight $\alpha = 0.0001$ is one to two orders of magnitude smaller than standard auxiliary losses. It stops extreme single-sequence collapse without competing against language modeling gradients.

Second, both the indicator in Eq. (18) and normalized scores in Eq. (19) use raw unbiased scores $s_{i,t}$. Excluding $b_i$ prevents dynamic biases from entering auxiliary-loss gradients.

Third, online serving still requires handling domain shift. Because batch-wise balancing encourages domain specialization, single-domain traffic spikes during inference can still create hot experts. DeepSeek-V3 deploys Redundant Experts in serving to absorb domain skew.

### 3.4 Composing With Group-Limited and Node-Limited Routing

When experts span multiple nodes, expert-level balance alone is not enough. If one token's 8 selected experts sit on 8 different nodes, inter-node InfiniBand (IB) bandwidth bottlenecks `All-to-All`. DeepSeek-V3 composes Auxiliary-Loss-Free with **Node-Limited Routing** (generally called Group-Limited TopK) in five steps:

1. Compute biased selection scores $\tilde{s}_{i,t} = \mathrm{Sigmoid}(\mathbf{u}_t^{\top}\mathbf{e}_i) + b_i$.
2. Partition the $N_r$ experts by topology into `num_groups` equal groups. This equals EP nodes in Node-Limited mode, or EP GPUs in DeepSeek-V2's Device-Limited mode.
3. Inside each group, sum the top $K_r / M$ biased scores to form the group score. Here $M = \text{group\_topk}$ is the max groups per token.
4. Pick the top-$M$ groups and mask all experts in unselected groups to $-\infty$.
5. Run Top-$K_r$ over the remaining candidates. Gather the **original unbiased Sigmoid scores** $s_{i,t}$ at those indices and normalize.

DeepSeek-V3 (671B, 256 routed experts, EP=64 across 8 nodes with 32 experts per node) sets `num_groups = 8`, `group_topk = 4`, and `topk = 8`. Each group sums its top $8 / 4 = 2$ scores, limiting every token to at most 4 nodes. That ratio aligns with cluster bandwidth: H800 intra-node NVLink (160 GB/s) is roughly $3.2\times$ inter-node IB bandwidth (50 GB/s). Capping cross-node fan-out at 4 and forwarding inside destination nodes over NVLink keeps inter-node IB traffic within DualPipe's communication-computation overlap budget. Because group scoring uses $\tilde{s}_{i,t} = s_{i,t} + b_i$, underloaded node groups accumulate larger $b_i$ until their group scores recover, preventing permanent under-allocation.

## 4. Upstream Megatron-LM Implementation and Scaling Boundaries

### 4.1 Megatron-LM Mainline Configuration and Source Anchors

In upstream `NVIDIA/Megatron-LM` (`main` commit `9271659`, 2026-12-17), Megatron-Core supports DeepSeek-V3-style Auxiliary-Loss-Free load balancing, complementary sequence-wise loss, and Group-Limited Routing natively:

| Mechanism / Parameter | Megatron-LM (`9271659`) Config | Source Anchor & Constraints |
| :--- | :--- | :--- |
| Enable dynamic expert bias | `moe_router_enable_expert_bias=True` | `transformer_config.py` requires `moe_router_score_function` to be `"sigmoid"` or `"sqrtsoftplus"` and disallows `"softmax"` |
| Bias update step $\gamma$ | `moe_router_bias_update_rate=1e-3` | Defaults to `1e-3` (matching DeepSeek-V3), set to `0.0` or `router.frozen_expert_bias = True` to freeze late in training |
| Gating score function | `moe_router_score_function="sigmoid"` | `moe_utils.py::topk_routing_with_score_function` forces FP32 for `sigmoid` and Top-$K$ normalization |
| Routed scaling factor | `moe_router_topk_scaling_factor=2.5` | Multiplied after local Top-$K$ normalization (`2.5` in DeepSeek-V3) |
| Router numerical precision | `moe_router_dtype="fp32"` | Keeps router projection and expert combination in FP32, while `_maintain_float32_expert_bias()` guards `expert_bias` |
| Group / Node-limited routing | `moe_router_num_groups=8`, `moe_router_group_topk=4` | `moe_utils.py::group_limited_topk` sums top `topk // group_topk` per group as the group score |
| Complementary seq-wise loss | `moe_router_load_balancing_type="seq_aux_loss"`, `moe_aux_loss_coeff=1e-4` | `router.py::_apply_seq_aux_loss` computes from unbiased `compute_routing_scores_for_aux_loss`, set `"none"` for pure aux-free |
| Global bias sync & update | `finalize_model_grads()` → `_update_router_expert_bias()` | `finalize_model_grads.py` fuses all MoE layers into one `all_reduce` across `tp_dp_cp_group` after grad sync, then `reset_model_temporary_tensors()` zeroes counters |

### 4.2 Key Code Paths in Megatron-Core

Inside Megatron-Core, the Auxiliary-Loss-Free lifecycle spans three files. `moe_utils.py` handles decoupled routing and global bias math. `router.py` guards FP32 buffers and accumulates micro-batch counts. `finalize_model_grads.py` executes the batched cross-layer sync at the global-batch boundary.

#### 1. Decoupled Selection/Weighting and Group-Limited TopK (`moe_utils.py`)

The excerpt below distills `group_limited_topk` and `topk_routing_with_score_function` from `NVIDIA/Megatron-LM` (`9271659`):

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

Inside `TopKRouter`, `local_tokens_per_expert` is a non-persistent `int64` buffer (`persistent=False`, excluded from checkpoints). `expert_bias` is a persistent `float32` buffer saved in checkpoints for resume and inference loading. The snippet below shows precision protection and CUDA-Graph-safe accumulation:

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

The `torch.is_grad_enabled()` guard serves two roles. Under activation checkpointing, only one of the initial forward pass and recomputation pass runs with gradients enabled, while evaluation runs under `torch.no_grad()`. This single check prevents double-counting micro-batches and skips evaluation traffic.

#### 3. Cross-Layer Fused Sync and Exact Integer Sign Check (`finalize_model_grads.py` & `moe_utils.py`)

After `finalize_model_grads()` finishes DP, SP, and embedding gradient reductions, Megatron-Core gathers all active, unfrozen MoE routers. It runs one batched `all_reduce` to update biases and zeroes all local counters:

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

Two implementation choices keep this sync fast and exact.

First, stacking all layers executes a single `all_reduce`. With 58 MoE layers, calling `all_reduce` per layer pays 58 small-tensor collective launch latencies. Calling `torch.stack` to form `[num_moe_layers, num_experts]` syncs every layer in one collective.

Second, exact integer multiplication replaces floating-point division in the sign check. Evaluating `total_tokens - tokens_per_expert * num_experts` in `int64` avoids rounding noise from `total / N`. Perfectly balanced experts therefore avoid spurious $\pm \gamma$ jitter.

During training runs, monitor three metrics continuously:

1. Track per-layer $\mathrm{MaxVio}_{\mathrm{batch}}$ and keep it below `0.2–0.3` after warm-up. Sustained values above `0.5` point to accidental BF16 casting or too small a $\gamma$.
2. Track the standard deviation and min/max range of `expert_bias` to verify biases do not diverge monotonically.
3. When complementary sequence-wise loss is enabled, verify its scalar value stays far below the primary language modeling loss.

### 4.3 Scaling Boundary: Fixed-Step Bias vs. Quantile Balancing

Auxiliary-Loss-Free works reliably at 64 to 256 routed experts, yet it remains a first-order sign controller. The rule $b_i \leftarrow b_i + \gamma \cdot \mathrm{sign}(\bar{c} - c_i)$ uses only error direction, discards error magnitude, and shares one $\gamma$ across every layer.

Near a thousand experts and higher sparsity, fixed-step tuning reaches its limits. For example, Kimi K3 uses 896 routed experts with top-16 activation (sparsity ratio 56). Expected load per expert drops to $K/N \approx 1.8\%$, making assignments sensitive to tiny bias shifts. Too small a $\gamma$ leaves cold experts lagging behind equilibrium for many steps. Too large a $\gamma$ creates persistent overshoot and load oscillation around equilibrium.

Keeping selection decoupled from output weighting, Kimi K3 introduces **Quantile Balancing (QB)**. The forward pass runs Top-$(K+1)$ to read each token's $(K+1)$-th admission threshold $\alpha_i$. One `all_reduce` over distributed additive histograms then estimates the $(1 - K/N)$ quantile of each expert's margin $s_{i,j} - \alpha_i$. That solves analytically for the next bias in one step without tuning $\gamma$. Upstream `NVIDIA/Megatron-LM` (`9271659`) already includes `_update_router_expert_bias_with_quantile` beside `moe_router_enable_expert_bias` in `finalize_model_grads.py` and `moe_utils.py`. For the full derivation of Quantile Balancing, distributed histogram estimation, and near-thousand-expert behavior, see [Latent MoE Architecture Design and Training Stability](/post/latent-moe-architecture-and-stability).

## References

1. Lean Wang, Huazuo Gao, Chenggang Zhao, Xu Sun, Damai Dai. **[Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/abs/2408.15664)**. arXiv:2408.15664, 2024. — Introduces Auxiliary-Loss-Free dynamic bias updates, the $\mathrm{MaxVio}$ metric, step-size and update-rule ablations, and the future-token leakage analysis of Expert Choice.
2. DeepSeek-AI. **[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)**. arXiv:2412.19437, 2024. — Source for Section 2–3 details on normalized Sigmoid gating, complementary sequence-wise balance loss ($\alpha=0.0001$), Node-Limited Routing, the $\gamma=0.001$ (first 14.3T tokens) to $\gamma=0$ (final 500B tokens) schedule, and 15.7B/228.7B ablations.
3. William Fedus, Barret Zoph, Noam Shazeer. **[Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961)**. JMLR 2022 / arXiv:2101.03961, 2021. — Standard definition of the classic MoE auxiliary load balancing loss $\mathcal{L}_{\mathrm{aux}} = \alpha N \sum_i f_i P_i$.
4. Yanqi Zhou, Tao Lei, Hanxiao Liu, Nan Du, Yanping Huang, Vincent Zhao, Andrew M. Dai, Zhifeng Chen, Quoc V. Le, James Laudon. **[Mixture-of-Experts with Expert Choice Routing](https://arxiv.org/abs/2202.09368)**. NeurIPS 2022 / arXiv:2202.09368, 2022. — Expert-picks-tokens routing scheme serving as the causality contrast for auxiliary-loss-free methods.
5. NVIDIA. **[Megatron-LM (`router.py`, `moe_utils.py`, `finalize_model_grads.py`)](https://github.com/NVIDIA/Megatron-LM/tree/92716597b685888ba06158362f931e46a83f7533)**. Commit `9271659`, 2026-12-17. — Upstream open-source implementation reference verified in Section 4.
6. Syscrafts. **[Latent MoE Architecture Design and Training Stability](/post/latent-moe-architecture-and-stability)**. 2026. — Follow-up reading on how Kimi K3 Quantile Balancing extends dynamic bias updates to near-thousand-expert MoE models.
