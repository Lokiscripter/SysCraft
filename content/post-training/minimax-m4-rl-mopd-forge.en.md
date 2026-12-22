---
title: "Dissecting MiniMax-M4 Post-Training and RL: Scale-Out-Then-Scale-In, MOPD Convergence, and Forge V2.0"
subtitle: "From 28 parallel domain-expert RL tracks and MOPD distillation dynamics to MSynth/Mill task refinement and 10K-GPU cluster scheduling trade-offs"
keywords: ["MOPD", "CISPO", "Async RL", "Train-Infer Consistency", "Muon"]
summary: "At 2.74T parameters and 1M context, MiniMax-M4 completes multi-domain RL using 21% of pre-training compute. Organized along paradigm topology, optimization numerics, task synthesis, and cluster infrastructure, this post breaks down 28-expert scale-out-then-scale-in, CISPO, FP4 and Muon stability fixes, staged-horizon MOPD, MSynth/Mill refinement, Forge V2.0 co-scheduling, and transferability boundaries for smaller clusters."
sourceUpdated: "2026-12-16"
---

MiniMax-M4 is a native multimodal Mixture-of-Experts (MoE) model with 2.74T total parameters, 66B active parameters per token, and a 1M-token context window. Its technical report (`arXiv:2612.11484`) discloses that mid-training consumed 20% of pre-training compute and post-training reinforcement learning (RL) consumed 21%. Training ran without loss spikes, and aggregate benchmark scores continued climbing with RL compute.

Scaling agent RL to 3T parameters, 1M context, and 10,000-accelerator heterogeneous clusters runs into four coupled engineering walls:

1. **Cross-domain scheduling conflicts**: Trajectory lengths, sandbox environments, tool protocols, and iteration cadences differ dramatically across domains. Mixing them into one training pool lets slow tasks stall the entire pipeline.
2. **Low-precision and online numerical instability**: FP4 quantization dead zones, unsampled vocabulary residuals, and normalized momentum overshoot compound round by round inside the online rollout feedback loop.
3. **Verifier distortion and reward hacking**: As task pools grow, brittle tests cause false negatives (FN) while weak tests and environment leaks cause false positives (FP); both corrupt policy gradients.
4. **Cluster bubbles from long-tail multi-turn interaction**: Full reprefill after weight updates, prefill/decode load drift, extreme long-tail sessions, and concurrent multi-teacher scoring all depress hardware utilization.

Synthesizing Chapter 6 of the MiniMax-M4 technical report and the official *Forge V2.0* engineering blog, this post organizes the system into six parts: paradigm topology, expert RL numerics and budget control, MOPD distillation dynamics, task synthesis and anti-cheating, the Forge/AFlow cluster engine, and transferability boundaries. Each part pairs mechanisms and measured data with prerequisites and failure modes.

> [!NOTE] Terminology Conventions
> Consistent terms are used throughout: a *trajectory* is a complete multi-turn rollout interaction sequence; *staleness* is the policy-version lag between sampling and training; *domain experts* are vertical policies trained via standalone RL (called *teacher experts* during distillation); the *student policy* is the unified model trained during MOPD; and *reasoning tiers* refer to the five inference budget levels `low`, `medium`, `high`, `xhigh`, and `max`.

---

## 1. Scale-Out-Then-Scale-In: Why M4 Dropped Monolithic Unified RL

### 1.1 Mid-Training Foundation and the 28-Expert Portfolio

M4 enables its sparse attention mechanism MSA2 from scratch starting in 24K-context pre-training. Mid-training then proceeds in three stages. Stage 1 extends context to 192K via YaRN and introduces multi-domain agent trajectories while keeping a high share of natural documents to prevent forgetting. Stage 2 extends context to 1M and turns on quantization-aware training (QAT) that stays active through SFT and RL. Stage 3 runs SFT on a ChatML trajectory mix, producing the shared cold-start checkpoint for all RL tracks.

For post-training, M4 replaces "one giant pool mixing every task" with a two-stage **scale-out then scale-in** architecture:

1. **Scale Out**: Starting from the same SFT checkpoint, teams train 28 vertical domain experts in parallel on separate heterogeneous clusters, iterating independently on task families, sandboxes, agent harnesses, and rewards.
2. **Scale In**: Freezing the 28 domain experts as teachers, multi-teacher on-policy distillation (MOPD) merges all specialized skills back into one unified model.
3. **Multi-round iterative amplification**: The 28 listed experts represent only the final delivery snapshot; development ran multiple cycles of "expert iteration → MOPD merge → launch next expert round from the merged checkpoint."

![Overview of MiniMax-M4 scale-out-then-scale-in post-training and RL compute scaling curve (adapted from Technical Report Figure 2)](./assets/m4-rl-01-scale-out-scale-in.webp)

The 28 domain experts span 7+ verticals, with coding, terminal use, and computer use accounting for more than two-thirds:

| Domain Category | Representative Expert Tracks | Experts |
| :--- | :--- | :---: |
| **Coding** | Issue resolution, repo-level generation, code migration, code quality optimization, ML, GPU/CUDA kernel optimization, algorithms & low-level performance engineering, agent behavior alignment | 9 |
| **Terminal Use & Agent** | Complex shell workflows, CLI toolchains & Linux ops, enterprise automation, professional knowledge delivery, deep research, business simulation | 6 |
| **Computer Use** | GUI visual grounding, general desktop operation, office software, creative software | 4 |
| **Design & Artifacts** | 3D modeling & code-generated video, game development, vector graphics (SVG), web development | 2 |
| **Science** | Math & science problem solving, cross-disciplinary expert knowledge | 2 |
| **Finance** | Equity research, financial modeling & valuation, M&A due diligence, tax/audit compliance, quant & risk modeling | 2 |
| **Cybersecurity** | Code auditing, vulnerability patching, reverse engineering, threat hunting, Web3 security, cryptanalysis | 1 |
| **Other Specialized Domains** | Legal & consulting, analog & digital circuit engineering | 2 |
| **Total** | **7+ Vertical Domains** | **28** |

### 1.2 Engineering Rationale: Solving System Cadence Mismatch Beyond Gradient Conflict

Domain splitting is often explained solely as mitigating multi-task gradient conflict. From a cluster-scheduling perspective, the stronger driver is **decoupling system cadence and environment shape**:

- **Trajectory lengths span more than two orders of magnitude**: Technical Report Figure 17 shows outputs of 6K–12K tokens on AutomationBench, 80K–140K on DeepSWE v1.1, and 800K–2,400K on ProgramBench. Mixing them in one batch lets mega-length coding sessions constantly block short tasks while making memory and parallelism configs impossible to co-tune.
- **Incommensurable sandboxes and verifiers**: Math problems are stateless and grade in seconds; desktop agents mount full VMs with screenshot streams; cybersecurity needs multi-container attack/defense ranges. Tightly coupling them in one job means an outage in one domain rolls back the whole cluster.
- **Hot-swappable blast radius**: Domain teams validate new environments and rewards on dedicated smaller clusters. Once a track produces a stronger expert, the next MOPD pass simply swaps in that teacher without restarting unified RL from scratch.

The paradigm carries two explicit costs:

> [!WARNING] Structural Costs of Scale-Out-Then-Scale-In
> 1. **Unclear ceiling for cross-domain composition**: During MOPD, each trajectory routes to a single domain teacher. When a complex task chains skills from multiple verticals (e.g., "desktop GUI actions + code refactoring + financial reconciliation"), single-teacher per-domain distillation may not naturally synthesize cross-domain strategies absent from every individual expert.
> 2. **System complexity shifts downstream to merge time**: Scaling to 28 or 40+ experts creates new bottlenecks — preventing 40 copies of 3T weights from exhausting HBM, and stopping long-trajectory domains from crowding out gradient budgets. Those pressures directly motivated Forge V2.0's Checkpoint Service and Delta hot-swapping.

---

## 2. Domain-Expert RL: CISPO, Low-Precision Dead Zones, and Multi-Tier Reasoning Control

Single-track expert RL keeps its objective restrained — no Critic network and no complex learned reward model. Engineering effort focused instead on one base algorithm (CISPO) and three low-level failure modes that trigger collapse at 3T / FP4 scale.

### 2.1 The CISPO Objective vs. Mainstream Policy Gradient Variants

M4 retains **CISPO (Clipped Importance Sampling Policy Optimization)** from MiniMax-M1 for expert RL. Given prompt $x$ and $G$ rollouts $\{y_i\}_{i=1}^G \sim \pi_{\mathrm{roll}}(\cdot \mid x)$, the objective is (Paper Eq. 21–22):

$$
\mathcal{J}_{\mathrm{CISPO}}(\theta)
= \mathbb{E}_{x,\,\{y_i\}_{i=1}^G \sim \pi_{\mathrm{roll}}(\cdot \mid x)}
\left[
\frac{1}{\sum_{i=1}^G |y_i|}
\sum_{i=1}^G \sum_{t=1}^{|y_i|}
\operatorname{sg}\!\left[\min\!\big(r_{i,t}(\theta),\, c\big)\right]
A_{i,t} \log \pi_\theta(y_{i,t} \mid x, y_{i,<t})
\right]
$$

where the per-token importance sampling ratio is $r_{i,t}(\theta) = \frac{\pi_\theta(y_{i,t} \mid x, y_{i,<t})}{\pi_{\mathrm{roll}}(y_{i,t} \mid x, y_{i,<t})}$, $A_{i,t}$ is the advantage estimate, $c$ is the upper weight cap, and $\operatorname{sg}[\cdot]$ denotes stop-gradient.

Comparing CISPO side by side against mainstream critic-free policy gradient variants clarifies its trade-offs (see [GRPO Algorithm Mechanics and Implementation](#/post/grpo-algorithm-mechanics) and [Selective Importance Sampling (SIS)](#/post/selective-importance-sampling-off-policy-rl) for background):

| Algorithm | Ratio Handling | Gradient Behavior Past Clip Bound | Length Aggregation | Dependence on System Consistency |
| :--- | :--- | :--- | :--- | :--- |
| **PPO / Original GRPO** | Two-sided clip $\min(rA, \operatorname{clip}(r, 1-\varepsilon, 1+\varepsilon)A)$ | **Zeroes gradient** (drops token update) | Sequence mean in GRPO; total token mean in DAPO | Medium (hard clipping blocks extreme drift) |
| **DAPO** | Asymmetric two-sided clip (Clip-Higher raises $\varepsilon_{\mathrm{high}}$) | Still **zeroes gradient** past new bound | Group total-token norm | Medium (wider exploration, still clip-guarded) |
| **SIS + GRPO** | Top-K envelope rejection sampling converts accepted samples to weight 1; rejected fallback to IS/clip | Exact gradient on accepted; standard IS/clip on rejected | Compatible with token-level norm | Low (tolerates TIM and high staleness) |
| **CISPO (M4)** | **One-sided upper cap + `stop_gradient`**, no lower clip | **Never zeroes gradient**; only caps coefficient at $c$ | Group total-token norm ($\frac{1}{\sum |y_i|}$) | **High** (relies heavily on bitwise alignment & low staleness) |

**Engineering rationale**: Long-horizon agent RL chooses CISPO to *cap without zeroing*. Across 100-turn tool loops or long chain-of-thought traces, pivotal reflection tokens (e.g., pivoting a debugging hypothesis) often have very low probability under the behavior policy. After one or two policy steps, their ratio $r_{i,t}$ easily crosses PPO/GRPO's $1 + \varepsilon$ threshold, where PPO zeroes their gradient and cuts off exploration. CISPO bounds coefficient magnitude via $\operatorname{sg}[\min(r_{i,t}, c)]$ while keeping the gradient direction intact.

The simplification carries a strict prerequisite: **CISPO has no lower bound and never stops pushing when $r_{i,t} > c$**. Ported directly to an unaligned, high-staleness open-source async stack, outlier samples drive divergence faster than PPO-Clip. CISPO's stability on M4 rests on the bitwise train-inference alignment and semi-async sliding window dissected in Section 5.

### 2.2 End-to-End FP4 QAT and the Sub-Grid Update Dead Zone

To align training forward passes, RL rollouts, and production serving under identical low-precision numerics, M4 runs QAT continuously from 1M mid-training through SFT and RL:

- **FP4 scope**: All linear layers in the 384 routed MoE experts plus the MSA2 Indexer's Q/K projections use 1D block-scaled FP4 without Random Hadamard Transforms (RHT). Forward kernels fuse per-token scaling with FP4 packing to cut intermediate memory traffic.
- **FP8 scope**: Attention projections, shared experts, and the MSA2 main branch use FP8 E4M3 (with unblocked qkv on the main branch).
- **Backward precision**: Linear backward passes dequantize forward-quantized operands to BF16 for GEMMs so backward gradients match the quantized forward pass; MSA2 backward reuses log-sum-exp and scale statistics to replay forward FP8 rounding.

When the team first moved RL to FP4, **early training scores climbed unusually slowly**. Layer-by-layer isolation pinpointed a **sub-grid update dead zone**:

- RL learning rates are small (pre-training peaked at $2 \times 10^{-5}$, and RL is lower still).
- A single step's update $|\Delta w|$ on FP32 master weights is smaller than half the NVFP4 grid spacing, $\frac{1}{2}\Delta_{\mathrm{FP4}}$.
- Starting from pre-quantized weights places initial weights right on grid points. Even as FP32 master weights shift slightly, syncing to the rollout engine rounds them straight back to the same 4-bit codeword. Across 384 experts, inference weights barely move and rollout policy progress stalls.

M4 applies two fixes, toggled independently per domain based on empirical gains:

1. **High-precision SFT master-weight initialization**: Start from FP32/BF16 SFT master weights to preserve sub-grid offsets from quantization boundaries, allowing small steps to flip codewords sooner.
2. **Stochastic Rounding (SR) at weight-sync boundaries**: When quantizing FP32 master weights to FP4 during sync, round probabilistically in proportion to distance from neighboring grid points so updates are unbiased in expectation: $\mathbb{E}[\mathrm{SR}(w + \Delta w)] = w + \Delta w$.

**Engineering note**: MiniMax toggles SR per track rather than globally because SR trades deterministic dead-zone bias for zero-mean weight-rounding noise — which can perturb sampled log-probs on format-sensitive tracks or tracks already past the dead zone. SR also obeys a strict timing constraint under bitwise alignment: it must execute **once at the weight-sync boundary** and be frozen for both rollout and the matching training forward pass, never re-drawn inside forward kernels.

### 2.3 AdamW $\varepsilon$ Damping: Why Tiny $\varepsilon$ Amplifies Vocabulary Residuals

M4 uses a hybrid optimizer throughout: Muon on 2D backbone matrices, and AdamW on embeddings, normalization layers (Norm), and the LM Head. Carrying a pre-training/SFT stability epsilon like $\varepsilon = 10^{-15}$ into online RL caused steady LM Head and Norm drift, triggering repetition loops.

The mechanism falls directly out of the LM Head's row-wise gradient (Paper Eq. 23–24). Let $w_k \in \mathbb{R}^d$ be the LM Head row for vocabulary token $k$ and $h_t \in \mathbb{R}^d$ be the final hidden state at position $t$. Omitting importance weights and normalization constants, the gradient of $-A_t \log \pi_\theta(y_t \mid x, y_{<t})$ with respect to $w_k$ is:

$$
g_{t,k} = -A_t \Big(\mathbb{1}[y_t = k] - \pi_\theta(k \mid x, y_{<t})\Big) h_t
$$

Sampled and unsampled rows experience sharply asymmetric gradients:

- **The single sampled token ($k = y_t$)**: receives full direct supervision $-A_t(1 - \pi_\theta(y_t))h_t$.
- **The remaining ~200K unsampled tokens ($k \neq y_t$)**: each receives only a tiny softmax residual $A_t \pi_\theta(k \mid x, y_{<t}) h_t$ — individually minuscule, yet touching nearly the entire vocabulary.

Letting $\bar{g}_k^{(s)}$ be the batch-aggregated gradient at step $s$, AdamW updates by:

$$
\Delta w_k^{(s)} = -\eta_s \frac{\hat{m}_k^{(s)}}{\sqrt{\hat{v}_k^{(s)}} + \varepsilon}
$$

With $\varepsilon = 10^{-15}$, even a row receiving pure residual noise satisfies $\sqrt{\hat{v}_k^{(s)}} \gg \varepsilon$. Dividing the tiny residual by its own RMS rescales it up to nearly a full learning-rate step, causing thousands of unrelated vocabulary rows and downstream Norm parameters to drift continuously.

**Zero-cost fix**: Raise AdamW $\varepsilon$ into the gap between background residual noise and genuine gradient signal (*Forge V2.0* cites $1 \times 10^{-7}$). When $\sqrt{\hat{v}_k^{(s)}} \ll \varepsilon$, $\varepsilon$ dominates the denominator and damps residual updates; when $\sqrt{\hat{v}_k^{(s)}} \gg \varepsilon$, active tokens retain standard adaptive scaling.

**Engineering note**: Comparing this with [Score Centering](#/post/score-centering-off-policy-rl-gradient) highlights their connection. Under strictly on-policy sampling with zero prefix-conditional mean advantage, unsampled residuals would cancel in expectation; finite batches, non-zero intermediate values $V^q(h_t) \neq 0$, and semi-async drift prevent exact cancellation, and tiny $\varepsilon$ magnifies the leftover noise. Raising $\varepsilon$ acts as an optimizer-side soft noise gate — though setting it too high can suppress rare but legitimate special tool tokens, so the threshold should be calibrated against gradient-magnitude quantiles.

### 2.4 Multi-Tier Reasoning Budget Control and Preventing 'Short-Thought, Many-Turn' Hacking

M4 exposes five reasoning budget tiers (`low`, `medium`, `high`, `xhigh`, `max`). Starting from [DeepSeek-V4.1-Flash](#/post/deepseek-v4-1-flash-ced-architecture)'s exponential tier penalty, a scalar target budget $b \in \mathcal{B}$ defines subgroup $\mathcal{G}_{x,b} = \{y_{b,j}\}_{j=1}^{M_b}$ for group advantage computation, with lower tiers carrying steeper length penalties (Paper Eq. 26):

$$
k(b) = k_0 \exp\!\left(-\frac{b - b_{\min}}{\tau}\right), \qquad \tau = \lambda \Delta b
$$

In multi-turn agents, **penalizing only thinking tokens triggered reward hacking**: the model kept each turn's thinking short, then issued far more tool calls and trial-and-error turns to compensate — shrinking single-turn thought while fragmenting trajectories and keeping total turns high.

M4 counters this with a three-layer efficiency penalty (Paper Eq. 28–31):

1. **Joint thinking-length + turn-count penalty**: Charges both total thinking tokens $\ell_{b,j}$ and interaction turns $n_{b,j}$, pushing the model to plan and execute more completely per turn instead of firing quick patches.
2. **Subgroup lower-quantile baseline**: Agent trajectories are heavy-tailed; under an absolute penalty, tail trajectories all saturate the cap $C_{\max}$, killing gradient signal to shorten the tail. M4 computes lower quantiles $q_{x,b}^\ell = Q_{\rho_\ell}(\{\ell_{b,j}\})$ and $q_{x,b}^n = Q_{\rho_n}(\{n_{b,j}\})$ inside each $(x, b)$ subgroup and penalizes only excess above baseline:
   $$
   r_{b,j}^{\mathrm{eff}} = -\min\!\left(C_{\max},\; k(b)\left(\frac{[\ell_{b,j} - q_{x,b}^\ell]_+}{L_{\mathrm{norm}}} + \gamma \frac{[n_{b,j} - q_{x,b}^n]_+}{N_{\mathrm{norm}}}\right)\right)
   $$
   Subtracting the subgroup baseline defers saturation and restores ordering gradients across the heavy tail.
3. **Order-preserving cap between positive and negative outcomes**: Defining shaped reward $\tilde{R}_{b,j} = R_{b,j} + r_{b,j}^{\mathrm{eff}}$, M4 enforces $C_{\max}$ strictly below the task-reward gap between pass and fail. For binary rewards $R \in \{0, 1\}$, setting $C_{\max} < 1$ guarantees:
   $$
   \min_{(b,j):\, R_{b,j} = 1} \tilde{R}_{b,j} > \max_{(b',j'):\, R_{b',j'} = 0} \tilde{R}_{b',j'}
   $$
   Efficiency penalties reorder trajectories strictly *within* passing groups and *within* failing groups, so a "short and wrong" rollout never beats a "long and right" one.

![Effect of joint thinking-length and turn-count penalty on training dynamics and the DeepSWE v1.1 Pareto frontier (adapted from Technical Report Figure 16)](./assets/m4-rl-02-joint-effort-penalty.webp)

Empirical curves confirm the shift (above): adding the turn penalty halves average turns per trajectory from ~110 to ~55, raises per-turn output from ~900 to ~1,250 tokens, yet cuts total output tokens by ~20% while lifting training reward. On DeepSWE v1.1 (mini-SWE-agent and OpenCode), joint penalization achieves higher Pass@1 across all five tiers using ~80% of the output tokens.

> [!TIP] Transfer Boundary: $C_{\max}$ Risks Under Continuous Rubric Rewards
> Setting $C_{\max} < 1$ locks pass/fail ordering for binary `0/1` rewards. In continuous-rubric domains like Cowork or Finance, however, adjacent quality tiers may differ by only `0.1` or `0.2` — if $C_{\max}$ does not scale with local reward gaps, the model can still drop high-value rubric points to save tokens. Moreover, Technical Report Figure 28 shows sharply different budget elasticity across domains: moving from `low` to `max` yields +18.3 pts for 1.5× tokens on Code++ and +10.6 pts for 1.9× tokens on OSWorld, yet spends **5.7× tokens** for only +7.4 pts on Frontier Finance.

---

## 3. Multi-Teacher On-Policy Distillation (MOPD): Dynamics of Merging 28 Experts Into One Policy

After training 28 domain experts, merging them cleanly and cheaply back into a single 2.74T model determines whether scale-out-then-scale-in works. M4's MOPD loss is remarkably simple; the decisive engineering sits in **optimizer momentum dynamics** and **horizon curriculum scheduling**.

### 3.1 Minimalist Sampled-Token Supervision: Why Full-Vocab Logits and Top-K Matching Were Skipped

During MOPD, the student rolls out online trajectories $\{y_i\}_{i=1}^G \sim \pi_{\mathrm{roll}}(\cdot \mid x)$. Each trajectory from domain $d$ routes only to its matching frozen teacher $E_d$, which runs one batched forward prefill over the exact context $(x, y_{<t})$ (including prior outputs, tool returns, and observations) to compute the log-probability gap at the sampled token $y_t$ (Paper Eq. 32–34):

$$
\Delta_t^{(d)} = \log \pi_{E_d}(y_t \mid x, y_{<t}) - \log \pi_{\mathrm{roll}}(y_t \mid x, y_{<t})
$$

$$
A_t^{(d)} = \operatorname{clip}\!\Big(\Delta_t^{(d)},\; -c_A^-,\, c_A^+\Big)
$$

$A_t^{(d)}$ plugs straight into the exact same CISPO objective — no advantage normalization, no centering, and no outcome reward added:

$$
\mathcal{L}_{\mathrm{MOPD}}(\theta)
= -\mathbb{E}_{x,\,\{y_i\}_{i=1}^G \sim \pi_{\mathrm{roll}}(\cdot \mid x)}
\left[
\frac{1}{\sum_{i=1}^G |y_i|}
\sum_{i=1}^G \sum_{t=1}^{|y_i|}
\operatorname{sg}\!\left[\min\!\big(r_{i,t}(\theta),\, c\big)\right]
A_{i,t}^{(d)} \log \pi_\theta(y_{i,t} \mid x, y_{i,<t})
\right]
$$

This recipe brings three direct systems wins:

1. **Teachers never touch sandboxes**: Frozen teachers run pure forward batched prefill scoring without rolling out in environments.
2. **No 200K-vocab logit transport**: Shipping `[B, T, V]` or Top-K tensors at 3T scale is heavy on HBM and interconnect bandwidth. Ablations showed limited extra gain from Top-K logit matching or advantage normalization given large batches, numerical alignment, and a shared strong base.
3. **Over 97% of generated tokens yield live gradients**: Because MOPD needs no task verifier and never loses signal to all-pass or all-fail groups, every error-free trajectory contributes dense per-token updates.

**Engineering note**: Why does single-sampled-token supervision work mathematically? Take the expected gradient $\mathbb{E}_{y_t \sim \pi_\theta}\big[(\log \pi_E(y_t) - \log \pi_\theta(y_t))\nabla_\theta \log \pi_\theta(y_t)\big]$. Since the score function has zero expectation ($\mathbb{E}_{y_t \sim \pi_\theta}[\nabla_\theta \log \pi_\theta(y_t)] = \mathbf{0}$), this expression is an unbiased single-sample Monte Carlo estimator of the **negative reverse-KL gradient** $-\nabla_\theta D_{\mathrm{KL}}(\pi_\theta \| \pi_E)$.

There is one **implicit precondition**: M4's student and all 28 teachers descend from **the exact same SFT checkpoint**, so their vocabulary supports overlap closely and single-sample variance stays low. Applying this formula blindly to cross-family distillation (e.g., a closed frontier teacher into a weak small base) causes support mismatch and rapid mode collapse under single-sample reverse KL; heterogeneous distillation still needs Top-K matching or forward KL.

### 3.2 Muon Momentum Overshoot in Semi-Async MOPD: Why $\beta$ Must Drop From 0.95 to 0.80

As discussed in [Muon Optimizer Theory and Distributed Design](#/post/muon-optimizer-theory-and-distributed-design), Muon's Newton-Schulz orthogonalization equalizes active singular values toward 1, which can amplify tail noise subspaces in low-SNR RL regimes. MiniMax-M4 is the first report to keep Muon in 3T FP4 RL and MOPD while publishing a quantitative diagnosis of its behavior.

Tracking the teacher-student mean log-prob gap $\Delta_t^{(d)}$, the team saw that keeping pre-training's default momentum $\beta = 0.95$ triggered a sharp dive during the first 20 steps (down toward $-0.10$) and settled at a worse plateau around $-0.060$. Dropping momentum to $\beta = 0.80$ tamed early overshoot and lifted the steady-state plateau to $-0.048$; lowering further to $\beta = 0.50$ added no extra gain.

![Evolution of teacher-student log-probability gap during MOPD across Muon momentum values (adapted from Technical Report Figure 18)](./assets/m4-rl-03-muon-beta-mopd.webp)

The paper decomposes each stochastic gradient into three parts to isolate the cause (Eq. 35):

$$
g_s = \mu_s^{\mathrm{signal}} + \mu_s^{\mathrm{bias}} + \xi_s
$$

where $\mu_s^{\mathrm{signal}}$ is the policy-dependent learning signal, $\mu_s^{\mathrm{bias}}$ is a weak systematic kernel or engineering bias, and $\xi_s$ is zero-mean sampling noise. Because Newton-Schulz pins each step's spectral norm near 1, high momentum $\beta = 0.95$ triggers two compounding failures:

1. **Over-smoothing noise amplifies weak bias and stretches random-walk displacement**: On neutral layers lacking strong task gradients (such as some routers or inactive experts), $\beta = 0.95$ averages down isotropic noise $\xi_s$ so strongly that spectral normalization amplifies the tiny persistent bias $\mu_s^{\mathrm{bias}}$ into coherent parameter drift. High temporal autocorrelation also keeps consecutive noise directions from canceling. Lowering $\beta$ from 0.95 to 0.80 gives a theoretical 100-step pure-noise displacement ratio of $0.466\times$ — closely matching M4's measured **$0.464\times$** across all 64 router layers.
2. **Irreversible overshoot under semi-async distribution shift**: In offline SFT, the data distribution stays fixed, so overshooting an optimum meets an immediate restoring gradient on the next batch. In online MOPD, momentum inertia plus semi-async staleness can push the student into degraded output regions where teachers only score those degraded prefixes, offering weak restoring force back to clean trajectories.

Why is $\beta = 0.80$ right at the knee, with no further benefit at $0.50$? Look at Muon's **Nesterov lookahead** (Eq. 36). With first-order momentum $m_s = \beta m_{s-1} + (1 - \beta) g_s$, the orthogonalized lookahead matrix is:

$$
u_s = (1 - \beta) g_s + \beta m_s = (1 - \beta^2) g_s + \beta^2 m_{s-1}
$$

The linear weight on the current gradient $g_s$ is $1 - \beta^2$, not standard momentum's $1 - \beta$. Under stationary i.i.d. noise where $\operatorname{Var}(m_{s-1}) = \frac{1-\beta}{1+\beta}\sigma^2$, the current step's variance share in $u_s$ is:

$$
\text{VarShare}_{\mathrm{cur}}(\beta)
= \frac{(1 - \beta^2)^2}{(1 - \beta^2)^2 + \beta^4 \frac{1 - \beta}{1 + \beta}}
$$

Plugging in the three values and verifying 100-step zero-init pure-noise displacement with the script below:

| Muon Momentum $\beta$ | Current Linear Weight $1 - \beta^2$ | Current Variance Share | 100-Step Zero-Init Pure-Noise Displacement (Ratio vs. $\beta=0.95$) | Measured MOPD Steady Logprob Gap |
| :---: | :---: | :---: | :---: | :---: |
| **`0.95`** | `9.75%` | `31.28%` | `50.043` (`1.000×`) | `-0.060` (dips to `-0.10` in first 20 steps) |
| **`0.80`** | `36.00%` | **`74.01%`** | **`23.313` (`0.466×`; measured 64-layer routers: `0.464×`)** | **`-0.048`** |
| **`0.50`** | `75.00%` | `96.43%` | `13.035` (`0.260×`) | `-0.048` (no further plateau gain) |

At $\beta = 0.80$, Nesterov lookahead already assigns 74.0% of variance energy to the current gradient, cutting excessive inertia and cumulative drift while keeping basic smoothing; dropping to $\beta = 0.50$ nears zero momentum and raises the ceiling no further.

<details>
<summary>Expand script verifying Muon Nesterov variance share and 100-step pure-noise displacement</summary>

```python title="verify_muon_nesterov_mopd.py"
import numpy as np


def analyze_muon_nesterov(beta: float, steps: int = 100) -> tuple[float, float, float]:
    """Compute current-step weight, variance share, and T-step zero-init pure-noise displacement under Muon Nesterov."""
    linear_w = 1.0 - beta**2
    var_cur = linear_w**2
    var_hist = (beta**4) * (1.0 - beta) / (1.0 + beta)
    var_share = var_cur / (var_cur + var_hist)

    # Exact finite-step weight matrix W[s, k] starting from m_0 = 0 (s = 1..steps, k = 1..s)
    # m_s = (1 - beta) * sum_{k=1}^s beta^{s-k} g_k
    # u_s = (1 - beta) g_s + beta m_s = (1 - beta^2) g_s + beta*(1 - beta) sum_{k=1}^{s-1} beta^{s-k} g_k
    W = np.zeros((steps, steps), dtype=np.float64)
    for s in range(steps):
        W[s, s] = 1.0 - beta**2
        for k in range(s):
            W[s, k] = (beta ** (s - k + 1)) * (1.0 - beta)

    # Normalize each step direction u_s / ||u_s||; in high dims, expected cosine between steps approximates row inner product
    row_norms = np.linalg.norm(W, axis=1, keepdims=True)
    U = W / row_norms
    corr = U @ U.T
    rms_disp = float(np.sqrt(np.sum(corr)))
    return linear_w, var_share, rms_disp


if __name__ == "__main__":
    results = {b: analyze_muon_nesterov(b, steps=100) for b in (0.95, 0.80, 0.50)}
    base_disp = results[0.95][2]
    for b, (lw, vs, disp) in results.items():
        print(
            f"beta={b:.2f} | linear_w={lw*100:5.2f}% | var_share={vs*100:5.2f}% "
            f"| 100-step RMS={disp:6.3f} ({disp/base_disp:.3f}x)"
        )
```

</details>

Viewing Section 2.2's FP4 dead zone, Section 2.3's AdamW $\varepsilon$, and this section's Muon $\beta$ together reveals the full numerical-stability triad: targeting routed experts, LM Head/Norm, and 2D backbone matrices respectively, all rooted in carrying pre-training defaults blindly into an online policy feedback loop.

![Three low-level numerical instability mechanisms and targeted fixes in 3T FP4 online RL and MOPD](./assets/m4-rl-04-optimizer-numerics-triad.svg)

### 3.3 Staged Horizon Expansion: Why Full-Length Distillation From Step 0 Is Both Slower and Worse

M4's long-horizon experts routinely run at 192K or 512K context. Intuitively, distillation should match teachers over full trajectories from the start. Empirically, the opposite happens: **running full-length MOPD from step 0 burns more than 2.5× the compute yet still finishes below the domain expert**.

The culprit is **context drift** unique to long-horizon online distillation:

1. Early in training, the student makes small action mistakes in the opening turns.
2. Environment feedback compounds those errors turn by turn until the second half of the trajectory drifts out-of-distribution (OOD) relative to the frozen teacher.
3. On OOD tails, the teacher's log-probs carry **systematic contextual bias**, not zero-mean noise.
4. Under token-level averaging, hundreds of thousands of drifted tail tokens drown out clean gradients on the opening prefix, trapping the student on a low plateau.

M4 replaces this with **Staged Horizon Expansion**:

- **Prefix stage**: Truncate both student rollouts and teacher scoring to a short prefix (e.g., 32K). Student states stay close to the teacher's distribution so teacher log-probs remain well-calibrated, while skipping heavy-tail decoding and ultra-long prefills yields far more optimizer updates per GPU-hour.
- **On-demand expansion**: Once the prefix stage converges, evaluate each domain individually and expand to 64K or 128K+ only where late-stage verification or closing actions matter. Because the student already tracks the teacher closely over the opening prefix, extended tails stay near the teacher's support and converge in very few steps.

![Compute-vs-score comparison of Staged Horizon Expansion vs. full-length MOPD from step 0 across three benchmarks (adapted from Technical Report Figure 19)](./assets/m4-rl-05-staged-horizon-mopd.webp)

The numbers are stark (above). On DeepSWE v1.1, ProgramBench, and AutomationBench, the prefix stage closes **over 80%** of the gap using just **10%–15%** of the full-length compute budget. After expansion, the student matches or slightly exceeds individual experts in under **40%** of full-length compute — whereas full-length training from step 0 still trails the expert line on DeepSWE v1.1 and ProgramBench after burning **>2.5×** compute.

### 3.4 Expert Mixing Ratios and Adaptive Multi-Stage Workflows

Multi-teacher mixing hides a subtle accounting trap: **prompt sampling weights do not equal actual gradient shares**. Environment outages, scoring timeouts, sequence truncation, filtering, and vast trajectory-length disparities skew each domain's true share under token-level aggregation.

Rather than running one static mix from start to finish, M4 orchestrates MOPD as an adaptive multi-stage workflow:

- At the start of each stage, entry weights are set from four signals: in-domain expert gain, OOD expert generalization, expert token efficiency, and the gradient budget required for the student to absorb that expert — allocating more tokens to high-value, hard-to-absorb experts and capping easy-to-transfer ones.
- During a stage, continuous monitoring of benchmark scores, per-domain and per-tier logprob gaps, trajectory retention rates, and effective training token shares triggers stage transitions, reweighting, and horizon expansion.
- Because teachers perform forward scoring only, newly upgraded domain experts drop directly into the next stage without restarting distillation.

---

## 4. MSynth and Mill: Turning Anti-Reward-Hacking Into an Automated Pipeline

In mature RL pipelines, progress rarely stalls on loss functions — it stalls on the **supply rate of high-SNR verifiable tasks**. If verifiers leak or misfire, extra compute simply trains better reward hackers. M4 uses **MSynth** and **Mill** to automate both task construction and verifier auditing without a human bottleneck.

### 4.1 Standardized Harbor Triples and '1 Backbone + 3 Targeted Channels'

MSynth encapsulates tasks across Coding, Cowork, Computer Use, and Cybersecurity into standard **Harbor-format** triples `(Query, World, Verifier)`:

- **Query**: Natural-language user goal without leaking implementation details.
- **World**: Isolated, reproducible execution environment (container image, workspace snapshot, multi-OS virtual desktop, or multi-service cyber range).
- **Verifier**: Executable assertions, test suites, or fine-grained rubrics strictly hidden from the policy during rollout.

For task sourcing, MSynth combines one broad backbone with three gap-targeted channels:

| Pipeline Channel | Data Source | Key Processing & Anti-Leak Controls | Bottleneck Solved |
| :--- | :--- | :--- | :--- |
| **Standard Backbone Pipeline** | Polyglot GitHub repos & merged-PR data lake | Randomizes workspace paths against directory overfitting; multi-sandbox reruns drop flaky tests and split deterministic F2P / M2P / P2P; strips future Git history & grades in dual isolated containers | High-volume supply of runnable baseline tasks |
| **Targeted Channel 1: Weakness Synthesis** | Weak categories & low-frequency languages surfaced in evals | Queries the data lake by task profile for sparse PRs (multi-file refactors, perf optimizations, code migrations) | Fills long-tail capability gaps missing from natural PR distributions |
| **Targeted Channel 2: Live Failure Mining** | Anonymized production traces (no container snapshots) | Abstracts into text failure seeds → matches trigger conditions in public repos → builds tasks with traps → **target-model trigger calibration** (drops tasks if current policy fails to reproduce the error, avoiding artificial difficulty inflation) | Converts real black-box harness failures into verifiable RL tasks |
| **Targeted Channel 3: Workspace Snapshot Replay** | Authorized internal dev feedback snapshots | Restores initial snapshot straight into a container image, scrubs sensitive/leaking artifacts, rebuilds behavioral & regression tests | Preserves local dependency trees and build environments logs cannot reconstruct |

The team states one firm empirical rule: **never run RL on narrow targeted batches alone**. Narrow batches induce distribution shift and regress general coding skill. Every targeted task cleared by Mill must be mixed back into the standard backbone pool.

### 4.2 The Mill Four-Stage Refinement Loop: Driving Down Both FN and FP via Information Isolation

Upstream candidate Harbor tasks still carry two residual errors: **false negatives (FN)** where valid solutions fail due to ambiguous specs or brittle assertions, and **false positives (FP)** where wrong or shortcut solutions pass due to weak tests, leaked Git history, or test tampering.

Every candidate passes through **Mill**'s four-stage refinement loop before entering RL. Mill pins the upstream problem statement (`instruction.md`) and base image (`environment/`) as immutable anchors, allowing edits only to verifiers (`tests/`) and proof artifacts (`traps/`, `alternatives/`), with controlled `solution/` fixes permitted only when the reference patch violates the spec.

![Architecture of Mill's four-stage context-isolated automated task refinement loop (adapted from Technical Report Figure 15)](./assets/m4-rl-06-mill-refinement-loop.webp)

Mill's core idea is not stacking extra agents — it is **strictly severing information sharing among Author, Solver, and Reviewer**:

1. **Stage 1 · Requirement-Driven Authoring (Author)**: The Author starts blind — reading only the problem statement and base repo to extract explicit/implicit requirements and write independent alternative solutions (`alternatives`). Only afterward does it open the original tests and reference patch to refine behavioral tests, restore unaffected regression tests, and craft single-requirement violation traps (`traps`) for every key requirement.
2. **Stage 2 · Mechanical Verification Gate (Deterministic, No Agent)**: The Harbor Oracle runs four hard checks: reference solution passes twice (`= 1`), no-op fails (`= 0`), every trap fails (`= 0`, suppressing FP), and every alternative passes (`= 1`, suppressing FN). Any mismatch bounces straight back to the Author for live repair.
3. **Stage 3 · Blind Rollout Audit (Solver × N + Reviewer)**: Multiple Solvers attempt the task without seeing the verifier. An independent Reviewer audits each replay **without seeing `traps`, `alternatives`, or the Author's report**, checking against a defect/cheat checklist (future Git history, leftover build artifacts, outbound network access, test tampering) to classify each attempt as `correct`, `FN`, or `FP`.
4. **Stage 4 · Rule-Based Controller (Deterministic, No Agent)**: A finite-round state machine routes outcomes: `clean` enters the pool, `usable` is kept as fallback while retrying, `disputed` spawns a fresh Author sandbox with audit notes, and `unsolvable` is rejected. Persistently unsolved tasks are filtered out before training.

**Engineering note**: Mill directly fixes the bias where a single agent writing tests overfits the reference patch (driving up FN when Author sees the reference first) or shares blind spots across authoring and review (driving up FP when Reviewer sees Author's notes). Even small teams without 10K GPUs can lift "blind alternative first + deterministic trap/alternative gate" straight into their own data-cleaning pipelines to cut verifier noise immediately.

Mill's boundary is equally clear: **the mechanical gate depends on objective executable exit codes**. Traps and alternatives grade deterministically in Coding, Kernels, and Cybersecurity. In financial reports, frontend design, or open-ended office deliverables relying on rubrics and Judge Models, Reviewer and policy share blind spots from the same model family, narrowing the automated anti-cheating ceiling.

---

## 5. Forge V2.0 and AFlow: RL Infrastructure for 3T / 1M / 10K-GPU Scale

2.74T parameters, 1M context, 40+ external harnesses, and 40+ concurrent scoring teachers far outstrip conventional synchronous RL frameworks. MiniMax refactored Forge V1.0 into **Forge V2.0** (cluster scheduling and train/infer engine) and **AFlow** (zero-invasion agent execution layer).

### 5.1 Overall Topology, EPD Disaggregation, and Single-Iteration Timeline

Forge V2.0 keeps Rollout and Trainer **colocated** on the same accelerator pool to avoid idle compute under static split pools, while executing full **EPD (Encode–Prefill–Decode)** disaggregation inside rollout:

- **Encoder Nodes**: Dedicated vision-encoder pool shared between inference and training.
- **Prefill / Regular Decode Nodes**: Support online in-place P/D role hot-swapping.
- **Fast MegaEngine Nodes**: Low-latency decode fast lane reserved for heavy-tail long trajectories.
- **Expert Nodes (OPD only)**: Managed by Expert Scheduler to time-share frozen teachers via on-demand weight swapping.
- **Unified storage & standby plane**: Checkpoint Service manages a distributed DRAM/SSD Storage Pool (vision features, global prefix KV cache, weights, trainer state) plus a preemptible Standby Node Pool.

![Overall architecture of Forge V2.0 and AFlow 10K-GPU post-training infrastructure (adapted from Technical Report Figure 20)](./assets/m4-rl-07-forge-architecture.webp)

Tracing one RL / OPD iteration shows how the roles interlock:

![Node role transitions and semi-async overlap timeline during a single RL and OPD iteration (adapted from Technical Report Figure 21)](./assets/m4-rl-08-iteration-timeline.webp)

1. **Full reprefill start**: Each weight sync invalidates prior KV caches; all rollout nodes switch to Prefill to reprefill accumulated context of in-flight trajectories at full speed.
2. **Steady-state generation & fast-lane routing**: Once reprefill finishes, the scheduler dynamically adjusts the P/D ratio via load forecasts and routes predicted long-tail sessions early onto Fast MegaEngine.
3. **Semi-async training & tail draining**: Once the sliding window fills a training batch, the main pool flips immediately into Trainer mode. Pure RL keeps a small slice of nodes running Fast MegaEngine to drain long tails; OPD moves all student nodes to training and migrates residual tails to lightly loaded Expert Nodes running Fast MegaEngine.
4. **Weight sync (WS)**: After the optimizer step, Checkpoint Service broadcasts new weights and the pool flips back to Prefill for the next round.

### 5.2 Predictive Scheduling and Semi-Async Fast Lanes: Treating RL as a Globally Controlled System

Conventional online serving scales P/D **reactively** after queues build up, because open-world servers cannot predict external arrivals.

Forge V2.0 exploits a structural property of RL: **RL rollout is a globally controlled system**. The framework governs total concurrency and knows every session's turn index, running tool, and accumulated context. As soon as a tool returns, a session either hits Prefill immediately or exits.

![Predictive co-scheduling across AFlow's Global Session Table, Unified Trajectory Predictor, and Forge RL Scheduler (adapted from Technical Report Figure 22)](./assets/m4-rl-09-predictive-scheduling.webp)

AFlow and Forge leverage this for lookahead scheduling:

- **State tracking & forecasting (AFlow)**: A Global Session Table tracks every external harness and sandbox live; a Unified Trajectory Predictor forecasts each tool call's remaining latency, return token count, and subsequent turns/tokens, reporting every **5 seconds** in production.
- **Lookahead cost solver (Forge)**: Combining online P/D performance tables, HBM KV capacity caps, and P/D switching cost, the RL Scheduler solves for the optimal P/D mix over an upcoming horizon — letting queues absorb brief spikes while **preemptively switching roles** ahead of sustained surges.
- **5–10s in-place P/D hot-swap**: At startup, both Prefill and Decode execution graphs and states are pre-captured in reserved virtual address space. Switching maps physical memory only for the active role with near-zero overhead beyond weight movement/resharding, letting in-flight requests resume seamlessly with prefixes intact.

Predictive scheduling boosts effective rollout throughput by **51%** over static P/D splits and **13%** over reactive switching.

For extreme long-tail trajectories, Forge pairs **Windowed-FIFO with the Fast MegaEngine semi-async fast lane**:

- **Why carving out a small fast lane does not slow training**: Global RL batch size is fixed by algorithmic constraints. Scaling trainer nodes linearly increases pipeline bubbles and communication overhead with diminishing returns, so holding back a thin slice of nodes to drain tails has negligible impact on training step time.
- **Fast MegaEngine kernel design (Technical Report §3.3.5)**: Built for low-latency small-batch decode at TP=8, each layer runs two persistent megakernels (Attention side + MoE side) — 136 kernels across 68 layers chained via early-dependency launch with zero collective-library calls and zero host sync. TP All-Reduce splits into Reduce-Scatter + All-Gather using direct peer-mapped memory writes of 16-byte epoch-tagged records. Meanwhile, **Rank 0 runs MSA2's 2-layer lookahead Indexer** during layer $n$ to pre-select layer $n+1$'s top-128 block IDs and push them to worker ranks for KV prefetching.
- **Measured gains**: Paired with DSpark speculative decoding (acceptance length 5), Fast MegaEngine exceeds **835 tok/s** single-request decode and reaches **4,550 tok/s** aggregate at 32 concurrency. On long-horizon agent workloads, tail rollout latency drops **~60%**, end-to-end rollout speeds up **1.2×–1.3×**, and without sacrificing throughput, **P90 staleness falls 37% and P99 staleness falls 68%**.

### 5.3 Checkpoint Service and Delta-Based Expert Hot-Swapping

A single MOPD run can score against 40+ domain experts simultaneously. Because domain traffic is skewed, dedicating instances per expert wastes vast GPU capacity — yet time-sharing instances via shared-filesystem reloads takes 100+ seconds per 3T model, wiping out reuse gains.

Forge's **Checkpoint Service** unifies multi-tier storage (shared filesystem / host DRAM / accelerator HBM) with cross-framework weight conversion and resharding, enabling two capabilities:

1. **Delta-based expert hot-swapping**: Because all domain experts fine-tune from the same base SFT checkpoint, their parameter deltas are highly sparse. Precomputed, compressed deltas live in the distributed memory pool at just **1%–10%** of full checkpoint size. On a swap, target instances pull the compressed delta over RDMA and decompress-and-apply it directly on-accelerator, shrinking 3T expert swaps to **under 10 seconds**.
2. **Dual-mode expert scheduling (Normal vs. Blocking)**: Normally, Expert Scheduler swaps only when a queued expert's backlog substantially exceeds the resident expert's, amortizing swap latency. Whenever an unscored trajectory at the head of Windowed-FIFO blocks the next training batch, the scheduler switches to **Blocking Mode**, preempting an instance to load the blocking expert immediately and unblock the training window.

![Normal max-queue scheduling vs. Windowed-FIFO blocking preemption for Delta-based expert hot-swapping in MOPD (adapted from Technical Report Figure 24)](./assets/m4-rl-10-delta-expert-hotswap.webp)

### 5.4 Bitwise Train-Inference Alignment and Four Bidirectional Co-Optimizations

#### Route Comparison: Bitwise Train-Inference Alignment (Systems-First) vs. Gradient Debiasing (Algorithm-First)

Forge V2.0 runs bitwise-identical training and rollout forward passes as its production default via two steps:

1. **Enforce batch invariance**: Eliminate reduction-order variance across batch sizes, tilings, and parallel splits (e.g., `split-k=1` GEMMs and fixed-tree TP All-Reduce).
2. **Align module by module while protecting inference first**: Since rollouts dominate RL wall time, heavy inference ops like MoE keep the inference `MegaMoE` kernel and invoke it directly in training; lightweight ops like `RMSNorm` mirror the training implementation on the inference side, with custom fused glue kernels amortizing layout conversions.

Even with Fast MegaEngine and Tree-MSA active, production bitwise alignment keeps high efficiency:

| Stage | Aligned / Unaligned Efficiency | Engineering Meaning |
| :--- | :---: | :--- |
| **Training** | `87.50%` | Absorbs most of the cost (inference kernels & deterministic reductions) |
| **Rollout** | `97.25%` | Nearly lossless, protecting the wall-time bottleneck |
| **End-to-End** | **`95.64%`** | Trades 4.36% E2E throughput for zero TIM numerical drift |

Comparing this with [SIS](#/post/selective-importance-sampling-off-policy-rl) and [Score Centering](#/post/score-centering-off-policy-rl-gradient) illustrates the community's two engineering paths for managing off-policy gaps:

![Comparison of two engineering strategies for train-inference mismatch and async off-policy gap: Forge V2.0 systems-first elimination vs. verl algorithm-first mitigation](./assets/m4-rl-11-offpolicy-alignment-comparison.svg)

**Engineering assessment**: Bitwise alignment is not optimal for every team. Keeping E2E overhead at 4.36% works because MiniMax owns the M4 architecture, custom inference kernels, and training stack end to end. On fast-moving open-source vLLM/SGLang + verl platforms spanning multiple models, maintaining full-operator bitwise identity carries steep ongoing engineering cost. A more pragmatic path for most teams is **aligning the two highest-drift, lowest-effort components first (MoE Router / Indexer top-k logic and quantization layout) while letting Score Centering or SIS absorb residual numerical gaps and async staleness in the loss**.

#### Four Bidirectional Train-Inference Co-Optimizations

Beyond numerical alignment, Forge V2.0 feeds structured rollout metadata forward into training and feeds updated training state back into the next rollout:

**1. Tree-MSA: Prefix-Shared Tree Training and Main-Path-First Packing**

When multi-turn agents compact context, rewrite history, or spawn sub-agents, calls within one trajectory share long prefixes. Expanding each call into an independent linear sample wastes compute redoing shared prefixes.

Tree-MSA merges same-trajectory calls along MSA2's 16-token KV-block boundaries into a prefix tree, using a tree attention mask so every branch attends only to its own ancestors, then remaps positions after the forward pass to compute per-call losses — strictly mathematically equivalent to independent samples.

When a full tree exceeds single-row capacity $M$, Tree-MSA applies **Main-Path-First (Heavy-Path-First) packing**: keeping the longest evolving trunk and its deep branches on the primary row while offloading shallow near-root branches to secondary rows. Compared with arrival-order packing, this sharply cuts deep-prefix duplication and leaves contiguous slack on secondary rows. The MSA2 Indexer obeys the same tree mask, and Context Parallelism balances load by each query's visible ancestor area rather than raw token index. On AutomationBench, Tree-MSA matches reward curves identically while speeding up late training steps by **1.77×**.

![Tree-MSA prefix-shared tree training and capacity-aware main-path-first packing (adapted from Technical Report Figure 25)](./assets/m4-rl-12-tree-msa-packing.webp)

**2. Rollout-Driven EPLB: Balancing Both Training and Inference From Just-Sampled Routing**

Pre-training Expert Parallelism Load Balancing (EPLB) extrapolates from past steps. In RL, per-token expert routing counts logged during step $n-1$ rollouts represent the **exact load** of the upcoming step $n-1$ training batch and a strong prior for step $n$'s rollout hotspots.

Forge exploits this with three-tier coordinated load balancing:

- **Cross-node Expert Shuffle on trainer (per mini-batch)**: Before training starts, hot experts on overloaded nodes swap across nodes with cold experts (migrating weights and optimizer states together) and stay fixed through the step.
- **Intra-node Expert Duplication on trainer (per-layer scratch buffer)**: Local single-layer hotspots stream-copy hot expert weights over high-bandwidth intra-node links into a **layer-reused scratch buffer** on peer GPUs; the buffer is reclaimed by the next layer immediately, adding no permanent parameter or optimizer memory.
- **Rollout EPLB on inference (per-step resident replicas)**: With no optimizer states on the inference side, weight sync into step $n$ directly re-lays out cross-node experts and redundant replicas using step $n-1$ routing statistics.

Compared with no-EPLB baselines, this three-tier design improves training efficiency by **~15%**, decode throughput by **18%**, and small-EP prefill throughput by **6%**.

![Three-tier Rollout-Driven EPLB combining cross-node Expert Shuffle, intra-node temporary duplication, and inference-side resident replicas (adapted from Technical Report Figure 26)](./assets/m4-rl-13-rollout-driven-eplb.webp)

**3. DSpark Online Co-Training and Rollout Anchor Replay (RAR)**

M4 accelerates rollout decoding with a 5-layer dense [DSpark](#/post/dspark-block-diffusion-vs-mtp-speculative-decoding) draft model whose gradients never flow back into the backbone. Freezing DSpark during Coding RL lets policy drift pull expected acceptance length (EAL, including bonus token) down from **4.42** (first 10 steps) to **4.23** (last 10 steps) — a ~0.2 drop.

Simply turning on per-step joint DSpark training with uniform anchor sampling produced an EAL curve almost identical to the frozen baseline. Inspecting the data revealed why: **speculative drafts fail most often at high-entropy positions of the target policy, and every rejection immediately becomes the starting anchor of the next draft block**. Real rollout anchors skew heavily toward high-entropy hard positions rather than uniformly across the sequence, so uniform sampling wasted supervision on already-easy low-entropy tokens.

The fix is **Rollout Anchor Replay (RAR)**: log real speculative anchor offsets during rollout and supervise DSpark exclusively at those anchors during training. Under the same anchor budget, RAR stabilizes EAL at **4.4–4.6** throughout RL, arresting speculative decay.

![Comparison of DSpark expected acceptance length during Coding RL across frozen draft, joint training without RAR, and joint training with RAR (adapted from Technical Report Figure 27)](./assets/m4-rl-14-dspark-rar.webp)

**4. Shared Vision Encoder: Eliminating Redundant Visual Compute in Multimodal RL**

When the ViT and projector stay frozen during RL and image preprocessing is bitwise-aligned, rollout and training produce identical visual features. Forge moves the vision encoder into a shared node pool: ViT embeddings computed during rollout are written to the global Storage Pool and reused by multi-turn prefills and trainers alike. On cache misses, the trainer treats the shared encoder pool as a remote pipeline stage ahead of Stage 0, encoding micro-batches asynchronously and streaming embeddings over RDMA. Removing raw image tensors and ViT activations from training HBM eliminates heterogeneous pipeline imbalance and improves multimodal RL end-to-end throughput by **4.6%** on average (5%–10% on vision-heavy workloads).

### 5.5 Tiered Online Fault Tolerance and Zero-Invasion AFlow Integration

Fault tolerance at 10K-GPU RL scale is harder than pre-training: weights mutate every step and cannot pause for synchronous checkpoints, while multi-turn sandboxes have already run for tens of minutes and cannot be discarded on a single process crash. Forge builds four layers around minimizing lost work, cutting recovery time, and eliminating idle spares:

1. **Per-iteration async snapshots**: Model and optimizer states persist asynchronously right after each step in parallel with weight sync and rollout, capping lost progress to **1 iteration**. Once flushed, host RAM copies release immediately to serve rollouts as an **L3 KV Cache pool**.
2. **HBM-resident handle warm recovery (~7s in-place restart)**: After each weight sync, the inference engine passes physical HBM weight handles by reference (zero copy) to a lightweight local daemon. If an inference process crashes and restarts, it reclaims the handles and resumes serving in **~7 seconds**; cross-node rebuilds pull from Checkpoint Service's memory plane in under 1 minute end-to-end (including fault detection). Sandboxes stay connected across failover, and in-flight requests resume with existing prefixes intact.
3. **Tiered fault dispatch**: Hardware health probes distinguish transient software crashes from full-node hardware faults (uncorrectable ECC, NIC failures) — restarting transient faults in place and isolating bad hardware with live standby swaps without restarting the job.
4. **Preemptible standby pool**: In steady state, standby nodes run as low-priority rollout workers and lend their DRAM/SSD to the global Storage Pool. On preemption or node failure, they drain in-flight requests cleanly and pull live state in seconds — giving online HA with zero idle reserve GPUs.

On orchestration, **AFlow** connects Claude Code, Codex, OpenCode, MiniMax Code, and 40+ external black-box harness-task combinations across millions of sandboxes with **zero code changes** via an OpenAI/Anthropic-compatible Inference Gateway. The gateway transparently injects sampling budgets and trajectory IDs, splits mixed harness requests into main turns, compaction calls, and auxiliary summaries, and masks auxiliary calls from policy gradients so training matches production protocol exactly.

---

## 6. Postmortem and Migration Assessment: What Transfers Directly and What Has a Scale Threshold

### 6.1 Empirical Evaluation: Open-Weight Lead and Candid Gaps

Technical Report §6.5 and §7 give an honest read on where M4's post-training stands:

- **Top-tier open-weight results**: Across 30 benchmarks, MiniMax-M4 takes the open-weight lead on 27 — covering Agentic Coding (FrontierCode-AA 2.0 `33.0`, SWE-Marathon v1.2 `44.0`, ProgramBench `40.0`), Research & Systems Engineering (FrontierCS 2 `46.6`, Posttrain Bench v1.2 `38.2`, RSI-Infra Bench `22.5`), desktop agents (OSWorld v2.1 `80.0`), circuit engineering (Razavi-Bench `94.3`), and all 7 finance benchmarks (Finance Agent v2 `66.7`, Frontier Finance `64.1`, YC-Bench `USD 2.9M`).
- **Remaining gap to top closed models**: On complex long-horizon software engineering, M4 still trails leading proprietary models — e.g., SWE-Marathon v1.2 (`44.0` vs. Claude Fable 5.2 `73.3`), Frontier SWE-v2 (`38.8` vs. `69.9`), and FrontierCode-AA 2.0 (`33.0` vs. `48.8`).
- **Four author-acknowledged post-training gaps**: Reasoning tiers still misallocate effort on some tasks (e.g., 5.7× tokens for +7.4 pts in Finance); fine-grained constraint adherence on expert tasks remains uneven; produced deliverables occasionally diverge from the model's self-report; and proactive exploration planning in complex environments still needs work.

### 6.2 Technology Transfer Matrix Across Cluster Scales

Reading frontier reports well means separating *universal algorithmic and data principles* from *10K-GPU / 3T-parameter hardware optimizations*. Ranked by engineering ROI, M4's techniques fall into three tiers:

| Adoption Tier | Technique / Module | Core Payoff & Rationale | Target Cluster & Team Scale |
| :--- | :--- | :--- | :--- |
| **Tier 1: Adopt Immediately**<br>(low effort, direct ROI) | **1. Joint thought + turn penalty + subgroup lower-quantile baseline + order-preserving $C_{\max}$** | Shuts down "short-thought, many-turn" hacking, avoids tail saturation, cuts ~20% tokens while improving Pareto frontier | Any multi-turn agent RL (8+ GPUs) |
| | **2. AdamW $\varepsilon \approx 10^{-7}$ noise gate + Muon $\beta = 0.80$** | Suppresses unsampled vocab residual amplification and normalized momentum overshoot at near-zero cost | Any online RL or OPD using AdamW / Muon |
| | **3. Staged Horizon Expansion in MOPD (short prefix → on-demand expansion)** | Avoids early OOD tail bias, saves 60%+ compute with a higher ceiling than full-length from step 0 | Any long-context online distillation (OPD / MOPD) |
| | **4. Rollout Anchor Replay (RAR)** | Changes only anchor sampling distribution to stop speculative acceptance decay during RL | Any online RL pipeline using speculative decoding |
| | **5. Mill context isolation (blind alternatives first + deterministic trap gate)** | Sharply cuts FN/FP in synthetic test suites, preventing verifier noise from poisoning RL | Any team building coding / tool-use verifiable sets |
| | **6. AFlow-style API gateway decoupling black-box harnesses** | Zero-invasion multi-harness compatibility while isolating compaction/summary side calls | Any multi-harness agent RL team |
| **Tier 2: Adopt on Demand**<br>(moderate effort, once bottlenecked) | **7. Tree-MSA main-path-first prefix-tree packing** | Delivers 1.7×+ training-step speedups once compaction and branching redundancy dominate | 100-GPU+ long-context multi-turn agent RL |
| | **8. Rollout-Driven EPLB** | Reuses just-sampled routing stats for both training and next rollout (~15%–18% gains) | 100-GPU+ large MoE RL |
| | **9. Semi-bitwise alignment (Router/Indexer/quant layout + SC/SIS fallback)** | Avoids full custom-kernel maintenance while closing the primary TIM drift sources | Mid-to-large teams on verl + vLLM/SGLang |
| **Tier 3: Scale-Bound**<br>(positive ROI only at 10K-GPU / multi-expert scale) | **10. Virtual-address pre-captured 5–10s predictive P/D hot-swap** | Requires a large node pool to amortize switches plus accurate trajectory predictors | 1K–10K GPU multi-turn RL clusters |
| | **11. Checkpoint Service + 40-teacher Delta RDMA hot-swap** | Pays off only when concurrent teachers vastly exceed scoring instances at trillion-parameter scale | Trillion-parameter multi-expert MOPD clusters |
| | **12. Custom persistent megakernel Fast MegaEngine + dedicated Indexer rank** | Tightly bound to a single model architecture (MSA2 2-layer lookahead) with heavy kernel maintenance | Flagship in-house models with dedicated kernel teams |

### 6.3 Four Open Questions Worth Tracking

Stepping back from the whole stack, four unresolved questions will shape what comes next:

1. **Does MOPD naturally yield cross-expert composition?** Vertical experts excel in their individual tracks, yet each MOPD trajectory is scored by only one matching teacher. When real tasks chain "desktop GUI actions + low-level C++ debugging + financial reconciliation," does the merged model generalize through its shared backbone, or is a follow-up round of composite multi-domain RL required?
2. **What is the long-term friction of full bitwise alignment across heterogeneous hardware?** M4 trains and serves across both domestic accelerators (such as Ascend 950DT) and NVIDIA clusters. Every upgrade to collectives, GEMM tiling, or attention kernels requires end-to-end bitwise regression testing. Algorithm-side debiasing (Score Centering, SIS) trades some sample efficiency for flexibility across heterogeneous silicon and rapid architecture churn; where the multi-year TCO crossover lies remains an open empirical question.
3. **How do non-objective verifiers break past self-bootstrapping ceilings?** MSynth + Mill works solidly in Coding and Cybersecurity because single-requirement traps and alternatives have deterministic exit codes. In open research, frontend aesthetics, and financial diligence, verifiers lean on rubrics and Judge Models; once the policy catches up to or surpasses the Judge/Reviewer, preventing same-family blind spots from quietly inflating FP becomes the central synthesis problem.
4. **Does long-horizon FP4 online RL eventually need precision annealing?** High-precision master-weight init and sync-boundary SR solved early sub-grid stalling. Yet as RL compute scales further along Figure 2's right edge — where gradient SNR drops and step sizes shrink — whether 4-bit quantization grid noise sets a hard accuracy floor or requires switching back to FP8/BF16 for late fine-tuning remains untested in the report.

---

## References

1. MiniMax. **[MiniMax-M4: Scaling Model Intelligence Under Compute Constraints](https://arxiv.org/abs/2612.11484)**. arXiv:2612.11484 / [GitHub Technical Report](https://github.com/MiniMax-AI/MiniMax-M4/blob/main/docs/MiniMax_M4_Technical_Report.pdf), 2026. — Primary subject of this breakdown, covering Chapter 6 (MSynth/Mill, 28 domain experts, MOPD, Forge, evaluations) plus Chapters 2/3/5 background on MSA2, Muon, QAT, DSpark, and Fast MegaEngine.
2. MiniMax AI. **[Forge V2.0: Cluster-Scale Agentic RL Systems and Algorithms Behind MiniMax M4](https://huggingface.co/blog/MiniMaxAI/forge-v2)**. Hugging Face Blog / MiniMax Blog, 2026-12-04. — Supplements the report with the bitwise alignment efficiency table (95.64% E2E), AdamW $\varepsilon = 10^{-7}$ value, Fast MegaEngine throughput numbers, and AFlow production scale.
3. MiniMax. **[MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention](https://arxiv.org/abs/2506.13585)**. arXiv:2506.13585, 2025. — Original paper introducing the CISPO clipped importance sampling objective.
4. Aili Chen, Aonian Li, Baichuan Zhou, et al. **[The MiniMax-M2 Series: Mini Activations Unleashing Max Real-World Intelligence](https://arxiv.org/abs/2605.26494)**. arXiv:2605.26494, 2026. — Predecessor baseline covering Forge V1.0 native agent RL and early prefix-tree merging.
5. Wenhan Ma, Jianyu Wei, Liang Zhao, et al. **[MOPD: Multi-Teacher On-Policy Distillation for Capability Integration in LLM Post-Training](https://arxiv.org/abs/2606.30406)**. arXiv:2606.30406, 2026. — Core methodology paper for merging domain experts via multi-teacher on-policy distillation.
6. Jiaqi Wang, Wenhao Zhang, Weijie Shi, Yaliang Li, and James Cheng. **[TCOD: Exploring Temporal Curriculum in On-Policy Distillation for Multi-Turn Autonomous Agents](https://arxiv.org/abs/2604.24005)**. arXiv:2604.24005, 2026. — Related study on temporal/horizon curricula (staged horizon expansion) in multi-turn agent on-policy distillation.
7. Rishabh Agarwal, Nino Vieillard, Yongchao Zhou, et al. **[On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649)**. ICLR, 2024. — Foundational GKD / OPD paper addressing exposure bias through on-policy distillation.
8. DeepSeek-AI. **[DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://arxiv.org/abs/2609.19969)**. arXiv:2609.19969, 2026. — Directly referenced by M4 for exponential multi-tier reasoning budget penalties and DSpark gradient isolation.
9. Xin Cheng, Xingkai Yu, Chenze Shao, et al. **[DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation](https://arxiv.org/abs/2607.05147)**. arXiv:2607.05147, 2026. — 5-layer dense draft model used in M4 for accelerating long-tail rollouts and co-trained online with RAR.
10. Jingyuan Liu, Jianlin Su, Xingcheng Yao, et al. **[Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982)**. arXiv:2502.16982, 2025. — Engineering basis for scaling Muon's update RMS via $0.2\sqrt{\max(m, n)}$ in large LLMs.
11. Zhihong Shao, Peiyi Wang, Qihao Zhu, et al. **[DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)**. arXiv:2402.03300, 2024. — Original paper introducing Group Relative Policy Optimization (GRPO).
12. Harbor Framework Team. **[Harbor: A Framework for Evaluating and Optimizing Agents and Models in Container Environments](https://github.com/harbor-framework/harbor)**. GitHub, 2026. — Standardized `(Query, World, Verifier)` containerized agent task specification adopted by MSynth and Mill.
