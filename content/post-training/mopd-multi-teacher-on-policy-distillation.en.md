---
title: "From On-Policy Distillation (OPD) to Multi-Teacher MOPD: Core Methods, Delta OPD, and Distributed Systems"
subtitle: "From reverse-KL policy gradients, Delta OPD (OPD²), and ExOPD to multi-teacher consolidation and system topologies in MiMo-V2-Flash, GLM-5, DeepSeek-V4, Kimi K3, and MiniMax-M4"
keywords: ["MOPD", "On-Policy Distillation", "KL Divergence", "Async RL", "Train-Infer Consistency"]
summary: "A synthesis of mainstream on-policy distillation methods deployed in frontier LLM post-training: from standard reverse-KL policy gradients and Qwen3 strong-to-weak distillation to multi-teacher consolidation (MOPD) in MiMo-V2-Flash, GLM-5, DeepSeek-V4, Kimi K3, and MiniMax-M4, plus Delta OPD (OPD²), ExOPD, Hybrid OPD+RLVR, OPSD, and distributed scoring infrastructure."
sourceUpdated: "2026-12-16"
---

As LLM post-training moved into long chain-of-thought reasoning and multi-domain agents, optimizing math, software engineering, tool use, and general chat inside a single RL pool created severe cross-domain friction. Between 2025 and 2026, the field converged on a clear pattern: replacing high-exposure-bias offline SFT distillation with **On-Policy Distillation (OPD)**, and extending it at frontier scale into **Multi-Teacher On-Policy Distillation (MOPD)**—training domain-specific RL specialists in parallel, then consolidating them into one unified student via per-token reverse-KL supervision over the student's own rollouts.

At the same time, applying OPD to already-strong reasoning students and cross-family transfers exposed a key limitation of forcing the student to match the teacher's full distribution. That gap motivated incremental-signal variants led by **Delta OPD ($\text{OPD}^2$)** and **ExOPD**, alongside practical hybrids such as **Hybrid OPD + RLVR** and **On-Policy Self-Distillation (OPSD)**. Focusing strictly on methods adopted by frontier models or backed by clear engineering consensus, this article walks through standard single-teacher OPD, frontier multi-teacher MOPD, Delta OPD incremental transfer, hybrid and self-distillation variants, and distributed scoring infrastructure.

> [!NOTE] Division of Scope with Related Articles
> A separate deep dive, [MiniMax-M4 Post-Training and RL Architecture](#/post/minimax-m4-rl-mopd-forge), covers end-to-end engineering details for a single frontier model (28-specialist setup, CISPO, FP4 quantization dead zones, Muon $\beta = 0.80$, staged horizon expansion curves, and Forge V2.0 Delta-RDMA hot switching). Rather than repeating that case study, this article focuses on the **cross-lab OPD / MOPD method taxonomy, Delta OPD mathematics, and general distributed system design**, cross-referencing M4 and other asynchronous RL articles where relevant.

---

## 1. Standard Single-Teacher OPD: Reverse-KL Objective, Estimation Granularities, and Failure Conditions

### 1.1 Why Offline Distillation, Mixed RL, and Parameter Merging Hit Scaling Walls

Before OPD and MOPD became standard, post-training capability transfer and integration relied on offline supervised distillation (Off-Policy KD / SFT), multi-domain mixed RL (Mixed RL), or weight-space parameter merging. Each runs into distinct bottlenecks on long-horizon, multi-domain tasks:

| Approach | Data Source & Optimization | Core Bottleneck | Engineering Behavior |
| :--- | :--- | :--- | :--- |
| **Offline Distillation / SFT** | Teacher pre-generates static trajectories $y \sim \pi_E$; student minimizes cross-entropy / forward KL | **Exposure Bias**: student trains only on teacher prefixes and never sees recovery from its own mistakes; forward KL spreads mass across modes | One step off-distribution compounds at inference; tends to erode general instruction following and prior skills |
| **Multi-Domain Mixed RL** | Prompts from all domains share one RL rollout/update pool | **Cross-domain gradient interference + system lockstep**: reward scales, sparsity, and sandbox latencies vary wildly across domains; slow tasks stall the pool | Seesaw regressions across math, code, and writing; a single flaky domain sandbox degrades the entire run |
| **Parameter Merging** | Specialists trained independently, then combined via linear averaging or task arithmetic in weight space | RL pushes specialists outside a shared linearly connected basin; linear combinations disrupt internal representations and MoE routing coordination | Heavily sensitive to merge weights and benchmarks; fragile stability |
| **On-Policy Distillation (OPD / MOPD)** | Student generates its own rollouts $y \sim \pi_{\mathrm{roll}}$; frozen teachers provide per-token reverse-KL supervision on student-visited states | Delivers **dense token-level signal** on the student's actual state distribution while decoupling domain sandboxes and reward scales | Combines low-forgetting on-policy dynamics with high sample efficiency and minimal multi-domain merge loss |

In `arXiv:2606.30406`, Xiaomi's LLM-Core team ran a controlled comparison of all four routes on `Qwen3-30B-A3B`: MOPD achieved a normalized composite score of `0.937`, with math, code, and instruction following all tightly grouped within `[0.91, 0.95]` (spread of only `0.044`). By comparison, Mix-RL scored `0.882`, Task Arithmetic reached `0.857` (recovering only `73%` in math), linear weight averaging collapsed to `0.328`, while Cascade RL (`0.57–0.98`) and Off-Policy SFT (`0.65–1.01`) exhibited severe cross-domain imbalance.

### 1.2 From GKD to Token-Level Reverse-KL Advantage: The Standard Single-Teacher OPD Recipe

Given prompt $x$ and prefix $h_t = (x, y_{<t})$ at step $t$, let the student and frozen teacher conditional distributions over vocabulary $\mathcal{V}$ be $p_t(v) = \pi_\theta(v \mid h_t)$ and $q_t(v) = \pi_E(v \mid h_t)$.

**GKD (Generalized Knowledge Distillation, `arXiv:2306.13649`, Google DeepMind, ICLR 2024)** established the modern online distillation framework—aligning student distributions on self-generated rollouts—and unified three divergence choices:

- **Forward KL ($D_{\mathrm{KL}}(q_t \| p_t)$)**: Weighted by the teacher, hence mass-covering; when student capacity is limited, it wastes probability mass in low-density valleys between teacher modes.
- **Reverse KL ($D_{\mathrm{KL}}(p_t \| q_t)$)**: Weighted by the student, hence mode-seeking; the student locks onto high-probability teacher modes and suppresses unsupported tokens, producing cleaner generations and making it the dominant choice in post-training.
- **Generalized Jensen-Shannon Divergence (Generalized JSD)**: Interpolates between forward and reverse KL via $\beta \in (0, 1)$, useful when teacher-student capacity gaps are large.

In post-training, reverse KL's engineering appeal comes not only from mode-seeking behavior, but from its **exact mathematical equivalence to a policy gradient**. Differentiating single-step reverse KL with respect to student parameters $\theta$:

$$
\begin{aligned}
\nabla_\theta D_{\mathrm{KL}}\!\left(p_t \,\|\, q_t\right)
&= \nabla_\theta \sum_{v \in \mathcal{V}} p_t(v) \Big(\log p_t(v) - \log q_t(v)\Big) \\
&= \sum_{v \in \mathcal{V}} \nabla_\theta p_t(v) \Big(\log p_t(v) - \log q_t(v)\Big) + \underbrace{\sum_{v \in \mathcal{V}} p_t(v) \nabla_\theta \log p_t(v)}_{=\,\nabla_\theta \sum_v p_t(v) \,=\, \mathbf{0}} \\
&= \mathbb{E}_{v \sim p_t}\!\Big[\big(\log p_t(v) - \log q_t(v)\big)\,\nabla_\theta \log p_t(v)\Big]
\end{aligned}
$$

Using the zero-mean score identity $\sum_{v \in \mathcal{V}} p_t(v) \nabla_\theta \log p_t(v) = \mathbf{0}$ and writing $\Delta_t(v) = \log q_t(v) - \log p_t(v)$, the **negative gradient of reverse KL** is strictly identical to a policy gradient update with token-level advantage $\operatorname{sg}[\Delta_t(y_t)]$:

$$
-\nabla_\theta D_{\mathrm{KL}}\!\left(p_t \,\|\, q_t\right)
= \mathbb{E}_{y_t \sim \pi_\theta(\cdot \mid h_t)}\!\Big[\operatorname{sg}\!\big(\log \pi_E(y_t \mid h_t) - \log \pi_\theta(y_t \mid h_t)\big)\,\nabla_\theta \log \pi_\theta(y_t \mid h_t)\Big]
$$

This identity underpins two influential single-teacher OPD practices:

1. **Plugging per-token reverse-KL advantages straight into existing RL engines (Thinking Machines Lab OPD, Oct 2025)**: Without rewriting the training pipeline, simply populate the PPO / GRPO / CISPO advantage array with $\hat{A}_t = \operatorname{sg}[\log \pi_E(y_t \mid h_t) - \log \pi_\theta(y_t \mid h_t)]$ at each sampled token. Compared with sparse RL where an entire trajectory receives a single `0/1` outcome reward, dense per-token supervision cuts required gradient steps sharply and removes GRPO's need to sample large response groups per prompt just to compute group-relative advantages—just as GLM-5 (`arXiv:2602.15763` §3.5) sets `group_size = 1` and scales `batch_size = 1024` during OPD to maximize data throughput.
2. **Qwen3 two-stage strong-to-weak on-policy distillation (`arXiv:2505.09388`)**: When compressing its frontier thinking/non-thinking capabilities into the lightweight `0.6B–8B` models, Qwen3 first runs offline logit alignment as a foundation and follows up with on-policy distillation. Table 21 of the technical report compares compute and accuracy on `Qwen3-8B` (math and code):

| `Qwen3-8B` Post-Training Recipe (Same Starting Point) | GPU Hours | AIME'24 (pass@64) | AIME'25 (pass@64) | MATH500 | LiveCodeBench v5 | GPQA-Diamond |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Off-Policy Distillation Starting Point** | — | `55.0` (`90.0`) | `42.8` (`83.3`) | `92.4` | `42.0` | `55.6` |
| **+ Direct RL** | `17,920` | `67.6` (`90.0`) | `55.5` (`83.3`) | `94.8` | `52.9` | `61.3` |
| **+ On-Policy Distillation (OPD)** | **`1,800` (`~1/10`)** | **`74.4` (`93.3`)** | **`65.5` (`86.7`)** | **`97.0`** | **`60.3`** | **`63.3`** |

Beyond the ~`10x` compute reduction, the pass@64 split is telling: after nearly 18,000 GPU hours of direct RL, AIME'24/25 pass@64 stays completely flat (`90.0` / `83.3`), indicating that pure RL mostly sharpens probabilities inside the model's existing exploration envelope. OPD, guided token by token by a stronger teacher, lifts pass@64 to `93.3` / `86.7`, genuinely expanding the small model's reasoning frontier.

### 1.3 Three Gradient Estimation Granularities and Failure Conditions of Standard OPD

In production implementations, the reverse-KL gradient is estimated at one of three granularities, trading communication bandwidth against gradient variance:

1. **1-Sample Monte Carlo + Advantage Clipping**: Evaluate only the scalar advantage $\hat{A}_t = \operatorname{clip}(\operatorname{sg}[\log q_t(y_t) - \log p_t(y_t)], -c_A^-, c_A^+)$ at the sampled token $y_t$. The teacher pool sends back just 1 scalar per token. Adopted by Thinking Machines Lab, MiMo-V2-Flash, GLM-5, Kimi K3, and MiniMax-M4.
2. **Top-$K$ Truncated Reverse KL**: Aggregate reverse-KL gradients over the student's high-probability set $S_t = \operatorname{TopK}(p_t, K)$, trading intermediate bandwidth for lower variance. Both Kimi K3 (§4.1.3) and MiniMax-M4 (§3.1) report no clear convergence-speed or final-accuracy gain over 1-sample scalars under shared-SFT initialization and large batches; however, Top-$K$ still helps reduce sampling variance in cross-family, weak-student, or low-overlap regimes.
3. **Full-Vocab Exact Reverse KL**: Sum and differentiate across all $|\mathcal{V}|$ tokens (used by DeepSeek-V4 §5.1.2). Zero sampling variance, transferring the teacher's probabilities over every unsampled alternative token, at the cost of requiring hidden-state caching and fused kernels to bypass the full-vocabulary logits communication wall (see §5.1).

> [!WARNING] The `+1` Tail-Leakage Trap When Implementing Top-K Reverse KL
> Automatically differentiating the unnormalized truncated sum $\widetilde{D}_{\mathrm{KL}}^{(S_t)}(p_t \| q_t) = \sum_{v \in S_t} p_t(v)(\log p_t(v) - \log q_t(v))$ yields a constant $+1$ term: $\frac{\partial}{\partial p_t(v)}[p_t(v)(\log p_t(v) - \log q_t(v))] = \log p_t(v) - \log q_t(v) + 1$. Over the full vocabulary, that $+1$ cancels identically because $\sum_{v \in \mathcal{V}} \nabla_\theta p_t(v) = \mathbf{0}$. On a proper subset $S_t \subsetneq \mathcal{V}$, however, $\sum_{v \in S_t} \nabla_\theta p_t(v) \neq \mathbf{0}$: the leftover $+1$ creates a spurious gradient pushing probability mass out of $S_t$ into the vocabulary tail, strong enough to invert the true gradient direction once $p_t \approx q_t$. Implement Top-$K$ reverse KL either via the **stop-gradient score-function form** $-\sum_{v \in S_t} \operatorname{sg}[p_t(v)\Delta_t(v)] \nabla_\theta \log p_t(v)$, or by explicitly renormalizing over $S_t$ (or folding remaining tail mass into a single tail bucket).

Why does 1-sample OPD converge smoothly during homogeneous frontier consolidation yet stall or regress with heterogeneous teachers or strong reasoning students? *Rethinking On-Policy Distillation* (`arXiv:2604.13016`) distills the success conditions of standard OPD down to two preconditions, linking directly to MOPD and Delta OPD:

1. **Reasoning-mode alignment (support overlap)**: Let $\mathcal{O}_t = S_t \cap T_t$ be the overlap of student and teacher Top-$K$ candidates at prefix $h_t$. In healthy OPD runs, a tiny set of overlapping tokens $\mathcal{O}_t$ carries `97%–99%` of total probability mass; reverse KL steadily raises teacher-preferred overlapping tokens and pushes non-overlapping ones out of Top-$K$, creating a positive convergence flywheel. Conversely, when student and teacher reasoning styles diverge and initial overlap is low, student samples rarely land in high-probability teacher regions, requiring a short offline SFT warm-up to align supports—precisely why frontier MOPD pipelines strictly initialize **all domain specialists from the same SFT checkpoint**.
2. **Genuine information gain vs. distribution conflict**: Even with aligned reasoning styles, standard OPD does only one thing: pull $\pi_\theta$ toward $\pi_E$'s local conditional distribution. Weak-to-strong reverse distillation experiments in the paper show that distilling an RL-trained 1.5B student from an unreinforced 7B teacher from the same family *erases* the 1.5B student's RL gains. Likewise, when the student already possesses strong reasoning abilities and the teacher's base-model prior differs from the student's, matching the teacher's full distribution degrades the student's existing strengths—the exact problem targeted by **Delta OPD ($\text{OPD}^2$)** in Section 3.

![Taxonomy of mainstream OPD methods: signal flows and failure mitigations across standard single-teacher OPD, Delta OPD (OPD²), and multi-teacher MOPD](./assets/mopd-paradigm-flywheel-dynamics.svg)

---

## 2. Multi-Teacher On-Policy Distillation (MOPD): The 2026 Frontier "Scale-Out Then Scale-In" Paradigm

### 2.1 Formal Objective and Two Engineering Scaling Boundaries

When post-training shifts from single-teacher compression to merging multiple vertical RL specialists, OPD naturally generalizes to **MOPD (Multi-Teacher On-Policy Distillation)**. The standard three-stage workflow is: **general SFT foundation -> $N$ domain specialists fork from the same SFT checkpoint to run each domain's optimal RL recipe (RLVR, sandboxed agent RL, rubric GRM, etc.) in parallel -> freeze all specialists as teachers while a single student samples on-policy and routes each prompt to its domain teacher $\pi_{E_d}$ for consolidation**:

$$
\mathcal{L}_{\mathrm{MOPD}}(\theta)
= \sum_{d=1}^{N} w_d \, \mathbb{E}_{x \sim \mathcal{D}_d,\; y \sim \pi_{\mathrm{roll}}(\cdot \mid x)}
\left[
\frac{1}{|y|} \sum_{t=1}^{|y|}
\widehat{D}_{\mathrm{KL}}\!\Big(\pi_\theta(\cdot \mid x, y_{<t}) \,\Big\|\, \pi_{E_d}(\cdot \mid x, y_{<t})\Big)
\right]
$$

Scaling this objective to 100B–trillion parameters, 100K-token agent trajectories, and semi-asynchronous clusters repeatedly surfaces two boundaries that must be managed explicitly:

- **Long-horizon context drift and staged horizon expansion**: In multi-turn tool use or ultra-long chain-of-thought tasks, small early-turn student mistakes get amplified by environment feedback, pushing the tail of the trajectory into out-of-distribution (OOD) states the frozen teacher has never visited. Teacher log-probs on OOD tails carry systematic context bias that drowns out clean prefix gradients under token averaging. **MiniMax-M4** (`arXiv:2612.11484`) validated **Staged Horizon Expansion** at production scale: truncating rollout and teacher scoring to `32K` early on closes over `80%` of the gap using only `10%–15%` of full-horizon compute; expanding selectively to `64K / 128K+` per domain then matches or slightly exceeds single-domain specialists in under `40%` of full-horizon compute, whereas training full-length from step 0 spends over `2.5x` compute and still falls short (curves and analysis in [MiniMax-M4 §3.3](#/post/minimax-m4-rl-mopd-forge)).
- **Effective token gradient share distortion and semi-async stabilization**: Under token-averaged losses, the configured prompt sampling weight $w_d^{\mathrm{prompt}}$ is *not* the true backward gradient share $w_d^{\mathrm{grad}}$. The expected effective training tokens contributed per prompt is $\bar{L}_d^{\mathrm{eff}} = \bar{L}_d^{\mathrm{raw}} \cdot r_d^{\mathrm{keep}} \cdot r_d^{\mathrm{trunc}}$ (raw mean length x sandbox/timeout survival rate x truncation retention ratio), so true gradient share scales as $w_d^{\mathrm{grad}} \propto w_d^{\mathrm{prompt}} \cdot \bar{L}_d^{\mathrm{eff}}$. Mixing multi-thousand-token math problems with 100K-token repo tasks at comparable prompt ratios lets long-trajectory domains monopolize the gradient budget and cause short-domain forgetting. Sampling weights must therefore be dynamically calibrated inversely to a moving average of $\bar{L}_d^{\mathrm{eff}}$, or losses bucket-normalized per domain. In addition, MOPD still runs in a semi-asynchronous loop separating rollout policy $\pi_{\mathrm{roll}}$ from training policy $\pi_\theta$, requiring two-sided IS filtering (MiMo-V2-Flash Eq. 8, GLM-5, and [SIS](#/post/selective-importance-sampling-off-policy-rl) / [Score Centering](#/post/score-centering-off-policy-rl-gradient)) or bitwise train-inference alignment plus optimizer tuning (such as lowering Muon momentum $\beta$ from `0.95` to `0.80` in [MiniMax-M4 §3.2 & §5.4](#/post/minimax-m4-rl-mopd-forge)).

### 2.2 Production MOPD Across Five Frontier Models and Method Comparison

All five flagship open-report MoE models in 2026 rely on OPD / MOPD for post-training consolidation, while diverging cleanly on teacher organization, supervision granularity, and system decoupling:

1. **MiMo-V2-Flash (Xiaomi LLM-Core, `arXiv:2601.02780`; dedicated paper `arXiv:2606.30406`)**
   - **Positioning**: One of the earliest public industrial deployments of the three-stage "general SFT -> domain RL specialists -> MOPD" pipeline on a frontier MoE (309B total / 15B active, 5:1 SWA+Global hybrid attention with MTP).
   - **Key recipe**: Uses two-sided train-infer IS weights $w_t(\theta)$ to drop mismatched tokens outside $[\epsilon_{\mathrm{low}}, \epsilon_{\mathrm{high}}]$ (Eq. 8), and **by default sums 1-sample MOPD advantage directly with outcome reward model (ORM / GRPO) advantage** (Eq. 9; see §4.1).
   - **Measured results (Table 7)**: Post-MOPD, AIME 2025 rises from `89.3` to `94.1` (beating the best RL teacher at `93.9`), HMMT Feb. 2025 from `76.9` to `84.4` (vs. teacher `82.6`), LiveCodeBench from `77.5` to `83.2` (vs. teacher `82.6`), SWE-Bench Verified from `67.8` to `73.4` (close to teacher `74.2`), Tau2-Bench from `75.9` to `80.3` (vs. teacher `79.6`), while general benchmarks like MMLU-Pro continue edging upward (`84.7 -> 84.9`).

2. **GLM-5 (Zhipu, `arXiv:2602.15763` §3.5)**
   - **Positioning**: 744B DSA sparse-attention model; introduces **On-Policy Cross-Stage Distillation** at the tail of sequential multi-stage RL (Reasoning RL -> Agentic RL -> General RL) to recover earlier capabilities overwritten by later stages.
   - **Key recipe**: Treats final checkpoints from prior stages (SFT, Reasoning RL, General RL) as the teacher set, mixes their corresponding prompt pools proportionally, and reuses `THUDM/slime`'s asynchronous GRPO pipeline directly—simply replacing the advantage with $\hat{A}_{i,t} = \operatorname{sg}[\log(\pi_{\theta_{\mathrm{teacher}}}^{\mathrm{infer}}(y_{i,t} \mid x, y_{i,<t}) / \pi_\theta^{\mathrm{train}}(y_{i,t} \mid x, y_{i,<t}))]$ (Eq. 2), with `group_size = 1` and `batch_size = 1024`. The report also notes plans to migrate teacher scoring from the inference engine back to the training engine (uniformly using MLA's MQA inference mode) to close residual teacher-student backend kernel differences.

3. **DeepSeek-V4 (`arXiv:2606.19348` §5.1.2 & §5.2.2)**
   - **Positioning**: 1.6T-A49B (Pro) / 284B-A13B (Flash) 1M-context CSA/HCA model (see [DeepSeek-V4 Hybrid Attention Architecture](#/post/deepseek-v4-csa-hca-hybrid-attention)); replaces V3.2's Mixed RL completely with multi-teacher OPD.
   - **Key recipe**: Trains over 10 domain specialists independently (spanning math, code, agent, instruction following, and three reasoning-effort tiers `Non-think / Think High / Think Max`, with the actor itself acting as rubric GRM alongside 100K concurrent DSec sandboxes). During consolidation, it explicitly **rejects 1-sample MC in favor of full-vocabulary exact reverse KL** ($\mathcal{L}_{\mathrm{OPD}}(\theta) = \sum_{i=1}^N w_i D_{\mathrm{KL}}(\pi_\theta \| \pi_{E_i})$) to eliminate high-variance sampling over large vocabularies, solving the trillion-scale full-vocab bottleneck via final-layer hidden-state caching, teacher-sorted batched LM Head loading, and a fused TileLang exact-KL kernel.

4. **Kimi K3 (Moonshot AI, `arXiv:2607.24653` §4.1.3 & §4.1.4)**
   - **Positioning**: 2.8T-A104B native-multimodal 1M-context MoE (KDA + Attention Residuals + Stable LatentMoE), built on "SFT -> domain x effort parallel RL specialists -> MOPD consolidation."
   - **Key recipe**: Trains 9 independent RL specialists $\pi_{\mathrm{teacher}}^{(d, e)}$ across domains and three reasoning-effort levels $e \in \{\mathrm{low}, \mathrm{high}, \mathrm{max}\}$, then consolidates via symmetrically clipped 1-sample token advantages:
     $$
     r_{\mathrm{opd}}^{d}(y_t \mid e, x, y_{<t})
     = \operatorname{clip}\!\left(
       \operatorname{sg}\!\left(\log \frac{\pi_{\mathrm{teacher}}^{(d,e)}(y_t \mid x, y_{<t})}{\pi_\theta(y_t \mid e, x, y_{<t})}\right),
       -R_{\max}, R_{\max}
     \right)
     $$
     Because per-token dense rewards do not require waiting for full trajectory completion, they compose natively with Partial Rollout training on long-horizon tasks. The team also tested Top-$K$ distillation targets and observed no significant gain over 1-sample under their setup. Throughout SFT, RL, and MOPD, training runs MXFP4-weight / MXFP8-activation QAT sharing the exact same quantization scheme between rollout and trainer to eliminate train-infer mismatch.

5. **MiniMax-M4 (`arXiv:2612.11484` §3 & §5)**
   - **Positioning**: 2.74T-parameter, 28-specialist multi-round "scale-out then scale-in" architecture.
   - **Key recipe**: Backed by shared-SFT initialization and full-stack bitwise train-inference alignment, feeds a minimal clipped 1-sample scalar advantage directly into CISPO. Its core engineering levers are **Muon $\beta = 0.80$ to damp semi-async momentum overshoot**, **32K -> 64K/128K+ staged horizon expansion**, and **Forge V2.0's 10-second Delta-RDMA hot switching across 40 teachers** (details in [MiniMax-M4 Post-Training and RL Architecture](#/post/minimax-m4-rl-mopd-forge)).

Placing single-teacher, frontier multi-teacher, and delta/self-distillation methods into one comparison table highlights the design space:

| Method / Frontier Model | Teacher Setup | Supervision Objective / Advantage | Return Granularity | Primary Problem Solved & Use Case |
| :--- | :--- | :--- | :--- | :--- |
| **GKD** (`2306.13649`) | Single teacher | Forward / Reverse KL / Generalized JSD | Full-vocab distribution | Established student self-sampling to overcome exposure bias |
| **Qwen3 OPD** (`2505.09388`) | Single frontier teacher | Off-Policy Logits + On-Policy KL | Vocab logit alignment | Strong-to-weak compression (0.6B–8B), `~1/10` RL compute with higher pass@64 |
| **Thinking Machines OPD** (`2025-10`) | Single teacher | $\log \pi_T - \log \pi_\theta$ directly as RL advantage | 1-sample token scalar | Drop-in integration into RL engines; high sample efficiency and low forgetting |
| **MiMo-V2-Flash / MOPD** (`2601.02780` / `2606.30406`) | Multi-domain RL specialists | Reverse-KL advantage **+ $\alpha \hat{A}_{\mathrm{ORM}}$** + two-sided IS filter | 1-sample token scalar | 309B-A15B multi-domain consolidation beating best single-domain teachers on several benchmarks |
| **GLM-5 Cross-Stage OPD** (`2602.15763`) | Prior-stage final checkpoints | $\log(\pi_T^{\mathrm{infer}} / \pi_\theta^{\mathrm{train}})$, `group_size=1` | 1-sample token scalar | Fast recovery of forgotten skills after 744B sequential multi-stage RL (`slime`) |
| **DeepSeek-V4 OPD** (`2606.19348`) | 10+ domain x effort specialists | Weighted full-vocab reverse KL $\sum_i w_i D_{\mathrm{KL}}(\pi_\theta \| \pi_{E_i})$ | **Full-vocab exact KL** (hidden-state cache) | 1.6T / 1M full replacement for Mixed RL; zero sampling variance across high-entropy domains |
| **Kimi K3 MOPD** (`2607.24653`) | 9 specialists (3 domains x 3 efforts) | Symmetrically clipped 1-sample $\log(\pi_T^{(d,e)} / \pi_\theta)$ | 1-sample token scalar | 2.8T / 1M compatible with Partial Rollout and unified MXFP4/FP8 QAT |
| **MiniMax-M4 MOPD** (`2612.11484`) | 28–40 domain specialists | Clipped 1-sample log-diff plugged into CISPO | 1-sample token scalar | 2.74T multi-round consolidation + Muon $\beta=0.80$ + staged expansion + Delta hot switching |
| **Delta OPD ($\text{OPD}^2$)** (`2607.15161`) & **ExOPD** (`2602.12125`) | **$T_{\mathrm{post}} + T_{\mathrm{base}}$ pair** | Base-stripped delta $\log \pi_{T_{\mathrm{post}}} - \log \pi_{T_{\mathrm{base}}}$ + centering/gating or extrapolation | Top-$K$ centered scalar / scalar pair | Improving strong reasoning students and cross-family/cross-base transfer without dragging base priors |
| **OPSD** (`2601.18734`) | **Single model w/ privileged context** | $\pi_\theta(\cdot \mid x, y^\star)$ supervising $\pi_\theta(\cdot \mid x)$ | Per-token reverse KL | Zero extra teacher memory; `4–8x` token efficiency over GRPO using existing reference solutions |

The sharpest architectural fork in the table sits between DeepSeek-V4 and the other four frontier models: MiMo-V2-Flash, GLM-5, Kimi K3, and MiniMax-M4 rely on shared base checkpoints, train-infer alignment or IS filtering, and large batches to compress teacher feedback down to a single scalar per token—freeing bandwidth and compute for more concurrent teachers and longer contexts. DeepSeek-V4 instead invests in final-layer hidden-state caching and a fused TileLang kernel to buy zero-variance full-vocabulary reverse KL, offering stronger stability when specialist distributions diverge further apart.

---

## 3. Delta OPD ($\text{OPD}^2$) and Implicit Reward Extrapolation: Transferring Only the Post-Training Net Gain

### 3.1 Why Standard OPD Degrades Strong Reasoning Students or Cross-Base Transfers

In all five frontier MOPD systems above, student and specialists share the **exact same pre-trained base and SFT checkpoint**, giving them nearly identical linguistic priors, phrasing habits, and token preferences. Once you step outside that closed loop—for example, distilling from a stronger external or newer reasoning model into a small model that has **already undergone strong reasoning post-training** (such as `Qwen3-4B/8B Thinking` or `Gemma-4-E4B-it`)—standard OPD routinely causes counterintuitive regressions.

The reason is that standard OPD's signal $\log \pi_{T_{\mathrm{post}}}(y_t \mid h_t) - \log \pi_\theta(y_t \mid h_t)$ forces the student to match the teacher's **entire conditional distribution** $\pi_{T_{\mathrm{post}}}$. Yet any post-trained teacher distribution conflates two distinct components:

1. **Pre-training base prior and stylistic bias ($\pi_{T_{\mathrm{base}}}$)**: vocabulary habits, phrasing style, and scale-specific knowledge boundaries;
2. **Post-training reasoning delta**: the decomposition, backtracking, verification, and problem-solving strategies actually acquired during SFT and RL.

When the student is already a capable reasoner or sits on a different base distribution, forcing $\pi_\theta \to \pi_{T_{\mathrm{post}}}$ simultaneously teaches problem solving while yanking the student's base manifold toward the teacher's pre-training prior. NAVER AI Lab's *On-Policy Delta Distillation* (`arXiv:2607.15161`) documents this directly: averaged across 7 math benchmarks in Qwen3 Thinking Mode, standard OPD drops `Qwen3-1.7B` from `59.2` to `57.1`, `Qwen3-4B` from `73.3` to `70.9`, and `Qwen3-8B` from `73.7` to `72.2`; on `Gemma-4-E4B-it`, standard OPD collapses average code score from `55.2` down to `36.9`.

### 3.2 Delta Signal, the Implicit Reward Identity, and Two Mainstream Realizations

To transfer only the teacher's post-training net gain while stripping away its pre-training prior, the cleanest mathematical tool is the **optimal policy identity for KL-constrained RL**. For $\max_\pi \mathbb{E}_{y \sim \pi}[r(x, y)] - \beta D_{\mathrm{KL}}(\pi \| \pi_{\mathrm{base}})$, the optimal post-trained policy satisfies $\pi^*(y \mid x) \propto \pi_{\mathrm{base}}(y \mid x)\exp(r(x, y)/\beta)$. Taking logs token by token shows that the teacher's **implicit reward** acquired during post-training is proportional to the log-probability gap between the post-trained teacher and its own pre-trained base:

$$
R_t^{\Delta}(y_t \mid h_t) = \log \pi_{T_{\mathrm{post}}}(y_t \mid h_t) - \log \pi_{T_{\mathrm{base}}}(y_t \mid h_t)
$$

However, **plugging raw $R_t^{\Delta}$ directly into a policy gradient advantage does not converge**. The reason is obvious: $R_t^{\Delta}$ contains no student probability $\pi_\theta$. Even if the student already assigns probability `0.95` or `0.99` to a high-delta token, as long as $R_t^{\Delta} > 0$, gradients keep pushing it toward `1.0`, collapsing the student onto a one-hot spike on the argmax-delta token with neither a valid fixed point at $\pi_\theta = \pi_{T_{\mathrm{post}}}$ nor late-stage stability.

To give the Delta signal a well-behaved convergence point, two representative methods have emerged:

#### 1. $\text{OPD}^2$ (On-Policy Delta Distillation, NAVER AI Lab, `arXiv:2607.15161`)

$\text{OPD}^2$ preserves the pure Delta reward while restoring a proper fixed point through two operations—**Expectation Centering** and **Joint Conditioning**:

- **Step 1: Expectation centering under the student distribution**. Subtracting a prefix-only baseline dependent on $h_t$ leaves the expected policy gradient unbiased while calibrating the signal to zero mean. Subtract the conditional expectation under the current student distribution (truncated in practice to the student's Top-$K$ with $K = 1024$ to bound memory) from both the standard OPD signal and the Delta signal:
  $$
  A_t^{\mathrm{OPD}} = \Big(\log \pi_{T_{\mathrm{post}}}(y_t \mid h_t) - \log \pi_\theta(y_t \mid h_t)\Big) - \mathbb{E}_{\tilde{y}_t \sim \pi_\theta(\cdot \mid h_t)}\!\Big[\log \pi_{T_{\mathrm{post}}}(\tilde{y}_t \mid h_t) - \log \pi_\theta(\tilde{y}_t \mid h_t)\Big]
  $$
  $$
  A_t^{\Delta} = R_t^{\Delta}(y_t \mid h_t) - \mathbb{E}_{\tilde{y}_t \sim \pi_\theta(\cdot \mid h_t)}\!\Big[\log \pi_{T_{\mathrm{post}}}(\tilde{y}_t \mid h_t) - \log \pi_{T_{\mathrm{base}}}(\tilde{y}_t \mid h_t)\Big]
  $$
- **Step 2: Sign-agreement gating with standard OPD**. Apply the update only when Delta advantage $A_t^{\Delta}$ and standard OPD advantage $A_t^{\mathrm{OPD}}$ share the **same sign**; zero it out whenever they disagree:
  $$
  A_t^{D^2} =
  \begin{cases}
  A_t^{\Delta}, & \text{if } A_t^{\Delta} \cdot A_t^{\mathrm{OPD}} > 0 \\
  0, & \text{otherwise}
  \end{cases}
  $$
  This single gate solves both failure modes: (1) as the student converges toward the teacher ($\pi_\theta \to \pi_{T_{\mathrm{post}}}$), $A_t^{\mathrm{OPD}} \to 0$ and the gate closes automatically, preventing overshoot; (2) whenever the teacher's push on a token reflects pure pre-training prior differences opposing the post-training delta, sign disagreement filters it out, keeping only joint descent directions that represent genuine post-training gain the student has not yet matched. $A_t^{D^2}$ then plugs straight into standard clipped GRPO / PPO (the paper sets reference KL $\beta = 0$ for short 100-step runs with no extra reference model).

#### 2. ExOPD / G-OPD (Reward Extrapolation OPD, `arXiv:2602.12125`)

Viewed through generalized KL-constrained RL, ExOPD observes that standard OPD corresponds to a `1:1` ratio between implicit reward weight and KL regularization weight. Introducing the teacher base $\pi_{T_{\mathrm{base}}}$ and an extrapolation factor $\lambda > 1$ (commonly $\lambda = 1.25$) gives the token-level advantage:

$$
A_t^{\mathrm{ExOPD}}
= \lambda \Big(\log \pi_{T_{\mathrm{post}}}(y_t \mid h_t) - \log \pi_{T_{\mathrm{base}}}(y_t \mid h_t)\Big)
- \Big(\log \pi_\theta(y_t \mid h_t) - \log \pi_{T_{\mathrm{base}}}(y_t \mid h_t)\Big)
$$

At $\lambda = 1$, $\log \pi_{T_{\mathrm{base}}}$ cancels out and the expression reduces exactly to standard OPD. For $\lambda > 1$, it adds an extrapolated reward term $(\lambda - 1) R_t^{\Delta}$ on top of standard OPD, while the trailing $-\log \pi_\theta$ term provides natural entropy regularization and a convergence anchor. ExOPD's $\lambda > 1$ extrapolation can push a student slightly beyond a single teacher in multi-expert merging and reasoning distillation, though on strong thinking students it is less robust than sign-gated $\text{OPD}^2$.

### 3.3 Empirical Results and Engineering Trade-Offs of Dual-Teacher Serving

`arXiv:2607.15161` benchmarked standard OPD, ExOPD ($\lambda=1.25$), and $\text{OPD}^2$ across `Qwen3` (1.7B / 4B / 8B, Non-Think and Think modes, with `Qwen3-4B / 30B-A3B` and their bases as teachers) and `Gemma-4-E4B-it` (teacher `Gemma-4-31B-it`, base `Gemma-4-31B`) on a uniform 100-step multi-domain mix (1:1:1 Math / Science / Code):

| Model & Mode | Metric | Baseline | + Standard OPD | + ExOPD ($\lambda=1.25$) | + **$\text{OPD}^2$ (Delta OPD)** |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Qwen3-4B (Non-Think)** | Math / Code / Science Avg | `45.8 / 22.1 / 40.0` | `64.0 / 31.4 / 47.2` | `66.4 / 37.2 / 47.8` | **`70.3 / 40.1 / 50.5`** |
| **Qwen3-1.7B (Think)** | Math / Code / Science Avg | `59.2 / 29.3 / 40.1` | `57.1 / 32.4 / 41.7` (Math drop) | `58.4 / 37.1 / 42.2` | **`62.7 / 40.4 / 43.4`** |
| **Qwen3-4B (Think)** | Math / Code / Science Avg | `73.3 / 48.7 / 51.3` | `70.9 / 46.4 / 48.4` (all 3 drop) | `72.3 / 49.2 / 49.0` | **`74.8 / 50.8 / 51.5`** |
| **Qwen3-8B (Think)** | Math / Code / Science Avg | `73.7 / 50.8 / 53.0` | `72.2 / 50.7 / 50.9` (all 3 drop) | `73.6 / 54.0 / 52.0` | **`75.9 / 57.8 / 54.6`** |
| **Gemma-4-E4B-it (Think)** | Math / Code / Science Avg | `60.6 / 55.2 / 47.0` | `58.9 / 36.9 / 39.0` (steep drop) | `65.3 / 45.1 / 47.3` | **`67.8 / 49.5 / 48.8`** |

The numbers (directly from `arXiv:2607.15161` Tables 2–7) show what the Delta signal changes in practice: in Non-Think mode, `Qwen3-4B + OPD²` reaches `70.3` average math, outperforming `Qwen3-8B + ExOPD` (`67.8`). On already-strong Thinking models and `Gemma-4-E4B-it`, standard OPD regresses across the board (`Gemma-4-E4B-it` code drops from `55.2` to `36.9`), whereas $\text{OPD}^2$ keeps climbing on Math (`Gemma-4-E4B-it` AIME24 `51.7 -> 69.2`; `Qwen3-8B` HMMT25 `44.3 -> 52.3`) and Science while preserving far more of the student's native coding strength.

In deployment, the main added cost of Delta OPD and ExOPD is **serving forward scoring from both the post-trained teacher $\pi_{T_{\mathrm{post}}}$ and its pre-trained base $\pi_{T_{\mathrm{base}}}$** (plus Top-$K = 1024$ conditional expectation reduction for $\text{OPD}^2$). Actual wall-clock overhead is much smaller than the intuitive "2x training time": Table 9 of `arXiv:2607.15161` on an 8x H100 node reports total wall-clock overhead of only **`+24%–28%`** over standard OPD for Qwen3-1.7B/4B/8B (e.g., `7.6h -> 9.6h` on 8B) and just **`+8%`** on `Gemma-4-E4B` (`12.7h -> 13.8h`), because autoregressive rollout decoding and student backward dominate runtime while the extra $T_{\mathrm{base}}$ runs pure batched prefill.

Four practical constraints apply when deploying Delta OPD:

1. **Strict base and template pairing**: $T_{\mathrm{post}}$ and $T_{\mathrm{base}}$ must share the exact same pre-trained backbone and vocabulary, and both must score using the same chat-template prefix (`naver-ai/opd2` renders both with the teacher template).
2. **Dual-teacher prefill cost optimization**: Serving two full-parameter replicas doubles teacher prefill compute; if $T_{\mathrm{post}}$ and $T_{\mathrm{base}}$ are related via LoRA or compressed delta weights, share base weights/KV storage in one pool, or pipeline both forwards in batched requests to amortize memory and communication.
3. **Reference anchoring for cross-base transfers**: `arXiv:2607.15161` observed overfitting on long runs and therefore disabled reference KL ($\beta = 0$) with early stopping at 100 steps. Extending Delta OPD to long multi-domain runs or wide cross-family transfers warrants keeping a small KL anchor to the initial student $\pi_{S_{\mathrm{ref}}}$ to prevent manifold drift.
4. **Localize Top-$K$ expectation reductions**: In disaggregated teacher pools, compute $\text{OPD}^2$'s Top-$K$ expectation centering on the scoring side (or co-located with student logp reduction) so only a single scalar $A_t^{D^2}$ crosses the network back to the trainer instead of a `1024`-element float vector per token.

---

## 4. Practical Hybrid Variants: Hybrid OPD + RLVR and On-Policy Self-Distillation (OPSD)

Beyond standard OPD, MOPD, and Delta OPD, two lightweight composite recipes have entered the mainstream toolkit to answer two recurring questions: how to surpass the teacher's ceiling, and what to do when no larger teacher exists.

### 4.1 Hybrid OPD + RLVR: Breaking the Teacher Ceiling and Bridging Cross-Specialist Composition

In principle, pure OPD / MOPD is bounded by its teachers' capabilities, and single-domain routing rarely supplies supervision for tasks that combine multiple domains simultaneously. Two patterns are widely used to combine OPD with verifiable RL (RLVR / ORM):

1. **Same-stage additive advantage fusion**: **MiMo-V2-Flash** (`arXiv:2601.02780` §4.4, Eq. 9) makes this its default, linearly combining per-token reverse-KL advantage with sequence-level outcome advantage (such as GRPO's group advantage $\hat{A}_{\mathrm{ORM}}$):
   $$
   \hat{A}_{\mathrm{MOPD}, t}
   = \operatorname{sg}\!\left[\log \frac{\pi_{\mathrm{domain}_x}(y_t \mid x, y_{<t})}{\pi_\theta(y_t \mid x, y_{<t})}\right]
   + \alpha \hat{A}_{\mathrm{ORM}}
   $$
   Teacher feedback acts as dense shaping reward early on to accelerate convergence and curb forgetting, while outcome rewards let the student discover better solutions later. MiMo-V2-Flash surpassing its best single-domain teachers on AIME 2025 (`94.1` vs. `93.9`) and HMMT Feb. 2025 (`84.4` vs. `82.6`) directly reflects this hybrid signal.
2. **Staged alternation (MOPD consolidation + lightweight composite RLVR polish)**: After consolidating domain specialists, run a small round of verifiable mixed RL specifically on composite long-horizon tasks that chain code repair, terminal interaction, and domain analysis (addressing the cross-specialist composition boundary discussed in [MiniMax-M4 §6.3](#/post/minimax-m4-rl-mopd-forge)), bridging cross-skill seams that no single-domain teacher covers.

### 4.2 OPSD (On-Policy Self-Distillation): Privileged-Context Self-Distillation with Zero Extra Teacher Memory

When a team lacks a stronger external teacher but holds a reasoning dataset with high-quality reference solutions $y^\star$, **OPSD (On-Policy Self-Distillation, *Self-Distilled Reasoner*, `arXiv:2601.18734`)** offers a zero-extra-parameter path:

- **Core mechanism**: A single model $\pi_\theta$ acts as both student and teacher, differing only in input context. The **student** sees only the raw problem $x$ and samples on-policy trajectories $y \sim \pi_\theta(\cdot \mid x)$. The **conditioned teacher** shares the exact same weights (under stop-gradient), receives the privileged reference solution $y^\star$ in context (prompted to understand the solution and answer in its own style), scores the student's own trajectory with $\pi_\theta(y_t \mid x, y^\star, y_{<t})$, and minimizes per-token reverse KL.
- **Strengths and boundaries**: Zero separate teacher cluster or extra parameter memory, with **`4–8x` token efficiency over GRPO** and stronger results than offline SFT across math reasoning benchmarks. Its precondition is equally clear: the model must already possess solid in-context comprehension and "rationalization" ability, and the dataset must include clean reference reasoning traces or verifiable solutions. OPSD fits well as an efficient booster for small-to-mid-sized models on well-annotated reasoning corpora, rather than a drop-in replacement for frontier multi-domain MOPD.

---

## 5. MOPD Distributed System Architecture and Open-Source Ecosystem

Once teacher count grows to `10–40`, model scale hits tens of billions to trillions of parameters, and sequence lengths span thousands to hundreds of thousands of tokens, MOPD bottlenecks shift from the loss formula to **multi-teacher scoring throughput, cross-node supervision bandwidth, and cluster P/D load matching**.

![Distributed multi-teacher MOPD system topology: heterogeneous P/D student rollout pool, disaggregated multi-teacher prefill pool (including Delta dual-teacher and hidden-state cache paths), and policy update engine](./assets/mopd-multi-teacher-system-topology.svg)

### 5.1 Disaggregated Multi-Teacher Prefill Pool and Supervision Bandwidth Ledger

Multi-teacher scoring deploys in two main topologies: **co-located time-sharing** and a **disaggregated multi-teacher prefill pool**. Co-location avoids cross-pool idle gaps on small clusters (8 to a few dozen GPUs), but weight swapping stalls rapidly as teacher count grows; clusters above ~100 GPUs almost universally use disaggregated scoring pools. **MOPD's biggest system advantage over standard RL is that frozen teachers perform zero autoregressive decoding and mount no code containers or desktop sandboxes**—every scoring request is compute-dense pure batched prefill.

Under a disaggregated topology, supervision traffic back to the trainer varies by orders of magnitude across return granularities. Assuming $|\mathcal{V}| = 128{,}000$, hidden size $d = 7{,}168$, and BF16 (2 bytes), per-token costs compare as follows:

| Return Mode | Raw Transfer / Cache per Token | Single 16K Sequence | Teacher Compute Profile | Representative Systems & Use Cases |
| :--- | :---: | :---: | :--- | :--- |
| **1-Sample Scalar $\log \pi_{E_d}(y_t)$** | **`4 B`** (FP32) | **`64 KB`** | 1x Teacher Prefill | Near-zero bandwidth pressure; MiMo-V2-Flash, GLM-5, Kimi K3, MiniMax-M4 |
| **Delta Dual-Teacher ($T_{\mathrm{post}} + T_{\mathrm{base}}$)** | **`4–8 B`** (scalar pair or locally reduced scalar) | **`64–128 KB`** | 2x Teacher Prefill ($T_{\mathrm{post}}$ + $T_{\mathrm{base}}$) | $\text{OPD}^2$ should reduce Top-$K=1024$ expectation on the scoring side to avoid shipping Top-$K$ vectors |
| **Top-$K$ Sparse Distribution (e.g., $K = 64$)** | **`384 B`** (64 x (4B ID + 2B logp)) | **`6 MB`** | 1x Teacher Prefill | Cuts variance for cross-family or low-overlap setups (guard against `+1` tail leak) |
| **Raw Full-Vocab Logits** | **`256 KB`** (128K x 2B) | **`4.0 GB`** | 1x Teacher Prefill | Infeasible for cross-node transfer or disk persistence |
| **Final-Layer Hidden Cache + On-the-Fly LM Head** | **`14 KB`** (7168 x 2B) | **`224 MB`** (**18.3x** smaller) | 1x Teacher Prefill + teacher-sorted Head load + fused KL kernel | **DeepSeek-V4** §5.2.2: mathematically exact full-vocab reverse KL with zero sampling variance |

DeepSeek-V4's design is worth highlighting: trillion-scale teacher weights live offloaded in centralized distributed storage and stream in on demand via ZeRO-style sharding to contain I/O and DRAM pressure. Caching only final-layer hidden states cuts full-vocab data movement by `18.3x`. During training dispatch, **samples are sorted by teacher ID** so each mini-batch loads each teacher's LM Head only once, keeping at most 1 teacher head resident in HBM at a time with asynchronous background load/unload, while a custom TileLang fused kernel computes exact reverse KL on the fly.

### 5.2 Multi-Teacher Hot Switching, Fault Tolerance, and Heterogeneous P/D Scheduling Under Skewed Traffic

Large multi-domain MOPD clusters face three recurring systems problems:

1. **Weight reuse and hot switching across skewed teachers**: Request rates and sequence lengths vary sharply across domains; static dedicated replicas idle GPUs on cold domains while naive full-model reloads crush throughput. Two patterns dominate: **Teacher-Sorted Micro-Batching** (DeepSeek-V4), which drops switching from per-request to once per batch; and when all specialists share an SFT base, keeping shared base weights resident and fetching only **LoRA adapters or compressed delta weights** (MiniMax-M4 Forge V2.0 uses a distributed memory pool + RDMA to hot-switch 3T specialists in under 10 seconds alongside Windowed-FIFO scheduling to prevent head-of-line blocking—see [M4 §5.3](#/post/minimax-m4-rl-mopd-forge)).
2. **Preemptible rollouts and length-bias-free fault recovery**: When cluster preemption or hardware faults interrupt long-horizon agent trajectories, **never drop and re-sample them from scratch**. DeepSeek-V4 (§5.2.3) highlights the statistical trap: short sequences survive interruptions far more often than long ones, so restarting aborted requests systematically biases the training pool toward short responses and trains the model to shorten outputs. Maintaining a **token-level write-ahead log (WAL)** per request lets preemption checkpoint KV cache and WAL for seamless resume, and even hard node failures can rebuild prefill KV cache from persisted WAL tokens, preserving the true length distribution.
3. **Three-tier adaptive heterogeneous P/D scheduling**: Multi-turn tool use and teacher scoring are heavily prefill-bound (dominated by batching queue time at high concurrency), whereas long chain-of-thought math/coding rollouts are decode-bound, and the `P:D` ratio shifts continuously as training stages and context horizons expand. Modern post-training inference pools therefore split into heterogeneous serving tiers via concurrency and admission policies:
   - **Inter-group task-aware routing**: Partition instances into **Group A (prefill-optimized)** and **Group B (decode-optimized)**, estimating remaining session latency $\widehat{T}(s, g) = \sum_{r=1}^{\widehat{R}_s} (\widehat{Q}_P + \widehat{T}_P + \widehat{T}_{\mathrm{KV}} + \widehat{Q}_D + \widehat{T}_D)_{s,g,r}$ from historical length/turn priors and live queue depth, with atomic reservation under model-version and quota constraints.
   - **Intra-group straggler isolation**: On identical physical hardware, tighten concurrency and admission caps on designated "low-latency instances" to absorb expensive long-tail sessions early, leaving regular concurrency on "high-throughput instances" instead of accelerating stragglers only after they hold up the batch tail.
   - **Cache-aware dynamic migration and role switching**: Evaluating tail migration at tool-call turn boundaries must weigh target load increase, source load release, and one-time KV prefix recomputation cost behind net-gain thresholds and cooldown limits to prevent thrashing; persistent ratio drift then triggers group-level `P:D` rebalancing or in-place role hot-switching (for 10K-GPU predictive in-place switching, see [MiniMax-M4 §5.2](#/post/minimax-m4-rl-mopd-forge)).

### 5.3 Current OPD / MOPD Support in Open-Source Frameworks

Major open-source post-training codebases now provide native support for standard OPD, multi-teacher MOPD, or Delta OPD:

| Open-Source Project | Key Code Path | Supported Methods & Backends | Interface Characteristics |
| :--- | :--- | :--- | :--- |
| **`THUDM/slime`** | [`examples/on_policy_distillation`](https://github.com/THUDM/slime/tree/main/examples/on_policy_distillation) | Standard OPD / Cross-Stage MOPD (Megatron-LM + SGLang; production GLM-5 implementation) | Injects orthogonally into advantage estimators via `--use-opd`, `--opd-type`, `--opd-kl-coef`; supports async HTTP server rollout and `group_size=1` high-throughput mode |
| **`verl` / `verl-recipe`** | [`recipe/gkd/megatron/`](https://github.com/verl-project/verl-recipe), `recipe/gkd/fsdp/` | GKD / OPD and multi-teacher extensions (Megatron & FSDP2) | Standalone recipe submodule composable with native `verl` Sequence Packing, Context Parallelism, and ChunkLoss (see [verl CP & Packing Optimization](#/post/verl-cp-packing-logp-memory-opt)) |
| **`PrimeIntellect-ai/prime-rl`** | [`docs/algorithms.md`](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/docs/algorithms.md) | First-class `type = "opd"` with per-environment multi-teacher config | Binds an independent `teacher.name` and OpenAI-compatible `base_url` per task environment in `[orchestrator.train.env.algo]`, making disaggregated multi-teacher pools cheap to stand up |
| **`tinker-cookbook`** | [`tinker_cookbook/recipes/distillation`](https://github.com/thinking-machines-lab/tinker-cookbook/tree/main/tinker_cookbook/recipes/distillation) | Single-/multi-teacher OPD and offline distillation reference recipes | Complete chat-template rendering, LoRA learning-rate calibration, and reverse-KL sampling loop; well suited for fast algorithmic iteration |
| **`naver-ai/opd2`** | [`src/open_r1/opd2.py`](https://github.com/naver-ai/opd2), `exopd.py`, `opd.py` | **$\text{OPD}^2$ (Delta OPD)** / **ExOPD** / standard OPD (built on `open-r1` & `trl`) | Ships out-of-the-box `OPD2Trainer` (Top-$K=1024$ expectation centering + sign gating) and `ExOPDTrainer` (`--exopd_lambda`) with Qwen3 & Gemma-4 configs and Docker images |

---

## 6. Engineering Selection Guide and Open Problems

Matching the OPD / MOPD variant to your actual setting usually pays off far more than adding architectural complexity upfront:

1. **Homogeneous multi-domain specialist consolidation (frontier / production models)**: Default to the **MiMo-V2-Flash / Kimi K3 / MiniMax-M4 route**—initialize every specialist from the same SFT checkpoint and consolidate via **clipped 1-sample scalar reverse KL** for minimal bandwidth cost. To repair forgetting after sequential multi-stage RL, use **GLM-5 cross-stage OPD** (`slime` + `group_size=1`). Invest in the **DeepSeek-V4 route** (hidden-state cache + teacher-sorted loading + exact full-vocab KL) only when teacher distributions diverge widely and you can build fused kernels.
2. **Improving already-strong reasoning students or cross-generation / cross-base transfer**: Avoid bare standard OPD (which drags base priors and hurts existing strengths); prefer **Delta OPD ($\text{OPD}^2$)** or **ExOPD** to strip base priors via $T_{\mathrm{post}} - T_{\mathrm{base}}$. If student and teacher reasoning styles diverge sharply initially, run a short offline SFT warm-up before switching to OPD.
3. **Exceeding teacher ceilings or training without a larger teacher**: When you need to surpass single-domain teachers or build cross-domain composition, use **Hybrid OPD + RLVR** (adding $\alpha \hat{A}_{\mathrm{ORM}}$ in-stage or running lightweight composite RL post-consolidation). When you lack a larger external teacher but have strong reference solutions, use zero-extra-memory **OPSD** instead of pure GRPO for better sample efficiency.
4. **Four-item checklist for long-horizon and semi-async runs**: (a) long trajectories degrading at the tail -> switch to **staged horizon expansion** (short prefix first, then expand by domain); (b) short-chain domain scores dropping -> audit **effective token gradient share** and reweight inversely to $\bar{L}_d^{\mathrm{eff}}$; (c) async clusters without full bitwise alignment -> pair with two-sided IS filtering / SIS / Score Centering, and check Muon momentum and AdamW $\varepsilon$; (d) with $\le 4$ teachers, static replicas or teacher-sorted micro-batches are usually plenty—avoid premature Delta hot switching or complex live migration.

Three open engineering and algorithmic questions remain active around OPD / MOPD:

- **Combining Delta signals with multi-teacher MOPD**: $\text{OPD}^2$ and ExOPD have mainly been validated in single-teacher strong-to-weak setups. Whether feeding per-specialist deltas $\log \pi_{E_d} - \log \pi_{\mathrm{SFT}}$ into multi-teacher MOPD further reduces cross-domain interference—or even enables mixing teachers from heterogeneous model families—remains to be proven at scale.
- **Limits of emergent cross-specialist composition**: Mainstream MOPD still routes each trajectory to a single domain teacher. There is not yet a clear scaling law governing how much compute to split between shared-backbone generalization during MOPD and post-consolidation composite RL for tasks that span multiple domains at once (see [MiniMax-M4 §6.3](#/post/minimax-m4-rl-mopd-forge)).
- **Scaling specialist count under fixed active capacity**: As specialist counts climb from 9–10 (Kimi K3 / DeepSeek-V4) to 28–40 (MiniMax-M4) and potentially over 100, more cross-scale data is needed to map where a unified student with fixed active parameters hits representational crowding and diminishing returns.

---

## References

1. Rishabh Agarwal, Nino Vieillard, Yongchao Zhou, Piotr Stanczyk, Sabela Ramos, Matthieu Geist, and Olivier Bachem. **[On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649)**. ICLR 2024 / arXiv:2306.13649. — Introduces the GKD framework with forward KL, reverse KL, and generalized JSD on-policy distillation objectives to eliminate offline exposure bias.
2. Qwen Team. **[Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)**. arXiv:2505.09388, 2025. — Presents Qwen3's two-stage strong-to-weak on-policy distillation recipe and Table 21 measurements showing ~`1/10` GPU hours versus direct RL with higher pass@64 on `Qwen3-8B`.
3. Kevin Lu and Thinking Machines Lab. **[On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)**. Thinking Machines Lab: Connectionism, 2025-10-27. — Popularizes plugging per-token reverse-KL advantage (`log q - log p`) directly into RL pipelines and open-sources [`tinker-cookbook`](https://github.com/thinking-machines-lab/tinker-cookbook/tree/main/tinker_cookbook/recipes/distillation).
4. Xiaomi LLM-Core Team (Bangjun Xiao et al.). **[MiMo-V2-Flash Technical Report](https://arxiv.org/abs/2601.02780)**. arXiv:2601.02780, 2026. — Demonstrates three-stage MOPD, two-sided IS filtering, and default hybrid ORM advantage fusion (Eq. 7–9, Table 7) on a 309B-A15B frontier MoE.
5. Siyan Zhao, Zhihui Xie, Mengchen Liu, Jing Huang, Guan Pang, Feiyu Chen, and Aditya Grover. **[Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models](https://arxiv.org/abs/2601.18734)**. arXiv:2601.18734, 2026. — Introduces OPSD (single-model on-policy self-distillation using privileged reference solutions in context), achieving zero extra teacher memory and `4–8x` token efficiency over GRPO.
6. Wenkai Yang, Weijie Liu, Ruobing Xie, Kai Yang, Saiyong Yang, and Yankai Lin. **[Learning beyond Teacher: Generalized On-Policy Distillation with Reward Extrapolation](https://arxiv.org/abs/2602.12125)**. arXiv:2602.12125, 2026. — Proposes generalized OPD and ExOPD, using an extrapolation factor $\lambda > 1$ on the teacher-base log-probability difference.
7. GLM-5 Team (Aohan Zeng, Xin Lv, Zhenyu Hou, et al.). **[GLM-5: from Vibe Coding to Agentic Engineering](https://arxiv.org/abs/2602.15763)**. arXiv:2602.15763, 2026. — Details On-Policy Cross-Stage Distillation for the 744B model on `THUDM/slime` (§3.5, `group_size=1`, `batch_size=1024`) to recover forgetting across sequential RL stages.
8. Yaxuan Li, Yuxin Zuo, Bingxiang He, Jinqian Zhang, Chaojun Xiao, Cheng Qian, Tianyu Yu, Huan-ang Gao, Wenkai Yang, Zhiyuan Liu, and Ning Ding. **[Rethinking On-Policy Distillation of Large Language Models: Phenomenology, Mechanism, and Recipe](https://arxiv.org/abs/2604.13016)**. arXiv:2604.13016, 2026. — Analyzes standard OPD preconditions and failure modes: reasoning-mode alignment, information gain, 97%–99% overlap mass concentration, and offline SFT warm-up.
9. DeepSeek-AI. **[DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)**. arXiv:2606.19348, 2026. — Details replacing Mixed RL with 10+ specialist full-vocab exact reverse-KL OPD (§5.1.2), alongside final-layer hidden-state caching, teacher-sorted LM Head loading, TileLang fused KL kernels, and WAL-backed preemptible rollouts (§5.2.2–5.2.3).
10. Wenhan Ma, Jianyu Wei, Liang Zhao, Hailin Zhang, Bangjun Xiao, Lei Li, Qibin Yang, Bofei Gao, Yudong Wang, Rang Li, Jinhao Dong, Zhifang Sui, and Fuli Luo. **[MOPD: Multi-Teacher On-Policy Distillation for Capability Integration in LLM Post-Training](https://arxiv.org/abs/2606.30406)**. arXiv:2606.30406, 2026. — Controlled ablations on `Qwen3-30B-A3B` comparing MOPD against Mix-RL, Cascade RL, Off-Policy SFT, and Param-Merge.
11. Byeongho Heo, Jaehui Hwang, Sangdoo Yun, and Dongyoon Han (NAVER AI Lab). **[On-Policy Delta Distillation](https://arxiv.org/abs/2607.15161)**. arXiv:2607.15161, 2026 (open-source implementation [`naver-ai/opd2`](https://github.com/naver-ai/opd2)). — Introduces $\text{OPD}^2$ combining Delta Signal ($\log \pi_{T_{\mathrm{post}}} - \log \pi_{T_{\mathrm{base}}}$), expectation centering, and sign-agreement gating, outperforming standard OPD and ExOPD on Qwen3 and Gemma-4.
12. Kimi Team. **[Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653)**. arXiv:2607.24653, 2026. — Presents the 2.8T-A104B 9-specialist (domain x reasoning effort) MOPD consolidation objective (§4.1.3 Eq. 15), Partial Rollout compatibility, and unified MXFP4/MXFP8 QAT (§4.1.4).
13. MiniMax. **[MiniMax-M4: Scaling Model Intelligence Under Compute Constraints](https://arxiv.org/abs/2612.11484)**. arXiv:2612.11484, 2026. — Presents 2.74T 28-specialist scale-out-then-scale-in training, single-scalar CISPO-MOPD, Muon $\beta = 0.80$, staged horizon expansion, and Forge V2.0 Delta hot switching (detailed in [MiniMax-M4 Post-Training and RL Architecture](#/post/minimax-m4-rl-mopd-forge)).
14. Open-source post-training framework repositories: [**THUDM/slime**](https://github.com/THUDM/slime/tree/main/examples/on_policy_distillation), [**verl-project/verl-recipe**](https://github.com/verl-project/verl-recipe), [**PrimeIntellect-ai/prime-rl**](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/docs/algorithms.md), [**thinking-machines-lab/tinker-cookbook**](https://github.com/thinking-machines-lab/tinker-cookbook/tree/main/tinker_cookbook/recipes/distillation), and [**naver-ai/opd2**](https://github.com/naver-ai/opd2). — Reference repositories verified for Section 5.3.
