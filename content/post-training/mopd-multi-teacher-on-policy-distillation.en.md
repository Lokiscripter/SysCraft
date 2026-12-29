---
title: "On-Policy Distillation (OPD) and Multi-Teacher MOPD: Variants, Delta OPD, and Distributed Scoring"
subtitle: "Reverse-KL policy gradients, Delta OPD (OPD²), ExOPD, and multi-teacher consolidation in MiMo-V2-Flash, GLM-5, DeepSeek-V4, Kimi K3, and MiniMax-M4"
keywords: ["MOPD", "On-Policy Distillation", "KL Divergence", "Async RL", "Train-Infer Consistency"]
summary: "This article covers on-policy distillation in LLM post-training: reverse-KL policy gradients, Qwen3 strong-to-weak distillation, multi-teacher consolidation (MOPD) in MiMo-V2-Flash, GLM-5, DeepSeek-V4, Kimi K3, and MiniMax-M4, Delta OPD (OPD²), ExOPD, Hybrid OPD+RLVR, OPSD, and distributed scoring systems."
sourceUpdated: "2026-12-29"
---

When post-training expands to long chain-of-thought reasoning and multi-domain agents, one RL pool struggles to optimize math, software engineering, tool use, and general chat together. Trajectory lengths, reward scales, and sandbox latencies diverge across domains. Mixing them causes both gradient interference and cluster lockstep stalls.

**On-Policy Distillation (OPD)** addresses offline SFT exposure bias. The student samples its own rollouts, and a frozen teacher provides per-token reverse-KL supervision on those student-visited states. For multi-domain frontier models, teams extend this into **Multi-Teacher On-Policy Distillation (MOPD)**. Teams train domain RL specialists in parallel, freeze them as teachers, and merge their capabilities into one unified student.

Applying standard OPD to already-strong reasoning students or cross-base transfers exposes a different failure mode. Forcing the student to fit the teacher's entire distribution can degrade existing strengths. **Delta OPD ($\text{OPD}^2$)** and **ExOPD** strip the teacher's base prior to isolate post-training gains. **Hybrid OPD + RLVR** and **On-Policy Self-Distillation (OPSD)** address teacher ceilings and settings without a larger teacher.

> [!NOTE] Scope Across Related Posts on This Site
> [MiniMax-M4 Post-Training and RL](/post/minimax-m4-rl-mopd-forge) covers end-to-end engineering for one frontier model. That post details the 28-specialist setup, CISPO, FP4 quantization dead zones, Muon $\beta = 0.80$, staged horizon expansion curves, and Forge V2.0 Delta-RDMA hot switching. This article instead compares cross-lab OPD and MOPD methods, Delta OPD mathematics, and distributed scoring architectures, linking back to M4 and asynchronous RL posts where relevant.

---

## 1. Standard Single-Teacher OPD: Reverse-KL Objective, Estimation Granularities, and Failure Conditions

### 1.1 Why Offline Distillation, Mixed RL, and Parameter Merging Fail to Scale

Before OPD and MOPD, post-training capability transfer relied on offline supervised distillation (Off-Policy KD / SFT), multi-domain mixed RL, or weight-space parameter merging. Each method meets concrete limits on long-horizon, multi-domain tasks:

| Approach | Data Source & Optimization | Core Bottleneck | Engineering Behavior |
| :--- | :--- | :--- | :--- |
| **Offline Distillation / SFT** | Teacher pre-generates static trajectories $y \sim \pi_E$. Student minimizes cross-entropy or forward KL | **Exposure Bias**: Student trains only on teacher prefixes and never recovers from its own mistakes. Forward KL spreads mass across modes | One step off-distribution compounds at inference and erodes general instruction following and prior skills |
| **Multi-Domain Mixed RL** | Prompts from all domains share one RL rollout and update pool | **Cross-domain gradient interference + system lockstep**: Reward scales, sparsity, and sandbox latencies vary widely across domains. Slow tasks stall the pool | Trade-off regressions across math, code, and writing. A single flaky domain sandbox degrades the entire run |
| **Parameter Merging** | Teams train specialists independently, then combine weights via linear averaging or task arithmetic | RL pushes specialists outside a shared linearly connected basin. Linear combinations disrupt internal representations and MoE routing | Sensitive to merge weights and benchmarks with weak stability |
| **On-Policy Distillation (OPD / MOPD)** | Student generates its own rollouts $y \sim \pi_{\mathrm{roll}}$. Frozen teachers provide per-token reverse-KL supervision on student-visited states | Delivers **dense token-level signal** on the student's actual state distribution while decoupling domain sandboxes and reward scales | Combines low-forgetting on-policy dynamics with high sample efficiency and low multi-domain merge loss |

In `arXiv:2606.30406`, Xiaomi's LLM-Core team compared all four routes on `Qwen3-30B-A3B` under matched conditions. MOPD reached a normalized composite score of `0.937`. Math, code, and instruction following stayed within `[0.91, 0.95]`, a spread of only `0.044`. By contrast, Mix-RL scored `0.882`, Task Arithmetic reached `0.857` (recovering `73%` in math), and linear weight averaging dropped to `0.328`. Cascade RL (`0.57–0.98`) and Off-Policy SFT (`0.65–1.01`) showed severe cross-domain imbalance.

### 1.2 From GKD to Token-Level Reverse-KL Advantage: The Standard Single-Teacher OPD Recipe

Given prompt $x$ and prefix $h_t = (x, y_{<t})$ at step $t$, let the student and frozen teacher distributions over vocabulary $\mathcal{V}$ be $p_t(v) = \pi_\theta(v \mid h_t)$ and $q_t(v) = \pi_E(v \mid h_t)$.

**GKD (Generalized Knowledge Distillation, `arXiv:2306.13649`, Google DeepMind, ICLR 2024)** established online distillation on student-generated rollouts and unified three divergence objectives.

The first option is forward KL ($D_{\mathrm{KL}}(q_t \| p_t)$). It weights errors by the teacher distribution and exhibits mass-covering behavior. When student capacity is limited, forward KL places probability mass in low-density valleys between teacher modes.

The second option is reverse KL ($D_{\mathrm{KL}}(p_t \| q_t)$). It weights errors by the student distribution and exhibits mode-seeking behavior. The student concentrates on high-probability teacher modes and suppresses unsupported tokens. This behavior makes reverse KL the standard choice in post-training.

The third option is Generalized Jensen-Shannon Divergence (Generalized JSD). It interpolates between forward and reverse KL via $\beta \in (0, 1)$, which helps when the teacher-student capacity gap is large.

In post-training, reverse KL also has an **exact mathematical equivalence to a policy gradient**. Differentiating single-step reverse KL with respect to student parameters $\theta$ gives:

$$
\begin{aligned}
\nabla_\theta D_{\mathrm{KL}}\!\left(p_t \,\|\, q_t\right)
&= \nabla_\theta \sum_{v \in \mathcal{V}} p_t(v) \Big(\log p_t(v) - \log q_t(v)\Big) \\
&= \sum_{v \in \mathcal{V}} \nabla_\theta p_t(v) \Big(\log p_t(v) - \log q_t(v)\Big) + \underbrace{\sum_{v \in \mathcal{V}} p_t(v) \nabla_\theta \log p_t(v)}_{=\,\nabla_\theta \sum_v p_t(v) \,=\, \mathbf{0}} \\
&= \mathbb{E}_{v \sim p_t}\!\Big[\big(\log p_t(v) - \log q_t(v)\big)\,\nabla_\theta \log p_t(v)\Big]
\end{aligned}
$$

Because the score function has zero mean ($\sum_{v \in \mathcal{V}} p_t(v) \nabla_\theta \log p_t(v) = \mathbf{0}$), write $\Delta_t(v) = \log q_t(v) - \log p_t(v)$. The **negative gradient of reverse KL** equals a policy gradient update with token-level advantage $\operatorname{sg}[\Delta_t(y_t)]$:

$$
-\nabla_\theta D_{\mathrm{KL}}\!\left(p_t \,\|\, q_t\right)
= \mathbb{E}_{y_t \sim \pi_\theta(\cdot \mid h_t)}\!\Big[\operatorname{sg}\!\big(\log \pi_E(y_t \mid h_t) - \log \pi_\theta(y_t \mid h_t)\big)\,\nabla_\theta \log \pi_\theta(y_t \mid h_t)\Big]
$$

This identity supports two major single-teacher OPD implementations.

#### Thinking Machines Lab OPD (Oct 2025)

Engineers can integrate OPD without rewriting the training loop. They populate the PPO, GRPO, or CISPO advantage array with $\hat{A}_t = \operatorname{sg}[\log \pi_E(y_t \mid h_t) - \log \pi_\theta(y_t \mid h_t)]$ at each sampled token. Compared with sparse RL where one trajectory gets a single `0/1` outcome reward, dense per-token supervision reduces required gradient steps.

This formulation also removes GRPO's need to sample large response groups per prompt to estimate group-relative advantages. For example, GLM-5 (`arXiv:2602.15763` §3.5) sets `group_size = 1` and scales `batch_size = 1024` during OPD to maximize throughput.

#### Qwen3 Two-Stage Strong-to-Weak On-Policy Distillation (`arXiv:2505.09388`)

To compress thinking and non-thinking capabilities into `0.6B–8B` models, Qwen3 first runs offline logit alignment, then applies on-policy distillation. Table 21 of the technical report compares compute and accuracy on `Qwen3-8B` across math and code:

| `Qwen3-8B` Post-Training Recipe (Same Starting Point) | GPU Hours | AIME'24 (pass@64) | AIME'25 (pass@64) | MATH500 | LiveCodeBench v5 | GPQA-Diamond |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Off-Policy Distillation Starting Point** | — | `55.0` (`90.0`) | `42.8` (`83.3`) | `92.4` | `42.0` | `55.6` |
| **+ Direct RL** | `17,920` | `67.6` (`90.0`) | `55.5` (`83.3`) | `94.8` | `52.9` | `61.3` |
| **+ On-Policy Distillation (OPD)** | **`1,800` (`~1/10`)** | **`74.4` (`93.3`)** | **`65.5` (`86.7`)** | **`97.0`** | **`60.3`** | **`63.3`** |

OPD cuts compute by roughly `10x` and diverges from direct RL on pass@64. After nearly 18,000 GPU hours of direct RL, AIME'24/25 pass@64 stays flat at `90.0` and `83.3`. Pure RL mainly sharpens sampling probabilities inside the model's existing exploration envelope. Guided token by token by a stronger teacher, OPD lifts pass@64 to `93.3` and `86.7`, expanding the small model's reasoning reach.

### 1.3 Three Gradient Estimation Granularities and Failure Conditions of Standard OPD

Production systems estimate the reverse-KL gradient at three granularities, trading network bandwidth against gradient variance.

The first granularity is **1-sample Monte Carlo with advantage clipping**. The trainer computes only the scalar advantage $\hat{A}_t = \operatorname{clip}(\operatorname{sg}[\log q_t(y_t) - \log p_t(y_t)], -c_A^-, c_A^+)$ at the sampled token $y_t$. The teacher pool returns 1 scalar per token. Thinking Machines Lab, MiMo-V2-Flash, GLM-5, Kimi K3, and MiniMax-M4 all adopt this method.

The second granularity is **Top-$K$ truncated reverse KL**. The system aggregates reverse-KL gradients over the student's high-probability set $S_t = \operatorname{TopK}(p_t, K)$. Both Kimi K3 (§4.1.3) and MiniMax-M4 (§3.1) reported no clear speed or accuracy gain over 1-sample scalars under shared-SFT initialization and large batches. Top-$K$ still reduces sampling variance in cross-family, weak-student, or low-overlap settings.

The third granularity is **full-vocab exact reverse KL**. DeepSeek-V4 (§5.1.2) sums and differentiates over all $|\mathcal{V}|$ tokens. This removes sampling variance and transfers teacher probabilities across every unsampled alternative token. In exchange, the system requires hidden-state caching and fused kernels to bypass the full-vocabulary logits communication bottleneck (see Section 5.1).

> [!WARNING] The `+1` Tail-Leakage Issue in Top-K Reverse KL
> If you auto-differentiate the unnormalized truncated sum $\widetilde{D}_{\mathrm{KL}}^{(S_t)}(p_t \| q_t) = \sum_{v \in S_t} p_t(v)(\log p_t(v) - \log q_t(v))$, the partial derivative yields a constant $+1$: $\frac{\partial}{\partial p_t(v)}[p_t(v)(\log p_t(v) - \log q_t(v))] = \log p_t(v) - \log q_t(v) + 1$. Over the full vocabulary, $+1$ cancels because $\sum_{v \in \mathcal{V}} \nabla_\theta p_t(v) = \mathbf{0}$. On a proper subset $S_t \subsetneq \mathcal{V}$, however, $\sum_{v \in S_t} \nabla_\theta p_t(v) \neq \mathbf{0}$. The leftover $+1$ creates a spurious gradient that pushes probability mass out of $S_t$ into the vocabulary tail. When $p_t \approx q_t$, this error can invert the true gradient direction. Use the **stop-gradient score-function form** $-\sum_{v \in S_t} \operatorname{sg}[p_t(v)\Delta_t(v)] \nabla_\theta \log p_t(v)$, or renormalize explicitly over $S_t$ (or fold the remaining tail mass into one tail bucket).

Why does 1-sample OPD converge during homogeneous consolidation yet stall or regress with heterogeneous teachers or strong reasoning students? *Rethinking On-Policy Distillation* (`arXiv:2604.13016`) identifies two preconditions that motivate MOPD and Delta OPD.

The first precondition is **reasoning-mode alignment (support overlap)**. Let $\mathcal{O}_t = S_t \cap T_t$ be the intersection of student and teacher Top-$K$ candidates at prefix $h_t$. In converging OPD runs, a small overlapping set $\mathcal{O}_t$ holds `97%–99%` of total probability mass. Reverse KL boosts teacher-preferred overlapping tokens and pushes non-overlapping tokens out of Top-$K$. When reasoning styles diverge and initial overlap is low, student samples rarely hit high-probability teacher regions. A short offline SFT warm-up must align supports first, which is why frontier MOPD pipelines initialize **all domain specialists from the same SFT checkpoint**.

The second precondition is **genuine information gain without distribution conflict**. Even with aligned styles, standard OPD only pulls $\pi_\theta$ toward $\pi_E$'s local conditional distribution. In the paper's weak-to-strong reverse distillation experiment, distilling an RL-trained 1.5B student from an unreinforced 7B teacher of the same family erased the 1.5B student's RL gains. When the student already reasons well and the teacher carries a different base prior, fitting the teacher's full distribution harms existing student skills. **Delta OPD ($\text{OPD}^2$)** in Section 3 addresses this exact conflict.

![Comparison of OPD methods: signal flows and failure mitigations across standard single-teacher OPD, Delta OPD (OPD²), and multi-teacher MOPD](./assets/mopd-paradigm-flywheel-dynamics.svg)

---

## 2. Multi-Teacher On-Policy Distillation (MOPD): Scale-Out-Then-Scale-In Consolidation

### 2.1 Formal Objective and Two Engineering Scaling Boundaries

When post-training shifts from single-teacher compression to merging multiple vertical RL specialists, OPD extends to **MOPD (Multi-Teacher On-Policy Distillation)**. The three-stage workflow starts from a shared general SFT checkpoint. Next, $N$ domain specialists fork from that checkpoint and run domain-specific RL (RLVR, sandboxed agent RL, rubric GRM) in parallel. Finally, the team freezes all specialists as teachers while one student samples on-policy and routes each prompt to its matching domain teacher $\pi_{E_d}$:

$$
\mathcal{L}_{\mathrm{MOPD}}(\theta)
= \sum_{d=1}^{N} w_d \, \mathbb{E}_{x \sim \mathcal{D}_d,\; y \sim \pi_{\mathrm{roll}}(\cdot \mid x)}
\left[
\frac{1}{|y|} \sum_{t=1}^{|y|}
\widehat{D}_{\mathrm{KL}}\!\Big(\pi_\theta(\cdot \mid x, y_{<t}) \,\Big\|\, \pi_{E_d}(\cdot \mid x, y_{<t})\Big)
\right]
$$

Scaling this objective to 100B–trillion parameters, 100K-token agent trajectories, and semi-asynchronous clusters exposes two engineering boundaries.

#### Long-Horizon Context Drift and Staged Horizon Expansion

In multi-turn tool use or long chain-of-thought tasks, small early student mistakes grow through environment feedback. The trajectory tail then enters out-of-distribution (OOD) states that the frozen teacher never saw. Teacher log-probs on OOD tails carry systematic context bias that overwhelms clean prefix gradients under token averaging.

**MiniMax-M4** (`arXiv:2612.11484`) validated **Staged Horizon Expansion** at production scale. Truncating rollout and teacher scoring to `32K` early on closes over `80%` of the score gap using `10%–15%` of full-horizon compute. Expanding selectively to `64K / 128K+` by domain then matches or exceeds single-domain specialists in under `40%` of full-horizon compute. Training full-length from step 0 spends over `2.5x` compute and still trails the specialist score (curves and details in [MiniMax-M4 §3.3](/post/minimax-m4-rl-mopd-forge)).

#### Effective Token Gradient Share Distortion and Semi-Async Stabilization

Under token-averaged losses, the configured prompt sampling weight $w_d^{\mathrm{prompt}}$ does not equal the true backward gradient share $w_d^{\mathrm{grad}}$. Each prompt contributes an expected effective token count of $\bar{L}_d^{\mathrm{eff}} = \bar{L}_d^{\mathrm{raw}} \cdot r_d^{\mathrm{keep}} \cdot r_d^{\mathrm{trunc}}$ (raw mean length times sandbox/timeout survival rate times truncation retention ratio). True gradient share scales as $w_d^{\mathrm{grad}} \propto w_d^{\mathrm{prompt}} \cdot \bar{L}_d^{\mathrm{eff}}$.

Mixing multi-thousand-token math prompts with 100K-token repository tasks at similar prompt ratios lets long-trajectory domains absorb almost all gradient budget and cause short-domain forgetting. Trainers must calibrate sampling weights inversely to a moving average of $\bar{L}_d^{\mathrm{eff}}$, or bucket-normalize losses per domain.

Because MOPD still separates rollout policy $\pi_{\mathrm{roll}}$ from training policy $\pi_\theta$ in a semi-async loop, systems need off-policy stabilization. Teams pair MOPD with two-sided IS filtering (MiMo-V2-Flash Eq. 8, GLM-5, [SIS](/post/selective-importance-sampling-off-policy-rl), [Score Centering](/post/score-centering-off-policy-rl-gradient)) or bitwise train-inference alignment plus optimizer tuning (such as lowering Muon momentum $\beta$ from `0.95` to `0.80` in [MiniMax-M4 §3.2 & §5.4](/post/minimax-m4-rl-mopd-forge)).

### 2.2 Production MOPD Across Five Frontier Models and Method Comparison

Five frontier MoE technical reports adopt OPD or MOPD for post-training consolidation. They differ in teacher organization, supervision granularity, and system decoupling.

#### MiMo-V2-Flash (Xiaomi LLM-Core, `arXiv:2601.02780`, `arXiv:2606.30406`)

MiMo-V2-Flash (309B total / 15B active, 5:1 SWA+Global hybrid attention with MTP) is an early public deployment of the three-stage "general SFT -> domain RL specialists -> MOPD" pipeline. Its objective applies two-sided train-infer IS weights $w_t(\theta)$ to drop mismatched tokens outside $[\epsilon_{\mathrm{low}}, \epsilon_{\mathrm{high}}]$ (Eq. 8). By default, it also **sums 1-sample MOPD advantage directly with outcome reward model (ORM / GRPO) advantage** (Eq. 9, see Section 4.1).

In Table 7, post-MOPD scores match or exceed the best single-domain RL teachers. AIME 2025 rises from `89.3` to `94.1` (teacher `93.9`), HMMT Feb. 2025 from `76.9` to `84.4` (teacher `82.6`), LiveCodeBench from `77.5` to `83.2` (teacher `82.6`), SWE-Bench Verified from `67.8` to `73.4` (teacher `74.2`), and Tau2-Bench from `75.9` to `80.3` (teacher `79.6`). General benchmarks such as MMLU-Pro rise from `84.7` to `84.9`.

#### GLM-5 (Zhipu, `arXiv:2602.15763` §3.5)

GLM-5 is a 744B DSA sparse-attention model trained via sequential multi-stage RL (Reasoning RL -> Agentic RL -> General RL). Later stages can overwrite earlier skills, so the team appends **On-Policy Cross-Stage Distillation** at the end.

The pipeline uses final checkpoints from earlier stages (SFT, Reasoning RL, General RL) as teachers and mixes their prompt pools proportionally. It reuses `THUDM/slime`'s asynchronous GRPO loop, substituting the advantage with $\hat{A}_{i,t} = \operatorname{sg}[\log(\pi_{\theta_{\mathrm{teacher}}}^{\mathrm{infer}}(y_{i,t} \mid x, y_{i,<t}) / \pi_\theta^{\mathrm{train}}(y_{i,t} \mid x, y_{i,<t}))]$ (Eq. 2). The run sets `group_size = 1` and `batch_size = 1024`. The report notes plans to move teacher scoring from the inference engine to the training engine (using MLA's MQA inference mode uniformly) to remove residual backend kernel differences.

#### DeepSeek-V4 (`arXiv:2606.19348` §5.1.2 & §5.2.2)

DeepSeek-V4 covers 1.6T-A49B (Pro) and 284B-A13B (Flash) 1M-context CSA/HCA models (see [DeepSeek-V4 Hybrid Attention Architecture](/post/deepseek-v4-csa-hca-hybrid-attention)). It replaces V3.2's Mixed RL with multi-teacher OPD.

The team trains over 10 independent specialists covering math, code, agent tasks, instruction following, and three reasoning-effort tiers (`Non-think / Think High / Think Max`). The actor acts as rubric GRM alongside 100K concurrent DSec sandboxes. During consolidation, DeepSeek-V4 **replaces 1-sample MC with full-vocabulary exact reverse KL** ($\mathcal{L}_{\mathrm{OPD}}(\theta) = \sum_{i=1}^N w_i D_{\mathrm{KL}}(\pi_\theta \| \pi_{E_i})$) to avoid high sampling variance over large vocabularies. Final-layer hidden-state caching, teacher-sorted batched LM Head loading, and a fused TileLang exact-KL kernel keep memory and bandwidth manageable at trillion-parameter scale.

#### Kimi K3 (Moonshot AI, `arXiv:2607.24653` §4.1.3 & §4.1.4)

Kimi K3 is a 2.8T-A104B native-multimodal 1M-context MoE using KDA, Attention Residuals, and Stable LatentMoE. Its pipeline runs SFT, parallel RL specialists across domains and effort tiers, and MOPD consolidation. The team trains 9 RL specialists $\pi_{\mathrm{teacher}}^{(d, e)}$ over three effort levels $e \in \{\mathrm{low}, \mathrm{high}, \mathrm{max}\}$, then merges them with symmetrically clipped 1-sample token advantages:

$$
r_{\mathrm{opd}}^{d}(y_t \mid e, x, y_{<t})
= \operatorname{clip}\!\left(
  \operatorname{sg}\!\left(\log \frac{\pi_{\mathrm{teacher}}^{(d,e)}(y_t \mid x, y_{<t})}{\pi_\theta(y_t \mid e, x, y_{<t})}\right),
  -R_{\max}, R_{\max}
\right)
$$

Because per-token dense rewards do not wait for full trajectory completion, they compose directly with Partial Rollout training. The team tested Top-$K$ distillation targets and saw no significant gain over 1-sample under their setup. SFT, RL, and MOPD all run MXFP4-weight / MXFP8-activation QAT with identical quantization across rollout and trainer to prevent train-infer mismatch.

#### MiniMax-M4 (`arXiv:2612.11484` §3 & §5)

MiniMax-M4 uses a 2.74T-parameter, 28-specialist multi-round "scale-out then scale-in" pipeline. With shared-SFT initialization and bitwise train-inference alignment, it feeds a clipped 1-sample scalar advantage directly into CISPO. Key engineering controls include **Muon $\beta = 0.80$** to curb semi-async momentum overshoot and **32K -> 64K/128K+ staged horizon expansion**. Forge V2.0 also adds **10-second Delta-RDMA hot switching across 40 teachers** (see [MiniMax-M4 Post-Training and RL](/post/minimax-m4-rl-mopd-forge)).

The table below compares single-teacher, frontier multi-teacher, and delta/self-distillation designs:

| Method / Frontier Model | Teacher Setup | Supervision Objective / Advantage | Return Granularity | Primary Problem Solved & Use Case |
| :--- | :--- | :--- | :--- | :--- |
| **GKD** (`2306.13649`) | Single teacher | Forward / Reverse KL / Generalized JSD | Full-vocab distribution | Established student self-sampling to overcome exposure bias |
| **Qwen3 OPD** (`2505.09388`) | Single frontier teacher | Off-Policy Logits + On-Policy KL | Vocab logit alignment | Strong-to-weak compression (0.6B–8B), `~1/10` RL compute with higher pass@64 |
| **Thinking Machines OPD** (`2025-10`) | Single teacher | $\log \pi_T - \log \pi_\theta$ directly as RL advantage | 1-sample token scalar | Drop-in integration into RL engines with high sample efficiency and low forgetting |
| **MiMo-V2-Flash / MOPD** (`2601.02780` / `2606.30406`) | Multi-domain RL specialists | Reverse-KL advantage **+ $\alpha \hat{A}_{\mathrm{ORM}}$** + two-sided IS filter | 1-sample token scalar | 309B-A15B multi-domain consolidation beating best single-domain teachers on several benchmarks |
| **GLM-5 Cross-Stage OPD** (`2602.15763`) | Prior-stage final checkpoints | $\log(\pi_T^{\mathrm{infer}} / \pi_\theta^{\mathrm{train}})$, `group_size=1` | 1-sample token scalar | Fast recovery of forgotten skills after 744B sequential multi-stage RL (`slime`) |
| **DeepSeek-V4 OPD** (`2606.19348`) | 10+ domain x effort specialists | Weighted full-vocab reverse KL $\sum_i w_i D_{\mathrm{KL}}(\pi_\theta \| \pi_{E_i})$ | **Full-vocab exact KL** (hidden-state cache) | 1.6T / 1M full replacement for Mixed RL with zero sampling variance across high-entropy domains |
| **Kimi K3 MOPD** (`2607.24653`) | 9 specialists (3 domains x 3 efforts) | Symmetrically clipped 1-sample $\log(\pi_T^{(d,e)} / \pi_\theta)$ | 1-sample token scalar | 2.8T / 1M compatible with Partial Rollout and unified MXFP4/FP8 QAT |
| **MiniMax-M4 MOPD** (`2612.11484`) | 28–40 domain specialists | Clipped 1-sample log-diff plugged into CISPO | 1-sample token scalar | 2.74T multi-round consolidation + Muon $\beta=0.80$ + staged expansion + Delta hot switching |
| **Delta OPD ($\text{OPD}^2$)** (`2607.15161`) & **ExOPD** (`2602.12125`) | **$T_{\mathrm{post}} + T_{\mathrm{base}}$ pair** | Base-stripped delta $\log \pi_{T_{\mathrm{post}}} - \log \pi_{T_{\mathrm{base}}}$ + centering/gating or extrapolation | Top-$K$ centered scalar / scalar pair | Improving strong reasoning students and cross-family/cross-base transfer without dragging base priors |
| **OPSD** (`2601.18734`) | **Single model w/ privileged context** | $\pi_\theta(\cdot \mid x, y^\star)$ supervising $\pi_\theta(\cdot \mid x)$ | Per-token reverse KL | Zero extra teacher memory and `4–8x` token efficiency over GRPO using reference solutions |

The main engineering split sits between DeepSeek-V4 and the other four frontier models. MiMo-V2-Flash, GLM-5, Kimi K3, and MiniMax-M4 rely on shared base checkpoints, alignment or IS filtering, and large batches to compress teacher feedback to one scalar per token. That choice reserves bandwidth for more concurrent teachers and longer contexts. DeepSeek-V4 invests in final-layer hidden-state caching and a fused TileLang kernel to obtain zero-variance full-vocab reverse KL, which increases stability when specialist distributions diverge further apart.

---

## 3. Delta OPD ($\text{OPD}^2$) and Implicit Reward Extrapolation: Transferring Only the Post-Training Net Gain

### 3.1 Why Standard OPD Degrades Strong Reasoning Students or Cross-Base Transfers

In all five frontier MOPD systems above, the student and specialists share the **exact same pre-trained base and SFT checkpoint**, so their linguistic priors and token preferences match. Outside that homogeneous loop—for example, distilling a newer reasoning teacher into a small model that has **already undergone strong reasoning post-training** (such as `Qwen3-4B/8B Thinking` or `Gemma-4-E4B-it`)—standard OPD often causes regressions.

Standard OPD's signal $\log \pi_{T_{\mathrm{post}}}(y_t \mid h_t) - \log \pi_\theta(y_t \mid h_t)$ pulls the student toward the teacher's **entire conditional distribution** $\pi_{T_{\mathrm{post}}}$. Any post-trained teacher mixes two distinct factors. The first is its **pre-training base prior and style ($\pi_{T_{\mathrm{base}}}$)**, including vocabulary habits, phrasing style, and scale-specific knowledge boundaries. The second is its **post-training reasoning delta**, meaning the decomposition, backtracking, verification, and solving skills learned during SFT and RL.

When the student already reasons well or sits on a different base model, pushing $\pi_\theta \to \pi_{T_{\mathrm{post}}}$ drags the student's base manifold toward the teacher's pre-training prior. NAVER AI Lab's *On-Policy Delta Distillation* (`arXiv:2607.15161`) measured this drop directly. Averaged across 7 math benchmarks in Qwen3 Thinking Mode, standard OPD drops `Qwen3-1.7B` from `59.2` to `57.1`, `Qwen3-4B` from `73.3` to `70.9`, and `Qwen3-8B` from `73.7` to `72.2`. On `Gemma-4-E4B-it`, standard OPD drops average code score from `55.2` to `36.9`.

### 3.2 Delta Signal, the Implicit Reward Identity, and Two Mainstream Realizations

To transfer only the teacher's post-training net gain while stripping its pre-training prior, use the **optimal policy identity for KL-constrained RL**. For $\max_\pi \mathbb{E}_{y \sim \pi}[r(x, y)] - \beta D_{\mathrm{KL}}(\pi \| \pi_{\mathrm{base}})$, the optimal policy satisfies $\pi^*(y \mid x) \propto \pi_{\mathrm{base}}(y \mid x)\exp(r(x, y)/\beta)$. Taking logs token by token shows that the teacher's **implicit reward** from post-training is proportional to the log-probability gap between the post-trained teacher and its pre-trained base:

$$
R_t^{\Delta}(y_t \mid h_t) = \log \pi_{T_{\mathrm{post}}}(y_t \mid h_t) - \log \pi_{T_{\mathrm{base}}}(y_t \mid h_t)
$$

However, **using raw $R_t^{\Delta}$ directly as a policy gradient advantage does not converge**. The cause is direct: $R_t^{\Delta}$ does not include student probability $\pi_\theta$. Even if the student already assigns probability `0.95` or `0.99` to a high-delta token, any $R_t^{\Delta} > 0$ keeps pushing it toward `1.0`. The student then collapses onto a one-hot spike on the argmax-delta token, lacking a valid fixed point at $\pi_\theta = \pi_{T_{\mathrm{post}}}$ and diverging late in training.

Two methods construct a stable convergence point for the Delta signal.

#### 1. $\text{OPD}^2$ (On-Policy Delta Distillation, NAVER AI Lab, `arXiv:2607.15161`)

$\text{OPD}^2$ keeps the pure Delta reward while restoring a fixed point through **Expectation Centering** and **Joint Conditioning**.

First, apply expectation centering under the student distribution. Subtracting a prefix-only baseline dependent on $h_t$ keeps the expected policy gradient unbiased and centers the signal at zero mean. The trainer subtracts the conditional expectation under the student distribution (truncated in practice to the student's Top-$K$ with $K = 1024$ to bound memory) from both the standard OPD signal and the Delta signal:

$$
A_t^{\mathrm{OPD}} = \Big(\log \pi_{T_{\mathrm{post}}}(y_t \mid h_t) - \log \pi_\theta(y_t \mid h_t)\Big) - \mathbb{E}_{\tilde{y}_t \sim \pi_\theta(\cdot \mid h_t)}\!\Big[\log \pi_{T_{\mathrm{post}}}(\tilde{y}_t \mid h_t) - \log \pi_\theta(\tilde{y}_t \mid h_t)\Big]
$$

$$
A_t^{\Delta} = R_t^{\Delta}(y_t \mid h_t) - \mathbb{E}_{\tilde{y}_t \sim \pi_\theta(\cdot \mid h_t)}\!\Big[\log \pi_{T_{\mathrm{post}}}(\tilde{y}_t \mid h_t) - \log \pi_{T_{\mathrm{base}}}(\tilde{y}_t \mid h_t)\Big]
$$

Second, apply sign-agreement gating with standard OPD. The trainer applies the update only when Delta advantage $A_t^{\Delta}$ and standard OPD advantage $A_t^{\mathrm{OPD}}$ share the **same sign**, and zeroes it when they disagree:

$$
A_t^{D^2} =
\begin{cases}
A_t^{\Delta}, & \text{if } A_t^{\Delta} \cdot A_t^{\mathrm{OPD}} > 0 \\
0, & \text{otherwise}
\end{cases}
$$

This gate solves both failure modes. As the student approaches the teacher ($\pi_\theta \to \pi_{T_{\mathrm{post}}}$), $A_t^{\mathrm{OPD}} \to 0$ and the gate closes to prevent overshoot. When the teacher pushes a token solely due to base-prior differences opposing the post-training delta, sign disagreement filters that push out. The trainer keeps only joint descent directions representing unmatched post-training gain, then plugs $A_t^{D^2}$ into standard clipped GRPO or PPO. For short 100-step runs, the paper sets reference KL $\beta = 0$ with no reference model.

#### 2. ExOPD / G-OPD (Reward Extrapolation OPD, `arXiv:2602.12125`)

From generalized KL-constrained RL, ExOPD treats standard OPD as a `1:1` ratio between implicit reward weight and KL regularization weight. Introducing the teacher base $\pi_{T_{\mathrm{base}}}$ and an extrapolation factor $\lambda > 1$ (commonly $\lambda = 1.25$) yields:

$$
A_t^{\mathrm{ExOPD}}
= \lambda \Big(\log \pi_{T_{\mathrm{post}}}(y_t \mid h_t) - \log \pi_{T_{\mathrm{base}}}(y_t \mid h_t)\Big)
- \Big(\log \pi_\theta(y_t \mid h_t) - \log \pi_{T_{\mathrm{base}}}(y_t \mid h_t)\Big)
$$

At $\lambda = 1$, $\log \pi_{T_{\mathrm{base}}}$ cancels out and the formula reduces to standard OPD. For $\lambda > 1$, it adds an extrapolated reward term $(\lambda - 1) R_t^{\Delta}$ while the trailing $-\log \pi_\theta$ term supplies entropy regularization and a convergence anchor. ExOPD can push a student slightly beyond a single teacher in multi-expert merging and reasoning distillation, though on strong thinking students it is less robust than sign-gated $\text{OPD}^2$.

### 3.3 Empirical Results and Engineering Trade-Offs of Dual-Teacher Serving

`arXiv:2607.15161` benchmarked standard OPD, ExOPD ($\lambda=1.25$), and $\text{OPD}^2$ on `Qwen3` (1.7B / 4B / 8B, Non-Think and Think modes, with `Qwen3-4B / 30B-A3B` and their bases as teachers) and `Gemma-4-E4B-it` (teacher `Gemma-4-31B-it`, base `Gemma-4-31B`). All runs used a 100-step multi-domain mix (1:1:1 Math / Science / Code):

| Model & Mode | Metric | Baseline | + Standard OPD | + ExOPD ($\lambda=1.25$) | + **$\text{OPD}^2$ (Delta OPD)** |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Qwen3-4B (Non-Think)** | Math / Code / Science Avg | `45.8 / 22.1 / 40.0` | `64.0 / 31.4 / 47.2` | `66.4 / 37.2 / 47.8` | **`70.3 / 40.1 / 50.5`** |
| **Qwen3-1.7B (Think)** | Math / Code / Science Avg | `59.2 / 29.3 / 40.1` | `57.1 / 32.4 / 41.7` (Math drop) | `58.4 / 37.1 / 42.2` | **`62.7 / 40.4 / 43.4`** |
| **Qwen3-4B (Think)** | Math / Code / Science Avg | `73.3 / 48.7 / 51.3` | `70.9 / 46.4 / 48.4` (all 3 drop) | `72.3 / 49.2 / 49.0` | **`74.8 / 50.8 / 51.5`** |
| **Qwen3-8B (Think)** | Math / Code / Science Avg | `73.7 / 50.8 / 53.0` | `72.2 / 50.7 / 50.9` (all 3 drop) | `73.6 / 54.0 / 52.0` | **`75.9 / 57.8 / 54.6`** |
| **Gemma-4-E4B-it (Think)** | Math / Code / Science Avg | `60.6 / 55.2 / 47.0` | `58.9 / 36.9 / 39.0` (steep drop) | `65.3 / 45.1 / 47.3` | **`67.8 / 49.5 / 48.8`** |

The numbers (from `arXiv:2607.15161` Tables 2–7) confirm the Delta signal's effect. In Non-Think mode, `Qwen3-4B + OPD²` reaches `70.3` average math, beating `Qwen3-8B + ExOPD` (`67.8`). On strong Thinking models and `Gemma-4-E4B-it`, standard OPD drops across domains (`Gemma-4-E4B-it` code falls from `55.2` to `36.9`). By contrast, $\text{OPD}^2$ improves Math (`Gemma-4-E4B-it` AIME24 `51.7 -> 69.2`, `Qwen3-8B` HMMT25 `44.3 -> 52.3`) and Science while retaining far more native coding skill.

In deployment, Delta OPD and ExOPD add forward scoring from both the post-trained teacher $\pi_{T_{\mathrm{post}}}$ and its pre-trained base $\pi_{T_{\mathrm{base}}}$. $\text{OPD}^2$ also requires Top-$K = 1024$ conditional expectation reduction. Wall-clock overhead stays far below 2x. Table 9 of `arXiv:2607.15161` on an 8x H100 node reports total overhead of **`+24%–28%`** over standard OPD for Qwen3-1.7B/4B/8B (`7.6h -> 9.6h` on 8B) and **`+8%`** on `Gemma-4-E4B` (`12.7h -> 13.8h`). Autoregressive rollout decoding and student backward dominate runtime, whereas $T_{\mathrm{base}}$ executes pure batched prefill.

Four engineering constraints govern Delta OPD deployments.

First, pair the base model and chat template strictly. $T_{\mathrm{post}}$ and $T_{\mathrm{base}}$ must share the exact same pre-trained architecture and vocabulary. Both models must score using the same chat-template prefix (`naver-ai/opd2` renders both with the teacher template).

Second, optimize dual-teacher prefill cost. Serving two full-parameter replicas doubles teacher prefill compute. When $T_{\mathrm{post}}$ and $T_{\mathrm{base}}$ relate via LoRA or compressed delta weights, share base weights and KV storage in one pool, or pipeline both forwards in batched requests.

Third, retain a reference anchor on long or cross-base runs. `arXiv:2607.15161` observed overfitting on longer runs and therefore set $\beta = 0$ with early stopping at 100 steps. When extending Delta OPD to long multi-domain runs or cross-family transfers, add a small KL anchor to the initial student $\pi_{S_{\mathrm{ref}}}$ to prevent manifold drift.

Fourth, localize Top-$K$ expectation reductions. In disaggregated teacher pools, compute $\text{OPD}^2$'s Top-$K$ expectation centering on the scoring side (or co-located with student logp reduction). Send only the single scalar $A_t^{D^2}$ back to the trainer instead of a `1024`-element float vector per token.

---

## 4. Practical Hybrid Variants: Hybrid OPD + RLVR and On-Policy Self-Distillation (OPSD)

Two lightweight composite variants address two common questions: how to surpass the teacher ceiling, and how to distill when no larger teacher exists.

### 4.1 Hybrid OPD + RLVR: Breaking the Teacher Ceiling and Bridging Cross-Specialist Composition

Pure OPD and MOPD are bounded by teacher performance, and single-domain routing rarely supervises tasks that combine multiple domains. Teams combine OPD with verifiable RL (RLVR / ORM) in two ways.

The first pattern is **same-stage additive advantage fusion**. **MiMo-V2-Flash** (`arXiv:2601.02780` §4.4, Eq. 9) uses this as its default. It adds per-token reverse-KL advantage to sequence-level outcome advantage (such as GRPO's group advantage $\hat{A}_{\mathrm{ORM}}$):

$$
\hat{A}_{\mathrm{MOPD}, t}
= \operatorname{sg}\!\left[\log \frac{\pi_{\mathrm{domain}_x}(y_t \mid x, y_{<t})}{\pi_\theta(y_t \mid x, y_{<t})}\right]
+ \alpha \hat{A}_{\mathrm{ORM}}
$$

Teacher feedback acts as dense shaping reward early in training to accelerate convergence and limit forgetting. Outcome rewards then let the student discover stronger solutions later. MiMo-V2-Flash beats its best single-domain teachers on AIME 2025 (`94.1` vs. `93.9`) and HMMT Feb. 2025 (`84.4` vs. `82.6`) using this combined signal.

The second pattern is **staged alternation (MOPD consolidation followed by lightweight composite RLVR)**. After merging domain specialists, teams run a short verifiable mixed-RL stage on composite long-horizon tasks that chain code repair, terminal use, and domain analysis (addressing the cross-specialist composition boundary in [MiniMax-M4 §6.3](/post/minimax-m4-rl-mopd-forge)). That stage bridges cross-skill transitions no single-domain teacher covers.

### 4.2 OPSD (On-Policy Self-Distillation): Privileged-Context Self-Distillation With Zero Extra Teacher Memory

When a team has no stronger external teacher but owns a reasoning dataset with verified reference solutions $y^\star$, **OPSD (On-Policy Self-Distillation, *Self-Distilled Reasoner*, `arXiv:2601.18734`)** avoids extra teacher parameters.

A single model $\pi_\theta$ plays both student and teacher, differing only in input context. The **student** sees only the raw problem $x$ and samples on-policy trajectories $y \sim \pi_\theta(\cdot \mid x)$. The **conditioned teacher** uses the exact same weights under stop-gradient and receives the privileged reference solution $y^\star$ in context (prompted to understand the solution and answer in its own style). It scores the student's trajectory with $\pi_\theta(y_t \mid x, y^\star, y_{<t})$ and minimizes per-token reverse KL.

OPSD requires zero separate teacher cluster and zero extra parameter memory. Across math reasoning benchmarks, the paper reports **`4–8x` token efficiency over GRPO** and higher accuracy than offline SFT. Its precondition is specific: the model must already possess strong in-context comprehension and "rationalization" ability, and the dataset must include clean reference traces or verifiable solutions. OPSD fits small-to-mid-sized models on well-annotated reasoning corpora, rather than replacing frontier multi-domain MOPD.

---

## 5. MOPD Distributed System Architecture and Open-Source Ecosystem

Once teacher count grows to `10–40`, model scale reaches tens of billions to trillions of parameters, and sequences span thousands to hundreds of thousands of tokens, bottlenecks move away from the loss function. Cluster performance then depends on **multi-teacher scoring throughput, cross-node supervision bandwidth, and P/D load matching**.

![Distributed multi-teacher MOPD system topology: heterogeneous P/D student rollout pool, disaggregated multi-teacher prefill pool (including Delta dual-teacher and hidden-state cache paths), and policy update engine](./assets/mopd-multi-teacher-system-topology.svg)

### 5.1 Disaggregated Multi-Teacher Prefill Pool and Supervision Bandwidth Cost

Multi-teacher scoring deploys either as **co-located time-sharing** or as a **disaggregated multi-teacher prefill pool**. Co-location avoids cross-pool idle gaps on small clusters (8 to a few dozen GPUs), but weight swapping stalls as teacher count rises. Clusters above ~100 GPUs typically use disaggregated scoring pools. **MOPD's central system benefit over standard RL is that frozen teachers run zero autoregressive decoding and mount no sandboxes.** Every scoring call is compute-dense batched prefill.

Under a disaggregated pool, supervision traffic back to the trainer varies by orders of magnitude across return granularities. Assuming $|\mathcal{V}| = 128{,}000$, hidden size $d = 7{,}168$, and BF16 (2 bytes), per-token transfer costs compare as follows:

| Return Mode | Raw Transfer / Cache per Token | Single 16K Sequence | Teacher Compute Profile | Representative Systems & Use Cases |
| :--- | :---: | :---: | :--- | :--- |
| **1-Sample Scalar $\log \pi_{E_d}(y_t)$** | **`4 B`** (FP32) | **`64 KB`** | 1x Teacher Prefill | Near-zero bandwidth pressure. Used in MiMo-V2-Flash, GLM-5, Kimi K3, MiniMax-M4 |
| **Delta Dual-Teacher ($T_{\mathrm{post}} + T_{\mathrm{base}}$)** | **`4–8 B`** (scalar pair or locally reduced scalar) | **`64–128 KB`** | 2x Teacher Prefill ($T_{\mathrm{post}}$ + $T_{\mathrm{base}}$) | $\text{OPD}^2$ should reduce Top-$K=1024$ expectation on the scoring side to avoid shipping Top-$K$ vectors |
| **Top-$K$ Sparse Distribution (e.g., $K = 64$)** | **`384 B`** (64 x (4B ID + 2B logp)) | **`6 MB`** | 1x Teacher Prefill | Cuts variance for cross-family or low-overlap setups (guard against `+1` tail leak) |
| **Raw Full-Vocab Logits** | **`256 KB`** (128K x 2B) | **`4.0 GB`** | 1x Teacher Prefill | Infeasible for cross-node transfer or disk persistence |
| **Final-Layer Hidden Cache + On-the-Fly LM Head** | **`14 KB`** (7168 x 2B) | **`224 MB`** (**18.3x** smaller) | 1x Teacher Prefill + teacher-sorted Head load + fused KL kernel | **DeepSeek-V4** §5.2.2: exact full-vocab reverse KL with zero sampling variance |

DeepSeek-V4 solves trillion-scale full-vocab scoring without transferring raw logits. Teacher weights reside in centralized distributed storage and stream in on demand via ZeRO-style sharding to bound I/O and DRAM pressure. Caching only final-layer hidden states cuts data movement by `18.3x`. During training dispatch, the trainer **sorts samples by teacher ID** so each mini-batch loads each teacher's LM Head once. At most 1 teacher head sits in HBM at a time with asynchronous load and unload, while a custom TileLang fused kernel computes exact reverse KL on the fly.

### 5.2 Multi-Teacher Hot Switching, Fault Tolerance, and Heterogeneous P/D Scheduling Under Skewed Traffic

Large multi-domain MOPD clusters handle three operational problems.

#### Multi-Teacher Weight Reuse and Hot Switching

Request rates and sequence lengths skew sharply across domains. Dedicated replicas per teacher waste GPUs on cold domains, while naive full-model reloads cut throughput.

Two mechanisms address this skew. **Teacher-Sorted Micro-Batching** (DeepSeek-V4) lowers switching from per-request to once per batch. When all specialists share an SFT base, instances keep base weights resident and fetch only **LoRA adapters or compressed delta weights**. MiniMax-M4 Forge V2.0 pairs a distributed memory pool with RDMA to swap 3T specialists in under 10 seconds, using Windowed-FIFO scheduling to prevent head-of-line blocking (see [MiniMax-M4 §5.3](/post/minimax-m4-rl-mopd-forge)).

#### Preemptible Rollouts and Length-Bias-Free Fault Recovery

When preemption or hardware faults interrupt long-horizon agent trajectories, **do not drop and resample them from scratch**. DeepSeek-V4 (§5.2.3) shows the statistical bias: short sequences survive interruptions far more often than long ones. Restarting aborted requests skews the training pool toward short responses and teaches the model to shorten outputs.

Each request maintains a **token-level write-ahead log (WAL)**. On preemption, the system checkpoints the KV cache and WAL to resume from the exact cutoff. Even after a hard node failure, another worker rebuilds the prefill KV cache from persisted WAL tokens and preserves the original length distribution.

#### Adaptive Heterogeneous P/D Scheduling

Multi-turn tool use and teacher scoring are prefill-bound and spend most latency in batch queues at high concurrency. Long chain-of-thought math and coding rollouts are decode-bound, and the `P:D` ratio shifts across training stages and context windows. Post-training inference pools organize concurrency and admission policies across three coordinated layers.

First, **inter-group task-aware routing** splits instances into **Group A (prefill-optimized)** and **Group B (decode-optimized)**. The router estimates remaining session latency $\widehat{T}(s, g) = \sum_{r=1}^{\widehat{R}_s} (\widehat{Q}_P + \widehat{T}_P + \widehat{T}_{\mathrm{KV}} + \widehat{Q}_D + \widehat{T}_D)_{s,g,r}$ from historical length and turn priors plus live queue depth. It then reserves placement atomically under model-version and quota constraints.

Second, **intra-group straggler isolation** runs on identical physical hardware. Designated low-latency instances enforce tighter concurrency and admission caps to take expensive long-tail sessions early. Regular sessions run on high-throughput instances instead of waiting until stragglers stall the batch tail.

Third, **cache-aware dynamic migration and role switching** evaluates tail migration at tool-call turn boundaries. The scheduler weighs target load increase, source load release, and one-time KV prefix recomputation against net-gain thresholds and cooldown limits to stop thrashing. Sustained ratio drift triggers group-level `P:D` rebalancing or in-place role hot-switching (for 10K-GPU predictive in-place switching, see [MiniMax-M4 §5.2](/post/minimax-m4-rl-mopd-forge)).

### 5.3 Current OPD / MOPD Support in Open-Source Frameworks

Five open-source post-training codebases provide native support for standard OPD, multi-teacher MOPD, or Delta OPD:

| Open-Source Project | Key Code Path | Supported Methods & Backends | Interface Characteristics |
| :--- | :--- | :--- | :--- |
| **`THUDM/slime`** | [`examples/on_policy_distillation`](https://github.com/THUDM/slime/tree/main/examples/on_policy_distillation) | Standard OPD / Cross-Stage MOPD (Megatron-LM + SGLang, GLM-5 implementation) | Injects into advantage estimators via `--use-opd`, `--opd-type`, `--opd-kl-coef`. Supports async HTTP server rollout and `group_size=1` high-throughput mode |
| **`verl` / `verl-recipe`** | [`recipe/gkd/megatron/`](https://github.com/verl-project/verl-recipe), `recipe/gkd/fsdp/` | GKD / OPD and multi-teacher extensions (Megatron & FSDP2) | Standalone recipe submodule composable with native `verl` Sequence Packing, Context Parallelism, and ChunkLoss (see [verl CP & Packing Optimization](/post/verl-cp-packing-logp-memory-opt)) |
| **`PrimeIntellect-ai/prime-rl`** | [`docs/algorithms.md`](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/docs/algorithms.md) | First-class `type = "opd"` with per-environment multi-teacher config | Binds an independent `teacher.name` and OpenAI-compatible `base_url` per task environment in `[orchestrator.train.env.algo]` for low-cost disaggregated teacher pools |
| **`tinker-cookbook`** | [`tinker_cookbook/recipes/distillation`](https://github.com/thinking-machines-lab/tinker-cookbook/tree/main/tinker_cookbook/recipes/distillation) | Single-/multi-teacher OPD and offline distillation reference recipes | Includes chat-template rendering, LoRA learning-rate calibration, and reverse-KL sampling loop for fast algorithmic iteration |
| **`naver-ai/opd2`** | [`src/open_r1/opd2.py`](https://github.com/naver-ai/opd2), `exopd.py`, `opd.py` | **$\text{OPD}^2$ (Delta OPD)** / **ExOPD** / standard OPD (built on `open-r1` & `trl`) | Ships `OPD2Trainer` (Top-$K=1024$ expectation centering + sign gating) and `ExOPDTrainer` (`--exopd_lambda`) with Qwen3 & Gemma-4 configs and Docker images |

---

## 6. Engineering Selection Checklist and Unresolved Boundaries

### 6.1 Scenario Selection and Launch Checklist

Match the OPD or MOPD variant to your training regime before adding system complexity:

1. For homogeneous multi-domain specialist consolidation, default to the MiMo-V2-Flash, Kimi K3, and MiniMax-M4 route. Start all specialists from one SFT checkpoint and consolidate via clipped 1-sample scalar reverse KL.
2. To repair forgetting after sequential multi-stage RL, use GLM-5 cross-stage OPD (`slime` with `group_size=1`). Adopt the DeepSeek-V4 route (hidden-state cache, teacher-sorted loading, exact full-vocab KL) only when teacher distributions diverge widely and you can maintain fused kernels.
3. For already-strong reasoning students or cross-generation and cross-base transfers, avoid bare standard OPD because it drags base priors and degrades existing skills. Use Delta OPD ($\text{OPD}^2$) or ExOPD to strip base priors via $T_{\mathrm{post}} - T_{\mathrm{base}}$. If student and teacher reasoning styles diverge initially, run a short offline SFT warm-up first.
4. To surpass single-domain teachers or build cross-domain composition, use Hybrid OPD + RLVR (adding $\alpha \hat{A}_{\mathrm{ORM}}$ in-stage or running lightweight composite RL post-consolidation). When no larger teacher is available but reference solutions exist, use zero-extra-memory OPSD instead of pure GRPO.
5. When long trajectories degrade at the tail, switch to staged horizon expansion (short prefix first, then expand by domain).
6. When short-chain domain scores drop, audit effective token gradient share and reweight prompts inversely to $\bar{L}_d^{\mathrm{eff}}$.
7. On async clusters without full bitwise alignment, pair OPD with two-sided IS filtering, SIS, or Score Centering, and check Muon momentum and AdamW $\varepsilon$.
8. With $\le 4$ concurrent teachers, use static replicas or teacher-sorted micro-batches instead of Delta hot switching or live migration.

### 6.2 Three Unresolved Technical Boundaries

First, combining Delta signals with multi-teacher MOPD remains untested at frontier scale. $\text{OPD}^2$ and ExOPD have been validated mainly in single-teacher strong-to-weak setups. Whether per-specialist deltas $\log \pi_{E_d} - \log \pi_{\mathrm{SFT}}$ further cut cross-domain interference—or allow mixing teachers from different model families—needs large-scale empirical verification.

Second, emergent cross-specialist composition has no established compute-split law. Current MOPD routes each trajectory to one domain teacher. How to split compute between shared-model generalization during MOPD and post-consolidation composite RL on multi-domain tasks remains open (see [MiniMax-M4 §6.3](/post/minimax-m4-rl-mopd-forge)).

Third, specialist-count scaling under fixed active parameters needs cross-scale measurement. Specialist counts have grown from 9–10 (Kimi K3, DeepSeek-V4) to 28–40 (MiniMax-M4) and may pass 100. More cross-scale data is needed to locate where fixed active capacity hits representational crowding and diminishing returns.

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
13. MiniMax. **[MiniMax-M4: Scaling Model Intelligence Under Compute Constraints](https://arxiv.org/abs/2612.11484)**. arXiv:2612.11484, 2026. — Presents 2.74T 28-specialist scale-out-then-scale-in training, single-scalar CISPO-MOPD, Muon $\beta = 0.80$, staged horizon expansion, and Forge V2.0 Delta hot switching (detailed in [MiniMax-M4 Post-Training and RL](/post/minimax-m4-rl-mopd-forge)).
14. Open-source post-training framework repositories: [**THUDM/slime**](https://github.com/THUDM/slime/tree/main/examples/on_policy_distillation), [**verl-project/verl-recipe**](https://github.com/verl-project/verl-recipe), [**PrimeIntellect-ai/prime-rl**](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/docs/algorithms.md), [**thinking-machines-lab/tinker-cookbook**](https://github.com/thinking-machines-lab/tinker-cookbook/tree/main/tinker_cookbook/recipes/distillation), and [**naver-ai/opd2**](https://github.com/naver-ai/opd2). — Reference repositories verified for Section 5.3.
