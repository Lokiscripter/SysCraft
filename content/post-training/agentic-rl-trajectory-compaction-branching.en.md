---
title: "Trajectory Compaction and Branching in Agentic RL: Online Prefix Trees, Cross-Leaf Deduplication, and GRPO Weighting"
subtitle: "How online prefix forests record rewritten agent history, how nine RL frameworks split and deduplicate rows, and how to weight GRPO loss without bias"
keywords: ["Agentic RL", "GRPO", "Context Compaction", "verl", "Train-Infer Consistency"]
summary: "Long-horizon agents compact, edit, or branch their history during a run, so a flat token array no longer works. This article describes online TITO prefix forests, nine open-source RL implementations, GRPO deduplication and weighting for split sessions, summary loss-mask choices, and prefix-tree shared training."
sourceUpdated: "2026-12-29"
---

Conventional multi-turn RL trainers store each rollout as a 1D `token_ids` array. This layout relies on one premise. The input at turn $t+1$ must strictly contain the entire turn-$t$ prefix and append only new outputs and observations at the end.

Real coding and research harnesses (Claude Code, Codex, OpenHands, Terminus) violate that premise. When context nears the window limit, the agent clears earlier turns and restarts from a summary. When a tool returns a long log, the runtime folds that observation in place. Network timeouts and format errors trigger same-prefix retries, and a main agent may launch concurrent sub-agents through the same gateway.

To record these four request types, the training pipeline must store token sequences as a prefix tree or prefix forest. If you expand one session tree into $K$ training rows and feed them into standard GRPO, three calculation errors appear. Shared prefix tokens receive duplicate gradients, multi-row sessions take extra weight in group statistics, and short trailing segments inflate per-token weights.

> [!NOTE] Scope Across Related Posts on This Site
> - [Harbor and Agentic RL Environment Integration](/post/harbor-agentic-rl-harness-ecosystem) covers container task contracts, separate verifiers, and TITO gateway entry points. This article picks up after gateway capture to cover tree building, leaf selection, and loss reduction.
> - [MiniMax-M4 Post-Training and RL](/post/minimax-m4-rl-mopd-forge) covers the M4 training pipeline, MOPD, and Forge V2.0. This article references only AFlow side-call filtering and Tree-MSA for comparison.
> - [GRPO Algorithm Mechanics and Implementation](/post/grpo-algorithm-mechanics) derives baseline GRPO, Schulman's $k_3$ KL estimator, and asymmetric clipping. This article focuses on statistical and aggregation fixes after a session expands into multiple rows.
> - [Score Centering](/post/score-centering-off-policy-rl-gradient) and [SGLang RadixAttention and Radix KV Cache](/post/sglang-radix-kv-cache) analyze retokenization-induced train-inference mismatch (TIM) and inference-side radix prefix sharing, referenced directly below.

---

## 1. Why Long-Horizon Agents Break Linear Trajectories

### 1.1 Four Types of History Rewrites in Real Harnesses

In long-horizon coding and research tasks, an agent runtime treats context as an editable workspace rather than an append-only log. Live requests sent to the inference gateway show four rewrite patterns.

The first pattern is a compaction root fork. When context approaches the window limit (such as 64K or 128K), the agent writes a summary, or an external Condenser summarizes earlier turns. The next turn resets to `[system_prompt, summary, recent_turns]`. Its shared prefix length with prior turns drops to zero, so the gateway opens a new root in the forest.

The second pattern is a mid-tree child fork. The harness keeps the header `[system, user_1, A_1]` intact. It then replaces an 800+ token unit-test log or webpage `Tool_1` with a compact `Tool_1*` before continuing. The trajectory forks beneath an existing non-leaf node.

The third pattern is sibling branching or retry. Network-timeout retries, format-error resamples, rollbacks of bad actions, and explicit tree search at high-entropy tokens all attach multiple sibling leaves under one parent node.

The fourth pattern is interleaved sub-agent roots. The main agent launches sub-agents through `task` or `subagent` tools. Both share one gateway endpoint while keeping distinct system prompts and root prefixes, so their HTTP requests interleave over time.

A flat 1D `token_ids` array cannot handle all four patterns. Under pattern 1, it truncates and drops pre-compaction history. Under patterns 2 and 3, it cannot tell which ancestor nodes were overwritten or rolled back. Under pattern 4, it mixes main-agent and sub-agent turns into one sequence and corrupts causal context.

### 1.2 Why Post-Hoc Retokenization Fails: Online TITO Prefix Forests

Waiting until a session ends and running `apply_chat_template` offline on the final `messages` list (Text-In-Text-Out) causes two concrete failures.

First, intermediate history is lost permanently. After a header reset or a mid-tree fold, the final `messages` list no longer holds pre-compaction turns or raw tool outputs. The trainer cannot see what context produced the summary.

Second, retokenization drift breaks prefix caching and increases train-inference mismatch. Cross-boundary BPE merges, JSON key reordering in tool arguments, and stripped `<think>` blocks make offline `token_ids` diverge from the sampled sequence. That mismatch drops inference KV cache reuse to zero and amplifies the train-inference mismatch (TIM) analyzed in [Score Centering](/post/score-centering-off-policy-rl-gradient).

To avoid both failures, current frameworks use an **online TITO (Token-In-Token-Out) append-only prefix forest** at capture time. On each inference response, the gateway immediately locks the exact `prompt_token_ids`, `response_token_ids`, and `rollout_logprobs`. It then runs longest-prefix matching against the session forest. Based on match depth, the gateway performs a linear append, a mid-tree fork, a sibling branch, or a new root, and **never deletes or mutates recorded nodes in place**.

```mermaid
%% caption: Prefix-tree routing and branching flow in an online TITO gateway across four history-rewrite types
flowchart TD
    REQ["Incoming Request<br/>(messages + session_id + agent_context)"] --> ROOT["Match Frozen Turn-0 Block<br/>(Existing Root PB_k)"]
    ROOT --> MATCH{"Longest-Prefix Match<br/>Across Session Forest"}

    MATCH -->|"Hits Leaf Node<br/>(Incremental Obs)"| APPEND["Linear Append<br/>Attach Delta Obs (mask=0)<br/>+ New Leaf (mask=1)"]
    MATCH -->|"Hits Non-Leaf Ancestor<br/>(Mid-Tree Fold / Edit)"| MID["Mid-Tree Fork<br/>Branch Under Deepest Ancestor<br/>Keep Original Branch Intact"]
    MATCH -->|"Hits Parent w/ Siblings<br/>(Retry / Rollback / Search)"| SIB["Sibling Branch<br/>Attach New Sibling Leaf<br/>Defer Selection to Picker"]
    MATCH -->|"Match Length = 0<br/>(Compaction Reset / Sub-Agent)"| NEWROOT["Root Fork<br/>Allocate Frozen Block PB_new<br/>Open New Tree in Forest"]

    APPEND --> TITO["Lock Exact Token IDs<br/>& Rollout Logprobs Online (TITO)"]
    MID --> TITO
    SIB --> TITO
    NEWROOT --> TITO

    TITO --> END["Session End: Leaf Picker<br/>→ DFS Cross-Leaf Dedup or Prefix-Tree Packing"]
```

This structure decouples online capture from training selection. The gateway records the exact token topology without loss. Decisions on dropping retries, training on summaries, or updating on sub-agent turns wait until the session finishes and receives its terminal reward.

### 1.3 Interactive Lab: From Online Tree Construction to Cross-Leaf Deduplication and Session Weighting

Use the interactive lab below to trace tree building, DFS expansion, cross-leaf `loss_mask` ownership, and GRPO weighting across all four scenarios:

1. Select one of the 4 scenarios at the top, step through each turn, and click nodes to inspect node fields and the TITO token sequence.
2. In the compaction reset scenario, toggle `mask=1` and `mask=0` on `A_sum` to observe how unique session tokens $S_r$ and both row weights change.
3. In the mid-tree folding and shared-prefix branching scenarios, jump to sample extraction and click each row to verify that `A_1` keeps `mask=1` on Row 1 and flips to `0` on later rows.
4. In the final math panel, switch between weighted `seq-mean-token-mean` and DAPO `token-mean`, then drag the $n_{\min}$ slider to inspect clamping on short sessions (use the top-right fullscreen button on narrow screens).

```interactive title="Interactive Lab: Online Prefix-Tree Construction, Cross-Leaf Deduplication, and Session Weighting in Agentic RL" height="740"
./assets/agentic-rl-trajectory-tree-lab.html
```

---

## 2. How Open-Source RL Frameworks Build Trees and Split Segments

Open-source RL frameworks implement multi-turn trajectory management in three ways: greedy linear splitting, append-only prefix forests with leaf pickers, and prefix-tree shared packing.

### 2.1 Comparison of Nine Open-Source Frameworks and Protocols

The table below compares nine systems based on their public mainline codebases and technical reports:

| Framework / System | Online Structure | Compaction & Mid-Tree Edits | Retries & Sub-Agents | Dedup vs. Tree Attention | Summary Mask | GRPO Session Dedup | Loss Aggregation Boundary |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Miles (v2)** (`radixark/miles`) | `SessionTree` forest | Reset opens new root, edits fork at deepest match | Default `drop_same_prompt_retries`, sub-agents form roots | `min(leaf_id)` ownership after leaf picking, no tree attention | Default `1` (filterable) | Dedup & broadcast by `rollout_id` | `rollout_mask_sums` + `dp_schedule` same-step lock |
| **slime** (`THUDM/slime`) | `sid`-keyed `MessageNode` tree | Reset opens new root, `<1024` assistant rewrites merge, `PreCompact` cap | 3-state `DriftKind`, sub-agents form roots | `response_trained` first-claim, no tree attention | Default `1` | Dedup by `(group_index, rollout_id)` | Step-level `rollout_mask_sums` + `dp_schedule` + session batch size |
| **SkyRL** (`skycap`) | Dual-indexed `MessageGraph` forest | Fork at divergence or open new root (`bridged=False`) | `delta_hash` reuse, sub-agents share `TrajectoryID` | `all_paths` first-path claim, `check_rows()` errors on duplicates | `1` under `all`, excludable under `final` | Compute on `is_last_step=True` row & broadcast | `token_mean` / `prompt_mean` safe, **avoid `sequence_mean`** |
| **verl / Uni-Agent** (V1) | Chain or `TreeGatewaySession` | Split, optional Rollback for last-assistant edits | `AgentContext` parses `x-claude-code-*`, coalesces identical concurrent requests | Tree locks old-chain ancestors into `prompt_ids` by `chain_id`, tree attention pending (`#6689`/`#8300`) | Default `1` (selectable) | Compute on last row per `{uid}_{session_id}` (note `#8984`) | `token-mean` safe, **`seq-mean-token-mean` inflates by row count** (`verl#7580`) |
| **NeMo RL** (Forest + Gym) | `ReplaySummary` forest (v3) | Reset/edits open new root, `#5127` invalidates tampered assistant turns | `returned_history` drops retries, `all_captured` keeps forks, sub-agents form roots | Shared ancestors trained once, independent packing (`#4286` pending) | `returned_history` skips unreferenced, `all_captured` trains all | `build_logical_owner_batch` fans out by `logical_rollout_id` | **Forces `global_token_mean`**, padding tagged `ROUTER_EXCLUDED_ROWS` |
| **MiniMax-M4 / Forge V2.0** | KV-block-aligned ($B_k=16$) prefix tree + AFlow | Gateway detects compaction, heavy-path-first packing | Retries & sub-agents kept on branches with shared trajectory ID | **Tree-MSA true tree attention**: shared prefixes computed once in fwd/bwd | **Side-call filtered (`0`)**: AFlow masks auxiliary summaries | Session-level CISPO + per-token MOPD | Group total-token norm ($\frac{1}{\sum \lvert y_i \rvert}$), split-invariant |
| **Prime-RL + `verifiers` v1** | `Trace.nodes` + semantic `ParentLink` DAG | Distinguishes `compaction` vs. `compaction_attempt` | SDK retries keep last commit, `subagent_call` counts toward total tokens | `routing.token_layout` first-branch claim, no tree attention | **Adopted `1`, rejected `0`** | 1 `Trace` = 1 reward & 1 vote | Token-level or `loss_aggregation="prompt"` ($1/T_{\text{group}}$) |
| **Agent Lightning v1.0** | Ordered triples → greedy linear merge | Prefix mismatch cuts into a new row | Interleaved sub-agents fragment segments, no tree | No tree structure | Train all by default (pre-filterable) | `compute_rollout_level_advantage` via `rollout_id_list` | `per_rollout_mean` via `rollout_tokens * num_trained_rows` |
| **rLLM / Tinker Cookbook** | Linear `Trajectory` → `_is_prefix` | Mismatch ends current segment, opens new `Datum`/row | Interleaving shatters prefixes (`rllm#997` proposes header-based split) | No tree structure | Trains all steps in segment | Tinker by `Trajectory`, rLLM by `is_last_step` | Tinker per `Datum`, rLLM under verl inflates `seq-mean-*` (`rllm#999`) |

Upstream compaction harnesses are exemplified by the OpenHands immutable Condenser. Cross-framework trajectory exchange uses Harbor ATIF v1.7 and v2.0 (see Section 2.4).

### 2.2 First Approach: Greedy Linear Prefix Merging

The first approach scans call logs in chronological order. It checks only whether the next turn's `prompt_ids` strictly extends the current segment prefix.

In Tinker Cookbook, `trajectory_to_data()` in `tinker_cookbook/rl/data_processing.py` calls `_is_prefix()` to merge adjacent `(ob, ac)` turns into a `tinker.Datum`. Any prefix mismatch ends the current segment and starts a new `Datum`.

In rLLM, `_process_trajectory()` in `rllm/trainer/verl/transform.py` applies the same rule. When main-agent and sub-agent requests interleave, consecutive calls no longer extend each other, so one trajectory fragments into many segments. Community PRs `rllm#997` (splitting streams by request headers) and `rllm#999` (`rollout-mean` aggregation) address these two gaps.

In Agent Lightning v1.0, `rollout_adapter.py` concatenates turns linearly with `ids_startswith`. It adds `rollout_level_advantage.py` and `per_rollout_loss.py`, which reduces by `rollout_token_counts[rollout_id] * num_trained_rows`, yet the underlying data structure still lacks an explicit tree.

Greedy linear splitting works for single-threaded loops with occasional full resets. Once mid-tree folding or concurrent sub-agents appear, arrival order diverges from causal parent-child order and prefixes break apart.

### 2.3 Second Approach: Append-Only Prefix Forests and Leaf Selection

Six frameworks implement the flow: online tree capture, offline leaf picking, and cross-leaf deduplication. The subsections below detail source-level mechanics and boundaries beyond Table 2.1.

#### Miles Session Server v2 (`radixark/miles`)

Miles maintains a prefix forest with `roots`, `nodes`, and a `MAX_NODES` cap in `miles/rollout/session/v2/tree_trajectory.py`. PR `#2126` added the forest, and PR `#3258` removed the `active_leaf` cursor that broke under interleaved requests. On each new request, `find_attach_point()` matches full `delta_messages` using `--session-message-matcher` (`strict`, `loose_tool_call`, `role_content_only`, or custom). When two nodes tie on match depth, it attaches to the node with the latest `seq`.

At session end, the default picker `drop_same_prompt_retries` in `picker_hub/` (PR `#3657`) calls `drop_rolled_back_leaves(..., sibling_prompt_must_match=True)`. It compares `accumulated_token_ids[:prompt_len]` through `_same_prompt`. This policy drops only identical-prompt retries while keeping distinct branches and sub-agents. Strict `drop_rolled_back_leaves` prunes older siblings under any non-root parent, while still protecting root-level sub-agents via prompt comparison.

After leaf picking, `default_postprocess.py` assigns each node to `owner_by_node_id[nid] = min(leaf_id)`. It zeroes `completion_span` masks for non-owners and broadcasts `trajectory_reward` to all kept rows. During training, `miles/utils/dp_schedule.py` pins all rows with the same `rollout_id` to one optimizer step. The current v2 implementation explicitly rejects `--group-rm`, `--partial-rollout`, and `--recompute-logprobs-via-prefill`.

#### slime `TrajectoryManager` (`THUDM/slime`)

In May 2026, PR `#1923` hardcoded `subagent`, `wipe`, and `final` tags in `examples/coding_agent_rl/middleware.py` and divided rewards by $K$ under `SWE_LIST_TRAJECTORY=1`. Three weeks later, PR `#2005` (`slime/agent/trajectory.py`) replaced it with a `sid`-keyed `MessageNode` tree. Every expanded row now keeps the full `reward`, and the trainer deduplicates group statistics by `(group_index, rollout_id)`.

Each node stores either a generated turn (`turn: TurnRecord`) or a context-only placeholder (`turn=None`). For short rewrites of the final assistant message (`len(output_ids) < fork_threshold=1024`), `_try_merge_assistant_rewrite()` demotes the old leaf to `turn=None` and continues on the same path. Next, `_split_chain_into_builders()` handles three `DriftKind` states: `CLEAN` appends on the same row, `REALIGN` zeroes the tail `loss_mask` when trailing drift stays below threshold, and `FORK` starts a new `_SampleBuilder`. PR `#2474` (`slime/agent/harness/compaction.py`) adds `PreCompact` and `PostCompact` hooks with file-locked `compaction.json` tracking, halting over-budget sessions as `Sample.Status.TRUNCATED`.

#### SkyRL `skycap` (`skyrl-project/SkyRL`)

PRs `#2307` and `#2741` integrate `skycap` under `skyrl/integration/harbor_skycap/`. `MessageGraph` (`skycap/src/skycap/graph.py`) separates node identity from prefix matching with two indices. `_by_delta[(parent, delta_hash)]` enforces node uniqueness, with `model_delta_hash` hashing sampling parameters as well. `_by_match[(parent, match_hash)]` points to the latest matching sibling under the same parent and supports `.alias()` for equivalent BPE tokenizations.

During export, `paths.py` offers two built-in selectors. The `all` selector tracks `trained: set[int]` so only the first path claims each unique generated node. The `final` selector picks the path that finished last, though source comments warn that custom rules are required when side summaries or sub-agents finish after the main thread. All custom extractors run through `check_rows()`, which raises `ValueError` on any duplicated target token.

#### verl / Uni-Agent (`verl-project/uni-agent` and `verl` V1)

verl and Uni-Agent provide Chain mode and Tree mode. The default Chain mode (`GatewaySession`) wraps `ContinuousTokenBuilder` in `MessageCodec`. Compaction triggers a Split, `enable_last_assistant_rollback=true` rolls back last-assistant edits in place, and `coalesce_reserved_exact_requests=true` merges identical concurrent requests.

Setting `use_tree_trajectory_manager: true` enables Tree mode. At insertion time, the manager tags every `MessageNode` with a 1-based `chain_id`. During `finalize()`, `_linearize_path()` locates `chain_start`, the first node matching `leaf.chain_id`. Ancestors from older chains move directly into initial `prompt_ids` with `response_mask=0`. Because ownership locks at capture time, later leaf filtering or reordering via `trajectory_selection` (`all`, `longest`, or `select_fn`) never shifts ancestor masks.

For multi-agent isolation, `AgentContext` parses `x-claude-code-session-id`, `agent-id`, and `parent-agent-id` headers. When headers exceed 512 characters, fail validation, or hit opaque remote compaction endpoints, the gateway returns HTTP 400 rather than guessing parent IDs.

#### NVIDIA NeMo RL Forest (`NVIDIA-NeMo/RL` and `NeMo-Gym`)

Mainline merged `RL#5068`, `RL#5127`, and `Gym#4128` using schema v3 `ReplaySummary` and `vllm_worker` TransferQueue staging. With `token_capture.forest.invalidate_rewritten_history: true`, any detected rewrite of a prior assistant turn zeroes out the entire session. First-turn sub-agents carry no prior assistant history and pass through normally.

`selection_policy` (`returned_history`, `all_captured`, or custom) enforces **parent closure**. Selecting a child without its parent triggers `selection_not_closed` and masks the whole session. Two extra guards, `max_rows_per_rollout` and `mask_uncontinued_roots`, cap long-tail row fanout. For batch padding, `pad_forest_step_rows` marks pad rows as ownerless with `sample_mask=0` and `ROUTER_EXCLUDED_ROWS` to prevent MoE routing pollution. The drift threshold `seq_logprob_error_threshold` aggregates across all unique generated tokens in the session (`owner_failure_scope: owner`).

#### Prime-RL and `verifiers` v1 (`PrimeIntellect-ai`)

`verifiers/v1/graph.py` and `trace.py` label five semantic edge types via `ParentLink`: `subagent_call`, `continuation`, `compaction_attempt`, `compaction`, and `format_violation`.

For summary drafts, `Trace.branches` sets `trainable=True` on a dangling `compaction_attempt` only in two cases. Either a subsequent `ParentLink(type="compaction")` adopts it, or the attempt triggers a `format_violation`. Rejected drafts stay in the audit log with `trainable=False`. For length penalties, `grpo.py` sums unique generated tokens across main and sub-agents into `length_penalty_tokens` so policies cannot bypass length limits by delegating work to sub-agents.

### 2.4 Upstream and Downstream Formats: OpenHands Condenser and Harbor ATIF v1.7 → v2.0

Upstream, `LLMSummarizingCondenser` in the OpenHands SDK (`openhands/sdk/context/condenser/`) leaves the raw event stream immutable. A separate summary model emits immutable `Condensation` and `CondensationSummaryEvent` records. The runtime pins the index-0 `SystemPromptEvent` and projects a compacted `View`. Its local SQLite WAL also logs `fork` references and inline sub-agent events carrying `child_operation` and `data.conversation_id`.

At the interchange layer, Harbor ATIF shipped v1.7 and v2.0. ATIF v1.7 (`harbor#1486`, April 2026, contributed by NVIDIA) extends v1.4's `continued_trajectory_ref` with `subagent_trajectories` and `trajectory_id`. It adds `is_copied_context` to prevent SFT from double-fitting copied compaction steps, and uses `step.extra.context_management` to label `compaction`/`pruning`/`injection` and `replace`/`append`/`truncate`.

ATIF v2.0 (RFC 0004 `harbor#4134`, December 2026, `atif 2.0.0rc1`) adopts dual-mode NDJSON with an append-only event stream (`.atif-e.jsonl`) and a rolled-up archive (`.atif.jsonl` or `.atif.tar.zst`). Compaction segments, retries, and sub-agents from one session sit as sibling `trajectory` rows linked by `parent_trajectory_id` and `parent_reason` (`subagent`, `fork`, `rewind`, `retry`, `candidate`, `compaction`, `continuation`, or `other`). The schema supports **Delta Mode** (`parent_steps_excluded: true` with `first_step_id`) and **Self-Contained Mode** (`original_trajectory_id`). It also promotes compaction metadata to top-level `Step.compaction: CompactionInfo` (`trigger`, `boundary`, `step_id_start/end`, `summary`, `tokens_before/after`, and `compaction_trajectory_id`).

---

## 3. GRPO Statistics and Weighting After Splitting One Session Into Multiple Rows

When an agent session compacts 3 times, expansion produces 4 training rows. Feeding those 4 rows into standard GRPO as 4 independent samples creates three biases: shared prefixes accumulate duplicate gradients, multi-row sessions receive multiple votes in group statistics, and short trailing segments inflate per-token weights.

### 3.1 Cross-Leaf Deduplication for Shared Prefixes

After mid-tree folding or same-prefix branching, multiple rows share an earlier assistant prefix. If every row keeps `loss_mask=1` on that shared prefix, a generated token appearing in $c_t$ rows receives $c_t$ gradient updates during backpropagation.

Suppose session $r$ expands into $K_r$ training rows. Let $m_{r,i,t} \in \{0,1\}$ denote the mask at token $t$ of row $i$, and let $n_{r,i} = \sum_t m_{r,i,t}$ be the valid token count on row $i$. Let $S_r$ be the total unique generated tokens in session $r$, and let $\ell_{r,i,t}$ be the per-token policy loss (defined in [GRPO Algorithm Mechanics and Implementation](/post/grpo-algorithm-mechanics)). Under token-summed objectives (DAPO, Dr. GRPO, PPO), the total gradient for session $r$ becomes:

$$
\sum_{i=1}^{K_r} \sum_{t} m_{r,i,t}\,\nabla_\theta \ell_{r,i,t} = \sum_{t \in \text{session } r} c_t\,\nabla_\theta \ell_{r,t}
$$

Earlier turns carry higher multiplicity $c_t$ (up to $K_r$), pushing the policy to overfit shared prefixes. TreeRL (`arXiv:2506.11902`, Table 3) showed that removing the $|L(s_n)|^{-1/2}$ down-weighting on shared non-leaf nodes drops average accuracy by **1.9 percentage points**. Under `seq-mean-token-mean`, duplicate counting also inflates the denominator $n_{r,i}$ and reduces the weight on the unshared suffix of that row.

To fix this bias, the exporter must set `loss_mask=1` for each unique generated token in session $r$ on exactly one row. All other rows keep the prefix only for causal conditioning with their masks zeroed (such as Miles `min(leaf_id)`, SkyRL `check_rows()`, or verl `chain_id` in Section 2):

$$
\sum_{i=1}^{K_r} m_{r,i,t} = 1 \qquad \Longrightarrow \qquad \sum_{i=1}^{K_r} n_{r,i} = S_r
$$

### 3.2 Deduplicating Sessions Before Computing Group Advantage

Even after cross-leaf deduplication, a prompt group of $G$ sessions expands to $N_{\text{rows}} = \sum_{r=1}^G K_r$ training rows. Computing the GRPO group mean and variance directly over those $N_{\text{rows}}$ rows gives a $K_r$-row session $K_r$ votes:

$$
\hat{\mu}_G^{\text{naive}} = \frac{\sum_{r=1}^G K_r R_r}{\sum_{r=1}^G K_r} = \mu_G + \frac{\operatorname{Cov}_G(K, R)}{\bar{K}}, \qquad \big(\hat{\sigma}_G^{\text{naive}}\big)^2 = \frac{\sum_{r=1}^G K_r (R_r - \hat{\mu}_G^{\text{naive}})^2}{\sum_{r=1}^G K_r}
$$

Here $G$ is the unique session count in the group, $R_r$ is session $r$'s terminal reward, $\mu_G$ is the true session mean, and $\bar{K}$ is the mean row count per session. Failing sessions usually require more retries and trigger compaction more often (shown in ReSum Fig. 2 and CompactionRL Fig. 3). Because $\operatorname{Cov}_G(K, R) < 0$, the naive group mean shifts downward.

A four-session example shows the error magnitude. Consider one group with rewards $R = [1, 0, 1, 0]$ and expanded row counts $K = [1, 4, 2, 3]$ (10 rows total):

- Computed over 4 unique sessions (1 vote per session): $\mu_G = 0.50$, $\sigma_G = 0.50$, and advantages $A_r = [+1.00,\ -1.00,\ +1.00,\ -1.00]$.
- Computed directly over 10 rows: $\hat{\mu}_G^{\text{naive}} = 0.30$, $\hat{\sigma}_G^{\text{naive}} = \sqrt{0.21} \approx 0.4583$, and advantages shift to $[+1.5275,\ -0.6547,\ +1.5275,\ -0.6547]$.

Naive row-level statistics inflate positive advantages by **53%** (`+53%`) and shrink negative penalties by **35%** (`-35%`). The skew also drifts with task difficulty and compaction frequency.

To fix this bias, deduplicate rows to the $G$ unique sessions by `rollout_id` (or `session_id`) before computing $\mu_G$, $\sigma_G$, and $A_r$. Assert that every row in one session carries the same reward, then broadcast $A_r$ to all $K_r$ rows of that session.

> [!WARNING] Edge Case With `use_kl_in_reward=True` on Multi-Segment Sessions
> When an implementation computes advantage only on the last row and broadcasts it (such as `verl` V1 `compute_advantage_for_multi_trajectories`) while `use_kl_in_reward=True`, earlier compacted segments lose their KL penalty (tracked in `verl#8984`). For multi-segment sessions, disable reward-side KL and apply KL per token inside the loss function.

### 3.3 Loss Aggregation Modes and Segment-Weighting Formulas

Consider a batch with $B_{\text{sess}}$ unique sessions expanded into $N_{\text{rows}} = \sum_{r=1}^{B_{\text{sess}}} K_r$ rows. Reducing per-token losses to a scalar behaves differently under the three common aggregation modes.

#### 1. `seq-mean-token-mean`: Weighting by Valid Token Share

`seq-mean-token-mean` gives every session equal total weight ($1/B_{\text{sess}}$) and every generated token within a session equal weight ($1/S_r$). Averaging directly across the $N_{\text{rows}}$ rows introduces two distortions.

First, multi-segment sessions receive extra total weight. Session $r$ takes batch share $K_r / N_{\text{rows}}$. A 4-row session with 3 compactions receives **4×** the gradient share of a single-row session (the original ReSum-GRPO §3.3 formula averages over total segments $\sum_g n_g$).

Second, short trailing segments amplify per-token gradients. Using the $B_{\text{sess}}=4, N_{\text{rows}}=10$ batch above, suppose a session with $S_r = 3{,}620$ unique generated tokens emits only $n_{r,K_r}=20$ closing tokens after its final compaction. Each of those 20 tokens receives an amplification factor of:

$$
\frac{1 / (N_{\text{rows}} \cdot n_{r,K_r})}{1 / (B_{\text{sess}} \cdot S_r)} = \frac{4 \times 3{,}620}{10 \times 20} = 72.4\times
$$

Those 20 closing tokens outweigh the preceding three thousand tokens of reasoning.

To remove both distortions, multiply row $(r,i)$ by its valid token share $w_{r,i} = n_{r,i} / S_r$ (so $\sum_i w_{r,i} = 1$), then divide by the batch weight sum $W_{\mathcal{B}} = \sum w_{r,i} = B_{\text{sess}}$:

$$
\mathcal{L}_{\text{weighted}}^{\text{SMTM}} = \frac{1}{W_{\mathcal{B}}} \sum_{r=1}^{B_{\text{sess}}} \sum_{i=1}^{K_r} w_{r,i} \left(\frac{1}{n_{r,i}} \sum_{t \in \text{row}(r,i)} \ell_{r,i,t}\right) = \frac{1}{B_{\text{sess}}} \sum_{r=1}^{B_{\text{sess}}} \frac{1}{S_r} \sum_{i=1}^{K_r} \sum_{t \in \text{row}(r,i)} \ell_{r,i,t}
$$

The per-row $n_{r,i}$ terms cancel out. A session's $K_r$ rows can land on different microbatches or DP ranks. Each rank accumulates weighted loss sums and weights locally, then an all-reduce divided by $B_{\text{sess}}$ recovers the exact gradient. Miles and slime implement this by passing `rollout_mask_sums` ($S_r$) to `get_sum_of_sample_mean()` and locking each session to one optimizer step with `dp_schedule`.

Equal session weighting has one remaining edge case for ultra-short sessions. If a session fails on a tool error after emitting only $S_r = 4$ tokens, each token gets **$250\times$** the weight of a token in a $1{,}000$-token session. Lower-bounding the denominator by $n_{\min}$ caps that leverage:

$$
w_{r,i}^{\text{clamp}} = \frac{n_{r,i}}{\max(S_r, n_{\min})}
$$

With $n_{\min}=256$, the per-token weight ratio of a 4-token crash versus a $1{,}000$-token session drops from $250\times$ to $1000/256 \approx \mathbf{3.91\times}$. Using $B_{\text{sess}}$ as the global denominator keeps the $\frac{1}{B_{\text{sess}} n_{\min}}$ cap even when an entire batch consists of short failures. Using $\sum w_{r,i}^{\text{clamp}}$ instead plugs directly into standard weighted-mean reducers per microbatch and equals $B_{\text{sess}}$ whenever every $S_r \ge n_{\min}$.

The reference implementation below combines all three fixes:

```python title="session_grpo_weighted_loss.py"
import torch

def compute_session_grpo_loss(
    logp: torch.Tensor,                      # [N_rows, T]
    old_logp: torch.Tensor,                  # [N_rows, T]
    loss_mask: torch.Tensor,                 # [N_rows, T], float32 in {0, 1}
    row_rollout_ids: list[str],              # Rows from the same session share rollout_id
    row_group_ids: list[str],                # Sessions from the same prompt share group_id
    row_rewards: list[float],                # Each row carries the full session reward R_r
    expected_unique_tokens: dict[str, int],  # Unique generated token count S_r from the prefix tree
    agg_mode: str = "segment-weighted-smtm", # or "token-mean"
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    n_min: int = 256,
    eps: float = 1e-6,
) -> torch.Tensor:
    # 1. Verify cross-leaf deduplication (sum_i n_{r,i} == S_r) and reward consistency per session
    row_n = loss_mask.sum(dim=-1)
    session_n: dict[str, float] = {}
    session_meta: dict[str, tuple[str, float]] = {}
    for idx, rid in enumerate(row_rollout_ids):
        session_n[rid] = session_n.get(rid, 0.0) + float(row_n[idx].item())
        if rid in session_meta:
            assert session_meta[rid] == (row_group_ids[idx], row_rewards[idx]), "Inconsistent rewards within session"
        else:
            session_meta[rid] = (row_group_ids[idx], row_rewards[idx])
    for rid, s_r in session_n.items():
        assert int(round(s_r)) == expected_unique_tokens[rid], f"Cross-leaf dedup failed: {rid}"

    # 2. Deduplicate by rollout_id for group advantage (1 vote/session), then broadcast to all rows
    group_items: dict[str, list[tuple[str, float]]] = {}
    for rid, (gid, rew) in session_meta.items():
        group_items.setdefault(gid, []).append((rid, rew))
    session_adv: dict[str, float] = {}
    for items in group_items.values():
        vals = torch.tensor([r for _, r in items], dtype=torch.float32)
        mean, std = vals.mean(), vals.std(unbiased=False)
        for rid, r in items:
            session_adv[rid] = float((r - mean) / (std + eps))

    adv = torch.tensor(
        [session_adv[rid] for rid in row_rollout_ids],
        device=logp.device,
        dtype=torch.float32,
    ).unsqueeze(-1)  # [N_rows, 1]

    ratio = torch.exp(logp.float() - old_logp.float())
    clipped = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high)
    per_token_loss = -torch.minimum(ratio * adv, clipped * adv)
    row_loss_sum = (per_token_loss * loss_mask).sum(dim=-1)

    # 3. Reduce via DAPO token-mean or n_min-clamped segment-weighted SMTM
    if agg_mode == "token-mean":
        return row_loss_sum.sum() / row_n.sum().clamp_min(1.0)

    # w_{r,i} * (row_loss_sum / n_{r,i}) == row_loss_sum / max(S_r, n_min), avoiding 0/0 on empty rows
    s_r_vec = torch.tensor([session_n[rid] for rid in row_rollout_ids], device=logp.device)
    weighted_sum = (row_loss_sum / torch.clamp(s_r_vec, min=float(n_min))).sum()
    return weighted_sum / float(len(session_meta))
```

#### 2. DAPO `token-mean` and Dr. GRPO `seq-sum-token-const`

DAPO `token-mean` (`arXiv:2503.14476`) averages directly over all valid tokens in the batch:

$$
\mathcal{L}_{\text{DAPO}} = \frac{\sum_{r,i,t} \ell_{r,i,t}}{\sum_{r,i} n_{r,i}} = \frac{\sum_{r,t} \ell_{r,t}}{\sum_{r} S_r}
$$

Once cross-leaf deduplication and session-level advantage deduplication are in place, any non-overlapping split leaves this objective unchanged and needs no row weights. NeMo RL Forest (which enforces `global_token_mean`), MiniMax-M4 CISPO, and SkyRL default to this setting. CompactionRL (`arXiv:2607.05378`) showed that disabling token-level loss drops GLM-4.5-Air from 66.4 to 60.0 on SWE-bench Verified and from 26.2 to 21.3 on TB 2.0. The trade-off is that a session's gradient scales with $S_r$. *Balanced Aggregation* (Zeng et al., `arXiv:2605.04077`) notes sign–length coupling when long failed trajectories outweigh short successful ones, requiring compaction caps or mild length penalties.

Dr. GRPO `seq-sum-token-const` (`arXiv:2503.20783`) uses $A_r = R_r - \mu_G$ with a constant denominator $\frac{1}{B_{\text{sess}} \cdot C_{\max}} \sum_{r,i,t} \ell_{r,i,t}$. It is also split-invariant if the denominator uses unique session count $B_{\text{sess}}$. Substituting row count $N_{\text{rows}}$ scales the effective learning rate down by $B_{\text{sess}} / N_{\text{rows}}$ as compaction frequency increases later in training.

> [!WARNING] Three Common Misconfigurations in Open-Source Aggregators
> 1. In SkyRL, `token_mean` and `prompt_mean` are split-safe, whereas `sequence_mean` in `ppo_utils.py` normalizes by training row count `loss_mask.any(-1).sum()`.
> 2. In verl, `token-mean` is split-safe, whereas `seq-mean-token-mean` in `agg_loss()` counts training rows into `global_batch_size` (`verl#7580` proposes row-level `loss_weight`, pending merge).
> 3. In rLLM with the verl backend, the same behavior applies, so set `token-mean` explicitly until `rllm#999` (`rollout-mean`) lands.

```mermaid
%% caption: GRPO deduplication and weighting pipeline after expanding one session into K rows
flowchart LR
    IN["Single Session Expanded<br/>K_r Training Rows<br/>(N_rows = Σ K_r)"] --> D1["1. Cross-Leaf Dedup<br/>Shared prefix mask=1 once<br/>Σ_i n_{r,i} = S_r<br/>Eliminates c_t× gradients"]
    D1 --> D2["2. Session-Level Advantage<br/>Dedup by rollout_id to G<br/>Compute μ_G, σ_G & broadcast A_r<br/>Eliminates multi-vote skew"]
    D2 --> D3{"3. Session-Weighted Reduction"}

    D3 -->|"Equal Session (SMTM)"| M1["Segment Weights + n_min Clamp<br/>w_{r,i} = n_{r,i} / max(S_r, n_min)<br/>Denom: B_sess or Σw"]
    D3 -->|"DAPO Route"| M2["Global token-mean<br/>Σ ℓ / Σ S_r<br/>Split-invariant"]
    D3 -->|"Dr. GRPO"| M3["Fixed Constant Denom<br/>Σ ℓ / (B_sess · C_max)<br/>Never use row count N_rows"]
```

---

## 4. Summary Loss-Mask Choices and Prefix-Tree Shared Computation

After tree capture and loss reduction are correct, two design decisions remain. You must decide whether summary turns receive `mask=1` or `mask=0`, and whether training computes shared prefixes once or repeats them across rows.

### 4.1 Setting `mask=1` vs. `mask=0` on Summary Turns

Context-compaction RL methods from 2025–2026 fall into two groups: external side-channel summarization (`mask=0`) and end-to-end self-summarization (`mask=1`).

| Method | Venue / arXiv | Trajectory Splitting & Training Mechanism | Summary Mask | Key Empirical Findings |
| :--- | :--- | :--- | :--- | :--- |
| **ReSum / ReSum-GRPO** | `arXiv:2509.13313` | External `ReSumTool-30B` resets to $(q, s^{(k)})$, splits into $K+1$ segments with broadcast $\hat{A}_g$ | **`0`** (external) | +4.5% training-free over ReAct, +8.2% more with 1K-sample RL, original §3.3 lacks segment weighting |
| **ACON** | ICML 2026 (`arXiv:2510.00615`) | Gradient-free optimization of compression guidelines in NL space, distills lightweight side compressor | **`0`** (side-channel) | Cuts peak tokens 26–54% on AppWorld / OfficeBench, fits black-box APIs |
| **MEM1** | ICLR 2026 (`arXiv:2506.15841`) | Merges thought and memory into `<IS_t>` and prunes prior turns, 2D mask packs single sequence for PPO / Reinforce++ | **`1`** (end-to-end) | Cuts peak inference tokens 3.7×, packed training sequence still grows linearly with turns |
| **SUPO** | ACL 2026 (`arXiv:2510.06727`) | Self-summarizes at threshold $L$ (up to $S$ times), Theorem 3.2 decomposes exact gradient into sum of $I+1$ segments | **`1`** (end-to-end) | Breaks sampling and training context caps, scales summary count at test time |
| **Context-Folding (FoldGRPO)** | `arXiv:2510.11967` | `branch()` / `return()` isolates and folds sub-tasks with process penalties for length/scope/failure | **`1`** (end-to-end) | Shrinks active context 10× on deep research & SWE, beats linear summarization |
| **AgentFold** | `arXiv:2510.24699` | Granular condensation and deep consolidation folding actions, pure **SFT** on Qwen3-30B-A3B | N/A (pure SFT) | Reaches 36.2% BrowseComp / 47.3% BrowseComp-ZH with zero RL, confirming SFT cold-start value |
| **Tongyi DeepResearch / IterResearch** | `arXiv:2510.24701` / ICLR 2026 (`2511.07327`) | Markov workspace reconstruction producing report $S_t$ per step, trained with DAPO or EAPO discounted sampling | **`1`** (end-to-end) | IterResearch scales a 40K window to 2,048 turns (+14.5 pp avg across 6 benchmarks) |
| **Kimi-Researcher** | Moonshot Blog (2025) | `context_manager` + efficiency-decayed reward $r\cdot\gamma^{T-i}$ + turn-level partial rollout | Manager-driven | Scales turns from `<10` to `>50`, partial rollout speeds sampling by $\ge 1.5\times$ |
| **FoldAct** | `arXiv:2512.22733` | Separates summary and action losses (hallucination $-0.2$ / retention $+0.2$) + full-context KL + selective segment drop | **`1`** (separate loss) | Fixes naive joint RL collapse at step 173, 5.19× faster, 80.7% less memory |
| **InftyThink+** | ICML 2026 (`arXiv:2602.06960`) | Sawtooth iterative CoT + 2-stage SFT cold start + trajectory RL for summary timing and content | **`1`** (end-to-end) | +21% on AIME24 for DeepSeek-R1-Distill-Qwen-1.5B with lower latency than long CoT |
| **Memex(RL)** | `arXiv:2603.04257` | Reversible indexed memory: `CompressExperience` writes external KV, `ReadExperience(index)` restores verbatim | **`1`** (read+write) | Success rate 24.2% → 85.6%, peak context drops 16.9K → 9.6K |
| **CompactionRL** | `arXiv:2607.05378` (GLM-5.2) | Single-rollout PPO on slime + retains $k=2$ atomic post-summary steps + token loss + cross-segment GAE | **`1`** (with `0` ablation) | `mask=1` beats `0` by +1.5/+7.8 pts (30B) and +1.9/+4.5 pts (106B) |
| **RECAP** | `arXiv:2611.31258` | Behavioral distortion objective $D_t(m_t)$ (KL vs. full-history self-teacher), splitting summary reward + action self-distillation | **`1`** (self-distill) | 32K×4 beats terminal GRPO by +4.6% BrowseComp-Plus / +4.3% SWE, approaching 128K |
| **SuffiCE** | `arXiv:2611.41420` | Deferred compaction: run $L=3$ suffix steps $\sigma$ on full context, replay on compacted state for $R_z^{\text{suffice}}$ | **`1`** (compat. reward) | No SFT cold start needed, +5.7% compute overhead, +2.6–7.3 pts across 3 benchmarks |

#### When to Use `mask=0`

Set `mask=0` when an external Condenser performs compaction (OpenHands `LLMSummarizingCondenser`, ReSumTool-30B, ACON) or when one gateway serves 40+ heterogeneous black-box harnesses (MiniMax-M4 AFlow). This setting treats compaction as an environment transition. The main policy learns to continue from compacted context without memorizing harness-specific summary prompts.

External summarizer fidelity sets the upper bound. On the same model and task, SuffiCE (`arXiv:2611.41420`, Table 3) measured **75.6** with a frozen external summarizer, **81.5** with joint self-summarization, and **85.1** with suffix-compatibility supervision.

#### When to Use `mask=1` and Three Stability Obstacles

When the main model manages its own context, enabling `mask=1` improves task scores directly. CompactionRL (`arXiv:2607.05378`, GLM-5.2 750B-A40B) reported three controlled ablations:

- Swapping only the summarizer changed SWE-bench Verified by **6.5 percentage points** (49.0 → 55.5).
- Disabling summary loss (`w/o sum. loss`) dropped GLM-4.7-Flash (64K×4) on SWE-bench Verified and Terminal-Bench 2.0 from **56.0 / 20.2** to **54.5 / 12.4**, and dropped GLM-4.5-Air (80K×4) from **66.4 / 26.2** to **64.5 / 21.7**. Under `mask=0`, summaries shrank during training and omitted key details.
- Removing cross-segment GAE $\widehat{A}_{s,i} = (\gamma\lambda)^{N_{>s}} A_{s,i}^{\text{loc}}$ lowered GLM-4.5-Air to 63.0 and 22.5.

Enabling `mask=1` directly requires solving three stability obstacles.

First, gradient dilution and distribution shift can collapse training. FoldAct notes that summary tokens make up only ~10% of a trajectory. Each policy update shifts both $p(s_t \mid \pi_\theta) \neq p(s_t \mid \pi_{\theta_{\text{old}}})$ and downstream action distributions. Naive joint RL collapsed at step 173, so FoldAct separates summary and action losses and adds a consistency constraint $\mathrm{KL}(\pi_\theta(\cdot\mid s_t)\,\|\,\pi_\theta(\cdot\mid h_{0:t}))$.

Second, sparse terminal rewards make summary credit assignment noisy. If an early summary omits an error line number and unit tests fail 50 turns later, a binary `0/1` outcome rarely isolates that step. Alongside SFT cold starts (AgentFold, InftyThink+), RECAP uses full-history self-teacher KL and SuffiCE uses deferred replay $R_z^{\text{suffice}} = \log \pi_\theta(\sigma \mid H_t') - \log \pi_\theta(\sigma \mid H_t)$ to add dense supervision.

Third, lossy summaries discard verbatim context. For tasks that need exact code snippets or logs later, Memex(RL) pairs `IndexedSummary` with `ReadExperience(index)` to keep verbatim retrieval available.

### 4.2 Credit Assignment: Terminal Broadcast vs. Tree and Step Attribution

#### Terminal Broadcast

Terminal broadcast is the default in ReSum-GRPO, SUPO, Memex(RL), and containerized SWE or terminal RL. The verifier emits one terminal reward $R_r$ per session. The trainer deduplicates to compute $A_r$ and broadcasts it across all segments and sub-agents. This method adds zero extra rollouts and works in stateful environments that cannot be snapshotted cheaply (container filesystems, external APIs, databases), though step-level variance remains higher.

#### Explicit Branching Estimates

When an environment supports cheap snapshots, stateless reasoning, or read-only search, explicit branching builds fine-grained baselines without a Critic or PRM:

- VinePPO (ICML 2025, `arXiv:2410.01679`) branches at intermediate states for Monte Carlo value estimates, running up to 3.0× faster than PPO.
- TreeRL (`arXiv:2506.11902`) branches at high-entropy tokens via EPTree and scores steps using subtree win-rate differences.
- TreeRPO (`arXiv:2506.05183`) computes $N$-ary sibling group advantages with Bernoulli variance scaling.
- TreePO (`arXiv:2508.17445`) combines early stopping with nested ancestor averaging to cut GPU hours by 22%–43%.
- Tree-GRPO (ICLR 2026, `arXiv:2509.21240`) builds `Thought-Action-Observation` trees and sums intra-tree and inter-tree advantages $\hat{A}_{\text{tree}} = \hat{A}_{\text{Intra-tree}} + \hat{A}_{\text{Inter-tree}}$. The first term equals weighted step-level DPO, and the second prevents small-tree collapse.

#### Zero-Extra-Rollout Implicit Attribution

Implicit attribution avoids extra rollouts by using shared states inside a group. GiGPO (NeurIPS 2025, `arXiv:2505.10978`) hashes repeated anchor states $\tilde{\mathbf{s}}$ to compute discounted step-level advantages at `<0.002%` overhead. It gains +12% on ALFWorld and +9% on WebShop, and reduces to standard GRPO when no states overlap. TEMPO (`arXiv:2509.18314`) folds shared prefixes into a tree via Prefix-to-Tree and adds $V(s_{t+1}) - V(s_t)$ only at branch points, matching GRPO elsewhere.

### 4.3 Sharing Computation With Prefix Trees to Remove $O(K \cdot L_{\text{prefix}})$ Overhead

Inference engines already use [SGLang RadixAttention and Radix KV Cache](/post/sglang-radix-kv-cache) to prefill shared prefixes once. On the training side, every framework in Section 2 except MiniMax-M4 still uses **DFS linearization with `loss_mask=0` deduplication**.

Consider $K$ branches sharing a prefix of length $L_{\text{prefix}}$ with private suffix lengths $\{L_b\}$. Zeroing `loss_mask` on duplicated prefixes preserves exact gradients. However, linear and FFN layers still process $O\!\left(K \cdot L_{\text{prefix}} + \sum_b L_b\right)$ tokens, and dense attention recomputes the $O(L_{\text{prefix}}^2)$ prefix self-attention $K$ times.

Prefix-tree packing introduces no mathematical approximation. Each node restores its logical depth in `position_ids`, and a tree causal mask restricts each branch to its own ancestors. During backpropagation, gradients from all downstream branches sum linearly into the shared $K_j, V_j$:

$$
\frac{\partial \mathcal{L}}{\partial (K_j, V_j)} = \sum_{(i, p) \in \mathcal{C}(j)} \frac{\partial \mathcal{L}_i}{\partial (K^{\text{ind}}, V^{\text{ind}})}
$$

Forward outputs and parameter gradients match linear expansion exactly. Linear token count drops to $O\!\left(L_{\text{prefix}} + \sum_b L_b\right)$, and attention drops to $O\!\left(L_{\text{prefix}}^2 + \sum_b L_b(2L_{\text{prefix}} + L_b)\right)$. When $L_{\text{prefix}} \gg L_b$, compute approaches $1/K$ of linear expansion.

![Comparison of two compute approaches for tree-structured trajectories in RL training: DFS linearization with cross-leaf deduplication vs. prefix-tree shared packed attention](./assets/agentic-rl-tree-mask-vs-tree-msa.svg)

The table below compares seven distributed prefix-tree training systems:

| Training System | Venue / arXiv | Reuse Mechanism | Parallelism, Memory & Measured Speedup |
| :--- | :--- | :--- | :--- |
| **DPO Prefix Sharing** | `arXiv:2410.20305` | FlexAttention block-sparse mask + `position_ids` packing `[prompt, chosen, rejected]` | Limited to single-level microbatch prompt sharing, slower than FA3 at low prefix ratios |
| **Prefix Grouper** | `arXiv:2506.05433` | Two-stage Grouped Attention for flat GRPO (prefix self-attn + suffix with `[K_p, K_s]`) | Single-level flat root prefix only (asymptotic $O(1/G)$ FLOPs), no multi-level trees |
| **Tree Training** (Kwai) | `arXiv:2511.00413` | Multi-level prefix-tree packing + FA3 tree mask + `tree-scale` gradient & MoE multiplicity correction | Qwen3-30B MoE / 32B Dense **6.2×–6.3×** (`<1%` loss diff), TB 2.0 avg@4 **20.9 → 28.8** |
| **AReaL-DTA** | ICML 2026 (`arXiv:2602.00482`) | Dynamic DFS push/pop + chunked backward (2048/4096), reusing standard dense kernels | Peak memory $O(\text{longest path})$ (**>50%** reduction), $\tau^2$-bench **8.31×** (**2.28×** E2E) |
| **PrefixFlow** | `arXiv:2606.01143` | 3-stage schedule: A prefix fwd → B suffix reads cached $K/V$, accumulates $gK/gV$ → C prefix bwd | Full **5D parallelism** (TP/EP/CP/PP/DP) + async CPU offload (**-59.1%** HBM), up to **4.395×** |
| **psRL** | `arXiv:2608.25683` | Dynamic KV caching & adjoint gradient accumulation in verl + Megatron-LM across updates/ref/old logp | Validated up to Qwen3-235B MoE, up to **5.2×** throughput (**HARTS** `2608.28158` extends to hybrid linear attn) |
| **Tree-MSA** (MiniMax-M4) | `arXiv:2612.16864` | 16-token KV-block alignment + heavy-path-first DFS packing + tree-aware CP + bitmask MSA2 indexer | Cuts **25–83%** tokens, 192K M3.1 **1.77×** step (**1.31×** total), 512K–1M M4 **1.4×–2.5×** step |

Deploying prefix-tree training on large clusters requires handling four system constraints.

First is activation memory. Packing a hundred-branch tree into one sparse matrix easily causes OOM. AReaL-DTA uses DFS push/pop scheduling to bound peak activation memory to the longest single path. It also reuses standard dense kernels and runs 1.52×–1.70× faster than sparse FlexAttention.

Second is MoE routing multiplicity. Collapsing a shared prefix into one token copy alters expert load counts. To match linear expansion, the MoE auxiliary load-balancing loss must weight each prefix node by its downstream branch multiplicity. Both Tree Training (`tree-scale`) and PrefixFlow restore this weighting.

Third is ultra-long packing and tree-aware context parallelism (CP). At 512K–1M context, Tree-MSA uses heavy-path-first packing to keep the main trunk on the primary row, reducing prefix duplication from **14.2% to 4.3%**. Its tree-aware CP balances partitions by visible ancestor scan area $W(C)=\sum_{q\in C}|\mathcal{H}(q)|$, cutting indexer time by 40%. Paired with hierarchical inter-node KV exchange (-77% traffic) and a precompiled bitmask indexer (3.09× speedup), it supports 1M-context training while preserving bitwise train-inference alignment.

Fourth is upstream open-source integration. Maintainers are actively working on `verl#6689` (MAGI tree attention), `verl#8300` (FSDP shared-prefix packing), and `NVIDIA-NeMo/RL#4286` / `#4537` (Megatron shared-prefix packed rows).

---

## 5. Integration Checklist and Thresholds

### 5.1 Capture and Loss-Entry Checks

1. Select one of the verified prefix-forest captures from Section 2 (Miles v2, slime, SkyRL `skycap`, verl Tree, or NeMo RL Forest) and store logs in Harbor ATIF v2.0 Delta Mode.
2. Add two hard assertions at trainer entry: every session must satisfy $\sum_i n_{r,i} = S_r$ (as in SkyRL `check_rows()`), and every GRPO group must contain exactly $G$ unique sessions.
3. Default to DAPO `token-mean` loss reduction, paired with a sandbox compaction cap (such as slime `PreCompact`) or a mild length penalty.
4. When equal session weighting (`seq-mean-token-mean`) is required, apply clamped segment weights $w_{r,i}^{\text{clamp}} = n_{r,i} / \max(S_r, n_{\min})$ with `dp_schedule` same-step locking.
5. Under Dr. GRPO, verify that the constant denominator uses unique session count $B_{\text{sess}}$ rather than row count $N_{\text{rows}}$.

### 5.2 Summary Mask and Prefix-Tree Adoption Thresholds

Start with `mask=0` when an external Condenser handles compaction or when one gateway trains across heterogeneous black-box harnesses, and mask rejected drafts as in Prime-RL. Switch to `mask=1` when training native context management, backed by an SFT cold start or RECAP / SuffiCE dense supervision. Track mean summary length and post-compaction action KL continuously during training.

Adopt prefix-tree shared training based on profiled prefix redundancy. Measure the share of actor forward and backward time spent on `loss_mask=0` duplicated prefixes. Below 15%, DFS linearization with [Sequence Packing and Context Parallelism](/post/verl-cp-packing-logp-memory-opt) costs less to maintain. Above 30% (frequent mid-tree folding, explicit tree search, or 128K+ branching), adopt AReaL-DTA, Tree Training, PrefixFlow, psRL, or Tree-MSA according to hardware and model architecture.

---

## References

1. Z. Zhou, A. Qu, Z. Wu, S. Kim, A. Prakash, D. Rus, J. Zhao, B. K. H. Low, P. P. Liang. **[MEM1: Learning to Synergize Memory and Reasoning for Efficient Long-Horizon Agents](https://arxiv.org/abs/2506.15841)**. ICLR 2026 / arXiv:2506.15841, 2025. — Consolidates reasoning and memory into `<IS_t>` each turn and trains memory RL end-to-end with 2D masking.
2. X. Wu, K. Li, Y. Zhao, L. Zhang et al. **[ReSum: Unlocking Long-Horizon Search Intelligence via Context Summarization](https://arxiv.org/abs/2509.13313)**. arXiv:2509.13313, 2025. — External ReSumTool-30B segment resets and ReSum-GRPO, referenced in Sections 3 and 4 for the `mask=0` setting and segment-weighting analysis.
3. M. Kang, W.-N. Chen, D. Han, H. A. Inan et al. **[ACON: Optimizing Context Compression for Long-horizon LLM Agents](https://arxiv.org/abs/2510.00615)**. ICML 2026 / arXiv:2510.00615, 2025. — Gradient-free optimization of compression guidelines in natural-language space with distillation into a side compressor, representing the decoupled `mask=0` approach.
4. M. Lu, W. Sun, W. Du, Z. Ling, X. Yao, K. Liu, J. Chen. **[Scaling LLM Multi-turn RL with End-to-end Summarization-based Context Management (SUPO)](https://arxiv.org/abs/2510.06727)**. ACL 2026 / arXiv:2510.06727, 2025. — Theorem 3.2 proves that multi-segment end-to-end summarization gradients decompose into the sum of single-window sub-trajectory gradients.
5. W. Sun, M. Lu, Z. Ling, K. Liu, X. Yao, Y. Yang, J. Chen. **[Scaling Long-Horizon LLM Agent via Context-Folding](https://arxiv.org/abs/2510.11967)**. arXiv:2510.11967, 2025. — Introduces `branch()` / `return()` folding actions and FoldGRPO with process penalties.
6. R. Ye, Z. Zhang, K. Li et al. **[AgentFold: Long-Horizon Web Agents with Proactive Context Management](https://arxiv.org/abs/2510.24699)**. arXiv:2510.24699, 2025. — Pure-SFT multi-scale proactive folding cold-start baseline.
7. Tongyi Lab & G. Chen, Z. Qiao et al. **[Tongyi DeepResearch Technical Report](https://arxiv.org/abs/2510.24701)** & **[IterResearch: Rethinking Long-Horizon Agents with Interaction Scaling](https://arxiv.org/abs/2511.07327)**. arXiv:2510.24701 / ICLR 2026 (arXiv:2511.07327), 2025. — Markov workspace reconstruction with evolving report $S_t$, scaling a 40K window past a thousand turns.
8. Moonshot AI. **[Kimi-Researcher: End-to-End RL Training for Emerging Agentic Capabilities](https://moonshotai.github.io/Kimi-Researcher/)**. Technical Blog, 2025. — Design of an explicit `context_manager` and turn-level partial rollout.
9. J. Shao, Y. Miao, W. Zhang, B. Luo. **[FoldAct: Efficient and Stable Context Folding for Long-Horizon Search Agents](https://arxiv.org/abs/2512.22733)**. arXiv:2512.22733, 2025. — Analyzes naive `mask=1` gradient dilution and step-173 collapse, proposing separate losses, full-context KL, and selective segment dropping.
10. Y. Yan, L. Jiang, J. Jiang et al. **[InftyThink+: Effective and Efficient Infinite-Horizon Reasoning via Reinforcement Learning](https://arxiv.org/abs/2602.06960)**. ICML 2026 / arXiv:2602.06960, 2026. — Two-stage SFT cold start and trajectory-level RL jointly learning summary timing and content.
11. Z. Wang, H. Chen, J. Wang, W. Wei. **[Memex(RL): Scaling Long-Horizon LLM Agents via Indexed Experience Memory](https://arxiv.org/abs/2603.04257)**. arXiv:2603.04257, 2026. — Reversible indexed memory actions `CompressExperience` and `ReadExperience(index)`.
12. Y. Li, Z. Hou, Y. Jing, J. Tang, Y. Dong. **[CompactionRL: Reinforcement Learning with Context Compaction for Long-Horizon Agents](https://arxiv.org/abs/2607.05378)**. arXiv:2607.05378, 2026. — GLM-5.2 compaction RL system providing systematic ablations on `mask=1`/`0`, token-level loss, and cross-segment GAE.
13. Y. Jiang, M. Brbic, M. Moor. **[RECAP: Training Long-horizon LLM Agents with Context Compaction](https://arxiv.org/html/2611.31258v1)**. arXiv:2611.31258, 2026. — Behavioral distortion KL against a full-history self-teacher providing dense supervision for end-to-end compaction.
14. X. Xue, Y. Zhou, S. Tang et al. **[SuffiCE: Densifying Supervision for Context Compaction in Agentic Reinforcement Learning with Suffix-Compatibility Estimation](https://arxiv.org/abs/2611.41420)**. arXiv:2611.41420, 2026. — Deferred compaction with suffix-compatibility reward $R_z^{\text{suffice}}$, removing the need for SFT cold starts.
15. Qiying Yu, Zheng Zhang, Ruofei Zhu et al. **[DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476)**; Zichen Liu, Changyu Chen, Wenjun Li et al. **[Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO)](https://arxiv.org/abs/2503.20783)**; Zeng et al. **[Balanced Aggregation](https://arxiv.org/abs/2605.04077)**. arXiv, 2025–2026. — Sources for `token-mean`, constant-denominator normalization, and sign–length coupling in Section 3.3.
16. A. Kazemnejad, M. Aghajohari, E. Portelance et al. **[VinePPO: Refining Credit Assignment in RL Training of LLMs](https://arxiv.org/abs/2410.01679)** (ICML 2025); L. Feng, Z. Xue, T. Liu, B. An. **[GiGPO: Group-in-Group Policy Optimization for LLM Agent Training](https://arxiv.org/abs/2505.10978)** (NeurIPS 2025); Z. Yang et al. **[TreeRPO](https://arxiv.org/abs/2506.05183)**; Z. Hou et al. **[TreeRL](https://arxiv.org/abs/2506.11902)**; Y. Li et al. **[TreePO](https://arxiv.org/abs/2508.17445)**; H. Tran, Z. Yao, H. Yu. **[TEMPO](https://arxiv.org/abs/2509.18314)**; Y. Ji et al. **[Tree-GRPO](https://arxiv.org/abs/2509.21240)** (ICLR 2026). — Empirical evidence on shared-prefix overfitting in Section 3.1 and tree-level credit assignment methods in Section 4.2.
17. **[DPO Prefix Sharing](https://arxiv.org/abs/2410.20305)** (2024); Liu et al. **[Prefix Grouper](https://arxiv.org/abs/2506.05433)** (2025); Wang et al. **[Tree Training](https://arxiv.org/abs/2511.00413)** (2025/2026); Zhang et al. **[AReaL-DTA](https://arxiv.org/abs/2602.00482)** (ICML 2026); Li et al. **[PrefixFlow](https://arxiv.org/abs/2606.01143)** (2026); Yu et al. **[psRL](https://arxiv.org/abs/2608.25683)** (2026); **[HARTS](https://arxiv.org/abs/2608.28158)** (2026). — Sources for prefix-sharing and tree-based training systems in Section 4.3.
18. MiniMax Team & Ma et al. **[MiniMax-M4 / Forge V2.0 Technical Report](https://arxiv.org/abs/2612.11484)** & **[Tree-MSA](https://arxiv.org/html/2612.16864)**. arXiv:2612.11484 / arXiv:2612.16864, 2026. — Primary sources for AFlow side-call filtering in Section 2 and 16-token KV-block alignment, heavy-path-first packing, and tree-aware CP in Section 4.3.
19. Open-Source RL Frameworks & Standards: **[radixark/miles](https://github.com/radixark/miles)** (Session v2 PRs `#2126`/`#3258`/`#3657`), **[THUDM/slime](https://github.com/THUDM/slime)** (`TrajectoryManager` PRs `#1923`/`#2005`/`#2474`), **[skyrl-project/SkyRL](https://github.com/skyrl-project/SkyRL)** (`skycap` PRs `#2307`/`#2741`), **[verl-project/uni-agent](https://github.com/verl-project/uni-agent)** & **[verl-project/verl](https://github.com/verl-project/verl)** (`#5401`/`#7580`/`#8984`), **[NVIDIA-NeMo/RL](https://github.com/NVIDIA-NeMo/RL)** (Forest `#5068`/`#5127`) & **[NeMo/Gym](https://github.com/NVIDIA-NeMo/Gym)**, **[PrimeIntellect-ai/prime-rl](https://github.com/PrimeIntellect-ai/prime-rl)** & **[verifiers](https://github.com/PrimeIntellect-ai/verifiers)**, **[microsoft/agent-lightning](https://github.com/microsoft/agent-lightning)**, **[rllm-org/rllm](https://github.com/rllm-org/rllm)** (`#997`/`#999`), **[thinking-machines-lab/tinker-cookbook](https://github.com/thinking-machines-lab/tinker-cookbook)**, **[OpenHands/software-agent-sdk](https://github.com/OpenHands/software-agent-sdk)**, **[harbor-framework/harbor](https://github.com/harbor-framework/harbor)** & **[ATIF v1.7 / v2.0](https://github.com/harbor-framework/atif)** (`#1486`/`#4134`). — Primary sources for the nine frameworks and upstream/downstream protocols in Section 2.
