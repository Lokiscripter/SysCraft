---
title: "Trajectory Compaction and Branching in Agentic RL: Online Prefix Trees, Cross-Leaf Deduplication, and GRPO Weighting"
subtitle: "Dissecting online prefix-tree management under long-horizon history rewrites, open-source framework implementations, multi-row GRPO normalization, and prefix-shared training"
keywords: ["Agentic RL", "GRPO", "Context Compaction", "verl", "Train-Infer Consistency"]
summary: "Long-horizon agents compact, edit, or branch their history mid-run, breaking the linear trajectory assumption. This post breaks down online TITO prefix forests, major open-source RL framework implementations, GRPO deduplication and weighting across split sessions, summary loss-mask choices, and prefix-tree shared training."
sourceUpdated: "2026-12-16"
---

When multi-turn Agentic RL is wired up to real coding and research harnesses (Claude Code, Codex, OpenHands, Terminus), the first assumption to break is almost always the **trajectory data structure**. Conventional multi-turn training assumes append-only context: the input at turn $t+1$ is the turn-$t$ input concatenated with the turn-$t$ output and a new observation. In long-horizon tasks, history gets rewritten continuously.

As the context window fills up, an agent wipes its old prefix and writes a summary; when a tool returns 800+ tokens of logs or web content, the runtime folds older tool outputs in place; timeouts or formatting errors trigger same-prefix retries and rollbacks; and a main agent may spawn sub-agents that issue interleaved requests through the same gateway session. A flat linear array cannot represent this tree-shaped, multi-root history. Worse, splitting a single session into $K$ training rows and feeding them directly into standard GRPO causes three concrete calculation bugs: shared prefixes get duplicate gradient updates, multi-segment sessions cast multiple votes in group statistics, and short trailing segments skew the loss average.

> [!NOTE] Scope Across Related Posts on This Site
> - [Harbor, Harbor Hub, and the Agentic RL Integration Ecosystem](#/post/harbor-agentic-rl-harness-ecosystem): covers container task contracts, separate verifiers, and TITO entry points; this post picks up after gateway capture to examine tree building, leaf selection, and loss computation.
> - [Dissecting MiniMax-M4 Post-Training and RL Architecture](#/post/minimax-m4-rl-mopd-forge): covers M4's training paradigm, MOPD, and Forge V2.0; this post references only its AFlow side-call filtering and Tree-MSA for cross-system comparison.
> - [GRPO Algorithm Mechanics and Implementation](#/post/grpo-algorithm-mechanics): derives baseline GRPO, Schulman's $k_3$ KL estimator, and asymmetric clipping; this post focuses directly on statistical and aggregation fixes once a session expands into multiple rows.
> - [Score Centering](#/post/score-centering-off-policy-rl-gradient) and [SGLang RadixAttention and Radix KV Cache](#/post/sglang-radix-kv-cache): analyze retokenization-induced train-inference mismatch (TIM) and inference-side radix prefix sharing, referenced directly below.

---

## 1. Why Long-Horizon Agents Break Linear Trajectories

### 1.1 Four Types of History Rewrites in Real Harnesses

In long-horizon tasks, the agent runtime treats context as an editable workspace rather than an append-only log. Live requests hitting the inference gateway exhibit four patterns of history rewrites:

1. **Compaction Root Fork**: When context nears the window threshold (e.g., 64K / 128K), the agent self-summarizes or an external Condenser summarizes earlier turns. The next turn resets to `[system_prompt, summary, recent_turns]`, resetting the shared token prefix to length zero and opening a new root in the forest.
2. **Mid-Tree Child Fork (In-Place Tool Folding & History Editing)**: The harness keeps the header `[system, user_1, A_1]` intact but folds an 800+ token unit-test log or webpage `Tool_1` into a few dozen tokens (`Tool_1*`) before continuing. The trajectory branches beneath an existing non-leaf node.
3. **Sibling Branching / Retry (Same-Prefix Retries, Rollbacks, and Tree Search)**: Network-timeout retries, format-error resamples, rollbacks of bad actions, and explicit tree search at high-entropy positions all attach multiple sibling leaves under the same parent node.
4. **Interleaved Sub-Agent Roots**: The main agent spawns sub-agents via `task` / `subagent`. Both share the same gateway endpoint while maintaining separate system prompts and root prefixes, so their HTTP requests interleave on the wall-clock timeline.

A flat `token_ids` array is forced to truncate earlier history under pattern 1; cannot tell which ancestor nodes were overwritten or rolled back under patterns 2 and 3; and mixes main-agent and sub-agent turns into one sequence under pattern 4, corrupting causal context.

### 1.2 Why Post-Hoc Retokenization Fails: Online TITO Prefix Forests

Waiting until a session finishes and running `apply_chat_template` offline on the final text `messages` (Text-in-Text-out) fails on two fronts:

- **Irreversible loss of intermediate history**: After a header reset or mid-tree fold, the final `messages` list no longer contains pre-compaction turns or raw tool outputs. The trainer never sees how the summary was produced.
- **Retokenization drift amplifies train-inference mismatch**: Cross-boundary BPE merges, JSON key reordering in tool arguments, and stripped `<think>` blocks cause offline-retokenized `token_ids` to diverge from the sampled sequence. This busts KV cache reuse and amplifies the train-inference mismatch (TIM) analyzed in [Score Centering](#/post/score-centering-off-policy-rl-gradient).

By 2026, major frameworks converged on a shared capture abstraction: the **online TITO (Token-In-Token-Out) append-only prefix forest**. On every inference response, the gateway immediately locks the exact `prompt_token_ids`, `response_token_ids`, and `rollout_logprobs`, then runs longest-prefix matching against the session forest. Depending on match depth, the request takes one of four paths — linear append, mid-tree fork, sibling branch, or new root — and **never mutates or deletes recorded nodes in place**.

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

This design separates *lossless capture* from *training policy*: the gateway records the exact token topology faithfully, while decisions on dropping retries, training on summaries, or including sub-agents in the main policy are deferred until the session finishes and receives its terminal reward.

### 1.3 Interactive Lab: From Online Tree Construction to Cross-Leaf Deduplication and Session Weighting

The interactive lab below walks through online tree building, DFS expansion, cross-leaf `loss_mask` ownership, and final GRPO weighting across all four scenarios:

- Switch among the 4 scenarios at the top, step through turn by turn, and click nodes to inspect node attributes and the TITO token tape.
- In the compaction reset scenario, toggle `mask=1` vs. `mask=0` on `A_sum` to see how session total unique tokens $S_r$ and the two segment weights update together.
- In the mid-tree tool folding and shared-prefix branching scenarios, jump to sample extraction and click individual training rows to verify that `A_1` keeps `mask=1` only on Row 1 and flips to `0` (already claimed) on subsequent rows.
- In the final math panel, toggle between weighted `seq-mean-token-mean` and DAPO `token-mean`, and drag the $n_{\min}$ slider to inspect clamping on ultra-short sessions (on narrow viewports, use the fullscreen toggle in the top right).

```interactive title="Interactive Lab: Online Prefix-Tree Construction, Cross-Leaf Deduplication, and Session Weighting in Agentic RL" height="740"
./assets/agentic-rl-trajectory-tree-lab.html
```

---

## 2. How Major Open-Source RL Frameworks Build Trees and Split Segments

In 2026, most coding and terminal RL frameworks rewrote their multi-turn trajectory managers along a clear three-generation progression: greedy linear splitting → append-only prefix forests with leaf pickers → prefix-tree shared-compute packing.

### 2.1 Comparison of Nine Open-Source Frameworks and Protocols

The table below compares nine representative systems against their public mainline codebases and technical reports:

| Framework / System | Online Structure | Compaction & Mid-Tree Edits | Retries & Sub-Agents | Dedup vs. Tree Attention | Summary Mask | GRPO Session Dedup | Loss Aggregation Boundary |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Miles (v2)** (`radixark/miles`) | `SessionTree` forest | Reset opens new root; edits fork at deepest match | Default `drop_same_prompt_retries`; sub-agents form roots | `min(leaf_id)` ownership after leaf picking; no tree attention | Default `1` (filterable) | Dedup & broadcast by `rollout_id` | `rollout_mask_sums` + `dp_schedule` same-step lock |
| **slime** (`THUDM/slime`) | `sid`-keyed `MessageNode` tree | Reset opens new root; `<1024` assistant rewrites merge; `PreCompact` cap | 3-state `DriftKind`; sub-agents form roots | `response_trained` first-claim; no tree attention | Default `1` | Dedup by `(group_index, rollout_id)` | Step-level `rollout_mask_sums` + `dp_schedule` + session batch size |
| **SkyRL** (`skycap`) | Dual-indexed `MessageGraph` forest | Fork at divergence or open new root (`bridged=False`) | `delta_hash` reuse; sub-agents share `TrajectoryID` | `all_paths` first-path claim; `check_rows()` errors on duplicates | `1` under `all`; excludable under `final` | Compute on `is_last_step=True` row & broadcast | `token_mean` / `prompt_mean` safe; **avoid `sequence_mean`** |
| **verl / Uni-Agent** (V1) | Chain or `TreeGatewaySession` | Split; optional Rollback for last-assistant edits | `AgentContext` parses `x-claude-code-*`; coalesces identical concurrent requests | Tree locks old-chain ancestors into `prompt_ids` by `chain_id`; tree attention pending (`#6689`/`#8300`) | Default `1` (selectable) | Compute on last row per `{uid}_{session_id}` (note `#8984`) | `token-mean` safe; **`seq-mean-token-mean` inflates by row count** (`verl#7580`) |
| **NeMo RL** (Forest + Gym) | `ReplaySummary` forest (v3) | Reset/edits open new root; `#5127` invalidates tampered assistant turns | `returned_history` drops retries; `all_captured` keeps forks; sub-agents form roots | Shared ancestors trained once; independent packing (`#4286` pending) | `returned_history` skips unreferenced; `all_captured` trains all | `build_logical_owner_batch` fans out by `logical_rollout_id` | **Forces `global_token_mean`**; padding tagged `ROUTER_EXCLUDED_ROWS` |
| **MiniMax-M4 / Forge V2.0** | KV-block-aligned ($B_k=16$) prefix tree + AFlow | Gateway detects compaction; heavy-path-first packing | Retries & sub-agents kept on branches with shared trajectory ID | **Tree-MSA true tree attention**: shared prefixes computed once in fwd/bwd | **Side-call filtered (`0`)**: AFlow masks auxiliary summaries | Session-level CISPO + per-token MOPD | Group total-token norm ($\frac{1}{\sum \lvert y_i \rvert}$), split-invariant |
| **Prime-RL + `verifiers` v1** | `Trace.nodes` + semantic `ParentLink` DAG | Distinguishes `compaction` vs. `compaction_attempt` | SDK retries keep last commit; `subagent_call` counts toward total tokens | `routing.token_layout` first-branch claim; no tree attention | **Adopted `1`, rejected `0`** | 1 `Trace` = 1 reward & 1 vote | Token-level or `loss_aggregation="prompt"` ($1/T_{\text{group}}$) |
| **Agent Lightning v1.0** | Ordered triples → greedy linear merge | Prefix mismatch cuts into a new row | Interleaved sub-agents fragment segments; no tree | No tree structure | Train all by default (pre-filterable) | `compute_rollout_level_advantage` via `rollout_id_list` | `per_rollout_mean` via `rollout_tokens * num_trained_rows` |
| **rLLM / Tinker Cookbook** | Linear `Trajectory` → `_is_prefix` | Mismatch ends current segment, opens new `Datum`/row | Interleaving shatters prefixes (`rllm#997` proposes header-based split) | No tree structure | Trains all steps in segment | Tinker by `Trajectory`; rLLM by `is_last_step` | Tinker per `Datum`; rLLM under verl inflates `seq-mean-*` (`rllm#999`) |

Upstream harnesses are exemplified by **OpenHands**'s immutable Condenser, while the interchange schema is converging on **Harbor ATIF v1.7 → v2.0** (see Section 2.4).

### 2.2 First Generation: Greedy Linear Prefix Merging

First-generation implementations scan call logs in chronological order and only check whether the next turn's `prompt_ids` strictly extends the current prefix:

- **Tinker Cookbook**: `trajectory_to_data()` in `tinker_cookbook/rl/data_processing.py` uses `_is_prefix()` to merge `(ob, ac)` steps into a `tinker.Datum`, starting a new `Datum` on any mismatch.
- **rLLM**: `_process_trajectory()` in `rllm/trainer/verl/transform.py` follows the same rule. Interleaved main/sub-agent calls repeatedly fragment sequences; community PRs `rllm#997` (split streams by request headers) and `rllm#999` (`rollout-mean` aggregation) target these gaps.
- **Agent Lightning v1.0**: `rollout_adapter.py` concatenates linearly via `ids_startswith`. Although it adds `rollout_level_advantage.py` and `per_rollout_loss.py` (reducing by `rollout_token_counts[rollout_id] * num_trained_rows`), the underlying structure still lacks an explicit tree.

Greedy splitting works for single-threaded loops with occasional full resets. Once mid-tree folding or concurrent sub-agents appear, chronological order no longer matches causal parent-child order, and prefixes shatter.

### 2.3 Second Generation: Append-Only Prefix Forests and Leaf Selection

Six major frameworks converged in 2026 on the pattern: online tree building → offline leaf picking → cross-leaf deduplication. Below are the implementation details and boundaries beyond Table 2.1:

- **Miles Session Server v2 (`radixark/miles`)**: PR `#2126` introduced the prefix forest, and PR `#3258` removed the `active_leaf` cursor that broke under interleaved requests. `miles/rollout/session/v2/tree_trajectory.py` maintains `roots`, `nodes`, and a `MAX_NODES` cap; `find_attach_point()` matches full `delta_messages` using `--session-message-matcher` (`strict` / `loose_tool_call` / `role_content_only` / custom), breaking depth ties by latest `seq`. The default policy in `picker_hub/`, `drop_same_prompt_retries` (PR `#3657`), calls `drop_rolled_back_leaves(..., sibling_prompt_must_match=True)` and compares `accumulated_token_ids[:prompt_len]` via `_same_prompt`, dropping only identical-prompt retries while preserving distinct explorations and sub-agents. Strict `drop_rolled_back_leaves` prunes older siblings under any non-root parent, while still protecting root-level sub-agents via prompt matching. After leaf picking, `default_postprocess.py` assigns `owner_by_node_id[nid] = min(leaf_id)`, zeroes out `completion_span` for non-owners, and broadcasts `trajectory_reward`. `miles/utils/dp_schedule.py` pins all rows sharing a `rollout_id` to the same optimizer step; v2 currently rejects `--group-rm`, `--partial-rollout`, and `--recompute-logprobs-via-prefill`.
- **slime `TrajectoryManager` (`THUDM/slime`)**: In May 2026, PR `#1923` initially hardcoded `subagent`/`wipe`/`final` in `examples/coding_agent_rl/middleware.py` and divided rewards by `K` under `SWE_LIST_TRAJECTORY=1`. Three weeks later, PR `#2005` (`slime/agent/trajectory.py`) rewrote it into a `sid`-keyed `MessageNode` tree where every row keeps the full `reward` and deduplicates by `(group_index, rollout_id)`. Nodes distinguish `turn: TurnRecord` from `turn=None`: short rewrites of the final assistant message (`len(output_ids) < fork_threshold=1024`) are merged in place by `_try_merge_assistant_rewrite()`, demoting the old leaf to `turn=None`. `_split_chain_into_builders()` handles three `DriftKind` states: `CLEAN`, `REALIGN` (when drift is trailing and below threshold, zero out the tail `loss_mask` and continue on the same row), and `FORK` (start a new `_SampleBuilder`). PR `#2474` (`slime/agent/harness/compaction.py`) adds `PreCompact`/`PostCompact` hooks with file-locked `compaction.json` tracking, stopping over-budget sessions and marking them `Sample.Status.TRUNCATED`.
- **SkyRL `skycap` (`skyrl-project/SkyRL`)**: PRs `#2307`/`#2741` integrate `skycap` under `skyrl/integration/harbor_skycap/`. `MessageGraph` (`skycap/src/skycap/graph.py`) separates identity from matching with dual indices: `_by_delta[(parent, delta_hash)]` enforces node uniqueness (with `model_delta_hash` incorporating sampling parameters), while `_by_match[(parent, match_hash)]` points to the latest matching sibling under the same parent and supports `.alias()` for equivalent BPE tokenizations. In `paths.py`, `all` deduplicates with `trained: set[int]`, whereas `final` selects the path ending latest (source comments warn that custom rules are needed when side-channel summaries or sub-agents finish after the main thread). All custom extractors pass through `check_rows()`, which raises `ValueError` on any duplicated target token.
- **verl / Uni-Agent (`verl-project/uni-agent` + `verl` V1)**: Chain mode (`GatewaySession`, default) wraps `ContinuousTokenBuilder` in `MessageCodec`: compaction triggers a Split, `enable_last_assistant_rollback=true` rolls back last-assistant edits in place, and `coalesce_reserved_exact_requests=true` deduplicates identical concurrent requests. Tree mode (`use_tree_trajectory_manager: true`) binds a 1-based `chain_id` to every `MessageNode` at insertion time. During `finalize()`, `_linearize_path()` locates the first node (`chain_start`) matching the current `leaf.chain_id`; earlier ancestors from older chains go straight into initial `prompt_ids` (`response_mask=0`), preventing ownership drift even if `trajectory_selection` (`all`/`longest`/`select_fn`) filters or reorders leaves later. `AgentContext` parses `x-claude-code-session-id`, `agent-id`, and `parent-agent-id` to isolate agents, returning HTTP 400 rather than guessing parent IDs when headers exceed 512 chars, are malformed, or hit opaque remote compaction endpoints.
- **NVIDIA NeMo RL Forest (`NVIDIA-NeMo/RL` + `NeMo-Gym`)**: Mainline merged `RL#5068`/`RL#5127` and `Gym#4128` (`ReplaySummary` + `vllm_worker` TQ staging, schema v3). Setting `token_capture.forest.invalidate_rewritten_history: true` zeroes out the entire session if any prior assistant turn is tampered with (first-turn sub-agents with no prior assistant history pass through). `selection_policy` (`returned_history` / `all_captured` / custom) enforces **parent closure** — selecting a child without its parent raises `selection_not_closed` and masks the whole session — alongside `max_rows_per_rollout` and `mask_uncontinued_roots` to cap long-tail row fanout. `pad_forest_step_rows` marks padding rows as ownerless with `sample_mask=0` and `ROUTER_EXCLUDED_ROWS` to avoid polluting MoE routing; `seq_logprob_error_threshold` aggregates across all unique generated tokens in the session (`owner_failure_scope: owner`).
- **Prime-RL + `verifiers` v1 (`PrimeIntellect-ai`)**: `verifiers/v1/graph.py` and `trace.py` label five semantic edge types via `ParentLink` (`subagent_call`, `continuation`, `compaction_attempt`, `compaction`, `format_violation`). `Trace.branches` sets `trainable=True` on a dangling `compaction_attempt` only if a subsequent `ParentLink(type="compaction")` adopts it or if it triggers a `format_violation`; rejected drafts stay in the audit trail with `trainable=False`. `grpo.py` sums unique generated tokens across main and sub-agents into `length_penalty_tokens`, preventing models from dodging length penalties by offloading work to sub-agents.

### 2.4 Upstream & Downstream Formats: OpenHands Condenser and Harbor ATIF v1.7 → v2.0

Upstream, the **OpenHands SDK** (`openhands/sdk/context/condenser/`) implements `LLMSummarizingCondenser` without mutating the underlying event stream: an independent summary model emits immutable `Condensation` / `CondensationSummaryEvent` records, pins the index-0 `SystemPromptEvent`, and projects a compacted `View`. Its local SQLite WAL also logs `fork` references and inline sub-agent events carrying `child_operation` and `data.conversation_id`.

At the data interchange layer, **Harbor ATIF** shipped two revisions in 2026:
- **ATIF v1.7** (`harbor#1486`, April 2026, contributed by NVIDIA): built on v1.4's `continued_trajectory_ref` by adding `subagent_trajectories` / `trajectory_id`, `is_copied_context` (preventing SFT from double-fitting copied compaction steps), and `step.extra.context_management` to classify `compaction`/`pruning`/`injection` and `replace`/`append`/`truncate`.
- **ATIF v2.0** (RFC 0004 `harbor#4134`, December 2026, `atif 2.0.0rc1`): moves to dual-mode NDJSON (append-only event stream `.atif-e.jsonl` and rolled-up `.atif.jsonl` / `.atif.tar.zst`). Compaction segments, retries, and sub-agents from one session are stored as sibling `trajectory` rows linked via `parent_trajectory_id` and `parent_reason` (`subagent`, `fork`, `rewind`, `retry`, `candidate`, `compaction`, `continuation`, `other`). It supports both **Delta Mode** (`parent_steps_excluded: true` + `first_step_id`) and **Self-Contained Mode** (`original_trajectory_id`), and promotes compaction metadata to top-level `Step.compaction: CompactionInfo` (`trigger`, `boundary`, `step_id_start/end`, `summary`, `tokens_before/after`, `compaction_trajectory_id`).

---

## 3. Computing Unbiased GRPO After Splitting One Session Into Multiple Rows

When an agent session compacts 3 times, expanding it yields 4 training rows. Feeding those 4 rows into standard GRPO as 4 independent samples introduces three concrete errors: shared prefixes receive duplicate updates, multi-segment sessions get extra votes in the group mean, and short segments distort the loss average.

### 3.1 Shared Prefixes Must Not Accumulate Duplicate Gradients

After mid-tree folding or same-prefix branching, multiple training rows share an earlier assistant prefix. If every row marks that shared prefix with `loss_mask=1`, any generated token appearing in $c_t$ rows is updated $c_t$ times during backpropagation.

Suppose session $r$ expands into $K_r$ training rows, with mask $m_{r,i,t} \in \{0,1\}$ at token $t$ of row $i$, and valid token count $n_{r,i} = \sum_t m_{r,i,t}$ on row $i$. Let $S_r$ be the total number of unique generated tokens in session $r$, and let $\ell_{r,i,t}$ be the per-token policy loss (see [GRPO Algorithm Mechanics and Implementation](#/post/grpo-algorithm-mechanics) for the base definition). Under token-summed objectives (DAPO, Dr. GRPO, PPO), the total gradient for session $r$ becomes:

$$
\sum_{i=1}^{K_r} \sum_{t} m_{r,i,t}\,\nabla_\theta \ell_{r,i,t} = \sum_{t \in \text{session } r} c_t\,\nabla_\theta \ell_{r,t}
$$

Earlier turns have higher multiplicity $c_t$ (up to $K_r\times$), pushing the model to overfit shared prefixes. TreeRL (`arXiv:2506.11902`, Table 3) showed in ablation that removing the $|L(s_n)|^{-1/2}$ down-weighting on shared non-leaf nodes drops average accuracy by **1.9 percentage points**. Under `seq-mean-token-mean`, double counting also inflates the denominator $n_{r,i}$, diluting gradients on the unshared suffix of the same row.

**Fix**: When exporting training rows, ensure every unique generated token in session $r$ has `loss_mask=1` in exactly one row. All other rows retain the prefix solely for causal conditioning with their mask zeroed (e.g., Miles `min(leaf_id)`, SkyRL `check_rows()`, or verl `chain_id` from Section 2):

$$
\sum_{i=1}^{K_r} m_{r,i,t} = 1 \qquad \Longrightarrow \qquad \sum_{i=1}^{K_r} n_{r,i} = S_r
$$

### 3.2 One Session Gets One Vote in Group Advantage Estimation

Even after cross-leaf deduplication, a prompt group of $G$ sessions expands to $N_{\text{rows}} = \sum_{r=1}^G K_r$ training rows. Running GRPO group mean and variance directly over those $N_{\text{rows}}$ rows gives a session split into $K_r$ rows $K_r$ votes:

$$
\hat{\mu}_G^{\text{naive}} = \frac{\sum_{r=1}^G K_r R_r}{\sum_{r=1}^G K_r} = \mu_G + \frac{\operatorname{Cov}_G(K, R)}{\bar{K}}, \qquad \big(\hat{\sigma}_G^{\text{naive}}\big)^2 = \frac{\sum_{r=1}^G K_r (R_r - \hat{\mu}_G^{\text{naive}})^2}{\sum_{r=1}^G K_r}
$$

Here $G$ is the number of sessions in the group, $R_r$ is session $r$'s terminal reward, $\mu_G$ is the true session-level mean, and $\bar{K}$ is the average row count per session. Failing sessions typically require more trial-and-error and trigger compaction more often (documented empirically in ReSum Fig. 2 and CompactionRL Fig. 3). Consequently $\operatorname{Cov}_G(K, R) < 0$, systematically pulling the group mean downward.

Take a concrete example: 4 sessions in one group with rewards $R = [1, 0, 1, 0]$ and expanded row counts $K = [1, 4, 2, 3]$ (10 rows total):

- **Computed over 4 sessions (1 vote per session)**: $\mu_G = 0.50$, $\sigma_G = 0.50$, giving advantages $A_r = [+1.00,\ -1.00,\ +1.00,\ -1.00]$.
- **Computed directly over 10 rows**: $\hat{\mu}_G^{\text{naive}} = 0.30$, $\hat{\sigma}_G^{\text{naive}} = \sqrt{0.21} \approx 0.4583$, shifting advantages to $[+1.5275,\ -0.6547,\ +1.5275,\ -0.6547]$.

Positive advantages inflate by **53%** (`+53%`), while negative penalties shrink by **35%** (`-35%`). Worse, this skew shifts unpredictably with task difficulty and compaction frequency.

**Fix**: Before computing $\mu_G$, $\sigma_G$, and $A_r$, deduplicate to the $G$ unique sessions by `rollout_id` (or `session_id`), asserting reward consistency within each session, then broadcast $A_r$ back to all $K_r$ rows of that session.

> [!WARNING] Edge Case With `use_kl_in_reward` on Multi-Segment Sessions
> Implementations that pick the last row to compute advantage and broadcast it (such as `verl` V1 `compute_advantage_for_multi_trajectories`) miss the KL penalty from earlier compacted segments when `use_kl_in_reward=True` (tracked in `verl#8984`). For multi-segment training, keep KL in the loss function so it is accounted for per token.

### 3.3 Loss Aggregation Determines Whether Split Segments Bias Gradients

Consider a training batch containing $B_{\text{sess}}$ unique sessions expanded into $N_{\text{rows}} = \sum_{r=1}^{B_{\text{sess}}} K_r$ rows. Reducing per-token losses to a scalar behaves very differently across the three common aggregation modes.

#### 1. `seq-mean-token-mean`: Weighting by Valid Token Share

`seq-mean-token-mean` requires every session to carry equal weight ($1/B_{\text{sess}}$) and every generated token within a session to carry equal weight ($1/S_r$). Averaging directly across the $N_{\text{rows}}$ rows introduces two distortions:

- **Multi-segment sessions get extra total weight**: Session $r$ receives share $K_r / N_{\text{rows}}$, so a 4-row session with 3 compactions gets **4×** the gradient share of a single-row session (note that the original ReSum-GRPO §3.3 formula averages over total segments $\sum_g n_g$).
- **Short trailing segments explode per-token gradients**: Using the same $B_{\text{sess}}=4, N_{\text{rows}}=10$ batch, suppose a session with $S_r = 3{,}620$ total generated tokens emits only $n_{r,K_r}=20$ closing tokens after its final compaction. Each of those 20 tokens gets amplified relative to its true weight by:

$$
\frac{1 / (N_{\text{rows}} \cdot n_{r,K_r})}{1 / (B_{\text{sess}} \cdot S_r)} = \frac{4 \times 3{,}620}{10 \times 20} = 72.4\times
$$

Those 20 closing tokens overwhelm the preceding three thousand tokens of reasoning.

**Fix**: Weight row $(r,i)$ by $w_{r,i} = n_{r,i} / S_r$ (so $\sum_i w_{r,i} = 1$), then divide by the batch weight sum $W_{\mathcal{B}} = \sum w_{r,i} = B_{\text{sess}}$:

$$
\mathcal{L}_{\text{weighted}}^{\text{SMTM}} = \frac{1}{W_{\mathcal{B}}} \sum_{r=1}^{B_{\text{sess}}} \sum_{i=1}^{K_r} w_{r,i} \left(\frac{1}{n_{r,i}} \sum_{t \in \text{row}(r,i)} \ell_{r,i,t}\right) = \frac{1}{B_{\text{sess}}} \sum_{r=1}^{B_{\text{sess}}} \frac{1}{S_r} \sum_{i=1}^{K_r} \sum_{t \in \text{row}(r,i)} \ell_{r,i,t}
$$

The per-row $n_{r,i}$ factors cancel cleanly. Even when a session's $K_r$ rows land on different microbatches or DP ranks, each rank simply accumulates weighted loss sums and weights, then all-reduces and divides by $B_{\text{sess}}$ to recover the exact gradient. Both Miles and slime implement this by passing `rollout_mask_sums` ($S_r$) to `get_sum_of_sample_mean()` and using `dp_schedule` to lock each session to one optimizer step.

**Lower length clamp ($n_{\min}$)**: Equal session weighting has one remaining edge case. If a session crashes on a tool error after emitting only $S_r = 4$ tokens, each token carries **$250\times$** the weight of a token in a normal $1{,}000$-token session. Lower-bounding the denominator by $n_{\min}$ fixes this:

$$
w_{r,i}^{\text{clamp}} = \frac{n_{r,i}}{\max(S_r, n_{\min})}
$$

With $n_{\min}=256$, the per-token weight ratio of a 4-token crash relative to a $1{,}000$-token session drops from $250\times$ to $1000/256 \approx \mathbf{3.91\times}$. Using $B_{\text{sess}}$ as the global denominator preserves the $\frac{1}{B_{\text{sess}} n_{\min}}$ cap even if an entire batch consists of short failures; using $\sum w_{r,i}^{\text{clamp}}$ plugs directly into standard weighted-mean reducers (accumulating weights per microbatch) and equals $B_{\text{sess}}$ whenever every $S_r \ge n_{\min}$.

Here is a reference implementation combining all three fixes:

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

- **DAPO `token-mean` (`arXiv:2503.14476`)**:

$$
\mathcal{L}_{\text{DAPO}} = \frac{\sum_{r,i,t} \ell_{r,i,t}}{\sum_{r,i} n_{r,i}} = \frac{\sum_{r,t} \ell_{r,t}}{\sum_{r} S_r}
$$

Once cross-leaf and session-advantage deduplication are in place, any non-overlapping split leaves this objective unchanged and needs no per-row weights. NeMo RL Forest (which enforces `global_token_mean`), MiniMax-M4 CISPO, and SkyRL default to this route. CompactionRL (`arXiv:2607.05378`) showed in ablation that dropping token-level loss cuts GLM-4.5-Air from 66.4 to 60.0 on SWE-bench Verified and from 26.2 to 21.3 on TB 2.0. The trade-off is that a session's total gradient scales with $S_r$: *Balanced Aggregation* (Zeng et al., `arXiv:2605.04077`) points out sign–length coupling when long failed trajectories far outweigh short successful ones, which calls for compaction caps or mild length penalties.

- **Dr. GRPO `seq-sum-token-const` (`arXiv:2503.20783`)**: Uses $A_r = R_r - \mu_G$ with a constant denominator $\frac{1}{B_{\text{sess}} \cdot C_{\max}} \sum_{r,i,t} \ell_{r,i,t}$. It is also split-invariant, provided the denominator uses unique session count $B_{\text{sess}}$ rather than row count $N_{\text{rows}}$; substituting $N_{\text{rows}}$ silently shrinks the effective learning rate by $B_{\text{sess}} / N_{\text{rows}}$ as compaction frequency rises later in training.

> [!WARNING] Three Common Misconfigurations in Open-Source Aggregators
> 1. **SkyRL**: `token_mean` / `prompt_mean` are safe; `sequence_mean` in `ppo_utils.py` still normalizes by training row count `loss_mask.any(-1).sum()`.
> 2. **verl**: `token-mean` is safe; `seq-mean-token-mean` in `agg_loss()` still counts training rows into `global_batch_size` (`verl#7580` proposes row-level `loss_weight`, pending merge).
> 3. **rLLM (verl backend)**: Affected by the same behavior; explicitly configure `token-mean` until `rllm#999` (`rollout-mean`) lands.

```mermaid
%% caption: GRPO deduplication and weighting pipeline after expanding one session into K rows
flowchart LR
    IN["Single Session Expanded<br/>K_r Training Rows<br/>(N_rows = Σ K_r)"] --> D1["1. Cross-Leaf Dedup<br/>Shared prefix mask=1 once<br/>Σ_i n_{r,i} = S_r<br/>Eliminates c_t× gradients"]
    D1 --> D2["2. Session-Level Advantage<br/>Dedup by rollout_id to G<br/>Compute μ_G, σ_G & broadcast A_r<br/>Eliminates multi-vote skew"]
    D2 --> D3{"3. Session-Weighted Reduction"}

    D3 -->|"Equal Session (SMTM)"| M1["Segment Weights + n_min Clamp<br/>w_{r,i} = n_{r,i} / max(S_r, n_min)<br/>Denom: B_sess or Σw"]
    D3 -->|"DAPO Route"| M2["Global token-mean<br/>Σ ℓ / Σ S_r<br/>Naturally split-invariant"]
    D3 -->|"Dr. GRPO"| M3["Fixed Constant Denom<br/>Σ ℓ / (B_sess · C_max)<br/>Never use row count N_rows"]
```

---

## 4. Should Summary Turns Be Trained, and How to Avoid Recomputing Shared Prefixes

With tree capture and loss reduction fixed, two questions govern the performance ceiling and training throughput: should summary turns use `mask=1` or `mask=0`, and can shared prefixes be computed only once?

### 4.1 Setting `mask=1` vs. `mask=0` on Summary Turns

Context-compaction RL work from 2025–2026 splits into two tracks: external side-channel summarization (`mask=0`) and joint end-to-end self-summarization (`mask=1`).

| Method | Venue / arXiv | Trajectory Splitting & Training Mechanism | Summary Mask | Key Empirical Findings |
| :--- | :--- | :--- | :--- | :--- |
| **ReSum / ReSum-GRPO** | `arXiv:2509.13313` | External `ReSumTool-30B` resets to $(q, s^{(k)})$; splits into $K+1$ segments with broadcast $\hat{A}_g$ | **`0`** (external) | +4.5% training-free over ReAct; +8.2% more with 1K-sample RL; original §3.3 lacks segment weighting |
| **ACON** | ICML 2026 (`arXiv:2510.00615`) | Gradient-free optimization of compression guidelines in NL space; distills lightweight side compressor | **`0`** (side-channel) | Cuts peak tokens 26–54% on AppWorld / OfficeBench; fits black-box APIs |
| **MEM1** | ICLR 2026 (`arXiv:2506.15841`) | Merges thought and memory into `<IS_t>` and prunes prior turns; 2D mask packs single sequence for PPO / Reinforce++ | **`1`** (end-to-end) | Cuts peak inference tokens 3.7×; packed training sequence still grows linearly with turns |
| **SUPO** | ACL 2026 (`arXiv:2510.06727`) | Self-summarizes at threshold $L$ (up to $S$ times); Theorem 3.2 decomposes exact gradient into sum of $I+1$ segments | **`1`** (end-to-end) | Breaks sampling and training context caps; scales summary count at test time |
| **Context-Folding (FoldGRPO)** | `arXiv:2510.11967` | `branch()` / `return()` isolates and folds sub-tasks with process penalties for length/scope/failure | **`1`** (end-to-end) | Shrinks active context 10× on deep research & SWE; beats linear summarization |
| **AgentFold** | `arXiv:2510.24699` | Granular condensation and deep consolidation folding actions; pure **SFT** on Qwen3-30B-A3B | N/A (pure SFT) | Reaches 36.2% BrowseComp / 47.3% BrowseComp-ZH with zero RL, highlighting SFT cold start |
| **Tongyi DeepResearch / IterResearch** | `arXiv:2510.24701` / ICLR 2026 (`2511.07327`) | Markov workspace reconstruction producing report $S_t$ per step; trained with DAPO or EAPO discounted sampling | **`1`** (end-to-end) | IterResearch scales a 40K window to 2,048 turns (+14.5 pp avg across 6 benchmarks) |
| **Kimi-Researcher** | Moonshot Blog (2025) | `context_manager` + efficiency-decayed reward $r\cdot\gamma^{T-i}$ + turn-level partial rollout | Manager-driven | Scales turns from `<10` to `>50`; partial rollout speeds sampling by $\ge 1.5\times$ |
| **FoldAct** | `arXiv:2512.22733` | Separates summary and action losses (hallucination $-0.2$ / retention $+0.2$) + full-context KL + selective segment drop | **`1`** (separate loss) | Fixes naive joint RL collapse at step 173; 5.19× faster, 80.7% less memory |
| **InftyThink+** | ICML 2026 (`arXiv:2602.06960`) | Sawtooth iterative CoT + 2-stage SFT cold start + trajectory RL for summary timing and content | **`1`** (end-to-end) | +21% on AIME24 for DeepSeek-R1-Distill-Qwen-1.5B with lower latency than long CoT |
| **Memex(RL)** | `arXiv:2603.04257` | Reversible indexed memory: `CompressExperience` writes external KV, `ReadExperience(index)` restores verbatim | **`1`** (read+write) | Success rate 24.2% → 85.6%; peak context drops 16.9K → 9.6K |
| **CompactionRL** | `arXiv:2607.05378` (GLM-5.2) | Single-rollout PPO on slime + retains $k=2$ atomic post-summary steps + token loss + cross-segment GAE | **`1`** (with `0` ablation) | `mask=1` beats `0` by +1.5/+7.8 pts (30B) and +1.9/+4.5 pts (106B) |
| **RECAP** | `arXiv:2611.31258` | Behavioral distortion objective $D_t(m_t)$ (KL vs. full-history self-teacher), splitting summary reward + action self-distillation | **`1`** (self-distill) | 32K×4 beats terminal GRPO by +4.6% BrowseComp-Plus / +4.3% SWE, approaching 128K |
| **SuffiCE** | `arXiv:2611.41420` | Deferred compaction: run $L=3$ suffix steps $\sigma$ on full context, replay on compacted state for $R_z^{\text{suffice}}$ | **`1`** (compat. reward) | No SFT cold start needed; +5.7% compute overhead; +2.6–7.3 pts across 3 benchmarks |

#### When to Use `mask=0`

`mask=0` fits setups where compaction is performed by an independent Condenser (OpenHands `LLMSummarizingCondenser`, ReSumTool-30B, ACON) or where a gateway serves 40+ heterogeneous black-box harnesses (MiniMax-M4 AFlow). It treats compaction as an environment transition so the main policy learns to continue from compacted states without memorizing harness-specific prompt templates.

The ceiling is bounded by the external summarizer's fidelity. On the same model and task, SuffiCE (`arXiv:2611.41420`, Table 3) measured **75.6** with a frozen external summarizer, **81.5** with joint self-summarization, and **85.1** with suffix-compatibility supervision.

#### When to Use `mask=1`, and Three Stability Obstacles

When the main model manages its own context, enabling `mask=1` pays off directly. **CompactionRL** (`arXiv:2607.05378`, GLM-5.2 750B-A40B) provides three controlled ablations:
- Swapping only the summarizer swings SWE-bench Verified by **6.5 percentage points** (49.0 → 55.5).
- Turning off the summary loss (`w/o sum. loss`) drops GLM-4.7-Flash (64K×4) on SWE-bench Verified / Terminal-Bench 2.0 from **56.0 / 20.2** to **54.5 / 12.4**, and GLM-4.5-Air (80K×4) from **66.4 / 26.2** to **64.5 / 21.7**. Training logs show that under `mask=0`, summaries shrink over training and drop critical details.
- Removing cross-segment GAE $\widehat{A}_{s,i} = (\gamma\lambda)^{N_{>s}} A_{s,i}^{\text{loc}}$ pulls GLM-4.5-Air down to 63.0 / 22.5.

Turning on `mask=1` directly requires handling three stability obstacles:
1. **Gradient dilution and distribution shift**: FoldAct notes that summary tokens account for only ~10% of the trajectory, and policy updates simultaneously shift $p(s_t \mid \pi_\theta) \neq p(s_t \mid \pi_{\theta_{\text{old}}})$ and downstream action distributions. Naive joint RL collapses at step 173, requiring separated losses plus a consistency constraint $\mathrm{KL}(\pi_\theta(\cdot\mid s_t)\,\|\,\pi_\theta(\cdot\mid h_{0:t}))$.
2. **Sparse terminal rewards hinder summary credit assignment**: When an early summary drops an error line number and unit tests fail 50 turns later, a binary 0/1 outcome makes attribution noisy. Beyond SFT cold starts (AgentFold, InftyThink+), RECAP uses full-history self-teacher KL and SuffiCE uses deferred replay $R_z^{\text{suffice}} = \log \pi_\theta(\sigma \mid H_t') - \log \pi_\theta(\sigma \mid H_t)$ to supply dense supervision.
3. **Lossy summaries erase verbatim details**: For tasks that require revisiting exact code or logs, Memex(RL)'s reversible indexed summaries (`IndexedSummary` + `ReadExperience(index)`) preserve lossless retrieval.

### 4.2 Credit Assignment: Terminal Broadcast vs. Tree/Step-Level Attribution

- **Terminal broadcast**: The default in ReSum-GRPO, SUPO, Memex(RL), and containerized SWE/terminal RL. The verifier emits a single terminal reward $R_r$, which is deduplicated into $A_r$ and broadcast to all segments and sub-agents. It adds zero extra rollouts and works in stateful environments that cannot be cheaply snapshotted (container filesystems, external APIs, databases), at the cost of higher variance in fine-grained credit assignment.
- **Tree/step-level attribution** (feasible when environments support cheap snapshots, stateless reasoning, or read-only search, building fine-grained baselines without a Critic or PRM):
  - **Explicit branching**: **VinePPO** (ICML 2025, `arXiv:2410.01679`) branches at intermediate states for Monte Carlo value estimates (up to 3.0× faster than PPO); **TreeRL** (`arXiv:2506.11902`) branches at high-entropy positions via EPTree and scores steps by subtree win-rate differences; **TreeRPO** (`arXiv:2506.05183`) computes $N$-ary sibling group advantages with Bernoulli variance scaling; **TreePO** (`arXiv:2508.17445`) adds early stopping and nested ancestor averaging to save 22–43% GPU hours; **Tree-GRPO** (ICLR 2026, `arXiv:2509.21240`) builds `Thought-Action-Observation` trees combining $\hat{A}_{\text{tree}} = \hat{A}_{\text{Intra-tree}} + \hat{A}_{\text{Inter-tree}}$ (the former matches weighted step-level DPO; the latter prevents small-tree collapse).
  - **Zero-extra-rollout implicit attribution**: **GiGPO** (NeurIPS 2025, `arXiv:2505.10978`) hashes overlapping anchor states $\tilde{\mathbf{s}}$ within a group to compute discounted step-level advantages at `<0.002%` overhead (+12% ALFWorld, +9% WebShop), degrading cleanly to GRPO when no states overlap. **TEMPO** (`arXiv:2509.18314`) folds shared prefixes into a tree with Prefix-to-Tree and adds $V(s_{t+1}) - V(s_t)$ only at branch points, matching GRPO everywhere else.

### 4.3 Sharing Computation With Prefix Trees to Cut $O(K \cdot L_{\text{prefix}})$ Overhead

Inference engines have long used [SGLang RadixAttention and Radix KV Cache](#/post/sglang-radix-kv-cache) to prefill shared prefixes once, yet among the nine frameworks in Section 2, every system except MiniMax-M4 still relies on **DFS linearization + `loss_mask=0` deduplication**.

Consider $K$ branches sharing a prefix of length $L_{\text{prefix}}$ with suffix lengths $\{L_b\}$. Zeroing `loss_mask` on duplicated prefixes preserves exact gradients, but linear/FFN layers still process $O\!\left(K \cdot L_{\text{prefix}} + \sum_b L_b\right)$ tokens, and dense attention recomputes the $O(L_{\text{prefix}}^2)$ prefix self-attention $K$ times.

Prefix-tree packing involves no mathematical approximation. As long as each node keeps its logical depth in `position_ids` and a tree causal mask restricts each branch to its own ancestors, backpropagation linearly accumulates gradients from all downstream branches into the shared $K_j, V_j$:

$$
\frac{\partial \mathcal{L}}{\partial (K_j, V_j)} = \sum_{(i, p) \in \mathcal{C}(j)} \frac{\partial \mathcal{L}_i}{\partial (K^{\text{ind}}, V^{\text{ind}})}
$$

Forward outputs and parameter gradients are strictly identical to linear expansion. Linear token count drops to $O\!\left(L_{\text{prefix}} + \sum_b L_b\right)$, and attention drops to $O\!\left(L_{\text{prefix}}^2 + \sum_b L_b(2L_{\text{prefix}} + L_b)\right)$ — approaching $1/K$ compute when $L_{\text{prefix}} \gg L_b$.

![Comparison of two compute paradigms for tree-structured trajectories in RL training: DFS linearization with cross-leaf deduplication vs. prefix-tree shared packed attention](./assets/agentic-rl-tree-mask-vs-tree-msa.svg)

Between late 2025 and late 2026, seven representative distributed prefix-tree training systems emerged:

| Training System | Venue / arXiv | Reuse Mechanism | Parallelism, Memory & Measured Speedup |
| :--- | :--- | :--- | :--- |
| **DPO Prefix Sharing** | `arXiv:2410.20305` | FlexAttention block-sparse mask + `position_ids` packing `[prompt, chosen, rejected]` | Limited to single-level microbatch prompt sharing; slower than FA3 at low prefix ratios |
| **Prefix Grouper** | `arXiv:2506.05433` | Two-stage Grouped Attention for flat GRPO (prefix self-attn + suffix with `[K_p, K_s]`) | Single-level flat root prefix only (asymptotic $O(1/G)$ FLOPs); no multi-level trees |
| **Tree Training** (Kwai) | `arXiv:2511.00413` | Multi-level prefix-tree packing + FA3 tree mask + `tree-scale` gradient & MoE multiplicity correction | Qwen3-30B MoE / 32B Dense **6.2×–6.3×** (`<1%` loss diff); TB 2.0 avg@4 **20.9 → 28.8** |
| **AReaL-DTA** | ICML 2026 (`arXiv:2602.00482`) | Dynamic DFS push/pop + chunked backward (2048/4096), reusing standard dense kernels | Peak memory $O(\text{longest path})$ (**>50%** reduction); $\tau^2$-bench **8.31×** (**2.28×** E2E) |
| **PrefixFlow** | `arXiv:2606.01143` | 3-stage schedule: A prefix fwd → B suffix reads cached $K/V$, accumulates $gK/gV$ → C prefix bwd | Full **5D parallelism** (TP/EP/CP/PP/DP) + async CPU offload (**-59.1%** HBM); up to **4.395×** |
| **psRL** | `arXiv:2608.25683` | Dynamic KV caching & adjoint gradient accumulation in verl + Megatron-LM across updates/ref/old logp | Validated up to Qwen3-235B MoE, up to **5.2×** throughput (**HARTS** `2608.28158` extends to hybrid linear attn) |
| **Tree-MSA** (MiniMax-M4) | `arXiv:2612.16864` | 16-token KV-block alignment + heavy-path-first DFS packing + tree-aware CP + bitmask MSA2 indexer | Cuts **25–83%** tokens; 192K M3.1 **1.77×** step (**1.31×** total); 512K–1M M4 **1.4×–2.5×** step |

Large-cluster adoption hinges on four practical details:
- **Memory control**: Packing an entire hundred-branch tree into one sparse matrix easily OOMs. AReaL-DTA bounds activation memory to the longest single path via DFS push/pop while sticking to dense kernels that run 1.52×–1.70× faster than sparse FlexAttention.
- **MoE routing multiplicity**: Once a shared prefix is collapsed to a single copy, MoE auxiliary load-balancing loss must be weighted by each node's downstream logical multiplicity. Both Tree Training (`tree-scale`) and PrefixFlow restore this accounting.
- **Ultra-long packing and tree-aware CP**: At 512K–1M context, Tree-MSA uses heavy-path-first packing to keep the main trunk on the primary row, cutting prefix duplication from **14.2% to 4.3%**. Its tree-aware CP balances load by visible ancestor scan area $W(C)=\sum_{q\in C}|\mathcal{H}(q)|$ (-40% indexer time), paired with hierarchical inter-node KV exchange (-77% traffic) and a precompiled bitmask indexer (3.09× faster), reaching 1M-context training without breaking bitwise train-inference alignment.
- **Open-source upstream status**: `verl#6689` (MAGI tree attention), `verl#8300` (FSDP shared-prefix packing), and `NVIDIA-NeMo/RL#4286` / `#4537` (Megatron shared-prefix packed rows) are actively progressing upstream.

---

## 5. Engineering Adoption and Outlook

### 5.1 Phased Adoption Checklist

1. **Start with a TITO prefix forest and entry assertions**: Pick from the five mature prefix-forest implementations in Section 2 (Miles v2, slime, SkyRL, verl Tree, NeMo RL Forest) and persist artifacts in Harbor ATIF v2.0 Delta Mode. Add two hard assertions at trainer entry: every session satisfies $\sum_i n_{r,i} = S_r$ (as in SkyRL `check_rows()`), and every GRPO group's sample count equals the exact session count $G$.
2. **Choose the right aggregation mode and cap unbounded compaction**: Default to DAPO `token-mean` paired with sandbox-side compaction caps (like slime `PreCompact`) or a mild length penalty. When equal session weighting (`seq-mean-token-mean`) is required, use $w_{r,i}^{\text{clamp}} = n_{r,i} / \max(S_r, n_{\min})$ with `dp_schedule` same-step locking; for Dr. GRPO, verify the denominator is $B_{\text{sess}}$ rather than $N_{\text{rows}}$.
3. **Choose `mask=1` or `mask=0` by summary ownership**: Start with `mask=0` for external Condensers or multi-harness black-box training, masking rejected drafts as in Prime-RL. Switch to `mask=1` when training native context management, backed by an SFT cold start or RECAP / SuffiCE dense supervision while monitoring mean summary length and post-compaction action KL.
4. **Adopt prefix-tree training only when redundancy justifies it**: Measure the fraction of actor forward/backward time spent on `loss_mask=0` duplicated prefixes. Below 15%, DFS linearization with [Sequence Packing and Context Parallelism](#/post/verl-cp-packing-logp-memory-opt) is far cheaper to maintain; above 30% (frequent folding, tree search, or 128K+ branching), adopt AReaL-DTA, Tree Training / PrefixFlow / psRL, or Tree-MSA according to hardware and model architecture.

### 5.2 Three Architectural Takeaways

1. **Prefix forests and session abstractions are now gateway table stakes**: Miles v2, slime `#2005`, SkyRL `skycap`, NeMo RL Forest, and ATIF v2.0 have all abandoned linear arrays and hardcoded segment tags. The ecosystem has settled on lossless tree capture, offline leaf picking, and `rollout_id`-keyed aggregation.
2. **Context compaction is moving from external plumbing to a native model action**: CompactionRL established large-scale `mask=1` gains, RECAP and SuffiCE provide low-overhead self-supervision, and Memex(RL) restores verbatim recall. Learning both compaction and retrieval inside a unified RL loop is becoming the standard direction.
3. **Training engines are closing the prefix-sharing compute gap**: Inference engines already compress shared prefixes to $O(1)$; Tree Training, AReaL-DTA, PrefixFlow, psRL, and Tree-MSA are eliminating the remaining $O(K)$ redundancy on the training side. The next milestone is landing tree packing, MoE multiplicity correction, and tree-aware CP directly into mainline verl, Megatron-LM, and FSDP2.

---

## References

1. Z. Zhou, A. Qu, Z. Wu, S. Kim, A. Prakash, D. Rus, J. Zhao, B. K. H. Low, P. P. Liang. **[MEM1: Learning to Synergize Memory and Reasoning for Efficient Long-Horizon Agents](https://arxiv.org/abs/2506.15841)**. ICLR 2026 / arXiv:2506.15841, 2025. — Consolidates reasoning and memory into `<IS_t>` each turn and trains memory RL end-to-end with 2D masking.
2. X. Wu, K. Li, Y. Zhao, L. Zhang et al. **[ReSum: Unlocking Long-Horizon Search Intelligence via Context Summarization](https://arxiv.org/abs/2509.13313)**. arXiv:2509.13313, 2025. — External ReSumTool-30B segment resets and ReSum-GRPO; referenced in Sections 3 and 4 for the `mask=0` paradigm and segment-weighting analysis.
3. M. Kang, W.-N. Chen, D. Han, H. A. Inan et al. **[ACON: Optimizing Context Compression for Long-horizon LLM Agents](https://arxiv.org/abs/2510.00615)**. ICML 2026 / arXiv:2510.00615, 2025. — Gradient-free optimization of compression guidelines in natural-language space with distillation into a side compressor, representing the decoupled `mask=0` approach.
4. M. Lu, W. Sun, W. Du, Z. Ling, X. Yao, K. Liu, J. Chen. **[Scaling LLM Multi-turn RL with End-to-end Summarization-based Context Management (SUPO)](https://arxiv.org/abs/2510.06727)**. ACL 2026 / arXiv:2510.06727, 2025. — Theorem 3.2 proves that multi-segment end-to-end summarization gradients decompose into the sum of single-window sub-trajectory gradients.
5. W. Sun, M. Lu, Z. Ling, K. Liu, X. Yao, Y. Yang, J. Chen. **[Scaling Long-Horizon LLM Agent via Context-Folding](https://arxiv.org/abs/2510.11967)**. arXiv:2510.11967, 2025. — Introduces `branch()` / `return()` folding actions and FoldGRPO with process penalties.
6. R. Ye, Z. Zhang, K. Li et al. **[AgentFold: Long-Horizon Web Agents with Proactive Context Management](https://arxiv.org/abs/2510.24699)**. arXiv:2510.24699, 2025. — Pure-SFT multi-scale proactive folding cold-start baseline.
7. Tongyi Lab & G. Chen, Z. Qiao et al. **[Tongyi DeepResearch Technical Report](https://arxiv.org/abs/2510.24701)** & **[IterResearch: Rethinking Long-Horizon Agents with Interaction Scaling](https://arxiv.org/abs/2511.07327)**. arXiv:2510.24701 / ICLR 2026 (arXiv:2511.07327), 2025. — Markov workspace reconstruction with evolving report $S_t$, scaling a 40K window past a thousand turns.
8. Moonshot AI. **[Kimi-Researcher: End-to-End RL Training for Emerging Agentic Capabilities](https://moonshotai.github.io/Kimi-Researcher/)**. Technical Blog, 2025. — Practical design of an explicit `context_manager` and turn-level partial rollout.
9. J. Shao, Y. Miao, W. Zhang, B. Luo. **[FoldAct: Efficient and Stable Context Folding for Long-Horizon Search Agents](https://arxiv.org/abs/2512.22733)**. arXiv:2512.22733, 2025. — Analyzes naive `mask=1` gradient dilution and step-173 collapse, proposing separate losses, full-context KL, and selective segment dropping.
10. Y. Yan, L. Jiang, J. Jiang et al. **[InftyThink+: Effective and Efficient Infinite-Horizon Reasoning via Reinforcement Learning](https://arxiv.org/abs/2602.06960)**. ICML 2026 / arXiv:2602.06960, 2026. — Two-stage SFT cold start and trajectory-level RL jointly learning summary timing and content.
11. Z. Wang, H. Chen, J. Wang, W. Wei. **[Memex(RL): Scaling Long-Horizon LLM Agents via Indexed Experience Memory](https://arxiv.org/abs/2603.04257)**. arXiv:2603.04257, 2026. — Reversible indexed memory actions `CompressExperience` and `ReadExperience(index)`.
12. Y. Li, Z. Hou, Y. Jing, J. Tang, Y. Dong. **[CompactionRL: Reinforcement Learning with Context Compaction for Long-Horizon Agents](https://arxiv.org/abs/2607.05378)**. arXiv:2607.05378, 2026. — GLM-5.2 compaction RL system providing systematic ablations on `mask=1`/`0`, token-level loss, and cross-segment GAE.
13. Y. Jiang, M. Brbic, M. Moor. **[RECAP: Training Long-horizon LLM Agents with Context Compaction](https://arxiv.org/html/2611.31258v1)**. arXiv:2611.31258, 2026. — Behavioral distortion KL against a full-history self-teacher providing dense supervision for end-to-end compaction.
14. X. Xue, Y. Zhou, S. Tang et al. **[SuffiCE: Densifying Supervision for Context Compaction in Agentic Reinforcement Learning with Suffix-Compatibility Estimation](https://arxiv.org/abs/2611.41420)**. arXiv:2611.41420, 2026. — Deferred compaction with suffix-compatibility reward $R_z^{\text{suffice}}$, eliminating the need for SFT cold starts.
15. Qiying Yu, Zheng Zhang, Ruofei Zhu et al. **[DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476)**; Zichen Liu, Changyu Chen, Wenjun Li et al. **[Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO)](https://arxiv.org/abs/2503.20783)**; Zeng et al. **[Balanced Aggregation](https://arxiv.org/abs/2605.04077)**. arXiv, 2025–2026. — Sources for `token-mean`, constant-denominator normalization, and sign–length coupling in Section 3.3.
16. A. Kazemnejad, M. Aghajohari, E. Portelance et al. **[VinePPO: Refining Credit Assignment in RL Training of LLMs](https://arxiv.org/abs/2410.01679)** (ICML 2025); L. Feng, Z. Xue, T. Liu, B. An. **[GiGPO: Group-in-Group Policy Optimization for LLM Agent Training](https://arxiv.org/abs/2505.10978)** (NeurIPS 2025); Z. Yang et al. **[TreeRPO](https://arxiv.org/abs/2506.05183)**; Z. Hou et al. **[TreeRL](https://arxiv.org/abs/2506.11902)**; Y. Li et al. **[TreePO](https://arxiv.org/abs/2508.17445)**; H. Tran, Z. Yao, H. Yu. **[TEMPO](https://arxiv.org/abs/2509.18314)**; Y. Ji et al. **[Tree-GRPO](https://arxiv.org/abs/2509.21240)** (ICLR 2026). — Empirical evidence on shared-prefix overfitting in Section 3.1 and the tree-level credit assignment lineage in Section 4.2.
17. **[DPO Prefix Sharing](https://arxiv.org/abs/2410.20305)** (2024); Liu et al. **[Prefix Grouper](https://arxiv.org/abs/2506.05433)** (2025); Wang et al. **[Tree Training](https://arxiv.org/abs/2511.00413)** (2025/2026); Zhang et al. **[AReaL-DTA](https://arxiv.org/abs/2602.00482)** (ICML 2026); Li et al. **[PrefixFlow](https://arxiv.org/abs/2606.01143)** (2026); Yu et al. **[psRL](https://arxiv.org/abs/2608.25683)** (2026); **[HARTS](https://arxiv.org/abs/2608.28158)** (2026). — Sources for prefix-sharing and tree-based training systems in Section 4.3.
18. MiniMax Team & Ma et al. **[MiniMax-M4 / Forge V2.0 Technical Report](https://arxiv.org/abs/2612.11484)** & **[Tree-MSA](https://arxiv.org/html/2612.16864)**. arXiv:2612.11484 / arXiv:2612.16864, 2026. — Primary sources for AFlow side-call filtering in Section 2 and 16-token KV-block alignment, heavy-path-first packing, and tree-aware CP in Section 4.3.
19. Open-Source RL Frameworks & Standards: **[radixark/miles](https://github.com/radixark/miles)** (Session v2 PRs `#2126`/`#3258`/`#3657`), **[THUDM/slime](https://github.com/THUDM/slime)** (`TrajectoryManager` PRs `#1923`/`#2005`/`#2474`), **[skyrl-project/SkyRL](https://github.com/skyrl-project/SkyRL)** (`skycap` PRs `#2307`/`#2741`), **[verl-project/uni-agent](https://github.com/verl-project/uni-agent)** & **[verl-project/verl](https://github.com/verl-project/verl)** (`#5401`/`#7580`/`#8984`), **[NVIDIA-NeMo/RL](https://github.com/NVIDIA-NeMo/RL)** (Forest `#5068`/`#5127`) & **[NeMo/Gym](https://github.com/NVIDIA-NeMo/Gym)**, **[PrimeIntellect-ai/prime-rl](https://github.com/PrimeIntellect-ai/prime-rl)** & **[verifiers](https://github.com/PrimeIntellect-ai/verifiers)**, **[microsoft/agent-lightning](https://github.com/microsoft/agent-lightning)**, **[rllm-org/rllm](https://github.com/rllm-org/rllm)** (`#997`/`#999`), **[thinking-machines-lab/tinker-cookbook](https://github.com/thinking-machines-lab/tinker-cookbook)**, **[OpenHands/software-agent-sdk](https://github.com/OpenHands/software-agent-sdk)**, **[harbor-framework/harbor](https://github.com/harbor-framework/harbor)** & **[ATIF v1.7 / v2.0](https://github.com/harbor-framework/atif)** (`#1486`/`#4134`). — Primary sources for the nine frameworks and upstream/downstream protocols in Section 2.
