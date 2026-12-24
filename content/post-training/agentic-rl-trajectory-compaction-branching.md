---
title: "Agentic RL 中的轨迹压缩与分叉：在线前缀树、跨叶去重与 GRPO 加权"
subtitle: "拆解长程 Agent 历史改写下的在线前缀树管理、开源框架实现、单会话拆多行后的 GRPO 归一化与前缀共享训练"
date: "2026-12-16"
updated: "2026-12-16"
category: "post-training"
keywords: ["Agentic RL", "GRPO", "上下文压缩", "verl", "训推一致性"]
summary: "长程 Agent 会在运行中压缩、改写或分叉历史上下文，线性轨迹不再适用。本文拆解在线 TITO 前缀森林、主流开源 RL 框架实现、单会话拆成多行后的 GRPO 去重与加权计算，以及摘要掩码选择与前缀树共享训练。"
featured: false
---

多轮 Agentic RL 接入真实编码与研究 Harness（Claude Code、Codex、OpenHands、Terminus）时，最先失效的假设往往在**轨迹数据结构**。传统多轮训练假定上下文只增不减：第 $t+1$ 轮输入等于第 $t$ 轮输入拼输出，再加新观测。长程任务里，历史会被频繁改写。

窗口将满时，Agent 会清空旧前缀并写入摘要；遇到 800+ token 的日志或网页正文，运行时会原地折叠旧工具输出；超时或格式错误会触发同前缀重试与回滚；主 Agent 还会在同一网关会话里拉起子 Agent 交错发请求。线性数组装不下这种树状与多根历史。如果把单条会话直接拆成 $K$ 条训练行送进标准 GRPO，还会出现三处计算错误：共享前缀被重复算梯度、多段会话在组统计里多投票、短分段把 Loss 平均拉歪。

> [!NOTE] 与站内关联文章的分工
> - [Harbor、Harbor Hub 与 Agentic RL 接入生态](#/post/harbor-agentic-rl-harness-ecosystem)：覆盖容器 Task 契约、分离式 Verifier 与 TITO 入口；本文承接网关捕获后的建树、选叶与损失计算。
> - [MiniMax-M4 后训练与 RL 体系拆解](#/post/minimax-m4-rl-mopd-forge)：覆盖 M4 训练范式、MOPD 与 Forge V2.0；本文仅取其 AFlow 旁路摘要与 Tree-MSA 做横向对照。
> - [GRPO 算法机制与工程实现](#/post/grpo-algorithm-mechanics)：已推导基础 GRPO、Schulman $k_3$ KL 与非对称裁剪；本文直接分析单会话拆多行后的统计与聚合修正。
> - [Score Centering](#/post/score-centering-off-policy-rl-gradient) 与 [SGLang RadixAttention 与 Radix KV Cache](#/post/sglang-radix-kv-cache)：分别讨论 retokenization 引起的训推失配（TIM）与推理侧 Radix 前缀共享，下文直接引用。

---

## 1. 长程 Agent 为什么打破了线性轨迹

### 1.1 真实 Harness 里的四种历史改写

长程任务里，Agent 运行时把上下文当作可编辑工作区，而非只追加日志。发往推理网关的在线请求会出现四类改写：

1. **头部摘要重置（Compaction Root Fork）**：上下文接近窗口阈值（如 64K / 128K）时，Agent 主动摘要或由外挂 Condenser 总结历史。下一轮重置为 `[system_prompt, summary, recent_turns]`，token 前缀归零，在森林里新开树根。
2. **中段工具折叠与历史编辑（Mid-Tree Child Fork）**：Harness 保留头部 `[system, user_1, A_1]`，把 800+ token 的单测日志或网页 `Tool_1` 折叠成几十 token 的 `Tool_1*` 再继续推理。轨迹在既有非叶节点下分叉。
3. **同前缀重试、回滚与树探索（Sibling Branching / Retry）**：网络超时重试、格式错误重采样、回滚坏动作，以及高熵位置显式树搜索，都会在同一父节点下挂出多个兄弟叶。
4. **主/子 Agent 共用网关交错请求（Interleaved Sub-Agent Roots）**：主 Agent 通过 `task` / `subagent` 拉起子 Agent。两者共用同一网关地址，各自持有独立系统提示与根前缀，HTTP 请求在时间轴上交错。

线性 `token_ids` 数组遇到第 1 类会被迫截断旧历史；遇到第 2、3 类分不清哪些祖先节点被覆写或回滚；遇到第 4 类会把主、子 Agent 轮次混成一条，破坏因果上下文。

### 1.2 为什么不能事后 retokenize：在线 TITO 前缀森林

等会话结束后拿末尾文本 `messages` 离线调 `apply_chat_template` 做 retokenize（Text-in-Text-out），有两个硬伤：

- **中间历史不可逆丢失**：头部重置或中段折叠后，最终 `messages` 已抹去压缩前的轮次与原始工具输出。训练器看不到摘要是怎么推导出来的。
- **retokenization 漂移放大训推失配**：BPE 跨边界合并、工具参数 JSON 键序变动、推理阶段剥离 `<think>` 块，都会让离线 retokenize 的 `token_ids` 偏离采样序列。这既击穿 KV Cache，也放大 [Score Centering](#/post/score-centering-off-policy-rl-gradient) 分析的训推失配（TIM）。

2026 年主流框架因此在采集层收敛到同一抽象：**在线 TITO（Token-In-Token-Out）追加式前缀森林**。网关每次推理返回时立即锁定精确的 `prompt_token_ids`、`response_token_ids` 与 `rollout_logprobs`，沿会话森林做最长前缀匹配。请求按匹配深度走线性追加、树中分叉、兄弟分支或新建根，且**从不原地删除已录制节点**。

```mermaid
%% caption: 在线 TITO 网关面对四类历史改写的前缀树路由与分叉流程
flowchart TD
    REQ["新抵达请求<br/>(messages + session_id + agent_context)"] --> ROOT["匹配首轮冻结块<br/>(已有根节点 PB_k)"]
    ROOT --> MATCH{"沿森林执行<br/>最长前缀匹配"}

    MATCH -->|"命中叶节点<br/>(增量观测)"| APPEND["线性追加 (Linear Append)<br/>挂接 Delta Obs (mask=0)<br/>+ 新生成叶 (mask=1)"]
    MATCH -->|"命中非叶祖先<br/>(中段折叠 / 改写)"| MID["树中分叉 (Mid-Tree Fork)<br/>在最深祖先下挂子分支<br/>保留原分支不删改"]
    MATCH -->|"命中父节点且已有兄弟<br/>(重试 / 回滚 / 搜索)"| SIB["兄弟分支 (Sibling Branch)<br/>挂接新兄弟叶<br/>交由 Picker 裁决"]
    MATCH -->|"匹配长度为 0<br/>(头部重置 / 子 Agent)"| NEWROOT["新建根节点 (Root Fork)<br/>分配新冻结块 PB_new<br/>在当前森林开新树"]

    APPEND --> TITO["在线锁定 Exact Token IDs<br/>与 Rollout Logprobs (TITO)"]
    MID --> TITO
    SIB --> TITO
    NEWROOT --> TITO

    TITO --> END["会话结束：叶子筛选 (Picker)<br/>→ DFS 跨叶去重 或 前缀树打包"]
```

这种设计把「录全」和「怎么训」拆开：网关只忠实录下精确 token 拓扑；重试丢不丢、摘要训不训、子 Agent 算不算入主策略，全留到会话结束拿到终局奖励后裁决。

### 1.3 交互演示：从在线建树到跨叶去重与会话加权

下面的演示台还原了四类场景的建树、DFS 展开、跨叶 `loss_mask` 认领与终局 GRPO 加权：

- 切换顶部 4 个场景，单步推进并点选节点，查看节点属性与 TITO 磁带。
- 在「头部摘要重置」中切换 `A_sum` 的 `mask=1` / `mask=0`，观察会话总 token $S_r$ 与两行权重联动。
- 在「中段工具折叠」与「共享前缀分叉」中跳至「样本提取」，点选训练行核对 `A_1` 仅在 Row 1 标为 `mask=1`，后续行转为 `已认领·0`。
- 在终步数学面板切换 `seq-mean-token-mean 加权` 与 `DAPO token-mean`，拖动 $n_{\min}$ 滑块观察极短会话钳位（窄屏可点右上角「展开全屏」）。

```interactive title="Agentic RL 轨迹压缩与分叉交互演示：在线前缀树构建、跨叶去重与会话加权" height="740"
./assets/agentic-rl-trajectory-tree-lab.html
```

---

## 2. 主流开源 RL 框架怎么建树与拆段

2026 年主流编码/终端 RL 框架普遍重写了多轮轨迹管理器，演进分三代：贪心线性切段 → 追加式前缀森林配选叶 → 前缀树共享打包计算。

### 2.1 九大开源框架与协议对照

下表按公开仓库主干代码与技术报告核对九套代表性系统：

| 框架 / 系统 | 在线结构 | 压缩与中段编辑 | 重试与子 Agent | 去重 vs 树注意力 | 摘要掩码 | GRPO 会话去重 | Loss 聚合边界 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Miles (v2)** (`radixark/miles`) | `SessionTree` 森林 | 重置开新根；改写在最深匹配分叉 | 默认 `drop_same_prompt_retries`；子 Agent 成根 | 选叶后 `min(leaf_id)` 归属；无树注意力 | 默认 `1`（可过滤） | 按 `rollout_id` 去重广播 | `rollout_mask_sums` + `dp_schedule` 同组同步 |
| **slime** (`THUDM/slime`) | `sid` `MessageNode` 树 | 重置开新根；`<1024` 助手改写合并；`PreCompact` 限次 | `DriftKind` 三态；子 Agent 成根 | `response_trained` 首次认领；无树注意力 | 默认 `1` | 按 `(group_index, rollout_id)` 去重 | 步级 `rollout_mask_sums` + `dp_schedule` + 会话 batch size |
| **SkyRL** (`skycap`) | `MessageGraph` 双索引森林 | 分歧处分叉或建新根（`bridged=False`） | `delta_hash` 复用；子 Agent 共享 `TrajectoryID` | `all_paths` 首路径认领；`check_rows()` 查重报错 | `all` 为 `1`；`final` 可排除 | 按 `is_last_step=True` 取末行广播 | `token_mean`/`prompt_mean` 安全；**慎用 `sequence_mean`** |
| **verl / Uni-Agent** (V1) | Chain 或 `TreeGatewaySession` | Split；末助手改写支持 Rollback | `AgentContext` 解析 `x-claude-code-*`；并发同请求合并 | Tree 按 `chain_id` 锁祖先入 `prompt_ids`；树注意力待合入 (`#6689`/`#8300`) | 默认 `1`（可筛选） | `{uid}_{session_id}` 末行计算（注意 `#8984`） | `token-mean` 安全；**`seq-mean-token-mean` 按行膨胀**（`verl#7580`） |
| **NeMo RL** (Forest + Gym) | `ReplaySummary` 森林 (v3) | 重置/改写开新根；`#5127` 熔断助手篡改 | `returned_history` 剔除重试；`all_captured` 留分叉；子 Agent 成根 | 共享祖先只算 1 次；packing 独立（`#4286` 待合入） | `returned_history` 跳过未引用；`all_captured` 全训 | `build_logical_owner_batch` 按 `logical_rollout_id` `fanout` | **强制 `global_token_mean`**；padding 标 `ROUTER_EXCLUDED_ROWS` |
| **MiniMax-M4 / Forge V2.0** | KV 块对齐（$B_k=16$）前缀树 + AFlow | 网关识别压缩；重路径优先打包 | 分支保留重试与子 Agent，共享轨迹 ID | **Tree-MSA 真树注意力**：前缀前反向只算 1 次 | **旁路过滤（`0`）**：AFlow 屏蔽侧边摘要 | 会话级 CISPO + 逐 token MOPD | 组总 token 归一化（$\frac{1}{\sum \lvert y_i \rvert}$），拆行不变 |
| **Prime-RL + `verifiers` v1** | `Trace.nodes` + 语义 `ParentLink` DAG | 区分 `compaction` 与 `compaction_attempt` | SDK 重试留末提交；`subagent_call` 计总 token | `routing.token_layout` 首分支认领；无树注意力 | **已采纳 `1`，被拒 `0`** | 1 `Trace` = 1 奖励与 1 票 | token 级或 `loss_aggregation="prompt"`（$1/T_{\text{group}}$） |
| **Agent Lightning v1.0** | 有序三元组 → 贪心线性合并 | 前缀失配即截断新开行 | 交错子 Agent 触发切段，无树 | 无树结构 | 默认全训（可前置过滤） | `compute_rollout_level_advantage` 按 `rollout_id_list` | `per_rollout_mean` 按 `rollout_tokens * num_trained_rows` |
| **rLLM / Tinker Cookbook** | 线性 `Trajectory` → `_is_prefix` | 失配结束当前段开新 `Datum`/行 | 交错打碎前缀（`rllm#997` 尝试按头拆） | 无树结构 | 全训段内步骤 | Tinker 按 `Trajectory`；rLLM 按 `is_last_step` | Tinker 逐 `Datum`；rLLM 在 verl 下 `seq-mean-*` 膨胀（`rllm#999`） |

上游 Harness 以 **OpenHands** 不可变 Condenser 为代表，交换协议由 **Harbor ATIF v1.7 → v2.0** 统一（见 2.4 节）。

### 2.2 第一代做法：贪心线性前缀合并

第一代实现按时间扫描调用记录，只判下一轮 `prompt_ids` 是否严格延续当前前缀：

- **Tinker Cookbook**：`tinker_cookbook/rl/data_processing.py` 的 `trajectory_to_data()` 用 `_is_prefix()` 合并 `(ob, ac)` 到 `tinker.Datum`，失配即切新 `Datum`。
- **rLLM**：`rllm/trainer/verl/transform.py` 的 `_process_trajectory()` 逻辑相同。主/子 Agent 交错时序列反复切碎；社区已提 `rllm#997`（按请求头拆流）与 `rllm#999`（`rollout-mean` 聚合）。
- **Agent Lightning v1.0**：`rollout_adapter.py` 用 `ids_startswith` 线性拼接，虽补上了 `rollout_level_advantage.py` 与 `per_rollout_loss.py`（按 `rollout_token_counts[rollout_id] * num_trained_rows` 归约），数据结构仍无显式树。

贪心切段适合单线程加偶尔整段重置。一旦出现中段折叠或并发子 Agent，时间序不再等于因果父子序，前缀会被打碎。

### 2.3 第二代做法：追加式前缀森林与叶子筛选

六套主流框架在 2026 年收拢到「在线建树 → 离线选叶 → 跨叶去重」。下文仅补充表 2.1 之外的源码细节与工程边界：

- **Miles Session Server v2（`radixark/miles`）**：PR `#2126` 引入森林，PR `#3258` 移除易受交错干扰的 `active_leaf` 游标。`miles/rollout/session/v2/tree_trajectory.py` 维护 `roots`、`nodes` 及上限 `MAX_NODES`；`find_attach_point()` 按 `--session-message-matcher`（`strict` / `loose_tool_call` / `role_content_only` / 自定义）比对完整 `delta_messages`，同深度取最新 `seq`。`picker_hub/` 的默认策略 `drop_same_prompt_retries`（PR `#3657`）调用 `drop_rolled_back_leaves(..., sibling_prompt_must_match=True)`，用 `_same_prompt` 比对 `accumulated_token_ids[:prompt_len]`，只丢弃同提示重试，保留不同探索与子 Agent；严格模式 `drop_rolled_back_leaves` 会剪掉同一非空父节点下的旧兄弟，但根节点仍靠提示一致保护子 Agent。`default_postprocess.py` 选叶后再算 `owner_by_node_id[nid] = min(leaf_id)`，清零非所有者 `completion_span` 并广播 `trajectory_reward`。`miles/utils/dp_schedule.py` 把同 `rollout_id` 锁在同一优化器步；v2 目前显式拒绝 `--group-rm`、`--partial-rollout` 与 `--recompute-logprobs-via-prefill`。
- **slime `TrajectoryManager`（`THUDM/slime`）**：2026 年 5 月 PR `#1923` 曾在 `examples/coding_agent_rl/middleware.py` 硬编码 `subagent`/`wipe`/`final` 并用 `SWE_LIST_TRAJECTORY=1` 把奖励除以 `K`；三周后 PR `#2005`（`slime/agent/trajectory.py`）重写为按 `sid` 组织的 `MessageNode` 树，每行保留完整 `reward` 并按 `(group_index, rollout_id)` 去重。节点区分 `turn: TurnRecord` 与 `turn=None`：末条助手短改写（`len(output_ids) < fork_threshold=1024`）由 `_try_merge_assistant_rewrite()` 把旧叶降为 `turn=None` 原地续接；`_split_chain_into_builders()` 分 `CLEAN`、`REALIGN`（漂移在末段且低于阈值时清零尾段 `loss_mask` 同行续接）与 `FORK`（开新 `_SampleBuilder`）。PR `#2474`（`slime/agent/harness/compaction.py`）用 `PreCompact`/`PostCompact` 钩子加锁读写 `compaction.json`，超预算即停并标为 `Sample.Status.TRUNCATED`。
- **SkyRL `skycap`（`skyrl-project/SkyRL`）**：PR `#2307`/`#2741` 将 `skycap` 接入 `skyrl/integration/harbor_skycap/`。`MessageGraph`（`skycap/src/skycap/graph.py`）用双索引分开唯一性与匹配：`_by_delta[(parent, delta_hash)]` 保证节点唯一（`model_delta_hash` 含采样参数）；`_by_match[(parent, match_hash)]` 指向同父最新匹配兄弟，支持 `.alias()` 登记等价 BPE 切分。`paths.py` 中 `all` 用 `trained: set[int]` 去重；`final` 取结束最晚路径（源码提醒：侧边摘要或子 Agent 晚于主线程结束时须自定义规则）。自定义提取都要过 `check_rows()`，遇重复目标直接抛 `ValueError`。
- **verl / Uni-Agent（`verl-project/uni-agent` + `verl` V1）**：Chain mode（`GatewaySession`，默认）由 `MessageCodec` 封装 `ContinuousTokenBuilder`，压缩触发 Split；开启 `enable_last_assistant_rollback=true` 对末条助手改写原地 Rollback；`coalesce_reserved_exact_requests=true` 合并并发同请求。Tree mode（`use_tree_trajectory_manager: true`）在建树时为每个 `MessageNode` 绑定 1-based `chain_id`；`finalize()` 调 `_linearize_path()` 找到首个当前 `leaf.chain_id` 的 `chain_start`，更早旧链祖先直接进初始 `prompt_ids`（`response_mask=0`），后续 `trajectory_selection`（`all`/`longest`/`select_fn`）筛选重排也不会漂移。`AgentContext` 解析 `x-claude-code-session-id`/`agent-id`/`parent-agent-id` 隔离各 Agent；头超 512 字符、格式非法或不透明远程压缩端点均返 HTTP 400，不猜测父 ID。
- **NVIDIA NeMo RL Forest（`NVIDIA-NeMo/RL` + `NeMo-Gym`）**：主干合入 `RL#5068`/`RL#5127` 与 `Gym#4128`（`ReplaySummary` + `vllm_worker` TQ staging, schema v3）。`token_capture.forest.invalidate_rewritten_history: true` 发现篡改既有助手回复即整条会话清零（子 Agent 首轮无既有助手历史可放行）。`selection_policy`（`returned_history` / `all_captured` / 自定义）强制**父闭包**——选子漏父会触发 `selection_not_closed` 屏蔽整条会话，另配 `max_rows_per_rollout` 与 `mask_uncontinued_roots` 限制长尾行数。`pad_forest_step_rows` 把填充行标为无主、`sample_mask=0` 与 `ROUTER_EXCLUDED_ROWS` 防 MoE 路由污染；`seq_logprob_error_threshold` 按整条会话唯一生成 token 聚合判定（`owner_failure_scope: owner`）。
- **Prime-RL + `verifiers` v1（`PrimeIntellect-ai`）**：`verifiers/v1/graph.py` 与 `trace.py` 用 `ParentLink` 标注五类语义边（`subagent_call`、`continuation`、`compaction_attempt`、`compaction`、`format_violation`）。`Trace.branches` 规定悬空 `compaction_attempt` 仅在被后续 `ParentLink(type="compaction")` 采纳或触发 `format_violation` 时置 `trainable=True`，被拒草稿留作审计且 `trainable=False`。`grpo.py` 合并主/子 Agent 唯一生成 token 计入 `length_penalty_tokens`，防止模型靠外包任务给子 Agent 绕过长度惩罚。

### 2.4 上下游格式：OpenHands Condenser 与 Harbor ATIF v1.7 → v2.0

上游 **OpenHands SDK**（`openhands/sdk/context/condenser/`）的 `LLMSummarizingCondenser` 不改写原事件流，由独立摘要模型发出不可变 `Condensation` / `CondensationSummaryEvent`，固定保留索引 0 的 `SystemPromptEvent` 并投影压缩 `View`。本地 SQLite WAL 同时记录 `fork` 引用及带 `child_operation` 与 `data.conversation_id` 的内联子 Agent 事件。

数据交换层 **Harbor ATIF** 在 2026 年迭代了两版：
- **ATIF v1.7**（`harbor#1486`，2026-04，NVIDIA 贡献）：在 v1.4 `continued_trajectory_ref` 外补齐 `subagent_trajectories` / `trajectory_id`，新增 `is_copied_context` 防 SFT 重复拟合压缩拷贝步，并用 `step.extra.context_management` 区分 `compaction`/`pruning`/`injection` 与 `replace`/`append`/`truncate`。
- **ATIF v2.0**（RFC 0004 `harbor#4134`，2026-12，`atif 2.0.0rc1`）：改用双模 NDJSON（事件流 `.atif-e.jsonl`、汇总 `.atif.jsonl` / `.atif.tar.zst`）。同一会话的压缩段、重试与子 Agent 平铺为兄弟 `trajectory` 行，用 `parent_trajectory_id` 和 `parent_reason`（`subagent`、`fork`、`rewind`、`retry`、`candidate`、`compaction`、`continuation`、`other`）记树拓扑。支持 **Delta Mode**（`parent_steps_excluded: true` + `first_step_id`）与 **Self-Contained Mode**（`original_trajectory_id`），并将压缩信息升为顶层 `Step.compaction: CompactionInfo`（`trigger`、`boundary`、`step_id_start/end`、`summary`、`tokens_before/after`、`compaction_trajectory_id`）。

---

## 3. 一条会话拆成多行后，GRPO 怎么算才不偏

一条 Agent 对话如果压缩了 3 次，展开后就会变成 4 条训练行。直接把这 4 行当成 4 条独立样本塞进标准 GRPO，会出现三个具体计算错误：共享前缀被重复更新、多段会话在组均值里多占选票、短分段把 Loss 平均拉歪。

### 3.1 共享前缀不能重复算梯度

中段折叠或同前缀分叉后，多条训练行会共享同一段前期回复。如果每条训练行都把共享前缀标成 `loss_mask=1`，某个生成 token 出现在 $c_t$ 行里，反向传播就会更新它 $c_t$ 次。

设会话 $r$ 展开为 $K_r$ 条训练行，第 $i$ 行第 $t$ 位的掩码为 $m_{r,i,t} \in \{0,1\}$，该行有效 token 数为 $n_{r,i} = \sum_t m_{r,i,t}$。记会话唯一生成 token 总数为 $S_r$，逐 token 策略损失为 $\ell_{r,i,t}$（基础定义见 [GRPO 算法机制与工程实现](#/post/grpo-algorithm-mechanics)）。在 token 累加目标（DAPO、Dr. GRPO、PPO）下，单条会话总梯度会变成：

$$
\sum_{i=1}^{K_r} \sum_{t} m_{r,i,t}\,\nabla_\theta \ell_{r,i,t} = \sum_{t \in \text{session } r} c_t\,\nabla_\theta \ell_{r,t}
$$

越靠前的轮次重叠次数 $c_t$ 越高（最多 $K_r$ 倍），模型容易对共享前缀过拟合。TreeRL（`arXiv:2506.11902` Table 3）消融表明，去掉共享非叶节点的降权系数 $|L(s_n)|^{-1/2}$ 后，平均准确率降 **1.9 个百分点**。在 `seq-mean-token-mean` 下，重复计数还会虚增分母 $n_{r,i}$，压低同行后缀的权重。

**修正**：训练管线导出训练行时，必须让会话 $r$ 的每个唯一生成 token 只在一条训练行里置 `loss_mask=1`。其余行保留前缀维持因果上下文，对应掩码清零（如第 2 节所述的 Miles `min(leaf_id)`、SkyRL `check_rows()` 校验或 verl `chain_id`）：

$$
\sum_{i=1}^{K_r} m_{r,i,t} = 1 \qquad \Longrightarrow \qquad \sum_{i=1}^{K_r} n_{r,i} = S_r
$$

### 3.2 算组内优势时，一条会话只能投一票

跨叶去重之后，假设同 Prompt 组展开出全部 $N_{\text{rows}} = \sum_{r=1}^G K_r$ 条训练行。如果直接把这 $N_{\text{rows}}$ 行送进 GRPO 算组均值和方差，拆出 $K_r$ 行的会话就会占 $K_r$ 张选票：

$$
\hat{\mu}_G^{\text{naive}} = \frac{\sum_{r=1}^G K_r R_r}{\sum_{r=1}^G K_r} = \mu_G + \frac{\operatorname{Cov}_G(K, R)}{\bar{K}}, \qquad \big(\hat{\sigma}_G^{\text{naive}}\big)^2 = \frac{\sum_{r=1}^G K_r (R_r - \hat{\mu}_G^{\text{naive}})^2}{\sum_{r=1}^G K_r}
$$

这里 $G$ 是组内会话数，$R_r$ 是会话 $r$ 终局奖励，$\mu_G$ 是真实会话均值，$\bar{K}$ 是平均行数。失败会话通常试错更多、压缩更频繁（ReSum Fig. 2 与 CompactionRL Fig. 3 均有实证）。因此 $\operatorname{Cov}_G(K, R) < 0$，组均值会被系统性拉低。

算一组具体数：同组 4 条会话，奖励 $R = [1, 0, 1, 0]$，拆出行数 $K = [1, 4, 2, 3]$（共 10 行）：

- **按 4 条会话算（每会话 1 票）**：$\mu_G = 0.50$，$\sigma_G = 0.50$，优势 $A_r = [+1.00,\ -1.00,\ +1.00,\ -1.00]$。
- **按 10 条训练行直接算**：$\hat{\mu}_G^{\text{naive}} = 0.30$，$\hat{\sigma}_G^{\text{naive}} = \sqrt{0.21} \approx 0.4583$，优势变成 $[+1.5275,\ -0.6547,\ +1.5275,\ -0.6547]$。

正样本优势高了 **53%**（`+53%`），负样本惩罚少了 **35%**（`-35%`）。更麻烦的是，偏移幅度会随任务难度和压缩次数波动。

**修正**：训练器算 $\mu_G$、$\sigma_G$ 和 $A_r$ 前，先按 `rollout_id`（或 `session_id`）去重到唯一的 $G$ 条会话，并检查同会话奖励一致。算出 $A_r$ 后，再广播给该会话全部 $K_r$ 行。

> [!WARNING] 多段会话下 `use_kl_in_reward` 的边界
> 「取末行算优势再广播」的实现（如 `verl` V1 `compute_advantage_for_multi_trajectories`）开启 `use_kl_in_reward=True` 时，只取末行会漏算前序压缩段的 KL 惩罚（`verl#8984` 已定位）。多段训练建议把 KL 留在 Loss 侧逐 token 结算。

### 3.3 Loss 怎么平均，决定分段后梯度偏不偏

设训练批次含 $B_{\text{sess}}$ 条唯一会话、共 $N_{\text{rows}} = \sum_{r=1}^{B_{\text{sess}}} K_r$ 条训练行。把逐 token 损失归约为标量 Loss 时，三种常用平均方式表现完全不同。

#### 1. `seq-mean-token-mean`：按有效 token 占比加权

`seq-mean-token-mean` 要求每条会话等权（$1/B_{\text{sess}}$），会话内每个生成 token 等权（$1/S_r$）。直接对 $N_{\text{rows}}$ 行做行平均会引入两处偏差：

- **多段会话总权重变大**：会话 $r$ 权重变成 $K_r / N_{\text{rows}}$。压缩 3 次的 4 行会话会拿到单行会话 **4 倍**的梯度份额（ReSum-GRPO 原 §3.3 公式即按总段数 $\sum_g n_g$ 平均）。
- **短尾分段放大单 token 梯度**：沿用上面 $B_{\text{sess}}=4, N_{\text{rows}}=10$ 的批次。如果一条总生成量 $S_r = 3{,}620$ token 的会话在末次压缩后只输出 $n_{r,K_r}=20$ token 的收尾答复，这 20 个 token 的单 token 权重会放大到正常值的：

$$
\frac{1 / (N_{\text{rows}} \cdot n_{r,K_r})}{1 / (B_{\text{sess}} \cdot S_r)} = \frac{4 \times 3{,}620}{10 \times 20} = 72.4\times
$$

这 20 个收尾 token 的梯度就会盖过前面三千多 token 的推理。

**修正**：给第 $(r,i)$ 行乘上权重 $w_{r,i} = n_{r,i} / S_r$（$\sum_i w_{r,i} = 1$），再除以全批权重和 $W_{\mathcal{B}} = \sum w_{r,i} = B_{\text{sess}}$：

$$
\mathcal{L}_{\text{weighted}}^{\text{SMTM}} = \frac{1}{W_{\mathcal{B}}} \sum_{r=1}^{B_{\text{sess}}} \sum_{i=1}^{K_r} w_{r,i} \left(\frac{1}{n_{r,i}} \sum_{t \in \text{row}(r,i)} \ell_{r,i,t}\right) = \frac{1}{B_{\text{sess}}} \sum_{r=1}^{B_{\text{sess}}} \frac{1}{S_r} \sum_{i=1}^{K_r} \sum_{t \in \text{row}(r,i)} \ell_{r,i,t}
$$

分子分母的 $n_{r,i}$ 直接约掉。同会话的 $K_r$ 行即使分到不同 microbatch 或 DP rank，各卡累加带权损失与权重，全局 All-Reduce 后除以 $B_{\text{sess}}$ 即可精确还原梯度。Miles 与 slime 均通过向 `get_sum_of_sample_mean()` 传入 `rollout_mask_sums`（$S_r$）并用 `dp_schedule` 锁在同一优化器步实现。

**长度下界（$n_{\min}$ 钳位）**：按会话等权还有一个边界问题。若某条会话因工具报错只吐出 $S_r = 4$ 个 token，它的单 token 权重是 $1{,}000$ token 正常会话的 **$250\times$**。给分母加下界 $n_{\min}$：

$$
w_{r,i}^{\text{clamp}} = \frac{n_{r,i}}{\max(S_r, n_{\min})}
$$

设 $n_{\min}=256$ 时，4-token 崩溃会话相对 $1{,}000$ token 会话的单 token 权重比从 $250\times$ 降到 $1000/256 \approx \mathbf{3.91\times}$。全局分母取 $B_{\text{sess}}$ 时，整批全是短样本也能守住 $\frac{1}{B_{\text{sess}} n_{\min}}$ 上限。取 $\sum w_{r,i}^{\text{clamp}}$ 则可直接复用标准加权平均接口（按 microbatch 累加权重和即可），且在所有 $S_r \ge n_{\min}$ 时等于 $B_{\text{sess}}$。

下面是一段串联三步修正的参考实现：

```python title="session_grpo_weighted_loss.py"
import torch

def compute_session_grpo_loss(
    logp: torch.Tensor,                      # [N_rows, T]
    old_logp: torch.Tensor,                  # [N_rows, T]
    loss_mask: torch.Tensor,                 # [N_rows, T], float32 in {0, 1}
    row_rollout_ids: list[str],              # 同会话各行共享 rollout_id
    row_group_ids: list[str],                # 同 Prompt 组共享 group_id
    row_rewards: list[float],                # 每行持完整会话奖励 R_r
    expected_unique_tokens: dict[str, int],  # 前缀树统计的唯一生成 token 数 S_r
    agg_mode: str = "segment-weighted-smtm", # 或 "token-mean"
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    n_min: int = 256,
    eps: float = 1e-6,
) -> torch.Tensor:
    # 1. 校验跨叶去重（Σ_i n_{r,i} == S_r）与同会话奖励一致
    row_n = loss_mask.sum(dim=-1)
    session_n: dict[str, float] = {}
    session_meta: dict[str, tuple[str, float]] = {}
    for idx, rid in enumerate(row_rollout_ids):
        session_n[rid] = session_n.get(rid, 0.0) + float(row_n[idx].item())
        if rid in session_meta:
            assert session_meta[rid] == (row_group_ids[idx], row_rewards[idx]), "同会话奖励不一致"
        else:
            session_meta[rid] = (row_group_ids[idx], row_rewards[idx])
    for rid, s_r in session_n.items():
        assert int(round(s_r)) == expected_unique_tokens[rid], f"跨叶去重失败: {rid}"

    # 2. 按 rollout_id 去重算组内优势（每会话 1 票），再广播到全部训练行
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

    # 3. 归约：DAPO token-mean 或带 n_min 钳位的分段加权 SMTM
    if agg_mode == "token-mean":
        return row_loss_sum.sum() / row_n.sum().clamp_min(1.0)

    # w_{r,i} * (row_loss_sum / n_{r,i}) == row_loss_sum / max(S_r, n_min)，避免空行除零
    s_r_vec = torch.tensor([session_n[rid] for rid in row_rollout_ids], device=logp.device)
    weighted_sum = (row_loss_sum / torch.clamp(s_r_vec, min=float(n_min))).sum()
    return weighted_sum / float(len(session_meta))
```

#### 2. DAPO `token-mean` 与 Dr. GRPO `seq-sum-token-const`

- **DAPO `token-mean`（`arXiv:2503.14476`）**：

$$
\mathcal{L}_{\text{DAPO}} = \frac{\sum_{r,i,t} \ell_{r,i,t}}{\sum_{r,i} n_{r,i}} = \frac{\sum_{r,t} \ell_{r,t}}{\sum_{r} S_r}
$$

前两步去重做对后，任意非重叠拆行都不改变结果，也无需行权重。NeMo RL Forest（强制 `global_token_mean`）、MiniMax-M4 CISPO 与 SkyRL 均默认走此路线。CompactionRL（`arXiv:2607.05378`）消融显示，去掉 token 级损失后，GLM-4.5-Air 的 SWE-bench Verified 从 66.4 跌至 60.0，TB 2.0 从 26.2 跌至 21.3。权衡是会话总梯度正比于 $S_r$：*Balanced Aggregation*（Zeng et al., `arXiv:2605.04077`）指出，当长失败轨迹远长于短成功轨迹时会产生符号–长度耦合，需配压缩上限或温和长度惩罚。

- **Dr. GRPO `seq-sum-token-const`（`arXiv:2503.20783`）**：用 $A_r = R_r - \mu_G$ 与常数分母 $\frac{1}{B_{\text{sess}} \cdot C_{\max}} \sum_{r,i,t} \ell_{r,i,t}$。它同样不怕拆行，但分母必须取会话数 $B_{\text{sess}}$；错代成训练行数 $N_{\text{rows}}$ 时，后期压缩增多会把有效学习率缩为 $B_{\text{sess}} / N_{\text{rows}}$。

> [!WARNING] 切换开源框架聚合配置时的三处常见误用
> 1. **SkyRL**：`token_mean`/`prompt_mean` 安全；`ppo_utils.py` 的 `sequence_mean` 仍按训练行数 `loss_mask.any(-1).sum()` 归约。
> 2. **verl**：`token-mean` 安全；`agg_loss()` 的 `seq-mean-token-mean` 仍按训练行计入 `global_batch_size`（`verl#7580` 提案新增行级 `loss_weight`，待合入）。
> 3. **rLLM（verl 后端）**：受同样影响，在 `rllm#999`（`rollout-mean`）合入前应显式指定 `token-mean`。

```mermaid
%% caption: 单条会话拆成 K 行后的 GRPO 去重与加权计算流程
flowchart LR
    IN["单条会话展开<br/>K_r 条训练行<br/>(N_rows = Σ K_r)"] --> D1["① 跨叶去重<br/>共享前缀仅 1 行 mask=1<br/>Σ_i n_{r,i} = S_r<br/>消除 c_t 倍重复梯度"]
    D1 --> D2["② 按会话去重算优势<br/>按 rollout_id 去重到 G 条<br/>算 μ_G, σ_G 后广播 A_r<br/>消除多票偏移"]
    D2 --> D3{"③ 按会话加权归约"}

    D3 -->|"SMTM 等权"| M1["分段加权 + n_min 钳位<br/>w_{r,i} = n_{r,i} / max(S_r, n_min)<br/>分母取 B_sess 或 Σw"]
    D3 -->|"DAPO 路线"| M2["全局 token-mean<br/>Σ ℓ / Σ S_r<br/>拆行天然不变"]
    D3 -->|"Dr. GRPO"| M3["固定常数分母<br/>Σ ℓ / (B_sess · C_max)<br/>禁用训练行数 N_rows"]
```

---

## 4. 摘要轮次该不该训，以及共享前缀怎么少算

建树和损失归约修好后，紧接着是两个决定效果上限与训练吞吐的问题：摘要轮次设 `mask=1` 还是 `mask=0`？共享前缀能不能只算一次？

### 4.1 摘要轮次设 `mask=1` 还是 `mask=0`

2025 至 2026 年的上下文压缩 RL 工作分两条主线：外挂旁路摘要（`mask=0`）与主策略自摘要联合训练（`mask=1`）。

| 方法 | 会议 / arXiv | 轨迹切分与训练机制 | 摘要掩码 | 关键实证 |
| :--- | :--- | :--- | :--- | :--- |
| **ReSum / ReSum-GRPO** | `arXiv:2509.13313` | 外挂 `ReSumTool-30B` 重置为 $(q, s^{(k)})$；切 $K+1$ 段广播会话 $\hat{A}_g$ | **`0`**（外挂） | 免训练较 ReAct +4.5%，1K 样本 RL 再 +8.2%；原 §3.3 未修多段加权 |
| **ACON** | ICML 2026 (`arXiv:2510.00615`) | 自然语言空间免梯度优化压缩准则，蒸馏轻量旁路压缩器 | **`0`**（旁路） | AppWorld / OfficeBench 峰值 token 降 26–54%；适合黑盒 API |
| **MEM1** | ICLR 2026 (`arXiv:2506.15841`) | 合并思考与记忆为 `<IS_t>` 并裁剪旧轮；2D 掩码拼单序列训 PPO / Reinforce++ | **`1`**（端到端） | 推理峰值 token 降 3.7×；训练拼接序列仍随轮次线性增长 |
| **SUPO** | ACL 2026 (`arXiv:2510.06727`) | 触顶阈值 $L$ 时自摘要（最多 $S$ 次）；Theorem 3.2 拆精确梯度为 $I+1$ 段之和 | **`1`**（端到端） | 打破采样与训练窗口上限，测试期可扩展摘要次数 |
| **Context-Folding (FoldGRPO)** | `arXiv:2510.11967` | `branch()` / `return()` 隔离子任务并折叠，加超长/越界/失败过程惩罚 | **`1`**（端到端） | 深度研究与 SWE 活跃上下文缩 10×，优于线性摘要 |
| **AgentFold** | `arXiv:2510.24699` | 细粒度浓缩与多步归并两类主动折叠；Qwen3-30B-A3B 纯 **SFT** | N/A（纯 SFT） | 零 RL 达 36.2% BrowseComp / 47.3% BrowseComp-ZH，凸显 SFT 冷启动 |
| **Tongyi DeepResearch / IterResearch** | `arXiv:2510.24701` / ICLR 2026 (`2511.07327`) | 马尔可夫工作区重构，每步生成报告 $S_t$；配 DAPO 或 EAPO 折扣采样 | **`1`**（端到端） | IterResearch 在 40K 窗口扩至 2,048 轮（6 基准均 +14.5 pp） |
| **Kimi-Researcher** | Moonshot Blog (2025) | `context_manager` + 效率衰减奖励 $r\cdot\gamma^{T-i}$ + Turn 级 Partial Rollout | 管理器驱动 | 轮次 `<10` → `>50`，Partial Rollout 采样提速 $\ge 1.5\times$ |
| **FoldAct** | `arXiv:2512.22733` | 拆离摘要与动作损失（幻觉 $-0.2$/保留 $+0.2$）+ 全上下文 KL + 选择性丢段 | **`1`**（分离损失） | 修复朴素联合 RL 第 173 步崩溃；提速 5.19×、显存降 80.7% |
| **InftyThink+** | ICML 2026 (`arXiv:2602.06960`) | 锯齿迭代 CoT + 两阶段 SFT 冷启动 + 轨迹 RL 学摘要时机与内容 | **`1`**（端到端） | DeepSeek-R1-Distill-Qwen-1.5B 在 AIME24 +21%，延迟低于长 CoT |
| **Memex(RL)** | `arXiv:2603.04257` | 可逆索引记忆：`CompressExperience` 存外部 KV，`ReadExperience(index)` 原文取回 | **`1`**（读写同训） | 成功率 24.2% → 85.6%，峰值上下文 16.9K → 9.6K |
| **CompactionRL** | `arXiv:2607.05378` (GLM-5.2) | 基于 slime 单 rollout PPO + 摘要后留 $k=2$ 原子步 + token 损失 + 跨段 GAE | **`1`**（含 `0` 消融） | `mask=1` 较 `0` 高出 +1.5/+7.8 pts（30B）与 +1.9/+4.5 pts（106B） |
| **RECAP** | `arXiv:2611.31258` | 行为失真目标 $D_t(m_t)$（相对全历史自教师 KL），拆摘要奖励 + 动作自蒸馏 | **`1`**（自蒸馏） | 32K×4 较终局 GRPO +4.6% BrowseComp-Plus / +4.3% SWE，逼近 128K |
| **SuffiCE** | `arXiv:2611.41420` | 延迟摘要：原上下文先跑 $L=3$ 步后缀 $\sigma$，压缩态重放算 $R_z^{\text{suffice}}$ | **`1`**（兼容奖励） | 免 SFT 冷启动，耗时 +5.7%，三项基准提 +2.6–7.3 pts |

#### 何时用 `mask=0`

压缩由独立 Condenser（OpenHands `LLMSummarizingCondenser`、ReSumTool-30B、ACON）完成，或网关同时接入 40+ 异构黑盒 Harness（MiniMax-M4 AFlow）时，适合用 `mask=0`。它把摘要当成环境转移，只让主模型学在压缩态下续写，避免背下特定 Harness 的模板。

上限由外挂摘要器保真度决定。SuffiCE（`arXiv:2611.41420` Table 3）在同模型同任务下测得：冻结外挂摘要器 **75.6**，主策略自摘要联合优化升至 **81.5**，加后缀兼容监督达 **85.1**。

#### 何时用 `mask=1`，以及三处稳定性障碍

主模型自己管上下文时，打开 `mask=1` 增益直接。**CompactionRL**（`arXiv:2607.05378`，GLM-5.2 750B-A40B）给出三组对照消融：
- 仅换摘要器，SWE-bench Verified 得分就波动 **6.5 个百分点**（49.0 → 55.5）。
- 关闭摘要损失（`w/o sum. loss`）后，GLM-4.7-Flash（64K×4）的 SWE-bench Verified / Terminal-Bench 2.0 从 **56.0 / 20.2** 跌至 **54.5 / 12.4**，GLM-4.5-Air（80K×4）从 **66.4 / 26.2** 跌至 **64.5 / 21.7**。训练日志显示，`mask=0` 下摘要越训越短，丢失关键信息。
- 去掉跨段 GAE $\widehat{A}_{s,i} = (\gamma\lambda)^{N_{>s}} A_{s,i}^{\text{loc}}$ 后，GLM-4.5-Air 回落至 63.0 / 22.5。

直接开 `mask=1` 要解决三个稳定性问题：
1. **梯度稀释与分布漂移**：FoldAct 指出摘要只占约 10% token，且策略更新同时改变 $p(s_t \mid \pi_\theta) \neq p(s_t \mid \pi_{\theta_{\text{old}}})$ 与后续动作分布。朴素联合 RL 在第 173 步崩溃，需分离损失并加一致性约束 $\mathrm{KL}(\pi_\theta(\cdot\mid s_t)\,\|\,\pi_\theta(\cdot\mid h_{0:t}))$。
2. **终局奖励稀疏，摘要难归因**：早期摘要漏掉报错行号、50 轮后单测才失败，靠 0/1 奖励难定位责任。除先做 SFT 冷启动（AgentFold、InftyThink+）外，RECAP 用全历史自教师 KL、SuffiCE 用延迟重放 $R_z^{\text{suffice}} = \log \pi_\theta(\sigma \mid H_t') - \log \pi_\theta(\sigma \mid H_t)$ 补密集监督。
3. **有损摘要丢原文**：需核对原始代码或日志的任务，可用 Memex(RL) 的可逆索引摘要（`IndexedSummary` + `ReadExperience(index)`）保留原文取回能力。

### 4.2 信用分配：终局广播 vs 树/步级归因

- **终局广播**：ReSum-GRPO、SUPO、Memex(RL) 及容器化 SWE/终端 RL 的默认做法。Verifier 给会话唯一终局奖励 $R_r$，去重算 $A_r$ 广播到全部段与子 Agent。它没有额外采样开销，适配无法低成本回滚的有状态环境（容器文件系统、外部 API、数据库），缺点是细粒度归因方差大。
- **树/步级归因**（支持快照回滚或无状态推理/只读检索时，无须 Critic 或 PRM 即可建细粒度基线）：
  - **显式分叉**：**VinePPO**（ICML 2025, `arXiv:2410.01679`）在中间状态分叉做蒙特卡洛价值估计（较 PPO 提速最高 3.0×）；**TreeRL**（`arXiv:2506.11902`）高熵分叉 EPTree 并用子树胜率差算回报；**TreeRPO**（`arXiv:2506.05183`）做 $N$ 叉兄弟组优势与伯努利方差缩放；**TreePO**（`arXiv:2508.17445`）配早停和嵌套祖先平均省 22–43% GPU 小时；**Tree-GRPO**（ICLR 2026, `arXiv:2509.21240`）建 `Thought-Action-Observation` 树并融合 $\hat{A}_{\text{tree}} = \hat{A}_{\text{Intra-tree}} + \hat{A}_{\text{Inter-tree}}$（前者等价带权步级 DPO，后者防小树坍缩）。
  - **零额外采样隐式归因**：**GiGPO**（NeurIPS 2025, `arXiv:2505.10978`）哈希组内重合锚点状态 $\tilde{\mathbf{s}}$ 算步级折扣优势，开销 `<0.002%`，ALFWorld +12%、WebShop +9%，无重合退化为 GRPO。**TEMPO**（`arXiv:2509.18314`）的 Prefix-to-Tree 按共享前缀折树，仅在分叉点加 $V(s_{t+1}) - V(s_t)$，非分叉等同 GRPO。

### 4.3 用前缀树共享计算，省掉 $O(K \cdot L_{\text{prefix}})$ 重复开销

推理引擎早已借 [SGLang RadixAttention 与 Radix KV Cache](#/post/sglang-radix-kv-cache) 对共享前缀只做一次 Prefill，但第 2 节九大框架除 MiniMax-M4 外仍停留在 **DFS 线性化 + `loss_mask=0` 去重**。

设 $K$ 条分支共享长度为 $L_{\text{prefix}}$ 的前缀、后缀长为 $\{L_b\}$。DFS 线性化把重复前缀的 `loss_mask` 清零保住了梯度，但线性/FFN 层仍算 $O\!\left(K \cdot L_{\text{prefix}} + \sum_b L_b\right)$ 个 token，稠密注意力把 $O(L_{\text{prefix}}^2)$ 前缀自注意力重复算 $K$ 遍。

前缀树打包在数学上没有近似。只要为节点恢复逻辑深度 `position_ids`，并用树状因果掩码限制每个分支只看自身祖先，反向时下游分支对共享 $K_j, V_j$ 的梯度就会线性累加：

$$
\frac{\partial \mathcal{L}}{\partial (K_j, V_j)} = \sum_{(i, p) \in \mathcal{C}(j)} \frac{\partial \mathcal{L}_i}{\partial (K^{\text{ind}}, V^{\text{ind}})}
$$

前向输出与参数梯度和线性展开严格等价。线性 token 数降至 $O\!\left(L_{\text{prefix}} + \sum_b L_b\right)$，注意力降至 $O\!\left(L_{\text{prefix}}^2 + \sum_b L_b(2L_{\text{prefix}} + L_b)\right)$；当 $L_{\text{prefix}} \gg L_b$ 时算力逼近 $1/K$。

![树状轨迹进入 RL 训练的两种计算范式对比：DFS 线性化跨叶去重与前缀树共享打包注意力](./assets/agentic-rl-tree-mask-vs-tree-msa.svg)

2025 下半年至 2026 年底，已有七套代表性分布式前缀树训练系统：

| 训练系统 | 会议 / arXiv | 复用机制 | 并行、显存与实测加速 |
| :--- | :--- | :--- | :--- |
| **DPO Prefix Sharing** | `arXiv:2410.20305` | FlexAttention 块稀疏掩码 + `position_ids` 打包 `[prompt, chosen, rejected]` | 限微批单级 Prompt 共享；低前缀比慢于 FA3 |
| **Prefix Grouper** | `arXiv:2506.05433` | 扁平 GRPO 两段式 Grouped Attention（前缀自注意 + 后缀拼 `[K_p, K_s]`） | 限单级扁平根前缀（渐近 $O(1/G)$ FLOPs），不支持多级树 |
| **Tree Training** (Kwai) | `arXiv:2511.00413` | 多级前缀树打包 + FA3 树掩码 + `tree-scale` 梯度与 MoE 重数恢复 | Qwen3-30B MoE / 32B Dense **6.2×–6.3×**（Loss 差 `<1%`）；TB 2.0 avg@4 **20.9 → 28.8** |
| **AReaL-DTA** | ICML 2026 (`arXiv:2602.00482`) | 动态 DFS 压栈/弹栈 + 分块反向（2048/4096），复用标准稠密 Kernel | 峰值显存 $O(\text{最长路径})$（降 **>50%**）；$\tau^2$-bench **8.31×**（端到端 **2.28×**） |
| **PrefixFlow** | `arXiv:2606.01143` | 三阶段调度：A 前缀前向 → B 后缀读缓存 $K/V$ 累加 $gK/gV$ → C 前缀反向 | 打通 **5D 并行**（TP/EP/CP/PP/DP）+ 异步 CPU 卸载（HBM **-59.1%**），最高 **4.395×** |
| **psRL** | `arXiv:2608.25683` | verl + Megatron-LM 动态 KV 缓存与伴随梯度累加，跨更新/ref-logp/old-logp 复用 | 验证至 Qwen3-235B MoE，吞吐最高 **5.2×**（**HARTS** `2608.28158` 扩至混合线性注意力） |
| **Tree-MSA** (MiniMax-M4) | `arXiv:2612.16864` | 16-token KV 块对齐 + 重路径优先 DFS 打包 + 树感知 CP + 位掩码 MSA2 索引器 | 削减 **25–83%** token；192K M3.1 单步 **1.77×**（总 **1.31×**）；512K–1M M4 单步 **1.4×–2.5×** |

大集群落地须关注四处细节：
- **显存控制**：整树一次打包进稀疏矩阵在百路分支下极易 OOM。AReaL-DTA 借 DFS 压栈/弹栈把激活锁在最长单路径量级，沿用稠密 Kernel 比 FlexAttention 稀疏版快 1.52×–1.70×。
- **MoE 路由重数**：前缀压成单份 token 后，MoE 辅助负载均衡损失必须按节点下游逻辑重数加权。Tree Training（`tree-scale`）与 PrefixFlow 均补齐了这一记账。
- **超长窗打包与树感知 CP**：Tree-MSA 在 512K–1M 窗口用重路径优先打包把主干留在主行，将前缀复制率从 **14.2% 压到 4.3%**。它还用树感知 CP 按可见祖先扫描面积 $W(C)=\sum_{q\in C}|\mathcal{H}(q)|$ 均衡负载（索引器耗时 -40%）。再配合分层跨节点 KV 交换（通信量 -77%）与预编译位掩码索引器（加速 3.09×），在不破坏逐比特训推对齐下跑通百万上下文。
- **开源主干合入进展**：`verl#6689`（MAGI 树注意力）、`verl#8300`（FSDP 共享前缀打包）与 `NVIDIA-NeMo/RL#4286` / `#4537`（Megatron 共享前缀打包行）正在推进中。

---

## 5. 工程落地与演进判断

### 5.1 分阶段落地清单

1. **先上 TITO 前缀森林与入口断言**：从第 2 节五套成熟的前缀森林实现（Miles v2、slime、SkyRL、verl Tree、NeMo RL Forest）中选型，落盘对齐 Harbor ATIF v2.0 Delta Mode。训练入口加上两条硬断言：每条会话满足 $\sum_i n_{r,i} = S_r$（参考 SkyRL `check_rows()`）；每组 GRPO 样本数严格等于会话数 $G$。
2. **选对聚合口径并限制无限压缩**：默认用 DAPO `token-mean`，沙箱侧挂压缩上限钩子（参考 slime `PreCompact`）或温和长度惩罚。必须会话等权（`seq-mean-token-mean`）时，用 $w_{r,i}^{\text{clamp}} = n_{r,i} / \max(S_r, n_{\min})$ 配 `dp_schedule` 同优化器步更新；用 Dr. GRPO 时核查分母取 $B_{\text{sess}}$ 而非 $N_{\text{rows}}$。
3. **按摘要归属选 `mask=1` 或 `mask=0`**：外挂 Condenser 或混训多套黑盒 Harness 先用 `mask=0`，参考 Prime-RL 屏蔽被拒草稿；训模型原生上下文管理时切 `mask=1`，配 SFT 冷启动或 RECAP / SuffiCE 密集信号，持续盯摘要均值长度与压缩后动作 KL。
4. **按冗余占比决定是否上前缀树训练**：先测 `loss_mask=0` 复制前缀占 actor 前反向耗时的比例。低于 15% 时，DFS 线性化配 [Sequence Packing 与 Context Parallelism](#/post/verl-cp-packing-logp-memory-opt) 更省维护；超过 30%（高频折叠、树搜索或 128K+ 分支）再按硬件与模型形态引入 AReaL-DTA、Tree Training / PrefixFlow / psRL 或 Tree-MSA。

### 5.2 三条演进判断

1. **前缀森林与会话抽象已是网关标配**：Miles v2、slime `#2005`、SkyRL `skycap`、NeMo RL Forest 与 ATIF v2.0 均放弃单链数组与硬编码标签。行业已统一到无损建树、离线选叶、按 `rollout_id` 聚合。
2. **上下文压缩正从外挂工具变为模型原生动作**：CompactionRL 验证了大规模 `mask=1` 增益，RECAP 与 SuffiCE 补上低成本自监督，Memex(RL) 补齐原文回读。在统一 RL 闭环里学习压缩与回读正成为主流。
3. **训练侧正在补齐前缀共享计算**：推理引擎早已将共享前缀压到 $O(1)$，Tree Training、AReaL-DTA、PrefixFlow、psRL 与 Tree-MSA 正消掉训练侧 $O(K)$ 重复算力。下一步是把树打包、MoE 重数修正与树感知 CP 合入 verl、Megatron-LM 与 FSDP2。

---

## 参考文献

1. Z. Zhou, A. Qu, Z. Wu, S. Kim, A. Prakash, D. Rus, J. Zhao, B. K. H. Low, P. P. Liang. **[MEM1: Learning to Synergize Memory and Reasoning for Efficient Long-Horizon Agents](https://arxiv.org/abs/2506.15841)**. ICLR 2026 / arXiv:2506.15841, 2025. — 每轮合并思考与记忆为 `<IS_t>`，用 2D 掩码端到端训练记忆 RL。
2. X. Wu, K. Li, Y. Zhao, L. Zhang et al. **[ReSum: Unlocking Long-Horizon Search Intelligence via Context Summarization](https://arxiv.org/abs/2509.13313)**. arXiv:2509.13313, 2025. — 外挂 ReSumTool-30B 分段重置与 ReSum-GRPO，第 3、4 节引用其 `mask=0` 范式与分段加权分析。
3. M. Kang, W.-N. Chen, D. Han, H. A. Inan et al. **[ACON: Optimizing Context Compression for Long-horizon LLM Agents](https://arxiv.org/abs/2510.00615)**. ICML 2026 / arXiv:2510.00615, 2025. — 自然语言空间免梯度优化压缩准则并蒸馏旁路压缩器，代表解耦 `mask=0` 路线。
4. M. Lu, W. Sun, W. Du, Z. Ling, X. Yao, K. Liu, J. Chen. **[Scaling LLM Multi-turn RL with End-to-end Summarization-based Context Management (SUPO)](https://arxiv.org/abs/2510.06727)**. ACL 2026 / arXiv:2510.06727, 2025. — Theorem 3.2 证明多段端到端摘要梯度可拆为单窗口子轨迹梯度之和。
5. W. Sun, M. Lu, Z. Ling, K. Liu, X. Yao, Y. Yang, J. Chen. **[Scaling Long-Horizon LLM Agent via Context-Folding](https://arxiv.org/abs/2510.11967)**. arXiv:2510.11967, 2025. — `branch()` / `return()` 折叠动作与带过程惩罚的 FoldGRPO。
6. R. Ye, Z. Zhang, K. Li et al. **[AgentFold: Long-Horizon Web Agents with Proactive Context Management](https://arxiv.org/abs/2510.24699)**. arXiv:2510.24699, 2025. — 纯 SFT 多尺度主动折叠冷启动基线。
7. Tongyi Lab & G. Chen, Z. Qiao et al. **[Tongyi DeepResearch Technical Report](https://arxiv.org/abs/2510.24701)** & **[IterResearch: Rethinking Long-Horizon Agents with Interaction Scaling](https://arxiv.org/abs/2511.07327)**. arXiv:2510.24701 / ICLR 2026 (arXiv:2511.07327), 2025. — 马尔可夫工作区重构与演进报告 $S_t$，40K 窗口扩至上千轮。
8. Moonshot AI. **[Kimi-Researcher: End-to-End RL Training for Emerging Agentic Capabilities](https://moonshotai.github.io/Kimi-Researcher/)**. Technical Blog, 2025. — 显式 `context_manager` 与 Turn 级 Partial Rollout 实践。
9. J. Shao, Y. Miao, W. Zhang, B. Luo. **[FoldAct: Efficient and Stable Context Folding for Long-Horizon Search Agents](https://arxiv.org/abs/2512.22733)**. arXiv:2512.22733, 2025. — 分析朴素 `mask=1` 梯度稀释与第 173 步崩溃，提出分离损失、全上下文 KL 与选择性丢段。
10. Y. Yan, L. Jiang, J. Jiang et al. **[InftyThink+: Effective and Efficient Infinite-Horizon Reasoning via Reinforcement Learning](https://arxiv.org/abs/2602.06960)**. ICML 2026 / arXiv:2602.06960, 2026. — 两阶段 SFT 冷启动与轨迹级 RL 联合学摘要时机与内容。
11. Z. Wang, H. Chen, J. Wang, W. Wei. **[Memex(RL): Scaling Long-Horizon LLM Agents via Indexed Experience Memory](https://arxiv.org/abs/2603.04257)**. arXiv:2603.04257, 2026. — 可逆索引记忆动作 `CompressExperience` / `ReadExperience(index)`。
12. Y. Li, Z. Hou, Y. Jing, J. Tang, Y. Dong. **[CompactionRL: Reinforcement Learning with Context Compaction for Long-Horizon Agents](https://arxiv.org/abs/2607.05378)**. arXiv:2607.05378, 2026. — GLM-5.2 压缩 RL 实践，给出 `mask=1`/`0`、token 损失与跨段 GAE 系统消融。
13. Y. Jiang, M. Brbic, M. Moor. **[RECAP: Training Long-horizon LLM Agents with Context Compaction](https://arxiv.org/html/2611.31258v1)**. arXiv:2611.31258, 2026. — 压缩态相对全历史自教师行为失真 KL，为端到端压缩提供密集监督。
14. X. Xue, Y. Zhou, S. Tang et al. **[SuffiCE: Densifying Supervision for Context Compaction in Agentic Reinforcement Learning with Suffix-Compatibility Estimation](https://arxiv.org/abs/2611.41420)**. arXiv:2611.41420, 2026. — 延迟摘要与后缀兼容性奖励 $R_z^{\text{suffice}}$，免 SFT 冷启动。
15. Qiying Yu, Zheng Zhang, Ruofei Zhu et al. **[DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476)**; Zichen Liu, Changyu Chen, Wenjun Li et al. **[Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO)](https://arxiv.org/abs/2503.20783)**; Zeng et al. **[Balanced Aggregation](https://arxiv.org/abs/2605.04077)**. arXiv, 2025–2026. — 第 3.3 节 `token-mean`、常数分母与符号–长度耦合来源。
16. A. Kazemnejad, M. Aghajohari, E. Portelance et al. **[VinePPO: Refining Credit Assignment in RL Training of LLMs](https://arxiv.org/abs/2410.01679)** (ICML 2025); L. Feng, Z. Xue, T. Liu, B. An. **[GiGPO: Group-in-Group Policy Optimization for LLM Agent Training](https://arxiv.org/abs/2505.10978)** (NeurIPS 2025); Z. Yang et al. **[TreeRPO](https://arxiv.org/abs/2506.05183)**; Z. Hou et al. **[TreeRL](https://arxiv.org/abs/2506.11902)**; Y. Li et al. **[TreePO](https://arxiv.org/abs/2508.17445)**; H. Tran, Z. Yao, H. Yu. **[TEMPO](https://arxiv.org/abs/2509.18314)**; Y. Ji et al. **[Tree-GRPO](https://arxiv.org/abs/2509.21240)** (ICLR 2026). — 第 3.1 节共享前缀过拟合实证与第 4.2 节树级归因谱系。
17. **[DPO Prefix Sharing](https://arxiv.org/abs/2410.20305)** (2024); Liu et al. **[Prefix Grouper](https://arxiv.org/abs/2506.05433)** (2025); Wang et al. **[Tree Training](https://arxiv.org/abs/2511.00413)** (2025/2026); Zhang et al. **[AReaL-DTA](https://arxiv.org/abs/2602.00482)** (ICML 2026); Li et al. **[PrefixFlow](https://arxiv.org/abs/2606.01143)** (2026); Yu et al. **[psRL](https://arxiv.org/abs/2608.25683)** (2026); **[HARTS](https://arxiv.org/abs/2608.28158)** (2026). — 第 4.3 节前缀共享与树状训练系统数据来源。
18. MiniMax Team & Ma et al. **[MiniMax-M4 / Forge V2.0 Technical Report](https://arxiv.org/abs/2612.11484)** & **[Tree-MSA](https://arxiv.org/html/2612.16864)**. arXiv:2612.11484 / arXiv:2612.16864, 2026. — 第 2 节 AFlow 旁路过滤与第 4.3 节 16-token KV 块对齐、重路径优先打包与树感知 CP 实践。
19. Open-Source RL Frameworks & Standards: **[radixark/miles](https://github.com/radixark/miles)** (Session v2 PRs `#2126`/`#3258`/`#3657`), **[THUDM/slime](https://github.com/THUDM/slime)** (`TrajectoryManager` PRs `#1923`/`#2005`/`#2474`), **[skyrl-project/SkyRL](https://github.com/skyrl-project/SkyRL)** (`skycap` PRs `#2307`/`#2741`), **[verl-project/uni-agent](https://github.com/verl-project/uni-agent)** & **[verl-project/verl](https://github.com/verl-project/verl)** (`#5401`/`#7580`/`#8984`), **[NVIDIA-NeMo/RL](https://github.com/NVIDIA-NeMo/RL)** (Forest `#5068`/`#5127`) & **[NeMo/Gym](https://github.com/NVIDIA-NeMo/Gym)**, **[PrimeIntellect-ai/prime-rl](https://github.com/PrimeIntellect-ai/prime-rl)** & **[verifiers](https://github.com/PrimeIntellect-ai/verifiers)**, **[microsoft/agent-lightning](https://github.com/microsoft/agent-lightning)**, **[rllm-org/rllm](https://github.com/rllm-org/rllm)** (`#997`/`#999`), **[thinking-machines-lab/tinker-cookbook](https://github.com/thinking-machines-lab/tinker-cookbook)**, **[OpenHands/software-agent-sdk](https://github.com/OpenHands/software-agent-sdk)**, **[harbor-framework/harbor](https://github.com/harbor-framework/harbor)** & **[ATIF v1.7 / v2.0](https://github.com/harbor-framework/atif)** (`#1486`/`#4134`). — 第 2 节九大框架与上下游协议一手出处。
