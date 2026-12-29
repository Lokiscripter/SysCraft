---
title: "Agentic RL 中的轨迹压缩与分叉：在线前缀树、跨叶去重与 GRPO 加权"
subtitle: "长程 Agent 改写上下文历史后的在线前缀森林、九套开源 RL 框架实现、多行 GRPO 归一化与前缀树共享训练"
date: "2026-12-16"
updated: "2026-12-29"
category: "post-training"
keywords: ["Agentic RL", "GRPO", "上下文压缩", "verl", "训推一致性"]
summary: "长程 Agent 会在运行中压缩、编辑或分叉历史上下文，一维线性轨迹不再适用。本文说明在线 TITO 前缀森林与九套开源 RL 框架的建树实现，推导单会话展开成多行后的 GRPO 去重与加权公式，并分析摘要 loss_mask 选择与前缀树共享训练。"
featured: false
---

传统多轮 RL 训练器把一条 rollout 存成一维 `token_ids` 数组。这种存储依赖一个前提：第 $t+1$ 轮的输入必须严格包含第 $t$ 轮的全部前缀，只在末尾追加新生成的回复与环境观测。

接入 Claude Code、Codex、OpenHands 或 Terminus 等长程 Agent Harness 后，这个前提不再成立。上下文接近窗口上限时，Agent 会清空早期轮次，改用一段摘要重新开始。工具返回过长日志时，运行时会在历史中段原地折叠旧观测。网络超时或格式错误会基于同一前缀触发重试，主 Agent 还会通过同一网关并发拉起子 Agent。

面对这四类请求，训练管线需要改用前缀树或前缀森林保存 token 序列。把一棵会话树展开成 $K$ 条训练行后，如果直接送入标准 GRPO，会产生三项计算偏差：共享前缀的 token 被多次反传梯度、拆出多行的会话在组内均值与方差中占多次权重、短尾分段里的单个 token 权重被异常放大。

> [!NOTE] 与站内关联文章的边界
> - [Harbor 与 Agentic RL 环境接入](/post/harbor-agentic-rl-harness-ecosystem) 覆盖容器 Task 契约、分离式 Verifier 与 TITO 网关入口。本文承接网关捕获之后的建树、选叶与损失计算。
> - [MiniMax-M4 后训练与 RL 设计](/post/minimax-m4-rl-mopd-forge) 覆盖 M4 训练流程、MOPD 与 Forge V2.0。本文只引用其 AFlow 旁路摘要过滤与 Tree-MSA 做对照。
> - [GRPO 算法机制与工程实现](/post/grpo-algorithm-mechanics) 已推导基础 GRPO、Schulman $k_3$ KL 与非对称裁剪。本文直接讨论单会话展开多行后的统计与聚合修正。
> - [Score Centering](/post/score-centering-off-policy-rl-gradient) 与 [SGLang RadixAttention 与 Radix KV Cache](/post/sglang-radix-kv-cache) 分别分析 retokenization 引起的训推失配（TIM）与推理侧 Radix 前缀共享，下文直接引用。

---

## 1. 长程 Agent 为什么打破了线性轨迹

### 1.1 真实 Harness 里的四类历史改写

在长程编码或研究任务里，Agent 运行时把上下文当作可编辑的工作区，而不是只追加的日志。发往推理网关的在线请求会出现四类历史改写。

第一类是头部摘要重置（Compaction Root Fork）。上下文接近窗口阈值（例如 64K 或 128K）时，Agent 会主动生成摘要，或由外挂 Condenser 总结历史。下一轮请求的输入重置为 `[system_prompt, summary, recent_turns]`。新请求与旧轨迹的公共前缀长度归零，必须在森林里新建树根。

第二类是中段工具折叠与历史编辑（Mid-Tree Child Fork）。Harness 保留头部 `[system, user_1, A_1]`，把 800+ token 的单测日志或网页正文 `Tool_1` 原地替换为几十 token 的 `Tool_1*`，再继续推理。此时轨迹在已有的非叶节点下方分叉。

第三类是同前缀重试、回滚与显式树探索（Sibling Branching / Retry）。网络超时重试、格式错误重采样、回滚错误动作，以及在高熵位置显式分叉搜索，都会在同一个父节点下挂出多个兄弟叶节点。

第四类是主 Agent 与子 Agent 共用网关的交错请求（Interleaved Sub-Agent Roots）。主 Agent 通过 `task` 或 `subagent` 工具拉起子 Agent。两者共用同一个网关地址，各自持有独立的 system prompt 与根前缀，HTTP 请求在时间轴上交错到达。

一维 `token_ids` 数组无法同时处理这四类场景。遇到第一类时，线性数组只能截断并丢弃压缩前的历史。遇到第二类和第三类时，线性数组分不清哪些祖先节点已被覆写或回滚。遇到第四类时，线性数组会把主 Agent 和子 Agent 的轮次混进同一条序列，破坏因果依赖。

### 1.2 为什么不能事后 retokenize：在线 TITO 前缀森林

如果等整条会话结束后，再取出最终的文本 `messages` 列表离线调用 `apply_chat_template` 执行 retokenize（Text-In-Text-Out），会遇到两个直接缺陷。

第一，中间历史不可逆丢失。一旦会话中途发生头部摘要重置或中段折叠，最终的 `messages` 列表里已经没有压缩前的推理轮次和原始工具输出。训练器看不到模型依据哪些上下文生成了那段摘要。

第二，retokenization 漂移会同时破坏缓存并放大训推失配。BPE 跨消息边界合并、工具参数 JSON 键序变动、推理期剥离 `<think>` 块，都会让离线 retokenize 产出的 `token_ids` 偏离推理引擎实际采样的序列。序列错位会使推理侧 KV Cache 命中率归零，也会放大 [Score Centering](/post/score-centering-off-policy-rl-gradient) 分析的训推失配（TIM）。

因此，主流框架在采集层普遍采用**在线 TITO（Token-In-Token-Out）追加式前缀森林**。网关在每次推理返回时立即锁定精确的 `prompt_token_ids`、`response_token_ids` 与 `rollout_logprobs`，随后在当前会话的森林里执行最长前缀匹配。根据匹配位置的不同，网关执行线性追加、树中分叉、兄弟分支或新建根节点，且**从不原地删除或覆写已录制节点**。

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

这种结构将在线录制与训练筛选解耦。网关只负责无损记录精确的 token 拓扑。至于是否丢弃同前缀重试、是否对摘要轮次计算梯度、是否将子 Agent 纳入主策略训练，全部推迟到会话结束并拿到终局 reward 之后再按策略判定。

### 1.3 交互演示：从在线建树到跨叶去重与会话加权

下面的交互实验台演示了四类场景的建树、DFS 展开、跨叶 `loss_mask` 认领与终局 GRPO 加权过程：

1. 切换顶部 4 个场景，单步推进并点选节点，查看节点属性与 TITO token 序列。
2. 在「头部摘要重置」中切换 `A_sum` 的 `mask=1` 与 `mask=0`，观察会话总唯一 token 数 $S_r$ 与两行权重的变化。
3. 在「中段工具折叠」与「共享前缀分叉」中跳到「样本提取」，点选各个训练行，核对 `A_1` 仅在 Row 1 标为 `mask=1`，在后续行自动变为 `已认领·0`。
4. 在终步数学面板切换 `seq-mean-token-mean 加权` 与 `DAPO token-mean`，拖动 $n_{\min}$ 滑块观察极短会话的权重钳位效果（窄屏可点击右上角「展开全屏」）。

```interactive title="Agentic RL 轨迹压缩与分叉交互演示：在线前缀树构建、跨叶去重与会话加权" height="740"
./assets/agentic-rl-trajectory-tree-lab.html
```

---

## 2. 主流开源 RL 框架的建树与切分实现

现有开源 RL 框架的多轮轨迹管理分为三类实现：贪心线性切段、追加式前缀森林配叶子筛选，以及前缀树共享打包计算。

### 2.1 九套开源框架与协议对照

下表按公开仓库主干代码与技术报告核对了九套代表性系统：

| 框架 / 系统 | 在线结构 | 压缩与中段编辑 | 重试与子 Agent | 去重 vs 树注意力 | 摘要掩码 | GRPO 会话去重 | Loss 聚合边界 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Miles (v2)** (`radixark/miles`) | `SessionTree` 森林 | 重置开新根，改写在最深匹配分叉 | 默认 `drop_same_prompt_retries`，子 Agent 成根 | 选叶后 `min(leaf_id)` 归属，无树注意力 | 默认 `1`（可过滤） | 按 `rollout_id` 去重广播 | `rollout_mask_sums` + `dp_schedule` 同组同步 |
| **slime** (`THUDM/slime`) | `sid` `MessageNode` 树 | 重置开新根，`<1024` 助手改写合并，`PreCompact` 限次 | `DriftKind` 三态，子 Agent 成根 | `response_trained` 首次认领，无树注意力 | 默认 `1` | 按 `(group_index, rollout_id)` 去重 | 步级 `rollout_mask_sums` + `dp_schedule` + 会话 batch size |
| **SkyRL** (`skycap`) | `MessageGraph` 双索引森林 | 分歧处分叉或建新根（`bridged=False`） | `delta_hash` 复用，子 Agent 共享 `TrajectoryID` | `all_paths` 首路径认领，`check_rows()` 查重报错 | `all` 为 `1`，`final` 可排除 | 按 `is_last_step=True` 取末行广播 | `token_mean`/`prompt_mean` 安全，**慎用 `sequence_mean`** |
| **verl / Uni-Agent** (V1) | Chain 或 `TreeGatewaySession` | Split，末助手改写支持 Rollback | `AgentContext` 解析 `x-claude-code-*`，并发同请求合并 | Tree 按 `chain_id` 锁祖先入 `prompt_ids`，树注意力待合入（`#6689`/`#8300`） | 默认 `1`（可筛选） | `{uid}_{session_id}` 末行计算（注意 `#8984`） | `token-mean` 安全，**`seq-mean-token-mean` 按行膨胀**（`verl#7580`） |
| **NeMo RL** (Forest + Gym) | `ReplaySummary` 森林 (v3) | 重置/改写开新根，`#5127` 熔断助手篡改 | `returned_history` 剔除重试，`all_captured` 留分叉，子 Agent 成根 | 共享祖先只算 1 次，packing 独立（`#4286` 待合入） | `returned_history` 跳过未引用，`all_captured` 全训 | `build_logical_owner_batch` 按 `logical_rollout_id` `fanout` | **强制 `global_token_mean`**，padding 标 `ROUTER_EXCLUDED_ROWS` |
| **MiniMax-M4 / Forge V2.0** | KV 块对齐（$B_k=16$）前缀树 + AFlow | 网关识别压缩，重路径优先打包 | 分支保留重试与子 Agent，共享轨迹 ID | **Tree-MSA 真树注意力**：前缀前反向只算 1 次 | **旁路过滤（`0`）**：AFlow 屏蔽侧边摘要 | 会话级 CISPO + 逐 token MOPD | 组总 token 归一化（$\frac{1}{\sum \lvert y_i \rvert}$），拆行不变 |
| **Prime-RL + `verifiers` v1** | `Trace.nodes` + 语义 `ParentLink` DAG | 区分 `compaction` 与 `compaction_attempt` | SDK 重试留末提交，`subagent_call` 计总 token | `routing.token_layout` 首分支认领，无树注意力 | **已采纳 `1`，被拒 `0`** | 1 `Trace` = 1 reward 与 1 票 | token 级或 `loss_aggregation="prompt"`（$1/T_{\text{group}}$） |
| **Agent Lightning v1.0** | 有序三元组 → 贪心线性合并 | 前缀失配即截断新开行 | 交错子 Agent 触发切段，无树 | 无树结构 | 默认全训（可前置过滤） | `compute_rollout_level_advantage` 按 `rollout_id_list` | `per_rollout_mean` 按 `rollout_tokens * num_trained_rows` |
| **rLLM / Tinker Cookbook** | 线性 `Trajectory` → `_is_prefix` | 失配结束当前段开新 `Datum`/行 | 交错打碎前缀（`rllm#997` 尝试按头拆） | 无树结构 | 全训段内步骤 | Tinker 按 `Trajectory`，rLLM 按 `is_last_step` | Tinker 逐 `Datum`，rLLM 在 verl 下 `seq-mean-*` 膨胀（`rllm#999`） |

上游 Harness 的历史压缩以 OpenHands 不可变 Condenser 为代表，跨框架数据交换格式则逐步向 Harbor ATIF v1.7 与 v2.0 统一（见 2.4 节）。

### 2.2 第一类实现：贪心线性前缀合并

第一类实现按时间顺序扫描调用记录，只判断下一轮 `prompt_ids` 是否严格延续当前段的前缀。

在 Tinker Cookbook 中，`tinker_cookbook/rl/data_processing.py` 里的 `trajectory_to_data()` 调用 `_is_prefix()` 合并相邻的 `(ob, ac)` 到同一个 `tinker.Datum`。只要前缀出现失配，函数就结束当前段并新建一个 `Datum`。

rLLM 的 `rllm/trainer/verl/transform.py` 在 `_process_trajectory()` 中使用相同的贪心规则。当主 Agent 与子 Agent 交错发出请求时，时间相邻的两次调用不再具有前缀包含关系，同一条轨迹会被反复切碎。社区已提出 `rllm#997`（按请求头拆流）与 `rllm#999`（引入 `rollout-mean` 聚合）修补这一缺口。

Agent Lightning v1.0 的 `rollout_adapter.py` 同样通过 `ids_startswith` 线性拼接。它在损失侧补上了 `rollout_level_advantage.py` 与 `per_rollout_loss.py`（按 `rollout_token_counts[rollout_id] * num_trained_rows` 归约），但底层数据结构仍然没有显式前缀树。

贪心线性切段只适合单线程交互加偶尔整段重置的场景。一旦出现中段工具折叠或并发子 Agent，请求到达的时间顺序就不再等于因果父子顺序，前缀会被频繁打断。

### 2.3 第二类实现：追加式前缀森林与叶子筛选

六套开源框架均实现了「在线建树 → 离线选叶 → 跨叶去重」流程。下面补充表 2.1 之外的源码实现与工程边界。

#### Miles Session Server v2（`radixark/miles`）

Miles 在 `miles/rollout/session/v2/tree_trajectory.py` 中通过 `roots` 与 `nodes` 维护前缀森林，并设置节点上限 `MAX_NODES`（PR `#2126` 引入森林，PR `#3258` 移除了易受交错请求干扰的 `active_leaf` 游标）。新请求到达时，`find_attach_point()` 按 `--session-message-matcher`（支持 `strict`、`loose_tool_call`、`role_content_only` 与自定义模式）比对完整 `delta_messages`。若多个节点匹配深度相同，函数挂载到序号 `seq` 最新的节点。

会话结束后，`picker_hub/` 的默认策略 `drop_same_prompt_retries`（PR `#3657`）调用 `drop_rolled_back_leaves(..., sibling_prompt_must_match=True)` 筛选叶子。该函数用 `_same_prompt` 比对兄弟节点的 `accumulated_token_ids[:prompt_len]`，仅丢弃 prompt 完全相同的重试分支，保留不同探索路径与子 Agent。若切换为严格模式 `drop_rolled_back_leaves`，系统会剪掉同一非根节点下的旧兄弟，但根节点下仍靠 prompt 比对保护子 Agent。

选叶完成后，`default_postprocess.py` 计算每个节点的归属 `owner_by_node_id[nid] = min(leaf_id)`，清零非所有者的 `completion_span` 掩码，并将 `trajectory_reward` 广播到所有保留行。训练调度阶段，`miles/utils/dp_schedule.py` 将同一 `rollout_id` 的所有行固定在同一优化器步内更新。当前 v2 实现显式拒绝同时开启 `--group-rm`、`--partial-rollout` 与 `--recompute-logprobs-via-prefill`。

#### slime `TrajectoryManager`（`THUDM/slime`）

2026 年 5 月，slime 在 PR `#1923` 中曾于 `examples/coding_agent_rl/middleware.py` 硬编码 `subagent`、`wipe` 与 `final` 标签，并通过 `SWE_LIST_TRAJECTORY=1` 将 reward 除以分段数 $K$。三周后，PR `#2005`（`slime/agent/trajectory.py`）将其重写为按 `sid` 组织的 `MessageNode` 树。重写后，每条展开行保留完整的 `reward`，训练器按 `(group_index, rollout_id)` 去重计算组统计量。

树节点区分实际生成节点 `turn: TurnRecord` 与上下文占位节点 `turn=None`。当末条助手消息出现短改写（`len(output_ids) < fork_threshold=1024`）时，`_try_merge_assistant_rewrite()` 把旧叶节点降级为 `turn=None` 并在原路径上续接。随后 `_split_chain_into_builders()` 区分三种 `DriftKind` 状态：`CLEAN` 保持同行追加，`REALIGN` 在漂移位于末段且低于阈值时清零尾段 `loss_mask` 同行续接，`FORK` 则新建 `_SampleBuilder`。此外，PR `#2474`（`slime/agent/harness/compaction.py`）引入 `PreCompact` 与 `PostCompact` 钩子，加文件锁读写 `compaction.json`，压缩次数超出预算时立即终止会话并标记为 `Sample.Status.TRUNCATED`。

#### SkyRL `skycap`（`skyrl-project/SkyRL`）

SkyRL 通过 PR `#2307` 与 `#2741` 将 `skycap` 接入 `skyrl/integration/harbor_skycap/`。核心数据结构 `MessageGraph`（`skycap/src/skycap/graph.py`）用两套索引把节点唯一性与前缀匹配分开。`_by_delta[(parent, delta_hash)]` 保证节点唯一，其中 `model_delta_hash` 包含采样参数。`_by_match[(parent, match_hash)]` 指向同父节点下最新匹配的兄弟节点，并支持 `.alias()` 登记等价的 BPE 切分。

导出样本时，`paths.py` 提供两种内置提取规则。`all` 策略借助 `trained: set[int]` 确保每个唯一生成节点只被首条路径认领。`final` 策略只取结束时间最晚的路径，但源码明确提醒，若侧边摘要或子 Agent 晚于主线程结束，调用方必须提供自定义筛选函数。所有自定义提取器的输出都会经过 `check_rows()` 检查，一旦发现重复目标 token 即抛出 `ValueError`。

#### verl / Uni-Agent（`verl-project/uni-agent` 与 `verl` V1）

verl 与 Uni-Agent 提供 Chain mode 与 Tree mode 两种会话管理器。默认的 Chain mode（`GatewaySession`）由 `MessageCodec` 封装 `ContinuousTokenBuilder`。上下文压缩会触发 Split，开启 `enable_last_assistant_rollback=true` 可对末条助手消息改写原地执行 Rollback，开启 `coalesce_reserved_exact_requests=true` 则合并完全相同的并发请求。

启用 `use_tree_trajectory_manager: true` 后进入 Tree mode。系统在建树时为每个 `MessageNode` 绑定 1-based `chain_id`。在 `finalize()` 阶段，`_linearize_path()` 查找与当前 `leaf.chain_id` 匹配的首个节点 `chain_start`。比 `chain_start` 更早的旧链祖先直接放入初始 `prompt_ids` 并置 `response_mask=0`。这种归属在建树期已经锁定，后续 `trajectory_selection`（`all`、`longest` 或自定义 `select_fn`）无论如何过滤或重排叶子，都不会改变共享祖先的掩码归属。

多 Agent 隔离由 `AgentContext` 解析 `x-claude-code-session-id`、`agent-id` 与 `parent-agent-id` 请求头完成。如果请求头超过 512 字符、格式非法，或命中不透明的远程压缩端点，网关直接返回 HTTP 400，不猜测父节点 ID。

#### NVIDIA NeMo RL Forest（`NVIDIA-NeMo/RL` 与 `NeMo-Gym`）

NeMo RL 主干合入了 `RL#5068`、`RL#5127` 与 `Gym#4128`，以 schema v3 的 `ReplaySummary` 和 `vllm_worker` TransferQueue staging 管理前缀森林。开启 `token_capture.forest.invalidate_rewritten_history: true` 后，只要检测到既有助手回复被篡改，系统就把整条会话的训练权重清零。首次启动的子 Agent 没有既有助手历史，因此可以正常放行。

`selection_policy`（支持 `returned_history`、`all_captured` 与自定义策略）强制校验**父闭包**约束。如果筛选结果选中了子节点却漏选其父节点，系统会触发 `selection_not_closed` 并屏蔽整条会话。训练配置另提供 `max_rows_per_rollout` 与 `mask_uncontinued_roots` 控制长尾会话展开的行数。批次对齐阶段，`pad_forest_step_rows` 将填充行标为无主、`sample_mask=0` 与 `ROUTER_EXCLUDED_ROWS`，防止填充 token 干扰 MoE 路由统计。训推偏差阈值 `seq_logprob_error_threshold` 按整条会话的全部唯一生成 token 聚合判定（`owner_failure_scope: owner`）。

#### Prime-RL 与 `verifiers` v1（`PrimeIntellect-ai`）

`verifiers/v1/graph.py` 与 `trace.py` 通过 `ParentLink` 显式标注五类语义边：`subagent_call`、`continuation`、`compaction_attempt`、`compaction` 与 `format_violation`。

针对摘要草稿，`Trace.branches` 规定悬空的 `compaction_attempt` 节点仅在两种情况下置 `trainable=True`：一是被后续 `ParentLink(type="compaction")` 正式采纳，二是自身触发了 `format_violation`。被拒绝的摘要草稿继续保存在审计记录中，但标记为 `trainable=False`。计算长度惩罚时，`grpo.py` 合并统计主 Agent 与所有子 Agent 的唯一生成 token 数并计入 `length_penalty_tokens`，防止策略把推理步骤转包给子 Agent 以绕过长度约束。

### 2.4 上下游格式：OpenHands Condenser 与 Harbor ATIF v1.7 → v2.0

上游 OpenHands SDK（`openhands/sdk/context/condenser/`）的 `LLMSummarizingCondenser` 不修改原始事件流。独立摘要模型发出不可变的 `Condensation` 与 `CondensationSummaryEvent` 事件，系统固定保留索引 `0` 的 `SystemPromptEvent`，再投影出压缩后的 `View`。本地 SQLite WAL 同时记录 `fork` 引用，以及带有 `child_operation` 和 `data.conversation_id` 的内联子 Agent 事件。

数据交换层 Harbor ATIF 先后迭代了 v1.7 与 v2.0 两个版本。ATIF v1.7（`harbor#1486`，2026-04，NVIDIA 贡献）在 v1.4 `continued_trajectory_ref` 的基础上补齐了 `subagent_trajectories` 与 `trajectory_id`，新增 `is_copied_context` 防止 SFT 重复拟合压缩拷贝步，并通过 `step.extra.context_management` 区分 `compaction`/`pruning`/`injection` 与 `replace`/`append`/`truncate`。

ATIF v2.0（RFC 0004 `harbor#4134`，2026-12，`atif 2.0.0rc1`）改用双模 NDJSON 存储，包含追加式事件流 `.atif-e.jsonl` 与汇总归档 `.atif.jsonl` / `.atif.tar.zst`。同一会话的压缩分段、重试分支与子 Agent 平铺为兄弟 `trajectory` 行，依靠 `parent_trajectory_id` 和 `parent_reason`（枚举值为 `subagent`、`fork`、`rewind`、`retry`、`candidate`、`compaction`、`continuation`、`other`）记录树拓扑。格式同时支持 **Delta Mode**（`parent_steps_excluded: true` 配合 `first_step_id`）与 **Self-Contained Mode**（`original_trajectory_id`），并将压缩元数据提升为顶层字段 `Step.compaction: CompactionInfo`（记录 `trigger`、`boundary`、`step_id_start/end`、`summary`、`tokens_before/after` 与 `compaction_trajectory_id`）。

---

## 3. 单会话拆成多行后的 GRPO 统计与加权修正

一条 Agent 会话压缩 3 次后，展开会得到 4 条训练行。如果直接把这 4 行当成 4 条独立样本送入标准 GRPO，会产生三类数学偏差：共享前缀的 token 被多次反传梯度、多段会话在组统计中占据多张选票、短尾分段放大单 token 梯度权重。

### 3.1 共享前缀的跨叶去重

中段工具折叠或同前缀分叉之后，多条训练行会包含同一段前期助手回复。如果每条行都对这段共享前缀置 `loss_mask=1`，那么在 $c_t$ 行中重复出现的生成 token 会在反向传播中被更新 $c_t$ 次。

设会话 $r$ 展开为 $K_r$ 条训练行。第 $i$ 行第 $t$ 位的掩码记为 $m_{r,i,t} \in \{0,1\}$，该行有效 token 数为 $n_{r,i} = \sum_t m_{r,i,t}$。会话 $r$ 的唯一生成 token 总数记为 $S_r$，逐 token 策略损失记为 $\ell_{r,i,t}$（基础定义见 [GRPO 算法机制与工程实现](/post/grpo-algorithm-mechanics)）。在 token 累加目标（DAPO、Dr. GRPO、PPO）下，单条会话的总梯度变为：

$$
\sum_{i=1}^{K_r} \sum_{t} m_{r,i,t}\,\nabla_\theta \ell_{r,i,t} = \sum_{t \in \text{session } r} c_t\,\nabla_\theta \ell_{r,t}
$$

越靠前的轮次重叠次数 $c_t$ 越高（最高达到 $K_r$ 倍），策略因此容易对共享前缀过拟合。TreeRL（`arXiv:2506.11902` Table 3）的消融实验显示，去掉共享非叶节点的降权系数 $|L(s_n)|^{-1/2}$ 后，平均准确率下降 **1.9 个百分点**。在 `seq-mean-token-mean` 目标下，重复计数还会虚增分母 $n_{r,i}$，压低同一行后缀 token 的相对权重。

修正方法很直接：训练管线导出训练行时，会话 $r$ 中的每个唯一生成 token 只在一条训练行内置 `loss_mask=1`。其余行保留前缀以维持因果注意力上下文，但对应位置的掩码必须清零（如第 2 节中的 Miles `min(leaf_id)`、SkyRL `check_rows()` 或 verl `chain_id`）：

$$
\sum_{i=1}^{K_r} m_{r,i,t} = 1 \qquad \Longrightarrow \qquad \sum_{i=1}^{K_r} n_{r,i} = S_r
$$

### 3.2 按会话去重计算组内 advantage

完成跨叶去重后，同一 prompt 分组的 $G$ 条会话会展开为 $N_{\text{rows}} = \sum_{r=1}^G K_r$ 条训练行。如果直接对这 $N_{\text{rows}}$ 行求组内均值与标准差，拆出 $K_r$ 行的会话在统计量中会占据 $K_r$ 份权重：

$$
\hat{\mu}_G^{\text{naive}} = \frac{\sum_{r=1}^G K_r R_r}{\sum_{r=1}^G K_r} = \mu_G + \frac{\operatorname{Cov}_G(K, R)}{\bar{K}}, \qquad \big(\hat{\sigma}_G^{\text{naive}}\big)^2 = \frac{\sum_{r=1}^G K_r (R_r - \hat{\mu}_G^{\text{naive}})^2}{\sum_{r=1}^G K_r}
$$

这里 $G$ 是组内唯一会话数，$R_r$ 是会话 $r$ 的终局 reward，$\mu_G$ 是会话级真实均值，$\bar{K}$ 是平均每条会话展开的行数。失败会话通常需要更多轮试错，触发压缩的次数也更多（ReSum Fig. 2 与 CompactionRL Fig. 3 均有实证）。因此 $\operatorname{Cov}_G(K, R) < 0$，组均值会被系统性拉低。

用一个具体算例验证偏差幅度。设同组 4 条会话的 reward 为 $R = [1, 0, 1, 0]$，展开行数为 $K = [1, 4, 2, 3]$（共 10 行）：

- 按 4 条会话计算（每会话占 1 票）：$\mu_G = 0.50$，$\sigma_G = 0.50$，各会话 advantage 为 $A_r = [+1.00,\ -1.00,\ +1.00,\ -1.00]$。
- 直接按 10 条训练行计算：$\hat{\mu}_G^{\text{naive}} = 0.30$，$\hat{\sigma}_G^{\text{naive}} = \sqrt{0.21} \approx 0.4583$，advantage 偏移为 $[+1.5275,\ -0.6547,\ +1.5275,\ -0.6547]$。

直接按行计算使正样本 advantage 偏高 **53%**（`+53%`），负样本惩罚幅度缩小 **35%**（`-35%`），而且偏移量会随任务难度与压缩频率波动。

修正时，训练器在计算 $\mu_G$、$\sigma_G$ 与 $A_r$ 之前，应先按 `rollout_id`（或 `session_id`）去重到唯一的 $G$ 条会话，并断言同一会话各行的 reward 一致。算出会话级 $A_r$ 之后，再将其广播到该会话的全部 $K_r$ 条训练行。

> [!WARNING] 多段会话开启 `use_kl_in_reward=True` 时的漏算边界
> 当实现采用「仅取会话末行计算 advantage 再广播」（例如 `verl` V1 的 `compute_advantage_for_multi_trajectories`）并开启 `use_kl_in_reward=True` 时，前序压缩段的 KL 惩罚会被遗漏（`verl#8984` 已定位）。多段会话训练建议关闭 reward 侧 KL，改为在 Loss 侧逐 token 计算 KL 惩罚。

### 3.3 Loss 聚合方式与分段加权公式

设一个训练批次包含 $B_{\text{sess}}$ 条唯一会话，展开后共有 $N_{\text{rows}} = \sum_{r=1}^{B_{\text{sess}}} K_r$ 条训练行。将逐 token 损失归约为标量 Loss 时，三种主流聚合口径受拆行的影响完全不同。

#### 1. `seq-mean-token-mean`：按有效 token 占比加权

`seq-mean-token-mean` 要求每条会话获得相等的总权重（$1/B_{\text{sess}}$），且同一会话内每个生成 token 权重相等（$1/S_r$）。如果直接对 $N_{\text{rows}}$ 行取均值，会产生两项偏差。

第一，多段会话的总权重按行数倍增。会话 $r$ 实际拿到的批次份额变成 $K_r / N_{\text{rows}}$，压缩 3 次拆成 4 行的会话会获得单行会话 **4 倍**的梯度份额（原始 ReSum-GRPO §3.3 公式即按总段数 $\sum_g n_g$ 平均）。

第二，短尾分段会放大单个 token 的梯度。沿用上面 $B_{\text{sess}}=4, N_{\text{rows}}=10$ 的批次，假设某条总生成量 $S_r = 3{,}620$ token 的会话在最后一次压缩后只输出了 $n_{r,K_r}=20$ token 的收尾回复。这 20 个收尾 token 的单 token 权重相对正常值被放大为：

$$
\frac{1 / (N_{\text{rows}} \cdot n_{r,K_r})}{1 / (B_{\text{sess}} \cdot S_r)} = \frac{4 \times 3{,}620}{10 \times 20} = 72.4\times
$$

这 20 个收尾 token 产生的梯度会压过前面三千多 token 的推理过程。

修正方法是给第 $(r,i)$ 行乘上有效 token 占比权重 $w_{r,i} = n_{r,i} / S_r$（满足 $\sum_i w_{r,i} = 1$），再除以全批权重和 $W_{\mathcal{B}} = \sum w_{r,i} = B_{\text{sess}}$：

$$
\mathcal{L}_{\text{weighted}}^{\text{SMTM}} = \frac{1}{W_{\mathcal{B}}} \sum_{r=1}^{B_{\text{sess}}} \sum_{i=1}^{K_r} w_{r,i} \left(\frac{1}{n_{r,i}} \sum_{t \in \text{row}(r,i)} \ell_{r,i,t}\right) = \frac{1}{B_{\text{sess}}} \sum_{r=1}^{B_{\text{sess}}} \frac{1}{S_r} \sum_{i=1}^{K_r} \sum_{t \in \text{row}(r,i)} \ell_{r,i,t}
$$

化简后，分子分母中的 $n_{r,i}$ 精确抵消。即使同一会话的 $K_r$ 行被分到不同的 microbatch 或 DP rank，各卡只需本地累加带权损失和权重，全局 All-Reduce 后除以 $B_{\text{sess}}$ 即可还原准确梯度。Miles 与 slime 均通过向 `get_sum_of_sample_mean()` 传入 `rollout_mask_sums`（即 $S_r$），并配合 `dp_schedule` 将同会话行锁在同一优化器步来实现该口径。

会话等权还有一个极短样本边界。如果某条会话因工具报错在仅生成 $S_r = 4$ 个 token 后提前终止，它的单 token 权重是 $1{,}000$ token 正常会话的 **$250\times$**。给分母加入下界钳位 $n_{\min}$ 可以限制这种放大：

$$
w_{r,i}^{\text{clamp}} = \frac{n_{r,i}}{\max(S_r, n_{\min})}
$$

取 $n_{\min}=256$ 时，4-token 异常会话相对 $1{,}000$ token 正常会话的单 token 权重比从 $250\times$ 降到 $1000/256 \approx \mathbf{3.91\times}$。全局分母取 $B_{\text{sess}}$ 时，即使整批都是短样本，单 token 权重仍被限制在 $\frac{1}{B_{\text{sess}} n_{\min}}$ 以内。全局分母改取 $\sum w_{r,i}^{\text{clamp}}$ 时，代码可直接复用标准的加权平均归约器（按 microbatch 累加权重和），且在所有 $S_r \ge n_{\min}$ 时自动退化为 $B_{\text{sess}}$。

下面的参考实现串联了上述三步修正：

```python title="session_grpo_weighted_loss.py"
import torch

def compute_session_grpo_loss(
    logp: torch.Tensor,                      # [N_rows, T]
    old_logp: torch.Tensor,                  # [N_rows, T]
    loss_mask: torch.Tensor,                 # [N_rows, T], float32 in {0, 1}
    row_rollout_ids: list[str],              # 同会话各行共享 rollout_id
    row_group_ids: list[str],                # 同 prompt 组共享 group_id
    row_rewards: list[float],                # 每行持完整会话 reward R_r
    expected_unique_tokens: dict[str, int],  # 前缀树统计的唯一生成 token 数 S_r
    agg_mode: str = "segment-weighted-smtm", # 或 "token-mean"
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    n_min: int = 256,
    eps: float = 1e-6,
) -> torch.Tensor:
    # 1. 校验跨叶去重（Σ_i n_{r,i} == S_r）与同会话 reward 一致
    row_n = loss_mask.sum(dim=-1)
    session_n: dict[str, float] = {}
    session_meta: dict[str, tuple[str, float]] = {}
    for idx, rid in enumerate(row_rollout_ids):
        session_n[rid] = session_n.get(rid, 0.0) + float(row_n[idx].item())
        if rid in session_meta:
            assert session_meta[rid] == (row_group_ids[idx], row_rewards[idx]), "同会话 reward 不一致"
        else:
            session_meta[rid] = (row_group_ids[idx], row_rewards[idx])
    for rid, s_r in session_n.items():
        assert int(round(s_r)) == expected_unique_tokens[rid], f"跨叶去重失败: {rid}"

    # 2. 按 rollout_id 去重算组内 advantage（每会话 1 票），再广播到全部训练行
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

DAPO `token-mean`（`arXiv:2503.14476`）对批次内全部有效 token 直接求平均：

$$
\mathcal{L}_{\text{DAPO}} = \frac{\sum_{r,i,t} \ell_{r,i,t}}{\sum_{r,i} n_{r,i}} = \frac{\sum_{r,t} \ell_{r,t}}{\sum_{r} S_r}
$$

只要前两步的跨叶去重与会话级 advantage 去重正确，任意非重叠拆行都不会改变该目标的数值，也无需维护行级权重。NeMo RL Forest（强制 `global_token_mean`）、MiniMax-M4 CISPO 与 SkyRL 均默认采用这一口径。CompactionRL（`arXiv:2607.05378`）消融显示，关闭 token 级损失后，GLM-4.5-Air 的 SWE-bench Verified 分数从 66.4 降至 60.0，TB 2.0 从 26.2 降至 21.3。该口径的权衡在于会话总梯度正比于 $S_r$。*Balanced Aggregation*（Zeng et al., `arXiv:2605.04077`）指出，当失败轨迹远长于成功轨迹时会出现符号–长度耦合，需要配合压缩次数上限或温和的长度惩罚。

Dr. GRPO `seq-sum-token-const`（`arXiv:2503.20783`）采用 $A_r = R_r - \mu_G$ 与常数分母 $\frac{1}{B_{\text{sess}} \cdot C_{\max}} \sum_{r,i,t} \ell_{r,i,t}$。它同样对非重叠拆行不变，但前提是分母必须使用唯一会话数 $B_{\text{sess}}$。如果错将训练行数 $N_{\text{rows}}$ 代入分母，训练后期压缩次数上升会使有效学习率按 $B_{\text{sess}} / N_{\text{rows}}$ 缩水。

> [!WARNING] 切换开源框架聚合配置时的三处常见误用
> 1. 在 SkyRL 中，`token_mean` 与 `prompt_mean` 对拆行安全，但 `ppo_utils.py` 里的 `sequence_mean` 仍按训练行数 `loss_mask.any(-1).sum()` 归一化。
> 2. 在 verl 中，`token-mean` 安全，但 `agg_loss()` 的 `seq-mean-token-mean` 仍按训练行数计入 `global_batch_size`（`verl#7580` 提案新增行级 `loss_weight`，待合入）。
> 3. 在基于 verl 后端的 rLLM 中，存在与 verl 相同的行为，在 `rllm#999`（`rollout-mean`）合入前应显式指定 `token-mean`。

```mermaid
%% caption: 单条会话拆成 K 行后的 GRPO 去重与加权计算流程
flowchart LR
    IN["单条会话展开<br/>K_r 条训练行<br/>(N_rows = Σ K_r)"] --> D1["① 跨叶去重<br/>共享前缀仅 1 行 mask=1<br/>Σ_i n_{r,i} = S_r<br/>消除 c_t× 重复梯度"]
    D1 --> D2["② 按会话去重算 advantage<br/>按 rollout_id 去重到 G 条<br/>算 μ_G, σ_G 后广播 A_r<br/>消除多票偏移"]
    D2 --> D3{"③ 按会话加权归约"}

    D3 -->|"SMTM 等权"| M1["分段加权 + n_min 钳位<br/>w_{r,i} = n_{r,i} / max(S_r, n_min)<br/>分母取 B_sess 或 Σw"]
    D3 -->|"DAPO 路线"| M2["全局 token-mean<br/>Σ ℓ / Σ S_r<br/>拆行不变"]
    D3 -->|"Dr. GRPO"| M3["固定常数分母<br/>Σ ℓ / (B_sess · C_max)<br/>禁用训练行数 N_rows"]
```

---

## 4. 摘要轮次的掩码选择与前缀树共享计算

解决在线建树与 GRPO 损失归约之后，系统还需要决策两个问题：摘要轮次是否计入梯度（`mask=1` 还是 `mask=0`），以及训练前反向如何避免重复计算共享前缀。

### 4.1 摘要轮次设 `mask=1` 还是 `mask=0`

2025 至 2026 年的上下文压缩 RL 研究分为两类方案：外挂旁路摘要（`mask=0`）与主策略自摘要联合训练（`mask=1`）。

| 方法 | 会议 / arXiv | 轨迹切分与训练机制 | 摘要掩码 | 关键实证 |
| :--- | :--- | :--- | :--- | :--- |
| **ReSum / ReSum-GRPO** | `arXiv:2509.13313` | 外挂 `ReSumTool-30B` 重置为 $(q, s^{(k)})$，切 $K+1$ 段广播会话 $\hat{A}_g$ | **`0`**（外挂） | 免训练较 ReAct +4.5%，1K 样本 RL 再 +8.2%，原 §3.3 未修多段加权 |
| **ACON** | ICML 2026 (`arXiv:2510.00615`) | 自然语言空间免梯度优化压缩准则，蒸馏轻量旁路压缩器 | **`0`**（旁路） | AppWorld / OfficeBench 峰值 token 降 26–54%，适合黑盒 API |
| **MEM1** | ICLR 2026 (`arXiv:2506.15841`) | 合并思考与记忆为 `<IS_t>` 并裁剪旧轮，2D 掩码拼单序列训 PPO / Reinforce++ | **`1`**（端到端） | 推理峰值 token 降 3.7×，训练拼接序列仍随轮次线性增长 |
| **SUPO** | ACL 2026 (`arXiv:2510.06727`) | 触顶阈值 $L$ 时自摘要（最多 $S$ 次），Theorem 3.2 拆精确梯度为 $I+1$ 段之和 | **`1`**（端到端） | 突破采样与训练窗口上限，测试期可扩展摘要次数 |
| **Context-Folding (FoldGRPO)** | `arXiv:2510.11967` | `branch()` / `return()` 隔离子任务并折叠，加超长/越界/失败过程惩罚 | **`1`**（端到端） | 深度研究与 SWE 活跃上下文缩 10×，优于线性摘要 |
| **AgentFold** | `arXiv:2510.24699` | 细粒度浓缩与多步归并两类主动折叠，Qwen3-30B-A3B 纯 **SFT** | N/A（纯 SFT） | 零 RL 达 36.2% BrowseComp / 47.3% BrowseComp-ZH，验证 SFT 冷启动作用 |
| **Tongyi DeepResearch / IterResearch** | `arXiv:2510.24701` / ICLR 2026 (`2511.07327`) | 马尔可夫工作区重构，每步生成报告 $S_t$，配 DAPO 或 EAPO 折扣采样 | **`1`**（端到端） | IterResearch 在 40K 窗口扩至 2,048 轮（6 基准均 +14.5 pp） |
| **Kimi-Researcher** | Moonshot Blog (2025) | `context_manager` + 效率衰减 reward $r\cdot\gamma^{T-i}$ + Turn 级 Partial Rollout | 管理器驱动 | 轮次 `<10` → `>50`，Partial Rollout 采样提速 $\ge 1.5\times$ |
| **FoldAct** | `arXiv:2512.22733` | 拆离摘要与动作损失（幻觉 $-0.2$/保留 $+0.2$）+ 全上下文 KL + 选择性丢段 | **`1`**（分离损失） | 修复朴素联合 RL 第 173 步崩溃，提速 5.19×、显存降 80.7% |
| **InftyThink+** | ICML 2026 (`arXiv:2602.06960`) | 锯齿迭代 CoT + 两阶段 SFT 冷启动 + 轨迹 RL 学摘要时机与内容 | **`1`**（端到端） | DeepSeek-R1-Distill-Qwen-1.5B 在 AIME24 +21%，延迟低于长 CoT |
| **Memex(RL)** | `arXiv:2603.04257` | 可逆索引记忆：`CompressExperience` 存外部 KV，`ReadExperience(index)` 原文取回 | **`1`**（读写同训） | 成功率 24.2% → 85.6%，峰值上下文 16.9K → 9.6K |
| **CompactionRL** | `arXiv:2607.05378` (GLM-5.2) | 基于 slime 单 rollout PPO + 摘要后留 $k=2$ 原子步 + token 损失 + 跨段 GAE | **`1`**（含 `0` 消融） | `mask=1` 较 `0` 高出 +1.5/+7.8 pts（30B）与 +1.9/+4.5 pts（106B） |
| **RECAP** | `arXiv:2611.31258` | 行为失真目标 $D_t(m_t)$（相对全历史自教师 KL），拆摘要 reward + 动作自蒸馏 | **`1`**（自蒸馏） | 32K×4 较终局 GRPO +4.6% BrowseComp-Plus / +4.3% SWE，逼近 128K |
| **SuffiCE** | `arXiv:2611.41420` | 延迟摘要：原上下文先跑 $L=3$ 步后缀 $\sigma$，压缩态重放算 $R_z^{\text{suffice}}$ | **`1`**（兼容 reward） | 免 SFT 冷启动，耗时 +5.7%，三项基准提 +2.6–7.3 pts |

#### 何时使用 `mask=0`

当压缩由独立 Condenser（例如 OpenHands `LLMSummarizingCondenser`、ReSumTool-30B 或 ACON）执行，或者网关需要同时对接 40 个以上异构黑盒 Harness（如 MiniMax-M4 AFlow）时，适合将摘要轮次设为 `mask=0`。该配置把压缩视为环境状态转移，让主模型专注于在压缩态下续写，避免拟合特定 Harness 的摘要 prompt 模板。

该方案的性能上限取决于外挂摘要器的信息保真度。SuffiCE（`arXiv:2611.41420` Table 3）在同一模型与任务上测得：使用冻结外挂摘要器得分为 **75.6**，改为主策略自摘要联合优化升至 **81.5**，进一步加入后缀兼容监督后达到 **85.1**。

#### 何时使用 `mask=1` 与三类稳定性问题

当主模型自行管理上下文时，开启 `mask=1` 能带来直接增益。CompactionRL（`arXiv:2607.05378`，GLM-5.2 750B-A40B）给出了三组对照消融：

- 仅替换摘要器，SWE-bench Verified 得分就波动 **6.5 个百分点**（49.0 → 55.5）。
- 关闭摘要损失（`w/o sum. loss`）后，GLM-4.7-Flash（64K×4）在 SWE-bench Verified 与 Terminal-Bench 2.0 上从 **56.0 / 20.2** 跌至 **54.5 / 12.4**，GLM-4.5-Air（80K×4）从 **66.4 / 26.2** 跌至 **64.5 / 21.7**。训练日志显示，在 `mask=0` 下摘要越训越短，逐步丢失关键信息。
- 去掉跨段 GAE $\widehat{A}_{s,i} = (\gamma\lambda)^{N_{>s}} A_{s,i}^{\text{loc}}$ 后，GLM-4.5-Air 的两项得分回落至 63.0 与 22.5。

直接开启 `mask=1` 需要处理三个稳定性问题。

首先是梯度稀释与分布漂移。FoldAct 指出，摘要 token 通常只占整条轨迹约 10%，同时策略更新会一并改变摘要分布 $p(s_t \mid \pi_\theta) \neq p(s_t \mid \pi_{\theta_{\text{old}}})$ 与后续动作分布。朴素联合 RL 在第 173 步出现训练崩溃，FoldAct 通过分离摘要与动作损失，并加入一致性约束 $\mathrm{KL}(\pi_\theta(\cdot\mid s_t)\,\|\,\pi_\theta(\cdot\mid h_{0:t}))$ 解决该问题。

其次是终局 reward 稀疏导致摘要难以归因。如果早期摘要遗漏了报错行号，50 轮之后单测才失败，仅靠终局 `0/1` reward 很难把责任定位到那次压缩。除了先做 SFT 冷启动（AgentFold、InftyThink+）之外，RECAP 引入相对全历史自教师的 KL 监督，SuffiCE 则用延迟重放 $R_z^{\text{suffice}} = \log \pi_\theta(\sigma \mid H_t') - \log \pi_\theta(\sigma \mid H_t)$ 构造密集信号。

第三是有损摘要会抹去原文细节。对于需要回溯精确代码片段或完整日志的任务，可以采用 Memex(RL) 的可逆索引摘要（`IndexedSummary` 配合 `ReadExperience(index)`），在缩短活跃上下文的同时保留原文取回能力。

### 4.2 信用分配：终局广播与树/步级归因

#### 终局广播

终局广播是 ReSum-GRPO、SUPO、Memex(RL) 以及容器化 SWE/终端 RL 的默认做法。Verifier 在会话结束时给出唯一终局 reward $R_r$，训练器按会话去重算出 $A_r$ 并广播到全部压缩段与子 Agent。它不增加额外 rollout 采样，适配无法低成本做状态快照的有状态环境（例如容器文件系统、外部 API 与数据库），代价是细粒度归因方差较高。

#### 显式分叉估计

当环境支持低成本快照回滚，或属于无状态推理与只读检索任务时，系统可以在中间节点显式分叉，无需训练 Critic 或 PRM 即可构造细粒度 baseline。

- VinePPO（ICML 2025，`arXiv:2410.01679`）在中间状态分叉做蒙特卡洛价值估计，较 PPO 提速最高 3.0×。
- TreeRL（`arXiv:2506.11902`）在高熵 token 位置构建 EPTree，并用子树胜率差构造步级 advantage 信号。
- TreeRPO（`arXiv:2506.05183`）在 $N$ 叉兄弟节点组内计算相对 advantage，并按伯努利方差缩放。
- TreePO（`arXiv:2508.17445`）结合早停与嵌套祖先平均，减少 22%–43% 的 GPU 小时消耗。
- Tree-GRPO（ICLR 2026，`arXiv:2509.21240`）构建 `Thought-Action-Observation` 树，将树内与树间信号相加 $\hat{A}_{\text{tree}} = \hat{A}_{\text{Intra-tree}} + \hat{A}_{\text{Inter-tree}}$，其中树内项等价于带权步级 DPO，树间项防止小树估计坍缩。

#### 零额外采样隐式归因

如果希望避免显式分叉的采样开销，可以利用同组轨迹的自然重合构造步级基线。GiGPO（NeurIPS 2025，`arXiv:2505.10978`）对同组内重合的锚点状态 $\tilde{\mathbf{s}}$ 做哈希分组并计算步级折扣 advantage，计算开销低于 `0.002%`，在 ALFWorld 提升 12%、WebShop 提升 9%，无状态重合时退化为标准 GRPO。TEMPO（`arXiv:2509.18314`）通过 Prefix-to-Tree 将共享前缀折成树，仅在分叉点叠加 $V(s_{t+1}) - V(s_t)$，在非分叉位置与 GRPO 保持一致。

### 4.3 用前缀树共享计算消除 $O(K \cdot L_{\text{prefix}})$ 重复开销

推理引擎已经通过 [SGLang RadixAttention 与 Radix KV Cache](/post/sglang-radix-kv-cache) 将共享前缀的 Prefill 降为一次计算，但第 2 节的九套框架中除 MiniMax-M4 外，训练侧仍主要停留在 **DFS 线性化加 `loss_mask=0` 去重**。

设 $K$ 条分支共享长度为 $L_{\text{prefix}}$ 的前缀，各分支私有后缀长度为 $\{L_b\}$。DFS 线性化通过清零重复前缀的 `loss_mask` 保证了梯度正确，但线性层与 FFN 仍需处理 $O\!\left(K \cdot L_{\text{prefix}} + \sum_b L_b\right)$ 个 token，稠密注意力也会将 $O(L_{\text{prefix}}^2)$ 的前缀自注意力重复算 $K$ 遍。

前缀树打包在数学上没有任何近似。只要为每个节点恢复逻辑深度 `position_ids`，并用树状因果掩码限制每个分支只可见自身祖先，反向传播就会自动将所有下游分支对共享 $K_j, V_j$ 的梯度线性累加：

$$
\frac{\partial \mathcal{L}}{\partial (K_j, V_j)} = \sum_{(i, p) \in \mathcal{C}(j)} \frac{\partial \mathcal{L}_i}{\partial (K^{\text{ind}}, V^{\text{ind}})}
$$

因此，前向输出与参数梯度和线性展开严格等价。线性层 token 数降至 $O\!\left(L_{\text{prefix}} + \sum_b L_b\right)$，注意力复杂度降至 $O\!\left(L_{\text{prefix}}^2 + \sum_b L_b(2L_{\text{prefix}} + L_b)\right)$。当 $L_{\text{prefix}} \gg L_b$ 时，计算量趋近于线性展开的 $1/K$。

![树状轨迹进入 RL 训练的两种计算路线对比：DFS 线性化跨叶去重与前缀树共享打包注意力](./assets/agentic-rl-tree-mask-vs-tree-msa.svg)

下表对比了七套分布式前缀树训练系统的复用机制与实测效果：

| 训练系统 | 会议 / arXiv | 复用机制 | 并行、显存与实测加速 |
| :--- | :--- | :--- | :--- |
| **DPO Prefix Sharing** | `arXiv:2410.20305` | FlexAttention 块稀疏掩码 + `position_ids` 打包 `[prompt, chosen, rejected]` | 限微批单级 prompt 共享，低前缀比慢于 FA3 |
| **Prefix Grouper** | `arXiv:2506.05433` | 扁平 GRPO 两段式 Grouped Attention（前缀自注意 + 后缀拼 `[K_p, K_s]`） | 限单级扁平根前缀（渐近 $O(1/G)$ FLOPs），不支持多级树 |
| **Tree Training** (Kwai) | `arXiv:2511.00413` | 多级前缀树打包 + FA3 树掩码 + `tree-scale` 梯度与 MoE 重数恢复 | Qwen3-30B MoE / 32B Dense **6.2×–6.3×**（Loss 差 `<1%`），TB 2.0 avg@4 **20.9 → 28.8** |
| **AReaL-DTA** | ICML 2026 (`arXiv:2602.00482`) | 动态 DFS 压栈/弹栈 + 分块反向（2048/4096），复用标准稠密 Kernel | 峰值显存 $O(\text{最长路径})$（降 **>50%**），$\tau^2$-bench **8.31×**（端到端 **2.28×**） |
| **PrefixFlow** | `arXiv:2606.01143` | 三阶段调度：A 前缀前向 → B 后缀读缓存 $K/V$ 累加 $gK/gV$ → C 前缀反向 | 打通 **5D 并行**（TP/EP/CP/PP/DP）+ 异步 CPU 卸载（HBM **-59.1%**），最高 **4.395×** |
| **psRL** | `arXiv:2608.25683` | verl + Megatron-LM 动态 KV 缓存与伴随梯度累加，跨更新/ref-logp/old-logp 复用 | 验证至 Qwen3-235B MoE，吞吐最高 **5.2×**（**HARTS** `2608.28158` 扩至混合线性注意力） |
| **Tree-MSA** (MiniMax-M4) | `arXiv:2612.16864` | 16-token KV 块对齐 + 重路径优先 DFS 打包 + 树感知 CP + 位掩码 MSA2 索引器 | 削减 **25–83%** token，192K M3.1 单步 **1.77×**（总 **1.31×**），512K–1M M4 单步 **1.4×–2.5×** |

在大规模集群部署前缀树训练时，还需要处理四项系统约束。

第一是激活显存上限。在百路分支下将整棵树一次打包进单个稀疏矩阵很容易触发 OOM。AReaL-DTA 利用 DFS 压栈与弹栈调度，将峰值激活显存控制在最长单条路径量级，同时沿用标准稠密 Attention Kernel，速度比 FlexAttention 稀疏实现快 1.52×–1.70×。

第二是 MoE 路由重数校正。共享前缀被压缩成单份 token 后，MoE 辅助负载均衡损失必须按各节点对应的下游分支重数加权，才能与线性展开时的路由分布一致。Tree Training（`tree-scale`）与 PrefixFlow 均加入了这一重数校正。

第三是超长上下文打包与树感知上下文并行（CP）。在 512K–1M 窗口下，Tree-MSA 采用重路径优先打包把主干留在主行，将前缀复制率从 **14.2% 降至 4.3%**。它的树感知 CP 按可见祖先扫描面积 $W(C)=\sum_{q\in C}|\mathcal{H}(q)|$ 划分负载，使索引器耗时下降 40%。结合分层跨节点 KV 交换（通信量减少 77%）与预编译位掩码索引器（提速 3.09×），系统在保持逐比特训推对齐的前提下跑通了百万上下文。

第四是开源上游合入状态。社区正在推进 `verl#6689`（MAGI 树注意力）、`verl#8300`（FSDP 共享前缀打包）以及 `NVIDIA-NeMo/RL#4286` 与 `#4537`（Megatron 共享前缀打包行）的主干合入。

---

## 5. 工程接入检查项与选型边界

### 5.1 采集与 Loss 入口检查项

1. 在采集层优先选用第 2 节已验证的前缀森林实现（Miles v2、slime、SkyRL `skycap`、verl Tree 或 NeMo RL Forest），离线落盘格式对齐 Harbor ATIF v2.0 Delta Mode。
2. 在训练器入口添加两条硬断言：每条会话满足 $\sum_i n_{r,i} = S_r$（参考 SkyRL `check_rows()`），且每个 GRPO 分组的统计样本数严格等于唯一会话数 $G$。
3. 损失归约默认采用 DAPO `token-mean`，同时在沙箱侧挂载压缩次数上限钩子（参考 slime `PreCompact`）或温和的长度惩罚。
4. 若任务明确要求会话等权（`seq-mean-token-mean`），使用带钳位的分段权重 $w_{r,i}^{\text{clamp}} = n_{r,i} / \max(S_r, n_{\min})$，并通过 `dp_schedule` 将同会话行锁在同一优化器步内。
5. 使用 Dr. GRPO 时，确认常数分母取唯一会话数 $B_{\text{sess}}$ 而非训练行数 $N_{\text{rows}}$。

### 5.2 摘要掩码与前缀树启用阈值

当压缩由外挂 Condenser 完成，或网关同时混训多套黑盒 Harness 时，先将摘要轮次设为 `mask=0`，并参考 Prime-RL 屏蔽被拒草稿。当训练目标包含模型原生上下文管理时，再切换为 `mask=1`，搭配 SFT 冷启动或 RECAP / SuffiCE 密集监督，同时在监控面板盯紧摘要均值长度与压缩后的动作 KL。

是否引入前缀树共享训练，取决于实测的前缀重复计算占比。先在 actor 前反向 profiling 中统计 `loss_mask=0` 复制前缀消耗的时间比例。该比例低于 15% 时，沿用 DFS 线性化配合 [Sequence Packing 与 Context Parallelism](/post/verl-cp-packing-logp-memory-opt) 维护成本更低。该比例超过 30%（例如高频中段折叠、显式树搜索或 128K 以上长前缀分叉）时，再结合硬件与模型架构引入 AReaL-DTA、Tree Training、PrefixFlow、psRL 或 Tree-MSA。

---

## 参考文献

1. Z. Zhou, A. Qu, Z. Wu, S. Kim, A. Prakash, D. Rus, J. Zhao, B. K. H. Low, P. P. Liang. **[MEM1: Learning to Synergize Memory and Reasoning for Efficient Long-Horizon Agents](https://arxiv.org/abs/2506.15841)**. ICLR 2026 / arXiv:2506.15841, 2025. — 每轮合并思考与记忆为 `<IS_t>`，用 2D 掩码端到端训练记忆 RL。
2. X. Wu, K. Li, Y. Zhao, L. Zhang et al. **[ReSum: Unlocking Long-Horizon Search Intelligence via Context Summarization](https://arxiv.org/abs/2509.13313)**. arXiv:2509.13313, 2025. — 外挂 ReSumTool-30B 分段重置与 ReSum-GRPO，第 3、4 节引用其 `mask=0` 设置与分段加权分析。
3. M. Kang, W.-N. Chen, D. Han, H. A. Inan et al. **[ACON: Optimizing Context Compression for Long-horizon LLM Agents](https://arxiv.org/abs/2510.00615)**. ICML 2026 / arXiv:2510.00615, 2025. — 自然语言空间免梯度优化压缩准则并蒸馏旁路压缩器，代表解耦 `mask=0` 路线。
4. M. Lu, W. Sun, W. Du, Z. Ling, X. Yao, K. Liu, J. Chen. **[Scaling LLM Multi-turn RL with End-to-end Summarization-based Context Management (SUPO)](https://arxiv.org/abs/2510.06727)**. ACL 2026 / arXiv:2510.06727, 2025. — Theorem 3.2 证明多段端到端摘要梯度可拆为单窗口子轨迹梯度之和。
5. W. Sun, M. Lu, Z. Ling, K. Liu, X. Yao, Y. Yang, J. Chen. **[Scaling Long-Horizon LLM Agent via Context-Folding](https://arxiv.org/abs/2510.11967)**. arXiv:2510.11967, 2025. — `branch()` / `return()` 折叠动作与带过程惩罚的 FoldGRPO。
6. R. Ye, Z. Zhang, K. Li et al. **[AgentFold: Long-Horizon Web Agents with Proactive Context Management](https://arxiv.org/abs/2510.24699)**. arXiv:2510.24699, 2025. — 纯 SFT 多尺度主动折叠冷启动基线。
7. Tongyi Lab & G. Chen, Z. Qiao et al. **[Tongyi DeepResearch Technical Report](https://arxiv.org/abs/2510.24701)** & **[IterResearch: Rethinking Long-Horizon Agents with Interaction Scaling](https://arxiv.org/abs/2511.07327)**. arXiv:2510.24701 / ICLR 2026 (arXiv:2511.07327), 2025. — 马尔可夫工作区重构与演进报告 $S_t$，40K 窗口扩至上千轮。
8. Moonshot AI. **[Kimi-Researcher: End-to-End RL Training for Emerging Agentic Capabilities](https://moonshotai.github.io/Kimi-Researcher/)**. Technical Blog, 2025. — 显式 `context_manager` 与 Turn 级 Partial Rollout 实现。
9. J. Shao, Y. Miao, W. Zhang, B. Luo. **[FoldAct: Efficient and Stable Context Folding for Long-Horizon Search Agents](https://arxiv.org/abs/2512.22733)**. arXiv:2512.22733, 2025. — 分析朴素 `mask=1` 梯度稀释与第 173 步崩溃，提出分离损失、全上下文 KL 与选择性丢段。
10. Y. Yan, L. Jiang, J. Jiang et al. **[InftyThink+: Effective and Efficient Infinite-Horizon Reasoning via Reinforcement Learning](https://arxiv.org/abs/2602.06960)**. ICML 2026 / arXiv:2602.06960, 2026. — 两阶段 SFT 冷启动与轨迹级 RL 联合学摘要时机与内容。
11. Z. Wang, H. Chen, J. Wang, W. Wei. **[Memex(RL): Scaling Long-Horizon LLM Agents via Indexed Experience Memory](https://arxiv.org/abs/2603.04257)**. arXiv:2603.04257, 2026. — 可逆索引记忆动作 `CompressExperience` / `ReadExperience(index)`。
12. Y. Li, Z. Hou, Y. Jing, J. Tang, Y. Dong. **[CompactionRL: Reinforcement Learning with Context Compaction for Long-Horizon Agents](https://arxiv.org/abs/2607.05378)**. arXiv:2607.05378, 2026. — GLM-5.2 压缩 RL 实现，给出 `mask=1`/`0`、token 损失与跨段 GAE 系统消融。
13. Y. Jiang, M. Brbic, M. Moor. **[RECAP: Training Long-horizon LLM Agents with Context Compaction](https://arxiv.org/html/2611.31258v1)**. arXiv:2611.31258, 2026. — 压缩态相对全历史自教师行为失真 KL，为端到端压缩提供密集监督。
14. X. Xue, Y. Zhou, S. Tang et al. **[SuffiCE: Densifying Supervision for Context Compaction in Agentic Reinforcement Learning with Suffix-Compatibility Estimation](https://arxiv.org/abs/2611.41420)**. arXiv:2611.41420, 2026. — 延迟摘要与后缀兼容性 reward $R_z^{\text{suffice}}$，免 SFT 冷启动。
15. Qiying Yu, Zheng Zhang, Ruofei Zhu et al. **[DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476)**; Zichen Liu, Changyu Chen, Wenjun Li et al. **[Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO)](https://arxiv.org/abs/2503.20783)**; Zeng et al. **[Balanced Aggregation](https://arxiv.org/abs/2605.04077)**. arXiv, 2025–2026. — 第 3.3 节 `token-mean`、常数分母与符号–长度耦合来源。
16. A. Kazemnejad, M. Aghajohari, E. Portelance et al. **[VinePPO: Refining Credit Assignment in RL Training of LLMs](https://arxiv.org/abs/2410.01679)** (ICML 2025); L. Feng, Z. Xue, T. Liu, B. An. **[GiGPO: Group-in-Group Policy Optimization for LLM Agent Training](https://arxiv.org/abs/2505.10978)** (NeurIPS 2025); Z. Yang et al. **[TreeRPO](https://arxiv.org/abs/2506.05183)**; Z. Hou et al. **[TreeRL](https://arxiv.org/abs/2506.11902)**; Y. Li et al. **[TreePO](https://arxiv.org/abs/2508.17445)**; H. Tran, Z. Yao, H. Yu. **[TEMPO](https://arxiv.org/abs/2509.18314)**; Y. Ji et al. **[Tree-GRPO](https://arxiv.org/abs/2509.21240)** (ICLR 2026). — 第 3.1 节共享前缀过拟合实证与第 4.2 节树级归因方法来源。
17. **[DPO Prefix Sharing](https://arxiv.org/abs/2410.20305)** (2024); Liu et al. **[Prefix Grouper](https://arxiv.org/abs/2506.05433)** (2025); Wang et al. **[Tree Training](https://arxiv.org/abs/2511.00413)** (2025/2026); Zhang et al. **[AReaL-DTA](https://arxiv.org/abs/2602.00482)** (ICML 2026); Li et al. **[PrefixFlow](https://arxiv.org/abs/2606.01143)** (2026); Yu et al. **[psRL](https://arxiv.org/abs/2608.25683)** (2026); **[HARTS](https://arxiv.org/abs/2608.28158)** (2026). — 第 4.3 节前缀共享与树状训练系统数据来源。
18. MiniMax Team & Ma et al. **[MiniMax-M4 / Forge V2.0 Technical Report](https://arxiv.org/abs/2612.11484)** & **[Tree-MSA](https://arxiv.org/html/2612.16864)**. arXiv:2612.11484 / arXiv:2612.16864, 2026. — 第 2 节 AFlow 旁路过滤与第 4.3 节 16-token KV 块对齐、重路径优先打包与树感知 CP 实现。
19. Open-Source RL Frameworks & Standards: **[radixark/miles](https://github.com/radixark/miles)** (Session v2 PRs `#2126`/`#3258`/`#3657`), **[THUDM/slime](https://github.com/THUDM/slime)** (`TrajectoryManager` PRs `#1923`/`#2005`/`#2474`), **[skyrl-project/SkyRL](https://github.com/skyrl-project/SkyRL)** (`skycap` PRs `#2307`/`#2741`), **[verl-project/uni-agent](https://github.com/verl-project/uni-agent)** & **[verl-project/verl](https://github.com/verl-project/verl)** (`#5401`/`#7580`/`#8984`), **[NVIDIA-NeMo/RL](https://github.com/NVIDIA-NeMo/RL)** (Forest `#5068`/`#5127`) & **[NeMo/Gym](https://github.com/NVIDIA-NeMo/Gym)**, **[PrimeIntellect-ai/prime-rl](https://github.com/PrimeIntellect-ai/prime-rl)** & **[verifiers](https://github.com/PrimeIntellect-ai/verifiers)**, **[microsoft/agent-lightning](https://github.com/microsoft/agent-lightning)**, **[rllm-org/rllm](https://github.com/rllm-org/rllm)** (`#997`/`#999`), **[thinking-machines-lab/tinker-cookbook](https://github.com/thinking-machines-lab/tinker-cookbook)**, **[OpenHands/software-agent-sdk](https://github.com/OpenHands/software-agent-sdk)**, **[harbor-framework/harbor](https://github.com/harbor-framework/harbor)** & **[ATIF v1.7 / v2.0](https://github.com/harbor-framework/atif)** (`#1486`/`#4134`). — 第 2 节九套框架与上下游协议一手出处。
