---
title: "Agentic RL 中的轨迹压缩与分叉：在线前缀树、跨叶去重与 GRPO 加权机制"
subtitle: "从长程 Harness 的四类非单调历史变异出发，拆解在线前缀森林、主流开源框架实现、会话级 GRPO 数学防线与前缀树共享训练"
date: "2026-12-16"
updated: "2026-12-16"
category: "post-training"
keywords: ["Agentic RL", "GRPO", "上下文压缩", "verl", "训推一致性"]
summary: "长程 Agent 频繁改写历史上下文，打破了线性轨迹假设。本文拆解在线 TITO 前缀森林、九大开源 RL 框架实现差异、单会话拆多行后的三道 GRPO 数学防线，以及摘要掩码选择与前缀树共享训练的工程权衡。"
featured: false
---

多轮 Agentic RL 从玩具级对话切入真实软件工程与深度研究 Harness 时，最容易被低估的工程断层往往不在奖励函数，而在**轨迹数据结构**。传统多轮训练默认上下文严格单调追加：第 $t+1$ 轮输入总等于第 $t$ 轮输入拼接输出，再挂上一条新观测。一旦接入 Claude Code、Codex、OpenHands 或 Terminus 这类长程 Harness，这一前提很快就会失效。

真实任务动辄持续数十轮工具调用，上下文在中途会被反复改写。窗口触顶时，Agent 会清空旧前缀并写入状态摘要；遇到 800+ token 的编译日志或网页抓取结果，运行时可能原地折叠旧工具输出；超时或格式校验失败会触发同前缀重采样与回滚；主 Agent 还常在同一网关会话里拉起子 Agent 交错发请求。线性轨迹数组根本装不下这种树状与多根历史。若退一步把单条会话粗暴切成 $K$ 行独立样本送进标准 GRPO，又会悄悄触发三道叠加的数学与梯度失真：共享祖先被重复计梯度、多段会话在组内占多张选票、短尾分段拿到数十倍的梯度杠杆放大。

本文围绕「非单调多轮轨迹如何无损进入 RL 训练」分五节展开。第 1 节界定四类非单调上下文变异，并给出在线 TITO 前缀森林与交互式演示台。第 2 节横向对比九大开源 RL 框架与 Harbor ATIF v1.7 → v2.0 协议的源码实现。第 3 节推导单会话拆多行后的三道 GRPO / DAPO / Dr. GRPO 数学防线。第 4 节分析摘要轮次 `mask=1` 与 `mask=0` 的算法权衡、信用分配以及前缀树共享训练系统。第 5 节总结分阶段落地清单与工程判断。

> [!NOTE] 与站内关联文章的分工
> 本站后训练与推理专题已有多篇文章覆盖相邻模块，本文聚焦轨迹建树、会话级数学防线与前缀共享训练，不重复铺陈：
> - [Harbor、Harbor Hub 与 Agentic RL 接入生态](#/post/harbor-agentic-rl-harness-ecosystem) 拆解了容器 Task 契约、分离式 Verifier、TITO 捕获入口与外围接入拓扑。本文承接网关捕获之后的前缀树组织、叶子筛选与损失计算主线。
> - [MiniMax-M4 后训练与 RL 体系拆解](#/post/minimax-m4-rl-mopd-forge) 已完整介绍 M4 的先扩后收范式、MOPD 蒸馏与 Forge V2.0 全局调度。本文仅抽取其 AFlow 侧边摘要分类与 Tree-MSA 前缀树打包训练，与同类系统横向对照。
> - [GRPO 算法机制与工程实现](#/post/grpo-algorithm-mechanics) 已推导基础 GRPO 目标、Schulman $k_3$ KL、非对称裁剪以及 DAPO / Dr. GRPO 概览。本文跳过基础公式，直接切入「单会话拆 $K$ 行」后的统计偏移与聚合变形。
> - [Score Centering](#/post/score-centering-off-policy-rl-gradient) 与 [SGLang RadixAttention 与 Radix KV Cache](#/post/sglang-radix-kv-cache) 分别讨论异步/重分词引起的训推失配（TIM）与推理侧 Radix 前缀共享。本文在分析重分词漂移及训推前缀复用对偶视角时直接引用其结论。

---

## 1. 为什么线性轨迹模型会在长程 Agentic RL 中失效

### 1.1 真实 Harness 触发的四类非单调上下文变异

单调追加假设成立的前提是上下文只增不减。但在长程编码与研究任务里，Agent 运行时把上下文当成一块**可编辑的工作区**，而非只追加日志。观察主流 Harness（Claude Code、Codex、OpenHands Condenser、Terminus 等）发往推理网关的在线请求序列，非单调历史变异可归为四类：

1. **头部摘要重置（Compaction Root Fork）**：上下文逼近模型窗口阈值（如 64K 或 128K）时，Agent 主动调用一轮摘要，或由外挂 Condenser 总结历史。下一轮请求随即被重置为 `[system_prompt, summary, recent_turns]`。重置前后两段对话在 token 层完全失去共享前缀，相当于在轨迹森林里开启了一棵新根。
2. **中段工具折叠与历史编辑（Mid-Tree Child Fork）**：Harness 不清空整段历史，而是保留头部 `[system, user_1, A_1]`。随后，运行时把某次 800+ token 的单测日志或网页正文 `Tool_1` 折叠成几十个 token 的 `Tool_1*`，再继续后续推理。历史在某个既有非叶节点之下发生分叉。
3. **共享前缀探索、回滚与同前缀重采样（Sibling Branching / Retry）**：网络超时重试、结构化输出格式错误触发的同前缀重采样、Harness 主动回滚坏动作，以及算法侧显式树搜索（从高熵位置分叉多路续写），都会在同一父节点下挂出多个兄弟叶子。
4. **主/子 Agent 共用网关的交错委派（Interleaved Sub-Agent Roots）**：主 Agent 通过 `task` / `subagent` 工具拉起子 Agent 做局部检索或代码核查。两者共用同一条会话网关地址，各自持有独立的系统提示与对话根前缀，HTTP 请求在时间轴上相互交错。

如果训练管线仍按「每条会话维护单条 `token_ids` 数组、每轮往后拼接」的方式采集轨迹，遇到第 1 类变异会因前缀失配被迫截断旧历史。遇到第 2、3 类变异无法追踪哪些共享祖先被覆写或回滚。遇到第 4 类变异更会把主、子 Agent 的轮次混在一起，直接破坏因果上下文。

### 1.2 为什么事后重分词行不通：在线 TITO 前缀森林

一条常见捷径是先让 Harness 跑完整个 Episode，再收集末尾的文本 `messages` 列表，离线调用 `apply_chat_template` 重分词（Text-in-Text-out）。这套做法在存在上下文压缩与分叉时会撞上两道硬伤：

- **中间历史不可逆丢失**：一旦发生头部摘要重置或中段折叠，Harness 最终交回的 `messages` 已经抹去了压缩前的推理轮次和原始工具输出。训练器根本看不到策略前半段是如何推导出那份摘要的。
- **重分词漂移（Retokenization Drift）放大训推失配**：哪怕文本看似一致，BPE 跨边界合并差异、工具参数 JSON 键序改动、以及推理阶段剥离 `<think>` 思考块，都会让离线重分词的 `token_ids` 与推理引擎采样时的真实序列错位。这既会击穿推理侧 KV Cache，又会拉大训推对数概率偏差，直接放大 [Score Centering](#/post/score-centering-off-policy-rl-gradient) 剖析的 TIM（Train-Inference Mismatch）失配。

因此，2026 年主流 Agentic RL 框架在采集层普遍收敛到同一套抽象：**在线 TITO（Token-In-Token-Out）追加式前缀森林（Append-Only Prefix Forest）**。网关在每次推理调用返回时即刻锁定精确的 `prompt_token_ids`、`response_token_ids` 与 `rollout_logprobs`，沿会话前缀森林做最长前缀匹配。请求按匹配深度落入线性追加、树中分叉、兄弟分支或新建根节点，且**从不原地删除已录制节点**。在线路由决策流程如下：

```mermaid
%% caption: 在线 TITO 网关面对四类非单调请求的前缀树路由与分叉决策流程
flowchart TD
    REQ["新抵达的多轮请求<br/>(messages + session_id + agent_context)"] --> ROOT["查找首轮冻结 Prompt Block<br/>(匹配已有根节点 PB_k)"]
    ROOT --> MATCH{"沿森林向下执行<br/>最长前缀匹配"}

    MATCH -->|"命中当前叶节点<br/>(增量工具/用户观测)"| APPEND["线性追加 (Linear Append)<br/>挂接 Delta Obs (mask=0)<br/>+ 新生成叶节点 (mask=1)"]
    MATCH -->|"命中非叶祖先节点<br/>(中段工具折叠 / 历史改写)"| MID["树中分叉 (Mid-Tree Child Fork)<br/>在最深匹配祖先下挂载新子分支<br/>保留原分支节点不删改"]
    MATCH -->|"命中父节点且已有兄弟<br/>(重试 / 回滚 / 树搜索)"| SIB["兄弟重采样 (Sibling Branching)<br/>挂载新兄弟叶节点<br/>交由叶子筛选策略裁决去留"]
    MATCH -->|"前缀匹配长度为 0<br/>(头部摘要重置 / 独立子 Agent)"| NEWROOT["新建根节点 (Root Fork)<br/>分配新冻结块 PB_new<br/>在当前会话森林中开启新树"]

    APPEND --> TITO["在线锁定 Exact Token IDs<br/>与采样 Rollout Logprobs (TITO)"]
    MID --> TITO
    SIB --> TITO
    NEWROOT --> TITO

    TITO --> END["Episode 结束：叶子筛选 (Picker)<br/>→ DFS 跨叶去重线性化 或 前缀树打包"]
```

这种设计的工程价值在于解耦了「录全」与「怎么训」。在线网关只需忠实记录每一次调用的精确 token 拓扑。至于同前缀重试该不该丢、摘要轮次该不该计梯度、子 Agent 是否纳入主策略优化，全部推迟到 Episode 结束并拿到终局奖励之后，由可插拔策略统一裁决。

### 1.3 交互演示：从在线建树到跨叶去重与会话加权

下面的交互式演示台还原了四类非单调场景在前缀森林中的在线构建、DFS 线性化提取、跨叶 `loss_mask` 认领，以及终局 GRPO 投票与分段加权过程。建议按四步上手体验：

- 切换顶部 4 个场景，单步推进并点击树节点，查看节点属性与 TITO Prompt 磁带。
- 在「头部摘要重置（Root Fork）」中切换摘要节点 `A_sum` 的 `mask=1` / `mask=0` 开关，观察总有效 token 数 $S_r$ 与两段行权重的即时联动。
- 在「中段工具折叠」与「共享前缀分叉」中跳至终步「样本提取」，点击展开行回看树中路径，核对共享祖先 `A_1` 仅在 Row 1 认领为 `mask=1`，后续分支自动转为 `已认领·0`。
- 在终步数学面板切换 `seq-mean-token-mean 加权` 与 `DAPO token-mean`，拖动长度下界滑块 $n_{\min}$ 观察极短会话的权重钳位效果（窄屏下可点击右上角「展开全屏」切换双栏视图）。

```interactive title="Agentic RL 轨迹压缩与分叉交互演示：在线前缀树构建、跨叶去重与会话加权" height="740"
./assets/agentic-rl-trajectory-tree-lab.html
```

---

## 2. 在线管理：主流开源 RL 框架如何给压缩与分叉建树？

2026 年，面向编码与终端任务的开源 RL 框架几乎都重写了多轮轨迹管理器。横向比对各仓库主线源码，能看出清晰的代际演进：从第一代贪心线性切段，迈向第二代带策略筛选的追加式前缀森林，再到生产级树状共享打包。

### 2.1 九大开源框架与数据协议全景对照

下表汇总九个代表性开源与工业系统的主线状态（基于公开仓库主干代码与技术报告逐项核对）：

| 框架 / 系统 | 在线数据结构 | 头部摘要重置与中段编辑 | 重试 / 回滚与子 Agent 隔离 | 共享祖先去重 vs 前缀树计算 | 摘要轮次默认掩码 | GRPO 多票防线（1 会话 → K 行） | Loss 聚合安全边界 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Miles (Session v2)** (`radixark/miles`) | 追加式森林 (`SessionTree`) | 头部重置建新根；中段改写于最深匹配节点分叉 | 默认 `drop_same_prompt_retries` 丢弃同提示重试；独立根子 Agent 保留 | 筛选后 `min(leaf_id)` 归属，其余置 `loss_mask=0`；无树注意力 | 默认 `mask=1`（可经自定义 picker 过滤） | 已修复：按 `rollout_id` 去重算均值方差并广播 | 已修复：`rollout_mask_sums` 传入 `get_sum_of_sample_mean`，`dp_schedule` 同组同步 |
| **slime** (`THUDM/slime` `TrajectoryManager`) | 按 `sid` 组织的 `MessageNode` 树 | 重置建新根；短于 1024 tok 助手改写原地合并；`PreCompact` 限次钩子 | `DriftKind` 分 `CLEAN`/`REALIGN`/`FORK` 处理漂移；子 Agent 独立成根 | 首次遍历设 `response_trained=True`，后叶置 `loss_mask=0`；无树注意力 | 默认 `mask=1` | 已修复：按 `(group_index, rollout_id)` 去重（持完整 `reward`） | 已修复：步级 `rollout_mask_sums` + `dp_schedule` 同组同步 + 逻辑 rollout 批大小 |
| **SkyRL** (`skycap` `MessageGraph`) | 追加式森林（`_by_delta` + `_by_match` 双索引） | 摘要与编辑均在分歧处分叉或建新根（`bridged=False`） | 相同 `delta_hash` 复用；子 Agent 独立成根且共享 `TrajectoryID` | `all_paths` 仅首条路径计 `loss_mask=1`；`check_rows()` 遇重复直接报错 | `all` 为 `mask=1`；`final` 或自定义规则可排除 | 已修复：`compose` 仅末行标 `is_last_step=True`，切片后广播 | `token_mean` / `prompt_mean` 安全；**慎用 `sequence_mean`**（按物理行计数） |
| **verl / Uni-Agent** (`verl` V1) | Chain 模式（默认）或 Tree 模式（`TreeGatewaySession`） | 压缩触发 Split；最新助手改写支持原地 Rollback | `AgentContext` 解析 `x-claude-code-*` 头严格隔离各子 Agent；并发同请求合并 | Tree 模式按 `chain_id` 把祖先锁入 `prompt_ids`；主线无树注意力（`#6689`/`#8300` 待合入） | 默认 `mask=1`（可由 `trajectory_selection` 筛选） | V1 已修复：按 `{uid}_{session_id}` 末行计算优势（注意 `#8984` reward-KL 边界） | `token-mean` 安全；**`seq-mean-token-mean` 存在物理行膨胀**（`verl#7580` 待合入） |
| **NVIDIA NeMo RL** (Forest 主线 + Gym) | 增量暂存调用森林（`ReplaySummary`, schema v3） | 重置与改写建新根；`#5127` 可屏蔽助手历史篡改 | `returned_history` 剔除被拒重试；`all_captured` 保留分叉；子 Agent 独立成根 | 选中共享祖先仅计一次梯度；`sequence_packing` 保持独立上下文（`#4286` 待合入） | `returned_history` 忽略未引用调用；`all_captured` 全训 | 已修复：`build_logical_owner_batch` 按 `logical_rollout_id` 去重并 `fanout` | **强制 `global_token_mean`**；padding 行标 `ROUTER_EXCLUDED_ROWS` |
| **MiniMax-M4 / Forge V2.0 + AFlow** | KV 块对齐（$B_k=16$）前缀树 + AFlow 网关 | 网关识别压缩调用；重路径优先打包主干 | 树分支保留重试与子 Agent，共享轨迹 ID | **Tree-MSA 真前缀树注意力**：共享前缀前反向仅算 1 次，精确还原逐调用损失 | **旁路过滤（`mask=0`）**：AFlow 网关识别侧边摘要调用并屏蔽梯度 | 会话级 CISPO（专家 RL）与逐 token MOPD 蒸馏 | 组内总 token 归一化（$\frac{1}{\sum \lvert y_i \rvert}$），天然切分不变 |
| **Prime-RL + `verifiers` v1** | 消息图 `Trace.nodes` + 语义 `ParentLink` DAG | 区分已采纳 `compaction` 与悬空 `compaction_attempt` | SDK 顺序重试保留末提交；`subagent_call` 边追踪子图及总 token | `routing.token_layout` 强制共享采样节点仅首分支训练；无树注意力 | **已采纳摘要 `mask=1`，被拒尝试 `mask=0`** | 已修复：1 个 `Trace` = 1 奖励与 1 组内投票 | 支持 token 级或 `loss_aggregation="prompt"`（$1/T_{\text{group}}$） |
| **Agent Lightning v1.0** | 有序代理三元组 → 贪心线性前缀合并 | 前缀失配即截断当前行并新开行 | 交错子 Agent 触发频繁切段，无树拓扑 | 无树结构（每个三元组线性落入单行） | 默认训练全部代理调用（除非前置过滤） | 已修复：`compute_rollout_level_advantage` 按 `rollout_id_list` 去重 | `per_rollout_mean` 按 `rollout_tokens * num_trained_rows` 归约 |
| **rLLM / Tinker Cookbook** | 线性 `Trajectory` → 贪心前缀合并 (`_is_prefix`) | 非前缀延续步骤结束当前段并新开 `Datum` / 行 | 交错子 Agent 打碎前缀（`rllm#997` 尝试按头拆分） | 无树结构（纯线性前缀切段） | 训练 `Trajectory` 内全部步骤 | Tinker 按 `Trajectory` 算优势；rLLM 按 `is_last_step` 算优势 | Tinker 逐 `Datum`；rLLM 在 verl 下 `seq-mean-*` 存在膨胀（`rllm#999` 待合入） |

在训练框架上下游，Harness 侧以 **OpenHands** 的不可变事件流 Condenser 为代表，数据交换层则由 **Harbor ATIF v1.7 → v2.0** 提供跨框架的树状轨迹协议，详见第 2.4 节。

### 2.2 第一代方案：贪心线性前缀合并与失配切段

第一代实现以 **Tinker Cookbook**、**rLLM** 和 **Microsoft Agent Lightning v1.0** 为代表。它们沿时间顺序扫描捕获到的调用记录，只做一件事：检查下一轮的 `prompt_ids` 是否严格以当前累积序列为前缀。

- **Tinker Cookbook**：`tinker_cookbook/rl/data_processing.py` 中的 `trajectory_to_data()` 通过 `_is_prefix()` 判定前缀延续。满足前缀关系的 `(ob, ac)` 转移合并进同一个 `tinker.Datum`，遇到压缩重置等非单调跳变则立即切分出新 `Datum`。
- **rLLM**：`rllm/trainer/verl/transform.py` 的 `_process_trajectory()` 沿用相同的贪心合并思路。一旦真实编码 Harness 出现主/子 Agent 交错调用，线性序列会反复失配切碎。社区已提交 `rllm#997` 尝试按请求头拆流，另提交 `rllm#999` 补齐 `rollout-mean` 聚合修复。
- **Agent Lightning v1.0**：代理层捕获调用三元组后，由 `rollout_adapter.py` 通过 `ids_startswith` 线性拼接。它在算法层补齐了 `rollout_level_advantage.py`（按 `rollout_id_list` 去重投票）与 `per_rollout_loss.py`（按 `rollout_token_counts[rollout_id] * num_trained_rows` 归一化）。不过，其数据结构层仍无显式前缀树。

**工程判断**：贪心线性切段只需几十行代码，面对「单线程对话 + 偶尔整段摘要重置」非常轻便。只要出现中段工具折叠或并发子 Agent 交错，时间顺序就不再等同于因果父子关系，线性扫描会把原本连续的前缀打得支离破碎。

### 2.3 第二代方案：追加式前缀森林与策略化叶子筛选

为了同时接住压缩、中段改写、回滚重试与并发子 Agent，六套主流底座在 2026 年相继收敛到「在线追加建树 + 离线叶子筛选 + 跨叶掩码归属」的架构。它们的源码级差异集中在匹配粒度、重试判定、历史篡改防御与压缩准入四个维度。

#### 1. Miles Session Server v2（`radixark/miles`）

Miles 从 v1 线性会话升级为 v2 追加式森林（PR `#2126` 引入，`#3258` 移除易受交错请求干扰的 `active_leaf` 游标）。在 `miles/rollout/session/v2/tree_trajectory.py` 中，`SessionTree` 同时维护 `roots` 与按创建序排列的 `nodes`，并用 `MAX_NODES` 拦住不断改写历史的异常 Harness。`find_attach_point()` 按 `--session-message-matcher`（默认 `strict`，可选 `loose_tool_call`、`role_content_only` 或自定义函数）向下推进，要求节点完整 `delta_messages` 匹配，同深度并列时取最新 `seq`。

Miles 的叶子筛选器（`picker_hub/`）把「无意义重试」和「有效探索」拆得很清楚：
- 默认筛选器 `drop_same_prompt_retries`（PR `#3657`）调用 `drop_rolled_back_leaves(..., sibling_prompt_must_match=True)`。仅当更新的兄弟节点（含首轮根节点）发出了完全相同的 prompt token 序列（`_same_prompt` 比对 `accumulated_token_ids[:prompt_len]`）时，才丢弃旧重试叶。提示词不同的探索分支与子 Agent 全部保留。
- 严格模式 `drop_rolled_back_leaves` 会剪除同一非空父节点下的全部旧兄弟，但对根节点仍要求提示词一致才覆盖，借此保护独立子 Agent 根。

跨叶去重在 `default_postprocess.py` 中**晚于叶子筛选**执行。系统在保留叶子中计算 `owner_by_node_id[nid] = min(leaf_id)`，防止已被丢弃的叶子抢走共享祖先所有权。非所有者叶子的 `completion_span` 清零 `loss_mask`，随后广播 `trajectory_reward`。训练调度侧由 `miles/utils/dp_schedule.py` 把同 `rollout_id` 的兄弟行锁在同一个优化器步内（目前 v2 仍显式拒绝 `--group-rm`、`--partial-rollout` 与 `--recompute-logprobs-via-prefill`）。

#### 2. slime `TrajectoryManager`（`THUDM/slime`）

slime 的代码演进记录了行业抛弃「启发式分段标签」的典型过程。2026 年 5 月的 PR `#1923` 曾在 `examples/coding_agent_rl/middleware.py` 中把轨迹硬编码拆成 `subagent`、`wipe`（压缩前）和 `final` 三类。该版本靠 `SWE_LIST_TRAJECTORY=1` 把奖励简单除以段数 `reward / K`。三周后，PR `#2005` 在 `slime/agent/trajectory.py` 中将其重写为按 `sid` 组织的统一 `MessageNode` 路由树。新实现取消了硬编码标签与 `reward / K`，改为每行持有完整 `reward`，在批量构建期按 `(group_index, rollout_id)` 去重。

slime 在工程上专门处理了两类真实噪音：
- **短重写原地合并与三态漂移处理**：`MessageNode` 区分模型生成节点（`turn: TurnRecord`）与纯路由节点（`turn=None`）。若 Harness 仅轻微改写了最后一条较短的助手消息（`len(output_ids) < fork_threshold=1024`），`_try_merge_assistant_rewrite()` 将旧叶降级为 `turn=None` 原地续接，减少碎片分支。导出样本时，`_split_chain_into_builders()` 将 token 漂移划为三态：`CLEAN` 为严格匹配。`REALIGN` 表示漂移落在最后一段回复内且低于阈值，用 `loss_mask=0` 覆盖漂移尾段继续同行拼接。`FORK` 说明漂移过大，需关闭当前 `_SampleBuilder` 新起一行。共享祖先由 `asst_node.response_trained` 标记保证首个遍历叶独享梯度。
- **有界压缩钩子（PR `#2474`）**：针对 Agent 可能陷入无限压缩死循环的风险，slime 在 `slime/agent/harness/compaction.py` 提供沙箱侧 `PreCompact` / `PostCompact` 钩子，加锁读写 `compaction.json` 追踪计数。超出预算直接发送停止信号并将样本标为 `Sample.Status.TRUNCATED`，防止长尾会话拖慢异步采样。

#### 3. SkyRL `skycap`（`skyrl-project/SkyRL`）

SkyRL 通过 PR `#2307` 与 `#2741` 将抓包图库 `skycap` 集成至 `skyrl/integration/harbor_skycap/`。核心结构 `MessageGraph`（`skycap/src/skycap/graph.py`）用双索引解耦节点唯一性与历史匹配：
- `_by_delta[(parent, delta_hash)]` 决定物理节点唯一性，模型节点的 `model_delta_hash` 同时纳入采样参数；
- `_by_match[(parent, match_hash)]` 指向同父节点下最新匹配的兄弟，并支持通过 `.alias()` 登记不同 BPE 切分出的等价 token 拼写。

路径提取（`paths.py`）由 `skycap.train_paths` 控制。默认 `all` 为每条根到叶路径生成一行，用 `trained: set[int]` 确保每个模型节点只在首条路径进入 `targets`；`final` 仅取结束时间戳最晚的单条路径（源码注释显式提醒：若侧边摘要器或子 Agent 晚于主线程返回，必须改用自定义规则）。自定义提取器产出的行须通过 `check_rows()` 校验——一旦发现同一模型节点在多行里重复作为训练目标，直接抛出 `ValueError`，把重复梯度拦在训练器门外。

#### 4. verl / Uni-Agent（`verl-project/uni-agent` + `verl` V1）

Uni-Agent 网关同时维护 **Chain** 与 **Tree** 两种会话模式：
- **Chain mode**（`GatewaySession`，默认）：由 `MessageCodec` 封装 verl 的 `ContinuousTokenBuilder` 追加观测增量。遇到压缩或大改写触发 **Split**，新开链并把改写后历史设为掩码提示。若仅最新一条助手回复被改写且启用 `enable_last_assistant_rollback=true`，则原地 **Rollback**。并发到达的完全相同请求由 `coalesce_reserved_exact_requests=true` 合并。
- **Tree mode**（`TreeGatewaySession`，`use_tree_trajectory_manager: true`）：每个 `MessageNode` 在创建时绑定 1-based `chain_id`。在 `finalize()` 执行 `_linearize_path()` 时，系统定位首个归属当前 `leaf.chain_id` 的节点作为 `chain_start`，把此前属于旧链的祖先节点整体划入该行的初始 `prompt_ids`（天然 `response_mask=0`）。把归属权在建树期锁进 `chain_id` 后，即便后续经过 `trajectory_selection`（`all` / `longest` / 自定义 `select_fn`）筛选或重排，掩码所有权也不会漂移。
- **强隔离多 Agent 上下文**：`AgentContext` 解析 `x-claude-code-session-id`、`x-claude-code-agent-id` 与 `x-claude-code-parent-agent-id`，把链匹配、回滚与并发合并严格隔离到单个 Agent。若请求头超 512 字符或格式非法直接返回 HTTP 400，且绝不隐式猜测父 ID。遇到不透明远程压缩端点同样返回 HTTP 400，保证 TITO 可审计。

#### 5. NVIDIA NeMo RL Forest（`NVIDIA-NeMo/RL` + `NeMo-Gym`）

NVIDIA 已将 Forest 训练栈合入主干（`RL#5068` 与 `RL#5127`，配 `Gym#4128` 增量暂存捕获底座 `ReplaySummary` + `vllm_worker` TQ staging, schema v3）。它对数据洁癖与 MoE 集群安全卡得很严：
- **历史改写熔断**：`RL#5127` 新增 `token_capture.forest.invalidate_rewritten_history: true`。一旦某条 rollout 后续调用篡改了既有助手回复，整条 rollout 被直接置零屏蔽；子 Agent 首轮请求不含既有助手历史，因此可以安全放行。
- **父闭包硬约束与行数封顶**：`selection_policy` 支持 `returned_history`（默认，仅训练最终返回历史引用的调用）、`all_captured`（保留 `A→B` 与 `A→C` 等分叉重试）或自定义策略。框架同时强制校验**父闭包**——选中子节点却漏选父节点会触发 `selection_not_closed` 屏蔽整条 rollout。另配 `max_rows_per_rollout` 与 `mask_uncontinued_roots` 抑制长尾。
- **MoE 安全的填充与逻辑错误门控**：为了对齐微批大小由 `pad_forest_step_rows` 补入的空行不仅标为无主、`sample_mask=0`，还显式写入 `ROUTER_EXCLUDED_ROWS`，避免空行污染 MoE 路由统计。训推误差阈值 `seq_logprob_error_threshold` 也按逻辑 rollout 的全部唯一生成 token 聚合判定（`owner_failure_scope: owner`）。

#### 6. Prime-RL + `verifiers` v1（`PrimeIntellect-ai`）

Prime-RL 与 `verifiers` v1 将前缀森林进一步拓展为带语义边类型的消息 DAG（`verifiers/v1/graph.py`、`trace.py`）。节点间通过 `ParentLink` 标注显式语义：`subagent_call`、`continuation`、`compaction_attempt`、`compaction` 与 `format_violation`。

这套语义图带来了一条精细的压缩准入规则（`Trace.branches`）：Harness 发起压缩会产生悬空的 `compaction_attempt` 叶子。只有当后续主流程节点通过 `ParentLink(type="compaction")` 正式采纳了该摘要，或者该次尝试触发 `format_violation` 需要负反馈纠正时，它才标记为 `trainable=True`。被规则检查拒收的草稿摘要继续留在图中供审计，但标为 `trainable=False`。共享祖先由 `routing.token_layout` 保证仅首分支训练，`grpo.py` 还会合并统计主/子 Agent 的唯一生成 token（`length_penalty_tokens`），防止模型靠把工作外包给子 Agent 来绕过长度惩罚。

### 2.4 上下游契约：OpenHands Condenser 与 Harbor ATIF v1.7 → v2.0

在训练框架上游，**OpenHands SDK**（`openhands/sdk/context/condenser/`）展示了 Harness 侧的可审计压缩范式。`LLMSummarizingCondenser` 不原地覆写事件流，而是由独立摘要模型发出不可变的 `Condensation` / `CondensationSummaryEvent`。它固定保留索引 0 的 `SystemPromptEvent`，再动态投影出压缩视图 `View`。其本地 SQLite WAL 日志同时记录 `fork` 引用及带 `child_operation` 与 `data.conversation_id` 的内联子 Agent 事件。

在跨框架数据交换层，**Harbor ATIF（Agent Trajectory Interchange Format）** 在 2026 年完成了两次关键迭代：
- **ATIF v1.7**（`harbor#1486`，2026 年 4 月由 NVIDIA 贡献）：早期 v1.4 仅用 `continued_trajectory_ref` 表达线性续写。v1.7 在同一 PR 中补齐了 `subagent_trajectories` / `trajectory_id`，并引入 `is_copied_context` 标注跨压缩边界复制的步骤（防止 SFT 重复拟合拷贝步）。同期新增的 `step.extra.context_management` 还区分了 `compaction` / `pruning` / `injection` 与 `replace` / `append` / `truncate` 边界。
- **ATIF v2.0**（RFC 0004 `harbor#4134`，2026 年 12 月合入并发布 `atif 2.0.0rc1`）：放弃深层嵌套数组，转向双模 NDJSON（事件流 `.atif-e.jsonl` 与汇总轨迹 `.atif.jsonl` / `.atif.tar.zst`）。同一会话的压缩段、重试分支与子 Agent 均平铺为兄弟 `trajectory` 行。各行通过 `parent_trajectory_id` 与 `parent_reason`（`subagent`、`fork`、`rewind`、`retry`、`candidate`、`compaction`、`continuation`、`other`）描述森林拓扑。协议同时提供 **Delta Mode**（`parent_steps_excluded: true` + `first_step_id`，天然去重）与 **Self-Contained Mode**（`original_trajectory_id`）。压缩元信息也升级为顶层 `Step.compaction: CompactionInfo`（含 `trigger`、`boundary`、`step_id_start/end`、`summary`、`tokens_before/after` 与 `compaction_trajectory_id`）。

---

## 3. 训练期三大数学与梯度陷阱：去重、组内投票与会话加权

把非单调历史放进前缀森林并展开为物理训练行后，更隐蔽的故障会出现在损失函数里。先统一记号：设同一 Prompt 分组包含 $G$ 条逻辑 Rollout 会话 $r \in \{1,\dots,G\}$，每条会话获得唯一标量终局奖励 $R_r$。经压缩、重分词切段或分支展开后，会话 $r$ 生成 $K_r \ge 1$ 条物理训练行 $i \in \{1,\dots,K_r\}$：

- $m_{r,i,t} \in \{0,1\}$：第 $(r,i)$ 行第 $t$ 个位置的训练掩码（`loss_mask`）；
- $n_{r,i} = \sum_t m_{r,i,t}$：该物理行的有效可训练 token 数；
- $S_r = \sum_{i=1}^{K_r} n_{r,i}$：会话 $r$ 的总唯一可训练 token 数；
- $\ell_{r,i,t}$：逐 token RL 代理损失（如裁剪后的策略损失叠加可选 KL 项，基础定义见 [GRPO 算法机制与工程实现](#/post/grpo-algorithm-mechanics)）；
- $N_{\text{rows}} = \sum_{r=1}^G K_r$：该分组展开后的物理行总数。

如果直接把这 $N_{\text{rows}}$ 条物理行送进标准单链 GRPO 循环，会接连撞上三道数学陷阱。

### 3.1 陷阱一：共享祖先 Token 重复计梯度与跨叶守恒不变量

在中段工具折叠或同前缀分支场景下，如果 DFS 展开每条根到叶路径时都把沿途助手回复标为 `loss_mask=1`，某个公共祖先上的生成 token $t$ 就会在 $c_t \ge 1$ 条物理行中重复参与反向传播。

在 token 累加型目标（DAPO、Dr. GRPO、PPO）下，单条会话的总梯度变为：

$$
\sum_{i=1}^{K_r} \sum_{t} m_{r,i,t}\,\nabla_\theta \ell_{r,i,t} = \sum_{t \in \text{session } r} c_t\,\nabla_\theta \ell_{r,t}
$$

越靠近根节点的早期轮次，重叠倍数 $c_t$ 越大（最高达 $K_r\times$）。梯度向早期轮次严重倾斜，策略会迅速对共享前缀过拟合。TreeRL（`arXiv:2506.11902` Table 3）给出了直接消融证据：取消共享非叶节点的降权系数 $|L(s_n)|^{-1/2}$ 后，平均准确率直接下降 **1.9 个百分点**。在 `seq-mean-token-mean` 下情况更糟：共享祖先不仅叠加了 $\sum_{i: m_{r,i,t}=1} \frac{1}{n_{r,i}}$ 的多份权重，还把会话名义有效 token 总数虚增为 $S_r + \sum_t (c_t - 1) > S_r$，顺带扭曲同行其余 token 的分母。

**防线 ①（跨叶 Token 守恒不变量）**：会话 $r$ 中每个由模型唯一生成的 token $t$，在全部保留展开行上必须满足严格守恒：

$$
\sum_{i=1}^{K_r} m_{r,i,t} = 1 \qquad \Longrightarrow \qquad \sum_{i=1}^{K_r} \sum_{t} m_{r,i,t} = \sum_{i=1}^{K_r} n_{r,i} = S_r
$$

在线性化训练器中，共享祖先的 `loss_mask=1` 只能归属唯一一条规范叶。例如 Miles 取筛选后的 `min(leaf_id)`，slime 用 `response_trained` 标记，SkyRL 靠 `trained` 集合配 `check_rows()` 报错，verl Tree mode 则按 `chain_id` 将祖先划入 `prompt_ids`。其余路径保留祖先 token 以维持因果条件概率，但将其掩码清零。

### 3.2 陷阱二：GRPO 组内多票偏移（Multi-Vote Bias）

修好跨叶掩码后，若直接拿 $N_{\text{rows}}$ 条物理行调用标准 GRPO 的组内归一化，会话 $r$ 会在组均值和方差中占到 $K_r$ 张选票：

$$
\hat{\mu}_G^{\text{naive}} = \frac{\sum_{r=1}^G K_r R_r}{\sum_{r=1}^G K_r} = \mu_G + \frac{\operatorname{Cov}_G(K, R)}{\bar{K}}, \qquad \big(\hat{\sigma}_G^{\text{naive}}\big)^2 = \frac{\sum_{r=1}^G K_r (R_r - \hat{\mu}_G^{\text{naive}})^2}{\sum_{r=1}^G K_r}
$$

其中 $\mu_G = \frac{1}{G}\sum_{r=1}^G R_r$ 为真实会话均值，$\bar{K} = \frac{1}{G}\sum_{r=1}^G K_r$ 为平均拆出物理行数。偏移方向完全由 $K_r$ 与 $R_r$ 的组内协方差 $\operatorname{Cov}_G(K, R)$ 决定。

在长程编码与研究任务中，陷入试错循环的失败会话往往轮次更多，触发上下文压缩与重试的频率远高于一次通过的会话（ReSum Fig. 2 与 CompactionRL Fig. 3 均印证了这一点）。因此 $\operatorname{Cov}_G(K, R) < 0$ 是常态，$\hat{\mu}_G^{\text{naive}}$ 会被系统性拉低。

用一个具体数值就能看清畸变幅度。设同组有 $G=4$ 条会话，终局奖励 $R = [1, 0, 1, 0]$，各会话拆出的物理行数 $K = [1, 4, 2, 3]$（总物理行 $N_{\text{rows}} = 10$）：

- **真实会话级 GRPO**（每会话 1 票）：$\mu_G = 0.50$，$\sigma_G = 0.50$，真实优势 $A_r = [+1.00,\ -1.00,\ +1.00,\ -1.00]$。
- **朴素行级 GRPO**（按 10 行直接计算）：先得出 $\hat{\mu}_G^{\text{naive}} = 3 / 10 = 0.30$ 与 $\hat{\sigma}_G^{\text{naive}} = \sqrt{0.21} \approx 0.4583$。据此算出的优势变为 $A_r^{\text{naive}} \approx [+1.5275,\ -0.6547,\ +1.5275,\ -0.6547]$。

正样本优势凭空膨胀 **+53%**，负样本惩罚缩水 **-35%**。更隐蔽的是，这一偏移随任务难度和压缩频次动态漂移，仅靠常规 Loss 曲线很难察觉。

**防线 ②（按逻辑会话去重投票）**：计算 $\mu_G$、$\sigma_G$ 和 $A_r$ 之前，必须按 `rollout_id` / `session_id` 去重到唯一的 $G$ 条逻辑会话（同时断言同一会话下所有物理行的终局奖励相等），算出 $A_r$ 后再广播到该会话的全部 $K_r$ 行。

> [!WARNING] 多段轨迹下 `use_kl_in_reward` 的边界
> 在「切片末行计算优势再广播」的实现里（如 `verl` V1 的 `compute_advantage_for_multi_trajectories`），若开启奖励侧 KL（`use_kl_in_reward=True`），仅取末行会漏计前序压缩分段的 KL 惩罚（`verl#8984` 已定位该边界）。多段压缩训练建议沿用标准 GRPO / DAPO 做法，把 KL 正则留在 Loss 侧逐 token 结算。

### 3.3 陷阱三：Loss 聚合畸变与三类归约模式的数学对照

假设防线 ① 与防线 ② 均已就位，现在考察一个包含 $B_{\text{sess}}$ 条唯一会话、共 $N_{\text{rows}} = \sum_{r=1}^{B_{\text{sess}}} K_r$ 条物理行的训练批次 $\mathcal{B}$。在最后一步把逐 token 损失归约为标量 Loss 时，三种主流聚合模式的行为迥异。

#### 1. `seq-mean-token-mean` 的双重畸变与分段加权定理

原始 GRPO 的 `seq-mean-token-mean` 语义要求每条**逻辑会话**等权（$1/B_{\text{sess}}$），且同一会话内每个有效生成 token 等权（$1/S_r$）：

$$
\mathcal{L}_{\text{session}}^{\text{SMTM}} = \frac{1}{B_{\text{sess}}} \sum_{r=1}^{B_{\text{sess}}} \frac{1}{S_r} \sum_{i=1}^{K_r} \sum_{t \in \text{row}(r,i)} \ell_{r,i,t}
$$

如果直接对 $N_{\text{rows}}$ 条物理行套用朴素 `seq-mean-token-mean`：

$$
\mathcal{L}_{\text{naive}}^{\text{SMTM}} = \frac{1}{N_{\text{rows}}} \sum_{r=1}^{B_{\text{sess}}} \sum_{i=1}^{K_r} \frac{1}{n_{r,i}} \sum_{t \in \text{row}(r,i)} \ell_{r,i,t} \neq \mathcal{L}_{\text{session}}^{\text{SMTM}}
$$

这一替换同时引发两类畸变：
- **（3a）会话级权重膨大 $K_r$ 倍**：会话 $r$ 在批次里的总权重从 $1/B_{\text{sess}}$ 变成 $K_r / N_{\text{rows}}$。压缩 3 次拆出 4 段的会话，梯度预算变成未压缩会话的 **4 倍**（ReSum-GRPO 原始 §3.3 公式即隐含按总段数 $\sum_g n_g$ 等权平均的偏差）。
- **（3b）短尾分段杠杆爆炸**：行 $(r,i)$ 的单 token 权重从 $\frac{1}{B_{\text{sess}} S_r}$ 变成 $\frac{1}{N_{\text{rows}} n_{r,i}}$。沿用前文 $B_{\text{sess}}=4, N_{\text{rows}}=10$ 的批次，若一条总生成量 $S_r = 3{,}620$ token 的会话在末次压缩后仅吐出 $n_{r,K_r}=20$ token 的收尾答复，这 20 个收尾 token 拿到的单 token 梯度杠杆高达真实份额的：

$$
\frac{1 / (N_{\text{rows}} \cdot n_{r,K_r})}{1 / (B_{\text{sess}} \cdot S_r)} = \frac{4 \times 3{,}620}{10 \times 20} = 72.4\times
$$

短短一句收尾的措辞波动，其梯度幅度就足以淹没前面三千多 token 的整段推理。

在线性化物理行上**精确还原**会话级 `seq-mean-token-mean` 并不复杂。给第 $(r,i)$ 行赋予分段权重 $w_{r,i} = \frac{n_{r,i}}{S_r}$（满足 $\sum_{i=1}^{K_r} w_{r,i} = 1$）。随后按全局 All-Reduce 后的有效会话质量 $W_{\mathcal{B}} = \sum_{(r,i)\in\mathcal{B}} w_{r,i}$ 归约：

$$
\mathcal{L}_{\text{weighted}}^{\text{SMTM}} = \frac{1}{W_{\mathcal{B}}} \sum_{r=1}^{B_{\text{sess}}} \sum_{i=1}^{K_r} w_{r,i} \left(\frac{1}{n_{r,i}} \sum_{t \in \text{row}(r,i)} \ell_{r,i,t}\right) = \frac{1}{B_{\text{sess}}} \sum_{r=1}^{B_{\text{sess}}} \frac{1}{S_r} \sum_{i=1}^{K_r} \sum_{t \in \text{row}(r,i)} \ell_{r,i,t} = \mathcal{L}_{\text{session}}^{\text{SMTM}}
$$

分子分母的 $n_{r,i}$ 精确抵消。这一形式还有一项突出的分布式收益：即便同一条会话的 $K_r$ 个分段被打散到不同的 microbatch 或 DP rank，每卡只需按 $w_{r,i}$ 累加局部损失与权重，最终全局除以 $\sum w_{r,i} = B_{\text{sess}}$ 即可精确还原单卡整会话梯度。Miles 与 slime 正是通过把 `rollout_mask_sums`（即 $S_r$）传给 `get_sum_of_sample_mean()` 实现这一等价，并用 `dp_schedule` 确保同会话分段落在同一个优化器更新步内。

**长度下界钳位（$n_{\min}$ Clamp）**：即便精确还原了 $\mathcal{L}_{\text{session}}^{\text{SMTM}}$，会话等权仍有一个极端边界。如果某条会话因工具格式崩溃仅生成 $S_r = 4$ 个 token 就终止，它的单 token 梯度杠杆会是一条 $1{,}000$ token 正常会话的 **$250\times$**。工程上通常对分母施加长度下界 $n_{\min}$：

$$
w_{r,i}^{\text{clamp}} = \frac{n_{r,i}}{\max(S_r, n_{\min})}
$$

此时会话 $r$ 的总质量平滑衰减为 $\min\big(1, S_r / n_{\min}\big) \le 1$。设 $n_{\min}=256$ 时，前述 4-token 崩溃样本相对 $1{,}000$ token 样本的相对单 token 杠杆从 $250\times$ 压低至 $1000/256 \approx \mathbf{3.91\times}$。实现时全局分母 $D_{\mathcal{B}}$ 有两种取法：
- 取逻辑会话数 $D_{\mathcal{B}} = B_{\text{sess}}$：即便整批恰好全是极短失败样本，仍能保住单 token 权重的绝对上界 $\frac{1}{B_{\text{sess}} n_{\min}}$。
- 取有效权重和 $D_{\mathcal{B}} = \sum_{(r,i)\in\mathcal{B}} w_{r,i}^{\text{clamp}}$：保持跨 microbatch 切分不变性，且在常规长会话（$S_r \ge n_{\min}$）下与 $B_{\text{sess}}$ 完全重合。

下面给出一段自包含的参考实现，将跨叶守恒断言、逻辑会话 GRPO 优势广播与带 $n_{\min}$ 钳位的分段加权归约串联在一起：

```python title="session_grpo_weighted_loss.py"
import torch

def compute_session_grpo_loss(
    logp: torch.Tensor,                      # [N_rows, T], 当前策略对数概率
    old_logp: torch.Tensor,                  # [N_rows, T], 采样策略对数概率
    loss_mask: torch.Tensor,                 # [N_rows, T], float32 in {0, 1}
    row_rollout_ids: list[str],              # 长度 N_rows，同会话分段共享 rollout_id
    row_group_ids: list[str],                # 长度 N_rows，同 Prompt 分组共享 group_id
    row_rewards: list[float],                # 长度 N_rows，每行携带完整会话奖励 R_r
    expected_unique_tokens: dict[str, int],  # 前缀树统计的唯一生成 token 数 S_r
    agg_mode: str = "segment-weighted-smtm", # 或 "token-mean"
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    n_min: int = 256,
    eps: float = 1e-6,
) -> torch.Tensor:
    # 防线 ①：校验跨叶 Token 守恒（Σ_i n_{r,i} == S_r）与同会话元数据一致性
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
        assert int(round(s_r)) == expected_unique_tokens[rid], f"跨叶守恒失败: {rid}"

    # 防线 ②：按唯一 rollout_id 算组内 GRPO 优势（每会话 1 票），再广播至物理行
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

    # 逐 token 裁剪代理损失（简化省略可选 KL 项）
    ratio = torch.exp(logp.float() - old_logp.float())
    clipped = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high)
    per_token_loss = -torch.minimum(ratio * adv, clipped * adv)
    row_loss_sum = (per_token_loss * loss_mask).sum(dim=-1)  # [N_rows]

    # 防线 ③：聚合归一化（DAPO token-mean vs 带 n_min 钳位的分段加权 SMTM）
    if agg_mode == "token-mean":
        return row_loss_sum.sum() / row_n.sum().clamp_min(1.0)

    # w_{r,i} * (row_loss_sum / n_{r,i}) == row_loss_sum / max(S_r, n_min)，天然避免空行除零
    s_r_vec = torch.tensor([session_n[rid] for rid in row_rollout_ids], device=logp.device)
    weighted_sum = (row_loss_sum / torch.clamp(s_r_vec, min=float(n_min))).sum()
    return weighted_sum / float(len(session_meta))
```

#### 2. DAPO `token-mean` 与 Dr. GRPO `seq-sum-token-const`

横向对照另外两种主流归约口径，分段不变性的差异一目了然：

- **DAPO `token-mean`（`arXiv:2503.14476`）**：

$$
\mathcal{L}_{\text{DAPO}} = \frac{\sum_{r,i,t} \ell_{r,i,t}}{\sum_{r,i} n_{r,i}} = \frac{\sum_{r,t} \ell_{r,t}}{\sum_{r} S_r}
$$

只要守住防线 ① 和防线 ②，$\mathcal{L}_{\text{DAPO}}$ 对任意非重叠分段**天然严格不变**，无需维护行级权重。这也是 NeMo RL Forest（强制 `global_token_mean`）、MiniMax-M4 CISPO 与 SkyRL 优先选用 `token-mean` 的直接原因。CompactionRL（`arXiv:2607.05378`）的消融同样印证了这一点：去掉 token-level loss 后，GLM-4.5-Air 的 SWE-bench Verified 从 66.4 跌至 60.0，TB 2.0 从 26.2 跌至 21.3。需要留意的权衡在于：单条会话的总梯度与 $S_r$ 成正比。如 *Balanced Aggregation*（Zeng et al., `arXiv:2605.04077`）所分析，当反复压缩的失败轨迹远长于简洁成功轨迹时，纯 `token-mean` 会引入符号–长度耦合，需配合压缩上限钩子或温和长度约束。

- **Dr. GRPO `seq-sum-token-const`（`arXiv:2503.20783`）**：采用去标准差优势 $A_r = R_r - \mu_G$ 与常数分母 $\frac{1}{B_{\text{sess}} \cdot C_{\max}} \sum_{r,i,t} \ell_{r,i,t}$。它同样满足分段不变性，**但分母必须取逻辑会话数 $B_{\text{sess}}$**。若沿用单链代码误代物理行数 $N_{\text{rows}} \cdot C_{\max}$，训练中后期一旦压缩增多、$K_r$ 走高，有效学习率会被悄悄压成原来的 $B_{\text{sess}} / N_{\text{rows}}$。

> [!WARNING] 主流框架配置切换时的三处静默踩坑点
> 核查当前开源仓库主干代码，以下三类配置组合会直接触发 3a/3b 畸变，线上切换前务必确认：
> 1. **SkyRL**：`skycap` 多路径配 `token_mean` / `prompt_mean` 安全，但 `ppo_utils.py` 的 `sequence_mean` 仍按物理训练行数 `loss_mask.any(-1).sum()` 归约。
> 2. **verl**：`token-mean` 安全，但 `agg_loss()` 的 `seq-mean-token-mean` 仍按物理行计入 `global_batch_size`（社区已在 open PR `verl#7580` 提案新增行级 `loss_weight`）。
> 3. **rLLM（verl 后端）**：同样受 `seq-mean-*` 物理行膨胀影响，在 `rllm#999`（引入 `rollout-mean`）合入前应显式指定 `token-mean`。

串联三道防线，一条非单调会话从树叶走向参数更新的完整数学管线如下：

```mermaid
%% caption: 单 Session 拆分为 K 条训练样本后的三道 GRPO 数学防线
flowchart LR
    IN["单 Session 展开<br/>K_r 条物理训练行<br/>(总行数 N_rows = Σ K_r)"] --> D1["防线 ① 跨叶 Token 守恒<br/>共享祖先仅 1 条叶 mask=1<br/>Σ_i n_{r,i} = S_r<br/>消除祖先 c_t 倍重复梯度"]
    D1 --> D2["防线 ② 逻辑会话投票<br/>按 rollout_id 去重到 G 条<br/>计算 μ_G, σ_G 后广播 A_r<br/>消除 Cov(K,R) 多票偏移"]
    D2 --> D3{"防线 ③ Loss 聚合对齐"}

    D3 -->|"SMTM 等权"| M1["分段加权 + n_min 钳位<br/>w_{r,i} = n_{r,i} / max(S_r, n_min)<br/>分母取 B_sess 或 Σw"]
    D3 -->|"DAPO 路线"| M2["全局 token-mean<br/>Σ ℓ / Σ S_r<br/>天然分段不变"]
    D3 -->|"Dr. GRPO"| M3["固定常数分母<br/>Σ ℓ / (B_sess · C_max)<br/>禁用物理行数 N_rows"]
```

---

## 4. 算法与计算双线演进：摘要该不该训？共享前缀能不能只算一次？

搭稳在线前缀森林和三道数学防线之后，团队很快会遇到两个更深层的问题：算法侧，**触发压缩的那一轮摘要 token 到底该设 `mask=1` 还是 `mask=0`**？计算侧，**既然多条分支共享上万个前缀 token，训练时能不能像推理侧 RadixAttention 一样只算一次**？

### 4.1 摘要轮次到底设 `mask=1` 还是 `mask=0`？

2025 至 2026 年间，上下文压缩与折叠 RL 论文密集出现。核心分歧聚焦在「主策略是否端到端接管摘要生成」以及「如何防止联合训练崩溃」两条主线上：

| 方法 | 会议 / arXiv | 轨迹切分与训练机制 | 摘要轮次掩码 | 关键实证与工程结论 |
| :--- | :--- | :--- | :--- | :--- |
| **ReSum / ReSum-GRPO** | `arXiv:2509.13313` | 外挂 `ReSumTool-30B` 重置上下文为 $(q, s^{(k)})$；切为 $K+1$ 段广播会话级 $\hat{A}_g$ | **`mask=0`**（外挂旁路） | 免训练即较 ReAct 提 +4.5%，1K 样本 ReSum-GRPO 再提 +8.2%；原始 §3.3 公式未修正多段加权 |
| **ACON** | ICML 2026 (`arXiv:2510.00615`) | 在自然语言空间免梯度优化压缩准则，蒸馏给轻量旁路压缩器 | **`mask=0`**（解耦旁路） | AppWorld / OfficeBench 峰值 token 降 26–54%；适合无法更新主模型参数的 API 代理 |
| **MEM1** | ICLR 2026 (`arXiv:2506.15841`) | 每轮更新合并思考与记忆的 `<IS_t>` 并裁剪旧轮；2D 掩码拼成单序列训 PPO / Reinforce++ | **`mask=1`**（端到端） | 推理期峰值 token 降 3.7×；训练期拼接序列仍随轮次线性膨胀 |
| **SUPO** | ACL 2026 (`arXiv:2510.06727`) | 触顶阈值 $L$ 时策略自摘要（最多 $S$ 次）；Theorem 3.2 将精确梯度拆为 $I+1$ 段单窗口子轨迹之和 | **`mask=1`**（端到端） | 同时打破采样期与训练期固定窗口上限，测试期可扩展超出训练次数的摘要轮数 |
| **Context-Folding (FoldGRPO)** | `arXiv:2510.11967` | 通过 `branch()` / `return()` 隔离并折叠子任务，叠加超长、越界与失败过程惩罚 | **`mask=1`**（端到端） | 深度研究与 SWE 活跃上下文缩小 10×，优于纯线性摘要基线 |
| **AgentFold** | `arXiv:2510.24699` | 细粒度浓缩与深层多步归并两类主动折叠；仅在 Qwen3-30B-A3B 上做 **SFT** | N/A（纯 SFT 对照） | 零 RL 即达 36.2% BrowseComp / 47.3% BrowseComp-ZH，凸显 SFT 冷启动价值 |
| **Tongyi DeepResearch / IterResearch** | `arXiv:2510.24701` / ICLR 2026 (`2511.07327`) | 马尔可夫工作区重构，每步生成演进报告 $S_t$；配 DAPO token 损失或 EAPO 折扣采样 | **`mask=1`**（端到端） | IterResearch 在 40K 窗口扩展至 2,048 轮交互（6 项基准均提 +14.5 pp） |
| **Kimi-Researcher** | Moonshot Tech Blog (2025) | 显式 `context_manager` + 效率衰减奖励 $r\cdot\gamma^{T-i}$ + Turn 级 Partial Rollout | 上下文管理器驱动 | 轮次由 `<10` 扩展至 `>50`，Partial Rollout 带来 $\ge 1.5\times$ 采样加速 |
| **FoldAct** | `arXiv:2512.22733` | 拆离摘要与动作损失（配幻觉 $-0.2$ / 保留 $+0.2$ 奖励）+ 全上下文一致性 KL + 选择性丢段 | **`mask=1`**（分离损失） | 解决朴素联合 RL 第 173 步崩溃；保留一致性损失下提速 5.19×、显存降 80.7% |
| **InftyThink+** | ICML 2026 (`arXiv:2602.06960`) | 锯齿状迭代 CoT + 两阶段 SFT 冷启动 + 轨迹级 RL 联合学「何时摘要、保什么、怎么续」 | **`mask=1`**（端到端） | DeepSeek-R1-Distill-Qwen-1.5B 在 AIME24 提 +21%，低于单体长 CoT 延迟 |
| **Memex(RL)** | `arXiv:2603.04257` | 可逆索引记忆：`CompressExperience` 归档至外部 KV，`ReadExperience(index)` 原文取回 | **`mask=1`**（读写动作同训） | 缓解有损摘要不可逆难题；任务成功率 24.2% → 85.6%，峰值上下文 16.9K → 9.6K |
| **CompactionRL** | `arXiv:2607.05378` (GLM-5.2) | 基于 slime 单条 rollout PPO + 摘要后留最近 $k=2$ 原子步 + token 级损失 + 跨段 GAE | **`mask=1`**（含 `mask=0` 消融） | **直接对照**：`mask=1` 较 `mask=0` 稳赢 +1.5/+7.8 pts（30B）与 +1.9/+4.5 pts（106B） |
| **RECAP** | `arXiv:2611.31258` | 行为畸变目标 $D_t(m_t)$（压缩态策略相对全历史自教师 KL），梯度拆为摘要奖励 + 动作自蒸馏 | **`mask=1`**（自蒸馏密监督） | 32K×4 下较纯终局 GRPO 提 +4.6% BrowseComp-Plus / +4.3% SWE，逼近 128K 全上下文 |
| **SuffiCE** | `arXiv:2611.41420` | 延迟摘要：先在原上下文执行 $L=3$ 步后缀 $\sigma$，再在压缩态重放算兼容性奖励 $R_z^{\text{suffice}}$ | **`mask=1`**（后缀兼容奖励） | 免 SFT 冷启动，以 +5.7% 单步耗时在三项环境基准上提 +2.6–7.3 pts |

#### 旁路过滤（`mask=0`）的定位与上限

当压缩由独立 Condenser（如 OpenHands `LLMSummarizingCondenser`、ReSumTool-30B、ACON）完成时，`mask=0` 是稳妥选择。在 MiniMax-M4 AFlow Gateway 这类接入 40+ 异构黑盒 Harness 的场景下，同样建议屏蔽摘要梯度，避免通用主模型记住特定 Harness 的压缩提示词模板。它把摘要调用视为环境侧状态转移，只让 RL 教会主策略如何在压缩后的状态上稳健续写。

不过，`mask=0` 的效果上限被冻结摘要器的信息保真度牢牢卡住。SuffiCE（`arXiv:2611.41420` Table 3）在同一策略与任务上给出了清晰对照：冻结外挂摘要器得分为 **75.6**，改为主策略自摘要并联合优化升至 **81.5**，再叠加后缀兼容性密集监督达到 **85.1**。

#### 端到端联合优化（`mask=1`）的收益与三道稳定性障碍

一旦主模型自己掌控上下文管理，打开摘要轮梯度收益非常直接。**CompactionRL**（`arXiv:2607.05378`，应用于 750B-A40B 的 GLM-5.2）提供了大规模对照消融：
- 固定主策略、仅更换摘要器，SWE-bench Verified 得分就会波动 **6.5 个百分点**（49.0 → 55.5）。
- 关闭摘要轮损失（`w/o sum. loss`，即 `mask=0`）后，GLM-4.7-Flash（64K×4）在 SWE-bench Verified / Terminal-Bench 2.0 上从 **56.0 / 20.2** 跌至 **54.5 / 12.4**。同等配置下，GLM-4.5-Air（80K×4）也从 **66.4 / 26.2** 跌至 **64.5 / 21.7**。训练日志同时显示，`mask=0` 下摘要输出越训越短，关键信息丢失拖垮了后续续写。
- 去掉跨段 GAE $\widehat{A}_{s,i} = (\gamma\lambda)^{N_{>s}} A_{s,i}^{\text{loc}}$ 后，GLM-4.5-Air 同样回落至 63.0 / 22.5。

但直接开启 `mask=1` 会遇到三类稳定性障碍，需要配套算法机制兜底：

1. **梯度稀释与自条件非平稳崩溃**：FoldAct（`arXiv:2512.22733`）指出，摘要 token 只占全轨迹约 10%，混在动作 token 中会被稀释。更致命的是，策略更新同时改写了摘要分布 $p(s_t \mid \pi_\theta) \neq p(s_t \mid \pi_{\theta_{\text{old}}})$ 与后续动作分布，朴素联合 RL 在第 **173 步**即发生断崖崩溃。FoldAct 将摘要与动作代理损失显式分离，并为摘要配幻觉 $-0.2$、信息保留 $+0.2$ 的专项奖励。随后再施加全上下文一致性约束 $\mathrm{KL}(\pi_\theta(\cdot\mid s_t)\,\|\,\pi_\theta(\cdot\mid h_{0:t}))$，稳住训练并实现 5.19× 加速与 80.7% 显存下降。
2. **稀疏终局奖励下的冷启动与归因模糊**：早期摘要一旦漏掉关键报错行号，50 轮后单测才报失败，单凭终局 0/1 奖励极难区分锅在摘要还是后期写码。除了像 AgentFold / InftyThink+ 那样先做 SFT 冷启动，2026 年底的两条自监督路线提供了低成本密集监督。**RECAP** 用完整历史自教师构造行为畸变 KL，反向梯度自动拆出摘要低畸变奖励与压缩后动作的在线自蒸馏项。**SuffiCE** 采用延迟摘要：先在原上下文执行 $L=3$ 步后缀 $\sigma$，再在压缩态重放算出兼容性奖励 $R_z^{\text{suffice}} = \log \pi_\theta(\sigma \mid H_t') - \log \pi_\theta(\sigma \mid H_t)$。该机制无须 SFT 冷启动，单步耗时仅增加 +5.7%。
3. **有损压缩的不可逆陷阱**：对于需要精确核对原始代码或日志的编码任务，Memex(RL) 提供了可逆记忆思路——通过 `CompressExperience` 将原文归档至外部索引存储、工作区只保留 `IndexedSummary`，并在同一动作空间训练 `ReadExperience(index)` 按需原文取回。

### 4.2 信用分配：终局广播 vs 树/步级精细归因

面对拆出多段或多分支的轨迹，优势值分配主要分两大阵营：

- **终局奖励广播（Outcome Broadcast）**：ReSum-GRPO、SUPO、Memex(RL) 及绝大多数容器化 SWE/终端 RL 系统的默认方案。逻辑会话由外部 Verifier 给出唯一终局奖励 $R_r$，经去重归一化算出 $A_r$ 后广播给全部压缩段与子 Agent 分支。它零额外 rollout 开销，且适配**不可低成本回滚的有状态环境**（容器文件系统变动、外部 API 调用、数据库状态）。代价则是时间与分支粒度的归因方差偏大。
- **树级与步级精细归因**：如果环境支持低成本快照回滚，或属于无状态推理与只读检索，树结构本身即可无须 Critic 或 PRM 产出细粒度对比基线：
  - **显式分叉采样**：**VinePPO**（ICML 2025, `arXiv:2410.01679`）在中间状态分叉做无偏蒙特卡洛价值估计（较 PPO 提速最高 3.0×）。**TreeRL**（`arXiv:2506.11902`）挑高熵 token 展开 EPTree 并用子树胜率差构造节点回报。**TreeRPO**（`arXiv:2506.05183`）在 $N$ 叉分段树内做兄弟组优势归一化与伯努利方差缩放。**TreePO**（`arXiv:2508.17445`）配早停与嵌套祖先子组平均优势省下 22–43% GPU 小时。**Tree-GRPO**（ICLR 2026, `arXiv:2509.21240`）则把 Agent 的 `Thought-Action-Observation` 节点建成树。它融合树内与树间双优势 $\hat{A}_{\text{tree}} = \hat{A}_{\text{Intra-tree}} + \hat{A}_{\text{Inter-tree}}$，前者在结构上等价于带权步级 DPO，后者可防止小树坍缩。
  - **零额外 Rollout 的隐式归因**：若不想改动在线采样器，**GiGPO**（NeurIPS 2025, `arXiv:2505.10978`）会事后哈希组内重合的环境锚点状态 $\tilde{\mathbf{s}}$，拼出步级子组计算折扣回报优势。该步骤额外开销 `<0.002%`，在 ALFWorld 提 +12%、WebShop 提 +9%，且在状态无重合时自动退化为 GRPO。**TEMPO**（`arXiv:2509.18314`）的 Prefix-to-Tree（P2T）则把标准 GRPO 轨迹按共享 token 前缀隐式折成树，仅在分叉点叠加非参数 TD 修正 $V(s_{t+1}) - V(s_t)$，非分叉处精确等同于 GRPO。

### 4.3 从 DFS 线性化走向前缀树共享训练：打破 $O(K \cdot L_{\text{prefix}})$ 算力税

把推理侧与训练侧放在一起看，会发现一个明显的算力不对称。推理引擎早已借 [SGLang RadixAttention 与 Radix KV Cache](#/post/sglang-radix-kv-cache) 实现了共享前缀单次 Prefill；但回顾第 2 节的九大开源框架，除 MiniMax-M4 外，几乎所有主线训练器仍停留在 **DFS 线性化 + 跨叶 `loss_mask=0` 去重**。

这笔隐藏的「算力税」在高频折叠与多分支任务里开销惊人。设一棵轨迹树有 $K$ 条叶子共享长度为 $L_{\text{prefix}}$ 的公共前缀，各自后缀长度为 $\{L_b\}$。线性化展开把重复祖先的 `loss_mask` 置零，保住了梯度正确性。但线性/FFN 层仍要处理 $O\!\left(K \cdot L_{\text{prefix}} + \sum_b L_b\right)$ 个 token，稠密注意力更要重复 $K$ 次 $O(L_{\text{prefix}}^2)$ 的前缀自注意力。

而在数学上，把前缀树合并成单份共享计算无须任何近似。只要为打包后的每个节点恢复真实逻辑深度 `position_ids`，并用树状因果掩码限制分支仅可见自身祖先链，借助反向传播的线性叠加性质，下游各分支对共享前缀 $K_j, V_j$ 的梯度会自然累加：

$$
\frac{\partial \mathcal{L}}{\partial (K_j, V_j)} = \sum_{(i, p) \in \mathcal{C}(j)} \frac{\partial \mathcal{L}_i}{\partial (K^{\text{ind}}, V^{\text{ind}})}
$$

前向输出与参数梯度和线性化展开**严格等价**。线性层 token 数降至 $O\!\left(L_{\text{prefix}} + \sum_b L_b\right)$，注意力复杂度降至 $O\!\left(L_{\text{prefix}}^2 + \sum_b L_b(2L_{\text{prefix}} + L_b)\right)$。当公共前缀远长于后缀（$L_{\text{prefix}} \gg L_b$）时，计算量渐近逼近 $1/K$。

![树状轨迹进入 RL 训练的两种计算范式对比：DFS 线性化跨叶去重与前缀树共享打包注意力](./assets/agentic-rl-tree-mask-vs-tree-msa.svg)

2025 年下半年至 2026 年底，学术界与工业界围绕分布式前缀树共享跑出了七套代表性系统：

| 训练系统 | 会议 / arXiv | 复用范式与核心机制 | 并行/显存特性与实测加速 |
| :--- | :--- | :--- | :--- |
| **DPO Prefix Sharing** | `arXiv:2410.20305` | PyTorch FlexAttention 块稀疏掩码 + `position_ids` 打包 `[prompt, chosen, rejected]` | 仅限微批内单级 Prompt 共享；低前缀比下 FlexAttention 慢于 FA3 |
| **Prefix Grouper** | `arXiv:2506.05433` | 面向扁平 GRPO 的两段式 Grouped Attention（前缀自注意 + 后缀拼接 `[K_p, K_s]`），证明精确梯度等价 | 仅限单图扁平根前缀（渐近 $O(1/G)$ FLOPs），暂不支持多级 Agent 树 |
| **Tree Training** (Kwai) | `arXiv:2511.00413` | 通用多级前缀树打包 + FlashAttention-V3 树掩码 + `tree-scale` 梯度与 MoE 辅助损失重数恢复 | Qwen3-30B MoE / 32B Dense 提速 **6.2×–6.3×**（Loss 差 `<1%`）；TB 2.0 avg@4 **20.9 → 28.8** |
| **AReaL-DTA** | ICML 2026 (`arXiv:2602.00482`) | **动态 DFS 压栈/弹栈 + 分块反向（2048/4096）**，复用标准稠密因果 Kernel 无需稀疏树掩码 | 峰值显存降至 $O(\text{最长路径})$（降显存 **>50%**）；$\tau^2$-bench 提速 **8.31×**（端到端 RL **2.28×**） |
| **PrefixFlow** | `arXiv:2606.01143` | **三阶段调度复用**：Phase A 前缀单次前向 → Phase B 后缀读缓存 $K/V$ 累加 $gK/gV$ → Phase C 前缀单次反向 | 原生打通 **5D 并行**（TP/EP/CP/PP/DP）+ 异步 CPU 卸载（Phase-B HBM **-59.1%**），提速最高 **4.395×** |
| **psRL** | `arXiv:2608.25683` | verl + Megatron-LM 训练期动态 KV 缓存与伴随梯度累加，跨越更新、ref-logp 与 old-logp 三阶段复用 | 验证至 Qwen3-235B MoE，吞吐最高 **5.2×**（同期 **HARTS** `2608.28158` 推广至混合线性/全注意力） |
| **Tree-MSA** (MiniMax-M4) | `arXiv:2612.16864` | 16-token KV 块对齐树 + 重路径优先 DFS 打包 + 树感知 CP 均衡 + 预编译位掩码 MSA2 索引器 | 削减 **25–83%** token；192K M3.1 单步 **1.77×**（总 **1.31×**）；512K–1M M4 单步 **1.4×–2.5×** |

其中四项工程巧思非常值得拆开看：
- **AReaL-DTA 的显存解耦**：把整棵树一次性塞进稀疏打包虽然省算力，但峰值激活显存随整树总 token 膨胀，百路分支极易 OOM。AReaL-DTA 用 DFS 压栈/弹栈将激活生命周期锁定在「最长单路径」量级，再配分块反向。它不依赖定制稀疏 Kernel，既省下过半显存，又比 FlexAttention 稀疏版快出 1.52×–1.70×。
- **Tree Training 与 PrefixFlow 对 MoE 语义的修补**：树打包把重复前缀压成单份物理 token 后，MoE 路由负载均衡辅助损失如果不按该节点下游的逻辑重数加权，路由统计就会悄悄偏移。Tree Training 的 `tree-scale` 恢复与 PrefixFlow 的 MoE 逻辑 token 记账专门补齐了这一细节。
- **Tree-MSA 的重路径优先打包与树感知 CP**：在 512K–1M 窗口与块稀疏注意力（MSA2）下，传统深度优先切分定长行会把长主干拆散。Tree-MSA 采用**重路径优先（heavy-path-first）DFS 打包**，把最长主干与深层分叉留在主行、只把浅层近根分支溢出到副行，将上下文管理场景的前缀复制率从 **14.2% 压到 4.3%**。配合按真实可见祖先扫描面积 $W(C)=\sum_{q\in C}|\mathcal{H}(q)|$ 均衡负载的**树感知 CP**（索引器耗时降 40%）、分层跨节点 KV 交换（通信量降 77%）与预编译位掩码索引器（索引器加速 3.09×），在不牺牲逐比特训推对齐的前提下，跑通了百万上下文的工业产线。
- **通用框架主干跟进**：开源社区也正在补齐这块拼图，包括 `verl#6689`（MAGI 前缀树注意力）、`verl#8300`（FSDP 共享前缀打包）以及 `NVIDIA-NeMo/RL#4286` / `#4537`（Megatron 共享前缀打包行）。

---

## 5. 工程落地建议与趋势判断

### 5.1 分阶段落地检查清单

搭建或重构长程 Agentic RL 管线时，建议按工程收益与维护成本比由低到高分四步落地，不必过早切入底层 Kernel 改造：

1. **先把在线 TITO 森林与数学门禁焊死**：直接选用 Miles v2、slime `TrajectoryManager`、SkyRL `skycap`、verl Tree mode 或 NeMo RL Forest 之一，轨迹落盘优先对齐 Harbor ATIF v2.0 Delta Mode。在训练入口加上两条硬断言：每条逻辑会话的唯一生成 token 在所有展开行上满足 $\sum_i n_{r,i} = S_r$（参考 SkyRL `check_rows()` 遇重复直接报错）；每组 GRPO 参与统计的样本数严格等于逻辑会话数 $G$。
2. **默认选对聚合口径并设好异常护栏**：多段压缩场景优先用 DAPO `token-mean`，同时在沙箱侧挂上压缩次数上限钩子（参考 slime `PreCompact`）或温和长度塑造，避免死循环长轨迹抢占梯度预算。若业务强依赖按会话等权（`seq-mean-token-mean`），务必落地带 $n_{\min}$ 钳位的分段加权 $w_{r,i}^{\text{clamp}} = n_{r,i} / \max(S_r, n_{\min})$，并用 `dp_schedule` 锁住同会话分段在同一优化器步更新。采用 Dr. GRPO 时显式核查分母使用的是 $B_{\text{sess}}$ 而非 $N_{\text{rows}}$。
3. **按「摘要归属权」决策 `mask=1` 还是 `mask=0`**：当压缩由外挂 Condenser 执行，或单份通用基座要混训数十套提示模板迥异的黑盒 Harness 时，先用 `mask=0` 保稳，并参考 Prime-RL 屏蔽被拒摘要草稿。如果目标是训练具备原生无限长程记忆管理能力的模型，再切换至 `mask=1`，搭配 SFT 冷启动或 RECAP / SuffiCE 一类的密集兼容信号，同时重点监控摘要长度均值与压缩后动作 KL 漂移。
4. **按前缀冗余占比再引入前缀树共享训练**：先在线度量真实批次中「因分叉/折叠线性化多算出来的 `loss_mask=0` 共享前缀复制 token」在 actor 前反向总耗时中的占比。低于 15% 时（例如仅少量头部摘要重置、几乎无共享前缀），标准 DFS 线性化配 [Sequence Packing 与 Context Parallelism](#/post/verl-cp-packing-logp-memory-opt) 的维护成本更低。当冗余占比升至 30% 以上（高频中段折叠、树搜索或 128K+ 长程分支），再视架构选型引入 AReaL-DTA（显存受限且希望沿用标准稠密 Kernel）、Tree Training / PrefixFlow / psRL（稠密或标准 MoE 集群）或 Tree-MSA（块稀疏超长窗口）。

### 5.2 三条趋势观察

1. **「追加式前缀森林 + 逻辑会话抽象」已成为 Agentic RL 网关的默认地基**：纵观 Miles v2、slime `#2005`、SkyRL `skycap`、NeMo RL Forest 与 ATIF v2.0，行业在半年内陆续放弃单链数组和启发式 `wipe/subagent` 硬编码标签。各家最终收敛到「在线无损建树 → 离线可插拔筛选 → 按 `rollout_id` 逻辑聚合」的三段解耦。
2. **上下文压缩正从「外挂兜底机制」演变为「模型原生的 RL 动作空间」**：冻结旁路摘要器（`mask=0`）虽稳，但上限受制于外部模型保真度。CompactionRL 跑通了大规模 `mask=1` 增益，RECAP 与 SuffiCE 补齐了低成本密集自监督，Memex(RL) 探索了可逆索引记忆。让模型在统一 RL 闭环内自主学会折叠、归档与回读，正成为突破固定窗口限制的主路线。
3. **训练侧前缀共享计算正在补齐推理侧 RadixAttention 留下的算力拼图**：推理引擎早已将共享前缀算成 $O(1)$，而训练器长期还在为线性化展开支付 $O(K)$ 的重复前反向代价。Tree Training、AReaL-DTA、PrefixFlow、psRL 与 Tree-MSA 在 2026 年的密集落地，说明「树状生成 → 树状训练」的对称闭环已经越过论文原型期。下一阶段的重点，是把前缀树打包、重数感知的 MoE 路由与树感知 CP 无痛沉淀进 verl、Megatron-LM 与 FSDP2 的通用并行栈中。

---

## 参考文献

1. Z. Zhou, A. Qu, Z. Wu, S. Kim, A. Prakash, D. Rus, J. Zhao, B. K. H. Low, P. P. Liang. **[MEM1: Learning to Synergize Memory and Reasoning for Efficient Long-Horizon Agents](https://arxiv.org/abs/2506.15841)**. ICLR 2026 / arXiv:2506.15841, 2025. — 提出将每轮思考与记忆合并为 `<IS_t>` 并用 2D 注意力掩码拼接训练的端到端记忆 RL 方案。
2. X. Wu, K. Li, Y. Zhao, L. Zhang et al. **[ReSum: Unlocking Long-Horizon Search Intelligence via Context Summarization](https://arxiv.org/abs/2509.13313)**. arXiv:2509.13313, 2025. — 提出基于外挂摘要工具 ReSumTool-30B 的分段上下文重置与 ReSum-GRPO 训练，本文第 3、4 节引用其旁路 `mask=0` 范式及分段加权分析。
3. M. Kang, W.-N. Chen, D. Han, H. A. Inan et al. **[ACON: Optimizing Context Compression for Long-horizon LLM Agents](https://arxiv.org/abs/2510.00615)**. ICML 2026 / arXiv:2510.00615, 2025. — 在自然语言空间免梯度优化压缩准则并蒸馏轻量旁路压缩器，代表解耦侧边 `mask=0` 路线。
4. M. Lu, W. Sun, W. Du, Z. Ling, X. Yao, K. Liu, J. Chen. **[Scaling LLM Multi-turn RL with End-to-end Summarization-based Context Management (SUPO)](https://arxiv.org/abs/2510.06727)**. ACL 2026 / arXiv:2510.06727, 2025. — 给出 Theorem 3.2 证明多段端到端摘要轨迹的精确策略梯度可拆解为单窗口子轨迹梯度之和。
5. W. Sun, M. Lu, Z. Ling, K. Liu, X. Yao, Y. Yang, J. Chen. **[Scaling Long-Horizon LLM Agent via Context-Folding](https://arxiv.org/abs/2510.11967)**. arXiv:2510.11967, 2025. — 提出 `branch()` / `return()` 上下文折叠动作与带过程惩罚的 FoldGRPO 联合优化。
6. R. Ye, Z. Zhang, K. Li et al. **[AgentFold: Long-Horizon Web Agents with Proactive Context Management](https://arxiv.org/abs/2510.24699)**. arXiv:2510.24699, 2025. — 验证多尺度主动折叠仅靠 SFT 冷启动即可在长程检索基准上取得高起点，作为无 RL 对照基线。
7. Tongyi Lab & G. Chen, Z. Qiao et al. **[Tongyi DeepResearch Technical Report](https://arxiv.org/abs/2510.24701)** & **[IterResearch: Rethinking Long-Horizon Agents with Interaction Scaling](https://arxiv.org/abs/2511.07327)**. arXiv:2510.24701 / ICLR 2026 (arXiv:2511.07327), 2025. — 提出马尔可夫工作区重构与演进报告 $S_t$，在 40K 窗口内实现上千轮交互扩展。
8. Moonshot AI. **[Kimi-Researcher: End-to-End RL Training for Emerging Agentic Capabilities](https://moonshotai.github.io/Kimi-Researcher/)**. Technical Blog, 2025. — 展示显式 `context_manager` 与 Turn 级 Partial Rollout 在长程研究 Agent RL 中的协同收益。
9. J. Shao, Y. Miao, W. Zhang, B. Luo. **[FoldAct: Efficient and Stable Context Folding for Long-Horizon Search Agents](https://arxiv.org/abs/2512.22733)**. arXiv:2512.22733, 2025. — 揭示朴素 `mask=1` 折叠 RL 的梯度稀释与第 173 步自条件非平稳崩溃，提出分离损失、全上下文一致性 KL 与选择性分段训练。
10. Y. Yan, L. Jiang, J. Jiang et al. **[InftyThink+: Effective and Efficient Infinite-Horizon Reasoning via Reinforcement Learning](https://arxiv.org/abs/2602.06960)**. ICML 2026 / arXiv:2602.06960, 2026. — 通过两阶段 SFT 冷启动与轨迹级 RL 联合优化锯齿状迭代推理中的摘要时机与内容。
11. Z. Wang, H. Chen, J. Wang, W. Wei. **[Memex(RL): Scaling Long-Horizon LLM Agents via Indexed Experience Memory](https://arxiv.org/abs/2603.04257)**. arXiv:2603.04257, 2026. — 提出可逆索引记忆动作 `CompressExperience` / `ReadExperience(index)`，缓解有损摘要不可逆问题。
12. Y. Li, Z. Hou, Y. Jing, J. Tang, Y. Dong. **[CompactionRL: Reinforcement Learning with Context Compaction for Long-Horizon Agents](https://arxiv.org/abs/2607.05378)**. arXiv:2607.05378, 2026. — 落地于 GLM-5.2 的工业级压缩 RL 实践，给出 `mask=1` vs `mask=0`、token-level 损失与跨段 GAE 的系统对照消融。
13. Y. Jiang, M. Brbic, M. Moor. **[RECAP: Training Long-horizon LLM Agents with Context Compaction](https://arxiv.org/html/2611.31258v1)**. arXiv:2611.31258, 2026. — 引入压缩态相对完整历史自教师的行为畸变 KL 目标，为端到端压缩提供低方差密集监督。
14. X. Xue, Y. Zhou, S. Tang et al. **[SuffiCE: Densifying Supervision for Context Compaction in Agentic Reinforcement Learning with Suffix-Compatibility Estimation](https://arxiv.org/html/2611.41420)**. arXiv:2611.41420, 2026. — 提出延迟摘要与后缀兼容性奖励 $R_z^{\text{suffice}}$，无须 SFT 冷启动即可稳健训练端到端压缩。
15. Qiying Yu, Zheng Zhang, Ruofei Zhu et al. **[DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476)**; Zichen Liu, Changyu Chen, Wenjun Li et al. **[Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO)](https://arxiv.org/abs/2503.20783)**; Zeng et al. **[Balanced Aggregation](https://arxiv.org/abs/2605.04077)**. arXiv, 2025–2026. — 分别对应第 3.3 节对比的 `token-mean`、常数分母去偏差归约以及 token 级聚合中的符号–长度耦合分析。
16. A. Kazemnejad, M. Aghajohari, E. Portelance et al. **[VinePPO: Refining Credit Assignment in RL Training of LLMs](https://arxiv.org/abs/2410.01679)** (ICML 2025); L. Feng, Z. Xue, T. Liu, B. An. **[GiGPO: Group-in-Group Policy Optimization for LLM Agent Training](https://arxiv.org/abs/2505.10978)** (NeurIPS 2025); Z. Yang et al. **[TreeRPO](https://arxiv.org/abs/2506.05183)**; Z. Hou et al. **[TreeRL](https://arxiv.org/abs/2506.11902)**; Y. Li et al. **[TreePO](https://arxiv.org/abs/2508.17445)**; H. Tran, Z. Yao, H. Yu. **[TEMPO](https://arxiv.org/abs/2509.18314)**; Y. Ji et al. **[Tree-GRPO](https://arxiv.org/abs/2509.21240)** (ICLR 2026). — 第 3.1 节共享前缀过拟合实证（TreeRL Table 3）与第 4.2 节显式/隐式树级信用分配谱系来源。
17. **[DPO Prefix Sharing](https://arxiv.org/abs/2410.20305)** (2024); Liu et al. **[Prefix Grouper](https://arxiv.org/abs/2506.05433)** (2025); Wang et al. **[Tree Training](https://arxiv.org/abs/2511.00413)** (2025/2026); Zhang et al. **[AReaL-DTA](https://arxiv.org/abs/2602.00482)** (ICML 2026); Li et al. **[PrefixFlow](https://arxiv.org/abs/2606.01143)** (2026); Yu et al. **[psRL](https://arxiv.org/abs/2608.25683)** (2026); **[HARTS](https://arxiv.org/abs/2608.28158)** (2026). — 第 4.3 节前缀共享与树状训练系统的算法及加速数据来源。
18. MiniMax Team & Ma et al. **[MiniMax-M4 / Forge V2.0 Technical Report](https://arxiv.org/abs/2612.11484)** & **[Tree-MSA](https://arxiv.org/html/2612.16864)**. arXiv:2612.11484 / arXiv:2612.16864, 2026. — 对应第 2 节 AFlow 网关侧边过滤与第 4.3 节 16-token KV 块对齐、重路径优先打包及树感知 CP 生产实践。
19. Open-Source RL Frameworks & Standards: **[radixark/miles](https://github.com/radixark/miles)** (Session v2 PRs `#2126`/`#3258`/`#3657`), **[THUDM/slime](https://github.com/THUDM/slime)** (`TrajectoryManager` PRs `#1923`/`#2005`/`#2474`), **[skyrl-project/SkyRL](https://github.com/skyrl-project/SkyRL)** (`skycap` PRs `#2307`/`#2741`), **[verl-project/uni-agent](https://github.com/verl-project/uni-agent)** & **[verl-project/verl](https://github.com/verl-project/verl)** (`#5401`/`#7580`/`#8984`), **[NVIDIA-NeMo/RL](https://github.com/NVIDIA-NeMo/RL)** (Forest `#5068`/`#5127`) & **[NeMo/Gym](https://github.com/NVIDIA-NeMo/Gym)**, **[PrimeIntellect-ai/prime-rl](https://github.com/PrimeIntellect-ai/prime-rl)** & **[verifiers](https://github.com/PrimeIntellect-ai/verifiers)**, **[microsoft/agent-lightning](https://github.com/microsoft/agent-lightning)**, **[rllm-org/rllm](https://github.com/rllm-org/rllm)** (`#997`/`#999`), **[thinking-machines-lab/tinker-cookbook](https://github.com/thinking-machines-lab/tinker-cookbook)**, **[OpenHands/software-agent-sdk](https://github.com/OpenHands/software-agent-sdk)**, **[harbor-framework/harbor](https://github.com/harbor-framework/harbor)** & **[ATIF v1.7 / v2.0](https://github.com/harbor-framework/atif)** (`#1486`/`#4134`). — 第 2 节九大框架与上下游协议源码级分析的一手出处。
