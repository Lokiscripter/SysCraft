---
title: "Harbor、Harbor Hub 与 Agentic RL 接入生态：环境契约、TITO 网关与主流框架拆解"
subtitle: "从零依赖容器 Task 规范与分离式 Verifier 沙箱出发，拆解 verl、NeMo RL、Miles、slime 与 MiniMax-M4 的接入拓扑与工程暗礁"
date: "2026-12-16"
updated: "2026-12-16"
category: "post-training"
keywords: ["Harbor", "Agentic RL", "verl", "Async RL", "训推一致性"]
summary: "本文拆解 Harbor 与 Harbor Hub 的零依赖任务契约、分离式 Verifier、ATIF 与 Relay 机制，并横向对比 verl、NeMo RL、Miles、slime 与 MiniMax-M4 等框架的接入拓扑、TITO 捕获方案及五类工程暗礁。"
featured: false
---

在多轮 Agentic RL 项目里，真正花在写 GRPO 或 DAPO 损失函数上的时间通常只占很小一部分。更多工时消耗在三类外围脏活上：维护几百个依赖陈旧、偶尔建镜失败的 Dockerfile；反复排查评测脚本与训练环境之间的系统提示和工具封装偏差；以及在半异步多轮采样里追踪隐蔽的 retokenization 漂移、超时倒置与僵尸沙箱。

到 2026 年底，围绕 **Harbor**（2025 年 11 月由 Stanford 与 Laude Institute 随 Terminal-Bench 2.0 联合发布，当前版本 `v0.28.0`）和 **Harbor Hub**（2026 年 12 月 15 日正式 GA），开源 RL 框架与前沿实验室逐步形成了共享的任务接口与接入方式。本文按工程实现脉络分四部分展开：前半部分拆解 Harbor 的零依赖目录契约、四层核心抽象与 Harbor Hub 软件包机制，并提炼三种接入拓扑，逐一核对 verl、NeMo RL、Miles、slime、MiniMax-M4 以及 SkyRL、Prime-RL、Tinker、rLLM、TRL/OpenEnv 的源码实现。后半部分梳理这套体系的实际收益与五类高频工程暗礁，最后按算力规模和现有技术栈给出选型建议。

> [!NOTE] 与站内关联文章的分工
> 本站后训练专题已有多篇底层专题与本文互补：
> - [MiniMax-M4 后训练与 RL 体系拆解](#/post/minimax-m4-rl-mopd-forge) 已完整拆解 MSynth/Mill 四阶段精炼与 Forge V2.0 调度内核，本文不再重复内部流程，仅聚焦 M4 如何将 Harbor 作为声明式 Task 契约和 Oracle 校验门禁并替换其运行时编排器。
> - [MoE 强化学习中的 Routing Replay（R2 / R3）](#/post/moe-rl-routing-replay-r2-r3) 与 [Score Centering](#/post/score-centering-off-policy-rl-gradient) 负责异步与低精度下的训推数值对齐；[SGLang RadixAttention 与 Radix KV Cache](#/post/sglang-radix-kv-cache) 拆解多轮共享前缀缓存机制；[在线策略蒸馏（OPD）到多教师 MOPD](#/post/mopd-multi-teacher-on-policy-distillation) 覆盖多领域 RL 专家的收口蒸馏。本文在讨论 TITO 捕获、KV 抖动与 TIM 叠乘时直接引用上述结论。

---

## 1. Harbor 与 Harbor Hub：把 Agent 环境做成可版本化软件包

### 1.1 从 Terminal-Bench 1.0 到 Harbor 的演进动因

2025 年 5 月发布的 Terminal-Bench 1.0（`harbor-framework/terminal-bench-1`，约 100 题，CLI 为 `tb`）将任务定义与本地 Docker 评测脚本紧耦合在一起。当各家实验室开始把终端任务用于规模化评测与后训练后，Terminal-Bench 团队（Mike Merrill、Alex Shaw、Andy Konwinski、Ludwig Schmidt 等）在 2025 年 11 月 7 日发布 Terminal-Bench 2.0（89 题，ICLR 2026 论文 `arXiv:2601.11868`）时选择推倒重写，同步开源了 **Harbor**。

重写的直接动因落在三道工程瓶颈上：

1. **本地 Docker 扛不住云端并发**：单机 Docker 守护进程难以横向扩展到数千路并发沙箱，而评测和 RL Rollout 都需要直接调度云端 MicroVM、Kubernetes 或 HPC 容器集群。
2. **评测与训练需要共享同一份环境资产**：实验室不仅要把容器环境拿来跑榜，还要复用它们做 SFT 轨迹采集、在线 RL 采样和 Harness 调优。
3. **$M \times N \times K$ 适配矩阵爆炸**：每新增一个基准（$M$）、一个 Agent Harness（$N$）或一种沙箱后端（$K$），各家框架都在重复写胶水层，且上游修补一个反作弊漏洞无法自动惠及其他基准。

随后一年里，项目从 `laude-institute/harbor` 迁至独立组织 `harbor-framework/harbor`（Apache-2.0），并在 2026 年 12 月 4 日更新至 `v0.28.0`，随后于 12 月 15 日正式 GA **Harbor Hub**。同期围绕这套底座持续迭代了多批基准：终端线从 TB 2.0 推进至 TB 2.1（2026 年 5 月，修复 28 题）、TB 3.0（74 题）、TB-Science 0.1（70 题）、TB 4.0（66 题）与 TB 4.1（2026 年 11 月，重点加固反 Reward Hacking 验证器）。跨基准元数据集 **Harbor-Index 1.0** 于 2026 年 7 月发布（`arXiv:2609.04298`），从 54 个适配基准的 6,627 道候选里经三级难度、LLM 与人工审计筛出 29 个基准共 82 题。

### 1.2 零依赖 Task 契约与目录规范

Harbor 能被多个异构 RL 框架采纳，最关键的设计取舍在于**任务格式对 `harbor` Python 包零运行时依赖**。一个合法的 Harbor Task 是一个自包含目录，任何训练引擎只要按约定读取 TOML、启动容器并执行校验脚本即可接入，无需强绑 Harbor 的 Python 编排器：

```text title="Harbor Task 标准目录结构"
my-task/
├── task.toml            # schema_version = "1.4"：资源、网络、超时、Artifacts 与 Verifier 模式
├── instruction.md       # 给 Agent 的自然语言任务目标
├── environment/         # Dockerfile、docker-compose.yaml（多容器/sidecar）或 Apptainer.def
├── solution/            # solve.sh（Linux）或 solve.bat（Windows），Oracle 参考解
├── tests/               # test.sh（或 test.bat）、可选 tests/Dockerfile、可选 .harborignore
└── skills/              # 可选：可复用的 Agent 技能目录
```

2026 年 4 月起，规范补充了多阶段任务（Multi-step Tasks）：用 `steps/step-1/{instruction.md, tests/, solution/, workdir/setup.sh}` 替代单份 `instruction.md`，在 `task.toml` 中通过 `[[steps]]` 编排阶段顺序，并以 `multi_step_reward_strategy = "mean" | "final"` 指定聚合方式。

下面是一份精简的 `task.toml`（`schema_version = "1.4"`）示例，体现了资源隔离、网络白名单、MCP 服务声明与分离式 Verifier 契约：

```toml title="task.toml"
schema_version = "1.4"
artifacts = ["/workspace/patch.diff", "/workspace/build/output.json"]

[task]
name = "org/fix-async-deadlock"
description = "Locate and fix a lock-order deadlock in the worker pool"
keywords = ["debugging", "concurrency"]

[environment]
# 若指定预构建 docker_image，可省略 environment/ 目录
os = "linux"
cpus = 4
memory_mb = 8192
storage_mb = 20480
network_mode = "allowlist"          # public | allowlist | no-network
allowed_hosts = ["pypi.org"]
workdir = "/workspace"

[[environment.mcp_servers]]
name = "repo-index"
transport = "streamable-http"       # stdio | sse | streamable-http
url = "http://mcp-sidecar:8080/mcp"

[agent]
timeout_sec = 3600
network_mode = "allowlist"

[verifier]
timeout_sec = 600
environment_mode = "separate"       # shared | separate（harbor task init 默认 separate）

[verifier.environment]
docker_image = "ghcr.io/org/clean-grader:2026-11"
network_mode = "no-network"
```

除了常规 CPU/内存/磁盘与 Linux/Windows 声明，`[environment]` 还支持 `gpus`、`gpu_types` 以及面向 GKE 的 `tpu = {type, topology}`，同时支持 `[environment.healthcheck]` 与 `${VAR}` 环境变量模板。配合 `.harborignore`（将本地开发脚本和验证器单测排除在沙箱上传与 Hub 打包之外），单份目录即可在本地、云沙箱和集群编排器之间无损迁移。

### 1.3 四层核心抽象：Environment、Agent / ATIF、Verifier 与 Relay

在运行时侧，Harbor `v0.28.0` 把 Agent 评测与 RL 采样拆解为四个正交抽象层，由 `Job → TrialQueue → Trial` 统一编排执行生命周期：

```mermaid
%% caption: Harbor 核心抽象与执行模型 UML 类图
classDiagram
    direction TB

    class Job {
        +int n_concurrent_trials
        +int n_samples
        +RetryConfig retry
        +create(JobConfig) Job
    }

    class TrialQueue {
        +Semaphore concurrency
        +dispatch(Trial)
        +on_hook(LifecycleEvent)
    }

    class Trial {
        +SingleStep / MultiStep
        +run() TrialResult
        +write_result_json()
    }

    class BaseAgent {
        <<abstract>>
        +AgentCapabilities capabilities
        +setup(env)*
        +run(instruction, env, ctx)*
        +populate_context_post_run(ctx)
    }

    class BaseInstalledAgent {
        +install(env)
        +configure(env)
        +run(instruction, env, ctx)
    }

    class AgentContext {
        +list~RolloutDetail~ rollout_details
        +populate_metrics()
    }

    class RolloutDetail {
        +prompt_token_ids
        +completion_token_ids
        +logprobs
        +extra: routed_experts
    }

    class ATIFTrajectory {
        +schema_version: v1.8
        +steps: StepMetrics
        +is_copied_context
        +llm_call_count
    }

    class BaseEnvironment {
        <<abstract>>
        +start(force_build)*
        +exec(cmd, cwd, env)*
        +upload_dir()*
        +download_dir()*
        +stop(delete)*
    }

    class SandboxProviders {
        +Local: docker, singularity
        +Cloud: gke, ack, ec2
        +MicroVM: modal, e2b, daytona
    }

    class Verifier {
        +mode: shared / separate
        +snapshot_artifacts()
        +verify() RewardMap
        +reward.json / reward.txt
    }

    class ErrorPolicy {
        +classify(exc) PolicyTuple
        +bool should_retry
        +bool should_grade
        +bool reward_valid
    }

    Job *-- TrialQueue : expands
    TrialQueue o-- Trial : schedules
    Trial --> BaseAgent : invokes
    Trial --> BaseEnvironment : manages
    Trial --> Verifier : grades
    Trial --> ErrorPolicy : classifies
    BaseAgent <|-- BaseInstalledAgent : in-container CLI
    BaseAgent --> AgentContext : populates
    BaseAgent --> BaseEnvironment : exec / file IO
    AgentContext *-- RolloutDetail : per-turn tokens
    AgentContext ..> ATIFTrajectory : trajectory.json
    Verifier --> BaseEnvironment : separate sandbox
    BaseEnvironment <|-- SandboxProviders : 41 built-ins
```

#### 1. `BaseEnvironment`：统一沙箱生命周期与 41 个内置后端

`src/harbor/environments/base.py` 定义的 `BaseEnvironment(ABC)` 仅要求实现 9 个核心抽象方法：`type()`、`_validate_definition()`、`async start(force_build)`、`async stop(delete)`、`async upload_file()`、`async upload_dir()`、`async download_file()`、`async download_dir()`、`async exec(command, cwd, env, timeout_sec, user)`。此外还提供健康检查（`run_healthcheck()`）、过滤下载（`download_dir_filtered()`）、`attach()` 以及临时 `session_id` / 持久 `context_id`。自定义后端可直接通过 `--env module.path:ClassName` 动态加载。

`src/harbor/models/environment_type.py` 已内置 41 个枚举后端（约 39 家提供方），大致分为三类：

- **本地与超算 HPC（5 种）**：`docker`、`podman`、`apple-container`、`sbx`（Docker Sandboxes），以及面向 SLURM/HPC 集群的 `singularity`（Singularity / Apptainer：将 Docker 镜像转为 `.sif`，并通过容器内 FastAPI 服务执行 HTTP 命令调用）。
- **Kubernetes 与云基础设施（6 种）**：`gke`（支持 GPU 与 TPU 切片）、`ack`（阿里云 ACK）、`openshift`、`ec2`、`aca-sandbox`（Azure Container Apps Sandboxes）、`skypilot`。
- **云沙箱 / MicroVM / 桌面环境（28+ 种）**：`daytona`（含显式 `daytona-v0` / `daytona-v2`）、`modal`、`e2b`、`runloop`、`cwsandbox`（CoreWeave）、`prime`（Prime Intellect Sandboxes）、`opensandbox`、`hf-sandbox`（Hugging Face）、`novita`、`kata`、`cua-cloud`、`use-computer`、`hyperbrowser`、`snowflake`（Cortex Sandboxes）等。需要明确一点：截至 `v0.28.0`，**Cloudflare 并非 Harbor 内置的 `EnvironmentType`**（部分社区文章将 SkyRL 用 Cloudflare 隧道暴露代理的做法误记为 Harbor 内置沙箱）。

针对「容器内 Agent 既需要外网调模型 API、任务又要求断网防作弊」的结构性矛盾，Harbor 社区提出了 **ASP（Agent Sandbox Protocol，RFC PR `#3023`）**：将 Agent Harness 的「脑」（推理循环、模型 API 调用、密钥管理）留在容器外，通过 `.asp.json` 和 SSH 通道操纵容器内的「手」（文件系统与 Shell），从而在彻底切断沙箱出网的同时不中断模型调用。

#### 2. `BaseAgent` / `BaseInstalledAgent` 与 ATIF 轨迹协议

Agent 层分为两类基类：

- **`BaseAgent`**：运行在宿主机/控制面、通过 `BaseEnvironment` 远控沙箱的外部 Agent，包括 `terminus-2`、`oracle`、`nop`、`computer-1`、`dspy-rlm` 以及自定义 RL 循环；通过 `AgentCapabilities` 声明是否支持 `atif`、`resume`、`handoff`、`windows` 等能力。
- **`BaseInstalledAgent`**：安装并运行在**容器内部**的真实 CLI Coding Agent。生命周期严格拆成 `install(environment)`（预构建镜像可通过 `--ak skip_install=true` 跳过）→ `configure(environment)`（每次必跑，注入凭证、MCP 服务与运行脚本）→ `run(...)`（区分 `exec_as_root` 与 `exec_as_agent`）→ `populate_context_post_run(context)`。

截至 `v0.28.0`，`AgentName` 枚举已预集成 **53 个 Agent**（覆盖 `claude-code`、`codex`、`openhands`、`opencode`、`mini-swe-agent`、`swe-agent`、`gemini-cli`、`copilot-cli`、`cursor-cli`、`aider`、`deepseek-harness`、`qwen-coder`、`kimi-cli`、`nemo-agent` 等），并可通过 **ACP Registry**（`--agent acp:<agent_id>`）直接拉起 36 个以上遵循 Agent Client Protocol 的外部代理。

为了把几十种异构 Harness 的日志归一成可供 SFT 与在线 RL 直接消费的数据结构，Harbor 定义了 **ATIF（Agent Trajectory Interchange Format，RFC 0001）**，当前生产版本为 **ATIF-v1.8**（输出为 `agent/trajectory.json`）。对 RL 系统来说，ATIF 中有四个字段直接决定了能否绕开 retokenization 陷阱：

- `Step.metrics` 中的 `prompt_token_ids`、`completion_token_ids` 与 `logprobs`：直接保存推理引擎采样的精确 token 序列与对数概率，免去训练前用 chat template 再次分词造成的边界错位。
- `Step.is_copied_context`（v1.5 引入）：标记因上下文续跑或压缩而复制进来的历史摘要轮，防止 SFT/RL 训练器对已训过的步骤重复算梯度。
- `Step.llm_call_count`（v1.7 引入）与 `subagent_trajectories`：当 `llm_call_count = 0` 时明确标出确定性非模型调度步骤，同时保留子 Agent 分支轨迹。
- `AgentContext` 中 `RolloutDetail.extra: dict[str, list[Any]]`：为 MoE RL 预留的逐轮扩展字段，源码注释中明确给出了 `{"routed_experts": [...]}` 示例，用于对接 R3 路由回放。

面向生产环境中频繁出现的回退、分支、上下文压缩与后台子任务，Harbor 已在 RFC 0004 和独立仓库 `harbor-framework/atif`（`atif==2.0.0rc1`）推进 **ATIF v2.0**：采用双模态 NDJSON——实时追加写入防崩溃的事件流（`.atif-e.jsonl`）与确定性归并后的分析轨迹（`.atif.jsonl`），原生表达非线性 DAG 结构。ATIF 也已被 NVIDIA NeMo Agent Toolkit（`nat.atif`）、SkyRL、Arize Phoenix、Comet Opik 等外部项目接纳。

#### 3. Verifier 沙箱隔离、反作弊工具链与 `error_policy`

早期共享容器判分（`environment_mode = "shared"`）虽然在 Agent 退出后才把 `tests/` 上传至 `/tests/`，但恶意或意外失控的 Agent 依然可能提前篡改系统二进制、埋设后台守护进程或在 `/logs/verifier/` 预置伪造文件。

2026 年 5 月起，Harbor 引入 **Separate Verifier Sandbox**（现为 `harbor task init` 默认模式）：

1. 清理旧奖励文件（`_remove_reward_files()`），停止主服务进程；
2. 仅按 `task.toml` 声明的 `artifacts` 路径快照产物，**强制剔除符号链接（symlink）与命名管道（FIFO）**以防路径穿越与篡改；
3. **销毁 Agent 沙箱**；
4. 启动全新的独立校验沙箱（镜像优先级：`[verifier.environment].docker_image` → `tests/Dockerfile` / `docker-compose.yaml` → 干净的 Agent 基础镜像），将产物拷回原路径后运行 `/tests/test.sh`。

这种解耦同时解锁了 `harbor regrade`：如果发现某道题的测试脚本漏判或有漏洞，团队可以直接拿已保存的产物快照跑新版 Verifier 重新打分，无需花钱重新跑一遍 Agent。

奖励回传遵循极简文件契约：脚本输出 `/logs/verifier/reward.txt`（单个标量，二元 `0/1` 或连续浮点数）或 `/logs/verifier/reward.json`（多维连续指标字典；两者共存时 `reward.json` 优先；皆缺失则抛出 `RewardFileNotFoundError`）。对于复杂多维判分，官方还提供 `harbor-rewardkit`（内置 20 余种文件/命令/HTTP/图像/轨迹判据、加权部分分、非特权隔离执行以及声明式 TOML 裁判配置）。在任务入库前，团队可用 `harbor lint`（静态检查 `agent-image-test-leak`、`shared-verifier`、`compose-privileged`、`compose-writable-bind-mount`、`unpinned-image` 等规则）与 `harbor check`（11 项 rubric 自动化审计）先筛掉常见漏洞。

面向 RL 训练，2026 年 11 月合入的 **`error_policy.py`** 补上了最关键的一环——将所有运行时异常精确映射为三元组 `(should_retry, should_grade, has_valid_reward)`，并写入 `result.reward_valid`：

| 异常类别 | 代表性异常 | `(retry, grade, reward_valid)` | RL 训练器处理方式 |
| :--- | :--- | :---: | :--- |
| **模型能力失败** | `AgentTimeoutError`、`ContextWindowExceededError`、`NonZeroAgentExitCodeError` | `(False, True, True)` | 正常判分并保留 0 分或部分分，进入梯度更新 |
| **沙箱与基建故障** | `EnvironmentStartTimeoutError`、`SandboxBuildFailedError`、`SandboxLikelyOutOfMemoryError` | `(True, False, False)` | 按 `RetryConfig` 指数退避重试；**严禁计入 RL 梯度** |
| **外部推理 API 波动** | `ApiRateLimitError`、`ApiOverloadedError` | `(True, True, False)` | 触发重试，不把限流误判为策略退化 |

把「模型没做出来」和「容器 OOM / 镜像拉取超时」在协议层切开，避免基建抖动把大量伪零分灌进 GRPO 组内均值。

#### 4. Harbor Server 与出站 WebSocket Relay

在调度模型上，Harbor 通过 `Job → TrialQueue → SingleStepTrial / MultiStepTrial` 展开 `(tasks × agents × n_samples)` 并发队列（JobConfig v2 已将 `n_concurrent_trials`、`retry`、`n_samples` 提升至顶层配置），支持断点续跑、`harbor run --diff` 增量运行与 `--record` 录制回放。

2026 年 11 月新增的 `harbor serve`（默认端口 `8390`）将其升级为常驻服务，提供 HTTP API、CLI（`--server`）、Python SDK（`Harbor` / `AsyncHarbor`）和 MCP 控制面，允许训练循环按单条 Rollout 粒度提交、暂停、取消或重试。

而真正打通公有云沙箱与内网 GPU 集群的部件是 **Relay Server**（支持自建 `harbor serve --relay-url` 与 Harbor Hub 托管的 Hosted Relay）：

```mermaid
%% caption: Harbor Relay 与 TITO 捕获网关的跨网段 Rollout 时序
sequenceDiagram
    participant SB as Agent Sandbox
    participant Relay as Harbor Relay
    participant Proxy as TITO Capture Proxy
    participant Engine as vLLM / SGLang
    participant Verifier as Separate Verifier
    participant Trainer as Async RL Trainer

    Note over Relay,Proxy: 训练侧主动出站 WS（零入站端口）
    Proxy->>Relay: 出站 WS 建链 (Connector)
    Relay-->>Proxy: 通道就绪

    loop Multi-turn Rollout
        SB->>Relay: HTTPS 请求 (messages)
        Relay->>Proxy: 注入 rollout_id / request_id
        Proxy->>Engine: 增量分词后发 input_ids
        Engine-->>Proxy: token_ids + logprobs + R3
        Proxy-->>Relay: 缓存轨迹并返回文本
        Relay-->>SB: HTTPS 返回响应与工具调用
    end

    Note over SB,Verifier: 快照 artifacts（剔除 symlink/FIFO）并销毁 Agent 容器
    SB->>Verifier: 移交产物至隔离沙箱
    Verifier->>Verifier: 运行 /tests/test.sh
    Verifier-->>Trainer: reward + reward_valid
    Proxy-->>Trainer: token_ids + logprobs
    Note over Engine,Trainer: 按 rollout_id 拼接轨迹与奖励，过滤 reward_valid=false 后更新
```

训练集群只需向 Relay 主动发起一条**出站 WebSocket 连接**，无需在 GPU 集群上暴露公网入站端口或维护反向代理。Relay 在转发每次模型调用时注入 rollout-scoped token 并拼接 `/r/rollout_id/{rid}/request_id/{req_id}/...` 路径；训练侧捕获代理据此记录精确 token IDs 与 logprobs，待分离式 Verifier 完成判分后，异步训练器按 `rollout_id` 拼接轨迹与奖励并过滤 `reward_valid=false` 的基建失败样本。

### 1.4 Harbor Hub：从 Git 仓库漂移到内容寻址软件包

2026 年 12 月 15 日 GA 的 **Harbor Hub**（`hub.harborframework.com`）把上述规范推进到了「环境包管理与托管执行平台」形态，核心解决的是过去用 Git 仓库分发评测与训练任务时的版本漂移和复现失真：

- **内容寻址的不可变版本**：原子发布单位是 Task（`org/task`），Dataset（`org/dataset`）通过 `dataset.toml` 锁定每个 Task 的 **content-hash digest**、revision 编号与语义标签（如 `@4.0.0`），并可附带 `official-config.yaml` 固定评测参数。默认私有，支持组织级共享（`harbor task/dataset share`）。
- **作业与 ATIF 轨迹托管**：`harbor run --upload` / `harbor upload` 自动上传完整 Trial 结果与 ATIF 轨迹，`harbor trial download --trajectory` 支持按需拉回做离线 SFT 或错误分析。
- **Hosted Harbor 与审计级 Leaderboard**：通过 CLI（`harbor run --launch`）、REST API（`POST /job-submit`）或 OAuth MCP 即可调度最高 1,000 路并发的托管云沙箱，内置 `gateway`/`direct` 凭证代理、托管 `regrade --launch` 与 Hosted Relay。默认排行榜只接受通过 `--launch --add-leaderboard` 且符合 `official-config.yaml` 的云端实跑记录，拒绝本地手动上传，确保每一行榜单分数都可下钻回溯到原始 Trial。
- **零锁死设计**：本地目录、Git 仓库（`--repo org/repo`）和自定义 `registry.json` 与 Harbor Hub 保持同级兼容。

截至 2026 年 12 月，围绕这套规范已经沉淀出 **85 个基准适配器**（`harbor-framework/adapters`）与 **103 个数据集目录**（`harbor-framework/harbor-datasets`）：

- **代码与软件工程**：SWE-bench Verified（500）/ Multilingual（300）/ Pro（731）、SWE-Lancer Diamond（463）、SWT-Bench Verified（433）、FeatureBench（200）、CooperBench（652）、CodeContests（9,644）、CRUST-bench、AlgoTune、GSO、SWE-Atlas 等。
- **终端、GUI 与企业场景**：Terminal-Bench 2.0–4.1、Harbor-Index 1.0、OSWorld、GAIA / GAIA2、TheAgentCompany、Tau3-Bench、BFCL（3,641）、SpreadsheetBench Verified（400）、DevOpsGym、CyberGym、BountyBench、OTel-Bench、FinanceAgent。
- **科学与推理**：BixBench（205）、LAB-Bench（181）、ScienceAgentBench、ReplicationBench、ResearchCodeBench、MedAgentBench（300）、GPQA Diamond、HLE、ARC-AGI-2。
- **合成与开源 RL 训练集**：`termigen-environments@1.0`（3,566 个已验证终端容器环境）、`seta-env@1.0`（1,376 题）、`vmax-tasks@1.0`（1,043 题）、Abundant AI `SWE-gen-{JS,Java,Rust,Go,Cpp}`（每语言 1,000 题）、`openthoughts-tblite@2.0`、`nvidia/Nemotron-Terminal-Synthetic-Tasks` 等。

![Harbor Task 目录契约、分离式 Verifier 沙箱与 Harbor Hub / Relay 链路架构](./assets/harbor-task-hub-lifecycle.svg)

---

## 2. 主流开源 RL 框架与前沿系统的 Harbor 接入拆解

把 2026 年下半年公开的开源 RL 框架与大厂报告放在一起对照，会发现大家接入 Harbor 的方式收束到了**三种清晰的架构拓扑**：

- **拓扑 A · 黑盒 Harness + TITO 捕获网关（当前主流）**：保持外部 CLI Agent（`claude-code`、`codex`、`opencode`、`mini-swe-agent`、`terminus-2`）原封不动跑在文本 API 空间，由训练侧部署带会话状态的 OpenAI / Anthropic 兼容代理（Gateway / Session Server）。代理在首次调用渲染 chat template，后续轮次复用推理引擎吐出的 token IDs 并只对新增工具输出做增量分词，遇到上下文压缩、重试或子 Agent 时在代理侧维护前缀树 / 图结构。代表：Uni-Agent Gateway、Miles Session Server v1/v2、SkyRL `skycap`、Tinker Capture Proxy、rLLM Gateway、OpenEnv `TrainingTrace`。
- **拓扑 B · 进程内 `Trial.run()` + Harness 侧导出（初代方案，逐步退居次席）**：RL 采样 Worker 在进程内直接调用 Harbor 的 `Trial.run()`，依赖 Harbor 自身的 `collect_rollout_details` 返回每轮 token 序列。实现最简，但要求轨迹严格线性、无上下文摘要改写；一旦接入带自动压缩或子代理的真实 Harness 就会断裂。代表：SkyRL 初代 `HarborGenerator`、已关闭的 `verl#6444`。
- **拓扑 C · Harbor 作为 Task IR + 集群原生编排器（平台与超大规模路线）**：完全采纳 Harbor 的目录规范、容器构建与 Verifier / Oracle 语义作为中间表示（IR），但不用 Harbor 的 Python CLI 编排器跑大并发，而是由自家集群调度器、Ray 分片服务或 VM 池直接消费任务目录并接管推理网关。代表：MiniMax-M4（AFlow / MSynth / Mill）、NVIDIA NeMo Gym `environment_servers/harbor/`、Prime `verifiers` `HarborTaskset`。

![主流开源 RL 框架与前沿系统接入 Harbor 的三种架构拓扑对比](./assets/harbor-rl-integration-topologies.svg)

下表给出各主流框架与前沿系统截至 2026 年 12 月核验过的接入全景对比：

| 框架 / 系统 | 仓库 / 维护方 | Harbor 接入现状 | 所属拓扑 | Token / Logprob 捕获（TITO） | 训推栈 | 沙箱与调度方式 |
| :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| **verl + Uni-Agent** | `verl-project/verl` + `uni-agent` | 官方 Gateway Rollout 与评测（`#117`/`#252`/`#291`）；端到端 RL 配方在 `#60`，核心收归 RFC `#9221` | **A** | Gateway `MessageCodec` 增量分词与合并 + `topk_log_probs` + R3 路由 | vLLM / SGLang + verl（FSDP / Megatron / VeOmni） | Harbor `docker`/`modal`/`e2b` + Agent Aware Router + Mooncake L2 KV + `colocate_async` |
| **NVIDIA NeMo RL + Gym** | `NVIDIA-NeMo/RL` + `Gym` | 官方原生 `environment_servers/harbor/`；`#4148`/`#4717` 推进整轨迹与直连 vLLM 捕获 | **C**（向 A 补齐直连 TITO） | 当前经 vLLM `/tokenize` + `_ng_model_sampling`（`#5030`）+ `top_logprobs`；`#4717` 拟绕代理采 fp32 logprobs | vLLM HTTP + Megatron / FSDP2（GRPO / MOPD） | 无 GPU 占用 CPU 环境服 + 多机 `NemoGym` Ray Actor（`STRICT_SPREAD`）；Docker / OpenSandbox / Singularity |
| **Miles** | `radixark/miles`（RadixArk / SGLang 核心） | **官方 3 种生产模式**，含持续维护的 `harbor-miles-v0.20.0` 分支 | **A**（含进程内 `Trial.run()` 拉起） | **Session Server v1/v2 追加式前缀树** + `FIXED_TEMPLATE` 校验矩阵 + R3 + Score Centering | SGLang + Megatron-LM（默认）/ FSDP2 / TorchTitan | Agent-Server（Docker/Daytona）、In-Process `subproc`（E2B/Modal/Daytona/Novita/`aenv`）、Multi-LoRA Tinker |
| **slime（+ HarborRL）** | `THUDM/slime` + `datamllab/HarborRL` | 上游 `THUDM/slime` 主干**无**合入（`#1154` 已关）；社区衍生出 `Miles` 与 `HarborRL` | 上游自建适配；`HarborRL` 为 **A** | 上游 `slime/agent/adapters` 发 `input_ids` + `X-SMG-Routing-Key` + `TrajectoryManager` | SGLang + Megatron-LM / FSDP + Ray | 上游示例接 Sunabako；`HarborRL` 支持 Docker 与单向防火墙 pull 模式 OpenSandbox Hub |
| **MiniMax-M4** | MiniMax（`arXiv:2612.11484` / Forge V2.0） | 生产级采用 Harbor 三元组与 Oracle；AFlow 顶层原生读取 Harbor / Uni-Agent Schema | **C + A** | 逐比特训推对齐（95.64% E2E）+ **Tree-MSA**（1.77× 提速）+ 网关侧边调用过滤 | 自研共址 EPD Rollout + Fast MegaEngine + Trainer（CISPO / MOPD） | 日均百万沙箱 + 40+ Harness 组合 + 5s 预测式 P/D 热切换 |
| **SkyRL** | `skyrl-project/SkyRL`（NovaSky） | 官方双代并存：Gen-1 `HarborGenerator` → Gen-2 **`harbor_skycap`**（`#2307`/`#2741`） | **B → A** | `skycap` 构造 `MessageGraph` 树形轨迹 + top-k support logprobs（`#2485`）+ `train_paths` 选择 | vLLM（`VLLMRouter` `consistent_hash` + `cache_salt`）+ FSDP / Megatron | Daytona / Modal / Docker；`cloudflare` 隧道或 `external_host` 暴露代理 |
| **Prime-RL + verifiers** | `PrimeIntellect-ai/prime-rl` + `verifiers` | 官方 `verifiers[harbor]` `HarborTaskset`（`prime-rl#2917`） | **C** | `verifiers` + `prime-rl` 异步 token/logprob 捕获 | vLLM / SGLang + `prime-rl`（FSDP2 Async RL） | Docker / Prime VM；翻译 `network_mode` 至托管工具白名单 + `ignore_timeouts=true` |
| **Tinker** | `thinking-machines-lab/tinker-cookbook` | 官方 `harbor_rl` 与多轮 OPD；PR `#1062` 原生接入 `harbor_hub=true` Relay | **A**（出站 Relay） | Capture Proxy 按 rollout ID 直接从 Tinker API 采 tokens 与 logprobs | Tinker 托管训推 API（PPO / GRPO / OPD） | Harbor Hub 托管沙箱或 Modal / Daytona，零内网穿透 |
| **rLLM** | `rllm-org/rllm` | 官方 `rllm/integrations/harbor/` + `examples/harbor_swe/`（`#617`–`#887`） | **A** | `rllm-model-gateway` 训练期捕获 + `atif_trajectory_bridge.py` 评测调试 | Tinker（异步）或 verl / vLLM | Modal（真实 Dockerfile 构建 `#830`）/ Daytona / Docker |
| **TRL + OpenEnv** | `huggingface/trl` + `openenv/OpenEnv` | 官方实验黑盒路径：`openenv harbor serve` + `HarnessAsyncGRPOTrainer`（`#8609`–`#8669`） | **A** | 框架无关 `TrainingTrace`（引擎 token IDs + logps + `top_logps` + 混合 `loss_mask`） | vLLM / SGLang（含 `--vllm-lora` 同步）+ TRL | 15 Harness × 23 Harbor 沙箱（含 HF Sandboxes `tar` 补丁 `#8609`） |

### 2.1 verl（Uni-Agent）：从独立子项目到核心网关回流

`verl` 对 Harbor 的支持走过一条清晰的架构弯路。2026 年 5 月，社区曾提交直接改进 `verl` 核心的 PR **`verl-project/verl#6444`**（在 `verl/experimental/agentic_rl_harbor/` 下实现 `HarborAgentLoop`，并用 `_build_step_wise` / `_merge_stepwise` 与 `qwen3_acc_thinking.jinja2` 对接 `fully_async_policy`）。但核心维护者随后关闭了该 PR，决定把复杂多轮 Agentic RL 统一收口到同年 5 月启动的官方子项目 **`verl-project/uni-agent`**。

在 `uni-agent` 中，Harbor 接入分三步落地。2026 年 8 月的 PR `#117` 先引入 Harbor CLI 评测支持；10 月的 PR `#252` 补齐 Terminus-2 与 OpenHands 的 Gateway Rollout 配方，实测 `Qwen3.6-35B-A3B` 在 SWE-bench Verified 拿到 **69.8**，`GLM-5.2-733B-A40B` 在 Terminal-Bench 2.1 拿到 **67.4**。随后的 PR `#291` 新增 `add_model_host_to_allowlist` 并透传 `--allow-agent-host`，解决白名单网络下容器连不上宿主机代理的问题，同时补充了 DeepSeek V4 模板支持。

整条控制与数据链路如下：

```text title="verl + Uni-Agent Harbor 接入链路"
verl LLMServerManager
  └─▶ AgentFrameworkRolloutAdapter
        └─▶ Uni-Agent Gateway (/sessions/{session_id}/v1/{chat/completions,responses,messages})
              ├─▶ MessageCodec 增量分词、连续 token 拼接、topk_log_probs & R3 路由捕获
              └─▶ Agent Runner ──▶ HarborTask (@register_task("harbor"))
                    └─▶ subprocess: harbor trial start --path <task> --agent <name> --env <backend>
                          └─▶ 读取 harbor/result.json ──▶ TaskResult ──▶ TransferQueue ──▶ verl Trainer
```

细节上有几处关键工程处理：

- **多协议环境变量注入**：`uni_agent/tasks/harbor/task.py` 启动子进程时，会把当前会话的网关地址同时写入 `LLM_BASE_URL`、`OPENAI_BASE_URL`、`OPENAI_API_BASE`、`HOSTED_VLLM_API_BASE`、`ANTHROPIC_BASE_URL` 等常用别名，并要求模型名带 `hosted_vllm/` 前缀，确保 Harbor 内部的 LiteLLM 走托管 vLLM 模式而不误连公网。
- **Gateway TITO 与分支治理**：`MessageCodec` 增量编码工具返回并合并连续 token 为 `(prompt_ids, response_ids, response_mask)`，可同时抓取 `response_topk_ids` / `response_topk_log_probs` 喂给 [Score Centering](#/post/score-centering-off-policy-rl-gradient) 并记录 R3 MoE 路由元数据。面对 Claude Code 多子代理或上下文压缩，Gateway 通过 `x-claude-code-session-id` / `agent-id` / `parent-agent-id` 维护 `AgentContext`，配合 `enable_last_assistant_rollback` 与 `trajectory_selection`（`all` / `longest` / 自定义）筛选可训轨迹。
- **底层系统联动**：在 `docs/source/concepts/rl-systems.md` 中，Gateway 精确前缀配合 **Agent Aware Router 与 Mooncake 主机 DRAM L2 KV 缓存**降低多轮重算。调度层进一步结合 `colocate_async` / `hybrid_async`（跨权重同步保持沙箱存活做 partial rollout，在 128K / 200 轮任务上相比同步训练提速 2.98×–3.2×）、**Laminar** 无屏障权重中继与 **VeOmni** 在线 QAT 权重同步。

从代码现状看，这套接入目前仍偏评测先行：`uni_agent/tasks/harbor/task.py` 中 `HarborTaskConfig` 的注释依然标为 `Configuration for one evaluation-only Harbor CLI trial`。仓库自带的 `examples/quickstart/harbor/run_infer_*.sh` 调的是 `parallel_infer_verl.py`，完整的 Harbor RL 训练配方仍跟踪在开放 Issue **`uni-agent#60`** 中。另一边，`verl` 核心层已开始回收网关能力——**`verl-project/verl#9221`**（*Make agentic RL a first-class citizen in verl*）明确参考 MiniMax Forge V2.0 抽离 AFlow 的架构，提议把 `uni-agent` 贴近训练器的一半（`gateway/`、`framework/`、`agent_aware_router/`）并回 `verl/agent/` 核心。按该方案，`uni-agent` 将剥离对 `verl` 的导入依赖，收敛为纯 Agent 运行时，再通过版本化协议（兼容进程内插件与类似 Miles 的远端 `/run` 服务）和训练器通信。

### 2.2 NVIDIA NeMo RL + NeMo Gym：CPU 环境服与 Ray 分片解耦

NVIDIA 的方案走了清晰的「CPU 环境控制面与 GPU 训推面彻底拆层」路线：

1. **NeMo Gym（纯 CPU，不占 GPU 显存）**：在 `NVIDIA-NeMo/Gym` 的 `environment_servers/harbor/` 中实现了**格式原生的 Harbor Environment Server**（PR `#4826` 废弃了早期的薄包装 `harbor_agent`），直接解析本地 Harbor 目录和 `harbor:` Hub 数据集。单条 Episode 严格执行五步生命周期：
   - `Seed`：校验任务目录摘要，启动单容器或 Docker Compose 容器组（`#4689`，覆盖 Docker、OpenSandbox、Singularity），执行 Dockerfile `RUN` / `ENTRYPOINT` 与健康检查；
   - `Activate`：打开 Agent Server 会话，既支持容器内运行的 `codex_agent`、`opencode_agent`、`claude_code_agent`、`pi_agent`、`miniswe_sandboxed_agent`，也支持宿主机驱动的 `terminus_2_sandboxed_agent` 与 `harbor_oracle_agent`，并透传任务声明的 MCP 服务（`#6292`）与多阶段 `[[steps]]`（`#4819`）；
   - `Close`：结束会话并落盘 `/logs/agent/trajectory.json`；
   - `Verify`：按配置在共享或分离式 Verifier 沙箱（`#6566`）运行 `/tests`，读取 `reward.json` 或 `reward.txt`；
   - `Cleanup`：销毁沙箱与临时资源。
2. **NeMo RL（GPU 训推与 Ray 分片调度）**：`NVIDIA-NeMo/RL` 启动数据并行的 vLLM HTTP Worker（暴露 `/v1/chat/completions` 与 `/tokenize`）以及按 `STRICT_SPREAD` 策略分散到多节点的 `NemoGym` Ray Actor（`env.nemo_gym.shards`）。物化后的样本按 `task_id.taskset` 路由至 `harbor`（或通过 `multi_harness.routes` 混合多个 Harness），以乱序流式方式回传给 Megatron / FSDP2 的 GRPO 或 MOPD 蒸馏训练器，并靠单调递增的 `_ng_task_index`（`#4245`）保障断点恢复不丢不重。

在 TITO 与采样控制上，NeMo RL 已通过 PR `#5030` 注入逐 Rollout 的 `_ng_model_sampling` 参数（自动跳过标记 `x-ng-sampling: null` 的非训练裁判调用），并固定回传 `top_logprobs` 支撑 Score Centering。当前主干仍经由 Gym 的 Model Server 做 Responses ↔ Chat Completions 转换，再调 vLLM `/tokenize` 回溯 token IDs。社区正在推进两个核心 PR 来去掉这层转换：**`#4148`** 将整条 Episode 捕获升级为兼容子代理与上下文压缩的 exact-call 树形结构，**`#4717`** 则尝试绕过 Gym 模型代理，直接在 vLLM Worker 内部累积 float32 精度的原生 token 与 logprobs。此外，`#4170` 正在跟进 FSDP2 + NeMo Gym 下的 R3 路由回放支持。

### 2.3 Miles：三种官方生产接入模式与 Session Server v2 前缀树

**Miles**（`radixark/miles`，2025 年 10 月创建，2026 年 8 月发布 v0.1）由 RadixArk / SGLang 核心团队维护，定位明确为「**fork 自 `slime` 并与 `slime` 协同演进**」（`THUDM/slime#2047` 已将其纳入生态）。它沿用 `slime` 的 SGLang + Megatron-LM（同时支持 FSDP2 / TorchTitan）+ Ray 模块化骨架，重点针对超大规模 MoE 加固了 P2P RDMA 权重同步、NVFP4/MXFP8 训练、R3 路由回放、全异步调度与 ROCm MI355X 适配。

在所有开源 RL 框架中，Miles 对 Harbor 的工程打磨最为全面，官方维护了**三种面向不同基础设施的 Harbor 生产模式**：

1. **Agent-Server 模式（`examples/swe-agent-harbor-docker`）**：面向本地 Docker 守护进程或远端 Daytona 集群，提供同步 GRPO、训推分离全异步（`run-glm47-flash-agentic-async.py`）以及多机 744B MoE LoRA（`run_glm52_lora_tb2_daytona.py`）配方。Rollout 侧的 `swe_agent_function.py` 通过带 TCP Keepalive 与传输层连接池限制的长生命周期 `httpx` 客户端（`#3917`），连接运行在独立维护分支 **`harbor-framework/harbor@harbor-miles-v0.20.0`**（截至 2026 年 12 月 15 日仍在持续同步提交）上的 `miles_agent_server.py`。服务端拉起沙箱、让 Agent 回连 Miles 的会话 URL 并完成 Harbor 判分，再将奖励返回训练侧；同时实现 `abort()` 钩子在过采样截断时主动刷清在途 Trial。
2. **In-Process Cloud Sandbox 模式（`examples/experimental/harbor`，PR `#2806` 等）**：省去中间 Agent Server，由 `harbor_agent_function.py` 在 Rollout Worker 内部直接构造 `TrialConfig` 并调用 `Trial.run()`（模型采样与 TITO 捕获仍统一经 Miles Session Server 完成）。为了防止单条长尾 Trial 拖死主事件循环，PR `#3717` 引入 `subproc` 子进程隔离模式，每条 Trial 独占子进程。云后端覆盖 E2B、Modal、Daytona、Novita（`#4435`）以及 **AgentENV（`aenv` CLI，`#4797`）**，后者用于补齐 E2B 无法原生构建含 `COPY` / `ADD` 多阶段 Dockerfile 的短板。配套工具还包括启动期 `preflight()` 预检（`#4801`）、CPU 强制配额策略（`HARBOR_CPU_ENFORCEMENT_POLICY`，`#3345`）、E2B 试后强制关停（`#4756`）和 Daytona 孤儿容器回收（`#3215`）。
3. **Multi-LoRA Tinker 模式（`examples/multi_lora/harbor_tinker`，PR `#3682`/`#3684`）**：Miles 自身暴露兼容 Tinker 协议的多 LoRA 网关（例如 4 卡训练 + 4 卡采样 H200 跑 `Qwen3.6-35B-A3B` LoRA rank 16）。`tinker_agent` 经捕获代理在 E2B 沙箱中执行 Terminal-Bench 2，再直接以 PPO 更新 LoRA 权重。

Miles 真正拉开工程差距的组件是 **Session Server 与 TITO 校验矩阵**（`docs/user-guide/agentic-rollout.md`）：

- **严格的 Token 所有权与 v1 → v2 前缀树**：Agent 每次照常发送完整 `messages` 历史，Session Server 拒绝调用方传入 `input_ids`（直接返回 HTTP 400）。第 0 轮渲染初始 `input_ids` 后，服务端把 SGLang 返回的 `(prompt_ids, output_token_ids, logprobs)` 存为检查点。后续轮次从最长匹配前缀检查点出发，**只对新增工具输出后缀做增量分词**。v1 仅支持最多 1 轮尾部回滚；**v2 改为追加式前缀树（Append-Only Prefix Tree）**，遇到历史改写、上下文压缩或重试时直接从最深公共前缀分叉，不覆盖旧节点。训练前，系统通过可插拔的 `--session-sample-picker-path`（如 `drop_rolled_back_leaves`、`drop_same_prompt_retries`）筛出最终入训的叶子路径。另外，PR `#5208` 引入 `--session-fit-max-seq-len`，逼近上下文上限时主动收紧单轮 `max_tokens` 或返回 400，防止 SGLang 静默截断破坏 token 对齐。
- **分模型族 `FIXED_TEMPLATE` 校验矩阵**：不同模型族的 Chat Template 在工具调用末尾、思考块闭合与连续同角色消息拼接上差异很大。Miles 维护了覆盖 Qwen3/3.5/3.6/3.8、GLM-4.7/5/5.2/5.3、Nemotron 3、Kimi K2.5–K3.1、MiniMax M2.5/M2.7 与 DeepSeek-V3.2/V4/V4.1 的 `--tito-model` 注册表。每个模型族入库前都必须通过两道验证：CPU 模板单测（`verify_chat_template.py`）和三阶段 GPU 实跑校验（`spec` / `truncate` / `normal`，`verify_session_tito_tokenizer.py`）。运行时还配套了三项容错机制：`roles_after_tool_call` 续接守卫、截断轮次的零掩码闭合 token（loss mask = 0），以及 `--session-message-matcher`（`strict` / `loose_tool_call` / `role_content_only`），用于容忍部分 Harness 重排工具参数 JSON 键序引发的伪前缀失配。

Miles 团队在 8–32 张 MI355X 上用 `Qwen3-30B-A3B` 跑满 384 路并发 SWE 轨迹，实测记录了四类典型故障。首先是 `#920` 的 **TITO Prefill 风暴**：大批长前缀同时回涌抢占 GPU 算力，把并发 Decode 拖进 `httpx.ReadTimeout`。其次是连接与截断问题（`#3916`/`#3917`/`#3918`/`#3920`），暴露了连接池打满与超长样本截断处理（为此新增 `mask_truncated_zero_reward`）。第三是 `#3113` 暴露的严格门禁误拦截，模型输出非常规 EOS 时会触发误判。最后是超时层级倒置：Harbor 的 `--agent-timeout`（如 `5400s`）必须严格短于客户端 `AGENT_TRIAL_TIMEOUT`（默认 `7200s`），否则客户端提前掐断会中止整组 GRPO 并遗留孤儿沙箱。

### 2.4 slime 及其衍生生态：主干解耦与两条 Harbor 落地分支

围绕 `THUDM/slime`，社区流传不少混淆信息，按 2026 年 12 月源码核验应当把三条线分开看：

1. **上游 `THUDM/slime` 主干目前没有合入原生 Harbor 接入**：早期针对 TB 1.0（`tb run`）的评测 PR **`#1154`**（将 TB 2.0 `harbor run` 留作 TODO）已于 2026 年 1 月关闭。上游 `slime` 选择在 `slime/agent/`（PR `#1923`/`#2005`/`#2124`/`#2161`）做通用代理适配层，通过 `--custom-generate-function-path` 与 `AnthropicAdapter` / `OpenAIAdapter` 直接向 SGLang 发 `input_ids` 和 `return_logprob=True`。路由侧靠 `X-SMG-Routing-Key` 配合 `--router-policy consistent_hashing`（`#1588`）锁定 [SGLang Radix KV Cache](#/post/sglang-radix-kv-cache) 亲和性。多分支轨迹由节点式 `TrajectoryManager` 按同一 `rollout_id` 切分为 `subagent`、`wipe`（压缩前）与 `final` 样本段，主干自带的 `examples/coding_agent_rl` 对接的是 Sunabako 沙箱而非 Harbor。
2. **基于 slime 衍生出的两条 Harbor 路线**：一条是上节拆解的 **`radixark/miles`**；另一条是 2026 年 10 月开源的 **`datamllab/HarborRL`**（MIT 协议），直接在 Slime 的 Rollout Hook 上挂接 200+ Harbor 任务与 40+ Harness。针对生产集群里「GPU 节点无公网入口、位于单向防火墙后」的常见约束，它额外实现了 OpenSandbox Hub 远端 Worker 的 **pull 拉取模式**和持续 logprob 一致性剖析。
3. **关于 GLM-5 技术报告的准确口径**：智谱 GLM-5（`arXiv:2602.15763`）基于 `slime` 构建了异步 RL 流水线与 `Multi-Task Rollout Orchestrator`（覆盖上万个 SWE 与终端环境），并在 Terminal-Bench 上做了评测，但技术报告正文**并未**显式声明其内部训练环境采用 Harbor 格式，不宜把二次转述当成一手结论。

### 2.5 MiniMax-M4：超大规模集群如何「用 Harbor 契约，换掉 Python 编排器」

本站 [MiniMax-M4 后训练与 RL 体系拆解](#/post/minimax-m4-rl-mopd-forge) 的 §4.1–§4.2 和 §5.5 已写过 MSynth 的四通道合成、Mill 的四阶段上下文隔离精炼以及 Forge V2.0 底座细节。放到 Harbor 接入拓扑里看，M4 代表**拓扑 C 在万卡集群下的落地形态**：**只采纳 Harbor 的声明式任务格式与 Oracle 校验语义，完全替换上游 Python 编排层**。

结合技术报告（`arXiv:2612.11484`）与 *Forge V2.0*（2026 年 12 月 4 日）披露的设计，这套分工落在三个层面上：

- **数据与验真层紧贴 Harbor 规范**：MSynth 将 Coding、Cowork、Computer Use、Cybersecurity 四个领域的合成与回放任务统一封装为标准 Harbor 三元组 `(Query, World, Verifier)`。Mill 在第二阶段的确定性机械门禁中直接调用 Harbor Oracle，强制验证参考解双跑通过、空操作必败、所有单需求 trap 必败、所有盲写 alternative 必过，使内部资产与外部基准共用同一种描述格式。
- **AFlow 三层架构向上兼容多 Schema**：AFlow 顶层（Task Representation Layer）原生解析 **Harbor、Uni-Agent 与 AFlow** 三种任务格式，外部基准几乎无需改造即可接入集群。中间抽象层把 `Agent`（黑盒/白盒 Harness）与 `Service`（容器沙箱、虚拟桌面、数据库、判分器）解耦；底层 Runtime Layer 支撑 40 多种 Harness×任务组合及**日均数百万个沙箱实例**（含双 Agent 协作和红蓝对抗靶场等多 Worker 共享拓扑）。
- **为何在万卡规模必须绕开上游 Python 编排器**：到 2.74T 参数、1M 上下文规模时，单步瓶颈已不在容器启停语法，而在集群级数据面调度。AFlow 网关负责精准剥离压缩与摘要等侧边调用；**Tree-MSA** 主路径优先前缀树打包在频繁压缩与分叉轨迹上拿到 **1.77×** 训练提速；系统同时维持 **95.64%** 端到端效率的逐比特训推对齐，并依赖全局会话表与 5 秒级轨迹预测器做原位 P/D 热切换。这类调度属于训练引擎核心，不是任务格式标准应该包办的范围。

### 2.6 其他已验证开源生态的横向拼图

除了上述五大主线，2026 年下半年还有五个开源项目实现了可复现的 Harbor 接入，也各自趟出了一批具体的工程细节：

- **SkyRL（`skyrl-project/SkyRL`）**：最直接地展现了从拓扑 B 向拓扑 A 的迁移。2026 年 2 月发布的初代 `HarborGenerator` 在进程内调 `Trial.run()`，靠 `X-Session-ID` 做 `VLLMRouter` 一致性哈希绑定，并用按权重版本刷新的 `cache_salt` 隔离异步前缀缓存（Mercor 曾基于此在 APEX-Agents 上跑通 397B 知识工作 Agent RL）。这套方案依赖 `collect_rollout_details`，一遇到上下文摘要就会断裂。因此 9–12 月推出的第二代 **`harbor_skycap`**（PR `#2307`/`#2485`/`#2741`）不再修改 Harbor 文本流，而是全部经 `skycap` 捕获代理构造 **`MessageGraph`** 树形轨迹，支持用 `skycap.train_paths` 选择 `all`/`final` 或自定义路径，并携带 top-k support logprobs。网络侧则通过 `cloudflare` 隧道或 `external_host`（frp/公网机）向远端 Daytona/Modal 沙箱暴露仅限 Harness 访问的路由。
- **Prime-RL + `verifiers`（`PrimeIntellect-ai`）**：`verifiers[harbor]` 把 Harbor 目录封装为标准 `HarborTaskset`，直接复用 `SingleAgentEnv` / `BestOfNEnv` / `AgenticJudgeEnv` 并接入 `prime-rl`（PR `#2917`）。其中有三处务实取舍：第一，默认开启 **`ignore_timeouts=true`**，避免把推理速度慢导致的 Harbor 超时误记为模型能力失败。第二，把 Harbor 的 `network_mode`（`no-network`/`allowlist`）**同步翻译到容器/Prime VM 网络策略和模型托管 Web 工具的域名规则**，防止离线沙箱借外部托管搜索工具「逃逸」。第三，把 `scoring.judge` 裁判调用路由回宿主机，避免裁判 API Key 暴露进沙箱。
- **Tinker（`thinking-machines-lab/tinker-cookbook`）**：同时提供 `harbor_rl` 与多轮在线蒸馏（`on_policy_distillation_harbor_multi_turn.py`）配方。2026 年 12 月 10 日合入的 **PR `#1062`** 直接支持 `harbor_hub=true`：无需本地服务、隧道或第三方沙箱账号，由 Harbor Hub 运行沙箱，再通过出站 WebSocket Relay 将每轮请求回传至 Tinker Capture Proxy 完成采样与奖励拼接。Tinker 的 Issue 区也留下了三类典型边界故障记录：共享容器判分遭篡改（`#979`）、二进制测试夹具传输异常导致 7 道 TB 题目直接归零（`#889`）、以及重试逻辑引发的沙箱泄漏（`#943`）。
- **rLLM（`rllm-org/rllm`）**：采用双轨分工——训练期走 `rllm-model-gateway` 做精确 TITO 捕获，评测与排障走 `atif_trajectory_bridge.py`（沿 `continued_trajectory_ref` 还原续跑步骤）。社区在对齐基准分时修掉了三处隐蔽差异：Modal 后端改用真实 Dockerfile 构建替代逐条 `RUN` 命令重放（`#830`）；对齐 Verifier 环境变量以复现 DeepSWE 44%（`#813`）；锁定 OpenCode 的 `--title` 参数，防止它在 RL Rollout 期间多发一次标题生成模型调用（`#786`）。
- **Hugging Face TRL + OpenEnv**：`openenv harbor serve` 把 15 种已验证 Harness 与 23 种 Harbor 沙箱封装在 MCP `run_rollout` 和捕获代理之后，输出框架无关的 **`TrainingTrace`**。该结构直接携带推理引擎原生 `prompt_token_ids`、`completion_token_ids`、`per_token_logps`、`per_token_top_logps` 与混合 `loss_mask`。TRL 的 `HarnessAsyncGRPOTrainer`（PR `#8609`–`#8669`）直接消费 `TrainingTrace` 实现零 retokenization 训练，支持 `--vllm-lora` 增量权重同步（`#8611`），还为 HF Sandboxes 给 Harbor `tar_transfer.py` 补上了 `--no-same-owner` 补丁（`#8609`）。

> [!NOTE] 截至 2026 年 12 月的生态空白边界
> 核验上游主干源码与 PR 列表后可以确认：`inclusionAI/AReaL`、`modelscope/Trinity-RFT`、`OpenRLHF/OpenRLHF`、`OpenPipe/ART`、`microsoft/agent-lightning` 以及 `withmartian/ares` 主干目前均尚未合入原生 Harbor 接入（社区存在诸如 `VmaxAI/ares-vmax` 一类的外部衍生组合）。商业托管侧，Fireworks AI Training API 的 Agentic RL Cookbook 已明确参考 Miles Session v2 契约，采用环境本地 TITO Sidecar 适配 OpenCode、Pi 与 Mini-SWE-Agent。

---

## 3. 用 Harbor 做 RL 训练：真实收益与绕不开的五类工程暗礁

### 3.1 四项实际工程收益

从后训练团队日常维护与训练稳定性看，采纳 Harbor 契约有四项直接收益：

1. **训测同构与跨框架资产复用**：任务按 `task.toml + environment/ + tests/` 沉淀后，既能跑公开榜验证，也能直接用于 ATIF SFT 轨迹采集，或切到 verl / Miles / NeMo RL / SkyRL 跑在线 RL。团队更换训练引擎时，不必把几百上千个容器环境重写一遍。
2. **反作弊隔离与脏样本切除，直接拉升组内优势信噪比**：在 [GRPO](#/post/grpo-algorithm-mechanics) 这类无 Critic 算法里，同一题目的 $G$ 条轨迹按组内均值和方差算优势 $A_i = (R_i - \bar{R}) / \sigma_R$。只要组里混进一条假阳性（Agent 绕过测试拿到伪 1 分）或一条基建故障假阴性（沙箱 OOM 却被当成 0 分），整组 $G$ 条轨迹的梯度方向都会被扭曲。Separate Verifier Sandbox（剥离 symlink/FIFO + 销毁 Agent 容器后独立重起判分）与 `error_policy.reward_valid` 在协议层把「模型不会做」和「环境挂了」切干净，效果往往比调半个月超参更直接。
3. **原位黑盒 Harness 训练，压低训用分布偏移**：真实编程与运维代理（Claude Code、Codex、OpenCode）有一整套内置系统提示、工具定义、报错恢复与上下文折叠策略。如果训练时自己糊一个极简 ReAct 循环，上线放进真实 CLI 工具后分布偏移会直接掉点。通过 Harbor 配合 TITO 网关，模型可以直接在目标 Harness 的原位交互分布里做在线强化学习。
4. **Hub + 出站 Relay 压低中小团队的环境冷启动门槛**：中小团队不必从零维护几百个跨语言 Dockerfile，也不必自建高并发 K8s 沙箱弹性池。直接拉取 content-hash 锁版本的 Hub 任务集（如 `termigen-environments`、`seta-env`），再配合 Hosted Relay，就能省掉最容易出事故的跨网段打洞配置。

### 3.2 绕不开的五类工程暗礁

把前面十来个框架的 PR 与 Issue 排在一起，大规模 Agentic RL 团队反复撞上的都是同样的五类工程暗礁：

| 暗礁类别 | 真实失效表现与代表案例 | 已验证的工程解法 |
| :--- | :--- | :--- |
| **1. retokenization 漂移、压缩与侧边调用污染** | 用聊天记录重新 tokenize 破坏 token 对齐；上下文压缩、重试、子代理打断线性序列；Harness 偷偷发起标题生成（`rLLM#786`）或裁判调用（`NeMo RL#5030`）混入策略梯度 | 代理侧维护追加式前缀树 / `MessageGraph`（Miles v2、SkyRL `skycap`、MiniMax Tree-MSA、`NeMo RL#4148`）；按模型族过 CPU+GPU `FIXED_TEMPLATE` 校验与 `--session-message-matcher`（Miles）；显式屏蔽侧边调用（AFlow、`x-ng-sampling: null`、`--title` 锁定） |
| **2. 内外网不对称引发的沙箱回连难题** | 宿主机 Agent（`terminus-2`）走 localhost/内网，容器内 Agent（`claude-code`/`codex`）从云端 VM 回连内网 GPU 集群，常被防火墙或任务自带的 `network_mode = "allowlist"` 挡死 | 透传 `--allow-agent-host`（`uni-agent#291`）；显式外部主机（Miles `--session-server-external-host`）；Cloudflare/frp 隧道（SkyRL `skycap`）；单向防火墙 pull 模式（`HarborRL`）；**出站 WebSocket Relay**（Harbor Hub + `Tinker#1062`）与长期 **ASP（`PR #3023`）** 脑手分离 |
| **3. TITO Prefill 风暴与多轮 KV 缓存抖动** | 多轮 Agent 在等待编译/测试期间空闲数十秒，KV Prefix 被逐出；大批量长轨迹集中回涌引发 Prefill 风暴，把同卡并发 Decode 拖入 `httpx.ReadTimeout`（`Miles#920` 384 并发实测） | 会话亲和一致性哈希（`X-Session-ID`、`X-SMG-Routing-Key`）+ 版本级 `cache_salt`；Agent-Aware Router + Mooncake 主机 DRAM L2 KV（Uni-Agent）；PD 分离 + 长尾快车道（Forge V2.0 / GLM-5）；跨权重同步的 partial rollout（`colocate_async`） |
| **4. 超时层级倒置、僵尸沙箱与后端行为漂移** | 客户端超时短于 Harbor `--agent-timeout` 触发整组 GRPO 中止与容器泄漏（Miles）；训练器崩溃遗留云沙箱（`Miles#3215`/`#4756`、`Tinker#943`）；各云端对多阶段 Dockerfile、tar 属主、二进制夹具处理不一致（`rLLM#830`、`Miles#4797`、`TRL#8609`、`Tinker#889`）；托管搜索工具绕过 `no-network`（Prime `verifiers`） | 强约束 `harbor --agent-timeout < client timeout`；实现 `abort()` 刷清与启动 `preflight()`；按云端差异选真实构建或 `aenv`；分离式 Verifier + 网络策略同步翻译到托管工具；训练期视情况启用 `ignore_timeouts=true` |
| **5. 异步 + 低精度 + MoE 下的 TIM 叠乘** | 多轮长程轨迹横跨数十分钟，采样与更新之间存在显著策略 staleness，叠加 FP8/FP4 推理与 BF16 训练的离散 MoE Top-k 路由翻转，迅速放大重要性采样方差 | 形成三层组合防线：**R3 路由回放**（依托 `RolloutDetail.extra["routed_experts"]`，见 [R2/R3 专题](#/post/moe-rl-routing-replay-r2-r3)）、基于采样器 `top_logprobs` 的 **[Score Centering](#/post/score-centering-off-policy-rl-gradient)**，以及 **QAT / 比特级对齐**（Forge V2.0、VeOmni、Miles NVFP4/MXFP8） |

> [!WARNING] 最容易在上线第一周踩爆的两个细节
> 第一，**不要拿未经验证的 Chat Template 直接跑 TITO**：只要某款 Harness 在二次回传历史消息时顺手重排了 tool call 的 JSON 键序，或者模型推理输出了非默认 EOS，静态前缀匹配就会瞬间退化成全量 retokenize 甚至静默错位。Miles 之所以专门维护 CPU + 3 阶段 GPU 校验脚本和 `--session-message-matcher`，正是因为这类问题不会立刻报错，而是悄无声息地把策略梯度训坏。
> 第二，**云沙箱和本地 Docker 并不等价**：本地 Docker 跑通的任务迁到 E2B、Modal 或 HF Sandboxes 后，常因多阶段 `COPY`/`ADD`、`tar` 属主权限、二进制测试夹具或共享卷差异触发建镜失败与判分归零。开源仓库里已有不少实证：Tinker `#889` 因二进制夹具传输异常直接将 7 道 TB 题目打零；TRL `#8609` 需为 HF Sandboxes 补上 `tar --no-same-owner`；Miles `#4797` 则专门引入 `aenv` 解决 E2B 的多阶段 `COPY`/`ADD` 构建限制。切换沙箱后端前，务必先用 `oracle` Agent 把全量任务跑通 `100%` 作为入场门禁。

---

## 4. 工程判断、演进趋势与技术选型建议

### 4.1 三个架构演进判断

结合前文各框架的源码演进，2026 年底的 Harbor + RL 生态有三条比较明确的工程趋势：

1. **Harbor 正在成为 Agent 环境的「OCI 镜像规范」，但不会成为唯一的「Kubernetes」**。任务目录契约（`task.toml` + `environment/` + `tests/` + Separate Verifier）与轨迹交换格式（ATIF）已形成跨框架共识，共享规范的收益远高于各家各自维护。但在运行时调度层，不同规模集群的诉求差异很大。单机到几十卡团队直接用 `harbor run`、Hosted Harbor 或进程内 `Trial.run()` 性价比最高。到了百卡至万卡集群（NeMo Gym、Prime `verifiers`、MiniMax AFlow），工程上普遍只消费 Harbor 的声明式任务格式与校验语义，把高并发容器池、长尾调度和故障摘除交给集群原生运行时。
2. **接入层已经收束到「黑盒 Harness + TITO 网关 + 前缀树」，且网关正在向推理与 RL 核心下沉**。年初常见的「进程内调 `Trial.run()` 读扁平 token 列表」已被真实 Harness 的上下文压缩、重试和子代理冲垮。近期的核心演进方向高度一致：`verl#9221` 准备把 Uni-Agent Gateway 回收到 `verl/agent/` 核心，NeMo RL `#4717` 尝试绕过代理直连 vLLM 采 float32 logprobs，Miles 则将 Session Server v2 前缀树做成一等特性。「多轮文本会话 ↔ 精确 Token 前缀树」已经不再适合作为外围脚本维护，它必须和 [Radix KV Cache](#/post/sglang-radix-kv-cache) 亲和路由、树注意力打包（如 MiniMax Tree-MSA）一起沉进核心数据面。
3. **当评测集与训练池共享同一套 Hub 协议，数据治理与 Verifier 审计将取代「堆任务数量」成为分水岭**。Harbor Hub 压低了任务分发和复现门槛，但基准污染、过拟合特定 Harness 提示词与弱测试刷分的风险也同步上升。Harbor-Index 1.0 从 6,627 题筛修出 82 题，Terminal-Bench 4.1 重点加固反作弊，MiniMax Mill 引入「上下文隔离盲写替代解 + 单需求 trap 机械门禁」。这些实践指向同一个事实：拉起上千路容器正变得越来越标准化，真正的门槛在于能否持续生产低假阴性、低假阳性且抗污染的高信噪比验证任务。

### 4.2 按团队规模与技术栈的务实选型建议

不同团队的卡数、网络拓扑与现有训练栈差异较大。按 2026 年 12 月各项目的代码成熟度，可以按以下梯度选型：

| 团队画像与约束 | 推荐优先路线 | 核心理由与需提前注意的边界 |
| :--- | :--- | :--- |
| **小团队 / 科研组快速验证**<br>（单机 8 卡或托管 API，无专职容器运维） | **Tinker（`harbor_hub=true`）**、**TRL + OpenEnv** 或 **rLLM** | 借助 Harbor Hub 出站 Relay 或 `openenv harbor serve` 跳过内网穿透与 retokenization 适配开发，支持 LoRA 快速迭代；留意托管沙箱的并发配额、费用以及云端建镜差异（先跑 `oracle` 基线） |
| **中等算力 MoE 团队**<br>（8–64 卡，SGLang + Megatron 栈，要训真实 CLI Harness） | **Miles**（本地 Docker 选 Agent-Server；云沙箱选 In-Process `subproc`） | 官方 Harbor 配方最全，Session Server v2 前缀树 + `FIXED_TEMPLATE` 校验矩阵 + R3/Score Centering 开箱即用；若已在用上游 `slime` 且集群位于单向防火墙后，可评估 **`datamllab/HarborRL`** 的 pull 模式 |
| **已有 `verl` 深度技术栈的团队** | **verl + Uni-Agent Gateway**（跟进 `uni-agent#60` 与 `verl#9221`） | 能复用现有 `verl` 分布式训练、Mooncake L2 KV 与 `colocate_async` 设施；但需注意当前官方 Harbor 配方偏 eval-first，直接上全异步 RL 需自行补齐部分训练循环编排，并密切关注 `verl#9221` 核心合入后的接口变动 |
| **重度 NVIDIA 全家桶团队**<br>（Megatron / FSDP2 + vLLM + 多机 Ray，含 MOPD 需求） | **NeMo RL + NeMo Gym**（`environment_servers/harbor/`） | CPU 环境服与 GPU 训推天然隔离、支持多机 `STRICT_SPREAD` 分片以及 GRPO / [MOPD](#/post/mopd-multi-teacher-on-policy-distillation) 统一流水线；如强依赖上下文压缩与原生直连 logprobs，优先跟踪 `#4148` 与 `#4717` 的合入状态 |
| **偏 vLLM / FSDP2 的灵活研究与定制环境团队** | **SkyRL（`harbor_skycap`）** 或 **Prime-RL + `verifiers`** | 需要保留上下文摘要与灵活路径筛选时选 SkyRL `MessageGraph`；重视 `network_mode` 托管工具防逃逸和 `ignore_timeouts` 语义解耦时选 Prime-RL + `verifiers` |
| **百卡至万卡自研集群团队** | **拓扑 C（MiniMax-M4 路线）**：对外兼容 Harbor 契约，对内自研编排与网关 | 零成本接入外部 85+ 基准与内部 Mill/Oracle 清洗管线，同时保留对前缀树打包、预测式 P/D 热切换和比特对齐的完全掌控；切忌把上游 Python CLI 编排器硬拉到万卡并发 |

如果团队准备从传统单轮 RL 切入 Harbor Agentic RL，上线前建议按顺序过三道门禁再放量：

1. **确定性基线门禁**：先跑 `harbor lint` 并用 `oracle` Agent 验证全量任务达到 100% 通过率，提前暴露镜像构建、文件权限与 Verifier 漏洞。
2. **TITO 与小并发对齐门禁**：对目标模型族执行 TITO 模板单测并跑一轮小并发评测，确认无 retokenization 漂移、无侧边调用污染，且 `harbor --agent-timeout` 严格短于客户端超时。
3. **小规模异步放量**：开启 R3 / Score Centering 与 `reward_valid` 过滤启动小规模异步训练，再逐步拉高沙箱并发，持续监控 Prefill 队列延迟与 KV 命中率。

---

## 参考文献

1. Harbor Framework Team. **[Harbor: A Framework for Evaluating and Optimizing Agents and Models in Container Environments](https://github.com/harbor-framework/harbor)**. GitHub (`v0.28.0`, Apache-2.0), 2025–2026. — 本文拆解的 Harbor 核心架构源码与接口规范出处，覆盖 `BaseEnvironment`、ATIF、分离式 Verifier、`error_policy` 与 Relay Server。
2. Harbor Team. **[Harbor Official Documentation](https://docs.harborframework.com/core-concepts)** & **[Harbor Hub](https://hub.harborframework.com/)**. Official Docs & Platform, 2025–2026. — Task Schema 1.4、[Separate Verifier Sandbox](https://docs.harborframework.com/news/separate-verifier-sandboxes)、[反作弊加固](https://docs.harborframework.com/news/reward-hacking)、[Relay Server](https://docs.harborframework.com/harbor-serve/relay-server) 与 [Harbor Hub](https://docs.harborframework.com/hosted-harbor)（2026-12-15 GA）官方一手文档。
3. Mike A. Merrill, Alexander G. Shaw, Nicholas Carlini, et al. **[Terminal-Bench: Benchmarking Agents on Hard, Realistic Tasks in Command Line Interfaces](https://arxiv.org/abs/2601.11868)**. arXiv:2601.11868 (ICLR), 2026. — Terminal-Bench 2.0 基准论文，也是 Harbor 重写与发布的直接动因（另见发布公告 [Terminal-Bench 2.0 and Harbor](https://www.tbench.ai/news/announcement-2-0)）。
4. Lin Shi, Haowei Lin, Zixuan Zhu, et al. **[Harbor Adapters and Harbor-Index: Infrastructure and a Curated Meta-Dataset for Large-Scale Agentic Evaluation](https://arxiv.org/abs/2609.04298)**. arXiv:2609.04298, 2026. — 85 个基准适配器（`harbor-framework/adapters`）与 Harbor-Index 1.0 三级审计筛选流程的原始报告。
5. Harbor Framework Team. **[RFC 0001: Agent Trajectory Interchange Format (ATIF)](https://github.com/harbor-framework/harbor/blob/main/rfcs/0001-trajectory-format.md)** & **[RFC 0004: ATIF v2.0](https://github.com/harbor-framework/harbor/blob/main/rfcs/0004-trajectory-format-v2.md)**. GitHub, 2025–2026. — 统一 Agent 轨迹协议（含 `prompt_token_ids`、`is_copied_context` 与 v2.0 双模态 NDJSON DAG 设计）的技术规范。
6. verl / Uni-Agent Team. **[verl-project/uni-agent](https://github.com/verl-project/uni-agent)** ([Harbor Integration](https://github.com/verl-project/uni-agent/blob/main/docs/source/quickstart/harbor-integration.md), [Gateway & Trajectories](https://github.com/verl-project/uni-agent/blob/main/docs/source/concepts/gateway-and-trajectories.md)) & **[verl#9221: Make Agentic RL a First-Class Citizen in verl](https://github.com/verl-project/verl/issues/9221)**. GitHub, 2026. — Uni-Agent Gateway、`MessageCodec`、`HarborTask`（PR `#117`/`#252`/`#291`）、`colocate_async` / Mooncake 联动与将 Gateway 收归 `verl/agent/` 的核心 RFC。
7. NVIDIA NeMo Team. **[NeMo RL: NeMo Gym Integration Design](https://github.com/NVIDIA-NeMo/RL/blob/main/docs/design-docs/nemo-gym-integration.md)** & **[NeMo Gym: Harbor Environment Server](https://docs.nvidia.com/nemo/gym/agent-interactions/harbor)**. NVIDIA Docs & GitHub, 2026. — NeMo Gym CPU 环境服五阶段生命周期、多机 Ray `STRICT_SPREAD` 分片及 `#4148`/`#4717`/`#5030` TITO 演进。
8. RadixArk / Miles Team. **[Miles: Harbor User Guide](https://github.com/radixark/miles/blob/main/docs/user-guide/harbor.md)**, **[Agentic Rollout & Session Server](https://github.com/radixark/miles/blob/main/docs/user-guide/agentic-rollout.md)** & **[Miles v0.1 Release](https://www.lmsys.org/blog/2026-08-18-miles-v0-1/)**. GitHub & LMSYS Blog, 2026. — Miles 三种官方 Harbor 接入模式（含 `harbor-miles-v0.20.0` 分支）、Session Server v2 前缀树、`FIXED_TEMPLATE` 校验矩阵及 MI355X 高并发排障记录。
9. THUDM / Zhipu AI & DataML Lab. **[THUDM/slime](https://github.com/THUDM/slime)**, **[datamllab/HarborRL](https://github.com/datamllab/HarborRL)** & **[GLM-5 Technical Report](https://arxiv.org/abs/2602.15763)**. GitHub & arXiv:2602.15763, 2026. — 上游 `slime/agent/` 适配层与 `TrajectoryManager` 设计、基于 Slime + Harbor 的 HarborRL 社区方案，以及 GLM-5 异步 RL 基建参考。
10. MiniMax. **[MiniMax-M4: Scaling Model Intelligence Under Compute Constraints](https://arxiv.org/abs/2612.11484)** & **[Forge V2.0: Cluster-Scale Agentic RL Systems and Algorithms Behind MiniMax M4](https://huggingface.co/blog/MiniMaxAI/forge-v2)**. arXiv:2612.11484 & Hugging Face Blog, 2026. — MSynth/Mill 采用 Harbor 三元组与 Oracle 校验、AFlow 三层架构兼容 Harbor Schema 及万卡集群运行面设计。
11. NovaSky (UC Berkeley) & Mercor. **[SkyRL](https://github.com/skyrl-project/SkyRL)** ([SkyRL Harbor Notes](https://novasky-ai.notion.site/skyrl-harbor)) & **[Training Frontier Knowledge-Work Agents: A 397B RL Training Guide with SkyRL](https://www.mercor.com/blog/training-frontier-knowledge-work-agents-a-397b-rl-training-guide-with-skyrl/)**. GitHub & Mercor Blog, 2026. — SkyRL 从初代 `HarborGenerator` 演进至 `harbor_skycap` `MessageGraph` 代理以及 397B 规模实战记录。
12. Prime Intellect. **[verifiers: Harbor Taskset Documentation](https://github.com/PrimeIntellect-ai/verifiers/blob/main/docs/harbor.md)** & **[verifiers v1 Release](https://www.primeintellect.ai/blog/verifiers-v1)**. GitHub & Blog, 2026. — `HarborTaskset` 格式适配层、`ignore_timeouts=true`、托管工具网络策略翻译及 `prime-rl#2917`。
13. Thinking Machines Lab, rLLM & Hugging Face. **[Tinker Cookbook: Harbor RL](https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/tinker_cookbook/recipes/harbor_rl/README.md)**, **[rLLM Harbor Integration](https://github.com/rllm-org/rllm/tree/main/rllm/integrations/harbor)** & **[TRL + OpenEnv Harness Training](https://huggingface.co/blog/sergiopaniego/trl-openenv-harness-training)**. GitHub & Hugging Face Blog, 2026. — Tinker `harbor_hub=true` 出站 Relay（PR `#1062`）、rLLM ATIF 桥接与 Modal 真实构建修复、以及 OpenEnv `TrainingTrace` 与 TRL `HarnessAsyncGRPOTrainer`。
