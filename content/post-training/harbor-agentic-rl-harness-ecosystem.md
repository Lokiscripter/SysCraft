---
title: "Harbor 与 Agentic RL 环境接入：任务契约、TITO 网关与框架适配"
subtitle: "零依赖容器 Task 规范、分离式 Verifier 沙箱，以及 verl、NeMo RL、Miles、slime 与 MiniMax-M4 的接入拓扑与高频故障"
date: "2026-12-16"
updated: "2026-12-29"
category: "post-training"
keywords: ["Harbor", "Agentic RL", "verl", "Async RL", "训推一致性"]
summary: "本文说明 Harbor 与 Harbor Hub 的零依赖任务契约、分离式 Verifier、ATIF 与 Relay 机制，对比 verl、NeMo RL、Miles、slime 与 MiniMax-M4 的接入拓扑与 TITO 捕获方案，并汇总五类集成故障与选型边界。"
featured: false
---

在多轮 Agentic RL 工程中，编写 GRPO 或 DAPO 损失函数通常只占很小一部分工时。更多时间消耗在三类维护工作上。团队需要反复修复依赖老化、偶发建镜失败的 Dockerfile，对齐评测与训练之间的 system prompt 和工具封装，并在半异步采样中排查 retokenization 漂移、超时倒置与僵尸沙箱。

**Harbor** 由 Stanford 与 Laude Institute 于 2025 年 11 月随 Terminal-Bench 2.0 联合发布，当前版本为 `v0.28.0`。配套平台 **Harbor Hub** 于 2026 年 12 月 15 日正式 GA。二者为容器化任务定义了统一目录规范与沙箱接口。本文先说明 Harbor 的零依赖目录契约、四层运行时抽象和 Harbor Hub 软件包机制。接着，文章归纳三种接入拓扑，逐一核对 verl、NeMo RL、Miles、slime、MiniMax-M4 等十套系统的源码实现。最后，文章汇总接入收益、五类高频故障、选型边界与上线前检查项。

> [!NOTE] 与站内关联文章的边界
> - [MiniMax-M4 后训练与 RL 设计](/post/minimax-m4-rl-mopd-forge) 已说明 MSynth/Mill 四阶段精炼与 Forge V2.0 调度内核。本文聚焦 M4 如何复用 Harbor 声明式 Task 契约和 Oracle 门禁，同时替换其运行时编排器。
> - [MoE 强化学习中的 Routing Replay（R2 / R3）](/post/moe-rl-routing-replay-r2-r3) 与 [Score Centering](/post/score-centering-off-policy-rl-gradient) 负责异步与低精度下的训推数值对齐。[SGLang RadixAttention 与 Radix KV Cache](/post/sglang-radix-kv-cache) 说明多轮共享前缀缓存机制。[在线策略蒸馏（OPD）到多教师 MOPD](/post/mopd-multi-teacher-on-policy-distillation) 覆盖多领域 RL 专家蒸馏。下文讨论 TITO 捕获、KV 抖动与 TIM 叠乘时直接引用这些结论。

---

## 1. Harbor 与 Harbor Hub：把 Agent 环境做成可版本化软件包

### 1.1 从 Terminal-Bench 1.0 到 Harbor 的演进动因

2025 年 5 月发布的 Terminal-Bench 1.0 收录约 100 题，仓库为 `harbor-framework/terminal-bench-1`，CLI 为 `tb`。该版本将任务定义与本地 Docker 评测脚本紧耦合在一起。随着各家实验室把终端任务用于规模化评测与后训练，Mike Merrill、Alex Shaw、Andy Konwinski、Ludwig Schmidt 等人决定重写底层框架。2025 年 11 月 7 日，团队发布包含 89 题的 Terminal-Bench 2.0（ICLR 2026 论文 `arXiv:2601.11868`），并同步开源 **Harbor**。

这次重写主要针对三道工程瓶颈。

第一道瓶颈是本地 Docker 的并发上限。单机 Docker 守护进程难以扩展到数千路并发沙箱。评测任务和 RL rollout 都需要直接调度云端 MicroVM、Kubernetes 或 HPC 容器集群。

第二道瓶颈是评测与训练资产割裂。实验室不只用容器环境跑排行榜，还要复用同一批环境完成 SFT 轨迹采集、在线 RL 采样和 Harness 调优。

第三道瓶颈是 $M \times N \times K$ 适配矩阵膨胀。每新增一个基准 $M$、一套 Agent Harness $N$ 或一种沙箱后端 $K$，各家框架都要重写胶水层。上游修补一个反作弊漏洞后，也无法自动同步到其他基准。

随后一年里，项目从 `laude-institute/harbor` 迁至独立的 Apache-2.0 组织 `harbor-framework/harbor`。2026 年 12 月 4 日版本更新至 `v0.28.0`，12 月 15 日正式发布 **Harbor Hub**。同期，终端基准持续迭代：TB 2.1 于 2026 年 5 月修复 28 题，随后推出 74 题的 TB 3.0、70 题的 TB-Science 0.1 和 66 题的 TB 4.0，2026 年 11 月发布的 TB 4.1 重点加固反 Reward Hacking 验证器。跨基准元数据集 **Harbor-Index 1.0** 于 2026 年 7 月发布，对应论文 `arXiv:2609.04298`。作者团队从 54 个适配基准的 6,627 道候选题目出发，经难度过滤、LLM 审计和人工审计，最终筛出 29 个基准共 82 题。

### 1.2 零依赖 Task 契约与目录规范

Harbor 能接入多套异构 RL 框架，关键在于任务格式对 `harbor` Python 包零运行时依赖。每个合法的 Harbor Task 都是一个自包含目录。训练引擎只需按约定读取 TOML 配置、启动容器并运行校验脚本，无需绑定 Harbor 的 Python 编排器：

```text title="Harbor Task 标准目录结构"
my-task/
├── task.toml            # schema_version = "1.4"：资源、网络、超时、Artifacts 与 Verifier 模式
├── instruction.md       # 给 Agent 的自然语言任务目标
├── environment/         # Dockerfile、docker-compose.yaml（多容器/sidecar）或 Apptainer.def
├── solution/            # solve.sh（Linux）或 solve.bat（Windows），Oracle 参考解
├── tests/               # test.sh（或 test.bat）、可选 tests/Dockerfile、可选 .harborignore
└── skills/              # 可选：可复用的 Agent 技能目录
```

2026 年 4 月起，规范加入了多阶段任务（Multi-step Tasks）。多阶段任务用 `steps/step-1/{instruction.md, tests/, solution/, workdir/setup.sh}` 替代单份 `instruction.md`。配置作者在 `task.toml` 中通过 `[[steps]]` 编排阶段顺序，并用 `multi_step_reward_strategy = "mean" | "final"` 指定聚合方式。

下面是一份精简的 `task.toml`（`schema_version = "1.4"`）示例，展示资源隔离、网络白名单、MCP 服务声明与分离式 Verifier 契约：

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

除 CPU、内存、磁盘与 Linux/Windows 声明外，`[environment]` 还支持 `gpus`、`gpu_types` 以及面向 GKE 的 `tpu = {type, topology}`。配置同时支持 `[environment.healthcheck]` 与 `${VAR}` 环境变量模板。配合 `.harborignore` 排除本地开发脚本和验证器单测后，单份目录即可在本地 Docker、云沙箱和集群编排器之间直接迁移。

### 1.3 四层核心抽象：Environment、Agent / ATIF、Verifier 与 Relay

在运行时侧，Harbor `v0.28.0` 将 Agent 评测与 RL 采样划分为四个正交抽象层，并由 `Job → TrialQueue → Trial` 编排执行生命周期：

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

`src/harbor/environments/base.py` 中的 `BaseEnvironment(ABC)` 只要求子类实现 9 个核心抽象方法：`type()`、`_validate_definition()`、`async start(force_build)`、`async stop(delete)`、`async upload_file()`、`async upload_dir()`、`async download_file()`、`async download_dir()` 与 `async exec(command, cwd, env, timeout_sec, user)`。基类还内置健康检查 `run_healthcheck()`、过滤下载 `download_dir_filtered()`、`attach()` 以及临时 `session_id` 和持久 `context_id`。用户可通过 `--env module.path:ClassName` 动态加载自定义后端。

`src/harbor/models/environment_type.py` 内置 41 个枚举后端，覆盖约 39 家提供方，按运行环境分为三类。

本地与超算 HPC 共 5 种，包括 `docker`、`podman`、`apple-container`、`sbx`（Docker Sandboxes）以及面向 SLURM/HPC 集群的 `singularity`。`singularity` 将 Docker 镜像转为 `.sif`，并通过容器内 FastAPI 服务执行 HTTP 命令调用。

Kubernetes 与云基础设施共 6 种，包括支持 GPU 和 TPU 切片的 `gke`、阿里云 `ack`、`openshift`、`ec2`、Azure Container Apps Sandboxes `aca-sandbox` 以及 `skypilot`。

云沙箱、MicroVM 与桌面环境超过 28 种，包括 `daytona`（含显式 `daytona-v0` / `daytona-v2`）、`modal`、`e2b`、`runloop`、`cwsandbox`（CoreWeave）、`prime`（Prime Intellect Sandboxes）、`opensandbox`、`hf-sandbox`（Hugging Face）、`novita`、`kata`、`cua-cloud`、`use-computer`、`hyperbrowser` 与 `snowflake`（Cortex Sandboxes）等。截至 `v0.28.0`，**Cloudflare 并非 Harbor 内置的 `EnvironmentType`**。部分社区资料把 SkyRL 用 Cloudflare 隧道暴露代理的做法误记为 Harbor 内置沙箱。

容器内 Agent 同时面临两项冲突需求：调用外部模型 API 需要出网，任务防作弊又要求断网。对此，Harbor 社区提出了 **ASP（Agent Sandbox Protocol，RFC PR `#3023`）**。ASP 把 Agent Harness 的推理循环、模型 API 调用和密钥管理留在容器外，通过 `.asp.json` 和 SSH 通道操纵容器内的文件系统与 Shell。这样即可完全切断沙箱出网，同时保持模型调用不断开。

#### 2. `BaseAgent` / `BaseInstalledAgent` 与 ATIF 轨迹协议

Agent 层分为两个基类。

`BaseAgent` 运行在宿主机或控制面，通过 `BaseEnvironment` 远程驱动沙箱。内置实现包括 `terminus-2`、`oracle`、`nop`、`computer-1`、`dspy-rlm` 以及自定义 RL 循环。子类通过 `AgentCapabilities` 声明是否支持 `atif`、`resume`、`handoff` 与 `windows` 等能力。

`BaseInstalledAgent` 安装并运行在**容器内部**，面向真实 CLI Coding Agent。它的生命周期按固定顺序分为四步：`install(environment)` 负责安装依赖（预构建镜像可通过 `--ak skip_install=true` 跳过），`configure(environment)` 每次试跑均会执行以注入凭证、MCP 服务与运行脚本，`run(...)` 区分 `exec_as_root` 与 `exec_as_agent` 执行任务，最后由 `populate_context_post_run(context)` 回填上下文。

截至 `v0.28.0`，`AgentName` 枚举已预集成 **53 个 Agent**，覆盖 `claude-code`、`codex`、`openhands`、`opencode`、`mini-swe-agent`、`swe-agent`、`gemini-cli`、`copilot-cli`、`cursor-cli`、`aider`、`deepseek-harness`、`qwen-coder`、`kimi-cli` 与 `nemo-agent` 等。命令行还可通过 **ACP Registry**（`--agent acp:<agent_id>`）拉起 36 个以上遵循 Agent Client Protocol 的外部代理。

为了让 SFT 与在线 RL 直接消费不同 Harness 的日志，Harbor 定义了 **ATIF（Agent Trajectory Interchange Format，RFC 0001）**。当前稳定版本为 **ATIF-v1.8**，落盘文件为 `agent/trajectory.json`。以下四个字段直接关系到 RL 能否避免 retokenization 漂移：

- `Step.metrics` 中的 `prompt_token_ids`、`completion_token_ids` 与 `logprobs` 直接保存推理引擎采样的精确 token 序列与 logprobs，避免训练前再次调用 chat template 分词引发边界错位。
- `Step.is_copied_context` 于 v1.5 引入，用来标记因上下文续跑或压缩复制进来的历史摘要轮，防止 SFT 与 RL 训练器对已训步骤重复计算梯度。
- `Step.llm_call_count` 于 v1.7 引入，配合 `subagent_trajectories` 在 `llm_call_count = 0` 时标出确定性非模型调度步骤，同时保留子 Agent 分支轨迹。
- `AgentContext` 的 `RolloutDetail.extra: dict[str, list[Any]]` 为 MoE RL 预留了逐轮扩展字典。源码注释明确给出 `{"routed_experts": [...]}` 示例，用于对接 R3 路由回放。

为了表示回退、分支、上下文压缩与后台子任务，Harbor 正通过 RFC 0004 和独立仓库 `harbor-framework/atif`（`atif==2.0.0rc1`）推进 **ATIF v2.0**。它采用双模态 NDJSON 格式，由防崩溃的实时追加事件流 `.atif-e.jsonl` 与确定性归并后的分析轨迹 `.atif.jsonl` 组成，直接表达非线性 DAG 结构。目前 NVIDIA NeMo Agent Toolkit（`nat.atif`）、SkyRL、Arize Phoenix 与 Comet Opik 均已接纳 ATIF。

#### 3. Verifier 沙箱隔离、反作弊工具链与 `error_policy`

早期共享容器判分（`environment_mode = "shared"`）虽然在 Agent 退出后才把 `tests/` 上传至 `/tests/`，但失控或恶意 Agent 仍可能提前篡改系统二进制、留下后台守护进程，或在 `/logs/verifier/` 预置伪造文件。

2026 年 5 月起，Harbor 引入 **Separate Verifier Sandbox**，并设为 `harbor task init` 的默认模式：

1. 清理旧 reward 文件 `_remove_reward_files()`，并停止主服务进程。
2. 仅按 `task.toml` 声明的 `artifacts` 路径快照产物，同时**强制剔除符号链接（symlink）与命名管道（FIFO）**，防止路径穿越与篡改。
3. **销毁 Agent 沙箱**。
4. 启动全新的独立校验沙箱，将产物拷回原路径并运行 `/tests/test.sh`。校验镜像按 `[verifier.environment].docker_image` → `tests/Dockerfile` / `docker-compose.yaml` → 干净 Agent 基础镜像的优先级选取。

这种隔离同时支持 `harbor regrade`。如果团队发现某道题的测试脚本漏判或存在漏洞，可以直接拿已保存的产物快照运行新版 Verifier 重算分数，无需重跑 Agent。

Verifier 回传 reward 使用两类文件：`/logs/verifier/reward.txt` 保存单个二元 `0/1` 或连续浮点标量，`/logs/verifier/reward.json` 保存多维连续指标字典。两者同时存在时 `reward.json` 优先，两者皆缺失则抛出 `RewardFileNotFoundError`。针对复杂多维判分，官方提供 `harbor-rewardkit`，内置 20 余种文件、命令、HTTP、图像与轨迹判据，支持加权部分分、非特权隔离执行和声明式 TOML 裁判配置。任务入库前，团队可运行 `harbor lint`（静态检查 `agent-image-test-leak`、`shared-verifier`、`compose-privileged`、`compose-writable-bind-mount` 与 `unpinned-image` 等规则）和 `harbor check`（11 项 rubric 自动化审计）拦截常见漏洞。

面向 RL 训练，2026 年 11 月合入的 **`error_policy.py`** 将全部运行时异常映射为三元组 `(should_retry, should_grade, has_valid_reward)`，并将有效性写入 `result.reward_valid`：

| 异常类别 | 代表性异常 | `(retry, grade, reward_valid)` | RL 训练器处理方式 |
| :--- | :--- | :---: | :--- |
| **模型能力失败** | `AgentTimeoutError`、`ContextWindowExceededError`、`NonZeroAgentExitCodeError` | `(False, True, True)` | 正常判分并保留 0 分或部分分，进入梯度更新 |
| **沙箱与基建故障** | `EnvironmentStartTimeoutError`、`SandboxBuildFailedError`、`SandboxLikelyOutOfMemoryError` | `(True, False, False)` | 按 `RetryConfig` 指数退避重试，**严禁计入 RL 梯度** |
| **外部推理 API 波动** | `ApiRateLimitError`、`ApiOverloadedError` | `(True, True, False)` | 触发重试，避免把限流误判为策略退化 |

这套协议把「模型未能解题」和「容器 OOM 或镜像拉取超时」分开，防止基建抖动把伪零分混入 GRPO 组内统计。

#### 4. Harbor Server 与出站 WebSocket Relay

调度层通过 `Job → TrialQueue → SingleStepTrial / MultiStepTrial` 展开 `(tasks × agents × n_samples)` 并发队列。JobConfig v2 已将 `n_concurrent_trials`、`retry` 与 `n_samples` 提升至顶层配置，同时支持断点续跑、`harbor run --diff` 增量运行与 `--record` 录制回放。

2026 年 11 月新增的 `harbor serve`（默认端口 `8390`）将调度器常驻化。服务对外暴露 HTTP API、`--server` CLI、Python SDK（`Harbor` / `AsyncHarbor`）与 MCP 控制面，支持训练循环按单条 rollout 粒度提交、暂停、取消或重试。

连接公有云沙箱与内网 GPU 集群的组件是 **Relay Server**，支持自建 `harbor serve --relay-url` 与 Harbor Hub 托管的 Hosted Relay：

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
    Note over Engine,Trainer: 按 rollout_id 拼接轨迹与 reward，过滤 reward_valid=false 后更新
```

训练集群只需向 Relay 主动发起一条**出站 WebSocket 连接**，无需暴露公网入站端口或维护反向代理。每次转发模型调用时，Relay 注入 rollout-scoped token 并拼接 `/r/rollout_id/{rid}/request_id/{req_id}/...` 路径。训练侧捕获代理据此记录精确 token IDs 与 logprobs。分离式 Verifier 完成判分后，异步训练器按 `rollout_id` 拼接轨迹与 reward，并丢弃 `reward_valid=false` 的基建失败样本。

### 1.4 Harbor Hub：从 Git 仓库漂移到内容寻址软件包

2026 年 12 月 15 日 GA 的 **Harbor Hub**（`hub.harborframework.com`）将任务规范扩展为环境包管理与托管执行平台，解决用 Git 仓库分发任务时的版本漂移与复现失真问题。

在版本锁定层面，原子发布单位是 Task（`org/task`）。Dataset（`org/dataset`）通过 `dataset.toml` 锁定每个 Task 的 **content-hash digest**、revision 编号与语义标签（如 `@4.0.0`），并可附带 `official-config.yaml` 固定评测参数。仓库默认私有，支持通过 `harbor task/dataset share` 执行组织级共享。

在作业托管层面，`harbor run --upload` 与 `harbor upload` 自动上传完整 Trial 结果与 ATIF 轨迹。团队可随时通过 `harbor trial download --trajectory` 拉回数据做离线 SFT 或错误分析。

在托管执行层面，用户可通过 CLI（`harbor run --launch`）、REST API（`POST /job-submit`）或 OAuth MCP 调度最高 1,000 路并发的云沙箱。平台内置 `gateway` / `direct` 凭证代理、托管 `regrade --launch` 与 Hosted Relay。默认排行榜只接受通过 `--launch --add-leaderboard` 且符合 `official-config.yaml` 的云端实跑记录，拒绝本地手动上传，确保每行榜单分数都可回溯到原始 Trial。

同时，本地目录、Git 仓库（`--repo org/repo`）和自定义 `registry.json` 与 Harbor Hub 保持同级兼容，没有平台绑定限制。

截至 2026 年 12 月，社区已沉淀 **85 个基准适配器**（`harbor-framework/adapters`）与 **103 个数据集目录**（`harbor-framework/harbor-datasets`）：

| 任务领域 | 代表性基准与开源训练集 |
| :--- | :--- |
| **代码与软件工程** | SWE-bench Verified（500）/ Multilingual（300）/ Pro（731）、SWE-Lancer Diamond（463）、SWT-Bench Verified（433）、FeatureBench（200）、CooperBench（652）、CodeContests（9,644）、CRUST-bench、AlgoTune、GSO、SWE-Atlas |
| **终端、GUI 与企业场景** | Terminal-Bench 2.0–4.1、Harbor-Index 1.0、OSWorld、GAIA / GAIA2、TheAgentCompany、Tau3-Bench、BFCL（3,641）、SpreadsheetBench Verified（400）、DevOpsGym、CyberGym、BountyBench、OTel-Bench、FinanceAgent |
| **科学与推理** | BixBench（205）、LAB-Bench（181）、ScienceAgentBench、ReplicationBench、ResearchCodeBench、MedAgentBench（300）、GPQA Diamond、HLE、ARC-AGI-2 |
| **合成与开源 RL 训练集** | `termigen-environments@1.0`（3,566 个已验证终端容器）、`seta-env@1.0`（1,376 题）、`vmax-tasks@1.0`（1,043 题）、Abundant AI `SWE-gen-{JS,Java,Rust,Go,Cpp}`（每语言 1,000 题）、`openthoughts-tblite@2.0`、`nvidia/Nemotron-Terminal-Synthetic-Tasks` |

![Harbor Task 目录契约、分离式 Verifier 沙箱与 Harbor Hub / Relay 链路架构](./assets/harbor-task-hub-lifecycle.svg)

---

## 2. 主流开源 RL 框架与前沿系统的 Harbor 接入方式

横向对照 2026 年下半年的开源 RL 框架与实验室系统，Harbor 的接入方式落入**三种架构拓扑**。

第一种是**拓扑 A：黑盒 Harness + TITO 捕获网关**，也是当前最常见的方案。外部 CLI Agent（如 `claude-code`、`codex`、`opencode`、`mini-swe-agent`、`terminus-2`）继续运行在文本 API 空间，无需改动。训练侧部署带会话状态的 OpenAI / Anthropic 兼容代理（Gateway 或 Session Server）。代理在第 0 轮渲染 chat template，后续轮次直接复用推理引擎返回的 token IDs，只对新增工具输出做增量分词。遇到上下文压缩、重试或子 Agent 时，代理在本地维护前缀树或图结构。代表实现包括 Uni-Agent Gateway、Miles Session Server v1/v2、SkyRL `skycap`、Tinker Capture Proxy、rLLM Gateway 与 OpenEnv `TrainingTrace`。

第二种是**拓扑 B：进程内 `Trial.run()` + Harness 侧导出**。RL 采样 Worker 在进程内直接调用 Harbor 的 `Trial.run()`，并依靠 Harbor 的 `collect_rollout_details` 返回每轮 token 序列。这种方案代码最简单，但假设历史轨迹严格线性、不存在上下文摘要改写。一旦接入会主动压缩历史或拉起子 Agent 的真实 Harness，轨迹就会断裂。代表实现包括 SkyRL 初代 `HarborGenerator` 与已关闭的 `verl#6444`。

第三种是**拓扑 C：Harbor 作为 Task IR + 集群原生编排器**。平台和超大规模集群复用 Harbor 的目录规范、容器构建和 Verifier / Oracle 语义作为中间表示（IR），但绕开 Harbor 的 Python CLI 编排器。集群调度器、Ray 分片服务或 VM 池直接消费任务目录并接管推理网关。代表实现包括 MiniMax-M4（AFlow / MSynth / Mill）、NVIDIA NeMo Gym `environment_servers/harbor/` 与 Prime `verifiers` `HarborTaskset`。

![主流开源 RL 框架与前沿系统接入 Harbor 的三种架构拓扑对比](./assets/harbor-rl-integration-topologies.svg)

下表汇总了截至 2026 年 12 月核验的十套框架与系统的接入实现：

| 框架 / 系统 | 仓库 / 维护方 | Harbor 接入现状 | 所属拓扑 | Token / Logprob 捕获（TITO） | 训推栈 | 沙箱与调度方式 |
| :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| **verl + Uni-Agent** | `verl-project/verl` + `uni-agent` | 官方 Gateway Rollout 与评测（`#117`/`#252`/`#291`），端到端 RL 配方在 `#60`，核心整合在 RFC `#9221` | **A** | Gateway `MessageCodec` 增量分词与合并 + `topk_log_probs` + R3 路由 | vLLM / SGLang + verl（FSDP / Megatron / VeOmni） | Harbor `docker`/`modal`/`e2b` + Agent Aware Router + Mooncake L2 KV + `colocate_async` |
| **NVIDIA NeMo RL + Gym** | `NVIDIA-NeMo/RL` + `Gym` | 官方原生 `environment_servers/harbor/`，`#4148`/`#4717` 推进整轨迹与直连 vLLM 捕获 | **C**（向 A 补齐直连 TITO） | 当前经 vLLM `/tokenize` + `_ng_model_sampling`（`#5030`）+ `top_logprobs`，`#4717` 拟绕代理采 fp32 logprobs | vLLM HTTP + Megatron / FSDP2（GRPO / MOPD） | 无 GPU 占用 CPU 环境服 + 多机 `NemoGym` Ray Actor（`STRICT_SPREAD`），支持 Docker / OpenSandbox / Singularity |
| **Miles** | `radixark/miles`（RadixArk / SGLang 核心） | **官方 3 种模式**，含持续维护的 `harbor-miles-v0.20.0` 分支 | **A**（含进程内 `Trial.run()` 拉起） | **Session Server v1/v2 追加式前缀树** + `FIXED_TEMPLATE` 校验矩阵 + R3 + Score Centering | SGLang + Megatron-LM（默认）/ FSDP2 / TorchTitan | Agent-Server（Docker/Daytona）、In-Process `subproc`（E2B/Modal/Daytona/Novita/`aenv`）、Multi-LoRA Tinker |
| **slime（+ HarborRL）** | `THUDM/slime` + `datamllab/HarborRL` | 上游 `THUDM/slime` 主干**无**合入（`#1154` 已关），社区衍生出 `Miles` 与 `HarborRL` | 上游自建适配，`HarborRL` 为 **A** | 上游 `slime/agent/adapters` 发 `input_ids` + `X-SMG-Routing-Key` + `TrajectoryManager` | SGLang + Megatron-LM / FSDP + Ray | 上游示例接 Sunabako，`HarborRL` 支持 Docker 与单向防火墙 pull 模式 OpenSandbox Hub |
| **MiniMax-M4** | MiniMax（`arXiv:2612.11484` / Forge V2.0） | 规模化采用 Harbor 三元组与 Oracle，AFlow 顶层原生读取 Harbor / Uni-Agent Schema | **C + A** | 逐比特训推对齐（95.64% E2E）+ **Tree-MSA**（1.77× 提速）+ 网关侧边调用过滤 | 自研共址 EPD Rollout + Fast MegaEngine + Trainer（CISPO / MOPD） | 日均百万沙箱 + 40+ Harness 组合 + 5s 预测式 P/D 热切换 |
| **SkyRL** | `skyrl-project/SkyRL`（NovaSky） | 官方双代并存：Gen-1 `HarborGenerator` → Gen-2 **`harbor_skycap`**（`#2307`/`#2741`） | **B → A** | `skycap` 构造 `MessageGraph` 树形轨迹 + top-k support logprobs（`#2485`）+ `train_paths` 选择 | vLLM（`VLLMRouter` `consistent_hash` + `cache_salt`）+ FSDP / Megatron | Daytona / Modal / Docker，`cloudflare` 隧道或 `external_host` 暴露代理 |
| **Prime-RL + verifiers** | `PrimeIntellect-ai/prime-rl` + `verifiers` | 官方 `verifiers[harbor]` `HarborTaskset`（`prime-rl#2917`） | **C** | `verifiers` + `prime-rl` 异步 token/logprob 捕获 | vLLM / SGLang + `prime-rl`（FSDP2 Async RL） | Docker / Prime VM，翻译 `network_mode` 至托管工具白名单 + `ignore_timeouts=true` |
| **Tinker** | `thinking-machines-lab/tinker-cookbook` | 官方 `harbor_rl` 与多轮 OPD，PR `#1062` 原生接入 `harbor_hub=true` Relay | **A**（出站 Relay） | Capture Proxy 按 rollout ID 直接从 Tinker API 采 tokens 与 logprobs | Tinker 托管训推 API（PPO / GRPO / OPD） | Harbor Hub 托管沙箱或 Modal / Daytona，零内网穿透 |
| **rLLM** | `rllm-org/rllm` | 官方 `rllm/integrations/harbor/` + `examples/harbor_swe/`（`#617`–`#887`） | **A** | `rllm-model-gateway` 训练期捕获 + `atif_trajectory_bridge.py` 评测调试 | Tinker（异步）或 verl / vLLM | Modal（真实 Dockerfile 构建 `#830`）/ Daytona / Docker |
| **TRL + OpenEnv** | `huggingface/trl` + `openenv/OpenEnv` | 官方实验黑盒路径：`openenv harbor serve` + `HarnessAsyncGRPOTrainer`（`#8609`–`#8669`） | **A** | 框架无关 `TrainingTrace`（引擎 token IDs + logps + `top_logps` + 混合 `loss_mask`） | vLLM / SGLang（含 `--vllm-lora` 同步）+ TRL | 15 Harness × 23 Harbor 沙箱（含 HF Sandboxes `tar` 补丁 `#8609`） |

### 2.1 verl（Uni-Agent）：从独立子项目到核心网关回流

2026 年 5 月，社区曾提交直接修改 `verl` 核心的 PR **`verl-project/verl#6444`**。该 PR 在 `verl/experimental/agentic_rl_harbor/` 中编写了 `HarborAgentLoop`，用 `_build_step_wise`、`_merge_stepwise` 与 `qwen3_acc_thinking.jinja2` 对接 `fully_async_policy`。核心维护者随后关闭了该 PR，将复杂多轮 Agentic RL 统一放到同年 5 月启动的官方子项目 **`verl-project/uni-agent`** 中。

在 `uni-agent` 仓库中，Harbor 接入分三步落地。2026 年 8 月的 PR `#117` 引入 Harbor CLI 评测支持。10 月的 PR `#252` 补齐 Terminus-2 与 OpenHands 的 Gateway Rollout 配方，实测 `Qwen3.6-35B-A3B` 在 SWE-bench Verified 达到 **69.8**，`GLM-5.2-733B-A40B` 在 Terminal-Bench 2.1 达到 **67.4**。随后的 PR `#291` 新增 `add_model_host_to_allowlist` 并透传 `--allow-agent-host`，解决白名单网络下容器连不上宿主机代理的问题，同时补充了 DeepSeek V4 模板支持。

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

具体实现包含三项关键处理。

在多协议环境变量注入上，`uni_agent/tasks/harbor/task.py` 启动子进程时会把当前会话的网关地址同时写入 `LLM_BASE_URL`、`OPENAI_BASE_URL`、`OPENAI_API_BASE`、`HOSTED_VLLM_API_BASE` 与 `ANTHROPIC_BASE_URL`。配置同时要求模型名附带 `hosted_vllm/` 前缀，确保 Harbor 内部的 LiteLLM 走托管 vLLM 模式而不误连公网。

在 Gateway TITO 与分支治理上，`MessageCodec` 增量编码工具返回并合并连续 token 为 `(prompt_ids, response_ids, response_mask)`。网关可选抓取 `response_topk_ids` 与 `response_topk_log_probs` 供 [Score Centering](/post/score-centering-off-policy-rl-gradient) 使用，并记录 R3 MoE 路由元数据。面对 Claude Code 多子代理或上下文压缩，Gateway 通过 `x-claude-code-session-id`、`agent-id` 与 `parent-agent-id` 维护 `AgentContext`，再配合 `enable_last_assistant_rollback` 和 `trajectory_selection`（`all`、`longest` 或自定义）筛选入训轨迹。

在底层系统联动上，按 `docs/source/concepts/rl-systems.md` 的设计，Gateway 精确前缀与 **Agent Aware Router 和 Mooncake 主机 DRAM L2 KV 缓存** 协同工作以降低多轮重算。调度层结合 `colocate_async` / `hybrid_async` 在跨权重同步期间保持沙箱存活做 partial rollout，在 128K / 200 轮任务上相比同步训练提速 2.98×–3.2×。系统还配套了 **Laminar** 无屏障权重中继与 **VeOmni** 在线 QAT 权重同步。

从当前源码看，这套接入仍偏评测优先。`uni_agent/tasks/harbor/task.py` 中 `HarborTaskConfig` 的注释仍标为 `Configuration for one evaluation-only Harbor CLI trial`。仓库自带的 `examples/quickstart/harbor/run_infer_*.sh` 调用 `parallel_infer_verl.py`，完整 Harbor RL 训练配方仍跟踪在开放 Issue **`uni-agent#60`** 中。同时，`verl` 核心层已提出 **`verl-project/verl#9221`**。该 RFC 参考 MiniMax Forge V2.0 抽离 AFlow 的边界，提议把 `uni-agent` 贴近训练器的 `gateway/`、`framework/` 与 `agent_aware_router/` 并回 `verl/agent/` 核心。按此方案，`uni-agent` 将剥离对 `verl` 的导入依赖，收敛为独立 Agent 运行时，通过版本化协议对接进程内插件或类似 Miles 的远端 `/run` 服务。

### 2.2 NVIDIA NeMo RL + NeMo Gym：CPU 环境服与 Ray 分片解耦

NVIDIA 将 CPU 环境控制面与 GPU 训推面拆分为两个独立层。

#### NeMo Gym CPU 环境服务

`NVIDIA-NeMo/Gym` 的 `environment_servers/harbor/` 提供了格式原生的 Harbor Environment Server，完全运行在 CPU 上、不占 GPU 显存。PR `#4826` 废弃了早期的薄包装 `harbor_agent`。该服务直接解析本地 Harbor 目录和 `harbor:` Hub 数据集，单条 Episode 按五步生命周期顺序执行：

- `Seed` 校验任务目录摘要，启动单容器或 Docker Compose 容器组（PR `#4689`，覆盖 Docker、OpenSandbox 与 Singularity），并执行 Dockerfile 的 `RUN`、`ENTRYPOINT` 与健康检查。
- `Activate` 打开 Agent Server 会话，支持容器内的 `codex_agent`、`opencode_agent`、`claude_code_agent`、`pi_agent`、`miniswe_sandboxed_agent` 以及宿主机驱动的 `terminus_2_sandboxed_agent` 和 `harbor_oracle_agent`，同时透传任务声明的 MCP 服务（PR `#6292`）与多阶段 `[[steps]]`（PR `#4819`）。
- `Close` 结束会话并将轨迹落盘至 `/logs/agent/trajectory.json`。
- `Verify` 按配置在共享或分离式 Verifier 沙箱（PR `#6566`）中运行 `/tests`，读取 `reward.json` 或 `reward.txt`。
- `Cleanup` 销毁沙箱与临时资源。

#### NeMo RL 训推调度与 TITO 演进

`NVIDIA-NeMo/RL` 启动数据并行的 vLLM HTTP Worker（暴露 `/v1/chat/completions` 与 `/tokenize`），以及按 `STRICT_SPREAD` 分散到多节点的 `NemoGym` Ray Actor，分片数由 `env.nemo_gym.shards` 控制。物化后的样本按 `task_id.taskset` 路由至 `harbor`，也可通过 `multi_harness.routes` 混合多个 Harness。样本以乱序流式方式回传给 Megatron 或 FSDP2 的 GRPO / MOPD 训练器。PR `#4245` 引入的单调递增 `_ng_task_index` 保障了断点恢复不丢不重。

在 TITO 与采样控制上，PR `#5030` 注入逐 rollout 的 `_ng_model_sampling` 参数。网关自动跳过标记 `x-ng-sampling: null` 的非训练裁判调用，并固定回传 `top_logprobs` 支撑 Score Centering。当前主干仍经由 Gym Model Server 做 Responses 与 Chat Completions 转换，再调用 vLLM `/tokenize` 回溯 token IDs。社区正推进两个 PR 去掉这层转换。PR **`#4148`** 将整条 Episode 捕获升级为兼容子代理与上下文压缩的 exact-call 树形结构。PR **`#4717`** 绕过 Gym 模型代理，直接在 vLLM Worker 内部累积 float32 精度的原生 token 与 logprobs。此外，PR `#4170` 跟进 FSDP2 与 NeMo Gym 下的 R3 路由回放支持。

### 2.3 Miles：三种官方接入模式与 Session Server v2 前缀树

**Miles**（`radixark/miles`）创建于 2025 年 10 月，于 2026 年 8 月发布 v0.1，由 RadixArk 与 SGLang 核心团队维护。它 fork 自 `slime` 并与 `slime` 协同演进，`THUDM/slime#2047` 已将其纳入生态。Miles 沿用 `slime` 的 SGLang、Megatron-LM（同时支持 FSDP2 与 TorchTitan）与 Ray 模块化结构。面向超大规模 MoE，它重点补强了 P2P RDMA 权重同步、NVFP4/MXFP8 训练、R3 路由回放、全异步调度与 ROCm MI355X 适配。

#### 三种官方接入模式

Miles 针对不同基础设施维护了三种官方 Harbor 接入模式。

第一种是 **Agent-Server 模式**，位于 `examples/swe-agent-harbor-docker`，面向本地 Docker 守护进程或远端 Daytona 集群。仓库提供同步 GRPO、训推分离全异步 `run-glm47-flash-agentic-async.py` 以及多机 744B MoE LoRA `run_glm52_lora_tb2_daytona.py` 配方。PR `#3917` 为 Rollout 侧 `swe_agent_function.py` 加入了带 TCP Keepalive 与连接池限制的长生命周期 `httpx` 客户端。客户端连接独立分支 **`harbor-framework/harbor@harbor-miles-v0.20.0`** 上运行的 `miles_agent_server.py`，该分支截至 2026 年 12 月 15 日仍在持续同步提交。服务端拉起沙箱、让 Agent 回连 Miles 会话 URL 并执行 Harbor 判分，再把 reward 返回训练侧。过采样截断时，`abort()` 钩子主动清理在途 Trial。

第二种是 **In-Process Cloud Sandbox 模式**，位于 `examples/experimental/harbor`，自 PR `#2806` 引入。它省去中间 Agent Server，由 `harbor_agent_function.py` 在 Rollout Worker 内构造 `TrialConfig` 并调用 `Trial.run()`。模型采样与 TITO 捕获仍统一走 Miles Session Server。为防止单条长尾 Trial 阻塞主事件循环，PR `#3717` 引入 `subproc` 子进程隔离，让每条 Trial 独占子进程。云后端覆盖 E2B、Modal、Daytona、Novita（PR `#4435`）以及 **AgentENV**（`aenv` CLI，PR `#4797`）。`aenv` 补齐了 E2B 无法原生构建含 `COPY` / `ADD` 多阶段 Dockerfile 的限制。配套运维机制还包括启动期 `preflight()` 预检（PR `#4801`）、CPU 配额策略 `HARBOR_CPU_ENFORCEMENT_POLICY`（PR `#3345`）、E2B 试后强制关停（PR `#4756`）和 Daytona 孤儿容器回收（PR `#3215`）。

第三种是 **Multi-LoRA Tinker 模式**，位于 `examples/multi_lora/harbor_tinker`，由 PR `#3682` 与 `#3684` 引入。Miles 自身暴露兼容 Tinker 协议的多 LoRA 网关，例如 4 卡训练加 4 卡采样 H200 运行 `Qwen3.6-35B-A3B` LoRA rank 16。`tinker_agent` 经捕获代理在 E2B 沙箱中执行 Terminal-Bench 2，再直接以 PPO 更新 LoRA 权重。

#### Session Server v2 前缀树与 `FIXED_TEMPLATE` 校验矩阵

Miles 的核心捕获层是 **Session Server 与 TITO 校验矩阵**，文档见 `docs/user-guide/agentic-rollout.md`。

在 Token 所有权与树管理上，Agent 照常发送完整 `messages` 历史，Session Server 拒绝调用方传入 `input_ids` 并返回 HTTP 400。第 0 轮渲染初始 `input_ids` 后，服务端把 SGLang 返回的 `(prompt_ids, output_token_ids, logprobs)` 存为检查点。后续轮次从最长匹配前缀检查点出发，**只对新增工具输出后缀做增量分词**。v1 最多支持 1 轮尾部回滚，**v2 改为追加式前缀树（Append-Only Prefix Tree）**。遇到历史改写、上下文压缩或重试时，v2 直接从最深公共前缀分叉而不覆盖旧节点。训练前，可插拔的 `--session-sample-picker-path`（如 `drop_rolled_back_leaves`、`drop_same_prompt_retries`）筛出最终入训的叶子路径。PR `#5208` 新增 `--session-fit-max-seq-len`，逼近上下文上限时收紧单轮 `max_tokens` 或返回 400，防止 SGLang 静默截断破坏 token 对齐。

在模板验证上，不同模型族的 Chat Template 在工具调用末尾、思考块闭合与连续同角色消息拼接上差异明显。Miles 维护的 `--tito-model` 注册表覆盖 Qwen3/3.5/3.6/3.8、GLM-4.7/5/5.2/5.3、Nemotron 3、Kimi K2.5–K3.1、MiniMax M2.5/M2.7 与 DeepSeek-V3.2/V4/V4.1。每个模型族入库前都必须通过两道验证：CPU 模板单测 `verify_chat_template.py`，以及依次检查 `spec`、`truncate` 与 `normal` 的三阶段 GPU 校验 `verify_session_tito_tokenizer.py`。运行时还配套三项保护机制：`roles_after_tool_call` 续接守卫、截断轮次的零掩码闭合 token（`loss_mask = 0`），以及用于容忍工具参数 JSON 键序重排的 `--session-message-matcher`（支持 `strict`、`loose_tool_call` 与 `role_content_only`）。

Miles 团队在 8–32 张 MI355X 上用 `Qwen3-30B-A3B` 跑满 384 路并发 SWE 轨迹时，记录了四类典型故障。第一类是 PR `#920` 记录的 **TITO Prefill 风暴**：大批长前缀同时回涌抢占 GPU 算力，把并发 Decode 拖入 `httpx.ReadTimeout`。第二类是连接池打满与超长截断边界（PR `#3916`、`#3917`、`#3918`、`#3920`），推动代码新增 `mask_truncated_zero_reward`。第三类是 PR `#3113` 暴露的严格门禁误拦截，当模型输出非常规 EOS 时会触发误判。第四类是超时层级倒置：Harbor 的 `--agent-timeout`（如 `5400s`）必须严格短于客户端 `AGENT_TRIAL_TIMEOUT`（默认 `7200s`），否则客户端提前掐断会中止整组 GRPO 并遗留孤儿沙箱。

### 2.4 slime 及其衍生生态：主干解耦与两条 Harbor 落地分支

围绕 `THUDM/slime` 存在不少二次转述偏差，核验 2026 年 12 月源码后需要区分三条线。

第一条线是上游 `THUDM/slime` 主干，目前**没有**合入原生 Harbor 接入。早期针对 TB 1.0 `tb run` 的评测 PR **`#1154`** 把 TB 2.0 `harbor run` 留作 TODO，已于 2026 年 1 月关闭。上游 `slime` 在 `slime/agent/`（PR `#1923`、`#2005`、`#2124`、`#2161`）构建了通用代理适配层。训练任务通过 `--custom-generate-function-path` 与 `AnthropicAdapter` / `OpenAIAdapter` 直接向 SGLang 发送 `input_ids` 和 `return_logprob=True`。路由层依靠 `X-SMG-Routing-Key` 与 PR `#1588` 的 `--router-policy consistent_hashing` 保持 [SGLang Radix KV Cache](/post/sglang-radix-kv-cache) 亲和性。多分支轨迹由节点式 `TrajectoryManager` 按同一 `rollout_id` 切分为 `subagent`、压缩前 `wipe` 与 `final` 样本段。主干自带的 `examples/coding_agent_rl` 对接的是 Sunabako 沙箱，而非 Harbor。

第二条线是基于 slime 衍生的两条 Harbor 分支。一条是上节介绍的 **`radixark/miles`**。另一条是 2026 年 10 月开源的 MIT 协议项目 **`datamllab/HarborRL`**，直接在 Slime 的 Rollout Hook 上挂接 200+ Harbor 任务与 40+ Harness。针对 GPU 节点无公网入口、位于单向防火墙后的集群拓扑，它额外实现了 OpenSandbox Hub 远端 Worker 的 **pull 拉取模式**与持续 logprob 一致性检测。

第三条线涉及 GLM-5 技术报告的准确边界。智谱 GLM-5（`arXiv:2602.15763`）基于 `slime` 构建了异步 RL 流水线与覆盖上万个 SWE 和终端环境的 `Multi-Task Rollout Orchestrator`，并在 Terminal-Bench 上完成了评测。但是，该技术报告正文**并未**声明其内部训练环境采用 Harbor 格式，不能把外部转述当作一手事实。

### 2.5 MiniMax-M4：超大规模集群如何复用 Harbor 契约并替换 Python 编排器

本站 [MiniMax-M4 后训练与 RL 设计](/post/minimax-m4-rl-mopd-forge) 的 §4.1–§4.2 和 §5.5 已介绍 MSynth 的四通道合成、Mill 的四阶段上下文隔离精炼以及 Forge V2.0 底座细节。放在 Harbor 接入拓扑中看，M4 代表**拓扑 C 在万卡集群下的形态**：只采纳 Harbor 的声明式任务格式与 Oracle 校验语义，完全替换上游 Python 编排层。

按技术报告 `arXiv:2612.11484` 与 2026 年 12 月 4 日发布的 *Forge V2.0* 博客，这套分工落在三个层面上。

在数据与验真层，MSynth 将 Coding、Cowork、Computer Use 与 Cybersecurity 四个领域的合成和回放任务统一封装为标准 Harbor 三元组 `(Query, World, Verifier)`。Mill 在第二阶段的确定性机械门禁中直接调用 Harbor Oracle，强制验证参考解双跑通过、空操作必败、所有单需求 trap 必败、所有盲写 alternative 必过。这使内部数据资产与外部基准共用同一种描述格式。

在任务抽象层，AFlow 顶层 Task Representation Layer 原生解析 **Harbor、Uni-Agent 与 AFlow** 三种任务格式，外部基准几乎无需改造即可接入集群。中间层将黑盒或白盒 `Agent` 与容器沙箱、虚拟桌面、数据库、判分器等 `Service` 解耦。底层 Runtime Layer 支撑 40 多种 Harness 与任务组合以及**日均数百万个沙箱实例**，涵盖双 Agent 协作与红蓝对抗靶场等多 Worker 共享拓扑。

在万卡运行面，绕开上游 Python 编排器的原因在于瓶颈已经转移到集群级数据面调度。在 2.74T 参数、1M 上下文规模下，AFlow 网关负责剥离压缩与摘要等侧边调用。**Tree-MSA** 采用重路径优先前缀树打包，在频繁压缩与分叉轨迹上获得 **1.77×** 训练提速。系统同时维持 **95.64%** 端到端效率的逐比特训推对齐，并依赖全局会话表与 5 秒级轨迹预测器执行原位 P/D 热切换。这些调度机制属于训练引擎核心，超出了任务格式标准的职责边界。

### 2.6 其他五套已验证开源系统的接入实现

2026 年下半年还有五个开源项目完成了可复现的 Harbor 接入，各自解决了一批具体集成问题。

#### SkyRL（`skyrl-project/SkyRL`）

SkyRL 展示了从拓扑 B 向拓扑 A 的迁移过程。2026 年 2 月发布的初代 `HarborGenerator` 在进程内调用 `Trial.run()`，依靠 `X-Session-ID` 在 `VLLMRouter` 上做一致性哈希绑定，并用随权重版本刷新的 `cache_salt` 隔离异步前缀缓存。Mercor 曾基于这套方案在 APEX-Agents 上训练了 397B 知识工作 Agent。

然而，初代方案依赖 `collect_rollout_details`，遇到上下文摘要就会断裂。9–12 月推出的第二代 **`harbor_skycap`**（PR `#2307`、`#2485`、`#2741`）不再改动 Harbor 文本流，而是全部通过 `skycap` 捕获代理构造 **`MessageGraph`** 树形轨迹。调用方可通过 `skycap.train_paths` 选择 `all`、`final` 或自定义路径，同时获取 top-k support logprobs。网络侧通过 `cloudflare` 隧道或 `external_host`（frp 或公网机）向远端 Daytona / Modal 沙箱暴露仅限 Harness 访问的路由。

#### Prime-RL 与 `verifiers`（`PrimeIntellect-ai`）

`verifiers[harbor]` 将 Harbor 目录封装为标准 `HarborTaskset`，直接复用 `SingleAgentEnv`、`BestOfNEnv` 与 `AgenticJudgeEnv` 并通过 PR `#2917` 接入 `prime-rl`。这套集成有三处关键默认策略。第一，默认开启 **`ignore_timeouts=true`**，避免把推理速度慢引起的 Harbor 超时误记为模型能力失败。第二，将 Harbor 的 `network_mode`（`no-network` 或 `allowlist`）**同步翻译到容器 / Prime VM 网络策略和模型托管 Web 工具的域名规则**，防止离线沙箱借托管搜索工具绕过断网限制。第三，将 `scoring.judge` 裁判调用路由回宿主机，避免裁判 API Key 进入沙箱。

#### Tinker（`thinking-machines-lab/tinker-cookbook`）

Tinker 同时提供 `harbor_rl` 与多轮在线蒸馏 `on_policy_distillation_harbor_multi_turn.py` 配方。2026 年 12 月 10 日合入的 **PR `#1062`** 支持 `harbor_hub=true`。该模式下无需部署本地服务、隧道或第三方沙箱账号，由 Harbor Hub 运行沙箱，再通过出站 WebSocket Relay 将每轮请求传回 Tinker Capture Proxy 完成采样与 reward 拼接。Tinker Issue 区还记录了三类边界故障：PR/Issue `#979` 的共享容器判分篡改、`#889` 的二进制测试夹具传输异常（导致 7 道 TB 题目归零），以及 `#943` 的重试路径沙箱泄漏。

#### rLLM（`rllm-org/rllm`）

rLLM 的集成代码位于 `rllm/integrations/harbor/` 与 `examples/harbor_swe/`（PR `#617`–`#887`），采用双轨分工。训练期通过 `rllm-model-gateway` 执行精确 TITO 捕获，评测与排障则通过 `atif_trajectory_bridge.py` 沿 `continued_trajectory_ref` 还原续跑步骤。对齐基准分数时，社区落地了三项修复。PR `#830` 将 Modal 后端改为真实 Dockerfile 构建，替代逐条 `RUN` 命令重放。PR `#813` 对齐了 Verifier 环境变量，复现 DeepSWE 44%。PR `#786` 锁定了 OpenCode 的 `--title` 参数，阻止它在 RL rollout 期间额外发起标题生成调用。

#### Hugging Face TRL 与 OpenEnv

`openenv harbor serve` 将 15 种已验证 Harness 与 23 种 Harbor 沙箱封装在 MCP `run_rollout` 工具和捕获代理之后，输出框架无关的 **`TrainingTrace`**。该结构直接携带推理引擎原生的 `prompt_token_ids`、`completion_token_ids`、`per_token_logps`、`per_token_top_logps` 与混合 `loss_mask`。TRL 的 `HarnessAsyncGRPOTrainer`（PR `#8609`–`#8669`）直接消费 `TrainingTrace` 完成零 retokenization 训练。PR `#8611` 补充了 `--vllm-lora` 增量权重同步，PR `#8609` 为 HF Sandboxes 给 Harbor `tar_transfer.py` 补上了 `--no-same-owner` 补丁。

> [!NOTE] 截至 2026 年 12 月的生态空白边界
> 核验上游主干源码与 PR 列表后确认：`inclusionAI/AReaL`、`modelscope/Trinity-RFT`、`OpenRLHF/OpenRLHF`、`OpenPipe/ART`、`microsoft/agent-lightning` 与 `withmartian/ares` 主干目前均未合入原生 Harbor 接入，社区存在 `VmaxAI/ares-vmax` 等外部衍生组合。商业托管侧，Fireworks AI Training API 的 Agentic RL Cookbook 参考 Miles Session v2 契约，采用环境本地 TITO Sidecar 适配 OpenCode、Pi 与 Mini-SWE-Agent。

---

## 3. 用 Harbor 做 RL 训练：工程收益与五类高频集成故障

### 3.1 四项实际工程收益

从后训练团队的维护成本与训练稳定性看，采纳 Harbor 契约有四项直接收益。

第一是训测同构与跨框架资产复用。任务按 `task.toml + environment/ + tests/` 组织后，既能跑公开榜验证，也能直接用于 ATIF SFT 轨迹采集，或切换到 verl、Miles、NeMo RL 与 SkyRL 跑在线 RL。团队更换训练引擎时，不必重写成百上千个容器环境。

第二是反作弊隔离与无效样本切除，直接提升组内 advantage 信噪比。在 [GRPO](/post/grpo-algorithm-mechanics) 这类无 Critic 算法里，同一题目的 $G$ 条轨迹按组内均值和标准差计算 advantage $A_i = (R_i - \bar{R}) / \sigma_R$。只要组里混进一条 Agent 绕过测试拿到的假阳性，或一条沙箱 OOM 被判零分的假阴性，整组 $G$ 条轨迹的梯度方向都会偏移。Separate Verifier Sandbox 剥离 symlink/FIFO 并在销毁 Agent 容器后独立判分，配合 `error_policy.reward_valid` 在协议层把模型失败与环境故障切开。

第三是原位黑盒 Harness 训练，降低训用分布偏移。Claude Code、Codex 与 OpenCode 等真实代理自带复杂的 system prompt、工具定义、报错恢复和上下文折叠策略。如果训练时自行搭建简化的 ReAct 循环，部署到真实 CLI 工具后会因交互分布偏移而分数下降。借助 Harbor 与 TITO 网关，策略可以直接在目标 Harness 的真实交互分布里接受在线 RL 训练。

第四是 Hub 与出站 Relay 降低了中小团队的冷启动门槛。团队无需从零维护几百个跨语言 Dockerfile，也不必自建高并发 K8s 沙箱弹性池。直接拉取 content-hash 锁版本的 Hub 任务集（如 `termigen-environments` 与 `seta-env`），配合 Hosted Relay 即可省去容易出错的跨网段穿透配置。

### 3.2 五类高频集成故障

汇总上述十套框架的 PR 与 Issue 记录，大规模 Agentic RL 团队反复遇到五类相同故障：

| 故障类别 | 真实失效表现与代表案例 | 已验证的工程解法 |
| :--- | :--- | :--- |
| **1. retokenization 漂移、压缩与侧边调用污染** | 用聊天记录重新 tokenize 破坏 token 对齐。上下文压缩、重试和子代理打断线性序列。Harness 隐式发起标题生成（`rLLM#786`）或裁判调用（`NeMo RL#5030`）混入策略梯度 | 代理侧维护追加式前缀树或 `MessageGraph`（Miles v2、SkyRL `skycap`、MiniMax Tree-MSA、`NeMo RL#4148`）。按模型族运行 CPU+GPU `FIXED_TEMPLATE` 校验与 `--session-message-matcher`（Miles）。显式屏蔽侧边调用（AFlow、`x-ng-sampling: null`、锁定 `--title`） |
| **2. 内外网不对称引发的沙箱回连失败** | 宿主机 Agent（`terminus-2`）走 localhost 或内网，而容器内 Agent（`claude-code`/`codex`）从云端 VM 回连内网 GPU 集群时常被防火墙或任务 `network_mode = "allowlist"` 拦截 | 透传 `--allow-agent-host`（`uni-agent#291`）。配置显式外部主机（Miles `--session-server-external-host`）。使用 Cloudflare/frp 隧道（SkyRL `skycap`）或单向防火墙 pull 模式（`HarborRL`）。使用**出站 WebSocket Relay**（Harbor Hub + `Tinker#1062`）或 **ASP（`PR #3023`）** 脑手分离 |
| **3. TITO Prefill 风暴与多轮 KV 缓存抖动** | 多轮 Agent 在等待编译或测试期间空闲数十秒，KV Prefix 被逐出。大批长轨迹集中回涌引发 Prefill 风暴，把同卡并发 Decode 拖入 `httpx.ReadTimeout`（`Miles#920` 384 并发实测） | 配置会话亲和一致性哈希（`X-Session-ID`、`X-SMG-Routing-Key`）与版本级 `cache_salt`。接入 Agent-Aware Router 与 Mooncake 主机 DRAM L2 KV（Uni-Agent）。采用 PD 分离与长尾快车道（Forge V2.0 / GLM-5），或跨权重同步的 partial rollout（`colocate_async`） |
| **4. 超时层级倒置、僵尸沙箱与后端行为漂移** | 客户端超时短于 Harbor `--agent-timeout` 会中止整组 GRPO 并泄漏容器（Miles）。训练器崩溃遗留云沙箱（`Miles#3215`/`#4756`、`Tinker#943`）。不同云端对多阶段 Dockerfile、`tar` 属主和二进制夹具行为不一（`rLLM#830`、`Miles#4797`、`TRL#8609`、`Tinker#889`）。托管搜索工具可能绕过 `no-network`（Prime `verifiers`） | 强约束 `harbor --agent-timeout < client timeout`。实现 `abort()` 清理与启动 `preflight()`。按云端差异选择真实构建或 `aenv`。启用分离式 Verifier 并将网络策略同步翻译到托管工具。训练期按需开启 `ignore_timeouts=true` |
| **5. 异步 + 低精度 + MoE 下的 TIM 叠乘** | 长程多轮轨迹横跨数十分钟，采样与更新存在显著 staleness。叠加 FP8/FP4 推理与 BF16 训练的离散 MoE Top-k 路由翻转后，重要性采样方差迅速放大 | 组合三项机制：**R3 路由回放**（依托 `RolloutDetail.extra["routed_experts"]`，见 [R2/R3 专题](/post/moe-rl-routing-replay-r2-r3)）、基于采样器 `top_logprobs` 的 **[Score Centering](/post/score-centering-off-policy-rl-gradient)**，以及 **QAT / 逐比特对齐**（Forge V2.0、VeOmni、Miles NVFP4/MXFP8） |

> [!WARNING] 上线初期最易触发的两类隐蔽故障
> 第一，不要在未经验证的 Chat Template 上直接运行 TITO。当 Harness 回传历史消息时重排工具调用 JSON 键序，或模型输出非默认 EOS 时，静态前缀匹配会退化为全量 retokenize 或静默偏移。这类故障不会立刻报错，却会持续破坏策略梯度。接入新模型族前，先运行 CPU 与三阶段 GPU 校验脚本，并按 Harness 行为配置 `--session-message-matcher`。
> 第二，本地 Docker 跑通的任务不能直接等同于云沙箱可用。迁到 E2B、Modal 或 HF Sandboxes 时，多阶段 `COPY`/`ADD`、`tar` 属主权限、二进制测试夹具或共享卷差异都会导致建镜失败或判分归零。开源仓库已有直接案例：Tinker `#889` 因二进制夹具传输异常使 7 道 TB 题目归零，TRL `#8609` 为 HF Sandboxes 补上 `tar --no-same-owner`，Miles `#4797` 引入 `aenv` 解决 E2B 多阶段 `COPY`/`ADD` 限制。切换沙箱后端前，必须先用 `oracle` Agent 将全量任务跑通 **100%** 作为入场门禁。

---

## 4. 技术选型边界与上线前检查项

### 4.1 按集群规模与技术栈的选型边界

运行时选型的第一条边界是集群规模。单机到几十卡团队直接运行 `harbor run`、Hosted Harbor 或进程内 `Trial.run()` 维护成本最低。进入百卡至万卡集群（如 NeMo Gym、Prime `verifiers` 与 MiniMax AFlow）后，团队应只消费 Harbor 的声明式目录契约与校验语义，把高并发容器池、长尾调度和故障摘除交给集群原生运行时。

第二条边界是网关归属。遇到上下文压缩、重试与子代理后，依赖扁平 token 列表的进程内 `Trial.run()` 容易断裂。因此，`verl#9221` 提议将 Uni-Agent Gateway 移入 `verl/agent/`，`NeMo RL#4717` 尝试直连 vLLM 采集 float32 logprobs，Miles 则将 Session Server v2 前缀树纳入核心服务。这些方案都把文本会话到精确 token 前缀树的映射直接放进 RL 数据面，并与 [Radix KV Cache](/post/sglang-radix-kv-cache) 亲和路由或前缀树打包（如 MiniMax Tree-MSA）协同运行。

结合 2026 年 12 月各仓库的代码成熟度，可按算力规模与现有技术栈选择起步路线：

| 团队画像与约束 | 推荐优先路线 | 核心理由与需提前注意的边界 |
| :--- | :--- | :--- |
| **小团队 / 科研组快速验证**<br>（单机 8 卡或托管 API，无专职容器运维） | **Tinker（`harbor_hub=true`）**、**TRL + OpenEnv** 或 **rLLM** | 借助 Harbor Hub 出站 Relay 或 `openenv harbor serve` 跳过内网穿透与 retokenization 开发，支持 LoRA 快速迭代。上线前需核算托管沙箱配额与费用，并先跑 `oracle` 验证云端建镜差异 |
| **中等算力 MoE 团队**<br>（8–64 卡，SGLang + Megatron 栈，要训真实 CLI Harness） | **Miles**（本地 Docker 选 Agent-Server，云沙箱选 In-Process `subproc`） | 官方 Harbor 配方齐全，Session Server v2 前缀树、`FIXED_TEMPLATE` 校验矩阵与 R3 / Score Centering 可直接使用。若已部署上游 `slime` 且集群位于单向防火墙后，可评估 **`datamllab/HarborRL`** 的 pull 模式 |
| **已有 `verl` 深度技术栈的团队** | **verl + Uni-Agent Gateway**（跟进 `uni-agent#60` 与 `verl#9221`） | 可复用现有 `verl` 分布式训练、Mooncake L2 KV 与 `colocate_async` 设施。但当前官方 Harbor 配方偏评测优先，上全异步 RL 需自行补齐部分训练循环编排，并留意 `verl#9221` 合入后的接口变化 |
| **重度 NVIDIA 全家桶团队**<br>（Megatron / FSDP2 + vLLM + 多机 Ray，含 MOPD 需求） | **NeMo RL + NeMo Gym**（`environment_servers/harbor/`） | CPU 环境服与 GPU 训推物理隔离，支持多机 `STRICT_SPREAD` 分片及 GRPO / [MOPD](/post/mopd-multi-teacher-on-policy-distillation) 统一流水线。若强依赖上下文压缩与直连 logprobs，需跟踪 `#4148` 与 `#4717` 的合入进度 |
| **偏 vLLM / FSDP2 的灵活研究与定制环境团队** | **SkyRL（`harbor_skycap`）** 或 **Prime-RL + `verifiers`** | 需要保留上下文摘要与自定义路径筛选时选 SkyRL `MessageGraph`。需要把 `network_mode` 同步翻译到托管工具并启用 `ignore_timeouts` 时选 Prime-RL + `verifiers` |
| **百卡至万卡自研集群团队** | **拓扑 C（MiniMax-M4 路线）**：对外兼容 Harbor 契约，对内自研编排与网关 | 零改造成本接入外部 85+ 基准与内部 Mill / Oracle 清洗管线，同时掌控前缀树打包、预测式 P/D 热切换与逐比特对齐。不要把上游 Python CLI 编排器直接拉到万卡并发 |

### 4.2 上线前的三阶段验证门禁

从单轮 RL 切入 Harbor Agentic RL 时，建议按顺序通过三道验证门禁再放量：

1. 运行 `harbor lint` 检查静态规则，并用 `oracle` Agent 验证全量任务达到 100% 通过率，提前暴露镜像构建、文件权限与 Verifier 漏洞。
2. 对目标模型族执行 TITO 模板单测并运行小并发评测，确认零 retokenization 漂移、零侧边调用污染，且 `harbor --agent-timeout` 严格短于客户端超时。
3. 开启 R3、Score Centering 与 `reward_valid` 过滤后先以小规模异步并发起训，随后逐步拉高沙箱并发，持续监控 Prefill 队列延迟与 KV 命中率。

---

## 参考文献

1. Harbor Framework Team. **[Harbor: A Framework for Evaluating and Optimizing Agents and Models in Container Environments](https://github.com/harbor-framework/harbor)**. GitHub (`v0.28.0`, Apache-2.0), 2025–2026. — Harbor 核心架构源码与接口规范出处，覆盖 `BaseEnvironment`、ATIF、分离式 Verifier、`error_policy` 与 Relay Server。
2. Harbor Team. **[Harbor Official Documentation](https://docs.harborframework.com/core-concepts)** & **[Harbor Hub](https://hub.harborframework.com/)**. Official Docs & Platform, 2025–2026. — Task Schema 1.4、[Separate Verifier Sandbox](https://docs.harborframework.com/news/separate-verifier-sandboxes)、[反作弊加固](https://docs.harborframework.com/news/reward-hacking)、[Relay Server](https://docs.harborframework.com/harbor-serve/relay-server) 与 [Harbor Hub](https://docs.harborframework.com/hosted-harbor)（2026-12-15 GA）官方一手文档。
3. Mike A. Merrill, Alexander G. Shaw, Nicholas Carlini, et al. **[Terminal-Bench: Benchmarking Agents on Hard, Realistic Tasks in Command Line Interfaces](https://arxiv.org/abs/2601.11868)**. arXiv:2601.11868 (ICLR), 2026. — Terminal-Bench 2.0 基准论文，也是 Harbor 重写与发布的直接动因（另见发布公告 [Terminal-Bench 2.0 and Harbor](https://www.tbench.ai/news/announcement-2-0)）。
4. Lin Shi, Haowei Lin, Zixuan Zhu, et al. **[Harbor Adapters and Harbor-Index: Infrastructure and a Curated Meta-Dataset for Large-Scale Agentic Evaluation](https://arxiv.org/abs/2609.04298)**. arXiv:2609.04298, 2026. — 85 个基准适配器（`harbor-framework/adapters`）与 Harbor-Index 1.0 三级审计筛选流程的原始报告。
5. Harbor Framework Team. **[RFC 0001: Agent Trajectory Interchange Format (ATIF)](https://github.com/harbor-framework/harbor/blob/main/rfcs/0001-trajectory-format.md)** & **[RFC 0004: ATIF v2.0](https://github.com/harbor-framework/harbor/blob/main/rfcs/0004-trajectory-format-v2.md)**. GitHub, 2025–2026. — 统一 Agent 轨迹协议（含 `prompt_token_ids`、`is_copied_context` 与 v2.0 双模态 NDJSON DAG 设计）的技术规范。
6. verl / Uni-Agent Team. **[verl-project/uni-agent](https://github.com/verl-project/uni-agent)** ([Harbor Integration](https://github.com/verl-project/uni-agent/blob/main/docs/source/quickstart/harbor-integration.md), [Gateway & Trajectories](https://github.com/verl-project/uni-agent/blob/main/docs/source/concepts/gateway-and-trajectories.md)) & **[verl#9221: Make Agentic RL a First-Class Citizen in verl](https://github.com/verl-project/verl/issues/9221)**. GitHub, 2026. — Uni-Agent Gateway、`MessageCodec`、`HarborTask`（PR `#117`/`#252`/`#291`）、`colocate_async` / Mooncake 联动与将 Gateway 整合回 `verl/agent/` 的核心 RFC。
7. NVIDIA NeMo Team. **[NeMo RL: NeMo Gym Integration Design](https://github.com/NVIDIA-NeMo/RL/blob/main/docs/design-docs/nemo-gym-integration.md)** & **[NeMo Gym: Harbor Environment Server](https://docs.nvidia.com/nemo/gym/agent-interactions/harbor)**. NVIDIA Docs & GitHub, 2026. — NeMo Gym CPU 环境服五阶段生命周期、多机 Ray `STRICT_SPREAD` 分片及 `#4148`/`#4717`/`#5030` TITO 演进。
8. RadixArk / Miles Team. **[Miles: Harbor User Guide](https://github.com/radixark/miles/blob/main/docs/user-guide/harbor.md)**, **[Agentic Rollout & Session Server](https://github.com/radixark/miles/blob/main/docs/user-guide/agentic-rollout.md)** & **[Miles v0.1 Release](https://www.lmsys.org/blog/2026-08-18-miles-v0-1/)**. GitHub & LMSYS Blog, 2026. — Miles 三种官方 Harbor 接入模式（含 `harbor-miles-v0.20.0` 分支）、Session Server v2 前缀树、`FIXED_TEMPLATE` 校验矩阵及 MI355X 高并发排障记录。
9. THUDM / Zhipu AI & DataML Lab. **[THUDM/slime](https://github.com/THUDM/slime)**, **[datamllab/HarborRL](https://github.com/datamllab/HarborRL)** & **[GLM-5 Technical Report](https://arxiv.org/abs/2602.15763)**. GitHub & arXiv:2602.15763, 2026. — 上游 `slime/agent/` 适配层与 `TrajectoryManager` 设计、基于 Slime + Harbor 的 HarborRL 社区方案，以及 GLM-5 异步 RL 基建参考。
10. MiniMax. **[MiniMax-M4: Scaling Model Intelligence Under Compute Constraints](https://arxiv.org/abs/2612.11484)** & **[Forge V2.0: Cluster-Scale Agentic RL Systems and Algorithms Behind MiniMax M4](https://huggingface.co/blog/MiniMaxAI/forge-v2)**. arXiv:2612.11484 & Hugging Face Blog, 2026. — MSynth/Mill 采用 Harbor 三元组与 Oracle 校验、AFlow 三层架构兼容 Harbor Schema 及万卡集群运行面设计。
11. NovaSky (UC Berkeley) & Mercor. **[SkyRL](https://github.com/skyrl-project/SkyRL)** ([SkyRL Harbor Notes](https://novasky-ai.notion.site/skyrl-harbor)) & **[Training Frontier Knowledge-Work Agents: A 397B RL Training Guide with SkyRL](https://www.mercor.com/blog/training-frontier-knowledge-work-agents-a-397b-rl-training-guide-with-skyrl/)**. GitHub & Mercor Blog, 2026. — SkyRL 从初代 `HarborGenerator` 演进至 `harbor_skycap` `MessageGraph` 代理以及 397B 规模实战记录。
12. Prime Intellect. **[verifiers: Harbor Taskset Documentation](https://github.com/PrimeIntellect-ai/verifiers/blob/main/docs/harbor.md)** & **[verifiers v1 Release](https://www.primeintellect.ai/blog/verifiers-v1)**. GitHub & Blog, 2026. — `HarborTaskset` 格式适配层、`ignore_timeouts=true`、托管工具网络策略翻译及 `prime-rl#2917`。
13. Thinking Machines Lab, rLLM & Hugging Face. **[Tinker Cookbook: Harbor RL](https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/tinker_cookbook/recipes/harbor_rl/README.md)**, **[rLLM Harbor Integration](https://github.com/rllm-org/rllm/tree/main/rllm/integrations/harbor)** & **[TRL + OpenEnv Harness Training](https://huggingface.co/blog/sergiopaniego/trl-openenv-harness-training)**. GitHub & Hugging Face Blog, 2026. — Tinker `harbor_hub=true` 出站 Relay（PR `#1062`）、rLLM ATIF 桥接与 Modal 真实构建修复、以及 OpenEnv `TrainingTrace` 与 TRL `HarnessAsyncGRPOTrainer`。
