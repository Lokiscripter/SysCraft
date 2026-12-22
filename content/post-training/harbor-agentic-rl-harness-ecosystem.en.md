---
title: "Harbor, Harbor Hub, and the Agentic RL Integration Ecosystem: Environment Contracts, TITO Gateways, and Major Frameworks"
subtitle: "From zero-dependency container task specs and separate verifier sandboxes to integration topologies and production pitfalls across verl, NeMo RL, Miles, slime, and MiniMax-M4"
keywords: ["Harbor", "Agentic RL", "verl", "Async RL", "Train-Infer Consistency"]
summary: "This post breaks down Harbor and Harbor Hub's zero-dependency task contract, separate verifiers, ATIF, and Relay architecture, and compares integration topologies, TITO capture designs, and five recurring engineering pitfalls across verl, NeMo RL, Miles, slime, and MiniMax-M4."
sourceUpdated: "2026-12-16"
---

In multi-turn Agentic RL projects, writing the GRPO or DAPO loss function usually takes only a small fraction of total engineering time. Far more effort goes into three kinds of unglamorous plumbing: maintaining hundreds of aging Dockerfiles that fail intermittently during image builds; chasing down system-prompt and tool-wrapper discrepancies between evaluation harnesses and training environments; and debugging subtle retokenization drift, inverted timeouts, and zombie sandboxes under semi-asynchronous multi-turn sampling.

By late 2026, centered on **Harbor** (released in November 2025 by Stanford and the Laude Institute alongside Terminal-Bench 2.0, currently at `v0.28.0`) and **Harbor Hub** (GA on December 15, 2026), open-source RL frameworks and frontier labs converged on a shared task interface and integration model. This post walks through the ecosystem in four parts: the first half dissects Harbor's zero-dependency directory contract, four core abstractions, and Harbor Hub's package model, then extracts three integration topologies and inspects mainline implementations across verl, NeMo RL, Miles, slime, MiniMax-M4, SkyRL, Prime-RL, Tinker, rLLM, and TRL/OpenEnv. The second half weighs concrete engineering benefits against five recurring pitfalls, closing with practical selection guidance by cluster size and stack.

> [!NOTE] Scope Across Related Posts on This Site
> Several deep-dive posts in the Post-Training section complement this one:
> - [Dissecting MiniMax-M4 Post-Training and RL](#/post/minimax-m4-rl-mopd-forge) covers MSynth/Mill's four-stage refinement and Forge V2.0's scheduling kernel in full; this post focuses specifically on how M4 adopts Harbor as a declarative task contract and Oracle gate while replacing its runtime orchestrator.
> - [Routing Replay (R2 / R3) in MoE RL](#/post/moe-rl-routing-replay-r2-r3) and [Score Centering](#/post/score-centering-off-policy-rl-gradient) cover asynchronous and low-precision train-inference numerical alignment; [SGLang RadixAttention and Radix KV Cache](#/post/sglang-radix-kv-cache) examines multi-turn shared prefix caching; [From On-Policy Distillation (OPD) to Multi-Teacher MOPD](#/post/mopd-multi-teacher-on-policy-distillation) covers merging multi-domain RL experts. Those results are referenced directly below when discussing TITO capture, KV thrashing, and compounding TIM.

---

## 1. Harbor and Harbor Hub: Packaging Agent Environments as Versioned Artifacts

### 1.1 Why Terminal-Bench 1.0 Evolved Into Harbor

Terminal-Bench 1.0 (`harbor-framework/terminal-bench-1`, ~100 tasks, CLI `tb`), released in May 2025, tightly coupled task definitions with local Docker evaluation scripts. As labs began using terminal tasks for large-scale evaluation and post-training, the Terminal-Bench team (Mike Merrill, Alex Shaw, Andy Konwinski, Ludwig Schmidt, et al.) opted for a clean rewrite when launching Terminal-Bench 2.0 (89 tasks, ICLR 2026 paper `arXiv:2601.11868`) on November 7, 2025, open-sourcing **Harbor** alongside it.

Three engineering bottlenecks forced the rewrite:

1. **Local Docker cannot sustain cloud concurrency**: A single-host Docker daemon does not scale horizontally to thousands of concurrent sandboxes, whereas both evaluation and RL rollout need direct scheduling onto cloud MicroVMs, Kubernetes, or HPC container clusters.
2. **Evaluation and training must share one set of environment assets**: Labs do not just want containers for leaderboard runs — they reuse the exact same environments for SFT trajectory collection, online RL rollouts, and harness tuning.
3. **$M \times N \times K$ adapter matrix explosion**: Every new benchmark ($M$), agent harness ($N$), or sandbox backend ($K$) forced every framework to rewrite glue code, and an anti-cheating fix upstream could not propagate cleanly to other benchmarks.

Over the following year, the project moved from `laude-institute/harbor` to the standalone `harbor-framework/harbor` organization (Apache-2.0), reached `v0.28.0` on December 4, 2026, and shipped **Harbor Hub** GA on December 15. Several benchmark generations iterated on this base: the terminal track advanced from TB 2.0 to TB 2.1 (May 2026, fixing 28 tasks), TB 3.0 (74 tasks), TB-Science 0.1 (70 tasks), TB 4.0 (66 tasks), and TB 4.1 (November 2026, focused on hardening anti-reward-hacking verifiers). The cross-benchmark meta-dataset **Harbor-Index 1.0** launched in July 2026 (`arXiv:2609.04298`), filtering 6,627 candidates across 54 adapted benchmarks via three-stage difficulty, LLM, and human audits down to 82 tasks across 29 benchmarks.

### 1.2 Zero-Dependency Task Contract and Directory Spec

The single design choice that allowed Harbor to be adopted across heterogeneous RL frameworks is **zero runtime dependency on the `harbor` Python package in the task format itself**. A valid Harbor Task is a self-contained directory; any training engine that reads the TOML spec, starts the container, and runs the test script can consume it without adopting Harbor's Python orchestrator:

```text title="Standard Harbor Task Directory Layout"
my-task/
├── task.toml            # schema_version = "1.4": resources, network, timeouts, artifacts & verifier mode
├── instruction.md       # Natural-language task prompt given to the agent
├── environment/         # Dockerfile, docker-compose.yaml (multi-container/sidecar), or Apptainer.def
├── solution/            # solve.sh (Linux) or solve.bat (Windows), Oracle reference solution
├── tests/               # test.sh (or test.bat), optional tests/Dockerfile, optional .harborignore
└── skills/              # Optional: reusable agent skills directory
```

Since April 2026, the spec also supports Multi-step Tasks: replacing a single `instruction.md` with `steps/step-1/{instruction.md, tests/, solution/, workdir/setup.sh}`, sequencing stages via `[[steps]]` in `task.toml`, and aggregating scores with `multi_step_reward_strategy = "mean" | "final"`.

Below is a minimal `task.toml` (`schema_version = "1.4"`) illustrating resource isolation, network allowlists, MCP service declarations, and the separate verifier contract:

```toml title="task.toml"
schema_version = "1.4"
artifacts = ["/workspace/patch.diff", "/workspace/build/output.json"]

[task]
name = "org/fix-async-deadlock"
description = "Locate and fix a lock-order deadlock in the worker pool"
keywords = ["debugging", "concurrency"]

[environment]
# Can omit environment/ if a prebuilt docker_image is specified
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
environment_mode = "separate"       # shared | separate (harbor task init defaults to separate)

[verifier.environment]
docker_image = "ghcr.io/org/clean-grader:2026-11"
network_mode = "no-network"
```

Beyond standard CPU/memory/disk and Linux/Windows specs, `[environment]` supports `gpus`, `gpu_types`, GKE `tpu = {type, topology}`, `[environment.healthcheck]`, and `${VAR}` env templating. Combined with `.harborignore` (which excludes local dev scripts and verifier unit tests from sandbox uploads and Hub packaging), one task directory migrates cleanly across local Docker, cloud sandboxes, and cluster orchestrators.

### 1.3 Four Core Abstractions: Environment, Agent / ATIF, Verifier, and Relay

At runtime, Harbor `v0.28.0` splits agent evaluation and RL sampling into four orthogonal layers orchestrated by `Job → TrialQueue → Trial`:

```mermaid
%% caption: UML class diagram of Harbor's core abstractions and execution model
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

#### 1. `BaseEnvironment`: Unified Sandbox Lifecycle and 41 Built-In Backends

`BaseEnvironment(ABC)` in `src/harbor/environments/base.py` requires only 9 core abstract methods: `type()`, `_validate_definition()`, `async start(force_build)`, `async stop(delete)`, `async upload_file()`, `async upload_dir()`, `async download_file()`, `async download_dir()`, and `async exec(command, cwd, env, timeout_sec, user)`. It also provides `run_healthcheck()`, `download_dir_filtered()`, `attach()`, ephemeral `session_id`, and persistent `context_id`. Custom backends load dynamically via `--env module.path:ClassName`.

`src/harbor/models/environment_type.py` ships 41 built-in enum backends (~39 providers), grouped into three tiers:

- **Local and HPC (5)**: `docker`, `podman`, `apple-container`, `sbx` (Docker Sandboxes), and `singularity` for SLURM/HPC clusters (converts Docker images to `.sif` and executes commands over HTTP via an in-container FastAPI server).
- **Kubernetes and Cloud Infrastructure (6)**: `gke` (with GPU and TPU slices), `ack` (Alibaba Cloud ACK), `openshift`, `ec2`, `aca-sandbox` (Azure Container Apps Sandboxes), and `skypilot`.
- **Cloud Sandboxes / MicroVMs / Desktops (28+)**: `daytona` (including explicit `daytona-v0` / `daytona-v2`), `modal`, `e2b`, `runloop`, `cwsandbox` (CoreWeave), `prime` (Prime Intellect Sandboxes), `opensandbox`, `hf-sandbox` (Hugging Face), `novita`, `kata`, `cua-cloud`, `use-computer`, `hyperbrowser`, `snowflake` (Cortex Sandboxes), and others. Note one frequent misconception: as of `v0.28.0`, **Cloudflare is not a built-in Harbor `EnvironmentType`** (some posts conflate SkyRL's use of Cloudflare tunnels to expose its capture proxy with a built-in Harbor sandbox provider).

To resolve the structural tension between an in-container agent needing outbound network access for model APIs and tasks requiring `no-network` isolation against cheating, the Harbor community proposed **ASP (Agent Sandbox Protocol, RFC PR `#3023`)**: keeping the agent harness's "brain" (inference loop, model API calls, API keys) outside the container while controlling the "hands" (filesystem and shell) inside over `.asp.json` and SSH, cutting sandbox egress completely without interrupting model calls.

#### 2. `BaseAgent` / `BaseInstalledAgent` and the ATIF Trajectory Protocol

The agent layer splits into two base classes:

- **`BaseAgent`**: External agents running on the host/control plane that drive the sandbox via `BaseEnvironment`, including `terminus-2`, `oracle`, `nop`, `computer-1`, `dspy-rlm`, and custom RL loops; `AgentCapabilities` declares support for `atif`, `resume`, `handoff`, `windows`, etc.
- **`BaseInstalledAgent`**: Real CLI coding agents installed and executed **inside the container**. Its lifecycle separates `install(environment)` (skippable via `--ak skip_install=true` on prebuilt images) → `configure(environment)` (runs every trial to inject credentials, MCP servers, and launch scripts) → `run(...)` (separating `exec_as_root` from `exec_as_agent`) → `populate_context_post_run(context)`.

As of `v0.28.0`, `AgentName` pre-integrates **53 agents** (covering `claude-code`, `codex`, `openhands`, `opencode`, `mini-swe-agent`, `swe-agent`, `gemini-cli`, `copilot-cli`, `cursor-cli`, `aider`, `deepseek-harness`, `qwen-coder`, `kimi-cli`, `nemo-agent`, etc.), and can launch 36+ additional Agent Client Protocol agents via the **ACP Registry** (`--agent acp:<agent_id>`).

To normalize logs from dozens of heterogeneous harnesses into a format directly consumable by SFT and online RL, Harbor defines **ATIF (Agent Trajectory Interchange Format, RFC 0001)**, currently at **ATIF-v1.8** (`agent/trajectory.json`). Four fields matter most for bypassing retokenization bugs in RL:

- `prompt_token_ids`, `completion_token_ids`, and `logprobs` in `Step.metrics`: preserve the exact sampled token IDs and log-probabilities from the inference engine, avoiding chat-template retokenization boundary drift before training.
- `Step.is_copied_context` (added in v1.5): flags historical summary turns copied across continuations or compactions so SFT/RL trainers do not double-train already-seen steps.
- `Step.llm_call_count` (added in v1.7) and `subagent_trajectories`: explicitly marks deterministic non-LLM orchestration steps (`llm_call_count = 0`) while preserving sub-agent branch trajectories.
- `RolloutDetail.extra: dict[str, list[Any]]` on `AgentContext`: a per-turn extension bag reserved for MoE RL — source comments explicitly give `{"routed_experts": [...]}` as the reference example for R3 routing replay.

For production traces with rollbacks, forks, context compaction, and background sub-agents, Harbor is advancing **ATIF v2.0** under RFC 0004 and the standalone `harbor-framework/atif` repo (`atif==2.0.0rc1`): dual-mode NDJSON pairing a crash-safe append-only event stream (`.atif-e.jsonl`) with deterministically rolled-up analytical trajectories (`.atif.jsonl`) to model non-linear DAGs natively. ATIF has also been adopted by NVIDIA NeMo Agent Toolkit (`nat.atif`), SkyRL, Arize Phoenix, and Comet Opik.

#### 3. Verifier Sandbox Isolation, Anti-Cheating Tooling, and `error_policy`

Early shared-container grading (`environment_mode = "shared"`) waited until the agent exited before uploading `tests/` to `/tests/`, yet a malicious or runaway agent could still tamper with system binaries, leave background daemons running, or plant forged files under `/logs/verifier/`.

In May 2026, Harbor introduced **Separate Verifier Sandboxes** (now the default from `harbor task init`):

1. Remove any stale reward files (`_remove_reward_files()`) and stop primary service processes;
2. Snapshot only paths listed in `task.toml`'s `artifacts`, **stripping symlinks and named pipes (FIFOs)** to block path traversal and tampering;
3. **Destroy the agent sandbox**;
4. Boot a fresh verifier sandbox (image precedence: `[verifier.environment].docker_image` → `tests/Dockerfile` / `docker-compose.yaml` → clean agent base image), copy the snapshotted artifacts back to their original paths, and run `/tests/test.sh`.

This separation also enables `harbor regrade`: if a test script turns out to be leaky or under-specified, teams can re-score saved artifact snapshots with an updated verifier without re-running expensive agent rollouts.

Reward reporting follows a minimal file contract: `/logs/verifier/reward.txt` (single scalar, binary `0/1` or continuous float) or `/logs/verifier/reward.json` (multi-metric dictionary; takes precedence if both exist; missing both raises `RewardFileNotFoundError`). For complex multi-criteria grading, `harbor-rewardkit` provides 20+ file/command/HTTP/image/trajectory checkers, weighted partial credit, unprivileged execution, and declarative TOML grading specs. Before committing tasks, teams run `harbor lint` (catching `agent-image-test-leak`, `shared-verifier`, `compose-privileged`, `compose-writable-bind-mount`, `unpinned-image`, etc.) and `harbor check` (11-rubric automated audit).

For RL training, **`error_policy.py`** (merged November 2026) adds a crucial protocol boundary by mapping every runtime exception to a triple `(should_retry, should_grade, has_valid_reward)` recorded in `result.reward_valid`:

| Exception Category | Representative Exceptions | `(retry, grade, reward_valid)` | RL Trainer Handling |
| :--- | :--- | :---: | :--- |
| **Model Capability Failure** | `AgentTimeoutError`, `ContextWindowExceededError`, `NonZeroAgentExitCodeError` | `(False, True, True)` | Grade normally and retain 0 or partial reward for gradient updates |
| **Sandbox & Infra Failure** | `EnvironmentStartTimeoutError`, `SandboxBuildFailedError`, `SandboxLikelyOutOfMemoryError` | `(True, False, False)` | Retry with exponential backoff via `RetryConfig`; **never feed into RL gradients** |
| **External Inference API Fluctuation** | `ApiRateLimitError`, `ApiOverloadedError` | `(True, True, False)` | Retry so rate limiting is never misclassified as policy regression |

Separating "the model failed the task" from "the container OOM'd or timed out pulling an image" at the protocol level keeps infrastructure noise from injecting fake zeros into GRPO group baselines.

#### 4. Harbor Server and Outbound WebSocket Relay

For scheduling, Harbor expands `(tasks × agents × n_samples)` through `Job → TrialQueue → SingleStepTrial / MultiStepTrial` (JobConfig v2 promotes `n_concurrent_trials`, `retry`, and `n_samples` to top-level settings), with resume support, `harbor run --diff` incremental runs, and `--record` replay.

`harbor serve` (added November 2026, default port `8390`) turns this into a long-lived daemon exposing HTTP APIs, a `--server` CLI mode, a Python SDK (`Harbor` / `AsyncHarbor`), and an MCP control plane so training loops can submit, pause, cancel, or retry individual rollouts.

The bridge connecting public-cloud sandboxes to private GPU clusters is the **Relay Server** (self-hosted via `harbor serve --relay-url` or managed via Harbor Hub's Hosted Relay):

```mermaid
%% caption: Cross-network rollout sequence via Harbor Relay and TITO Capture Proxy
sequenceDiagram
    participant SB as Agent Sandbox
    participant Relay as Harbor Relay
    participant Proxy as TITO Capture Proxy
    participant Engine as vLLM / SGLang
    participant Verifier as Separate Verifier
    participant Trainer as Async RL Trainer

    Note over Relay,Proxy: Trainer opens outbound WS (zero inbound ports)
    Proxy->>Relay: Outbound WS connect (Connector)
    Relay-->>Proxy: Channel ready

    loop Multi-turn Rollout
        SB->>Relay: HTTPS request (messages)
        Relay->>Proxy: Inject rollout_id / request_id
        Proxy->>Engine: Incremental tokenize -> input_ids
        Engine-->>Proxy: token_ids + logprobs + R3
        Proxy-->>Relay: Buffer trajectory & return text
        Relay-->>SB: HTTPS response & tool calls
    end

    Note over SB,Verifier: Snapshot artifacts (strip symlink/FIFO) & destroy agent container
    SB->>Verifier: Hand off artifacts to isolated sandbox
    Verifier->>Verifier: Run /tests/test.sh
    Verifier-->>Trainer: reward + reward_valid
    Proxy-->>Trainer: token_ids + logprobs
    Note over Engine,Trainer: Join trace & reward by rollout_id, drop reward_valid=false before update
```

The training cluster opens a single **outbound WebSocket** to the Relay — requiring zero public inbound ports or reverse proxies on the GPU cluster. On every model call, Relay injects a rollout-scoped token and rewrites the path to `/r/rollout_id/{rid}/request_id/{req_id}/...`; the training-side capture proxy logs exact token IDs and logprobs, and once the separate verifier finishes grading, the async trainer joins traces with rewards by `rollout_id` and discards `reward_valid=false` infra failures.

### 1.4 Harbor Hub: From Git Repo Drift to Content-Addressed Packages

Launched GA on December 15, 2026, **Harbor Hub** (`hub.harborframework.com`) extends the specification into an environment package registry and hosted execution platform, solving the version drift and reproducibility gaps of distributing tasks via raw Git repos:

- **Content-addressed immutable versions**: The atomic unit is a Task (`org/task`). A Dataset (`org/dataset`) pins each task's **content-hash digest**, revision number, and semantic tag (e.g., `@4.0.0`) inside `dataset.toml`, optionally pairing an `official-config.yaml` to lock evaluation parameters. Private by default with org-level sharing (`harbor task/dataset share`).
- **Hosted jobs and ATIF trajectories**: `harbor run --upload` / `harbor upload` persists full trial results and ATIF traces; `harbor trial download --trajectory` pulls them back for offline SFT or failure analysis.
- **Hosted Harbor and auditable leaderboards**: Via CLI (`harbor run --launch`), REST (`POST /job-submit`), or OAuth MCP, users can launch up to 1,000 concurrent managed cloud sandboxes with `gateway`/`direct` credential proxying, hosted `regrade --launch`, and Hosted Relay. Default leaderboards accept only cloud runs executed with `--launch --add-leaderboard` under `official-config.yaml` — blocking manual local uploads so every score drills down to raw trials.
- **No lock-in**: Local directories, Git repositories (`--repo org/repo`), and custom `registry.json` files remain first-class alongside Harbor Hub.

By December 2026, the ecosystem accumulated **85 benchmark adapters** (`harbor-framework/adapters`) and **103 dataset directories** (`harbor-framework/harbor-datasets`):

- **Coding & Software Engineering**: SWE-bench Verified (500) / Multilingual (300) / Pro (731), SWE-Lancer Diamond (463), SWT-Bench Verified (433), FeatureBench (200), CooperBench (652), CodeContests (9,644), CRUST-bench, AlgoTune, GSO, SWE-Atlas, etc.
- **Terminal, GUI & Enterprise**: Terminal-Bench 2.0–4.1, Harbor-Index 1.0, OSWorld, GAIA / GAIA2, TheAgentCompany, Tau3-Bench, BFCL (3,641), SpreadsheetBench Verified (400), DevOpsGym, CyberGym, BountyBench, OTel-Bench, FinanceAgent.
- **Science & Reasoning**: BixBench (205), LAB-Bench (181), ScienceAgentBench, ReplicationBench, ResearchCodeBench, MedAgentBench (300), GPQA Diamond, HLE, ARC-AGI-2.
- **Synthetic & Open RL Training Sets**: `termigen-environments@1.0` (3,566 verified terminal containers), `seta-env@1.0` (1,376 tasks), `vmax-tasks@1.0` (1,043 tasks), Abundant AI `SWE-gen-{JS,Java,Rust,Go,Cpp}` (1,000 tasks per language), `openthoughts-tblite@2.0`, `nvidia/Nemotron-Terminal-Synthetic-Tasks`, and more.

![Harbor task directory contract, separate verifier sandbox, and Harbor Hub / Relay architecture](./assets/harbor-task-hub-lifecycle.svg)

---

## 2. How Major Open-Source RL Frameworks and Frontier Systems Integrate Harbor

Comparing open-source RL frameworks and frontier reports from late 2026 reveals convergence onto **three clear integration topologies**:

- **Topology A · Black-Box Harness + TITO Capture Gateway (current mainstream)**: External CLI agents (`claude-code`, `codex`, `opencode`, `mini-swe-agent`, `terminus-2`) stay completely unmodified in text-API space while the training side runs a stateful OpenAI/Anthropic-compatible proxy (Gateway / Session Server). The proxy renders the chat template on turn 0, reuses engine-emitted token IDs on subsequent turns while incrementally tokenizing only new tool outputs, and maintains a prefix tree or graph on compaction, retries, or sub-agents. Examples: Uni-Agent Gateway, Miles Session Server v1/v2, SkyRL `skycap`, Tinker Capture Proxy, rLLM Gateway, OpenEnv `TrainingTrace`.
- **Topology B · In-Process `Trial.run()` + Harness-Side Export (Gen-1, fading out)**: RL rollout workers call Harbor's `Trial.run()` in-process and rely on Harbor's `collect_rollout_details` for per-turn tokens. Simplest to build, but assumes strictly linear histories without context summarization — breaking as soon as real harnesses compact history or spawn sub-agents. Examples: SkyRL Gen-1 `HarborGenerator`, closed `verl#6444`.
- **Topology C · Harbor as Task IR + Cluster-Native Orchestrator (platform & hyper-scale)**: Adopts Harbor's directory spec, container builds, and Verifier/Oracle semantics as an intermediate representation (IR), but bypasses Harbor's Python CLI orchestrator at high concurrency in favor of custom cluster schedulers, sharded Ray services, or VM pools that own the inference gateway directly. Examples: MiniMax-M4 (AFlow / MSynth / Mill), NVIDIA NeMo Gym `environment_servers/harbor/`, Prime `verifiers` `HarborTaskset`.

![Comparison of three integration topologies used by open-source RL frameworks and frontier systems for Harbor](./assets/harbor-rl-integration-topologies.svg)

The table below summarizes verified integrations across ten major frameworks and systems as of December 2026:

| Framework / System | Repo / Maintainer | Harbor Integration Status | Topology | Token / Logprob Capture (TITO) | Train / Infer Stack | Sandbox & Scheduling |
| :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| **verl + Uni-Agent** | `verl-project/verl` + `uni-agent` | Official Gateway rollout & eval (`#117`/`#252`/`#291`); full RL recipe in `#60`, core merge RFC `#9221` | **A** | Gateway `MessageCodec` incremental tokenization & merge + `topk_log_probs` + R3 routing | vLLM / SGLang + verl (FSDP / Megatron / VeOmni) | Harbor `docker`/`modal`/`e2b` + Agent Aware Router + Mooncake L2 KV + `colocate_async` |
| **NVIDIA NeMo RL + Gym** | `NVIDIA-NeMo/RL` + `Gym` | Official native `environment_servers/harbor/`; `#4148`/`#4717` adding full-tree & direct vLLM capture | **C** (adding direct TITO) | Currently via vLLM `/tokenize` + `_ng_model_sampling` (`#5030`) + `top_logprobs`; `#4717` targets direct fp32 logprobs | vLLM HTTP + Megatron / FSDP2 (GRPO / MOPD) | CPU-only env servers + multi-node `NemoGym` Ray Actors (`STRICT_SPREAD`); Docker / OpenSandbox / Singularity |
| **Miles** | `radixark/miles` (RadixArk / SGLang core) | **3 official production modes**, plus maintained `harbor-miles-v0.20.0` branch | **A** (also in-process `Trial.run()`) | **Session Server v1/v2 append-only prefix tree** + `FIXED_TEMPLATE` test matrix + R3 + Score Centering | SGLang + Megatron-LM (default) / FSDP2 / TorchTitan | Agent-Server (Docker/Daytona), In-Process `subproc` (E2B/Modal/Daytona/Novita/`aenv`), Multi-LoRA Tinker |
| **slime (+ HarborRL)** | `THUDM/slime` + `datamllab/HarborRL` | **No** native Harbor merge in upstream `THUDM/slime` (`#1154` closed); derivatives are `Miles` & `HarborRL` | Custom upstream; `HarborRL` is **A** | Upstream `slime/agent/adapters` sends `input_ids` + `X-SMG-Routing-Key` + `TrajectoryManager` | SGLang + Megatron-LM / FSDP + Ray | Upstream examples use Sunabako; `HarborRL` supports Docker & one-way firewall pull-mode OpenSandbox Hub |
| **MiniMax-M4** | MiniMax (`arXiv:2612.11484` / Forge V2.0) | Production adoption of Harbor triples & Oracle; AFlow top layer parses Harbor / Uni-Agent schemas natively | **C + A** | Bitwise train-infer alignment (95.64% E2E) + **Tree-MSA** (1.77× speedup) + gateway side-call filtering | Custom colocated EPD Rollout + Fast MegaEngine + Trainer (CISPO / MOPD) | Millions of daily sandboxes + 40+ harness combos + 5s predictive P/D hot-swap |
| **SkyRL** | `skyrl-project/SkyRL` (NovaSky) | Both generations coexist: Gen-1 `HarborGenerator` → Gen-2 **`harbor_skycap`** (`#2307`/`#2741`) | **B → A** | `skycap` builds `MessageGraph` tree traces + top-k support logprobs (`#2485`) + `train_paths` picker | vLLM (`VLLMRouter` `consistent_hash` + `cache_salt`) + FSDP / Megatron | Daytona / Modal / Docker; `cloudflare` tunnel or `external_host` proxy exposure |
| **Prime-RL + verifiers** | `PrimeIntellect-ai/prime-rl` + `verifiers` | Official `verifiers[harbor]` `HarborTaskset` (`prime-rl#2917`) | **C** | Async token/logprob capture via `verifiers` + `prime-rl` | vLLM / SGLang + `prime-rl` (FSDP2 Async RL) | Docker / Prime VM; translates `network_mode` to hosted-tool allowlists + `ignore_timeouts=true` |
| **Tinker** | `thinking-machines-lab/tinker-cookbook` | Official `harbor_rl` & multi-turn OPD; PR `#1062` adds native `harbor_hub=true` Relay | **A** (outbound Relay) | Capture Proxy records tokens & logprobs directly from Tinker API keyed by rollout ID | Managed Tinker train/infer API (PPO / GRPO / OPD) | Harbor Hub managed sandboxes or Modal / Daytona; zero inbound tunneling |
| **rLLM** | `rllm-org/rllm` | Official `rllm/integrations/harbor/` + `examples/harbor_swe/` (`#617`–`#887`) | **A** | `rllm-model-gateway` for training capture + `atif_trajectory_bridge.py` for eval & debugging | Tinker (async) or verl / vLLM | Modal (real Dockerfile builds `#830`) / Daytona / Docker |
| **TRL + OpenEnv** | `huggingface/trl` + `openenv/OpenEnv` | Official experimental black-box path: `openenv harbor serve` + `HarnessAsyncGRPOTrainer` (`#8609`–`#8669`) | **A** | Framework-agnostic `TrainingTrace` (engine token IDs + logps + `top_logps` + mixed `loss_mask`) | vLLM / SGLang (with `--vllm-lora` sync) + TRL | 15 harnesses × 23 Harbor sandboxes (incl. HF Sandboxes `tar` patch `#8609`) |

### 2.1 verl (Uni-Agent): From Standalone Sub-Project Back Into Core Gateway

`verl`'s Harbor support took an instructive detour. In May 2026, contributors opened **`verl-project/verl#6444`** implementing `HarborAgentLoop` directly inside `verl/experimental/agentic_rl_harbor/` with `_build_step_wise` / `_merge_stepwise` and `qwen3_acc_thinking.jinja2` wired to `fully_async_policy`. Maintainers closed the PR in favor of consolidating complex multi-turn Agentic RL into the official sister repository **`verl-project/uni-agent`**, also launched that May.

Inside `uni-agent`, Harbor support landed in three steps. PR `#117` (August 2026) added Harbor CLI evaluation; PR `#252` (October) added Gateway rollout recipes for Terminus-2 and OpenHands, reaching **69.8** on SWE-bench Verified with `Qwen3.6-35B-A3B` and **67.4** on Terminal-Bench 2.1 with `GLM-5.2-733B-A40B`. PR `#291` then added `add_model_host_to_allowlist` and forwarded `--allow-agent-host` so containers under `allowlist` networking could reach the host gateway, alongside DeepSeek V4 template support.

The end-to-end control and data path looks like this:

```text title="verl + Uni-Agent Harbor Integration Pipeline"
verl LLMServerManager
  └─▶ AgentFrameworkRolloutAdapter
        └─▶ Uni-Agent Gateway (/sessions/{session_id}/v1/{chat/completions,responses,messages})
              ├─▶ MessageCodec incremental tokenization, continuous token merging, topk_log_probs & R3 routing
              └─▶ Agent Runner ──▶ HarborTask (@register_task("harbor"))
                    └─▶ subprocess: harbor trial start --path <task> --agent <name> --env <backend>
                          └─▶ parse harbor/result.json ──▶ TaskResult ──▶ TransferQueue ──▶ verl Trainer
```

Three implementation details stand out:

- **Multi-protocol env injection**: When spawning subprocesses, `uni_agent/tasks/harbor/task.py` sets `LLM_BASE_URL`, `OPENAI_BASE_URL`, `OPENAI_API_BASE`, `HOSTED_VLLM_API_BASE`, and `ANTHROPIC_BASE_URL` to the session gateway URL and requires the `hosted_vllm/` model prefix so Harbor's internal LiteLLM client routes locally instead of hitting public endpoints.
- **Gateway TITO and branch handling**: `MessageCodec` incrementally encodes tool outputs and stitches contiguous tokens into `(prompt_ids, response_ids, response_mask)`, optionally capturing `response_topk_ids` / `response_topk_log_probs` for [Score Centering](#/post/score-centering-off-policy-rl-gradient) and R3 MoE routing metadata. For Claude Code sub-agents and compaction, Gateway tracks `AgentContext` via `x-claude-code-session-id` / `agent-id` / `parent-agent-id`, paired with `enable_last_assistant_rollback` and `trajectory_selection` (`all` / `longest` / custom).
- **System-layer integration**: As documented in `docs/source/concepts/rl-systems.md`, exact gateway prefixes pair with the **Agent Aware Router and Mooncake host-DRAM L2 KV cache** to curb multi-turn recompute. Scheduling combines `colocate_async` / `hybrid_async` (keeping sandboxes alive across weight syncs for partial rollouts — 2.98×–3.2× faster than sync training on 128K / 200-turn tasks), **Laminar** barrier-free weight relay, and **VeOmni** online QAT weight sync.

As of late 2026, the integration remains evaluation-first: `HarborTaskConfig` in `uni_agent/tasks/harbor/task.py` is still commented as `Configuration for one evaluation-only Harbor CLI trial`, quickstart scripts call `parallel_infer_verl.py`, and the complete RL training recipe is tracked in open Issue **`uni-agent#60`**. Meanwhile, `verl` core is pulling the gateway back in: **`verl-project/verl#9221`** (*Make agentic RL a first-class citizen in verl*) explicitly cites MiniMax Forge V2.0's AFlow split and proposes moving the trainer-facing half of `uni-agent` (`gateway/`, `framework/`, `agent_aware_router/`) into `verl/agent/`, leaving `uni-agent` as a `verl`-free agent runtime speaking a versioned protocol (both in-process plugins and Miles-style remote `/run` services).

### 2.2 NVIDIA NeMo RL + NeMo Gym: Decoupled CPU Environment Servers and Ray Sharding

NVIDIA cleanly separates the CPU environment control plane from the GPU train/infer plane:

1. **NeMo Gym (CPU-only, zero GPU memory)**: `environment_servers/harbor/` in `NVIDIA-NeMo/Gym` implements a **format-native Harbor Environment Server** (PR `#4826` deprecated the earlier thin `harbor_agent` wrapper), parsing both local Harbor directories and `harbor:` Hub datasets directly. Each episode walks through a strict five-stage lifecycle:
   - `Seed`: validates the task digest, launches single containers or Docker Compose stacks (`#4689`, across Docker, OpenSandbox, and Singularity), runs Dockerfile `RUN`/`ENTRYPOINT` and healthchecks;
   - `Activate`: opens the agent server session for either in-container agents (`codex_agent`, `opencode_agent`, `claude_code_agent`, `pi_agent`, `miniswe_sandboxed_agent`) or host-driven agents (`terminus_2_sandboxed_agent`, `harbor_oracle_agent`), forwarding task-declared MCP servers (`#6292`) and multi-step `[[steps]]` (`#4819`);
   - `Close`: closes the session and writes `/logs/agent/trajectory.json`;
   - `Verify`: executes `/tests` in either a shared or separate verifier sandbox (`#6566`) and reads `reward.json` or `reward.txt`;
   - `Cleanup`: tears down sandboxes and temporary files.
2. **NeMo RL (GPU train/infer + Ray sharding)**: `NVIDIA-NeMo/RL` runs data-parallel vLLM HTTP workers (`/v1/chat/completions` and `/tokenize`) alongside `NemoGym` Ray Actors spread across nodes via `STRICT_SPREAD` (`env.nemo_gym.shards`). Materialized samples route to `harbor` by `task_id.taskset` (or across harnesses via `multi_harness.routes`), stream out-of-order back to Megatron/FSDP2 GRPO or MOPD trainers, and rely on a monotonic `_ng_task_index` (`#4245`) for exact checkpoint resume.

For TITO and sampling control, PR `#5030` injects per-rollout `_ng_model_sampling` parameters (automatically skipping non-trainable judge calls marked `x-ng-sampling: null`) and returns `top_logprobs` for Score Centering. Mainline still routes through Gym's Model Server for Responses ↔ Chat Completions conversion followed by vLLM `/tokenize` token recovery. Two active PRs aim to eliminate that hop: **`#4148`** upgrades episode capture to an exact-call tree supporting sub-agents and compaction, while **`#4717`** bypasses the Gym model proxy to accumulate native float32 tokens and logprobs directly inside the vLLM worker. PR `#4170` separately tracks R3 routing replay for FSDP2 + NeMo Gym.

### 2.3 Miles: Three Official Production Modes and Session Server v2 Prefix Trees

**Miles** (`radixark/miles`, created October 2025, v0.1 August 2026) is maintained by RadixArk / SGLang core engineers and explicitly positioned as **forked from and co-evolving with `slime`** (listed in `THUDM/slime#2047`). Keeping `slime`'s SGLang + Megatron-LM (plus FSDP2 / TorchTitan) + Ray backbone, it hardens ultra-large MoE RL with P2P RDMA weight sync, NVFP4/MXFP8 training, R3 routing replay, fully async scheduling, and ROCm MI355X support.

Among open-source frameworks, Miles has the most battle-tested Harbor tooling, shipping **three official production modes** tailored to different infrastructures:

1. **Agent-Server Mode (`examples/swe-agent-harbor-docker`)**: Targets local Docker daemons or remote Daytona clusters with recipes for sync GRPO, disaggregated full-async RL (`run-glm47-flash-agentic-async.py`), and multi-node 744B MoE LoRA (`run_glm52_lora_tb2_daytona.py`). On the rollout side, `swe_agent_function.py` holds a long-lived `httpx` client with TCP keepalive and transport pool limits (`#3917`) talking to `miles_agent_server.py` on the actively maintained branch **`harbor-framework/harbor@harbor-miles-v0.20.0`** (still syncing commits as of December 15, 2026). The server launches sandboxes, points agents back to Miles's session URL, runs Harbor grading, and implements an `abort()` hook to drain in-flight trials on oversampling cutoffs.
2. **In-Process Cloud Sandbox Mode (`examples/experimental/harbor`, PR `#2806`+)**: Drops the intermediate agent server; `harbor_agent_function.py` constructs `TrialConfig` and invokes `Trial.run()` inside the rollout worker (while all model calls and TITO capture still flow through Miles Session Server). To stop a single straggler trial from stalling the main event loop, PR `#3717` adds `subproc` isolation (one subprocess per trial). Cloud backends include E2B, Modal, Daytona, Novita (`#4435`), and **AgentENV (`aenv` CLI, `#4797`)**, which works around E2B's inability to natively build multi-stage Dockerfiles using `COPY`/`ADD`. Supporting guardrails include startup `preflight()` checks (`#4801`), `HARBOR_CPU_ENFORCEMENT_POLICY` (`#3345`), forced E2B teardown (`#4756`), and Daytona orphan-container cleanup (`#3215`).
3. **Multi-LoRA Tinker Mode (`examples/multi_lora/harbor_tinker`, PRs `#3682`/`#3684`)**: Miles itself exposes a Tinker-compatible multi-LoRA gateway (e.g., 4 train + 4 rollout H200s running `Qwen3.6-35B-A3B` LoRA rank 16). `tinker_agent` executes Terminal-Bench 2 in E2B sandboxes via the capture proxy and updates LoRA adapters directly with PPO.

Where Miles really separates itself is its **Session Server and TITO Verification Matrix** (`docs/user-guide/agentic-rollout.md`):

- **Strict token ownership and v1 → v2 prefix trees**: Agents send full `messages` histories as usual; Session Server rejects caller-supplied `input_ids` with HTTP 400. After rendering turn-0 `input_ids`, the server checkpoints `(prompt_ids, output_token_ids, logprobs)` returned by SGLang, and on each subsequent turn finds the longest matching prefix checkpoint and **tokenizes only the newly appended tool output**. Whereas v1 allowed at most 1 turn of tail rollback, **v2 uses an Append-Only Prefix Tree** that forks at the deepest common prefix on history rewrites, compaction, or retries without overwriting earlier nodes. Before training, pluggable `--session-sample-picker-path` policies (e.g., `drop_rolled_back_leaves`, `drop_same_prompt_retries`) choose which leaves enter the batch. PR `#5208` also adds `--session-fit-max-seq-len` to tighten per-turn `max_tokens` or return 400 near the context limit, preventing SGLang silent truncation from corrupting token alignment.
- **Per-family `FIXED_TEMPLATE` verification matrix**: Chat templates differ sharply across model families on tool-call endings, reasoning-block closure, and consecutive same-role messages. Miles maintains a `--tito-model` registry covering Qwen3/3.5/3.6/3.8, GLM-4.7/5/5.2/5.3, Nemotron 3, Kimi K2.5–K3.1, MiniMax M2.5/M2.7, and DeepSeek-V3.2/V4/V4.1. Every family must pass two gates before admission: CPU template unit tests (`verify_chat_template.py`) and three-phase GPU live checks (`spec` / `truncate` / `normal` in `verify_session_tito_tokenizer.py`). Runtime safeguards add `roles_after_tool_call` continuation guards, zero-masked closing tokens (`loss_mask = 0`) on truncated turns, and `--session-message-matcher` (`strict` / `loose_tool_call` / `role_content_only`) to tolerate harnesses that reorder JSON keys in tool arguments.

Running 384 concurrent SWE trajectories on 8–32 MI355X GPUs with `Qwen3-30B-A3B`, the Miles team documented four concrete production failures: first, **`#920`'s TITO Prefill Storm**, where bursts of long prefixes preempted concurrent decodes into `httpx.ReadTimeout`; second, connection pool exhaustion and overlong truncation edge cases (`#3916`/`#3917`/`#3918`/`#3920`, prompting `mask_truncated_zero_reward`); third, overly strict gating in `#3113` falsely rejecting non-standard EOS tokens; and fourth, timeout hierarchy inversion — Harbor's `--agent-timeout` (e.g., `5400s`) must stay strictly shorter than client `AGENT_TRIAL_TIMEOUT` (default `7200s`), or premature client aborts kill the whole GRPO group and leak orphan sandboxes.

### 2.4 slime and Its Derivatives: Mainline Decoupling and Two Harbor Branches

Because community posts often blur `THUDM/slime` and its forks, checking December 2026 mainline code clarifies three separate tracks:

1. **Upstream `THUDM/slime` mainline has no native Harbor integration**: An early TB 1.0 (`tb run`) evaluation PR **`#1154`** (leaving TB 2.0 `harbor run` as a TODO) was closed in January 2026. Instead, upstream `slime` built a generic adapter layer in `slime/agent/` (PRs `#1923`/`#2005`/`#2124`/`#2161`), using `--custom-generate-function-path` with `AnthropicAdapter` / `OpenAIAdapter` to send `input_ids` and `return_logprob=True` directly to SGLang, pinning [SGLang Radix KV Cache](#/post/sglang-radix-kv-cache) affinity via `X-SMG-Routing-Key` and `--router-policy consistent_hashing` (`#1588`). A node-based `TrajectoryManager` splits multi-branch histories into `subagent`, `wipe` (pre-compaction), and `final` segments under one `rollout_id`, while mainline `examples/coding_agent_rl` targets Sunabako rather than Harbor.
2. **Two Harbor branches derived from slime**: One is **`radixark/miles`** above; the other is **`datamllab/HarborRL`** (open-sourced October 2026, MIT license), which hooks 200+ Harbor tasks and 40+ harnesses directly onto Slime's rollout hook. To handle GPU clusters sitting behind one-way firewalls with no public ingress, it adds a **pull-mode** OpenSandbox Hub remote worker and continuous logprob consistency profiling.
3. **Accurate scope for the GLM-5 technical report**: Zhipu's GLM-5 (`arXiv:2602.15763`) built an async RL pipeline and `Multi-Task Rollout Orchestrator` (spanning 10,000+ SWE and terminal environments) on `slime` and evaluated on Terminal-Bench, but the paper **does not** state that its internal training environments use the Harbor format — secondary claims otherwise should not be treated as primary facts.

### 2.5 MiniMax-M4: Using the Harbor Contract While Replacing the Python Orchestrator at 10K-GPU Scale

Sections 4.1–4.2 and 5.5 of [Dissecting MiniMax-M4 Post-Training and RL](#/post/minimax-m4-rl-mopd-forge) detail MSynth's four channels, Mill's four-stage isolated refinement, and Forge V2.0. Viewed through the Harbor topology lens, M4 exemplifies **Topology C at 10,000-GPU scale**: **adopting Harbor's declarative task spec and Oracle semantics while completely replacing the upstream Python orchestrator**.

Combining the technical report (`arXiv:2612.11484`) and the *Forge V2.0* blog (December 4, 2026), this split spans three layers:

- **Data and verification adhere tightly to the Harbor spec**: MSynth packages synthetic and replayed tasks across Coding, Cowork, Computer Use, and Cybersecurity as standard Harbor `(Query, World, Verifier)` triples. Mill's deterministic Stage-2 mechanical gate calls the Harbor Oracle directly, enforcing double-pass reference solutions, failing no-ops, failing single-requirement traps, and passing blind alternatives — keeping internal assets and public benchmarks in one unified schema.
- **AFlow's three-layer stack ingests multiple schemas**: AFlow's top Task Representation Layer parses **Harbor, Uni-Agent, and AFlow** schemas natively so external benchmarks onboard with minimal glue. Its middle layer decouples `Agent` (black-box/white-box harnesses) from `Service` (containers, virtual desktops, databases, graders), while its Runtime Layer runs 40+ harness-task combinations and **millions of sandbox instances per day** (including multi-worker topologies like dual-agent collaboration and red/blue cyber ranges).
- **Why 10K-GPU scale bypasses the upstream Python orchestrator**: At 2.74T parameters and 1M context, the bottleneck is no longer container startup syntax — it is cluster-level data-plane scheduling. The AFlow gateway strips side-channel compaction/summary calls; **Tree-MSA** heavy-path-first prefix-tree packing achieves a **1.77×** training speedup on heavily compacted/branched traces; the stack maintains **95.64%** end-to-end efficiency under bitwise train-inference alignment and relies on a global session table plus 5-second trajectory predictors for in-place P/D hot-swapping. That scheduling logic belongs inside the training engine, not a task format standard.

### 2.6 Horizontal Survey of Five Other Verified Open-Source Integrations

Beyond the five mainlines above, five additional open-source projects delivered reproducible Harbor integrations in H2 2026, each surfacing concrete lessons:

- **SkyRL (`skyrl-project/SkyRL`)**: Offers the clearest view of moving from Topology B to Topology A. Its Gen-1 `HarborGenerator` (February 2026) ran `Trial.run()` in-process with `X-Session-ID` consistent hashing on `VLLMRouter` and weight-version `cache_salt` for async prefix isolation (used by Mercor to train a 397B knowledge-work agent on APEX-Agents). Because relying on `collect_rollout_details` broke on context summarization, Gen-2 **`harbor_skycap`** (Sept–Dec, PRs `#2307`/`#2485`/`#2741`) leaves Harbor's text stream untouched and routes all calls through the `skycap` capture proxy to build a **`MessageGraph`** tree, with `skycap.train_paths` (`all`/`final`/custom) and top-k support logprobs. Remote Daytona/Modal sandboxes connect back through a `cloudflare` tunnel or `external_host` (frp/public relay) restricted to harness routes.
- **Prime-RL + `verifiers` (`PrimeIntellect-ai`)**: `verifiers[harbor]` wraps Harbor directories into a standard `HarborTaskset` reusing `SingleAgentEnv` / `BestOfNEnv` / `AgenticJudgeEnv` with `prime-rl` (PR `#2917`). Three pragmatic defaults stand out: enabling **`ignore_timeouts=true`** so slow inference does not look like model failure; **translating Harbor's `network_mode` (`no-network`/`allowlist`) onto both container/Prime VM firewall rules and model-hosted web-tool domain policies** so offline sandboxes cannot "escape" via hosted search; and routing `scoring.judge` calls back to the host so judge API keys never enter sandboxes.
- **Tinker (`thinking-machines-lab/tinker-cookbook`)**: Provides both `harbor_rl` and multi-turn on-policy distillation (`on_policy_distillation_harbor_multi_turn.py`). **PR `#1062`** (merged December 10, 2026) adds native `harbor_hub=true`: no local servers, tunnels, or separate sandbox accounts — Harbor Hub runs the sandboxes and streams each turn over outbound WebSocket Relay to Tinker's Capture Proxy. Tinker's issue tracker also captures three classic failure modes: shared-container grading tampering (`#979`), binary test-fixture corruption zeroing out 7 TB tasks (`#889`), and retry paths leaking sandboxes (`#943`).
- **rLLM (`rllm-org/rllm`)**: Splits training and evaluation across two paths — `rllm-model-gateway` for exact TITO capture during training, and `atif_trajectory_bridge.py` (following `continued_trajectory_ref`) for eval and debugging. Matching benchmark baselines required three subtle fixes: switching Modal from step-by-step `RUN` replay to real Dockerfile builds (`#830`), aligning verifier env vars to reproduce DeepSWE 44% (`#813`), and pinning OpenCode's `--title` flag so it stops firing extra title-generation LLM calls mid-rollout (`#786`).
- **Hugging Face TRL + OpenEnv**: `openenv harbor serve` wraps 15 verified harnesses and 23 Harbor sandboxes behind an MCP `run_rollout` tool and capture proxy, emitting a framework-agnostic **`TrainingTrace`** carrying engine-native `prompt_token_ids`, `completion_token_ids`, `per_token_logps`, `per_token_top_logps`, and mixed `loss_mask`. TRL's `HarnessAsyncGRPOTrainer` (PRs `#8609`–`#8669`) trains directly on `TrainingTrace` without retokenization, supports `--vllm-lora` incremental weight sync (`#8611`), and patched Harbor's `tar_transfer.py` with `--no-same-owner` for HF Sandboxes (`#8609`).

> [!NOTE] Ecosystem Gaps Verified as of December 2026
> Mainline source and PR audits confirm that `inclusionAI/AReaL`, `modelscope/Trinity-RFT`, `OpenRLHF/OpenRLHF`, `OpenPipe/ART`, `microsoft/agent-lightning`, and `withmartian/ares` do not yet include native Harbor integrations upstream (though external derivatives such as `VmaxAI/ares-vmax` exist). On the commercial side, Fireworks AI's Agentic RL Cookbook explicitly models its environment-local TITO sidecar for OpenCode, Pi, and Mini-SWE-Agent after the Miles Session v2 contract.

---

## 3. Training RL With Harbor: Concrete Gains and Five Unavoidable Engineering Pitfalls

### 3.1 Four Practical Engineering Gains

From a post-training team's day-to-day operations and training stability perspective, adopting the Harbor contract delivers four tangible returns:

1. **Train-eval parity and cross-framework asset reuse**: Tasks packaged as `task.toml + environment/ + tests/` serve public leaderboards, ATIF SFT trace collection, and online RL across verl, Miles, NeMo RL, or SkyRL without rewriting hundreds of container environments whenever the training stack changes.
2. **Anti-cheating isolation and dirty-sample filtering raise group-advantage SNR**: In critic-free methods like [GRPO](#/post/grpo-algorithm-mechanics), group advantages $A_i = (R_i - \bar{R}) / \sigma_R$ couple all $G$ rollouts for a prompt. A single false positive (an agent gaming a test for a fake `1`) or infrastructure false negative (a container OOM scored as `0`) skews gradients for the entire group. Separate Verifier Sandboxes (stripping symlinks/FIFOs and grading in a clean container after tearing down the agent) plus `error_policy.reward_valid` cleanly separate model failures from infra failures — often yielding bigger gains than weeks of hyperparameter tuning.
3. **In-situ black-box harness training reduces train-deploy shift**: Real coding and ops harnesses (Claude Code, Codex, OpenCode) carry their own system prompts, tool schemas, error-recovery habits, and compaction policies. Training inside a toy ReAct loop causes sharp drops once deployed in the real CLI. Harbor plus a TITO gateway lets the policy train directly under the target harness's live interaction distribution.
4. **Hub + outbound Relay lowers cold-start cost for smaller teams**: Smaller teams no longer need to maintain hundreds of polyglot Dockerfiles or operate an elastic K8s sandbox fleet from scratch. Pulling content-hash-pinned Hub datasets (like `termigen-environments` or `seta-env`) with Hosted Relay eliminates the most error-prone cross-network tunneling setup.

### 3.2 Five Recurring Engineering Pitfalls

Lining up PRs and issues across all ten frameworks shows large-scale Agentic RL teams hitting the exact same five walls:

| Pitfall Category | Failure Symptoms & Real-World Cases | Proven Engineering Mitigations |
| :--- | :--- | :--- |
| **1. Retokenization Drift, Compaction & Side-Call Pollution** | Re-tokenizing chat transcripts breaks token alignment; compaction, retries, and sub-agents break linear traces; harnesses fire hidden title-gen (`rLLM#786`) or judge (`NeMo RL#5030`) calls that leak into policy gradients | Maintain append-only prefix trees / `MessageGraph` in the proxy (Miles v2, SkyRL `skycap`, MiniMax Tree-MSA, `NeMo RL#4148`); run CPU+GPU `FIXED_TEMPLATE` suites & `--session-message-matcher` (Miles); explicitly mask side calls (AFlow, `x-ng-sampling: null`, pinning `--title`) |
| **2. Asymmetric Networking & Sandbox Callbacks** | Host agents (`terminus-2`) hit localhost/LAN, while in-container agents (`claude-code`/`codex`) calling back from cloud VMs to private GPU clusters get blocked by firewalls or `network_mode = "allowlist"` | Forward `--allow-agent-host` (`uni-agent#291`); explicit external host (Miles `--session-server-external-host`); Cloudflare/frp tunnels (SkyRL `skycap`); one-way firewall pull mode (`HarborRL`); **outbound WebSocket Relay** (Harbor Hub + `Tinker#1062`) and long-term **ASP (`PR #3023`)** brain/hand split |
| **3. TITO Prefill Storms & Multi-Turn KV Cache Thrashing** | Agents sit idle for tens of seconds during builds/tests, evicting KV prefixes; waves of long traces return simultaneously and trigger prefill storms that push concurrent decodes into `httpx.ReadTimeout` (`Miles#920`, 384-way run) | Session-affinity consistent hashing (`X-Session-ID`, `X-SMG-Routing-Key`) + versioned `cache_salt`; Agent-Aware Router + Mooncake host-DRAM L2 KV (Uni-Agent); prefill-decode disaggregation + long-tail fast lanes (Forge V2.0 / GLM-5); partial rollouts across weight syncs (`colocate_async`) |
| **4. Inverted Timeouts, Zombie Sandboxes & Backend Drift** | Client timeout shorter than Harbor `--agent-timeout` aborts whole GRPO groups and leaks containers (Miles); trainer crashes leave orphan cloud sandboxes (`Miles#3215`/`#4756`, `Tinker#943`); clouds diverge on multi-stage Dockerfiles, `tar` ownership, and binary fixtures (`rLLM#830`, `Miles#4797`, `TRL#8609`, `Tinker#889`); hosted search bypasses `no-network` (Prime `verifiers`) | Enforce `harbor --agent-timeout < client timeout`; implement `abort()` draining and startup `preflight()`; use real builds or `aenv` per provider; separate verifiers + sync network rules to hosted tools; enable `ignore_timeouts=true` where appropriate |
| **5. Compounding TIM Under Async + Low Precision + MoE** | Long-horizon rollouts span tens of minutes, stacking high policy staleness onto FP8/FP4-vs-BF16 discrete MoE Top-k routing flips and blowing up importance-sampling variance | Combine three defenses: **R3 routing replay** (via `RolloutDetail.extra["routed_experts"]`, see [R2/R3 deep dive](#/post/moe-rl-routing-replay-r2-r3)), sampler `top_logprobs`-driven **[Score Centering](#/post/score-centering-off-policy-rl-gradient)**, and **QAT / bitwise alignment** (Forge V2.0, VeOmni, Miles NVFP4/MXFP8) |

> [!WARNING] Two Details Most Likely to Break in Week One
> First, **never run TITO on an unverified chat template**: if a harness reorders JSON keys in historical tool calls on turn 2, or the model emits a non-default EOS token, static prefix matching silently degrades into full retokenization or misaligned offsets. Miles maintains CPU + 3-phase GPU verification suites and `--session-message-matcher` specifically because these bugs do not crash immediately — they quietly corrupt gradients.
> Second, **cloud sandboxes are not drop-in equivalents for local Docker**: tasks passing on local Docker frequently fail to build or score zero on E2B, Modal, or HF Sandboxes due to multi-stage `COPY`/`ADD`, `tar` ownership permissions, binary fixtures, or shared-volume differences. Open-source trackers document this repeatedly: Tinker `#889` zeroed out 7 TB tasks from binary fixture transfer bugs; TRL `#8609` patched `tar --no-same-owner` for HF Sandboxes; Miles `#4797` added `aenv` for E2B multi-stage builds. Before switching sandbox providers, require a **100% pass rate with the `oracle` agent** across the full task set as a hard admission gate.

---

## 4. Engineering Takeaways, Trends, and Selection Guide

### 4.1 Three Architectural Trends

Looking across the codebases surveyed above, three clear patterns define the Harbor + RL landscape at the end of 2026:

1. **Harbor is becoming the "OCI image spec" for agent environments, not the sole "Kubernetes"**. The task directory contract (`task.toml` + `environment/` + `tests/` + Separate Verifier) and trajectory schema (ATIF) have won cross-framework consensus because sharing specs beats fragmented maintenance. Runtime scheduling, however, diverges sharply by cluster scale. Single-node to tens-of-GPU teams get the best mileage from `harbor run`, Hosted Harbor, or in-process `Trial.run()`. At hundreds to tens of thousands of GPUs (NeMo Gym, Prime `verifiers`, MiniMax AFlow), teams consume only Harbor's declarative format and grading semantics while handing high-concurrency container pools, tail scheduling, and fault eviction to cluster-native runtimes.
2. **Integration has converged on "black-box harness + TITO gateway + prefix tree," and the gateway is sinking into core RL engines**. Early in-process `Trial.run()` flat-token pipelines broke under compaction, retries, and sub-agents. Upstream direction is now uniform: `verl#9221` pulls Uni-Agent Gateway into `verl/agent/`, NeMo RL `#4717` moves toward direct vLLM float32 logprob capture, and Miles treats Session Server v2 prefix trees as a first-class core service. Bridging multi-turn text sessions and exact token prefix trees no longer belongs in outer glue scripts — it must live inside the core data plane alongside [Radix KV Cache](#/post/sglang-radix-kv-cache) affinity routing and tree-attention packing (like MiniMax Tree-MSA).
3. **Once evaluation and training share one Hub protocol, data governance and verifier auditing become the real differentiator over raw task volume**. Harbor Hub lowers distribution and reproducibility friction, while raising exposure to contamination, harness-prompt overfitting, and weak-test reward hacking. Harbor-Index 1.0's winnowing of 6,627 candidates down to 82 tasks, Terminal-Bench 4.1's anti-cheating push, and MiniMax Mill's isolated blind-alternative + single-requirement trap gates all point to the same reality: launching thousands of containers is becoming commoditized, while continuously producing low-FN, low-FP, contamination-resistant verifiable tasks is where the real barrier sits.

### 4.2 Pragmatic Selection Guide by Team Scale and Stack

Because GPU counts, network boundaries, and existing stacks vary widely, here is a practical selection matrix based on December 2026 codebase maturity:

| Team Profile & Constraints | Recommended Starting Path | Key Rationale & Early Caveats |
| :--- | :--- | :--- |
| **Small team / research lab**<br>(single 8-GPU node or hosted API, no dedicated container ops) | **Tinker (`harbor_hub=true`)**, **TRL + OpenEnv**, or **rLLM** | Harbor Hub outbound Relay or `openenv harbor serve` skips ingress tunneling and retokenization plumbing while supporting fast LoRA iteration; watch hosted sandbox quotas/costs and provider build quirks (run `oracle` first) |
| **Mid-scale MoE team**<br>(8–64 GPUs, SGLang + Megatron stack, real CLI harnesses) | **Miles** (Agent-Server for local Docker; In-Process `subproc` for cloud sandboxes) | Most complete official Harbor recipes, with Session Server v2 prefix trees + `FIXED_TEMPLATE` tests + R3/Score Centering out of the box; teams already on upstream `slime` behind one-way firewalls can evaluate **`datamllab/HarborRL`** pull mode |
| **Teams heavily invested in `verl`** | **verl + Uni-Agent Gateway** (track `uni-agent#60` & `verl#9221`) | Reuses existing `verl` distributed training, Mooncake L2 KV, and `colocate_async`; note official Harbor recipes are still eval-first, so full async RL needs custom training-loop wiring and tracking interface changes as `verl#9221` lands |
| **NVIDIA full-stack teams**<br>(Megatron / FSDP2 + vLLM + multi-node Ray, incl. MOPD) | **NeMo RL + NeMo Gym** (`environment_servers/harbor/`) | Clean CPU env vs. GPU train/infer isolation, multi-node `STRICT_SPREAD` sharding, and unified GRPO / [MOPD](#/post/mopd-multi-teacher-on-policy-distillation) pipelines; if heavily reliant on compaction and direct logprobs, track `#4148` and `#4717` |
| **Flexible vLLM / FSDP2 research & custom env teams** | **SkyRL (`harbor_skycap`)** or **Prime-RL + `verifiers`** | Choose SkyRL `MessageGraph` for rich compaction retention and flexible path selection; choose Prime-RL + `verifiers` for `network_mode` hosted-tool anti-escape and `ignore_timeouts` decoupling |
| **100-GPU to 10K-GPU custom clusters** | **Topology C (MiniMax-M4 route)**: Harbor contract outside, custom orchestrator & gateway inside | Zero-cost access to 85+ external benchmarks and internal Mill/Oracle pipelines while keeping full control over prefix-tree packing, predictive P/D hot-swapping, and bitwise alignment; never force the upstream Python CLI orchestrator to 10K-GPU concurrency |

When moving from single-turn RL to Harbor Agentic RL, pass three gates in order before scaling concurrency:

1. **Deterministic baseline gate**: Run `harbor lint` and verify a 100% pass rate with the `oracle` agent across every task to expose Dockerfile, permission, and verifier bugs upfront.
2. **TITO & low-concurrency alignment gate**: Pass TITO template unit tests for the target model family and run a small-concurrency eval to verify zero retokenization drift, zero side-call leaks, and `harbor --agent-timeout < client timeout`.
3. **Gradual async ramp-up**: Enable R3 / Score Centering and `reward_valid` filtering at small async scale before ramping sandbox concurrency, watching prefill queue latency and KV cache hit rates continuously.

---

## References

1. Harbor Framework Team. **[Harbor: A Framework for Evaluating and Optimizing Agents and Models in Container Environments](https://github.com/harbor-framework/harbor)**. GitHub (`v0.28.0`, Apache-2.0), 2025–2026. — Primary source for Harbor's core architecture and interfaces dissected here, covering `BaseEnvironment`, ATIF, separate verifiers, `error_policy`, and Relay Server.
2. Harbor Team. **[Harbor Official Documentation](https://docs.harborframework.com/core-concepts)** & **[Harbor Hub](https://hub.harborframework.com/)**. Official Docs & Platform, 2025–2026. — First-party documentation for Task Schema 1.4, [Separate Verifier Sandboxes](https://docs.harborframework.com/news/separate-verifier-sandboxes), [Reward-Hacking Hardening](https://docs.harborframework.com/news/reward-hacking), [Relay Server](https://docs.harborframework.com/harbor-serve/relay-server), and [Harbor Hub](https://docs.harborframework.com/hosted-harbor) (GA Dec 15, 2026).
3. Mike A. Merrill, Alexander G. Shaw, Nicholas Carlini, et al. **[Terminal-Bench: Benchmarking Agents on Hard, Realistic Tasks in Command Line Interfaces](https://arxiv.org/abs/2601.11868)**. arXiv:2601.11868 (ICLR), 2026. — Terminal-Bench 2.0 benchmark paper and the direct catalyst for rewriting and launching Harbor (see also [Terminal-Bench 2.0 and Harbor](https://www.tbench.ai/news/announcement-2-0)).
4. Lin Shi, Haowei Lin, Zixuan Zhu, et al. **[Harbor Adapters and Harbor-Index: Infrastructure and a Curated Meta-Dataset for Large-Scale Agentic Evaluation](https://arxiv.org/abs/2609.04298)**. arXiv:2609.04298, 2026. — Original report on the 85 benchmark adapters (`harbor-framework/adapters`) and Harbor-Index 1.0's three-stage audit pipeline.
5. Harbor Framework Team. **[RFC 0001: Agent Trajectory Interchange Format (ATIF)](https://github.com/harbor-framework/harbor/blob/main/rfcs/0001-trajectory-format.md)** & **[RFC 0004: ATIF v2.0](https://github.com/harbor-framework/harbor/blob/main/rfcs/0004-trajectory-format-v2.md)**. GitHub, 2025–2026. — Technical specs for the unified agent trajectory schema (`prompt_token_ids`, `is_copied_context`, and v2.0 dual-mode NDJSON DAGs).
6. verl / Uni-Agent Team. **[verl-project/uni-agent](https://github.com/verl-project/uni-agent)** ([Harbor Integration](https://github.com/verl-project/uni-agent/blob/main/docs/source/quickstart/harbor-integration.md), [Gateway & Trajectories](https://github.com/verl-project/uni-agent/blob/main/docs/source/concepts/gateway-and-trajectories.md)) & **[verl#9221: Make Agentic RL a First-Class Citizen in verl](https://github.com/verl-project/verl/issues/9221)**. GitHub, 2026. — Primary sources for Uni-Agent Gateway, `MessageCodec`, `HarborTask` (PRs `#117`/`#252`/`#291`), `colocate_async` / Mooncake integration, and the core RFC merging Gateway back into `verl/agent/`.
7. NVIDIA NeMo Team. **[NeMo RL: NeMo Gym Integration Design](https://github.com/NVIDIA-NeMo/RL/blob/main/docs/design-docs/nemo-gym-integration.md)** & **[NeMo Gym: Harbor Environment Server](https://docs.nvidia.com/nemo/gym/agent-interactions/harbor)**. NVIDIA Docs & GitHub, 2026. — NeMo Gym CPU environment server five-stage lifecycle, multi-node Ray `STRICT_SPREAD` sharding, and `#4148`/`#4717`/`#5030` TITO evolution.
8. RadixArk / Miles Team. **[Miles: Harbor User Guide](https://github.com/radixark/miles/blob/main/docs/user-guide/harbor.md)**, **[Agentic Rollout & Session Server](https://github.com/radixark/miles/blob/main/docs/user-guide/agentic-rollout.md)** & **[Miles v0.1 Release](https://www.lmsys.org/blog/2026-08-18-miles-v0-1/)**. GitHub & LMSYS Blog, 2026. — Miles's three official Harbor integration modes (including `harbor-miles-v0.20.0`), Session Server v2 prefix trees, `FIXED_TEMPLATE` matrix, and MI355X high-concurrency debugging records.
9. THUDM / Zhipu AI & DataML Lab. **[THUDM/slime](https://github.com/THUDM/slime)**, **[datamllab/HarborRL](https://github.com/datamllab/HarborRL)** & **[GLM-5 Technical Report](https://arxiv.org/abs/2602.15763)**. GitHub & arXiv:2602.15763, 2026. — Upstream `slime/agent/` adapters and `TrajectoryManager`, the Slime+Harbor community HarborRL project, and GLM-5 async RL infrastructure references.
10. MiniMax. **[MiniMax-M4: Scaling Model Intelligence Under Compute Constraints](https://arxiv.org/abs/2612.11484)** & **[Forge V2.0: Cluster-Scale Agentic RL Systems and Algorithms Behind MiniMax M4](https://huggingface.co/blog/MiniMaxAI/forge-v2)**. arXiv:2612.11484 & Hugging Face Blog, 2026. — Harbor triples and Oracle checks in MSynth/Mill, AFlow's three-layer Harbor schema support, and 10K-GPU runtime design.
11. NovaSky (UC Berkeley) & Mercor. **[SkyRL](https://github.com/skyrl-project/SkyRL)** ([SkyRL Harbor Notes](https://novasky-ai.notion.site/skyrl-harbor)) & **[Training Frontier Knowledge-Work Agents: A 397B RL Training Guide with SkyRL](https://www.mercor.com/blog/training-frontier-knowledge-work-agents-a-397b-rl-training-guide-with-skyrl/)**. GitHub & Mercor Blog, 2026. — SkyRL's progression from Gen-1 `HarborGenerator` to `harbor_skycap` `MessageGraph` and Mercor's 397B RL production run.
12. Prime Intellect. **[verifiers: Harbor Taskset Documentation](https://github.com/PrimeIntellect-ai/verifiers/blob/main/docs/harbor.md)** & **[verifiers v1 Release](https://www.primeintellect.ai/blog/verifiers-v1)**. GitHub & Blog, 2026. — `HarborTaskset` format adapter, `ignore_timeouts=true`, hosted-tool network policy translation, and `prime-rl#2917`.
13. Thinking Machines Lab, rLLM & Hugging Face. **[Tinker Cookbook: Harbor RL](https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/tinker_cookbook/recipes/harbor_rl/README.md)**, **[rLLM Harbor Integration](https://github.com/rllm-org/rllm/tree/main/rllm/integrations/harbor)** & **[TRL + OpenEnv Harness Training](https://huggingface.co/blog/sergiopaniego/trl-openenv-harness-training)**. GitHub & Hugging Face Blog, 2026. — Tinker `harbor_hub=true` outbound Relay (PR `#1062`), rLLM ATIF bridge and Modal Dockerfile build fix, and OpenEnv `TrainingTrace` with TRL `HarnessAsyncGRPOTrainer`.
