---
title: "Harbor and Agentic RL Integration: Task Contracts, TITO Gateways, and Framework Adapters"
subtitle: "Zero-dependency container task specs, separate verifier sandboxes, integration topologies, and common failure modes across verl, NeMo RL, Miles, slime, and MiniMax-M4"
keywords: ["Harbor", "Agentic RL", "verl", "Async RL", "Train-Infer Consistency"]
summary: "Describes Harbor and Harbor Hub's zero-dependency task contract, separate verifiers, ATIF, and Relay architecture. Compares integration topologies, TITO capture designs, five recurring integration failures, and selection boundaries across verl, NeMo RL, Miles, slime, and MiniMax-M4."
sourceUpdated: "2026-12-29"
---

In multi-turn Agentic RL projects, writing the GRPO or DAPO loss function takes only a small fraction of engineering time. Most effort goes into three infrastructure tasks. Teams maintain hundreds of aging Dockerfiles that fail intermittently during image builds. They reconcile system prompts and tool wrappers between evaluation scripts and training environments. They also debug retokenization drift, inverted timeouts, and leaked sandboxes under semi-asynchronous rollouts.

Stanford and the Laude Institute released **Harbor** in November 2025 alongside Terminal-Bench 2.0, and the project is now at `v0.28.0`. Its companion platform **Harbor Hub** reached GA on December 15, 2026. Together they define a shared task directory contract and sandbox interface across open-source RL frameworks. This article describes Harbor's directory contract, four runtime abstractions, and Hub packaging. It then compares three integration topologies across ten RL codebases: verl, NeMo RL, Miles, slime, MiniMax-M4, SkyRL, Prime-RL, Tinker, rLLM, and TRL/OpenEnv. The final sections cover five recurring failures, selection boundaries, and pre-launch checks.

> [!NOTE] Scope Across Related Posts on This Site
> - [MiniMax-M4 Post-Training and RL](/post/minimax-m4-rl-mopd-forge) covers MSynth/Mill four-stage refinement and Forge V2.0 scheduling in full. This article focuses on how M4 adopts Harbor's declarative task contract and Oracle gate while replacing its runtime orchestrator.
> - [Routing Replay (R2 / R3) in MoE RL](/post/moe-rl-routing-replay-r2-r3) and [Score Centering](/post/score-centering-off-policy-rl-gradient) cover asynchronous and low-precision train-inference alignment. [SGLang RadixAttention and Radix KV Cache](/post/sglang-radix-kv-cache) explains multi-turn shared prefix caching. [From On-Policy Distillation (OPD) to Multi-Teacher MOPD](/post/mopd-multi-teacher-on-policy-distillation) covers merging multi-domain RL experts. The sections below cite those results directly when analyzing TITO capture, KV thrashing, and compounding TIM.

---

## 1. Harbor and Harbor Hub: Packaging Agent Environments as Versioned Artifacts

### 1.1 Why Terminal-Bench 1.0 Evolved Into Harbor

Terminal-Bench 1.0 (`harbor-framework/terminal-bench-1`, ~100 tasks, CLI `tb`) launched in May 2025. That first release tightly coupled task definitions with local Docker evaluation scripts. As labs adopted terminal tasks for large-scale evaluation and post-training, the Terminal-Bench team (Mike Merrill, Alex Shaw, Andy Konwinski, Ludwig Schmidt, et al.) rewrote the runtime. On November 7, 2025, they launched Terminal-Bench 2.0 (89 tasks, ICLR 2026 paper `arXiv:2601.11868`) and open-sourced **Harbor**.

Three engineering bottlenecks drove the rewrite.

The first bottleneck was local Docker concurrency. A single-host Docker daemon does not scale to thousands of concurrent sandboxes. Both evaluation suites and RL rollouts need direct scheduling onto cloud MicroVMs, Kubernetes, or HPC clusters.

The second bottleneck was asset duplication between evaluation and training. Labs do not use containers only for leaderboards. They reuse the same environments for SFT trajectory collection, online RL rollouts, and harness tuning.

The third bottleneck was the $M \times N \times K$ adapter matrix. Each new benchmark ($M$), agent harness ($N$), or sandbox backend ($K$) forced every framework to duplicate glue code. Upstream anti-cheating fixes also failed to propagate across benchmarks.

Over the next year, the project moved from `laude-institute/harbor` to `harbor-framework/harbor` under Apache-2.0. Version `v0.28.0` shipped on December 4, 2026, followed by **Harbor Hub** GA on December 15. The terminal benchmark track continued iterating: TB 2.1 fixed 28 tasks in May 2026, followed by TB 3.0 (74 tasks), TB-Science 0.1 (70 tasks), and TB 4.0 (66 tasks). In November 2026, TB 4.1 hardened verifiers against reward hacking. The cross-benchmark meta-dataset **Harbor-Index 1.0** launched in July 2026 (`arXiv:2609.04298`). Its authors filtered 6,627 candidates across 54 adapted benchmarks through difficulty, LLM, and human audits down to 82 tasks across 29 benchmarks.

### 1.2 Zero-Dependency Task Contract and Directory Spec

The key design decision behind Harbor's cross-framework adoption is that its task format has zero runtime dependency on the `harbor` Python package. A valid Harbor Task is a self-contained directory. Any training engine can read the TOML file, launch the container, and execute the test script without using Harbor's Python orchestrator:

```text title="Standard Harbor Task Directory Layout"
my-task/
├── task.toml            # schema_version = "1.4": resources, network, timeouts, artifacts & verifier mode
├── instruction.md       # Natural-language task prompt given to the agent
├── environment/         # Dockerfile, docker-compose.yaml (multi-container/sidecar), or Apptainer.def
├── solution/            # solve.sh (Linux) or solve.bat (Windows), Oracle reference solution
├── tests/               # test.sh (or test.bat), optional tests/Dockerfile, optional .harborignore
└── skills/              # Optional: reusable agent skills directory
```

Since April 2026, the spec has also supported Multi-step Tasks. These tasks replace a single `instruction.md` with `steps/step-1/{instruction.md, tests/, solution/, workdir/setup.sh}`. Authors order stages via `[[steps]]` in `task.toml` and select score aggregation with `multi_step_reward_strategy = "mean" | "final"`.

Below is a minimal `task.toml` (`schema_version = "1.4"`) showing resource isolation, network allowlists, MCP service declarations, and the separate verifier contract:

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

Beyond CPU, memory, disk, and Linux/Windows settings, `[environment]` supports `gpus`, `gpu_types`, and GKE `tpu = {type, topology}`. It also supports `[environment.healthcheck]` and `${VAR}` environment templates. Paired with `.harborignore` to exclude local dev scripts and verifier unit tests, one task directory runs unchanged across local Docker, cloud sandboxes, and cluster orchestrators.

### 1.3 Four Core Abstractions: Environment, Agent / ATIF, Verifier, and Relay

At runtime, Harbor `v0.28.0` splits evaluation and RL sampling into four orthogonal layers orchestrated by `Job → TrialQueue → Trial`:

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

`BaseEnvironment(ABC)` in `src/harbor/environments/base.py` requires 9 core abstract methods: `type()`, `_validate_definition()`, `async start(force_build)`, `async stop(delete)`, `async upload_file()`, `async upload_dir()`, `async download_file()`, `async download_dir()`, and `async exec(command, cwd, env, timeout_sec, user)`. The base class also provides `run_healthcheck()`, `download_dir_filtered()`, `attach()`, ephemeral `session_id`, and persistent `context_id`. Users can load custom backends dynamically via `--env module.path:ClassName`.

`src/harbor/models/environment_type.py` defines 41 built-in enum backends across roughly 39 providers in three groups.

Local and HPC backends cover 5 options: `docker`, `podman`, `apple-container`, `sbx` (Docker Sandboxes), and `singularity` for SLURM/HPC clusters. `singularity` converts Docker images to `.sif` files and executes commands over HTTP via an in-container FastAPI server.

Kubernetes and cloud infrastructure backends cover 6 options: `gke` (with GPU and TPU slices), `ack` (Alibaba Cloud ACK), `openshift`, `ec2`, `aca-sandbox` (Azure Container Apps Sandboxes), and `skypilot`.

Cloud sandboxes, MicroVMs, and desktop backends exceed 28 options. Built-ins include `daytona` (with explicit `daytona-v0` and `daytona-v2`), `modal`, `e2b`, `runloop`, `cwsandbox` (CoreWeave), `prime` (Prime Intellect Sandboxes), `opensandbox`, `hf-sandbox` (Hugging Face), `novita`, `kata`, `cua-cloud`, `use-computer`, `hyperbrowser`, and `snowflake` (Cortex Sandboxes). As of `v0.28.0`, **Cloudflare is not a built-in Harbor `EnvironmentType`**. Some secondary articles confuse SkyRL's Cloudflare tunnel proxy with a built-in Harbor sandbox provider.

In-container agents face a conflict: they need outbound access to call model APIs, yet tasks require `no-network` isolation against cheating. To solve this, the Harbor community proposed **ASP (Agent Sandbox Protocol, RFC PR `#3023`)**. ASP keeps the harness inference loop, API calls, and API keys outside the container while controlling the filesystem and shell inside via `.asp.json` and SSH. This cuts sandbox egress without blocking model calls.

#### 2. `BaseAgent` / `BaseInstalledAgent` and the ATIF Trajectory Protocol

The agent layer provides two base classes.

`BaseAgent` runs on the host or control plane and drives the sandbox through `BaseEnvironment`. Built-in subclasses include `terminus-2`, `oracle`, `nop`, `computer-1`, `dspy-rlm`, and custom RL loops. Each agent declares capabilities such as `atif`, `resume`, `handoff`, and `windows` via `AgentCapabilities`.

`BaseInstalledAgent` installs and runs real CLI coding agents **inside the container**. Its lifecycle runs four stages in sequence. First, `install(environment)` installs dependencies, though prebuilt images can skip it via `--ak skip_install=true`. Second, `configure(environment)` runs on every trial to inject credentials, MCP servers, and launch scripts. Third, `run(...)` executes the task while separating `exec_as_root` from `exec_as_agent`. Fourth, `populate_context_post_run(context)` records post-run outputs.

As of `v0.28.0`, `AgentName` pre-integrates **53 agents**, including `claude-code`, `codex`, `openhands`, `opencode`, `mini-swe-agent`, `swe-agent`, `gemini-cli`, `copilot-cli`, `cursor-cli`, `aider`, `deepseek-harness`, `qwen-coder`, `kimi-cli`, and `nemo-agent`. Harbor can also launch 36+ additional Agent Client Protocol agents through the **ACP Registry** (`--agent acp:<agent_id>`).

To normalize logs across diverse harnesses for SFT and online RL, Harbor defines **ATIF (Agent Trajectory Interchange Format, RFC 0001)**. The current production schema is **ATIF-v1.8**, written to `agent/trajectory.json`. Four fields prevent retokenization drift in RL:

- `prompt_token_ids`, `completion_token_ids`, and `logprobs` in `Step.metrics` preserve exact sampled token IDs and log-probabilities from the inference engine, avoiding chat-template retokenization mismatches before training.
- `Step.is_copied_context` (added in v1.5) flags summary turns copied across continuations or compactions so trainers do not double-train prior steps.
- `Step.llm_call_count` (added in v1.7) pairs with `subagent_trajectories` to mark deterministic non-LLM orchestration steps (`llm_call_count = 0`) while keeping sub-agent branches.
- `RolloutDetail.extra: dict[str, list[Any]]` on `AgentContext` provides a per-turn extension dictionary for MoE RL. Source comments give `{"routed_experts": [...]}` as the reference payload for R3 routing replay.

For traces with rollbacks, forks, context compaction, and background sub-agents, Harbor is developing **ATIF v2.0** under RFC 0004 and `harbor-framework/atif` (`atif==2.0.0rc1`). It pairs a crash-safe append-only event stream (`.atif-e.jsonl`) with rolled-up analytical traces (`.atif.jsonl`) to model non-linear DAGs. NVIDIA NeMo Agent Toolkit (`nat.atif`), SkyRL, Arize Phoenix, and Comet Opik have also adopted ATIF.

#### 3. Verifier Sandbox Isolation, Anti-Cheating Tooling, and `error_policy`

Early shared-container grading (`environment_mode = "shared"`) uploaded `tests/` to `/tests/` only after the agent exited. Even so, a malicious or runaway agent could modify system binaries, leave background daemons running, or plant fake files under `/logs/verifier/`.

In May 2026, Harbor introduced **Separate Verifier Sandboxes**, now the default from `harbor task init`:

1. Remove stale reward files (`_remove_reward_files()`) and stop primary service processes.
2. Snapshot only paths listed in `task.toml`'s `artifacts`, **stripping symlinks and named pipes (FIFOs)** to block path traversal.
3. **Destroy the agent sandbox**.
4. Start a fresh verifier sandbox, copy the snapshotted artifacts to their original paths, and run `/tests/test.sh`. Image precedence runs `[verifier.environment].docker_image` → `tests/Dockerfile` / `docker-compose.yaml` → clean agent base image.

This separation also supports `harbor regrade`. When a test script turns out to be leaky or incomplete, teams can re-score saved artifact snapshots with an updated verifier without repeating agent rollouts.

Verifier scripts report rewards through two files. `/logs/verifier/reward.txt` stores a single binary `0/1` or float scalar, while `/logs/verifier/reward.json` stores a multi-metric dictionary. If both exist, `reward.json` takes precedence. If neither exists, Harbor raises `RewardFileNotFoundError`. For complex multi-criteria grading, `harbor-rewardkit` provides 20+ file, command, HTTP, image, and trajectory checkers with weighted partial credit, unprivileged execution, and TOML specs. Before committing tasks, teams run `harbor lint` (checking `agent-image-test-leak`, `shared-verifier`, `compose-privileged`, `compose-writable-bind-mount`, and `unpinned-image`) and `harbor check` (an 11-rubric audit).

For RL training, **`error_policy.py`** (merged November 2026) maps every runtime exception to `(should_retry, should_grade, has_valid_reward)` and writes `result.reward_valid`:

| Exception Category | Representative Exceptions | `(retry, grade, reward_valid)` | RL Trainer Handling |
| :--- | :--- | :---: | :--- |
| **Model Capability Failure** | `AgentTimeoutError`, `ContextWindowExceededError`, `NonZeroAgentExitCodeError` | `(False, True, True)` | Grade normally and retain 0 or partial reward for gradient updates |
| **Sandbox & Infra Failure** | `EnvironmentStartTimeoutError`, `SandboxBuildFailedError`, `SandboxLikelyOutOfMemoryError` | `(True, False, False)` | Retry with exponential backoff via `RetryConfig`, and **never feed into RL gradients** |
| **External Inference API Fluctuation** | `ApiRateLimitError`, `ApiOverloadedError` | `(True, True, False)` | Retry so rate limiting is never misclassified as policy regression |

Separating model task failures from container OOMs or image-pull timeouts prevents infrastructure faults from injecting false zeros into GRPO group baselines.

#### 4. Harbor Server and Outbound WebSocket Relay

At the scheduler layer, Harbor expands `(tasks × agents × n_samples)` through `Job → TrialQueue → SingleStepTrial / MultiStepTrial`. JobConfig v2 promotes `n_concurrent_trials`, `retry`, and `n_samples` to top-level keys. The CLI also supports resume, `harbor run --diff` incremental runs, and `--record` replay.

`harbor serve` (added November 2026, default port `8390`) runs the scheduler as a persistent daemon. It exposes HTTP APIs, a `--server` CLI mode, a Python SDK (`Harbor` / `AsyncHarbor`), and an MCP control plane. Training loops can submit, pause, cancel, or retry single rollouts.

The **Relay Server** links public-cloud sandboxes to private GPU clusters. Teams can self-host it via `harbor serve --relay-url` or use Harbor Hub's Hosted Relay:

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

The training cluster opens one **outbound WebSocket** to the Relay. No public inbound ports or reverse proxies are needed on the GPU cluster. On every model call, Relay injects a rollout-scoped token and rewrites the path to `/r/rollout_id/{rid}/request_id/{req_id}/...`. The capture proxy records exact token IDs and logprobs. Once the separate verifier finishes grading, the async trainer joins traces with rewards by `rollout_id` and discards `reward_valid=false` failures.

### 1.4 Harbor Hub: From Git Repo Drift to Content-Addressed Packages

**Harbor Hub** (`hub.harborframework.com`, GA on December 15, 2026) extends the task contract into a versioned registry and hosted execution service. It replaces raw Git distribution, which suffered from version drift and non-reproducible runs.

For versioning, a Task (`org/task`) is the atomic unit. A Dataset (`org/dataset`) pins each task's **content-hash digest**, revision number, and semantic tag (such as `@4.0.0`) inside `dataset.toml`, plus an optional `official-config.yaml` to lock evaluation settings. Packages stay private by default and support org-level sharing via `harbor task/dataset share`.

For trace storage, `harbor run --upload` and `harbor upload` store full trial results and ATIF trajectories. Engineers can pull traces back via `harbor trial download --trajectory` for offline SFT or failure analysis.

For hosted execution, users launch up to 1,000 concurrent managed cloud sandboxes via CLI (`harbor run --launch`), REST (`POST /job-submit`), or OAuth MCP. Hosted Harbor includes `gateway` / `direct` credential proxying, hosted `regrade --launch`, and Hosted Relay. Default leaderboards accept only cloud runs launched with `--launch --add-leaderboard` under `official-config.yaml`. Blocking manual local uploads ensures every score drills down to raw trials.

Local directories, Git repositories (`--repo org/repo`), and custom `registry.json` files remain fully supported alongside Harbor Hub, preventing vendor lock-in.

By December 2026, the community had built **85 benchmark adapters** (`harbor-framework/adapters`) and **103 dataset directories** (`harbor-framework/harbor-datasets`):

| Domain | Representative Benchmarks and Datasets |
| :--- | :--- |
| **Coding & Software Engineering** | SWE-bench Verified (500) / Multilingual (300) / Pro (731), SWE-Lancer Diamond (463), SWT-Bench Verified (433), FeatureBench (200), CooperBench (652), CodeContests (9,644), CRUST-bench, AlgoTune, GSO, SWE-Atlas |
| **Terminal, GUI & Enterprise** | Terminal-Bench 2.0–4.1, Harbor-Index 1.0, OSWorld, GAIA / GAIA2, TheAgentCompany, Tau3-Bench, BFCL (3,641), SpreadsheetBench Verified (400), DevOpsGym, CyberGym, BountyBench, OTel-Bench, FinanceAgent |
| **Science & Reasoning** | BixBench (205), LAB-Bench (181), ScienceAgentBench, ReplicationBench, ResearchCodeBench, MedAgentBench (300), GPQA Diamond, HLE, ARC-AGI-2 |
| **Synthetic & Open RL Training Sets** | `termigen-environments@1.0` (3,566 verified terminal containers), `seta-env@1.0` (1,376 tasks), `vmax-tasks@1.0` (1,043 tasks), Abundant AI `SWE-gen-{JS,Java,Rust,Go,Cpp}` (1,000 tasks per language), `openthoughts-tblite@2.0`, `nvidia/Nemotron-Terminal-Synthetic-Tasks` |

![Harbor task directory contract, separate verifier sandbox, and Harbor Hub / Relay architecture](./assets/harbor-task-hub-lifecycle.svg)

---

## 2. How Major Open-Source RL Frameworks and Frontier Systems Integrate Harbor

Open-source RL frameworks and frontier labs integrate Harbor using **three architecture topologies**.

The first is **Topology A: Black-Box Harness + TITO Capture Gateway**, now the most common design. External CLI agents (`claude-code`, `codex`, `opencode`, `mini-swe-agent`, `terminus-2`) run unmodified over text APIs. The training side deploys a stateful OpenAI/Anthropic-compatible proxy (Gateway or Session Server). The proxy renders the chat template on turn 0, reuses engine-emitted token IDs on later turns, and tokenizes only new tool outputs incrementally. On compaction, retries, or sub-agents, the proxy maintains a prefix tree or graph. Examples include Uni-Agent Gateway, Miles Session Server v1/v2, SkyRL `skycap`, Tinker Capture Proxy, rLLM Gateway, and OpenEnv `TrainingTrace`.

The second is **Topology B: In-Process `Trial.run()` + Harness-Side Export**. Rollout workers call Harbor's `Trial.run()` inside the worker process and rely on `collect_rollout_details` for per-turn tokens. This approach needs the least code, but it assumes strictly linear histories without context summarization. Real harnesses that compact history or launch sub-agents break this assumption. Examples include SkyRL Gen-1 `HarborGenerator` and the closed PR `verl#6444`.

The third is **Topology C: Harbor as Task IR + Cluster-Native Orchestrator**. Platform and hyper-scale teams adopt Harbor's directory spec, container builds, and Verifier/Oracle semantics as an intermediate representation (IR). At high concurrency, they bypass Harbor's Python CLI orchestrator. Custom cluster schedulers, sharded Ray services, or VM pools read task directories directly and own the inference gateway. Examples include MiniMax-M4 (AFlow / MSynth / Mill), NVIDIA NeMo Gym `environment_servers/harbor/`, and Prime `verifiers` `HarborTaskset`.

![Comparison of three integration topologies used by open-source RL frameworks and frontier systems for Harbor](./assets/harbor-rl-integration-topologies.svg)

The table below compares verified integrations across ten frameworks and systems as of December 2026:

| Framework / System | Repo / Maintainer | Harbor Integration Status | Topology | Token / Logprob Capture (TITO) | Train / Infer Stack | Sandbox & Scheduling |
| :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| **verl + Uni-Agent** | `verl-project/verl` + `uni-agent` | Official Gateway rollout & eval (`#117`/`#252`/`#291`), full RL recipe in `#60`, core merge RFC `#9221` | **A** | Gateway `MessageCodec` incremental tokenization & merge + `topk_log_probs` + R3 routing | vLLM / SGLang + verl (FSDP / Megatron / VeOmni) | Harbor `docker`/`modal`/`e2b` + Agent Aware Router + Mooncake L2 KV + `colocate_async` |
| **NVIDIA NeMo RL + Gym** | `NVIDIA-NeMo/RL` + `Gym` | Official native `environment_servers/harbor/`, `#4148`/`#4717` adding full-tree & direct vLLM capture | **C** (adding direct TITO) | Currently via vLLM `/tokenize` + `_ng_model_sampling` (`#5030`) + `top_logprobs`, `#4717` targets direct fp32 logprobs | vLLM HTTP + Megatron / FSDP2 (GRPO / MOPD) | CPU-only env servers + multi-node `NemoGym` Ray Actors (`STRICT_SPREAD`), Docker / OpenSandbox / Singularity |
| **Miles** | `radixark/miles` (RadixArk / SGLang core) | **3 official modes**, plus maintained `harbor-miles-v0.20.0` branch | **A** (also in-process `Trial.run()`) | **Session Server v1/v2 append-only prefix tree** + `FIXED_TEMPLATE` test matrix + R3 + Score Centering | SGLang + Megatron-LM (default) / FSDP2 / TorchTitan | Agent-Server (Docker/Daytona), In-Process `subproc` (E2B/Modal/Daytona/Novita/`aenv`), Multi-LoRA Tinker |
| **slime (+ HarborRL)** | `THUDM/slime` + `datamllab/HarborRL` | **No** native Harbor merge in upstream `THUDM/slime` (`#1154` closed), derivatives are `Miles` & `HarborRL` | Custom upstream, `HarborRL` is **A** | Upstream `slime/agent/adapters` sends `input_ids` + `X-SMG-Routing-Key` + `TrajectoryManager` | SGLang + Megatron-LM / FSDP + Ray | Upstream examples use Sunabako, `HarborRL` supports Docker & one-way firewall pull-mode OpenSandbox Hub |
| **MiniMax-M4** | MiniMax (`arXiv:2612.11484` / Forge V2.0) | Large-scale adoption of Harbor triples & Oracle, AFlow top layer parses Harbor / Uni-Agent schemas natively | **C + A** | Bitwise train-infer alignment (95.64% E2E) + **Tree-MSA** (1.77× speedup) + gateway side-call filtering | Custom colocated EPD Rollout + Fast MegaEngine + Trainer (CISPO / MOPD) | Millions of daily sandboxes + 40+ harness combos + 5s predictive P/D hot-swap |
| **SkyRL** | `skyrl-project/SkyRL` (NovaSky) | Both generations coexist: Gen-1 `HarborGenerator` → Gen-2 **`harbor_skycap`** (`#2307`/`#2741`) | **B → A** | `skycap` builds `MessageGraph` tree traces + top-k support logprobs (`#2485`) + `train_paths` picker | vLLM (`VLLMRouter` `consistent_hash` + `cache_salt`) + FSDP / Megatron | Daytona / Modal / Docker, `cloudflare` tunnel or `external_host` proxy exposure |
| **Prime-RL + verifiers** | `PrimeIntellect-ai/prime-rl` + `verifiers` | Official `verifiers[harbor]` `HarborTaskset` (`prime-rl#2917`) | **C** | Async token/logprob capture via `verifiers` + `prime-rl` | vLLM / SGLang + `prime-rl` (FSDP2 Async RL) | Docker / Prime VM, translates `network_mode` to hosted-tool allowlists + `ignore_timeouts=true` |
| **Tinker** | `thinking-machines-lab/tinker-cookbook` | Official `harbor_rl` & multi-turn OPD, PR `#1062` adds native `harbor_hub=true` Relay | **A** (outbound Relay) | Capture Proxy records tokens & logprobs directly from Tinker API keyed by rollout ID | Managed Tinker train/infer API (PPO / GRPO / OPD) | Harbor Hub managed sandboxes or Modal / Daytona, zero inbound tunneling |
| **rLLM** | `rllm-org/rllm` | Official `rllm/integrations/harbor/` + `examples/harbor_swe/` (`#617`–`#887`) | **A** | `rllm-model-gateway` for training capture + `atif_trajectory_bridge.py` for eval & debugging | Tinker (async) or verl / vLLM | Modal (real Dockerfile builds `#830`) / Daytona / Docker |
| **TRL + OpenEnv** | `huggingface/trl` + `openenv/OpenEnv` | Official experimental black-box path: `openenv harbor serve` + `HarnessAsyncGRPOTrainer` (`#8609`–`#8669`) | **A** | Framework-agnostic `TrainingTrace` (engine token IDs + logps + `top_logps` + mixed `loss_mask`) | vLLM / SGLang (with `--vllm-lora` sync) + TRL | 15 harnesses × 23 Harbor sandboxes (incl. HF Sandboxes `tar` patch `#8609`) |

### 2.1 verl (Uni-Agent): From Standalone Sub-Project Back Into Core Gateway

In May 2026, contributors opened **`verl-project/verl#6444`** to add `HarborAgentLoop` directly inside `verl/experimental/agentic_rl_harbor/`. That PR wired `_build_step_wise`, `_merge_stepwise`, and `qwen3_acc_thinking.jinja2` into `fully_async_policy`. Maintainers closed it and moved multi-turn Agentic RL into the official sister repository **`verl-project/uni-agent`**, launched the same month.

Inside `uni-agent`, Harbor support shipped in three PRs. PR `#117` (August 2026) added Harbor CLI evaluation. PR `#252` (October) added Gateway rollout recipes for Terminus-2 and OpenHands. Those recipes scored **69.8** on SWE-bench Verified with `Qwen3.6-35B-A3B` and **67.4** on Terminal-Bench 2.1 with `GLM-5.2-733B-A40B`. PR `#291` then added `add_model_host_to_allowlist`, forwarded `--allow-agent-host` so allowlisted containers can reach the host gateway, and added DeepSeek V4 template support.

The end-to-end control and data path runs as follows:

```text title="verl + Uni-Agent Harbor Integration Pipeline"
verl LLMServerManager
  └─▶ AgentFrameworkRolloutAdapter
        └─▶ Uni-Agent Gateway (/sessions/{session_id}/v1/{chat/completions,responses,messages})
              ├─▶ MessageCodec incremental tokenization, continuous token merging, topk_log_probs & R3 routing
              └─▶ Agent Runner ──▶ HarborTask (@register_task("harbor"))
                    └─▶ subprocess: harbor trial start --path <task> --agent <name> --env <backend>
                          └─▶ parse harbor/result.json ──▶ TaskResult ──▶ TransferQueue ──▶ verl Trainer
```

Three implementation mechanisms handle protocol and system details.

For multi-protocol env injection, `uni_agent/tasks/harbor/task.py` sets `LLM_BASE_URL`, `OPENAI_BASE_URL`, `OPENAI_API_BASE`, `HOSTED_VLLM_API_BASE`, and `ANTHROPIC_BASE_URL` to the session gateway URL on subprocess start. It also requires the `hosted_vllm/` model prefix so Harbor's internal LiteLLM client routes locally instead of calling public endpoints.

For Gateway TITO and branch tracking, `MessageCodec` encodes tool outputs incrementally and merges contiguous tokens into `(prompt_ids, response_ids, response_mask)`. It optionally records `response_topk_ids` and `response_topk_log_probs` for [Score Centering](/post/score-centering-off-policy-rl-gradient), plus R3 MoE routing metadata. For Claude Code sub-agents and compaction, Gateway tracks `AgentContext` via `x-claude-code-session-id`, `agent-id`, and `parent-agent-id`, paired with `enable_last_assistant_rollback` and `trajectory_selection` (`all`, `longest`, or custom).

At the system layer (`docs/source/concepts/rl-systems.md`), exact gateway prefixes pair with the **Agent Aware Router and Mooncake host-DRAM L2 KV cache** to curb multi-turn recompute. Scheduling combines `colocate_async` / `hybrid_async` to keep sandboxes alive across weight syncs for partial rollouts. That design runs 2.98×–3.2× faster than sync training on 128K / 200-turn tasks, alongside **Laminar** barrier-free weight relay and **VeOmni** online QAT weight sync.

As of late 2026, this integration remains evaluation-first. `HarborTaskConfig` in `uni_agent/tasks/harbor/task.py` is still commented as `Configuration for one evaluation-only Harbor CLI trial`. Quickstart scripts invoke `parallel_infer_verl.py`, and the complete RL training recipe stays open in **`uni-agent#60`**. Meanwhile, **`verl-project/verl#9221`** cites MiniMax Forge V2.0's AFlow split and proposes moving `gateway/`, `framework/`, and `agent_aware_router/` back into `verl/agent/`. Under that proposal, `uni-agent` drops `verl` imports and acts as a standalone agent runtime speaking a versioned protocol for in-process plugins or Miles-style remote `/run` services.

### 2.2 NVIDIA NeMo RL + NeMo Gym: Decoupled CPU Environment Servers and Ray Sharding

NVIDIA splits the CPU environment control plane from the GPU training and inference plane.

#### NeMo Gym CPU Environment Server

`environment_servers/harbor/` in `NVIDIA-NeMo/Gym` runs a format-native Harbor Environment Server on CPU only, using zero GPU memory. PR `#4826` deprecated the earlier thin `harbor_agent` wrapper. The server reads local Harbor directories and `harbor:` Hub datasets directly. Each episode executes five stages in order:

- `Seed` validates the task digest, launches single containers or Docker Compose stacks (PR `#4689`, across Docker, OpenSandbox, and Singularity), and runs Dockerfile `RUN`, `ENTRYPOINT`, and healthchecks.
- `Activate` opens the agent session for in-container agents (`codex_agent`, `opencode_agent`, `claude_code_agent`, `pi_agent`, `miniswe_sandboxed_agent`) or host-driven agents (`terminus_2_sandboxed_agent`, `harbor_oracle_agent`), forwarding MCP servers (PR `#6292`) and multi-step `[[steps]]` (PR `#4819`).
- `Close` ends the session and writes `/logs/agent/trajectory.json`.
- `Verify` runs `/tests` in a shared or separate verifier sandbox (PR `#6566`) and reads `reward.json` or `reward.txt`.
- `Cleanup` removes sandboxes and temporary files.

#### NeMo RL Scheduling and TITO Capture

`NVIDIA-NeMo/RL` runs data-parallel vLLM HTTP workers (`/v1/chat/completions` and `/tokenize`) alongside `NemoGym` Ray Actors distributed across nodes with `STRICT_SPREAD` (`env.nemo_gym.shards`). Samples route to `harbor` by `task_id.taskset` or across harnesses via `multi_harness.routes`. Finished rollouts stream out-of-order to Megatron or FSDP2 GRPO/MOPD trainers, while a monotonic `_ng_task_index` (PR `#4245`) ensures exact checkpoint resume.

For TITO and sampling control, PR `#5030` injects per-rollout `_ng_model_sampling` parameters. It skips non-trainable judge calls marked `x-ng-sampling: null` and returns `top_logprobs` for Score Centering. Mainline still routes through Gym's Model Server for Responses-to-Chat conversion followed by vLLM `/tokenize` recovery. Two active PRs aim to remove that hop. PR **`#4148`** upgrades episode capture to an exact-call tree for sub-agents and compaction. PR **`#4717`** bypasses the Gym proxy to accumulate native float32 tokens and logprobs directly inside the vLLM worker. PR `#4170` separately tracks R3 routing replay for FSDP2 and NeMo Gym.

### 2.3 Miles: Three Official Integration Modes and Session Server v2 Prefix Trees

RadixArk and SGLang core engineers maintain **Miles** (`radixark/miles`, created October 2025, v0.1 August 2026). It is forked from and co-evolving with `slime` (listed in `THUDM/slime#2047`). Miles keeps `slime`'s SGLang, Megatron-LM (plus FSDP2 and TorchTitan), and Ray architecture. For large MoE models, it adds P2P RDMA weight sync, NVFP4/MXFP8 training, R3 routing replay, fully async scheduling, and ROCm MI355X support.

#### Three Official Integration Modes

Miles maintains three official Harbor modes for different infrastructures.

The first is **Agent-Server Mode** (`examples/swe-agent-harbor-docker`), built for local Docker daemons or remote Daytona clusters. It includes recipes for sync GRPO, disaggregated full-async RL (`run-glm47-flash-agentic-async.py`), and multi-node 744B MoE LoRA (`run_glm52_lora_tb2_daytona.py`). On the rollout side, `swe_agent_function.py` holds a long-lived `httpx` client with TCP keepalive and transport pool limits (PR `#3917`). It talks to `miles_agent_server.py` on **`harbor-framework/harbor@harbor-miles-v0.20.0`**, which continued syncing commits as of December 15, 2026. The server starts sandboxes, points agents to Miles's session URL, runs Harbor grading, and uses `abort()` to drain in-flight trials on oversampling cutoffs.

The second is **In-Process Cloud Sandbox Mode** (`examples/experimental/harbor`, PR `#2806`+). It removes the intermediate agent server. `harbor_agent_function.py` builds `TrialConfig` and calls `Trial.run()` inside the rollout worker, while model calls and TITO capture flow through Miles Session Server. PR `#3717` adds `subproc` isolation (one subprocess per trial) so a straggler trial cannot stall the main event loop. Cloud backends include E2B, Modal, Daytona, Novita (PR `#4435`), and **AgentENV** (`aenv` CLI, PR `#4797`). `aenv` handles multi-stage Dockerfiles with `COPY`/`ADD` that E2B cannot build natively. Operational controls add startup `preflight()` checks (PR `#4801`), `HARBOR_CPU_ENFORCEMENT_POLICY` (PR `#3345`), forced E2B teardown (PR `#4756`), and Daytona orphan cleanup (PR `#3215`).

The third is **Multi-LoRA Tinker Mode** (`examples/multi_lora/harbor_tinker`, PRs `#3682` and `#3684`). Miles exposes a Tinker-compatible multi-LoRA gateway, such as 4 train + 4 rollout H200s running `Qwen3.6-35B-A3B` LoRA rank 16. `tinker_agent` runs Terminal-Bench 2 in E2B sandboxes via the capture proxy and updates LoRA adapters directly with PPO.

#### Session Server v2 Prefix Trees and the `FIXED_TEMPLATE` Matrix

Miles centers its capture layer on the **Session Server and TITO Verification Matrix** (`docs/user-guide/agentic-rollout.md`).

For token ownership, agents send full `messages` histories as usual, and Session Server rejects caller-supplied `input_ids` with HTTP 400. After rendering turn-0 `input_ids`, the server checkpoints `(prompt_ids, output_token_ids, logprobs)` returned by SGLang. On later turns, it finds the longest matching checkpoint and **tokenizes only the new tool output**. Version 1 supported at most 1 turn of tail rollback. **Version 2 uses an Append-Only Prefix Tree** that forks at the deepest common prefix on rewrites, compaction, or retries without overwriting prior nodes. Before training, `--session-sample-picker-path` (such as `drop_rolled_back_leaves` or `drop_same_prompt_retries`) selects which leaves enter the batch. PR `#5208` adds `--session-fit-max-seq-len` to tighten per-turn `max_tokens` or return 400 near the context cap, preventing unannounced SGLang truncation from breaking alignment.

For template correctness, chat templates vary across model families on tool-call endings, reasoning-block closure, and consecutive same-role messages. Miles maintains a `--tito-model` registry for six model families: Qwen3/3.5/3.6/3.8, GLM-4.7/5/5.2/5.3, Nemotron 3, Kimi K2.5–K3.1, MiniMax M2.5/M2.7, and DeepSeek-V3.2/V4/V4.1. Each family must pass CPU template tests (`verify_chat_template.py`) and three-phase GPU checks (`spec`, `truncate`, and `normal` in `verify_session_tito_tokenizer.py`). Runtime checks add `roles_after_tool_call` guards and zero-masked closing tokens (`loss_mask = 0`) on truncated turns. `--session-message-matcher` (`strict`, `loose_tool_call`, or `role_content_only`) handles harnesses that reorder JSON keys in tool arguments.

In 384-way concurrent SWE runs on 8–32 MI355X GPUs with `Qwen3-30B-A3B`, the Miles team recorded four failures. First, PR **`#920`** traced a **TITO Prefill Storm** where waves of long prefixes preempted decodes into `httpx.ReadTimeout`. Second, PRs `#3916`, `#3917`, `#3918`, and `#3920` exposed connection pool exhaustion and overlong truncation cases, adding `mask_truncated_zero_reward`. Third, PR `#3113` showed overly strict gating rejecting non-standard EOS tokens. Fourth, timeout hierarchy inversion occurred when client `AGENT_TRIAL_TIMEOUT` (default `7200s`) was shorter than Harbor's `--agent-timeout` (such as `5400s`), which aborted whole GRPO groups and leaked orphan sandboxes.

### 2.4 slime and Its Derivatives: Mainline Decoupling and Two Harbor Branches

Checking December 2026 mainline code clarifies three separate tracks around `THUDM/slime`.

First, upstream `THUDM/slime` mainline has **no** native Harbor integration. An early TB 1.0 (`tb run`) evaluation PR **`#1154`** (leaving TB 2.0 `harbor run` as a TODO) closed in January 2026. Instead, upstream `slime` built a generic adapter layer in `slime/agent/` (PRs `#1923`, `#2005`, `#2124`, and `#2161`). Workers use `--custom-generate-function-path` with `AnthropicAdapter` or `OpenAIAdapter` to send `input_ids` and `return_logprob=True` directly to SGLang. Routing pins [SGLang Radix KV Cache](/post/sglang-radix-kv-cache) affinity via `X-SMG-Routing-Key` and `--router-policy consistent_hashing` (PR `#1588`). A node-based `TrajectoryManager` splits multi-branch histories into `subagent`, `wipe` (pre-compaction), and `final` segments under one `rollout_id`. Mainline `examples/coding_agent_rl` targets Sunabako rather than Harbor.

Second, two Harbor branches derive from `slime`. One is **`radixark/miles`**, covered above. The other is **`datamllab/HarborRL`** (open-sourced October 2026, MIT license), which wires 200+ Harbor tasks and 40+ harnesses onto Slime's rollout hook. For GPU clusters behind one-way firewalls with no public ingress, HarborRL adds a **pull-mode** OpenSandbox Hub remote worker and continuous logprob consistency profiling.

Third, the GLM-5 technical report (`arXiv:2602.15763`) requires careful attribution. Zhipu built an async RL pipeline and `Multi-Task Rollout Orchestrator` spanning 10,000+ SWE and terminal environments on `slime`, and evaluated on Terminal-Bench. However, the paper **does not** state that its internal training environments use the Harbor format, so secondary claims otherwise should not be treated as primary facts.

### 2.5 MiniMax-M4: Using the Harbor Contract While Replacing the Python Orchestrator at 10K-GPU Scale

Sections 4.1–4.2 and 5.5 of [MiniMax-M4 Post-Training and RL](/post/minimax-m4-rl-mopd-forge) detail MSynth's four channels, Mill's four-stage isolated refinement, and Forge V2.0. Viewed as a Harbor integration, M4 implements **Topology C at 10,000-GPU scale**: it adopts Harbor's declarative task spec and Oracle semantics while replacing the upstream Python orchestrator.

Based on the technical report (`arXiv:2612.11484`) and the *Forge V2.0* blog (December 4, 2026), this split spans three layers.

At the data and verification layer, MSynth packages synthetic and replayed tasks across Coding, Cowork, Computer Use, and Cybersecurity as Harbor `(Query, World, Verifier)` triples. Mill's deterministic Stage-2 mechanical gate invokes the Harbor Oracle directly. It enforces double-pass reference solutions, failing no-ops, failing single-requirement traps, and passing blind alternatives, keeping internal data and public benchmarks in one schema.

At the abstraction layer, AFlow's top Task Representation Layer parses **Harbor, Uni-Agent, and AFlow** schemas natively so external benchmarks onboard with minimal glue. Its middle layer separates `Agent` (black-box or white-box harnesses) from `Service` (containers, virtual desktops, databases, graders). Its Runtime Layer runs 40+ harness-task combinations and **millions of sandbox instances per day**, including multi-worker topologies such as dual-agent collaboration and red/blue cyber ranges.

At 2.74T parameters and 1M context, the bottleneck shifts from container startup syntax to cluster-level data-plane scheduling. The AFlow gateway filters out side-channel compaction and summary calls. **Tree-MSA** heavy-path-first prefix-tree packing yields a **1.77×** training speedup on heavily compacted or branched traces. The stack sustains **95.64%** end-to-end efficiency under bitwise train-inference alignment and uses a global session table with 5-second trajectory predictors for in-place P/D hot-swapping. That scheduling belongs inside the training engine rather than a task format spec.

### 2.6 Five Other Verified Open-Source Integrations

Five more open-source projects shipped reproducible Harbor integrations in H2 2026, each solving specific operational issues.

#### SkyRL (`skyrl-project/SkyRL`)

SkyRL shows a direct transition from Topology B to Topology A. Its Gen-1 `HarborGenerator` (February 2026) ran `Trial.run()` in-process with `X-Session-ID` consistent hashing on `VLLMRouter` and weight-version `cache_salt` for async prefix isolation. Mercor used this pipeline to train a 397B knowledge-work agent on APEX-Agents.

Because `collect_rollout_details` broke on context summarization, Gen-2 **`harbor_skycap`** (Sept–Dec, PRs `#2307`, `#2485`, and `#2741`) leaves Harbor's text stream intact. All calls flow through the `skycap` capture proxy to build a **`MessageGraph`** tree with `skycap.train_paths` (`all`, `final`, or custom) and top-k support logprobs. Remote Daytona or Modal sandboxes connect back through a `cloudflare` tunnel or `external_host` (frp or public relay) restricted to harness routes.

#### Prime-RL and `verifiers` (`PrimeIntellect-ai`)

`verifiers[harbor]` wraps Harbor directories into a standard `HarborTaskset` that reuses `SingleAgentEnv`, `BestOfNEnv`, and `AgenticJudgeEnv` with `prime-rl` (PR `#2917`). Three defaults address common failures. First, **`ignore_timeouts=true`** prevents slow inference from registering as model failure. Second, the adapter **translates Harbor's `network_mode` (`no-network` or `allowlist`) onto container/Prime VM firewalls and hosted web-tool domain policies**, preventing offline escapes. Third, `scoring.judge` calls route back to the host so judge API keys never enter sandboxes.

#### Tinker (`thinking-machines-lab/tinker-cookbook`)

Tinker ships both `harbor_rl` and multi-turn on-policy distillation (`on_policy_distillation_harbor_multi_turn.py`). **PR `#1062`** (merged December 10, 2026) adds native `harbor_hub=true` with no local servers, tunnels, or separate sandbox accounts. Harbor Hub runs the sandboxes and streams each turn over outbound WebSocket Relay to Tinker's Capture Proxy. Tinker's issue tracker also records three failure cases: shared-container grading tampering (`#979`), binary test-fixture corruption zeroing out 7 TB tasks (`#889`), and retry logic leaking sandboxes (`#943`).

#### rLLM (`rllm-org/rllm`)

rLLM (`rllm/integrations/harbor/` and `examples/harbor_swe/`, PRs `#617`–`#887`) splits training and evaluation across two paths. Training uses `rllm-model-gateway` for exact TITO capture, while evaluation and debugging use `atif_trajectory_bridge.py` following `continued_trajectory_ref`. Reproducing benchmark scores required three fixes. PR `#830` switched Modal from step-by-step `RUN` replay to real Dockerfile builds. PR `#813` aligned verifier env vars to reproduce DeepSWE 44%. PR `#786` pinned OpenCode's `--title` flag to stop extra title-generation LLM calls mid-rollout.

#### Hugging Face TRL and OpenEnv

`openenv harbor serve` wraps 15 verified harnesses and 23 Harbor sandboxes behind an MCP `run_rollout` tool and capture proxy. It emits a framework-agnostic **`TrainingTrace`** carrying engine-native `prompt_token_ids`, `completion_token_ids`, `per_token_logps`, `per_token_top_logps`, and mixed `loss_mask`. TRL's `HarnessAsyncGRPOTrainer` (PRs `#8609`–`#8669`) trains directly on `TrainingTrace` without retokenization. PR `#8611` adds `--vllm-lora` incremental weight sync, and PR `#8609` patches Harbor's `tar_transfer.py` with `--no-same-owner` for HF Sandboxes.

> [!NOTE] Ecosystem Gaps Verified as of December 2026
> Mainline source and PR audits confirm that `inclusionAI/AReaL`, `modelscope/Trinity-RFT`, `OpenRLHF/OpenRLHF`, `OpenPipe/ART`, `microsoft/agent-lightning`, and `withmartian/ares` do not yet include native Harbor integrations upstream (though external derivatives such as `VmaxAI/ares-vmax` exist). On the commercial side, Fireworks AI's Agentic RL Cookbook models its environment-local TITO sidecar for OpenCode, Pi, and Mini-SWE-Agent after the Miles Session v2 contract.

---

## 3. Training RL With Harbor: Engineering Gains and Five Recurring Integration Failures

### 3.1 Four Practical Engineering Gains

From daily operations and training stability perspectives, adopting the Harbor contract gives four direct benefits.

First, train-eval parity enables cross-framework asset reuse. Tasks packaged as `task.toml + environment/ + tests/` serve public leaderboards, ATIF SFT trace collection, and online RL across verl, Miles, NeMo RL, and SkyRL. Switching training engines no longer requires rewriting hundreds of container environments.

Second, anti-cheating isolation and invalid-sample filtering raise group-advantage SNR. In critic-free methods like [GRPO](/post/grpo-algorithm-mechanics), group advantages $A_i = (R_i - \bar{R}) / \sigma_R$ couple all $G$ rollouts for one prompt. One false positive (an agent gaming a test for a fake `1`) or one infrastructure false negative (a container OOM scored as `0`) skews gradients for the entire group. Separate Verifier Sandboxes strip symlinks and FIFOs and grade in a fresh container after destroying the agent. Paired with `error_policy.reward_valid`, they separate model failures from infrastructure faults at the protocol boundary.

Third, in-situ black-box harness training reduces train-deploy distribution shift. Real coding and ops harnesses (Claude Code, Codex, OpenCode) have complex system prompts, tool schemas, error-recovery logic, and compaction rules. Training inside a simplified ReAct loop drops scores once deployed inside the real CLI. Harbor paired with a TITO gateway trains the policy directly inside the target harness's live interaction loop.

Fourth, Hub and outbound Relay lower startup costs for smaller teams. Teams do not need to maintain hundreds of polyglot Dockerfiles or operate an elastic K8s sandbox pool from scratch. Pulling content-hash-pinned Hub datasets (such as `termigen-environments` or `seta-env`) with Hosted Relay removes error-prone cross-network tunneling.

### 3.2 Five Recurring Integration Failures

Across PRs and issues in all ten frameworks, large-scale Agentic RL teams hit the same five failure modes:

| Failure Category | Failure Symptoms & Real-World Cases | Verified Engineering Mitigations |
| :--- | :--- | :--- |
| **1. Retokenization Drift, Compaction & Side-Call Pollution** | Re-tokenizing chat transcripts breaks token alignment. Compaction, retries, and sub-agents break linear traces. Harnesses trigger hidden title-gen (`rLLM#786`) or judge (`NeMo RL#5030`) calls that leak into policy gradients | Maintain append-only prefix trees or `MessageGraph` in the proxy (Miles v2, SkyRL `skycap`, MiniMax Tree-MSA, `NeMo RL#4148`). Run CPU+GPU `FIXED_TEMPLATE` tests and `--session-message-matcher` (Miles). Mask side calls explicitly (AFlow, `x-ng-sampling: null`, pinning `--title`) |
| **2. Asymmetric Networking & Sandbox Callbacks** | Host agents (`terminus-2`) reach localhost or LAN, whereas in-container agents (`claude-code`/`codex`) calling back from cloud VMs to private GPU clusters get blocked by firewalls or `network_mode = "allowlist"` | Forward `--allow-agent-host` (`uni-agent#291`). Configure an explicit external host (Miles `--session-server-external-host`). Use Cloudflare/frp tunnels (SkyRL `skycap`) or pull mode behind one-way firewalls (`HarborRL`). Use **outbound WebSocket Relay** (Harbor Hub + `Tinker#1062`) or **ASP (`PR #3023`)** |
| **3. TITO Prefill Storms & Multi-Turn KV Cache Thrashing** | Agents sit idle for tens of seconds during builds or tests, evicting KV prefixes. Waves of long traces return simultaneously and trigger prefill storms that push concurrent decodes into `httpx.ReadTimeout` (`Miles#920`, 384-way run) | Use session-affinity consistent hashing (`X-Session-ID`, `X-SMG-Routing-Key`) plus versioned `cache_salt`. Add Agent-Aware Router and Mooncake host-DRAM L2 KV (Uni-Agent). Use prefill-decode disaggregation with fast lanes (Forge V2.0 / GLM-5), or partial rollouts across weight syncs (`colocate_async`) |
| **4. Inverted Timeouts, Zombie Sandboxes & Backend Drift** | Client timeout shorter than Harbor `--agent-timeout` aborts whole GRPO groups and leaks containers (Miles). Trainer crashes leave orphan cloud sandboxes (`Miles#3215`/`#4756`, `Tinker#943`). Clouds diverge on multi-stage Dockerfiles, `tar` ownership, and binary fixtures (`rLLM#830`, `Miles#4797`, `TRL#8609`, `Tinker#889`). Hosted search can bypass `no-network` (Prime `verifiers`) | Enforce `harbor --agent-timeout < client timeout`. Implement `abort()` draining and startup `preflight()`. Use real builds or `aenv` per provider. Use separate verifiers and translate network rules to hosted tools. Enable `ignore_timeouts=true` when appropriate |
| **5. Compounding TIM Under Async + Low Precision + MoE** | Long-horizon rollouts span tens of minutes, stacking policy staleness onto FP8/FP4-vs-BF16 discrete MoE Top-k routing flips and inflating importance-sampling variance | Combine three mechanisms: **R3 routing replay** (via `RolloutDetail.extra["routed_experts"]`, see [Routing Replay (R2 / R3)](/post/moe-rl-routing-replay-r2-r3)), sampler `top_logprobs`-driven **[Score Centering](/post/score-centering-off-policy-rl-gradient)**, and **QAT / bitwise alignment** (Forge V2.0, VeOmni, Miles NVFP4/MXFP8) |

> [!WARNING] Two Failure Modes Common in Early Deployment
> First, do not run TITO on an unverified chat template. If a harness reorders JSON keys in historical tool calls or a model emits a non-default EOS token, static prefix matching degrades into full retokenization or offset drift. These bugs corrupt gradients without raising runtime errors. Run CPU and three-phase GPU template tests (like Miles's suite) and configure `--session-message-matcher` before training a new model family.
> Second, do not treat cloud sandboxes as drop-in equivalents for local Docker. Moving tasks to E2B, Modal, or HF Sandboxes can fail builds or zero out scores due to multi-stage `COPY`/`ADD`, `tar` ownership, binary fixtures, or shared volumes. Open-source trackers document this: Tinker `#889` zeroed 7 TB tasks from binary fixture bugs, TRL `#8609` patched `tar --no-same-owner` for HF Sandboxes, and Miles `#4797` added `aenv` for E2B multi-stage builds. Require a **100% pass rate with the `oracle` agent** across all tasks before switching providers.

---

## 4. Selection Boundaries and Pre-Launch Checklist

### 4.1 Selection Boundaries by Cluster Scale and Stack

The first runtime boundary is cluster scale. Teams running single nodes or tens of GPUs incur the lowest maintenance overhead with `harbor run`, Hosted Harbor, or in-process `Trial.run()`. At 100 to 10,000 GPUs (NeMo Gym, Prime `verifiers`, MiniMax AFlow), teams consume only Harbor's directory spec and grading contract. They delegate container pools, tail scheduling, and fault eviction to cluster-native runtimes.

The second boundary is where the capture gateway lives. In-process `Trial.run()` pipelines that expect flat token lists break once harnesses compact history, retry turns, or spawn sub-agents. Accordingly, `verl#9221` moves Uni-Agent Gateway into `verl/agent/`, `NeMo RL#4717` captures float32 logprobs inside vLLM, and Miles embeds Session Server v2 prefix trees as a core service. All three place text-to-token prefix mapping inside the RL data plane alongside [Radix KV Cache](/post/sglang-radix-kv-cache) affinity routing and tree-attention packing (such as MiniMax Tree-MSA).

Based on December 2026 repository maturity, choose a starting path by cluster scale and existing stack:

| Team Profile & Constraints | Recommended Starting Path | Key Rationale & Early Caveats |
| :--- | :--- | :--- |
| **Small team / research lab**<br>(single 8-GPU node or hosted API, no dedicated container ops) | **Tinker (`harbor_hub=true`)**, **TRL + OpenEnv**, or **rLLM** | Harbor Hub outbound Relay or `openenv harbor serve` skips ingress tunneling and retokenization setup while supporting fast LoRA iteration. Check hosted sandbox quotas and costs, and run `oracle` first to catch provider build differences |
| **Mid-scale MoE team**<br>(8–64 GPUs, SGLang + Megatron stack, real CLI harnesses) | **Miles** (Agent-Server for local Docker, In-Process `subproc` for cloud sandboxes) | Ships complete official Harbor recipes with Session Server v2 prefix trees, `FIXED_TEMPLATE` tests, and R3/Score Centering ready to use. Teams on upstream `slime` behind one-way firewalls can evaluate **`datamllab/HarborRL`** pull mode |
| **Teams heavily invested in `verl`** | **verl + Uni-Agent Gateway** (track `uni-agent#60` & `verl#9221`) | Reuses existing `verl` distributed training, Mooncake L2 KV, and `colocate_async`. Official Harbor recipes remain eval-first, so full async RL requires custom training-loop wiring and tracking interface changes as `verl#9221` lands |
| **NVIDIA full-stack teams**<br>(Megatron / FSDP2 + vLLM + multi-node Ray, incl. MOPD) | **NeMo RL + NeMo Gym** (`environment_servers/harbor/`) | Isolates CPU env servers from GPU train/infer pools, supports multi-node `STRICT_SPREAD` sharding, and unifies GRPO / [MOPD](/post/mopd-multi-teacher-on-policy-distillation). If your workload relies on compaction and direct logprobs, track `#4148` and `#4717` |
| **Flexible vLLM / FSDP2 research & custom env teams** | **SkyRL (`harbor_skycap`)** or **Prime-RL + `verifiers`** | Choose SkyRL `MessageGraph` for compaction retention and custom path selection. Choose Prime-RL + `verifiers` for `network_mode` hosted-tool policy translation and `ignore_timeouts` decoupling |
| **100-GPU to 10K-GPU custom clusters** | **Topology C (MiniMax-M4 route)**: Harbor contract outside, custom orchestrator & gateway inside | Reuses 85+ external benchmarks and internal Mill/Oracle pipelines while keeping full control over prefix-tree packing, predictive P/D hot-swapping, and bitwise alignment. Do not scale the upstream Python CLI orchestrator to 10K-GPU concurrency |

### 4.2 Three Validation Gates Before Scaling Concurrency

When moving from single-turn RL to Harbor Agentic RL, pass three gates in order before scaling concurrency:

1. Run `harbor lint` and verify a 100% pass rate with the `oracle` agent across all tasks to expose Dockerfile, permission, and verifier bugs early.
2. Run TITO template unit tests for the target model family and execute a low-concurrency evaluation. Confirm zero retokenization drift, zero side-call leaks, and `harbor --agent-timeout < client timeout`.
3. Enable R3, Score Centering, and `reward_valid` filtering at small async concurrency first. Scale sandbox concurrency gradually while monitoring prefill queue latency and KV cache hit rates.

---

## References

1. Harbor Framework Team. **[Harbor: A Framework for Evaluating and Optimizing Agents and Models in Container Environments](https://github.com/harbor-framework/harbor)**. GitHub (`v0.28.0`, Apache-2.0), 2025–2026. — Primary source for Harbor's core architecture and interfaces covered here, including `BaseEnvironment`, ATIF, separate verifiers, `error_policy`, and Relay Server.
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
