---
title: "Precision Debugging Methodology and Layered Isolation Workflow for Large-Scale RL Training"
subtitle: "From macro metric correlation, four-layer baseline alignment, and rollout stubbing to resharding checksums and single-step first-divergence operator localization"
keywords: ["verl", "Precision Alignment", "Train-Infer Consistency", "TorchTitan", "Debugging"]
summary: "LLM reinforcement learning couples inference sampling, weight synchronization, reward scoring, and policy gradient updates in one loop, making final loss curves insufficient to pinpoint numerical bugs. Grounded in upstream verl, PyTorch, vLLM, and TorchTitan implementations, this note lays out a layered isolation workflow—always-on low-cost signals, stubbing bisection, and single-step operator-level diffing—along with reusable script templates."
sourceUpdated: "2026-12-19"
---

When accuracy degrades or training diverges in LLM reinforcement learning (RL) post-training, root-cause analysis is substantially harder than in pre-training. Pre-training dataflow is a closed single-engine loop over fixed input batches. A single large-scale RL iteration, by contrast, spans five coupled stages: inference sampling (Rollout), cross-engine weight resharding, external rule or sandbox scoring, reference and policy model forward recomputation, and distributed backward updates. Even a tiny numerical discrepancy in any stage gets amplified through autoregressive sampling and iterative policy updates.

Dumping full tensors across all layers immediately tanks cluster throughput and often buries the real fault domain in noise. A far more efficient workflow narrows the search like a funnel: use always-on low-overhead metrics to find the first divergence step, lock down configuration baselines and randomness for a minimal reproducible case, stub out rollout trajectories to bisect the fault in half (inference & resharding vs. training forward/backward), and attach lightweight hooks strictly on the target step to locate the first diverging operator along the compute graph.

All framework flags and source mechanisms below are verified against public upstream mainlines: `verl-project/verl` (commit `f46cf8c2`), `pytorch/torchtitan` (commit `429b33b9`), and `vllm-project/vllm` (commit `0de17f47`).

## 1. Why RL Precision Debugging Is Harder Than Pre-Training: Reading Macro Metrics First

Precision attribution in RL is difficult because three effects compound each other:

1. **Cross-engine boundary coupling**: Inference engines (vLLM / SGLang) and training engines (FSDP2 / Megatron-LM) maintain separate sharding layouts, kernels, and KV cache schedulers. Even with identical initial weights, log-probabilities naturally exhibit small discrepancies across engines.
2. **Sampling amplifies tiny errors**: Autoregressive decoding is sensitive to logit ordering. A $10^{-3}$-scale perturbation that flips an argmax or Top-$p$ cutoff sends the next hundreds of tokens down a completely different trajectory, quickly decoupling reward curves between two runs.
3. **Cross-rank averaging hides local faults**: Distributed logs typically report scalar loss averaged across DP ranks, diluting a single rank's anomalous activations or NaN precursors until global divergence makes the root cause hard to trace.

Before collecting traces, align on the exact definitions and healthy behavior of core monitoring signals (verified against `verl/trainer/ppo/rollout_corr_helper.py` and `core_algos.py` in upstream `verl`):

| Metric | Definition & Upstream Formula | Healthy Convergence Pattern |
| :--- | :--- | :--- |
| `reward` / `acc` | Reward function or validation ground-truth accuracy | Trends upward with oscillation; strong positive correlation between both |
| `entropy` | Policy entropy $H(\pi_\theta) = -\sum_v \pi_\theta(v)\log\pi_\theta(v)$ | Declines smoothly and remains positive without collapsing to zero |
| `response_length` | Mean and distribution of valid generated response tokens | Scales naturally with task difficulty without mass truncation or degenerate stubs |
| `log_ppl_diff` | $\bar{\ell}_{\mathrm{rollout}} - \bar{\ell}_{\mathrm{train}} = \log(\mathrm{PPL}_{\mathrm{train}} / \mathrm{PPL}_{\mathrm{rollout}})$ (see note below) | Stays close to $0$ with small variance and no persistent one-sided drift |
| `ppl_ratio` | $\mathrm{mean}\!\left(\exp(\mathrm{log\_ppl\_diff})\right)$, training-to-rollout perplexity ratio | Stays near $1.0$ without sustained upward drift or sharp spikes |
| `actor/ppo_kl` | Approximate KL divergence between new and old policy (`k1` or `k3` estimator) | Stays in a small positive band with no sudden order-of-magnitude jumps |
| `actor/pg_clipfrac` | Fraction of tokens clipped by the importance-sampling ratio ($1 \pm \varepsilon$) | Remains low and steady, indicating controlled per-step updates |
| `grad_norm` | Pre-clipping global L2 gradient norm $\|\mathbf{g}\|_2$ | Stable order of magnitude; no frequent spikes, zeros, or abnormal growth with DP size |
| `global_max_loss` | Maximum local loss across DP ranks (TorchTitan monitoring pattern) | Tracks close to `global_avg_loss` without single-rank outlier spikes |

> [!NOTE] Sign convention of `log_ppl_diff` and non-zero step-0 `actor/ppo_kl`
> Let the mean log-probability over valid response tokens be $\bar{\ell} = \frac{1}{|y|}\sum_t \log p(y_t \mid x, y_{<t})$, so $\log \mathrm{PPL} = -\bar{\ell}$. In upstream `verl`'s `compute_offpolicy_metrics`, `log_ppl_diff` is defined as `mean_log_prob_rollout - mean_log_prob_training`, which equals $\log \mathrm{PPL}_{\mathrm{train}} - \log \mathrm{PPL}_{\mathrm{rollout}}$. Thus `log_ppl_diff > 0` (`ppl_ratio > 1.0`) means **training perplexity is higher than rollout perplexity**—the trainer assigns lower confidence to sampled tokens than the inference engine did. Enabling these metrics requires setting `actor_rollout_ref.rollout.calculate_log_probs=True`.
>
> Separately, under pure on-policy theory, the first mini-batch of step 0 has identical old and new policies, so `ppo_kl` is $0$. When `ppo_mini_batch_size < train_batch_size`, however, a single global step performs multiple sequential updates; later mini-batches diverge from `old_log_probs`, so a small non-zero `actor/ppo_kl` in step-0 summary logs is expected.

Single metrics rarely localize a bug on their own; use metric combinations to narrow down the fault domain immediately:

| Anomalous Metric Combination | Primary Suspect Fault Domain | First Verification Action |
| :--- | :--- | :--- |
| Garbled output, repetitive nonsense, or max-length runaway from step 0 | Weight resharding or weight-loading mapping bug | Compare step-0 outputs between `load_format=dummy` and `load_format=safetensors` |
| `entropy` collapses to zero while `grad_norm` spikes and `log_ppl_diff` diverges sharply | Train-inference numerical mismatch (kernel error, temperature mismatch, MoE routing flips) | Enable `calculate_log_probs=True`; check `log_ppl_diff`, `k3_kl`, and first-token logits cosine similarity |
| `pg_loss` looks healthy or drops, while `reward` / `acc` stays flat | Reward scorer bug, shifted `response_mask`, or advantage normalization error | Unit-test the scorer on fixed `(prompt, response)` pairs and inspect `response_mask` around PAD boundaries |
| `grad_norm` spikes, hits `NaN/Inf`, or differs by an order of magnitude from baseline | Training forward/backward kernels, mixed-precision overflow, or missing DP gradient sync | Stub a fixed rollout batch and compare `old_log_probs`, `pg_loss`, and backward gradients stage by stage |
| `response_length` shoots to the cap or collapses to tiny fragments | Misconfigured overlong penalty, `eos_token_id` mismatch, or bad sampling params | Inspect tokenizer special tokens, `max_response_length`, and `overlong_buffer` settings |
| Failure step drifts randomly across identical runs and cannot reproduce reliably | Async stream race, out-of-bounds memory corruption, or silent data corruption (SDC) | Re-run with synchronous launch (`CUDA_LAUNCH_BLOCKING=1`) or single-step deterministic replay (SDC Replay) |

## 2. Lock Down Variables First: Four-Layer Baseline Alignment and Determinism

Before paying the cost of tensor capture, lock down all moving variables. In A/B comparisons (old vs. new release, different parallel topologies, or cross-framework migrations), any hidden baseline difference turns layer-by-layer diffing into noise.

### 2.1 Four-Layer Baseline Alignment Checklist (Ordered by Diagnostic Cost)

Walk through these four layers in order; the first two catch most trivial config mismatches within ten minutes:

| Layer | Items to Verify | Common Hidden Divergence Sources |
| :--- | :--- | :--- |
| **Layer 1: Code & Runtime** | Train/infer repo commit SHAs, PyTorch / CUDA / cuDNN / FlashAttention / vLLM / SGLang versions, key environment variables | Version-dependent default attention backends, FP8 scaling recipes, or fused kernel toggles |
| **Layer 2: Initial Weights & Tokenizer** | Initial checkpoint SHA-256 checksums, `config.json`, `tokenizer_config.json`, `chat_template`, `eos_token_id` / `pad_token_id` | Weight conversion scripts dropping biases/LayerNorms; extra or missing newlines in chat templates shifting first-token logits |
| **Layer 3: Data Order & Preprocessing** | Parquet input checksums, `data.shuffle=False`, `trainer.balance_batch`, `data.max_prompt_length`, `data.filter_overlong_prompts`, `data.truncation` | `balance_batch=True` reorders samples across DP ranks by token length; mismatched truncation side (`left` vs. `right`) alters prompts |
| **Layer 4: Algorithm, Parallelism & Optimizer** | Batch hierarchy, parallel topology, optimizer and algorithm flags (details below) | Dynamic filtering (e.g., DAPO `filter_groups`) triggers extra resampling rounds on all-correct/all-wrong groups, desynchronizing steps |

Within `verl`'s `ppo_trainer.yaml`, three parameter groups are the most frequently overlooked in A/B alignment:

- **Batch and microbatch definitions**: `data.train_batch_size`, `data.gen_batch_size`, `actor_rollout_ref.rollout.n`, `actor_rollout_ref.actor.ppo_mini_batch_size`, plus fixed microbatching (`ppo_micro_batch_size_per_gpu`) vs. dynamic token packing (`use_dynamic_bsz` / `ppo_max_token_len_per_gpu`). Mixing fixed sample counts on one side with dynamic token packing on the other changes sequence packing lengths and gradient accumulation counts, shifting both attention and reduction order.
- **Parallel topology**: Inference `tensor_model_parallel_size`, `data_parallel_size`, `pipeline_model_parallel_size`, and training `fsdp_config.fsdp_size` or Megatron `TP/PP/CP/EP`. Changing sharding alters reduction trees, so expect small floating-point rounding deltas across topologies.
- **Algorithm and regularization switches**: `algorithm.adv_estimator`, `actor_rollout_ref.actor.kl_loss_type`, `kl_loss_coef`, `entropy_coeff`, `grad_clip`, `optim.lr`, and `algorithm.filter_groups.enable`. Always set `algorithm.filter_groups.enable=False` during precision alignment so dynamic resampling cannot shift sample alignment.

### 2.2 Locking Randomness Across `verl` + PyTorch + vLLM/SGLang

After aligning baselines, pin all randomness sources on both training and inference sides so failures reproduce at a fixed step:

1. **Seed inside every Ray Worker process**: `verl` schedules distributed workers on Ray, which snapshots environment variables at cluster start; calling `torch.manual_seed` on the driver does not propagate into Actor or Rollout workers. Seed `random`, `numpy`, `torch`, and CUDA RNGs directly inside worker initialization (e.g., FSDP/Megatron worker init) or inject variables through Ray `runtime_env`.
2. **Enable PyTorch deterministic algorithms**: During debugging, enable `torch.use_deterministic_algorithms(True)`, export `CUBLAS_WORKSPACE_CONFIG=:4096:8` (to force deterministic cuBLAS GEMM workspaces), set `torch.backends.cudnn.benchmark = False` and `cudnn.deterministic = True`, and enable `deterministic=True` on FlashAttention (replacing atomicAdd backward reductions with deterministic chunked reductions).
3. **Lock down inference sampling and scheduler jitter**:
   - Explicitly fix `actor_rollout_ref.rollout.seed` in `verl` (upstream default `42`) and verify matching `temperature`, `top_p`, and `top_k`. For strict single-step numerical checks, temporarily switch to greedy decoding (`temperature=0.0`) to remove multinomial sampling noise altogether.
   - Multi-process scheduling in inference engines amplifies dynamic batching order differences. When aligning vLLM V1, set `VLLM_ENABLE_V1_MULTIPROCESSING=0` for single-process scheduling, set `actor_rollout_ref.rollout.enforce_eager=True` to disable CUDA Graph capture and bucket padding, and disable `enable_prefix_caching=False` and `enable_chunked_prefill=False` to isolate scheduler effects one by one.
   - Where the inference kernel stack supports batch-invariant kernels, set `VLLM_BATCH_INVARIANT=1` in vLLM to further suppress variation from dynamic batch composition.

### 2.3 Physical Boundaries of Determinism: Valid Rounding vs. Real Bugs

Even with every seed pinned and deterministic mode on, small numerical differences across engines or parallel topologies cannot be completely eliminated:

- **Floating-point non-associativity and reduction order**: IEEE 754 addition obeys $(a + b) + c \neq a + (b + c)$. BF16 carries only 7 mantissa bits (about $2^{-7} \approx 7.8 \times 10^{-3}$ relative precision), so changing summation order in TP All-Reduce, DP Reduce-Scatter, or MoE token permutation naturally creates $10^{-4}$ to $10^{-3}$ per-layer deltas.
- **Lack of batch invariance**: Standard GEMM and Split-K FlashAttention kernels pick different tile shapes and reduction trees depending on batch size or total token length. Under continuous batching, co-scheduling the same prompt alongside different concurrent requests still introduces LSB jitter in output logits.

The goal of locking randomness is therefore **reproducing the failure trend and first divergence step consistently**, not demanding bitwise identity everywhere. If an anomaly still appears at random steps after locking seeds, split the root cause in two steps:

1. Enable synchronous execution (`CUDA_LAUNCH_BLOCKING=1` or explicit `torch.cuda.synchronize()` at phase boundaries). If the anomaly disappears, look for async CUDA stream races, unsynchronized cross-stream tensor reuse overwriting live memory, or prematurely freed communication buffers.
2. If non-reproducible divergence persists even under synchronous execution, adopt **single-step deterministic replay** modeled after `torchtitan/observability/sdc_replayer.py` in `pytorch/torchtitan`: snapshot Python/CPU/CUDA RNG states and model buffers before the optimizer step, run one forward/backward pass to record loss and gradient signatures, restore the snapshot, and repeat 1–2 times. Distinct gradient signatures for identical inputs on the exact same GPU isolate remaining non-deterministic kernels or hardware Silent Data Corruption (SDC).

## 3. Layered Isolation Workflow: Isolate the Domain First, Then Bisect Operators

Putting monitoring, variable lockdown, isolation, and targeted capture together produces a four-layer debugging funnel built on one rule: **keep cheap signals always on, and turn on heavy instrumentation only on demand**.

![Four-layer debugging funnel and decision branches for RL training precision issues](./assets/rl-precision-debugging-funnel.svg)

This layered structure draws on `pytorch/torchtitan`'s decoupled diagnostics (`observability/metrics.py` for low-cost `global_avg_loss` / `global_max_loss` / `grad_norm`, `scripts/loss_compare.py` for step-level trajectory comparison, and `activation_tracer.py` using `torch.utils._debug_mode.DebugMode` for on-demand single-step operator stats), adding **Rollout Stubbing** at Layer 3 specifically for RL's coupled inference-training loop.

Mapping this onto a single RL step, placing five lightweight numerical checkpoints (CP-1 through CP-5) classifies almost every precision failure cleanly:

![Five numerical checkpoints along a single RL step dataflow for isolating fault domains](./assets/rl-rollout-training-isolation-checkpoints.svg)

Below are the four execution steps in order.

### Step 1: Shrink Reproduction Cost and Pin the First Divergence Step

Running layer-by-layer diffs on a 32B/235B model across hundreds of GPUs burns hours per iteration. Compress reproduction cost along two axes before deep capture:

1. **Scale down the config**: Shrink `train_batch_size`, `gen_batch_size`, `rollout.n`, `max_prompt_length`, `max_response_length`, and GPU count until single steps run in seconds and the failure reproduces within 10 minutes. Watch one caveat: **shrinking training DP raises per-GPU memory usage**—under Megatron's distributed optimizer or FSDP sharding, fewer DP ranks reduce parameter and optimizer sharding and can trigger OOM. Shrink training DP only when memory headroom allows; otherwise reduce layer count (e.g., a 4–8 layer debug model) or drop to a smaller model from the same architecture family (e.g., 7B/30B instead of 72B/235B).
2. **Pin the first divergence step $t^*$**: Use a step-level comparison script (similar to `torchtitan/scripts/loss_compare.py`) to compare `reward`, `pg_loss`, `grad_norm`, and `log_ppl_diff` between Reference and Target runs, rejecting missing steps and non-finite values to identify the **earliest global step $t^*$ exceeding tolerance**. All subsequent heavy capture targets step $t^*$ (and $t^*-1$ if needed)—never hook from step 0 onward.

### Step 2: Decouple Rollout and Training via Trajectory Replay Stubbing

Once you have a compact reproducer, perform the single highest-leverage bisection: **Rollout Stubbing (Trajectory Caching & Replay)**. Persist one full batch of rollout outputs (`prompt_ids`, `response_ids`, `rollout_log_probs`, and metadata) from the reference run to disk, then feed that exact cached trajectory into both Reference and Target training stages.

This removes sampling randomness completely and bisects the system in half:

- If training `reward`, `old_log_probs`, `pg_loss`, or `grad_norm` diverges on the identical cached trajectory (e.g., relative error $> 1\%$), the bug lives in **training or reward scoring**—you can ignore the inference engine completely.
- If training aligns cleanly on the cached trajectory, the bug lives in **inference, weight resharding, or train-inference mismatch**.

In upstream `verl`, rollout stubbing has evolved through two config paths depending on repo version:

- **Latest V1 architecture (`SkipManager`, verified at `verl@f46cf8c2`)**: In TransferQueue-based V1 trainers (`sync`, `colocate_async`, `separate_async`), `verl/trainer/utils/skip/rollout_skip.py` (`RolloutTqSkip`) caches and replays `tq_batch.pt` at the `StreamingDataloader.sample` boundary:

```bash title="verl V1 SkipManager trajectory caching and replay flags"
# First run (cache miss): execute rollout normally and persist trajectories for steps 1-3
# Second run (cache hit): replay saved trajectories directly and advance dataloader cursor
skip.rollout_tq.enable=True \
skip.rollout_tq.dump_dir="/shared/verl_rollout_dump" \
'skip.rollout_tq.steps=[1,2,3]' \
skip.rollout_tq.action=cache
```

  To replay one step repeatedly for stress testing or single-step debugging, switch `skip.rollout_tq.action` to `repeat`. Cache subdirectories are automatically isolated by `{exp_name}_{project_name}/GBS{gbs}_N{n}_in{prompt_len}_out{response_len}` to prevent cross-reading between experiments.

- **Legacy V0 architecture (PR #2602 `RolloutSkip`)**: Older `RayPPOTrainer` / `RayDAPOTrainer` runs use `actor_rollout_ref.rollout.skip_rollout=True` and `actor_rollout_ref.rollout.skip_dump_dir="/shared/verl_rollout_dump"`.

> [!WARNING] `dump_dir` must be an absolute path on shared storage
> Ray workers default to ephemeral working directories under `/tmp/ray/session_<id>/...`. Passing a relative path like `./rollout_dump` causes different nodes or runs to read and write separate temporary paths, guaranteeing cache misses. Always pass an absolute path on shared storage (NFS / Lustre) accessible from every node.

### Step 3: Inference Precision Alignment and Resharding Weight Verification

When the fault isolates to the inference side—or step 0 already outputs gibberish—proceed in three steps: weight sync → engine feature ablation → first-token logits.

#### 3.1 Weight Resharding Triage Matrix (CP-1)

In `verl`, vLLM/SGLang workers default to `actor_rollout_ref.rollout.load_format="dummy"` (initializing random placeholder weights) and overwrite them via weight resharding before step 0. Comparing `dummy` against `safetensors` cleanly separates resharding bugs from initial weight-loading bugs in two runs:

| Diagnostic Step | Run A | Run B | Step-0 Output / Forward Logits Comparison | Isolation Conclusion |
| :--- | :--- | :--- | :--- | :--- |
| **Initial triage: gibberish check** | `load_format=dummy` (with sync) | `load_format=safetensors` (direct load) | A garbled, B normal | **Likely resharding bug**: some live tensor buffers are unbound to sync targets or missed in post-sync processing |
| **Initial triage: gibberish check** | `load_format=dummy` | `load_format=safetensors` | Both A and B garbled | **Base weights or model implementation bug**: check checkpoint files, tokenizer, or inference model port |
| **Fine triage Step 1** | `load_format=safetensors` (with sync) | `load_format=dummy` (with sync) | Step-0 forward mismatches | **Incomplete resharding overwrite**: some parameters still hold initial `safetensors` or random `dummy` values |
| **Fine triage Step 2** | `load_format=safetensors` (with sync) | `load_format=safetensors` (sync commented out) | Step-0 forward mismatches | **Training weight load/conversion bug**: audit HF → Megatron/FSDP mappings (e.g., QKV / Gate-Up concatenation order) |

Even more directly, run a **CP-1 parameter checksum diff** right after weight sync completes: compare reconstructed logical weights from the trainer against live `model.named_parameters()` on the inference side by SHA-256, L2 norm, and `max_abs_diff`. Same-precision BF16 sync should yield `max_abs_diff == 0.0` strictly; any non-zero diff or missing parameter name immediately identifies the exact layer and sharding axis.

#### 3.2 Common Inference Numerical Divergence Sources and First-Token Logits Alignment (CP-2)

Once synced weights match bit for bit, if inference still diverges from a reference (e.g., native HuggingFace `transformers` forward or a reference GPU baseline), ablate these inference optimizations one at a time:

1. **KV cache quantization and dtype**: Check whether FP8/INT8 KV cache quantization is enabled and confirm compute `dtype` matches training.
2. **CUDA Graph and bucket padding**: Set `enforce_eager=True` to turn off CUDA Graphs, which pad small batches to fixed bucket sizes and can dispatch different GEMM kernels or reduction tilings.
3. **Prefix Caching and Chunked Prefill**: Set `enable_prefix_caching=False` and `enable_chunked_prefill=False`. Chunked prefill changes online Softmax reduction order in attention, while prefix caching introduces cross-request KV reuse state.
4. **Sampler `logprobs_mode` convention**: In vLLM V1's sampler, distinguish `raw_logprobs` (before temperature scaling, repetition penalties, and Top-$p$/Top-$k$ filtering) from `processed_logprobs` (after transforms), and confirm logits are cast to `float32` before sampling. Reporting pre-truncation log-probs while sampling from a truncated distribution creates systematic bias at CP-3.

With engine options locked down, run one short prompt and capture **full-vocabulary FP32 logits for the first generated token** at `lm_head` (CP-2), computing cosine similarity between target and reference engines:

$$
\cos(\mathbf{z}_{\mathrm{ref}}, \mathbf{z}_{\mathrm{tgt}}) = \frac{\langle \mathbf{z}_{\mathrm{ref}}, \mathbf{z}_{\mathrm{tgt}} \rangle}{\|\mathbf{z}_{\mathrm{ref}}\|_2 \, \|\mathbf{z}_{\mathrm{tgt}}\|_2}
$$

If first-token cosine similarity falls below `0.999` (or `max_abs_diff` is abnormally large), the issue sits in inference forward kernels—move straight to single-step layer hooks. If token 0 matches tightly while long generations diverge later, focus on Decode-phase PagedAttention / KV cache reads/writes or RoPE position offsets.

### Step 4: Training-Side Precision Alignment and First-Divergence Operator Bisection

If divergence occurs on a stubbed rollout batch during training, walk down the single-step dataflow in **five strict sub-stages** without skipping ahead:

1. **Audit the Reward Scorer**: Run identical `(solution_str, ground_truth)` pairs through Reference and Target scorers. Math rule scorers commonly diverge on regex parsing or symbolic equivalence library versions; code sandboxes diverge on timeout thresholds, CPU contention, or interpreter versions; LLM-as-a-Judge diverges on serving endpoints or high sampling temperature. If two reward curves show a persistent offset (e.g., $> 0.05$) and disagree on fixed inputs, fix the scorer before touching model code.
2. **Ablate training optimization flags**: Align or temporarily disable fused kernels (FlashAttention, Fused RMSNorm, MoE Permute Fusion), comm-compute overlap (`overlap_grad_reduce`, `moe_shared_expert_overlap`), and mixed-precision policies (`mixed_precision` / `mp_policy`).
3. **Compare `old_log_probs` and `ref_log_probs` (CP-3)**: Check per-token log-probabilities from both Actor and Reference on the fixed sequence, inspecting both `log_ppl_diff` (rollout vs. train) and `max_abs_diff` between the two training runs. Divergence here isolates forward layers or vocab-parallel cross-entropy (`vocab_parallel_cross_entropy`).
4. **Compare Advantage, `response_mask`, and `pg_loss` (CP-4)**: Verify prompts and left/right padding are strictly `0` in `response_mask` with exact next-token alignment (position $t$ predicting $t+1$); verify GRPO group mean/std normalization (epsilon guard $\epsilon$ and `unbiased=False`) and loss aggregation granularity (token-mean vs. sequence-mean). If relative `pg_loss` error exceeds $1\%$, run forward layer hooks.
5. **Compare backward gradients, reductions, and optimizer updates (CP-5)**: If `pg_loss` aligns while `grad_norm` or next-step weights diverge, the fault sits in backward kernels, DP gradient synchronization (e.g., missing `finalize_model_grads_func` on non-PP paths), or optimizer state precision (FP32 AdamW master weights, moments, and gradient clipping).

Once narrowed to a single phase (inference forward, Actor forward, or Actor backward) at step $t^*$, enter Layer 4 of the funnel: **enable compact statistics recording strictly inside step $t^*$ and bisect the compute graph to find the first diverging operator**.

Follow the pattern from `activation_tracer.py` in upstream `pytorch/torchtitan`:

- **Record compact stats and norm hashes instead of dumping full tensors**: Log `module_fqn`, `phase` (`forward` / `backward`), shape, `dtype`, `mean`, `std`, `l2_norm`, `max_abs`, `has_nonfinite`, and `norm_hash` for each module/op (`torch.utils._debug_mode.DebugMode` transparently cuts through `DTensor`, FSDP2, activation checkpointing, and `torch.compile`).
- **Scan in execution order for the first divergence**: Walk both single-step logs in topological execution order to find the **earliest operator whose inputs match tightly while its output error suddenly jumps**. Only then export that single layer's input, weights, and output to build a 20-line standalone unit test reproducing the kernel bug.

## 4. Open-Source Tools and Reusable Debugging Templates

The three lightweight templates below use only standard PyTorch and open-source APIs—zero proprietary dependencies—and drop directly into `verl` or custom RL trainers.

### 4.1 Worker-Side Determinism Setup Template

In Ray-based distributed trainers, call this helper inside each worker's initialization path (e.g., FSDP/Megatron worker `__init__`) alongside environment variables restricting non-deterministic backends:

```python title="verl_determinism_setup.py"
import os
import random
import numpy as np
import torch


def enable_deterministic_worker(seed: int = 42, warn_only: bool = True) -> None:
    """Lock RNG sources and operator determinism inside each distributed worker process."""
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=warn_only)
```

> [!TIP] Using `warn_only=True` during initial debugging
> Certain sparse indexing ops (such as `scatter_add_` or some MoE routing kernels) immediately raise `RuntimeError` under strict determinism. Start with `warn_only=True` so PyTorch logs the full inventory of non-deterministic ops without aborting the run, then decide which ones need deterministic replacements.

### 4.2 Per-Parameter Resharding Weight Verification Template (CP-1)

Right after syncing training weights into the rollout engine, diff fingerprints and max absolute errors across matching parameter names to expose missing mappings, transpose bugs, or unoverwritten `dummy` tensors immediately:

```python title="verify_resharding_weights.py"
import hashlib
from typing import Mapping
import torch


@torch.no_grad()
def tensor_fingerprint(t: torch.Tensor) -> dict[str, object]:
    """Compute a compact numerical summary and byte hash for a single parameter tensor."""
    cpu_t = t.detach().contiguous().cpu()
    raw_bytes = cpu_t.reshape(-1).view(torch.uint8).numpy().tobytes()
    fp32 = cpu_t.float()
    return {
        "shape": tuple(cpu_t.shape),
        "dtype": str(cpu_t.dtype),
        "sha256": hashlib.sha256(raw_bytes).hexdigest()[:16],
        "l2": float(torch.linalg.vector_norm(fp32).item()),
        "has_nonfinite": bool((~torch.isfinite(fp32)).any().item()),
    }


@torch.no_grad()
def diff_synced_weights(
    train_state: Mapping[str, torch.Tensor],
    rollout_state: Mapping[str, torch.Tensor],
    atol: float = 0.0,
) -> list[dict[str, object]]:
    """Compare synced training and inference weights and return every mismatch."""
    mismatches: list[dict[str, object]] = []
    all_keys = sorted(set(train_state.keys()) | set(rollout_state.keys()))

    for key in all_keys:
        if key not in train_state:
            mismatches.append({"key": key, "reason": "missing_in_train"})
            continue
        if key not in rollout_state:
            mismatches.append({"key": key, "reason": "missing_in_rollout"})
            continue

        t_tr = train_state[key].detach().cpu()
        t_inf = rollout_state[key].detach().cpu()
        if t_tr.shape != t_inf.shape or t_tr.dtype != t_inf.dtype:
            mismatches.append({
                "key": key,
                "reason": "meta_mismatch",
                "train": (tuple(t_tr.shape), str(t_tr.dtype)),
                "rollout": (tuple(t_inf.shape), str(t_inf.dtype)),
            })
            continue

        diff = (t_tr.float() - t_inf.float()).abs()
        max_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0
        if max_abs > atol or not torch.isfinite(diff).all():
            mismatches.append({
                "key": key,
                "reason": "value_mismatch",
                "max_abs_diff": max_abs,
                "train_fp": tensor_fingerprint(t_tr),
                "rollout_fp": tensor_fingerprint(t_inf),
            })

    return mismatches
```

### 4.3 Single-Step Forward/Backward Hook First-Divergence Recorder (CP-5 / L4)

Enable this context manager strictly around step $t^*$ to collect compact statistics on every submodule's forward outputs and backward input gradients, then scan in execution order to find the first point exceeding tolerance:

```python title="single_step_diff_hook.py"
from dataclasses import dataclass
from typing import Any
import torch
import torch.nn as nn


@dataclass
class OpStat:
    seq_id: int
    phase: str
    module_fqn: str
    shape: tuple[int, ...]
    mean: float
    std: float
    l2_norm: float
    max_abs: float
    has_nonfinite: bool


def _extract_first_tensor(obj: Any) -> torch.Tensor | None:
    if isinstance(obj, torch.Tensor):
        return obj
    if isinstance(obj, (tuple, list)):
        for item in obj:
            found = _extract_first_tensor(item)
            if found is not None:
                return found
    return None


class SingleStepStatRecorder:
    """Hook nn.Module instances within a single target step to collect compact fwd/bwd stats."""

    def __init__(self, model: nn.Module, min_numel: int = 1024) -> None:
        self.model = model
        self.min_numel = min_numel
        self.records: list[OpStat] = []
        self._handles: list[torch.utils.hooks.RemovableHandle] = []

    def _record(self, phase: str, fqn: str, tensor: torch.Tensor | None) -> None:
        if tensor is None or not tensor.is_floating_point() or tensor.numel() < self.min_numel:
            return
        t = tensor.detach().float()
        finite_mask = torch.isfinite(t)
        has_nonfinite = bool((~finite_mask).any().item())
        safe_t = t[finite_mask] if has_nonfinite else t
        if safe_t.numel() == 0:
            mean_v, std_v, l2_v, max_v = float("nan"), float("nan"), float("nan"), float("nan")
        else:
            mean_v = float(safe_t.mean().item())
            std_v = float(safe_t.std(unbiased=False).item())
            l2_v = float(torch.linalg.vector_norm(safe_t).item())
            max_v = float(safe_t.abs().max().item())
        self.records.append(
            OpStat(
                seq_id=len(self.records),
                phase=phase,
                module_fqn=fqn,
                shape=tuple(tensor.shape),
                mean=mean_v,
                std=std_v,
                l2_norm=l2_v,
                max_abs=max_v,
                has_nonfinite=has_nonfinite,
            )
        )

    def __enter__(self) -> "SingleStepStatRecorder":
        self.records.clear()
        for fqn, mod in self.model.named_modules():
            if not fqn:
                continue
            self._handles.append(
                mod.register_forward_hook(
                    lambda _m, _inp, out, name=fqn: self._record("fwd", name, _extract_first_tensor(out))
                )
            )
            self._handles.append(
                mod.register_full_backward_hook(
                    lambda _m, grad_in, _grad_out, name=fqn: self._record("bwd", name, _extract_first_tensor(grad_in))
                )
            )
        return self

    def __exit__(self, *_exc: object) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


def find_first_divergence(
    ref_records: list[OpStat],
    tgt_records: list[OpStat],
    rel_l2_tol: float = 1e-2,
) -> dict[str, object] | None:
    """Compare two single-step traces in execution order and return the first diverging module."""
    for ref, tgt in zip(ref_records, tgt_records):
        if ref.phase != tgt.phase or ref.module_fqn != tgt.module_fqn:
            return {"reason": "structure_mismatch", "ref": ref, "tgt": tgt}
        if ref.has_nonfinite != tgt.has_nonfinite:
            return {"reason": "nonfinite_divergence", "ref": ref, "tgt": tgt}
        denom = max(abs(ref.l2_norm), 1e-8)
        rel_diff = abs(ref.l2_norm - tgt.l2_norm) / denom
        if rel_diff > rel_l2_tol:
            return {
                "reason": "l2_divergence",
                "rel_l2_diff": rel_diff,
                "ref": ref,
                "tgt": tgt,
            }
    if len(ref_records) != len(tgt_records):
        return {
            "reason": "length_mismatch",
            "ref_count": len(ref_records),
            "tgt_count": len(tgt_records),
        }
    return None
```

To drill down to individual ATen operators (such as distinguishing `mm`, `sdpa`, `silu`, and `rmsnorm` inside the same module), swap module hooks for PyTorch's native `torch.utils._debug_mode.DebugMode` (as in TorchTitan's `activation_tracer.py`) to intercept every op and log input/output hashes inside step $t^*$.

## 5. Common Pitfalls and Further Reading

In production debugging, these five mistakes burn the most GPU hours:

1. **Enabling heavy hooks or full tensor dumps from step 0**: Dumping every layer from the start saturates disk I/O, slows steps by tens of times, and alters memory layouts enough to mask async races. Always locate $t^*$ with always-on scalar metrics first, replay only step $t^*$ with compact statistics, and dump full tensors only for the single suspect layer.
2. **Staring at late-stage reward instead of tracing back to $t^*$**: RL is strongly path-dependent—a $10^{-2}$ log-prob discrepancy or single-rank gradient glitch at step 5 can snowball into entropy collapse by step 100. Always trace every attribution back to the earliest statistically significant divergence step $t^*$.
3. **Overlooking tokenizer, chat template, and `response_mask` boundaries**: Letting PAD tokens slip into `pg_loss` averaging, or an off-by-one truncation mismatch around `<|im_end|>` / `eos_token` between inference and training, quietly corrupts gradients while loss curves look normal. Before hunting kernel bugs, print a full sample's `(token_id, token_str, response_mask, old_log_prob, advantage)` token by token.
4. **Confusing bounded off-policy train-inference drift with a kernel bug**: Whenever rollout and training use different kernels or asynchronous weights, mild bounded `log_ppl_diff` is expected. Evaluate `ppl_ratio` and `k3_kl` against algorithmic tolerance: when weights, masks, and kernels are clean yet long chain-of-thought or MoE variance still amplifies drift, apply algorithmic or routing-level fixes rather than chasing costly bitwise alignment everywhere.
5. **Ignoring data drift from reward scorers and dynamic filtering**: With `algorithm.filter_groups.enable=True`, a single group flipping across the all-correct/all-wrong filter due to floating-point jitter triggers extra sampling rounds and shifts all subsequent batches out of alignment; intermittent code-sandbox timeouts under cluster load also masquerade as model regression. Disable dynamic filtering and freeze scorer inputs/outputs during debugging.

This note focuses on narrowing RL precision regressions down to the exact fault domain and first diverging operator. Once isolated, follow the relevant deep dive on Syscrafts:

- If CP-5 reveals `grad_norm` growing abnormally with DP size while large-tensor DP collectives vanish at the end of backward, see [Root-Cause Debugging and Proof of Grad Norm Growing with DP in Non-PP Megatron](/post/megatron-non-pp-grad-norm-dp-scaling-debug).
- If CP-3 confirms train-inference mismatch or you need to weigh TIS / MIS / IcePop against bitwise alignment, see [From Logprob and Importance Sampling to Train-Infer Consistency: GRPO Variants and Bitwise Alignment](/post/rl-importance-ratio-grpo-variants-consistency).
- If quantized sampling or stale async weights introduce sustained mean score drift, see [Score Centering: Eliminating Mean Score Drift Under Train-Inference Mismatch and Async RL](/post/score-centering-off-policy-rl-gradient).
- If CP-3 on an MoE model shows small router perturbations flipping discrete Top-$k$ experts and causing gradient divergence, see [Routing Replay (R2 / R3) in MoE RL: Mathematical Root Cause, Bias Trade-Offs, and Implementation](/post/moe-rl-routing-replay-r2-r3).

## References

1. verl Authors. **[verl: Volcano Engine Reinforcement Learning for LLMs](https://github.com/verl-project/verl)** (`commit f46cf8c2`, 2026-12-18). — Upstream reference verified for `RolloutConfig`, `SkipManager` (`verl/trainer/utils/skip/rollout_skip.py`, `docs/advance/skip_manager.rst`), and `compute_offpolicy_metrics` (`verl/trainer/ppo/rollout_corr_helper.py`).
2. verl Contributors. **[PR #2602: feat: add rollout_skip to skip rollout by reusing previously generated sequences](https://github.com/volcengine/verl/pull/2602)**. GitHub, 2025. — Original design of `skip_rollout` trajectory caching and replay stubbing in `verl` V0.
3. PyTorch Team. **[TorchTitan: A PyTorch Native Library for Large Model Training](https://github.com/pytorch/torchtitan)** (`commit 429b33b9`, 2026-12-19). — Reference for the four-layer diagnostic pattern and upstream components: `observability/metrics.py` (`global_avg_loss` / `global_max_loss`), `observability/sdc_replayer.py` (deterministic replay SDC detection), `scripts/loss_compare.py`, and `DebugMode`-based `activation_tracer.py`.
4. vLLM Team. **[vLLM: Easy, Fast, and Cheap LLM Serving](https://github.com/vllm-project/vllm)** (`commit 0de17f47`, 2026-12-19). — Upstream reference verified for `VLLM_ENABLE_V1_MULTIPROCESSING`, `VLLM_BATCH_INVARIANT`, and V1 engine sampler and scheduler behavior.
5. PyTorch Documentation. **[Reproducibility — PyTorch Documentation](https://pytorch.org/docs/stable/notes/randomness.html)**. — Official reference on PyTorch deterministic flags, `CUBLAS_WORKSPACE_CONFIG`, and hardware/parallel non-determinism boundaries.
