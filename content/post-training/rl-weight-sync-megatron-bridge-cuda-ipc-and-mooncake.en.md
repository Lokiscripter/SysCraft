---
title: "RL Weight Synchronization: Megatron-Bridge, CUDA IPC, and Mooncake Transport"
subtitle: "Online parallel shard conversion, five conversion optimizations, same-GPU handle sharing, and elastic RDMA updates"
keywords: ["Weight Synchronization", "Megatron-Bridge", "CUDA IPC", "Mooncake", "NCCL"]
summary: "After each RL policy step, 70B dense to 671B MoE models synchronize hundreds of GB to over 1 TB of weights from multi-dimensional trainers to rollout engines. The conversion layer uses mbridge and Megatron-Bridge for resharding and online quantization, while the transport layer relies on colocated CUDA IPC, NCCL broadcast, and Mooncake RDMA."
sourceUpdated: "2026-12-30"
---

A 70B dense model occupies about $140\text{ GB}$ in BF16 precision. A 671B MoE model such as DeepSeek-V3/V3.1 reaches about $1.34\text{ TB}$ in BF16. The 1T-parameter Kimi-K2 model still occupies roughly $1\text{ TB}$ even in FP8. After every gradient update in RL post-training (PPO, GRPO, or DAPO), the actor must synchronize updated parameters to all rollout engines before generating the next batch of trajectories.

Data movement from rollout engines to trainers carries token trajectories and multimodal inputs. Packing, Ray transport, and TransferQueue optimizations on that forward path appear in [RL Data Packing, Ray Transport, and Multimodal Pipelines](/post/rl-data-packing-ray-transport-and-multimodal-pipeline). Weight synchronization runs in the opposite direction, from trainers back to rollout engines. Each update moves hundreds of gigabytes to over a terabyte across asymmetric parallelism layouts and distinct tensor memory formats.

## 1. Scale of Weight Synchronization and the Two-Layer Model

### 1.1 Terabyte Bandwidth Estimates and Topology Asymmetry

The byte volume of one full weight update depends on parameter count $N_{\text{param}}$ and per-parameter byte width $b_{\text{dtype}}$:

$$
V_{\text{sync}} = N_{\text{param}} \times b_{\text{dtype}}
$$

Under single-source transmission with effective egress bandwidth $B_{\text{eff}}$, the network lower bound is $T_{\text{sync}} \ge V_{\text{sync}} / B_{\text{eff}}$. The table below estimates lower bounds assuming $85\%$ effective link utilization, excluding format conversion and serialization time:

| Model Scale and Precision | Sync Volume $V_{\text{sync}}$ | Single 100 Gb/s NIC ($\approx 10.6\text{ GB/s}$) | Single 400 Gb/s NIC ($\approx 42.5\text{ GB/s}$) | 8×400 Gb/s Multi-Rail ($\approx 340\text{ GB/s}$) |
| :--- | :---: | :---: | :---: | :---: |
| 7B Dense (BF16) | $\approx 14\text{ GB}$ | $1.32\text{ s}$ | $0.33\text{ s}$ | $0.04\text{ s}$ |
| 70B Dense (BF16) | $\approx 140\text{ GB}$ | $13.2\text{ s}$ | $3.29\text{ s}$ | $0.41\text{ s}$ |
| 235B MoE (BF16) | $\approx 470\text{ GB}$ | $44.3\text{ s}$ | $11.1\text{ s}$ | $1.38\text{ s}$ |
| 671B MoE (BF16) | $\approx 1{,}342\text{ GB}$ | $126.6\text{ s}$ | $31.6\text{ s}$ | $3.95\text{ s}$ |
| 1T MoE (FP8) | $\approx 1{,}000\text{ GB}$ | $94.3\text{ s}$ | $23.5\text{ s}$ | $2.94\text{ s}$ |

These numbers show why serial rank-0 pushes or disk checkpoint round-trips stall large MoE RL loops for minutes per step.

Topology and layout asymmetry create a second bottleneck. Training engines such as Megatron-Core and FSDP2 store gradients, FP32 optimizer states, and long-sequence activations. They often combine 5D or 6D parallelism: DP, TP, PP, VPP, CP, EP, and ETP. Inference engines such as vLLM, SGLang, and TensorRT-LLM optimize decode latency and KV Cache capacity. They usually run smaller TP, DP, and EP groups without PP or VPP splits.

Even with identical GPU counts, both sides lay out weights differently in HBM:

- Trainers scatter layers across PP stages, split matrices across TP ranks, and distribute MoE experts across EP ranks.
- Megatron-Core fuses attention projections into interleaved `linear_qkv` tensors and fuses SwiGLU gate and up weights into `linear_fc1`.
- Trainers pad vocabulary rows to a multiple of TP size, while inference engines expect exact `vocab_size` dimensions.
- Inference engines use Hugging Face or engine-specific fused names and often store FP8, MXFP8, or NVFP4 weights with scale tensors.

### 1.2 Orthogonal Boundary Between Conversion and Transport

Splitting weight synchronization into a Conversion Layer and a Transport Layer isolates model semantics from network mechanics.

The Conversion Layer transforms distributed training shards into target parameter names, tensor layouts, and dtypes. It reads local trainer weights and parallel topology metadata, then yields streaming tensor chunks in target format. It may run collectives inside the training group, such as PP broadcasts and TP or EP `AllGather`, without knowing the downstream delivery medium.

The Transport Layer delivers converted chunks into inference engine parameter slots and coordinates memory residency and in-flight requests. In colocated deployments, it passes CUDA IPC handles across local processes and manages VMM `sleep` and `wake_up` transitions. In disaggregated deployments, it ships weight buckets across nodes via NCCL broadcast, Mooncake RDMA, NVIDIA NIXL, or Ray Direct Transport.

![Two-layer decoupled RL weight synchronization separating conversion from colocated and disaggregated transport](./assets/rl-weight-sync-01-two-layer-architecture.svg)

| Layer | Core Responsibilities | Typical Input and Output | Representative Components |
| :--- | :--- | :--- | :--- |
| Conversion Layer | Name mapping, fused projection splitting, MoE expert ungrouping, parallel resharding, online quantization | Trainer shards → target tensor streams or slice buckets | `mbridge`, `Megatron-Bridge` (merged into `Megatron-LM`), FSDP2 DTensor mappers, `mcore_adapter` |
| Transport Layer | Cross-process zero-copy handoff, multi-node delivery, VMM memory switching, elastic scaling, fault isolation | Flattened buckets → in-place `model.weight` updates | CUDA IPC + `CuMemAllocator`/`TorchMemorySaver`, NCCL Broadcast, Mooncake Transfer Engine, `checkpoint-engine`, NIXL, RDT |

With this separation, adding a new model architecture requires registering mapping rules only in the conversion layer. Upgrading a cluster from NCCL broadcast to Mooncake RDMA or Direct Sharded P2P reuses the conversion logic unchanged.

## 2. Conversion Layer Evolution: mbridge to Megatron-Bridge and Unified Megatron-LM

### 2.1 Online Bridging Motivation and mbridge Component Responsibilities

Early Megatron-Core RL pipelines faced two poor options. Teams either saved Megatron checkpoints to shared storage and converted them offline to Hugging Face format, paying heavy disk I/O overhead. Or they wrote custom `megatron_to_hf` scripts inside every RL framework and duplicated effort for each new model.

The open-source `ISEEKYAN/mbridge` repository solved this gap as a lightweight online bridge prototype. It streams Hugging Face weights directly from live Megatron-Core models without touching disk. It also imports Hugging Face checkpoints directly into distributed Megatron-Core ranks.

Internally, `mbridge` divides online weight bridging into four focused modules.

#### Auto-Discovery and Model Registry

`AutoBridge` exposes `from_pretrained()` and `from_config()` entry points. It inspects `model_type` from the Hugging Face config and resolves the bridge subclass registered via `@register_model` in `_MODEL_REGISTRY`.

#### Parallel State Encapsulation

`ParallelStates` wraps Megatron parallelism dimensions and PyTorch process groups. It tracks `tp_size`/`tp_rank`, `pp_size`/`pp_rank`, `vpp_size`, `cp_size`, `ep_size`/`ep_rank`, and `etp_size`/`etp_rank`, decoupling conversion code from distributed initialization details.

#### Base Bridge Template

The base `Bridge` class provides `get_model()`, `load_weights()`, `save_weights()`, and the streaming generator `export_weights()`. Online export follows a fixed sequence: map local layers to global indices, broadcast across PP stages, gather across EP and TP groups, un-fuse layouts, and emit Hugging Face parameter names.

#### Model Mapping Rules and Converters

Model-specific subclasses declare name maps and parameter conversion states. Each rule specifies `partition_dim` and layout handling for plain TP weights, interleaved QKV projections, SwiGLU gate-up matrices, MoE experts, and multimodal vision towers.

Two subtle bugs frequently cause silent accuracy degradation during online export. The first is local-to-global layer indexing. Under PP and VPP, `decoder.layers[idx]` is only a local slot index. Online export must read `layer.layer_number - 1` from each live layer, while offline conversion sums layer counts across prior `vpp_stage * pp_size + pp_stage` stages.

The second bug involves TP merge order for fused projections. In SwiGLU `linear_fc1`, each Megatron TP rank stores its own local `gate` and `up` slices concatenated together. Concatenating all TP shards along `dim=0` before splitting scrambles gate and up rows across ranks. Each TP shard must first call `chunk(2)` to separate local gate and up tensors before concatenating across TP ranks. Similarly, GQA `linear_qkv` interleaves $[Q_g, K_g, V_g]$ per query group, requiring a reshape to `(num_query_groups, q_per_kv + 2, head_dim, hidden_size)` before slicing:

```python title="megatron_tp_merge_and_split.py"
import torch


def merge_tp_swiglu(tp_shards: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Each TP shard stores [gate_shard; up_shard]; split each shard before concat."""
    gates, ups = [], []
    for shard in tp_shards:
        gate_local, up_local = torch.chunk(shard, chunks=2, dim=0)
        gates.append(gate_local)
        ups.append(up_local)
    return torch.cat(gates, dim=0), torch.cat(ups, dim=0)


def split_megatron_gqa_qkv(
    qkv_weight: torch.Tensor,
    num_attention_heads: int,
    num_query_groups: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """De-interleave Megatron linear_qkv into separate q, k, and v projections."""
    hidden_size = qkv_weight.shape[1]
    q_per_kv = num_attention_heads // num_query_groups
    reshaped = qkv_weight.view(num_query_groups, q_per_kv + 2, head_dim, hidden_size)
    q_proj = reshaped[:, :q_per_kv, :, :].reshape(-1, hidden_size)
    k_proj = reshaped[:, q_per_kv : q_per_kv + 1, :, :].reshape(-1, hidden_size)
    v_proj = reshaped[:, q_per_kv + 1 :, :, :].reshape(-1, hidden_size)
    return q_proj, k_proj, v_proj
```

In addition, `word_embeddings.weight` and `output_layer.weight` often include trailing zero rows for TP divisibility. Exporters must slice both tensors back to `hf_config.vocab_size` before sending them to inference engines.

### 2.2 From Community Prototype to NVIDIA Megatron-Bridge and Unified Megatron-LM

`ISEEKYAN/mbridge` proved diskless online bridging, but lacked broad PEFT, low-precision export, and newer multimodal model coverage. Between 2025 and late 2026, the bridge layer converged in two clear steps.

First, NVIDIA adopted the `mbridge` design and launched `NVIDIA-NeMo/Megatron-Bridge`. The `ISEEKYAN/mbridge` README now marks the prototype deprecated with no new model support and directs users to `Megatron-Bridge`. Under `src/megatron/bridge/models/conversion/`, NVIDIA replaced ad-hoc scripts with typed `MegatronParamMapping` classes:

- Standard parallel mappings include `DirectMapping`, `ColumnParallelMapping`, `RowParallelMapping`, `ReplicatedMapping`, and `AutoMapping`.
- Fused operator mappings include `QKVMapping`, `QKVGMapping`, `GatedMLPMapping`, `MambaInProjMapping`, and `GDNLinearMapping` for linear attention.
- Sparse MoE mappings provide `FusedExpertMapping` and `FusedGatedExpertMapping`.
- Extension modules add native PEFT/LoRA export (`peft_bridge.py`) and topology-neutral Transformer Engine FP8/MXFP8 export (`FP8ExportLayout` in `fp8_export.py`).

For RL refits, `Megatron-Bridge` separates planning from execution via `AutoBridge.get_conversion_tasks(model)`. Its `export_hf_weights()` method accepts `cpu` and `current_pp_stage_only` flags. Setting `current_pp_stage_only=True` restricts each pipeline stage to exporting only its local layers, avoiding redundant full-model gathers on every rank.

Second, in December 2026, NVIDIA archived the standalone `NVIDIA-NeMo/Megatron-Bridge` repository as read-only and merged all bridge development directly into `NVIDIA/Megatron-LM` under `megatron/bridge/`. This consolidation removes cross-repository version skew between `Megatron-Core`, weight conversion, and RL integration.

The table below summarizes bridge adoption across major open-source RL frameworks as of late 2026:

| Framework | Current Bridge Stack | Adoption Status |
| :--- | :--- | :--- |
| NeMo-RL | Native `Megatron-Bridge` | Integrates the `Megatron-Bridge` workspace directly for `AutoBridge` import and online refit |
| verl | `Megatron-Bridge` + `mbridge` compatibility | New MoE, `delta_sharded`, and `sharded_p2p` probes build directly on `Megatron-Bridge` |
| Slime / Miles | `HfWeightIteratorBridge` + direct converters | Miles wraps `AutoBridge` with `miles_plugins/megatron_bridge` while keeping `mbridge` and direct plugins |
| AReaL | `bridge_type: megatron-bridge` and `mbridge` | Docs recommend `megatron-bridge` for new GPU runs (PEFT/LoRA and MTP), keeping `mbridge` for legacy paths |
| ROLL | `mcore_adapter` (`ModelConverter`) | Uses its own Megatron adapter for weight gathering and HF conversion alongside FSDP2 direct paths |

## 3. Five Engineering Optimizations for Weight Conversion

On 235B to 1T MoE models, converting and shipping tensors one by one consumes tens of seconds and spikes GPU memory. Modern RL frameworks and bridge libraries combine five optimizations to eliminate conversion overhead.

### 3.1 Streaming Bucketed Conversion and Conversion-Transport Overlap

Materializing a complete Hugging Face `state_dict` on GPU before transfer requires $1\times$ to $2\times$ extra model memory on top of weights, gradients, and optimizer states. On models above 70B, full materialization causes immediate OOM failures.

Streaming bucketed conversion implements the exporter as a byte-budgeted Python generator, as in `export_hf_weights()` and `get_hf_weight_chunks()`. Frameworks cap each bucket at $B_{\text{bucket}}$, typically $256\text{ MB}$ to $1\text{ GB}$ in `verl`, `Slime`, and `Miles`, or up to $8\text{ GB}$ in `checkpoint-engine`. Once a bucket fills, the producer pushes it to the transport queue and frees or recycles the buffer after delivery.

Let $t_{\text{conv}}$ denote per-bucket GPU conversion time, $t_{\text{xfer}}$ denote transfer time, and $K = \lceil V_{\text{sync}} / B_{\text{bucket}} \rceil$ denote bucket count. Double buffering overlaps bucket $k+1$ conversion with bucket $k$ transfer and caps transient HBM at $2 \cdot B_{\text{bucket}}$. Total wall time converges to the slower of the two stages:

$$
T_{\text{pipe}} = t_{\text{conv}} + t_{\text{xfer}} + (K - 1) \cdot \max(t_{\text{conv}}, t_{\text{xfer}})
$$

For a 470 GB model split into 512 MB buckets, $K \approx 918$. When $t_{\text{conv}}$ and $t_{\text{xfer}}$ match in magnitude, double buffering hides nearly all conversion latency behind transport.

![Five GPU conversion optimizations and double-buffered conversion-transport overlap timeline](./assets/rl-weight-sync-02-conversion-pipeline.svg)

### 3.2 Flattened Contiguous Bucket Packing

MoE models contain far more individual parameter tensors than dense models. A 61-layer model with 256 routed experts and 3 linear projections per expert holds over $45{,}000$ expert tensors alone. Issuing per-tensor CUDA IPC exports, Ray/ZMQ RPCs, or NCCL broadcasts accumulates $50$–$200\,\mu\text{s}$ of launch and serialization overhead per tensor. Tiny transfers also fail to saturate NVLink or RDMA links.

Flattened bucket packing concatenates hundreds of tensors into one contiguous `uint8` GPU buffer paired with a compact offset table. Both SGLang's `FlattenedTensorBucket` and vLLM's `PackedIpcConsumer`/`packed_ipc_producer` apply this pattern. The sender flattens each tensor via `tensor.flatten().view(torch.uint8)` into a single byte buffer and records `(name, shape, dtype, start_idx, end_idx, numel)`. One IPC export or bulk RDMA transfer moves the entire bucket, and the receiver slices zero-copy views back by byte offset.

Repeatedly allocating and freeing multi-hundred-megabyte buckets through PyTorch's caching allocator fragments HBM. Frameworks therefore pair flattened packing with persistent buffer pools. `Slime` and `Miles` retain parameter references via `TensorBackuper`, while `NeMo-RL`'s `NIXLCheckpointEngine` pre-allocates and registers two fixed transfer buffers sized by `update_weights_bucket_memory_ratio` (default $5\%$ of GPU memory).

### 3.3 GPU-Side Fused Permutation and Direct Sharded Resharding

Older offline converters copied weights to host CPU memory to slice MoE matrices with Python loops. Online RL bridges keep QKV de-interleaving, SwiGLU splitting, and GroupedGEMM unpacking strictly on GPU and batch async collectives such as `all_gather_params_async`.

A larger bottleneck is redundant gathering and broadcasting. Under standard `AllGather + Broadcast`, every training TP/EP group reconstructs full tensors and broadcasts $100\%$ of the model to every rollout rank. A rollout worker running `TP=16, EP=16` keeps only $1/16$ of the experts and $1/16$ of each TP slice, discarding the rest.

To remove this wasted traffic, 2025–2026 frameworks adopted ownership-aware Direct Sharded Resharding through three steps.

First, pipeline stages export locally. `Megatron-Bridge`'s `current_pp_stage_only=True` and `Slime`'s per-PP groups (`slime-pp_{pp_rank}`) let each PP stage serve its own layers without gathering the full model across stages.

Second, rollout workers advertise exact tensor ownership via dry-run probing. Before the first sync, each worker reports its `RolloutLayout` (TP/PP/EP ranks, layer range, and resident experts). For TP-sliced tensors, vLLM's `sharded_rdt_engine` and `verl`'s `sharded_p2p` feed storage-less dummy tensors (`FakeRDTTensor`) through `model.load_weights()`. The dry run captures every `narrow()` and `copy_()` call, recording the exact source slice each rollout rank keeps.

Third, trainers write only needed slices point to point. Each trainer rank packs only the local byte ranges overlapping each worker's layout and sends them directly via one-sided P2P RDMA (NIXL, HIXL, or Mooncake) or targeted `nccl_reshard`. This skips both full `AllGather` and full-model broadcast.

In `verl`'s official `sharded_p2p` benchmark (B300 nodes, 400 Gb/s RoCE, GPUDirect RDMA, NIXL 1.4.1, vLLM 0.24.0, 512 MB buckets), syncing Qwen3-235B-A22B (Megatron `TP4/PP2/CP2/EP8` → vLLM `TP16/EP16`) took `21.7 s` with `nccl` and `21.1 s` with ring `nixl`, but dropped to `6.35 s` with `sharded_p2p`. On 16×H20 with aligned EP (`EP16 → TP8/DP2/EP16`), syncing the 235B BF16 model dropped to `2.42 s`, achieving `194.3 GB/s` effective model throughput.

### 3.4 Quantize-Before-Sync (On-the-Fly Low-Precision Conversion)

Trainers typically maintain BF16 weights and FP32 master weights for optimizer stability. Rollout engines increasingly run FP8 (E4M3 block-wise or MXFP8), NVFP4, or INT4 to raise decode throughput and expand KV Cache capacity. Low-precision formats and microscaling layouts are detailed in [TorchTitan Low-Precision Training: FP8, MXFP8, and NVFP4](/post/torchtitan-low-precision-fp8-mxfp8-nvfp4).

Sending BF16 weights and quantizing independently on every rollout replica wastes $2\times$ to $4\times$ network bandwidth and duplicates quantization compute. Quantize-before-sync moves quantization into the conversion packing stage. Right after splitting target layouts on GPU, the trainer quantizes weights and packs both quantized tensors and scale factors into the transport bucket.

Several upstream stacks implement this path. `Megatron-Bridge`'s `fp8_export.py` defines `FP8ExportLayout`, separating `float32` block-wise FP8 scales from compact non-swizzled `uint8` MXFP8 scales. `Miles` attaches `quantizer_fp8.py`, `quantizer_mxfp8.py`, `quantizer_nvfp4.py`, and `quantizer_compressed_tensors.py` (symmetric INT4 packed into INT32) inside `HfWeightIteratorBridge`, grouping each weight with its scales into one atomic send unit. `NeMo-RL` delivers packed NVFP4 and ModelOpt `real_quant` tensors directly to vLLM's native `reload_weights` API.

> [!WARNING]
> Trigger condition: enabling BF16 training with FP8 or FP4 quantized rollout sync without checking numerical drift. Failure outcome: KL divergence between rollout `rollout_log_probs` and trainer recomputed logprobs grows sharply, spiking policy gradient variance or destabilizing training. Mitigation: measure train-inference probability mismatch before full runs and apply importance sampling correction or routing replay as described in [Train-Inference Consistency in RL](/post/what-is-train-inference-consistency-in-rl).

### 3.5 Precompiled Mapping Plans and Zero-Copy Views

Name regex matching, layer index resolution, slice routing tables, and bucket offsets depend only on model geometry and parallelism settings. They stay fixed across an entire RL run. Recomputing regex matches and metadata dictionaries every step adds avoidable Python CPU latency on hundred-billion-parameter MoE models.

Production sync engines compile `WeightConversionTask` and `RolloutLayout` tables once on Step 1 and cache them under a plan digest key. Starting on Step 2, trainers exchange only a tiny plan key and sync version ID, then copy and transmit directly using static offset tables.

`verl`'s `sharded_p2p` measurements illustrate this cold-versus-steady split. On 64-accelerator runs for Qwen3-235B and DeepSeek-V4.1-Flash (552B), Step 1 exchanged `345–567 MB` of control metadata during dry-run plan compilation. From Step 2 onward, control metadata shrank to `1.18 MB`, cutting steady-state sync time by `33×` to `95×` compared with Step 1. For layout-compatible tensors such as LayerNorm, router weights, and unfused projections, mappers return zero-copy `view` or `narrow` references and copy only when de-interleaving QKV or packing contiguous buckets.

## 4. Colocated Transport: CUDA IPC Handoff and VMM Memory Switching

On small to medium clusters (8 to 128 GPUs) or strict on-policy workloads, trainers and inference engines share the same physical GPUs through time-sharing. Weight movement never touches the NIC. Instead, engineering focuses on same-GPU cross-process memory sharing and single-GPU HBM residency switching.

### 4.1 Same-GPU Cross-Process CUDA IPC Handoff

In colocated mode, a Megatron or FSDP trainer worker and a vLLM or SGLang inference worker occupy the same physical GPU in separate OS processes. Because CUDA virtual address spaces are isolated per process, the trainer cannot pass a raw `tensor.data_ptr()` to the inference process.

Same-GPU sharing uses CUDA IPC handle passing across five steps:

1. The trainer conversion layer packs target tensors into a contiguous GPU `uint8` staging bucket using `FlattenedTensorBucket` or a packed buffer.
2. The producer calls `torch.multiprocessing.reductions.reduce_tensor()` (wrapping `cudaIpcGetMemHandle`) or `MultiprocessingSerializer` to export an ~64-byte handle paired with the physical GPU UUID (`torch.cuda.get_device_properties(idx).uuid`).
3. The control plane sends only the handle and offset metadata, with zero weight bytes crossing CPU memory or PCIe. `Slime` and `Miles` collect per-engine handles via a local `Gloo` `dist.gather_object()` and call SGLang's `update_weights_from_tensor()` over Ray RPC. `vLLM`, `NeMo-RL`, and `checkpoint-engine` send handles directly over local ZeroMQ sockets.
4. The inference worker matches its handle by physical GPU UUID, rewrites the logical `device_id` to its own local index, and calls `rebuild_cuda_tensor()` (`cudaIpcOpenMemHandle`) to map the producer's HBM into its address space.
5. The inference worker slices tensor views from the shared bucket by byte offset, copies weights into model parameter slots via `load_weights()`, releases the IPC view, and returns an ACK.

The minimal code below shows contiguous bucket packing and cross-process device-ID remapping modeled after `SGLang`, `Slime`, and `checkpoint-engine`:

```python title="cuda_ipc_bucket_handoff.py"
from dataclasses import dataclass
from typing import Any, Callable
import torch
from torch.multiprocessing.reductions import reduce_tensor


@dataclass
class TensorSliceMeta:
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    start_byte: int
    end_byte: int


def pack_and_export_ipc(
    named_tensors: list[tuple[str, torch.Tensor]],
) -> tuple[torch.Tensor, Any, list[TensorSliceMeta]]:
    """Pack GPU tensors into a contiguous uint8 bucket and export its CUDA IPC handle."""
    metas: list[TensorSliceMeta] = []
    flat_views: list[torch.Tensor] = []
    offset = 0
    for name, t in named_tensors:
        raw = t.contiguous().view(-1).view(torch.uint8)
        nbytes = raw.numel()
        metas.append(TensorSliceMeta(name, tuple(t.shape), t.dtype, offset, offset + nbytes))
        flat_views.append(raw)
        offset += nbytes
    bucket = torch.cat(flat_views, dim=0)
    # Keep bucket alive until the consumer finishes copy_
    ipc_handle = reduce_tensor(bucket)
    return bucket, ipc_handle, metas


def attach_and_unpack_ipc(
    ipc_handle: tuple[Callable[..., torch.Tensor], tuple[Any, ...]],
    local_device_id: int,
    metas: list[TensorSliceMeta],
) -> dict[str, torch.Tensor]:
    """Attach the IPC handle under the consumer device index and rebuild tensor views."""
    rebuild_fn, args = ipc_handle
    remapped_args = list(args)
    remapped_args[6] = local_device_id  # Adjust for differing CUDA_VISIBLE_DEVICES
    shared_bucket = rebuild_fn(*remapped_args)
    return {
        m.name: shared_bucket[m.start_byte : m.end_byte].view(m.dtype).view(m.shape)
        for m in metas
    }
```

Here, zero-copy means avoiding host RAM staging, PCIe round-trips, and network serialization. One or two on-device HBM copies still occur: trainer parameters into the staging bucket, and the staging bucket into inference weight slots. On H100, H200, and B200 GPUs with $3.35$–$8\text{ TB/s}$ HBM bandwidth, these on-device copies take a fraction of a second.

### 4.2 CUDA VMM Memory Switching and CUDA Graph Preservation

Single-GPU HBM capacity sets the primary constraint in colocated RL. An 80 GB or 141 GB GPU cannot hold full training states (weights, gradients, FP32 optimizer states, activations) and full inference states (weights, KV Cache, CUDA Graph workspaces) at the same time.

Destroying and restarting inference processes every training step wastes tens of seconds on model initialization, JIT compilation, and CUDA Graph capture. To avoid restarts, vLLM implements `sleep(level=1/2)` and `wake_up(tags=...)` via `CuMemAllocator`, while SGLang implements `release_memory_occupation` and `resume_memory_occupation` via `TorchMemorySaver`.

Preserving captured CUDA Graphs is the hard technical requirement. Autoregressive decoding relies on CUDA Graphs to cut kernel launch overhead, and captured graphs hardcode GPU virtual addresses for weights and KV Cache blocks. Freeing memory with `cudaFree` and reallocating with `cudaMalloc` changes those virtual pointers and invalidates every captured graph.

`CuMemAllocator` and `TorchMemorySaver` hook into PyTorch's pluggable allocator and invoke the CUDA Virtual Memory Management (CUDA VMM) Driver API:

1. During initialization, the allocator reserves a fixed virtual address range with `cuMemAddressReserve`, allocates physical handles with `cuMemCreate`, and binds them with `cuMemMap`.
2. Before training begins, `cuMemUnmap` and `cuMemRelease` free physical HBM pages for the trainer while keeping reserved virtual addresses intact. vLLM `sleep(level=1)` offloads weights to CPU RAM first, whereas `sleep(level=2)` discards weights and KV Cache directly for RL sync.
3. After training updates finish, the engine wakes in two stages. First, `wake_up(tags=["weights"])` maps new physical pages to the original weight virtual addresses while leaving KV Cache unmapped for bucket headroom. CUDA IPC writes the new weights, trainer states free or offload, and `wake_up(tags=["kv_cache"])` restores KV Cache so CUDA Graphs replay directly.

![Same-GPU cross-process CUDA IPC handoff paired with CUDA VMM two-stage wake-up preserving CUDA Graphs](./assets/rl-weight-sync-03-colocated-cuda-ipc-vmm.svg)

### 4.3 Colocated Engineering Boundaries: Handle Lifetime, VMM Compatibility, and Sync Barriers

Four strict invariants govern reliable colocated CUDA IPC synchronization.

#### 1. Handle Lifetime and CUDA Stream Synchronization

`cudaIpcOpenMemHandle` maps the producer's physical pages into the consumer, but it neither extends the producer tensor's reference count nor inserts cross-process stream synchronization. If the trainer overwrites or frees `bucket` early, or exports the handle before the packing kernel finishes, the inference worker reads corrupted weights or hits `illegal memory access`. The producer must synchronize the packing stream before exporting and wait for an explicit consumer ACK after `load_weights()` before reusing the bucket.

#### 2. Incompatibility Between CUDA VMM and Legacy `cudaIpcGetMemHandle`

The CUDA Driver specification restricts `cudaIpcGetMemHandle` to legacy `cudaMalloc` allocations. Calling it on memory allocated via `cuMemCreate` (CUDA VMM) or `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` fails immediately. Two proven workarounds exist.

The recommended approach allocates the trainer's IPC staging bucket inside a standard PyTorch allocator context with `expandable_segments` disabled and outside `CuMemAllocator` or `TorchMemorySaver`. The inference worker opens the IPC handle and copies bytes into its own VMM-backed weight tensors. If a system must share a VMM allocation itself across processes, it must instead export a Linux file descriptor via `cuMemExportToShareableHandle` (`CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR`), pass it over a Unix domain socket via `SCM_RIGHTS`, and attach it with `cuMemImportFromShareableHandle`.

#### 3. Physical GPU UUID Remapping

Under Ray or containerized scheduling, trainer and inference processes may see different `CUDA_VISIBLE_DEVICES` orders. Trainer `cuda:0` might share physical silicon with inference `cuda:2`. Frameworks must key IPC handle dictionaries by physical GPU UUID (`GPU-<uuid>`) and rewrite the target `device_id` field inside `rebuild_cuda_tensor` arguments on attach.

#### 4. Pause, Cache Flush, and Resume Ordering

Colocated updates must follow `pause_generation → flush_cache → update_weights → continue_generation`. Decode kernels must never run concurrently with in-place weight writes. Prefix KV Cache entries generated under policy $v_k$ in RadixAttention or PagedAttention must be flushed so policy $v_{k+1}$ never attends to stale keys and values.

## 5. Disaggregated Transport: NCCL Broadcast, Mooncake RDMA, and Elastic Sync

Beyond 200B parameters or hundreds of GPUs, optimal training and inference parallelisms diverge sharply. Trainers may run `TP4/PP4/EP16`, while rollout clusters run large-batch `TP8/EP16` or prefill-decode disaggregation. Systems therefore move to disaggregated pools that sync weights across InfiniBand or RoCEv2 fabrics.

### 5.1 Stateless NCCL Bucketed Broadcast and Scaling Limits

The earliest disaggregated sync path creates a dedicated stateless NCCL communicator across trainer and rollout GPUs. Because trainer and inference clusters own separate default `torch.distributed` groups, vLLM's `StatelessProcessGroup` and SGLang's `init_weights_update_group` coordinate updates in three steps:

1. A trainer source rank opens a free TCP rendezvous port and instructs all rollout engines to join with `world_size = N_rollout_gpus + 1` and contiguous `rank_offset` starting at 1. In `Slime`'s Megatron backend, each PP stage forms its own group (`slime-pp_{pp_rank}`) rooted at its `DP=0, TP=0` rank.
2. Before broadcasting each bucket, the source acquires a global Ray lock (`rollout_engine_lock`) so concurrent updates cannot enqueue out-of-order NCCL collectives and deadlock. It sends `(names, dtypes, shapes)` over RPC, runs `dist.broadcast()`, and releases the lock.
3. Rollout workers allocate or reuse receive buffers from the metadata, block on `dist.broadcast()`, and copy weights into model slots.

On fixed, medium-scale clusters, NCCL broadcast is concise and harnesses tree collective bandwidth. At thousand-GPU scale, two structural limits emerge.

First, single-source NIC egress caps throughput. Broadcasting 1.34 TB (671B BF16) from a single rank 0 over a 400 Gb/s NIC ($\approx 42.5\text{ GB/s}$ effective) exceeds $31\text{ s}$. Over a 100 Gb/s link it exceeds two minutes. Per-PP groups distribute sources across stages, yet still serialize behind locks or contend at rollout ingress.

Second, static communicators break under failures and elastic scaling. NCCL groups are tightly coupled state machines. If one rollout node crashes or the scheduler adds new rollout replicas to absorb long-tail load, the global NCCL group fails or hangs. Destroying and rebuilding a communicator across hundreds of GPUs stalls all healthy rollout workers.

![Disaggregated weight sync topology comparison between rank-0 NCCL broadcast and ownership-aware Direct Sharded P2P](./assets/rl-weight-sync-04-nccl-vs-sharded-p2p.svg)

### 5.2 Mooncake Transfer Engine: One-Sided RDMA, Multi-NIC Aggregation, and Fault Isolation

To overcome static collective fragility, `kvcache-ai/Mooncake` (USENIX FAST 2025 Best Paper) provides the **Mooncake Transfer Engine**. Across 2025 and 2026, it evolved into a general high-throughput data plane for both KV Cache transfer and disaggregated RL weight sync.

Mooncake Transfer Engine rests on three core mechanisms.

#### 1. Control-Plane and Data-Plane Decoupling

Each worker initializes a `TransferEngine` (`engine.initialize(ip, "P2PHANDSHAKE", protocol, rdma_device)`) and registers GPU HBM or pinned host buffers as RDMA Memory Regions via `register_memory()` or `batch_register_memory()`. The control plane exchanges only session IDs, buffer addresses, and byte lengths over lightweight RPC. Bulk payloads move via one-sided GPUDirect RDMA `READ` or `WRITE` (`batch_transfer_sync_read()` and `batch_transfer_sync_write()`). NIC hardware transfers bytes directly between registered regions without waking the remote CPU.

#### 2. Topology-Aware Multi-NIC Aggregation

Eight-GPU servers typically host 4 to 8 RDMA HCAs (`mlx5_0` through `mlx5_7`), each sharing a local PCIe switch with specific GPUs. Spreading host-memory transfers across non-local NUMA HCAs sharply degrades bandwidth, which is why `Miles` requires explicit per-node `MOONCAKE_DEVICE` binding. Mooncake binds each rank to its local RDMA device (or parses `PS_P2P_STORE_RDMA_DEVICES` / `NCCL_IB_HCA`) and stripes concurrent buckets across all rails to saturate aggregate node bandwidth.

#### 3. Fault Isolation and Non-Blocking Elastic Scaling

Because Mooncake runs independent point-to-point RDMA sessions rather than a global collective ring, one crashed rollout worker only fails its own transfer call. Healthy rollout instances keep serving uninterrupted. Newly launched rollout nodes register their `TransferEngine` endpoint, pull the latest weights, and join the serving pool without global communicator rebuilds.

During 2025–2026, Mooncake expanded across major open-source RL and distributed stacks:

- `MoonshotAI/checkpoint-engine` uses Mooncake Transfer Engine as its elastic P2P sync backend.
- `verl` ships both `mooncake` (ring P2P) and `kimi_ckpt_engine` backends spanning NVIDIA GPUs and Ascend NPUs (via ACL 2 MiB huge-page registration).
- `Miles` implements `MooncakeTransport` (`batch_transfer_sync_write`) for weights and Mooncake Store for rollout data transfer.
- `ROLL` (`RollArt`, `arXiv:2512.22560`) and `TorchTitan RL` integrate Mooncake as their cross-pool weight and KV relay.
- `NVIDIA NIXL` includes a native Mooncake backend plugin, and `PyTorch 2.16` (December 2026) adopted Mooncake inside `torch.distributed._transport` for one-sided trainer-to-inference weight sync.

### 5.3 `checkpoint-engine` Dual-Mode Architecture: Broadcast Pipeline and Mooncake P2P Pull

`MoonshotAI/checkpoint-engine` (open-sourced alongside the Kimi-K2 technical report, `arXiv:2507.20534`) combines collective broadcast speed with Mooncake P2P elasticity inside one colocated middleware, `ParameterServer`. It selects between two modes per sync call.

#### Broadcast Mode (Steady-State Cluster Refresh)

When `ParameterServer._update_per_bucket()` runs with `ranks=None`, it performs full-cluster Broadcast mode. Sharded checkpoints sit in pinned host RAM, and workers negotiate bucket sizes up to `PS_MAX_BUCKET_SIZE_GB` (default `8 GB`) based on free GPU HBM. Execution flows through a three-stage pipeline:

1. H2D copies each bucket asynchronously from pinned host RAM into a GPU `h2d_buffer`.
2. Broadcast transfers the bucket across `ParameterServer` ranks via NCCL or HCCL directly into a CUDA IPC buffer shared with the local inference worker (`TorchIPCHandler`).
3. Reload signals the colocated vLLM or SGLang worker over ZMQ to copy only its local TP/EP weight slices from the shared IPC buffer.

If free GPU HBM cannot hold double buffers, `_detect_bucket_size()` automatically falls back to serial bucket execution to prevent OOM errors.

#### P2P Mode (Elastic Scale-Out and Fault Recovery)

When new or recovered inference instances join while existing instances are serving live rollouts, callers pass the target `ranks` list to trigger Mooncake P2P mode. Existing instances already register their host-memory weight shards inside `P2PStore` (`mooncake.engine.TransferEngine`). Joining nodes invoke `batch_transfer_sync_read()` to pull weights via one-sided RDMA straight from existing host RAM without pausing active GPU rollouts.

To avoid saturating one source node's NICs, `_assign_receiver_ranks()` builds a topology-aware HCA round-robin matrix that spreads buckets evenly across sender and receiver RDMA devices.

![checkpoint-engine dual-mode architecture combining a three-stage broadcast pipeline with elastic Mooncake P2P RDMA pulls](./assets/rl-weight-sync-05-mooncake-checkpoint-engine.svg)

The table below compiles official `MoonshotAI/checkpoint-engine` benchmarks with vLLM (parentheses show negotiated bucket sizes):

| Model and Precision | Cluster and Inference Setup | GatherMetas | Broadcast Mode | Mooncake P2P Mode |
| :--- | :--- | :---: | :---: | :---: |
| GLM-4.5-Air (BF16) | 8×H800, TP8 | $0.12\text{ s}$ | $3.47\text{ s}$ ($3.02\text{ GiB}$) | $4.12\text{ s}$ ($3.02\text{ GiB}$) |
| Qwen3-235B-A22B (BF16) | 8×H800, TP8 | $0.33\text{ s}$ | $6.22\text{ s}$ ($2.67\text{ GiB}$) | $7.10\text{ s}$ ($2.68\text{ GiB}$) |
| DeepSeek-V3.1 (FP8) | 16×H20, TP16 | $1.17\text{ s}$ | $10.19\text{ s}$ ($5.39\text{ GiB}$) | $11.80\text{ s}$ ($5.41\text{ GiB}$) |
| Kimi-K2-Instruct (1T FP8) | 16×H20, TP16 | $1.33\text{ s}$ | $14.36\text{ s}$ ($5.89\text{ GiB}$) | $17.49\text{ s}$ ($5.91\text{ GiB}$) |
| DeepSeek-V3.1 (FP8) | 256×H20, 16×TP16 | $0.80\text{ s}$ | $11.33\text{ s}$ ($8.00\text{ GiB}$) | $11.81\text{ s}$ ($8.00\text{ GiB}$) |
| Kimi-K2-Instruct (1T FP8) | 256×H20, 16×TP16 | $1.22\text{ s}$ | $16.04\text{ s}$ ($8.00\text{ GiB}$) | $16.75\text{ s}$ ($8.00\text{ GiB}$) |

Scaling 16× from 16 GPUs to 256 GPUs leaves DeepSeek-V3.1 (FP8) and 1T Kimi-K2 (FP8) update times nearly constant (`11.33 s` and `16.04 s`). Mooncake P2P stays within 1 second of Broadcast. On production Kimi-K2 runs across thousands of GPUs, full 1T updates complete in roughly `20 s`.

### 5.4 Cross-Node Transport Trade-Offs: NCCL, Mooncake, NIXL, and Ray Direct Transport

Alongside NCCL broadcast and Mooncake, 2025–2026 disaggregated systems also adopt **NVIDIA NIXL** and **Ray Direct Transport (RDT)**. The table below compares all four transport options:

| Transport Option | Underlying Primitive | Typical Dataflow | Elasticity and Fault Isolation | Hardware and Ecosystem | Representative Adopters |
| :--- | :--- | :--- | :--- | :--- | :--- |
| NCCL Broadcast / Reshard | Two-sided NCCL collectives (Broadcast, All-to-All Reshard) | Trainer source (rank 0 or PP/slice) → all rollout replicas | Low (group rebuild on node join or failure, global hang risk) | NVIDIA GPU (HCCL on Ascend) | `Slime`, `NeMo-RL` (`nccl_reshard`), `verl`, `AReaL`, `OpenRLHF` |
| Mooncake RDMA / `checkpoint-engine` | One-sided GPUDirect RDMA (`READ`/`WRITE`) + Broadcast dual mode | Broadcast + IPC in steady state, multi-HCA P2P RDMA for scaling | High (isolated P2P sessions, zero-stall scale-out) | CUDA, ROCm, Ascend NPU, native in `PyTorch 2.16` | `checkpoint-engine`, `verl`, `Miles`, `ROLL`, `TorchTitan RL` |
| NVIDIA NIXL | Multi-backend transfer library (UCX, UCCL, Mooncake plugin, `MAX_RMA_RAILS=8`) | One-sided P2P `WRITE`/`READ` across D2D, H2D, and H2H | High (peer lists refresh per sync with no static group) | NVIDIA and AMD GPU (HIXL adapter on Ascend) | `NeMo-RL` (`NIXLCheckpointEngine`), `verl` (`nixl`, `sharded_p2p`), `vLLM` |
| Ray Direct Transport (RDT) | Zero-copy Ray Actor channels (bypasses CPU Object Store via NCCL/NIXL) | Pull-based exact slicing recorded via `FakeRDTTensor` dry run | Medium-High (dynamic binding via Ray Actor refs) | Tightly integrated with Ray and vLLM `sharded_rdt_engine` | `vLLM` (Kimi-K2 BF16 on 48×8×H100 in ~`7.5 s`), `SkyRL` |

Both `verl`'s `sharded_p2p` (over NIXL/HIXL) and vLLM's `sharded_rdt_engine` (over RDT) reflect the same architectural shift from push-all broadcast to ownership-aware Direct Sharded P2P. Their speedup comes from combining two effects: all trainer ranks transmit in parallel to break the rank-0 NIC limit, and slice filtering removes redundant TP/EP bytes before transmission.

### 5.5 In-Flight Weight Advancement and Version Coordination in Async RL

In asynchronous RL, rollout servers are actively decoding long sequences when trainers emit new weights. Full scheduling, staleness control, and Bypass Mode derivations appear in [Async RL Architecture Comparison: verl, AReaL, ROLL, NeMo-RL, and Miles](/post/async-rl-architecture-evolution-verl-areal-roll-nemo-miles). At the transport interface, engines coordinate in-flight requests using three strategies.

The first strategy is Drain-Before-Sync. Inference workers stop accepting new prompts and wait until all active requests finish before loading new weights. Every trajectory comes from one exact policy version with no prefix recomputation, but a single slow sequence delays the entire update.

The second strategy is Pause or Abort, Flush, and Resume. The controller immediately pauses or aborts unfinished requests, preserves generated tokens and per-token `rollout_log_probs`, flushes stale KV Cache, and loads version $v_{k+1}$. Upon resume, the engine runs one prefill pass over the saved prefix under $v_{k+1}$ and resumes decoding. `verl colocate_async`, `Slime`, and `AReaL` rely on this strategy for long-tail reasoning tasks.

The third strategy is Version-Tagged Rolling Pull. Using Mooncake P2P or NIXL node isolation, rollout replicas pull new weights in rolling waves without a cluster-wide pause. Each sample records the `weight_version` used for each generated segment, as in `Slime`'s `Sample.weight_versions` field. Trainers compute staleness from version gaps and apply importance sampling correction or filter stale trajectories.

## 6. Weight Synchronization Across Major Open-Source RL Frameworks

The table below compares 2026 mainline implementations across six major open-source RL frameworks:

| Framework | Conversion Layer | Colocated Transport | Disaggregated Transport | Key Engineering Features |
| :--- | :--- | :--- | :--- | :--- |
| `verl` | `Megatron-Bridge` (`mbridge` compat), FSDP2 DTensor | `naive` (CUDA IPC / local reshard), `sharded_p2p` | Unified `CheckpointEngine`: `nccl`, `hccl`, `nixl`, `mooncake`, `kimi_ckpt_engine`, `sharded_p2p`, `delta_sharded` | Broadest pluggable backend matrix, ownership-aware `sharded_p2p` with `rank_local_bake` plan caching, sparse delta support |
| `Slime` / `Miles` | `Megatron-Bridge` (`HfWeightIteratorBridge`), direct converters, `mbridge` plugins | `UpdateWeightFromTensor` (Gloo `gather_object` + `FlattenedTensorBucket` + CUDA IPC → SGLang) | `UpdateWeightFromDistributed` (per-PP NCCL + `rollout_engine_lock`), `Miles` `MooncakeTransport` (RDMA P2P) | Complete quantize-before-sync suite (FP8, MXFP8, NVFP4, INT4), persistent `TensorBackuper`, `TorchMemorySaver` integration |
| `NeMo-RL` | Native `Megatron-Bridge`, Automodel | ZMQ + CUDA IPC (vLLM/TRT-LLM), Ray CUDA IPC (SGLang), MCore wake-reshard | NCCL broadcast, `nccl_reshard`, `NIXLCheckpointEngine` (multi-rail UCX), sparse delta (`vllm_zmq_sparse`, `vllm_s3_sparse`) | Single `refit_transport` selector, native vLLM `reload_weights` support for NVFP4 and ModelOpt `real_quant` |
| `AReaL` | `megatron-bridge` (recommended), `mbridge` (legacy default), FSDP | Local `weight_residency` manager and host bridges | `WeightUpdateController` + HTTP Gateway + XCCL/NCCL broadcast and disk paths | Dedicated weight-update control gateway, multi-engine SGLang/vLLM proxies, native MTP speculative head sync |
| `ROLL` | `mcore_adapter` (`ModelConverter`), FSDP2 `model_update` | `ModelUpdateGroup` + `MultiprocessingSerializer` (CUDA IPC) | Multi-group NCCL broadcast + Mooncake Store async relay (`RollArt`) | Built for multi-task heterogeneous agentic clusters, multi-target cluster groups, configurable update `frequency` |
| `OpenRLHF` | DeepSpeed ZeRO-3 / FSDP parameter gathering | vLLM native `weight_transfer_config: {"backend": "ipc"}` | vLLM native `weight_transfer_config: {"backend": "nccl"}` | Lightweight integration with vLLM `start_weight_update`, `update_weights`, `finish_weight_update`, and `reset_prefix_cache` |

Across these frameworks, conversion is concentrating around `Megatron-Bridge` (inside Unified `Megatron-LM`) and PyTorch FSDP2 DTensor. Transport is standardizing behind pluggable engine contracts such as `CheckpointEngine` and vLLM's `WeightTransferEngine`, dividing into three channels: flattened CUDA IPC for colocated runs, NCCL broadcast or `nccl_reshard` for fixed disaggregated clusters, and Mooncake RDMA, NIXL, or RDT Direct Sharded P2P for elastic hundred-billion MoE fleets.

## 7. Engineering Selection Boundaries and Debugging Checklist

### 7.1 Architecture and Transport Selection Matrix

Select conversion and transport combinations based on parameter count, cluster elasticity, and rollout precision:

| Deployment Regime | Recommended Conversion Setup | Recommended Transport Setup | Key Tuning Controls |
| :--- | :--- | :--- | :--- |
| $\le 70\text{B}$, 8–64 GPUs, high GPU efficiency and strict on-policy | `Megatron-Bridge` (`current_pp_stage_only=True`) or FSDP2 bucketing | Colocated `FlattenedTensorBucket` + CUDA IPC + `sleep(level=2)` two-stage wake-up | `256–512 MB` buckets, disable `expandable_segments` on staging bucket context |
| $70\text{B}$–$235\text{B}$, fixed disaggregated cluster with IB/RoCE | `Megatron-Bridge` + GPU fused permutation + precompiled plan | Per-PP NCCL broadcast, `nccl_reshard`, or `checkpoint-engine` Broadcast | Set `update_weights_bucket_memory_ratio` near `0.05`, serialize concurrent sources with locks |
| $> 235\text{B}$ MoE, hundreds to thousands of GPUs, elastic scaling | `Megatron-Bridge` + quantize-before-sync (FP8/NVFP4) + dry-run slice probe | `checkpoint-engine` (Broadcast + Mooncake P2P) or `sharded_p2p` (NIXL/Mooncake/RDT) | Bind local RDMA HCAs (`MOONCAKE_DEVICE` / `NCCL_IB_HCA`), enable multi-rail `MAX_RMA_RAILS` |

### 7.2 Pre-Flight Verification and Debugging Checklist

1. Verify colocated HBM headroom. Confirm that peak trainer HBM plus $2 \times B_{\text{bucket}}$ stays below device capacity and that rollout engines wake in two stages (`weights → sync → kv_cache`). If sync triggers OOM, lower `--update-weight-buffer-size` or `PS_MAX_BUCKET_SIZE_GB` before reducing training batch size.
2. Check CUDA IPC and VMM boundaries. When colocated sync raises `cudaErrorInvalidValue` or `illegal memory access`, verify that the producer staging bucket is not allocated inside `CuMemAllocator`, `TorchMemorySaver`, or `expandable_segments:True`. Next verify physical GPU UUID device remapping and confirm the producer waits for a consumer ACK before reusing the bucket.
3. Audit MoE and fused projection accuracy on Step 0. Compare exported weights against the base HF checkpoint with `max_abs_diff`. Check SwiGLU gate-up order, GQA QKV split, vocab padding truncation, and expert ID mapping using [RL Training Precision Debugging Methodology](/post/rl-training-precision-debugging-methodology).
4. Isolate NCCL deadlocks and RDMA NIC affinity. If disaggregated NCCL sync hangs, check whether missing global locks allow concurrent PP groups or async steps to enter `dist.broadcast` out of order, and verify contiguous non-overlapping `rank_offset` assignments. For Mooncake or NIXL RDMA, pin each rank to the HCA sharing its local PCIe switch.
5. Separate Step-1 cold-start from steady-state latency. Step 1 includes communicator setup, RDMA Memory Region registration, and `rank_local_bake` plan compilation. If Step 2+ stays slow, verify that plan caching is active, remove unnecessary per-step `empty_cache()` calls, and check whether quantize-before-sync is enabled.
6. Enforce KV Cache invalidation and version tracking. Confirm that `flush_cache` or `reset_prefix_cache` executes before every weight overwrite and that rolling async updates stamp accurate `weight_version` metadata onto every trajectory.

## References

1. NVIDIA NeMo Team. **[NVIDIA-NeMo/Megatron-Bridge & Unified Megatron-LM](https://github.com/NVIDIA/Megatron-LM)**. GitHub Repository, 2025–2026. — Official bidirectional Megatron-Core and Hugging Face bridge defining `AutoBridge`, `MegatronParamMapping`, `FP8ExportLayout`, and online RL export APIs, merged into `NVIDIA/Megatron-LM` in December 2026 after archiving the standalone bridge repository.
2. ISEEKYAN. **[MBridge: Bridge Megatron-Core to Hugging Face / Reinforcement Learning](https://github.com/ISEEKYAN/mbridge)**. GitHub Repository, 2025. — Early community diskless online bridge prototype whose architecture was adopted and expanded by `Megatron-Bridge`.
3. Ruoyu Qin, Zheming Li, Weiran He, Jialei Cui, Feng Ren, Mingxing Zhang, Yongwei Wu, Weimin Zheng, Xinran Xu. **[Mooncake: Trading More Storage for Less Computation — A KVCache-centric Architecture for Serving LLM Chatbot](https://arxiv.org/abs/2407.00079)**. USENIX FAST 2025 (Best Paper Award). — Introduces Mooncake disaggregated serving and its one-sided RDMA Transfer Engine, corresponding to `kvcache-ai/Mooncake`.
4. Kimi Team. **[Kimi K2: Open Agentic Intelligence](https://arxiv.org/abs/2507.20534)**. arXiv:2507.20534, 2025. — Details RL infrastructure and three-stage pipelined weight broadcast for the 1T-parameter Kimi-K2 MoE model, backed by `MoonshotAI/checkpoint-engine`.
5. Moonshot AI. **[Checkpoint Engine: Lightweight Middleware for In-Place LLM Weight Updates](https://github.com/MoonshotAI/checkpoint-engine)**. GitHub Repository, 2025–2026. — Implements `ParameterServer` dual-mode Broadcast and Mooncake P2P updates, CUDA IPC sharing, and multi-model cluster benchmarks.
6. verl Contributors. **[verl Checkpoint Engine & Direct Sharded P2P Weight Synchronization](https://github.com/verl-project/verl/blob/main/verl/checkpoint_engine/README.md)**. GitHub Repository, 2025–2026. — Defines the unified `CheckpointEngine` abstraction across `naive`, NCCL/HCCL, NIXL, Mooncake, `kimi_ckpt_engine`, and `sharded_p2p` with 235B and 552B benchmarks.
7. THUDM & RadixArk. **[slime](https://github.com/THUDM/slime) & [Miles](https://github.com/radixark/miles)**. GitHub Repositories, 2025–2026. — Implement colocated Gloo + `FlattenedTensorBucket` + CUDA IPC, disaggregated per-PP NCCL, `MooncakeTransport`, and quantize-before-sync FP8/MXFP8/NVFP4 pipelines.
8. NVIDIA NeMo-RL Contributors. **[NeMo-RL Weight Refit & Checkpoint Engines Design](https://github.com/NVIDIA-NeMo/RL/blob/main/docs/guides/refit.md)**. GitHub Repository, 2025–2026. — Documents `refit_transport` routing (CUDA IPC, NCCL, `nccl_reshard`, `NIXLCheckpointEngine`, sparse delta) and vLLM `reload_weights` integration.
9. Wei Gao, Yuheng Zhao, Tianyuan Wu, Shaopan Xiong, et al. **[RollArt: Disaggregated Multi-Task Agentic RL Training at Scale](https://arxiv.org/abs/2512.22560)**. arXiv:2512.22560, 2025. — Corresponding to `alibaba/ROLL`, covering disaggregated agentic RL infrastructure and Mooncake-backed async weight and state transfer.
10. AReaL & OpenRLHF Contributors. **[AReaL](https://github.com/areal-project/AReaL) & [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF)**. GitHub Repositories, 2025–2026. — Provide `megatron-bridge` integration with a dedicated weight-update gateway, and lightweight vLLM native `weight_transfer_config` (IPC/NCCL) synchronization.
11. vLLM & SGLang Contributors. **[vLLM Weight Transfer & CuMemAllocator](https://github.com/vllm-project/vllm)** & **[SGLang Weight Sync & FlattenedTensorBucket](https://github.com/sgl-project/sglang)**. GitHub Repositories, 2025–2026. — Implement CUDA VMM sleep/wake allocators, flattened bucket packing, `StatelessProcessGroup`, and pull-based Ray Direct Transport sharded weight transfer.
