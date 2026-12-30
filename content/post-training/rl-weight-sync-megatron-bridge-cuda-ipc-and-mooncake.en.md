---
title: "RL Weight Synchronization: Megatron-Bridge, CUDA IPC, Mooncake, and In-Sync Quantization"
subtitle: "Online parallel shard conversion, trade-offs and measured speeds across six transports, and framework quantization pipelines"
keywords: ["Weight Synchronization", "Megatron-Bridge", "CUDA IPC", "Mooncake", "NCCL"]
summary: "At multi-trillion MoE scale such as 2.74T MiniMax-M4 and 2.8T Kimi K3.1 Pro, each RL policy step must sync multi-TB payloads and hundreds of thousands of tensors across asymmetric topologies. Using six Mermaid diagrams for tensor distribution and handshakes, this article compares CUDA IPC, NCCL broadcast, sharded P2P, Mooncake, and checkpoint-engine speeds alongside FP8, MXFP8, MXFP4, and NVFP4 in-sync quantization."
sourceUpdated: "2026-12-30"
---

As frontier post-training reaches multi-trillion Mixture-of-Experts (MoE) scale, weight synchronization has become a primary throughput bottleneck in RL loops. Flagship 2026 models such as **MiniMax-M4** (2.74T total / 66B active / 384 routed experts) and **Kimi K3.1 Pro** (2.8T total / 104B active / 93 layers, 896 routed experts) occupy $5.48\text{ TB}$ to $5.60\text{ TB}$ in BF16. Even compressed to native FP4 or MXFP4, one checkpoint still spans $1.49\text{–}1.55\text{ TB}$. Compared with earlier 70B dense baselines ($140\text{ GB}$ in BF16), 671B DeepSeek-V3.1 ($\approx 1.34\text{ TB}$ BF16), and 1T Kimi-K2 ($\approx 1\text{ TB}$ FP8), 3T-class MoE models increase transfer bytes by an order of magnitude and expand individual expert tensors past two hundred thousand. After every gradient update in PPO, GRPO, DAPO, or CISPO, the actor must push fresh parameters to all rollout engines before generating new trajectories.

Data movement from rollout engines to trainers carries token trajectories and multimodal inputs. Packing, Ray transport, and TransferQueue optimizations on that forward path appear in [RL Data Packing, Ray Transport, and Multimodal Pipelines](/post/rl-data-packing-ray-transport-and-multimodal-pipeline). Weight synchronization runs in the opposite direction, from trainers back to rollout engines. Each update moves hundreds of gigabytes to over a terabyte across asymmetric parallelism layouts and distinct tensor memory formats.

## 1. Scale of Weight Synchronization and the Two-Layer Model

### 1.1 Terabyte Bandwidth Estimates and Topology Asymmetry

The byte volume of one full weight update depends on parameter count $N_{\text{param}}$ and per-parameter byte width $b_{\text{dtype}}$:

$$
V_{\text{sync}} = N_{\text{param}} \times b_{\text{dtype}}
$$

Total end-to-end sync time combines format conversion $T_{\text{conv}}$, actual link transfer $V_{\text{eff}} / B_{\text{eff}}$, and control or memory switching overhead $T_{\text{ctrl/mem}}$. With double-buffered streaming overlap, total wall time approximates:

$$
T_{\text{total}} \approx \max\!\left(T_{\text{conv}},\; \frac{V_{\text{eff}}}{B_{\text{eff}}}\right) + T_{\text{ctrl/mem}}
$$

Here $V_{\text{eff}}$ is the actual wire payload after quantization, shard filtering, or delta encoding. $B_{\text{eff}}$ is effective interconnect bandwidth, while $T_{\text{ctrl/mem}}$ covers metadata handshakes, VMM sleep/wake transitions, KV Cache flushes, and inference-side kernel repacks. The table below lists pure single-source network lower bounds at $85\%$ link efficiency ($V_{\text{eff}} = V_{\text{sync}}$):

| Model Scale and Precision | Sync Volume $V_{\text{sync}}$ | Single 100 Gb/s NIC ($\approx 10.6\text{ GB/s}$) | Single 400 Gb/s NIC ($\approx 42.5\text{ GB/s}$) | 8×400 Gb/s Multi-Rail ($\approx 340\text{ GB/s}$) |
| :--- | :---: | :---: | :---: | :---: |
| 70B Dense (BF16, earlier baseline) | $\approx 140\text{ GB}$ | $13.2\text{ s}$ | $3.29\text{ s}$ | $0.41\text{ s}$ |
| 235B MoE (BF16, e.g., Qwen3-235B) | $\approx 470\text{ GB}$ | $44.3\text{ s}$ | $11.1\text{ s}$ | $1.38\text{ s}$ |
| 671B MoE (BF16, e.g., DeepSeek-V3.1) | $\approx 1{,}342\text{ GB}$ | $126.6\text{ s}$ | $31.6\text{ s}$ | $3.95\text{ s}$ |
| 1T MoE (FP8, e.g., Kimi-K2) | $\approx 1{,}000\text{ GB}$ | $94.3\text{ s}$ | $23.5\text{ s}$ | $2.94\text{ s}$ |
| 1.6T MoE (BF16, DeepSeek-V4-Pro) | $\approx 3{,}200\text{ GB}$ | $301.9\text{ s}$ | $75.3\text{ s}$ | $9.41\text{ s}$ |
| 2.74T MoE (BF16, MiniMax-M4) | $\approx 5{,}480\text{ GB}$ | $517.0\text{ s}$ | $128.9\text{ s}$ | $16.1\text{ s}$ |
| 2.74T MoE (FP4/FP8 QAT, MiniMax-M4) | $\approx 1{,}550\text{ GB}$ | $146.2\text{ s}$ | $36.5\text{ s}$ | $4.56\text{ s}$ |
| 2.8T MoE (BF16, Kimi K3.1 Pro) | $\approx 5{,}600\text{ GB}$ | $528.3\text{ s}$ | $131.8\text{ s}$ | $16.5\text{ s}$ |
| 2.8T MoE (MXFP4, Kimi K3.1 Pro) | $\approx 1{,}490\text{ GB}$ | $140.6\text{ s}$ | $35.1\text{ s}$ | $4.38\text{ s}$ |

Note: The figures above are theoretical transfer lower bounds derived from published parameter counts and data formats. For `MiniMax-M4` mixed FP4/FP8 QAT, the ~`1.55 TB` estimate covers 1D block-scaled FP4 across 384 routed experts plus FP8 attention, shared experts, and scales. For `Kimi K3.1 Pro` native MXFP4, one E8M0 scale byte per 32 elements yields $0.531\text{ B/param}$ ($\approx 1.49\text{ TB}$). Section 5.4 compares real measured cluster latencies.

This progression shows why 3T-class models hit a sharp weight-distribution bottleneck. On a 70B dense baseline, one 400G NIC needs only $3.29\text{ s}$. On 2.74T `MiniMax-M4` and 2.8T `Kimi K3.1 Pro`, serial BF16 egress over one 400G NIC exceeds two minutes ($128.9\text{–}131.8\text{ s}$), and even one 8×400G node takes over $16\text{ s}$. Bringing 3T updates back to single-digit seconds requires combining **multi-source sharded direct transport** with **in-sync FP4/MXFP4 quantization** ($3.5\times\text{–}3.8\times$ payload reduction).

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

Two bugs often cause silent accuracy degradation during online export. The first is local-to-global layer indexing. Under PP and VPP, `decoder.layers[idx]` is only a local slot index. Online export reads `layer.layer_number - 1` from each live layer, while offline conversion sums layer counts across prior `vpp_stage * pp_size + pp_stage` stages.

The second bug involves TP merge order for fused projections. Each Megatron TP rank concatenates local `gate` and `up` rows inside `linear_fc1`. Concatenating across TP before splitting scrambles rows across ranks, so exporters must call `chunk(2)` per TP shard first. GQA `linear_qkv` interleaves $[Q_g, K_g, V_g]$ per query group and requires a reshape to `(num_query_groups, q_per_kv + 2, head_dim, hidden_size)` before slicing. Both `word_embeddings.weight` and `output_layer.weight` must also slice trailing TP zero-padding back to `hf_config.vocab_size`.

```mermaid
%% caption: Step-by-step tensor transformation from Megatron 3D/5D shards to inference layouts and contiguous uint8 buckets
flowchart TD
    S0["Trainer Local Shards (PP / VPP / TP / EP)<br/>current_pp_stage_only=True exports local stage layers only"] --> S1["Layer Index Remap<br/>decoder.layers[idx] → layer.layer_number - 1"]
    S1 --> B1["GQA linear_qkv (QKVMapping)<br/>Local TP AllGather → view(G, q_per_kv+2, d, H)<br/>GPU de-interleave into q_proj / k_proj / v_proj"]
    S1 --> B2["SwiGLU linear_fc1 / MoE FusedGatedExpertMapping<br/>chunk(2) each TP shard first, then cat gate_proj & up_proj<br/>Unpack EP local experts to global expert_id"]
    S1 --> B3["Vocab & Direct Projections (DirectMapping)<br/>Slice word_embeddings / output_layer to vocab_size<br/>Zero-copy view / narrow for compatible tensors"]
    B1 --> B4["Contiguous Bucket Packing (FlattenedTensorBucket)<br/>tensor.flatten().view(uint8) into contiguous GPU buffer<br/>Attach (name, shape, dtype, start, end) offset table"]
    B2 --> B4
    B3 --> B4
    B4 --> B5["Hand Off to Transport Layer (CUDA IPC / Sharded P2P / NCCL / Mooncake)"]
```

The Python helpers below implement the core SwiGLU and GQA transformations:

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

### 2.2 From Community Prototype to NVIDIA Megatron-Bridge and Unified Megatron-LM

`ISEEKYAN/mbridge` proved diskless online bridging, but lacked broad PEFT, low-precision export, and newer multimodal model coverage. Between 2025 and late 2026, the bridge layer converged in two clear steps.

First, NVIDIA adopted the `mbridge` design and launched `NVIDIA-NeMo/Megatron-Bridge`. The `ISEEKYAN/mbridge` README now marks the prototype deprecated with no new model support and directs users to `Megatron-Bridge`. Under `src/megatron/bridge/models/conversion/`, NVIDIA replaced ad-hoc scripts with typed `MegatronParamMapping` classes:

- Standard parallel mappings include `DirectMapping`, `ColumnParallelMapping`, `RowParallelMapping`, `ReplicatedMapping`, and `AutoMapping`.
- Fused operator mappings include `QKVMapping`, `QKVGMapping`, `GatedMLPMapping`, `MambaInProjMapping`, and `GDNLinearMapping` for linear attention.
- Sparse MoE mappings provide `FusedExpertMapping` and `FusedGatedExpertMapping`.
- Extension modules add native PEFT/LoRA export (`peft_bridge.py`) and topology-neutral Transformer Engine FP8/MXFP8 export (`FP8ExportLayout` in `fp8_export.py`).

For RL refits, `Megatron-Bridge` separates planning from execution via `AutoBridge.get_conversion_tasks(model)`. Its `export_hf_weights()` method accepts `cpu` and `current_pp_stage_only` flags. Setting `current_pp_stage_only=True` restricts each pipeline stage to exporting only its local layers, avoiding redundant full-model gathers on every rank.

Second, in December 2026, NVIDIA archived the standalone `NVIDIA-NeMo/Megatron-Bridge` repository as read-only and merged all bridge development directly into `NVIDIA/Megatron-LM` under `megatron/bridge/` (with core conversion modules under `megatron/bridge/conversion/`). This consolidation removes cross-repository version skew between `Megatron-Core`, weight conversion, and RL integration.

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

For a 470 GB model (235B BF16) split into 512 MB buckets, $K \approx 918$. Scaling up to 2.8T `Kimi K3.1 Pro` at 1 GB buckets yields $K \approx 5{,}600$ buckets in BF16 ($\approx 5.60\text{ TB}$) or $K \approx 1{,}490$ buckets in MXFP4 ($\approx 1.49\text{ TB}$). When $t_{\text{conv}}$ and $t_{\text{xfer}}$ match in magnitude, double buffering hides nearly all conversion latency while capping transient HBM strictly at $2 \cdot B_{\text{bucket}}$.

![Five GPU conversion optimizations and double-buffered conversion-transport overlap timeline](./assets/rl-weight-sync-02-conversion-pipeline.svg)

### 3.2 Flattened Contiguous Bucket Packing

Ultra-large MoE models contain orders of magnitude more parameter tensors than dense models. A 61-layer 671B model with 256 routed experts and 3 projections per expert holds over $45{,}000$ expert tensors. On 2026 3T-class models, tensor fragmentation grows much steeper. **`MiniMax-M4`** (68 layers, 384 routed experts) exceeds $70{,}000$ expert matrices. **`Kimi K3.1 Pro`** (92 MoE layers, 896 routed experts, 3 SiTU-GLU matrices per expert) reaches $92 \times 896 \times 3 = 247{,}296$ routed expert tensors alone, nearing half a million tensors once MXFP4 scales are included. Issuing per-tensor IPC exports, Ray/ZMQ RPCs, or NCCL broadcasts at $50$–$200\,\mu\text{s}$ each spends $12$–$49\text{ s}$ on launch overhead before moving a byte, and small messages fail to saturate NVLink or RDMA.

Flattened bucket packing concatenates hundreds of tensors into one contiguous `uint8` GPU buffer paired with a compact offset table. Both SGLang's `FlattenedTensorBucket` and vLLM's `PackedIpcConsumer`/`packed_ipc_producer` apply this pattern. The sender flattens each tensor via `tensor.flatten().view(torch.uint8)` into a single byte buffer and records `(name, shape, dtype, start_idx, end_idx, numel)`. One IPC export or bulk RDMA transfer moves the entire bucket, and the receiver slices zero-copy views back by byte offset.

Repeatedly allocating and freeing multi-hundred-megabyte buckets through PyTorch's caching allocator fragments HBM. Frameworks therefore pair flattened packing with persistent buffer pools. `Slime` and `Miles` retain parameter references via `TensorBackuper`, while `NeMo-RL`'s `NIXLCheckpointEngine` pre-allocates and registers two fixed transfer buffers sized by `update_weights_bucket_memory_ratio` (default $5\%$ of GPU memory).

### 3.3 GPU-Side Fused Permutation and Direct Sharded Resharding

Older offline converters copied weights to host CPU memory to slice MoE matrices with Python loops. Online RL bridges keep QKV de-interleaving, SwiGLU splitting, and GroupedGEMM unpacking strictly on GPU and batch async collectives such as `all_gather_params_async`.

A larger bottleneck is redundant gathering and broadcasting. Under standard `AllGather + Broadcast`, every training TP/EP group reconstructs full tensors and broadcasts $100\%$ of the model to every rollout rank. On 896-expert `Kimi K3.1 Pro` or 384-expert `MiniMax-M4`, a rollout worker running `EP=64` holds only $1/64$ of the experts per layer (14 or 6 experts) and immediately drops $98.4\%$ of broadcast expert traffic (`TP=16, EP=16` still drops $93.75\%$).

To remove this wasted traffic, frameworks adopted ownership-aware Direct Sharded Resharding across three steps:

1. Local per-PP export. `Megatron-Bridge` (`current_pp_stage_only=True`) and `Slime` per-PP groups (`slime-pp_{pp_rank}`) let each PP stage serve only its own layers without cross-stage full gathers.
2. Ownership reporting and dry-run probing. Before Step 1, rollout workers report `RolloutLayout` (TP/PP/EP ranks, layer range, resident experts). vLLM `sharded_rdt_engine` and `verl sharded_p2p` pass storage-less `FakeRDTTensor` objects through `model.load_weights()`, capturing every `narrow()` and `copy_()` slice coordinate.
3. Point-to-point direct writes. Each trainer rank packs only byte ranges intersecting each target rollout rank and writes them concurrently via multi-rail one-sided RDMA (NIXL, HIXL, or Mooncake) or targeted `nccl_reshard`.

```mermaid
%% caption: Ownership-aware sharded tensor distribution (3T-class MoE sharded_p2p / sharded_rdt_engine) from dry-run planning to multi-NIC RDMA
flowchart TD
    subgraph S1["Step 1: Cold-Start Dry-Run Planning (345-567 MB Control Plane)"]
        T1["Trainer Ranks Report Local Shard Bounds<br/>(PP layers, TP slices, 384/896-expert EP IDs)"] --> M1["Intersection Route Matcher<br/>Match trainer (TP, EP) to rollout (TP', EP')"]
        R1["Rollout Ranks Report RolloutLayout<br/>Dry-run model.load_weights(FakeRDTTensor)<br/>Intercept narrow() / copy_() slice bounds"] --> M1
        M1 --> P1["Compile & Cache Static Route Plan + plan_key<br/>(src_rank, byte_slice) → (dst_rank, slot)"]
    end
    subgraph S2["Step 2+: Steady Concurrent Distribution (1.18 MB Control Plane)"]
        K1["Exchange Compact plan_key + Sync Version"] --> T2["All Trainer Ranks Pack Intersecting Slices in Parallel<br/>Skip global AllGather and Rank-0 bottleneck"]
        T2 --> N1["Multi-NIC One-Sided RDMA Direct Writes<br/>(NIXL / HIXL / Mooncake)"]
        N1 --> R2["Each Rollout Rank Receives Only Owned Experts & Slices<br/>Avoids 98.4% broadcast waste at EP64"]
    end
    P1 --> K1
```

In `verl`'s official `sharded_p2p` benchmark (B300 nodes, 400 Gb/s RoCE, GPUDirect RDMA, NIXL 1.4.1, vLLM 0.24.0, 512 MB buckets), syncing Qwen3-235B-A22B (Megatron `TP4/PP2/CP2/EP8` → vLLM `TP16/EP16`) took `21.7 s` with `nccl` and `21.1 s` with ring `nixl`, but dropped to `6.35 s` with `sharded_p2p`. On 16×H20 with aligned EP (`EP16 → TP8/DP2/EP16`), syncing the 235B BF16 model dropped to `2.42 s`, achieving `194.3 GB/s` effective model throughput.

### 3.4 Quantize-Before-Sync and Sparse Delta Compression

When trainers keep BF16 or FP32 weights while rollout engines run FP8, MXFP8, NVFP4, or INT4, moving quantization into the conversion packing stage cuts wire bytes by $2\times$ to $4\times$ and removes duplicate inference quantization work. Section 6 analyzes quantization placement trade-offs, scale layout matching, vLLM and SGLang reload hooks, and framework implementations in full detail.

Lossless sparse delta sync offers an orthogonal payload reduction (`verl` `delta_sharded`, `NeMo-RL` `vllm_zmq_sparse` / `vllm_s3_sparse`, and `MiniMax-M4` Forge V2.0 **Checkpoint Service**). Under low RL learning rates such as $10^{-6}$, many BF16 weights remain bit-identical across one step. `verl` `delta_sharded` compares each rank's local shard against a pinned-CPU snapshot using exact integer inequality, then streams only changed `(int32 index, value)` pairs for `1.3×` to `21×` speedups across 0.5B to 235B models. At 2.74T scale during multi-teacher MOPD (`arXiv:2612.11484`, see [MiniMax-M4 Post-Training and RL Design](/post/minimax-m4-rl-mopd-forge)), over 40 domain experts branch from one SFT base. Forge V2.0 stores compressed weight deltas at `1%–10%` of full 3T size, pulling them via RDMA and decompressing on-accelerator to cut 3T expert switches from over `100 s` on shared filesystems to under `10 s`.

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
2. The producer calls `torch.multiprocessing.reductions.reduce_tensor()` (wrapping `cudaIpcGetMemHandle`) or `MultiprocessingSerializer` to export an ~64-byte handle plus physical GPU UUID (`torch.cuda.get_device_properties(idx).uuid`).
3. The control plane sends only handles and offset metadata, with zero weight bytes on CPU or PCIe. `Slime` and `Miles` gather handles via local `Gloo` `dist.gather_object()` and call SGLang `update_weights_from_tensor()` over Ray RPC. `vLLM`, `NeMo-RL`, and `checkpoint-engine` send handles over local ZeroMQ sockets.
4. The inference worker matches its handle by physical GPU UUID, rewrites logical `device_id` to its local index, and calls `rebuild_cuda_tensor()` (`cudaIpcOpenMemHandle`) to map the producer HBM.
5. The inference worker slices tensor views by byte offset, copies weights into model parameter slots via `load_weights()`, closes the IPC view, and returns an ACK.

Combined with the two-stage CUDA VMM wake-up detailed in Section 4.2, the full cross-process protocol sequence runs as follows:

```mermaid
%% caption: Colocated CUDA IPC cross-process handle handoff and two-stage VMM wake-up sequence
sequenceDiagram
    participant T as Trainer Process
    participant C as Control Plane (Gloo / ZMQ / Ray)
    participant R as Rollout Engine (vLLM / SGLang)
    participant M as GPU HBM / CUDA VMM

    R->>M: sleep(level=2) unmap weights & KV physical pages (keep VA)
    Note over T,M: Trainer finishes gradient step using reclaimed HBM
    C->>R: wake_up(tags=["weights"])
    R->>M: cuMemCreate + cuMemMap weight VA (keep KV unmapped)

    loop Per uint8 staging bucket (standard allocator, expandable_segments=False)
        T->>M: Pack bucket and synchronize packing CUDA stream
        T->>C: reduce_tensor() 64B IPC handle + GPU UUID + offset table
        C->>R: Forward lightweight handle & offsets (zero weight bytes on CPU/PCIe)
        R->>M: Remap device_id by UUID → cudaIpcOpenMemHandle in-place copy_
        R-->>T: Release IPC view & return ACK (safe to reuse/free bucket)
    end

    C->>R: wake_up(tags=["kv_cache"])
    R->>M: Remap KV physical pages and replay captured CUDA Graphs
```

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

## 5. Disaggregated Transport and Comprehensive Comparison of Sync Methods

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

```mermaid
%% caption: checkpoint-engine steady-state 3-stage Broadcast pipeline versus elastic Mooncake P2P pull sequence
sequenceDiagram
    participant PS0 as Source PS (Pinned Host RAM)
    participant Ctrl as Control Plane (ZMQ / Metadata)
    participant Peer as Existing PS + Rollout (GPU / P2PStore)
    participant New as New Rollout (P2P Joiner)

    alt Broadcast Mode (ranks=None, steady cluster-wide refresh)
        Ctrl->>Peer: GatherMetas + _detect_bucket_size() (up to 8 GB, serial fallback)
        loop Per bucket k overlapped (Bucket k+1 H2D || Bucket k Broadcast/Reload)
            PS0->>PS0: Stage 1 H2D: Host RAM async copy to GPU h2d_buffer
            PS0->>Peer: Stage 2 Broadcast: NCCL/HCCL into shared CUDA IPC buffer
            Ctrl->>Peer: Stage 3 Reload: ZMQ signals local vLLM/SGLang to copy TP/EP slices
        end
    else Mooncake P2P Mode (ranks=[new], elastic scale-out / recovery)
        New->>Ctrl: P2PHANDSHAKE registers TransferEngine & local HCA
        Ctrl->>New: _assign_receiver_ranks() returns HCA round-robin map & P2PStore MRs
        New->>Peer: batch_transfer_sync_read() one-sided RDMA READ from Host RAM
        Note over Peer,New: Active rollout GPUs stay unblocked while joiner loads and enters pool
    end
```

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

### 5.4 Pros, Cons, Failure Boundaries, and Measured Speed Comparison

Across colocated and disaggregated setups, RL weight sync spans seven distinct transport designs. Each design trades throughput, memory overhead, and fault elasticity differently.

**Colocated CUDA IPC with VMM switching** skips host RAM and NICs, copying over $3.35$–$8\text{ TB/s}$ HBM bandwidth for high GPU efficiency on small clusters. However, training and rollout must time-share sequentially, single-GPU HBM peaks during weight wake-up, and `cudaIpcGetMemHandle` cannot export VMM memory directly.

**Single-source or per-PP NCCL Broadcast** is simple to deploy and uses tree collective bandwidth without extra RDMA daemons. Yet rank-0 NIC egress caps throughput, high TP/EP rollout workers drop redundant slices, and any node loss breaks the static communicator.

**Direct Sharded P2P and NCCL Resharding** (`verl sharded_p2p`, `delta_sharded`, and `NeMo-RL nccl_reshard`) achieve the highest steady throughput and lowest steady HBM by writing exact TP/EP slices from all trainer ranks (`verl` saves `0.83–8.60 GB` steady HBM over `naive` IPC). The cost is Step-1 dry-run compilation (`74–352 s` on Megatron before dropping to seconds on Step 2+), and `NeMo-RL nccl_reshard` requires Megatron, inference `ETP=1`, and no `VPP > 1`.

**`checkpoint-engine` Broadcast** keeps latency nearly flat from 16 to 256 GPUs and falls back to serial buckets under HBM pressure, though it needs pinned host RAM and a PS collective group. **Mooncake P2P** trades `0.5–0.7 s` on 256×H20 for strict fault isolation and zero-stall elastic scale-out, given proper local HCA binding and MR setup.

**NVIDIA NIXL and Ray Direct Transport (RDT)** provide pluggable cross-node one-sided transfers. NIXL unifies UCX, UCCL, and Mooncake (`MAX_RMA_RAILS=8`), though unsharded ring `nixl` matches NCCL (`21.1 s` on Qwen3-235B B300). RDT bypasses Ray's CPU Object Store and powers vLLM `sharded_rdt_engine` (~`7.5 s` for Kimi-K2 BF16 on 48×8×H100), but couples tightly to Ray and vLLM.

**Shared filesystem or object storage fallbacks** (`Slime` disk sync, `AReaL` disk path, `NeMo-RL vllm_s3_sparse`) need zero RDMA fabric and survive cross-zone restarts. Full checkpoints run at minute scale due to storage IOPS, so this path serves mainly as a fallback or with sparse delta compression.

| Sync Method | Core Strengths | Core Weaknesses and Limits | Extra HBM Footprint | Elasticity and Fault Isolation |
| :--- | :--- | :--- | :--- | :--- |
| Colocated CUDA IPC (+ VMM) | No network or CPU bounce, HBM copy bandwidth, high GPU efficiency | Time-shared only (no true pool overlap), strict VMM IPC allocation rules | `1–2 × bucket` + woken weight slots | Low (tied to trainer process) |
| Single-Source / Per-PP NCCL | Simple API, mature tree broadcast on fixed topologies, zero extra services | Rank-0 NIC ceiling, redundant TP/EP traffic, node loss stalls or hangs group | `1–2 × bucket` + NCCL buffers | Low (static communicator state) |
| Direct Sharded P2P / `nccl_reshard` | All trainers send in parallel, zero wasted slices, best steady speed and HBM | Heavy Step-1 dry-run planning cost, `nccl_reshard` restricts `ETP=1` and VPP | Low (no full AllGather, dual slice buffers) | High for P2P, low for `nccl_reshard` |
| `checkpoint-engine` Broadcast | 3-stage pipeline scales to 1K+ GPUs at near-constant time, auto serial fallback | Requires pinned host staging and synchronous PS collective group | Adaptive (`2–8 GB` buckets, serial fallback) | Medium (paired with P2P for scaling) |
| Mooncake P2P RDMA | One-sided RDMA bypasses remote CPU, multi-HCA striping, zero-stall scale-out | Slightly slower than Broadcast on full refresh, needs HCA affinity and MR setup | Very low (source stays in host MR) | High (isolated per-peer sessions) |
| NIXL / Ray Direct Transport | NIXL unifies multi-rail backends, RDT `FakeRDTTensor` pull syncs 1T fast | NIXL requires UCX tuning, RDT couples tightly to Ray and vLLM internals | `2 × bucket` (NIXL default `5%` HBM/bucket) | High (no global static group) |
| Shared Disk / Object Store (S3) | Zero RDMA requirement, fully decoupled across networks, durable checkpoints | Minute-scale full updates and high IOPS pressure unless paired with sparse deltas | Very low (streaming host write) | Very high (fully asynchronous) |

Because published benchmarks vary in model size, precision, GPU type, and network fabric, raw seconds must always be read alongside exact hardware conditions:

| Method and Source | Model and Wire Precision | Hardware and Interconnect | Train → Rollout Parallelism | Measured Time | Effective Model Throughput |
| :--- | :--- | :--- | :--- | :---: | :---: |
| `verl` `naive` IPC / `vllm_ipc` | Qwen3-235B-A22B (BF16, 470.2 GB) | 2×8 H20-96GB, NVLink + 8×200G RoCEv2 | VeOmni `SP2/EP8` → vLLM `TP8/DP2/EP16` | `10.02 s` / `9.03 s` | `46.9` / `52.1 GB/s` |
| `verl` `sharded_p2p` (colocated aligned EP) | Qwen3-235B-A22B (BF16, 470.2 GB) | 2×8 H20-96GB, NVLink + 8×200G RoCEv2, NIXL 1.5.2 | VeOmni `EP16` → vLLM `TP8/DP2/EP16` | **`2.42 s`** (send `1.68 s`) | **`194.3 GB/s`** |
| `verl` `nccl` / `nixl` (ring) | Qwen3-235B-A22B (BF16, 470.2 GB) | B300 nodes, 400 Gb/s RoCE, NIXL 1.4.1, 512 MB | Megatron `TP4/PP2/CP2/EP8` → vLLM `TP16/EP16` | `21.7 s` / `21.1 s` | `21.7` / `22.3 GB/s` |
| `verl` `sharded_p2p` (disaggregated) | Qwen3-235B-A22B (BF16, 470.2 GB) | B300 nodes, 400 Gb/s RoCE, NIXL 1.4.1, 512 MB | Megatron `TP4/PP2/CP2/EP8` → vLLM `TP16/EP16` | **`6.35 s`** | **`74.0 GB/s`** |
| `verl` `sharded_p2p` (552B scale) | DeepSeek-V4.1-Flash (552B BF16, 1,104.1 GB) | 64× Ascend 950DT (4×16), HIXL, `2.02 TiB` wire | VeOmni `CP2/EP16` → `TP1/DP64/EP64` | **`24.66–25.05 s`** | **`86.7–88.0 GB/s`** (aggregate) |
| `checkpoint-engine` Broadcast / P2P | Qwen3-235B-A22B (BF16, 470.2 GB) | 8×H800, TP8 (`~2.67 GiB` buckets) | Single-node PS → vLLM `TP8` | `6.22 s` / `7.10 s` | `75.6` / `66.2 GB/s` |
| `checkpoint-engine` Broadcast / P2P | DeepSeek-V3.1 (671B FP8, $\approx 671\text{ GB}$) | 256×H20 (16×TP16, `8.00 GiB` buckets) | Distributed PS → 16× vLLM `TP16` | `11.33 s` / `11.81 s` | `59.2` / `56.8 GB/s` |
| `checkpoint-engine` Broadcast / P2P | Kimi-K2 (1T FP8, $\approx 1{,}000\text{ GB}$) | 256×H20 (16×TP16, `8.00 GiB` buckets) | Distributed PS → 16× vLLM `TP16` | `16.04 s` / `16.75 s` | `62.3` / `59.7 GB/s` |
| `vLLM` `sharded_rdt_engine` (RDT) | Kimi-K2 (1T BF16, $\approx 2{,}000\text{ GB}$) | 48×8 H100 (32 trainer → 16 inference nodes) | Distributed trainer → 16-node vLLM | **`~7.5 s`** | **`~267 GB/s`** |

Note: Effective model throughput divides single-model byte size by measured wall time (except DeepSeek-V4.1-Flash, which uses `verl`'s reported `2.02 TiB` aggregate fan-out payload). Same-hardware pairs isolate architectural impact best: on identical B300 400G RoCE hardware, `sharded_p2p` cuts Qwen3-235B latency from `21.7 s` to `6.35 s` (`3.4×`). On identical 256×H20 clusters, Mooncake P2P trails Broadcast by under `0.8 s` while unlocking non-blocking elastic scale-out.

![Verified RL weight synchronization latencies across models and transports grouped by hardware and precision](./assets/rl-weight-sync-07-sync-methods-speed-matrix.svg)

### 5.5 In-Flight Weight Advancement and Version Coordination in Async RL

In asynchronous RL, rollout servers are actively decoding long sequences when trainers emit new weights. Full scheduling, staleness control, and Bypass Mode derivations appear in [Async RL Architecture Comparison: verl, AReaL, ROLL, NeMo-RL, and Miles](/post/async-rl-architecture-evolution-verl-areal-roll-nemo-miles). At the transport interface, engines coordinate in-flight requests using three strategies.

The first strategy is Drain-Before-Sync. Inference workers stop accepting new prompts and wait until all active requests finish before loading new weights. Every trajectory comes from one exact policy version with no prefix recomputation, but a single slow sequence delays the entire update.

The second strategy is Pause or Abort, Flush, and Resume. The controller pauses or aborts unfinished requests, keeps generated tokens and per-token `rollout_log_probs`, flushes stale KV Cache, and loads version $v_{k+1}$. Upon resume, the engine runs one prefill pass over the saved prefix under $v_{k+1}$ and resumes decoding. `verl colocate_async`, `Slime`, and `AReaL` use this strategy for long-tail reasoning tasks.

The third strategy is Version-Tagged Rolling Pull. Using Mooncake P2P or NIXL node isolation, rollout replicas pull new weights in rolling waves without a cluster-wide pause. Each sample records the `weight_version` per generated segment (as in `Slime` `Sample.weight_versions`), so trainers compute staleness and apply importance sampling correction or drop stale trajectories.

```mermaid
%% caption: Three in-flight weight update coordination sequences in async RL
sequenceDiagram
    participant Tr as Trainer
    participant Ctl as Rollout Controller
    participant R1 as Rollout Replica A (In-Flight)
    participant R2 as Rollout Replica B (Rolling)

    alt Strategy 1: Drain-Before-Sync
        Ctl->>R1: Stop new prompts and wait for all active requests to finish
        R1-->>Ctl: All trajectories complete (pure v_k, slow tail stalls sync)
        Tr->>R1: flush_cache → load new weights v_k+1
    else Strategy 2: Pause/Abort + Flush + Resume
        Ctl->>R1: Immediate pause/abort, keep prefix tokens & rollout_log_probs
        Tr->>R1: flush_cache → load v_k+1 (eliminates tail stall)
        R1->>R1: Prefill saved prefix to rebuild KV → resume decode under v_k+1
    else Strategy 3: Version-Tagged Rolling Pull
        Note over R1: Replica A keeps serving active requests under v_k
        R2->>Tr: Replica B pulls v_k+1 independently via Mooncake P2P / NIXL
        R1-->>Tr: Report per-segment weight_versions for staleness & IS correction
    end
```

## 6. Online Quantization During Weight Synchronization (In-Sync Quantization)

Large RL clusters typically train with BF16 weights and FP32 master copies to stabilize optimizer updates. Rollout clusters prefer FP8 (E4M3 `128×128` block-wise, per-tensor, or per-channel), MXFP8 (32-element microscaling), NVFP4 (16-element FP8 local scales plus global scale), or W8A8/INT4 to increase decode throughput and free KV Cache HBM. Where quantization runs inside the sync pipeline directly determines wire volume, peak HBM, and train-inference numerical drift.

### 6.1 Three Architectural Paths and Systems Trade-Offs

Open-source RL stacks implement in-sync quantization along three distinct paths.

#### Path 1: Quantize-Before-Sync (Sender-Side)

After bridge conversion splits target weights on GPU, the trainer quantizes weights right before packing. Each quantized weight and its paired scale (`128×128` `weight_scale_inv`, MXFP8 `uint8` E8M0 scales, or NVFP4 packed weights and dual scales) travel together in the same bucket.

Sender-side quantization shrinks wire bytes by $2\times$ to $4\times$. A 1T MoE payload drops from ~`2 TB` to ~`1 TB`, 2.8T `Kimi K3.1 Pro` drops from `5.60 TB` BF16 to `1.49 TB` MXFP4, and 2.74T `MiniMax-M4` drops from `5.48 TB` to ~`1.55 TB` mixed FP4/FP8. The cluster quantizes each parameter once instead of across $R$ rollout replicas, and rollout workers avoid temporary BF16 staging spikes. The cost is trainer GPU compute and tight coupling to inference kernel layouts such as Blackwell DeepGEMM `ue8m0` scale transforms.

#### Path 2: Quantize-On-Load (Receiver-Side)

The trainer exports and transmits plain BF16 tensors. Each inference worker receives the BF16 stream and quantizes weights inside `load_weights` or native `reload_weights` before storing them in quantized slots.

Receiver-side quantization keeps training and transport format-agnostic. Trainers never track inference kernel scale rules across FP8, MXFP8, or NVFP4. However, the cluster pays full $2\times$ BF16 network bandwidth, duplicates quantization compute on every replica, and incurs higher receiver HBM spikes while holding both incoming BF16 buffers and quantized storage.

#### Path 3: Native FP8/MXFP8 Training Passthrough

When training itself runs in FP8 or MXFP8 (see [TorchTitan Low-Precision Training: FP8, MXFP8, and NVFP4](/post/torchtitan-low-precision-fp8-mxfp8-nvfp4)), sending training-side low-precision weights directly avoids re-quantization.

In practice, low-precision training does not always pass through for free due to two mismatches:

1. Persistent parameters stay in BF16. Both `verl` MXFP8 (`fp8_recipe: "mxfp8"`) and `NeMo-RL` `nvfp4_pertoken` disable `fp8_param` and `fp4_param` by default, so sync still quantizes from persistent BF16 weights.
2. Scaling granularity and layouts differ. Even with `fp8_param=true`, training delayed scaling, per-tensor scaling, or GEMM-swizzled scales often mismatch inference DeepGEMM (`128×128` block-wise or non-swizzled `ue8m0`), Marlin, or FlashInfer. Direct export works only when `FP8ExportLayout` checks pass, otherwise the bridge restores BF16 and re-quantizes.

![Three architectural paths for online quantization during weight sync comparing wire volume, scale layout coupling, and KL drift](./assets/rl-weight-sync-06-in-sync-quantization-paths.svg)

### 6.2 Inference Engine Reload Mechanics (vLLM and SGLang) and Consistency Limits

Hot-updating quantized weights in place runs into one major runtime constraint: cold-start `process_weights_after_loading()` rewrites physical weight shapes and memory layouts.

At startup, vLLM and SGLang quantization layers (FP8, MXFP8, NVFP4, Marlin, CUTLASS, DeepGEMM, and FlashInfer MoE) repack checkpoint tensors into kernel-specific storage. That includes `int32` packing, matrix transposes, transposed `weight_scale_inv` buffers, and bound kernel constants (`gemm1_alpha`, `gemm1_beta`). Overwriting repacked buffers directly or replacing `Parameter` objects alters virtual addresses, corrupting outputs or breaking captured CUDA Graphs.

Both engines now enforce explicit quantized reload lifecycles. The end-to-end pipeline from sender quantization and protected-layer routing to pointer-preserving inference reload follows this flow:

```mermaid
%% caption: Paired quantized weight and scale distribution with pointer-preserving inference reload lifecycle
flowchart TD
    Q0["Trainer Target Tensor Stream (Bridge-Split BF16)"] --> Q1{"Sensitive or Unaligned Layer?"}
    Q1 -- "Yes: embed_tokens / lm_head / router / norm / boundary layers" --> Q2["Skip Quantization<br/>Keep BF16 / FP32 Precision"]
    Q1 -- "No: Linear & MoE Expert Projections" --> Q3["Sender-Side GPU Online Quantization (optional sync-boundary SR for FP4)<br/>Emit paired (FP8/MXFP8/MXFP4/NVFP4 weight, weight_scale_inv / ue8m0)"]
    Q2 --> Q4["Pack into FlattenedTensorBucket (mixed-dtype uint8 + offsets)<br/>Ship via CUDA IPC / Sharded P2P / NCCL / Mooncake"]
    Q3 --> Q4
    subgraph Reload["Inference Engine Quantized Reload Session (vLLM / SGLang)"]
        R1["1. Open Reload Session<br/>vLLM: start_reload / initialize_layerwise_reload<br/>SGLang: begin_weight_update (restore writable checkpoint layout)"] --> R2["2. Pointer-Preserving In-Place Copy<br/>Slice (weight, scale) views and run in-place copy_<br/>(prefer_copy=True / _wrap_parameter_or_copy keeps CUDA Graph VAs)"]
        R2 --> R3["3. Close Session & Deferred Repack<br/>finish_reload / end_weight_update<br/>Run process_weights_after_loading() for Marlin / DeepGEMM layouts"]
    end
    Q4 --> R1
```

#### vLLM `reload_weights` Lifecycle and Pointer Stability

Quantized refits in `vLLM` execute inside a reload session (`start_reload` / `finish_reload` or `initialize_layerwise_reload` / `finalize_layerwise_reload`). The engine first restores checkpoint-format layout, copies paired `(weight, weight_scale_inv)` tensors in place, and then re-runs `process_weights_after_loading()` to rebuild Marlin, DeepGEMM, or FlashInfer layouts. To preserve CUDA Graph pointers, updates rely on in-place `copy_` (such as `_wrap_parameter_or_copy` in `checkpoint-engine`'s `patches/vllm_fp8.patch` and `replace_parameter(prefer_copy=True)` in reload-safe vLLM).

#### SGLang Weight-Update Sessions and Deferred Repack

In `SGLang`, `update_weights_from_tensor` and `update_weights_from_distributed` run inside `begin_weight_update` / `end_weight_update`. Flattened `uint8` buckets carry mixed-dtype quantized weights and `weight_scale_inv` tensors (pre-transformed to `ue8m0` on Blackwell by `Slime`, `Miles`, or `AReaL`). Layout shuffles and Marlin or MXFP8 kernel repacks defer to `end_weight_update` via `process_weights_after_loading`.

#### High-Precision Protected Layers

Every production stack excludes sensitive or unaligned modules from quantization and keeps them in BF16 or FP32. Standard exclusions cover `embed_tokens`, `lm_head`, MoE routers (`router` / `gate`), normalization layers, vision towers, MTP heads, shapes not divisible by `128×128`, and optional boundary layers (`num_first_layers_in_bf16` and `num_last_layers_in_bf16`).

#### Impact on Train-Inference Consistency

Quantized sync alters the rollout sampling distribution. In `verl`'s `FP8-RL` report (`arXiv:2601.18150`) on Qwen3-30B-A3B (H20, 100 DAPO steps), train-inference KL (`rollout_corr/k3_kl`) strictly followed `FP8 rollout-only > FP8 E2E > BF16 E2E`. FP8 E2E roughly doubled late-step KL versus BF16 (`0.00065 → 0.00131`), and adding uncalibrated FP8 KV Cache (`scales=1.0`) doubled it again to `0.00290` while cutting rollout time by another `13%`. Without token-level TIS (`C=2`), FP8 rollout-only suffers clear accuracy drops, matching the mismatch framework in [Train-Inference Consistency in RL](/post/what-is-train-inference-consistency-in-rl).

Pushing 3T-class models down to 4-bit sync (`MiniMax-M4` 1D block-scaled FP4 on 384 routed experts or `Kimi K3.1 Pro` MXFP4) introduces a **Sub-Grid Update Deadzone**. As reported in `MiniMax-M4` (`arXiv:2612.11484`), small RL learning rates produce FP32 master-weight deltas $|\Delta w|$ smaller than half an FP4 bin ($\frac{1}{2}\Delta_{\mathrm{FP4}}$). Deterministic round-to-nearest from a pre-quantized checkpoint snaps updated weights back to old 4-bit codewords and stalls rollout policy progress. Production stacks initialize from high-precision SFT master weights and apply Stochastic Rounding (SR) once at the **weight sync boundary**, keeping $\mathbb{E}[\mathrm{SR}(w+\Delta w)] = w+\Delta w$ while sharing one frozen low-bit weight across trainer forward and rollout.

### 6.3 Mainline Framework Audit for In-Sync Quantization

The table below compiles verified 2026 mainline quantization support, placement, and limits across eight repositories:

| Framework / Component | Placement | Supported Formats and Granularity | Core Source Modules and Configs | Verified Limits and Boundaries |
| :--- | :--- | :--- | :--- | :--- |
| **`NVIDIA/Megatron-LM`** (`megatron/bridge/`) | Native passthrough / bridge | TE `blockwise` FP8 (`fp32` scale), `mxfp8` (`(1, 32)` compact `uint8` scale) | `conversion/fp8_export.py` (`FP8ExportLayout`, `detect_fp8_export_layout`), `quant_bridge.py` | Interleaved GLU quantized export does not support Megatron FSDP (export logical BF16 first) |
| **`Slime` & `Miles`** | Sender-side | `Slime`: FP8 `128×128` (`ue8m0`), INT4. `Miles` adds MXFP8 and NVFP4 | `quantizer_fp8.py`, `quantizer_mxfp8.py`, `quantizer_nvfp4.py`, `quantizer_compressed_tensors.py` | `Miles` NVFP4 export rejects `fp4_param_gather`, uses `extra_high_precision_layers_megatron` for protected layers |
| **`verl`** | Sender-side (+ FP8/MXFP8 E2E) | `FP8_BLOCK` (`128×128`), `MXFP8` (32-elem), optional FP8 KV Cache | `verl/workers/qat/compressed_tensors.py`, `rollout.quantization.linear/moe`, vLLM `start_reload`/`finish_reload` | Compressed-tensors path requires Megatron + vLLM/SGLang (SGLang Hopper-only, no TRT-LLM/FSDP), MXFP8 keeps BF16 master weights |
| **`NeMo-RL`** | Dual path (receiver FP8/NVFP4, sender ModelOpt) | DeepSeek sub-channel FP8, MXFP8, `nvfp4_pertoken`, ModelOpt schemas | `init_fp8`, `nvfp4_pertoken_rollout`, `real_quant: true`, vLLM `initialize_layerwise_reload` | `nvfp4_pertoken` sends BF16 and quantizes routed experts on load, `real_quant` needs policy-first startup and rejects `nccl_reshard` |
| **`AReaL`** | Sender-side | FP8 `128×128` (Triton / Blackwell `ue8m0`), per-tensor FP8 | `areal/engine/megatron_utils/fp8/quantize.py` (adapted from `slime`), `archon/fp8.py` | Requires exact match of `weight_scale_inv`/`weight_scale` names and `scale_dtype` with inference backend |
| **`ROLL`** | Receiver-side | Dense per-tensor or `128×128` per-block FP8, MoE requires `128×128` | `roll/utils/fp8.py` (`per_block_fp8_quant`), `roll/third_party/vllm/fp8.py`, `hf_overrides.quantization_config` | Hooks `_fp8_linear_weight_loader` to quantize BF16 on load and skips post-load pass, still pays BF16 wire bandwidth |
| **`OpenRLHF`** | No built-in sync quant | Mainline transfers BF16 weights | `weight_transfer_config` (`ipc`/`nccl`) | Zero in-sync FP8/INT8 quantization modules in `openrlhf/`, relies on external vLLM loader configuration |
| **`checkpoint-engine`** | Transports pre-quantized FP8 + scale | FP8 weights + `weight_scale_inv` packed into `8 GB` buckets | `ParameterServer`, `patches/vllm_fp8.patch` (`_wrap_parameter_or_copy`, vLLM PR #24488) | Halves wire bytes for 1T Kimi-K2 and 671B DeepSeek-V3.1, older vLLM needs pointer-preserving FP8 patch |

Three distinct design patterns stand out. `Slime`/`Miles`, `verl`, `AReaL`, and `NeMo-RL` ModelOpt `real_quant` quantize at the sender to cut wire volume by $2\times$–$4\times$ and emit exact `weight_scale_inv` or `ue8m0` layouts. `ROLL` and `NeMo-RL`'s standard FP8 / `nvfp4_pertoken` quantize on load to keep trainers decoupled from inference kernels at the cost of $2\times$ BF16 bandwidth. `checkpoint-engine` operates purely as a byte-level transport middleware, shipping pre-quantized FP8 + scale buckets to finish 1T updates in 16–20 seconds.

## 7. Weight Synchronization Across Major Open-Source RL Frameworks

Combining conversion, transport, and in-sync quantization, the table below summarizes 2026 mainline implementations across six frameworks:

| Framework | Conversion Layer | Colocated Transport | Disaggregated Transport | Quantization and Key Features |
| :--- | :--- | :--- | :--- | :--- |
| `verl` | `Megatron-Bridge` (`mbridge` compat), FSDP2 DTensor | `naive` (CUDA IPC / local reshard), `sharded_p2p` | Unified `CheckpointEngine`: `nccl`, `hccl`, `nixl`, `mooncake`, `kimi_ckpt_engine`, `sharded_p2p`, `delta_sharded` | Sender `FP8_BLOCK`/`MXFP8` quant, ownership-aware `sharded_p2p` with `rank_local_bake`, lossless sparse deltas |
| `Slime` / `Miles` | `Megatron-Bridge` (`HfWeightIteratorBridge`), direct converters, `mbridge` plugins | `UpdateWeightFromTensor` (Gloo `gather_object` + `FlattenedTensorBucket` + CUDA IPC → SGLang) | `UpdateWeightFromDistributed` (per-PP NCCL + `rollout_engine_lock`), `Miles` `MooncakeTransport` (RDMA P2P) | Broadest sender quant suite (FP8 `ue8m0`, MXFP8, NVFP4, INT4), persistent `TensorBackuper`, `TorchMemorySaver` |
| `NeMo-RL` | Native `Megatron-Bridge`, Automodel | ZMQ + CUDA IPC (vLLM/TRT-LLM), Ray CUDA IPC (SGLang), MCore wake-reshard | NCCL broadcast, `nccl_reshard`, `NIXLCheckpointEngine` (multi-rail UCX), sparse delta (`vllm_zmq_sparse`, `vllm_s3_sparse`) | Single `refit_transport` selector, receiver FP8/MXFP8/`nvfp4_pertoken` plus sender ModelOpt `real_quant` |
| `AReaL` | `megatron-bridge` (recommended), `mbridge` (legacy default), FSDP | Local `weight_residency` manager and host bridges | `WeightUpdateController` + HTTP Gateway + XCCL/NCCL broadcast and disk paths | Sender FP8 `128×128` (`ue8m0`) quant, dedicated weight-update gateway, native MTP speculative head sync |
| `ROLL` | `mcore_adapter` (`ModelConverter`), FSDP2 `model_update` | `ModelUpdateGroup` + `MultiprocessingSerializer` (CUDA IPC) | Multi-group NCCL broadcast + Mooncake Store async relay (`RollArt`) | Receiver FP8 quantization, built for heterogeneous agentic clusters, multi-target cluster groups, `frequency` throttling |
| `OpenRLHF` | DeepSpeed ZeRO-3 / FSDP parameter gathering | vLLM native `weight_transfer_config: {"backend": "ipc"}` | vLLM native `weight_transfer_config: {"backend": "nccl"}` | Lightweight integration with vLLM native weight-update protocol, BF16 mainline default |

## 8. Engineering Selection Boundaries and Debugging Checklist

### 8.1 Engineering Selection Matrix by Scale, Topology, and Interconnect

Choose conversion, quantization, and transport layers jointly based on model scale, cluster topology, and network fabric:

| Scale and Deployment Regime | Interconnect and Hardware | Recommended Conversion and Quantization | Recommended Transport | Key Tuning Controls |
| :--- | :--- | :--- | :--- | :--- |
| 7B–70B Dense, colocated sync / strict on-policy | Single-node or 8–64 GPU NVLink | `Megatron-Bridge` (`current_pp_stage_only=True`) or FSDP2, sender FP8 if HBM is tight | Colocated `FlattenedTensorBucket` + CUDA IPC + `sleep(level=2)` two-stage wake-up | `256–512 MB` buckets, disable `expandable_segments` on staging bucket context |
| 70B–235B MoE, fixed disaggregated cluster | 100G–400G IB / RoCEv2 | `Megatron-Bridge` + GPU fused permutation + precompiled plan + sender `FP8_BLOCK` / `MXFP8` | `sharded_p2p` (NIXL/Mooncake), `nccl_reshard`, or `checkpoint-engine` Broadcast | Set `update_weights_bucket_memory_ratio=0.05`, enable token-level TIS for FP8 KL |
| 235B–1T MoE, elastic async 100–1K+ GPU fleet | Multi-rail 200G/400G RoCE / IB | `Megatron-Bridge` + sender FP8/NVFP4 quant + dry-run slice probe (cached plan key) | `checkpoint-engine` (Broadcast + Mooncake P2P) or `sharded_p2p` / RDT | Bind local HCAs (`MOONCAKE_DEVICE` / `NCCL_IB_HCA`), enable `MAX_RMA_RAILS` |
| 1.6T–3T+ frontier MoE (DeepSeek-V4-Pro, MiniMax-M4, Kimi K3.1 Pro) | 1K–10K+ multi-rail 400G RDMA + distributed DRAM pool | Flattened buckets (avoiding 70K–247K tensor launch wall) + native/sender FP4/MXFP4 (optional sync-boundary SR) + sparse deltas | Multi-source sharded P2P / `checkpoint-engine` dual-mode / Forge Checkpoint Service (delta hot-swap) | Cut wire bytes, tensor count, and fan-out jointly to avoid `98%` `EP64` broadcast waste |
| Heterogeneous / bandwidth-limited clusters | Standard Ethernet or shared object storage | Sparse delta encoding (`delta_sharded` / XOR) + receiver-side quant if needed | `vllm_zmq_sparse`, `vllm_s3_sparse`, or disk delta sync | Throttle sync `frequency` and enforce staleness bounds |

### 8.2 Pre-Flight Verification and Debugging Checklist

1. Verify colocated HBM headroom. Confirm that peak trainer HBM plus $2 \times B_{\text{bucket}}$ stays below device capacity and that rollout engines wake in two stages (`weights → sync → kv_cache`). If sync triggers OOM, lower `--update-weight-buffer-size` or `PS_MAX_BUCKET_SIZE_GB` before reducing training batch size.
2. Check CUDA IPC and VMM boundaries. When colocated sync raises `cudaErrorInvalidValue` or `illegal memory access`, verify that the producer staging bucket is not allocated inside `CuMemAllocator`, `TorchMemorySaver`, or `expandable_segments:True`. Next verify physical GPU UUID device remapping and confirm the producer waits for a consumer ACK before reusing the bucket.
3. Audit MoE and fused projection accuracy on Step 0. Compare exported weights against the base HF checkpoint with `max_abs_diff`. Check SwiGLU gate-up order, GQA QKV split, vocab padding truncation, and expert ID mapping using [RL Training Precision Debugging Methodology](/post/rl-training-precision-debugging-methodology).
4. Verify in-sync quantization layouts and protected layers. Match sender `weight_scale_inv` granularity (`128×128` or 32-element `ue8m0`) to inference kernels and keep `embed_tokens`, `lm_head`, MoE routers, and norms in BF16. Confirm vLLM runs `start_reload`/`finish_reload` and SGLang runs `end_weight_update` post-processing so CUDA Graph pointers stay valid.
5. Track train-inference KL drift after enabling quantized sync. Compare `rollout_corr/k3_kl` against a BF16 baseline across the first 10 steps. When enabling FP8 KV Cache, ensure attention scales do not retain dummy random values and pair with token-level TIS or importance sampling correction.
6. Isolate NCCL deadlocks and RDMA NIC affinity. If disaggregated NCCL sync hangs, check whether missing global locks allow concurrent PP groups or async steps to enter `dist.broadcast` out of order, and verify contiguous non-overlapping `rank_offset` assignments. For Mooncake or NIXL RDMA, pin each rank to the HCA sharing its local PCIe switch.
7. Separate Step-1 cold-start from steady-state latency. Step 1 includes communicator setup, RDMA Memory Region registration, and `rank_local_bake` plan compilation. If Step 2+ stays slow, verify that plan caching is active, remove unnecessary per-step `empty_cache()` calls, and check whether sender-side quantization is enabled.
8. Enforce KV Cache invalidation and version tracking. Confirm that `flush_cache` or `reset_prefix_cache` executes before every weight overwrite and that rolling async updates stamp accurate `weight_version` metadata onto every trajectory.

## References

1. NVIDIA NeMo Team. **[NVIDIA-NeMo/Megatron-Bridge & Unified Megatron-LM](https://github.com/NVIDIA/Megatron-LM)**. GitHub Repository, 2025–2026. — Official bidirectional Megatron-Core and Hugging Face bridge defining `AutoBridge`, `MegatronParamMapping`, `FP8ExportLayout`, and online RL export APIs, merged into `NVIDIA/Megatron-LM` in December 2026 after archiving the standalone bridge repository.
2. ISEEKYAN. **[MBridge: Bridge Megatron-Core to Hugging Face / Reinforcement Learning](https://github.com/ISEEKYAN/mbridge)**. GitHub Repository, 2025. — Early community diskless online bridge prototype whose architecture was adopted and expanded by `Megatron-Bridge`.
3. Ruoyu Qin, Zheming Li, Weiran He, Jialei Cui, Feng Ren, Mingxing Zhang, Yongwei Wu, Weimin Zheng, Xinran Xu. **[Mooncake: Trading More Storage for Less Computation — A KVCache-centric Architecture for Serving LLM Chatbot](https://arxiv.org/abs/2407.00079)**. USENIX FAST 2025 (Best Paper Award). — Introduces Mooncake disaggregated serving and its one-sided RDMA Transfer Engine, corresponding to `kvcache-ai/Mooncake`.
4. Kimi Team. **[Kimi K2: Open Agentic Intelligence](https://arxiv.org/abs/2507.20534)**. arXiv:2507.20534, 2025. — Details RL infrastructure and three-stage pipelined weight broadcast for the 1T-parameter Kimi-K2 MoE model, backed by `MoonshotAI/checkpoint-engine`.
5. Moonshot AI. **[Checkpoint Engine: Lightweight Middleware for In-Place LLM Weight Updates](https://github.com/MoonshotAI/checkpoint-engine)**. GitHub Repository, 2025–2026. — Implements `ParameterServer` dual-mode Broadcast and Mooncake P2P updates, CUDA IPC sharing, pointer-preserving FP8 reload patch (`patches/vllm_fp8.patch`), and multi-model cluster benchmarks.
6. verl Contributors. **[verl Checkpoint Engine, Sharded P2P, Delta Sync & Low-Precision FP8/MXFP8 Docs](https://github.com/verl-project/verl/blob/main/verl/checkpoint_engine/README.md)**. GitHub Repository, 2025–2026. — Defines unified `CheckpointEngine` backends (`sharded_p2p`, `delta_sharded`), sender-side `FP8_BLOCK`/`MXFP8` sync quantization, and 235B/552B benchmarks.
7. Zhaopeng Qiu, Shuang Yu, Jingqi Zhang, Shuai Zhang, Xue Huang, Jingyi Yang, Junjie Lai. **[FP8-RL: A Practical and Stable Low-Precision Stack for LLM Reinforcement Learning](https://arxiv.org/abs/2601.18150)**. arXiv:2601.18150, 2026. — Evaluates BF16, FP8 rollout-only, FP8 end-to-end, and FP8 KV Cache KL drift, rollout speedups, and TIS stability boundaries in RL.
8. THUDM & RadixArk. **[slime](https://github.com/THUDM/slime) & [Miles](https://github.com/radixark/miles)**. GitHub Repositories, 2025–2026. — Implement colocated Gloo + `FlattenedTensorBucket` + CUDA IPC, disaggregated per-PP NCCL, `MooncakeTransport`, and sender-side FP8 (`ue8m0`), MXFP8, NVFP4, and INT4 quantization sync.
9. NVIDIA NeMo-RL Contributors. **[NeMo-RL Weight Refit, NCCL Reshard, ModelOpt Real-Quant & Per-Token NVFP4 Rollout](https://github.com/NVIDIA-NeMo/RL/blob/main/docs/guides/refit.md)**. GitHub Repository, 2025–2026. — Documents `refit_transport` routing (CUDA IPC, NCCL, `nccl_reshard`, `NIXLCheckpointEngine`, sparse delta) plus receiver FP8/NVFP4 and sender ModelOpt `real_quant` reloads.
10. Wei Gao, Yuheng Zhao, Tianyuan Wu, Shaopan Xiong, et al. **[RollArt: Disaggregated Multi-Task Agentic RL Training at Scale](https://arxiv.org/abs/2512.22560)**. arXiv:2512.22560, 2025. — Corresponding to `alibaba/ROLL`, covering disaggregated agentic RL infrastructure, Mooncake-backed async transfer, and receiver-side FP8 rollout quantization.
11. AReaL & OpenRLHF Contributors. **[AReaL](https://github.com/areal-project/AReaL) & [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF)**. GitHub Repositories, 2025–2026. — Provide `megatron-bridge` integration, sender-side FP8 `128×128` quantization, and a dedicated weight-update gateway, plus lightweight vLLM native `weight_transfer_config` (IPC/NCCL) sync.
12. vLLM & SGLang Contributors. **[vLLM Weight Transfer, Reload-Safe Weights & CuMemAllocator](https://github.com/vllm-project/vllm)** & **[SGLang Weight Sync & FlattenedTensorBucket](https://github.com/sgl-project/sglang)**. GitHub Repositories, 2025–2026. — Implement CUDA VMM sleep/wake allocators, flattened bucket packing, `process_weights_after_loading` quantized reloads, and pull-based Ray Direct Transport sharded transfer.
13. MiniMax. **[MiniMax-M4: Scaling Model Intelligence Under Compute Constraints](https://arxiv.org/abs/2612.11484)** & **[Forge V2.0: Cluster-Scale Agentic RL Systems and Algorithms Behind MiniMax M4](https://huggingface.co/blog/MiniMaxAI/forge-v2)**. arXiv:2612.11484 / Hugging Face Blog, 2026. — Details the 2.74T / 384-expert MoE design, FP4/FP8 QAT, sync-boundary stochastic rounding for the sub-grid update deadzone, and Forge Checkpoint Service 1%–10% delta hot-switching (< 10 s for 3T experts).
14. Moonshot AI. **[Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653)** & **[Kimi-K3.1-Pro Model Card](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)**. arXiv:2607.24653 / Hugging Face, 2026. — Details the 2.8T / 104B active, 93-layer, 896-expert Stable LatentMoE architecture and native MXFP4/MXFP8 QAT format used for 3T-scale tensor packing and distribution analysis.
15. DeepSeek-AI. **[DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)**. arXiv:2606.19348, 2026. — Documents 1.6T `DeepSeek-V4-Pro` and 284B `DeepSeek-V4-Flash` parameter scales used in multi-trillion weight-sync bandwidth bounds.
