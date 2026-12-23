---
title: "TorchTitan 与 TorchAO 低精度训练：Float8、MXFP8、NVFP4 与 MoE Grouped GEMM 实现拆解"
subtitle: "从数值格式与缩放粒度演进入手，梳理稠密 3-GEMM、FSDP2 参数生命周期与 MoE 分组矩阵乘的工程设计"
date: "2026-12-23"
updated: "2026-12-23"
category: "hardware-kernel"
keywords: ["FP8", "MXFP8", "NVFP4", "TorchTitan", "FSDP2"]
summary: "低精度训练需要在缩放粒度、反向转置一致性、FSDP2 参数生命周期与 MoE 对齐约束之间做系统权衡。本文结合 TorchTitan 与 TorchAO 源码，拆解 Float8、MXFP8 与 NVFP4 的稠密及 MoE Grouped GEMM 实现路径，并整理硬件选型与稳定性排查清单。"
featured: false
---

大语言模型预训练长期以 BF16 混合精度为主流，但矩阵乘（GEMM）算力与片外带宽占用都在持续逼近硬件上限。将线性层与专家层计算推进到 8-bit 乃至 4-bit 浮点，已经成为 Hopper 与 Blackwell 集群提升训练吞吐的主要工程手段。

本文依据 `pytorch/torchtitan`（核验提交 `fc475e1f8713`，2026-12-22；以及移除旧 Float8 包装前的参考提交 `6bbfbdd5e8^`）与 `pytorch/ao`（核验提交 `3e2683f61744`，2026-12-14）源码，结合 OCP MX v1.0 与 NVIDIA NVFP4 原始规范，完整拆解低精度训练从数值格式到分布式落地的工程机制。

## 为什么需要低于 BF16 的训练精度

低精度训练的收益同时来自算力翻倍与带宽减半。以权重矩阵 $W \in \mathbb{R}^{N \times K}$ 为例（$K=4096, N=8192$，共 $33{,}554{,}432$ 个参数），不同存储精度下单个矩阵的体积直接按比特宽度线性下降：

| 存储格式 | 单参数位宽 | 单个 $4096 \times 8192$ 权重占用 | 相对 BF16 访存比例 |
| :--- | :---: | :---: | :---: |
| FP32 | 32 bit（4 B） | 128 MiB | $2.0\times$ |
| BF16 / FP16 | 16 bit（2 B） | 64 MiB | $1.0\times$ |
| FP8（E4M3 / E5M2） | 8 bit（1 B） | 32 MiB | $0.5\times$ |
| FP4（E2M1，两值打包为 1 B） | 4 bit（0.5 B） | 16 MiB | $0.25\times$ |

在算力侧，Hopper（SM90）Tensor Core 的 FP8 峰值吞吐达到 BF16 的 $2\times$；Blackwell（SM100）在原生支持微缩放 MXFP8 的同时，进一步将 FP4 峰值吞吐拉升至 FP8 的 $2\times$（即 BF16 的 $4\times$）。

但训练场景不能直接做无缩放截断，原因有两个：

1. **动态范围受限与离群值放大误差**：Transformer 激活与梯度常存在少数通道离群值（outlier）。一旦用粗粒度缩放因子统一映射，正常值会大量下溢归零，导致收敛变慢甚至 Loss 发散。
2. **优化器更新需要高精度驻留**：主权重（master weight）每步更新量往往比权重本身小 $10^{-3}$ 到 $10^{-5}$ 量级，低比特格式的尾数步长无法分辨如此细小的增量。

因此，TorchTitan 与 TorchAO 在整个低精度栈上坚持一条共享边界与设计原则：

- **参数永远高精度驻留**：模型持久参数以 FP32（或配置指定的 `precision.dtype`）存储，优化器更新、梯度归约与 Checkpoint 序列化全部在高精度完成；低精度仅作为 GEMM 计算前后的瞬态操作数。
- **职责清晰切分**：TorchTitan 负责模型配置变换、Autograd 封装、配方选择以及 FSDP2/TP/EP 分布式生命周期；TorchAO 提供底层量化、布局重排（swizzle）、随机哈达玛变换（RHT）以及 `F.scaled_mm` / `torch._scaled_grouped_mm` 算子封装。

> [!NOTE] TorchTitan 上游演进提示
> `pytorch/torchtitan` 已于 2026 年 10 月在 PR `#4961`（提交 `6bbfbdd5e8`）中移除仓库内原有的 `torchtitan/quantization/float8/` 适配层，当前主干 `torchtitan/quantization/` 聚焦 Blackwell（SM100+）原生的 **MXFP8** 与 **NVFP4**（涵盖稠密 Linear 与 MoE GroupedLinear），同时将配置期转换入口由 `*Converter` 重构为 `QuantizationTransform`（PR `#6164`）。对于 Hopper（SM90）与 Ada（SM89）集群，Standard Float8 训练依然由 `torchao.float8` 维护并提供 FSDP2 集成。下文同时覆盖三代格式，以便完整理解跨代架构权衡。

## 数值格式与缩放粒度演进：BF16、Float8、MXFP8 与 NVFP4

缩小单个元素的比特宽度后，要维持与 BF16 接近的收敛曲线，工程上只能把精度预算转移到**更细粒度的共享缩放因子（scale）**与**分布整形**上。从 BF16 到 Float8、MXFP8 再到 NVFP4，演进主线就是缩放粒度从整张张量逐步收紧到每 32 元素、每 16 元素。

![BF16、Float8、MXFP8 与 NVFP4 的比特布局、缩放粒度与反量化公式对比](./assets/lowprec-format-scaling-ladder.svg)

### Float8：E4M3/E5M2 与 Tensorwise 到 Rowwise 配方

Micikevicius 等人提出的 FP8 规范定义了两种 8-bit 浮点格式：

- **E4M3（`torch.float8_e4m3fn`）**：1 位符号、4 位指数、3 位尾数，牺牲无穷大表示以换取更高尾数精度与最大可表示值 $\pm 448$，适合前向激活与权重。
- **E5M2（`torch.float8_e5m2`）**：1 位符号、5 位指数、2 位尾数，动态范围与 FP16 对齐，早期用于梯度；但配合更细粒度缩放后，现代配方（如 `torchao.float8` 的 `rowwise` 与 DeepSeek-V3）已普遍在前后向统一使用 E4M3。

在 `torchao.float8`（以及早期 TorchTitan `Float8Linear`）中，动态量化把张量 $X$ 通过 FP32 乘子 $s$ 映射到 E4M3：

$$
s = \frac{q_{\max}}{\max(\text{amax}(X), \epsilon)}, \qquad Q = \text{cast}_{\text{e4m3}}\!\left(\text{clip}(X \cdot s, -q_{\max}, q_{\max})\right)
$$

进入硬件 GEMM 时传入倒数 $s^{-1}$ 还原量纲。围绕缩放粒度，`torchao.float8` 提供三条标准配方：

1. **`tensorwise`**：整张张量共享 1 个 FP32 scale。计算开销最低，且唯一支持在 FSDP2 All-Gather 前完成权重 FP8 转换；缺点是对单个离群值高度敏感。
2. **`rowwise`**：左操作数按行、右操作数按列各自计算 FP32 scale，并向下取整到 2 的整数次幂（`round_scales_to_power_of_2=True`）以消除缩放乘除引入的尾数舍入误差。相比 `tensorwise`，离群值被隔离在单行或单列内部。
3. **`rowwise_with_gw_hp`**：在前向（FPROP）和输入梯度（DGRAD）保持 FP8，但把数值最敏感的权重梯度（WGRAD）回退到 BF16 `torch.mm` 计算，同时 DGRAD 权重退化为 `tensorwise` 标量缩放以减少转置重排开销。

### MXFP8：OCP 1x32 微缩放与 E8M0 共享指数

在 Hopper 上，DeepSeek-V3 通过软件层面的 $1 \times 128$ 激活分块与 $128 \times 128$ 权重分块配合定期 FP32 累加，证明了细粒度块缩放的收敛优势。Blackwell（SM100）则直接在 Tensor Core 硬件指令层面原生支持 **OCP Microscaling Formats（MX）v1.0** 规范中的 **MXFP8**。

MXFP8 把元素切成长度为 $k = 32$ 的连续微块（block），块内所有元素共享 1 个 **E8M0（`torch.float8_e8m0fnu`）** 缩放因子：

- E8M0 不含符号位与尾数位，8 位全部用于无偏置指数，严格表示 2 的整数次幂 $2^{e_b - 127}$；
- 每个 32 元素微块仅增加 8 bit 元数据，摊销后的有效位宽为 $8 + 8/32 = 8.25\text{ bit/elem}$；
- 反量化过程简化为纯指数移位乘法，无需在 Tensor Core 内核中做昂贵的 FP32 尾数重缩放：

$$
x_i \approx 2^{e_b - 127} \cdot q_{i,\text{e4m3}}, \qquad b = \lfloor i / 32 \rfloor
$$

在 TorchTitan 的 `MXFP8Linear` 中，激活采用标准的 $1 \times 32$ 块缩放，而权重进一步采用 $32 \times 32$ 方块缩放（让同一方块内 32 个 $1 \times 32$ 组共享同一个 E8M0 缩放因子）。同时，E8M0 缩放因子的舍入模式在权重和激活两侧统一锁定为向上取整 **`RCEIL`**，避免硬件截断溢出。

### NVFP4：两级缩放、RHT 与随机舍入

继续压缩到 4-bit 浮点（FP4 `E2M1`，即 `torch.float4_e2m1fn_x2` 将两个 4-bit 元素打包为 1 字节）后，每个元素只有 16 个离散编码点（正负各 8 个，范围 $\pm 6.0$）。即便采用 16 元素微块，单纯用 E8M0 仍会因 2 的幂次步长过粗而损失大量有效动态范围。

NVIDIA 在 *Pretraining Large Language Models with NVFP4*（arXiv:2509.25149）与 Blackwell SM100 硬件中采用**两级缩放 + 分布整形 + 无偏舍入**组合方案：

1. **两级缩放（Two-Level Scaling）**：每 16 个元素配 1 个 **E4M3** 微块缩放因子（相比 E8M0 多出 3 位尾数，能更紧密贴合块内最大值），再对整张张量叠加 1 个 **FP32 全局缩放因子**防止 E4M3 块 scale 溢出。摊销有效位宽为 $4 + 8/16 = 4.50\text{ bit/elem}$（外加每张量 32 bit）：

$$
x_i \approx s_{\text{fp32}} \cdot s_{b,\text{e4m3}} \cdot q_{i,\text{e2m1}}, \qquad b = \lfloor i / 16 \rfloor
$$

2. **随机哈达玛变换（Random Hadamard Transform, RHT）**：在量化前用带符号向量的 $16 \times 16$ 正交哈达玛矩阵 $H_D = \frac{1}{\sqrt{16}} H_{16} \operatorname{diag}(d)$（其中 $d \in \{-1, +1\}^{16}$）对沿收缩维的 16 元素向量做正交旋转，把单个离群通道的能量均匀分摊到 16 个元素中。由于 $H_D^\top H_D = I$，只要矩阵乘左右操作数沿收缩维应用**同一个**符号向量 $d$，旋转在点积内部自动抵消：

$$
(X H_D)(W H_D)^\top = X H_D H_D^\top W^\top = X W^\top
$$

3. **反向随机舍入（Stochastic Rounding, SR）**：4-bit 网格极粗，确定性最近邻舍入（RTN）会把大量小梯度系统性地截断为零，造成梯度估计有偏。NVFP4 仅在反向传播量化输出梯度 $dY$ 时启用基于 Philox PRNG 的随机舍入，保证期望意义下无偏；前向仍使用常规舍入。

| 格式 | 元素类型 | 缩放因子与粒度 | 有效位宽 | 硬件门槛 | 主流框架入口 |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **BF16** | `bfloat16` | 无外部 scale | 16.00 b | SM80+ | PyTorch 原生 |
| **Float8** | `float8_e4m3fn` | FP32（`tensorwise` / `rowwise`） | 8.00–8.03 b | SM89 / SM90 / gfx942 | `torchao.float8`（TorchTitan 于 `#4961` 移除） |
| **MXFP8** | `float8_e4m3fn` | E8M0，激活 $1 \times 32$ / 权重 $32 \times 32$ | 8.25 b | SM100+（B200/GB200/GB300） | `torchtitan.quantization.mxfp8` |
| **NVFP4** | `float4_e2m1fn_x2` | E4M3 $1 \times 16$ + FP32 全局 | 4.50 b | SM100+（实验特性） | `torchtitan.quantization.nvfp4` |

## 稠密 Linear 的三路 GEMM 与量化轴设计

一个无偏置线性层的前向与反向共包含三次矩阵乘。记输入激活 $X \in \mathbb{R}^{M \times K}$（$M$ 为展平后的 token 数）、权重 $W \in \mathbb{R}^{N \times K}$、上游输出梯度 $dY \in \mathbb{R}^{M \times N}$：

$$
\text{FPROP: } Y = X W^\top \in \mathbb{R}^{M \times N}, \qquad
\text{DGRAD: } dX = dY \, W \in \mathbb{R}^{M \times K}, \qquad
\text{WGRAD: } dW = dY^\top X \in \mathbb{R}^{N \times K}
$$

量化缩放之所以复杂，是因为**缩放块必须沿矩阵乘的收缩维（contraction axis）排列**，才能在点积求和时把块缩放因子提取到低精度乘加指令外侧：

- **FPROP** 沿 $K$ 维收缩：$X$ 按行沿 $K$ 缩放，$W^\top$ 按列（即 $W$ 的行）沿 $K$ 缩放；
- **DGRAD** 沿 $N$ 维收缩：$dY$ 按行沿 $N$ 缩放，$W$ 按列沿 $N$ 缩放；
- **WGRAD** 沿 token 维 $M$ 收缩：$dY^\top$ 与 $X$ 都必须沿 $M$ 维（列向）缩放。

![稠密 Linear 在 FPROP、DGRAD 与 WGRAD 三路 GEMM 中的缩放轴与权重操作数复用对比](./assets/lowprec-three-gemm-flow.svg)

下表对照了四种配置在三路 GEMM 上的操作数缩放粒度与缓存策略：

| 维度 / 操作数 | Float8（`rowwise`） | Float8（`rowwise_with_gw_hp`） | MXFP8（`MXFP8Linear`） | NVFP4（`NVFP4Linear`） |
| :--- | :--- | :--- | :--- | :--- |
| **FPROP 激活 $X$** | 行向沿 $K$，`(M, 1)` | 行向沿 $K$，`(M, 1)` | $1 \times 32$ 行向（`RCEIL`） | RHT + $1 \times 16$ + 全局 FP32 |
| **FPROP 权重 $W^\top$** | 列向沿 $K$，`(1, N)` | 列向沿 $K$，`(1, N)` | **$32 \times 32$ 方块（共享 qdata）** | $1 \times 16$ + 全局 FP32（第一份） |
| **DGRAD 梯度 $dY$** | 行向沿 $N$，`(M, 1)` | 行向沿 $N$，`(M, 1)` | $1 \times 32$ 行向（`RCEIL`） | RHT + $1 \times 16$ + 全局（随机舍入） |
| **DGRAD 权重 $W$** | 列向沿 $N$，`(1, K)` | **Tensorwise 标量** | **同一份 $32 \times 32$ qdata** | $1 \times 16$ + 全局 FP32（第二份） |
| **WGRAD 梯度 $dY^\top$** | 列向沿 $M$，`(N, 1)` | 不量化（BF16 `torch.mm`） | $32 \times 1$ 列向（`RCEIL`） | RHT + $1 \times 16$ + 全局（随机舍入） |
| **WGRAD 激活 $X$** | 列向沿 $M$，反向现场量化 | 不量化（BF16） | `bf16` 反向现场量化；`mxfp8` 前向预产 | 前向预产并保存 FP4 列向 codes |
| **权重缓存份数** | 2 份独立 qdata | 2 份独立 qdata | **1 份共享 qdata** | 2 份独立 qdata + `weight_amax` |
| **为反向保存的激活** | 原始 BF16（唯一选项） | 原始 BF16 | `bf16`（默认）或 `mxfp8`（按层可选） | FP4 列向 codes + scales + amax |
| **`use_fast_accum`** | FPROP `True`；反向 `False` | 同左 | 硬件块缩放内核原生路径 | 硬件 FP4 块缩放内核原生路径 |

### 为什么只有 MXFP8 能用 32x32 方块共享一份权重 qdata

观察上表，权重 $W$ 在 FPROP 中作为 $W^\top$ 参与 $K$ 维收缩，在 DGRAD 中作为 $W$ 参与 $N$ 维收缩。

对于 Float8 的 `rowwise`（按整行或整列缩放）以及 NVFP4 的 $1 \times 16$ 块缩放，缩放分组具有强方向性——沿 $K$ 维算出的缩放因子转置后无法沿 $N$ 维对齐，因此系统必须在 FSDP Unshard 后分别量化出 FPROP 和 DGRAD **两套独立**的 `qdata` 与 `scale`。

MXFP8 权重采用了不同解法：对权重使用 **$32 \times 32$ 正方形微块**（`triton_to_mxfp8_32x32_swizzle_dim0_qdata_dim01_scale`）。因为块边长恰好等于 OCP MX 硬件要求的块长 32，这个正方形块沿 $K$ 轴切开是 32 个合法的 $1 \times 32$ 组，沿 $N$ 轴切开同样是 32 个合法的 $1 \times 32$ 组。方块在转置下保持不变，FPROP 只需对同一份 `weight_qdata_dgrad_NK` 取 `.t()` 视图，唯一需要独立保存的是两套按 Blackwell `tcgen05` 硬件布局重排好的缩放因子（`SwizzleType.SWIZZLE_32_4_4`）。

这里还有一个细节值得核对：TorchTitan 在 `mxfp8/linear.py` 中显式把激活与梯度的 `scaling_mode` 锁定为 `"rceil"`，因为底层的 $32 \times 32$ 权重量化内核硬编码了 `RCEIL`。显式对齐可以防止 TorchAO 默认舍入策略变更导致 GEMM 两侧 E8M0 舍入失步。此外，前向激活按 token 行独立量化（行内 $1 \times 32$），不跨 token 统计最大值，从而保证自回归因果掩码下不会发生未来位置信息泄露。

### 反向 WGRAD 的激活保存策略与重计算权衡

反向计算 $dW = dY^\top X$ 时需要用到前向输入 $X$。三种格式对此采取了不同策略，其中 MXFP8 暴露了最细致的配置面：

- **何时选 `bf16`（保守默认）**：如果前序算子（如 FlashAttention）已经把同一份 BF16 激活留在了 Autograd 图中供自身反向使用，此时 Linear 再把 $X$ 额外预量化一份列向 MXFP8 存下来，反而会**同时占用 BF16 与 MXFP8 两份显存**。保持 `bf16` 让 Linear 复用已有张量、等到反向再做列向量化更省显存。
- **何时选 `mxfp8`（白名单显式开启）**：当输入激活只有当前 Linear 单个消费者（无其他算子持有其 BF16 引用）时，通过 `linears_saving_inputs_for_backward_in_mxfp8` 在前向直接一次同时产出 rowwise（供 FPROP）和 colwise（供 WGRAD）操作数，丢弃 BF16 输入、只保留 8.25 bit 的列向 MXFP8，既减半激活显存又省去反向重读 BF16 量化。TorchTitan 内置策略在 Llama 3 上选中 `attention.qkv_linear.wqkv` 与 `feed_forward.w2`，在 DeepSeek-V3 上选中 `attention.wkv_b`、`feed_forward.w2` 与 `shared_experts.w2`。
- **与全量 Activation Checkpointing（AC）的交互**：在全量 AC 下，原始前向保存的张量会被丢弃，反向重计算时会再跑一遍前向。TorchTitan 刻意让两次执行沿用同一保存策略（避免引入重计算探测与第二套 Autograd 契约），这意味着被选中的层在原始前向也会多算一次 colwise 量化随后丢弃。
- **NVFP4 的固定约束**：`NVFP4Linear` 前向通过 `_rht_quantize_row_col` 一次性产出 rowwise 与 colwise 两份打包编码，仅保存 FP4 列向 codes 供 WGRAD 使用（当 `needs_weight=False` 时跳过保存，见提交 `668623c79d`）。其 16 元素 RHT 符号向量 `_HARDCODED_SIGN_VECTOR` 为硬编码常量，保证 RowParallel 张量并行切分收缩维时，各 TP rank 使用完全相同的旋转矩阵，点积后正交抵消而无需跨卡广播。

下面的精简代码展示了 TorchTitan `_MXFP8LinearFunction` 的核心前向与反向控制流（省略参数校验与日志）：

```python title="torchtitan/quantization/mxfp8/linear.py (core flow)"
class _MXFP8LinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x, weight, w_qdata_fprop_KN, w_scale_fprop,
        w_qdata_dgrad_NK, w_scale_dgrad, bias_N, save_format,
    ):
        x_MK, num_rows = _pad_rows(x.reshape(-1, x.shape[-1]).contiguous())
        save_mxfp8 = ctx.needs_input_grad[1] and save_format == "mxfp8"
        x_row_q, x_col_q, x_row_s, x_col_s = mxfp8_quantize_cuda(
            x_MK, rowwise=True, colwise=save_mxfp8, scaling_mode="rceil",
        )
        x_row_s = triton_mx_block_rearrange(x_row_s)
        if save_mxfp8:
            x_col_s = triton_mx_block_rearrange(x_col_s)

        out_MN = F.scaled_mm(
            x_row_q, w_qdata_fprop_KN,
            scale_a=x_row_s, scale_recipe_a=F.ScalingType.BlockWise1x32,
            scale_b=w_scale_fprop, scale_recipe_b=F.ScalingType.BlockWise1x32,
            swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
            swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
            bias=bias_N, output_dtype=torch.bfloat16,
        )
        # Under FSDP2, save the _UnshardedFSDPTensor wrapper rather than raw qdata
        saved_w = (weight,) if isinstance(weight, _UnshardedFSDPTensor) else (
            w_qdata_dgrad_NK, w_scale_dgrad,
        )
        if ctx.needs_input_grad[1] and save_format == "bf16":
            ctx.save_for_backward(x, *saved_w)
        else:
            ctx.save_for_backward(x_col_q, x_col_s, *saved_w)
        ctx.num_rows, ctx.input_shape, ctx.save_format = num_rows, x.shape, save_format
        return out_MN[:num_rows].reshape(*x.shape[:-1], -1)
```

## TorchTitan 与 TorchAO 集成：配置变换与 FSDP2 生命周期

低精度模块如果直接在模型实例化之后做 `setattr` 替换，很容易与张量并行（TP）、FSDP2 封装以及 LoRA 产生顺序冲突。TorchTitan 的做法是把量化下沉到**配置期（Config Transform）**，并利用 FSDP2 的原生扩展契约统一管理量化权重的显存生命周期。关于 TorchTitan 中 FSDP2 分片与图编译协同的完整背景，可配合阅读 [TorchTitan 中 FSDP2、DistMuon 与 FlexShard 架构拆解](/post/torchtitan-fsdp2-distmuon-flexshard) 及 [分布式训练中的计算图编译](/post/distributed-training-graph-compilation)。

![TorchTitan 与 TorchAO 的配置期转换边界及两条 FSDP2 低精度通信路径](./assets/torchtitan-torchao-fsdp2-pipeline.svg)

### Config 层 Transform 与动态 TP 子类生成

在最新主干 `torchtitan/config/transform/quantization.py` 中，量化通过继承 `QuantizationTransform` 的四个配置变换类接入：

- `MXFP8LinearTransform`：遍历模型配置树中的 `Linear.Config`（按 `fqns` 过滤，空列表代表全选），检查 SM100 能力与融合 QKV 的 `head_dim % 32 == 0`，将目标替换为量化子类 Config，并按 `linears_saving_inputs_for_backward_in_mxfp8` 绑定保存格式。
- `MXFP8GroupedLinearTransform`：将 `RoutedExperts.Config` 下的 `GroupedLinear.Config` 替换为动态 `mxfp8_rceil` 分组线性层，并调用 `swap_token_dispatcher` 切换支持 `pad_multiple=32` 的分发器。
- `NVFP4LinearTransform`：替换匹配 `fqns` 的稠密 `Linear.Config` 为 `NVFP4Linear.Config`（通常配合 `nvfp4_bf16_tail_fqns` 保留末尾约 15% Decoder 层与 LM head 为 BF16）。
- `NVFP4GroupedLinearTransform`：替换匹配的 MoE `GroupedLinear.Config`，校验 `in_features % 128 == 0` 与 `out_features % 128 == 0`，并将分发器 `pad_multiple` 设为 128 的正整数倍。

为了兼容 `ColumnParallelLinear` 与 `RowParallelLinear` 等 TP 变体，TorchTitan 在 `quantization/utils.py` 中通过 `get_quantized_linear(quantized_cls, parent_cls)` 在缓存中动态合成多重继承子类（如 `MXFP8ColumnParallelLinear`），让模块直接复用原生 TP 集合通信（BF16 All-Gather / Reduce-Scatter），仅替换本地 GEMM 实现。同时，`_require_stock_config` 强制校验配置变换顺序：量化必须在 `LoRATransform` 之前执行，防止丢失 LoRA 对原配置的冻结语义。

```python title="recipe_quantization_example.py"
from torchtitan.config.transform import (
    MXFP8GroupedLinearTransform,
    MXFP8LinearTransform,
    NVFP4LinearTransform,
    apply_transforms,
)
from torchtitan.quantization.nvfp4.utils import nvfp4_bf16_tail_fqns

# Example 1: Production Blackwell MXFP8 (dense + MoE routed experts)
mxfp8_config = apply_transforms(
    base_config,
    [
        MXFP8LinearTransform(
            fqns=["attention.wq", "attention.wo", "feed_forward"],
            linears_saving_inputs_for_backward_in_mxfp8=["feed_forward.w2"],
        ),
        MXFP8GroupedLinearTransform(recipe_name="mxfp8_rceil", pad_multiple=32),
    ],
)

# Example 2: Experimental NVFP4 keeping final 15% decoder blocks & LM head in BF16
nvfp4_fqns = nvfp4_bf16_tail_fqns(num_layers=32, bf16_tail_fraction=0.15)
nvfp4_config = apply_transforms(base_config, [NVFP4LinearTransform(fqns=nvfp4_fqns)])
```

### FSDP2 双轨集成：FP8 Pre-All-Gather 与通用 Post-All-Gather 框架

在 FSDP2 分布式训练中，参数按分片驻留在各 DP rank 上，每次计算前通过 All-Gather 聚合成完整权重。业界存在两条截然不同的低精度 FSDP2 集成路线，差异由**缩放粒度是否跨分片维耦合**决定：

1. **路径 A：`torchao.float8` 的 Pre-All-Gather FP8 通信（仅限 `tensorwise`）**
   - `torchao/float8/fsdp_utils.py` 通过 `WeightWithDynamicFloat8CastTensor` 包装本地分片。
   - 在每次 `optimizer.step()` 后，调用 `precompute_float8_dynamic_scale_for_fsdp(model)`：对全部 FP8 参数做一次打包的 `torch._foreach_norm(..., ord=inf)` 与单次跨 DP `all-reduce(max)`，预算出整张权重的单一 FP32 缩放因子。
   - 在 `fsdp_pre_all_gather` 阶段，各 rank 直接把本地分片转为 `float8_e4m3fn` 再执行 All-Gather，**把 FSDP2 权重通信量减半**（从 2 B/param 降为 1 B/param）。
   - 局限在于它强依赖单一全局标量 scale。一旦进入 `rowwise`、$32 \times 32$ 块缩放或 NVFP4 两级缩放，由于同时需要转置后的双方向操作数与特定硬件 swizzle 布局，在 All-Gather 前完成量化既难以对齐跨分片块边界，也会引入额外跨卡元数据同步。

2. **路径 B：TorchTitan `_fsdp_tensor.py` 的 Post-All-Gather 统一生命周期（MXFP8 / NVFP4）**
   - TorchTitan 设计了一套格式无关的双 Tensor Subclass 框架，利用 FSDP2 对自定义参数扩展的原生协议（`fsdp_pre_all_gather`、`fsdp_post_all_gather` 与 `fsdp_should_release_all_gather_outputs_after_post_all_gather`），无需向 FSDP2 注入任何注册代码：
     - **`S`（`_ShardedFSDPTensor` 子类）**：全训练周期持久存在的 `nn.Parameter`，持有高精度分片（默认 FP32 主权重）。优化器更新、梯度 Reduce-Scatter 与 DCP 异步 Checkpoint（通过 `__get_tensor_shard__`）都直接作用于 `S`。每种格式只需实现一个方法 `_build_operands(logical_tensor, out=None)`。
     - **`C`（`_UnshardedFSDPTensor`，通用不子类化）**：单次 Unshard 生命周期的**无高精度存储**容器，仅持有格式产出的 `operands` dataclass 字段。`__tensor_flatten__` 把 `operands` 字段暴露给 FSDP2 作为受管 inner tensors；派生视图（如 MXFP8 的 `weight_qdata_fprop_KN` 即 `.t()`）必须写成 `@property`，否则 FSDP2 会在 Reshard 时重复释放同一块存储。
   - **单次 Unshard 到 Reshard 的精确步骤**：
     1. **`fsdp_pre_all_gather`**：把 `S._tensor` 转为通信精度 BF16（`mp_policy.param_dtype`）。当参数维度不能被 DP world size 整除时，按 FSDP2 约定的 $\lceil L_{\text{shard}} / W \rceil$ 填充（padding），防止短 rank 在 All-Gather 中阻塞；若分片维非 0（如堆叠权重 `[N, F, D]` 沿 `Shard(1)` 切分，见提交 `55e1131af9`），将 `shard_dim` 编入 `metadata` 透传。
     2. **All-Gather**：以 BF16 收集全量临时张量。
     3. **`fsdp_post_all_gather`**：先按 `metadata` 恢复布局并 `narrow` 裁掉填充行（填充行绝不能进入量化器，否则会污染真实缩放块，在分组权重中甚至变成虚假专家）。首次 Unshard 时调用 `S._build_operands` 构造 `C`；之后再次 Unshard 时传入同一个 `out=C`，在 `torch.autograd._unsafe_preserve_version_counter` 保护下原地 refill inner tensors，并通过 `_validate_refilled_tensor_identity` 断言张量对象身份未变。随后 FSDP2 依据 `fsdp_should_release_all_gather_outputs_after_post_all_gather() == True` 立即释放临时 BF16 All-Gather 缓冲区。
     4. **Forward / Backward**：Autograd Function 保存的是包装对象 `C` 而非裸 `qdata` 指针（否则在 `reshard_after_forward=True` 释放并重填后会悬空）。
     5. **Reshard**：FSDP2 释放 `C` 的 inner tensors 显存，但保留 `C` 壳对象以维系 Autograd 引用。

两种 `reshard_after_forward`（RAF）策略下的显存与量化开销权衡如下：

- **`RAF=False`**：`C` 从首次 Unshard 存活到反向结束后的最终 Reshard，每个训练步仅量化权重 **1 次**，且在流水线并行（PP）下可跨 microbatch 复用，但操作数整步常驻显存。
- **`RAF=True`**：前向结束后即释放 `C` 的底层存储，反向前再执行一次 BF16 All-Gather 与原地 refill，每步量化 **2 次**，换取前向阶段更低的峰值显存。

在非 FSDP 路径（单卡、纯 TP 或某些自定义并行）下，模块检测到权重不是 `_UnshardedFSDPTensor`，则在每次前向于 `torch.no_grad()` 下现场量化存储权重，结果不跨调用缓存；在 GraphTrainer 的 SimpleFSDP 后端中，SimpleFSDP 自行重建全量张量并在其 parametrization 内直接构造 `C` 并接管梯度边。

| 格式 × 路径 | Operands Dataclass | FSDP2 受管 Inner Tensors | 权重存储特点 |
| :--- | :--- | :--- | :--- |
| **MXFP8 稠密** | `_MXFP8LinearOperands` | `weight_qdata_dgrad_NK`、`weight_scale_fprop_swizzled`、`weight_scale_dgrad_swizzled` | **3 个张量，1 份共享 qdata**，FPROP 视图为 `.t()` property |
| **NVFP4 稠密** | `_NVFP4LinearOperands` | FPROP `qdata`/`scale`、DGRAD `qdata`/`scale`、`weight_amax` | **5 个张量，2 份独立打包 FP4 qdata** |
| **Float8 稠密（历史 `#4961` 前）** | `_Float8LinearOperands` | FPROP `qdata`/`scale`、DGRAD `qdata`/`scale` | 4 个张量，2 份独立 E4M3 qdata |
| **Float8 Grouped（历史 `#4961` 前）** | `_Float8GroupedLinearOperands` | `[E, I, O]` / `[E, O, I]` qdata + 2 组按专家 scale | 4 个张量，按专家 rowwise |
| **MXFP8 / NVFP4 Grouped** | 无 FSDP operands 缓存 | — | 权重在 TorchAO grouped kernel 内动态量化 |

## MoE Grouped GEMM 的低精度实现路径

稀疏混合专家（MoE）模型的大部分 FLOPs 集中在路由专家的 `GroupedLinear` 中。与稠密 Linear 相比，MoE 的核心难点在于：**每个专家收到的 token 数是动态、不均匀的**，且必须在专家并行（EP）通信前后保持分组边界清晰。关于 FSDP2 与 EP 的 `DeviceMesh` 协同以及 MoE 路由稳定性背景，可参考 [VeOmni 中 FSDP2 与 EP 的 DeviceMesh 设计](/post/veomni-fsdp2-ep-devicemesh-design) 与 [Latent MoE 结构设计与稳定性分析](/post/latent-moe-architecture-and-stability)。

![MoE 低精度 Grouped GEMM 的路由分发、对齐填充与格式约束流程](./assets/moe-grouped-gemm-lowprec-flow.svg)

### Token 分发、组内对齐填充与分组缩放

MoE 低精度计算由四个固定阶段串联：

1. **高精度路由门控（Router Gate）**：门控线性层参数量极小但直接决定 token 路由离散拓扑，因此全程保持 BF16/FP32，绝不量化。
2. **自动替换填充型 Token 分发器**：当 `MXFP8GroupedLinearTransform` 或 `NVFP4GroupedLinearTransform` 作用于 `RoutedExperts.Config` 时，TorchTitan 自动调用 `swap_token_dispatcher()` 将普通 `AllToAllTokenDispatcher` 替换为 `TorchAOTokenDispatcher`（或保留支持填充的 `HybridEPTokenDispatcher`）。如果当前分发器不支持填充（例如未启用 EP 的本地分发路径），配置变换会直接抛出 `ValueError`。
3. **按专家组对齐填充（Per-Expert Alignment Padding）**：底层 `torch._scaled_grouped_mm` 与块量化内核要求每个专家收到的 token 组长度满足对齐倍数（Float8 为 16，MXFP8 默认为 32、若走 CuTeDSL 需 128，NVFP4 为 128）。分发器在各专家片段末尾补零对齐，并输出 `int32` 类型的累加偏移数组 `offsets_E` 标记每组边界。
4. **分组缩放 GEMM 与反填充归并**：执行 FPROP（$[R, I] \times [E, I, O]$）、DGRAD（$[R, O] \times [E, O, I]$）与 WGRAD（按 `offsets_E` 划分的组内列向收缩）三路 `torch._scaled_grouped_mm`，输出 BF16 后裁掉填充行，经 BF16 EP All-to-All 归并回原 token 位置。

在反向 WGRAD 阶段，MoE 与稠密 Linear 有一个关键区别：稠密层可以把整批 $M$ 个 token 合在一起沿列求缩放因子，但 MoE 的输入张量 `[R, I]` 是 $E$ 个专家的拼接，**不同专家的激活分布差异很大，列向缩放必须在每个专家自己的 token 组内部独立计算**（依赖 `offsets_E` 限定边界，例如 Float8 路径中的 `triton_fp8_per_group_colwise_scales_dual` 与 MXFP8 路径中的 `triton_mx_block_rearrange_2d_K_groups`）。

### Float8、MXFP8 与 NVFP4 的 Grouped 路径差异

| 维度 | Float8 Grouped（`torchao.prototype.moe_training`） | MXFP8 Grouped（`MXFP8GroupedLinear`） | NVFP4 Grouped（`NVFP4GroupedLinear`） |
| :--- | :--- | :--- | :--- |
| **Autograd 入口** | `fp8_grouped_mm`（按专家 rowwise） | `torchao` `_quantize_then_scaled_grouped_mm` | `torchao` `_to_nvfp4_rht_rs_then_scaled_grouped_mm` |
| **权重缩放粒度** | 按专家 rowwise，每 `(expert, feat)` 一个 FP32 scale | **$1 \times 32$ 动态量化（E8M0，`mxfp8_rceil`）** | $1 \times 16$ E4M3 + FP32 + RHT + 反向随机舍入 |
| **权重 FSDP 缓存** | 可缓存两份独立 qdata（早期 TorchTitan 路径） | 不缓存，每次 grouped GEMM 现场量化 | 不缓存，每次 grouped GEMM 现场量化 |
| **Token 组对齐 `pad_multiple`** | 16 | 32（CuTeDSL 需 128） | 128（且 `in_features`, `out_features % 128 == 0`） |
| **硬件门槛** | SM89 / SM90+ | SM100+（Blackwell） | SM100+（Blackwell） |

关于 MXFP8 Grouped 路径，有两个在源码中明确标注的工程细节极易踩坑：

1. **为什么 MXFP8 Grouped 权重退回了 $1 \times 32$ 而不是 $32 \times 32$**：从数学上看，$32 \times 32$ 方块对 MoE 专家权重的转置复用同样成立，但目前 TorchTitan 把 MXFP8 Grouped 整体委托给了 `torchao.prototype.moe_training`，而 TorchAO 尚未实现分组三维权重的 $32 \times 32$ 量化内核，因此当前仍每次按 $1 \times 32$ 动态量化（已在 TorchTitan 文档列为后续工作）。
2. **融合 Gate/Up 投影的跨界对齐陷阱**：SwiGLU 专家常把 gate 与 up 投影合并存为 `[E, 2, F, D]`，送入量化前零拷贝展平为 `[E, 2F, D]`。如果单侧隐层宽度 $F$ 不能被 32 整除，反向传播沿 $2F$ 维做列向块缩放时，**一个 32 元素缩放块会横跨 gate 与 up 的边界**，把两个语义独立投影的幅值混进同一个 E8M0 缩放因子中，直接引发精度劣化。因此内置模型配置必须保证 $32 \mid F$。

## 工程选型、对齐约束与数值稳定性排查

把低精度训练稳定跑在真实集群上，需要同时管好**硬件代际匹配**、**形状对齐**与**敏感层边界**。

![Hopper 与 Blackwell 硬件选型矩阵及 Transformer 敏感层高精度保留策略](./assets/lowprec-hardware-selection-matrix.svg)

### 硬件前置条件、维度对齐与性能实测参考

各格式的硬性维度对齐要求汇总如下（违背任意一项都会在 Config Transform 或前向校验阶段直接报错）：

| 格式 | 权重局部维度（TP 切分后） | 激活 / Token 对齐 | 特殊结构约束 |
| :--- | :--- | :--- | :--- |
| **Float8** | `in % 16 == 0`, `out % 16 == 0` | MoE `pad_multiple = 16` | 过小层收益为负，建议按 $(K, N)$ 阈值过滤 |
| **MXFP8** | `in % 32 == 0`, `out % 32 == 0` | 稠密自动 pad 到 32 倍数；MoE `pad_multiple = 32` | 融合 QKV 需 `head_dim % 32 == 0`；融合 gate/up 需 `F % 32 == 0`；CuTeDSL 融合核要求 128 对齐且依赖特定 `nvidia-cutlass-dsl` 版本 |
| **NVFP4** | `in % 128 == 0`, `out % 128 == 0` | 展平 token 行数 `% 128 == 0`；MoE `pad_multiple = 128` | 如 DeepSeek-V3 16B 稠密 FFN 宽度 10944（无法被 128 整除），`nvfp4_ffn_submodules` 会自动跳过并仅量化 `shared_experts` |

> [!TIP] 关于 MXFP8 的 CuTeDSL 融合量化内核
> TorchTitan 在 `mxfp8/linear.py` 注释中记录了一项真实权衡：TorchAO 的 `mxfp8_quantize_2d_{1x32,32x1}_cutedsl` 将 cast 与 scale swizzle 融为单核，在 GB200 上比拆分的 `mxfp8_quantize_cuda + triton_mx_block_rearrange` 快 `2.4–3.2x` 且比特级一致。但目前稠密路径暂未默认切换，原因有三：一是融合核强制要求 token 数为 128 的倍数（小 microbatch 会连带放大 GEMM 计算量，而拆分路径只需对 scale 填充到 128 行）；二是引入 `nvidia-cutlass-dsl` 与 `apache-tvm-ffi` 强依赖；三是 `cutlass-dsl` 版本窗口极窄（4.6.0 改动底层 builder 接口会直接破坏现有内核）。

从 TorchTitan 与 TorchAO 官方仓库公开的 Blackwell 实测数据来看，低精度训练在足够大的 GEMM 形状下收益明确（均开启 `torch.compile`）：

- **稠密模型 MXFP8**：单节点 8×B200（Llama 3 形状，`seq_len=8192`，FSDP2）上 `mxfp8_cublas` 相对 BF16 提速 **+20.0%**，`mxfp8_cublas_rceil` 提速 **+16.1%**，峰值显存基本持平；在 Crusoe 2K+ B200 规模集群上端到端最高可达 **1.28×** 提速，3000 步 C4 收敛曲线紧贴 BF16 基线。
- **MoE 模型 MXFP8**：64 节点 512 GPU GB200 集群运行 Llama 4 Scout（FSDP + EP=16，排除 `output`、`router.gate` 与较小的 `wk`/`wv`）实测吞吐从 6,169 提升至 7,401 tokens/s（**+20.3%**，微基准下单个分组 GEMM 提速 `1.4–1.8×`），3000 步收敛无损。
- **大规模混合 NVFP4 + MXFP8（实验）**：64×GB300 上运行 DeepSeek-V3 671B（EP=32，Attention 投影 `wq`/`wo` 用 MXFP8，FFN 与 61 层路由专家用 NVFP4），吞吐达到 BF16 对照组的 **1.33×**（2,935 vs 2,198 tokens/s per GPU），峰值预留显存减少 7.24 GiB；虽然达到目标验证 Loss 3.60 多用了 7.0% 步数（46 步 vs 43 步），综合端到端墙钟时间仍缩短至基线的约 **0.75×**。

### 敏感层高精度保留与 Loss 发散排查清单

无论是 Hopper Float8 还是 Blackwell MXFP8/NVFP4，以下模块都应保持在 BF16/FP32：

1. **Embedding 与 LM Head**：词表投影输出直接进入 Cross-Entropy Softmax，量化噪声会被指数放大。
2. **RMSNorm、位置编码、SDPA 与 MoE Router Gate**：计算占比低但对数值分布或路由索引高度敏感。
3. **尺寸过小的线性层**：如 GQA 中的 `attention.wk`、`attention.wv` 或小宽度辅助投影，其量化与重排开销常高于 GEMM 节省的时间。
4. **NVFP4 尾部层与退火切换**：遵循 NVIDIA NVFP4 论文（arXiv:2509.25149）及后续缩放研究，稠密模型使用 NVFP4 时建议通过 `nvfp4_bf16_tail_fqns` 将末尾约 **15%** 的 Decoder 层保留在 BF16（例如 32 层模型仅量化 0–26 层，保留 27–31 层）；若追求完全追平 BF16 终态 Loss，可在学习率衰减（LR decay）开始前从 Checkpoint 切回 BF16 完成收尾（论文附录 D 指出大部分 Loss 间隙来自前向量化，TorchTitan 当前不支持单独切回前向，因此实际通过全 BF16 续训近似）。

当低精度训练出现 Loss Spike、相对 BF16 基线持续偏移或 NaN 时，建议按以下五步由粗到细定位（系统化的分层精度排查方法亦可参考 [RL 训练精度排查方法论](/post/rl-training-precision-debugging-methodology)）：

1. **先做配方退化二分（隔离 WGRAD 与 FPROP）**：在 Float8 下切到 `rowwise_with_gw_hp` 观察偏移是否消失；在 NVFP4 下检查是否误量化了 LM head 或末尾 15% 层，并先退回 MXFP8 确认问题出在 4-bit 网格还是外围分布式逻辑。
2. **核查形状对齐与融合投影边界**：检查所有融合 QKV 的 `head_dim`、MoE 融合 gate/up 的单侧宽度 $F$ 是否满足 32（或 128）整除，确认 `fsdp_post_all_gather` 或 token dispatcher 的 padding 行已正确 `narrow` / unpad，未进入量化器或 Loss。
3. **核查缩放舍入与随机状态一致性**：确认 MXFP8 前后向与权重均统一为 `RCEIL`；确认 NVFP4 在 RowParallel TP 下各 rank 使用一致的 RHT 符号向量，且反向 Philox `_sr_seed` 正常推进而非固定死值。
4. **排查过小层与激活所有权**：开启 `torch.compile` 后用 Profiler 核对 `mxfp8_quantize_cuda` / `triton_mx_block_rearrange` 占比；如果峰值显存反增，检查 `linears_saving_inputs_for_backward_in_mxfp8` 是否误选了已被 Attention 保留的共享激活层。
5. **监控逐层梯度范数与 `amax` 尖峰**：在短步数确定性对比（固定 seed、同数据切片）中记录每层输出与 `grad_norm`，重点关注首尾几层以及 MoE 路由负载不均导致的局部 token 激增或丢弃（capacity factor 过紧会放大低精度与基线的路由分叉）。

## 参考文献

1. Paulius Micikevicius et al. **[FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433)**. arXiv:2209.05433, 2022. — 定义了深度学习训练与推理通用的 FP8 E4M3/E5M2 二进制格式与缩放范式。
2. Bita Darvish Rouhani et al. **[OCP Microscaling Formats (MX) Specification v1.0](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)**. Open Compute Project, 2023. — 定义了 32 元素微块与 E8M0 共享指数的 MXFP8/MXFP4 工业标准。
3. DeepSeek-AI. **[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)**. arXiv:2412.19437, 2024. — 展示了 Hopper 架构下 $1 \times 128$ 激活与 $128 \times 128$ 权重细粒度块缩放 FP8 训练及 DGRAD 敏感性结论。
4. TorchAO Team. **[TorchAO: PyTorch-Native Training-to-Serving Model Optimization](https://arxiv.org/abs/2507.16099)**. arXiv:2507.16099, 2025. — 系统阐述了 TorchAO 基于 Tensor Subclass 的低精度抽象、FP8 训练配方以及训练到部署的一体化路径。
5. NVIDIA. **[Pretraining Large Language Models with NVFP4](https://arxiv.org/abs/2509.25149)**. arXiv:2509.25149, 2025. — 提出了两级缩放（$1 \times 16$ E4M3 + FP32）、RHT、反向随机舍入、末尾敏感层保留及高精度切换策略。
6. OpenReview Authors. **[What Matters for NVFP4 Training? A Scaling Study of Low-Precision Pre-Training Recipes](https://openreview.net/pdf?id=jlkIyaG32w)**. OpenReview, 2026. — TorchTitan 末尾约 15% BF16 层保留策略所依据的 NVFP4 配方缩放研究。
7. PyTorch Team. **[TorchTitan Quantization Source (`pytorch/torchtitan`)](https://github.com/pytorch/torchtitan/tree/fc475e1f8713/torchtitan/quantization)**. Commit `fc475e1f8713`, 2026. — 本文核验的 `_fsdp_tensor.py`、`MXFP8Linear`、`NVFP4Linear`、`MXFP8GroupedLinear`、`NVFP4GroupedLinear` 与 `QuantizationTransform` 源码事实源。
8. PyTorch Team. **[TorchAO Source (`pytorch/ao`)](https://github.com/pytorch/ao/tree/3e2683f61744/torchao)**. Commit `3e2683f61744`, 2026. — 本文核验的 `torchao.float8`（含 `fsdp_utils.py`）、`prototype.mx_formats` 与 `prototype.moe_training` 内核源码与基准数据。
9. PyTorch Blog. **[Accelerating 2K+ Scale Pre-training up to 1.28x with TorchAO MXFP8 and TorchTitan on Crusoe B200 Cluster](https://pytorch.org/blog/accelerating-2k-scale-pre-training-up-to-1-28x-with-torchao-mxfp8-and-torchtitan-on-crusoe-b200-cluster/)**. PyTorch Blog, 2025. — 大规模 B200 集群稠密模型 MXFP8 训练吞吐与收敛实证。
10. PyTorch Blog. **[MXFP8 Training for MoEs: 1.3x Training Speedup vs BF16 for Llama 4 Scout on GB200 Cluster Using TorchAO and TorchTitan](https://pytorch.org/blog/mxfp8-training-for-moes-1-3x-training-speedup-vs-bf16-for-llama4-scout-on-gb200-cluster-using-torchao-and-torchtitan/)**. PyTorch Blog, 2026. — 大规模 GB200 集群 MoE Grouped GEMM MXFP8 训练实证。
