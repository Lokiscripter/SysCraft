---
title: "TorchTitan 与 TorchAO 低精度训练：Float8、MXFP8、NVFP4 与 MoE Grouped GEMM 实现"
subtitle: "数值格式与缩放粒度、稠密三路 GEMM、FSDP2 参数生命周期及 MoE 分组矩阵乘实现"
date: "2026-12-23"
updated: "2026-12-29"
category: "hardware-kernel"
keywords: ["FP8", "MXFP8", "NVFP4", "TorchTitan", "FSDP2"]
summary: "低精度训练需要同时处理缩放粒度、反向转置一致性、FSDP2 参数生命周期与 MoE 对齐约束。本文依据 TorchTitan 与 TorchAO 源码，说明 Float8、MXFP8 与 NVFP4 的稠密层及 MoE Grouped GEMM 实现，并列出硬件对齐要求与稳定性排查步骤。"
featured: false
---

大语言模型预训练长期以 BF16 混合精度为主，但矩阵乘（GEMM）算力与片外显存带宽都在持续逼近硬件上限。将线性层与专家层计算降到 8-bit 乃至 4-bit 浮点，已成为 Hopper 与 Blackwell 集群提升训练吞吐的主要手段。

本文依据 `pytorch/torchtitan` 源码（核验提交 `fc475e1f8713`，2026-12-22，以及移除旧 Float8 包装前的参考提交 `6bbfbdd5e8^`）与 `pytorch/ao` 源码（核验提交 `3e2683f61744`，2026-12-14），结合 OCP MX v1.0 与 NVIDIA NVFP4 原始规范，说明低精度训练从数值格式到分布式实现的完整机制。

## 为什么需要低于 BF16 的训练精度

低精度训练同时提升计算吞吐并降低访存带宽。以 $K=4096, N=8192$、共 $33{,}554{,}432$ 个参数的权重矩阵 $W \in \mathbb{R}^{N \times K}$ 为例，单个矩阵的存储体积随单参数位宽线性下降：

| 存储格式 | 单参数位宽 | 单个 $4096 \times 8192$ 权重占用 | 相对 BF16 访存比例 |
| :--- | :---: | :---: | :---: |
| FP32 | 32 bit（4 B） | 128 MiB | $2.0\times$ |
| BF16 / FP16 | 16 bit（2 B） | 64 MiB | $1.0\times$ |
| FP8（E4M3 / E5M2） | 8 bit（1 B） | 32 MiB | $0.5\times$ |
| FP4（E2M1，两值打包为 1 B） | 4 bit（0.5 B） | 16 MiB | $0.25\times$ |

在算力侧，Hopper SM90 Tensor Core 的 FP8 峰值吞吐达到 BF16 的 $2\times$。Blackwell SM100 原生支持微缩放 MXFP8，并将 FP4 峰值吞吐进一步提升至 FP8 的 $2\times$，即 BF16 的 $4\times$。

训练场景无法直接执行无缩放截断，原因有两个。

第一，低比特格式的动态范围较窄，而 Transformer 激活与梯度常包含少数离群值（outlier）通道。如果用粗粒度缩放因子映射整张张量，离群值会拉宽量程，正常数值会大量下溢归零，导致收敛变慢甚至 Loss 发散。

第二，优化器更新需要高精度主权重（master weight）。每步参数更新量往往比权重本身小 $10^{-3}$ 到 $10^{-5}$ 量级。低比特尾数步长无法分辨这类微小增量，直接累加会令更新停滞。

为了解决这两个限制，TorchTitan 与 TorchAO 共同遵循两条设计约束。

第一，持久参数始终保持高精度。模型参数以 FP32 或配置指定的 `precision.dtype` 驻留显存。优化器更新、梯度归约与 Checkpoint 序列化都在高精度完成，低精度张量只在 GEMM 计算前后短暂存在。

第二，框架与算子库分层解耦。TorchTitan 负责配置变换、Autograd 封装、配方选择以及 FSDP2/TP/EP 参数生命周期。TorchAO 负责底层量化、布局重排（swizzle）、随机哈达玛变换（RHT）以及 `F.scaled_mm` 与 `torch._scaled_grouped_mm` 算子封装。

> [!NOTE] TorchTitan 上游演进提示
> `pytorch/torchtitan` 于 2026 年 10 月在 PR `#4961`（提交 `6bbfbdd5e8`）中移除了原有的 `torchtitan/quantization/float8/` 适配层。当前主干 `torchtitan/quantization/` 聚焦 Blackwell SM100+ 原生的 **MXFP8** 与 **NVFP4**，覆盖稠密 Linear 与 MoE GroupedLinear。PR `#6164` 还将配置期转换入口由 `*Converter` 重构为 `QuantizationTransform`。对于 Hopper SM90 与 Ada SM89 集群，Standard Float8 训练仍由 `torchao.float8` 维护并提供 FSDP2 集成。下文同时涵盖三代格式，以便对照跨代权衡。

## 数值格式与缩放粒度演进：BF16、Float8、MXFP8 与 NVFP4

单元素位宽缩小后，要保持与 BF16 接近的收敛曲线，系统必须把数值预算转向**更细粒度的共享缩放因子（scale）**与**分布整形**。从 BF16 到 Float8、MXFP8 再到 NVFP4，缩放粒度从整张张量逐步收紧到每 32 元素与每 16 元素。

![BF16、Float8、MXFP8 与 NVFP4 的比特布局、缩放粒度与反量化公式对比](./assets/lowprec-format-scaling-ladder.svg)

### Float8：E4M3/E5M2 与 Tensorwise 到 Rowwise 配方

Micikevicius 等人提出的 FP8 规范定义了两种 8-bit 浮点格式。

E4M3 对应 `torch.float8_e4m3fn`，分配 1 位符号、4 位指数和 3 位尾数。它放弃无穷大编码以换取更高尾数精度与 $\pm 448$ 的有限范围，适合表示前向激活与权重。

E5M2 对应 `torch.float8_e5m2`，分配 1 位符号、5 位指数和 2 位尾数，动态范围与 FP16 一致。早期方案用 E5M2 存储梯度，但引入细粒度缩放后，`torchao.float8` 的 `rowwise` 配方与 DeepSeek-V3 均在前后向统一使用 E4M3。

在 `torchao.float8` 及早期 TorchTitan `Float8Linear` 中，动态量化借助 FP32 乘子 $s$ 将张量 $X$ 映射到 E4M3：

$$
s = \frac{q_{\max}}{\max(\text{amax}(X), \epsilon)}, \qquad Q = \text{cast}_{\text{e4m3}}\!\left(\text{clip}(X \cdot s, -q_{\max}, q_{\max})\right)
$$

算子进入硬件 GEMM 时传入倒数 $s^{-1}$ 还原量纲。按缩放粒度的不同，`torchao.float8` 提供三条标准配方。

`tensorwise` 配方让整张张量共享 1 个 FP32 scale。它的量化开销最低，也是唯一支持在 FSDP2 All-Gather 前转换 FP8 权重的配方，但对单个离群值高度敏感。

`rowwise` 配方为左操作数的每一行、右操作数的每一列分别计算 FP32 scale。它通过 `round_scales_to_power_of_2=True` 将缩放因子向下取整到 2 的整数次幂，避免缩放乘除引入尾数舍入误差。相比 `tensorwise`，它将离群值限制在单行或单列内部。

`rowwise_with_gw_hp` 配方在前向 FPROP 和输入梯度 DGRAD 保持 FP8，将数值最敏感的权重梯度 WGRAD 回退到 BF16 `torch.mm`。同时，它将 DGRAD 权重退化为 `tensorwise` 标量缩放以降低转置重排开销。

### MXFP8：OCP 1x32 微缩放与 E8M0 共享指数

在 Hopper 上，DeepSeek-V3 用软件层的 $1 \times 128$ 激活分块、$128 \times 128$ 权重分块与定期 FP32 累加，验证了细粒度块缩放的收敛效果。Blackwell SM100 则在 Tensor Core 硬件指令中原生支持 **OCP Microscaling Formats（MX）v1.0** 规范的 **MXFP8**。

MXFP8 将张量切成长度为 $k = 32$ 的连续微块，每个微块共享 1 个 **E8M0**（`torch.float8_e8m0fnu`）缩放因子：

- E8M0 不含符号位与尾数位，全部 8 位表示无偏置指数，对应精确的 2 的整数次幂 $2^{e_b - 127}$。
- 每 32 个元素增加 8 bit 元数据，摊销后的有效位宽为 $8 + 8/32 = 8.25\text{ bit/elem}$。
- 反量化简化为纯指数移位乘法，Tensor Core 内核无需执行昂贵的 FP32 尾数重缩放：

$$
x_i \approx 2^{e_b - 127} \cdot q_{i,\text{e4m3}}, \qquad b = \lfloor i / 32 \rfloor
$$

在 TorchTitan 的 `MXFP8Linear` 中，激活使用标准 $1 \times 32$ 块缩放，权重使用 $32 \times 32$ 方块缩放。同一方块内 32 个 $1 \times 32$ 组共享同一个 E8M0 缩放因子。权重与激活两侧的 E8M0 舍入模式都锁定为向上取整 **`RCEIL`**，防止硬件截断溢出。

### NVFP4：两级缩放、RHT 与随机舍入

将精度压缩到 4-bit 浮点 FP4 `E2M1` 后，`torch.float4_e2m1fn_x2` 将两个 4-bit 值打包为 1 字节。每个元素只有 16 个离散编码点，正负各 8 个，范围 $\pm 6.0$。即使缩小到 16 元素微块，单纯使用 E8M0 也会因 2 的幂次步长过粗而损失大量动态范围。

NVIDIA 在 *Pretraining Large Language Models with NVFP4*（arXiv:2509.25149）与 Blackwell SM100 硬件中联合采用以下三项机制。

#### 两级缩放

NVFP4 为每 16 个元素分配 1 个 **E4M3** 微块缩放因子。相比 E8M0，E4M3 多出 3 位尾数，能更紧密地贴合块内最大值。系统再对整张张量叠加 1 个 **FP32 全局缩放因子**，防止 E4M3 块 scale 溢出。摊销有效位宽为 $4 + 8/16 = 4.50\text{ bit/elem}$，另加每张量 32 bit：

$$
x_i \approx s_{\text{fp32}} \cdot s_{b,\text{e4m3}} \cdot q_{i,\text{e2m1}}, \qquad b = \lfloor i / 16 \rfloor
$$

#### 随机哈达玛变换（RHT）

量化前，算子沿收缩维对每 16 个元素乘以带符号向量的正交哈达玛矩阵 $H_D = \frac{1}{\sqrt{16}} H_{16} \operatorname{diag}(d)$，其中 $d \in \{-1, +1\}^{16}$。该旋转将单个离群通道的能量均匀分摊到 16 个元素中。由于 $H_D^\top H_D = I$，只要左右操作数沿收缩维使用**同一个**符号向量 $d$，旋转就会在点积中精确抵消：

$$
(X H_D)(W H_D)^\top = X H_D H_D^\top W^\top = X W^\top
$$

#### 反向随机舍入（SR）

4-bit 数值网格很粗。如果反向传播使用确定性最近邻舍入（RTN），大量小梯度会被系统性地截断为零，造成梯度有偏。NVFP4 在反向传播量化输出梯度 $dY$ 时启用基于 Philox PRNG 的随机舍入，保证期望意义下无偏，而前向仍保持常规舍入。

| 格式 | 元素类型 | 缩放因子与粒度 | 有效位宽 | 硬件门槛 | 主流框架入口 |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **BF16** | `bfloat16` | 无外部 scale | 16.00 b | SM80+ | PyTorch 原生 |
| **Float8** | `float8_e4m3fn` | FP32（`tensorwise` / `rowwise`） | 8.00–8.03 b | SM89 / SM90 / gfx942 | `torchao.float8`（TorchTitan 于 `#4961` 移除） |
| **MXFP8** | `float8_e4m3fn` | E8M0，激活 $1 \times 32$ / 权重 $32 \times 32$ | 8.25 b | SM100+（B200/GB200/GB300） | `torchtitan.quantization.mxfp8` |
| **NVFP4** | `float4_e2m1fn_x2` | E4M3 $1 \times 16$ + FP32 全局 | 4.50 b | SM100+（实验特性） | `torchtitan.quantization.nvfp4` |

## 稠密 Linear 的三路 GEMM 与量化轴设计

一个无偏置线性层的前向与反向共执行三次矩阵乘。记展平后的输入激活为 $X \in \mathbb{R}^{M \times K}$，其中 $M$ 为 token 数，权重为 $W \in \mathbb{R}^{N \times K}$，上游输出梯度为 $dY \in \mathbb{R}^{M \times N}$：

$$
\text{FPROP: } Y = X W^\top \in \mathbb{R}^{M \times N}, \qquad
\text{DGRAD: } dX = dY \, W \in \mathbb{R}^{M \times K}, \qquad
\text{WGRAD: } dW = dY^\top X \in \mathbb{R}^{N \times K}
$$

为了在点积求和时把块缩放因子提取到低精度乘加指令外侧，**缩放块必须沿每次 GEMM 的收缩维排列**：

- FPROP 沿 $K$ 维收缩：$X$ 按行沿 $K$ 缩放，$W^\top$ 按列（即 $W$ 的行）沿 $K$ 缩放。
- DGRAD 沿 $N$ 维收缩：$dY$ 按行沿 $N$ 缩放，$W$ 按列沿 $N$ 缩放。
- WGRAD 沿 token 维 $M$ 收缩：$dY^\top$ 与 $X$ 都必须沿 $M$ 维按列缩放。

![稠密 Linear 在 FPROP、DGRAD 与 WGRAD 三路 GEMM 中的缩放轴与权重操作数复用对比](./assets/lowprec-three-gemm-flow.svg)

下表对照了四种配置在三路 GEMM 上的操作数缩放粒度与缓存行为：

| 维度 / 操作数 | Float8（`rowwise`） | Float8（`rowwise_with_gw_hp`） | MXFP8（`MXFP8Linear`） | NVFP4（`NVFP4Linear`） |
| :--- | :--- | :--- | :--- | :--- |
| **FPROP 激活 $X$** | 行向沿 $K$，`(M, 1)` | 行向沿 $K$，`(M, 1)` | $1 \times 32$ 行向（`RCEIL`） | RHT + $1 \times 16$ + 全局 FP32 |
| **FPROP 权重 $W^\top$** | 列向沿 $K$，`(1, N)` | 列向沿 $K$，`(1, N)` | **$32 \times 32$ 方块（共享 qdata）** | $1 \times 16$ + 全局 FP32（第一份） |
| **DGRAD 梯度 $dY$** | 行向沿 $N$，`(M, 1)` | 行向沿 $N$，`(M, 1)` | $1 \times 32$ 行向（`RCEIL`） | RHT + $1 \times 16$ + 全局（随机舍入） |
| **DGRAD 权重 $W$** | 列向沿 $N$，`(1, K)` | **Tensorwise 标量** | **同一份 $32 \times 32$ qdata** | $1 \times 16$ + 全局 FP32（第二份） |
| **WGRAD 梯度 $dY^\top$** | 列向沿 $M$，`(N, 1)` | 不量化（BF16 `torch.mm`） | $32 \times 1$ 列向（`RCEIL`） | RHT + $1 \times 16$ + 全局（随机舍入） |
| **WGRAD 激活 $X$** | 列向沿 $M$，反向现场量化 | 不量化（BF16） | `bf16` 反向量化 / `mxfp8` 前向预产 | 前向预产并保存 FP4 列向 codes |
| **权重缓存份数** | 2 份独立 qdata | 2 份独立 qdata | **1 份共享 qdata** | 2 份独立 qdata + `weight_amax` |
| **为反向保存的激活** | 原始 BF16（唯一选项） | 原始 BF16 | `bf16`（默认）或 `mxfp8`（按层可选） | FP4 列向 codes + scales + amax |
| **`use_fast_accum`** | FPROP `True` / 反向 `False` | 同左 | 硬件块缩放内核原生路径 | 硬件 FP4 块缩放内核原生路径 |

### 为什么只有 MXFP8 能用 32x32 方块共享一份权重 qdata

权重 $W$ 参与两次方向正交的收缩：FPROP 中以 $W^\top$ 沿 $K$ 维收缩，DGRAD 中以 $W$ 沿 $N$ 维收缩。

Float8 的 `rowwise` 与 NVFP4 的 $1 \times 16$ 块缩放都具有方向性。沿 $K$ 维算出的缩放因子转置后无法对齐 $N$ 维。因此，系统在 FSDP Unshard 后必须分别为 FPROP 和 DGRAD 量化出**两套独立**的 `qdata` 与 `scale`。

MXFP8 对稠密权重改用 **$32 \times 32$ 正方形微块**，对应内核 `triton_to_mxfp8_32x32_swizzle_dim0_qdata_dim01_scale`。因为方块边长正好等于 OCP MX 硬件的 32 元素块长，该方块沿 $K$ 轴切开是 32 个合法的 $1 \times 32$ 组，沿 $N$ 轴切开也是 32 个合法的 $1 \times 32$ 组。这种划分在转置下不变。FPROP 只需直接取 `weight_qdata_dgrad_NK.t()` 视图，仅需独立保存两套按 Blackwell `tcgen05` `SwizzleType.SWIZZLE_32_4_4` 布局重排好的缩放因子。

`torchtitan/quantization/mxfp8/linear.py` 还落地了两项数值一致性细节。第一，底层 $32 \times 32$ 权重量化内核硬编码了 `RCEIL`，TorchTitan 因此在激活与梯度两侧显式锁定 `scaling_mode="rceil"`，防止 TorchAO 默认舍入变更导致 GEMM 两侧失步。第二，前向激活按 token 行独立执行行内 $1 \times 32$ 量化，不跨 token 统计最大值，从而在自回归因果掩码下杜绝未来位置信息泄露。

### 反向 WGRAD 的激活保存策略与重计算权衡

反向计算 $dW = dY^\top X$ 需要前向输入 $X$。三种格式采用各自的做法，其中 MXFP8 通过 `input_activation_format_for_backward` 暴露了最细粒度的配置项。

#### 保持 `bf16` 作为默认选项

如果前序算子如 FlashAttention 已经把同一份 BF16 激活保存在 Autograd 图中供自身反向使用，该张量就已驻留显存。此时 Linear 若额外预量化并保存一份列向 MXFP8，显存里就会**同时存在 BF16 与 MXFP8 两份副本**。保持默认 `bf16` 可以直接复用已有张量，等到反向时再现场做列向量化。

#### 按白名单开启 `mxfp8` 预保存

当某个 Linear 是输入激活的唯一消费者时，可以在 `linears_saving_inputs_for_backward_in_mxfp8` 中填入其 FQN。前向内核会一次同时产出供 FPROP 使用的 rowwise 操作数与供 WGRAD 使用的 colwise 操作数，随即释放 BF16 输入，仅保留 8.25 bit 的列向 MXFP8。这种做法既把激活显存近乎减半，也省去反向重读 BF16 量化。TorchTitan 内置配置在 Llama 3 上选中 `attention.qkv_linear.wqkv` 与 `feed_forward.w2`，在 DeepSeek-V3 上选中 `attention.wkv_b`、`feed_forward.w2` 与 `shared_experts.w2`。

#### 与全量 Activation Checkpointing（AC）的交互

在全量 AC 模式下，原始前向保存的张量会被释放，反向重计算时会再跑一遍前向。TorchTitan 让两次执行沿用同一保存配置，不引入重计算探测或第二套 Autograd 契约。因此，白名单中的层在原始前向也会算一次 colwise 量化并随后丢弃。

#### NVFP4 的固定保存策略

`NVFP4Linear` 在前向调用 `_rht_quantize_row_col` 一次性产出 rowwise 与 colwise 打包编码，只保存 FP4 列向 codes、scales 与 amax 供 WGRAD 使用。当 `needs_weight=False` 时，算子直接跳过保存，该优化合入于提交 `668623c79d`。它的 16 元素 RHT 符号向量 `_HARDCODED_SIGN_VECTOR` 为编译期常量。在 RowParallel 张量并行切分收缩维时，各 TP rank 自动使用相同的旋转矩阵，点积内正交抵消，无需跨卡广播。

下面的精简代码展示了 TorchTitan `_MXFP8LinearFunction` 的前向控制流，省略参数校验与日志：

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

如果等模型实例化之后再用 `setattr` 替换低精度模块，代码容易与张量并行（TP）、FSDP2 封装及 LoRA 产生顺序冲突。TorchTitan 将量化前移到**配置期（Config Transform）**，并借助 FSDP2 原生扩展契约管理量化权重的显存生命周期。关于 TorchTitan 中 FSDP2 分片与图编译协同的完整背景，可参考 [TorchTitan 中的 FSDP2、DistMuon 与 FlexShard](/post/torchtitan-fsdp2-distmuon-flexshard) 与 [分布式训练中的计算图编译](/post/distributed-training-graph-compilation)。

![TorchTitan 与 TorchAO 的配置期转换边界及两条 FSDP2 低精度通信路径](./assets/torchtitan-torchao-fsdp2-pipeline.svg)

### Config 层 Transform 与动态 TP 子类生成

在主干代码 `torchtitan/config/transform/quantization.py` 中，四个继承自 `QuantizationTransform` 的变换类在构建模块前改写配置树：

- `MXFP8LinearTransform` 遍历匹配 `fqns` 的 `Linear.Config`（空列表代表全选），检查 SM100 硬件与融合 QKV 的 `head_dim % 32 == 0`，替换为 `MXFP8Linear.Config` 并按白名单绑定激活保存格式。
- `MXFP8GroupedLinearTransform` 将 `RoutedExperts.Config` 下的 `GroupedLinear.Config` 替换为动态 `mxfp8_rceil` 分组线性层，并调用 `swap_token_dispatcher` 设置 `pad_multiple=32`。
- `NVFP4LinearTransform` 将匹配的稠密 `Linear.Config` 替换为 `NVFP4Linear.Config`，通常配合 `nvfp4_bf16_tail_fqns` 将末尾约 15% Decoder 层与 LM head 保留在 BF16。
- `NVFP4GroupedLinearTransform` 替换匹配的 MoE `GroupedLinear.Config`，校验 `in_features % 128 == 0` 与 `out_features % 128 == 0`，并将分发器 `pad_multiple` 设为 128 的正整数倍。

为了兼容 `ColumnParallelLinear` 与 `RowParallelLinear`，`quantization/utils.py` 中的 `get_quantized_linear(quantized_cls, parent_cls)` 在缓存中动态合成多重继承子类，如 `MXFP8ColumnParallelLinear`。这些子类直接复用原生 BF16 TP 的 All-Gather 与 Reduce-Scatter 集合通信，仅替换本地 GEMM 实现。同时，`_require_stock_config` 强制要求量化变换在 `LoRATransform` 之前运行，防止重建配置时丢失 LoRA 的参数冻结语义。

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

在 FSDP2 分布式训练中，参数按分片驻留在各个 DP rank，计算前再通过 All-Gather 聚合成完整权重。根据缩放粒度是否跨分片维耦合，业界采用两条 FSDP2 低精度集成路径。

#### 路径 A：`torchao.float8` 的 Pre-All-Gather FP8 通信（仅限 `tensorwise`）

`torchao/float8/fsdp_utils.py` 使用 `WeightWithDynamicFloat8CastTensor` 包装本地分片。每次 `optimizer.step()` 结束后，`precompute_float8_dynamic_scale_for_fsdp(model)` 对所有 FP8 参数运行一次打包的 `torch._foreach_norm(..., ord=inf)` 和单次跨 DP `all-reduce(max)`，提前算出每张权重的单一 FP32 缩放因子。

进入 `fsdp_pre_all_gather` 时，各 rank 直接把本地分片转为 `float8_e4m3fn` 再执行 All-Gather。这种做法把 FSDP2 权重通信量减半，从 2 B/param 降为 1 B/param。

该优化依赖单一全局标量 scale。对于 `rowwise`、$32 \times 32$ 块缩放或 NVFP4 两级缩放，计算同时需要双方向转置操作数与硬件 swizzle 布局。在 All-Gather 前量化难以对齐跨分片块边界，也会引入额外的跨卡元数据同步。

#### 路径 B：TorchTitan `_fsdp_tensor.py` 的 Post-All-Gather 统一生命周期

针对 MXFP8 与 NVFP4，TorchTitan 实现了格式无关的双 Tensor Subclass 架构。它直接对接 FSDP2 原生扩展钩子 `fsdp_pre_all_gather`、`fsdp_post_all_gather` 与 `fsdp_should_release_all_gather_outputs_after_post_all_gather`，不需要向 FSDP2 注入额外注册代码。

第一个子类 `S` 继承自 `_ShardedFSDPTensor`，作为全训练周期持久存在的 `nn.Parameter` 持有高精度分片，默认为 FP32 主权重。优化器更新、梯度 Reduce-Scatter 与经由 `__get_tensor_shard__` 的 DCP 异步 Checkpoint 都直接作用于 `S`。每种数值格式只需实现一个方法 `_build_operands(logical_tensor, out=None)`。

第二个类 `C` 是通用的 `_UnshardedFSDPTensor`，无需子类化。它作为单次 Unshard 生命周期的无高精度存储容器，只保存格式产出的 `operands` dataclass 字段。`__tensor_flatten__` 将这些字段暴露为 FSDP2 受管的 inner tensors。派生视图例如 MXFP8 的 `weight_qdata_fprop_KN`（返回 `.t()`）必须定义为 `@property`，防止 FSDP2 在 Reshard 时重复释放同一块显存。

单次 Unshard 到 Reshard 依次经过五个步骤：

1. `fsdp_pre_all_gather` 将 `S._tensor` 转为通信精度 BF16（`mp_policy.param_dtype`）。当分片维不能被 DP world size 整除时，钩子按 $\lceil L_{\text{shard}} / W \rceil$ 补零，防止短 rank 阻塞。若分片维非 0，例如堆叠权重 `[N, F, D]` 沿 `Shard(1)` 切分（提交 `55e1131af9`），钩子将 `shard_dim` 写入 `metadata` 透传。
2. FSDP2 以 BF16 执行 All-Gather，聚合出完整的临时权重张量。
3. `fsdp_post_all_gather` 根据 `metadata` 恢复布局并调用 `narrow` 裁掉填充行。首次 Unshard 调用 `S._build_operands` 构造 `C`，后续 Unshard 原地重填 `C` 的 inner tensors。随后 FSDP2 依据 `fsdp_should_release_all_gather_outputs_after_post_all_gather() == True` 释放临时 BF16 缓冲区。
4. Forward 与 Backward 的 Autograd Function 保存包装对象 `C`，不直接持有裸 `qdata` 指针。这样即使 `reshard_after_forward=True` 释放并重填显存，反向引用依然有效。
5. Reshard 阶段，FSDP2 释放 `C` 中 inner tensors 的显存，同时保留 `C` 壳对象以维持 Autograd 引用。

第 3 步有两项关键安全校验。第一，填充行绝不能进入量化器，否则会污染真实缩放块，在分组权重中甚至变成虚假专家。第二，后续再次 Unshard 传入 `out=C` 时，原地重填必须在 `torch.autograd._unsafe_preserve_version_counter` 保护下执行，并由 `_validate_refilled_tensor_identity` 断言张量对象身份未变。

`reshard_after_forward`（RAF）开关控制峰值显存与量化次数的权衡。设置 `RAF=False` 时，`C` 从首次 Unshard 一直存活到反向结束后的最终 Reshard，每步仅量化权重 **1 次**，在流水线并行（PP）下还可跨 microbatch 复用，代价是操作数整步常驻显存。设置 `RAF=True` 时，FSDP2 在前向结束后立即释放 `C` 的显存，反向前再做一次 BF16 All-Gather 与原地 refill，每步量化 **2 次**以换取更低的前向峰值显存。

在单卡、纯 TP 或自定义并行等非 FSDP 路径下，模块检测到权重不是 `_UnshardedFSDPTensor` 后，会在每次前向于 `torch.no_grad()` 下现场量化权重且不跨调用缓存。在 GraphTrainer 的 SimpleFSDP 后端中，SimpleFSDP 自行重建全量张量，并在 parametrization 内直接构造 `C` 和梯度边。

| 格式 × 路径 | Operands Dataclass | FSDP2 受管 Inner Tensors | 权重存储特点 |
| :--- | :--- | :--- | :--- |
| **MXFP8 稠密** | `_MXFP8LinearOperands` | `weight_qdata_dgrad_NK`、`weight_scale_fprop_swizzled`、`weight_scale_dgrad_swizzled` | **3 个张量，1 份共享 qdata**，FPROP 视图为 `.t()` property |
| **NVFP4 稠密** | `_NVFP4LinearOperands` | FPROP `qdata`/`scale`、DGRAD `qdata`/`scale`、`weight_amax` | **5 个张量，2 份独立打包 FP4 qdata** |
| **Float8 稠密（历史 `#4961` 前）** | `_Float8LinearOperands` | FPROP `qdata`/`scale`、DGRAD `qdata`/`scale` | 4 个张量，2 份独立 E4M3 qdata |
| **Float8 Grouped（历史 `#4961` 前）** | `_Float8GroupedLinearOperands` | `[E, I, O]` / `[E, O, I]` qdata + 2 组按专家 scale | 4 个张量，按专家 rowwise |
| **MXFP8 / NVFP4 Grouped** | 无 FSDP operands 缓存 | — | 权重在 TorchAO grouped kernel 内动态量化 |

## MoE Grouped GEMM 的低精度实现路径

稀疏混合专家（MoE）模型的大部分 FLOPs 集中在路由专家的 `GroupedLinear` 中。与稠密 Linear 不同，**每个专家收到的 token 数是动态且不均匀的**，低精度缩放在专家并行（EP）通信前后必须维持严格的分组边界。关于 FSDP2 与 EP 的 `DeviceMesh` 协同及 MoE 路由稳定性背景，可参考 [VeOmni 中 FSDP2 与 EP 的 DeviceMesh 设计](/post/veomni-fsdp2-ep-devicemesh-design) 与 [Latent MoE 结构设计与稳定性分析](/post/latent-moe-architecture-and-stability)。

![MoE 低精度 Grouped GEMM 的路由分发、对齐填充与格式约束流程](./assets/moe-grouped-gemm-lowprec-flow.svg)

### Token 分发、组内对齐填充与分组缩放

MoE 低精度计算依次经过四个阶段：

1. 保持 Router Gate 为 BF16 或 FP32，绝不量化。门控线性层参数量极小，却直接决定 token 的离散路由拓扑。
2. 在配置期切换支持填充的分发器。`MXFP8GroupedLinearTransform` 与 `NVFP4GroupedLinearTransform` 调用 `swap_token_dispatcher()`，将 `AllToAllTokenDispatcher` 替换为 `TorchAOTokenDispatcher`，或沿用 `HybridEPTokenDispatcher`。
3. 按专家组执行对齐补零。分发器在各专家片段末尾补零至 `pad_multiple` 倍数（Float8 为 16，MXFP8 为 32、CuTeDSL 为 128，NVFP4 为 128），并生成 `int32` 累加偏移数组 `offsets_E` 标记组边界。
4. 执行三路 `torch._scaled_grouped_mm` 并裁掉填充行。内核完成 FPROP（$[R, I] \times [E, I, O]$）、DGRAD（$[R, O] \times [E, O, I]$）与按 `offsets_E` 划分的 WGRAD，以 BF16 输出后去填充，再经 BF16 EP All-to-All 归并回原 token 位置。

第 2 步依赖已启用 EP 的填充型分发器。如果当前配置的分发器不支持填充（例如未开启 EP 的本地路径），变换会直接抛出 `ValueError`。

在反向 WGRAD 阶段，MoE 与稠密 Linear 存在明显区别。稠密层把整批 $M$ 个 token 合在一起沿列求缩放因子。MoE 的输入 `[R, I]` 拼接了 $E$ 个专家，而不同专家的激活分布差异很大。因此，**列向缩放必须在每个专家自己的 token 组内部独立计算**，由 `offsets_E` 限定边界。Float8 路径通过 `triton_fp8_per_group_colwise_scales_dual` 实现该计算，MXFP8 路径则使用 `triton_mx_block_rearrange_2d_K_groups`。

### Float8、MXFP8 与 NVFP4 的 Grouped 路径差异

| 维度 | Float8 Grouped（`torchao.prototype.moe_training`） | MXFP8 Grouped（`MXFP8GroupedLinear`） | NVFP4 Grouped（`NVFP4GroupedLinear`） |
| :--- | :--- | :--- | :--- |
| **Autograd 入口** | `fp8_grouped_mm`（按专家 rowwise） | `torchao` `_quantize_then_scaled_grouped_mm` | `torchao` `_to_nvfp4_rht_rs_then_scaled_grouped_mm` |
| **权重缩放粒度** | 按专家 rowwise，每 `(expert, feat)` 一个 FP32 scale | **$1 \times 32$ 动态量化（E8M0，`mxfp8_rceil`）** | $1 \times 16$ E4M3 + FP32 + RHT + 反向随机舍入 |
| **权重 FSDP 缓存** | 可缓存两份独立 qdata（早期 TorchTitan 路径） | 不缓存，每次 grouped GEMM 现场量化 | 不缓存，每次 grouped GEMM 现场量化 |
| **Token 组对齐 `pad_multiple`** | 16 | 32（CuTeDSL 需 128） | 128（且 `in_features`, `out_features % 128 == 0`） |
| **硬件门槛** | SM89 / SM90+ | SM100+（Blackwell） | SM100+（Blackwell） |

关于 MXFP8 Grouped 路径，源码中有两项需要重点留意的实现约束。

#### 为什么 MXFP8 Grouped 权重回退为 $1 \times 32$ 缩放

从数学上看，$32 \times 32$ 方块对 MoE 三维专家权重的转置复用同样成立。但是，TorchTitan 目前将 MXFP8 Grouped 整体委托给 `torchao.prototype.moe_training`，而 TorchAO 尚未实现分组三维权重的 $32 \times 32$ 量化内核。因此当前路径仍按 $1 \times 32$ 每次动态量化，分组方块缩放已在 TorchTitan 文档中列为后续工作。

#### 融合 Gate/Up 投影的 32 元素跨界对齐约束

SwiGLU 专家通常把 gate 与 up 投影合并存为 `[E, 2, F, D]`，送入量化前零拷贝展平为 `[E, 2F, D]`。如果单侧隐层宽度 $F$ 不能被 32 整除，反向传播沿 $2F$ 维做列向块缩放时，**一个 32 元素缩放块会横跨 gate 与 up 的边界**。这会把两个语义独立投影的幅值混入同一个 E8M0 缩放因子，直接拉低数值精度。因此内置模型配置必须保证 $32 \mid F$。

## 工程选型、对齐约束与数值稳定性排查

要在集群上稳定运行低精度训练，需要同时对齐**硬件代际**、**维度整除约束**与**敏感层高精度边界**。

![Hopper 与 Blackwell 硬件选型矩阵及 Transformer 敏感层高精度保留策略](./assets/lowprec-hardware-selection-matrix.svg)

### 硬件前置条件、维度对齐与性能实测参考

各格式的硬性维度对齐要求如下，违背任意一项都会在 Config Transform 或前向校验阶段报错：

| 格式 | 权重局部维度（TP 切分后） | 激活 / Token 对齐 | 特殊结构约束 |
| :--- | :--- | :--- | :--- |
| **Float8** | `in % 16 == 0`, `out % 16 == 0` | MoE `pad_multiple = 16` | 过小层收益为负，建议按 $(K, N)$ 阈值过滤 |
| **MXFP8** | `in % 32 == 0`, `out % 32 == 0` | 稠密自动 pad 到 32 倍数，MoE `pad_multiple = 32` | 融合 QKV 需 `head_dim % 32 == 0`，融合 gate/up 需 `F % 32 == 0`，CuTeDSL 融合核要求 128 对齐并锁定 `nvidia-cutlass-dsl` 版本 |
| **NVFP4** | `in % 128 == 0`, `out % 128 == 0` | 展平 token 行数 `% 128 == 0`，MoE `pad_multiple = 128` | 如 DeepSeek-V3 16B 稠密 FFN 宽度 10944 无法被 128 整除，`nvfp4_ffn_submodules` 自动跳过并仅量化 `shared_experts` |

> [!TIP] 关于 MXFP8 的 CuTeDSL 融合量化内核
> `torchtitan/quantization/mxfp8/linear.py` 的源码注释记录了一项具体权衡。TorchAO 的 `mxfp8_quantize_2d_{1x32,32x1}_cutedsl` 将 cast 与 scale swizzle 融为单核，在 GB200 上比拆分的 `mxfp8_quantize_cuda + triton_mx_block_rearrange` 快 `2.4–3.2x` 且比特级一致。稠密路径暂未默认切换，原因有三点。第一，融合核要求 token 数为 128 的倍数，小 microbatch 会连带放大 GEMM 计算量，而拆分路径只需对 scale 填充到 128 行。第二，它引入了 `nvidia-cutlass-dsl` 与 `apache-tvm-ffi` 强依赖。第三，`cutlass-dsl` 版本兼容窗口很窄，4.6.0 改动底层 builder 接口会直接破坏现有内核。

TorchTitan 与 TorchAO 公开仓库的 Blackwell 实测数据均开启了 `torch.compile`。这些数据表明，在足够大的 GEMM 形状下，低精度训练能带来明确的吞吐收益。

在稠密模型 MXFP8 测试中，单节点 8×B200 运行 Llama 3 形状（`seq_len=8192`，FSDP2）时，`mxfp8_cublas` 相对 BF16 提速 **+20.0%**，`mxfp8_cublas_rceil` 提速 **+16.1%**，峰值显存基本持平。在 Crusoe 2K+ B200 规模集群上，端到端最高可达 **1.28×** 提速，3000 步 C4 收敛曲线紧贴 BF16 基线。

在 MoE 模型 MXFP8 测试中，64 节点 512 GPU GB200 集群运行 Llama 4 Scout，配置为 FSDP 加 EP=16，并排除 `output`、`router.gate` 与较小的 `wk`/`wv`。实测吞吐从 6,169 提升至 7,401 tokens/s，增幅 **+20.3%**。微基准下单个分组 GEMM 提速 `1.4–1.8×`，3000 步收敛无损。

在大规模混合 NVFP4 + MXFP8 实验测试中，64×GB300 以 EP=32 运行 DeepSeek-V3 671B，Attention 投影 `wq`/`wo` 使用 MXFP8，FFN 与 61 层路由专家使用 NVFP4。单卡吞吐从 BF16 对照组的 2,198 升至 2,935 tokens/s，达到 **1.33×**，峰值预留显存减少 7.24 GiB。达到目标验证 Loss 3.60 多用了 7.0% 步数（46 步 vs 43 步），综合端到端墙钟时间仍缩短至基线的约 **0.75×**。

### 敏感层高精度保留与 Loss 发散排查清单

无论是 Hopper Float8 还是 Blackwell MXFP8/NVFP4，以下四类模块都应保留在 BF16 或 FP32：

1. 保留 Embedding 与 LM Head 为高精度。词表投影输出直接进入 Cross-Entropy Softmax，量化噪声会被指数放大。
2. 保留 RMSNorm、位置编码、SDPA 与 MoE Router Gate 为高精度。这些模块计算占比低，但对数值分布或离散路由索引高度敏感。
3. 跳过尺寸过小的线性层，如 GQA 的 `attention.wk`、`attention.wv` 或窄辅助投影。在这些层上，量化与重排开销常高于 GEMM 节省的时间。
4. 在 NVFP4 稠密训练中，通过 `nvfp4_bf16_tail_fqns` 将末尾约 **15%** 的 Decoder 层保留在 BF16。该策略依据 NVIDIA NVFP4 论文（arXiv:2509.25149）与后续缩放研究，例如 32 层模型仅量化 0–26 层，保留 27–31 层。

在 NVFP4 训练中，若要完全追平 BF16 终态 Loss，可在学习率衰减（LR decay）开始前从 Checkpoint 切回 BF16 续训。论文附录 D 指出大部分 Loss 间隙来自前向量化。由于 TorchTitan 暂不支持单独切回前向，实际通过全 BF16 续训近似。

当低精度训练出现 Loss Spike、相对 BF16 基线持续偏移或 NaN 时，可按以下五步由粗到细定位。系统化的分层精度排查流程可参考 [RL 训练精度排查方法论](/post/rl-training-precision-debugging-methodology)：

1. 做配方退化二分以隔离 WGRAD 与 FPROP。在 Float8 下切到 `rowwise_with_gw_hp` 观察偏移是否消失。在 NVFP4 下先核查 LM head 与末尾 15% 层是否被误量化，再退回 MXFP8 区分 4-bit 网格误差与外围分布式问题。
2. 核查维度对齐与融合投影边界。确认融合 QKV 的 `head_dim` 和 MoE 融合 gate/up 的单侧宽度 $F$ 能被 32 或 128 整除，并检查 `fsdp_post_all_gather` 与 token dispatcher 的填充行是否已正确 `narrow` 或 unpad，避免进入量化器或 Loss。
3. 核查缩放舍入与随机状态一致性。确认 MXFP8 在权重、激活与梯度上统一使用 `RCEIL`。确认 NVFP4 在 RowParallel TP 下各 rank 使用相同的 RHT 符号向量，且反向 Philox `_sr_seed` 按步推进而非固定死值。
4. 排查小层量化开销与激活所有权。开启 `torch.compile` 后用 Profiler 核对 `mxfp8_quantize_cuda` 与 `triton_mx_block_rearrange` 的耗时占比。若峰值显存反增，检查 `linears_saving_inputs_for_backward_in_mxfp8` 是否误选了已被 Attention 保留的共享激活层。
5. 监控逐层梯度范数与 `amax` 尖峰。在固定 seed、同数据切片的短步数确定性对比中记录每层输出与 `grad_norm`，重点检查首尾几层以及 MoE 路由负载不均引发的 token 激增或丢弃。capacity factor 过紧会放大低精度与基线的路由分叉。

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
