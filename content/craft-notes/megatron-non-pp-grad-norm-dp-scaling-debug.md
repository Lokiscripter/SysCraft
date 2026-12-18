---
title: "Megatron 非 PP 场景下 Grad Norm 随 DP 增大的根因排查与数学证明"
subtitle: "从 Profiler 通信轨迹反推 finalize_model_grads_func 静默遗漏，并推导固定全局 Batch 下梯度范数随并行度抬升的方差机制"
date: "2026-12-18"
updated: "2026-12-18"
category: "craft-notes"
keywords: ["Megatron", "Grad Norm", "数据并行", "排障", "集合通信"]
summary: "固定全局 batch size 扩大数据并行度 DP 时，理论等价的全局 grad_norm 若系统性攀升，往往意味着跨 DP 梯度同步被静默跳过。本文结合 Megatron-LM 主干源码与 NCCL/HCCL Profiler 轨迹，定位非流水线并行路径下 finalize_model_grads_func 未注册的根因，给出严格数学证明与回归排查清单。"
featured: false
---

在基于 Megatron-Core 搭建的分布式训练或强化学习后训练系统中，扩大数据并行度（Data Parallelism, DP）是最常规的扩容操作。固定全局 batch size（GBS）与随机种子后，将 DP 并行度从 $N=1$ 增至 $N=4$ 或 $N=8$，单卡负责的 micro-batch 数量按 $m = M / N$ 等比缩减，跨 DP 梯度归约后的全局梯度与单卡累积在数学上应当等价，日志中的全局 `grad_norm` 也应保持同一量级。

如果实测发现 `grad_norm` 随 DP 规模 $N$ 增大而系统性攀升，同时训练 loss 震荡或收敛退化，通常意味着跨 DP 梯度同步没有生效。本文按真实排障顺序，从集合通信 Profiler 轨迹切入，沿 `NVIDIA/Megatron-LM` 非流水线并行（`PP = 1`）源码定位静默跳过的根因，给出严格的方差缩放证明，最后整理修复代码与回归核查清单。

## 1. 异常现象与第一现场信号

在固定总 micro-batch 数 $M$ 的前提下，每次将 DP 并行度翻倍，每张卡本地执行的反向累积次数减半：

- 当 $N = 1$ 时，单卡累积全部 $M$ 个 micro-batch 后执行一次优化器步进。
- 当 $N = 4$ 时，每张卡仅累积 $m = M / 4$ 个 micro-batch，经跨 DP 梯度平均后执行优化器步进。

若梯度同步链路正常，两种配置在同一步输入相同全局数据时，前向 loss 与反向 `grad_norm` 只存在浮点累加顺序带来的微小舍入误差。异常现场则呈现两个同步出现的信号：

1. **指标偏移**：固定 GBS，随着 DP 规模 $N$ 增大，日志上报的 `grad_norm` 持续抬高，且大致呈 $\sqrt{N}$ 量级缓慢攀升，而非随 $N$ 线性倍增。
2. **收敛退化**：步进初期 loss 曲线抖动加剧，后期与小 DP 基线相比出现明显精度缺口。

> [!NOTE] 为什么先区分「$\sim\sqrt{N}$ 攀升」与「$\propto N$ 倍增」
> 如果仅仅漏掉了 $1/N$ 缩放系数但仍执行了 `All-Reduce(SUM)`，`grad_norm` 会随 $N$ 严格线性放大（$N$ 倍）。实测只呈现亚线性抬升时，通常意味着整段跨 DP 梯度归约都没有执行，根因落在方差未跨卡平均，后文第 4 节会给出定量区分。

## 2. 从 Profiler 通信轨迹反推根因

定位分布式数值异常时，先采单步 NCCL 或 HCCL 通信 Timeline，往往比直接通读训练脚本更快收敛范围。在故障现场采集一个完整训练步（Forward → Backward → Optimizer Step）的集合通信记录，会看到一组反直觉的算子分布：

| 训练阶段 | Profiler 中可见的集合通信 | 通信内容与规模 | 是否同步参数梯度 |
| :--- | :--- | :--- | :---: |
| 前向与 Loss 计算 | `All-Reduce`（如 vocab parallel entropy / loss 统计） | 词表并行切分维度上的局部 loss 或熵标量/激活规约 | 否 |
| 反向传播结束 | **完全缺失**（无 DP 维度的 `Reduce-Scatter` 或 `All-Reduce`） | 正常情况下此处应出现占步时主体的全模型梯度大张量归约 | **应同步但缺失** |
| 优化器裁剪阶段 | `All-Reduce`（位于 `get_grad_norm_fp32` / `clip_grad_norm`） | 1 个 FP32 标量（局部梯度 L2 范数的平方和） | 否 |

现场最容易误导排查人员的，正是优化器阶段仍然存在一次 `All-Reduce`。粗看通信时间线里有 `All-Reduce`，很容易误以为 DP 梯度已经完成同步。查看上游 `NVIDIA/Megatron-LM`（`megatron/core/optimizer/clip_grads.py` 与 `optimizer.py` / `distrib_optimizer.py`）实现即可确认两者的职责边界：

1. **通信组口径不同**：在 `MegatronOptimizer.get_grad_stats_parallel_group()` 中，非分布式优化器仅跨模型并行组（`TP × PP`）规约范数；启用 `DistributedOptimizer` 后，由于每个 DP rank 仅持有 $1/N$ 的参数分片，`distrib_optimizer.py` 将 `grad_stats_parallel_group` 重写为覆盖整个分布式优化器实例的通信组（包含 DP 维度）。
2. **只规约标量，不搬运梯度张量**：`get_grad_norm_fp32()` 在本地计算各分片梯度平方和 `total_norm = grad_norm ** 2`（单元素 FP32 张量），再调用 `torch.distributed.all_reduce(total_norm, op=ReduceOp.SUM, group=grad_stats_parallel_group)` 求全局范数平方和后开方。

因此，优化器里的 `All-Reduce` 只是统计全局范数用的 4 字节标量规约，不负责同步各卡的参数梯度。反向传播末尾缺少大张量 `Reduce-Scatter` 或 `All-Reduce`，才是真正的一手证据。

## 3. 源码调用链：为什么非 PP 路径会静默跳过梯度同步

确认通信缺失后，沿着 `NVIDIA/Megatron-LM` 主干（下文核对自 commit `92716597b6`）的非流水线并行调度路径逐层检查，可以还原完整的静默失效链路。

![Megatron 非 PP 路径下注册与遗漏 finalize_model_grads_func 的双轨执行对照](./assets/megatron-missing-finalize-grads-flow.svg)

### 3.1 调度入口：`forward_backward_no_pipelining` 的空指针守卫

当 `PP = 1` 时，Megatron-Core 使用 `megatron/core/pipeline_parallel/schedules.py` 中的 `forward_backward_no_pipelining` 执行前反向循环。它先在 `with no_sync_func():` 上下文中跑完前 `num_microbatches - 1` 个 micro-batch，退出上下文后再跑最后一个 micro-batch，最后调用梯度收尾钩子：

```python title="megatron/core/pipeline_parallel/schedules.py (摘录)"
with no_sync_func():
    for i in range(num_microbatches - 1):
        output_tensor, num_tokens = forward_step(...)
        total_num_tokens += num_tokens
        if not forward_only:
            backward_step(input_tensor, output_tensor, output_tensor_grad, config)
            del output_tensor

# 最后一个 micro-batch 在 no_sync_func 外执行
output_tensor, num_tokens = forward_step(...)
total_num_tokens += num_tokens
if not forward_only:
    backward_step(input_tensor, output_tensor, output_tensor_grad, config)
    del output_tensor

# 关键守卫：如果未注册 finalize_model_grads_func，此处静默跳过且不报错
if config.finalize_model_grads_func is not None and not forward_only:
    config.finalize_model_grads_func(
        [model],
        total_num_tokens if config.calculate_per_token_loss else None,
        pg_collection=pg_collection,
        force_all_reduce=force_all_reduce,
    )
```

在流水线并行调度 `forward_backward_pipelining_without_interleaving` 与 `forward_backward_pipelining_with_interleaving` 中，末尾同样采用 `if config.finalize_model_grads_func is not None and not forward_only:` 守卫（关于 PP 调度排布与首尾阶段切分可另见 [流水线并行负载均衡](/post/pipeline-parallel-load-balance-noop-layer)）。

问题的触发条件藏在 `megatron/core/model_parallel_config.py` 的默认配置里：

```python title="megatron/core/model_parallel_config.py (摘录)"
finalize_model_grads_func: Optional[Callable] = None
```

`ModelParallelConfig`（以及继承它的 `TransformerConfig`）将 `finalize_model_grads_func` 默认设为 `None`。在原生 Megatron-LM 入口 `megatron/training/training.py` 中，训练主循环启动前会显式补全这项注入：

```python title="megatron/training/training.py (摘录)"
if config.finalize_model_grads_func is None:
    config.finalize_model_grads_func = finalize_model_grads
```

外部训练框架（例如 `verl` 等强化学习引擎在 `verl/workers/engine/megatron/utils/megatron_utils.py` 的 `register_megatron_training_hooks` 中二次封装 Megatron-Core）或团队自建训练循环，如果直接组装 `TransformerConfig` 并调用 `forward_backward_no_pipelining`，却遗漏了对 `config.finalize_model_grads_func` 的赋值，调试器里打印 `config.finalize_model_grads_func` 就会直接返回 `None`。由于 `schedules.py` 仅做 `is not None` 判空而不抛异常，整套训练程序会照常前向、反向、更新参数，静默跳过全部收尾同步。

### 3.2 `finalize_model_grads` 承担的实际职责

正常注册后，`megatron/core/distributed/finalize_model_grads.py` 中的 `finalize_model_grads` 会依次执行多项关键归约：

1. **DP 维度梯度同步**：遍历 `model` 中每个 `model_chunk`，调用 `model_chunk.finish_grad_sync(force_all_reduce=force_all_reduce)`，完成数据并行 `All-Reduce` 或分布式优化器 `Reduce-Scatter`。
2. **序列并行（SP）与非 TP 参数梯度归约**：调用 `_allreduce_non_tensor_model_parallel_grads`（兼容别名 `_allreduce_layernorm_grads`），跨 TP 组归约 LayerNorm 等复制参数的梯度。
3. **跨 PP 共享权重梯度归约**：调用 `_allreduce_word_embedding_grads` 与 `_allreduce_position_embedding_grads`，同步首尾 Stage 绑定的 Embedding 梯度。

### 3.3 `overlap_grad_reduce` 开关如何决定故障表现

进一步下钻到 `megatron/core/distributed/distributed_data_parallel.py` 和 `megatron/core/distributed/param_and_grad_buffer.py`，就能看清关闭通信计算重叠时 DP 梯度通信为何完全消失。

首先看缩放系数的初始化（`distributed_data_parallel.py`）：在默认 `calculate_per_token_loss=False` 且 `average_in_collective=False` 时，`DistributedDataParallel` 为每个梯度桶计算预缩放系数：

```python
gradient_scaling_factor = 1.0 / data_parallel_world_size  # 即 1 / (DP * CP)
```

接着看 `_ParamAndGradBucketGroup.finish_grad_sync()` 与 `start_grad_sync()`（`param_and_grad_buffer.py`）：

```python title="megatron/core/distributed/param_and_grad_buffer.py (核心逻辑摘录)"
def start_grad_sync(self, force_all_reduce: Optional[bool] = False):
    with torch.no_grad():
        for bucket in self.buckets:
            if bucket.gradient_scaling_factor != 1.0:
                bucket.grad_data *= bucket.gradient_scaling_factor

    reduce_op = (
        torch.distributed.ReduceOp.AVG
        if self.ddp_config.average_in_collective
        else torch.distributed.ReduceOp.SUM
    )
    # DistributedOptimizer 走 Reduce-Scatter，标准优化器走 All-Reduce
    for idx, bucket in enumerate(self.buckets):
        if self.num_optimizer_shards is not None and not force_all_reduce:
            local_data_view = self._local_shard_view(idx, BufferType.GRAD)
            dist_reduce_scatter_func(
                local_data_view, bucket.grad_data, op=reduce_op, group=communication_group, async_op=async_op
            )
        else:
            torch.distributed.all_reduce(
                bucket.grad_data, op=reduce_op, group=communication_group, async_op=async_op
            )


def finish_grad_sync(self, force_all_reduce: Optional[bool] = False):
    self.param_gather_dispatched = False
    # 当 overlap_grad_reduce=False 时，finish_grad_sync 是唯一触发通信的入口
    if not self.ddp_config.overlap_grad_reduce:
        self.start_grad_sync(force_all_reduce=force_all_reduce)
        self._copy_back_extra_main_grads()
        return
    if self.grad_reduce_finished:
        return
    # 首步需在此显式触发异步通信；后续步数由 backward hook 触发，此处负责 wait()
    if self.is_first_batch:
        self.start_grad_sync(force_all_reduce=force_all_reduce)
    self.grad_reduce_handle.wait()
    self.grad_reduce_handle = None
    self._copy_back_extra_main_grads()
    self.grad_reduce_finished = True
```

对照上述代码，`overlap_grad_reduce` 两种取值下遗漏 `finalize_model_grads_func` 的后果非常清晰：

- **`overlap_grad_reduce = False`（同步路径）**：反向 post-hook 只将 `param.grad` 累加进 `param.main_grad`，不发起任何通信。`finish_grad_sync()` 是全流程**唯一**调用 `start_grad_sync()` 的位置。一旦 `finalize_model_grads_func` 为 `None`，`bucket.grad_data *= 1 / N` 与 `Reduce-Scatter` / `All-Reduce` **同时被跳过**，Profiler 中不会出现 DP 梯度同步通信。
- **`overlap_grad_reduce = True`（异步路径）**：首步（`is_first_batch=True`）反向 hook 尚未收集齐 `golden_per_param_grad_ready_counts`，同样依赖 `finish_grad_sync()` 发起通信；后续步数虽由 `register_grad_ready()` 异步提交，但跳过 `finish_grad_sync()` 会遗漏 `self.grad_reduce_handle.wait()`，优化器直接读取尚未就绪的梯度缓冲区，触发竞态与数值损坏。

### 3.4 两种优化器下的权重漂移形态

当 `overlap_grad_reduce = False` 且 `finalize_model_grads_func = None` 时，标准优化器与分布式优化器会产生不同的权重失真形态：

| 优化器模式 | 缺失的 DP 通信 | 每个 DP Rank 实际使用的梯度 | 参数更新后果 |
| :--- | :--- | :--- | :--- |
| 标准优化器（非分布式） | `All-Reduce` + `1/N` 缩放 | 本地 $m = M/N$ 个 micro-batch 的平均梯度 $\bar{g}_r$ | 各 DP rank 独立更新完整副本，**第 1 步后各卡权重即发生分叉** |
| `DistributedOptimizer` | `Reduce-Scatter` + `1/N` 缩放 | rank $r$ 直接读取本地未规约缓冲区的对应切片 $(\bar{g}_r)_{\mathcal{S}_r}$ | rank $r$ 仅用本地 $1/N$ 数据更新自己负责的参数分片 $\mathcal{S}_r$，随后 `All-Gather` 将由**互不相交样本**更新出的 $N$ 块分片拼成同一份模型权重 |

`DistributedOptimizer` 下的现象尤其隐蔽：因为优化器步进结束后仍会通过参数 `All-Gather` 广播更新后的分片，各 DP rank 的模型权重表面上始终保持一致，单纯核对参数一致性难以立刻暴露问题，但模型不同层的参数分片实际上是用不同小批次数据各自更新的，等效 batch size 缩小为 $1/N$。

## 4. 数学证明：缺失梯度同步为何让 Grad Norm 随 DP 规模增大

上节解释了“为什么没有同步也没有乘 $1/N$”，接下来证明为何这种缺失会让 `grad_norm` 随 DP 并行度 $N$ 系统性抬升。

### 4.1 符号与本地累积口径

设全局 batch 包含 $M$ 个独立同分布的 micro-batch（固定 GBS，即 $M$ 不随 $N$ 变化），均分到 $N$ 个 DP rank 上，每个 rank 负责 $m = M / N$ 个 micro-batch。记 rank $r \in \{0, \dots, N-1\}$ 上第 $j$ 个 micro-batch 产生的完整模型梯度为 $g_{r, j} \in \mathbb{R}^D$，满足：

$$\mathbb{E}[g_{r, j}] = \mu \in \mathbb{R}^D, \qquad \mathrm{Cov}(g_{r, j}) = \Sigma, \qquad \sigma^2 \triangleq \mathrm{tr}(\Sigma) = \mathbb{E}\!\left[\|g_{r, j} - \mu\|_2^2\right]$$

在 Megatron-Core 的 `forward_step_calc_loss`（`schedules.py`）中，默认模式（`calculate_per_token_loss=False`）会将每个 micro-batch 的 loss 除以本地 `num_microbatches`（即 $m$）。因此，反向循环结束后，rank $r$ 本地 `grad_data` 缓冲区存放的是本地 $m$ 个 micro-batch 的均值梯度：

$$\bar{g}_r = \frac{1}{m}\sum_{j=1}^{m} g_{r, j}$$

由独立同分布性质，本地平均梯度 $\bar{g}_r$ 与全局平均梯度 $G = \frac{1}{N}\sum_{r=0}^{N-1}\bar{g}_r = \frac{1}{M}\sum_{r=0}^{N-1}\sum_{j=1}^{m} g_{r, j}$ 的均值和协方差分别为：

$$\mathbb{E}[\bar{g}_r] = \mu, \quad \mathrm{Cov}(\bar{g}_r) = \frac{1}{m}\Sigma = \frac{N}{M}\Sigma; \qquad \mathbb{E}[G] = \mu, \quad \mathrm{Cov}(G) = \frac{1}{M}\Sigma$$

注意到 $\bar{g}_r$ 的期望仍为 $\mu$（并非 $N\mu$），因为本地 loss 已除以 $m$，而缺失 $1/N$ 缩放的同时也缺失了跨 $N$ 卡求和，量级因子恰好相互抵消。真正发生变化的是**方差放大了 $N$ 倍**。

### 4.2 正常同步与缺失同步的期望范数对比

利用随机向量二阶矩恒等式 $\mathbb{E}[\|X\|_2^2] = \|\mathbb{E}[X]\|_2^2 + \mathrm{tr}(\mathrm{Cov}(X))$，分别计算两种路径下的期望梯度范数平方。

**情形 A（正常梯度同步）**：
在 `DistributedOptimizer` 下，全部 $D$ 个参数索引被均匀划分为 $N$ 个互不相交的分片 $\mathcal{S}_0, \dots, \mathcal{S}_{N-1}$。`start_grad_sync()` 先将每个 rank 的 $\bar{g}_r$ 乘以 $1/N$，再执行 `Reduce-Scatter(SUM)`，使 rank $r$ 获得全局梯度切片 $G_{\mathcal{S}_r}$。随后 `get_grad_norm_fp32()` 在各卡计算局部平方和 $\|G_{\mathcal{S}_r}\|_2^2$ 并跨 DP 做 `All-Reduce(SUM)`：

$$\|\mathrm{Grad}_{\mathrm{ok}}\|_2^2 = \sum_{r=0}^{N-1} \|G_{\mathcal{S}_r}\|_2^2 = \|G\|_2^2$$

取期望得到：

$$\mathbb{E}\!\left[\|\mathrm{Grad}_{\mathrm{ok}}\|_2^2\right] = \|\mu\|_2^2 + \frac{\sigma^2}{M}$$

当全局 batch $M$ 固定时，正常同步下的期望梯度范数平方**与数据并行度 $N$ 完全无关**。

**情形 B（缺失 `finalize_model_grads`，同时跳过 $1/N$ 缩放与 DP 归约）**：
记分片 $\mathcal{S}_r$ 上的均值与协方差迹为 $\mu_r = \mu_{\mathcal{S}_r}$、$\sigma_r^2 = \mathrm{tr}(\Sigma_{\mathcal{S}_r})$，满足 $\sum_{r=0}^{N-1}\|\mu_r\|_2^2 = \|\mu\|_2^2$ 且 $\sum_{r=0}^{N-1}\sigma_r^2 = \sigma^2$。

- 在 **`DistributedOptimizer`** 下，rank $r$ 直接对本地未同步的 $\bar{g}_r$ 取分片 $(\bar{g}_r)_{\mathcal{S}_r}$ 计算平方范数，其期望为：
  $$\mathbb{E}\!\left[\|(\bar{g}_r)_{\mathcal{S}_r}\|_2^2\right] = \|\mu_r\|_2^2 + \frac{\sigma_r^2}{m} = \|\mu_r\|_2^2 + \frac{N}{M}\sigma_r^2$$
  经 `get_grad_norm_fp32()` 跨 $N$ 个 DP rank 执行 `All-Reduce(SUM)` 后，全局统计到的期望范数平方为：
  $$\mathbb{E}\!\left[\|\mathrm{Grad}_{\mathrm{err}}\|_2^2\right] = \sum_{r=0}^{N-1}\mathbb{E}\!\left[\|(\bar{g}_r)_{\mathcal{S}_r}\|_2^2\right] = \sum_{r=0}^{N-1}\|\mu_r\|_2^2 + \frac{N}{M}\sum_{r=0}^{N-1}\sigma_r^2 = \|\mu\|_2^2 + \frac{N}{M}\sigma^2$$
- 在 **标准优化器** 下，`get_grad_norm_fp32()` 仅跨 `TP × PP` 规约，每个 rank 统计的是本地完整向量 $\bar{g}_r$ 的平方范数，期望同样为：
  $$\mathbb{E}\!\left[\|\bar{g}_r\|_2^2\right] = \|\mu\|_2^2 + \frac{N}{M}\sigma^2$$

两种优化器得到完全一致的闭式解：缺失梯度同步会引入 $\frac{N - 1}{M}\sigma^2$ 的额外方差项。在大模型预训练尤其是强化学习（如 GRPO/PPO 策略梯度）中，单 micro-batch 梯度噪声通常显著高于真实梯度信号（$\frac{N}{M}\sigma^2 \gg \|\mu\|_2^2$）。此时如果参数分片近似均匀（$\sigma_r^2 \approx \sigma^2 / N$），每张卡本地分片的期望平方范数为：

$$\mathbb{E}\!\left[\|(\bar{g}_r)_{\mathcal{S}_r}\|_2^2\right] \approx \frac{\sigma^2 / N}{M / N} = \frac{\sigma^2}{M} \triangleq C$$

它退化为与 $N$ 无关的常数 $C$；经 `All-Reduce(SUM)` 叠加 $N$ 张卡的局部平方和后，总平方范数变为 $N \cdot C$，开根号得到的 `grad_norm` 约为 $\sqrt{N \cdot C} \propto \sqrt{N}$。

### 4.3 直观数值与三种故障口径对比

从凸函数角度看，这一抬升也直接源于平方范数的严格凸性（Jensen 不等式）。对任意 $N$ 个 DP rank 的本地梯度 $\bar{g}_0, \dots, \bar{g}_{N-1}$ 及其均值 $G$，恒有方差分解：

$$\frac{1}{N}\sum_{r=0}^{N-1}\|\bar{g}_r\|_2^2 = \|G\|_2^2 + \frac{1}{N}\sum_{r=0}^{N-1}\|\bar{g}_r - G\|_2^2 \ge \|G\|_2^2$$

只要各卡本地梯度存在差异，先算平方再汇总的结果必然严格大于先求均值再算范数。取一个 4 卡一维数值例子：假设 4 个分片同步后的全局均值为 $[0.5, 0.5, 0.5, 0.5]$，平方和为 $4 \times 0.5^2 = 1.00$，L2 范数为 $1.000$；若未同步，各卡因样本量缩小为 $1/4$ 导致估计波动加剧，分片值分散为均值相同的 $[0.2, 0.3, 0.8, 0.7]$，平方和变为 $0.04 + 0.09 + 0.64 + 0.49 = 1.26$（多出的 $0.26$ 正是组内偏差平方和），开方后范数为 $\sqrt{1.26} \approx 1.122 > 1.000$。

工程排查时，还可以结合 L2 范数随 $N$ 的增长斜率，快速区分「缺失整段梯度同步」与「仅缺失 $1/N$ 缩放」两类不同 Bug：

| 通信与缩放口径 | 期望平方范数 $\mathbb{E}[\|\mathrm{Grad}\|_2^2]$ | 噪声主导下的 L2 范数缩放 | 典型代码根因 |
| :--- | :--- | :--- | :--- |
| 正常同步（`1/N` + `RS/AR`） | $\|\mu\|_2^2 + \dfrac{\sigma^2}{M}$ | 平稳，与 $N$ 无关（$\propto 1$） | `finalize_model_grads_func` 正常执行 |
| 缺失整段同步（无 `1/N` 且无 `RS/AR`） | $\|\mu\|_2^2 + \dfrac{N}{M}\sigma^2$ | 亚线性抬升（$\sim \sqrt{N}$） | `config.finalize_model_grads_func` 为 `None` 且 `overlap_grad_reduce=False` |
| 仅缺失 `1/N` 缩放（有 `RS/AR(SUM)`） | $N^2\!\left(\|\mu\|_2^2 + \dfrac{\sigma^2}{M}\right)$ | 线性倍增（$\propto N$） | `gradient_scaling_factor` 误设为 `1.0` 且归约算子仍用 `SUM` |

![固定全局 Batch 下正常同步、缺失梯度同步与仅缺失缩放三种口径的 Grad Norm 缩放曲线对照](./assets/grad-norm-dp-scaling-variance.svg)

> [!IMPORTANT] 排查分诊结论
> 固定全局 batch $M$ 并将 DP 从 $N=1$ 扩至 $N=4$ 时：若首步 `grad_norm` 直接放大近 4 倍，优先检查 `gradient_scaling_factor`、`average_in_collective` 或 `calculate_per_token_loss` 归一化系数；若 `grad_norm` 仅温和抬升（如 1.3–2.0 倍）且随 $N$ 近似按 $\sqrt{N}$ 增长，同时 Profiler 反向末尾缺失 DP 通信，即可直接锁定 `finalize_model_grads_func` 未注册或 `finish_grad_sync()` 未被调用。

## 5. 修复方式与回归排查清单

### 5.1 显式注册 Megatron 梯度同步回调

在自定义训练入口或二次封装 Megatron-Core 的引擎初始化阶段（如 `verl` 的 `register_megatron_training_hooks`），必须为每个 `model_chunk` 的 `config` 显式挂载 `finalize_model_grads_func`；若同时启用了 `overlap_grad_reduce`，还需成对挂载 `no_sync_func` 与 `grad_sync_func`：

```python title="register_megatron_hooks.py"
from typing import List
import torch
from megatron.core.distributed import DistributedDataParallel as DDP
from megatron.core.distributed import finalize_model_grads
from megatron.core.utils import get_model_config


def register_megatron_grad_sync_hooks(
    model_chunks: List[torch.nn.Module],
    optimizer,
    align_grad_reduce: bool = True,
) -> None:
    """为 Megatron-Core 模型块补齐梯度缩放与跨 DP 同步回调。"""
    for chunk in model_chunks:
        config = get_model_config(chunk)
        config.grad_scale_func = optimizer.scale_loss if optimizer is not None else None
        if config.finalize_model_grads_func is None:
            config.finalize_model_grads_func = finalize_model_grads

        overlap_grad_reduce = bool(
            isinstance(chunk, DDP) and getattr(chunk.ddp_config, "overlap_grad_reduce", False)
        )
        if overlap_grad_reduce:
            config.no_sync_func = (
                chunk.no_sync if len(model_chunks) == 1 else [m.no_sync for m in model_chunks]
            )
            if align_grad_reduce:
                config.grad_sync_func = (
                    chunk.start_grad_sync
                    if len(model_chunks) == 1
                    else [m.start_grad_sync for m in model_chunks]
                )

        assert config.finalize_model_grads_func is not None, (
            "config.finalize_model_grads_func must be set before calling forward_backward_func"
        )
```

### 5.2 四步回归验证清单

修复完成后，按以下顺序执行 4 项最小验证，确认梯度同步恢复正常：

1. **核查 Profiler 反向末尾的 DP 通信算子**：采集 1–2 步 NCCL/HCCL Profile，确认最后一个 micro-batch 反向结束后、优化器 `clip_grad_norm` 之前，出现与模型参数量级匹配的 `Reduce-Scatter`（`DistributedOptimizer`）或 `All-Reduce`（标准优化器），不要将其与 `get_grad_norm_fp32` 的 4 字节标量 `All-Reduce` 混淆（昇腾环境可结合 [昇腾 NPU 显存分层与排障实践](/post/ascend-npu-memory-tuning) 中的 Profiler 采集方式同步核对通信与显存轨迹）。
2. **执行跨 DP 参数与梯度一致性校验**：在标准优化器下，运行 1 个训练步后对各 DP rank 的参数 L2 范数或校验和执行 `all_gather` 比对，确保完全一致；在 `DistributedOptimizer` 下，构造所有 DP rank 输入互异的测试 batch，记录 `finish_grad_sync()` 前后各分片梯度数值变化，确认 `Reduce-Scatter` 确实改写了本地分片缓冲区。
3. **跑通固定 GBS 的 $N=1$ vs $N=k$ 首步数值对齐**：固定全局样本序列（例如 `GBS = 16`、`micro_batch_size = 2`），分别在 `DP=1, num_microbatches=8` 与 `DP=4, num_microbatches=2` 下各运行 1 步，比对首步前向 `loss` 与反向 `grad_norm`。正常修复后，两者的 `grad_norm` 相对误差应落在浮点累加精度范围内（FP32 通常 $< 10^{-5}$，BF16 通常 $< 10^{-2}$），不再随 $N$ 抬升。
4. **添加启动期配置断言并覆盖 PP / 重叠组合**：在训练循环入口加入 `assert config.finalize_model_grads_func is not None`，并在 CI 冒烟测试中覆盖 `(PP=1, PP=2) × (overlap_grad_reduce=False, True)` 四组配置，防止后续重构再次静默丢失回调。

## 参考文献

1. NVIDIA Megatron-LM. **[`megatron/core/pipeline_parallel/schedules.py`](https://github.com/NVIDIA/Megatron-LM/blob/92716597b685888ba06158362f931e46a83f7533/megatron/core/pipeline_parallel/schedules.py)**. GitHub (`main` @ `92716597b6`), 2026. — `forward_backward_no_pipelining` 与流水线调度中对 `config.finalize_model_grads_func` 的判空守卫及 `forward_step_calc_loss` 的 `num_microbatches` 归一化实现。
2. NVIDIA Megatron-LM. **[`megatron/core/distributed/finalize_model_grads.py`](https://github.com/NVIDIA/Megatron-LM/blob/92716597b685888ba06158362f931e46a83f7533/megatron/core/distributed/finalize_model_grads.py)**. GitHub (`main` @ `92716597b6`), 2026. — `finalize_model_grads` 触发 `model_chunk.finish_grad_sync()` 及 SP/Embedding 跨组梯度归约的核心实现。
3. NVIDIA Megatron-LM. **[`megatron/core/distributed/distributed_data_parallel.py`](https://github.com/NVIDIA/Megatron-LM/blob/92716597b685888ba06158362f931e46a83f7533/megatron/core/distributed/distributed_data_parallel.py)** 与 **[`param_and_grad_buffer.py`](https://github.com/NVIDIA/Megatron-LM/blob/92716597b685888ba06158362f931e46a83f7533/megatron/core/distributed/param_and_grad_buffer.py)**. GitHub (`main` @ `92716597b6`), 2026. — `gradient_scaling_factor` 计算、`start_grad_sync` 与 `finish_grad_sync` 在 `overlap_grad_reduce` 两种模式下的执行路径。
4. NVIDIA Megatron-LM. **[`megatron/core/optimizer/clip_grads.py`](https://github.com/NVIDIA/Megatron-LM/blob/92716597b685888ba06158362f931e46a83f7533/megatron/core/optimizer/clip_grads.py)** 与 **[`distrib_optimizer.py`](https://github.com/NVIDIA/Megatron-LM/blob/92716597b685888ba06158362f931e46a83f7533/megatron/core/optimizer/distrib_optimizer.py)**. GitHub (`main` @ `92716597b6`), 2026. — `get_grad_norm_fp32` 标量平方和 `All-Reduce` 及 `DistributedOptimizer.get_grad_stats_parallel_group()` 通信组定义。
5. NVIDIA Megatron-LM. **[`megatron/training/training.py`](https://github.com/NVIDIA/Megatron-LM/blob/92716597b685888ba06158362f931e46a83f7533/megatron/training/training.py)**. GitHub (`main` @ `92716597b6`), 2026. — 原生训练入口中为 `config.finalize_model_grads_func` 注入默认 `finalize_model_grads` 的标准写法。
6. verl. **[`verl/workers/engine/megatron/utils/megatron_utils.py`](https://github.com/verl-project/verl/blob/f46cf8c2efbc6109a33facfcd563931bbd0764c8/verl/workers/engine/megatron/utils/megatron_utils.py)**. GitHub (`main` @ `f46cf8c2ef`), 2026. — 外部 RL 框架二次封装 Megatron-Core 时通过 `register_megatron_training_hooks` 注册 `finalize_model_grads_func` 的工程参考。
