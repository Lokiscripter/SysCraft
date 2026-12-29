---
title: "大规模 RL 训练精度定位方法论与分层排查流程"
subtitle: "宏观指标联动、四层配置基准对齐、Rollout 打桩隔离、Resharding 校验与单步逐算子首差定位"
date: "2026-12-19"
updated: "2026-12-29"
category: "craft-notes"
keywords: ["verl", "精度对齐", "训推一致性", "TorchTitan", "排障"]
summary: "大语言模型强化学习将推理采样、权重同步、reward 打分与策略梯度更新耦合在同一闭环中，单凭最终 Loss 曲线无法追溯数值异常来源。本文基于 verl、PyTorch、vLLM 与 TorchTitan 上游实现，说明低开销常驻信号、Rollout 打桩二分隔离与单步窗口逐算子定位的分层流程，并提供可复用脚本模板。"
featured: false
---

大语言模型强化学习（RL）后训练出现精度退化或数值发散时，定位难度高于预训练。预训练的数据流是单向闭合的，输入 batch 固定，前反向都在同一套训练引擎内完成。大规模 RL 的单步迭代则横跨五个环节：推理采样（Rollout）、跨引擎权重重分片（Resharding）、外部规则或沙箱打分、参考策略与策略模型前向重算，以及分布式反向更新。任一环节引入微小数值偏移，都会通过自回归采样和多步策略迭代不断放大。

直接抓全量张量做逐层比对会拖慢集群吞吐，也会把真实故障域淹没在日志噪声中。更高效的排查路径按漏斗逐层推进：先用低开销常驻指标定位首次偏离步，再通过四层配置基准与随机性锁定构造最小复现场景。接着用 Rollout 打桩切断采样随机性，将故障划分为推理与 Resharding 域或训练前反向域。最后只在锁定步开启 Hook，沿计算图二分定位首个数值分叉算子。

下文涉及的所有框架配置与源码机制均核对自公开上游主干：`verl-project/verl`（commit `f46cf8c2`）、`pytorch/torchtitan`（commit `429b33b9`）与 `vllm-project/vllm`（commit `0de17f47`）。

## 1. 为什么 RL 精度排查比预训练更难：从宏观指标判读入手

RL 精度问题难以归因，来自三层叠加效应。

第一是多引擎跨边界耦合。推理侧（vLLM / SGLang）与训练侧（FSDP2 / Megatron-LM）各自维护并行切分、算子内核与 KV Cache 调度。即使初始权重完全一致，两套引擎输出的 logprob 仍存在微小数值差异。

第二是采样随机性放大微小误差。自回归解码对 logits 排序敏感。某个位置 $10^{-3}$ 量级的数值扰动一旦翻转 argmax 或 top-p 边界，后续数百个生成 token 就会走上不同分支，导致双边 reward 曲线迅速分离。

第三是跨卡平均掩盖局部异常。分布式训练日志通常只打印跨 DP 平均后的标量 Loss。单个 rank 上的异常激活或 NaN 前兆会被均值稀释，等到全局发散时已经错过首次偏离窗口。

定位启动前，先统一核心监控指标的口径与收敛形态。下表按 `verl` 上游 `verl/trainer/ppo/rollout_corr_helper.py` 与 `core_algos.py` 核对：

| 指标 | 定义与上游计算口径 | 健康收敛形态 |
| :--- | :--- | :--- |
| `reward` / `acc` | reward 函数或验证集标准答案得分 | 随训练步数震荡上升，两者呈稳定正相关 |
| `entropy` | 策略分布信息熵 $H(\pi_\theta) = -\sum_v \pi_\theta(v)\log\pi_\theta(v)$ | 随收敛缓慢平滑下降并维持在正区间，不骤降至零 |
| `response_length` | 生成回复的有效 token 均值与分布 | 随任务复杂度合理伸缩，无大量截断或极短碎片回复 |
| `log_ppl_diff` | $\bar{\ell}_{\mathrm{rollout}} - \bar{\ell}_{\mathrm{train}} = \log(\mathrm{PPL}_{\mathrm{train}} / \mathrm{PPL}_{\mathrm{rollout}})$（见下方说明） | 长期贴近 $0$，波动幅度小且无单边持续漂移 |
| `ppl_ratio` | $\mathrm{mean}\!\left(\exp(\mathrm{log\_ppl\_diff})\right)$，衡量训练侧相对推理侧困惑度倍率 | 贴近 $1.0$，无持续单边抬升或剧烈尖峰 |
| `actor/ppo_kl` | 新旧策略间近似 KL 散度（`k1` 或 `k3` 估计量） | 控制在较小正区间内，无突发性数量级跃升 |
| `actor/pg_clipfrac` | 触发重要性采样比率裁剪（$1 \pm \varepsilon$）的 token 占比 | 稳定在低位区间，说明单步更新幅度受控 |
| `grad_norm` | 参数梯度全局 L2 范数 $\|\mathbf{g}\|_2$（裁剪前） | 数量级平稳，无频繁尖刺、归零或随 DP 规模异常抬升 |
| `global_max_loss` | 跨 DP rank 的单卡局部 Loss 最大值（TorchTitan 监控项） | 与 `global_avg_loss` 保持相近量级，无单卡离群尖峰 |

> [!NOTE] `log_ppl_diff` 的正负号口径与 `actor/ppo_kl` 首步非零现象
> 记序列有效 token 上的平均 logprob 为 $\bar{\ell} = \frac{1}{|y|}\sum_t \log p(y_t \mid x, y_{<t})$，对数困惑度为 $\log \mathrm{PPL} = -\bar{\ell}$。在 `verl` 上游 `compute_offpolicy_metrics` 中，`log_ppl_diff` 定义为 `mean_log_prob_rollout - mean_log_prob_training`，等价于 $\log \mathrm{PPL}_{\mathrm{train}} - \log \mathrm{PPL}_{\mathrm{rollout}}$。因此 `log_ppl_diff > 0`（对应 `ppl_ratio > 1.0`）表示**训练侧困惑度高于推理侧**，即训练侧对采样序列的置信度更低。开启该组指标需显式设置 `actor_rollout_ref.rollout.calculate_log_probs=True`。
>
> 在纯 on-policy 理论下，第 0 步第一个 mini-batch 的新旧策略一致，`ppo_kl` 应为 $0$。但当 `ppo_mini_batch_size < train_batch_size` 时，单个全局 step 内会连续执行多次参数更新。后续 mini-batch 的新策略相对 `old_log_probs` 已发生偏移，因此首步汇总日志中 `actor/ppo_kl` 出现微小非零值属于正常现象。

单个指标的波动信息有限。实战中应结合指标组合直接锁定可疑故障域：

| 异常指标组合 | 优先怀疑的故障域 | 第一步验证动作 |
| :--- | :--- | :--- |
| 首步生成即出现乱码、重复无意义字符或长度打满 | Weight Resharding 或权重加载映射错位 | 对比 `load_format=dummy` 与 `load_format=safetensors` 的首步输出 |
| `entropy` 迅速归零且 `grad_norm` 飙升、`log_ppl_diff` 剧烈偏离 | 训推数值不一致（算子误差、温度失配、MoE 路由翻转） | 开启 `calculate_log_probs=True`，观测 `log_ppl_diff`、`k3_kl` 与首 token logits 余弦相似度 |
| `pg_loss` 正常波动或下降，但 `reward` / `acc` 长期停滞 | reward 打分器 Bug、`response_mask` 错位或 advantage 归一化错误 | 固定同一批 `(prompt, response)` 单测打分器并抽检 `response_mask` 与 PAD 边界 |
| `grad_norm` 出现尖刺、`NaN/Inf` 或相对参考基准差一个数量级 | 训练侧前反向算子、混合精度溢出或 DP 梯度同步遗漏 | 打桩固定 Rollout Batch，分段核对 `old_log_probs`、`pg_loss` 与反向梯度 |
| `response_length` 骤增至上限或坍缩为极短片段 | 超长惩罚配置错误、`eos_token_id` 失配或采样参数异常 | 检查 Tokenizer 特殊 token、`max_response_length` 与 `overlong_buffer` 参数 |
| 相同配置下异常发生步数随机漂移、无法稳定复现 | 异步流竞态、内存越界踩踏或硬件静默错误（SDC） | 开启流同步（`CUDA_LAUNCH_BLOCKING=1`）或单步确定性重放（SDC Replay）复测 |

## 2. 排查前先固定变量：四层配置基准对齐与随机性锁定

开始耗时的张量抓包之前，先固定所有环境变量与超参。对照实验（例如新旧版本对比、不同并行策略对比或跨框架迁移）如果配置基准本身存在隐性差异，后续逐层比对只会输出噪声。

### 2.1 四层配置基准对齐检查表（按排查成本由低到高）

按以下四层依次核对，前两层通常在十分钟内即可排除大部分低级配置失配：

| 层级 | 核对项 | 典型隐性偏差来源 |
| :--- | :--- | :--- |
| **第 1 层：代码与运行环境** | 训练/推理仓库 commit SHA、PyTorch / CUDA / cuDNN / FlashAttention / vLLM / SGLang 版本、关键环境变量 | 不同版本默认的注意力后端、FP8 缩放策略或融合算子开关不一致 |
| **第 2 层：初始权重与 Tokenizer** | 初始 checkpoint 文件校验和（SHA-256）、`config.json`、`tokenizer_config.json`、`chat_template`、`eos_token_id` / `pad_token_id` | 权重转换脚本漏转 bias/layernorm，或 Chat Template 增减换行符导致首 token 分布偏移 |
| **第 3 层：数据顺序与输入预处理** | Parquet 输入文件校验、`data.shuffle=False`、`trainer.balance_batch` 开关、`data.max_prompt_length`、`data.filter_overlong_prompts`、`data.truncation` | `balance_batch=True` 会按样本 token 长度跨 DP rank 重排 batch，截断方向（`left` vs `right`）不一致也会改变 prompt 语义 |
| **第 4 层：算法、并行与优化器超参** | Batch 体系、并行切分拓扑、优化器与算法开关（详见下文） | 开启动态采样过滤（如 DAPO `filter_groups`）会在 reward 全同的分组触发额外重采样，打乱对齐步调 |

在 `verl` 的 `ppo_trainer.yaml` 配置中，对照实验最容易遗漏三组参数。

第一组是 batch 与微批口径。包括 `data.train_batch_size`、`data.gen_batch_size`、`actor_rollout_ref.rollout.n`、`actor_rollout_ref.actor.ppo_mini_batch_size`，以及静态微批 `ppo_micro_batch_size_per_gpu` 与动态打包 `use_dynamic_bsz` / `ppo_max_token_len_per_gpu`。一侧采用固定样本微批、另一侧采用动态 token 打包时，序列拼接长度与梯度累积步数都会变化，进而改变前向注意力和反向归约顺序。

第二组是并行切分拓扑。推理侧涉及 `tensor_model_parallel_size`、`data_parallel_size` 与 `pipeline_model_parallel_size`，训练侧涉及 `fsdp_config.fsdp_size` 或 Megatron `TP/PP/CP/EP`。并行切分会改变集合通信的归约树结构。跨拓扑对比时，应预期存在微小的浮点舍入差异。

第三组是算法与正则开关。包括 `algorithm.adv_estimator`、`actor_rollout_ref.actor.kl_loss_type`、`kl_loss_coef`、`entropy_coeff`、`grad_clip`、`optim.lr` 以及 `algorithm.filter_groups.enable`。精度对齐阶段务必设置 `algorithm.filter_groups.enable=False`，防止动态重采样打乱样本对齐。

### 2.2 在 `verl` + PyTorch + vLLM/SGLang 中锁定随机性

对齐配置基准后，需在训练和推理两侧同步锁定随机源，让异常在固定 step 稳定复现。

#### 在 Ray Worker 进程内设置 seed

`verl` 基于 Ray 调度分布式 Worker。Ray 集群启动时会把环境变量固化为只读快照。只在 driver 主入口调用 `torch.manual_seed` 不会传递到各 Actor 与 Rollout Worker。必须在 FSDP 或 Megatron Worker 的初始化路径，或通过 Ray `runtime_env` 注入环境变量，在每个进程内统一初始化 `random`、`numpy`、`torch` 与 CUDA RNG。

#### 启用 PyTorch 确定性算子开关

排查期间开启 `torch.use_deterministic_algorithms(True)`，并设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8` 约束 cuBLAS GEMM 使用确定性工作区。同时设置 `torch.backends.cudnn.benchmark = False` 与 `cudnn.deterministic = True`。如果模型调用 FlashAttention，将对应参数设为 `deterministic=True`，把反向 `atomicAdd` 归约切换为确定性分块归约。

#### 固定推理引擎采样与调度顺序

在 `verl` 中显式设置 `actor_rollout_ref.rollout.seed`（上游默认 `42`），并核对两侧 `temperature`、`top_p` 与 `top_k` 一致。执行单步强数值对齐时，可先切为贪婪采样 `temperature=0.0`，剥离多项式采样噪声。

推理引擎的多进程调度会放大动态拼批顺序的随机性。对齐 vLLM V1 引擎时，设置 `VLLM_ENABLE_V1_MULTIPROCESSING=0` 退回单进程调度。同时设置 `actor_rollout_ref.rollout.enforce_eager=True` 禁用 CUDA Graph 捕获与 padding，并按需关闭 `enable_prefix_caching=False` 与 `enable_chunked_prefill=False`，逐项排除调度干扰。若当前推理内核栈支持 batch-invariant 算子，可进一步设置 `VLLM_BATCH_INVARIANT=1` 压缩动态拼批误差。

### 2.3 确定性的物理边界：区分合法舍入与真实故障

即使锁定全部 seed 并开启确定性开关，跨引擎、跨并行拓扑的 RL 系统仍保留两类微小数值差异。

第一类来自浮点非结合律与并行归约顺序。IEEE 754 浮点加法满足 $(a + b) + c \neq a + (b + c)$。BF16 只有 7 位尾数，相对精度约 $2^{-7} \approx 7.8 \times 10^{-3}$。只要 TP All-Reduce、DP Reduce-Scatter 或 MoE token 重排改变了累加顺序，单层就会产生 $10^{-4}$ 至 $10^{-3}$ 量级的差异。

第二类来自 Batch Invariance 缺失。常规 GEMM 与 Split-K FlashAttention 内核会根据当前 batch size 或序列总长度选择不同的 tile 分块和归约树。在 Continuous Batching 下，同一条请求与不同并发请求拼入同一 batch 时，输出 logits 仍会出现最低有效位抖动。

因此，锁定随机性的目标是**稳定复现故障趋势与首次偏离步**，而不是在所有场景要求逐比特一致。如果锁定 seed 后异常仍在随机步数偶发出现，按以下两步区分根因：

1. 开启同步执行：设置 `CUDA_LAUNCH_BLOCKING=1`，或在关键阶段插入 `torch.cuda.synchronize()`。如果异常消失，重点排查异步 CUDA 流竞态、跨流张量复用未同步导致的内存踩踏，以及通信 buffer 提前释放问题。
2. 如果同步执行后仍出现不可复现分叉，参考 `pytorch/torchtitan` 上游 `torchtitan/observability/sdc_replayer.py` 执行**单步确定性重放**。在优化器步前保存 Python、CPU、CUDA RNG 状态及模型 buffer。执行一次完整前反向记录 Loss 与梯度签名，恢复快照后重复 1–2 次。相同输入与状态在同一张卡上跑出不同梯度签名时，问题即定界为非确定性算子残留或硬件静默数据损坏（SDC）。

## 3. 分层排障主流程：先隔离域，再二分算子

将监控、变量锁定、轨迹隔离与单步采集串联起来，可以得到遵循「低开销信号常驻、高开销采集按需」原则的四层排障漏斗。

![RL 训练精度排查的四层漏斗与决策分支](./assets/rl-precision-debugging-funnel.svg)

这套分层流程借鉴了 `pytorch/torchtitan` 上游的诊断解耦思路。`observability/metrics.py` 负责常驻监控 `global_avg_loss`、`global_max_loss` 与 `grad_norm`。`scripts/loss_compare.py` 负责步级轨迹比对。`activation_tracer.py` 基于 `torch.utils._debug_mode.DebugMode` 按需采集单步逐算子统计。针对 RL 的训推双域闭环，第 3 层加入了 **Rollout 打桩隔离**。

落到 RL 单步数据流上，在五个关键边界布置轻量数值探针 CP-1 至 CP-5，即可将绝大多数精度异常归类到具体模块：

![RL 单步数据流上的 5 个关键数值观测探针与故障域隔离](./assets/rl-rollout-training-isolation-checkpoints.svg)

下面按执行顺序展开四个排查步骤。

### Step 1：降本复现与时间边界锁定

在 32B/235B 大模型和百卡集群上直接做逐层比对，单次试错会消耗数小时。正式深采前，先沿两个维度压低复现成本。

#### 缩小配置规模

按顺序调小 `train_batch_size`、`gen_batch_size`、`rollout.n`、`max_prompt_length`、`max_response_length` 与总卡数，将单步耗时压到秒级、复现周期压到 10 分钟以内。需要注意：**缩小训练 DP 会推高单卡显存占用**。在 Megatron 分布式优化器或 FSDP 分片下，减少 DP 卡数会降低参数与优化器状态分片度，容易触发 OOM。只在显存余量充足时缩减训练 DP。否则优先缩减为 4–8 层调试模型，或换用同架构家族的 7B/30B 小尺寸模型替代 72B/235B。

#### 锁定首次偏离步 $t^*$

使用步级轨迹对比脚本（类似 `torchtitan/scripts/loss_compare.py`）比对参考运行 Reference 与待测运行 Target 每步的 `reward`、`pg_loss`、`grad_norm` 与 `log_ppl_diff`。脚本应拒绝缺失步与非有限值，精准定位**第一个超出阈值的全局步 $t^*$**。后续重型采集只覆盖步 $t^*$，必要时包含前一步 $t^*-1$，不从第 0 步起全程挂钩。

### Step 2：打桩解耦 Rollout 与 Training（轨迹重放）

拿到可复现的小规模配置后，立刻执行 **Rollout 打桩（Trajectory Caching & Replay）**。先将参考运行采集到的整批 Rollout 产物落盘，包括 `prompt_ids`、`response_ids`、`rollout_log_probs` 及元信息。再让参考端与待测端加载同一份缓存轨迹进入训练阶段。

这一步直接消除采样随机性，把故障域一分为二：

- 加载同一份轨迹后，若训练侧 `reward`、`old_log_probs`、`pg_loss` 或 `grad_norm` 明显偏离（如相对误差 $> 1\%$），故障落在**训练侧或打分器**，可直接跳过推理引擎。
- 加载同一份轨迹后训练侧完全对齐，故障则落在**推理侧、权重 Resharding 或训推数值不一致**。

在 `verl` 上游演进中，Rollout 打桩存在两代配置路径，排查前需先确认仓库版本。

#### V1 架构：`SkipManager`（核对自 `verl@f46cf8c2`）

在基于 TransferQueue 的 V1 训练器中，支持 `sync`、`colocate_async` 与 `separate_async` 三种模式。`verl/trainer/utils/skip/rollout_skip.py` 的 `RolloutTqSkip` 在 `StreamingDataloader.sample` 边界缓存和重放 `tq_batch.pt`：

```bash title="verl V1 SkipManager 轨迹缓存与重放参数"
# 首次运行（缓存缺失）：正常执行 rollout 并将第 1–3 步轨迹落盘
# 二次运行（缓存命中）：直接回放已保存轨迹并推进 dataloader 游标
skip.rollout_tq.enable=True \
skip.rollout_tq.dump_dir="/shared/verl_rollout_dump" \
'skip.rollout_tq.steps=[1,2,3]' \
skip.rollout_tq.action=cache
```

如需将某一步轨迹反复用于压测或单步排查，可将 `skip.rollout_tq.action` 改为 `repeat`。缓存子目录按 `{exp_name}_{project_name}/GBS{gbs}_N{n}_in{prompt_len}_out{response_len}` 自动隔离，防止不同超参实验串读。

#### V0 架构：PR `#2602` `RolloutSkip`

旧版 `RayPPOTrainer` 与 `RayDAPOTrainer` 使用 `actor_rollout_ref.rollout.skip_rollout=True` 和 `actor_rollout_ref.rollout.skip_dump_dir="/shared/verl_rollout_dump"` 启用轨迹缓存重放。

> [!WARNING] `dump_dir` 必须使用共享存储绝对路径
> Ray Worker 默认工作目录位于 `/tmp/ray/session_<id>/...` 临时路径下。传入 `./rollout_dump` 这类相对路径时，多节点或跨次运行会各自读写独立临时目录，导致缓存持续未命中。务必传入全部节点可读写的共享存储绝对路径，例如 NFS 或 Lustre 挂载路径。

### Step 3：推理侧精度对齐与 Resharding 权重校验

当故障定界在推理侧或首步即输出乱码时，按权重同步、引擎特性消融、首 token logits 三步推进。

#### 3.1 Weight Resharding 快速定界矩阵（CP-1）

在 `verl` 中，vLLM 与 SGLang 推理引擎默认使用 `actor_rollout_ref.rollout.load_format="dummy"` 初始化随机占位权重。首步启动前，训练侧经 Resharding 同步链路写入真实参数。通过对照 `dummy` 与 `safetensors`，两步就能区分权重同步错位与原始权重加载错误：

| 诊断步骤 | 对照操作 A | 对照操作 B | 对比首步推理输出 / 前向 logits | 定界结论 |
| :--- | :--- | :--- | :--- | :--- |
| **初诊：乱码判别** | `load_format=dummy`（走同步） | `load_format=safetensors`（直接加载） | A 乱码、B 正常 | **高概率 Resharding 缺陷**：存在部分参与计算的张量地址未绑定同步目标，或同步后处理漏覆盖 |
| **初诊：乱码判别** | `load_format=dummy` | `load_format=safetensors` | A 与 B 均乱码 | **原始权重或模型实现缺陷**：检查权重文件、Tokenizer 或推理侧模型结构适配 |
| **细诊 Step 1** | `load_format=safetensors`（走同步） | `load_format=dummy`（走同步） | 首步前向未对齐 | **Resharding 覆盖不全**：部分参数仍保留 `safetensors` 初始值或 `dummy` 随机值 |
| **细诊 Step 2** | `load_format=safetensors`（走同步） | `load_format=safetensors`（注释掉同步） | 首步前向未对齐 | **训练侧权重加载或转换缺陷**：检查 HF → Megatron/FSDP 权重映射（如 QKV/Gate-Up 拼接顺序） |

更直接的验证方式是在权重同步完成瞬间执行 **CP-1 参数校验和比对**。程序将训练侧按参数名聚合成的逻辑权重，与推理侧 `model.named_parameters()` 中的张量逐项计算 SHA-256、L2 范数和 `max_abs_diff`。正常情况下 BF16 同精度同步后的 `max_abs_diff` 应严格等于 `0.0`。任何非零差异或缺失参数名都能直接锁定对应层与分片切分轴。

#### 3.2 推理引擎常见数值差异源与首 Token Logits 对齐（CP-2）

确认权重一致后，如果推理侧仍偏离参考实现（如 HuggingFace 原生 `transformers` 前向或参考 GPU 基准），按顺序逐项关闭以下推理优化项做二分消融：

1. 核对 KV Cache 是否开启 FP8/INT8 量化，并确认计算 `dtype` 与训练侧一致。
2. 设置 `enforce_eager=True` 关闭 CUDA Graph。Graph 捕获会将小 batch padding 到固定桶尺寸，不同 batch 尺寸可能调度不同的 GEMM kernel 或归约分块。
3. 排查期设置 `enable_prefix_caching=False` 与 `enable_chunked_prefill=False`。Chunked Prefill 会改变注意力的在线 Softmax 归约次序，Prefix Caching 则会引入跨请求 KV 复用状态。
4. 核对 vLLM V1 采样器的 `logprobs_mode` 口径，并确认采样前 logits 已转为 `float32`。需区分 `raw_logprobs` 与 `processed_logprobs`：前者来自温度缩放、重复惩罚及 top-p/top-k 截断之前的原始 logits，后者来自变换后的分布。如果引擎上报截断前 logprob 却按截断后分布采样，CP-3 会出现系统性偏差。

固定上述选项后，输入同一条短 prompt。在 `lm_head` 输出处抓取**首个生成 token 的全词表 FP32 logits**（CP-2），并计算目标引擎与参考引擎的余弦相似度：

$$
\cos(\mathbf{z}_{\mathrm{ref}}, \mathbf{z}_{\mathrm{tgt}}) = \frac{\langle \mathbf{z}_{\mathrm{ref}}, \mathbf{z}_{\mathrm{tgt}} \rangle}{\|\mathbf{z}_{\mathrm{ref}}\|_2 \, \|\mathbf{z}_{\mathrm{tgt}}\|_2}
$$

如果首 token logits 余弦相似度低于 `0.999` 或 `max_abs_diff` 异常偏大，问题位于推理引擎前向算子，应进入单步逐层 Hook 排查。如果首 token 高度一致而长解码后半段才分叉，则重点检查 Decode 阶段的 PagedAttention、KV Cache 读写或 RoPE 位置偏移。

### Step 4：训练侧精度对齐与逐算子首差定位

打桩固定 Rollout Batch 后，若差异发生在训练阶段，沿单步数据流依次核对五个子段。

第一步校验 reward 打分器。提取同一批 `(solution_str, ground_truth)` 在参考端与待测端做单用例比对。数学规则打分常因正则解析或符号等价库版本差异分叉。代码沙箱打分常受超时阈值、并发资源争抢与解释器环境影响。模型打分 LLM-as-a-Judge 常因服务端点不一致或采样温度过高偏移。如果两条 reward 曲线长期分层（例如截距超过 `0.05`）且固定输入下得分不同，先修复打分器。

第二步排查训练优化开关。逐项对齐或临时关闭融合算子，包括 FlashAttention、Fused RMSNorm 与 MoE Permute Fusion。同时核对通信计算重叠开关 `overlap_grad_reduce`、`moe_shared_expert_overlap`，以及混合精度策略 `mixed_precision` 与 `mp_policy`。

第三步比对 `old_log_probs` 与 `ref_log_probs`（CP-3）。检查 Actor 与 Reference 模型在同一固定序列上的逐 token logprob。同时观察推理与训练之间的 `log_ppl_diff`，以及双边训练引擎间的 `max_abs_diff`。若 `old_log_probs` 已分叉，问题位于前向网络或词表并行交叉熵 `vocab_parallel_cross_entropy`。

第四步比对 advantage、`response_mask` 与 `pg_loss`（CP-4）。核对 Prompt 区间和左/右侧 Padding 区间在 `response_mask` 中严格置 `0`，且位置 $t$ 预测 $t+1$ 的自回归移位无偏移。同时核对 GRPO 组内均值与标准差归一化（含除零保护 $\epsilon$ 与 `unbiased=False`），以及 token-mean 与 sequence-mean 的聚合粒度。若 `pg_loss` 相对误差 $> 1\%$，进入前向逐层 Hook 比对。

第五步比对反向梯度、梯度归约与优化器更新（CP-5）。如果前向 `pg_loss` 对齐而 `grad_norm` 或下一步权重偏移，问题落在三个方向：反向算子、DP 梯度同步（如非流水线并行下遗漏 `finalize_model_grads_func`），或优化器状态精度（AdamW 一二阶矩 FP32 主权重与梯度裁剪口径）。

锁定具体阶段（推理前向、Actor 前向或 Actor 反向）和首次偏离步 $t^*$ 后，进入漏斗底层 L4。**只在步 $t^*$ 窗口内开启轻量统计采集，沿计算图二分定位首个分叉算子**。

此处可参考 `pytorch/torchtitan` 上游 `activation_tracer.py` 的实现方式。默认只采统计量与范数哈希，不落盘全量张量。对每个模块或算子的输入输出记录 `module_fqn`、`forward`/`backward` 阶段、形状、`dtype`、`mean`、`std`、`l2_norm`、`max_abs`、`has_nonfinite` 及 `norm_hash`。基于 `torch.utils._debug_mode.DebugMode`，该方案可无侵入穿透 `DTensor`、FSDP2、激活重计算与 `torch.compile`。

对比两份单步日志时，按算子执行拓扑序扫描，定位**第一个输入对齐但输出误差突然跃升的算子**。锁定该模块后，再单独导出这一层的完整输入、权重与输出张量，构造 20 行独立单测复现并修复算子。

## 4. 开源工具与精简可落地排查模板

以下三段脚本模板仅依赖标准 PyTorch 与开源分布式接口，可直接按需嵌入 `verl` 或自定义 RL 训练框架。

### 4.1 Worker 侧确定性初始化模板

在 Ray 分布式框架中，应在 FSDP 或 Megatron Worker 的 `__init__` 初始化入口调用确定性函数，并配合环境变量限制非确定性后端：

```python title="verl_determinism_setup.py"
import os
import random
import numpy as np
import torch


def enable_deterministic_worker(seed: int = 42, warn_only: bool = True) -> None:
    """在每个分布式 Worker 进程内锁定随机源与算子确定性。"""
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

> [!TIP] `warn_only=True` 的排障用法
> 部分稀疏索引算子（例如 `scatter_add_` 或部分 MoE 路由内核）在严格确定性模式下会直接抛 `RuntimeError`。排障初期先设 `warn_only=True`，既能将所有非确定性算子记录到日志中，又不阻断前向执行。拿到完整清单后再逐项决定是否替换内核。

### 4.2 Resharding 权重同步逐参数校验模板（CP-1）

在训练权重同步到推理引擎前后，对两侧同名参数计算指纹与最大绝对误差，可直接暴露名称映射遗漏、转置错误或未覆盖的 `dummy` 张量：

```python title="verify_resharding_weights.py"
import hashlib
from typing import Mapping
import torch


@torch.no_grad()
def tensor_fingerprint(t: torch.Tensor) -> dict[str, object]:
    """计算单个参数张量的轻量数值摘要与字节哈希。"""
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
    """对比同步后的训练侧与推理侧权重，返回所有不一致项。"""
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

### 4.3 单步窗口前反向 Hook 首差捕获器模板（CP-5 / L4）

只在锁定步 $t^*$ 内启用以下上下文管理器，记录各子模块前向输出与反向输入梯度的紧凑统计量，再按执行序扫描第一个超阈值的分叉点：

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
    """仅在目标 step 窗口内挂钩 nn.Module，采集前反向紧凑数值统计。"""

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
    """按执行拓扑序对比两份单步记录，返回首个数值分叉模块。"""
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

如需细化到单个 ATen 算子级别，例如区分同一模块内的 `mm`、`sdpa`、`silu` 与 `rmsnorm`，可将模块 Hook 替换为 PyTorch 原生 `torch.utils._debug_mode.DebugMode`。参考 TorchTitan 的 `activation_tracer.py`，在单步窗口内拦截每个算子并记录输入输出哈希。

## 5. 常见排查误区与站内延伸

一线排障中，以下五类误区最容易消耗集群机时。

#### 全程开启重型 Hook 或全量张量 Dump

从第 0 步开始保存全部层的完整张量会打满磁盘 I/O，把步时拖慢数十倍，也可能因显存布局改变掩盖异步竞态。正确顺序是先用常驻标量指标锁定 $t^*$，再重放步 $t^*$ 采集紧凑统计量，锁定具体层后再导出单个张量。

#### 只看训练末期 Reward，不追溯首个偏离步

强化学习具有强路径依赖。第 5 步出现的 $10^{-2}$ 级 logprob 偏差或单卡梯度异常，在第 100 步可能已演化为熵坍缩。对比两条训练曲线时，所有归因必须回到第一个产生统计显著偏离的步数 $t^*$。

#### 忽略 Tokenizer、Chat Template 与 `response_mask` 边界

如果 PAD token 混入 `pg_loss` 均值计算，或推理与训练在 `<|im_end|>`、`eos_token` 处差一位截断，Loss 曲线表面仍会下降，但梯度方向持续偏移。排查训练侧前，应先打印一条完整样本的 `(token_id, token_str, response_mask, old_log_prob, advantage)` 逐位核对。

#### 把有界的 off-policy 训推漂移误判为算子 Bug

只要推理与训练采用不同内核或存在异步权重滞后，就会出现温和且有界的 `log_ppl_diff`。工程上应结合 `ppl_ratio` 与 `k3_kl` 判断其是否在算法容忍带内。确认权重、掩码与算子无缺陷后，若长思维链或 MoE 场景下偏移仍放大方差，应转入算法与路由层修正，而非全链路追求高成本的逐比特对齐。

#### 忽视打分器与动态采样过滤的数据偏移

开启 `algorithm.filter_groups.enable=True` 后，只要某一轮因浮点抖动多过滤掉一条全对或全错样本，就会触发额外生成轮次，导致后续步的训练样本错位。集群高负载时代码沙箱的偶发超时也会表现成模型精度下滑。排查阶段应关闭动态重采样，并将打分器输入输出落盘固定验证。

定界到具体故障域与首个分叉算子后，可按对应专题继续深入：

- 若 CP-5 发现 `grad_norm` 随 DP 规模异常攀升且反向末尾缺失跨卡大张量通信，参考 [Megatron 非 PP 场景下 Grad Norm 随 DP 增大的根因排查](/post/megatron-non-pp-grad-norm-dp-scaling-debug)。
- 若 CP-3 确认根因属于训推分布偏移，或需评估 TIS / MIS / IcePop 与逐比特对齐的边界，参考 [logprob、重要性采样与 Bitwise 对齐](/post/rl-importance-ratio-grpo-variants-consistency)。
- 若在量化采样或异步 stale 权重下观察到持续的 Mean-Score Drift，参考 [Score Centering 与异步 RL Mean-Score Drift](/post/score-centering-off-policy-rl-gradient)。
- 若在 MoE 模型的 CP-3 探针中发现微小门控扰动触发离散 Top-$k$ 专家翻转并引发梯度发散，参考 [MoE 强化学习中的 Routing Replay（R2 / R3）](/post/moe-rl-routing-replay-r2-r3)。

## 参考文献

1. verl Authors. **[verl: Volcano Engine Reinforcement Learning for LLMs](https://github.com/verl-project/verl)** (`commit f46cf8c2`, 2026-12-18). — 本文核对的 `RolloutConfig`、`SkipManager`（`verl/trainer/utils/skip/rollout_skip.py`、`docs/advance/skip_manager.rst`）及 `compute_offpolicy_metrics`（`verl/trainer/ppo/rollout_corr_helper.py`）上游实现来源。
2. verl Contributors. **[PR #2602: feat: add rollout_skip to skip rollout by reusing previously generated sequences](https://github.com/volcengine/verl/pull/2602)**. GitHub, 2025. — `verl` V0 架构中 `skip_rollout` 轨迹缓存与重放打桩机制的原始设计参考。
3. PyTorch Team. **[TorchTitan: A PyTorch Native Library for Large Model Training](https://github.com/pytorch/torchtitan)** (`commit 429b33b9`, 2026-12-19). — 本文参考的四层诊断思路与上游组件：`observability/metrics.py`（`global_avg_loss` / `global_max_loss`）、`observability/sdc_replayer.py`（确定性重放 SDC 检测）、`scripts/loss_compare.py` 与基于 `DebugMode` 的 `activation_tracer.py`。
4. vLLM Team. **[vLLM: Easy, Fast, and Cheap LLM Serving](https://github.com/vllm-project/vllm)** (`commit 0de17f47`, 2026-12-19). — 本文核对的 `VLLM_ENABLE_V1_MULTIPROCESSING`、`VLLM_BATCH_INVARIANT` 及 V1 推理引擎采样器与调度特性参考。
5. PyTorch Documentation. **[Reproducibility — PyTorch Documentation](https://pytorch.org/docs/stable/notes/randomness.html)**. — PyTorch 确定性算法开关、`CUBLAS_WORKSPACE_CONFIG` 与跨硬件/并行归约非确定性边界的官方说明。
