---
title: "大规模 RL 训练精度定位方法论与分层排查流程"
subtitle: "从宏观指标联动、四层基线对齐与 Rollout 打桩隔离，到 Resharding 校验与单步窗口逐算子首差定位"
date: "2026-12-19"
updated: "2026-12-19"
category: "craft-notes"
keywords: ["verl", "精度对齐", "训推一致性", "TorchTitan", "排障"]
summary: "大语言模型强化学习将推理采样、权重同步、奖励打分与策略梯度更新耦合在同一闭环中，单凭最终 Loss 曲线难以追溯数值异常的源头。本文结合 verl、PyTorch、vLLM 与 TorchTitan 上游实现，梳理一套「低成本信号常驻、打桩二分隔离、单步窗口逐算子定位」的分层排障流程与可复用脚本模板。"
featured: false
---

大语言模型强化学习（RL）后训练出现精度退化或数值发散时，排查难度远高于预训练。预训练的数据流是单向闭合的，输入批数据固定，前反向都在同一套训练引擎内完成；而大规模 RL 的单步迭代横跨推理采样（Rollout）、跨引擎权重重分片（Resharding）、外部规则或沙箱打分、参考策略与策略模型前向重算，以及分布式反向更新五个环节。任一环节引入微小数值偏移，都会通过自回归采样与多步策略迭代不断放大。

直接抓全量张量做逐层比对既拖垮集群吞吐，也容易掩盖真正的故障域。工程上更高效的路径是按漏斗逐层收敛：先用常驻低开销指标定位首次偏离步，再通过四层基线与随机性收口拿到可复现的最小场景，接着用 Rollout 打桩切断采样随机性，把故障一分为二（推理与 Resharding 域 vs 训练前反向域），最后只在锁定步上开启 Hook 沿计算图二分定位首个数值分叉算子。

下文所有框架配置与源码机制均核对自公开上游主干：`verl-project/verl`（commit `f46cf8c2`）、`pytorch/torchtitan`（commit `429b33b9`）与 `vllm-project/vllm`（commit `0de17f47`）。

## 1. 为什么 RL 精度排查比预训练更难：从宏观指标判读入手

RL 精度问题难以归因，主要来自三层叠加效应：

1. **多引擎跨边界耦合**：推理侧（vLLM / SGLang）与训练侧（FSDP2 / Megatron-LM）各自维护并行切分、算子内核与 KV Cache 调度。即使初始权重一致，两套引擎的对数概率也存在天然微小差异。
2. **采样随机性放大微小误差**：自回归解码对 logits 排序敏感。某个位置 $10^{-3}$ 量级的数值扰动一旦翻转 argmax 或 Top-$p$ 边界，后续数百个生成 token 就会走上完全不同的分支，使双边 Reward 曲线迅速脱钩。
3. **跨卡平均掩盖局部异常**：分布式训练日志常只打印跨 DP 平均后的标量 Loss，单个 rank 上的异常激活或 NaN 前兆在均值中被稀释，等到全局发散时已经错过最佳排查窗口。

定位启动前，先建立核心监控指标的口径与联动判读表。以下指标口径按 `verl` 上游 `verl/trainer/ppo/rollout_corr_helper.py` 与 `core_algos.py` 核对：

| 指标 | 定义与上游计算口径 | 健康收敛形态 |
| :--- | :--- | :--- |
| `reward` / `acc` | 奖励函数或验证集标准答案得分 | 随训练步数震荡上升，两者呈稳定正相关 |
| `entropy` | 策略分布信息熵 $H(\pi_\theta) = -\sum_v \pi_\theta(v)\log\pi_\theta(v)$ | 随收敛缓慢平滑下降并维持在正区间，不骤降至零 |
| `response_length` | 生成回复的有效 token 均值与分布 | 随任务复杂度合理伸缩，无大量截断或极短碎片回复 |
| `log_ppl_diff` | $\bar{\ell}_{\mathrm{rollout}} - \bar{\ell}_{\mathrm{train}} = \log(\mathrm{PPL}_{\mathrm{train}} / \mathrm{PPL}_{\mathrm{rollout}})$（见下方说明） | 长期贴近 $0$，波动幅度小且无单边持续漂移 |
| `ppl_ratio` | $\mathrm{mean}\!\left(\exp(\mathrm{log\_ppl\_diff})\right)$，衡量训练侧相对推理侧困惑度倍率 | 贴近 $1.0$，无持续单边抬升或剧烈尖峰 |
| `actor/ppo_kl` | 新旧策略间近似 KL 散度（`k1` 或 `k3` 估计量） | 控制在较小正区间内，无突发性数量级跃升 |
| `actor/pg_clipfrac` | 触发重要性采样比率裁剪（$1 \pm \varepsilon$）的 token 占比 | 稳定在低位区间，说明单步更新幅度受控 |
| `grad_norm` | 参数梯度全局 L2 范数 $\|\mathbf{g}\|_2$（裁剪前） | 数量级平稳，无频繁尖刺、归零或随 DP 规模异常抬升 |
| `global_max_loss` | 跨 DP rank 的单卡局部 Loss 最大值（TorchTitan 监控范式） | 与 `global_avg_loss` 保持相近量级，无单卡离群尖峰 |

> [!NOTE] `log_ppl_diff` 的正负号口径与 `actor/ppo_kl` 首步非零现象
> 记序列有效 token 上的平均对数概率为 $\bar{\ell} = \frac{1}{|y|}\sum_t \log p(y_t \mid x, y_{<t})$，则对数困惑度为 $\log \mathrm{PPL} = -\bar{\ell}$。在 `verl` 上游 `compute_offpolicy_metrics` 中，`log_ppl_diff` 定义为 `mean_log_prob_rollout - mean_log_prob_training`，等价于 $\log \mathrm{PPL}_{\mathrm{train}} - \log \mathrm{PPL}_{\mathrm{rollout}}$。因此 `log_ppl_diff > 0`（对应 `ppl_ratio > 1.0`）表示**训练侧困惑度高于推理侧**，即训练侧对采样序列的置信度低于推理侧。开启该组指标需显式配置 `actor_rollout_ref.rollout.calculate_log_probs=True`。
>
> 另外，纯 On-Policy 理论下第 0 步第一个 mini-batch 的新旧策略完全一致，`ppo_kl` 应为 $0$。但当 `ppo_mini_batch_size < train_batch_size` 时，单个全局 step 内会连续执行多次参数更新，后续 mini-batch 的新策略已相对 `old_log_probs` 发生偏移，因此首步汇总日志中 `actor/ppo_kl` 显示微小非零值属于正常行为。

单个指标的波动信息量有限，实操中应通过指标组合直接锁定可疑故障域：

| 异常指标组合 | 优先怀疑的故障域 | 第一步验证动作 |
| :--- | :--- | :--- |
| 首步生成即出现乱码、重复无意义字符或长度打满 | Weight Resharding 或权重加载映射错位 | 对比 `load_format=dummy` 与 `load_format=safetensors` 的首步输出 |
| `entropy` 迅速归零且 `grad_norm` 飙升、`log_ppl_diff` 剧烈偏离 | 训推数值不一致（算子误差、温度失配、MoE 路由翻转） | 开启 `calculate_log_probs=True`，观测 `log_ppl_diff`、`k3_kl` 与首 token logits 余弦相似度 |
| `pg_loss` 正常波动或下降，但 `reward` / `acc` 长期停滞 | 奖励打分器 Bug、`response_mask` 错位或 Advantage 归一化错误 | 固定同一批 `(prompt, response)` 单测打分器并抽检 `response_mask` 与 PAD 边界 |
| `grad_norm` 出现尖刺、`NaN/Inf` 或相对参考基线差一个数量级 | 训练侧前反向算子、混合精度溢出或 DP 梯度同步遗漏 | 打桩固定 Rollout Batch，分段核对 `old_log_probs`、`pg_loss` 与反向梯度 |
| `response_length` 骤增至上限或坍缩为极短片段 | 超长惩罚配置错误、`eos_token_id` 失配或采样参数异常 | 检查 Tokenizer 特殊 token、`max_response_length` 与 `overlong_buffer` 参数 |
| 相同配置下异常发生步数随机漂移、无法稳定复现 | 异步流竞态、内存越界踩踏或硬件静默错误（SDC） | 开启流同步（`CUDA_LAUNCH_BLOCKING=1`）或单步确定性重放（SDC Replay）复测 |

## 2. 排查前先收口变量：四层基线对齐与随机性锁定

在进入耗时较长的张量抓包之前，先完成变量收口。对照实验（例如新旧版本对比、不同并行策略对比、不同框架迁移对比）如果基线本身存在隐性差异，后续所有逐层比对都会沦为无效噪声。

### 2.1 四层基线对齐 Checklist（按排查成本由低到高）

按以下四层依次核对，通常前两层在十分钟内即可排除大部分低级配置失配：

| 层级 | 核对项 | 典型隐性偏差来源 |
| :--- | :--- | :--- |
| **第 1 层：代码与运行环境** | 训练/推理仓库 commit SHA、PyTorch / CUDA / cuDNN / FlashAttention / vLLM / SGLang 版本、关键环境变量 | 不同版本默认的注意力后端、FP8 缩放策略或融合算子开关不一致 |
| **第 2 层：初始权重与 Tokenizer** | 初始 checkpoint 文件校验和（SHA-256）、`config.json`、`tokenizer_config.json`、`chat_template`、`eos_token_id` / `pad_token_id` | 权重转换脚本漏转 bias/layernorm、Chat Template 多出或缺少换行符导致首 token 分布偏移 |
| **第 3 层：数据顺序与输入预处理** | Parquet 输入文件校验、`data.shuffle=False`、`trainer.balance_batch` 开关、`data.max_prompt_length`、`data.filter_overlong_prompts`、`data.truncation` | `balance_batch=True` 会按样本 token 长度跨 DP rank 重排 batch；截断方向（`left` vs `right`）不一致直接改变 prompt 语义 |
| **第 4 层：算法、并行与优化器超参** | Batch 体系、并行切分拓扑、优化器与算法开关（详见下表） | 开启动态采样过滤（如 DAPO `filter_groups`）会在奖励全同组时触发额外重采样，彻底打乱对齐步调 |

在 `verl` 的 `ppo_trainer.yaml` 配置体系中，对齐对照实验时最容易遗漏的参数集中在三组：

- **Batch 与微批口径**：`data.train_batch_size`、`data.gen_batch_size`、`actor_rollout_ref.rollout.n`、`actor_rollout_ref.actor.ppo_mini_batch_size`，以及静态微批 `ppo_micro_batch_size_per_gpu` 与动态 token 打包 `use_dynamic_bsz` / `ppo_max_token_len_per_gpu`。若两侧一个用固定样本数微批、另一个用动态 token 打包，由于序列拼接长度和梯度累积步数不同，前向注意力和反向归约顺序都会变化。
- **并行切分拓扑**：推理侧 `tensor_model_parallel_size`、`data_parallel_size`、`pipeline_model_parallel_size`，训练侧 `fsdp_config.fsdp_size` 或 Megatron `TP/PP/CP/EP`。切分方式改变通信归约树结构，跨拓扑对齐时应预期存在微小的浮点舍入差异。
- **算法与正则开关**：`algorithm.adv_estimator`、`actor_rollout_ref.actor.kl_loss_type`、`kl_loss_coef`、`entropy_coeff`、`grad_clip`、`optim.lr`，以及 `algorithm.filter_groups.enable`。精度对齐阶段务必设置 `algorithm.filter_groups.enable=False`，避免动态重采样引入额外数据偏移。

### 2.2 在 `verl` + PyTorch + vLLM/SGLang 中锁定随机性

基线对齐后，需要在训练和推理两侧同时收口随机源，让异常现象能够在固定 step 复现：

1. **在 Ray Worker 进程内部设置随机种子**：`verl` 基于 Ray 调度分布式 Worker。Ray 集群启动时会把环境变量固化为只读快照，仅在 driver 主入口调用 `torch.manual_seed` 不会传递到各 Actor/Rollout Worker 进程中。必须在 Worker 初始化路径（如 FSDP Worker、Megatron Worker 初始化函数）或通过 Ray `runtime_env` 注入环境变量并统一初始化 `random`、`numpy`、`torch` 与 CUDA RNG。
2. **启用 PyTorch 确定性算子开关**：在排查期间开启 `torch.use_deterministic_algorithms(True)`，设置环境变量 `CUBLAS_WORKSPACE_CONFIG=:4096:8`（约束 cuBLAS GEMM 走确定性工作区），关闭 `torch.backends.cudnn.benchmark = False` 并开启 `cudnn.deterministic = True`。若模型调用 FlashAttention，将对应配置切到 `deterministic=True`（其反向 atomicAdd 归约会切换为确定性分块归约）。
3. **收口推理引擎随机性与调度抖动**：
   - 在 `verl` 中显式固定 `actor_rollout_ref.rollout.seed`（上游默认 `42`），并确保两侧 `temperature`、`top_p`、`top_k` 完全一致；做单步数值强对齐时可先切为贪婪采样（`temperature=0.0`），彻底剥离多项式采样噪声。
   - 推理引擎的多进程调度会放大批处理拼包顺序的随机性。在 vLLM V1 引擎对齐排查时，可设置 `VLLM_ENABLE_V1_MULTIPROCESSING=0` 退回单进程调度，同时设置 `actor_rollout_ref.rollout.enforce_eager=True` 禁用 CUDA Graph 捕获与 padding，并按需关闭 `enable_prefix_caching=False` 与 `enable_chunked_prefill=False`，逐项排除调度特性对数值的干扰。
   - 若当前推理内核栈支持 batch-invariant 算子，可在 vLLM 中设置 `VLLM_BATCH_INVARIANT=1` 进一步压缩因请求动态拼批带来的误差。

### 2.3 确定性的物理边界：区分合法舍入与真实故障

即便锁定全部随机种子并打开确定性开关，跨引擎、跨并行拓扑的 RL 系统依然存在不可完全消除的微小数值差异：

- **浮点非结合律与并行归约顺序**：IEEE 754 浮点加法满足 $(a + b) + c \neq a + (b + c)$。BF16 仅有 7 位尾数（约 $2^{-7} \approx 7.8 \times 10^{-3}$ 相对精度），TP All-Reduce、DP Reduce-Scatter 或 MoE token 重排只要改变累加顺序，就会产生 $10^{-4}$ 至 $10^{-3}$ 量级的单层差异。
- **Batch Invariance 缺失**：常规 GEMM 与 Split-K FlashAttention 内核会根据当前 batch size 或序列总长度选择不同的 tile 分块和归约树。在 Continuous Batching 下，同一条请求随不同并发请求拼入同一 batch，输出的 logits 仍会出现最低有效位抖动。

因此，确定性锁定的目标**在于稳定复现故障趋势与首偏步**，而非在所有场景强求逐比特一致。如果锁定随机性后异常仍然在随机步数偶发出现，按以下两步区分根因：

1. 开启同步执行（`CUDA_LAUNCH_BLOCKING=1` 或在关键阶段插入 `torch.cuda.synchronize()`）。若异常随之消失，重点排查异步 CUDA 流竞态、跨流张量复用未同步导致的内存踩踏，以及通信 buffer 提前释放问题。
2. 若同步执行后仍偶发不可复现分叉，参考 `pytorch/torchtitan` 上游 `torchtitan/observability/sdc_replayer.py` 的思路执行**单步确定性重放（Deterministic Replay）**：在优化器步前保存 Python/CPU/CUDA RNG 状态与模型 buffer，完整执行一次前反向记录 Loss 与梯度签名，恢复快照后重复执行 1–2 次。如果完全相同输入与状态在同一张卡上跑出不同梯度签名，即可将问题定界为非确定性算子残留或硬件静默数据损坏（SDC）。

## 3. 分层排障主流程：先隔离域，再二分算子

将上述监控、收口、隔离与深采串联起来，就得到一套遵循「便宜信号常驻、昂贵采集按需」原则的四层排障漏斗。

![RL 训练精度排查的四层漏斗与决策分支](./assets/rl-precision-debugging-funnel.svg)

这套分层设计吸收了 `pytorch/torchtitan` 上游的诊断解耦思想（`observability/metrics.py` 负责低开销监控 `global_avg_loss` / `global_max_loss` / `grad_norm`，`scripts/loss_compare.py` 负责步级精确轨迹比对，`activation_tracer.py` 基于 `torch.utils._debug_mode.DebugMode` 按需采集单步逐算子统计），并针对 RL 特有的训推双域结构，在第 3 层插入 **Rollout 打桩隔离**。

将排查视角落到 RL 单步数据流上，只需在五个边界布置轻量观测探针（CP-1 至 CP-5），即可把绝大多数精度异常准确归类：

![RL 单步数据流上的 5 个关键数值观测探针与故障域隔离](./assets/rl-rollout-training-isolation-checkpoints.svg)

下面按执行顺序拆解四个关键步骤。

### Step 1：降本复现与时间边界锁定

在大模型（如 32B/235B）和百卡集群上直接做逐层比对，单次试错耗时数小时。正式深采前，先沿两个维度压缩复现成本：

1. **收缩配置规模**：按顺序调小 `train_batch_size`、`gen_batch_size`、`rollout.n`、`max_prompt_length`、`max_response_length` 以及总卡数，争取把单步耗时压到秒级、故障复现周期压到 10 分钟以内。需要注意：**缩小训练 DP 会提高单卡显存占用**——在 Megatron 分布式优化器或 FSDP 分片下，减少 DP 卡数会直接降低参数与优化器状态的分片度，容易触发 OOM；仅在显存余量充足时缩减训练 DP，否则优先缩减模型层数（如 4–8 层调试模型）或更换同构小尺寸模型（如同一架构家族的 7B/30B 替代 72B/235B）。
2. **锁定首次偏离步 $t^*$**：用步级轨迹对比脚本（类似 `torchtitan/scripts/loss_compare.py`）对比参考运行（Reference）与待测运行（Target）的每步 `reward`、`pg_loss`、`grad_norm` 与 `log_ppl_diff`，拒绝缺失步与非有限值，精准定位**第一个超出阈值的全局步 $t^*$**。后续所有重型采集只针对步 $t^*$（必要时包含其前一步 $t^*-1$），绝不从第 0 步起全程挂钩。

### Step 2：打桩解耦 Rollout 与 Training（轨迹重放）

定位到可复现的小规模配置后，立刻执行最关键的二分动作——**Rollout 打桩（Trajectory Caching & Replay）**。核心操作是将参考运行采集到的整批 Rollout 产物（`prompt_ids`、`response_ids`、`rollout_log_probs` 及配套元信息）持久化落盘，再让参考端与待测端加载完全同一份缓存轨迹进入训练阶段。

这一步直接切断采样随机性，立刻把故障域一分为二：

- 加载同一份轨迹后，若训练侧 `reward`、`old_log_probs`、`pg_loss` 或 `grad_norm` 出现明显偏离（例如相对误差 $> 1\%$），问题落在**训练侧或打分器**，可直接跳过推理引擎专注排查训练链路。
- 加载同一份轨迹后训练侧完全对齐，则问题落在**推理侧、权重 Resharding 或训推数值不一致**。

在 `verl` 上游演进中，Rollout 打桩经历了两代配置路径，排查时需核对仓库版本：

- **最新 V1 架构（`SkipManager`，核对自 `verl@f46cf8c2`）**：在基于 TransferQueue 的 V1 训练器（支持 `sync`、`colocate_async`、`separate_async`）中，打桩由 `verl/trainer/utils/skip/rollout_skip.py`（`RolloutTqSkip`）接管，通过 `StreamingDataloader.sample` 边界缓存和重放 `tq_batch.pt`：

```bash title="verl V1 SkipManager 轨迹缓存与重放参数"
# 首次运行（缓存缺失）：正常执行 rollout 并将第 1–3 步轨迹落盘
# 二次运行（缓存命中）：直接回放已保存轨迹并推进 dataloader 游标
skip.rollout_tq.enable=True \
skip.rollout_tq.dump_dir="/shared/verl_rollout_dump" \
'skip.rollout_tq.steps=[1,2,3]' \
skip.rollout_tq.action=cache
```

  当需要将某一步轨迹反复用于压测或单步排查时，可将 `skip.rollout_tq.action` 改为 `repeat`。缓存子目录自动按 `{exp_name}_{project_name}/GBS{gbs}_N{n}_in{prompt_len}_out{response_len}` 隔离，防止不同超参实验串读。

- **历史 V0 架构（PR #2602 `RolloutSkip`）**：旧版 `RayPPOTrainer` / `RayDAPOTrainer` 使用 `actor_rollout_ref.rollout.skip_rollout=True` 与 `actor_rollout_ref.rollout.skip_dump_dir="/shared/verl_rollout_dump"`。

> [!WARNING] `dump_dir` 必须使用共享存储绝对路径
> Ray Worker 的默认工作目录通常位于 `/tmp/ray/session_<id>/...` 临时目录。如果给 `dump_dir` 传入相对路径（如 `./rollout_dump`），多节点或跨次运行会各自读写不同临时路径，导致缓存始终未命中。务必传入各节点均可读写的绝对路径（如 NFS/Lustre 挂载路径）。

### Step 3：推理侧精度对齐与 Resharding 权重校验

若问题定界在推理侧或首步即出现乱码，按「权重同步 → 引擎特性 → 首 token logits」三步推进。

#### 3.1 Weight Resharding 快速定界矩阵（CP-1）

在 `verl` 中，vLLM/SGLang 推理引擎默认使用 `actor_rollout_ref.rollout.load_format="dummy"` 初始化随机占位权重，启动首步前再由训练侧通过 Resharding 权重同步链路覆盖真实参数。利用 `dummy` 与 `safetensors` 的对照实验，两步就能把「权重同步错位」与「原始权重加载错误」彻底拆开：

| 诊断步骤 | 对照操作 A | 对照操作 B | 对比首步推理输出 / 前向 logits | 定界结论 |
| :--- | :--- | :--- | :--- | :--- |
| **初诊：乱码判别** | `load_format=dummy`（走同步） | `load_format=safetensors`（直接加载） | A 乱码、B 正常 | **高概率 Resharding 缺陷**：存在部分参与计算的张量地址未绑定同步目标，或同步后处理漏覆盖 |
| **初诊：乱码判别** | `load_format=dummy` | `load_format=safetensors` | A 与 B 均乱码 | **原始权重或模型实现缺陷**：检查权重文件、Tokenizer 或推理侧模型结构适配 |
| **细诊 Step 1** | `load_format=safetensors`（走同步） | `load_format=dummy`（走同步） | 首步前向未对齐 | **Resharding 覆盖不全**：部分参数仍保留 `safetensors` 初始值或 `dummy` 随机垃圾值 |
| **细诊 Step 2** | `load_format=safetensors`（走同步） | `load_format=safetensors`（注释掉同步） | 首步前向未对齐 | **训练侧权重加载或转换缺陷**：检查 HF → Megatron/FSDP 权重映射（如 QKV/Gate-Up 拼接顺序） |

除对照实验外，更直接的手段是在权重同步完成瞬间执行 **CP-1 参数校验和比对**：把训练侧逻辑权重（按参数名聚合完整张量）与推理侧实际挂在 `model.named_parameters()` 上的张量逐项计算 SHA-256 或 L2 范数 / `max_abs_diff`。正常情况下 BF16 同精度同步后的 `max_abs_diff` 应严格为 `0.0`；一旦出现非零或缺失参数名，即可秒级定位到具体层和分片切分轴。

#### 3.2 推理引擎常见数值差异源与首 Token Logits 对齐（CP-2）

确认权重严格一致后，如果推理侧仍与参考实现（例如 HuggingFace 原生 `transformers` 前向，或参考 GPU 基线）存在偏离，逐一关闭以下推理优化项做二分消融：

1. **KV Cache 量化与数据类型**：核对 KV Cache 是否开启 FP8/INT8 量化，以及计算 `dtype` 是否与训练侧一致。
2. **CUDA Graph 与动态 Padding**：设置 `enforce_eager=True` 关闭 CUDA Graph。Graph 捕获会将小 batch padding 到固定桶大小，不同 batch 尺寸可能触发不同的 GEMM kernel 或归约分块。
3. **Prefix Caching 与 Chunked Prefill**：排查期设置 `enable_prefix_caching=False` 与 `enable_chunked_prefill=False`。Chunked Prefill 会拆分 Attention 的在线 Softmax 归约次序，前缀缓存则会引入跨请求 KV 复用状态。
4. **Sampler `logprobs_mode` 口径**：在 vLLM V1 采样器中，需区分 `raw_logprobs`（施加温度缩放、重复惩罚与 Top-$p$/Top-$k$ 截断之前的原始 logits logprob）与 `processed_logprobs`（变换之后的 logprob），同时确认采样前 logits 是否已转换为 `float32`。如果推理侧上报截断前 logprob 而实际按截断后分布采样，CP-3 必然出现系统性偏差。

收口引擎选项后，送入同一条短 prompt，在模型 `lm_head` 输出处抓取**首个生成 token 的全词表 FP32 logits**（CP-2），计算目标引擎与参考引擎的余弦相似度：

$$
\cos(\mathbf{z}_{\mathrm{ref}}, \mathbf{z}_{\mathrm{tgt}}) = \frac{\langle \mathbf{z}_{\mathrm{ref}}, \mathbf{z}_{\mathrm{tgt}} \rangle}{\|\mathbf{z}_{\mathrm{ref}}\|_2 \, \|\mathbf{z}_{\mathrm{tgt}}\|_2}
$$

若首 token logits 余弦相似度低于 `0.999`（或 `max_abs_diff` 异常偏大），直接锁定推理引擎前向算子，进入单步逐层 Hook 排查；若首 token 高度一致但长解码序列后半段分叉，则重点排查 Decode 阶段的 PagedAttention / KV Cache 读写或 RoPE 位置偏移。

### Step 4：训练侧精度对齐与逐算子首差定位

打桩固定 Rollout Batch 后，若差异出现在训练阶段，沿单步数据流按 **5 个子段依次排查**，不跳步：

1. **校验奖励打分器（Reward Scorer）**：提取同一批 `(solution_str, ground_truth)`，在参考端与待测端执行单用例比对。数学规则打分常见于正则解析与符号等价库版本差异；代码沙箱打分常见于超时阈值、并发资源争抢与解释器环境差异；模型打分（LLM-as-a-Judge）常见于服务端点不一致或采样温度过高。若两条 Reward 曲线长期分层（例如截距稳定超过 `0.05`）且固定输入下打分结果不同，先修打分器再谈模型精度。
2. **排查优化特性差异**：逐项对齐或临时关闭训练侧专属优化开关，包括融合算子（FlashAttention、Fused RMSNorm、MoE Permute Fusion）、通信计算重叠（如 `overlap_grad_reduce`、`moe_shared_expert_overlap`）与混合精度策略（`mixed_precision` / `mp_policy`）。
3. **比对 `old_log_probs` 与 `ref_log_probs`（CP-3）**：检查 Actor 与 Reference 模型在相同固定序列上的逐 token 对数概率。此时同时核对 `log_ppl_diff`（推理 vs 训练）与双边训练引擎之间的 `max_abs_diff`。如果 `old_log_probs` 已出现分叉，问题就在前向网络或词表并行交叉熵（`vocab_parallel_cross_entropy`）实现中。
4. **比对 Advantage、`response_mask` 与 `pg_loss`（CP-4）**：确认 Prompt 区间和右侧/左侧 Padding 区间在 `response_mask` 中严格置 `0`，且自回归一位错位（position $t$ 预测 $t+1$）无偏移；核对 GRPO 组内均值/标准差归一化（含除零保护 $\epsilon$ 与无偏/有偏方差口径 `unbiased=False`）以及 Loss 聚合粒度（token-mean vs sequence-mean）。若 `pg_loss` 相对误差 $> 1\%$，进入前向逐层 Hook 比对。
5. **比对反向梯度、梯度归约与优化器更新（CP-5）**：若前向 `pg_loss` 对齐但 `grad_norm` 或下一步权重出现偏移，问题落在反向算子、DP 梯度同步（例如非流水线并行下 `finalize_model_grads_func` 遗漏）或优化器状态精度（AdamW 一二阶矩 FP32 主权重维护与梯度裁剪口径）。

当定位缩小到具体阶段（推理前向、Actor 前向或 Actor 反向）和具体首偏步 $t^*$ 后，进入漏斗底层（L4）：**仅在步 $t^*$ 窗口内开启轻量统计采集，沿计算图二分定位首个分叉算子**。

此处可直接借鉴 `pytorch/torchtitan` 上游 `activation_tracer.py` 的工程范式：

- **默认只采统计量与范数哈希，不落盘全量张量**：对每个模块或算子的输入输出记录 `module_fqn`、执行阶段（`forward` / `backward`）、形状、`dtype`、`mean`、`std`、`l2_norm`、`max_abs`、`has_nonfinite` 以及 `norm_hash`（基于 `torch.utils._debug_mode.DebugMode` 可无侵入穿透 `DTensor`、FSDP2、激活重计算与 `torch.compile`）。
- **按执行序找首个分叉点**：对比两份单步日志时，按算子执行拓扑序扫描，找到**第一个「输入完全对齐（或误差极小），但输出误差突然跃升」的算子**。一旦定位到该模块，再单独导出这一层的完整输入、权重与输出张量，构造 20 行独立单测即可稳定复现并提交算子修复。

## 4. 开源工具与精简可落地排查模板

以下给出三段基于标准 PyTorch 与开源分布式接口的轻量脚本模板，不依赖任何私有诊断库，可直接按需嵌入 `verl` 或自定义 RL 训练框架。

### 4.1 Worker 侧确定性初始化模板

在 Ray 分布式框架中，应在 Worker 进程初始化入口（例如 FSDP/Megatron Worker 的 `__init__`）调用确定性锁函数，并配合环境变量禁用非确定性后端：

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
> 部分稀疏索引算子（如 `scatter_add_` 或部分 MoE 路由内核）在 PyTorch 严格模式下会直接抛 `RuntimeError`。排障初期先设 `warn_only=True`，既能把非确定性算子清单打印到日志中，又不阻断前向跑通；确认清单后再逐项评估是否需要替换为确定性内核。

### 4.2 Resharding 权重同步逐参数校验模板（CP-1）

在训练权重同步到推理引擎前后，对两侧同名参数计算指纹与最大绝对误差，可立刻暴露名称映射遗漏、转置错误或未覆盖的 `dummy` 张量：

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

只在锁定步 $t^*$ 内启用该上下文管理器，记录每个子模块前向输出与反向输入梯度的紧凑统计量，再按执行序找出第一个超阈值的分叉点：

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

若需要细化到单个 ATen 算子级别（例如区分同一模块内的 `mm`、`sdpa`、`silu` 与 `rmsnorm`），可将上述模块 Hook 进一步替换为 PyTorch 原生 `torch.utils._debug_mode.DebugMode`（如 TorchTitan 的 `activation_tracer.py`），在单步窗口内无侵入拦截每个算子并记录输入输出哈希。

## 5. 常见误区与站内延伸

一线排障中，以下五类误区最容易浪费集群机时：

1. **全程开启重型 Hook 或全量张量 Dump**：从第 0 步开始保存所有层的完整张量会迅速打满磁盘 I/O，把步时拖慢数十倍，甚至因为显存分配格局变化掩盖原本的异步竞态。正确做法是先用常驻标量指标锁定 $t^*$，再只重放 $t^*$ 单步采集紧凑统计量，锁定具体层后再导出单个张量。
2. **只盯训练末期 Reward，不追溯首个偏离步**：强化学习具有强路径依赖，第 5 步出现的 $10^{-2}$ 级 logprob 偏差或单卡梯度异常，在第 100 步可能已经演化为熵坍缩。对比两条训练曲线时，一切归因必须回到第一个产生统计显著偏离的步数 $t^*$。
3. **忽略 Tokenizer、Chat Template 与 `response_mask` 边界**：把 PAD token 误纳入 `pg_loss` 均值计算，或者推理侧与训练侧在 `<|im_end|>` / `eos_token` 处差一位截断，都会在看似健康的 Loss 曲线下持续毒化梯度方向。排查训练侧前务必先打印一条完整样本的 `(token_id, token_str, response_mask, old_log_prob, advantage)` 逐位核对。
4. **把正常的 Off-Policy 训推微小漂移误判为底层算子 Bug**：只要推理与训练采用不同内核或存在异步权重滞后，就会有温和且有界的 `log_ppl_diff`。工程上应结合 `ppl_ratio` 与 `k3_kl` 判断其是否处于算法容忍带内：若底层无权重/掩码/算子硬伤，但长思维链或 MoE 场景下训推偏移仍放大部分样本方差，应转入算法与路由层修正，而非一味追求高代价的逐比特对齐。
5. **忽视打分器与动态采样过滤的数据偏移**：开启 `algorithm.filter_groups.enable=True` 后，只要某一轮采样因浮点抖动多过滤掉一条全对/全错样本，就会触发额外生成轮次，导致后续所有步的训练样本彻底错位；代码沙箱在集群高负载时的偶发超时也会伪装成模型精度下滑。排查阶段应关闭动态重采样并将打分器输入输出固化落盘验证。

本文聚焦「如何把 RL 精度问题快速定界到具体故障域与首个分叉算子」。当排查结果指向具体根因后，可沿 Syscrafts 站内对应专题继续深入：

- 若 CP-5 发现 `grad_norm` 随 DP 规模异常攀升且反向末尾缺失跨卡大张量通信，参考 [Megatron 非 PP 场景下 Grad Norm 随 DP 增大的根因排查与数学证明](/post/megatron-non-pp-grad-norm-dp-scaling-debug)。
- 若 CP-3 确认根因属于训推分布偏移（Training-Inference Mismatch）或需要评估 TIS / MIS / IcePop 与逐比特对齐的工程边界，参考 [从 logprob、重要性采样到训推一致：GRPO 变种算法与 Bitwise 对齐拆解](/post/rl-importance-ratio-grpo-variants-consistency)。
- 若在量化采样或异步陈旧权重下观察到持续的 Mean-Score Drift，参考 [Score Centering：消除训推失配与异步 RL 中的 Mean-Score Drift](/post/score-centering-off-policy-rl-gradient)。
- 若在 MoE 模型的 CP-3 探针中发现微小门控扰动触发离散 Top-$k$ 专家翻转并引发梯度发散，参考 [MoE 强化学习中的 Routing Replay（R2 / R3）：数学根因、偏置权衡与训推工程实现](/post/moe-rl-routing-replay-r2-r3)。

## 参考文献

1. verl Authors. **[verl: Volcano Engine Reinforcement Learning for LLMs](https://github.com/verl-project/verl)** (`commit f46cf8c2`, 2026-12-18). — 本文核对的 `RolloutConfig`、`SkipManager`（`verl/trainer/utils/skip/rollout_skip.py`、`docs/advance/skip_manager.rst`）及 `compute_offpolicy_metrics`（`verl/trainer/ppo/rollout_corr_helper.py`）上游实现来源。
2. verl Contributors. **[PR #2602: feat: add rollout_skip to skip rollout by reusing previously generated sequences](https://github.com/volcengine/verl/pull/2602)**. GitHub, 2025. — `verl` V0 架构中 `skip_rollout` 轨迹缓存与重放打桩机制的原始设计参考。
3. PyTorch Team. **[TorchTitan: A PyTorch Native Library for Large Model Training](https://github.com/pytorch/torchtitan)** (`commit 429b33b9`, 2026-12-19). — 本文参考的四层诊断思路与上游组件：`observability/metrics.py`（`global_avg_loss` / `global_max_loss`）、`observability/sdc_replayer.py`（确定性重放 SDC 检测）、`scripts/loss_compare.py` 与基于 `DebugMode` 的 `activation_tracer.py`。
4. vLLM Team. **[vLLM: Easy, Fast, and Cheap LLM Serving](https://github.com/vllm-project/vllm)** (`commit 0de17f47`, 2026-12-19). — 本文核对的 `VLLM_ENABLE_V1_MULTIPROCESSING`、`VLLM_BATCH_INVARIANT` 及 V1 推理引擎采样器与调度特性参考。
5. PyTorch Documentation. **[Reproducibility — PyTorch Documentation](https://pytorch.org/docs/stable/notes/randomness.html)**. — PyTorch 确定性算法开关、`CUBLAS_WORKSPACE_CONFIG` 与跨硬件/并行归约非确定性边界的官方说明。
