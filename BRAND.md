# Syscrafts 品牌配置规范

> 定位：面向长期经营的 AI 系统工程个人空间与开源知识库——记录一线工程沉淀，也为同行提供可复用的系统视角与实践指点。

---

## 1. 命名体系

| 场景 | 推荐写法 | 说明 |
| :--- | :--- | :--- |
| **项目与品牌名** | `Syscrafts` | 简洁、专业、去个人化，方便他人 Star、引用与共建 |
| **部署站点主标题** | `Syscrafts · Zuming` 或 `Syscrafts · Zuming 的系统手艺` | 开源项目名 + 实名署名，沉淀长期个人技术信用 |
| **中文名称** | **Zuming 的系统手艺**（简称：**系统手艺**） | 突出“系统工程是一门打磨出来的手艺”，硬核但不冰冷 |
| **页眉 / Logo 排版** | `Syscrafts`（主标）+ `by Zuming`（小字副标） | 视觉克制，兼顾项目感与个人归属感 |
| **社区 / 作者署名** | `Zuming`（正式场合）/ `Zuming (Loki)`（极客社区可选） | 以实名拼音为主，保留 `Loki` / `Jamlee` 作为个人趣味延展 |

---

## 2. Slogan 与定位描述

- **中文 Slogan**
  - 主选：**日拱一卒，打磨大规模 AI 系统的工程手艺。**
  - 备选：**回到第一性原理，讲透 AI 系统工程。**
- **英文 Slogan**
  - 主选：*Engineering notes on AI Systems, Post-Training & Scaling.*
  - 备选：*Crafting scalable AI systems, one deep dive at a time.*
- **GitHub Repository Description（一句话简介）**
  - `Engineering notes on AI Systems: Pre-training, MoE, Post-Training, Inference & Scaling.`

---

## 3. 核心内容架构

围绕“从模型结构、底层机制到大规模生产落地”的纵深视角，划分六个核心板块：

1. **Model Architecture**
   - 稀疏与线性注意力（MLA / DSA / 线性注意力）、稀疏专家结构（Latent MoE / Stable LatentMoE）、深度残差连接（AttnRes / mHC）及位置编码、归一化与门控激活演进。
2. **Pre-Training**
   - 分布式训练框架（Megatron / FSDP2 / TorchTitan）、并行策略（DP / TP / PP / CP / EP）、集合通信、图编译与显存 / MFU 调优。
3. **Post-Training**
   - 有监督微调（SFT）、强化学习算法与系统（PPO / GRPO / DAPO、异步 RL 与训推一致性）、策略蒸馏（OPD / MOPD）、Agentic RL 与 Harness。
4. **Inference**
   - 推理引擎（vLLM / SGLang / TensorRT-LLM）、KV Cache 与前缀缓存（PagedAttention / RadixAttention）、PD 分离、投机解码与量化推理调度。
5. **Hardware & Kernel**
   - GPU / NPU 底层微架构与访存层次、Attention 与算子融合（FlashAttention / 线性注意力分块实现）、CUDA / Triton / Ascend 算子开发与性能剖析。
6. **Craft & Notes**
   - 第一性原理思考、系统排查与复盘方法论、工程工具链与长期主义实践。

---

## 4. 写作与开源原则

- **讲透底层**：不只停留在 API 和结论，尽量交代数学直觉、系统权衡与代码/硬件层面的因果。
- **工程导向**：立足真实大规模训练与推理场景，沉淀经得起生产验证的经验与避坑指南。
- **长期复利**：不绑定短期热点框架名，持续迭代旧文，让空间随技术演进自然生长。
- **利己利人**：既做自己的知识 Checkpoint，也给后来者提供可直接 `resume` 的起点。

---

## 5. 部署与衍生命名建议

- **线上域名**：`https://syscrafts.dev`（Cloudflare Workers Static Assets + Web Analytics）
- **GitHub 仓库**：`https://github.com/Lokiscripter/SysCraft`
- **多平台统一**：GitHub、独立博客、公众号/知乎专栏均沿用 `Syscrafts · Zuming`（Zuming 的系统手艺），保持跨平台识别一致。
