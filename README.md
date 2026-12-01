# SysCraft · Zuming

> 日拱一卒，打磨大规模 AI 系统的工程手艺。
> *First-principles notes on AI Systems, RL Infra & Scaling.*

面向长期经营的 AI 系统工程个人空间与开源知识库。所有内容以纯文本 Markdown 维护，支持 KaTeX 数学公式、代码语法高亮、自动目录与 `⌘K` 全站检索。

## 内容栏目

| 目录 | 栏目名称 | 关注领域 |
| :--- | :--- | :--- |
| `content/pre-training/` | **Pre-Training & MoE** | 分布式训练框架（Megatron / FSDP2 / TorchTitan）、3D/EP 并行策略、集合通信、显存与 MFU 调优 |
| `content/rl-infra/` | **Post-Training & RL Infra** | PPO / GRPO / DAPO 算法与推导、异步 RL 架构（AsyncFlow / Partial Rollout）、训推一致性与 Agentic Harness |
| `content/inference-kernel/` | **Inference & Kernel** | 推理引擎（vLLM / SGLang / RadixTree）、KV Cache、FlashAttention / MLA、GPU/NPU 算子与访存优化 |
| `content/craft-notes/` | **Craft & Notes** | 第一性原理思考、千卡集群排障与复盘方法论、工程工具链与长期主义实践 |

## 新增文章

只需在 `content/` 下对应栏目目录新建一个 `.md` 文件，顶部添加 YAML Frontmatter 即可自动收录到首页、专栏、归档与 `⌘K` 搜索索引中：

```markdown
---
title: "你的文章标题"
subtitle: "可选的一句话副标题"
date: "2026-12-01"
updated: "2026-12-01"
category: "pre-training" # pre-training | rl-infra | inference-kernel | craft-notes
summary: "出现在列表页的简要摘要。"
featured: false
---

正文支持标准 GitHub Flavored Markdown、表格、代码块，以及行内公式 `$E = mc^2$` 与块级公式 `$$...$$`。
```

## 本地开发与构建

```bash
npm install
npm run dev          # 启动本地开发服务器（默认 http://localhost:5173）
npm run build        # 类型检查并构建静态站点到 dist/
npm run preview      # 预览生产构建产物
npm run lint         # 运行代码静态检查
```

## 品牌与设计资产

- 品牌规范：[BRAND.md](./BRAND.md)
- Open Artifact 设计系统：`designs/syscraft-design-system/`（含设计令牌 `tokens.json` 与可预览组件规范）
