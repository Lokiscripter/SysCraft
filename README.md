# SysCraft · Zuming

> 日拱一卒，打磨大规模 AI 系统的工程手艺。
> *Engineering notes on AI Systems, RL Infra & Scaling.*

面向长期经营的 AI 系统工程个人空间与纯 Markdown 知识库。采用 Anthropic Claude Docs 暖纸陶土色视觉规范（含暖黑暗黑模式）、个人主页导览 + Mintlify 风格三栏沉浸式阅读器（左可折叠目录树 + 中 `840px` 宽正文区 + 右粘性大纲），并内置 Diátaxis 内容分类。

## 内容栏目与目录

| 目录 | 栏目名称 | 关注领域 |
| :--- | :--- | :--- |
| `content/pre-training/` | **Pre-Training & MoE** | 分布式训练框架（Megatron / FSDP2 / TorchTitan）、3D/EP 并行策略、集合通信、显存与 MFU 调优 |
| `content/rl-infra/` | **Post-Training & RL Infra** | PPO / GRPO / DAPO 算法与推导、异步 RL 架构（AsyncFlow / Partial Rollout）、训推一致性与 Agentic Harness |
| `content/inference-kernel/` | **Inference & Kernel** | 推理引擎（vLLM / SGLang / RadixTree）、KV Cache、FlashAttention / MLA、GPU/NPU 算子与访存优化 |
| `content/craft-notes/` | **Craft & Notes** | 线上排查与故障复盘记录、性能分析工具链与日常工程笔记 |

## 新增 Markdown 文章

只需在 `content/` 下对应栏目目录新建一个标准 `.md` 文件（完全兼容 GitHub / Obsidian 直接阅读），顶部写好 YAML Frontmatter 即可自动接入首页、三栏目录树、Diátaxis 筛选与 `⌘K` 全站检索：

```markdown
---
title: "你的文章标题"
subtitle: "可选的一句话副标题"
date: "2026-12-01"
updated: "2026-12-01"
category: "pre-training" # pre-training | rl-infra | inference-kernel | craft-notes
docType: "explanation"   # explanation (原理解析) | howto (实战指南) | reference (参考速查) | tutorial (实践教程)
summary: "出现在列表页的简要摘要。"
featured: false
---

支持标准 GitHub Flavored Markdown、表格、KaTeX 行内/块级公式、带文件名的代码块（如 ```python title="demo.py"）、
标准 Callout（`> [!NOTE]` / `> [!TIP]` / `> [!IMPORTANT]` / `> [!WARNING]`）以及 `<details><summary>` 折叠块。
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
- Open Artifact 设计系统：`designs/syscraft-design-system/`（含 Claude Docs 暖纸陶土色 `tokens.json` 与组件预览）
