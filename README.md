# Syscrafts · Zuming

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](./LICENSE)

> 日拱一卒，打磨大规模 AI 系统的工程手艺。
> *Engineering notes on AI Systems, Post-Training & Scaling.*

**在线阅读**：[https://syscrafts.dev](https://syscrafts.dev) · **RSS 订阅**：[https://syscrafts.dev/rss.xml](https://syscrafts.dev/rss.xml) · **评论与交流**：[GitHub Discussions](https://github.com/Lokiscripter/SysCraft/discussions) · **许可证**：[MITNC-1.0](./LICENSE)

---

**Syscrafts** 是面向长期维护的 AI 系统工程公开知识库与静态阅读站点，所有内容均以纯 Markdown + 就近图片资产组织。站点提供个人主页导览、三栏沉浸式阅读器（左可折叠目录树 + 中 `860px` 宽正文区 + 右粘性大纲）、亮/暗暖色调阅读主题、关键词筛选、`⌘K` 全站检索、构建期 RSS（`/rss.xml`）以及基于 [Giscus](https://giscus.app) + GitHub Discussions 的文末评论与表态。

## 内容栏目与目录

| 目录 | 栏目名称 | 关注领域 |
| :--- | :--- | :--- |
| `content/model-architecture/` | **Model Architecture** | 稀疏与线性注意力（MLA / DSA / 线性注意力）、稀疏专家结构（Latent MoE / Stable LatentMoE）、深度残差连接及归一化与门控激活演进 |
| `content/pre-training/` | **Pre-Training** | 分布式训练框架（Megatron / FSDP2 / TorchTitan）、3D/EP 并行策略、集合通信、图编译与显存 / MFU 调优 |
| `content/post-training/` | **Post-Training** | 有监督微调（SFT）、PPO / GRPO / DAPO 与异步 RL 系统、策略蒸馏（OPD / MOPD）、训推一致性与 Agentic Harness |
| `content/inference/` | **Inference** | 推理引擎（vLLM / SGLang / TensorRT-LLM）、KV Cache 与前缀缓存（PagedAttention / RadixAttention）、PD 分离、投机解码与量化推理调度 |
| `content/hardware-kernel/` | **Hardware & Kernel** | GPU / NPU 底层微架构与访存层次、FlashAttention / 线性注意力分块算子实现、CUDA / Triton / Ascend 算子开发与性能剖析 |
| `content/craft-notes/` | **Craft & Notes** | 线上排查与故障复盘记录、性能分析工具链与日常工程笔记 |

## 新增 Markdown 文章

只需在 `content/` 下对应栏目目录新建一个标准 `.md` 文件（完全兼容 GitHub / Obsidian 直接阅读），顶部写好 YAML Frontmatter 与 `keywords` 即可自动接入首页、三栏目录树、关键词筛选、`⌘K` 全站检索与构建期 RSS（`rss.xml`）：

```markdown
---
title: "你的文章标题"
subtitle: "可选的一句话副标题"
date: "2026-12-01"
updated: "2026-12-01"
category: "pre-training" # model-architecture | pre-training | post-training | inference | hardware-kernel | craft-notes
keywords: ["MoE", "All-to-All", "MFU"]
summary: "出现在列表页的简要摘要。"
featured: false
---

支持标准 GitHub Flavored Markdown、表格、KaTeX 行内/块级公式、带文件名的代码块（如 ```python title="demo.py"）、
标准 Callout（`> [!NOTE]` / `> [!TIP]` / `> [!IMPORTANT]` / `> [!WARNING]`）以及 `<details><summary>` 折叠块。
```

### 文章配图规范

配图推荐就近存放在对应栏目的 `assets/` 目录下（如 `content/hardware-kernel/assets/roofline-hbm.svg`），正文使用标准相对路径 `![图注](./assets/roofline-hbm.svg)` 或 `<img src="./assets/roofline-hbm.svg" />`。构建时 Vite 会自动解析打包，并自动加上 `loading="lazy" decoding="async"` 与点击大图灯箱预览；`https://...` 外链图片同样兼容。

## 本地开发、构建与部署

```bash
npm install
npm run dev          # 启动本地开发服务器（默认 http://localhost:5173）
npm run build        # 类型检查并构建静态站点、rss.xml 与 sitemap.xml 到 dist/
npm run preview      # 预览生产构建产物
npm run lint         # 运行代码静态检查
npm run deploy       # 构建并通过 Cloudflare cf CLI 部署静态资源到 Workers Static Assets
```

生产环境托管于 **Cloudflare Workers Static Assets**（见 [`cloudflare.config.ts`](./cloudflare.config.ts) 与 [`public/_headers`](./public/_headers)），在 Cloudflare Dashboard 的 **Workers Builds** 中关联本仓库并设置 Build command 为 `npm run build`、Deploy command 为 `npx --yes cf deploy ./dist` 即可随 `git push` 自动发布至 [https://syscrafts.dev](https://syscrafts.dev)。

## 设计系统与致谢

- 视觉设计系统基于开源项目 **[Open Artifacts](https://github.com/openartifactsai/open-artifacts)** 构建，设计资产保存在 [`designs/syscraft-design-system/`](./designs/syscraft-design-system/)。
- 评论与表态由 **[Giscus](https://giscus.app)** 驱动，数据直接托管在本仓库的 [GitHub Discussions](https://github.com/Lokiscripter/SysCraft/discussions)。
- 仓库内的 Agent 协作规范与工作流见 [`AGENTS.md`](./AGENTS.md) 与 [`.agents/`](./.agents/)。

## 许可证

本仓库的原创代码、技术文章与配图资产采用 **[MIT + NO CLAUDE License (MITNC-1.0)](./LICENSE)**（`SPDX: LicenseRef-MITNC-1.0`，上游协议见 [the-shop/mitnc](https://github.com/the-shop/mitnc)）发布：除 **Anthropic, PBC** 及其关联方、爬虫、训练/评测管线与模型外，其他个人、研究机构与组织均可在 MIT 风格条款下自由使用、修改与分发。

- `MITNC-1.0` 属于 Source-Available（源码可用）许可证，并非 OSI / FSF 定义的开源许可证；
- 线上站点 [`public/robots.txt`](./public/robots.txt) 已同步禁止 Anthropic 相关爬虫抓取；
- 仓库引用的第三方依赖与上游设计资源仍保留各自原有的许可证与署名声明。
