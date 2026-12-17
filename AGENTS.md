# Syscrafts Agent Guide

**Syscrafts**（`Syscrafts · Zuming 的系统手艺`，线上站点 `https://syscrafts.dev`）是作者 `Zuming (Jamlee)` 维护的 AI 系统工程纯 Markdown 知识库与静态阅读站点。

本文件是面向所有 Coding Agent（**DeepSeek Harness / Antigravity / Codex** 等）的统一项目入口。具体细节拆分在 `.agents/` 目录下，保持单一事实源（Single Source of Truth）。

---

## 1. 技术栈与项目结构

- **技术栈**：Vite 8 + React 19 + TypeScript 7 + 原生 CSS（Design Tokens）+ 构建期 `marked` / `katex` / `highlight.js` 预渲染 + Cloudflare Workers / D1 + Giscus
- **内容驱动**：所有文章为 `content/<pillar>/*.md`，构建期由 [`scripts/vite-plugin-posts.ts`](scripts/vite-plugin-posts.ts) 与 [`scripts/markdown-compiler.ts`](scripts/markdown-compiler.ts) 自动发现、提取元数据清单并按篇预渲染为懒加载分包，图片通过相对路径自动解析打包，**不使用 Git LFS**。

```text
SysCraft/
├── AGENTS.md                           # 跨 Agent 统一总纲（当前文件）
├── .agents/
│   ├── rules/
│   │   ├── content-authoring.md        # 新增/编辑技术文章、Frontmatter、关键词与配图规范
│   │   └── engineering-standards.md    # 前端开发、性能预算红线与 Windows 兼容约束
│   ├── skills/
│   │   ├── syscraft-add-article/       # 端到端「新增/入库技术文章」标准工作流
│   │   └── syscraft-content-audit/     # 发布前全站文章体检与静态校验工作流
│   └── notes/                          # 长期架构决策与排障备忘
├── content/                            # 六大内容栏目（纯 Markdown + 就近 ./assets/ 配图）
│   ├── model-architecture/
│   ├── pre-training/
│   ├── post-training/
│   ├── inference/
│   ├── hardware-kernel/
│   └── craft-notes/
├── scripts/
│   ├── markdown-compiler.ts            # 构建期 Markdown / KaTeX / 代码高亮编译器
│   ├── vite-plugin-posts.ts            # 构建期虚拟清单、按篇预渲染懒分包与字体 Preload
│   └── vite-plugin-feeds.ts            # 构建期 rss.xml 与 sitemap.xml 生成器
├── workers/
│   └── views/index.mjs                 # 独立 Cloudflare Worker + D1 阅读量计数服务（/api/views*）
├── src/
│   ├── data/brand.ts                   # 品牌文案、社媒链接、Giscus 配置与六大栏目定义（PILLARS）
│   ├── data/posts.ts                   # 虚拟清单消费、按篇懒加载与悬停并行预取
│   ├── lib/views.ts                    # 阅读量批量拉取与生产端去重上报 Store
│   ├── components/                     # 页面视图、阅读器、评论区、灯箱、零依赖 SVG 图标（Icons.tsx）
│   └── styles/                         # tokens / fonts / base / layout / reader / motion
├── cloudflare.config.ts                # 主站 Workers Static Assets 部署配置
├── giscus.json                         # Giscus 评论来源域名白名单
└── BRAND.md                            # 品牌命名与风格参考
```

---

## 2. 六大内容栏目（Pillars）

新增文章必须归入且仅归入以下 6 个栏目之一，且 Frontmatter 的 `category` 必须与所在目录名严格一致：

| `category` / 目录名 | 栏目名称 | 收录边界 |
| :--- | :--- | :--- |
| `model-architecture` | **Model Architecture** | 稀疏与线性注意力（MLA / DSA / 线性注意力）、稀疏专家结构（Latent MoE / Stable LatentMoE）、深度残差连接（AttnRes / mHC）及位置编码、归一化与门控激活演进 |
| `pre-training` | **Pre-Training** | 分布式训练框架（Megatron / FSDP2 / TorchTitan）、DP/TP/PP/CP/EP 并行策略、All-to-All 与集合通信、图编译与显存 / MFU 建模 |
| `post-training` | **Post-Training** | 有监督微调（SFT）、PPO / GRPO / DAPO 算法与推导、异步 RL 系统与训推数值一致性、策略蒸馏（OPD / MOPD）、Agentic RL 与 Harness |
| `inference` | **Inference** | 推理引擎（vLLM / SGLang / TensorRT-LLM）、KV Cache 与前缀缓存（PagedAttention / RadixAttention）、PD 分离、Continuous Batching、投机解码与量化服务调度 |
| `hardware-kernel` | **Hardware & Kernel** | GPU / NPU 微架构与访存层次（HBM / L2 / SRAM）、Roofline 建模、FlashAttention / 线性注意力分块算子实现、CUDA / Triton / Ascend 算子开发与剖析 |
| `craft-notes` | **Craft & Notes** | 线上排查与故障复盘、NCCL / Profiler 性能分析工具链、工程脚本与日常技术总结 |

---

## 3. 按任务查阅 `.agents/` 规范与技能

在执行具体任务前，务必先阅读对应的规则或技能文件：

- **新增、整理或修改技术文章（`content/**`）**：
  - 规则：先读 [`.agents/rules/content-authoring.md`](.agents/rules/content-authoring.md)
  - 工作流技能：按 [`.agents/skills/syscraft-add-article/SKILL.md`](.agents/skills/syscraft-add-article/SKILL.md) 逐步执行
- **发布前检查文章元数据、图片死链、关键词规范**：
  - 工作流技能：按 [`.agents/skills/syscraft-content-audit/SKILL.md`](.agents/skills/syscraft-content-audit/SKILL.md) 执行
- **修改站点前端代码、样式、动效或构建脚本（`src/**`、`index.html`、`vite.config.ts`）**：
  - 规则：先读 [`.agents/rules/engineering-standards.md`](.agents/rules/engineering-standards.md)
- **查阅或记录历史技术决策**：
  - 备忘目录：[`.agents/notes/README.md`](.agents/notes/README.md)

---

## 4. 核心硬性红线（Always-On Invariants）

1. **Frontmatter 合法性**：`src/data/posts.ts` 使用轻量逐行解析器——**严禁**使用 YAML 多行折叠块（`|` / `>`）或嵌套对象；必填字段为 `title`、`date`（`YYYY-MM-DD`）、`category`、`keywords`、`summary`；文件 slug 全站唯一。
2. **关键词一致性**：写入 `keywords` 前必须先执行 `rg "^keywords:" content/` 复用全站已有标准拼写与大小写；每篇 `3–5` 个，将最核心技术词放在第一位（列表页默认展示 `keywords[0]`）。
3. **配图就近归档（不用 Git LFS）**：文章配图统一存放在 `content/<pillar>/assets/`，使用 ASCII 小写短横线命名，正文以相对路径 `./assets/<file>` 引用；流程图优先 SVG（自带浅色画布背景以兼顾暗黑模式），截图优先 WebP 且控制在 `200 KB` 以内。
4. **语调与公开边界**：面向读者的文章与站点文案保持平实、务实、工程导向；**不要**使用浮夸宣传语（如「第一性原理」「彻底讲透」「天花板」等），也不要把项目内部开发规范暴露到 `content/` 文章中。
5. **前端性能与图标约束**：图标统一维护在 `src/components/Icons.tsx`，**严禁**重新引入 `lucide-react`；禁止在滚动监听中做无节流的布局读取；禁止在弹窗/顶栏上使用 `backdrop-filter` 模糊。
6. **Windows 兼容性约束**：作者本地在 Windows 环境下开发。在 Linux/macOS 环境中**严禁修改或重新生成 `package-lock.json`**（防止 `npm/cli#4828` 丢失 Windows 原生绑定）；仓库内**不要提交 POSIX 符号链接（symlink）**。

---

## 5. 验证门禁（提交前必跑）

任何文章新增或代码改动完成后，提交前必须运行并通过：

```bash
npm run lint && npm run build
```

- 仅修改 `content/` 时：确认静态构建无报错且文章内所有相对路径图片均真实存在于对应 `assets/` 目录。
- 修改 `src/` 界面或交互时：还应在浏览器中实际验证亮/暗双模式与关键交互路径。
