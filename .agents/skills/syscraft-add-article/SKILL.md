---
name: syscraft-add-article
description: 在 SysCraft 知识库中新增、整理或入库一篇技术文档（含栏目归类、Frontmatter 编写、keywords 关键词提取与归一化、./assets/ 配图归档、Markdown 排版与构建验证）。当用户要求"新增文章"、"把这篇笔记入库"、"整理技术文档"、"发布一篇新博客"或提供草稿/图片要求归档到 content/ 时使用。
---

# 新增 / 入库技术文档标准流程（SysCraft）

执行本技能前，先确保已了解 [`.agents/rules/content-authoring.md`](../../rules/content-authoring.md) 中的全部硬性规则。按以下 6 个步骤完成文章入库，不可跳过验证环节。

---

## Step 1：判定栏目归属与唯一 Slug

1. 根据内容核心主题，将文章归入 6 个栏目之一（跨界题材按 `content-authoring.md` 第 1.1 节优先级裁定）：
   - `model-architecture` — 稀疏/线性注意力（MLA / DSA）、稀疏专家结构（Latent MoE / 均衡与激活稳定化）、深度残差连接（AttnRes / mHC）、归一化与门控激活
   - `pre-training` — 预训练框架（Megatron / FSDP2 / TorchTitan）、3D/EP 并行、集合通信、图编译、显存与 MFU
   - `post-training` — SFT、PPO/GRPO/DAPO、策略蒸馏（OPD/MOPD）、异步 RL 调度、训推一致性、Agentic RL
   - `inference` — 推理引擎（vLLM/SGLang/TRT-LLM）、KV Cache、PD 分离、Batching、投机解码、量化服务
   - `hardware-kernel` — GPU/NPU 访存微架构、Roofline、FlashAttention/线性注意力分块算子、CUDA/Triton/Ascend 算子
   - `craft-notes` — 线上排查复盘、NCCL/Profiler 工具链、日常工程笔记
2. 为文章设计 ASCII 小写短横线文件名 `<slug>.md`（2–5 个词，例如 `vllm-prefix-caching-kv.md`）。
3. **核查全站 slug 唯一性**（跨全部 6 个栏目不可重名）：
   ```bash
   find content -maxdepth 2 -name "*.md" | sort
   ```

---

## Step 2：扫描全站关键词并提取 `keywords`

1. 先查看当前全站已有关键词，避免拼写/大小写分裂：
   ```bash
   rg "^keywords:" content/
   ```
2. 提取 **3–5 个**高信息量技术关键词，并遵守：
   - **优先复用**已有标准拼写（如 `KV Cache`、`FlashAttention`、`All-to-All`、`Triton`、`GRPO`）。
   - **排序决定展示**：将最核心的代表词放在第 1 位（首页/归档列表行默认显示 `keywords[0]`），前 3 个用于精选卡片。
   - **去噪**：剔除「大模型」「LLM」「性能优化」「技术笔记」以及与栏目大类无意义重复的泛词。

---

## Step 3：图表选型与配图归档（静态图 / Mermaid）

根据图表形态选择合适的呈现方式（**不使用 Git LFS**）：

1. **Mermaid vs 静态 SVG 分工**：
   - **优先用 Mermaid（```` ```mermaid ```` 代码块）**：拆解核心抽象/接口继承与组合（`classDiagram`）、多端协议与调用时序（`sequenceDiagram`）、简洁状态机与生命周期流程（`flowchart LR/TD`、`stateDiagram-v2`）——纯文本可 diff、兼容 GitHub/Obsidian，本站自适应亮/暗双模式并支持源码切换与灯箱缩放。
   - **优先用自绘 SVG（`./assets/*.svg`）**：复杂多泳道拓扑对比、硬件 Roofline / 显存层次排布，以及需要精密视觉对齐的高密度架构全景图。
2. **静态配图归档（截图或自绘 SVG）**：
   - 将图片放入对应栏目的 `content/<pillar>/assets/` 目录，重命名为 ASCII 小写短横线格式：`<topic>-<diagram>.{svg,webp}`（禁止保留 `image.png`、`Pasted image ...`、空格或中文文件名）。
   - 自绘 **SVG** 必须带有不透明浅色背景底板（如 `#FAF9F5` / `#FFFFFF`）与显式 `viewBox` + `width`/`height`，保证暗黑模式与缩放清晰可读；截图/Profiler 优先压缩为 **WebP**（建议 `< 200 KB`，严禁提交多 MB 原始截图）。
   - 在正文中统一使用相对路径并补齐有意义的中文/双语 `alt` 图注（自动触发 `<figure><figcaption>`、懒加载与可缩放灯箱）：
     ```markdown
     ![图注说明文字](./assets/<topic>-<diagram>.svg)
     ```
3. **Mermaid 图表写法**：
   - 统一使用标准围栏 ```` ```mermaid ````（兼顾 GitHub / Obsidian 兼容）；如需图注，在块内首行添加 `%% caption: 图注文字`（本站自动渲染为 `<figcaption>`，亦兼容 ```` ```mermaid title="图注文字" ````）。
   - 节点文本含括号 `()`、方括号 `[]`、冒号 `:` 等特殊符号时用双引号包裹（如 `A["BaseEnvironment (ABC)"]`）；避免在节点标签中写 `<br/>` 以外的原始 HTML 标签，并控制单图密度。

---

## Step 4：编写 Frontmatter 与规范化正文

将文章写入 `content/<pillar>/<slug>.md`，检查以下要点：

1. **Frontmatter 必填齐全且兼容轻量解析器**：
   ```yaml
   ---
   title: "文章主标题"
   subtitle: "一句话补充副标题"
   date: "YYYY-MM-DD"
   updated: "YYYY-MM-DD"
   category: "<pillar>"
   keywords: ["主关键词", "关键词2", "关键词3"]
   summary: "1–2 句纯文本摘要（60–140 字），不换行。"
   featured: false
   ---
   ```
   - 禁止多行 YAML（`|` / `>`）；禁止在双引号内写 `\"`（请用中文引号 `「」` / `“”`）。
   - `category` 必须与父目录名一致；`date` / `updated` 补零（如 `"2026-12-03"`）；未获用户明确要求时 `featured` 保持 `false`。
   - 若用户明确表示暂不公开，加 `draft: true`。
2. **正文排版检查**：
   - 正文**移除 `# H1`**，章节从 `##` 和 `###` 起步（供右侧 TOC 提取）。
   - 代码块标明已支持语言（`python`/`cpp`/`cuda`/`bash`/`typescript`/`json`/`yaml`/`text`），按需附加 `title="filename"`。
   - 若正文需要展示核心抽象、组件关系或调用时序，使用标准 ```` ```mermaid ````（`classDiagram` / `sequenceDiagram` / `flowchart`，首行可选 `%% caption: ...`），确认特殊符号节点已加双引号且不含原始 `<div>`/`<span>`/`<script>` 标签。
   - 检查行内/块级 KaTeX 公式（`$...$` / `$$...$$`），避免普通正文里成对出现未转义的货币 `$`。
   - 适当使用 `> [!NOTE]` / `> [!TIP]` / `> [!IMPORTANT]` / `> [!WARNING]` 突出关键结论，超长日志/脚本用 `<details><summary>` 折叠。
   - 若正文涉及论文、技术报告、官方博客或开源框架，文末统一附加 `## 参考文献`（遵循 `content-authoring.md` 格式并核验编号/链接真实有效）；避免交叉链接临时测试文章。
   - 审校语调：平实务实，删除夸张宣传语（如「第一性原理」「彻底讲透」）。

---

## Step 5：校验图片、Mermaid 图表并运行构建门禁

1. 核对本文引用的所有 `./assets/...` 本地图片均真实存在：
   ```bash
   rg -o '\./assets/[^)"'"'"'\s]+' content/<pillar>/<slug>.md | sort -u
   ls -lh content/<pillar>/assets/
   ```
2. 若正文包含 ```` ```mermaid ```` 代码块，确认语法无误（可运行 `syscraft-content-audit` 的静态巡检脚本），并在本地预览（`npm run dev` / `npm run preview`）或无头浏览器中验证亮/暗双模式下均无 Mermaid 语法报错、正常渲染为 SVG 且文字清晰无裁切。
3. 运行代码检查与完整静态构建：
   ```bash
   npm run lint && npm run build
   ```
4. 确认 `git status -s` 中**没有**意外修改 `package-lock.json`。

---

## Step 6：向用户清晰汇报

交付时用简洁清单汇报：
- 新增文件路径与路由 slug（`#/post/<slug>`）
- 归属栏目（`category`）与最终 `keywords`（注明复用了哪些已有词、新增了哪些词）
- 归档的图片路径与体积，以及 Mermaid 图表渲染校验情况（如有）
- `npm run lint && npm run build` 验证结果
