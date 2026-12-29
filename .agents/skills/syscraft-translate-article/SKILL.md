---
name: syscraft-translate-article
description: 将 SysCraft 中 content/ 下的中文技术文章翻译或同步更新为同目录配对英文版（<slug>.en.md），涵盖 i18n-status 排查、术语表对齐、单行 Frontmatter 编写、ASD-STE100 工程英语翻译、结构 1:1 校验与硬门槛验收。当用户要求"翻译这篇文章"、"把新文章翻成英文"、"补齐英文版"、"同步更新英文翻译"或为中文源文档生成配对 .en.md 时使用。
---

# SysCraft 中文优先 -> 英文配对翻译与同步流

本技能专职将已定稿的中文规范源 `content/<pillar>/<slug>.md` 翻译或同步更新为同目录配对英文文件 `content/<pillar>/<slug>.en.md`。中英文共享同一 `slug`（统一 `/post/<slug>`、`/en/post/<slug>`、D1 阅读量与 Giscus）及同一份 `./assets/` 静态资源。规则细则以 [`.agents/rules/content-authoring.md`](../../rules/content-authoring.md)（§2.3–2.4、§4、§6.2–6.4）与 [`scripts/i18n-glossary.json`](../../../scripts/i18n-glossary.json) 为唯一事实源。

---

## Step 1：定位待翻译/过期文章并对齐术语表

1. 运行双语状态脚本，查看缺失译文、过期译文（`zh.updated > en.sourceUpdated`）及未映射中文关键词：
   ```bash
   npm run i18n:status
   ```
2. 通读 [`scripts/i18n-glossary.json`](../../../scripts/i18n-glossary.json)（`keywords` 与六大领域 `terms`）与目标中文源 `content/<pillar>/<slug>.md`。
3. 若中文源 `keywords` 中有未收录词条，先在 `i18n-glossary.json` 补齐规范英文映射再开始翻译。

---

## Step 2：编写单行 `.en.md` Frontmatter

遵循 `content-authoring.md` §2.3–2.4 单行解析器约束（禁止 `|`/`>`、禁止 `\"`，英文内引号用单引号 `'...'`；结构字段 `date`/`updated`/`category`/`featured`/`original`/`draft` 自动继承，勿重复书写）：

```yaml
---
title: "GPU Memory Hierarchy and Triton Kernel Optimization from Roofline Bounds"
subtitle: "Operator fusion, tiled computation, and coalesced memory access across HBM, L2, and SRAM"
keywords: ["Triton", "CUDA", "Roofline", "Kernel Fusion"]
summary: "Low-level LLM kernel optimization starts by measuring data movement across HBM, L2 cache, shared memory, and registers. This note derives Roofline bounds and applies them to operator fusion and Triton tiling."
sourceUpdated: "2026-12-03"
---
```

- `sourceUpdated` 必须等于中文源 `updated`（缺省取 `date`）；`keywords` 与中文源顺序一致（`keywords[0]` 为核心主词）；仅当中文源含 `original: true` 且自定义说明时附单行 `originalNote`。

---

## Step 3：ASD-STE100 工程翻译与结构 1:1 对齐

### 3.1 英语写作硬纪律（详见 `content-authoring.md` §6.2–6.4）
- **一词一义与 Modality 保真**：严格按 `i18n-glossary.json` 定名，同一概念不轮换同义词；完整保留 `may`、前提条件与实验基线，不曲解公式或边界。
- **短句、主动语态与禁分号**：操作步骤句 `≤ 20` 词，原理描述句 `≤ 25` 词（全篇 `> 25` 词句占比 `<= 20%`，目标 `< 10%`）；正文与表格禁分号 `;`；优先主动语态与直接动词；避免 4+ 词连续名词堆叠。
- **零模板词与零 AI 咨询腔**：Frontmatter 与正文严格避开 §6.2 英文禁词表及模糊短语动词，不把自然段落退化为加粗冒号列表。

### 3.2 结构与资产 1:1 对齐规则
1. **标题**：无 `# H1`，`##` / `###`（及 `####`）总数量与顺序与中文源 1:1 一致（语言切换时用于同步阅读器滚动位置）。
2. **公式与代码**：原样保留所有 `$...$` / `$$...$$` 符号与可执行代码逻辑，**仅翻译**公式内 `\text{...}` 中文、代码中文注释及围栏 `title="..."` 描述词；普通英文段避免成对裸 `$`（改用 `USD` 或 `\$`）。
3. **共享配图（严禁复制 `.en.svg`）**：所有 `./assets/<file>` 相对路径与顺序必须与中文源完全一致，仅翻译图片 `alt` 图注与 `<img alt="...">`。
4. **Mermaid 与交互式 HTML**：
   - ```` ```mermaid ```` 块在 `.en.md` 内**就地翻译**节点标签、边文案与 `%% caption:`（含括号/冒号等特殊符号的节点加双引号，禁用原始 HTML 标签）。
   - ```` ```interactive ```` 块保持 `./assets/<topic>-lab.html` 路径与 `height` 不变，仅翻译 `title="..."`。
5. **Callout、链接与参考文献**：保留 `[!NOTE]`/`[!TIP]`/`[!IMPORTANT]`/`[!WARNING]` 标记并翻译标题/内容；**站内链接保持规范路径 `/post/<slug>`**（构建期自动重写为 `/en/post/<slug>`）；`## 参考文献` 译为 `## References`，保留原始论文题名/作者/年份/arXiv/URL，仅翻译破折号后说明。
6. **零残留中文与脱敏**：通读确认 Frontmatter、正文、表格、图注、Mermaid、公式 `\text{...}` 与代码注释零残留中文，严守公开脱敏底线。

---

## Step 4：硬门槛与全量构建验收

1. 运行单篇 ASD-STE100 与 AI 味硬门槛（同步修订已有 `.en.md` 时追加 `--retention` 校验引用/URL/公式零丢失）：
   ```bash
   npm run style:audit -- --strict --file content/<pillar>/<slug>.en.md
   ```
2. 运行全量一键门禁（`i18n:status --strict` + `content:audit` + `style:audit --strict` + `lint` + `build`）：
   ```bash
   npm run check
   ```
3. 核查 `dist/assets/index-*.js`（`gzip < 130 KB`）、`index-*.css`（`gzip < 10 KB`），以及 `git status -s` 未改动 `package-lock.json`、未复制 `.en.svg`。
4. 若含 Mermaid 或交互式 HTML，按 [`.agents/skills/syscraft-visual-asset/SKILL.md`](../syscraft-visual-asset/SKILL.md) Step 3 在 `/en/post/<slug>` 抽检亮/暗模式与语言切换渲染。

---

## Step 5：向用户汇报

以简洁清单汇报：配对文件路径与线上路由（`/en/post/<slug>`）、`sourceUpdated` 与 `keywords`（含词表新增项）、`style:audit --strict` 英文句长（`> 25w`%）与综合得分、`npm run check` 与主包体积状态。
