---
name: syscraft-translate-article
description: 将 SysCraft 中 content/ 下的中文技术文章翻译或同步更新为同目录配对英文版（<slug>.en.md），涵盖 i18n-status 排查、术语表对齐、单行 Frontmatter 编写、工程级技术翻译、结构 1:1 校验与构建验证。当用户要求"翻译这篇文章"、"把新文章翻成英文"、"补齐英文版"、"同步更新英文翻译"或为中文源文档生成配对 .en.md 时使用。
---

# 中文优先 -> 英文技术文档翻译与同步流程（SysCraft）

本技能用于将 `content/<pillar>/<slug>.md`（中文规范源）翻译或同步更新为同目录配对英文文件 `content/<pillar>/<slug>.en.md`。开始前请确保已熟悉 [`.agents/rules/content-authoring.md`](../../rules/content-authoring.md) 与 [`scripts/i18n-glossary.json`](../../../scripts/i18n-glossary.json)。

**核心架构约定**：中英文配对文章共享同一规范 `slug`（确保 `/post/<slug>` 与 `/en/post/<slug>`、Cloudflare D1 阅读量 `/api/views*` 及 Giscus `data-term={slug}` 完全统一），且共享同一份 `./assets/` 静态图片、SVG 与交互式 HTML 资产。

---

## Step 1：排查待翻译/过期文章并读取术语表

1. 运行双语状态脚本，查看尚未翻译的中文文章、已过期译文（`zh.updated > en.sourceUpdated`）及尚未映射到术语表的中文关键词：
   ```bash
   npm run i18n:status
   ```
2. 通读全站双语规范术语表 [`scripts/i18n-glossary.json`](../../../scripts/i18n-glossary.json)：
   - `keywords`：全站所有中文关键词到英文标准词条的唯一规范映射。
   - `terms`：按六大工程领域（`modelArchitecture`、`preTraining`、`postTraining`、`inference`、`hardwareKernel`、`debugging`）维护的核心术语译法。
3. 完整阅读目标中文源文档 `content/<pillar>/<slug>.md`：
   - 确认规范输出路径为同目录配对文件 `content/<pillar>/<slug>.en.md`（严禁改名或跨目录存放）。
   - 若中文源文档的 `keywords` 中出现尚未收录到 `scripts/i18n-glossary.json` 的中文词，先在该词表 `keywords` 节点下补齐规范英文词条，再继续翻译。

---

## Step 2：编写 `.en.md` Frontmatter（单行解析器约束）

`content/<pillar>/<slug>.en.md` 与中文源共享同一轻量逐行 Frontmatter 解析器（[`scripts/content-discovery.ts`](../../../scripts/content-discovery.ts)），严格遵循以下字段契约：

### 字段契约

| 字段 | 必填 | 说明与约束 |
| :--- | :---: | :--- |
| `title` | 必填 | 准确、简洁、工程导向的英文主标题，避免夸张营销措辞 |
| `subtitle` | 必填 | 一句话英文副标题，清晰概括文章拆解路径或技术范围 |
| `keywords` | 必填 | 3–5 个规范英文技术关键词；中文源中的 ASCII 专词原样保留，中文关键词**必须严格按 `scripts/i18n-glossary.json` 映射**，且保持顺序一致（确保 `keywords[0]` 为核心主词） |
| `summary` | 必填 | 1–2 句纯文本英文摘要，展示在首页、专栏与归档卡片中 |
| `sourceUpdated` | 必填 | `"YYYY-MM-DD"`，必须与中文源文档的 `updated` 一致（若中文源未填 `updated`，则取 `date`） |
| `originalNote` | 条件可选 | **仅当**中文源文档声明 `original: true` 且包含自定义说明时填写（单行英文原创方法说明与引用提示）；其余情况省略 |

- **结构字段自动继承（禁止重复书写）**：`date`、`updated`、`category`、`featured`、`original`、`draft` 均由构建期从中文规范源 `<slug>.md` 自动继承，避免双语元数据漂移。
- **轻量解析器硬性限制**：
  1. **禁止多行 YAML 折叠块**（`|` / `>`）或折行字符串；每个标量字段必须独占一行。
  2. **禁止转义双引号 `\"`**：解析器只剥离最外层配对引号，不反转义 `\"`。英文字符串内部需要引号时，外层用 `"..."`，内部改用单引号 `'...'` 或弯引号 `“...”`。
  3. 含英文冒号 `:` 的字段统一用双引号 `"..."` 包裹；单个关键词内部不得包含逗号 `,`。

### 标准模板

```yaml
---
title: "GPU Memory Hierarchy and Triton Kernel Optimization from Roofline Bounds"
subtitle: "Operator fusion, tiled computation, and coalesced memory access across HBM, L2, and SRAM"
keywords: ["Triton", "CUDA", "Roofline", "Kernel Fusion"]
summary: "Low-level LLM kernel optimization starts by measuring data movement across HBM, L2 cache, shared memory, and registers. This note derives Roofline bounds and applies them to operator fusion and Triton tiling."
sourceUpdated: "2026-12-03"
---
```

---

## Step 3：工程级技术翻译与结构 1:1 对齐规范

### 3.1 翻译质量、ASD-STE100 英语纪律与去 AI 腔准绳

英文译文必须同时满足工程准确度与 [`.agents/rules/content-authoring.md`](../../rules/content-authoring.md) 第 6.2–6.4 节的 **ASD-STE100（Issue 9）STE-Flavored 约束**（并由 `npm run style:audit -- --strict` 机检阻断）：

1. **准确且一词一义（Accurate & One Term per Concept, STE 1.3/1.11）**：严格遵循 [`scripts/i18n-glossary.json`](../../../scripts/i18n-glossary.json) 术语映射；同一实体全文固定使用一个英文术语（例如严格区分 `session`、`training row`、`leaf`、`rollout`，不为求变化轮换同义词），不曲解公式、边界条件或不确定性限定（保留 `may`、`under condition X` 等 Modality）。
2. **短句、主动语态与禁用分号（STE 3.6 / 3.7 / 4.1 / 8.1）**：
   - 操作步骤句 **≤ 20 词**，原理描述句 **≤ 25 词**（全篇超 25 词句占比须 `<= 20%`，建议 `< 10%`）；单句只表达一个状态变化或一层因果。
   - 正文（代码与公式外）**禁用分号 `;`**，将分号并列句拆成句号独立句。
   - 优先主动语态与显式主语（`The gateway matches...`），用直接动词替代名物化（`analyze` 而非 `perform an analysis of`），避免 4 词及以上连续名词堆叠（STE 2.1）。
3. **零 AI 副词、零短语动词水词与零咨询腔（STE 9.3 & §6.2）**：
   - Frontmatter 禁用 `Panorama`、`Dissecting`、`Explained`、`Demystifying`、`When X Meets Y`、`Memory Ledger`、`Co-Design`、`Grounded in ... this guide`、`unpacks`、`breaks down`、`walks through`。
   - 正文禁用 `cleanly`、`crucial`、`crucially`、`literally`、`fundamentally`、`simply`、`quietly`、`silently`、`transparently`、`naturally`、`seamlessly`、`elegantly`、`table stakes`、`takeaways`、`pitfalls`、`landscape`、`paradigm`、`backbone`、`guardrails`、`ledger`、`spectrum`、`underscores`、`highlights`、`consequently`、`moreover`、`furthermore`、`closing the ... gap`、`next milestone` 以及模糊短语动词（`spin up`、`dive into`、`walk through`、`kick off`）。
4. **逻辑连贯与自然段优先**：完整保留中文源的因果与权衡，不把中文自然段退化回加粗冒号清单；`####` 小节与中文源保持一致对应。

### 3.2 结构、公式、代码与资产严格对齐规则

1. **标题层级 1:1 严格对齐**：
   - 正文同样**不写 `# H1`**，从 `##` 和 `###` 起步。
   - 保持 `##` 与 `###` 标题的**总数量与出现顺序与中文源文档 1:1 完全一致**——阅读器在文章中途切换语言时依赖 TOC 标题索引同步滚动位置，且 `npm run i18n:status -- --strict` 会强制校验标题数量对齐。
2. **数学公式（KaTeX）**：
   - 原样保留全部 `$...$` 与 `$$...$$` 数学公式、符号变量、下标与宏，**仅翻译**公式内的中文文本（如 `\text{显存}` → `\text{memory}`）。
   - 普通英文段落中若出现多个美元金额符号，改写为 `USD` 或转义 `\$`，避免误触发行内 KaTeX 解析。
3. **代码块**：
   - 保持代码围栏数量、语言标识与所有可执行代码逻辑、变量名、张量形状、数值与命令行参数**完全不变**。
   - **仅翻译**代码中的中文注释与面向读者的说明字符串；代码块围栏含 `title="..."` 时，保留真实文件名，仅翻译描述性中文短语。
4. **共享图片与 SVG（禁止复制 SVG）**：
   - `.en.md` 中所有图片与 SVG 必须与中文源文档保持**完全一致的 `./assets/<file>` 相对路径与出现数量**。
   - **严禁**为翻译复制或重绘 `.en.svg`；仅将 Markdown 图片的 `alt` 图注（`![English caption](./assets/...)`）及 HTML `<img alt="...">` 翻译为准确简洁的英文图注。
5. **Mermaid 图表（就地翻译）**：
   - 在 `<slug>.en.md` 中**直接就地翻译** ```` ```mermaid ```` 代码块内的节点标签、边文字及首行 `%% caption: ...` 图注。
   - 含括号 `()`、方括号 `[]`、冒号 `:` 或特殊字符的节点文案必须用双引号包裹（如 `A["Rollout Worker (Async)"]`），禁止插入 `<div>`/`<span>`/`<script>` 标签。
6. **交互式 HTML 实验台（```` ```interactive ````）**：
   - 保持围栏内 `./assets/<topic>-lab.html` 相对路径与 `height` 属性不变，**仅翻译**围栏上的 `title="..."` 为英文。
   - 交互式实验台运行时通过 `syscraft-lang` 协议自动响应中英文切换（规范见 `content-authoring.md` 第 4.5 节）。
7. **Callout、折叠块与站内链接**：
   - 保留 `> [!NOTE]` / `> [!TIP]` / `> [!IMPORTANT]` / `> [!WARNING]` 标记，翻译同行自定义标题与正文内容（无自定义标题时构建期自动渲染 `Note` / `Tip` / `Important` / `Warning`）。
   - 翻译 `<details><summary>...</summary>` 的摘要与内容。
   - **保留规范站内路径 `/post/<slug>`**（不要手动改写为 `/en/post/<slug>`；构建期 `markdown-compiler.ts` 在英文编译模式下会自动将 `/post/<slug>` 与旧 `#/post/<slug>` 重写为 `/en/post/<slug>` 或单文件模式的 `#/en/post/<slug>`）。
8. **参考文献（`## 参考文献` → `## References`）**：
   - 将文末 `## 参考文献` 标题译为 `## References`。
   - 原样保留全部论文标题、作者、发表年份、arXiv 编号与已核验官方 URL，仅将破折号 `—` 后的简明对应说明翻译为英文。
9. **零残留中文与公开仓库脱敏**：
   - 通读检查 `.en.md` 的 Frontmatter、正文、表格、图注、Mermaid 块、公式 `\text{...}` 与代码注释，确保无意外残留中文字符。
   - 严守公开仓库脱敏底线，不得带入内部项目代号、私有路径或敏感凭据。

---

## Step 4：运行双语、ASD-STE100 与构建全量门禁

翻译完成并保存 `content/<pillar>/<slug>.en.md` 后，按顺序执行以下验证：

1. **运行单篇 ASD-STE100 与 AI 味硬门槛**（检查英文 `> 25` 词句占比 `<= 20%`、零分号、零 AI 副词/模板词、加粗冒号占比及引用 SVG 标签；若同步修订已有 `.en.md`，追加 `--retention` 核验引用/URL/公式零丢失）：
   ```bash
   npm run style:audit -- --strict --file content/<pillar>/<slug>.en.md
   ```
2. **运行全量一键门禁**（依次通过 `i18n:status -- --strict`、`content:audit`、`style:audit -- --strict`、`lint` 与 `build`，编译分语言虚拟清单/搜索索引、按篇英文分包、`dist/en/index.html`、`/rss-en.xml` 与含 `hreflang` 的 `sitemap.xml`）：
   ```bash
   npm run check
   ```
3. **核查首屏预算与仓库卫生**：
   - 确认 `dist/assets/index-*.js` 保持 `gzip < 130 KB`、`dist/assets/index-*.css` 保持 `gzip < 10 KB`。
   - 确认 `git status -s` 中**没有**意外修改 `package-lock.json` 或复制多余 SVG 文件。
4. **交互与图表复核（如涉及）**：
   - 若文章含 Mermaid 图表或 ```` ```interactive ```` 交互式实验台，在本地预览（`npm run dev` / `npm run preview`）访问 `/en/post/<slug>`，确认英文图表渲染清晰无裁切、实验台响应中英文切换且亮/暗双模式正常。

---

## Step 5：向用户汇报

以简洁清单汇总本次翻译/同步结果：
- 新增或更新的配对文件路径（`content/<pillar>/<slug>.en.md`）与英文线上路由（`/en/post/<slug>` → `https://syscrafts.dev/en/post/<slug>`）
- `sourceUpdated` 对齐日期与归一化后的英文 `keywords`（如有新增词条至 `scripts/i18n-glossary.json`，一并说明）
- `style:audit --strict` 英文句长（`> 25w` 占比）、分号数与综合 AI 味分
- `npm run check` 全量门禁结果与首屏主包体积状态
