---
name: syscraft-content-audit
description: 对 SysCraft 中 content/ 目录下的中英文 Markdown 文章（含配对 .en.md）、配图与交互式 HTML 资产执行发布前体检，涵盖双语对齐、Frontmatter 合规、资产体积与死链、Mermaid/交互演示校验，以及基于 scripts/style-audit.mjs 的 AI 味 0-100 量化评分、ASD-STE100 硬门槛与 --retention 事实留存校验。当用户要求"检查文章规范"、"体检内容库"、"检查双语一致性"、"查 AI 味分"、"排查图片死链"或准备批量发布文章前使用。
---

# SysCraft 内容库体检流程

本技能用于对单篇新文、双语译文或整个 `content/` 目录执行系统化**自动化结构、资产与 AI 味硬门槛体检**，规则依据 [`.agents/rules/content-authoring.md`](../../rules/content-authoring.md)、[`.agents/skills/syscraft-translate-article/SKILL.md`](../syscraft-translate-article/SKILL.md) 与 [`scripts/i18n-glossary.json`](../../../scripts/i18n-glossary.json)。文章的一手出处事实核验、逻辑/工程边界复核与深度 ASD-STE100 重构由 [`.agents/skills/syscraft-proofread-article/SKILL.md`](../syscraft-proofread-article/SKILL.md) 负责。

---

## Step 1：运行三项零依赖自动化巡检脚本

所有自动化巡检均已固化为仓库内跨平台零依赖 Node ESM 脚本（Windows / Linux / macOS 一致执行，不再维护散落内联代码）：

### Step 1A：双语覆盖率、配对与结构对齐校验

```bash
npm run i18n:status -- --strict
```

重点校验：
- **配对与无孤儿**：每篇 `<slug>.en.md` 在同栏目存在对应中文源 `<slug>.md`。
- **`sourceUpdated` 时效性**：英文版 `sourceUpdated` 不得早于中文源 `updated`（缺省取 `date`）。
- **结构 1:1 对齐**：`##` / `###` 标题数量、相对图片路径与代码围栏数量与中文源一致。
- **关键词词表与零中文残留**：中文关键词均已录入 `scripts/i18n-glossary.json` 并在 `.en.md` 中规范映射；`.en.md` 无残留中文。
- 若新中文初稿尚未补齐 `.en.md`，可暂用 `--allow-missing`；支持 `--json` 输出。

### Step 1B：全站元数据、静态资产、Mermaid 与交互式 HTML 巡检

```bash
npm run content:audit
```

由 [`scripts/content-audit.mjs`](../../../scripts/content-audit.mjs) 自动校验：
- 中英文 Frontmatter 必填字段、`category` 与父目录一致、`YYYY-MM-DD`、`slug` 全站唯一、`featured: true` 不超过 1 篇、单行 YAML 解析器硬限制（禁止 `|`/`>` 与 `\"`）
- 同语种 `keywords` 大小写/空格去重、`scripts/i18n-glossary.json` 词表一致性
- 文章内所有相对图片路径（`./assets/...`）与 ```` ```interactive ```` 相对 `.html` 路径存在性
- `assets/` 孤儿资产、命名规范（ASCII 小写 kebab-case）、支持格式与体积预算（普通位图 `> 300 KB` 警告、`> 500 KB` 阻断；GIF `> 200 KB` 警告；SVG `> 100 KB` 警告；交互式 `.html` `> 200 KB` 警告、`> 400 KB` 阻断；加 `--strict-warnings` 可将警告升级为阻断）
- 正文禁用 `# H1` 与空 `alt` 图片 `![]()`、```` ```mermaid ```` 图表关键字与原始 HTML 标签校验
- **架构与流程配图覆盖率提示**（`[INFO][VISUAL-COVERAGE]`）：扫描标题含架构/流程/数据流/状态机/时序/拓扑等关键词却未含图解的小节，供 Step 2 第 1 项核查。

### Step 1C：AI 味 0–100 量化评分、ASD-STE100 硬门槛与事实留存校验

```bash
npm run style:audit -- --strict
```

由 [`scripts/style-audit.mjs`](../../../scripts/style-audit.mjs) + [`scripts/style-baseline.json`](../../../scripts/style-baseline.json) 作为单一事实源执行：
- **四维量化评分（0–100）**：核算 `Struct`（加粗冒号/超载子弹/套壳开篇/研报句式）、`Cliche`（标题与摘要模板词/隐喻/伪口语/EN AI 副词）、`STE100`（中英文长句/STE-8.1 分号/弱名词化/EN `> 25 词` 占比）与 `Term61`（§6.1 中文生硬直译）。
- **硬阻断红线（退出码非零）**：
  - 综合评分 **`<= 10.0`**（目标 `<= 5.0`），中英文标题/摘要模板词 **`= 0`**
  - 正文加粗冒号列表占比（剔除参考文献，列表项 `>= 8`）**`<= 40%`**，超载子弹 **`<= 1`**
  - STE-8.1 正文分号：中文 **`<= 2.0/千字`**、英文 **`<= 2`**
  - STE-§6 英文 `> 25 词` 句占比（句子数 `>= 10`）**`<= 20%`**
  - 中文套话/隐喻 `<= 2`、英文 AI 副词 `<= 2`、§6.1 直译术语 **`= 0`**、全部共享 SVG `<text>` 宣传/隐喻标签 **`= 0`**
- **历史 6 篇 P3 棘轮豁免**：`scripts/style-baseline.json` 中冻结的 6 篇 P3 基准文章在默认 `--strict` 下受评分上限棘轮保护（防止退化）；一旦通过 `--changed` 或 `--file` 主动修改，豁免自动失效并按新文章全量硬门槛验收。
- **高频子模式**：
  ```bash
  # 单篇/未翻译中文初稿实时校准（自动联动检测引用的 ./assets/*.svg）
  npm run style:audit -- --strict --file content/<pillar>/<slug>.md

  # 增量严查 git 变更/新增文件，并对比 HEAD 验证 arXiv/URL/配图/站内链接/代码块/公式/不可变 Frontmatter 零丢失
  npm run style:audit -- --strict --changed --retention

  # 输出机器可读 JSON（供 Agent 定位具体违规项）
  npm run style:audit -- --json
  ```

---

## Step 2：人工复核内容与双语质量

在自动巡检通过后，针对新增或修改的中英文文章逐项复核：
1. **架构与流程配图覆盖率核查（强制门禁）**：逐节检查本次新增或修改文章的全部 `##` / `###` 小节；凡解释**系统架构、模块交互、请求/数据执行流程、状态机流转、内存/页表结构或跨流/跨进程时序**的小节，必须配套至少一张直观图解（Mermaid 或共享离线 SVG；高密度动态推演可配交互式 HTML），严禁仅用大段文字与代码块干讲架构或流程。核对中英文 1:1 对齐（共享 SVG 仅译 `alt`，Mermaid 就地翻译且无残留中文）。
2. **首关键词质量**：`keywords[0]`（中/英）是否最能代表文章主题（决定列表页主标签观感），且中文新增关键词已同步录入 `scripts/i18n-glossary.json`。
3. **Slug 稳定性**：确认未随意修改已发布文章的文件名（否则会破坏 `/post/<slug>`、`/en/post/<slug>` 永久链接、Giscus 评论绑定与 D1 阅读量计数）。
4. **共享配图与 SVG 可读性**：确认 `.en.md` 与 `.md` 共享完全相同的 `./assets/<file>` 未复制 SVG；若新增 SVG 图，确认根元素有显式浅色背景填充、显式 `viewBox` + `width`/`height`，并优先采用简洁英文标签。
5. **英文翻译与 STE100 品质**：确认 `.en.md` 遵循 [`.agents/rules/content-authoring.md`](../../rules/content-authoring.md) 第 6.2–6.4 节（描述句 ≤ 25 词、禁分号、主动语态、无 AI 咨询腔与生硬直译），且 `## 参考文献` 已规范译为 `## References`、站内链接保持 `/post/<slug>`。
6. **Mermaid 亮/暗双模式与双语渲染**：若正文包含 ```` ```mermaid ```` 图表，在本地预览（`npm run dev` / `npm run preview`）或无头浏览器中检查中/英文与亮/暗模式，确认无 Mermaid 报错 SVG、标签清晰可读且无文字裁切。
7. **交互式 HTML 实验台核验**：若正文包含 ```` ```interactive ```` 演示，在本地预览或无头浏览器中测试亮/暗模式、中/英文一键切换（`syscraft-lang` 实时同步、无残留中文）与「展开全屏」弹窗，确认自动高度缩放无双滚动条、正文窄栏（~`700px`）与全屏模式（`94vw`）布局均无重叠裁切、控制台零报错。
8. **公开仓库脱敏与语调检查**：确认全篇中英文 Markdown、代码注释、SVG 与 HTML 不含内部项目代号、私有路径或敏感凭据，且无浮夸宣传措辞。

---

## Step 3：运行一键全量发布门禁与首屏体积校验

```bash
npm run check
```

等价于依次通过 `npm run i18n:status -- --strict && npm run content:audit && npm run style:audit -- --strict && npm run lint && npm run build`。

构建完成后核查首屏主包体积预算与双语静态产物，防止文章正文、跨语种清单或重型依赖被意外打入首页主包：
- `dist/assets/index-*.js`：`gzip < 130 KB`
- `dist/assets/index-*.css`：`gzip < 10 KB`
- 双语产物齐全：`dist/en/index.html`、`dist/rss.xml`、`dist/rss-en.xml` 及带 `hreflang` 的 `dist/sitemap.xml`
- `git status -s` 中未意外修改 `package-lock.json`

向用户汇总巡检结果：列出双语覆盖率、AI 味量化得分与硬门槛状态、仍需作者确认的建议项、主包体积与构建状态。
