---
name: syscraft-review-article
description: SysCraft 技术文章深度审校与全站内容体检统一入口，支持（Mode A）单篇深度审校：一手出处事实核验、公式/边界与跨篇一致性审查、图文同步、基于 scripts/style-audit.mjs 的 ASD-STE100 量化去 AI 味重构与 --retention 事实留存校验；以及（Mode B）全站发布前批量体检（双语对齐、资产死链、AI 味硬门槛与首屏构建预算）。作为所有新文章入库（syscraft-publish-article）与存量文章大改的必经门禁，当用户要求"校对文章"、"审稿"、"核对数据与出处"、"去 AI 味"、"降 AI 味分"、"体检内容库"、"检查文章规范"、"检查双语一致性"或"排查死链"时使用。
---

# SysCraft 文章深度审校与内容体检流

本技能统一承接**单篇深度审校（Mode A）**与**全站内容体检（Mode B）**。所有规则细则与词表以 [`.agents/rules/content-authoring.md`](../../rules/content-authoring.md)（特别是 §6.1–6.4）为唯一事实源，自动化硬门槛统一执行 `scripts/{i18n-status,content-audit,style-audit}.mjs`。

**不可违背底线**：只基于核验过的一手材料或作者明确给出的实证经验修正事实，严禁凭记忆编造论文数据、PR/Commit 或加速比，严禁弱化适用条件，严禁在正文留下「AI 评分/润色记录」元信息。

---

## Mode A：单篇深度审校与 ASD-STE100 校准（入库/大改必经）

### Step 1：全量通读、跨篇盘点与量化摸底
1. 通读中文规范源 `content/<pillar>/<slug>.md`、配对 `.en.md`（若已存在）及文中引用的全部 `./assets/*`、Mermaid 与交互 HTML 文案：
   ```bash
   rg -o '\./assets/[^)"'"'"'\s]+' content/<pillar>/<slug>.md | sort -u
   ```
2. 检查站内 `/post/<other-slug>` 互引与同主题文章，防止跨篇工程结论打架；列出待核验的 arXiv、PR/Commit、基准数字、公式与边界条件清单。
3. 运行单篇量化摸底，记录改前综合 AI 味分与四维子分（`Struct` / `Cliche` / `STE` / `T61`）：
   ```bash
   npm run style:audit -- --file content/<pillar>/<slug>.md --verbose
   ```

### Step 2：一手出处与基准口径核验（Fact-Check）
1. **文献元数据**：查验论文原文/arXiv HTML 的最新正式题名、编号、作者、年份及实验精确数值/硬件设置，杜绝数字错位或张冠李戴。
2. **开源实现**：通过 `gh api` 或上游源码核实引用的 PR、Commit SHA、文件路径、内核名与 CLI 参数真实存在，明确适用架构/后端限制。
3. **基准分母**：区分单算子微基准与端到端服务延迟/吞吐，明确每个加速比与开销百分比的对比基线。

### Step 3：逻辑、公式与工程边界审查
1. **定义与自洽性**：核查小节标题、表格定义、正文机制与同篇缩写无冲突（如避免不同含义复用同一缩写 `R2`/`R3`）。
2. **公式与算例复算**：复算手算算例、闭/半开区间边界、张量维度、并行切分分母与通信量公式，确保伪代码与正文一致。
3. **拒绝教条式结论**：审视每句「必须/通常开启 X」，补齐前置条件、条件满足时可省略的收益，并厘清正交问题边界。

### Step 4：图文同步、互引与渲染雷区排查
1. 正文修正核心观点、数据或术语后，**同步更新**关联 `./assets/*.svg`、Mermaid 与 `./assets/*.html`（需绘改或视觉复核时调用 [`.agents/skills/syscraft-visual-asset/SKILL.md`](../syscraft-visual-asset/SKILL.md)）。
2. 将悬空「见图 N」改为明确章节指向（如「见 3.2 节配图」）；检查 `##`/`###` 序号连续、无 `# H1`、站内 `/post/<slug>` 均真实存在；排查普通正文未转义成对 `$`。

### Step 5：ASD-STE100 结构重构与去 AI 味校准
严格对照 `content-authoring.md` §6.1–6.4 执行「**保量拆句**」重构（100% 保留已核验事实、引用、URL、公式与边界）：
- **元数据与开篇**：清除标题/副标题/摘要模板词与三段式套壳开篇，保持单行 YAML 合法。
- **句法与结构**：正文禁分号（STE 8.1）；英文描述句 `≤ 25` 词、操作句 `≤ 20` 词，中文机制句 `25–45` 字；显式主语与主动语态、动词替代名词化、拆 4+ 词名词串、一词一义且保留 Modality 限定强度。
- **去清单腔与空泛结语**：正文（剔除参考文献）加粗冒号列表 `<= 40%`，超载综述子弹拆改为 `####` 小节 + 短段，删除无新事实的趋势展望尾节。
- **去套话与术语自然化**：清除中英文隐喻/伪口语/研报腔/AI 副词与共享 SVG 宣传标签；按 §6.1 自然化中文生硬直译词；完成公开仓库脱敏终审。

### Step 6：双语同步与硬门槛验收
1. 存量双语文章须同步更新同目录 `.en.md`（或调用 [`.agents/skills/syscraft-translate-article/SKILL.md`](../syscraft-translate-article/SKILL.md)），保持 `##`/`###` 标题、代码块与共享 `./assets/` 1:1 对齐，并同步 `sourceUpdated`。
2. 运行单篇硬门槛 + 事实留存校验，确认综合 AI 味分 `<= 10.0`（目标 `<= 5.0`）、0 违例且 0 引用/URL/配图/链接/代码块/公式/不可变 Frontmatter 丢失：
   ```bash
   npm run style:audit -- --strict --retention --file content/<pillar>/<slug>.md
   ```
3. 运行全量一键门禁（若为尚未翻译的新文初稿，先用 `i18n:status -- --allow-missing` 替代 `--strict`）：
   ```bash
   npm run check
   ```

---

## Mode B：全站内容库与发布前批量体检

当需要批量体检全站文章、排查死链/双语过期/AI 味回归或准备发布时，按以下 2 步执行：

1. **执行一键全量自动化门禁**（依次运行 `i18n:status --strict`、`content:audit`、`style:audit --strict`、`lint`、`build`）：
   ```bash
   npm run check
   ```
   - 仅严查本次 `git` 新增/修改文件并核验留存（对被触碰的 6 篇历史 P3 文件自动取消棘轮豁免）：
     ```bash
     npm run style:audit -- --strict --changed --retention
     ```
   - 需要机器可读明细时运行 `npm run style:audit -- --json` 或 `npm run i18n:status -- --json`。
2. **人工发布前复核清单**：
   - 核查 `content:audit` 输出的 `[INFO][VISUAL-COVERAGE]`，确认新增/修订文章的架构与流程小节均已配图（§4.6）。
   - 核查新增文章 `keywords[0]` 质量、已发布文章 `slug` 未被改动、共享 SVG 未复制 `.en.svg`。
   - 核对构建产物与性能预算：`dist/assets/index-*.js`（`gzip < 130 KB`）、`dist/assets/index-*.css`（`gzip < 10 KB`）、`dist/en/index.html`、`rss.xml`、`rss-en.xml`、`sitemap.xml` 齐全，且 `git status -s` 未修改 `package-lock.json`、无符号链接。
   - 若本轮改动了 SVG、Mermaid 或交互 HTML，按 `syscraft-visual-asset` Step 3 完成视觉抽检。

---

## 交付汇报清单

- **Mode A**：事实/公式/边界修正清单 + 同步更新的配图 + `style:audit` 前后量化对比（综合分、四维子分、加粗冒号%、分号数、EN `> 25w`%、`--retention` 结果）+ `npm run check` 状态。
- **Mode B**：双语覆盖率、全站 AI 味硬门槛与资产体检摘要、需作者确认的非阻断提醒、主包体积与构建状态。
