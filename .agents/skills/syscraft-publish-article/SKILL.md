---
name: syscraft-publish-article
description: SysCraft 技术文章从草稿到双语上库的端到端发布主线编排流（定栏目与唯一 slug、提取归一化 keywords、撰写符合 ASD-STE100 的中文规范源、调用 syscraft-visual-asset 配图、调用 syscraft-review-article 深度审校与过硬门槛、调用 syscraft-translate-article 生成英文配对版并执行 npm run check）。当用户要求"新增文章"、"把这篇笔记入库"、"整理技术文档"、"发布一篇新博客"或"从写作到上线"时使用。
---

# SysCraft 技术文章端到端发布流（主线编排器）

本技能负责一篇文章从立项/草稿到双语正式上库的完整编排。所有静态规范均以 [`.agents/rules/content-authoring.md`](../../rules/content-authoring.md) 为唯一事实源；各专业工序分别委托给对应专职 Skill，**不可跳过 Step 5（审校与硬门槛）与 Step 7（全量门禁）**。

---

## 全流程阶段图

```text
Step 1 定栏目与唯一 slug -> Step 2 归一化 keywords -> Step 3 写中文规范源
  -> Step 4 配图与图解 (syscraft-visual-asset)
  -> Step 5 事实核验与 STE100 校准 (syscraft-review-article)
  -> Step 6 英文配对翻译 (syscraft-translate-article)
  -> Step 7 npm run check 全量门禁与交付
```

---

## Step 1：确定栏目归属与全站唯一 Slug

1. 参照 `content-authoring.md` §1.1 判定归属栏目（`model-architecture` / `pre-training` / `post-training` / `inference` / `hardware-kernel` / `craft-notes`）。
2. 设计 ASCII 小写短横线文件名 `<slug>.md`（2–5 个词；`slug` 同时绑定 `/post/<slug>`、Giscus 评论键与 D1 阅读量主键，发布后不可随意改名）。
3. 核查跨全部 6 个栏目的 slug 唯一性：
   ```bash
   find content -maxdepth 2 -name "*.md" | sort
   ```

## Step 2：扫描并归一化 `keywords`

1. 先检索全站已有关键词，优先复用标准拼写与大小写：
   ```bash
   rg "^keywords:" content/
   ```
2. 按 `content-authoring.md` §3 提取 **3–5 个**高信息量关键词，将最核心技术词排在第 1 位（列表页默认显示 `keywords[0]`），剔除泛词。
3. 若引入新的中文关键词，同步在 [`scripts/i18n-glossary.json`](../../../scripts/i18n-glossary.json) 的 `keywords` 节点补全对应英文标准词条。

## Step 3：撰写中文规范源（`content/<pillar>/<slug>.md`）

1. **Frontmatter**：遵循 `content-authoring.md` §2 单行解析器约束（无 `|`/`>`、无 `\"`、含冒号字段用双引号、`category` 与父目录一致、补零日期 `YYYY-MM-DD`、`featured` 默认 `false`）；仅当核心方法为作者原创提出时设置 `original: true`。
2. **标题与正文纪律（写初稿阶段即执行，避免返工）**：
   - 正文移除 `# H1`，章节从 `##` / `###` 起步，复杂并列机制拆为 `####` 子节而非超载分号子弹。
   - 遵循 `content-authoring.md` §5 及 §6.1–6.3：禁用模板标题与三段式套壳开篇、正文禁分号（STE 8.1）、短主动句（25–45 字）、正文加粗冒号列表 `<= 40%`、保留自然行业英文专词（`token`、`reward`、`advantage`、`off-policy`、`KV Cache` 等）、不设空泛趋势预测尾节。
   - 涉及外部论文、报告或开源实现时，文末统一附加 `## 参考文献` 并核验链接；站内链接统一用 `/post/<slug>`。

## Step 4：配套视觉图解（委托 `syscraft-visual-asset`）

逐节核查本文所有涉及系统架构、执行流程、状态机、内存映射或并发时序的 `##` / `###` 小节（`content-authoring.md` §4.6）。凡需要归档图片、绘制共享 SVG、编写 Mermaid 或制作交互式 HTML 实验台时，按 [`.agents/skills/syscraft-visual-asset/SKILL.md`](../syscraft-visual-asset/SKILL.md) 执行并完成视觉验证。

## Step 5：深度审校与中文硬门槛（委托 `syscraft-review-article`）

中文初稿与配图完成后，**必须在翻译前**按 [`.agents/skills/syscraft-review-article/SKILL.md`](../syscraft-review-article/SKILL.md) 的 **Mode A（单篇深审）** 完成一手出处核验、公式/边界审查、图文同步与 ASD-STE100 校准，并确认中文初稿与关联 SVG 一次性通过单篇硬门槛：

```bash
npm run style:audit -- --strict --file content/<pillar>/<slug>.md
```

（须退出码 `0`、综合 AI 味分 `<= 10.0`、目标 `<= 5.0`，且完成公开仓库脱敏排查。）

## Step 6：补齐英文配对版（委托 `syscraft-translate-article`）

中文规范源定稿并过门禁后，按 [`.agents/skills/syscraft-translate-article/SKILL.md`](../syscraft-translate-article/SKILL.md) 生成同目录 `content/<pillar>/<slug>.en.md`（共享同一 `./assets/` 资产，严禁复制 `.en.svg`）。

> 若本轮明确仅暂存中文源（暂不翻译），可在 Step 7 暂用 `--allow-missing` 组合验证，待补齐 `.en.md` 后再通过完整 `npm run check`。

## Step 7：全量发布门禁与交付汇报

1. 运行一键全量门禁（依次覆盖 `i18n:status --strict`、`content:audit`、`style:audit --strict`、`lint`、`build`）：
   ```bash
   npm run check
   ```
2. 核对仓库卫生与构建预算：
   - `dist/assets/index-*.js` 保持 `gzip < 130 KB`、`dist/assets/index-*.css` 保持 `gzip < 10 KB`。
   - `git status -s` 中未改动 `package-lock.json`、无 POSIX 符号链接、无孤儿资产。
3. 以简洁清单向用户汇报：
   - 新增中英文文件路径与线上路由（`/post/<slug>`、`/en/post/<slug>`）
   - 栏目、`keywords`（含复用/新增词表项）及归档视觉资产清单
   - `syscraft-review-article` 核验修正点与 `style:audit` 量化得分（综合分与四维子分）
   - `npm run check` 结果与首屏主包体积
