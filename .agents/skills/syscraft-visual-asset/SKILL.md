---
name: syscraft-visual-asset
description: 为 SysCraft 技术文章设计、制作、归档、优化与视觉验收各类图表与交互资产，覆盖静态共享 SVG 架构图、WebP 截图/动图、Mermaid 图表与自包含交互式 HTML 实验台（含 syscraft-theme / syscraft-lang / syscraft-resize 三协议）。当用户要求"画一张 SVG 架构图"、"给文章配图"、"做个交互式 HTML 演示/实验台"、"写 Mermaid 流程图/时序图"、"检查图表暗黑模式/文字裁切"或"清理 SVG 宣传标签"时使用。
---

# SysCraft 视觉配图与交互式实验台制作流

本技能专职处理文章的视觉与交互资产（**不使用 Git LFS**），确保配图清晰准确、适配亮/暗双模式与中/英双语共享，并通过静态与渲染验收。归档路径、体积预算与必配图范围总则见 [`.agents/rules/content-authoring.md`](../../rules/content-authoring.md) §4。

---

## Step 1：按表达诉求选定资产形态

| 诉求场景 | 首选形态 | 存放与引用 | 体积预算 |
| :--- | :--- | :--- | :--- |
| 多泳道架构全景、Roofline / 显存排布、带公式精确对齐图 | **共享静态 SVG** | `content/<pillar>/assets/<topic>-<name>.svg` | `< 80 KB`（`> 100 KB` 警告） |
| UML 类图、协议/RPC 调用时序、简洁状态机与决策流 | **Mermaid 代码块** | 正文内嵌 ```` ```mermaid ```` | 纯文本可 diff |
| 单步推演、参数滑块、状态演进、多场景/节点联动演示 | **交互式 HTML 实验台** | `content/<pillar>/assets/<topic>-lab.html` + ```` ```interactive ```` | `< 120 KB`（`> 200 KB` 警告，`> 400 KB` 阻断） |
| Profiler 截图、终端输出、实测曲线、轻量循环录屏 | **WebP / 动画 WebP** | `content/<pillar>/assets/<topic>-<name>.webp` | 静图 `< 200 KB`（上限 `500 KB`）；动图 `< 150 KB`（避免 `> 200 KB` GIF） |

- 文件名统一 **ASCII 小写字母 + 数字 + 短横线**；单篇超 3 张图可加 `<slug>-01-...` 前缀；严禁把文章配图放进 `public/`。

---

## Step 2：制作与规范化各形态资产

### 2.1 共享静态 SVG（中英文零复制共用）
1. **画布与缩放**：根节点必须声明显式 `viewBox` 与 `width`/`height`（如 `viewBox="0 0 960 600" width="960" height="600"`），并内置**不透明浅色背景底板**（`#FAF9F5` 或 `#FFFFFF` 圆角矩形），防止暗黑模式细线不可见或默认 `300×150` 糊图。
2. **标签与反 AI 套话**：新绘 SVG 优先使用**简洁英文标签**，天然兼顾双语阅读；图内 `<text>` 严禁使用 `REDLINE`、`GUARDRAIL`、`ALWAYS-ON`、`CO-DESIGN`、`ROI`、`SPECTRUM`、`LEDGER`、`PARADIGM`、`TAKEAWAYS` 以及中文 `范式`/`陷阱`/`账本`/`防线`/`红线`/`暗礁`/`兜底`/`标配`/`收口`（由 `style:audit` 强制拦截）。
3. **布局余量与 XML 合法性**：估算字符宽度与边框留白，避免文字压线/溢框；确认特殊字符（`&`、`<`、`>`）正确转义为 XML 实体。
4. **双语共享**：中英文文章引用**完全相同**的 `./assets/<file>.svg`，**严禁**复制 `.en.svg`；仅分别为中文和英文编写有意义的 `alt` 图注（禁止留空 `![]()`）。

### 2.2 Mermaid 代码块
1. 使用标准 ```` ```mermaid ```` 围栏，首行用 `%% caption: 图注文字` 添加图注（兼容 GitHub / Obsidian 与本站 `<figcaption>`）。
2. 节点文本含括号 `()`、方括号 `[]`、冒号 `:` 或 `/` 时必须加双引号（如 `A["BaseEnvironment (ABC)"]`）；禁止写裸 `<`（易触发 HTML 截断）以及 `<div>`/`<span>`/`<script>` 原始 HTML 标签。
3. 控制单图节点密度与横向宽度，节点偏多时优先纵向 `flowchart TD` 或拆图；配对 `.en.md` 中**就地翻译**节点标签、边文案与 `%% caption:`。

### 2.3 交互式 HTML 实验台（```` ```interactive ````）
在编写或修改 `./assets/<topic>-lab.html` 前，**必须先读取**随附协议手册 [`references/interactive-html-protocol.md`](references/interactive-html-protocol.md)，完整落实：
- 纯原生单文件 HTML/CSS/JS（零外部 CDN 脚本/字体强依赖），正文用 ```` ```interactive title="..." height="..." ```` 围栏引用（英文版引用同一 `.html`，仅翻译 `title`）。
- 完整实现 `syscraft-theme`（暖纸/暖黑双主题）、`syscraft-lang`（中/英实时切换且保持播放状态与选中节点）与 `syscraft-resize`（`ResizeObserver` 自动上报高度消除双滚动条）。
- 同时适配正文窄栏（`~700px`）与全屏展开弹窗（`94vw`），并完成公开仓库脱敏排查。

---

## Step 3：静态机检与视觉渲染验收

1. **运行资产与 SVG 标签硬门槛**：
   ```bash
   npm run content:audit && npm run style:audit -- --strict --file content/<pillar>/assets/<file>.svg
   ```
   （若刚改完文章内引用或 Mermaid，将 `--file` 指向对应 `content/<pillar>/<slug>.md`，自动联动扫描引用的全部 SVG。）
2. **XML 合法性与光栅/浏览器视觉抽检**：
   - **SVG 改动**：校验 XML 解析无错；在本地 `npm run preview` 浏览器或无头 Chrome 光栅截图抽检，确认文字无截断、无溢框、亮/暗模式清晰可读。
   - **Mermaid / 交互 HTML 改动**：在本地 `npm run dev` / `npm run preview` 核查中英文页面 `/post/<slug>` 与 `/en/post/<slug>`，确认亮/暗双模式同步、语言一键切换无残留中文、无双滚动条、全屏弹窗布局正常且控制台零报错，验证后关闭预览服务。
3. **向用户汇报**：列出新增/修改资产路径与体积、机检结果及视觉抽检结论。
