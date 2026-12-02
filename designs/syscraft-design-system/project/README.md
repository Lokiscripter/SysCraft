# SysCraft Design System

> 日拱一卒，打磨大规模 AI 系统的工程手艺。

本设计系统沉淀 `SysCraft · Zuming`（Zuming 的系统手艺）的视觉语言与组件规范，面向长期迭代的 AI 系统工程个人空间与 Markdown 知识库。

## 美学定位

- **色彩立场**：融合 Anthropic Claude Docs 暖纸陶土色视觉规范——浅色模式采用暖白纸（`#faf9f5`）+ 暖炭墨（`#1f1e1c`）+ 陶土色强调（`#c15f3d` / `#da7756`）；深色模式采用暖黑底（`#181816`）+ 陶土色（`#da7756`），长时间阅读护眼克制。
- **字阶克制**：正文区域严格锁定 3 级字阶（`22px` / `16px` / `14px`），英文字体采用 `Inter`，中文字体采用思源黑体（`Source Han Sans` / `Noto Sans SC`），代码块采用 `JetBrains Mono`，日期与计数开启 `tabular-nums`。
- **阅读架构**：个人主页导览 + Mintlify 风格三栏阅读器（左可折叠目录树 + 中 `840px` 宽正文区 + 右粘性大纲），结合 Diátaxis 内容分类。
- **克制动效**：仅在栏目滑块、目录折叠、交互式系统架构图谱、`⌘K` 检索面板和阅读进度条上使用 `150ms–210ms` 的 `cubic-bezier(0.22, 1, 0.36, 1)` 缓动，并完整响应 `prefers-reduced-motion`。

<!-- open-artifact:usage (generated, do not edit) -->
## Consuming this system (generated — do not edit)

Load the compiled tokens; every token is a CSS custom property and every text style a class:

```html
<link rel="stylesheet" href="tokens.css">
```

Themes: `light`, `dark`. The first applies by default; set `data-theme="<id>"` on any element to switch its subtree.

For example `var(--bg-page)`, `var(--space-1)`, `var(--radius-sm)`.

Text styles are classes: `<h1 class="masthead-title">`.


## Index (generated — do not edit)

- `api/tokens.md` — Tokens
- `api/components/PillarTabs.md` — PillarTabs
- `api/assets.md` — Assets
- `api/assets/Brand.md` — Brand
- `api/README.md` — SysCraft Design System — agent reference
<!-- /open-artifact:usage -->
