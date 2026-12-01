# SysCraft Design System

> 日拱一卒，打磨大规模 AI 系统的工程手艺。

本设计系统沉淀 `SysCraft · Zuming`（Zuming 的系统手艺）的视觉语言与组件规范，面向长期迭代的 AI 系统工程个人空间与 Markdown 知识库。

## 美学定位

- **色彩立场**：以冷调建筑石色（`#f5f7fa`）与光学白纸（`#ffffff`）作为默认阅读表面，辅以单一光刻钴蓝（`#1a56db`）强调色；深色模式采用低噪石墨黑（`#0b0e14`）与冰蓝强调色（`#5b9bff`），拒绝紫光霓虹与廉价装饰。
- **字阶克制**：正文区域严格锁定 3 级字阶（`22px` / `16px` / `14px`），使用 `IBM Plex Sans` + `Noto Sans SC` + `IBM Plex Mono`，日期与计数开启 `tabular-nums`。
- **结构留白**：使用 `1px` 建筑细线与留白建立层级，拒绝卡片套卡片与无意义圆角徽章。
- **克制动效**：仅在栏目滑块、交互式系统架构图谱、`⌘K` 检索面板和阅读进度条上使用 `150ms–210ms` 的 `cubic-bezier(0.22, 1, 0.36, 1)` 缓动，并完整响应 `prefers-reduced-motion`。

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
