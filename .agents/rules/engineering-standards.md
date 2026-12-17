---
trigger: model_decision
description: 修改 Syscrafts 前端代码（src/）、样式（src/styles/）、动效、字体或 Vite/TypeScript 配置时必须遵循的工程规范与性能红线。
---

# Syscrafts 前端工程、视觉与性能规范

修改 `src/`、`index.html`、`vite.config.ts` 或站点样式时，必须遵守以下设计不变量与工程红线。

---

## 1. 视觉系统与字体规范

- **暖纸陶土配色（见 `src/styles/tokens.css`）**：
  - 亮色模式：暖纸底 `#FAF9F5`，炭黑正文，陶土强调色 `#C15F3D`。
  - 暗黑模式：暖黑底 `#181816`，浅米白正文，柔陶土强调色 `#DA7756`。
  - 禁止硬编码纯白 `#FFFFFF` / 纯黑 `#000000` 或冷蓝高饱和主题色，优先复用 `var(--bg-...)`、`var(--ink-...)`、`var(--accent)` 等语义 Token。
- **字体体系（见 `src/styles/fonts.css`、`src/styles/base.css`、`index.html`）**：
  - 英文正文：本地自托管可变字体 `Inter`（带 `size-adjust: 106%` 与中文视觉字高对齐）。
  - 中文正文：`index.html` 延迟非阻塞加载可变思源黑体 `Noto Sans SC`（`wght@400..600`，`media="print"` 转 `all`），不阻塞首屏渲染。
  - 等宽代码：本地自托管可变字体 `JetBrains Mono`，并通过全局 `code, pre, kbd, samp` 及 `.code-pre code` 强制覆盖浏览器 UA 默认 `monospace`（防止 Windows 回退到新宋体 `NSimSun`）。
- **语言与品牌文案**：
  - 站点标题 `Syscrafts · Zuming 的系统手艺`，首页主标题 `Syscrafts`，作者 `Zuming (Jamlee)`。
  - 页面保持克制与留白，不要堆砌装饰性徽章、冗余副标题或内部开发信息。

---

## 2. 性能与运行时硬性红线

1. **零 `lucide-react` 引入**：
   - 所有 UI 图标统一以轻量内联 SVG 组件维护在 [`src/components/Icons.tsx`](../../src/components/Icons.tsx)。
   - **严禁**在 `src/` 中新增 `import ... from 'lucide-react'`（它会把开发环境模块数从 ~50 暴涨到 2000+，拖慢首屏与 HMR）。
2. **Markdown 与 KaTeX 按需懒加载**：
   - `src/lib/markdown.ts` 必须保持动态 `import('../lib/markdown')` 拆包（见 `src/data/posts.ts` 的 `loadMarkdownModule` / `prefetchMarkdownEngine`），避免首页首屏同步打包 `marked`、`katex` 与 `highlight.js`。
3. **60fps 滚动与动效纪律**：
   - **严禁**在 `scroll` 事件中直接、无节流地调用 `getBoundingClientRect()` / `offsetTop` 造成布局抖动（Layout Thrashing）；遵循 `ArticleReader.tsx` 与 `ColumnsView.tsx` 的「缓存偏移量 + `requestAnimationFrame`」模式。
   - 悬停指示条、TOC 轨道等动效优先使用 `translate3d` + 显式尺寸（避免对圆角元素做极端 `scaleY` 导致圆角畸变）。
   - **严禁**在全屏弹窗（如 `CommandPalette`、`ImageLightbox`）或吸顶导航栏使用大面积 `backdrop-filter: blur(...)`；统一使用半透明纯色背景以维持合成层高帧率。
   - 尊重 `@media (prefers-reduced-motion: reduce)`。

---

## 3. Windows 跨平台协作红线

1. **严禁在 Linux/macOS 环境修改或重生成 `package-lock.json`**：
   - 作者本地使用 Windows PowerShell；在 Linux 上运行 `npm install` 会触发 `npm/cli#4828` 删除 `@rolldown/binding-win32-x64-msvc` 等 Windows 可选依赖条目，导致本地 `npm run dev` 报错。
   - 如确需新增 npm 依赖，先明确告知作者由其在 Windows 本地更新锁文件，或优先零依赖实现。
2. **严禁提交 POSIX 符号链接（symlink）**：
   - Windows Git 默认未开启 symlink 支持时会把符号链接检出为纯文本路径文件。跨工具复用配置请使用普通文件或显式文档索引。

---

## 4. 变更校验门禁

完成任何代码修改后，必须依次确认：

1. 静态检查与生产构建通过：
   ```bash
   npm run lint && npm run build
   ```
2. 确认 `git diff --stat` 未意外改动 `package-lock.json` 或无关文件。
3. 若涉及 UI、样式或交互变更，启动本地预览或无头浏览器实测亮/暗双模式与关键交互（如导航切换、阅读器目录、图片灯箱缩放拖拽、`⌘K` 搜索），确认无控制台报错与布局错位。
