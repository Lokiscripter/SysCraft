---
trigger: model_decision
description: 修改 Syscrafts 前端代码（src/）、样式（src/styles/）、动效、字体或 Vite/TypeScript 配置时必须遵循的工程规范与性能红线。
---

# Syscrafts 前端工程、视觉与性能规范

修改 `src/`、`index.html`、`vite.config.ts` 或站点样式时，必须遵守以下设计不变量与工程红线。

---

## 1. 视觉系统、双语排版与字体规范

- **暖纸陶土配色（见 `src/styles/tokens.css`）**：
  - 亮色模式：暖纸底 `#FAF9F5`，炭黑正文，陶土强调色 `#C15F3D`。
  - 暗黑模式：暖黑底 `#181816`，浅米白正文，柔陶土强调色 `#DA7756`。
  - 禁止硬编码纯白 `#FFFFFF` / 纯黑 `#000000` 或冷蓝高饱和主题色，优先复用 `var(--bg-...)`、`var(--ink-...)`、`var(--accent)` 等语义 Token。
- **字体体系与英文模式 `Noto Sans SC` 门控（见 `src/styles/fonts.css`、`src/styles/base.css`、`src/main.tsx`、`index.html`）**：
  - 英文正文：本地自托管可变字体 `Inter`（带 `size-adjust: 106%` 与中文视觉字高对齐，构建期注入 `woff2` Preload）。
  - 中文正文：可变思源黑体 `Noto Sans SC`（`wght@400..600`）采用延迟非阻塞加载，且**仅在中文模式（`locale === 'zh'`）下默认触发**；**纯英文模式（`locale === 'en'`）跳过加载 `Noto Sans SC`**（避免海外英文读者请求中文字体镜像），仅当用户切回中文或打开未翻译的中文回退文章时按需补载。
  - 等宽代码：本地自托管可变字体 `JetBrains Mono`，并通过全局 `code, pre, kbd, samp` 及 `.code-pre code` 强制覆盖浏览器 UA 默认 `monospace`（防止 Windows 回退到新宋体 `NSimSun`）。
  - 英文排版微调：通过 `[data-lang="en"]` 收紧英文正文行高并恢复正常英文断词，同时保持 `--prose-max` 与 `Inter` 缩放一致，确保切换语言无明显版面跳动。
- **双语路由、防闪烁启动与品牌文案**：
  - 站点标题：中文 `Syscrafts · Zuming 的系统手艺` / 英文 `Syscrafts · Zuming's Systems Engineering Notes`，首页主标题 `Syscrafts`，作者 `Zuming (Jamlee)`；零依赖语言上下文与界面文案维护在 [`src/lib/i18n.tsx`](../../src/lib/i18n.tsx)（页面级长文案随对应 `React.lazy` 视图拆包）。
  - 路由采用中文根路径 `/...`、英文前缀 `/en/...`（`file://` 单文件模式对应 `#/en/...`）；`index.html` 在首帧前同步解析 `data-lang`（显式 `/en` 前缀 → `en`，非 `/en` 深链 → `zh`，仅根路径 `/` 读取 `localStorage('syscraft-lang')`，**严禁**按 `navigator.language` 强行跳转）。
  - 顶栏一键语言切换按钮 `#lang-toggle-btn`（`中 / EN`）保持固定尺寸、零下拉菜单、零 CLS；切换语言使用 `history.replaceState` 并保留正文阅读章节位置，同时重算导航/栏目滑动指示条并确保窄屏（`360–390px`）英文导航零横向溢出。
  - 页面保持克制与留白，不要堆砌装饰性徽章、冗余副标题或内部开发信息。

---

## 2. 性能与运行时硬性红线

1. **零 `lucide-react` 引入**：
   - 所有 UI 图标统一以轻量内联 SVG 组件维护在 [`src/components/Icons.tsx`](../../src/components/Icons.tsx)。
   - **严禁**在 `src/` 中新增 `import ... from 'lucide-react'`（它会把开发环境模块数从 ~50 暴涨到 2000+，拖慢首屏与 HMR）。
2. **构建期预渲染、分语言虚拟模块与 $O(1)$ 首屏主包红线**：
   - 所有文章发现、双语配对与正文渲染均由 [`scripts/content-discovery.ts`](../../scripts/content-discovery.ts)、[`scripts/vite-plugin-posts.ts`](../../scripts/vite-plugin-posts.ts)、[`scripts/markdown-compiler.ts`](../../scripts/markdown-compiler.ts) 与 [`scripts/vite-plugin-feeds.ts`](../../scripts/vite-plugin-feeds.ts) 在**构建期完成**，并按语言拆分为三组虚拟模块：
     - **分语言轻量清单（不含全文搜索文本）**：`virtual:syscrafts-manifest/zh`、`virtual:syscrafts-manifest/en`（均异步拆包；构建期在 `index.html` 与生成的 `dist/en/index.html` 中分别注入对应清单的 `modulepreload`）。
     - **按需分语言搜索索引**：`virtual:syscrafts-search/zh`、`virtual:syscrafts-search/en`（仅在打开懒加载的 `CommandPalette` 时按当前语言加载，不进入首页主包）。
     - **按篇按语言预渲染分包**：`virtual:syscrafts-post/zh/<slug>`、`virtual:syscrafts-post/en/<slug>`（中文读者 0 字节英文内容负载，英文读者 0 字节中文正文负载；英文未翻译文章优雅回退加载中文分包并展示提示条）。
   - 构建期同步产出 `/rss.xml`、`/rss-en.xml`（仅收录已译英文文章）与带 `hreflang` 的 `sitemap.xml`。
   - **严禁**在 `src/` 中使用 `import.meta.glob('../../content/**/*.md', { eager: true })` 把文章正文或全站图片映射打进首页主包，也**严禁**在浏览器运行时重新引入 `marked`、`katex` JS 或 `highlight.js`。
   - **首屏资源预算**：首页主包 JS `dist/assets/index-*.js` 必须保持 `gzip < 130 KB`（不随文章数线性增长），首屏 CSS `dist/assets/index-*.css` 保持 `gzip < 10 KB`；`reader.css` 与 `katex/dist/katex.min.css` 仅由懒加载的阅读器 / 专栏视图引入，不得放回 `src/main.tsx`。
   - 保持 `ArticleReader`、`ColumnsView`、`ArchiveView`、`AboutView`、`CommandPalette` 路由/弹窗级 `React.lazy` 拆包，以及 `prefetchPost(slug, locale)` / `prefetchLocale(targetLocale, activeSlug)` 悬停并行预取，同时兼容 `VITE_SINGLEFILE=1` 单文件预览构建。
3. **阅读量、评论与交互嵌入零阻塞纪律**：
   - 列表页（首页 / 专栏 / 归档）统一通过 [`src/lib/views.ts`](../../src/lib/views.ts) 单次批量 `GET /api/views` 拉取阅读量，**严禁**对每篇文章逐条发请求（N+1）；阅读量严格以规范 `slug` 为主键（中英文切换不重复计数），仅在生产域名 `syscrafts.dev` 且本会话未计数时发 `POST /api/views/:slug`；接口返回前不得造成版面高度跳动（保持 `CLS = 0`）。
   - 文末 Giscus 评论区（[`ArticleComments.tsx`](../../src/components/ArticleComments.tsx)）必须保持 `data-loading="lazy"`、`data-mapping="specific"`、`data-term={post.slug}` 与规范 `<meta name="giscus:backlink">`（统一指向 `https://syscrafts.dev/post/${slug}`，确保中英文共享同一 GitHub Discussion 不分裂）；挂载时传入 `data-lang={locale === 'en' ? 'en' : 'zh-CN'}`，切换语言时通过 `postMessage({ giscus: { setConfig: { lang } } }, 'https://giscus.app')` 实时同步界面语言，并继续使用与 `tokens.css` 对齐的自托管双主题样式 [`public/giscus/light.css`](../../public/giscus/light.css) / [`public/giscus/dark.css`](../../public/giscus/dark.css)（[`public/_headers`](../../public/_headers) 为 `/giscus/*` 配置 `Access-Control-Allow-Origin: *`），离线 `file://` 模式下优雅降级。
   - 交互式 HTML 桥接层（[`src/lib/interactive.ts`](../../src/lib/interactive.ts)）须与 `syscraft-theme` 对称，向沙箱 iframe 注入初始 `data-lang` 并在语言切换时同步发送 `{ type: 'syscraft-lang', lang }` 消息与自定义事件。
4. **60fps 滚动与动效纪律**：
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

1. 双语状态校验（如涉及内容或构建脚本）、静态检查与生产构建通过：
   ```bash
   npm run i18n:status -- --strict && npm run lint && npm run build
   ```
2. 确认首屏产物满足预算（`dist/assets/index-*.js` `gzip < 130 KB`、`dist/assets/index-*.css` `gzip < 10 KB`），且 `git diff --stat` 未意外改动 `package-lock.json` 或无关文件。
3. 若涉及 UI、样式或交互变更，启动本地预览或无头浏览器实测亮/暗双模式、中/英文一键切换（含文章中途切换滚动位置保持、窄屏 `360px` 顶栏零溢出、纯英文模式跳过 `Noto Sans SC` 请求）与关键交互（导航切换、阅读器目录、图片灯箱、交互式 HTML 实验台、`⌘K` 搜索），确认无控制台报错与布局错位。
