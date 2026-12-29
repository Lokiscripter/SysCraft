# Agent Engineering Notes

本目录参考 `deepseek-harness` 的 `.agents/notes/` 约定，用于沉淀项目演进中**值得长期记住的架构决策、踩坑复盘与设计背景**，避免不同 Agent 在后续对话中重复踩坑或反复推翻既有决定。

## 与其他目录的分工

- [`AGENTS.md`](../../AGENTS.md)：跨 Agent 统一总纲（Always-On 核心约束与索引）
- [`.agents/rules/`](../rules/)：必须严格执行的硬性规则（内容规范、前端工程规范）
- [`.agents/skills/`](../skills/)：按触发意图正交拆分的 4 个工作流技能（`syscraft-publish-article`、`syscraft-visual-asset`、`syscraft-review-article`、`syscraft-translate-article`）
- `.agents/notes/`（本目录）：记录 **Why**（为什么做某个技术选型、曾经踩过什么环境坑）

---

## 已确立的关键决策摘要

1. **采用 `AGENTS.md` + `.agents/`（复数）且不建 POSIX 软链接**
   - `AGENTS.md` 与 `.agents/skills/<name>/SKILL.md` 被 **DeepSeek Harness**、**Antigravity** 和 **Codex** 三者原生支持；`.agents/rules/*.md` 也被 Antigravity 原生读取（旧版 `.agent/` 单数目录已废弃）。
   - 作者本地在 Windows 环境开发，Git 默认不开启 symlink 支持，因此刻意不创建 `.claude/skills -> ../.agents/skills` 等 POSIX 软链接，避免 Windows 检出损坏指针文件。
2. **文章配图就近归档于 `content/<pillar>/assets/`，不启用 Git LFS**
   - 站点为静态部署且图片以轻量 SVG / WebP 为主；不使用 Git LFS 可避免静态托管平台（GitHub Pages / Vercel / Cloudflare Pages）因 LFS 指针文件导致图片裂图及额外流量配额限制。
3. **不在 Linux/macOS 环境中修改 `package-lock.json`**
   - 规避 `npm/cli#4828` 导致 Windows 平台 `@rolldown/binding-win32-x64-msvc` 等 optionalDependencies 丢失、破坏本地 `npm run dev` 的问题。
4. **移除 `lucide-react` 改用零依赖 `src/components/Icons.tsx`**
   - 规避 Vite 开发期加载 2000+ 图标模块造成的冷启动与 HMR 卡顿；后续新增图标继续在 `Icons.tsx` 手写轻量 SVG。
5. **构建期 Markdown / KaTeX 预渲染 + 虚拟清单（`scripts/vite-plugin-posts.ts`）**
   - 早期通过 `import.meta.glob('../../content/**/*.md', { eager: true })` 会把全站文章正文同步打入首页主包（22 篇时已达 `1.35 MB` / `504 KB gzip`，随文章数 $O(N)$ 膨胀），且每次直达文章页还需在浏览器端额外下载 `362 KB`（`109 KB gzip`）的 `marked` + `katex` + `highlight.js` 并同步解析。
   - 改为构建期编译输出轻量 `virtual:syscrafts-manifest` 与单篇预渲染懒分包（配合 `reader.css` 拆分与 `inter-latin-var.woff2` preload），首页主包降为 `~101 KB gzip` 且恒为 $O(1)$，直达文章页零运行时 Markdown/KaTeX 解析 CPU，同时保持 `VITE_SINGLEFILE=1` 单文件预览兼容。
6. **文章阅读量采用 Cloudflare D1 + 独立轻量 Worker（`workers/views/index.mjs`）**
   - 利用 Cloudflare Zone Route（`syscrafts.dev/api/views*`）优先级高于同域名 Custom Domain（`syscrafts.dev`）的特性，主站继续保持纯静态 `syscrafts` Worker（静态资源 0 Worker 调用计费、无需改动现有 Workers Builds `npx --yes cf deploy ./dist` 流水线），而 `/api/views*` 同源直连独立 `syscrafts-views` Worker + D1（`syscrafts-views`，APAC 主库 + 全球自动只读副本，免费 500 万读/天 + 10 万写/天）。
   - 采用 SQLite `ON CONFLICT DO UPDATE ... RETURNING views` 原子自增 + 机器人 UA 过滤 + 边缘 Cache API 30 分钟 IP/slug 哈希去重 + 列表页单次批量 `GET /api/views`（防 N+1 与刷量）。
7. **评论与表态接入 Giscus（Public 仓库 `Announcements` 分类 + 自定义暖纸/暖黑主题）**
   - 绑定 `Lokiscripter/SysCraft` 的 `Announcements` 分类，采用 `data-mapping="specific"` + `data-term={post.slug}` + `data-strict="1"` + `<meta name="giscus:backlink">` 规范回链与 `giscus.json` 来源白名单；因此已发布文章的 `slug` 需保持永久稳定，不可随意更名。
   - Giscus 内置 `noborder_light`/`noborder_dark` 主题带有冷灰输入框与绿色按钮，故通过 `public/giscus/light.css` 与 `public/giscus/dark.css` 托管对齐全站暖纸/暖黑与陶土色 Token 的自定义主题，并在 `public/_headers` 为 `/giscus/*` 配置 `Access-Control-Allow-Origin: *` 以满足 Giscus `<link rel="stylesheet" crossorigin="anonymous">` 加载要求。
8. **区分「原创方法」与「原创撰写」（`original: true` + BibTeX 引用卡）**
   - 站点多数笔记均为作者原创撰写，但核心方法来自业界论文或框架；仅当核心方法本身为作者原创提出时在 Frontmatter 标记 `original: true`（可选 `originalNote`），界面使用英文学术极简标签 `Original Method` 并在文末自动生成原创方法说明与一键复制 BibTeX 卡片，避免误导。
9. **Rule / Script / Skill 三层解耦与 4 个正交内容 Skill（`publish` / `visual-asset` / `review` / `translate`）**
   - 早期将规则细则与内联检查脚本散落在多个 Skill 中，导致规则变更后多处滞后（如示例模板与禁词表漂移）及 `proofread` / `content-audit` 职责重影。
   - 统一收敛为三层：**规则层**（`content-authoring.md` 作为唯一静态规范源）、**脚本层**（`scripts/{i18n-status,content-audit,style-audit}.mjs` + `scripts/style-baseline.json` 构成 `npm run check` 确定性硬门槛，并对 6 篇历史冻结 P3 基准文章施加棘轮保护）、**Skill 层**（4 个零重叠工作流，将交互式 HTML 三协议代码模板下沉至 `syscraft-visual-asset/references/interactive-html-protocol.md` 按需加载）。
