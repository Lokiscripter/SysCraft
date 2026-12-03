# Agent Engineering Notes

本目录参考 `deepseek-harness` 的 `.agents/notes/` 约定，用于沉淀项目演进中**值得长期记住的架构决策、踩坑复盘与设计背景**，避免不同 Agent 在后续对话中重复踩坑或反复推翻既有决定。

## 与其他目录的分工

- [`AGENTS.md`](../../AGENTS.md)：跨 Agent 统一总纲（Always-On 核心约束与索引）
- [`.agents/rules/`](../rules/)：必须严格执行的硬性规则（内容规范、前端工程规范）
- [`.agents/skills/`](../skills/)：可重复调用的端到端工作流技能（如 `syscraft-add-article`、`syscraft-content-audit`）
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
