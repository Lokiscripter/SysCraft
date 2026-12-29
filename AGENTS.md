# Syscrafts Agent Guide

**Syscrafts**（`Syscrafts · Zuming 的系统手艺`，线上站点 `https://syscrafts.dev`）是作者 `Zuming (Jamlee)` 维护的 AI 系统工程纯 Markdown 知识库与静态阅读站点。

本文件是面向所有 Coding Agent（**DeepSeek Harness / Antigravity / Codex** 等）的统一项目入口。具体细节拆分在 `.agents/` 目录下，保持单一事实源（Single Source of Truth）。

---

## 1. 技术栈与项目结构

- **技术栈**：Vite 8 + React 19 + TypeScript 7 + 原生 CSS（Design Tokens）+ 构建期 `marked` / `katex` / `highlight.js` 预渲染 + Cloudflare Workers / D1 + Giscus
- **内容驱动（中文优先 + 配对英文）**：所有中文规范源为 `content/<pillar>/<slug>.md`，配对英文版同目录存放为 `content/<pillar>/<slug>.en.md`（共享同一规范 `slug` 与 `./assets/` 静态配图，**不使用 Git LFS**）。构建期由 [`scripts/content-discovery.ts`](scripts/content-discovery.ts)、[`scripts/vite-plugin-posts.ts`](scripts/vite-plugin-posts.ts) 与 [`scripts/markdown-compiler.ts`](scripts/markdown-compiler.ts) 自动发现配对、拆分分语言虚拟清单/搜索索引并按篇按语言预渲染为懒加载分包。

```text
SysCraft/
├── AGENTS.md                           # 跨 Agent 统一总纲（当前文件）
├── .agents/
│   ├── rules/
│   │   ├── content-authoring.md        # 新增/编辑/翻译技术文章、Frontmatter、关键词与配图规范
│   │   └── engineering-standards.md    # 前端开发、双语虚拟模块、性能预算红线与 Windows 兼容约束
│   ├── skills/
│   │   ├── syscraft-publish-article/   # 端到端「从草稿到双语上库」发布主线编排流
│   │   ├── syscraft-visual-asset/      # SVG / WebP / Mermaid / 交互式 HTML 制作与视觉验收专职流
│   │   ├── syscraft-review-article/    # 单篇深审（事实核验 + ASD-STE100 校准）与全站内容体检统一流
│   │   └── syscraft-translate-article/ # 端到端「中文优先 -> 英文配对翻译与同步」专职流
│   └── notes/                          # 长期架构决策与排障备忘
├── content/                            # 六大内容栏目（<slug>.md + 配对 <slug>.en.md + 共享 ./assets/）
│   ├── model-architecture/
│   ├── pre-training/
│   ├── post-training/
│   ├── inference/
│   ├── hardware-kernel/
│   └── craft-notes/
├── scripts/
│   ├── content-discovery.ts            # 双语文章发现、配对、元数据继承与单行 Frontmatter 解析
│   ├── markdown-compiler.ts            # 构建期双语 Markdown / KaTeX / 代码高亮编译器
│   ├── vite-plugin-posts.ts            # 构建期分语言虚拟清单/搜索索引、按篇懒分包与 dist/en/index.html
│   ├── vite-plugin-feeds.ts            # 构建期 rss.xml / rss-en.xml 与含 hreflang 的 sitemap.xml 生成器
│   ├── i18n-glossary.json              # 全站中英文关键词与领域术语规范词表（单一事实源）
│   ├── i18n-status.mjs                 # 双语覆盖率、时效性、结构对齐与残留中文巡检（npm run i18n:status）
│   ├── content-audit.mjs               # 元数据、配图/死链/孤儿资产、Mermaid 与交互式 HTML 体检（npm run content:audit）
│   ├── style-audit.mjs                 # AI 味 0-100 量化评分、ASD-STE100 硬门禁、SVG 标签校验与事实留存校验（npm run style:audit）
│   └── style-baseline.json             # ASD-STE100 硬门槛阈值与 6 篇历史冻结 P3 棘轮基线
├── workers/
│   └── views/index.mjs                 # 独立 Cloudflare Worker + D1 阅读量计数服务（/api/views*）
├── src/
│   ├── data/brand.ts                   # 双语品牌文案、社媒链接、Giscus 配置与六大栏目定义（PILLARS）
│   ├── data/posts.ts                   # 分语言虚拟清单消费、按篇懒加载与悬停并行预取
│   ├── lib/i18n.tsx                    # 零依赖双语 LocaleContext、界面文案与格式化工具
│   ├── lib/views.ts                    # 阅读量批量拉取与生产端去重上报 Store（按 slug 跨语种统一）
│   ├── components/                     # 页面视图、阅读器、评论区、灯箱、零依赖 SVG 图标（Icons.tsx）
│   └── styles/                         # tokens / fonts / base / layout / reader / motion
├── cloudflare.config.ts                # 主站 Workers Static Assets 部署配置
├── giscus.json                         # Giscus 评论来源域名白名单
└── BRAND.md                            # 品牌命名与风格参考
```

---

## 2. 六大内容栏目（Pillars）

新增文章必须归入且仅归入以下 6 个栏目之一，且 Frontmatter 的 `category` 必须与所在目录名严格一致：

| `category` / 目录名 | 栏目名称 | 收录边界 |
| :--- | :--- | :--- |
| `model-architecture` | **Model Architecture** | 稀疏与线性注意力（MLA / DSA / 线性注意力）、稀疏专家结构（Latent MoE / Stable LatentMoE）、深度残差连接（AttnRes / mHC）及位置编码、归一化与门控激活演进 |
| `pre-training` | **Pre-Training** | 分布式训练框架（Megatron / FSDP2 / TorchTitan）、DP/TP/PP/CP/EP 并行策略、All-to-All 与集合通信、图编译与显存 / MFU 建模 |
| `post-training` | **Post-Training** | 有监督微调（SFT）、PPO / GRPO / DAPO 算法与推导、异步 RL 系统与训推数值一致性、策略蒸馏（OPD / MOPD）、Agentic RL 与 Harness |
| `inference` | **Inference** | 推理引擎（vLLM / SGLang / TensorRT-LLM）、KV Cache 与前缀缓存（PagedAttention / RadixAttention）、PD 分离、Continuous Batching、投机解码与量化服务调度 |
| `hardware-kernel` | **Hardware & Kernel** | GPU / NPU 微架构与访存层次（HBM / L2 / SRAM）、Roofline 建模、FlashAttention / 线性注意力分块算子实现、CUDA / Triton / Ascend 算子开发与剖析 |
| `craft-notes` | **Craft & Notes** | 线上排查与故障复盘、NCCL / Profiler 性能分析工具链、工程脚本与日常技术总结 |

---

## 3. 按任务查阅 `.agents/` 规范与技能

规则层管「静态标准」（单一事实源），脚本层管「硬门槛」，Skill 层按触发意图拆分为 4 个零重叠正交工作流：

- **新增文章 / 从写作到双语上线（主线编排）**：
  - 规则：先读 [`.agents/rules/content-authoring.md`](.agents/rules/content-authoring.md)
  - 技能：按 [`.agents/skills/syscraft-publish-article/SKILL.md`](.agents/skills/syscraft-publish-article/SKILL.md) 执行全流程（内部依次串接 `visual-asset` → `review` → `translate` → `npm run check`）
- **绘制 SVG 架构图、编写 Mermaid、制作交互式 HTML 实验台或做视觉验收**：
  - 技能：按 [`.agents/skills/syscraft-visual-asset/SKILL.md`](.agents/skills/syscraft-visual-asset/SKILL.md) 执行（交互 HTML 三协议参考 [`references/interactive-html-protocol.md`](.agents/skills/syscraft-visual-asset/references/interactive-html-protocol.md)）
- **单篇深度审校（事实核验 / 降 AI 味分 / 存量大改）或全站发布前内容体检**：
  - 技能：按 [`.agents/skills/syscraft-review-article/SKILL.md`](.agents/skills/syscraft-review-article/SKILL.md) 执行（Mode A 单篇深审与 `style:audit --strict --retention`；Mode B 全站 `npm run check` 批量体检）
- **将中文文章翻译为英文配对版或同步过期英文译文（`content/**/*.en.md`）**：
  - 规则与词表：先读 [`.agents/rules/content-authoring.md`](.agents/rules/content-authoring.md) 与 [`scripts/i18n-glossary.json`](scripts/i18n-glossary.json)
  - 技能：按 [`.agents/skills/syscraft-translate-article/SKILL.md`](.agents/skills/syscraft-translate-article/SKILL.md) 执行
- **修改站点前端代码、样式、动效或构建脚本（`src/**`、`index.html`、`vite.config.ts`）**：
  - 规则：先读 [`.agents/rules/engineering-standards.md`](.agents/rules/engineering-standards.md)
- **查阅或记录历史技术决策**：
  - 备忘目录：[`.agents/notes/README.md`](.agents/notes/README.md)

---

## 4. 核心硬性红线（Always-On Invariants）

1. **Frontmatter 合法性**：[`scripts/content-discovery.ts`](scripts/content-discovery.ts) 使用轻量逐行解析器——**严禁**使用 YAML 多行折叠块（`|` / `>`）、嵌套对象或转义双引号 `\"`；中文源必填 `title`、`date`（`YYYY-MM-DD`）、`category`、`keywords`、`summary`，文件 slug 全站唯一；配对英文 `.en.md` 必填 `title`、`subtitle`、`keywords`、`summary`、`sourceUpdated`（结构字段自动从中文源继承，勿重复声明）。
2. **关键词一致性**：写入 `keywords` 前必须先执行 `rg "^keywords:" content/` 复用全站已有标准拼写与大小写，并在 [`scripts/i18n-glossary.json`](scripts/i18n-glossary.json) 维护中英文关键词规范映射；每篇 `3–5` 个，将最核心技术词放在第一位（列表页默认展示 `keywords[0]`）。
3. **配图就近归档与双语共享（不用 Git LFS）**：文章配图统一存放在 `content/<pillar>/assets/`，使用 ASCII 小写短横线命名，正文以相对路径 `./assets/<file>` 引用；流程图优先 SVG（自带浅色画布背景与显式 `viewBox`/`width`/`height`，新绘 SVG 优先使用简洁英文标签且零宣传/隐喻词），截图优先 WebP 且控制在 `200 KB` 以内；**中英文文章共享同一份 `./assets/<file>` 图片与 SVG，严禁为翻译复制 SVG**（仅翻译 `alt` 图注）；Mermaid 块在 `.en.md` 中就地翻译，交互式 HTML 支持 `syscraft-lang`。
4. **双语同源与零跨语种负载**：坚持中文优先，中文 `<slug>.md` 与配对 `<slug>.en.md` 共享同一规范 `slug`（统一 `/post/<slug>`、`/en/post/<slug>`、D1 阅读量与 Giscus `data-term={slug}`），**严禁**孤儿 `.en.md`，英文版须与中文源保持 `##`/`###` 标题数量顺序及图片路径 1:1 对齐；分语言虚拟模块确保零跨语种正文/搜索负载，首页 `index-*.js` 保持 `gzip < 130 KB`、`index-*.css` 保持 `gzip < 10 KB`。
5. **审校门禁、ASD-STE100 文风硬门槛与公开边界**：所有新文章入库前及存量文章大改后**必须**执行 [`.agents/skills/syscraft-review-article/SKILL.md`](.agents/skills/syscraft-review-article/SKILL.md)，并通过 [`scripts/style-audit.mjs`](scripts/style-audit.mjs)（`npm run style:audit -- --strict`，阈值定义于 [`scripts/style-baseline.json`](scripts/style-baseline.json)）硬门槛：综合 AI 味评分 `<= 10.0`、零标题/摘要模板词、正文加粗冒号占比 `<= 40%`、超载子弹 `<= 1`、STE-8.1 正文禁分号、英文超 25 词句占比 `<= 20%`、零 §6.1 生硬直译与零 SVG 宣传标签；大改存量文章时须通过 `--retention` 校验确保零引用/链接/公式丢失。面向读者的中英文文章保持平实、工程导向，不把项目内部开发规范暴露到 `content/`。
6. **前端性能与图标约束**：图标统一维护在 `src/components/Icons.tsx`，**严禁**重新引入 `lucide-react`；禁止在滚动监听中做无节流的布局读取；禁止在弹窗/顶栏上使用 `backdrop-filter` 模糊；纯英文模式跳过加载 `Noto Sans SC`。
7. **Windows 兼容性约束**：作者本地在 Windows 环境下开发。在 Linux/macOS 环境中**严禁修改或重新生成 `package-lock.json`**（防止 `npm/cli#4828` 丢失 Windows 原生绑定）；仓库内**不要提交 POSIX 符号链接（symlink）**。

---

## 5. 验证门禁（提交前必跑）

任何文章新增、双语翻译、存量修订或代码改动完成后，提交前必须运行并通过一键全量门禁：

```bash
npm run check
```

该命令等价于依次执行全部 5 项硬门槛：

```bash
npm run i18n:status -- --strict && npm run content:audit && npm run style:audit -- --strict && npm run lint && npm run build
```

- 仅新增/编辑单篇文章（含尚未翻译的中文初稿）时：可先运行 `npm run style:audit -- --strict --file content/<pillar>/<slug>.md` 实时校准 AI 味分与 STE100 指标；大改存量文章后追加 `npm run style:audit -- --strict --changed --retention` 校验事实留存与增量门禁。
- 修改 `src/` 界面或交互时：还应在浏览器中实际验证亮/暗双模式、中/英文一键切换与关键交互路径。
