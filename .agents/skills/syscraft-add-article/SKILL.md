---
name: syscraft-add-article
description: 在 SysCraft 知识库中新增、整理或入库一篇技术文档（含栏目归类、Frontmatter 编写、keywords 关键词提取与归一化、./assets/ 配图归档、Markdown 排版、入库前深度校对润色与构建验证）。当用户要求"新增文章"、"把这篇笔记入库"、"整理技术文档"、"发布一篇新博客"或提供草稿/图片要求归档到 content/ 时使用。
---

# 新增 / 入库技术文档标准流程（SysCraft）

执行本技能前，先确保已了解 [`.agents/rules/content-authoring.md`](../../rules/content-authoring.md) 中的全部硬性规则。按以下 7 个步骤完成文章入库，**不可跳过深度校对（Step 5）与构建验证（Step 6）环节**。

---

## Step 1：判定栏目归属与唯一 Slug

1. 根据内容核心主题，将文章归入 6 个栏目之一（跨界题材按 `content-authoring.md` 第 1.1 节优先级裁定）：
   - `model-architecture` — 稀疏/线性注意力（MLA / DSA）、稀疏专家结构（Latent MoE / 均衡与激活稳定化）、深度残差连接（AttnRes / mHC）、归一化与门控激活
   - `pre-training` — 预训练框架（Megatron / FSDP2 / TorchTitan）、3D/EP 并行、集合通信、图编译、显存与 MFU
   - `post-training` — SFT、PPO/GRPO/DAPO、策略蒸馏（OPD/MOPD）、异步 RL 调度、训推一致性、Agentic RL
   - `inference` — 推理引擎（vLLM/SGLang/TRT-LLM）、KV Cache、PD 分离、Batching、投机解码、量化服务
   - `hardware-kernel` — GPU/NPU 访存微架构、Roofline、FlashAttention/线性注意力分块算子、CUDA/Triton/Ascend 算子
   - `craft-notes` — 线上排查复盘、NCCL/Profiler 工具链、日常工程笔记
2. 为文章设计 ASCII 小写短横线文件名 `<slug>.md`（2–5 个词，例如 `vllm-prefix-caching-kv.md`）。**注意：`slug` 同时绑定正式路由 `/post/<slug>`、Giscus 评论帖与 Cloudflare D1 阅读量主键，文章正式发布后不要随意重命名**。
3. **核查全站 slug 唯一性**（跨全部 6 个栏目不可重名）：
   ```bash
   find content -maxdepth 2 -name "*.md" | sort
   ```

---

## Step 2：扫描全站关键词并提取 `keywords`

1. 先查看当前全站已有关键词，避免拼写/大小写分裂：
   ```bash
   rg "^keywords:" content/
   ```
2. 提取 **3–5 个**高信息量技术关键词，并遵守：
   - **优先复用**已有标准拼写（如 `KV Cache`、`FlashAttention`、`All-to-All`、`Triton`、`GRPO`）。
   - **排序决定展示**：将最核心的代表词放在第 1 位（首页/归档列表行默认显示 `keywords[0]`），前 3 个用于精选卡片。
   - **去噪**：剔除「大模型」「LLM」「性能优化」「技术笔记」以及与栏目大类无意义重复的泛词。

---

## Step 3：图表选型、架构/流程配图覆盖与资产归档（静态图 / Mermaid / 交互式 HTML）

根据呈现诉求选择最合适的形态（**不使用 Git LFS**），并严格执行**架构与流程必配图规则**（见 `content-authoring.md` 第 4.6 节）：

1. **架构与流程必配图覆盖核查（发布前必检）**：
   - 逐节扫描全篇所有 `##` / `###` 小节：凡描述**系统架构、模块交互、请求/数据执行流程、状态机流转、内存/页表映射或跨流/跨进程并发时间线**的小节，必须配套至少一张直观图解（Mermaid 或共享离线 SVG），**不得仅靠大段纯文本与代码块干讲流程**。
   - 双语配对时，共享 SVG 优先使用简洁英文标注且中英文共用同一 `./assets/<file>.svg`（仅翻译 `alt` 图注，严禁复制 `.en.svg`）；Mermaid 块在 `.en.md` 中保持 1:1 数量与位置并就地翻译。
2. **三层视觉呈现分工**：
   - **静态 SVG（`./assets/*.svg`）**：复杂多泳道拓扑对比、多流时间线、硬件 Roofline / 显存层次排布，以及需要精密视觉对齐的高密度架构全景图。
   - **Mermaid（```` ```mermaid ```` 代码块）**：拆解核心抽象/接口继承与组合（`classDiagram`）、多端调用与协议时序（`sequenceDiagram`）、简洁状态机与决策流程（`flowchart LR/TD`、`stateDiagram-v2`）——纯文本可 diff、兼容 GitHub/Obsidian，本站自适应亮/暗双模式并支持源码切换与灯箱缩放。
   - **交互式 HTML 实验台（```` ```interactive ```` + `./assets/<topic>-lab.html`）**：需要单步播放、状态演进、多场景切换、参数滑块或节点双向联动的动态算法/系统机制演示（如前缀树建树、调度状态机、权重公式推演）。
3. **静态配图归档（截图、动图或自绘 SVG）**：
   - 将图片放入对应栏目的 `content/<pillar>/assets/` 目录，重命名为 ASCII 小写短横线格式：`<topic>-<diagram>.{svg,webp}`（禁止保留 `image.png`、`Pasted image ...`、空格或中文文件名）。
   - 自绘 **SVG** 必须带有不透明浅色背景底板（如 `#FAF9F5` / `#FFFFFF`）与显式 `viewBox` + `width`/`height`，体积建议 `< 80 KB`（`> 100 KB` 巡检警告，避免冗余编辑器元数据）；截图/Profiler 优先压缩为 **WebP**（建议 `< 200 KB`，严禁提交多 MB 原始截图）。
   - **动图规范**：复杂算法推演优先做交互式 HTML；确需循环动图时优先压成 **动画 WebP（`< 150 KB`）**，避免新增超过 `200 KB` 的 `.gif`。
   - 在正文中统一使用相对路径并补齐有意义的中文/双语 `alt` 图注（自动触发 `<figure><figcaption>`、懒加载与可缩放灯箱）：
     ```markdown
     ![图注说明文字](./assets/<topic>-<diagram>.svg)
     ```
4. **Mermaid 图表写法**：
   - 统一使用标准围栏 ```` ```mermaid ````（兼顾 GitHub / Obsidian 兼容）；如需图注，在块内首行添加 `%% caption: 图注文字`（本站自动渲染为 `<figcaption>`，亦兼容 ```` ```mermaid title="图注文字" ````）。
   - 节点文本含括号 `()`、方括号 `[]`、冒号 `:` 等特殊符号时用双引号包裹（如 `A["BaseEnvironment (ABC)"]`）；避免在节点标签中写 `<br/>` 以外的原始 HTML 标签（建议完全不使用原始 HTML 标签），并控制单图密度。
5. **交互式 HTML 实验台归档与写法**：
   - 将完全自包含的原生 HTML/CSS/JS 单文件归档至 `content/<pillar>/assets/<topic>-lab.html`（ASCII 小写短横线命名，零外部 CDN 脚本/字体强依赖，目标 `< 120 KB`，超过 `200 KB` 警告，超过 `400 KB` 阻断）。
   - 同时适配 `:root`（Warm Alabaster 浅色）与 `html[data-theme="dark"]`（Warm Charcoal 暗色），监听父页面 `{ type: 'syscraft-theme', theme }` 消息并通过 `ResizeObserver` 上报 `{ type: 'syscraft-resize', id: window.__SYSCRAFT_FRAME_ID__, height }`；布局需兼顾正文窄栏（~`700px`）与全屏弹窗（`94vw`）。
   - 完成脱敏排查：确保源码中不含任何内部项目名、私有仓库路径或敏感标识。
   - 正文使用标准 ```` ```interactive ```` 围栏引用（`height` 可选，默认 `680`）：
     ````markdown
     ```interactive title="演示图注标题" height="720"
     ./assets/<topic>-lab.html
     ```
     ````

---

## Step 4：编写 Frontmatter 与规范化正文

将文章写入 `content/<pillar>/<slug>.md`，检查以下要点：

1. **Frontmatter 必填齐全且兼容轻量解析器**：
   ```yaml
   ---
   title: "文章主标题"
   subtitle: "一句话补充副标题"
   date: "YYYY-MM-DD"
   updated: "YYYY-MM-DD"
   category: "<pillar>"
   keywords: ["主关键词", "关键词2", "关键词3"]
   summary: "1–2 句纯文本摘要（60–140 字），不换行。"
   featured: false
   ---
   ```
   - 禁止多行 YAML（`|` / `>`）；禁止在双引号内写 `\"`（请用中文引号 `「」` / `“”`）。
   - `category` 必须与父目录名一致；`date` / `updated` 补零（如 `"2026-12-03"`）；未获用户明确要求时 `featured` 保持 `false`。
   - **标题、副标题与开篇反模板检查**：遵循 [`.agents/rules/content-authoring.md`](../../rules/content-authoring.md) 第 6.2 节，标题与副标题禁用 `全解`、`全景`、`深度拆解`、`体系拆解`、`拆解`、`剖析`、`破解`、`遇上`、`谱系`、`一文读懂`、`演进与实践` 等套词；避免千篇一律的「传统假设失效 → 本文按…展开 → 站内分工卡」三段开篇，直接以数据结构、数值反例、报错或约束条件切入。
   - 若文章核心技术方法为**作者原创提出**（区别于对业界方法的原创撰写解读），添加 `original: true` 及可选单行 `originalNote: "..."`，自动启用 `Original Method` 标签与文末 BibTeX 引用卡。
   - 若用户明确表示暂不公开，加 `draft: true`。
2. **正文排版与 ASD-STE100 写作纪律**：
   - 正文**移除 `# H1`**，章节从 `##` 和 `###` 起步（供右侧 TOC 提取）；多框架/多组件深度说明可使用 `####` 子小节分段，不要压进 300–500 字的超载分号子弹。
   - 代码块标明已支持语言（`python`/`cpp`/`cuda`/`bash`/`typescript`/`json`/`yaml`/`text`），按需附加 `title="filename"`。
   - **架构与流程配图覆盖核查**：逐一复核文中涉及系统架构、执行流程、状态机或并发时序的 `##` / `###` 小节，确认均已配备 Mermaid 或共享 SVG 图解（无纯文字+代码块干讲流程的缺口）。
   - 若正文需要展示核心抽象、组件关系或调用时序，使用标准 ```` ```mermaid ````（`classDiagram` / `sequenceDiagram` / `flowchart`，首行可选 `%% caption: ...`），确认特殊符号节点已加双引号且不含原始 `<div>`/`<span>`/`<script>` 标签。
   - 若正文嵌入交互式 HTML 实验台，使用标准 ```` ```interactive title="..." height="..." ```` 围栏指向 `./assets/<topic>-lab.html`，确认体积合规、零外部强依赖且已完成脱敏。
   - 检查行内/块级 KaTeX 公式（`$...$` / `$$...$$`），避免普通正文里成对出现未转义的货币 `$`。
   - 适当使用 `> [!NOTE]` / `> [!TIP]` / `> [!IMPORTANT]` / `> [!WARNING]` 突出关键结论（`NOTE` 给背景，`WARNING` 按「触发条件 → 失效结果 → 规避做法」直陈），超长日志/脚本用 `<details><summary>` 折叠。
   - 若正文涉及论文、技术报告、官方博客或开源框架，文末统一附加 `## 参考文献`（遵循 `content-authoring.md` 格式并核验编号/链接真实有效）；站内交叉链接统一使用 `/post/<slug>`，避免链接临时测试文章。
   - **ASD-STE100 与中文专有名词规范**：写初稿阶段即执行 [`.agents/rules/content-authoring.md`](../../rules/content-authoring.md) 第 6.1–6.3 节——正文禁分号（STE 8.1）、短直陈句（25–45 字，一句一事）、显式主语与主动语态、反名词化、一词一义、正文（剔除参考文献）加粗冒号列表 `< 40%`，不单设空泛「演进判断」尾节；行业通行英文术语（如 `token`、`reward`、`advantage`、`baseline`、`off-policy`、`Batch Invariance`、`Continuous Batching`、`KV Cache`、`staleness`）保持自然英文写法；完成公开仓库脱敏排查。

---

## Step 5：执行深度校对与 ASD-STE100 硬门槛校准（入库必过门禁）

中文初稿与配图完成后，**必须在进入英文翻译（`syscraft-translate-article`）与最终构建前**，完整执行 [`.agents/skills/syscraft-proofread-article/SKILL.md`](../syscraft-proofread-article/SKILL.md)（Step 1–5）并运行单篇量化硬门槛校验：

1. **一手出处与基准核验**：核对论文 arXiv 编号、最新正式题名、实验数字与测试条件、开源仓库 PR/Commit/参数及加速比基线，杜绝数字错位与张冠李戴。
2. **逻辑、公式与工程边界审查**：复算数值算例与区间边界，检查标题/定义与正文自洽性，审视「必须/通常开启 X」类绝对论断的前置前提，避免与站内已有文章结论打架。
3. **图文同步与互引检查**：正文修订观点或口径后同步更新共享 `./assets/*.svg`、Mermaid 与交互式 HTML；将悬空「图 N」引用改为明确章节号（如「见 3.2 节配图」），排查 Mermaid 特殊字符与裸 `<`。
4. **ASD-STE100 结构重构与量化硬门槛**：遵循 [`.agents/rules/content-authoring.md`](../../rules/content-authoring.md) 第 6.1–6.4 节与 `syscraft-proofread-article` Step 5，完成后执行单篇硬门槛校验（支持尚未翻译的中文初稿，并自动扫描引用的 `./assets/*.svg`）：
   ```bash
   npm run style:audit -- --strict --file content/<pillar>/<slug>.md
   ```
   确认退出码为 `0`（综合 AI 味评分 `<= 10.0`、目标 `<= 5.0`，且无标题套词、加粗冒号超标、分号超标、超载子弹、§6.1 直译或 SVG 宣传标签违例）并完成脱敏终审。

> 完成后如需补齐配对英文版，再调用 [`.agents/skills/syscraft-translate-article/SKILL.md`](../syscraft-translate-article/SKILL.md) 生成 `content/<pillar>/<slug>.en.md`（避免先译后改造成双语返工）。

---

## Step 6：校验图片、Mermaid、交互演示并运行全量门禁

1. 核对本文引用的所有 `./assets/...` 本地图片与交互式 HTML 资产均真实存在：
   ```bash
   rg -o '\./assets/[^)"'"'"'\s]+' content/<pillar>/<slug>.md | sort -u
   ls -lh content/<pillar>/assets/
   ```
2. 若正文包含 ```` ```mermaid ```` 代码块，确认语法无误（由 `npm run content:audit` 自动校验），并在本地预览（`npm run dev` / `npm run preview`）或无头浏览器中验证亮/暗双模式下均无 Mermaid 语法报错、正常渲染为 SVG 且文字清晰无裁切。
3. 若正文包含 ```` ```interactive ```` 交互式 HTML 实验台，先通过 `npm run content:audit` 确认路径与体积无误，并在本地预览或无头浏览器中实测：亮/暗双主题实时同步、自动高度缩放（无双滚动条）、正文窄栏与全屏弹窗（`展开全屏`）布局完整、控件交互正常且控制台零报错。
4. 运行全量一键门禁（依次执行 `i18n:status -- --strict`、`content:audit`、`style:audit -- --strict`、`lint` 与 `build`；构建期完成 Markdown / KaTeX / 高亮预渲染，并自动写入 `rss.xml`、`rss-en.xml` 与 `sitemap.xml`）：
   ```bash
   npm run check
   ```
   （若本轮仅暂存中文源尚未补英文版，可先运行 `npm run i18n:status -- --allow-missing && npm run content:audit && npm run style:audit -- --strict --file content/<pillar>/<slug>.md && npm run lint && npm run build`，补齐 `.en.md` 后再跑完整 `npm run check`。）
5. 确认首页主包 `dist/assets/index-*.js` 未出现异常膨胀（保持 `gzip < 130 KB`，`index-*.css` 保持 `gzip < 10 KB`），且 `git status -s` 中**没有**意外修改 `package-lock.json`。

---

## Step 7：向用户清晰汇报

交付时用简洁清单汇报：
- 新增文件路径与正式访问路由（`/post/<slug>` → `https://syscrafts.dev/post/<slug>`；如有英文版一并列出 `/en/post/<slug>`）
- 归属栏目（`category`）与最终 `keywords`（注明复用了哪些已有词、新增了哪些词）
- 归档的图片与交互式 HTML 路径及体积，以及 Mermaid / 交互演示渲染校验结果（如有）
- `syscraft-proofread-article` 校对与 `style:audit --strict` 量化得分摘要（列出核验修正点、综合 AI 味分、四维子分与配图同步项）
- `npm run check` 全量门禁验证结果与主包体积状态
