---
trigger: model_decision
description: 在 SysCraft 中新增、整理、迁移、编辑或翻译 content/ 下的技术文章（含中英文 .en.md 配对）、Frontmatter、keywords 关键词与配图资产时必须遵循的内容规范。
---

# SysCraft 技术文档写作与归档规范

本文档定义在 `content/` 下新增、编辑或翻译技术文档时的唯一权威规范，对应构建期发现、解析与预渲染实现见 [`scripts/content-discovery.ts`](../../scripts/content-discovery.ts)、[`scripts/markdown-compiler.ts`](../../scripts/markdown-compiler.ts)、[`scripts/vite-plugin-posts.ts`](../../scripts/vite-plugin-posts.ts) 与 [`src/data/posts.ts`](../../src/data/posts.ts)。

---

## 1. 目录归档与文件命名（Slug）

### 1.1 栏目归属判定

文章必须放入 6 个固定目录之一：

- `content/model-architecture/`（`category: "model-architecture"`）
- `content/pre-training/`（`category: "pre-training"`）
- `content/post-training/`（`category: "post-training"`）
- `content/inference/`（`category: "inference"`）
- `content/hardware-kernel/`（`category: "hardware-kernel"`）
- `content/craft-notes/`（`category: "craft-notes"`）

**常见跨界题材判定优先级**：
- **模型结构 vs 预训练系统（`model-architecture` vs `pre-training`）**：主轴为模型网络结构设计与演进（稀疏/线性注意力机制 MLA / DSA、稀疏专家结构 Latent MoE / Stable LatentMoE 与激活/均衡稳定化、深度残差连接 AttnRes / mHC、位置编码与归一化）归 `model-architecture`；主轴为分布式训练框架（Megatron / FSDP2 / TorchTitan）、3D/EP 并行策略与集合通信重叠、图编译、分布式优化器与显存 / MFU 建模归 `pre-training`。
- **模型结构 vs 底层算子（`model-architecture` vs `hardware-kernel`）**：虽含访存/Roofline 动机但主轴是架构变体、模块公式、参数与容量缩放及训练稳定/迁移范式（如 DSA、Latent MoE）归 `model-architecture`；主轴是 GPU/NPU 微架构、HBM/SRAM 访存层次与分块矩阵化、Roofline 建模、CUDA / Triton / Ascend 算子编写与融合实现（如 KDA Chunkwise 硬件高效实现）归 `hardware-kernel`。
- **推理系统 vs 底层算子**：偏 Serving 架构、调度、KV Cache 管理、PD 分离、Batching、投机解码与推理框架源码（vLLM / SGLang / TRT-LLM）归 `inference`；偏微架构访存、算子融合与内核实现归 `hardware-kernel`。
- **预训练 vs 后训练**：偏预训练分布式框架、多维并行、集合通信与图编译归 `pre-training`；偏 SFT、PPO / GRPO / DAPO、策略蒸馏（OPD / MOPD）、异步 RL 调度、训推一致性与 Agentic RL 归 `post-training`。
- **排障复盘与通用工具**：跨场景的集群故障定位、NCCL Hang 排查、Nsight / PyTorch Profiler 方法论与日常笔记归 `craft-notes`。

### 1.2 文件名即 Slug（发布后不可随意更名）

- 站点正式路由为 `/post/<slug>`（英文版为 `/en/post/<slug>`），`slug` 直接取自中文规范源文件名（不含 `.md`）。
- **同目录双语配对**：中文源文档 `content/<pillar>/<slug>.md` 为唯一结构事实源；可选配对英文版同目录存放为 `content/<pillar>/<slug>.en.md`，共享同一规范 `slug`（**严禁**存在无对应中文源的孤儿 `.en.md`）。
- **必须全站唯一**（跨越全部 6 个栏目不能重名，否则路由查找会冲突）。
- **发布后保持永久稳定**：`slug` 同时作为中英文线上永久链接（`/post/<slug>` / `/en/post/<slug>`）、Giscus GitHub Discussions 严格绑定键（`data-term={slug}`）与 Cloudflare D1 阅读量表 `article_views` 主键；文章一旦正式发布，**不要随意重命名 `.md` / `.en.md` 文件**，否则会丢失原有链接、评论关联与阅读量计数。
- 命名格式：**ASCII 小写字母 + 数字 + 短横线（`kebab-case`）**，长度建议 2–5 个核心词，例如 `gpu-hbm-roofline-triton.md`（配对英文 `gpu-hbm-roofline-triton.en.md`）、`async-grpo-dataflow.md`。
- 禁止使用中文文件名、空格、大写字母或下划线。

---

## 2. YAML Frontmatter 规范

### 2.1 字段清单

| 字段 | 必填 | 类型 | 说明与约束 |
| :--- | :---: | :--- | :--- |
| `title` | 必填 | string | 文章主标题，中文为主，简洁具体，不写夸张营销词 |
| `subtitle` | 建议 | string | 一句话副标题，补充文章拆解路径或技术范围 |
| `date` | 必填 | string | 首次发布日期，严格使用补零格式 `"YYYY-MM-DD"`（站点按字典序倒序排列） |
| `updated` | 建议 | string | 最近更新日期，格式 `"YYYY-MM-DD"`；缺省时默认等于 `date` |
| `category` | 必填 | enum | 只能为 `model-architecture` / `pre-training` / `post-training` / `inference` / `hardware-kernel` / `craft-notes`，且必须与所在父目录名一致 |
| `keywords` | 必填 | string[] | 3–5 个精准技术关键词数组，用于筛选、展示与全站检索（勿用旧字段 `tags`） |
| `summary` | 必填 | string | 1–2 句纯文本摘要（建议 60–140 字），展示在首页、专栏和归档卡片中 |
| `featured` | 可选 | boolean | 是否作为首页顶部导读精选；**默认 `false`**，全站仅保留 1 篇 `true`（未获用户明确要求不要改为 `true`） |
| `original` | 可选 | boolean | 默认 `false`；**仅当文章核心方法/系统设计为作者原创提出**（而非对业界论文/框架方法的原创撰写解读）时设为 `true`，站点将在列表与正文头部展示 `Original Method` 微标签，并在文末渲染原创方法说明与 BibTeX 引用卡 |
| `originalNote` | 可选 | string | 配合 `original: true` 使用的单行补充说明（阐明原创方法的具体范围与引用提示）；缺省时使用站点默认文案 |
| `draft` | 可选 | boolean | 默认 `false`；设为 `true` 时文章不会出现在公开列表与搜索中，适合未完成草稿 |

### 2.2 标准模板

```yaml
---
title: "从 Roofline 到 Triton 融合算子：理解 GPU 访存层次与 Kernel 优化"
subtitle: "从 HBM / L2 / Shared Memory 带宽壁垒出发，拆解算子融合、分块计算与内存合并访问"
date: "2026-12-03"
updated: "2026-12-03"
category: "hardware-kernel"
keywords: ["Triton", "CUDA", "Roofline", "Kernel 融合"]
summary: "大模型底层算子调优的核心往往不是手写汇编，而是看清数据在 HBM、L2 Cache、Shared Memory 与寄存器之间的搬运路径。本文从 Roofline 模型出发，梳理算子融合与 Triton 分块调优的基本思路。"
featured: false
---
```

### 2.3 解析器硬性限制（`scripts/content-discovery.ts`）

`parseFrontmatter` 是零依赖轻量逐行解析器，**不是完整 YAML 1.2 解析器**，必须遵守：

1. **禁止多行文本块**：不要写 `summary: >`、`summary: |` 或把字符串折成多行；每个标量字段必须独占一行。
2. **禁止转义双引号**：解析器仅剥离最外层配对的 `"` 或 `'`，不反转义 `\"`。中文字符串内部需要引号时用 `「」` / `“”`；英文字符串内部改用单引号 `'...'` 或弯引号 `“...”`。
3. **包含英文冒号 `:` 时必须加引号**：所有字符串字段统一用双引号 `"..."` 包裹最安全。
4. **`keywords` 语法**：推荐单行数组 `keywords: ["FlashAttention", "KV Cache", "MLA"]`，也支持 YAML `- item` 列表；切勿在单个关键词内部包含中英文逗号 `,` / `，`（会被拆分）。

### 2.4 英文配对版（`<slug>.en.md`）Frontmatter 契约

`<slug>.en.md` 遵循与 2.3 节完全相同的单行解析器约束，但**仅声明面向英文展示的本地化字段**，结构元数据自动从中文源 `<slug>.md` 继承，防止双语漂移：

- **必填字段**：`title`、`subtitle`、`keywords`（3–5 个英文词，中文关键词严格按 [`scripts/i18n-glossary.json`](../../scripts/i18n-glossary.json) 归一化）、`summary`、`sourceUpdated`（`"YYYY-MM-DD"`，与中文源的 `updated` 一致；若中文源未填 `updated`，则取 `date`）。
- **可选字段**：`originalNote`（仅当中文源声明 `original: true` 时按需填写英文单行说明）。
- **自动继承（勿在 `.en.md` 重复维护）**：`date`、`updated`、`category`、`featured`、`original`、`draft`。
- 完整端到端翻译与同步流程见 [`.agents/skills/syscraft-translate-article/SKILL.md`](../skills/syscraft-translate-article/SKILL.md)。

---

## 3. 关键词（`keywords`）提取与归一化规则

SysCraft 使用关键词替代固定文档类型标签，驱动首页筛选下拉框、归档筛选与 `⌘K` 全站检索。

### 3.1 提取前先查现有词表（必须执行）

在为任何新文章填写 `keywords` 前，必须先运行以下命令查看全站已有关键词，**优先复用已有拼写与大小写**：

```bash
rg "^keywords:" content/
```

当前已有规范词示例（以实时 `rg` 结果为准）：
- 模型结构：`DSA`, `MLA`, `稀疏注意力`, `Latent MoE`, `MoE`, `SwiGLU`
- 预训练：`FSDP2`, `TorchTitan`, `All-to-All`, `torch.compile`, `Megatron`
- 后训练：`SFT`, `GRPO`, `PPO`, `MOPD`, `Async RL`, `训推一致性`
- 推理：`FlashAttention`, `KV Cache`, `RadixAttention`, `投机解码`
- 硬件 / 算子：`Triton`, `CUDA`, `Roofline`, `Kernel 融合`, `KDA`
- 排查 / 工具：`排障`, `NCCL`, `Profiler`

### 3.2 提取与排序准则

1. **数量控制在 3–5 个**：覆盖文章最核心的「算法/机制 + 框架/硬件 + 关键瓶颈」，切忌堆砌超过 6 个标签。
2. **第 1 个关键词最关键**：首页与归档文章列表行默认只展示 `keywords[0]`，精选卡片展示前 3 个（`keywords[0..2]`）。因此必须把**最能代表本文主题的单个技术词**排在第一位。
3. **统一大小写与命名**：
   - 专有名词遵循官方大小写：`FlashAttention`（非 `flash-attention`）、`KV Cache`（非 `kv cache`）、`All-to-All`（非 `all2all`）、`Triton`、`CUDA`、`NCCL`、`vLLM`、`SGLang`、`FSDP2`、`Megatron`。
   - 通用系统概念可用简洁中文或行业通行中英混排：`训推一致性`、`Kernel 融合`、`PD 分离`、`投机解码`、`显存优化`、`排障`。
   - **双语词表单一事实源**：所有中文关键词对应的英文规范词条统一维护在 [`scripts/i18n-glossary.json`](../../scripts/i18n-glossary.json)（`keywords` 节点）；新增中文关键词时须同步补全映射，以保障英文版检索筛选一致并通过 `npm run i18n:status -- --strict`。
4. **剔除噪音泛词**：不要把过于宽泛或与栏目名重复的词作为关键词（如 `大模型`、`LLM`、`AI`、`系统工程`、`技术笔记`、`性能优化`、`Pre-Training`、`Inference`）。

---

## 4. 图片与图表归档规范（不使用 Git LFS）

> [!IMPORTANT]
> **架构与流程必配图规则**：凡正文小节涉及系统架构、模块交互、请求/数据执行流程、状态机流转、内存/页表结构或跨流/跨进程时序，必须配套直观图解（Mermaid 或共享离线 SVG；详见第 4.6 节），不得仅靠大段纯文本或代码块干讲流程与架构。

### 4.1 目录与命名

- 文章专属配图**就近归档**到对应栏目的 `assets/` 目录：
  ```text
  content/<pillar>/assets/<article-topic>-<diagram-name>.<ext>
  ```
  示例：`content/hardware-kernel/assets/roofline-hbm.svg`、`content/post-training/assets/async-grpo-pipeline.webp`。
- 若单篇文章包含 3 张以上配图，可用文章 slug 前缀加序号避免冲突：`<slug>-01-overview.svg`、`<slug>-02-trace.webp`。
- 文件名必须为 **ASCII 小写 + 数字 + 短横线**；禁止提交 `image.png`、`Pasted image 2026...png`、含空格或中文的图片文件。
- 仅站点级公共静态资产（如 favicon）放 `public/`，**文章配图不要放 `public/`**。
- **不启用 Git LFS**，直接用普通 Git 跟踪并做好格式与体积控制。

### 4.2 格式、体积与暗黑模式适配

| 资产类型 | 推荐格式 | 体积建议 | 注意事项 |
| :--- | :--- | :--- | :--- |
| 架构图、数据流图、Roofline/曲线示意图 | **SVG** | `< 80 KB`（`> 100 KB` 巡检警告） | **必须自带不透明浅色背景底板**（如 `#FAF9F5` 或 `#FFFFFF` 圆角矩形），禁止纯透明背景 + 黑色细线，避免暗黑模式下看不清；**根节点同时声明 `viewBox` 与显式 `width`/`height`**（如 `viewBox="0 0 960 600" width="960" height="600"`），避免浏览器按默认 `300×150` 尺寸低分辨率光栅化；去除多余编辑器元数据以控制体积；**新绘制的 SVG 建议优先使用简洁英文标签**，以便中英文文章零重复直接共用 |
| Profiler 截图、终端截图、监控面板、实测图表 | **WebP**（次选压缩 PNG/JPG） | `< 200 KB`（硬上限 `< 500 KB`） | 宽屏截图建议宽度压到 `1400–1600px`，清晰且不膨胀 Git 仓库 |
| 轻量循环动效示意 | **动画 WebP**（不推荐大体积 GIF） | `< 150 KB`（`.gif > 200 KB` 巡检警告） | 复杂步骤推演优先采用交互式 HTML（4.5 节）；确需录屏动图时优先压成动画 WebP，避免新增数百 KB 的 `.gif` |
| 动态算法/状态机交互式演示（详见 4.5 节） | **自包含 HTML** | `< 120 KB`（警告 `> 200 KB`，阻断 `> 400 KB`） | 纯原生 HTML/CSS/JS 单文件，零外部 CDN 脚本/字体强依赖；支持 `:root` / `html[data-theme="dark"]` 双主题与 `syscraft-theme` / `syscraft-lang` / `syscraft-resize` 协议 |

### 4.3 正文引用方式与中英文资产共享

优先使用标准 Markdown 相对路径，兼顾 GitHub / Obsidian 原生预览与本站构建：

```markdown
![GPU HBM 与片上 SRAM 访存带宽及 Roofline 拐点示意图](./assets/roofline-hbm.svg)
```

需要控制显示宽度时可使用 HTML `<img>`（本站同样会自动解析相对路径并注入懒加载）：

```html
<img src="./assets/async-grpo-trace.webp" alt="异步 GRPO Rollout 流水线耗时剖析" width="680" />
```

**站点自动能力与双语共享约束**：
- **中英文共享静态图片与 SVG（禁止复制 SVG）**：中文源 `<slug>.md` 与配对英文 `<slug>.en.md` 必须引用**完全相同的 `./assets/<file>` 路径**；**严禁**为翻译单独复制或重绘一份 `.en.svg`，英文版仅将 `alt` 图注翻译为英文即可。未来新增文章自绘 SVG 时推荐图内直接采用英文标签，天然兼顾双语阅读。
- 构建期插件（[`scripts/vite-plugin-posts.ts`](../../scripts/vite-plugin-posts.ts)）自动将 `./assets/...` 编译为按文章隔离的带 hash Vite 静态资源 URL（`https://...` 外链同样兼容），不会把其他文章的图片映射打进首页主包。
- 自动注入 `loading="lazy" decoding="async"`。
- 单独成段且带有非空 `alt` 文本的图片会自动渲染为语义化 `<figure><figcaption>`，并支持点击打开可滚轮缩放（50%–400%）与拖拽平移的交互式灯箱。因此**务必为每张配图编写有意义的中文或英文 `alt` 图注**，不要留空 `![](...)` 或写无意义的 `![image](./assets/...)`。

### 4.4 Mermaid 图表规范（UML / 流程图 / 时序图）

本站支持原生渲染 ```` ```mermaid ```` 代码块（自适应亮/暗双模式、源码/图表视图切换、一键复制与点击灯箱缩放），与静态 SVG、交互式 HTML 实验台形成三层互补分工（完整选型见 4.5 节）：

- **优先用 Mermaid**（```` ```mermaid ```` 代码块）：组件/接口继承与组合关系（`classDiagram`）、多端调用与协议时序（`sequenceDiagram`）、简洁状态机与生命周期流程（`flowchart LR/TD`、`stateDiagram-v2`）——文本可 diff、易于随代码演进维护，且原生兼容 GitHub / Obsidian 与本站渲染器。
- **优先用自绘 SVG（`./assets/*.svg`）**：复杂多泳道拓扑对比、硬件 Roofline / 显存层次排布，以及需要精密视觉对齐的高密度架构全景图。

**编写与兼容性规则**：

1. **标准围栏与图注**：代码围栏优先写标准 ```` ```mermaid ````（保证 GitHub 与 Obsidian 零兼容问题）。如需图注，推荐在块内首行写 `%% caption: 图注文字`（本站自动渲染为 `<figcaption>`，GitHub / Obsidian 将其作为注释安全忽略），亦兼容 ```` ```mermaid title="图注文字" ````：
   ````markdown
   ```mermaid
   %% caption: Rollout Worker 与 Env Server 交互时序
   sequenceDiagram
       participant Worker as Rollout Worker
       participant Env as Env Server
       Worker->>Env: reset(seed)
       Env-->>Worker: obs_0
       Worker->>Env: step(action)
       Env-->>Worker: obs_t, reward, done
   ```
   ````
2. **节点转义与标签约束**：节点文案含括号 `()`、方括号 `[]`、冒号 `:` 或特殊符号时必须用双引号包裹（如 `A["BaseEnvironment (ABC)"]`）；避免在节点标签中写原始 HTML 标签（`<br/>` 以外的 `<div>`/`<span>`/`<script>` 等自定义标签，优先纯文本或换行）。
3. **控制单图密度**：控制节点数量与横向宽度，避免超宽横向图在阅读区被缩到难以辨认（节点较多时可改用纵向 `flowchart TD` 或拆分为多张聚焦图）。
4. **英文配对版就地翻译**：`<slug>.en.md` 中的 Mermaid 块直接就地翻译节点标签、边文案与首行 `%% caption:`，无需拆分外部文件。
5. **发布前渲染核验**：文章包含 Mermaid 图表时，发布前应在本地预览（`npm run dev` / `npm run preview`）或无头浏览器中确认亮/暗双模式与中/英文版本均无语法报错、正常渲染为 SVG 且文字清晰无裁切。

### 4.5 交互式 HTML 演示（```` ```interactive ````）

针对需要动态演示状态演进与参数联动的系统机制，本站原生支持 ```` ```interactive ```` 代码块，与静态 SVG、Mermaid 共同构成三层视觉分工：

- **静态 SVG（`./assets/*.svg`）**：复杂多泳道拓扑、硬件 Roofline / 显存排布、高密度架构对照图。
- **Mermaid（```` ```mermaid ````）**：组件 UML 类图、调用时序图、简洁状态机与决策流程图。
- **交互式 HTML 实验台（```` ```interactive ```` + `./assets/<slug>-lab.html`）**：需要单步播放、状态演进、多场景切换、参数滑块或节点双向联动的动态算法/系统机制演示（如前缀树建树、调度状态机、权重公式推演）。

**Markdown 语法与内置能力**：

````markdown
```interactive title="演示图注标题" height="720"
./assets/<topic>-lab.html
```
````

- 围栏属性支持 `title="..."`（或单引号，渲染于顶部工具栏与底部 `<figcaption>`）及可选 `height="720"`（初始展示高度，默认 `680`，钳位在 `320–1400` 像素）；代码块正文取首个非空有效路径行（自动忽略 `%%` 注释行）。英文配对版 `<slug>.en.md` 引用**完全相同**的 `./assets/<topic>-lab.html`，仅翻译 `title="..."`。
- 阅读器按需通过 Vite 非 eager 懒加载分包引入交互式 HTML（对首页与不含交互演示的文章**零体积开销**，且原生兼容 `vite dev`、`vite build` 与 `VITE_SINGLEFILE=1` 单文件构建），并在 `sandbox="allow-scripts" loading="lazy"` 的 `srcdoc` `<iframe>` 内隔离运行，同时自动提供「展开全屏」（`94vw × 90vh` 模态弹窗）、「新窗口打开」与「重置」操作。

**资产规范与运行时协议**：

1. **归档、命名与体积**：存放于对应栏目 `content/<pillar>/assets/`，文件名使用 ASCII 小写短横线且以 `.html` 结尾（推荐 `<topic>-lab.html`）。单文件体积目标 `< 120 KB`，超过 `200 KB` 巡检警告，超过 `400 KB` 阻断提交。
2. **完全自包含（零外部强依赖）**：使用纯原生 HTML / CSS / SVG / JS 编写，**禁止**引入外部 CDN 脚本或远程字体强依赖（统一使用本地/系统字体栈），确保离线阅读与单文件构建均可稳定运行。
3. **双主题同步协议（`syscraft-theme`）**：样式同时支持 `:root`（Warm Alabaster 浅色主题）与 `html[data-theme="dark"]`（Warm Charcoal 暗色主题）；站点挂载时会注入初始 `data-theme`，并在切换主题时向 iframe 发送 `{ type: 'syscraft-theme', theme: 'light' | 'dark' }` 消息：
   ```js
   window.addEventListener('message', (e) => {
     if (e.data && e.data.type === 'syscraft-theme' && (e.data.theme === 'dark' || e.data.theme === 'light')) {
       document.documentElement.setAttribute('data-theme', e.data.theme);
     }
   });
   ```
4. **双语同步协议（`syscraft-lang`）**：与 `syscraft-theme` 对称，站点挂载时会在 `<html>` 注入初始 `data-lang="zh|en"`，并在切换语言时向 iframe 发送 `{ type: 'syscraft-lang', lang: 'zh' | 'en' }`（同时桥接脚本更新 `document.documentElement.setAttribute('data-lang', lang)` 并派发 `CustomEvent('syscraft-lang', { detail: { lang } })`）。实验台应据此实时切换界面文案、场景名、节点标签与检视面板，**保持当前播放状态、选中节点与主题不变**，并在语言切换重渲染后调用 `reportHeight()` 同步高度：
   ```js
   const applyLang = (lang) => {
     if (lang !== 'zh' && lang !== 'en') return;
     document.documentElement.setAttribute('data-lang', lang);
     document.documentElement.lang = lang === 'en' ? 'en' : 'zh-CN';
     renderAll();
     reportHeight();
   };
   window.addEventListener('message', (e) => {
     if (e.data && e.data.type === 'syscraft-lang') applyLang(e.data.lang);
   });
   window.addEventListener('syscraft-lang', (e) => applyLang(e.detail?.lang));
   ```
5. **自适应高度协议（`syscraft-resize`）**：挂载时站点会注入 `window.__SYSCRAFT_FRAME_ID__`，实验台应通过 `ResizeObserver` 监听内容高度变化并向父页面上报 `{ type: 'syscraft-resize', id: window.__SYSCRAFT_FRAME_ID__, height }`，消除双滚动条并触发阅读器自动重算右侧 TOC 锚点：
   ```js
   const reportHeight = () => {
     const h = Math.ceil(document.documentElement.scrollHeight);
     window.parent?.postMessage({ type: 'syscraft-resize', id: window.__SYSCRAFT_FRAME_ID__ || '', height: h }, '*');
   };
   ```
6. **双宽度响应式布局**：布局须同时适配**正文内联窄栏**（约 `700px`，窄屏自动将画布与检视面板纵向堆叠）与**全屏展开弹窗**（`94vw`，最大 `1480px`，宽屏展开为多列工作区），且在中/英文模式下均无文本溢出或 SVG 标签裁切。
7. **脱敏与公开边界检查**：交互式 HTML 属于公开构建产物，入库前务必排查并清除任何内部项目名称、私有仓库路径或敏感配置/标识符，仅保留公开通用的系统与算法术语。

### 4.6 架构与流程必配图规则（强制覆盖要求）

为确保读者能快速建立系统直觉，而不是在冗长文本或大段代码中自行拼凑数据流与模块边界，新增或重构技术文章时必须满足以下配图覆盖要求：

1. **必配图范围**：遍历文章中所有 `##` / `###` 小节，凡核心内容涉及以下任一机制时，**必须在该小节内配套至少一张直观图解**（Mermaid 代码块或共享离线 SVG；需要单步交互推演时可配合 4.5 节交互式 HTML）：
   - 系统总体架构、多进程/分布式集群拓扑与模块职责划分
   - 请求生命周期、端到端数据流、控制面/数据面调用链或协议交互时序
   - 调度器/缓存/任务状态机、驱逐与抢占策略流转
   - 内存布局、页表/张量映射结构，或跨 CUDA Stream / 多进程并发重叠时间线
2. **形式选型原则**：
   - **优先用 Mermaid**：接口继承与组合（`classDiagram`）、多角色调用时序（`sequenceDiagram`）、简洁状态机与执行流程图（`flowchart LR/TD`、`stateDiagram-v2`）。节点文案含 `()`、`[]`、`:`、`/` 时加双引号，禁止在块内写 `<div>`/`<span>`/`<script>` 等原始 HTML 标签。
   - **优先用共享离线 SVG（`./assets/*.svg`）**：高密度多泳道架构全景、多流并发时间线、硬件 Roofline / 显存层次排布，以及需要精确排布与数学公式标注的核心机制图。
   - 纯属性对照、参数列表或概念枚举仍应使用表格或有序列表，不为凑图而画无信息增量的单框图。
3. **双语 1:1 对齐**：
   - 共享 SVG 优先采用简洁英文标注，中英文版本引用完全相同的 `./assets/<file>.svg`（严禁复制 `.en.svg`，仅翻译 `alt` 图注）。
   - Mermaid 代码块在中英文版本中保持 1:1 数量与位置对应，英文版 `.en.md` 就地翻译节点、边文案与首行 `%% caption:`，且零残留中文字符。

---

## 5. Markdown 正文排版规范

1. **标题层级**：正文**不要写 `# H1`**（页面顶部已自动将 Frontmatter 的 `title` 渲染为 H1）。正文章节从 `##` 开始，子节用 `###`；右侧目录大纲（TOC）自动收录所有 `##` 和 `###`。配对英文版 `<slug>.en.md` 必须与中文源保持 `##` / `###` 标题数量与顺序 1:1 一致，确保文中切换语言时滚动位置准确同步。
2. **代码块**：
   - 始终标明语言标识，推荐附带 `title="..."` 显示文件名/场景：
     ````markdown
     ```python title="triton_rmsnorm.py"
     ...
     ```
     ````
   - 当前 [`scripts/markdown-compiler.ts`](../../scripts/markdown-compiler.ts) 已在构建期注册高亮语言：`python` (`py`)、`cpp` (`c++`, `cuda`)、`bash` (`sh`, `shell`)、`typescript` (`ts`)、`json`、`yaml` (`yml`)、`text` (`plaintext`)。使用未注册语言会回退为纯文本显示。
   - `mermaid` 代码块由站点渲染器接管为自适应亮/暗模式的交互式矢量图（支持源码切换与灯箱缩放），详见第 4.4 节。
   - `interactive` 代码块由站点按需懒加载 `./assets/*.html` 并挂载为沙箱交互实验台（支持亮/暗同步、中/英双语同步、自适应高度与全屏弹窗），详见第 4.5 节。
3. **数学公式（KaTeX）**：
   - 行内公式用 `$...$`（起止 `$` 紧贴内容、不要紧跟空格），块级公式用独立行 `$$...$$`；公式在构建期预渲染为 HTML，零浏览器运行时 KaTeX JS 开销。
   - 代码块和行内代码内的 `$` 已受保护；但**普通段落中若出现两个普通美元符号**（例如价格 `$100` 和 `$200`），会被误解析为行内公式，请改写为 `USD 100` 或用反斜杠转义 `\$`。
4. **GitHub 风格 Callout**：支持以下 4 种（可选在标记同行追加自定义标题；英文版构建期自动输出英文默认标题）：
   - `> [!NOTE]`（默认标题：说明 / `Note`）
   - `> [!TIP]`（默认标题：实践提示 / `Tip`）
   - `> [!IMPORTANT]`（默认标题：关键结论 / `Important`）
   - `> [!WARNING]`（默认标题：注意事项 / `Warning`）
5. **折叠详述块**：大段日志、完整配置或补充推导可用原生 `<details><summary>展开查看完整脚本</summary>...</details>`，站点已内置平滑展开动效。
6. **表格**：使用标准 GFM 表格即可，宽表格会自动包裹横向滚动容器 `.table-scroll`。
7. **参考文献（`## 参考文献` / `## References`）**：
   - 凡正文引用或讨论了学术论文、技术报告、官方博客、开源框架或硬件白皮书的文章，**文末必须统一附加 `## 参考文献` 一节**（英文配对版译为 `## References`，均被右侧 TOC 自动收录）。
   - 统一使用有序列表，并在链接后用破折号附一句简明说明（交代该文献与本文的对应点）：
     ```markdown
     1. Author(s). **[Paper or Article Title](https://...)**. Venue / arXiv:XXXX.XXXXX, YYYY. — 一句话说明该文献与本文的对应点。
     ```
   - **核验底线**：所有标题、作者、年份、arXiv 编号与官方链接必须核验真实有效，严禁凭记忆编造编号或放死链；仅列出正文实际参考或延伸阅读必需的条目，不凑数。
   - **站内交叉链接**：仅在确认目标文章为长期保留的正式文章时添加规范路径 `/post/<slug>`（构建期亦兼容旧 `#/post/<slug>` 写法，英文模式下自动重写为 `/en/post/<slug>`），避免链接到临时或待清理文章。

---

## 6. 行文风格、校对门禁与公开底线

- **工程导向，直奔因果**：讲清楚系统权衡、瓶颈量化与可复用的定位/调优思路，不只是罗列 API。
- **平实克制**：避免浮夸营销措辞（如「第一性原理」「彻底讲透」「天花板」「吊打」「降维打击」等），用数据和机制说话。
- **入库前深度校对与去套话门禁（必过）**：所有新增文章在进入英文翻译与最终发布前，以及存量文章大改后，**必须**执行 [`.agents/skills/syscraft-proofread-article/SKILL.md`](../skills/syscraft-proofread-article/SKILL.md)，完成一手出处事实核验、公式/逻辑与工程边界审查、共享配图同步，以及按第 6.1–6.3 节（专有名词自然化 + 反 AI 模板腔 + ASD-STE100 结构化描述）完成双语润色。
- **公开仓库脱敏底线**：本仓库为 GitHub Public 仓库，入库前务必排查 Markdown 正文、代码注释、SVG 与交互式 HTML，确保不含内部项目代号、私有仓库路径、内网地址、密钥/Token 或未公开实验数据。
- **读者视角**：`content/` 下只放面向读者的技术内容，不要把仓库开发手册、设计规范或 Agent 提示词写成文章放进 `content/`。

### 6.1 中文正文专有名词自然化（避免生硬机翻）

在中文技术正文与 Frontmatter（`title` / `subtitle` / `summary`）中，行业内一线工程师日常直接以英文称呼的 LLM / Systems / Infra 专有名词与固定短语，应保留其自然英文形式，避免生硬的逐字直译：

- **Token 与分词操作**：使用 `token` / `token ID` / `token 级`、`tokenize` / `detokenize` / `retokenize` / `tokenization`（避免 `词元`、`令牌`、`词元 ID`、`词元级`、`词元化`、`反分词`、`重分词`、`重词元化`）。
- **RL 领域核心概念与专有术语**：
  - 严格区分 `reward` 与 `return`，**严禁将 `reward` 译为「回报」**（RL 理论中 `return` 才对应折扣/累积回报 $G_t = \sum_{k=t}^T \gamma^{k-t} r_k$，`reward` 是单步或终局奖励信号）；工程语境中优先使用 `reward`、`Outcome Reward`、`Reward Model`、`group reward`、`length reward`、`reward 骤降`，仅在指代轨迹累积回报 $G_t$ 时明确写 `return` / `累积 return`。
  - 高频 RL 专有词沿用英文原词：`baseline`、`advantage`、`surrogate loss`、`stop-gradient`、`prompt` / `response`、`actor` / `critic`、`rollout`、`on-policy` / `off-policy`、`staleness`、`clip` / `clipping`、`logits` / `logprob` / `log_prob`、`mini-batch` / `epoch`、`Importance Ratio`、`Log-Derivative Trick`、`Mean-Score Drift`（避免反复直译为 `基线`、`优势`、`正/负优势`、`全零优势`、`代理损失`、`停止梯度`、`提示词`、`同策略/在策略/离策略`、`陈旧度`、`对数几率`、`候选对数概率`、`均值分数漂移`）；首现如需交代中文含义，仅括号标注一次（如 `baseline（基线）`、`advantage（优势函数）`），后文统一用英文原词。注意勿误改「不同策略」「在策略梯度中」等正常中文短语。
- **批处理与推理系统机制**：使用 `Batch Invariance` / `batch-invariant`、`batch size` / `batch shape`（避免 `批不变性`、`批不变`、`批无关`、`批大小`、`批形状`、`批次大小`）；使用 `Continuous Batching`、`Chunked Prefill`、`Paged KV Cache` / `PagedAttention`、`KV Cache`（避免 `连续批处理`、`分块预填充`、`分页 KV 缓存`、`键值缓存`）。
- **采样与常规超参**：使用 `top-p` / `top-k`（优先 `top-p` / `top-p 采样`，避免 `核采样`）、`dropout`（避免 `随机失活`）、`seed` / `RNG seed`（避免生硬的 `RNG 种子`）。
- **保持自然平衡（禁止夹生中英混排）**：一线工程师日常用中文表达的成熟主干术语应自然保留（如 `策略梯度`、`策略更新`、`重要性采样`、`方差`、`无偏`、`期望`、`概率`、`分布`、`轨迹`、`思维链`、`熵坍缩`、`裁剪`（可与 `clip` 按语境自然混用）、`权重`、`梯度`、`显存`、`算子`、`路由`、`截断`、`采样`、`掩码`、`吞吐`、`时延`、`归一化`、`激活函数`、`量化`、`重计算`、`微调`、`预训练`、`后训练`、`推理`、`负载均衡`、`集合通信`、`张量并行`、`流水线并行`、`专家并行`、`上下文并行`、`序列并行`、`训推一致`、`注意力`、`残差`、`词表`、`前缀缓存`、`微批` 等）；本规则仅消除生硬直译与语义混淆，不刻意制造夹生 Chinglish。
- **格式与边界约束**：保持中英文之间规范留白（如 `单个 token 的`、`在 off-policy 场景下`），替换时同步消除冗余括号复读（如 `批不变性（Batch Invariance）` → `Batch Invariance`）；不得为迎合替换而破坏 Frontmatter `keywords` 与 [`scripts/i18n-glossary.json`](../../scripts/i18n-glossary.json) 的词表一致性，也不得改动代码块、LaTeX 公式及 `## 参考文献` 中的原始文献题名。

### 6.2 反 AI 套话、反研报腔与反模板化规范

除避免明显宣传语和生硬直译外，新增与修订文章（含中英文 Frontmatter、正文、Mermaid 与共享 SVG）须系统规避 LLM 技术长文中高频出现的模板腔与研报腔：

1. **标题、副标题、摘要与开篇反模板化**：
   - 中文标题/副标题禁用 `全解`、`全景`、`深度拆解`、`体系拆解`、`拆解`、`剖析`、`破解`、`遇上`、`谱系`、`一文读懂`、`彻底讲透`、`终极`、`演进与实践` 等套词；避免机械套用「冒号二段式 + `从……到……`」及 `从 X 出发，拆解 A、B 与 C`、`本文系统梳理/拆解……`。
   - 鼓励使用简洁平实的直陈标题（参考站内标杆：`Megatron 非 PP 场景下 Grad Norm 随 DP 增大的根因排查与数学证明`、`Latent MoE 结构设计与训练稳定性分析`、`集合通信的反向传播推导与 DeepSpeed-Ulysses 序列并行`）。
   - 英文元数据禁用 `Panorama`、`Dissecting`、`Explained`、`Demystifying`、`When X Meets Y`、`Memory Ledger`、`Co-Design`、`Grounded in ... this guide`、`unpacks`、`breaks down`、`walks through`。
   - **避免千篇一律的三段式开篇**：不要每篇都按「传统假设失效 → 本文按 A → B → C 展开 → `> [!NOTE] 与站内关联文章的分工`」起头；优先直接以最小数据结构、具体数值反例、真实报错或硬件/算法约束切入问题。
2. **禁用初级口水词、隐喻过载、伪口语与上帝视角研报腔**：
   - 清理无信息增量的起跑过渡与假对比（`值得注意的是`、`换言之`、`本质上`、`核心在于`、`这正是`、`归根结底`、`总而言之`、`需要明确的是`、`不是 A，而是 B` 抬高式假对比）；保留纠正真实误解的否定说明（如说明配置项语义边界）。
   - 清理军事/金融/戏剧化隐喻及伪口语化动词（`账本`、`防线`、`红线`、`陷阱`、`暗礁`、`组合拳`、`撑爆`、`买单`、`灾难`、`底噪`、`白白/平白`、`抢先`、`重灾区`、`一刀切`、`彻底`、`极具代表性`、`无缝`、`优雅`、`生产级`、`硬伤`、`标配`、`拉歪`、`击穿`、`撞墙`、`工程墙`、`收口`、`打底`、`飞轮`、`跷跷板`、`脏活`、`陪跑`、`吃掉`、`兜底`、`托底`、`催生`、`把「A」和「B」拆开`、`X 不 X、Y 不 Y、全留到…`），改用直接、可观测的系统动作与量化表述（如「显存构成」「硬约束」「导致 KV 命中率归零」「使均值偏移 +53%」）。
   - 清理「上帝视角行业研报」旁白与空泛趋势预言（`2026 年主流……收敛到`、`演进分三代`、`行业已统一`、`正成为主流`、`三条演进判断`、`下一步是……`）；仅在确有可验证的版本演进与上游事实依据时陈述具体版本变化。
   - 英文正文同样禁用高密度 AI 副词、连接废词与咨询腔词汇（`cleanly`、`crucial`、`crucially`、`literally`、`fundamentally`、`simply`、`quietly`、`silently`、`transparently`、`naturally`、`canonical`、`guardrails`、`three-tier`、`always-on foundation`、`subtle ... catch`、`table stakes`、`takeaways`、`pitfalls`、`landscape`、`paradigm`、`backbone`、`ledger`、`spectrum`、`underscores`、`highlights`、`consequently`、`moreover`、`furthermore`、`closing the ... gap`、`next milestone`）。
3. **反机械清单腔、反超载综述子弹与删除空泛结语**：
   - 禁止将连续执行流程、公式推导、源码机制或对比叙述机械塞进「`**加粗短语**：长解释`」三明治列表。正文叙述型内容优先写自然连贯的段落或 `####` 小节，仅在参数枚举、断言检查项等真正并列清单处保留列表；单篇**正文（剔除 `## 参考文献` / `## References`）**中加粗冒号列表占全部列表项比例控制在 **`< 40%`**。
   - **禁止超载综述子弹**：不要把 3 个 PR 号、4 个源文件路径、6 个内部函数与多个分号硬塞进单条 300–500 字列表项；采用「**保量拆句**」原则——保留完整技术事实与边界细节，用独立子节（`####`）和短自然段分步写清（PR/Commit 编号统一归入文末参考文献，正文仅在必须区分历史版本时点名）。
   - **删除无新增事实的结语段**：禁止在每个小节结尾强行拼接加粗总结金句，禁止单设「三条演进判断 / 展望 / Architectural Takeaways」等复述前文或预测行业走向的尾节；文末收束只保留可执行的工程检查项、触发阈值与配置决策边界。
4. **图表与 SVG 文案同步去套话**：
   - 共享 SVG、Mermaid 与交互式 HTML 内的标题、区块标签与图注遵循同样的克制工程风格，禁用 `REDLINE`、`GUARDRAIL`、`PRODUCTION GUARDRAILS`、`ALWAYS-ON`、`CO-DESIGN`、`ROI`、`SPECTRUM`、`LEDGER`、`PARADIGM`、`TAKEAWAYS` 以及中文 `范式`、`陷阱`、`账本`、`防线`、`红线`、`暗礁`、`兜底`、`标配`、`收口` 等宣传或隐喻标签，直接写明模块名、约束条件与度量指标。

### 6.3 基于 ASD-STE100（Issue 9）的双语技术描述规范

为根治「只删禁词、不改句法」残留的机器压缩感，技术细节、系统机制与工程边界统一采用 **ASD-STE100（Issue 9）STE-Flavored 模式**——严格执行结构与句法纪律，词汇上贯彻「一词一义、平实精确」原则（不生硬套用航空 900 词表，保留 AI 系统与数学推导的完整专业深度）：

| 规则类别（ASD-STE100） | 英文正文（`.en.md`）要求 | 中文正文（`.md`）要求 |
| :--- | :--- | :--- |
| **一词一义，禁同义词轮换**（Rule 1.3 / 1.11） | 同一技术实体全文固定唯一名称（如严格区分 `session`、`training row`、`leaf`，不随意轮换为 `sample` / `episode`） | 同一概念全文定名（对照 6.1 节），不为了「避免重复」交替使用隐喻代称或模糊泛词 |
| **名词串上限 ≤ 3 词**（Rule 2.1 / 2.2） | 避免 4 词及以上连续名词堆叠（如 `multi-row GRPO loss aggregation boundary` → 用介词或动词从句展开） | 避免多层「的」字长定语嵌套（如 `长程 Agent 历史改写下的在线前缀树管理` → 用主谓短句写清谁在何时做什么） |
| **主动语态与显式主语**（Rule 3.6） | 优先 `Actor + Verb + Object`（如 `The gateway matches the prefix`），仅在执行者确实未知或无关时用被动语态 | 明确执行主体（网关、调度器、训练器、反向核函数），避免无主语的「在 X 下会出现 Y」「演进收敛到 Z」 |
| **动词表达动作，反名词化**（Rule 3.7） | 用直接动词替代名物化短语（`analyze` 而非 `perform an analysis of`；`reduce` 而非 `achieve a reduction in`） | 压缩 `进行 + 动词`、`实现…的优化/解耦/对齐`、`呈现出/凸显出/折射出` 等弱动词名物化句式，直写具体动作 |
| **短句与一句一事**（Rule 4.1 / §5 / §6） | 操作步骤句 **≤ 20 词**，原理描述句 **≤ 25 词**；每句只表达一个状态变化或一层因果 | 机制/原理句目标 **25–45 字**，每句只交代一层因果；括号补充尽量 `< 10` 处/千字，过长注记独立成句 |
| **正文禁用分号**（Rule 8.1） | 代码与公式外**禁用 `;`**，直接拆成句号独立句 | 代码与公式外**禁用 `；`** 串联多个并列事实、源码路径或三连排比，改用句号分句或表格分列 |
| **改句不换词 & 禁模糊短语动词**（Rule 9.1 / 9.3） | 遇长句或套话必须重写句式而非同位换词；用单义动词替代模糊短语动词（`start` / `read` / `trace` 替代 `spin up` / `dive into` / `walk through`） | 禁止仅靠删减字词压出电报体或假口语；用可观测输入/输出变化描述机制，替代抽象修辞动词 |
| **说明与警告分工**（§5.5 / §7.2–7.3） | `NOTE` 仅交代事实与范围；`WARNING` 以具体触发条件开头，写清故障后果与规避参数 | `NOTE` 不堆叠操作步骤；`WARNING` 按「触发条件 → 失效结果 → 规避做法」逐句直陈 |
| **保留限定强度与去空话底线**（Modality） | 严禁为压句长把 `may` / `under condition X` 误改成无条件断言；删掉无实质信息的空句，不靠改短保留空话 | 严禁为精简而删掉适用前提、硬件/版本边界或对比基线；宁可拆成两句短句，不牺牲技术精确度 |

### 6.4 自动化 AI 味评分与硬门槛（`scripts/style-audit.mjs`）

第 6.1–6.3 节的全部规则已固化为零依赖跨平台 Node 脚本 [`scripts/style-audit.mjs`](../../scripts/style-audit.mjs) 与阈值配置 [`scripts/style-baseline.json`](../../scripts/style-baseline.json)，作为所有新文章与修订文章的**强制机检门槛**（`--strict` 模式下任一违例返回非零退出码）：

1. **四维量化评分（0–100 分，越低越干净）**：
   - `Struct`（结构与清单腔）：正文加粗冒号占比（剔除参考文献）、超载综述子弹、固定套壳开篇、宏观研报句式。
   - `Cliche`（套话与隐喻）：中英文 `title`/`subtitle`/`summary` 模板词、中文起跑过渡/隐喻/伪口语、假对比、英文 AI 副词与咨询腔。
   - `STE100`（句法与密度）：中文长句（`> 55u` / `> 75u`）、中英文正文与表格分号（STE 8.1）、弱名词化、英文 `> 25 词` 句占比（STE §6）。
   - `Term61`（术语自然化）：第 6.1 节中文生硬直译词残留。
2. **硬阻断红线（`npm run style:audit -- --strict`）**：
   - 综合 AI 味评分 **`<= 10.0`**（建议目标 `<= 5.0`；进入 `6.0–10.0` 输出提醒）
   - 中英文 `title` / `subtitle` / `summary` 模板词 **`= 0`**
   - 正文加粗冒号列表占比（列表项 `>= 8` 时，剔除参考文献）**`<= 40%`**，超载综述子弹 **`<= 1`**
   - STE-8.1 正文分号：中文 **`<= 2.0 / 千字`**（目标 `0`），英文 **`<= 2`**（目标 `0`）
   - STE-§6 英文 `> 25 词` 句占比（句子数 `>= 10` 时）**`<= 20%`**
   - 中文套话/隐喻/研报词 **`<= 2`**，英文 AI 副词/咨询腔 **`<= 2`**
   - §6.1 中文生硬直译词 **`= 0`**，共享 SVG `<text>` 宣传/隐喻标签 **`= 0`**
3. **常用校验模式与事实留存保护**：
   - **单篇/中文初稿实时校准**：`npm run style:audit -- --strict --file content/<pillar>/<slug>.md`（自动联动检查配对 `.en.md` 与引用的 `./assets/*.svg`；尚未翻译时亦支持单测中文初稿）
   - **增量变更 + 事实留存校验**：`npm run style:audit -- --strict --changed --retention`（自动扫描 `git` 变更/新增文件，并在修改存量文章时比对 `HEAD` 确保 arXiv ID、URL、`./assets/`、`/post/` 链接、代码块、块级公式与不可变 Frontmatter 字段零丢失）
   - **全站门禁与历史 6 篇 P3 棘轮**：`npm run style:audit -- --strict` 对全部非豁免文章与**所有未来新文章**强制执行上述红线；`scripts/style-baseline.json` 中登记的 6 篇冻结 P3 历史基准文章仅受评分上限棘轮保护（防止退化），但只要通过 `--changed` 或 `--file` 主动编辑其中任一篇，豁免自动失效并立即按新文章全量硬门槛验收。


