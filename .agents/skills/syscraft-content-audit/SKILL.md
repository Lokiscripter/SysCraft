---
name: syscraft-content-audit
description: 对 SysCraft 中 content/ 目录下的中英文 Markdown 文章（含配对 .en.md）、配图与交互式 HTML 资产进行发布前体检，检查 Frontmatter 合规性、slug 唯一性、双语配对与结构 1:1 对齐、sourceUpdated 时效性、残留中文、关键词词表一致性、架构与流程配图覆盖率、图片/交互演示死链与体积、Mermaid 语法、正文格式及首屏构建预算。当用户要求"检查文章规范"、"体检内容库"、"检查双语一致性"、"排查图片死链"或准备批量发布文章前使用。
---

# SysCraft 内容库体检流程

本技能用于对单篇新文、双语译文或整个 `content/` 目录执行系统化**结构与资产体检**，规则依据 [`.agents/rules/content-authoring.md`](../../rules/content-authoring.md)、[`.agents/skills/syscraft-translate-article/SKILL.md`](../syscraft-translate-article/SKILL.md) 与 [`scripts/i18n-glossary.json`](../../../scripts/i18n-glossary.json)。文章的一手出处事实核验、逻辑/工程边界复核与 `humanizer-zh` 去套话润色由 [`.agents/skills/syscraft-proofread-article/SKILL.md`](../syscraft-proofread-article/SKILL.md) 负责。

---

## Step 1：运行双语严格校验与全站资产巡检

### Step 1A：双语覆盖率、配对与结构对齐校验

先运行仓库内置零依赖双语巡检脚本（`--strict` 模式在存在缺失译文、孤儿 `.en.md`、结构失配、过期译文、未映射中文关键词或正文/代码残留中文时返回非零退出码；若新中文文章尚未补齐英文版但需校验其余规则，可加 `--allow-missing`，亦支持 `--json` 输出）：

```bash
npm run i18n:status -- --strict
```

重点关注其输出的以下维度：
- **配对与无孤儿**：每篇 `<slug>.en.md` 必须在同栏目下存在对应中文源 `<slug>.md`；汇总当前全站中英文翻译覆盖率。
- **`sourceUpdated` 时效性**：英文版 `sourceUpdated` 不得早于中文源 `updated`（缺省取 `date`）。
- **结构 1:1 对齐**：`##` / `###` 标题数量、相对图片路径与代码围栏数量与中文源一致。
- **关键词词表与零中文残留**：中文源中的中文关键词均已收录在 `scripts/i18n-glossary.json` 并在 `.en.md` 中规范映射；`.en.md` 中无意外残留中文字符。

### Step 1B：全站元数据、静态资产、Mermaid 与交互式 HTML 巡检

在仓库根目录执行一次性 Node 只读巡检脚本，覆盖全站中文源 `*.md`、配对英文 `*.en.md` 与 `assets/` 目录：
- 中文源 Frontmatter 必填字段（`title`、`date`、`category`、`keywords`、`summary`）、`category` 与父目录一致、`YYYY-MM-DD`、`slug` 全站唯一、`featured: true` 不超过 1 篇
- 英文配对 `.en.md` 必填字段（`title`、`subtitle`、`keywords`、`summary`、`sourceUpdated`）、无孤儿 `.en.md`、`sourceUpdated` 时效性、标题/图片/代码围栏 1:1 对齐、零残留中文及 `scripts/i18n-glossary.json` 词表一致性
- 单行 YAML 解析器硬性限制：是否误用多行折叠块（`|` / `>`）或转义引号 `\"`
- 同语种 `keywords` 是否存在仅大小写或空格差异的重复词
- 文章内所有相对图片路径（`./assets/...` 或 `../...`）与 ```` ```interactive ```` 相对 `.html` 路径是否真实存在
- `assets/` 中是否存在未被引用的孤儿资产、非法文件名、不支持扩展名或超限体积（普通位图 `> 300 KB` 警告、`> 500 KB` 阻断；GIF `> 200 KB` 警告；SVG `> 100 KB` 警告；交互式 `.html` `> 200 KB` 警告、`> 400 KB` 阻断）
- 正文是否误含 `# H1` 标题或空 `alt` 图片 `![]()`
- 正文内 ```` ```mermaid ```` 代码块语法、图表关键字与原始 HTML 标签检查
- **架构与流程配图覆盖率提示（仅作信息汇总，不误伤存量历史文章）**：扫描 `##` / `###` 小节标题含架构、流程、数据流、状态机、时序、拓扑、生命周期、重叠调度等关键词却未包含任何图片、Mermaid 或交互式演示的小节，输出覆盖统计供新增/修订文章重点核查（强制覆盖判定结合 Step 2 第 1 项人工/Agent 逐节复核完成）
- **文风、ASD-STE100 与反 AI 模板腔提示（`[STYLE-HINT]`，非阻断信息汇总）**：
  - 扫描中英文 `title` / `subtitle` / `summary` 是否命中 AI 模板词（`全解`、`全景`、`深度拆解`、`体系拆解`、`拆解`、`剖析`、`破解`、`遇上`、`谱系`、`一文读懂`、`彻底讲透`、`终极`、`演进与实践`、`Panorama`、`Dissecting`、`Explained`、`Demystifying`、`When ... Meets`、`Grounded in ... this guide`、`unpacks`、`breaks down`、`walks through`）；
  - 剔除 `## 参考文献` / `## References` 后核算正文列表项，提示 `>= 8` 条且「`**加粗短语**：解释`」占比 `> 40%` 的清单腔文章，以及含 `>= 2` 个分号或超长的超载综述子弹；
  - 扫描 **ASD-STE100（Issue 9）结构指标**：正文分号密度（STE 8.1：中文 `；` 超过 `2` 个/千字或英文 `;` 超过 `2` 处）、英文句子 `> 25` 词占比（STE 4.1/§6：超过 `30%` 提示）、中英文隐喻/研报腔与 AI 副词频次，以及中文正文 §6.1 直译术语残留；
  - 扫描全部共享 `assets/*.svg` 内 `<text>` 节点的宣传/隐喻标签（`REDLINE`、`GUARDRAIL`、`ALWAYS-ON`、`CO-DESIGN`、`ROI`、`SPECTRUM`、`LEDGER`、`PARADIGM`、`TAKEAWAY`、`范式`、`陷阱`、`账本`、`防线`、`红线`、`暗礁`、`兜底`、`标配`、`收口`）。
  - 该项不阻断存量文章构建，新增或大改文章应做到零 `[STYLE-HINT]` 命中。

```bash
node --input-type=module -e '
import fs from "node:fs";
import path from "node:path";

const PILLARS = new Set(["model-architecture", "pre-training", "post-training", "inference", "hardware-kernel", "craft-notes"]);
const IMAGE_EXTS = /\.(png|jpe?g|webp|gif|svg|avif)$/i;
const INTERACTIVE_EXTS = /\.html$/i;
const ASSET_EXTS = /\.(png|jpe?g|webp|gif|svg|avif|html)$/i;
const CJK_RE = /[\u4e00-\u9fff]/;
const MERMAID_KEYWORDS = new Set([
  "flowchart", "graph", "sequenceDiagram", "classDiagram",
  "stateDiagram", "stateDiagram-v2", "erDiagram", "gantt",
  "pie", "mindmap", "timeline", "xychart-beta", "gitGraph",
  "block-beta", "architecture-beta", "C4Context",
]);
const glossaryPath = path.join("scripts", "i18n-glossary.json");
const glossaryKeywords = fs.existsSync(glossaryPath)
  ? (JSON.parse(fs.readFileSync(glossaryPath, "utf8")).keywords || {})
  : {};
const issues = [];
const visualReviewHints = [];
const styleHints = [];
const FLOW_ARCH_HEADING_RE = /(架构|流程|数据流|执行路径|状态机|时序|拓扑|生命周期|重叠调度|流水线|architecture|pipeline|workflow|lifecycle|state machine|timeline|topology|overlap)/i;
const TITLE_CLICHE_RE = /(全解|全景|深度拆解|体系拆解|拆解|剖析|破解|遇上|谱系|一文读懂|彻底讲透|终极|演进与实践|\bPanorama\b|\bDissecting\b|\bExplained\b|\bDemystifying\b|\bWhen\s+[^:]{1,40}\s+Meets\b|\bMemory Ledger\b|\bCo-Design\b)/i;
const SUMMARY_CLICHE_RE = /(Grounded in[\s\S]*\bthis guide\b|\bunpacks\b|\bbreaks down\b|\bwalks through\b|本文系统梳理|本文深度拆解)/i;
const ZH_CLICHE_RE = /(值得注意的是|换言之|本质上|核心在于|归根结底|总而言之|账本|防线|红线|陷阱|暗礁|组合拳|撑爆|买单|灾难|底噪|白白|平白|一刀切|无缝|优雅|生产级|硬伤|标配|拉歪|击穿|撞墙|工程墙|收口|打底|飞轮|跷跷板|脏活|陪跑|吃掉|兜底|托底|催生|演进分三代|三条演进判断|行业已统一|正成为主流)/g;
const ZH_TERM61_RE = /(词元|令牌|反分词|重分词|离策略|同策略|在策略|核采样|连续批处理|分块预填充|分页\s*KV\s*缓存|键值缓存|批不变性|批大小|批次大小|随机失活|陈旧度|对数几率|均值分数漂移|RNG\s*种子|提示词|组内优势|正样本优势|负样本优势|终局奖励|算回报|细粒度基线)/g;
const EN_CLICHE_RE = /\b(cleanly|crucial|crucially|literally|fundamentally|simply|quietly|silently|transparently|naturally|seamlessly|elegantly|canonical|guardrails?|three-tier|always-on|table\s+stakes|takeaways?|pitfalls?|landscape|paradigm|backbone|ledger|spectrum|underscores?|highlights?|consequently|moreover|furthermore|closing\s+the\s+\w+\s+gap|next\s+milestone)\b/gi;
const SVG_CLICHE_RE = /(\bREDLINE\b|\bGUARDRAILS?\b|\bALWAYS-ON\b|\bCO-DESIGN(?:ED)?\b|\bROI\b|\bSPECTRUM\b|\bLEDGER\b|\bPARADIGM\b|\bTAKEAWAYS?\b|范式|陷阱|账本|防线|红线|暗礁|兜底|标配|收口)/i;
const slugs = new Map();
const zhCanonical = new Map();
const kwCanonicalZh = new Map();
const kwCanonicalEn = new Map();
const referencedAssets = new Set();
const allAssets = new Set();
let featuredCount = 0;

function checkSpecialFences(file, dir, body) {
  const lines = body.split("\n");
  let inFence = false;
  let fenceChar = "";
  let fenceLen = 0;
  let fenceKind = "";
  let mermaidIdx = 0;
  let interactiveIdx = 0;
  let blockLines = [];

  const validateMermaidBlock = (idx, contentLines) => {
    let i = 0;
    let firstLine = "";
    while (i < contentLines.length) {
      const t = contentLines[i].trim();
      if (!t) {
        i += 1;
        continue;
      }
      if (t.startsWith("%%{")) {
        if (!t.includes("}%%")) {
          i += 1;
          while (i < contentLines.length && !contentLines[i].includes("}%%")) i += 1;
          if (i >= contentLines.length) {
            issues.push(`[MERMAID-SYNTAX] ${file} (block #${idx}): Mermaid 头部 %%{ ... }%% 指令未闭合`);
            return;
          }
        }
        i += 1;
        continue;
      }
      if (t.startsWith("%%")) {
        i += 1;
        continue;
      }
      if (t === "---") {
        i += 1;
        while (i < contentLines.length && contentLines[i].trim() !== "---") i += 1;
        if (i >= contentLines.length) {
          issues.push(`[MERMAID-SYNTAX] ${file} (block #${idx}): Mermaid 头部 --- 配置块未闭合`);
          return;
        }
        i += 1;
        continue;
      }
      firstLine = t;
      break;
    }

    if (!firstLine) {
      issues.push(`[MERMAID-EMPTY] ${file} (block #${idx}): Mermaid 代码块内容为空`);
      return;
    }
    const keyword = firstLine.split(/[\s({:;]/)[0];
    if (!MERMAID_KEYWORDS.has(keyword)) {
      issues.push(`[MERMAID-KEYWORD] ${file} (block #${idx}): 未识别的 Mermaid 图表关键字 "${keyword}"`);
    }
    const blockRaw = contentLines.join("\n");
    if (/<script\b/i.test(blockRaw)) {
      issues.push(`[MERMAID-HTML] ${file} (block #${idx}): Mermaid 代码块包含禁止的原始 <script> 标签`);
    }
    if (/<\/?(?:div|span)\b/i.test(blockRaw)) {
      issues.push(`[MERMAID-WARN] ${file} (block #${idx}): Mermaid 代码块包含原始 <div>/<span> HTML 标签，建议改用纯文本或换行`);
    }
  };

  const validateInteractiveBlock = (idx, contentLines) => {
    let rawHref = "";
    for (const line of contentLines) {
      const t = line.trim();
      if (!t || t.startsWith("%%")) continue;
      rawHref = t;
      break;
    }
    if (!rawHref) {
      issues.push(`[BROKEN-INTERACTIVE] ${file} (block #${idx}): interactive 代码块缺少有效的相对 HTML 路径`);
      return;
    }
    if (/^(?:https?:|data:|blob:|\/\/|#)/i.test(rawHref)) {
      issues.push(`[BROKEN-INTERACTIVE] ${file} (block #${idx}): interactive 仅支持本地相对 HTML 资产 -> ${rawHref}`);
      return;
    }
    const cleanHref = rawHref.split(/[?#]/)[0];
    const resolved = path.normalize(path.join(dir, cleanHref)).replace(/\\/g, "/");
    if (!INTERACTIVE_EXTS.test(resolved)) {
      issues.push(`[BROKEN-INTERACTIVE] ${file} (block #${idx}): interactive 引用路径必须以 .html 结尾 -> ${rawHref}`);
      return;
    }
    if (!/^content\/[^/]+\/assets\/[^/]+\.html$/.test(resolved)) {
      issues.push(`[BROKEN-INTERACTIVE] ${file} (block #${idx}): interactive HTML 必须存放在 content/<pillar>/assets/ 目录下 -> ${rawHref}`);
      return;
    }
    if (!fs.existsSync(resolved) || !fs.statSync(resolved).isFile()) {
      issues.push(`[BROKEN-INTERACTIVE] ${file} (block #${idx}): 引用的交互式 HTML 不存在 -> ${rawHref}`);
      return;
    }
    if (ASSET_EXTS.test(resolved)) {
      referencedAssets.add(resolved);
    }
  };

  for (const line of lines) {
    if (!inFence) {
      const open = line.match(/^\s*(`{3,})\s*([^\s`]*)[^`]*$/) || line.match(/^\s*(~{3,})\s*([^\s~]*).*$/);
      if (open) {
        inFence = true;
        fenceChar = open[1][0];
        fenceLen = open[1].length;
        const lang = open[2].toLowerCase();
        if (lang === "mermaid") {
          fenceKind = "mermaid";
          mermaidIdx += 1;
          blockLines = [];
        } else if (lang === "interactive") {
          fenceKind = "interactive";
          interactiveIdx += 1;
          blockLines = [];
        } else {
          fenceKind = "";
        }
      }
    } else {
      const closeRe = new RegExp(`^\\s*${fenceChar}{${fenceLen},}\\s*$`);
      if (closeRe.test(line)) {
        if (fenceKind === "mermaid") validateMermaidBlock(mermaidIdx, blockLines);
        else if (fenceKind === "interactive") validateInteractiveBlock(interactiveIdx, blockLines);
        inFence = false;
        fenceKind = "";
        blockLines = [];
      } else if (fenceKind) {
        blockLines.push(line);
      }
    }
  }
  if (inFence && fenceKind === "mermaid") {
    issues.push(`[MERMAID-SYNTAX] ${file} (block #${mermaidIdx}): Mermaid 代码块未闭合`);
  } else if (inFence && fenceKind === "interactive") {
    issues.push(`[BROKEN-INTERACTIVE] ${file} (block #${interactiveIdx}): interactive 代码块未闭合`);
  }
}

for (const pillar of PILLARS) {
  const dir = path.join("content", pillar);
  if (!fs.existsSync(dir)) continue;

  const assetsDir = path.join(dir, "assets");
  if (fs.existsSync(assetsDir)) {
    for (const f of fs.readdirSync(assetsDir)) {
      const full = path.join(assetsDir, f);
      if (!fs.statSync(full).isFile()) continue;
      allAssets.add(full.replace(/\\/g, "/"));
      if (!/^[a-z0-9.-]+$/.test(f)) {
        issues.push(`[ASSET-NAME] ${full}: 文件名请使用 ASCII 小写字母、数字与短横线`);
      }
      if (!ASSET_EXTS.test(f)) {
        issues.push(`[ASSET-EXT] ${full}: 不支持的资产格式（仅支持图片与 .html）`);
      }
      const kb = fs.statSync(full).size / 1024;
      if (INTERACTIVE_EXTS.test(f)) {
        if (kb > 400) issues.push(`[INTERACTIVE-SIZE] ${full}: ${kb.toFixed(0)} KB（超过 400 KB 上限）`);
        else if (kb > 200) issues.push(`[INTERACTIVE-WARN] ${full}: ${kb.toFixed(0)} KB（建议控制在 120 KB 以内，超过 200 KB 警告）`);
      } else if (/\.gif$/i.test(f)) {
        if (kb > 500) issues.push(`[ASSET-SIZE] ${full}: ${kb.toFixed(0)} KB（超过 500 KB 上限）`);
        else if (kb > 200) issues.push(`[GIF-WARN] ${full}: ${kb.toFixed(0)} KB（动图建议压成动画 WebP < 150 KB 或改用交互式 HTML）`);
      } else if (/\.svg$/i.test(f)) {
        if (kb > 500) issues.push(`[ASSET-SIZE] ${full}: ${kb.toFixed(0)} KB（超过 500 KB 上限）`);
        else if (kb > 100) issues.push(`[SVG-WARN] ${full}: ${kb.toFixed(0)} KB（SVG 建议控制在 80 KB 以内，清理多余元数据）`);
        const svgRaw = fs.readFileSync(full, "utf8");
        const svgTexts = [...svgRaw.matchAll(/<text[^>]*>([\s\S]*?)<\/text>/g)].map((m) => m[1].replace(/<[^>]+>/g, " ")).join(" ");
        const svgHit = svgTexts.match(SVG_CLICHE_RE);
        if (svgHit) {
          styleHints.push(`[STYLE-HINT][SVG] ${full.replace(/\\/g, "/")}: 图内标签命中宣传/隐喻词 "${svgHit[0]}"`);
        }
      } else {
        if (kb > 500) issues.push(`[ASSET-SIZE] ${full}: ${kb.toFixed(0)} KB（超过 500 KB 上限）`);
        else if (kb > 300) issues.push(`[ASSET-WARN] ${full}: ${kb.toFixed(0)} KB（建议压到 200 KB 以内）`);
      }
    }
  }

  const parseBodyMetrics = (body) => {
    const lines = body.split("\n");
    let inFence = false;
    let fenceChar = "";
    let fenceLen = 0;
    let fenceCount = 0;
    const outLines = [];
    for (const line of lines) {
      if (!inFence) {
        const open = line.match(/^\s*(`{3,})[^`]*$/) || line.match(/^\s*(~{3,}).*$/);
        if (open) {
          inFence = true;
          fenceChar = open[1][0];
          fenceLen = open[1].length;
          fenceCount += 1;
          continue;
        }
        outLines.push(line);
      } else {
        const closeRe = new RegExp(`^\\s*${fenceChar}{${fenceLen},}\\s*$`);
        if (closeRe.test(line)) {
          inFence = false;
        }
      }
    }
    const bodyNoCode = outLines.join("\n");
    const headings = (bodyNoCode.match(/^#{2,3}\s+/gm) || []).length;
    return { bodyNoCode, headings, fenceCount };
  };

  const parseFrontmatterBlock = (file, fm) => {
    const fields = {};
    let activeListKey = null;
    const listFields = {};
    for (const line of fm.split("\n")) {
      const t = line.trim();
      if (!t || t.startsWith("#")) continue;
      if (activeListKey && t.startsWith("- ")) {
        listFields[activeListKey].push(t.slice(2).trim().replace(/^["\x27]|["\x27]$/g, ""));
        continue;
      }
      activeListKey = null;
      const idx = t.indexOf(":");
      if (idx === -1) continue;
      const k = t.slice(0, idx).trim();
      const v = t.slice(idx + 1).trim();
      fields[k] = v;
      if (k === "keywords" && !v) {
        listFields.keywords = [];
        activeListKey = "keywords";
      }
      if (/^[|>][+-]?$/.test(v)) {
        issues.push(`[YAML-MULTILINE] ${file}: ${k} 不支持多行折叠语法`);
      }
      if (/\\"/.test(v)) {
        issues.push(`[YAML-QUOTE] ${file}: ${k} 包含 \\" 转义，请改用中文引号或单引号`);
      }
    }
    let kws = [];
    if (Array.isArray(listFields.keywords)) {
      kws = listFields.keywords.filter(Boolean);
    } else if (fields.keywords) {
      const inner = fields.keywords.replace(/^\[|\]$/g, "");
      kws = inner.split(/[,，]/).map((s) => s.trim().replace(/^["\x27]|["\x27]$/g, "")).filter(Boolean);
    }
    return { fields, kws };
  };

  const checkVisualCoverageHints = (file, body) => {
    const lines = body.split("\n");
    let inFence = false;
    let fenceChar = "";
    let fenceLen = 0;
    const sections = [];
    for (const line of lines) {
      if (!inFence) {
        const open = line.match(/^\s*(`{3,})\s*([^\s`]*)[^`]*$/) || line.match(/^\s*(~{3,})\s*([^\s~]*).*$/);
        if (open) {
          inFence = true;
          fenceChar = open[1][0];
          fenceLen = open[1].length;
          const lang = (open[2] || "").toLowerCase();
          if ((lang === "mermaid" || lang === "interactive") && sections.length > 0) {
            sections[sections.length - 1].hasVisual = true;
          }
          continue;
        }
        const hm = line.match(/^(#{2,3})\s+(.+)$/);
        if (hm) {
          const depth = hm[1].length;
          if (depth === 3 && sections.length > 0 && sections[sections.length - 1].depth === 2) {
            sections[sections.length - 1].isContainer = true;
          }
          sections.push({ depth, title: hm[2].trim(), hasVisual: false, isContainer: false });
          continue;
        }
        if (sections.length > 0 && /!\[[^\]]*\]\([^)]+\)|<img\b/i.test(line)) {
          sections[sections.length - 1].hasVisual = true;
        }
      } else {
        const closeRe = new RegExp(`^\\s*${fenceChar}{${fenceLen},}\\s*$`);
        if (closeRe.test(line)) inFence = false;
      }
    }
    for (const sec of sections) {
      if (!sec.isContainer && FLOW_ARCH_HEADING_RE.test(sec.title) && !sec.hasVisual) {
        visualReviewHints.push(`${file} -> ${sec.title}`);
      }
    }
  };

  const checkStyleHints = (file, fields, bodyNoCode) => {
    const isEn = file.endsWith(".en.md");
    const title = (fields.title || "").replace(/^["\x27]|["\x27]$/g, "");
    const subtitle = (fields.subtitle || "").replace(/^["\x27]|["\x27]$/g, "");
    const summary = (fields.summary || "").replace(/^["\x27]|["\x27]$/g, "");
    const titleHit = title.match(TITLE_CLICHE_RE);
    if (titleHit) {
      styleHints.push(`[STYLE-HINT] ${file}: title 命中 AI 模板词 "${titleHit[0]}"`);
    }
    const subHit = subtitle.match(TITLE_CLICHE_RE);
    if (subHit) {
      styleHints.push(`[STYLE-HINT] ${file}: subtitle 命中 AI 模板词 "${subHit[0]}"`);
    }
    const sumHit = summary.match(SUMMARY_CLICHE_RE);
    if (sumHit) {
      styleHints.push(`[STYLE-HINT] ${file}: summary 命中模板套话 "${sumHit[0]}"`);
    }
    const refIdx = bodyNoCode.search(/^##\s+(?:参考文献|References)(?:\s|$)/m);
    const mainBody = refIdx === -1 ? bodyNoCode : bodyNoCode.slice(0, refIdx);
    const proseOnly = mainBody
      .replace(/\$\$[\s\S]*?\$\$/g, " ")
      .replace(/\$[^$\n]+\$/g, " ")
      .replace(/`[^`\n]+`/g, " CODE ")
      .split("\n")
      .filter((l) => !/^\s*(?:\||#{2,6}\s|!\[|<img|---)/.test(l))
      .join("\n");

    const listLines = mainBody.split("\n").filter((l) => /^\s*(?:[-*]|\d+\.)\s+/.test(l));
    if (listLines.length >= 8) {
      const boldColon = listLines.filter((l) => /^\s*(?:[-*]|\d+\.)\s+\*\*[^*]+\*\*[：:]/.test(l)).length;
      const ratio = boldColon / listLines.length;
      if (ratio > 0.4) {
        styleHints.push(`[STYLE-HINT] ${file}: 正文加粗冒号列表占比 ${(ratio * 100).toFixed(1)}% (${boldColon}/${listLines.length})，超过 40% 目标`);
      }
    }
    const bulletLimit = isEn ? 380 : 260;
    const stuffedBullets = listLines.filter((l) => {
      const noMath = l.replace(/\$[^$\n]+\$/g, " M ");
      return (noMath.match(/[;；]/g) || []).length >= 2 || noMath.length > bulletLimit;
    }).length;
    if (stuffedBullets >= 2) {
      styleHints.push(`[STYLE-HINT][STE100] ${file}: 存在 ${stuffedBullets} 条超载综述子弹（多发分号或超长），建议拆为子节短句`);
    }

    if (!isEn) {
      const zhChars = (proseOnly.match(/[\u4e00-\u9fff]/g) || []).length;
      const zhK = Math.max(zhChars / 1000, 0.5);
      const zhSemis = (proseOnly.match(/；/g) || []).length;
      if (zhSemis / zhK > 2.0) {
        styleHints.push(`[STYLE-HINT][STE-8.1] ${file}: 正文中文分号 ${zhSemis} 处 (${(zhSemis / zhK).toFixed(1)}/千字)，建议按 STE 8.1 拆成独立短句`);
      }
      const zhCliches = proseOnly.match(ZH_CLICHE_RE) || [];
      if (zhCliches.length >= 3) {
        styleHints.push(`[STYLE-HINT] ${file}: 正文命中 ${zhCliches.length} 处隐喻/研报/口水词 (如 ${[...new Set(zhCliches)].slice(0, 4).join("/")})`);
      }
      const term61 = mainBody.match(ZH_TERM61_RE) || [];
      if (term61.length >= 1) {
        styleHints.push(`[STYLE-HINT][TERM-6.1] ${file}: 正文残留 ${term61.length} 处生硬直译词 (${[...new Set(term61)].slice(0, 4).join("/")})`);
      }
    } else {
      const enSemis = (proseOnly.match(/;/g) || []).length;
      if (enSemis > 2) {
        styleHints.push(`[STYLE-HINT][STE-8.1] ${file}: 英文正文含 ${enSemis} 处分号，建议按 STE 8.1 拆句`);
      }
      const enSents = proseOnly
        .split("\n")
        .map((l) => l.trim().replace(/^(?:[-*]|\d+\.)\s+/, ""))
        .filter((l) => l && !l.startsWith(">"))
        .flatMap((l) => l.split(/(?<=[.!?])\s+/))
        .map((s) => (s.match(/[A-Za-z0-9_\x27-]+/g) || []).length)
        .filter((wc) => wc >= 5);
      if (enSents.length >= 10) {
        const over25 = enSents.filter((wc) => wc > 25).length;
        const pct = (over25 / enSents.length) * 100;
        if (pct > 30) {
          styleHints.push(`[STYLE-HINT][STE-6] ${file}: 英文超 25 词句子占比 ${pct.toFixed(1)}% (${over25}/${enSents.length})，建议按 STE100 拆短`);
        }
      }
      const enCliches = proseOnly.match(EN_CLICHE_RE) || [];
      if (enCliches.length >= 3) {
        styleHints.push(`[STYLE-HINT] ${file}: 英文正文命中 ${enCliches.length} 处 AI 副词/咨询腔 (如 ${[...new Set(enCliches.map((w) => w.toLowerCase()))].slice(0, 4).join("/")})`);
      }
    }
  };

  const mdFiles = fs.readdirSync(dir).filter((n) => n.endsWith(".md")).sort();
  const zhFiles = mdFiles.filter((n) => !n.endsWith(".en.md"));
  const enFiles = mdFiles.filter((n) => n.endsWith(".en.md"));

  for (const f of zhFiles) {
    const file = path.join(dir, f);
    const slug = f.replace(/\.md$/, "");
    if (!/^[a-z0-9-]+$/.test(slug)) {
      issues.push(`[SLUG] ${file}: 文件名必须为 ASCII 小写 kebab-case`);
    }
    if (slugs.has(slug)) {
      issues.push(`[DUP-SLUG] ${file} 与 ${slugs.get(slug)} 重名`);
    }
    slugs.set(slug, file);

    const raw = fs.readFileSync(file, "utf8").replace(/\r\n/g, "\n");
    const m = raw.match(/^---\n([\s\S]*?)\n---\n?([\s\S]*)$/);
    if (!m) {
      issues.push(`[FRONTMATTER] ${file}: 缺少有效 YAML Frontmatter`);
      continue;
    }
    const [, fm, body] = m;
    const { fields, kws } = parseFrontmatterBlock(file, fm);

    for (const req of ["title", "date", "category", "summary"]) {
      if (!fields[req]) issues.push(`[MISSING] ${file}: 缺少必填字段 ${req}`);
    }
    const cat = (fields.category || "").replace(/^["\x27]|["\x27]$/g, "");
    if (cat && cat !== pillar) {
      issues.push(`[CATEGORY] ${file}: category="${cat}" 与目录 "${pillar}" 不一致`);
    }
    const dateVal = (fields.date || "").replace(/^["\x27]|["\x27]$/g, "");
    const updatedVal = (fields.updated || "").replace(/^["\x27]|["\x27]$/g, "") || dateVal;
    if (dateVal && !/^\d{4}-\d{2}-\d{2}$/.test(dateVal)) {
      issues.push(`[DATE] ${file}: date="${dateVal}" 不符合 YYYY-MM-DD`);
    }
    if (fields.updated && !/^\d{4}-\d{2}-\d{2}$/.test(updatedVal)) {
      issues.push(`[DATE] ${file}: updated="${updatedVal}" 不符合 YYYY-MM-DD`);
    }
    if (fields.featured === "true") featuredCount += 1;

    if (kws.length === 0) {
      issues.push(`[MISSING] ${file}: 缺少必填字段 keywords`);
    } else {
      if (kws.length < 2 || kws.length > 6) {
        issues.push(`[KEYWORDS-COUNT] ${file}: 当前 ${kws.length} 个关键词（建议 3-5 个）`);
      }
      for (const kw of kws) {
        const norm = kw.toLowerCase().replace(/[\s_-]+/g, "");
        if (kwCanonicalZh.has(norm) && kwCanonicalZh.get(norm) !== kw) {
          issues.push(`[KEYWORDS-CASE] ${file}: "${kw}" 与已有 "${kwCanonicalZh.get(norm)}" 仅大小写/空格不同`);
        } else {
          kwCanonicalZh.set(norm, kw);
        }
        if (CJK_RE.test(kw) && !glossaryKeywords[kw]) {
          issues.push(`[GLOSSARY-UNMAPPED] ${file}: 中文关键词 "${kw}" 尚未在 scripts/i18n-glossary.json 中映射`);
        }
      }
    }

    checkSpecialFences(file, dir, body);
    checkVisualCoverageHints(file, body);

    const { bodyNoCode, headings, fenceCount } = parseBodyMetrics(body);
    checkStyleHints(file, fields, bodyNoCode);
    if (/^#\s+/m.test(bodyNoCode)) {
      issues.push(`[H1] ${file}: 正文包含 # H1 标题（应从 ## 开始）`);
    }
    if (/!\[\s*\]\(/.test(bodyNoCode)) {
      issues.push(`[ALT] ${file}: 存在空 alt 图片，请补充有意义的图注`);
    }

    const imgRefs = [
      ...bodyNoCode.matchAll(/!\[[^\]]*\]\(([^)\s]+)/g),
      ...bodyNoCode.matchAll(/<img\b[^>]*\bsrc=["\x27]([^"\x27]+)["\x27]/gi),
    ].map((x) => x[1]);

    const relImgs = [];
    for (const href of imgRefs) {
      if (/^(?:https?:|data:|blob:|\/\/|#)/i.test(href)) continue;
      const cleanHref = href.split(/[?#]/)[0];
      const resolved = path.normalize(path.join(dir, cleanHref)).replace(/\\/g, "/");
      relImgs.push(resolved);
      if (!fs.existsSync(resolved)) {
        issues.push(`[BROKEN-IMG] ${file}: 引用图片不存在 -> ${href}`);
      } else if (IMAGE_EXTS.test(resolved)) {
        referencedAssets.add(resolved);
      }
    }

    zhCanonical.set(`${pillar}/${slug}`, { file, updatedVal, hasSubtitle: Boolean(fields.subtitle), kws, headings, fenceCount, relImgs });
  }

  for (const f of enFiles) {
    const file = path.join(dir, f);
    const slug = f.replace(/\.en\.md$/, "");
    const zh = zhCanonical.get(`${pillar}/${slug}`);
    if (!zh) {
      issues.push(`[ORPHAN-EN] ${file}: 缺少同目录中文规范源 ${pillar}/${slug}.md`);
      continue;
    }

    const raw = fs.readFileSync(file, "utf8").replace(/\r\n/g, "\n");
    const m = raw.match(/^---\n([\s\S]*?)\n---\n?([\s\S]*)$/);
    if (!m) {
      issues.push(`[FRONTMATTER] ${file}: 缺少有效 YAML Frontmatter`);
      continue;
    }
    const [, fm, body] = m;
    const { fields, kws } = parseFrontmatterBlock(file, fm);

    for (const req of ["title", "summary", "sourceUpdated"]) {
      if (!fields[req]) issues.push(`[EN-MISSING] ${file}: 缺少必填字段 ${req}`);
    }
    if (zh.hasSubtitle && !fields.subtitle) {
      issues.push(`[EN-MISSING] ${file}: 中文源包含 subtitle，英文版缺少对应 subtitle`);
    }
    const srcUpd = (fields.sourceUpdated || "").replace(/^["\x27]|["\x27]$/g, "");
    if (srcUpd && !/^\d{4}-\d{2}-\d{2}$/.test(srcUpd)) {
      issues.push(`[EN-DATE] ${file}: sourceUpdated="${srcUpd}" 不符合 YYYY-MM-DD`);
    } else if (srcUpd && zh.updatedVal && zh.updatedVal > srcUpd) {
      issues.push(`[EN-STALE] ${file}: sourceUpdated="${srcUpd}" 早于中文源 updated="${zh.updatedVal}"`);
    }

    if (kws.length === 0) {
      issues.push(`[EN-MISSING] ${file}: 缺少必填字段 keywords`);
    } else {
      if (kws.length < 2 || kws.length > 6) {
        issues.push(`[EN-KEYWORDS-COUNT] ${file}: 当前 ${kws.length} 个关键词（建议 3-5 个）`);
      }
      for (const kw of kws) {
        if (CJK_RE.test(kw)) {
          issues.push(`[EN-LEAKED-CJK] ${file}: 英文关键词包含中文 "${kw}"`);
        }
        const norm = kw.toLowerCase().replace(/[\s_-]+/g, "");
        if (kwCanonicalEn.has(norm) && kwCanonicalEn.get(norm) !== kw) {
          issues.push(`[EN-KEYWORDS-CASE] ${file}: "${kw}" 与已有 "${kwCanonicalEn.get(norm)}" 仅大小写/空格不同`);
        } else {
          kwCanonicalEn.set(norm, kw);
        }
      }
      for (const zhKw of zh.kws) {
        const expected = glossaryKeywords[zhKw];
        if (expected && !kws.includes(expected)) {
          issues.push(`[EN-GLOSSARY-MISS] ${file}: 中文关键词 "${zhKw}" 应映射为 "${expected}"`);
        }
      }
    }

    const refSplitIdx = body.search(/^##\s+References\b/m);
    const bodyMain = refSplitIdx === -1 ? body : body.slice(0, refSplitIdx);
    const bodyRefs = refSplitIdx === -1 ? "" : body.slice(refSplitIdx);
    if (CJK_RE.test(fm) || CJK_RE.test(bodyMain)) {
      issues.push(`[EN-LEAKED-CJK] ${file}: 检测到正文/Frontmatter/代码残留中文字符，请核查`);
    } else if (CJK_RE.test(bodyRefs)) {
      issues.push(`[EN-CJK-IN-REFS] ${file}: References 节包含中文字符（若为中文原始出处请确认有意保留）`);
    }

    checkSpecialFences(file, dir, body);

    const { bodyNoCode, headings, fenceCount } = parseBodyMetrics(body);
    checkStyleHints(file, fields, bodyNoCode);
    if (/^#\s+/m.test(bodyNoCode)) {
      issues.push(`[H1] ${file}: 正文包含 # H1 标题（应从 ## 开始）`);
    }
    if (/!\[\s*\]\(/.test(bodyNoCode)) {
      issues.push(`[ALT] ${file}: 存在空 alt 图片，请补充有意义的英文图注`);
    }
    if (headings !== zh.headings) {
      issues.push(`[EN-HEADING-PARITY] ${file}: ##/### 标题数 (${headings}) 与中文源 (${zh.headings}) 不一致`);
    }
    if (fenceCount !== zh.fenceCount) {
      issues.push(`[EN-CODE-PARITY] ${file}: 代码围栏数 (${fenceCount}) 与中文源 (${zh.fenceCount}) 不一致`);
    }

    const imgRefs = [
      ...bodyNoCode.matchAll(/!\[[^\]]*\]\(([^)\s]+)/g),
      ...bodyNoCode.matchAll(/<img\b[^>]*\bsrc=["\x27]([^"\x27]+)["\x27]/gi),
    ].map((x) => x[1]);

    const relImgs = [];
    for (const href of imgRefs) {
      if (/^(?:https?:|data:|blob:|\/\/|#)/i.test(href)) continue;
      const cleanHref = href.split(/[?#]/)[0];
      const resolved = path.normalize(path.join(dir, cleanHref)).replace(/\\/g, "/");
      relImgs.push(resolved);
      if (!fs.existsSync(resolved)) {
        issues.push(`[BROKEN-IMG] ${file}: 引用图片不存在 -> ${href}`);
      } else if (IMAGE_EXTS.test(resolved)) {
        referencedAssets.add(resolved);
      }
    }
    if (relImgs.join("|") !== zh.relImgs.join("|")) {
      issues.push(`[EN-IMG-PARITY] ${file}: 相对图片路径序列与中文源不一致（应共享同一份 ./assets/ 资源）`);
    }
  }
}

if (featuredCount > 1) {
  issues.push(`[FEATURED] 全站共有 ${featuredCount} 篇 featured: true（建议仅保留 1 篇）`);
}
for (const asset of allAssets) {
  if (!referencedAssets.has(asset)) {
    issues.push(`[ORPHAN-ASSET] ${asset}: 未被任何 Markdown 文章引用`);
  }
}

if (issues.length === 0) {
  console.log("PASS: 所有中英文文章 Frontmatter、双语对齐、关键词、配图、Mermaid 与交互式 HTML 均符合规范。");
} else {
  console.log(`发现 ${issues.length} 项待关注问题:`);
  for (const i of issues) console.log(" - " + i);
  process.exitCode = 1;
}
if (visualReviewHints.length > 0) {
  console.log(`[INFO][VISUAL-COVERAGE] 检测到 ${visualReviewHints.length} 处架构/流程相关小节未含图解（仅作信息提示，不阻断存量文章；新增或修订文章请按 Step 2.1 强制核查补齐）。`);
}
if (styleHints.length > 0) {
  console.log(`[INFO][STYLE-HINT] 检测到 ${styleHints.length} 项文风/模板腔提示（非阻断；新增或大改文章应做到 0 命中）：`);
  for (const h of styleHints) console.log(" - " + h);
} else {
  console.log("[INFO][STYLE-HINT] 0 项文风/模板腔提示。");
}
'
```

---

## Step 2：人工复核内容与双语质量

在自动巡检通过后，针对新增或修改的中英文文章逐项复核：
1. **架构与流程配图覆盖率核查（强制门禁）**：逐节检查本次新增或修改文章的全部 `##` / `###` 小节；凡解释**系统架构、模块交互、请求/数据执行流程、状态机流转、内存/页表结构或跨流/跨进程时序**的小节，必须配套至少一张直观图解（Mermaid 或共享离线 SVG；高密度动态推演可配交互式 HTML），严禁仅用大段文字与代码块干讲架构或流程。核对中英文 1:1 对齐（共享 SVG 仅译 `alt`，Mermaid 就地翻译且无残留中文）。
2. **首关键词质量**：`keywords[0]`（中/英）是否最能代表文章主题（决定列表页主标签观感），且中文新增关键词已同步录入 `scripts/i18n-glossary.json`。
3. **Slug 稳定性**：确认未随意修改已发布文章的文件名（否则会破坏 `/post/<slug>`、`/en/post/<slug>` 永久链接、Giscus 评论绑定与 D1 阅读量计数）。
4. **共享配图与 SVG 可读性**：确认 `.en.md` 与 `.md` 共享完全相同的 `./assets/<file>` 未复制 SVG；若新增 SVG 图，确认根元素有显式浅色背景填充、显式 `viewBox` + `width`/`height`，并优先采用简洁英文标签。
5. **英文翻译与 STE100 品质**：确认 `.en.md` 遵循 [`.agents/rules/content-authoring.md`](../../rules/content-authoring.md) 第 6.2–6.3 节（描述句 ≤ 25 词、禁分号、主动语态、无 AI 咨询腔与生硬直译），且 `## 参考文献` 已规范译为 `## References`、站内链接保持 `/post/<slug>`。
6. **Mermaid 亮/暗双模式与双语渲染**：若正文包含 ```` ```mermaid ```` 图表，在本地预览（`npm run dev` / `npm run preview`）或无头浏览器中检查中/英文与亮/暗模式，确认无 Mermaid 报错 SVG、标签清晰可读且无文字裁切。
7. **交互式 HTML 实验台核验**：若正文包含 ```` ```interactive ```` 演示，在本地预览或无头浏览器中测试亮/暗模式、中/英文一键切换（`syscraft-lang` 实时同步、无残留中文）与「展开全屏」弹窗，确认自动高度缩放无双滚动条、正文窄栏（~`700px`）与全屏模式（`94vw`）布局均无重叠裁切、控制台零报错。
8. **公开仓库脱敏与语调检查**：确认全篇中英文 Markdown、代码注释、SVG 与 HTML 不含内部项目代号、私有路径或敏感凭据，且无「第一性原理」「彻底讲透」等浮夸措辞。
9. **中文专有名词自然化复核**：对照 [`.agents/rules/content-authoring.md`](../../rules/content-authoring.md) 第 6.1 节抽检新增或修改的中文文章，确认未残留生硬机翻词（如 `词元`、`离策略`、`批不变性`、`分块预填充`、`陈旧度`、`提示词`、`组内优势`、`终局奖励` 等）或替换后的冗余括号复读。
10. **反 AI 模板腔与 ASD-STE100 复核**：核对 Step 1B 输出的 `[STYLE-HINT]` 提示，确保本次新增或大改的中英文文章在标题/副标题、正文加粗冒号列表密度（剔除参考文献 `< 40%`）、分号禁用（STE 8.1）、英文句长（≤ 25 词）、超载子弹拆句及共享 SVG `<text>` 文案上均符合 [`.agents/rules/content-authoring.md`](../../rules/content-authoring.md) 第 6.2–6.3 节，做到新增/修订篇目零 `[STYLE-HINT]` 命中。

---

## Step 3：运行最终双语、构建与首屏体积门禁

```bash
npm run i18n:status -- --strict && npm run lint && npm run build
```

构建完成后核查首屏主包体积预算与双语静态产物，防止文章正文、跨语种清单或重型依赖被意外打入首页主包：
- `dist/assets/index-*.js`：`gzip < 130 KB`
- `dist/assets/index-*.css`：`gzip < 10 KB`
- 双语产物齐全：`dist/en/index.html`、`dist/rss.xml`、`dist/rss-en.xml` 及带 `hreflang` 的 `dist/sitemap.xml`
- `git status -s` 中未意外修改 `package-lock.json`

向用户汇总巡检结果：列出双语覆盖率与已修复项、仍需作者确认的建议项、主包体积与构建状态。
