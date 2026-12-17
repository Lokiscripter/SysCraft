---
name: syscraft-content-audit
description: 对 SysCraft 中 content/ 目录下的 Markdown 文章、配图与交互式 HTML 资产进行发布前体检，检查 Frontmatter 合规性、slug 唯一性、关键词大小写一致性、图片/交互演示死链与体积、Mermaid 语法、正文格式及构建状态。当用户要求"检查文章规范"、"体检内容库"、"排查图片死链"或准备批量发布文章前使用。
---

# SysCraft 内容库体检流程

本技能用于对单篇新文或整个 `content/` 目录执行系统化体检，规则依据 [`.agents/rules/content-authoring.md`](../../rules/content-authoring.md)。

---

## Step 1：运行自动化元数据和资产巡检

在仓库根目录执行一次性 Node 检查脚本（只读，不修改任何文件），核查以下项目：
- Frontmatter 必填字段（`title`、`date`、`category`、`keywords`、`summary`）完整性
- `category` 是否与父目录名一致、日期是否符合 `YYYY-MM-DD`
- 是否误用了 YAML 多行折叠块（`|` / `>`）或转义引号 `\"`
- 全站 `slug` 是否存在重复、`featured: true` 数量是否超过 1 篇
- `keywords` 是否存在仅大小写或空格差异的重复词
- 文章内所有相对图片路径（`./assets/...` 或 `../...`）对应文件是否真实存在
- 文章内 ```` ```interactive ```` 代码块引用的相对 `.html` 路径是否存在于 `content/<pillar>/assets/` 下（标记已引用，避免误报 `[ORPHAN-ASSET]`）
- `assets/` 中是否存在未被引用的孤儿资产（图片或 `.html`）、非法文件名（非 ASCII/含空格）、不支持扩展名或超限体积（普通位图 `> 300 KB` 警告、`> 500 KB` 阻断；GIF `> 200 KB` 警告；SVG `> 100 KB` 警告；交互式 `.html` `> 200 KB` 警告、`> 400 KB` 阻断）
- 正文是否误含 `# H1` 标题或空 `alt` 图片 `![]()`
- 正文内 ```` ```mermaid ```` 代码块是否非空、首个有效图表关键字是否合法（跳过 `%%` 注释与 `---` 初始化指令），以及是否含原始 `<script>` 或 `<div>`/`<span>` HTML 标签

```bash
node --input-type=module -e '
import fs from "node:fs";
import path from "node:path";

const PILLARS = new Set(["model-architecture", "pre-training", "post-training", "inference", "hardware-kernel", "craft-notes"]);
const IMAGE_EXTS = /\.(png|jpe?g|webp|gif|svg|avif)$/i;
const INTERACTIVE_EXTS = /\.html$/i;
const ASSET_EXTS = /\.(png|jpe?g|webp|gif|svg|avif|html)$/i;
const MERMAID_KEYWORDS = new Set([
  "flowchart", "graph", "sequenceDiagram", "classDiagram",
  "stateDiagram", "stateDiagram-v2", "erDiagram", "gantt",
  "pie", "mindmap", "timeline", "xychart-beta", "gitGraph",
  "block-beta", "architecture-beta", "C4Context",
]);
const issues = [];
const slugs = new Map();
const kwCanonical = new Map();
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
      } else {
        if (kb > 500) issues.push(`[ASSET-SIZE] ${full}: ${kb.toFixed(0)} KB（超过 500 KB 上限）`);
        else if (kb > 300) issues.push(`[ASSET-WARN] ${full}: ${kb.toFixed(0)} KB（建议压到 200 KB 以内）`);
      }
    }
  }

  for (const f of fs.readdirSync(dir).filter((n) => n.endsWith(".md"))) {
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
    const fields = {};
    let activeListKey = null;
    const listFields = {};
    for (const line of fm.split("\n")) {
      const t = line.trim();
      if (!t || t.startsWith("#")) continue;
      if (activeListKey && t.startsWith("- ")) {
        listFields[activeListKey].push(t.slice(2).trim().replace(/^["'\'']|["'\'']$/g, ""));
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
        issues.push(`[YAML-QUOTE] ${file}: ${k} 包含 \\" 转义，请改用中文引号`);
      }
    }

    for (const req of ["title", "date", "category", "summary"]) {
      if (!fields[req]) issues.push(`[MISSING] ${file}: 缺少必填字段 ${req}`);
    }
    const cat = (fields.category || "").replace(/^["'\'']|["'\'']$/g, "");
    if (cat && cat !== pillar) {
      issues.push(`[CATEGORY] ${file}: category="${cat}" 与目录 "${pillar}" 不一致`);
    }
    const dateVal = (fields.date || "").replace(/^["'\'']|["'\'']$/g, "");
    if (dateVal && !/^\d{4}-\d{2}-\d{2}$/.test(dateVal)) {
      issues.push(`[DATE] ${file}: date="${dateVal}" 不符合 YYYY-MM-DD`);
    }
    if (fields.featured === "true") featuredCount += 1;

    // Keywords consistency check (inline array or YAML bullet list)
    let kws = [];
    if (Array.isArray(listFields.keywords)) {
      kws = listFields.keywords.filter(Boolean);
    } else if (fields.keywords) {
      const inner = fields.keywords.replace(/^\[|\]$/g, "");
      kws = inner.split(/[,，]/).map((s) => s.trim().replace(/^["'\'']|["'\'']$/g, "")).filter(Boolean);
    }
    if (kws.length === 0) {
      issues.push(`[MISSING] ${file}: 缺少必填字段 keywords`);
    } else {
      if (kws.length < 2 || kws.length > 6) {
        issues.push(`[KEYWORDS-COUNT] ${file}: 当前 ${kws.length} 个关键词（建议 3-5 个）`);
      }
      for (const kw of kws) {
        const norm = kw.toLowerCase().replace(/[\s_-]+/g, "");
        if (kwCanonical.has(norm) && kwCanonical.get(norm) !== kw) {
          issues.push(`[KEYWORDS-CASE] ${file}: "${kw}" 与已有 "${kwCanonical.get(norm)}" 仅大小写/空格不同`);
        } else {
          kwCanonical.set(norm, kw);
        }
      }
    }

    // Mermaid & Interactive HTML static checks
    checkSpecialFences(file, dir, body);

    // Body checks (strip fenced code blocks first)
    const bodyNoCode = body.replace(/```[\s\S]*?```/g, "");
    if (/^#\s+/m.test(bodyNoCode)) {
      issues.push(`[H1] ${file}: 正文包含 # H1 标题（应从 ## 开始）`);
    }
    if (/!\[\s*\]\(/.test(bodyNoCode)) {
      issues.push(`[ALT] ${file}: 存在空 alt 图片，请补充有意义的图注`);
    }

    // Relative image existence check
    const imgRefs = [
      ...bodyNoCode.matchAll(/!\[[^\]]*\]\(([^)\s]+)/g),
      ...bodyNoCode.matchAll(/<img\b[^>]*\bsrc=["'\'']([^"'\'']+)["'\'']/gi),
    ].map((x) => x[1]);

    for (const href of imgRefs) {
      if (/^(?:https?:|data:|blob:|\/\/|#)/i.test(href)) continue;
      const cleanHref = href.split(/[?#]/)[0];
      const resolved = path.normalize(path.join(dir, cleanHref)).replace(/\\/g, "/");
      if (!fs.existsSync(resolved)) {
        issues.push(`[BROKEN-IMG] ${file}: 引用图片不存在 -> ${href}`);
      } else if (IMAGE_EXTS.test(resolved)) {
        referencedAssets.add(resolved);
      }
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
  console.log("PASS: 所有文章 Frontmatter、关键词、配图、Mermaid 与交互式 HTML 均符合规范。");
} else {
  console.log(`发现 ${issues.length} 项待关注问题:`);
  for (const i of issues) console.log(" - " + i);
  process.exitCode = 1;
}
'
```

---

## Step 2：人工复核内容质量

在自动巡检通过后，针对新增或修改的文章快速复核：
1. **首关键词质量**：`keywords[0]` 是否最能代表文章主题（决定列表页主标签观感）。
2. **Slug 稳定性**：确认未随意修改已发布文章的文件名（否则会破坏 `/post/<slug>` 永久链接、Giscus 评论绑定与 D1 阅读量计数）。
3. **SVG 暗黑模式可读性**：若新增 SVG 图，确认根元素有显式浅色背景填充与 `viewBox` + `width`/`height`，非透明黑字。
4. **Mermaid 亮/暗双模式渲染**：若正文包含 ```` ```mermaid ```` 图表，在本地预览（`npm run dev` / `npm run preview`）或无头浏览器中切换亮/暗模式，确认无 Mermaid 报错 SVG、标签清晰可读且无文字裁切。
5. **交互式 HTML 实验台核验**：若正文包含 ```` ```interactive ```` 演示，在本地预览或无头浏览器中切换亮/暗模式并打开「展开全屏」弹窗，确认主题实时同步、自动高度缩放无双滚动条、正文窄栏（~`700px`）与全屏模式（`94vw`）布局均无重叠裁切、控制台零报错。
6. **公开仓库脱敏与语调检查**：确认全篇 Markdown、代码注释、SVG 与 HTML 不含内部项目代号、私有路径或敏感凭据，且无「第一性原理」「彻底讲透」等浮夸措辞。

---

## Step 3：运行最终构建与首屏体积门禁

```bash
npm run lint && npm run build
```

构建完成后顺带核查首屏主包体积预算，防止文章正文或重型依赖被意外打入首页主包：
- `dist/assets/index-*.js`：`gzip < 130 KB`
- `dist/assets/index-*.css`：`gzip < 10 KB`

向用户汇总巡检结果：列出已修复项、仍需作者确认的建议项、主包体积与构建状态。
