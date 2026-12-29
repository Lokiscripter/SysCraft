#!/usr/bin/env node
/**
 * SysCraft Structural & Asset Content Auditor.
 *
 * Zero-dependency Node ESM CLI (Windows / Linux / macOS compatible).
 * Checks Frontmatter syntax, slug uniqueness, keywords/glossary consistency,
 * bilingual pairing & 1:1 structural parity, broken/orphan assets, asset size
 * budgets, Mermaid syntax, interactive HTML blocks, and visual coverage hints.
 *
 * Style / AI-flavor / ASD-STE100 scoring and SVG text label checks live in
 * scripts/style-audit.mjs (Single Source of Truth).
 *
 * Usage:
 *   node scripts/content-audit.mjs                   # Full structural & asset gate (fails on blocking errors)
 *   node scripts/content-audit.mjs --strict-warnings # Also fail on non-blocking asset size warnings
 */
import fs from 'node:fs';
import path from 'node:path';
import process from 'node:process';

const PILLARS = new Set([
  'model-architecture',
  'pre-training',
  'post-training',
  'inference',
  'hardware-kernel',
  'craft-notes',
]);
const IMAGE_EXTS = /\.(png|jpe?g|webp|gif|svg|avif)$/i;
const INTERACTIVE_EXTS = /\.html$/i;
const ASSET_EXTS = /\.(png|jpe?g|webp|gif|svg|avif|html)$/i;
const CJK_RE = /[\u4e00-\u9fff]/;
const MERMAID_KEYWORDS = new Set([
  'flowchart',
  'graph',
  'sequenceDiagram',
  'classDiagram',
  'stateDiagram',
  'stateDiagram-v2',
  'erDiagram',
  'gantt',
  'pie',
  'mindmap',
  'timeline',
  'xychart-beta',
  'gitGraph',
  'block-beta',
  'architecture-beta',
  'C4Context',
]);
const FLOW_ARCH_HEADING_RE =
  /(架构|流程|数据流|执行路径|状态机|时序|拓扑|生命周期|重叠调度|流水线|architecture|pipeline|workflow|lifecycle|state machine|timeline|topology|overlap)/i;

const strictWarnings = process.argv.includes('--strict-warnings');

const glossaryPath = path.join('scripts', 'i18n-glossary.json');
const glossaryKeywords = fs.existsSync(glossaryPath)
  ? JSON.parse(fs.readFileSync(glossaryPath, 'utf8')).keywords || {}
  : {};

const issues = [];
const warnings = [];
const visualReviewHints = [];
const slugs = new Map();
const zhCanonical = new Map();
const kwCanonicalZh = new Map();
const kwCanonicalEn = new Map();
const referencedAssets = new Set();
const allAssets = new Set();
let featuredCount = 0;

function toPosix(p) {
  return p.replace(/\\/g, '/');
}

function unquote(raw) {
  return (raw || '').replace(/^["']|["']$/g, '');
}

function checkSpecialFences(file, dir, body) {
  const lines = body.split('\n');
  let inFence = false;
  let fenceChar = '';
  let fenceLen = 0;
  let fenceKind = '';
  let mermaidIdx = 0;
  let interactiveIdx = 0;
  let blockLines = [];

  const validateMermaidBlock = (idx, contentLines) => {
    let i = 0;
    let firstLine = '';
    while (i < contentLines.length) {
      const t = contentLines[i].trim();
      if (!t) {
        i += 1;
        continue;
      }
      if (t.startsWith('%%{')) {
        if (!t.includes('}%%')) {
          i += 1;
          while (i < contentLines.length && !contentLines[i].includes('}%%')) i += 1;
          if (i >= contentLines.length) {
            issues.push(`[MERMAID-SYNTAX] ${file} (block #${idx}): Mermaid 头部 %%{ ... }%% 指令未闭合`);
            return;
          }
        }
        i += 1;
        continue;
      }
      if (t.startsWith('%%')) {
        i += 1;
        continue;
      }
      if (t === '---') {
        i += 1;
        while (i < contentLines.length && contentLines[i].trim() !== '---') i += 1;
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
    const blockRaw = contentLines.join('\n');
    if (/<script\b/i.test(blockRaw)) {
      issues.push(`[MERMAID-HTML] ${file} (block #${idx}): Mermaid 代码块包含禁止的原始 <script> 标签`);
    }
    if (/<\/?(?:div|span)\b/i.test(blockRaw)) {
      warnings.push(`[MERMAID-WARN] ${file} (block #${idx}): Mermaid 代码块包含原始 <div>/<span> HTML 标签，建议改用纯文本或换行`);
    }
  };

  const validateInteractiveBlock = (idx, contentLines) => {
    let rawHref = '';
    for (const line of contentLines) {
      const t = line.trim();
      if (!t || t.startsWith('%%')) continue;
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
    const resolved = toPosix(path.normalize(path.join(dir, cleanHref)));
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
        if (lang === 'mermaid') {
          fenceKind = 'mermaid';
          mermaidIdx += 1;
          blockLines = [];
        } else if (lang === 'interactive') {
          fenceKind = 'interactive';
          interactiveIdx += 1;
          blockLines = [];
        } else {
          fenceKind = '';
        }
      }
    } else {
      const closeRe = new RegExp(`^\\s*${fenceChar}{${fenceLen},}\\s*$`);
      if (closeRe.test(line)) {
        if (fenceKind === 'mermaid') validateMermaidBlock(mermaidIdx, blockLines);
        else if (fenceKind === 'interactive') validateInteractiveBlock(interactiveIdx, blockLines);
        inFence = false;
        fenceKind = '';
        blockLines = [];
      } else if (fenceKind) {
        blockLines.push(line);
      }
    }
  }
  if (inFence && fenceKind === 'mermaid') {
    issues.push(`[MERMAID-SYNTAX] ${file} (block #${mermaidIdx}): Mermaid 代码块未闭合`);
  } else if (inFence && fenceKind === 'interactive') {
    issues.push(`[BROKEN-INTERACTIVE] ${file} (block #${interactiveIdx}): interactive 代码块未闭合`);
  }
}

function parseBodyMetrics(body) {
  const lines = body.split('\n');
  let inFence = false;
  let fenceChar = '';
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
      if (closeRe.test(line)) inFence = false;
    }
  }
  const bodyNoCode = outLines.join('\n');
  const headings = (bodyNoCode.match(/^#{2,3}\s+/gm) || []).length;
  return { bodyNoCode, headings, fenceCount };
}

function parseFrontmatterBlock(file, fm) {
  const fields = {};
  let activeListKey = null;
  const listFields = {};
  for (const line of fm.split('\n')) {
    const t = line.trim();
    if (!t || t.startsWith('#')) continue;
    if (activeListKey && t.startsWith('- ')) {
      listFields[activeListKey].push(unquote(t.slice(2).trim()));
      continue;
    }
    activeListKey = null;
    const idx = t.indexOf(':');
    if (idx === -1) continue;
    const k = t.slice(0, idx).trim();
    const v = t.slice(idx + 1).trim();
    fields[k] = v;
    if (k === 'keywords' && !v) {
      listFields.keywords = [];
      activeListKey = 'keywords';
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
    const inner = fields.keywords.replace(/^\[|\]$/g, '');
    kws = inner
      .split(/[,，]/)
      .map((s) => unquote(s.trim()))
      .filter(Boolean);
  }
  return { fields, kws };
}

function checkVisualCoverageHints(file, body) {
  const lines = body.split('\n');
  let inFence = false;
  let fenceChar = '';
  let fenceLen = 0;
  const sections = [];
  for (const line of lines) {
    if (!inFence) {
      const open = line.match(/^\s*(`{3,})\s*([^\s`]*)[^`]*$/) || line.match(/^\s*(~{3,})\s*([^\s~]*).*$/);
      if (open) {
        inFence = true;
        fenceChar = open[1][0];
        fenceLen = open[1].length;
        const lang = (open[2] || '').toLowerCase();
        if ((lang === 'mermaid' || lang === 'interactive') && sections.length > 0) {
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
}

for (const pillar of PILLARS) {
  const dir = path.join('content', pillar);
  if (!fs.existsSync(dir)) continue;

  const assetsDir = path.join(dir, 'assets');
  if (fs.existsSync(assetsDir)) {
    for (const f of fs.readdirSync(assetsDir)) {
      const full = toPosix(path.join(assetsDir, f));
      if (!fs.statSync(full).isFile()) continue;
      allAssets.add(full);
      if (!/^[a-z0-9.-]+$/.test(f)) {
        issues.push(`[ASSET-NAME] ${full}: 文件名请使用 ASCII 小写字母、数字与短横线`);
      }
      if (!ASSET_EXTS.test(f)) {
        issues.push(`[ASSET-EXT] ${full}: 不支持的资产格式（仅支持图片与 .html）`);
      }
      const kb = fs.statSync(full).size / 1024;
      if (INTERACTIVE_EXTS.test(f)) {
        if (kb > 400) issues.push(`[INTERACTIVE-SIZE] ${full}: ${kb.toFixed(0)} KB（超过 400 KB 上限）`);
        else if (kb > 200) warnings.push(`[INTERACTIVE-WARN] ${full}: ${kb.toFixed(0)} KB（建议控制在 120 KB 以内，超过 200 KB 警告）`);
      } else if (/\.gif$/i.test(f)) {
        if (kb > 500) issues.push(`[ASSET-SIZE] ${full}: ${kb.toFixed(0)} KB（超过 500 KB 上限）`);
        else if (kb > 200) warnings.push(`[GIF-WARN] ${full}: ${kb.toFixed(0)} KB（动图建议压成动画 WebP < 150 KB 或改用交互式 HTML）`);
      } else if (/\.svg$/i.test(f)) {
        if (kb > 500) issues.push(`[ASSET-SIZE] ${full}: ${kb.toFixed(0)} KB（超过 500 KB 上限）`);
        else if (kb > 100) warnings.push(`[SVG-WARN] ${full}: ${kb.toFixed(0)} KB（SVG 建议控制在 80 KB 以内，清理多余元数据）`);
      } else {
        if (kb > 500) issues.push(`[ASSET-SIZE] ${full}: ${kb.toFixed(0)} KB（超过 500 KB 上限）`);
        else if (kb > 300) warnings.push(`[ASSET-WARN] ${full}: ${kb.toFixed(0)} KB（建议压到 200 KB 以内）`);
      }
    }
  }

  const mdFiles = fs.readdirSync(dir).filter((n) => n.endsWith('.md')).sort();
  const zhFiles = mdFiles.filter((n) => !n.endsWith('.en.md'));
  const enFiles = mdFiles.filter((n) => n.endsWith('.en.md'));

  for (const f of zhFiles) {
    const file = toPosix(path.join(dir, f));
    const slug = f.replace(/\.md$/, '');
    if (!/^[a-z0-9-]+$/.test(slug)) {
      issues.push(`[SLUG] ${file}: 文件名必须为 ASCII 小写 kebab-case`);
    }
    if (slugs.has(slug)) {
      issues.push(`[DUP-SLUG] ${file} 与 ${slugs.get(slug)} 重名`);
    }
    slugs.set(slug, file);

    const raw = fs.readFileSync(file, 'utf8').replace(/\r\n/g, '\n');
    const m = raw.match(/^---\n([\s\S]*?)\n---\n?([\s\S]*)$/);
    if (!m) {
      issues.push(`[FRONTMATTER] ${file}: 缺少有效 YAML Frontmatter`);
      continue;
    }
    const [, fm, body] = m;
    const { fields, kws } = parseFrontmatterBlock(file, fm);

    for (const req of ['title', 'date', 'category', 'summary']) {
      if (!fields[req]) issues.push(`[MISSING] ${file}: 缺少必填字段 ${req}`);
    }
    const cat = unquote(fields.category);
    if (cat && cat !== pillar) {
      issues.push(`[CATEGORY] ${file}: category="${cat}" 与目录 "${pillar}" 不一致`);
    }
    const dateVal = unquote(fields.date);
    const updatedVal = unquote(fields.updated) || dateVal;
    if (dateVal && !/^\d{4}-\d{2}-\d{2}$/.test(dateVal)) {
      issues.push(`[DATE] ${file}: date="${dateVal}" 不符合 YYYY-MM-DD`);
    }
    if (fields.updated && !/^\d{4}-\d{2}-\d{2}$/.test(updatedVal)) {
      issues.push(`[DATE] ${file}: updated="${updatedVal}" 不符合 YYYY-MM-DD`);
    }
    if (fields.featured === 'true') featuredCount += 1;

    if (kws.length === 0) {
      issues.push(`[MISSING] ${file}: 缺少必填字段 keywords`);
    } else {
      if (kws.length < 2 || kws.length > 6) {
        issues.push(`[KEYWORDS-COUNT] ${file}: 当前 ${kws.length} 个关键词（建议 3-5 个）`);
      }
      for (const kw of kws) {
        const norm = kw.toLowerCase().replace(/[\s_-]+/g, '');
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
    if (/^#\s+/m.test(bodyNoCode)) {
      issues.push(`[H1] ${file}: 正文包含 # H1 标题（应从 ## 开始）`);
    }
    if (/!\[\s*\]\(/.test(bodyNoCode)) {
      issues.push(`[ALT] ${file}: 存在空 alt 图片，请补充有意义的图注`);
    }

    const imgRefs = [
      ...bodyNoCode.matchAll(/!\[[^\]]*\]\(([^)\s]+)/g),
      ...bodyNoCode.matchAll(/<img\b[^>]*\bsrc=["']([^"']+)["']/gi),
    ].map((x) => x[1]);

    const relImgs = [];
    for (const href of imgRefs) {
      if (/^(?:https?:|data:|blob:|\/\/|#)/i.test(href)) continue;
      const cleanHref = href.split(/[?#]/)[0];
      const resolved = toPosix(path.normalize(path.join(dir, cleanHref)));
      relImgs.push(resolved);
      if (!fs.existsSync(resolved)) {
        issues.push(`[BROKEN-IMG] ${file}: 引用图片不存在 -> ${href}`);
      } else if (IMAGE_EXTS.test(resolved)) {
        referencedAssets.add(resolved);
      }
    }

    zhCanonical.set(`${pillar}/${slug}`, {
      file,
      updatedVal,
      hasSubtitle: Boolean(fields.subtitle),
      kws,
      headings,
      fenceCount,
      relImgs,
    });
  }

  for (const f of enFiles) {
    const file = toPosix(path.join(dir, f));
    const slug = f.replace(/\.en\.md$/, '');
    const zh = zhCanonical.get(`${pillar}/${slug}`);
    if (!zh) {
      issues.push(`[ORPHAN-EN] ${file}: 缺少同目录中文规范源 ${pillar}/${slug}.md`);
      continue;
    }

    const raw = fs.readFileSync(file, 'utf8').replace(/\r\n/g, '\n');
    const m = raw.match(/^---\n([\s\S]*?)\n---\n?([\s\S]*)$/);
    if (!m) {
      issues.push(`[FRONTMATTER] ${file}: 缺少有效 YAML Frontmatter`);
      continue;
    }
    const [, fm, body] = m;
    const { fields, kws } = parseFrontmatterBlock(file, fm);

    for (const req of ['title', 'summary', 'sourceUpdated']) {
      if (!fields[req]) issues.push(`[EN-MISSING] ${file}: 缺少必填字段 ${req}`);
    }
    if (zh.hasSubtitle && !fields.subtitle) {
      issues.push(`[EN-MISSING] ${file}: 中文源包含 subtitle，英文版缺少对应 subtitle`);
    }
    const srcUpd = unquote(fields.sourceUpdated);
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
        const norm = kw.toLowerCase().replace(/[\s_-]+/g, '');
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

    const refSplitIdx = body.search(/^##\s+References(?:\s|$)/m);
    const bodyMain = refSplitIdx === -1 ? body : body.slice(0, refSplitIdx);
    const bodyRefs = refSplitIdx === -1 ? '' : body.slice(refSplitIdx);
    if (CJK_RE.test(fm) || CJK_RE.test(bodyMain)) {
      issues.push(`[EN-LEAKED-CJK] ${file}: 检测到正文/Frontmatter/代码残留中文字符，请核查`);
    } else if (CJK_RE.test(bodyRefs)) {
      warnings.push(`[EN-CJK-IN-REFS] ${file}: References 节包含中文字符（若为中文原始出处请确认有意保留）`);
    }

    checkSpecialFences(file, dir, body);

    const { bodyNoCode, headings, fenceCount } = parseBodyMetrics(body);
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
      ...bodyNoCode.matchAll(/<img\b[^>]*\bsrc=["']([^"']+)["']/gi),
    ].map((x) => x[1]);

    const relImgs = [];
    for (const href of imgRefs) {
      if (/^(?:https?:|data:|blob:|\/\/|#)/i.test(href)) continue;
      const cleanHref = href.split(/[?#]/)[0];
      const resolved = toPosix(path.normalize(path.join(dir, cleanHref)));
      relImgs.push(resolved);
      if (!fs.existsSync(resolved)) {
        issues.push(`[BROKEN-IMG] ${file}: 引用图片不存在 -> ${href}`);
      } else if (IMAGE_EXTS.test(resolved)) {
        referencedAssets.add(resolved);
      }
    }
    if (relImgs.join('|') !== zh.relImgs.join('|')) {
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
  console.log('PASS: 所有中英文文章 Frontmatter、双语对齐、关键词、配图、Mermaid 与交互式 HTML 均符合规范。');
} else {
  console.log(`FAIL: 发现 ${issues.length} 项阻断问题:`);
  for (const i of issues) console.log(` - ${i}`);
  process.exitCode = 1;
}
if (warnings.length > 0) {
  console.log(`[WARN] 发现 ${warnings.length} 项非阻断提醒:`);
  for (const w of warnings) console.log(` - ${w}`);
  if (strictWarnings) process.exitCode = 1;
}
if (visualReviewHints.length > 0) {
  console.log(
    `[INFO][VISUAL-COVERAGE] 检测到 ${visualReviewHints.length} 处架构/流程相关小节未含图解（仅作信息提示，不阻断存量文章；新增或修订文章请按 Step 2.1 强制核查补齐）。`,
  );
}
