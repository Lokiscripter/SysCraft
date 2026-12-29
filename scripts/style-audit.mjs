#!/usr/bin/env node
/**
 * SysCraft AI-Flavor & ASD-STE100 (Issue 9) Quantitative Auditor & Hard Gate.
 *
 * Zero-dependency Node ESM CLI (Windows / Linux / macOS compatible).
 * Single source of truth for:
 *   1. Four-dimension 0–100 AI-flavor & STE100 composite score (Struct / Cliche / STE100 / Term61)
 *   2. Hard blocking style gate (--strict) with frozen P3 ratchet exemptions (scripts/style-baseline.json)
 *   3. Shared SVG <text> promotional / metaphor label gate
 *   4. Rewrite fact-retention diff guard (--retention [--base HEAD])
 *
 * Usage:
 *   node scripts/style-audit.mjs                          # Full site scoreboard & diagnostic summary
 *   node scripts/style-audit.mjs --strict                 # Hard gate (all non-exempt + new articles + SVGs + P3 ratchet)
 *   node scripts/style-audit.mjs --strict --changed       # Strict gate on git-changed/untracked files (no P3 exemption)
 *   node scripts/style-audit.mjs --strict --file <path>   # Strict gate on a single article (supports standalone ZH draft)
 *   node scripts/style-audit.mjs --retention [--base REF] # Diff-based citation/URL/asset/frontmatter retention check
 *   node scripts/style-audit.mjs --strict --all           # Strict gate ignoring legacy P3 exemptions
 *   node scripts/style-audit.mjs --json                   # Machine-readable JSON report
 */
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import process from 'node:process';

const PILLARS = [
  'model-architecture',
  'pre-training',
  'post-training',
  'inference',
  'hardware-kernel',
  'craft-notes',
];

const rootDir = process.cwd();
const baselinePath = path.join(rootDir, 'scripts', 'style-baseline.json');

// ---------------------------------------------------------------------------
// Calibrated pattern sets (Single Source of Truth)
// ---------------------------------------------------------------------------
const ZH_TITLE_CLICHE_RE =
  /(全解|全景|深度拆解|体系拆解|拆解|剖析|破解|遇上|谱系|一文读懂|彻底讲透|终极|详解|演进与实践|从.{2,25}出发)/g;

const EN_TITLE_CLICHE_RE =
  /(\bPanorama\b|\bDissecting\b|\bExplained\b|\bDemystif\w*\b|\bWhen\s+[^:]{1,40}\s+Meets\b|\bMemory Ledger\b|\bCo-Design\b|\bDeep Dive\b|\bAnatomy\b)/gi;

const SUMMARY_CLICHE_RE =
  /(Grounded in[\s\S]*\bthis guide\b|\bunpacks\b|\bbreaks down\b|\bwalks through\b|本文系统梳理|本文深度拆解|本文全景)/gi;

const ZH_OPENING_FORMULA_RE =
  /(本文(?:先|按|只聚焦|综合|基于|对照|从|系统|沿)|下文(?:沿|按)|全篇按|与站内关联文章的分工)/g;

const ZH_CLICHE_HARD_RE =
  /(值得注意的是|换言之|本质上|核心在于|归根结底|总而言之|不难发现|显而易见|毋庸置疑|由此可见|简而言之|综上所述|一言以蔽之|毫无疑问|从某种意义上说|更深层次地看|尤为关键的是|更为关键的是|根本原因在于|不可忽视的是|需要特别区分的是|需要明确的是|账本|防线|红线|陷阱|暗礁|组合拳|撑爆|买单|灾难|底噪|白白|平白|抢先|重灾区|一刀切|彻底|极具代表性|无缝|优雅|生产级|第一性原理|天花板|赋能|抓手|硬伤|标配|范式转移|范式|里程碑|颠覆|降维打击|杀手锏|痛点|护城河|拉歪|击穿|兜底|托底|拉满|打通|吃透|商业闭环|形成闭环|构建闭环|演进分三代|决定效果上限|行业已统一|正成为主流|三条演进判断|全面工程化|贯通全链路|极致|革命性|黄金法则|银弹|隐形杀手|罪魁祸首|撞墙|工程墙|飞轮|跷跷板|脏活|陪跑|吃掉|催生|铺平|冲淡|收口|打底)/g;

const ZH_CONTRAST_RE =
  /(并不是.{2,30}而是|并非.{2,30}而是|不是.{2,25}而是|不再只是.{2,25}而是|不再是.{2,25}而是|与其说.{2,25}不如说|不仅.{2,30}[，,]?(?:更|还|也))/g;

const ZH_ANALYST_RE =
  /(202[4-6]\s*年.{0,14}(?:主流|业界|行业).{0,12}(?:收敛|统一|形成共识|成为标配|演进)|业界.{0,8}(?:收敛到|形成共识|普遍采用)|行业.{0,8}(?:已统一|正在统一|共识)|生态.{0,8}(?:已统一|正在收敛)|演进(?:分三代|判断|趋势|格局)|成为.{0,8}(?:标配|共识)|三条.{0,4}判断|分阶段落地清单)/g;

const ZH_NOMINAL_WEAK_RE =
  /(进行[\u4e00-\u9fff]{2,4}|实现了?[\u4e00-\u9fff]{1,6}(?:的)?(?:优化|提升|解耦|对齐|统一|隔离|加速|管理|计算|融合|控制|压缩)|完成了?[\u4e00-\u9fff]{1,5}(?:的)?(?:操作|处理|构建|转换)|呈现出|展现出|体现出|凸显了?|彰显了?|勾勒了?|折射出|标志着|奠定了|扮演着.{0,8}角色|发挥着.{0,8}作用|起到.{0,8}作用)/g;

const ZH_TERM61_RE =
  /(词元|令牌|反分词|重分词|离策略|同策略|在策略|核采样|连续批处理|分块预填充|分页\s*KV\s*缓存|键值缓存|批不变性|批大小|批次大小|随机失活|陈旧度|对数几率|均值分数漂移|RNG\s*种子|代理损失|停止梯度|提示词|正样本优势|负样本优势|组内优势|全零优势|步级折扣优势|终局奖励|总回报|算回报|细粒度基线|逐\s*token\s*优势|单步奖励|奖励函数|优势估计|优势数组|优势裁剪)/g;

const EN_CLICHE_HARD_RE =
  /\b(cleanly|crucial|crucially|literally|fundamentally|simply|quietly|transparently|silently|canonical|guardrails?|three-tier|always-on|subtle\s+\w+\s+catch|table\s+stakes|game-chang\w*|first-principles|demystif\w*|seamlessly|seamless|elegantly|elegant|effortlessly|holistic|paradigm|tapestry|landscape|delve|underscores?|highlights?|showcases?|notably|importantly|interestingly|essentially|ultimately|arguably|unsurprisingly|naturally|dramatically|drastically|remarkably|significantly|pivotal|paramount|cornerstone|linchpin|bedrock|backbone|panacea|silver\s+bullet|double-edged|ecosystem\s+has\s+settled|closing\s+the\s+\w+\s+gap|next\s+milestone|takeaways?|pitfalls?|redlines?|ledger|spectrum|first-class|battle-tested|production-grade|at\s+its\s+core|in\s+essence|in\s+other\s+words|that\s+said|moreover|furthermore|consequently|nevertheless|breaks\s+down|walks\s+through|unpacks)\b/gi;

const EN_CONTRAST_RE =
  /\b(not\s+(?:just|merely|only|simply)\s+[^.;]{3,60},?\s+but\s+(?:also\s+)?|rather\s+than\s+merely|far\s+more\s+than)\b/gi;

const SVG_CLICHE_RE =
  /(\bREDLINE\b|\bGUARDRAILS?\b|\bALWAYS-ON\b|\bCO-DESIGN(?:ED)?\b|\bROI\b|\bSPECTRUM\b|\bLEDGER\b|\bPARADIGM\b|\bTAKEAWAYS?\b|范式|陷阱|账本|防线|红线|暗礁|兜底|标配|收口)/i;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
function toPosix(p) {
  return p.replace(/\\/g, '/');
}

function relFromRoot(absOrRel) {
  const abs = path.isAbsolute(absOrRel) ? absOrRel : path.resolve(rootDir, absOrRel);
  return toPosix(path.relative(rootDir, abs));
}

function unquote(raw) {
  const s = (raw || '').trim();
  if ((s.startsWith('"') && s.endsWith('"')) || (s.startsWith("'") && s.endsWith("'"))) {
    return s.slice(1, -1).trim();
  }
  return s;
}

function matchAllStrings(text, regex) {
  const re = new RegExp(regex.source, regex.flags.includes('g') ? regex.flags : `${regex.flags}g`);
  const out = [];
  let m;
  while ((m = re.exec(text)) !== null) {
    out.push(m[0]);
    if (m[0].length === 0) re.lastIndex += 1;
  }
  return out;
}

function topFreq(items, limit = 4, lowercase = false) {
  const counts = new Map();
  for (const raw of items) {
    const key = lowercase ? raw.toLowerCase() : raw;
    counts.set(key, (counts.get(key) || 0) + 1);
  }
  return [...counts.entries()]
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
    .slice(0, limit)
    .map(([k]) => k);
}

function loadBaseline() {
  if (!fs.existsSync(baselinePath)) {
    throw new Error(`Missing baseline config: ${baselinePath}`);
  }
  return JSON.parse(fs.readFileSync(baselinePath, 'utf8'));
}

function parseDoc(rawText) {
  const raw = rawText.replace(/\r\n/g, '\n');
  const m = raw.match(/^---\n([\s\S]*?)\n---\n?([\s\S]*)$/);
  const fmText = m ? m[1] : '';
  const body = m ? m[2] : raw;

  const fields = {};
  const rawFields = {};
  let activeListKey = null;
  const listFields = {};

  for (const line of fmText.split('\n')) {
    const t = line.trim();
    if (!t || t.startsWith('#')) continue;
    if (activeListKey && t.startsWith('- ')) {
      listFields[activeListKey].push(unquote(t.slice(2)));
      continue;
    }
    activeListKey = null;
    const idx = t.indexOf(':');
    if (idx === -1) continue;
    const k = t.slice(0, idx).trim();
    const v = t.slice(idx + 1).trim();
    rawFields[k] = v;
    fields[k] = unquote(v);
    if (k === 'keywords' && !v) {
      listFields.keywords = [];
      activeListKey = 'keywords';
    }
  }

  let keywords = [];
  if (Array.isArray(listFields.keywords)) {
    keywords = listFields.keywords.filter(Boolean);
  } else if (rawFields.keywords) {
    const inner = rawFields.keywords.replace(/^\[|\]$/g, '');
    keywords = inner
      .split(/[,，]/)
      .map((s) => unquote(s))
      .filter(Boolean);
  }

  const lines = body.split('\n');
  const proseLines = [];
  const tableLines = [];
  const allNoCodeLines = [];
  let inFence = false;
  let inDisplayMath = false;
  let fenceChar = '';
  let fenceLen = 0;

  for (const line of lines) {
    if (!inFence) {
      const open = line.match(/^\s*(`{3,}|~{3,})/);
      if (open) {
        inFence = true;
        fenceChar = open[1][0];
        fenceLen = open[1].length;
        continue;
      }
      if (/^##\s+(?:参考文献|References)(?:\s|$)/.test(line)) {
        break;
      }
      if (inDisplayMath) {
        if (/\$\$/.test(line)) {
          inDisplayMath = false;
        }
        continue;
      }
      const trimmed = line.trim();
      if (trimmed.startsWith('$$')) {
        // Single-line $$...$$ vs opening of multiline $$ block
        const dollarPairs = (trimmed.match(/\$\$/g) || []).length;
        if (dollarPairs === 1) {
          inDisplayMath = true;
        }
        continue;
      }
      allNoCodeLines.push(line);
      if (trimmed.startsWith('|') && trimmed.endsWith('|')) {
        tableLines.push(line);
        continue;
      }
      if (/^\s*(?:!\[|<img|---|<\/?details|<\/?summary)/.test(line)) {
        continue;
      }
      proseLines.push(line);
    } else {
      const closeRe = new RegExp(`^\\s*${fenceChar}{${fenceLen},}\\s*$`);
      if (closeRe.test(line)) {
        inFence = false;
      }
    }
  }

  return {
    fmText,
    body,
    fields,
    rawFields,
    keywords,
    prose: proseLines.join('\n'),
    tables: tableLines.join('\n'),
    allNoCode: allNoCodeLines.join('\n'),
  };
}

function zhReadableLen(s) {
  const cleaned = s
    .replace(/\$[^$\n]+\$/g, ' MM ')
    .replace(/`[^`\n]+`/g, ' CC ');
  const cjk = (cleaned.match(/[\u4e00-\u9fff]/g) || []).length;
  const eng = (cleaned.match(/[A-Za-z0-9_.-]+/g) || []).length;
  return cjk + eng * 2;
}

function cleanProseBody(prose) {
  return prose
    .replace(/\$\$[\s\S]*?\$\$/g, ' [M] ')
    .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1')
    .split('\n')
    .filter((l) => !/^\s*#{2,6}\s+/.test(l))
    .join('\n');
}

function stripInlineCodeAndMath(text) {
  return text
    .replace(/\$\$[\s\S]*?\$\$/g, ' ')
    .replace(/\$[^$\n]+\$/g, ' ')
    .replace(/`[^`\n]+`/g, ' CODE ')
    .replace(/&(?:[a-zA-Z]+|#\d+|#x[0-9a-fA-F]+);/g, ' ');
}

// ---------------------------------------------------------------------------
// Core Article Analyzer (ZH + optional EN pair)
// ---------------------------------------------------------------------------
function analyzeArticle(zhRelPath, thresholds) {
  const zhAbs = path.join(rootDir, zhRelPath);
  const enRelPath = zhRelPath.replace(/\.md$/, '.en.md');
  const enAbs = path.join(rootDir, enRelPath);
  const hasEn = fs.existsSync(enAbs);

  const zDoc = parseDoc(fs.readFileSync(zhAbs, 'utf8'));
  const eDoc = hasEn ? parseDoc(fs.readFileSync(enAbs, 'utf8')) : null;

  // --- ZH metrics ---
  const zBodyNoH = cleanProseBody(zDoc.prose);
  const zProseNoCode = stripInlineCodeAndMath(zBodyNoH);
  const zhCjk = (zBodyNoH.match(/[\u4e00-\u9fff]/g) || []).length;
  const zhK = Math.max(zhCjk / 1000.0, 0.8);

  const zSents = [];
  for (const line of zBodyNoH.split('\n')) {
    const t = line.trim();
    if (!t || t.startsWith('>')) continue;
    const stripped = t.replace(/^(?:[-*]|\d+\.)\s+/, '');
    for (const part of stripped.split(/[。！？]/)) {
      const rl = zhReadableLen(part);
      if (rl >= 8) zSents.push(rl);
    }
  }
  const avgZRl = zSents.reduce((a, b) => a + b, 0) / Math.max(zSents.length, 1);
  const pctZGt55 = (100.0 * zSents.filter((x) => x > 55).length) / Math.max(zSents.length, 1);
  const pctZGt75 = (100.0 * zSents.filter((x) => x > 75).length) / Math.max(zSents.length, 1);

  const zListLines = zDoc.allNoCode.split('\n').filter((l) => /^\s*(?:[-*]|\d+\.)\s+/.test(l));
  const zBoldColon = zListLines.filter((l) => /^\s*(?:[-*]|\d+\.)\s+\*\*[^*]+\*\*[：:]/.test(l));
  const zBoldRatio = zListLines.length > 0 ? zBoldColon.length / zListLines.length : 0;
  const zStuffedBullets = zListLines.filter((l) => {
    const noMath = l.replace(/\$[^$\n]+\$/g, ' M ');
    return zhReadableLen(noMath) > thresholds.zhBulletMaxUnits || (noMath.match(/；/g) || []).length >= 2;
  });

  const zSemis = (zProseNoCode.match(/；/g) || []).length;
  const zTableSemis = (stripInlineCodeAndMath(zDoc.tables).match(/；/g) || []).length;
  const zSemisPerK = zSemis / zhK;
  const zParensPerK = (zProseNoCode.match(/（/g) || []).length / zhK;

  const zTitleHits = matchAllStrings(`${zDoc.fields.title || ''} ${zDoc.fields.subtitle || ''}`, ZH_TITLE_CLICHE_RE);
  const zSummaryHits = matchAllStrings(zDoc.fields.summary || '', SUMMARY_CLICHE_RE);
  const zOpenHits = matchAllStrings(zDoc.allNoCode.split('\n').slice(0, 25).join('\n'), ZH_OPENING_FORMULA_RE);
  const zClicheHits = matchAllStrings(zProseNoCode, ZH_CLICHE_HARD_RE);
  const zContrastHits = matchAllStrings(zProseNoCode, ZH_CONTRAST_RE);
  const zAnalystHits = matchAllStrings(zDoc.allNoCode, ZH_ANALYST_RE);
  const zNominalHits = matchAllStrings(zProseNoCode, ZH_NOMINAL_WEAK_RE);
  const zTerm61Hits = matchAllStrings(zDoc.allNoCode, ZH_TERM61_RE);

  // --- EN metrics ---
  let eBoldRatio = 0;
  let eListCount = 0;
  let eBoldCount = 0;
  let eStuffedCount = 0;
  let eSemis = 0;
  let eTableSemis = 0;
  let eGt25Pct = 0;
  let eAvgWords = 0;
  let eSentCount = 0;
  let eOver25Count = 0;
  let eTitleHits = [];
  let eSummaryHits = [];
  let eClicheHits = [];
  let eContrastHits = [];
  let eK = 1.0;

  if (eDoc) {
    const eBodyNoH = cleanProseBody(eDoc.prose);
    const eProseNoCode = stripInlineCodeAndMath(eBodyNoH);
    const eWords = (eProseNoCode.match(/[A-Za-z0-9_'-]+/g) || []).length;
    eK = Math.max(eWords / 1000.0, 0.8);

    const eListLines = eDoc.allNoCode.split('\n').filter((l) => /^\s*(?:[-*]|\d+\.)\s+/.test(l));
    const eBoldColon = eListLines.filter((l) => /^\s*(?:[-*]|\d+\.)\s+\*\*[^*]+\*\*[：:]/.test(l));
    eListCount = eListLines.length;
    eBoldCount = eBoldColon.length;
    eBoldRatio = eListCount > 0 ? eBoldCount / eListCount : 0;

    eStuffedCount = eListLines.filter((l) => {
      const noMath = l.replace(/\$[^$\n]+\$/g, ' M ');
      return (noMath.match(/;/g) || []).length >= 2 || noMath.length > thresholds.enBulletMaxChars;
    }).length;

    eSemis = (eProseNoCode.match(/;/g) || []).length;
    eTableSemis = (stripInlineCodeAndMath(eDoc.tables).match(/;/g) || []).length;

    const eSents = [];
    for (const line of eProseNoCode.split('\n')) {
      const t = line.trim();
      if (!t || t.startsWith('>')) continue;
      const stripped = t.replace(/^(?:[-*]|\d+\.)\s+/, '');
      for (const s of stripped.split(/(?<=[.!?])\s+/)) {
        const wc = (s.match(/[A-Za-z0-9_'-]+/g) || []).length;
        if (wc >= 5) eSents.push(wc);
      }
    }
    eSentCount = eSents.length;
    eOver25Count = eSents.filter((w) => w > 25).length;
    eGt25Pct = (100.0 * eOver25Count) / Math.max(eSentCount, 1);
    eAvgWords = eSents.reduce((a, b) => a + b, 0) / Math.max(eSentCount, 1);

    eTitleHits = matchAllStrings(`${eDoc.fields.title || ''} ${eDoc.fields.subtitle || ''}`, EN_TITLE_CLICHE_RE);
    eSummaryHits = matchAllStrings(eDoc.fields.summary || '', SUMMARY_CLICHE_RE);
    eClicheHits = matchAllStrings(eProseNoCode, EN_CLICHE_HARD_RE);
    eContrastHits = matchAllStrings(eProseNoCode, EN_CONTRAST_RE);
  }

  // --- 4-Dimension Composite AI-Flavor Score (0–100 scale) ---
  const maxBoldPct = Math.max(zBoldRatio, eBoldRatio) * 100.0;
  const maxListLen = Math.max(zListLines.length, eListCount);
  const maxStuffed = Math.max(zStuffedBullets.length, eStuffedCount);

  const sStruct =
    Math.min((maxBoldPct / 100.0) * 14.0, 14.0) * (maxListLen >= 12 ? 1.0 : 0.55) +
    Math.min((maxStuffed / zhK) * 3.0, 12.0) +
    Math.min(zOpenHits.length * 1.5, 3.0) +
    Math.min((zAnalystHits.length / zhK) * 4.0, 8.0);

  const sCliche =
    Math.min((zTitleHits.length + eTitleHits.length + zSummaryHits.length + eSummaryHits.length) * 3.0, 9.0) +
    Math.min((zClicheHits.length / zhK) * 3.5, 14.0) +
    Math.min((zContrastHits.length / zhK) * 2.5, 6.0) +
    (hasEn ? Math.min(((eClicheHits.length + eContrastHits.length) / eK) * 2.5, 10.0) : 0);

  const sSte =
    Math.min(Math.max(pctZGt55 - 20.0, 0) * 0.25, 10.0) +
    Math.min(pctZGt75 * 0.35, 8.0) +
    Math.min(zSemisPerK * 0.8 + (hasEn ? Math.min(eSemis * 0.35, 3.0) : 0), 6.0) +
    Math.min((zTableSemis + eTableSemis) * 0.15, 2.0) +
    Math.min((zNominalHits.length / zhK) * 1.5, 4.0) +
    (hasEn ? Math.min(Math.max(eGt25Pct - 20.0, 0) * 0.25, 8.0) : 0);

  const sTerm = Math.min((zTerm61Hits.length / zhK) * 3.5, 7.0);
  const total = Number((sStruct + sCliche + sSte + sTerm).toFixed(1));

  // --- Hard Rule Violations & Warnings ---
  const violations = [];
  const warnings = [];

  if (zTitleHits.length > thresholds.maxTitleCliches) {
    violations.push(`[TITLE-ZH] ${zhRelPath}: title/subtitle 命中 AI 模板词 (${topFreq(zTitleHits).join('/')})`);
  }
  if (zSummaryHits.length > thresholds.maxSummaryCliches) {
    violations.push(`[SUMMARY-ZH] ${zhRelPath}: summary 命中模板套话 (${topFreq(zSummaryHits).join('/')})`);
  }
  if (zListLines.length >= thresholds.minListItemsForBoldRatio && zBoldRatio > thresholds.maxBoldColonRatio) {
    violations.push(
      `[BOLD-COLON-ZH] ${zhRelPath}: 正文加粗冒号列表占比 ${(zBoldRatio * 100).toFixed(1)}% (${zBoldColon.length}/${zListLines.length}) > ${(thresholds.maxBoldColonRatio * 100).toFixed(0)}%`,
    );
  }
  if (zStuffedBullets.length > thresholds.maxStuffedBullets) {
    violations.push(
      `[STUFFED-ZH] ${zhRelPath}: 存在 ${zStuffedBullets.length} 条超载综述子弹（上限 ${thresholds.maxStuffedBullets}），请按保量拆句改为 #### 子节`,
    );
  }
  if (zSemisPerK > thresholds.maxZhSemicolonsPer1k) {
    violations.push(
      `[STE-8.1-ZH] ${zhRelPath}: 正文中文分号 ${zSemis} 处 (${zSemisPerK.toFixed(1)}/千字 > ${thresholds.maxZhSemicolonsPer1k})`,
    );
  }
  if (zClicheHits.length > thresholds.maxZhCliches) {
    violations.push(
      `[CLICHE-ZH] ${zhRelPath}: 命中 ${zClicheHits.length} 处中文套话/隐喻/研报词 (${topFreq(zClicheHits).join('/')})`,
    );
  }
  if (zTerm61Hits.length > thresholds.maxTerm61Hits) {
    violations.push(
      `[TERM-6.1] ${zhRelPath}: 残留 ${zTerm61Hits.length} 处 §6.1 生硬直译术语 (${topFreq(zTerm61Hits).join('/')})`,
    );
  }
  if (zParensPerK > thresholds.warnZhParensPer1k) {
    warnings.push(`[PARENS-ZH] ${zhRelPath}: 中文括号夹注密度 ${zParensPerK.toFixed(1)}/千字 (建议 < ${thresholds.warnZhParensPer1k})`);
  }

  if (hasEn) {
    if (eTitleHits.length > thresholds.maxTitleCliches) {
      violations.push(`[TITLE-EN] ${enRelPath}: title/subtitle hits AI cliché (${topFreq(eTitleHits, 4, true).join('/')})`);
    }
    if (eSummaryHits.length > thresholds.maxSummaryCliches) {
      violations.push(`[SUMMARY-EN] ${enRelPath}: summary hits template phrasing (${topFreq(eSummaryHits, 4, true).join('/')})`);
    }
    if (eListCount >= thresholds.minListItemsForBoldRatio && eBoldRatio > thresholds.maxBoldColonRatio) {
      violations.push(
        `[BOLD-COLON-EN] ${enRelPath}: bold-colon ratio ${(eBoldRatio * 100).toFixed(1)}% (${eBoldCount}/${eListCount}) > ${(thresholds.maxBoldColonRatio * 100).toFixed(0)}%`,
      );
    }
    if (eStuffedCount > thresholds.maxStuffedBullets) {
      violations.push(
        `[STUFFED-EN] ${enRelPath}: ${eStuffedCount} overloaded survey bullets (limit ${thresholds.maxStuffedBullets})`,
      );
    }
    if (eSemis > thresholds.maxEnSemicolons) {
      violations.push(
        `[STE-8.1-EN] ${enRelPath}: ${eSemis} semicolons in prose (limit ${thresholds.maxEnSemicolons})`,
      );
    }
    if (eSentCount >= thresholds.minEnSentencesForRatio && eGt25Pct > thresholds.maxEnOver25Pct) {
      violations.push(
        `[STE-6-EN] ${enRelPath}: sentences >25w = ${eGt25Pct.toFixed(1)}% (${eOver25Count}/${eSentCount}) > ${thresholds.maxEnOver25Pct}%`,
      );
    }
    if (eClicheHits.length > thresholds.maxEnCliches) {
      violations.push(
        `[CLICHE-EN] ${enRelPath}: ${eClicheHits.length} EN AI adverbs/clichés (${topFreq(eClicheHits, 4, true).join('/')})`,
      );
    }
  }

  if (total > thresholds.maxTotalScore) {
    violations.push(
      `[SCORE-CAP] ${zhRelPath}: 综合 AI 味评分 ${total.toFixed(1)} 超过硬上限 ${thresholds.maxTotalScore.toFixed(1)} (Struct=${sStruct.toFixed(1)}, Cliche=${sCliche.toFixed(1)}, STE=${sSte.toFixed(1)}, Term61=${sTerm.toFixed(1)})`,
    );
  } else if (total > thresholds.warnTotalScore) {
    warnings.push(
      `[SCORE-WARN] ${zhRelPath}: 综合 AI 味评分 ${total.toFixed(1)} 进入提醒区间 (${thresholds.warnTotalScore.toFixed(1)}–${thresholds.maxTotalScore.toFixed(1)})`,
    );
  }

  return {
    rel: zhRelPath,
    enRel: hasEn ? enRelPath : null,
    title: zDoc.fields.title || '',
    total,
    subscores: {
      struct: Number(sStruct.toFixed(1)),
      cliche: Number(sCliche.toFixed(1)),
      ste: Number(sSte.toFixed(1)),
      term: Number(sTerm.toFixed(1)),
    },
    metrics: {
      zhCjk,
      zhBoldRatio: Number((zBoldRatio * 100).toFixed(1)),
      zhBoldFrac: `${zBoldColon.length}/${zListLines.length}`,
      enBoldRatio: Number((eBoldRatio * 100).toFixed(1)),
      zhStuffed: zStuffedBullets.length,
      enStuffed: eStuffedCount,
      zhSemis: zSemis,
      zhSemisPerK: Number(zSemisPerK.toFixed(1)),
      enSemis: eSemis,
      tableSemis: zTableSemis + eTableSemis,
      zhAvgRl: Number(avgZRl.toFixed(1)),
      zhGt55Pct: Number(pctZGt55.toFixed(1)),
      enAvgWords: Number(eAvgWords.toFixed(1)),
      enGt25Pct: Number(eGt25Pct.toFixed(1)),
      zhParensPerK: Number(zParensPerK.toFixed(1)),
      zhCliches: zClicheHits.length,
      zhClicheTop: topFreq(zClicheHits),
      enCliches: eClicheHits.length,
      enClicheTop: topFreq(eClicheHits, 4, true),
      term61: zTerm61Hits.length,
      term61Top: topFreq(zTerm61Hits),
      openFormula: zOpenHits.length,
      analyst: zAnalystHits.length,
    },
    violations,
    warnings,
  };
}

// ---------------------------------------------------------------------------
// SVG Label Audit
// ---------------------------------------------------------------------------
function auditSvgs(svgPaths) {
  const hits = [];
  for (const rel of svgPaths) {
    const abs = path.join(rootDir, rel);
    if (!fs.existsSync(abs)) continue;
    const raw = fs.readFileSync(abs, 'utf8');
    const texts = [...raw.matchAll(/<text[^>]*>([\s\S]*?)<\/text>/g)]
      .map((m) => m[1].replace(/<[^>]+>/g, ' '))
      .join(' ');
    const hit = texts.match(SVG_CLICHE_RE);
    if (hit) {
      hits.push({
        file: rel,
        match: hit[0],
        message: `[SVG-CLICHE] ${rel}: 图内 <text> 命中宣传/隐喻标签 "${hit[0]}"`,
      });
    }
  }
  return hits;
}

// ---------------------------------------------------------------------------
// Diff-Based Fact-Retention Guard (--retention)
// ---------------------------------------------------------------------------
function extractRetentionFacts(rawText) {
  const doc = parseDoc(rawText);
  const body = doc.body;
  const arxivs = new Set(body.match(/\b\d{4}\.\d{4,5}(?:v\d+)?\b/g) || []);
  const urls = new Set(
    (body.match(/https?:\/\/[^\s)\]>'"]+/g) || []).map((u) => u.replace(/[.,;:]+$/, '')),
  );
  const assets = [...body.matchAll(/\.\/assets\/[A-Za-z0-9._/-]+/g)].map((m) => m[0]);
  const internalSlugs = new Set(
    [...body.matchAll(/(?:#)?\/post\/([a-z0-9-]+)/g)].map((m) => m[1]),
  );
  const legacyLinks = body.match(/#\/post\/[a-z0-9-]+/g) || [];
  const fenceLines = body.match(/^\s*(?:`{3,}|~{3,})/gm) || [];
  const fencePairs = Math.floor(fenceLines.length / 2);
  const displayMath = body.match(/\$\$[\s\S]*?\$\$/g) || [];
  const fmMultiline = [];
  const fmEscapedQuote = [];
  for (const line of doc.fmText.split('\n')) {
    const t = line.trim();
    const idx = t.indexOf(':');
    if (idx === -1) continue;
    const v = t.slice(idx + 1).trim();
    if (/^[|>][+-]?$/.test(v)) fmMultiline.push(t);
    if (/\\"/.test(v)) fmEscapedQuote.push(t);
  }
  return {
    fields: doc.rawFields,
    arxivs,
    urls,
    assets,
    internalSlugs,
    legacyLinks,
    fencePairs,
    displayMathCount: displayMath.length,
    fmMultiline,
    fmEscapedQuote,
  };
}

function runRetentionCheck(targetMdFiles, baseRef) {
  const errors = [];
  const checked = [];
  const skippedNew = [];

  for (const rel of targetMdFiles) {
    let oldContent = null;
    try {
      oldContent = execFileSync('git', ['show', `${baseRef}:${rel}`], {
        cwd: rootDir,
        encoding: 'utf8',
        stdio: ['ignore', 'pipe', 'ignore'],
      });
    } catch {
      skippedNew.push(rel);
      continue;
    }

    const abs = path.join(rootDir, rel);
    if (!fs.existsSync(abs)) continue;
    const newContent = fs.readFileSync(abs, 'utf8');
    const oldF = extractRetentionFacts(oldContent);
    const newF = extractRetentionFacts(newContent);
    checked.push(rel);

    if (newF.fmMultiline.length > 0) {
      errors.push(`[RETENTION-YAML] ${rel}: 出现多行 YAML 折叠块`);
    }
    if (newF.fmEscapedQuote.length > 0) {
      errors.push(`[RETENTION-YAML] ${rel}: 出现转义双引号 \\"`);
    }
    for (const key of ['date', 'category', 'keywords', 'featured', 'original', 'originalNote']) {
      if (oldF.fields[key] !== undefined && newF.fields[key] !== oldF.fields[key]) {
        errors.push(`[RETENTION-FM] ${rel}: 不可变字段 "${key}" 被修改 (${oldF.fields[key]} -> ${newF.fields[key]})`);
      }
    }
    const missingArxiv = [...oldF.arxivs].filter((x) => !newF.arxivs.has(x));
    if (missingArxiv.length > 0) {
      errors.push(`[RETENTION-ARXIV] ${rel}: 丢失 arXiv 引用: ${missingArxiv.join(', ')}`);
    }
    const missingUrls = [...oldF.urls].filter((x) => !newF.urls.has(x));
    if (missingUrls.length > 0) {
      errors.push(`[RETENTION-URL] ${rel}: 丢失外部 URL: ${missingUrls.slice(0, 3).join(', ')}`);
    }
    if (oldF.assets.join('|') !== newF.assets.join('|')) {
      errors.push(`[RETENTION-ASSETS] ${rel}: ./assets/ 引用序列发生变化`);
    }
    const missingSlugs = [...oldF.internalSlugs].filter((x) => !newF.internalSlugs.has(x));
    if (missingSlugs.length > 0) {
      errors.push(`[RETENTION-LINK] ${rel}: 丢失站内链接 /post/: ${missingSlugs.join(', ')}`);
    }
    if (newF.legacyLinks.length > 0) {
      errors.push(`[RETENTION-LEGACY-LINK] ${rel}: 残留旧 #/post/ 链接: ${newF.legacyLinks.join(', ')}`);
    }
    if (newF.fencePairs < oldF.fencePairs) {
      errors.push(`[RETENTION-CODE] ${rel}: 代码块数量减少 (${oldF.fencePairs} -> ${newF.fencePairs})`);
    }
    if (newF.displayMathCount < oldF.displayMathCount) {
      errors.push(`[RETENTION-MATH] ${rel}: 块级公式数量减少 (${oldF.displayMathCount} -> ${newF.displayMathCount})`);
    }
  }

  return { checked, skippedNew, errors };
}

// ---------------------------------------------------------------------------
// File Discovery Helpers
// ---------------------------------------------------------------------------
function discoverAllArticles() {
  const articles = [];
  const svgs = [];
  for (const pillar of PILLARS) {
    const dir = path.join(rootDir, 'content', pillar);
    if (!fs.existsSync(dir)) continue;
    for (const name of fs.readdirSync(dir).sort()) {
      if (name.endsWith('.md') && !name.endsWith('.en.md')) {
        articles.push(`content/${pillar}/${name}`);
      }
    }
    const assetsDir = path.join(dir, 'assets');
    if (fs.existsSync(assetsDir)) {
      for (const name of fs.readdirSync(assetsDir).sort()) {
        if (name.toLowerCase().endsWith('.svg')) {
          svgs.push(`content/${pillar}/assets/${name}`);
        }
      }
    }
  }
  return { articles, svgs };
}

function discoverGitChangedFiles(baseRef) {
  const set = new Set();
  const runGit = (gitArgs) => {
    try {
      const out = execFileSync('git', gitArgs, { cwd: rootDir, encoding: 'utf8' });
      for (const line of out.split('\n')) {
        const p = line.trim();
        if (p) set.add(toPosix(p));
      }
    } catch {
      // Ignore if ref does not exist
    }
  };
  runGit(['diff', '--name-only', '--diff-filter=ACMR', baseRef]);
  runGit(['diff', '--name-only', '--cached', '--diff-filter=ACMR']);
  runGit(['ls-files', '--others', '--exclude-standard']);

  const articleSet = new Set();
  const mdSet = new Set();
  const svgSet = new Set();
  for (const rel of set) {
    if (!rel.startsWith('content/')) continue;
    if (rel.endsWith('.en.md')) {
      mdSet.add(rel);
      const zh = rel.replace(/\.en\.md$/, '.md');
      if (fs.existsSync(path.join(rootDir, zh))) articleSet.add(zh);
    } else if (rel.endsWith('.md')) {
      mdSet.add(rel);
      if (fs.existsSync(path.join(rootDir, rel))) articleSet.add(rel);
    } else if (rel.toLowerCase().endsWith('.svg')) {
      if (fs.existsSync(path.join(rootDir, rel))) svgSet.add(rel);
    }
  }
  return {
    articles: [...articleSet].sort(),
    mdFiles: [...mdSet].sort(),
    svgs: [...svgSet].sort(),
  };
}

// ---------------------------------------------------------------------------
// CLI Entrypoint
// ---------------------------------------------------------------------------
function parseCliArgs(argv) {
  const opts = {
    strict: false,
    changed: false,
    all: false,
    json: false,
    retention: false,
    verbose: false,
    base: 'HEAD',
    files: [],
  };
  for (let i = 0; i < argv.length; i += 1) {
    const a = argv[i];
    if (a === '--strict') opts.strict = true;
    else if (a === '--changed') opts.changed = true;
    else if (a === '--all') opts.all = true;
    else if (a === '--json') opts.json = true;
    else if (a === '--retention') opts.retention = true;
    else if (a === '--verbose' || a === '-v') opts.verbose = true;
    else if (a === '--base' && argv[i + 1]) {
      opts.base = argv[i + 1];
      i += 1;
    } else if (a === '--file' && argv[i + 1]) {
      opts.files.push(relFromRoot(argv[i + 1]));
      i += 1;
    } else if (!a.startsWith('-')) {
      opts.files.push(relFromRoot(a));
    }
  }
  return opts;
}

function main() {
  const opts = parseCliArgs(process.argv.slice(2));
  const baseline = loadBaseline();
  const thresholds = baseline.thresholds;
  const legacyExempt = baseline.legacyExempt || {};

  let targetArticles = [];
  let targetSvgs = [];
  let retentionMdFiles = [];
  const enforceNoExempt = opts.all || opts.changed || opts.files.length > 0;

  if (opts.files.length > 0) {
    const aSet = new Set();
    const sSet = new Set();
    const mSet = new Set();
    for (const rel of opts.files) {
      if (rel.endsWith('.en.md')) {
        mSet.add(rel);
        const zh = rel.replace(/\.en\.md$/, '.md');
        if (fs.existsSync(path.join(rootDir, zh))) aSet.add(zh);
      } else if (rel.endsWith('.md')) {
        mSet.add(rel);
        if (fs.existsSync(path.join(rootDir, rel))) {
          aSet.add(rel);
          const en = rel.replace(/\.md$/, '.en.md');
          if (fs.existsSync(path.join(rootDir, en))) mSet.add(en);
        }
      } else if (rel.toLowerCase().endsWith('.svg')) {
        sSet.add(rel);
      }
    }
    for (const rel of aSet) {
      const dirRel = toPosix(path.dirname(rel));
      const raw = fs.readFileSync(path.join(rootDir, rel), 'utf8');
      for (const m of raw.matchAll(/\.\/assets\/([A-Za-z0-9._/-]+\.svg)/gi)) {
        const svgRel = `${dirRel}/assets/${m[1]}`;
        if (fs.existsSync(path.join(rootDir, svgRel))) sSet.add(svgRel);
      }
    }
    targetArticles = [...aSet].sort();
    targetSvgs = [...sSet].sort();
    retentionMdFiles = [...mSet].sort();
  } else if (opts.changed) {
    const changed = discoverGitChangedFiles(opts.base);
    targetArticles = changed.articles;
    targetSvgs = changed.svgs;
    retentionMdFiles = changed.mdFiles;
  } else {
    const all = discoverAllArticles();
    targetArticles = all.articles;
    targetSvgs = all.svgs;
    if (opts.retention) {
      retentionMdFiles = discoverGitChangedFiles(opts.base).mdFiles;
    }
  }

  const results = targetArticles.map((rel) => {
    const r = analyzeArticle(rel, thresholds);
    const exemptInfo = !enforceNoExempt ? legacyExempt[rel] || null : null;
    let status = 'PASS';
    let blockingViolations = [];

    if (exemptInfo) {
      if (r.total > exemptInfo.frozenMaxScore) {
        status = 'FAIL';
        blockingViolations = [
          `[RATCHET-REGRESSION] ${rel}: 冻结基线文章评分回退 (${r.total.toFixed(1)} > 上限 ${exemptInfo.frozenMaxScore.toFixed(1)})`,
        ];
      } else {
        status = 'FROZEN-P3';
      }
    } else if (r.violations.length > 0) {
      status = 'FAIL';
      blockingViolations = r.violations;
    } else if (r.warnings.length > 0) {
      status = 'WARN';
    }
    return { ...r, status, exempt: Boolean(exemptInfo), frozenMaxScore: exemptInfo?.frozenMaxScore ?? null, blockingViolations };
  });

  results.sort((a, b) => b.total - a.total || a.rel.localeCompare(b.rel));
  const svgHits = auditSvgs(targetSvgs);
  const retentionReport = opts.retention ? runRetentionCheck(retentionMdFiles, opts.base) : null;

  const totalBlocking =
    results.reduce((acc, r) => acc + r.blockingViolations.length, 0) +
    svgHits.length +
    (retentionReport ? retentionReport.errors.length : 0);

  if (opts.json) {
    console.log(
      JSON.stringify(
        {
          mode: { strict: opts.strict, changed: opts.changed, all: opts.all, retention: opts.retention },
          thresholds,
          summary: {
            articlesAudited: results.length,
            passed: results.filter((r) => r.status === 'PASS' || r.status === 'WARN').length,
            frozenLegacy: results.filter((r) => r.status === 'FROZEN-P3').length,
            failed: results.filter((r) => r.status === 'FAIL').length,
            svgsAudited: targetSvgs.length,
            svgViolations: svgHits.length,
            blockingCount: totalBlocking,
          },
          articles: results,
          svgHits,
          retention: retentionReport,
        },
        null,
        2,
      ),
    );
    if ((opts.strict || opts.retention) && totalBlocking > 0) process.exitCode = 1;
    return;
  }

  // Human-readable CLI table
  if (results.length === 0 && targetSvgs.length === 0) {
    console.log('PASS: 无待检查的 content/ 文章或 SVG 变更。');
    return;
  }

  if (results.length > 0) {
    console.log(
      'Status    | Score | Str  Cli  STE  T61 | Bold%  Stf | Semi/k E>25% | ZH/EN Cli | File',
    );
    console.log('-'.repeat(118));
    for (const r of results) {
      const m = r.metrics;
      const s = r.subscores;
      const boldStr = `${Math.max(m.zhBoldRatio, m.enBoldRatio).toFixed(1).padStart(5)}%`;
      const stfStr = `${Math.max(m.zhStuffed, m.enStuffed)}`.padStart(3);
      const semiStr = m.zhSemisPerK.toFixed(1).padStart(6);
      const e25Str = r.enRel ? `${m.enGt25Pct.toFixed(1).padStart(4)}%` : '  n/a';
      const cliStr = `${String(m.zhCliches).padStart(2)}/${String(m.enCliches).padEnd(2)}`;
      console.log(
        `${r.status.padEnd(9)} | ${r.total.toFixed(1).padStart(5)} | ${s.struct.toFixed(1).padStart(4)} ${s.cliche.toFixed(1).padStart(4)} ${s.ste.toFixed(1).padStart(4)} ${s.term.toFixed(1).padStart(4)} | ${boldStr} ${stfStr} | ${semiStr} ${e25Str} |   ${cliStr}   | ${r.rel}`,
      );
    }
  }

  const passedCount = results.filter((r) => r.status === 'PASS' || r.status === 'WARN').length;
  const frozenCount = results.filter((r) => r.status === 'FROZEN-P3').length;
  const failedArticles = results.filter((r) => r.status === 'FAIL');

  console.log('');
  console.log(
    `Summary: ${results.length} article(s) audited (${passedCount} pass, ${frozenCount} frozen P3 ratchet, ${failedArticles.length} fail) | ${targetSvgs.length} SVG(s) audited (${svgHits.length} label hit(s))`,
  );

  if (opts.verbose || opts.files.length > 0 || opts.changed) {
    const warned = results.filter((r) => r.warnings.length > 0 && !r.exempt);
    if (warned.length > 0) {
      console.log('\nAdvisory Warnings (non-blocking):');
      for (const r of warned) {
        for (const w of r.warnings) console.log(`  - ${w}`);
      }
    }
    if (opts.files.length > 0) {
      for (const r of results) {
        const m = r.metrics;
        console.log(
          `\nDetails [${r.rel}]: ZH avg=${m.zhAvgRl}u (>55u: ${m.zhGt55Pct}%, parens=${m.zhParensPerK}/k, tableSemis=${m.tableSemis})` +
            (r.enRel ? ` | EN avg=${m.enAvgWords}w (>25w: ${m.enGt25Pct}%)` : ' | EN: (standalone ZH draft)'),
        );
      }
    }
  }

  if (failedArticles.length > 0) {
    console.log('\nBlocking Style / ASD-STE100 Violations:');
    for (const r of failedArticles) {
      for (const v of r.blockingViolations) console.log(`  - ${v}`);
    }
  }
  if (svgHits.length > 0) {
    console.log('\nBlocking SVG Label Violations:');
    for (const h of svgHits) console.log(`  - ${h.message}`);
  }
  if (retentionReport) {
    console.log(
      `\nRetention Check (vs ${opts.base}): ${retentionReport.checked.length} tracked file(s) checked, ${retentionReport.skippedNew.length} new file(s) skipped, ${retentionReport.errors.length} error(s)`,
    );
    for (const e of retentionReport.errors) console.log(`  - ${e}`);
  }

  if ((opts.strict || opts.retention) && totalBlocking > 0) {
    process.exitCode = 1;
  } else if (opts.strict) {
    console.log('\nPASS: 所有受检文章与共享 SVG 均通过 AI 味评分与 ASD-STE100 硬门槛。');
  }
}

main();
