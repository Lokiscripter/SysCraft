#!/usr/bin/env node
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

const CJK_RE = /[\u4e00-\u9fff]/;
const EN_MD_RE = /\.en\.md$/i;
const DATE_RE = /^\d{4}-\d{2}-\d{2}$/;

const args = new Set(process.argv.slice(2));
const STRICT = args.has('--strict');
const ALLOW_MISSING = args.has('--allow-missing');
const JSON_OUTPUT = args.has('--json');

const rootDir = process.cwd();
const contentDir = path.join(rootDir, 'content');
const glossaryPath = path.join(rootDir, 'scripts', 'i18n-glossary.json');

function toPosix(p) {
  return p.replace(/\\/g, '/');
}

function unquote(raw) {
  const s = raw.trim();
  if ((s.startsWith('"') && s.endsWith('"')) || (s.startsWith("'") && s.endsWith("'"))) {
    return s.slice(1, -1).trim();
  }
  return s;
}

function parseKeywordList(raw) {
  const trimmed = raw.trim();
  const inner =
    trimmed.startsWith('[') && trimmed.endsWith(']') ? trimmed.slice(1, -1) : trimmed;
  if (!inner.trim()) return [];
  return inner
    .split(/[,，]/)
    .map((item) => unquote(item))
    .filter(Boolean);
}

function parseFrontmatterWithChecks(raw) {
  const normalized = raw.replace(/\r\n/g, '\n');
  const match = normalized.match(/^---\n([\s\S]*?)\n---\n?([\s\S]*)$/);
  if (!match) {
    return { valid: false, data: {}, body: normalized.trim(), fmErrors: ['missing valid YAML frontmatter'], fmLineCount: 0 };
  }

  const yamlBlock = match[1];
  const body = match[2].trim();
  const fmLineCount = yamlBlock.split('\n').length + 2;
  const data = {};
  const fmErrors = [];
  let activeListKey = null;

  for (const line of yamlBlock.split('\n')) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith('#')) continue;

    if (activeListKey && trimmed.startsWith('- ')) {
      const item = unquote(trimmed.slice(2));
      if (item) data[activeListKey].push(item);
      continue;
    }

    activeListKey = null;
    const colonIdx = trimmed.indexOf(':');
    if (colonIdx === -1) continue;

    const key = trimmed.slice(0, colonIdx).trim();
    const rawVal = trimmed.slice(colonIdx + 1).trim();

    if (/^[|>][+-]?$/.test(rawVal)) {
      fmErrors.push(`field "${key}" uses unsupported multiline YAML block syntax (${rawVal})`);
    }
    if (/\\"/.test(rawVal)) {
      fmErrors.push(`field "${key}" contains escaped \\" quotes (unsupported by single-line parser)`);
    }

    if (key === 'keywords' || key === 'tags') {
      if (!rawVal) {
        data[key] = [];
        activeListKey = key;
      } else {
        data[key] = parseKeywordList(rawVal);
      }
      continue;
    }

    const val = unquote(rawVal);
    if (val === 'true') data[key] = true;
    else if (val === 'false') data[key] = false;
    else data[key] = val;
  }

  return { valid: true, data, body, fmErrors, fmLineCount };
}

function analyzeBodyStructure(body) {
  const lines = body.split('\n');
  const headings = [];
  const fences = { code: 0, mermaid: 0, interactive: 0 };
  const interactivePaths = [];
  const nonCodeLines = [];

  let inFence = false;
  let fenceChar = '';
  let fenceLen = 0;
  let fenceKind = '';
  let currentInteractiveSrc = '';

  for (const line of lines) {
    if (!inFence) {
      const open =
        line.match(/^\s*(`{3,})\s*([^\s`]*)[^`]*$/) ||
        line.match(/^\s*(~{3,})\s*([^\s~]*).*$/);
      if (open) {
        inFence = true;
        fenceChar = open[1][0];
        fenceLen = open[1].length;
        const lang = (open[2] || '').toLowerCase();
        if (lang === 'mermaid') {
          fenceKind = 'mermaid';
          fences.mermaid += 1;
        } else if (lang === 'interactive') {
          fenceKind = 'interactive';
          fences.interactive += 1;
          currentInteractiveSrc = '';
        } else {
          fenceKind = 'code';
          fences.code += 1;
        }
        continue;
      }

      nonCodeLines.push(line);
      const headingMatch = line.match(/^(#{2,3})\s+(.+)$/);
      if (headingMatch) {
        headings.push({ depth: headingMatch[1].length, text: headingMatch[2].trim() });
      }
    } else {
      const closeRe = new RegExp(`^\\s*${fenceChar}{${fenceLen},}\\s*$`);
      if (closeRe.test(line)) {
        if (fenceKind === 'interactive' && currentInteractiveSrc) {
          interactivePaths.push(currentInteractiveSrc);
        }
        inFence = false;
        fenceKind = '';
        currentInteractiveSrc = '';
      } else if (fenceKind === 'interactive' && !currentInteractiveSrc) {
        const t = line.trim();
        if (t && !t.startsWith('%%')) {
          currentInteractiveSrc = t.split(/[?#]/)[0];
        }
      }
    }
  }

  const proseOnly = nonCodeLines.join('\n');
  const hasH1 = /^#\s+/m.test(proseOnly);
  const hasEmptyAlt = /!\[\s*\]\(/.test(proseOnly);

  const images = [];
  for (const m of proseOnly.matchAll(/!\[[^\]]*\]\(([^)\s]+)|<img\b[^>]*\bsrc=["']([^"']+)["']/gi)) {
    const href = (m[1] || m[2] || '').trim();
    if (!href || /^(?:https?:|data:|blob:|\/\/|#)/i.test(href)) continue;
    images.push(href.split(/[?#]/)[0]);
  }

  return { headings, fences, interactivePaths, images, hasH1, hasEmptyAlt };
}

function scanLeakedCjk(body, fmLineCount) {
  const lines = body.split('\n');
  const proseLeaks = [];
  const codeLeaks = [];
  const refLeaks = [];

  let inFence = false;
  let fenceChar = '';
  let fenceLen = 0;
  let fenceKind = '';
  let inReferences = false;

  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i];
    const lineNo = fmLineCount + i + 1;

    if (!inFence) {
      const open =
        line.match(/^\s*(`{3,})\s*([^\s`]*)[^`]*$/) ||
        line.match(/^\s*(~{3,})\s*([^\s~]*).*$/);
      if (open) {
        inFence = true;
        fenceChar = open[1][0];
        fenceLen = open[1].length;
        const lang = (open[2] || '').toLowerCase();
        fenceKind = lang === 'mermaid' ? 'mermaid' : lang === 'interactive' ? 'interactive' : 'code';
        if (CJK_RE.test(line)) {
          proseLeaks.push({ line: lineNo, snippet: line.trim().slice(0, 80) });
        }
        continue;
      }

      if (/^##\s+/.test(line)) {
        inReferences = /^##\s+(?:references|参考文献)\b/i.test(line.trim());
      }

      if (CJK_RE.test(line)) {
        const entry = { line: lineNo, snippet: line.trim().slice(0, 80) };
        if (inReferences) refLeaks.push(entry);
        else proseLeaks.push(entry);
      }
    } else {
      const closeRe = new RegExp(`^\\s*${fenceChar}{${fenceLen},}\\s*$`);
      if (closeRe.test(line)) {
        inFence = false;
        fenceKind = '';
        continue;
      }
      if (CJK_RE.test(line)) {
        const entry = { line: lineNo, snippet: line.trim().slice(0, 80) };
        if (fenceKind === 'mermaid' || fenceKind === 'interactive') {
          proseLeaks.push(entry);
        } else {
          codeLeaks.push(entry);
        }
      }
    }
  }

  return { proseLeaks, codeLeaks, refLeaks };
}

function loadGlossary() {
  if (!fs.existsSync(glossaryPath)) {
    return { keywords: {} };
  }
  const raw = fs.readFileSync(glossaryPath, 'utf-8');
  const parsed = JSON.parse(raw);
  return {
    keywords: parsed && typeof parsed.keywords === 'object' ? parsed.keywords : {},
  };
}

function main() {
  const glossary = loadGlossary();
  const errors = [];
  const warnings = [];
  const missing = [];
  const outdated = [];
  const orphans = [];
  const unmappedKeywords = new Set();
  const enKeywordCanonical = new Map();
  const pillarStats = {};

  let totalZh = 0;
  let totalEn = 0;

  for (const pillar of PILLARS) {
    const dir = path.join(contentDir, pillar);
    pillarStats[pillar] = { total: 0, translated: 0 };
    if (!fs.existsSync(dir)) continue;

    const mdFiles = fs
      .readdirSync(dir)
      .filter((name) => name.toLowerCase().endsWith('.md'))
      .sort();

    const zhSet = new Set();
    const enFiles = [];

    for (const file of mdFiles) {
      if (EN_MD_RE.test(file)) {
        enFiles.push(file);
      } else {
        zhSet.add(file.replace(/\.md$/i, ''));
      }
    }

    // Detect orphan .en.md files
    for (const enFile of enFiles) {
      const slug = enFile.replace(EN_MD_RE, '');
      if (!zhSet.has(slug)) {
        const rel = toPosix(path.join('content', pillar, enFile));
        orphans.push(rel);
        errors.push(`[ORPHAN-EN] ${rel}: no matching canonical ZH source ${slug}.md`);
      }
    }

    for (const slug of zhSet) {
      const zhAbs = path.join(dir, `${slug}.md`);
      const zhRel = toPosix(path.join('content', pillar, `${slug}.md`));
      const zhParsed = parseFrontmatterWithChecks(fs.readFileSync(zhAbs, 'utf-8'));
      if (zhParsed.data.draft === true) continue;

      totalZh += 1;
      pillarStats[pillar].total += 1;

      const zhDate = typeof zhParsed.data.date === 'string' ? zhParsed.data.date : '';
      const zhUpdated =
        typeof zhParsed.data.updated === 'string' && zhParsed.data.updated
          ? zhParsed.data.updated
          : zhDate;
      const zhKeywords = Array.isArray(zhParsed.data.keywords) ? zhParsed.data.keywords : [];

      for (const kw of zhKeywords) {
        if (CJK_RE.test(kw) && !(kw in glossary.keywords)) {
          unmappedKeywords.add(kw);
          errors.push(`[UNMAPPED-KW] ${zhRel}: CJK keyword "${kw}" missing from scripts/i18n-glossary.json`);
        }
      }

      const enAbs = path.join(dir, `${slug}.en.md`);
      const enRel = toPosix(path.join('content', pillar, `${slug}.en.md`));
      if (!fs.existsSync(enAbs)) {
        missing.push(zhRel);
        if (!ALLOW_MISSING) {
          errors.push(`[MISSING-EN] ${zhRel}: missing paired ${slug}.en.md`);
        }
        continue;
      }

      const enParsed = parseFrontmatterWithChecks(fs.readFileSync(enAbs, 'utf-8'));
      if (enParsed.data.draft === true) {
        missing.push(`${zhRel} (draft .en.md)`);
        if (!ALLOW_MISSING) {
          errors.push(`[MISSING-EN] ${zhRel}: paired ${slug}.en.md is marked draft: true`);
        }
        continue;
      }

      totalEn += 1;
      pillarStats[pillar].translated += 1;

      // Frontmatter validation
      if (!enParsed.valid) {
        errors.push(`[EN-FM] ${enRel}: missing valid YAML frontmatter`);
        continue;
      }
      for (const fmErr of enParsed.fmErrors) {
        errors.push(`[EN-FM] ${enRel}: ${fmErr}`);
      }

      for (const reqField of ['title', 'subtitle', 'summary', 'sourceUpdated']) {
        const val = enParsed.data[reqField];
        if (typeof val !== 'string' || !val.trim()) {
          errors.push(`[EN-FM-MISSING] ${enRel}: missing required field "${reqField}"`);
        }
      }

      const sourceUpdated =
        typeof enParsed.data.sourceUpdated === 'string' ? enParsed.data.sourceUpdated.trim() : '';
      if (sourceUpdated && !DATE_RE.test(sourceUpdated)) {
        errors.push(`[EN-FM] ${enRel}: sourceUpdated="${sourceUpdated}" must match YYYY-MM-DD`);
      } else if (sourceUpdated && zhUpdated && zhUpdated > sourceUpdated) {
        outdated.push({ file: enRel, zhUpdated, sourceUpdated });
        warnings.push(
          `[EN-OUTDATED] ${enRel}: ZH updated ${zhUpdated} > EN sourceUpdated ${sourceUpdated}`,
        );
      }

      if (zhParsed.data.original === true) {
        const enOrigNote =
          typeof enParsed.data.originalNote === 'string' ? enParsed.data.originalNote.trim() : '';
        if (!enOrigNote) {
          warnings.push(`[EN-ORIGINAL-NOTE] ${enRel}: canonical ZH has original: true but EN lacks originalNote`);
        }
      }

      // Check CJK leakage in EN frontmatter
      for (const field of ['title', 'subtitle', 'summary', 'originalNote']) {
        const val = enParsed.data[field];
        if (typeof val === 'string' && CJK_RE.test(val)) {
          errors.push(`[LEAKED-CJK-FM] ${enRel}: CJK found in frontmatter "${field}"`);
        }
      }

      // Keyword checks
      const enKeywords = Array.isArray(enParsed.data.keywords) ? enParsed.data.keywords : [];
      if (enKeywords.length === 0) {
        errors.push(`[EN-FM-MISSING] ${enRel}: missing required field "keywords"`);
      } else {
        if (enKeywords.length < 2 || enKeywords.length > 6) {
          warnings.push(`[EN-KW-COUNT] ${enRel}: ${enKeywords.length} keywords (recommended 3-5)`);
        }
        for (const kw of enKeywords) {
          if (CJK_RE.test(kw)) {
            errors.push(`[EN-KW-CJK] ${enRel}: English keyword "${kw}" contains CJK`);
          }
          const norm = kw.toLowerCase().replace(/[\s_-]+/g, '');
          const prev = enKeywordCanonical.get(norm);
          if (prev && prev !== kw) {
            errors.push(`[EN-KW-CASE] ${enRel}: "${kw}" conflicts with "${prev}"`);
          } else {
            enKeywordCanonical.set(norm, kw);
          }
        }
        for (const zhKw of zhKeywords) {
          const mapped = glossary.keywords[zhKw];
          if (mapped && !enKeywords.includes(mapped)) {
            warnings.push(
              `[EN-KW-GLOSSARY] ${enRel}: ZH keyword "${zhKw}" maps to "${mapped}", which is absent from EN keywords [${enKeywords.join(', ')}]`,
            );
          }
        }
      }

      // Structural parity checks
      const zhStruct = analyzeBodyStructure(zhParsed.body);
      const enStruct = analyzeBodyStructure(enParsed.body);

      if (enStruct.hasH1) {
        errors.push(`[EN-H1] ${enRel}: body contains # H1 heading (sections must start at ##)`);
      }
      if (enStruct.hasEmptyAlt) {
        errors.push(`[EN-EMPTY-ALT] ${enRel}: contains empty alt image ![]()`);
      }

      const zhDepths = zhStruct.headings.map((h) => h.depth).join(',');
      const enDepths = enStruct.headings.map((h) => h.depth).join(',');
      if (zhStruct.headings.length !== enStruct.headings.length || zhDepths !== enDepths) {
        errors.push(
          `[PARITY-HEADINGS] ${enRel}: heading structure mismatch (ZH ${zhStruct.headings.length} headings [${zhDepths}] vs EN ${enStruct.headings.length} headings [${enDepths}])`,
        );
      }

      // Verify images exist and match ZH asset list
      for (const imgHref of enStruct.images) {
        const resolvedImg = path.resolve(dir, imgHref);
        if (!fs.existsSync(resolvedImg) || !fs.statSync(resolvedImg).isFile()) {
          errors.push(`[EN-BROKEN-IMG] ${enRel}: referenced image not found -> ${imgHref}`);
        }
      }
      const zhImgKey = zhStruct.images.join('|');
      const enImgKey = enStruct.images.join('|');
      if (zhImgKey !== enImgKey) {
        errors.push(
          `[PARITY-IMAGES] ${enRel}: image path list differs from ZH (ZH: ${zhStruct.images.length} vs EN: ${enStruct.images.length})`,
        );
      }

      // Verify code / mermaid / interactive fence parity
      if (
        zhStruct.fences.code !== enStruct.fences.code ||
        zhStruct.fences.mermaid !== enStruct.fences.mermaid ||
        zhStruct.fences.interactive !== enStruct.fences.interactive ||
        zhStruct.interactivePaths.join('|') !== enStruct.interactivePaths.join('|')
      ) {
        errors.push(
          `[PARITY-FENCES] ${enRel}: fence parity mismatch (ZH code=${zhStruct.fences.code},mermaid=${zhStruct.fences.mermaid},interactive=${zhStruct.fences.interactive} vs EN code=${enStruct.fences.code},mermaid=${enStruct.fences.mermaid},interactive=${enStruct.fences.interactive})`,
        );
      }

      // Leaked CJK scan
      const leaks = scanLeakedCjk(enParsed.body, enParsed.fmLineCount);
      if (leaks.proseLeaks.length > 0) {
        const sample = leaks.proseLeaks
          .slice(0, 3)
          .map((l) => `L${l.line}`)
          .join(', ');
        errors.push(
          `[LEAKED-CJK] ${enRel}: ${leaks.proseLeaks.length} line(s) contain CJK outside References (${sample}: "${leaks.proseLeaks[0].snippet}")`,
        );
      }
      if (leaks.codeLeaks.length > 0) {
        const sample = leaks.codeLeaks
          .slice(0, 3)
          .map((l) => `L${l.line}`)
          .join(', ');
        errors.push(
          `[LEAKED-CJK-CODE] ${enRel}: ${leaks.codeLeaks.length} code line(s) contain CJK comments/strings (${sample}: "${leaks.codeLeaks[0].snippet}")`,
        );
      }
      if (leaks.refLeaks.length > 0) {
        const sample = leaks.refLeaks
          .slice(0, 3)
          .map((l) => `L${l.line}`)
          .join(', ');
        warnings.push(
          `[CJK-IN-REFS] ${enRel}: ${leaks.refLeaks.length} line(s) in References contain CJK (${sample})`,
        );
      }
    }
  }

  const coveragePct = totalZh > 0 ? ((totalEn / totalZh) * 100).toFixed(1) : '100.0';

  if (JSON_OUTPUT) {
    console.log(
      JSON.stringify(
        {
          coverage: { translated: totalEn, total: totalZh, percent: Number(coveragePct) },
          pillars: pillarStats,
          missing,
          outdated,
          orphans,
          unmappedKeywords: Array.from(unmappedKeywords),
          errors,
          warnings,
        },
        null,
        2,
      ),
    );
  } else {
    console.log(`Syscrafts i18n Status — ${totalEn}/${totalZh} translated (${coveragePct}%)`);
    for (const pillar of PILLARS) {
      const s = pillarStats[pillar];
      console.log(`  - ${pillar.padEnd(20)} ${s.translated}/${s.total}`);
    }

    if (missing.length > 0) {
      console.log(`\nMissing English translations (${missing.length}):`);
      for (const item of missing) console.log(`  - ${item}`);
    }

    if (outdated.length > 0) {
      console.log(`\nOutdated English translations (${outdated.length}):`);
      for (const item of outdated) {
        console.log(`  - ${item.file} (ZH ${item.zhUpdated} > EN ${item.sourceUpdated})`);
      }
    }

    if (warnings.length > 0) {
      console.log(`\nWarnings (${warnings.length}):`);
      for (const w of warnings) console.log(`  ! ${w}`);
    }

    if (errors.length > 0) {
      console.log(`\nErrors (${errors.length}):`);
      for (const e of errors) console.log(`  x ${e}`);
    } else {
      console.log('\nPASS: All checked bilingual articles, glossary mappings, and structural parities are clean.');
    }
  }

  if (STRICT && errors.length > 0) {
    process.exitCode = 1;
  }
}

main();
