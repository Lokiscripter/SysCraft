import { Marked } from 'marked';
import katex from 'katex';
import hljs from 'highlight.js/lib/core';
import python from 'highlight.js/lib/languages/python';
import cpp from 'highlight.js/lib/languages/cpp';
import bash from 'highlight.js/lib/languages/bash';
import typescript from 'highlight.js/lib/languages/typescript';
import json from 'highlight.js/lib/languages/json';
import yaml from 'highlight.js/lib/languages/yaml';
import plaintext from 'highlight.js/lib/languages/plaintext';

hljs.registerLanguage('python', python);
hljs.registerLanguage('py', python);
hljs.registerLanguage('cpp', cpp);
hljs.registerLanguage('cuda', cpp);
hljs.registerLanguage('c++', cpp);
hljs.registerLanguage('bash', bash);
hljs.registerLanguage('sh', bash);
hljs.registerLanguage('shell', bash);
hljs.registerLanguage('typescript', typescript);
hljs.registerLanguage('ts', typescript);
hljs.registerLanguage('json', json);
hljs.registerLanguage('yaml', yaml);
hljs.registerLanguage('yml', yaml);
hljs.registerLanguage('text', plaintext);
hljs.registerLanguage('plaintext', plaintext);

export interface TocItem {
  id: string;
  text: string;
  depth: number;
}

export interface CompiledMarkdown {
  html: string;
  toc: TocItem[];
  hasMath: boolean;
}

export interface CompileMarkdownOptions {
  resolveImage?: (href: string) => string;
  isSingleFile?: boolean;
}

export interface FrontmatterResult {
  data: Record<string, string | boolean | string[]>;
  body: string;
}

interface InlineParserContext {
  parser: {
    parseInline(tokens: unknown[]): string;
    parse(tokens: unknown[]): string;
  };
}

export const PILLAR_META: Record<string, { name: string; zhLabel: string }> = {
  'model-architecture': { name: 'Model Architecture', zhLabel: '模型结构与架构演进' },
  'pre-training': { name: 'Pre-Training', zhLabel: '大规模预训练系统' },
  'post-training': { name: 'Post-Training', zhLabel: 'SFT、RL 与策略蒸馏系统' },
  inference: { name: 'Inference', zhLabel: '大模型推理引擎与服务调度' },
  'hardware-kernel': { name: 'Hardware & Kernel', zhLabel: '底层硬件架构与高性能算子' },
  'craft-notes': { name: 'Craft & Notes', zhLabel: '排查复盘与日常笔记' },
};

const CALLOUT_LABELS: Record<string, { kind: string; title: string }> = {
  NOTE: { kind: 'note', title: '说明' },
  TIP: { kind: 'tip', title: '实践提示' },
  IMPORTANT: { kind: 'important', title: '关键结论' },
  WARNING: { kind: 'warning', title: '注意事项' },
};

function unquote(raw: string): string {
  const s = raw.trim();
  if ((s.startsWith('"') && s.endsWith('"')) || (s.startsWith("'") && s.endsWith("'"))) {
    return s.slice(1, -1).trim();
  }
  return s;
}

function parseKeywordList(raw: string): string[] {
  const trimmed = raw.trim();
  const inner =
    trimmed.startsWith('[') && trimmed.endsWith(']') ? trimmed.slice(1, -1) : trimmed;
  if (!inner.trim()) return [];
  return inner
    .split(/[,，]/)
    .map((item) => unquote(item))
    .filter(Boolean);
}

export function parseFrontmatter(raw: string): FrontmatterResult {
  const normalized = raw.replace(/\r\n/g, '\n');
  const match = normalized.match(/^---\n([\s\S]*?)\n---\n?([\s\S]*)$/);
  if (!match) {
    return { data: {}, body: normalized.trim() };
  }

  const yamlBlock = match[1];
  const body = match[2].trim();
  const data: Record<string, string | boolean | string[]> = {};
  let activeListKey: string | null = null;

  for (const line of yamlBlock.split('\n')) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith('#')) continue;

    if (activeListKey && trimmed.startsWith('- ')) {
      const current = Array.isArray(data[activeListKey]) ? (data[activeListKey] as string[]) : [];
      const item = unquote(trimmed.slice(2));
      if (item) current.push(item);
      data[activeListKey] = current;
      continue;
    }

    activeListKey = null;
    const colonIdx = trimmed.indexOf(':');
    if (colonIdx === -1) continue;

    const key = trimmed.slice(0, colonIdx).trim();
    const rawVal = trimmed.slice(colonIdx + 1).trim();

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
    if (val === 'true') {
      data[key] = true;
    } else if (val === 'false') {
      data[key] = false;
    } else {
      data[key] = val;
    }
  }

  return { data, body };
}

export function extractHeadingKeywords(body: string): string {
  const matches = body.match(/^#{2,3}\s+(.+)$/gm);
  if (!matches) return '';
  return matches.map((line) => line.replace(/^#{2,3}\s+/, '').trim()).join(' ');
}

export function estimateReadingTime(text: string): { minutes: number; words: number } {
  const stripped = text
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/\$\$[\s\S]*?\$\$/g, ' ')
    .replace(/[#>*`_\-[\]()]/g, ' ');

  const cjkCount = (stripped.match(/[\u4e00-\u9fff]/g) ?? []).length;
  const latinWords = (stripped.replace(/[\u4e00-\u9fff]/g, ' ').match(/[a-zA-Z0-9_]+/g) ?? []).length;

  const totalUnits = cjkCount + latinWords;
  const minutes = Math.max(2, Math.ceil(cjkCount / 300 + latinWords / 210));
  return { minutes, words: totalUnits };
}

function escapeHtml(raw: string): string {
  return raw
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function normalizeInternalSpaHref(rawHref: string, isSingleFile: boolean): string {
  const trimmed = rawHref.trim();
  if (!trimmed.startsWith('#/')) return rawHref;
  const withoutQueryOrHash = trimmed.slice(1).split(/[?#]/, 1)[0] ?? '';
  const cleaned = withoutQueryOrHash.replace(/^\/+|\/+$/g, '').trim();
  if (!cleaned) return isSingleFile ? '#/' : '/';

  const parts = cleaned.split('/').filter(Boolean);
  let normalizedPath: string | null = null;
  if (parts[0] === 'columns') {
    if (parts.length === 1) normalizedPath = '/columns';
    else if (parts.length === 2 && parts[1] in PILLAR_META) normalizedPath = `/columns/${parts[1]}`;
  } else if (parts[0] === 'archive' && parts.length === 1) {
    normalizedPath = '/archive';
  } else if (parts[0] === 'about' && parts.length === 1) {
    normalizedPath = '/about';
  } else if (parts[0] === 'post' && parts[1] && parts.length === 2) {
    let decoded = parts[1];
    try {
      decoded = decodeURIComponent(parts[1]);
    } catch {
      // Keep original segment
    }
    normalizedPath = `/post/${encodeURIComponent(decoded)}`;
  }

  if (!normalizedPath) return rawHref;
  return isSingleFile ? `#${normalizedPath}` : normalizedPath;
}

function slugifyHeading(text: string, seen: Map<string, number>): string {
  const base =
    text
      .trim()
      .toLowerCase()
      .replace(/[`*_~()[\]{}<>'".,?!:;/\\|+=@#$%^&]/g, '')
      .replace(/\s+/g, '-')
      .replace(/-+/g, '-')
      .replace(/^-|-$/g, '') || 'section';

  const count = seen.get(base) ?? 0;
  seen.set(base, count + 1);
  return count === 0 ? base : `${base}-${count}`;
}

function enhanceRawHtmlImages(html: string, resolveImage?: (href: string) => string): string {
  return html.replace(/<img\b([^>]*?)>/gi, (fullTag, rawAttrs: string) => {
    let attrs = rawAttrs;
    if (resolveImage) {
      attrs = attrs.replace(
        /(\bsrc\s*=\s*)(["'])([^"']+)\2/i,
        (fullAttr: string, prefix: string, quote: string, srcVal: string) => {
          const resolved = resolveImage(srcVal);
          if (resolved === srcVal) return fullAttr;
          return `${prefix}${quote}${escapeHtml(resolved)}${quote}`;
        },
      );
    }
    const selfClosing = /\/\s*$/.test(attrs);
    const body = attrs.replace(/\/\s*$/, '').trimEnd();
    const needsLazy = !/\bloading\s*=/i.test(body);
    const needsDecoding = !/\bdecoding\s*=/i.test(body);
    const extra = `${needsLazy ? ' loading="lazy"' : ''}${needsDecoding ? ' decoding="async"' : ''}`;
    if (!extra && attrs === rawAttrs) return fullTag;
    return `<img${body ? ` ${body.trimStart()}` : ''}${extra}${selfClosing ? ' /' : ''}>`;
  });
}

function parseMermaidBlock(rawText: string, infoTitle: string): { source: string; caption: string } {
  const lines = rawText.replace(/\r\n/g, '\n').split('\n');
  let captionFromComment = '';
  const firstNonEmptyIdx = lines.findIndex((line) => line.trim().length > 0);
  if (firstNonEmptyIdx !== -1) {
    const captionMatch = lines[firstNonEmptyIdx].match(/^\s*%%\s*caption\s*[:：]\s*(.+?)\s*$/i);
    if (captionMatch) {
      captionFromComment = captionMatch[1].trim();
      lines.splice(firstNonEmptyIdx, 1);
    }
  }

  const source = lines.join('\n').replace(/^\n+/, '').replace(/\n+$/, '');
  const caption = infoTitle.trim() || captionFromComment;
  return { source, caption };
}

function renderMermaidFrameHtml(rawText: string, infoTitle: string): string {
  const { source, caption } = parseMermaidBlock(rawText, infoTitle);
  const encodedSource = encodeURIComponent(source);
  const escapedCaption = escapeHtml(caption);
  const captionMeta = caption
    ? `<span class="md-mermaid-sep" aria-hidden="true">·</span><span class="md-mermaid-title">${escapedCaption}</span>`
    : '';
  const figcaptionHtml = caption
    ? `\n  <figcaption class="md-figcaption">${escapedCaption}</figcaption>`
    : '';

  return `<figure class="md-mermaid-frame" data-mermaid="${encodedSource}" data-caption="${escapedCaption}" data-view="diagram" data-state="loading">
  <div class="md-mermaid-card">
    <div class="md-mermaid-bar">
      <div class="md-mermaid-meta">
        <span class="md-mermaid-lang">mermaid</span>${captionMeta}
      </div>
      <div class="md-mermaid-actions">
        <button type="button" class="md-mermaid-btn md-mermaid-zoom" aria-label="放大查看图表" title="放大查看" hidden>
          <span class="md-mermaid-btn-icon" aria-hidden="true">
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M15 3h6v6"/><path d="M9 21H3v-6"/><path d="M21 3l-7 7"/><path d="M3 21l7-7"/></svg>
          </span>
          <span class="md-mermaid-btn-label">放大</span>
        </button>
        <button type="button" class="md-mermaid-btn md-mermaid-toggle" aria-pressed="false" aria-label="查看 Mermaid 源码" title="切换图表与源码">
          <span class="md-mermaid-btn-icon" aria-hidden="true">
            <svg class="icon-source" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><polyline points="16 18 22 12 16 6"/><polyline points="8 6 2 12 8 18"/></svg>
            <svg class="icon-diagram" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="7" height="6" rx="1"/><rect x="14" y="4" width="7" height="6" rx="1"/><rect x="8.5" y="14" width="7" height="6" rx="1"/><path d="M6.5 10v2h11v-2"/><path d="M12 12v2"/></svg>
          </span>
          <span class="md-mermaid-toggle-label">源码</span>
        </button>
        <button type="button" class="code-copy-btn md-mermaid-copy" data-code="${encodedSource}" aria-label="复制 Mermaid 源码">
          <span class="code-copy-icon" aria-hidden="true">
            <svg class="icon-copy" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><rect width="14" height="14" x="8" y="8" rx="2"/><path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2"/></svg>
            <svg class="icon-check" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M20 6 9 17l-5-5"/></svg>
          </span>
          <span class="code-copy-label">复制</span>
        </button>
      </div>
    </div>
    <div class="md-mermaid-stage">
      <div class="md-mermaid-diagram" hidden></div>
      <div class="md-mermaid-error" role="alert" hidden></div>
      <div class="md-mermaid-source">
        <div class="md-mermaid-status" aria-live="polite">正在渲染图表…</div>
        <pre class="code-pre md-mermaid-pre"><code class="language-mermaid">${escapeHtml(source)}</code></pre>
      </div>
    </div>
  </div>${figcaptionHtml}
</figure>\n`;
}

const INTERACTIVE_DEFAULT_HEIGHT = 680;
const INTERACTIVE_MIN_HEIGHT = 320;
const INTERACTIVE_MAX_HEIGHT = 1400;

function parseInteractiveBlock(
  rawText: string,
  rawInfo: string,
  infoTitle: string,
): { src: string; title: string; height: number } {
  const heightMatch = rawInfo.match(/\bheight=(?:"([^"]+)"|'([^']+)'|(\d+(?:px)?))/i);
  const rawHeightStr = (heightMatch?.[1] ?? heightMatch?.[2] ?? heightMatch?.[3] ?? '').trim();
  const parsedHeight = Number.parseInt(rawHeightStr.replace(/px$/i, ''), 10);
  const height = Number.isFinite(parsedHeight)
    ? Math.min(INTERACTIVE_MAX_HEIGHT, Math.max(INTERACTIVE_MIN_HEIGHT, parsedHeight))
    : INTERACTIVE_DEFAULT_HEIGHT;

  let captionFromComment = '';
  let src = '';
  const lines = rawText.replace(/\r\n/g, '\n').split('\n');
  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    if (trimmed.startsWith('%%')) {
      if (!captionFromComment) {
        const captionMatch = trimmed.match(/^%%\s*(?:caption|title)\s*[:：]\s*(.+?)\s*$/i);
        if (captionMatch) {
          captionFromComment = captionMatch[1].trim();
        }
      }
      continue;
    }
    src = trimmed;
    break;
  }

  const title = infoTitle.trim() || captionFromComment;
  return { src, title, height };
}

function renderInteractiveFrameHtml(rawText: string, rawInfo: string, infoTitle: string): string {
  const { src, title, height } = parseInteractiveBlock(rawText, rawInfo, infoTitle);
  const escapedSrc = escapeHtml(src);
  const escapedTitle = escapeHtml(title);
  const titleMeta = title
    ? `<span class="md-interactive-sep" aria-hidden="true">·</span><span class="md-interactive-title">${escapedTitle}</span>`
    : '';
  const pathMeta = src ? `<code class="md-interactive-path">${escapedSrc}</code>` : '';
  const figcaptionHtml = title
    ? `\n  <figcaption class="md-figcaption">${escapedTitle}</figcaption>`
    : '';

  return `<figure class="md-interactive-frame" data-interactive-src="${escapedSrc}" data-interactive-title="${escapedTitle}" data-interactive-height="${height}" data-state="loading">
  <div class="md-interactive-card">
    <div class="md-interactive-bar">
      <div class="md-interactive-meta">
        <span class="md-interactive-badge">interactive</span>${titleMeta}
      </div>
      <div class="md-interactive-actions">
        <button type="button" class="md-interactive-btn md-interactive-expand" aria-label="展开全屏交互视图" title="展开全屏" disabled>
          <span class="md-interactive-btn-icon" aria-hidden="true">
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M15 3h6v6"/><path d="M9 21H3v-6"/><path d="M21 3l-7 7"/><path d="M3 21l7-7"/></svg>
          </span>
          <span class="md-interactive-btn-label">展开全屏</span>
        </button>
        <button type="button" class="md-interactive-btn md-interactive-open" aria-label="在新窗口打开交互演示" title="新窗口打开" disabled>
          <span class="md-interactive-btn-icon" aria-hidden="true">
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M15 3h6v6"/><path d="M10 14 21 3"/><path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/></svg>
          </span>
          <span class="md-interactive-btn-label">新窗口打开</span>
        </button>
        <button type="button" class="md-interactive-btn md-interactive-reset" aria-label="重置交互演示状态" title="重置" disabled>
          <span class="md-interactive-btn-icon" aria-hidden="true">
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/></svg>
          </span>
          <span class="md-interactive-btn-label">重置</span>
        </button>
      </div>
    </div>
    <div class="md-interactive-stage" style="min-height:${height}px">
      <div class="md-interactive-placeholder" aria-live="polite">
        <span class="md-interactive-status">正在加载交互演示…</span>
        ${pathMeta}
      </div>
      <div class="md-interactive-error" role="alert" hidden></div>
    </div>
  </div>${figcaptionHtml}
</figure>\n`;
}

export function compileMarkdown(
  source: string,
  options?: CompileMarkdownOptions,
): CompiledMarkdown {
  const toc: TocItem[] = [];
  const seenSlugs = new Map<string, number>();
  const isSingleFile = options?.isSingleFile === true;

  // Step 1: Protect fenced code blocks and inline code so '$' inside code is never parsed as math
  const codePlaceholders: string[] = [];
  let working = source.replace(/(```[\s\S]*?```|~~~[\s\S]*?~~~)/g, (match) => {
    const idx = codePlaceholders.push(match) - 1;
    return `@@CODE_FENCE_${idx}@@`;
  });

  working = working.replace(/(`[^`\n]+`)/g, (match) => {
    const idx = codePlaceholders.push(match) - 1;
    return `@@CODE_INLINE_${idx}@@`;
  });

  // Step 2: Render block math ($$...$$) and inline math ($...$) with KaTeX at build time
  const mathBlocks: string[] = [];
  const renderMathBlock = (expr: string): number => {
    const rendered = katex.renderToString(expr.trim(), {
      displayMode: true,
      throwOnError: false,
      strict: false,
    });
    return mathBlocks.push(rendered) - 1;
  };
  // Preserve leading indentation so indented $$...$$ inside list items stays inside
  // the active list item instead of closing the list (which turns 4+-space continuation
  // lines into indented code blocks).
  working = working.replace(
    /(^|\n)([ \t]*)\$\$([\s\S]+?)\$\$/g,
    (_, linePrefix: string, indent: string, expr: string) => {
      const idx = renderMathBlock(expr);
      return `${linePrefix}\n${indent}@@KATEX_BLOCK_${idx}@@\n\n`;
    },
  );
  working = working.replace(/\$\$([\s\S]+?)\$\$/g, (_, expr: string) => {
    const idx = renderMathBlock(expr);
    return `\n\n@@KATEX_BLOCK_${idx}@@\n\n`;
  });

  const mathInlines: string[] = [];
  const mathInlineRaw: string[] = [];
  working = working.replace(/(?<!\\)\$(?!\s)((?:\\\$|[^$\n])+?)(?<!\s)\$/g, (_, expr: string) => {
    const cleanExpr = expr.trim();
    const rendered = katex.renderToString(cleanExpr, {
      displayMode: false,
      throwOnError: false,
      strict: false,
    });
    const idx = mathInlines.push(rendered) - 1;
    mathInlineRaw.push(cleanExpr.replace(/\\text\{([^}]+)\}/g, '$1').replace(/\\/g, ''));
    return `@@KATEX_INLINE_${idx}@@`;
  });

  // Step 2.5: Fix CommonMark CJK punctuation flanking edge cases for **...**
  const isCjkChar = (ch: string | undefined): boolean =>
    Boolean(ch && /[\u2e80-\u9fff\u3040-\u30ff\uac00-\ud7af]/.test(ch));
  const isPunctOrSym = (ch: string | undefined): boolean =>
    Boolean(ch && /[\p{P}\p{S}]/u.test(ch));

  working = working.replace(
    /(?<![\\*])\*\*(?!\s)((?:[^*\n]|(?<!\*)\*(?!\*))+?)(?<!\s)\*\*(?!\*)/g,
    (full: string, inner: string, offset: number, src: string) => {
      const prevChar = offset > 0 ? src[offset - 1] : undefined;
      const nextChar = src[offset + full.length];
      const leftBroken = isCjkChar(prevChar) && isPunctOrSym(inner[0]);
      const rightBroken = isCjkChar(nextChar) && isPunctOrSym(inner[inner.length - 1]);
      return leftBroken || rightBroken ? `<strong>${inner}</strong>` : full;
    },
  );

  // Step 3: Restore code blocks and inline code before Marked parses
  working = working.replace(/@@CODE_(?:FENCE|INLINE)_(\d+)@@/g, (_, idxStr: string) => {
    return codePlaceholders[Number(idxStr)] ?? '';
  });

  // Step 4: Configure Marked instance with custom headings, callouts, code frames, tables, and lazy images
  const marked = new Marked({
    gfm: true,
    breaks: false,
  });

  const renderer = {
    heading(this: InlineParserContext, { tokens, depth }: { tokens: unknown[]; depth: number }) {
      const innerHtml = this.parser.parseInline(tokens);
      const plainText = innerHtml
        .replace(/@@KATEX_INLINE_(\d+)@@/g, (_, i: string) => mathInlineRaw[Number(i)] ?? '')
        .replace(/@@KATEX_BLOCK_\d+@@/g, '')
        .replace(/<[^>]+>/g, '')
        .replace(/\s+/g, ' ')
        .trim();
      const id = slugifyHeading(plainText, seenSlugs);

      if (depth >= 2 && depth <= 3) {
        toc.push({ id, text: plainText, depth });
      }

      return `<h${depth} id="${id}" class="md-heading"><a class="heading-anchor" href="#${id}" aria-label="Link to ${escapeHtml(plainText)}">#</a>${innerHtml}</h${depth}>\n`;
    },

    blockquote(this: InlineParserContext, { tokens }: { tokens: unknown[] }) {
      const inner = this.parser.parse(tokens);
      const alertMatch = inner.match(
        /^<p>\s*\[!(NOTE|TIP|IMPORTANT|WARNING)\](?:\s+([^\n<]+))?(?:<br\s*\/?>|\n)?([\s\S]*?)<\/p>([\s\S]*)$/i,
      );
      if (alertMatch) {
        const key = alertMatch[1].toUpperCase();
        const meta = CALLOUT_LABELS[key] ?? CALLOUT_LABELS.NOTE;
        const customTitle = alertMatch[2]?.trim();
        const firstParaBody = alertMatch[3]?.trim();
        const restHtml = alertMatch[4] ?? '';
        const bodyHtml = `${firstParaBody ? `<p>${firstParaBody}</p>` : ''}${restHtml}`;
        return `<aside class="md-callout is-${meta.kind}">
  <div class="md-callout-title">${escapeHtml(customTitle || meta.title)}</div>
  <div class="md-callout-body">${bodyHtml}</div>
</aside>\n`;
      }
      return `<blockquote>${inner}</blockquote>\n`;
    },

    image({ href, title, text }: { href: string; title?: string | null; text: string }) {
      const resolvedHref = options?.resolveImage ? options.resolveImage(href) : href;
      const alt = escapeHtml(text || '');
      const titleAttr = title ? ` title="${escapeHtml(title)}"` : '';
      return `<img src="${escapeHtml(resolvedHref)}" alt="${alt}"${titleAttr} loading="lazy" decoding="async" />`;
    },

    code({ text, lang }: { text: string; lang?: string }) {
      const rawInfo = (lang || 'text').trim();
      const titleMatch = rawInfo.match(/title=(?:"([^"]+)"|'([^']+)')/);
      const filename = titleMatch?.[1] ?? titleMatch?.[2] ?? '';
      const cleanLang = rawInfo.split(/\s+/)[0]?.toLowerCase() || 'text';
      if (cleanLang === 'mermaid') {
        return renderMermaidFrameHtml(text, filename);
      }
      if (cleanLang === 'interactive') {
        return renderInteractiveFrameHtml(text, rawInfo, filename);
      }
      const displayLang = cleanLang === 'py' ? 'python' : cleanLang === 'sh' ? 'bash' : cleanLang;
      const barLabel = filename ? `${filename} · ${displayLang}` : displayLang;

      let highlighted: string;
      if (hljs.getLanguage(cleanLang)) {
        highlighted = hljs.highlight(text, { language: cleanLang }).value;
      } else {
        highlighted = escapeHtml(text);
      }

      const encodedRaw = encodeURIComponent(text);
      return `<div class="code-frame">
  <div class="code-frame-bar">
    <span class="code-lang">${escapeHtml(barLabel)}</span>
    <button type="button" class="code-copy-btn" data-code="${encodedRaw}" aria-label="复制代码">
      <span class="code-copy-icon" aria-hidden="true">
        <svg class="icon-copy" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><rect width="14" height="14" x="8" y="8" rx="2"/><path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2"/></svg>
        <svg class="icon-check" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M20 6 9 17l-5-5"/></svg>
      </span>
      <span class="code-copy-label">复制</span>
    </button>
  </div>
  <pre class="code-pre"><code class="hljs language-${escapeHtml(cleanLang)}">${highlighted}</code></pre>
</div>\n`;
    },

    table(
      this: InlineParserContext,
      {
        header,
        rows,
      }: {
        header: Array<{ tokens: unknown[]; align: string | null }>;
        rows: Array<Array<{ tokens: unknown[]; align: string | null }>>;
      },
    ) {
      const headHtmls = header.map((cell) => this.parser.parseInline(cell.tokens));
      const bodyHtmls = rows.map((row) =>
        row.map((cell) => this.parser.parseInline(cell.tokens)),
      );

      const measureVisualLen = (cellHtml: string): number => {
        const text = cellHtml
          .replace(/@@KATEX_INLINE_(\d+)@@/g, (_, i: string) => mathInlineRaw[Number(i)] ?? '')
          .replace(/<[^>]+>/g, '')
          .replace(/&[a-z#0-9]+;/gi, ' ')
          .replace(/\s+/g, ' ')
          .trim();
        let len = 0;
        for (const ch of text) {
          const code = ch.codePointAt(0) ?? 0;
          const isWide =
            (code >= 0x2e80 && code <= 0x9fff) ||
            (code >= 0xf900 && code <= 0xfaff) ||
            (code >= 0xff00 && code <= 0xffef) ||
            '（），。；：、—《》「」'.includes(ch);
          len += isWide ? 1.8 : 1;
        }
        return len;
      };

      const polishCellHtml = (cellHtml: string, isHeader: boolean): string => {
        const withCodeBreaks = cellHtml.replace(
          /<code>([^<\s]{20,})<\/code>/g,
          (_, inner: string) => `<code>${inner.replace(/([_.])/g, '$1<wbr>')}</code>`,
        );

        if (isHeader) return withCodeBreaks;

        return withCodeBreaks.replace(/（[^（）]+）/g, (match) => {
          const openTags = (match.match(/<[a-z][^/>]*>/gi) ?? []).length;
          const closeTags = (match.match(/<\/[a-z]+>/gi) ?? []).length;
          if (openTags !== closeTags) return match;
          return measureVisualLen(match) <= 11.5
            ? `<span class="cell-nowrap">${match}</span>`
            : match;
        });
      };

      const colClasses = header.map((_, colIdx) => {
        const headLen = measureVisualLen(headHtmls[colIdx] ?? '');
        let maxBodyLen = 0;
        for (const rowHtml of bodyHtmls) {
          const cellLen = measureVisualLen(rowHtml[colIdx] ?? '');
          if (cellLen > maxBodyLen) maxBodyLen = cellLen;
        }
        if (maxBodyLen >= 56) return 'col-wide';
        if (maxBodyLen >= 24) return 'col-medium';
        if (maxBodyLen >= 13 || headLen >= 18) return 'col-compact';
        return 'col-xs';
      });

      const headCells = header
        .map((cell, colIdx) => {
          const alignAttr = cell.align ? ` style="text-align:${cell.align}"` : '';
          return `<th class="${colClasses[colIdx]}"${alignAttr}>${polishCellHtml(headHtmls[colIdx] ?? '', true)}</th>`;
        })
        .join('');

      const bodyRows = rows
        .map((row, rowIdx) => {
          const cells = row
            .map((cell, colIdx) => {
              const alignAttr = cell.align ? ` style="text-align:${cell.align}"` : '';
              const colClass = colClasses[colIdx] ?? 'col-xs';
              return `<td class="${colClass}"${alignAttr}>${polishCellHtml(bodyHtmls[rowIdx]?.[colIdx] ?? '', false)}</td>`;
            })
            .join('');
          return `<tr>${cells}</tr>`;
        })
        .join('');

      return `<div class="table-scroll"><table><thead><tr>${headCells}</tr></thead><tbody>${bodyRows}</tbody></table></div>\n`;
    },
  };

  marked.use({ renderer: renderer as never });

  let html = marked.parse(working, { async: false }) as string;

  // Step 5: Enhance raw HTML <img> tags (relative paths + lazy loading) and promote captioned standalone images to <figure>
  html = enhanceRawHtmlImages(html, options?.resolveImage);
  html = html.replace(
    /<p>\s*(<img\b[^>]*\balt="([^"]+)"[^>]*\/?>)\s*<\/p>/gi,
    '<figure class="md-figure">$1<figcaption class="md-figcaption">$2</figcaption></figure>',
  );

  // Normalize internal SPA links (`#/post/...`, `#/columns/...`) for clean History API routing
  html = html.replace(
    /(<a\b[^>]*?\bhref=)(["'])(#\/[^"']*)\2/gi,
    (_, prefix: string, quote: string, href: string) =>
      `${prefix}${quote}${normalizeInternalSpaHref(href, isSingleFile)}${quote}`,
  );

  // Step 6: Restore pre-rendered KaTeX HTML
  html = html.replace(/<p>\s*@@KATEX_BLOCK_(\d+)@@\s*<\/p>/g, (_, idxStr: string) => {
    const math = mathBlocks[Number(idxStr)] ?? '';
    return `<div class="math-block">${math}</div>`;
  });

  html = html.replace(/@@KATEX_BLOCK_(\d+)@@/g, (_, idxStr: string) => {
    const math = mathBlocks[Number(idxStr)] ?? '';
    return `<div class="math-block">${math}</div>`;
  });

  html = html.replace(/@@KATEX_INLINE_(\d+)@@/g, (_, idxStr: string) => {
    return mathInlines[Number(idxStr)] ?? '';
  });

  return {
    html,
    toc,
    hasMath: mathBlocks.length > 0 || mathInlines.length > 0,
  };
}
