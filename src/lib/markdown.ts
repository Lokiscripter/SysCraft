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

export interface RenderedMarkdown {
  html: string;
  toc: TocItem[];
}

function escapeHtml(raw: string): string {
  return raw
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function slugifyHeading(text: string, seen: Map<string, number>): string {
  const base = text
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

export function renderMarkdown(source: string): RenderedMarkdown {
  const toc: TocItem[] = [];
  const seenSlugs = new Map<string, number>();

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

  // Step 2: Render block math ($$...$$) and inline math ($...$) with KaTeX before Marked runs
  const mathBlocks: string[] = [];
  working = working.replace(/\$\$([\s\S]+?)\$\$/g, (_, expr: string) => {
    const rendered = katex.renderToString(expr.trim(), {
      displayMode: true,
      throwOnError: false,
      strict: false,
    });
    const idx = mathBlocks.push(rendered) - 1;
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

  // Step 3: Restore code blocks and inline code before Marked parses
  working = working.replace(/@@CODE_(?:FENCE|INLINE)_(\d+)@@/g, (_, idxStr: string) => {
    return codePlaceholders[Number(idxStr)] ?? '';
  });

  // Step 4: Configure Marked instance with custom headings, copyable code blocks, and clean tables
  const marked = new Marked({
    gfm: true,
    breaks: false,
  });

  interface InlineParserContext {
    parser: {
      parseInline(tokens: unknown[]): string;
    };
  }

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

    code({ text, lang }: { text: string; lang?: string }) {
      const cleanLang = (lang || 'text').trim().toLowerCase().split(/\s+/)[0] || 'text';
      const displayLang = cleanLang === 'py' ? 'python' : cleanLang === 'sh' ? 'bash' : cleanLang;
      let highlighted: string;

      if (hljs.getLanguage(cleanLang)) {
        highlighted = hljs.highlight(text, { language: cleanLang }).value;
      } else {
        highlighted = escapeHtml(text);
      }

      const encodedRaw = encodeURIComponent(text);
      return `<div class="code-frame">
  <div class="code-frame-bar">
    <span class="code-lang">${escapeHtml(displayLang)}</span>
    <button type="button" class="code-copy-btn" data-code="${encodedRaw}" aria-label="复制代码">复制</button>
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
      const headCells = header
        .map((cell) => {
          const alignAttr = cell.align ? ` style="text-align:${cell.align}"` : '';
          return `<th${alignAttr}>${this.parser.parseInline(cell.tokens)}</th>`;
        })
        .join('');

      const bodyRows = rows
        .map((row) => {
          const cells = row
            .map((cell) => {
              const alignAttr = cell.align ? ` style="text-align:${cell.align}"` : '';
              return `<td${alignAttr}>${this.parser.parseInline(cell.tokens)}</td>`;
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

  // Step 5: Restore KaTeX HTML cleanly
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

  return { html, toc };
}
