import fs from 'node:fs';
import path from 'node:path';
import type { Plugin } from 'vite';
import {
  PILLAR_META,
  compileMarkdown,
  estimateReadingTime,
  extractHeadingKeywords,
  parseFrontmatter,
} from './markdown-compiler.ts';

const MANIFEST_ID = 'virtual:syscrafts-manifest';
const RESOLVED_MANIFEST_ID = `\0${MANIFEST_ID}`;
const POST_PREFIX = 'virtual:syscrafts-post/';
const RESOLVED_POST_PREFIX = `\0${POST_PREFIX}`;

interface DiscoveredPost {
  slug: string;
  absPath: string;
  filePath: string;
  title: string;
  subtitle: string;
  date: string;
  updated: string;
  category: string;
  keywords: string[];
  summary: string;
  featured: boolean;
  original: boolean;
  originalNote: string;
  draft: boolean;
  readingMinutes: number;
  wordCount: number;
  searchText: string;
}

function walkMarkdownFiles(dir: string, out: string[] = []): string[] {
  if (!fs.existsSync(dir)) return out;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (entry.name.startsWith('.') || entry.name === 'assets') continue;
    const fullPath = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      walkMarkdownFiles(fullPath, out);
    } else if (entry.isFile() && entry.name.toLowerCase().endsWith('.md')) {
      out.push(fullPath);
    }
  }
  return out;
}

function discoverPosts(rootDir: string): DiscoveredPost[] {
  const contentDir = path.join(rootDir, 'content');
  const files = walkMarkdownFiles(contentDir);
  const posts: DiscoveredPost[] = [];

  for (const absPath of files) {
    const rawContent = fs.readFileSync(absPath, 'utf-8');
    const { data, body } = parseFrontmatter(rawContent);
    if (data.draft === true) continue;

    const filename = path.basename(absPath);
    const slug = filename.replace(/\.md$/i, '');
    const parentDir = path.basename(path.dirname(absPath));
    const rawCategory = typeof data.category === 'string' ? data.category : '';
    const category =
      rawCategory in PILLAR_META
        ? rawCategory
        : parentDir in PILLAR_META
          ? parentDir
          : 'craft-notes';

    const rawKeywords = Array.isArray(data.keywords)
      ? data.keywords
      : Array.isArray(data.tags)
        ? data.tags
        : [];
    const keywords = Array.from(new Set(rawKeywords.map((k) => k.trim()).filter(Boolean)));

    const title = typeof data.title === 'string' && data.title ? data.title : slug;
    const subtitle = typeof data.subtitle === 'string' ? data.subtitle : '';
    const date = typeof data.date === 'string' && data.date ? data.date : '2026-11-01';
    const updated = typeof data.updated === 'string' && data.updated ? data.updated : date;
    const summary =
      typeof data.summary === 'string' && data.summary
        ? data.summary
        : body.replace(/[#>*`]/g, '').slice(0, 140);
    const featured = data.featured === true;
    const original = data.original === true;
    const originalNote = typeof data.originalNote === 'string' ? data.originalNote.trim() : '';
    const draft = false;

    const { minutes, words } = estimateReadingTime(body);
    const pillar = PILLAR_META[category] ?? PILLAR_META['craft-notes'];
    const headings = extractHeadingKeywords(body);
    const relFilePath = path.relative(rootDir, absPath).replace(/\\/g, '/');

    posts.push({
      slug,
      absPath,
      filePath: relFilePath,
      title,
      subtitle,
      date,
      updated,
      category,
      keywords,
      summary,
      featured,
      original,
      originalNote,
      draft,
      readingMinutes: minutes,
      wordCount: words,
      searchText: `${title} ${subtitle} ${summary} ${pillar.name} ${pillar.zhLabel} ${keywords.join(' ')} ${headings}${original ? ' original method 原创方法' : ''}`.toLowerCase(),
    });
  }

  return posts.sort((a, b) => (a.date < b.date ? 1 : a.date > b.date ? -1 : 0));
}

function toPosixPath(fsPath: string): string {
  return fsPath.replace(/\\/g, '/');
}

function resolveLocalAssetPath(rootDir: string, mdAbsPath: string, rawHref: string): { absPath: string; suffix: string } | null {
  const trimmed = rawHref.trim();
  if (!trimmed || /^(?:https?:|data:|blob:|\/\/|#)/i.test(trimmed)) {
    return null;
  }

  const suffixMatch = trimmed.match(/^([^?#]+)([?#].*)?$/);
  const pathPart = suffixMatch?.[1] ?? trimmed;
  const suffix = suffixMatch?.[2] ?? '';

  const tryPaths = (candidate: string): string | null => {
    if (fs.existsSync(candidate) && fs.statSync(candidate).isFile()) return candidate;
    try {
      const decoded = decodeURIComponent(candidate);
      if (decoded !== candidate && fs.existsSync(decoded) && fs.statSync(decoded).isFile()) {
        return decoded;
      }
    } catch {
      // Ignore malformed URI sequences
    }
    return null;
  };

  const baseDir = path.dirname(mdAbsPath);
  const directCandidate = pathPart.startsWith('/')
    ? path.resolve(rootDir, pathPart.replace(/^\/+/, ''))
    : path.resolve(baseDir, pathPart);

  const found = tryPaths(directCandidate);
  if (!found) return null;
  return { absPath: found, suffix };
}

export interface SyscraftsPostsPluginOptions {
  isSingleFile?: boolean;
}

export function syscraftsPostsPlugin(options: SyscraftsPostsPluginOptions = {}): Plugin {
  const isSingleFile = options.isSingleFile === true;
  let rootDir = process.cwd();
  let slugToFile = new Map<string, string>();

  const refreshIndex = (): DiscoveredPost[] => {
    const posts = discoverPosts(rootDir);
    slugToFile = new Map(posts.map((p) => [p.slug, p.absPath]));
    return posts;
  };

  return {
    name: 'syscrafts-posts',

    configResolved(config) {
      rootDir = config.root;
    },

    resolveId(id) {
      if (id === MANIFEST_ID) return RESOLVED_MANIFEST_ID;
      if (id.startsWith(POST_PREFIX)) return `\0${id}`;
      return null;
    },

    load(id) {
      if (id === RESOLVED_MANIFEST_ID) {
        const posts = refreshIndex();
        const records = posts.map(({ absPath: _abs, ...meta }) => meta);
        const loaderLines = posts
          .map(
            (p) =>
              `  ${JSON.stringify(p.slug)}: () => import(${JSON.stringify(`${POST_PREFIX}${p.slug}`)}),`,
          )
          .join('\n');

        return [
          `export const ALL_POST_RECORDS = ${JSON.stringify(records)};`,
          `export const POST_LOADERS = {\n${loaderLines}\n};`,
        ].join('\n\n');
      }

      if (id.startsWith(RESOLVED_POST_PREFIX)) {
        const slug = id.slice(RESOLVED_POST_PREFIX.length);
        let absPath = slugToFile.get(slug);
        if (!absPath) {
          refreshIndex();
          absPath = slugToFile.get(slug);
        }
        if (!absPath || !fs.existsSync(absPath)) {
          throw new Error(`[syscrafts-posts] Post not found for slug "${slug}"`);
        }

        this.addWatchFile(absPath);

        const raw = fs.readFileSync(absPath, 'utf-8');
        const { body } = parseFrontmatter(raw);

        const imgImports: string[] = [];
        const imgKeyToIdx = new Map<string, number>();

        const compiled = compileMarkdown(body, {
          isSingleFile,
          resolveImage: (href) => {
            const resolved = resolveLocalAssetPath(rootDir, absPath, href);
            if (!resolved) return href;

            const posixAbs = toPosixPath(resolved.absPath);
            let idx = imgKeyToIdx.get(posixAbs);
            if (idx === undefined) {
              idx = imgImports.length;
              imgKeyToIdx.set(posixAbs, idx);
              imgImports.push(posixAbs);
            }
            return `__SYSCRAFT_IMG_${idx}__${resolved.suffix}`;
          },
        });

        const importStatements = imgImports
          .map((assetPath, idx) => `import __img${idx} from ${JSON.stringify(assetPath)};`)
          .join('\n');

        const htmlExpr =
          imgImports.length > 0
            ? `${JSON.stringify(compiled.html)}.replace(/__SYSCRAFT_IMG_(\\d+)__/g, (_, i) => __imgs[Number(i)] ?? '')`
            : JSON.stringify(compiled.html);

        const imgsArray =
          imgImports.length > 0
            ? `const __imgs = [${imgImports.map((_, idx) => `__img${idx}`).join(', ')}];`
            : '';

        return [
          importStatements,
          imgsArray,
          `export const toc = ${JSON.stringify(compiled.toc)};`,
          `export const hasMath = ${JSON.stringify(compiled.hasMath)};`,
          `export const html = ${htmlExpr};`,
          `export default { html, toc, hasMath };`,
        ]
          .filter(Boolean)
          .join('\n');
      }

      return null;
    },

    configureServer(server) {
      const contentDir = path.join(rootDir, 'content');
      const invalidateManifest = (changedPath: string) => {
        if (!changedPath.toLowerCase().endsWith('.md')) return;
        const manifestMod = server.moduleGraph.getModuleById(RESOLVED_MANIFEST_ID);
        if (manifestMod) server.moduleGraph.invalidateModule(manifestMod);
        server.ws.send({ type: 'full-reload' });
      };
      server.watcher.on('add', (p) => {
        if (p.startsWith(contentDir)) invalidateManifest(p);
      });
      server.watcher.on('unlink', (p) => {
        if (p.startsWith(contentDir)) invalidateManifest(p);
      });
    },

    handleHotUpdate({ file, server }) {
      const contentDir = path.join(rootDir, 'content');
      if (!file.startsWith(contentDir) || !file.toLowerCase().endsWith('.md')) return;

      const slug = path.basename(file).replace(/\.md$/i, '');
      const invalidated = [];
      const manifestMod = server.moduleGraph.getModuleById(RESOLVED_MANIFEST_ID);
      if (manifestMod) {
        server.moduleGraph.invalidateModule(manifestMod);
        invalidated.push(manifestMod);
      }
      const postMod = server.moduleGraph.getModuleById(`${RESOLVED_POST_PREFIX}${slug}`);
      if (postMod) {
        server.moduleGraph.invalidateModule(postMod);
        invalidated.push(postMod);
      }
      return invalidated;
    },

    transformIndexHtml: {
      order: 'post',
      handler(_html, ctx) {
        if (isSingleFile || !ctx.bundle) return;
        const interLatinFont = Object.keys(ctx.bundle).find((key) =>
          /^assets\/inter-latin-var-.*\.woff2$/.test(key),
        );
        if (!interLatinFont) return;
        return [
          {
            tag: 'link',
            attrs: {
              rel: 'preload',
              as: 'font',
              type: 'font/woff2',
              href: `/${interLatinFont}`,
              crossorigin: '',
            },
            injectTo: 'head',
          },
        ];
      },
    },
  };
}
