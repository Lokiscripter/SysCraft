import fs from 'node:fs';
import path from 'node:path';
import type { HtmlTagDescriptor, ModuleNode, Plugin, ViteDevServer } from 'vite';
import {
  discoverContent,
  extractCanonicalSlug,
  isEnglishMarkdownFile,
  parseFrontmatter,
  toPosixPath,
  type DiscoveredContent,
  type DiscoveredLocalePost,
  type Locale,
} from './content-discovery.ts';
import { compileMarkdown } from './markdown-compiler.ts';

const MANIFEST_ZH_ID = 'virtual:syscrafts-manifest/zh';
const MANIFEST_EN_ID = 'virtual:syscrafts-manifest/en';
const SEARCH_ZH_ID = 'virtual:syscrafts-search/zh';
const SEARCH_EN_ID = 'virtual:syscrafts-search/en';
const POST_ZH_PREFIX = 'virtual:syscrafts-post/zh/';
const POST_EN_PREFIX = 'virtual:syscrafts-post/en/';

const RESOLVED_MANIFEST_ZH_ID = `\0${MANIFEST_ZH_ID}`;
const RESOLVED_MANIFEST_EN_ID = `\0${MANIFEST_EN_ID}`;
const RESOLVED_SEARCH_ZH_ID = `\0${SEARCH_ZH_ID}`;
const RESOLVED_SEARCH_EN_ID = `\0${SEARCH_EN_ID}`;
const RESOLVED_POST_ZH_PREFIX = `\0${POST_ZH_PREFIX}`;
const RESOLVED_POST_EN_PREFIX = `\0${POST_EN_PREFIX}`;

const EN_PAGE_TITLE = "Syscrafts · Zuming's Systems Engineering Notes";
const EN_PAGE_DESCRIPTION =
  'Engineering notes on AI Systems, Model Architecture, Pre-Training, Post-Training, Inference, and Kernels by Zuming (Jamlee).';

interface BundleItemLike {
  type: string;
  fileName: string;
  isEntry?: boolean;
  facadeModuleId?: string | null;
  moduleIds?: string[];
  source?: string | Uint8Array;
}

function resolveLocalAssetPath(
  rootDir: string,
  mdAbsPath: string,
  rawHref: string,
): { absPath: string; suffix: string } | null {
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

function serializeManifestModule(posts: readonly DiscoveredLocalePost[], locale: Locale): string {
  const records = posts.map(({ absPath: _abs, searchText: _search, ...meta }) => meta);
  const loaderLines = posts
    .map((p) => {
      const targetPrefix = locale === 'en' && p.hasEn ? POST_EN_PREFIX : POST_ZH_PREFIX;
      return `  ${JSON.stringify(p.slug)}: () => import(${JSON.stringify(`${targetPrefix}${p.slug}`)}),`;
    })
    .join('\n');

  return [
    `export const ALL_POST_RECORDS = ${JSON.stringify(records)};`,
    `export const POST_LOADERS = {\n${loaderLines}\n};`,
  ].join('\n\n');
}

function serializeSearchModule(posts: readonly DiscoveredLocalePost[]): string {
  const index: Record<string, string> = {};
  for (const post of posts) {
    index[post.slug] = post.searchText;
  }
  return `export const POST_SEARCH_INDEX = ${JSON.stringify(index)};`;
}

function findChunkByModuleId(
  bundle: Record<string, BundleItemLike>,
  targetModuleId: string,
): string | null {
  for (const item of Object.values(bundle)) {
    if (item.type !== 'chunk' || item.isEntry) continue;
    if (
      item.facadeModuleId === targetModuleId ||
      (Array.isArray(item.moduleIds) && item.moduleIds.includes(targetModuleId))
    ) {
      return item.fileName;
    }
  }
  return null;
}

function escapeRegExp(raw: string): string {
  return raw.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function buildEnIndexHtml(
  zhHtml: string,
  options: {
    siteUrl: string;
    manifestZhFile: string | null;
    manifestEnFile: string | null;
  },
): string {
  const origin = options.siteUrl.replace(/\/+$/, '');
  const enCanonical = `${origin}/en`;
  let html = zhHtml;

  html = html.replace(/<html\b([^>]*)>/i, (_full, attrs: string) => {
    const cleaned = attrs
      .replace(/\s+lang\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)/gi, '')
      .replace(/\s+data-lang\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)/gi, '');
    return `<html${cleaned} lang="en" data-lang="en">`;
  });

  html = html.replace(/<title>[\s\S]*?<\/title>/i, `<title>${EN_PAGE_TITLE}</title>`);

  html = html.replace(
    /<meta\b[^>]*\bname=["']description["'][^>]*>/i,
    `<meta name="description" content="${EN_PAGE_DESCRIPTION}" />`,
  );

  html = html.replace(
    /<meta\b[^>]*\bproperty=["']og:title["'][^>]*>/i,
    `<meta property="og:title" content="${EN_PAGE_TITLE}" />`,
  );

  html = html.replace(
    /<meta\b[^>]*\bproperty=["']og:description["'][^>]*>/i,
    `<meta property="og:description" content="${EN_PAGE_DESCRIPTION}" />`,
  );

  html = html.replace(
    /<meta\b[^>]*\bproperty=["']og:url["'][^>]*>/i,
    `<meta property="og:url" content="${enCanonical}" />`,
  );

  // Strip non-RSS hreflang links so we can emit a clean reciprocal set
  html = html.replace(
    /[ \t]*<link\b(?![^>]*\btype=["']application\/rss\+xml["'])[^>]*\brel=["']alternate["'][^>]*\bhreflang=["'](?:zh-CN|en|x-default)["'][^>]*>\s*/gi,
    '',
  );

  const canonicalAndHreflang = [
    `<link rel="canonical" href="${enCanonical}" />`,
    `    <link rel="alternate" hreflang="zh-CN" href="${origin}/" />`,
    `    <link rel="alternate" hreflang="en" href="${enCanonical}" />`,
    `    <link rel="alternate" hreflang="x-default" href="${origin}/" />`,
  ].join('\n');

  if (/<link\b[^>]*\brel=["']canonical["'][^>]*>/i.test(html)) {
    html = html.replace(/<link\b[^>]*\brel=["']canonical["'][^>]*>/i, canonicalAndHreflang);
  } else {
    html = html.replace(/<\/head>/i, `    ${canonicalAndHreflang}\n  </head>`);
  }

  // Ensure both ZH and EN RSS links exist
  if (!/href=["']\/rss-en\.xml["']/i.test(html)) {
    const enRssTag =
      '    <link rel="alternate" type="application/rss+xml" hreflang="en" title="Syscrafts (English)" href="/rss-en.xml" />';
    if (/<link\b[^>]*href=["']\/rss\.xml["'][^>]*>/i.test(html)) {
      html = html.replace(
        /(<link\b[^>]*href=["']\/rss\.xml["'][^>]*>)/i,
        `$1\n${enRssTag}`,
      );
    } else {
      html = html.replace(/<\/head>/i, `${enRssTag}\n  </head>`);
    }
  }

  // Swap modulepreload from manifest/zh to manifest/en
  if (options.manifestZhFile) {
    const zhPreloadRe = new RegExp(
      `[ \\t]*<link\\b[^>]*\\brel=["']modulepreload["'][^>]*\\bhref=["']\\.?\\/${escapeRegExp(options.manifestZhFile)}["'][^>]*>\\s*`,
      'gi',
    );
    html = html.replace(zhPreloadRe, '');
  }

  if (options.manifestEnFile) {
    const enPreloadHref = `/${options.manifestEnFile}`;
    const hasEnPreload = new RegExp(
      `<link\\b[^>]*\\brel=["']modulepreload["'][^>]*\\bhref=["']${escapeRegExp(enPreloadHref)}["'][^>]*>`,
      'i',
    ).test(html);
    if (!hasEnPreload) {
      html = html.replace(
        /<\/head>/i,
        `    <link rel="modulepreload" crossorigin href="${enPreloadHref}" />\n  </head>`,
      );
    }
  }

  return html;
}

export interface SyscraftsPostsPluginOptions {
  isSingleFile?: boolean;
  siteUrl?: string;
}

export function syscraftsPostsPlugin(options: SyscraftsPostsPluginOptions = {}): Plugin {
  const isSingleFile = options.isSingleFile === true;
  const siteUrl = (options.siteUrl || process.env.SITE_URL || 'https://syscrafts.dev').replace(
    /\/+$/,
    '',
  );
  let rootDir = process.cwd();
  let cachedContent: DiscoveredContent | null = null;

  const refreshIndex = (): DiscoveredContent => {
    cachedContent = discoverContent(rootDir);
    return cachedContent;
  };

  const getIndex = (): DiscoveredContent => cachedContent ?? refreshIndex();

  const invalidateVirtualIndexModules = (server: ViteDevServer): ModuleNode[] => {
    const invalidated: ModuleNode[] = [];
    for (const id of [
      RESOLVED_MANIFEST_ZH_ID,
      RESOLVED_MANIFEST_EN_ID,
      RESOLVED_SEARCH_ZH_ID,
      RESOLVED_SEARCH_EN_ID,
    ]) {
      const mod = server.moduleGraph.getModuleById(id);
      if (mod) {
        server.moduleGraph.invalidateModule(mod);
        invalidated.push(mod);
      }
    }
    return invalidated;
  };

  return {
    name: 'syscrafts-posts',

    configResolved(config) {
      rootDir = config.root;
    },

    resolveId(id) {
      if (id === MANIFEST_ZH_ID) return RESOLVED_MANIFEST_ZH_ID;
      if (id === MANIFEST_EN_ID) return RESOLVED_MANIFEST_EN_ID;
      if (id === SEARCH_ZH_ID) return RESOLVED_SEARCH_ZH_ID;
      if (id === SEARCH_EN_ID) return RESOLVED_SEARCH_EN_ID;
      if (id.startsWith(POST_ZH_PREFIX) || id.startsWith(POST_EN_PREFIX)) {
        return `\0${id}`;
      }
      return null;
    },

    load(id) {
      if (id === RESOLVED_MANIFEST_ZH_ID) {
        const content = refreshIndex();
        return serializeManifestModule(content.zhPosts, 'zh');
      }

      if (id === RESOLVED_MANIFEST_EN_ID) {
        const content = refreshIndex();
        return serializeManifestModule(content.enPosts, 'en');
      }

      if (id === RESOLVED_SEARCH_ZH_ID) {
        const content = refreshIndex();
        return serializeSearchModule(content.zhPosts);
      }

      if (id === RESOLVED_SEARCH_EN_ID) {
        const content = refreshIndex();
        return serializeSearchModule(content.enPosts);
      }

      const isZhPost = id.startsWith(RESOLVED_POST_ZH_PREFIX);
      const isEnPost = id.startsWith(RESOLVED_POST_EN_PREFIX);
      if (isZhPost || isEnPost) {
        const locale: Locale = isEnPost ? 'en' : 'zh';
        const slug = id.slice(
          isEnPost ? RESOLVED_POST_EN_PREFIX.length : RESOLVED_POST_ZH_PREFIX.length,
        );

        let index = getIndex();
        let absPath = isEnPost ? index.enSlugToFile.get(slug) : index.zhSlugToFile.get(slug);
        if (!absPath) {
          index = refreshIndex();
          absPath = isEnPost ? index.enSlugToFile.get(slug) : index.zhSlugToFile.get(slug);
        }
        if (!absPath || !fs.existsSync(absPath)) {
          throw new Error(`[syscrafts-posts] Post not found for ${locale} slug "${slug}"`);
        }

        this.addWatchFile(absPath);

        const raw = fs.readFileSync(absPath, 'utf-8');
        const { body } = parseFrontmatter(raw);

        const imgImports: string[] = [];
        const imgKeyToIdx = new Map<string, number>();

        const compiled = compileMarkdown(body, {
          locale,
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
      const invalidateOnFsChange = (changedPath: string) => {
        if (!changedPath.toLowerCase().endsWith('.md')) return;
        cachedContent = null;
        invalidateVirtualIndexModules(server);

        const slug = extractCanonicalSlug(changedPath);
        const postPrefix = isEnglishMarkdownFile(changedPath)
          ? RESOLVED_POST_EN_PREFIX
          : RESOLVED_POST_ZH_PREFIX;
        const postMod = server.moduleGraph.getModuleById(`${postPrefix}${slug}`);
        if (postMod) {
          server.moduleGraph.invalidateModule(postMod);
        }
        server.ws.send({ type: 'full-reload' });
      };

      server.watcher.on('add', (p) => {
        if (p.startsWith(contentDir)) invalidateOnFsChange(p);
      });
      server.watcher.on('unlink', (p) => {
        if (p.startsWith(contentDir)) invalidateOnFsChange(p);
      });
    },

    handleHotUpdate({ file, server }) {
      const contentDir = path.join(rootDir, 'content');
      if (!file.startsWith(contentDir) || !file.toLowerCase().endsWith('.md')) return;

      cachedContent = null;
      const slug = extractCanonicalSlug(file);
      const isEn = isEnglishMarkdownFile(file);
      const invalidated = invalidateVirtualIndexModules(server);

      const postMod = server.moduleGraph.getModuleById(
        `${isEn ? RESOLVED_POST_EN_PREFIX : RESOLVED_POST_ZH_PREFIX}${slug}`,
      );
      if (postMod) {
        server.moduleGraph.invalidateModule(postMod);
        invalidated.push(postMod);
      }
      return invalidated;
    },

    transformIndexHtml: {
      order: 'post',
      handler(html, ctx) {
        if (isSingleFile || !ctx.bundle) return;
        const tags: HtmlTagDescriptor[] = [];

        const interLatinFont = Object.keys(ctx.bundle).find((key) =>
          /^assets\/inter-latin-var-.*\.woff2$/.test(key),
        );
        if (interLatinFont) {
          tags.push({
            tag: 'link',
            attrs: {
              rel: 'preload',
              as: 'font',
              type: 'font/woff2',
              href: `/${interLatinFont}`,
              crossorigin: '',
            },
            injectTo: 'head',
          });
        }

        const manifestZhChunk = findChunkByModuleId(
          ctx.bundle as unknown as Record<string, BundleItemLike>,
          RESOLVED_MANIFEST_ZH_ID,
        );
        if (manifestZhChunk) {
          tags.push({
            tag: 'link',
            attrs: {
              rel: 'modulepreload',
              crossorigin: '',
              href: `/${manifestZhChunk}`,
            },
            injectTo: 'head',
          });
        }

        if (!/hreflang=["']x-default["']/i.test(html)) {
          tags.push(
            {
              tag: 'link',
              attrs: { rel: 'alternate', hreflang: 'zh-CN', href: `${siteUrl}/` },
              injectTo: 'head',
            },
            {
              tag: 'link',
              attrs: { rel: 'alternate', hreflang: 'en', href: `${siteUrl}/en` },
              injectTo: 'head',
            },
            {
              tag: 'link',
              attrs: { rel: 'alternate', hreflang: 'x-default', href: `${siteUrl}/` },
              injectTo: 'head',
            },
          );
        }

        return tags.length > 0 ? tags : undefined;
      },
    },

    generateBundle: {
      order: 'post',
      handler(_outputOptions, bundle) {
        if (isSingleFile) return;
        const typedBundle = bundle as unknown as Record<string, BundleItemLike>;
        const indexAsset = typedBundle['index.html'];
        if (!indexAsset || indexAsset.type !== 'asset' || typeof indexAsset.source !== 'string') {
          return;
        }

        const manifestZhFile = findChunkByModuleId(typedBundle, RESOLVED_MANIFEST_ZH_ID);
        const manifestEnFile = findChunkByModuleId(typedBundle, RESOLVED_MANIFEST_EN_ID);
        const enHtml = buildEnIndexHtml(indexAsset.source, {
          siteUrl,
          manifestZhFile,
          manifestEnFile,
        });

        this.emitFile({
          type: 'asset',
          fileName: 'en/index.html',
          source: enHtml,
        });
      },
    },
  };
}
