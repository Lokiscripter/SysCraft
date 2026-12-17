import { ALL_POST_RECORDS, POST_LOADERS } from 'virtual:syscrafts-manifest';
import type { PillarId } from './brand';
import type { RenderedMarkdown } from '../lib/markdown';

export interface Post {
  slug: string;
  filePath: string;
  title: string;
  subtitle: string;
  date: string;
  updated: string;
  category: PillarId;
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

export interface KeywordStat {
  name: string;
  count: number;
}

export const ALL_POSTS: readonly Post[] = ALL_POST_RECORDS;

export function getKeywordsForPosts(posts: readonly Post[]): KeywordStat[] {
  const counts = new Map<string, number>();
  for (const post of posts) {
    for (const kw of post.keywords) {
      counts.set(kw, (counts.get(kw) ?? 0) + 1);
    }
  }
  return Array.from(counts.entries())
    .map(([name, count]) => ({ name, count }))
    .sort((a, b) => b.count - a.count || a.name.localeCompare(b.name, 'zh-CN'));
}

export const ALL_KEYWORDS: readonly KeywordStat[] = getKeywordsForPosts(ALL_POSTS);

function normalizeRelativePath(baseFilePath: string, relativePath: string): string {
  const dirParts = baseFilePath.split('/').slice(0, -1);
  const relParts = relativePath.split('/');
  const resolved = [...dirParts];

  for (const part of relParts) {
    if (!part || part === '.') continue;
    if (part === '..') {
      resolved.pop();
    } else {
      resolved.push(part);
    }
  }
  return resolved.join('/');
}

const contentInteractiveModules = import.meta.glob('../../content/**/assets/*.html', {
  query: '?raw',
  import: 'default',
}) as Record<string, () => Promise<string>>;

const CONTENT_INTERACTIVE_MAP = new Map<string, () => Promise<string>>(
  Object.entries(contentInteractiveModules).map(([rawKey, loader]) => [
    rawKey.replace(/^\.\.\/\.\.\//, ''),
    loader,
  ]),
);

const interactiveHtmlCache = new Map<string, Promise<string>>();

export function resolvePostInteractivePath(
  postFilePath: string,
  rawHref: string,
): string | null {
  const trimmed = rawHref.trim();
  if (!trimmed) return null;
  if (/^(?:https?:|data:|blob:|\/\/|#)/i.test(trimmed)) {
    return null;
  }

  const suffixMatch = trimmed.match(/^([^?#]+)([?#].*)?$/);
  const pathPart = suffixMatch?.[1] ?? trimmed;

  const lookupKey = (candidatePath: string): string | null => {
    if (CONTENT_INTERACTIVE_MAP.has(candidatePath)) return candidatePath;
    try {
      const decoded = decodeURIComponent(candidatePath);
      if (decoded !== candidatePath && CONTENT_INTERACTIVE_MAP.has(decoded)) {
        return decoded;
      }
    } catch {
      // Ignore malformed URI sequences
    }
    return null;
  };

  if (pathPart.startsWith('/')) {
    return lookupKey(pathPart.replace(/^\/+/, ''));
  }

  const normalized = normalizeRelativePath(postFilePath, pathPart);
  return lookupKey(normalized) ?? lookupKey(pathPart);
}

export async function loadPostInteractiveHtml(
  postFilePath: string,
  rawHref: string,
): Promise<string | null> {
  const resolvedPath = resolvePostInteractivePath(postFilePath, rawHref);
  if (!resolvedPath) return null;

  const cached = interactiveHtmlCache.get(resolvedPath);
  if (cached) return cached;

  const loader = CONTENT_INTERACTIVE_MAP.get(resolvedPath);
  if (!loader) return null;

  const pending = loader().catch((err) => {
    interactiveHtmlCache.delete(resolvedPath);
    throw err;
  });
  interactiveHtmlCache.set(resolvedPath, pending);
  return pending;
}

const renderedCache = new Map<string, RenderedMarkdown>();
const pendingRenderCache = new Map<string, Promise<RenderedMarkdown>>();

let articleReaderPrefetched = false;

export function prefetchArticleReader(): void {
  if (articleReaderPrefetched) return;
  articleReaderPrefetched = true;
  void import('../components/ArticleReader');
}

export function prefetchPost(slug?: string): void {
  prefetchArticleReader();
  if (!slug || renderedCache.has(slug) || pendingRenderCache.has(slug)) return;
  const loader = POST_LOADERS[slug];
  if (!loader) return;
  const pending = loader()
    .then((mod) => {
      const result: RenderedMarkdown = { html: mod.html, toc: mod.toc, hasMath: mod.hasMath };
      renderedCache.set(slug, result);
      pendingRenderCache.delete(slug);
      return result;
    })
    .catch((err) => {
      pendingRenderCache.delete(slug);
      throw err;
    });
  pendingRenderCache.set(slug, pending);
}

/** @deprecated Use prefetchPost(slug) instead. Kept for backwards compatibility. */
export function prefetchMarkdownEngine(): void {
  prefetchArticleReader();
}

export function getCachedRender(slug: string): RenderedMarkdown | undefined {
  return renderedCache.get(slug);
}

export async function loadRenderedPost(post: Post): Promise<RenderedMarkdown> {
  const existing = renderedCache.get(post.slug);
  if (existing) return existing;

  const inflight = pendingRenderCache.get(post.slug);
  if (inflight) return inflight;

  const loader = POST_LOADERS[post.slug];
  if (!loader) {
    return { html: '<p>未找到该文章内容。</p>', toc: [] };
  }

  const pending = loader()
    .then((mod) => {
      const result: RenderedMarkdown = { html: mod.html, toc: mod.toc, hasMath: mod.hasMath };
      renderedCache.set(post.slug, result);
      pendingRenderCache.delete(post.slug);
      return result;
    })
    .catch((err) => {
      pendingRenderCache.delete(post.slug);
      throw err;
    });
  pendingRenderCache.set(post.slug, pending);
  return pending;
}

export function getPostBySlug(slug: string): Post | undefined {
  return ALL_POSTS.find((post) => post.slug === slug);
}

export function getPostsByCategory(category: PillarId): Post[] {
  return ALL_POSTS.filter((post) => post.category === category);
}

export function formatDisplayDate(isoDate: string): string {
  return isoDate.replace(/-/g, '.');
}
