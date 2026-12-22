import type { PostManifestRecord } from 'virtual:syscrafts-manifest/zh';
import type { PillarId } from './brand';
import type { Locale } from '../lib/i18n';
import type { RenderedMarkdown } from '../lib/markdown';

export type Post = PostManifestRecord;

export interface KeywordStat {
  name: string;
  count: number;
}

interface ManifestModule {
  ALL_POST_RECORDS: readonly Post[];
  POST_LOADERS: Readonly<Record<string, () => Promise<RenderedMarkdown>>>;
}

interface LocaleManifestData {
  records: readonly Post[];
  loaders: Readonly<Record<string, () => Promise<RenderedMarkdown>>>;
  keywords: readonly KeywordStat[];
  bySlug: ReadonlyMap<string, Post>;
  byCategory: ReadonlyMap<PillarId, readonly Post[]>;
}

const EMPTY_POSTS: readonly Post[] = [];
const EMPTY_KEYWORDS: readonly KeywordStat[] = [];

const manifestCache: Partial<Record<Locale, LocaleManifestData>> = {};
const pendingManifestCache: Partial<Record<Locale, Promise<LocaleManifestData>>> = {};

const searchIndexCache: Partial<Record<Locale, Readonly<Record<string, string>>>> = {};
const pendingSearchCache: Partial<Record<Locale, Promise<Readonly<Record<string, string>>>>> = {};

export function getKeywordsForPosts(posts: readonly Post[], locale: Locale = 'zh'): KeywordStat[] {
  const counts = new Map<string, number>();
  for (const post of posts) {
    for (const kw of post.keywords) {
      counts.set(kw, (counts.get(kw) ?? 0) + 1);
    }
  }
  const sortLocale = locale === 'en' ? 'en-US' : 'zh-CN';
  return Array.from(counts.entries())
    .map(([name, count]) => ({ name, count }))
    .sort((a, b) => b.count - a.count || a.name.localeCompare(b.name, sortLocale));
}

function buildLocaleManifestData(mod: ManifestModule, locale: Locale): LocaleManifestData {
  const records = mod.ALL_POST_RECORDS;
  const bySlug = new Map<string, Post>();
  const byCategoryMutable = new Map<PillarId, Post[]>();

  for (const post of records) {
    bySlug.set(post.slug, post);
    const list = byCategoryMutable.get(post.category);
    if (list) {
      list.push(post);
    } else {
      byCategoryMutable.set(post.category, [post]);
    }
  }

  return {
    records,
    loaders: mod.POST_LOADERS,
    keywords: getKeywordsForPosts(records, locale),
    bySlug,
    byCategory: byCategoryMutable,
  };
}

export function ensureLocaleManifest(locale: Locale): Promise<LocaleManifestData> {
  const existing = manifestCache[locale];
  if (existing) return Promise.resolve(existing);

  const inflight = pendingManifestCache[locale];
  if (inflight) return inflight;

  const loader: Promise<ManifestModule> =
    locale === 'en'
      ? import('virtual:syscrafts-manifest/en')
      : import('virtual:syscrafts-manifest/zh');

  const pending = loader
    .then((mod) => {
      const data = buildLocaleManifestData(mod, locale);
      manifestCache[locale] = data;
      delete pendingManifestCache[locale];
      return data;
    })
    .catch((err) => {
      delete pendingManifestCache[locale];
      throw err;
    });

  pendingManifestCache[locale] = pending;
  return pending;
}

export function getPostsForLocale(locale: Locale): readonly Post[] {
  return manifestCache[locale]?.records ?? EMPTY_POSTS;
}

export function getKeywordsForLocale(locale: Locale): readonly KeywordStat[] {
  return manifestCache[locale]?.keywords ?? EMPTY_KEYWORDS;
}

export function getPostBySlug(slug: string, locale: Locale = 'zh'): Post | undefined {
  return manifestCache[locale]?.bySlug.get(slug);
}

export function getPostsByCategory(category: PillarId, locale: Locale = 'zh'): readonly Post[] {
  return manifestCache[locale]?.byCategory.get(category) ?? EMPTY_POSTS;
}

export function getCachedSearchIndex(
  locale: Locale,
): Readonly<Record<string, string>> | undefined {
  return searchIndexCache[locale];
}

export function loadSearchIndex(locale: Locale): Promise<Readonly<Record<string, string>>> {
  const existing = searchIndexCache[locale];
  if (existing) return Promise.resolve(existing);

  const inflight = pendingSearchCache[locale];
  if (inflight) return inflight;

  const loader =
    locale === 'en'
      ? import('virtual:syscrafts-search/en')
      : import('virtual:syscrafts-search/zh');

  const pending = loader
    .then((mod) => {
      searchIndexCache[locale] = mod.POST_SEARCH_INDEX;
      delete pendingSearchCache[locale];
      return mod.POST_SEARCH_INDEX;
    })
    .catch((err) => {
      delete pendingSearchCache[locale];
      throw err;
    });

  pendingSearchCache[locale] = pending;
  return pending;
}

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

function makeRenderKey(contentLocale: Locale, slug: string): string {
  return `${contentLocale}:${slug}`;
}

let articleReaderPrefetched = false;

export function prefetchArticleReader(): void {
  if (articleReaderPrefetched) return;
  articleReaderPrefetched = true;
  void import('../components/ArticleReader');
}

function startPostLoad(
  manifest: LocaleManifestData,
  slug: string,
  requestedLocale: Locale,
): Promise<RenderedMarkdown> | null {
  const post = manifest.bySlug.get(slug);
  const contentLocale: Locale = post ? post.locale : requestedLocale;
  const cacheKey = makeRenderKey(contentLocale, slug);

  const existing = renderedCache.get(cacheKey);
  if (existing) return Promise.resolve(existing);

  const inflight = pendingRenderCache.get(cacheKey);
  if (inflight) return inflight;

  const loader = manifest.loaders[slug];
  if (!loader) return null;

  const pending = loader()
    .then((mod) => {
      const result: RenderedMarkdown = { html: mod.html, toc: mod.toc, hasMath: mod.hasMath };
      renderedCache.set(cacheKey, result);
      pendingRenderCache.delete(cacheKey);
      return result;
    })
    .catch((err) => {
      pendingRenderCache.delete(cacheKey);
      throw err;
    });
  pendingRenderCache.set(cacheKey, pending);
  return pending;
}

export function prefetchPost(slug?: string, locale: Locale = 'zh'): void {
  prefetchArticleReader();
  if (!slug) return;
  const manifest = manifestCache[locale];
  if (manifest) {
    void startPostLoad(manifest, slug, locale)?.catch(() => {});
    return;
  }
  void ensureLocaleManifest(locale)
    .then((loaded) => startPostLoad(loaded, slug, locale))
    .catch(() => {});
}

export function prefetchLocale(targetLocale: Locale, activeSlug?: string): void {
  void ensureLocaleManifest(targetLocale)
    .then((loaded) => {
      if (activeSlug) {
        return startPostLoad(loaded, activeSlug, targetLocale);
      }
      return null;
    })
    .catch(() => {});
}

/** @deprecated Use prefetchPost(slug, locale) instead. Kept for backwards compatibility. */
export function prefetchMarkdownEngine(): void {
  prefetchArticleReader();
}

export function getCachedRender(slug: string, locale: Locale = 'zh'): RenderedMarkdown | undefined {
  const post = getPostBySlug(slug, locale);
  const contentLocale: Locale = post ? post.locale : locale;
  return renderedCache.get(makeRenderKey(contentLocale, slug));
}

export async function loadRenderedPost(
  post: Post,
  locale: Locale = post.locale,
): Promise<RenderedMarkdown> {
  const cacheKey = makeRenderKey(post.locale, post.slug);
  const existing = renderedCache.get(cacheKey);
  if (existing) return existing;

  const inflight = pendingRenderCache.get(cacheKey);
  if (inflight) return inflight;

  const manifest = await ensureLocaleManifest(locale);
  const pending = startPostLoad(manifest, post.slug, locale);
  if (!pending) {
    return {
      html: locale === 'en' ? '<p>Article content not found.</p>' : '<p>未找到该文章内容。</p>',
      toc: [],
    };
  }
  return pending;
}

export function formatDisplayDate(isoDate: string): string {
  return isoDate.replace(/-/g, '.');
}
