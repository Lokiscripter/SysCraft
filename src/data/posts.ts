import { PILLAR_MAP, type PillarId } from './brand';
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
  draft: boolean;
  readingMinutes: number;
  wordCount: number;
  rawBody: string;
  searchText: string;
}

export interface KeywordStat {
  name: string;
  count: number;
}

interface FrontmatterResult {
  data: Record<string, string | boolean | string[]>;
  body: string;
}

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

function parseFrontmatter(raw: string): FrontmatterResult {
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

function extractHeadingKeywords(body: string): string {
  const matches = body.match(/^#{2,3}\s+(.+)$/gm);
  if (!matches) return '';
  return matches.map((line) => line.replace(/^#{2,3}\s+/, '').trim()).join(' ');
}

function estimateReadingTime(text: string): { minutes: number; words: number } {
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

function inferCategoryFromPath(filePath: string): PillarId {
  const segments = filePath.split('/');
  const folder = segments[segments.length - 2];
  if (folder && folder in PILLAR_MAP) {
    return folder as PillarId;
  }
  return 'craft-notes';
}

const rawModules = import.meta.glob('../../content/**/*.md', {
  query: '?raw',
  import: 'default',
  eager: true,
}) as Record<string, string>;

export const ALL_POSTS: readonly Post[] = Object.entries(rawModules)
  .map(([filePath, rawContent]) => {
    const { data, body } = parseFrontmatter(rawContent);
    const filename = filePath.split('/').pop() ?? 'untitled.md';
    const slug = filename.replace(/\.md$/i, '');

    const rawCategory = typeof data.category === 'string' ? data.category : '';
    const category: PillarId =
      rawCategory in PILLAR_MAP ? (rawCategory as PillarId) : inferCategoryFromPath(filePath);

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
    const draft = data.draft === true;

    const { minutes, words } = estimateReadingTime(body);
    const pillar = PILLAR_MAP[category];
    const headings = extractHeadingKeywords(body);

    return {
      slug,
      filePath: filePath.replace(/^\.\.\/\.\.\//, ''),
      title,
      subtitle,
      date,
      updated,
      category,
      keywords,
      summary,
      featured,
      draft,
      readingMinutes: minutes,
      wordCount: words,
      rawBody: body,
      searchText: `${title} ${subtitle} ${summary} ${pillar.name} ${pillar.zhLabel} ${keywords.join(' ')} ${headings}`.toLowerCase(),
    };
  })
  .filter((post) => !post.draft)
  .sort((a, b) => (a.date < b.date ? 1 : a.date > b.date ? -1 : 0));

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

const contentImageModules = import.meta.glob(
  '../../content/**/*.{png,jpg,jpeg,webp,gif,svg,avif,PNG,JPG,JPEG,WEBP,GIF,SVG,AVIF}',
  {
    eager: true,
    import: 'default',
  },
) as Record<string, string>;

const CONTENT_IMAGE_MAP = new Map<string, string>(
  Object.entries(contentImageModules).map(([rawKey, url]) => [
    rawKey.replace(/^\.\.\/\.\.\//, ''),
    url,
  ]),
);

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

export function resolvePostImage(postFilePath: string, rawHref: string): string {
  const trimmed = rawHref.trim();
  if (!trimmed) return trimmed;
  if (/^(?:https?:|data:|blob:|\/\/|#)/i.test(trimmed)) {
    return trimmed;
  }

  const suffixMatch = trimmed.match(/^([^?#]+)([?#].*)?$/);
  const pathPart = suffixMatch?.[1] ?? trimmed;
  const suffix = suffixMatch?.[2] ?? '';

  const lookup = (candidatePath: string): string | undefined => {
    const direct = CONTENT_IMAGE_MAP.get(candidatePath);
    if (direct) return direct;
    try {
      const decoded = decodeURIComponent(candidatePath);
      if (decoded !== candidatePath) {
        return CONTENT_IMAGE_MAP.get(decoded);
      }
    } catch {
      // Ignore malformed URI sequences
    }
    return undefined;
  };

  if (pathPart.startsWith('/')) {
    const fromRoot = lookup(pathPart.replace(/^\/+/, ''));
    return fromRoot ? `${fromRoot}${suffix}` : trimmed;
  }

  const normalized = normalizeRelativePath(postFilePath, pathPart);
  const resolved = lookup(normalized);
  return resolved ? `${resolved}${suffix}` : trimmed;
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
let markdownModulePromise: Promise<typeof import('../lib/markdown')> | null = null;

function loadMarkdownModule() {
  if (!markdownModulePromise) {
    markdownModulePromise = import('../lib/markdown');
  }
  return markdownModulePromise;
}

export function prefetchMarkdownEngine(): void {
  void loadMarkdownModule();
}

export function getCachedRender(slug: string): RenderedMarkdown | undefined {
  return renderedCache.get(slug);
}

export async function loadRenderedPost(post: Post): Promise<RenderedMarkdown> {
  const existing = renderedCache.get(post.slug);
  if (existing) return existing;

  const { renderMarkdown } = await loadMarkdownModule();
  const result = renderMarkdown(post.rawBody, {
    resolveImage: (href) => resolvePostImage(post.filePath, href),
  });
  renderedCache.set(post.slug, result);
  return result;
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
