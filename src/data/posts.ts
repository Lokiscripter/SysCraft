import { DIATAXIS_MAP, PILLAR_MAP, type DiataxisType, type PillarId } from './brand';
import type { RenderedMarkdown } from '../lib/markdown';

export interface Post {
  slug: string;
  filePath: string;
  title: string;
  subtitle: string;
  date: string;
  updated: string;
  category: PillarId;
  docType: DiataxisType;
  summary: string;
  featured: boolean;
  draft: boolean;
  readingMinutes: number;
  wordCount: number;
  rawBody: string;
  searchText: string;
}

interface FrontmatterResult {
  data: Record<string, string | boolean>;
  body: string;
}

function parseFrontmatter(raw: string): FrontmatterResult {
  const normalized = raw.replace(/\r\n/g, '\n');
  const match = normalized.match(/^---\n([\s\S]*?)\n---\n?([\s\S]*)$/);
  if (!match) {
    return { data: {}, body: normalized.trim() };
  }

  const yamlBlock = match[1];
  const body = match[2].trim();
  const data: Record<string, string | boolean> = {};

  for (const line of yamlBlock.split('\n')) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith('#')) continue;
    const colonIdx = trimmed.indexOf(':');
    if (colonIdx === -1) continue;

    const key = trimmed.slice(0, colonIdx).trim();
    let val = trimmed.slice(colonIdx + 1).trim();

    if ((val.startsWith('"') && val.endsWith('"')) || (val.startsWith("'") && val.endsWith("'"))) {
      val = val.slice(1, -1);
    }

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

    const rawDocType =
      typeof data.docType === 'string'
        ? data.docType
        : typeof data.type === 'string'
          ? data.type
          : '';
    const docType: DiataxisType =
      rawDocType in DIATAXIS_MAP ? (rawDocType as DiataxisType) : 'explanation';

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
    const diataxis = DIATAXIS_MAP[docType];
    const headings = extractHeadingKeywords(body);

    return {
      slug,
      filePath: filePath.replace(/^\.\.\/\.\.\//, ''),
      title,
      subtitle,
      date,
      updated,
      category,
      docType,
      summary,
      featured,
      draft,
      readingMinutes: minutes,
      wordCount: words,
      rawBody: body,
      searchText: `${title} ${subtitle} ${summary} ${pillar.name} ${pillar.zhLabel} ${diataxis.label} ${diataxis.enLabel} ${headings}`.toLowerCase(),
    };
  })
  .filter((post) => !post.draft)
  .sort((a, b) => (a.date < b.date ? 1 : a.date > b.date ? -1 : 0));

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
  const result = renderMarkdown(post.rawBody);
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
