import fs from 'node:fs';
import path from 'node:path';
import type { Plugin } from 'vite';

interface FeedPost {
  slug: string;
  title: string;
  subtitle: string;
  date: string;
  updated: string;
  category: string;
  keywords: string[];
  summary: string;
}

const PILLAR_NAMES: Record<string, string> = {
  'model-architecture': 'Model Architecture',
  'pre-training': 'Pre-Training',
  'post-training': 'Post-Training',
  inference: 'Inference',
  'hardware-kernel': 'Hardware & Kernel',
  'craft-notes': 'Craft & Notes',
};

const PILLAR_IDS = Object.keys(PILLAR_NAMES);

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

function parseFrontmatter(raw: string): {
  data: Record<string, string | boolean | string[]>;
  body: string;
} {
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

function collectPublishedPosts(rootDir: string): FeedPost[] {
  const contentDir = path.join(rootDir, 'content');
  const files = walkMarkdownFiles(contentDir);
  const posts: FeedPost[] = [];

  for (const filePath of files) {
    const raw = fs.readFileSync(filePath, 'utf-8');
    const { data, body } = parseFrontmatter(raw);
    if (data.draft === true) continue;

    const slug = path.basename(filePath, path.extname(filePath));
    const parentDir = path.basename(path.dirname(filePath));
    const rawCategory = typeof data.category === 'string' ? data.category : '';
    const category =
      rawCategory in PILLAR_NAMES
        ? rawCategory
        : parentDir in PILLAR_NAMES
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

    posts.push({ slug, title, subtitle, date, updated, category, keywords, summary });
  }

  return posts.sort((a, b) => (a.date < b.date ? 1 : a.date > b.date ? -1 : a.slug.localeCompare(b.slug)));
}

function escapeXml(value: string): string {
  return value
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&apos;');
}

function toRfc2822(isoDate: string): string {
  const parsed = new Date(`${isoDate}T00:00:00Z`);
  if (Number.isNaN(parsed.getTime())) {
    return new Date().toUTCString();
  }
  return parsed.toUTCString();
}

function buildRssXml(siteUrl: string, posts: readonly FeedPost[]): string {
  const origin = siteUrl.replace(/\/+$/, '');
  const latestDate = posts[0]?.updated ?? posts[0]?.date ?? new Date().toISOString().slice(0, 10);

  const itemsXml = posts
    .map((post) => {
      const link = `${origin}/post/${encodeURIComponent(post.slug)}`;
      const pillarName = PILLAR_NAMES[post.category] ?? post.category;
      const categories = [pillarName, ...post.keywords]
        .map((cat) => `      <category>${escapeXml(cat)}</category>`)
        .join('\n');
      const descriptionText =
        post.subtitle && !post.summary.includes(post.subtitle)
          ? `${post.subtitle} — ${post.summary}`
          : post.summary;

      return `    <item>
      <title>${escapeXml(post.title)}</title>
      <link>${escapeXml(link)}</link>
      <guid isPermaLink="true">${escapeXml(link)}</guid>
      <pubDate>${toRfc2822(post.date)}</pubDate>
${categories}
      <description>${escapeXml(descriptionText)}</description>
    </item>`;
    })
    .join('\n');

  return `<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:atom="http://www.w3.org/2005/Atom">
  <channel>
    <title>Syscrafts · Zuming 的系统手艺</title>
    <link>${escapeXml(`${origin}/`)}</link>
    <description>日拱一卒，打磨大规模 AI 系统的工程手艺。Engineering notes on AI Systems, Post-Training &amp; Scaling.</description>
    <language>zh-CN</language>
    <lastBuildDate>${toRfc2822(latestDate)}</lastBuildDate>
    <atom:link href="${escapeXml(`${origin}/rss.xml`)}" rel="self" type="application/rss+xml" />
${itemsXml}
  </channel>
</rss>
`;
}

function buildSitemapXml(siteUrl: string, posts: readonly FeedPost[]): string {
  const origin = siteUrl.replace(/\/+$/, '');
  const latestDate = posts[0]?.updated ?? posts[0]?.date ?? new Date().toISOString().slice(0, 10);

  const staticPaths = [
    '/',
    '/columns',
    ...PILLAR_IDS.map((id) => `/columns/${id}`),
    '/archive',
    '/about',
  ];

  const staticEntries = staticPaths.map(
    (p) => `  <url>
    <loc>${escapeXml(`${origin}${p}`)}</loc>
    <lastmod>${escapeXml(latestDate)}</lastmod>
  </url>`,
  );

  const postEntries = posts.map(
    (post) => `  <url>
    <loc>${escapeXml(`${origin}/post/${encodeURIComponent(post.slug)}`)}</loc>
    <lastmod>${escapeXml(post.updated || post.date)}</lastmod>
  </url>`,
  );

  return `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
${[...staticEntries, ...postEntries].join('\n')}
</urlset>
`;
}

export function syscraftsFeedsPlugin(options: { siteUrl: string }): Plugin {
  let rootDir = process.cwd();

  return {
    name: 'syscrafts-feeds',
    configResolved(config) {
      rootDir = config.root;
    },
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        const reqPath = req.url?.split('?', 1)[0];
        if (reqPath === '/rss.xml') {
          const posts = collectPublishedPosts(rootDir);
          res.statusCode = 200;
          res.setHeader('Content-Type', 'application/rss+xml; charset=utf-8');
          res.end(buildRssXml(options.siteUrl, posts));
          return;
        }
        if (reqPath === '/sitemap.xml') {
          const posts = collectPublishedPosts(rootDir);
          res.statusCode = 200;
          res.setHeader('Content-Type', 'application/xml; charset=utf-8');
          res.end(buildSitemapXml(options.siteUrl, posts));
          return;
        }
        next();
      });
    },
    generateBundle() {
      const posts = collectPublishedPosts(rootDir);
      this.emitFile({
        type: 'asset',
        fileName: 'rss.xml',
        source: buildRssXml(options.siteUrl, posts),
      });
      this.emitFile({
        type: 'asset',
        fileName: 'sitemap.xml',
        source: buildSitemapXml(options.siteUrl, posts),
      });
    },
  };
}
