import type { Plugin } from 'vite';
import {
  PILLAR_IDS,
  PILLAR_META,
  discoverContent,
  type DiscoveredLocalePost,
} from './content-discovery.ts';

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

function buildRssItemsXml(
  origin: string,
  posts: readonly DiscoveredLocalePost[],
  pathPrefix: '' | '/en',
): string {
  return posts
    .map((post) => {
      const link = `${origin}${pathPrefix}/post/${encodeURIComponent(post.slug)}`;
      const pillarName = PILLAR_META[post.category]?.name ?? post.category;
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
}

function buildZhRssXml(siteUrl: string, posts: readonly DiscoveredLocalePost[]): string {
  const origin = siteUrl.replace(/\/+$/, '');
  const latestDate = posts[0]?.updated ?? posts[0]?.date ?? new Date().toISOString().slice(0, 10);
  const itemsXml = buildRssItemsXml(origin, posts, '');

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

function buildEnRssXml(siteUrl: string, enPosts: readonly DiscoveredLocalePost[]): string {
  const origin = siteUrl.replace(/\/+$/, '');
  const translatedPosts = enPosts.filter((post) => post.hasEn && post.locale === 'en');
  const latestDate =
    translatedPosts[0]?.updated ?? translatedPosts[0]?.date ?? new Date().toISOString().slice(0, 10);
  const itemsXml = buildRssItemsXml(origin, translatedPosts, '/en');

  return `<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:atom="http://www.w3.org/2005/Atom">
  <channel>
    <title>Syscrafts · Zuming&apos;s Systems Engineering Notes</title>
    <link>${escapeXml(`${origin}/en`)}</link>
    <description>Engineering notes on AI Systems, Model Architecture, Pre-Training, Post-Training, Inference, and Kernels.</description>
    <language>en</language>
    <lastBuildDate>${toRfc2822(latestDate)}</lastBuildDate>
    <atom:link href="${escapeXml(`${origin}/rss-en.xml`)}" rel="self" type="application/rss+xml" />
${itemsXml}
  </channel>
</rss>
`;
}

function buildPairedUrlEntries(zhLoc: string, enLoc: string, lastmod: string): string[] {
  const links = [
    `    <xhtml:link rel="alternate" hreflang="zh-CN" href="${escapeXml(zhLoc)}" />`,
    `    <xhtml:link rel="alternate" hreflang="en" href="${escapeXml(enLoc)}" />`,
    `    <xhtml:link rel="alternate" hreflang="x-default" href="${escapeXml(zhLoc)}" />`,
  ].join('\n');

  return [
    `  <url>
    <loc>${escapeXml(zhLoc)}</loc>
    <lastmod>${escapeXml(lastmod)}</lastmod>
${links}
  </url>`,
    `  <url>
    <loc>${escapeXml(enLoc)}</loc>
    <lastmod>${escapeXml(lastmod)}</lastmod>
${links}
  </url>`,
  ];
}

function buildSitemapXml(
  siteUrl: string,
  zhPosts: readonly DiscoveredLocalePost[],
  enPosts: readonly DiscoveredLocalePost[],
): string {
  const origin = siteUrl.replace(/\/+$/, '');
  const latestDate =
    zhPosts[0]?.updated ?? zhPosts[0]?.date ?? new Date().toISOString().slice(0, 10);

  const staticPathPairs: Array<[string, string]> = [
    ['/', '/en'],
    ['/columns', '/en/columns'],
    ...PILLAR_IDS.map((id): [string, string] => [`/columns/${id}`, `/en/columns/${id}`]),
    ['/archive', '/en/archive'],
    ['/about', '/en/about'],
  ];

  const entries: string[] = [];
  for (const [zhPath, enPath] of staticPathPairs) {
    entries.push(...buildPairedUrlEntries(`${origin}${zhPath}`, `${origin}${enPath}`, latestDate));
  }

  const translatedSlugs = new Set(
    enPosts.filter((post) => post.hasEn && post.locale === 'en').map((post) => post.slug),
  );

  for (const post of zhPosts) {
    const encodedSlug = encodeURIComponent(post.slug);
    const zhLoc = `${origin}/post/${encodedSlug}`;
    const lastmod = post.updated || post.date;

    if (translatedSlugs.has(post.slug)) {
      const enLoc = `${origin}/en/post/${encodedSlug}`;
      entries.push(...buildPairedUrlEntries(zhLoc, enLoc, lastmod));
    } else {
      entries.push(`  <url>
    <loc>${escapeXml(zhLoc)}</loc>
    <lastmod>${escapeXml(lastmod)}</lastmod>
  </url>`);
    }
  }

  return `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" xmlns:xhtml="http://www.w3.org/1999/xhtml">
${entries.join('\n')}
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
          const { zhPosts } = discoverContent(rootDir);
          res.statusCode = 200;
          res.setHeader('Content-Type', 'application/rss+xml; charset=utf-8');
          res.end(buildZhRssXml(options.siteUrl, zhPosts));
          return;
        }
        if (reqPath === '/rss-en.xml') {
          const { enPosts } = discoverContent(rootDir);
          res.statusCode = 200;
          res.setHeader('Content-Type', 'application/rss+xml; charset=utf-8');
          res.end(buildEnRssXml(options.siteUrl, enPosts));
          return;
        }
        if (reqPath === '/sitemap.xml') {
          const { zhPosts, enPosts } = discoverContent(rootDir);
          res.statusCode = 200;
          res.setHeader('Content-Type', 'application/xml; charset=utf-8');
          res.end(buildSitemapXml(options.siteUrl, zhPosts, enPosts));
          return;
        }
        next();
      });
    },
    generateBundle() {
      const { zhPosts, enPosts } = discoverContent(rootDir);
      this.emitFile({
        type: 'asset',
        fileName: 'rss.xml',
        source: buildZhRssXml(options.siteUrl, zhPosts),
      });
      this.emitFile({
        type: 'asset',
        fileName: 'rss-en.xml',
        source: buildEnRssXml(options.siteUrl, enPosts),
      });
      this.emitFile({
        type: 'asset',
        fileName: 'sitemap.xml',
        source: buildSitemapXml(options.siteUrl, zhPosts, enPosts),
      });
    },
  };
}
