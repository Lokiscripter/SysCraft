const SLUG_RE = /^[a-z0-9-]{1,120}$/;
const BOT_UA_RE =
  /bot|crawl|spider|slurp|headless|lighthouse|curl|wget|python-requests|go-http-client|facebookexternalhit|twitterbot|linkedinbot|discordbot|telegrambot|slackbot|applebot|bingbot|googlebot|yandex|baiduspider|semrush|ahrefs|mj12bot|dotbot|petalbot|bytespider|gptbot|claudebot|oai-searchbot|perplexitybot/i;

const DEDUP_WINDOW_SECONDS = 1800; // 30 minutes per IP + slug
const LIST_CACHE_TTL_SECONDS = 30;

function resolveAllowedOrigin(origin) {
  if (!origin) return null;
  if (origin === 'https://syscrafts.dev') return origin;
  if (/^https:\/\/([a-z0-9-]+\.)?syscrafts\.workers\.dev$/.test(origin)) return origin;
  if (/^http:\/\/(localhost|127\.0\.0\.1):[0-9]+$/.test(origin)) return origin;
  return null;
}

function buildHeaders(request, extra = {}) {
  const headers = new Headers({
    'Content-Type': 'application/json; charset=utf-8',
    'X-Content-Type-Options': 'nosniff',
    Vary: 'Origin',
    ...extra,
  });
  const allowedOrigin = resolveAllowedOrigin(request.headers.get('Origin'));
  if (allowedOrigin) {
    headers.set('Access-Control-Allow-Origin', allowedOrigin);
    headers.set('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
    headers.set('Access-Control-Allow-Headers', 'Content-Type');
  }
  return headers;
}

function jsonResponse(request, body, status = 200, extraHeaders = {}) {
  return new Response(JSON.stringify(body), {
    status,
    headers: buildHeaders(request, extraHeaders),
  });
}

async function computeDedupKey(ip, slug) {
  const bucket = Math.floor(Date.now() / (DEDUP_WINDOW_SECONDS * 1000));
  const data = new TextEncoder().encode(`${ip}:${slug}:${bucket}`);
  const digest = await crypto.subtle.digest('SHA-256', data);
  const hex = Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('');
  return new Request(`https://dedup.syscrafts.internal/v1/${hex}`);
}

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    const pathname = url.pathname.replace(/\/+$/, '') || '/';

    if (request.method === 'OPTIONS') {
      return new Response(null, { status: 204, headers: buildHeaders(request) });
    }

    if (!pathname.startsWith('/api/views')) {
      return jsonResponse(request, { error: 'not_found' }, 404);
    }

    try {
      // GET /api/views -> bulk map of all article view counts
      if (pathname === '/api/views') {
        if (request.method !== 'GET') {
          return jsonResponse(request, { error: 'method_not_allowed' }, 405);
        }

        const { results } = await env.VIEWS_DB.prepare(
          'SELECT slug, views FROM article_views',
        ).all();

        const views = {};
        for (const row of results ?? []) {
          if (typeof row.slug === 'string' && typeof row.views === 'number') {
            views[row.slug] = row.views;
          }
        }

        return jsonResponse(
          request,
          { views },
          200,
          {
            'Cache-Control': `public, max-age=15, s-maxage=${LIST_CACHE_TTL_SECONDS}, stale-while-revalidate=60`,
          },
        );
      }

      // /api/views/:slug
      const rawSlug = pathname.slice('/api/views/'.length);
      let slug = '';
      try {
        slug = decodeURIComponent(rawSlug).trim();
      } catch {
        return jsonResponse(request, { error: 'invalid_slug' }, 400);
      }
      if (!SLUG_RE.test(slug)) {
        return jsonResponse(request, { error: 'invalid_slug' }, 400);
      }

      if (request.method === 'GET') {
        const row = await env.VIEWS_DB.prepare(
          'SELECT views FROM article_views WHERE slug = ?',
        )
          .bind(slug)
          .first();
        const views = typeof row?.views === 'number' ? row.views : 0;
        return jsonResponse(
          request,
          { slug, views },
          200,
          { 'Cache-Control': 'public, max-age=15, s-maxage=30' },
        );
      }

      if (request.method === 'POST') {
        const ua = request.headers.get('User-Agent') ?? '';
        const isBot = !ua || BOT_UA_RE.test(ua);

        let shouldCount = !isBot;
        let dedupKey = null;

        if (shouldCount) {
          const clientIp =
            request.headers.get('CF-Connecting-IP') ??
            request.headers.get('X-Forwarded-For')?.split(',')[0]?.trim() ??
            'unknown';
          dedupKey = await computeDedupKey(clientIp, slug);
          const existingHit = await caches.default.match(dedupKey);
          if (existingHit) {
            shouldCount = false;
          }
        }

        if (!shouldCount) {
          const row = await env.VIEWS_DB.prepare(
            'SELECT views FROM article_views WHERE slug = ?',
          )
            .bind(slug)
            .first();
          const views = typeof row?.views === 'number' ? row.views : 0;
          return jsonResponse(
            request,
            { slug, views, counted: false },
            200,
            { 'Cache-Control': 'no-store' },
          );
        }

        const row = await env.VIEWS_DB.prepare(
          `INSERT INTO article_views (slug, views, updated_at)
           VALUES (?, 1, datetime('now'))
           ON CONFLICT(slug) DO UPDATE
             SET views = views + 1, updated_at = datetime('now')
           RETURNING views`,
        )
          .bind(slug)
          .first();

        const views = typeof row?.views === 'number' ? row.views : 1;

        if (dedupKey) {
          ctx.waitUntil(
            caches.default.put(
              dedupKey,
              new Response('1', {
                headers: { 'Cache-Control': `public, max-age=${DEDUP_WINDOW_SECONDS}` },
              }),
            ),
          );
        }

        return jsonResponse(
          request,
          { slug, views, counted: true },
          200,
          { 'Cache-Control': 'no-store' },
        );
      }

      return jsonResponse(request, { error: 'method_not_allowed' }, 405);
    } catch (err) {
      console.error(
        JSON.stringify({
          event: 'views_worker_error',
          path: pathname,
          method: request.method,
          error: err instanceof Error ? err.message : String(err),
        }),
      );
      return jsonResponse(request, { error: 'internal_error' }, 500, {
        'Cache-Control': 'no-store',
      });
    }
  },
};
