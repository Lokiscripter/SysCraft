import { PILLAR_MAP, type PillarId } from '../data/brand';

export type RouteState =
  | { view: 'home' }
  | { view: 'columns'; pillar: PillarId | null }
  | { view: 'archive' }
  | { view: 'about' }
  | { view: 'post'; slug: string };

export function usesHashRouting(): boolean {
  return typeof window !== 'undefined' && window.location.protocol === 'file:';
}

function parseSegments(raw: string): RouteState | null {
  const withoutQueryOrHash = raw.split(/[?#]/, 1)[0] ?? '';
  const cleaned = withoutQueryOrHash.replace(/^\/+|\/+$/g, '').trim();
  if (!cleaned) return { view: 'home' };

  const parts = cleaned.split('/').filter(Boolean);
  if (parts[0] === 'columns') {
    const maybePillar = parts[1];
    if (parts.length > 2) return null;
    if (maybePillar && !(maybePillar in PILLAR_MAP)) return null;
    return {
      view: 'columns',
      pillar: maybePillar ? (maybePillar as PillarId) : null,
    };
  }
  if (parts[0] === 'archive' && parts.length === 1) return { view: 'archive' };
  if (parts[0] === 'about' && parts.length === 1) return { view: 'about' };
  if (parts[0] === 'post' && parts[1] && parts.length === 2) {
    try {
      return { view: 'post', slug: decodeURIComponent(parts[1]) };
    } catch {
      return { view: 'post', slug: parts[1] };
    }
  }
  return null;
}

export function parseRoutePath(pathOrHash: string): RouteState {
  const cleaned = pathOrHash.replace(/^#/, '');
  return parseSegments(cleaned) ?? { view: 'home' };
}

/**
 * Strictly match an internal SPA link href (`#/post/...`, `/post/...`, etc.).
 * Returns null for external URLs, in-page heading anchors (`#sec-1`), or static files (`/rss.xml`).
 */
export function matchInternalRouteHref(rawHref: string): RouteState | null {
  const trimmed = rawHref.trim();
  if (!trimmed) return null;

  if (trimmed.startsWith('#/')) {
    return parseSegments(trimmed.slice(1));
  }

  if (trimmed.startsWith('/')) {
    return parseSegments(trimmed);
  }

  if (typeof window !== 'undefined' && /^https?:\/\//i.test(trimmed)) {
    try {
      const url = new URL(trimmed);
      if (url.origin === window.location.origin) {
        if (url.hash.startsWith('#/')) {
          return parseSegments(url.hash.slice(1));
        }
        return parseSegments(url.pathname);
      }
    } catch {
      return null;
    }
  }

  return null;
}

export function routeToPath(route: RouteState): string {
  switch (route.view) {
    case 'home':
      return '/';
    case 'columns':
      return route.pillar ? `/columns/${route.pillar}` : '/columns';
    case 'archive':
      return '/archive';
    case 'about':
      return '/about';
    case 'post':
      return `/post/${encodeURIComponent(route.slug)}`;
  }
}

export function routeToHref(route: RouteState): string {
  const path = routeToPath(route);
  return usesHashRouting() ? `#${path}` : path;
}

export function normalizeInternalHref(rawHref: string): string {
  const matched = matchInternalRouteHref(rawHref);
  if (!matched) return rawHref;
  return routeToHref(matched);
}

export function resolveInitialRoute(): RouteState {
  if (typeof window === 'undefined') return { view: 'home' };

  if (usesHashRouting()) {
    return parseRoutePath(window.location.hash);
  }

  // Upgrade legacy `#/...` deep links to clean History API URLs in place
  if (window.location.hash.startsWith('#/')) {
    const legacyRoute = parseRoutePath(window.location.hash);
    const canonicalPath = routeToPath(legacyRoute);
    try {
      window.history.replaceState(null, '', canonicalPath);
    } catch {
      // Ignore History API errors in restricted preview sandboxes
    }
    return legacyRoute;
  }

  return parseRoutePath(window.location.pathname);
}

export function parseCurrentLocationRoute(): RouteState {
  if (typeof window === 'undefined') return { view: 'home' };
  if (usesHashRouting()) {
    return parseRoutePath(window.location.hash);
  }
  if (window.location.hash.startsWith('#/')) {
    return parseRoutePath(window.location.hash);
  }
  return parseRoutePath(window.location.pathname);
}

export function pushRoute(route: RouteState, scrollTop = true): void {
  if (typeof window === 'undefined') return;
  const targetPath = routeToPath(route);

  if (usesHashRouting()) {
    const nextHash = `#${targetPath}`;
    if (window.location.hash !== nextHash) {
      window.location.hash = nextHash;
    }
  } else {
    const needsPush =
      window.location.pathname !== targetPath || window.location.hash.startsWith('#/');
    if (needsPush) {
      try {
        window.history.pushState(null, '', targetPath);
      } catch {
        window.location.hash = `#${targetPath}`;
      }
    }
  }

  if (scrollTop) {
    window.scrollTo(0, 0);
  }
}
