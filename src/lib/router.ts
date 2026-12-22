import { PILLAR_MAP, type PillarId } from '../data/brand';
import { readSavedLocalePreference, type Locale } from './i18n';

export type RouteState =
  | { view: 'home' }
  | { view: 'columns'; pillar: PillarId | null }
  | { view: 'archive' }
  | { view: 'about' }
  | { view: 'post'; slug: string };

export interface ParsedRoute {
  route: RouteState;
  locale: Locale;
}

export interface MatchedInternalRoute extends ParsedRoute {
  hasExplicitLocale: boolean;
}

export function usesHashRouting(): boolean {
  return typeof window !== 'undefined' && window.location.protocol === 'file:';
}

function parseSegmentsWithLocale(raw: string): MatchedInternalRoute | null {
  const withoutQueryOrHash = raw.split(/[?#]/, 1)[0] ?? '';
  const cleaned = withoutQueryOrHash.replace(/^\/+|\/+$/g, '').trim();
  if (!cleaned) {
    return { route: { view: 'home' }, locale: 'zh', hasExplicitLocale: false };
  }

  const parts = cleaned.split('/').filter(Boolean);
  let locale: Locale = 'zh';
  let hasExplicitLocale = false;
  let rest = parts;

  if (parts[0] === 'en') {
    locale = 'en';
    hasExplicitLocale = true;
    rest = parts.slice(1);
  }

  if (rest.length === 0) {
    return { route: { view: 'home' }, locale, hasExplicitLocale };
  }

  if (rest[0] === 'columns') {
    const maybePillar = rest[1];
    if (rest.length > 2) return null;
    if (maybePillar && !(maybePillar in PILLAR_MAP)) return null;
    return {
      route: {
        view: 'columns',
        pillar: maybePillar ? (maybePillar as PillarId) : null,
      },
      locale,
      hasExplicitLocale,
    };
  }
  if (rest[0] === 'archive' && rest.length === 1) {
    return { route: { view: 'archive' }, locale, hasExplicitLocale };
  }
  if (rest[0] === 'about' && rest.length === 1) {
    return { route: { view: 'about' }, locale, hasExplicitLocale };
  }
  if (rest[0] === 'post' && rest[1] && rest.length === 2) {
    try {
      return {
        route: { view: 'post', slug: decodeURIComponent(rest[1]) },
        locale,
        hasExplicitLocale,
      };
    } catch {
      return {
        route: { view: 'post', slug: rest[1] },
        locale,
        hasExplicitLocale,
      };
    }
  }
  return null;
}

export function parseRoutePathWithLocale(pathOrHash: string): ParsedRoute {
  const cleaned = pathOrHash.replace(/^#/, '');
  const matched = parseSegmentsWithLocale(cleaned);
  if (matched) {
    return { route: matched.route, locale: matched.locale };
  }
  const trimmed = cleaned.split(/[?#]/, 1)[0]?.replace(/^\/+|\/+$/g, '') ?? '';
  const fallbackLocale: Locale = trimmed === 'en' || trimmed.startsWith('en/') ? 'en' : 'zh';
  return { route: { view: 'home' }, locale: fallbackLocale };
}

export function parseRoutePath(pathOrHash: string): RouteState {
  return parseRoutePathWithLocale(pathOrHash).route;
}

/**
 * Strictly match an internal SPA link href (`#/post/...`, `/post/...`, `/en/post/...`, etc.).
 * Returns null for external URLs, in-page heading anchors (`#sec-1`), or static files (`/rss.xml`).
 */
export function matchInternalRouteHref(rawHref: string): MatchedInternalRoute | null {
  const trimmed = rawHref.trim();
  if (!trimmed) return null;

  if (trimmed.startsWith('#/')) {
    return parseSegmentsWithLocale(trimmed.slice(1));
  }

  if (trimmed.startsWith('/')) {
    return parseSegmentsWithLocale(trimmed);
  }

  if (typeof window !== 'undefined' && /^https?:\/\//i.test(trimmed)) {
    try {
      const url = new URL(trimmed);
      if (url.origin === window.location.origin) {
        if (url.hash.startsWith('#/')) {
          return parseSegmentsWithLocale(url.hash.slice(1));
        }
        return parseSegmentsWithLocale(url.pathname);
      }
    } catch {
      return null;
    }
  }

  return null;
}

export function routeToPath(route: RouteState, locale: Locale = 'zh'): string {
  let basePath: string;
  switch (route.view) {
    case 'home':
      basePath = '/';
      break;
    case 'columns':
      basePath = route.pillar ? `/columns/${route.pillar}` : '/columns';
      break;
    case 'archive':
      basePath = '/archive';
      break;
    case 'about':
      basePath = '/about';
      break;
    case 'post':
      basePath = `/post/${encodeURIComponent(route.slug)}`;
      break;
  }

  if (locale === 'en') {
    return basePath === '/' ? '/en' : `/en${basePath}`;
  }
  return basePath;
}

export function routeToHref(route: RouteState, locale: Locale = 'zh'): string {
  const path = routeToPath(route, locale);
  return usesHashRouting() ? `#${path}` : path;
}

export function normalizeInternalHref(rawHref: string, activeLocale?: Locale): string {
  const matched = matchInternalRouteHref(rawHref);
  if (!matched) return rawHref;
  const targetLocale = matched.hasExplicitLocale ? matched.locale : (activeLocale ?? matched.locale);
  return routeToHref(matched.route, targetLocale);
}

export function parseCurrentRoute(): ParsedRoute {
  if (typeof window === 'undefined') {
    return { route: { view: 'home' }, locale: 'zh' };
  }
  if (usesHashRouting()) {
    return parseRoutePathWithLocale(window.location.hash);
  }
  if (window.location.hash.startsWith('#/')) {
    return parseRoutePathWithLocale(window.location.hash);
  }
  return parseRoutePathWithLocale(window.location.pathname);
}

export function parseCurrentLocationRoute(): RouteState {
  return parseCurrentRoute().route;
}

export function resolveInitialRoute(): ParsedRoute {
  if (typeof window === 'undefined') {
    return { route: { view: 'home' }, locale: 'zh' };
  }

  if (usesHashRouting()) {
    const raw = window.location.hash.replace(/^#/, '');
    const cleaned = raw.split(/[?#]/, 1)[0]?.replace(/^\/+|\/+$/g, '') ?? '';
    if (!cleaned && readSavedLocalePreference() === 'en') {
      try {
        window.location.replace('#/en');
      } catch {
        // Ignore restricted preview errors
      }
      return { route: { view: 'home' }, locale: 'en' };
    }
    return parseRoutePathWithLocale(window.location.hash);
  }

  // Upgrade legacy `#/...` deep links to clean History API URLs in place
  if (window.location.hash.startsWith('#/')) {
    const legacy = parseRoutePathWithLocale(window.location.hash);
    const canonicalPath = routeToPath(legacy.route, legacy.locale);
    try {
      window.history.replaceState(null, '', canonicalPath);
    } catch {
      // Ignore History API errors in restricted preview sandboxes
    }
    return legacy;
  }

  const cleanedPath = window.location.pathname.replace(/^\/+|\/+$/g, '');
  if (!cleanedPath && readSavedLocalePreference() === 'en') {
    try {
      window.history.replaceState(null, '', `/en${window.location.search}`);
    } catch {
      // Ignore History API errors in restricted preview sandboxes
    }
    return { route: { view: 'home' }, locale: 'en' };
  }

  return parseRoutePathWithLocale(window.location.pathname);
}

export function pushRoute(route: RouteState, locale: Locale = 'zh', scrollTop = true): void {
  if (typeof window === 'undefined') return;
  const targetPath = routeToPath(route, locale);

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

export function replaceRoute(route: RouteState, locale: Locale = 'zh', scrollTop = false): void {
  if (typeof window === 'undefined') return;
  const targetPath = routeToPath(route, locale);

  if (usesHashRouting()) {
    const nextHash = `#${targetPath}`;
    if (window.location.hash !== nextHash) {
      try {
        window.location.replace(nextHash);
      } catch {
        window.location.hash = nextHash;
      }
    }
  } else {
    const needsReplace =
      window.location.pathname !== targetPath || window.location.hash.startsWith('#/');
    if (needsReplace) {
      try {
        window.history.replaceState(null, '', targetPath);
      } catch {
        window.location.hash = `#${targetPath}`;
      }
    }
  }

  if (scrollTop) {
    window.scrollTo(0, 0);
  }
}
