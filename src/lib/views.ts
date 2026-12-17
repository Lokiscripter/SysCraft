import { useEffect, useSyncExternalStore } from 'react';
import { BRAND } from '../data/brand';

type ViewsMap = Record<string, number>;

interface ViewsStoreSnapshot {
  views: ViewsMap;
  listLoaded: boolean;
}

const INITIAL_SNAPSHOT: ViewsStoreSnapshot = { views: {}, listLoaded: false };
const LIST_TTL_MS = 60_000;
const SESSION_PREFIX = 'syscrafts-viewed:';

let snapshot: ViewsStoreSnapshot = INITIAL_SNAPSHOT;
let lastListFetchAt = 0;
let inflightList: Promise<void> | null = null;
const inflightSlugs = new Set<string>();
const listeners = new Set<() => void>();

function emit(): void {
  for (const listener of listeners) {
    listener();
  }
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

function getSnapshot(): ViewsStoreSnapshot {
  return snapshot;
}

function mergeViews(patch: ViewsMap, markListLoaded = false): void {
  let changed = markListLoaded && !snapshot.listLoaded;
  for (const [slug, count] of Object.entries(patch)) {
    if (typeof count === 'number' && Number.isFinite(count) && snapshot.views[slug] !== count) {
      changed = true;
      break;
    }
  }
  if (!changed) return;
  snapshot = {
    views: { ...snapshot.views, ...patch },
    listLoaded: snapshot.listLoaded || markListLoaded,
  };
  emit();
}

function getViewsApiBase(): { baseUrl: string; canIncrement: boolean } | null {
  if (typeof window === 'undefined') return null;
  if (window.location.protocol === 'file:') return null;
  const host = window.location.hostname;
  if (host === 'syscrafts.dev') {
    return { baseUrl: '/api/views', canIncrement: true };
  }
  // On localhost or preview URLs, read real counts without polluting production counters
  return { baseUrl: `${BRAND.siteUrl}/api/views`, canIncrement: false };
}

function ensureAllViewsLoaded(): void {
  const api = getViewsApiBase();
  if (!api) return;
  const now = Date.now();
  if (inflightList || (lastListFetchAt > 0 && now - lastListFetchAt < LIST_TTL_MS)) {
    return;
  }

  inflightList = fetch(api.baseUrl, { method: 'GET' })
    .then(async (res) => {
      if (!res.ok) return;
      const data = (await res.json()) as { views?: ViewsMap };
      if (data && data.views && typeof data.views === 'object') {
        lastListFetchAt = Date.now();
        mergeViews(data.views, true);
      }
    })
    .catch(() => {
      // Non-critical telemetry UI: fail silently
    })
    .finally(() => {
      inflightList = null;
    });
}

function hasViewedInSession(slug: string): boolean {
  try {
    return sessionStorage.getItem(`${SESSION_PREFIX}${slug}`) === '1';
  } catch {
    return false;
  }
}

function markViewedInSession(slug: string): void {
  try {
    sessionStorage.setItem(`${SESSION_PREFIX}${slug}`, '1');
  } catch {
    // Ignore storage quota or sandbox errors
  }
}

export function useAllPostViews(): ViewsMap | null {
  const state = useSyncExternalStore(subscribe, getSnapshot, () => INITIAL_SNAPSHOT);

  useEffect(() => {
    ensureAllViewsLoaded();
  }, []);

  return state.listLoaded ? state.views : null;
}

export function useTrackPostView(slug: string): number | undefined {
  const state = useSyncExternalStore(subscribe, getSnapshot, () => INITIAL_SNAPSHOT);

  useEffect(() => {
    const api = getViewsApiBase();
    if (!api || !slug || inflightSlugs.has(slug)) return;

    const shouldIncrement = api.canIncrement && !hasViewedInSession(slug);
    const endpoint = `${api.baseUrl}/${encodeURIComponent(slug)}`;

    inflightSlugs.add(slug);
    fetch(endpoint, { method: shouldIncrement ? 'POST' : 'GET' })
      .then(async (res) => {
        if (!res.ok) return;
        const data = (await res.json()) as { views?: number };
        if (typeof data?.views === 'number' && Number.isFinite(data.views)) {
          if (shouldIncrement) {
            markViewedInSession(slug);
          }
          mergeViews({ [slug]: data.views });
        }
      })
      .catch(() => {
        // Non-critical telemetry UI: fail silently
      })
      .finally(() => {
        inflightSlugs.delete(slug);
      });
  }, [slug]);

  return state.views[slug];
}

export function formatViewCount(count: number): string {
  if (count >= 10_000) {
    return `${(count / 1000).toFixed(1).replace(/\.0$/, '')}k`;
  }
  return count.toLocaleString('en-US');
}
