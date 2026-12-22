import {
  Suspense,
  lazy,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type MouseEvent,
} from 'react';
import { flushSync } from 'react-dom';
import { BRAND, type PillarId } from './data/brand';
import {
  ensureLocaleManifest,
  getKeywordsForLocale,
  getPostBySlug,
  prefetchLocale,
  prefetchPost,
} from './data/posts';
import {
  LocaleContext,
  applyDocumentLocale,
  getInitialLocale,
  loadCjkFont,
  saveLocalePreference,
  type Locale,
} from './lib/i18n';
import {
  parseCurrentRoute,
  parseRoutePathWithLocale,
  pushRoute,
  replaceRoute,
  resolveInitialRoute,
  routeToPath,
  usesHashRouting,
  type RouteState,
} from './lib/router';
import { Header, type NavTab } from './components/Header';
import { HomeView } from './components/HomeView';
import { Footer } from './components/Footer';

const ColumnsView = lazy(() =>
  import('./components/ColumnsView').then((m) => ({ default: m.ColumnsView })),
);
const ArchiveView = lazy(() =>
  import('./components/ArchiveView').then((m) => ({ default: m.ArchiveView })),
);
const AboutView = lazy(() =>
  import('./components/AboutView').then((m) => ({ default: m.AboutView })),
);
const ArticleReader = lazy(() =>
  import('./components/ArticleReader').then((m) => ({ default: m.ArticleReader })),
);
const CommandPalette = lazy(() =>
  import('./components/CommandPalette').then((m) => ({ default: m.CommandPalette })),
);

type ViewTransitionDocument = Document & {
  startViewTransition?: (update: () => void) => { ready: Promise<void> };
};

function getInitialTheme(): 'light' | 'dark' {
  if (typeof document !== 'undefined') {
    const attr = document.documentElement.getAttribute('data-theme');
    if (attr === 'dark' || attr === 'light') return attr;
  }
  return 'light';
}

function upsertAlternateLink(hreflang: string, href: string | null): void {
  const selector = `link[rel="alternate"][hreflang="${hreflang}"]:not([type])`;
  let link = document.querySelector<HTMLLinkElement>(selector);
  if (!href) {
    link?.remove();
    return;
  }
  if (!link) {
    link = document.createElement('link');
    link.rel = 'alternate';
    link.hreflang = hreflang;
    document.head.appendChild(link);
  }
  link.href = href;
}

interface AppProps {
  initialRoute?: RouteState;
  initialLocale?: Locale;
}

export function App({ initialRoute, initialLocale }: AppProps = {}) {
  const [route, setRoute] = useState<RouteState>(
    () => initialRoute ?? resolveInitialRoute().route,
  );
  const [locale, setLocaleState] = useState<Locale>(() => initialLocale ?? getInitialLocale());
  const [selectedPillar, setSelectedPillar] = useState<PillarId | 'all'>('all');
  const [columnsKeyword, setColumnsKeyword] = useState<string>('');
  const [theme, setTheme] = useState<'light' | 'dark'>(getInitialTheme);
  const [paletteOpen, setPaletteOpen] = useState(false);

  const routeRef = useRef(route);
  const localeRef = useRef(locale);
  const localeReqSeqRef = useRef(0);

  useEffect(() => {
    routeRef.current = route;
  }, [route]);

  useEffect(() => {
    localeRef.current = locale;
  }, [locale]);

  const applyResolvedLocation = useCallback((nextRoute: RouteState, nextLocale: Locale) => {
    const reqSeq = ++localeReqSeqRef.current;
    void ensureLocaleManifest(nextLocale)
      .catch(() => {})
      .then(() => {
        if (reqSeq !== localeReqSeqRef.current) return;
        applyDocumentLocale(nextLocale);
        if (nextLocale === 'zh') {
          loadCjkFont(true);
        }
        setLocaleState(nextLocale);
        setRoute(nextRoute);
      });
  }, []);

  useEffect(() => {
    const onPopState = () => {
      const parsed = parseCurrentRoute();
      applyResolvedLocation(parsed.route, parsed.locale);
    };
    const onHashChange = () => {
      if (usesHashRouting()) {
        const parsed = parseRoutePathWithLocale(window.location.hash);
        applyResolvedLocation(parsed.route, parsed.locale);
        return;
      }
      if (window.location.hash.startsWith('#/')) {
        const parsed = parseRoutePathWithLocale(window.location.hash);
        const canonicalPath = routeToPath(parsed.route, parsed.locale);
        try {
          window.history.replaceState(null, '', canonicalPath);
        } catch {
          // Ignore History API errors in restricted preview sandboxes
        }
        applyResolvedLocation(parsed.route, parsed.locale);
      }
    };

    window.addEventListener('popstate', onPopState);
    window.addEventListener('hashchange', onHashChange);
    return () => {
      window.removeEventListener('popstate', onPopState);
      window.removeEventListener('hashchange', onHashChange);
    };
  }, [applyResolvedLocation]);

  const activePost = route.view === 'post' ? getPostBySlug(route.slug, locale) : undefined;

  useEffect(() => {
    applyDocumentLocale(locale);

    let nextTitle: string;
    if (route.view === 'post') {
      nextTitle = activePost ? `${activePost.title} · ${BRAND.repoName}` : `${BRAND.siteTitle}`;
    } else if (route.view === 'columns') {
      nextTitle =
        locale === 'en' ? `Columns · ${BRAND.siteTitle}` : `专栏 · ${BRAND.siteTitle}`;
    } else if (route.view === 'archive') {
      nextTitle =
        locale === 'en' ? `Archive · ${BRAND.siteTitle}` : `归档 · ${BRAND.siteTitle}`;
    } else if (route.view === 'about') {
      nextTitle =
        locale === 'en' ? `About · ${BRAND.siteTitle}` : `关于 · ${BRAND.siteTitle}`;
    } else {
      nextTitle =
        locale === 'en'
          ? `${BRAND.repoName} · ${BRAND.enName}`
          : `${BRAND.repoName} · ${BRAND.zhName}`;
    }
    document.title = nextTitle;

    const nextDescription =
      route.view === 'post' && activePost?.summary
        ? activePost.summary
        : locale === 'en'
          ? BRAND.metaDescriptionEn
          : BRAND.metaDescriptionZh;

    const descMeta = document.querySelector<HTMLMetaElement>('meta[name="description"]');
    if (descMeta) {
      descMeta.content = nextDescription;
    }
    const ogDesc = document.querySelector<HTMLMetaElement>('meta[property="og:description"]');
    if (ogDesc) {
      ogDesc.content = nextDescription;
    }

    const canonicalUrl = `${BRAND.siteUrl}${routeToPath(route, locale)}`;
    const canonicalLink = document.querySelector<HTMLLinkElement>('link[rel="canonical"]');
    if (canonicalLink) {
      canonicalLink.href = canonicalUrl;
    }
    const ogUrl = document.querySelector<HTMLMetaElement>('meta[property="og:url"]');
    if (ogUrl) {
      ogUrl.content = canonicalUrl;
    }
    const ogTitle = document.querySelector<HTMLMetaElement>('meta[property="og:title"]');
    if (ogTitle) {
      ogTitle.content = nextTitle;
    }

    const zhUrl = `${BRAND.siteUrl}${routeToPath(route, 'zh')}`;
    const enUrl = `${BRAND.siteUrl}${routeToPath(route, 'en')}`;
    const includeEnAlternate = route.view !== 'post' || Boolean(activePost?.hasEn);
    upsertAlternateLink('zh-CN', zhUrl);
    upsertAlternateLink('en', includeEnAlternate ? enUrl : null);
    upsertAlternateLink('x-default', zhUrl);
  }, [route, locale, activePost]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setPaletteOpen((prev) => !prev);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const navigate = useCallback((nextRoute: RouteState, scrollTop = true, targetLocale?: Locale) => {
    const resolvedLocale = targetLocale ?? localeRef.current;
    if (resolvedLocale !== localeRef.current) {
      const reqSeq = ++localeReqSeqRef.current;
      void ensureLocaleManifest(resolvedLocale)
        .catch(() => {})
        .then(() => {
          if (reqSeq !== localeReqSeqRef.current) return;
          applyDocumentLocale(resolvedLocale);
          if (resolvedLocale === 'zh') {
            loadCjkFont(true);
          }
          pushRoute(nextRoute, resolvedLocale, scrollTop);
          setLocaleState(resolvedLocale);
          setRoute(nextRoute);
        });
      return;
    }
    pushRoute(nextRoute, resolvedLocale, scrollTop);
    setRoute(nextRoute);
  }, []);

  const handleSetLocale = useCallback((nextLocale: Locale) => {
    if (nextLocale === localeRef.current) return;
    const reqSeq = ++localeReqSeqRef.current;
    const currentRoute = routeRef.current;

    if (currentRoute.view === 'post') {
      prefetchLocale(nextLocale, currentRoute.slug);
    }

    void ensureLocaleManifest(nextLocale)
      .catch(() => {})
      .then(() => {
        if (reqSeq !== localeReqSeqRef.current) return;
        saveLocalePreference(nextLocale);
        applyDocumentLocale(nextLocale);
        if (nextLocale === 'zh') {
          loadCjkFont(true);
        }
        replaceRoute(routeRef.current, nextLocale, false);
        setColumnsKeyword((prev) => {
          if (!prev) return '';
          const nextKeywords = getKeywordsForLocale(nextLocale);
          return nextKeywords.some((k) => k.name === prev) ? prev : '';
        });
        setLocaleState(nextLocale);
      });
  }, []);

  const handleToggleLocale = useCallback(() => {
    handleSetLocale(localeRef.current === 'en' ? 'zh' : 'en');
  }, [handleSetLocale]);

  const handlePrefetchOtherLocale = useCallback(() => {
    const nextLocale: Locale = localeRef.current === 'en' ? 'zh' : 'en';
    const currentRoute = routeRef.current;
    prefetchLocale(nextLocale, currentRoute.view === 'post' ? currentRoute.slug : undefined);
  }, []);

  const handleNavigate = useCallback(
    (tab: NavTab) => {
      if (tab === 'home') navigate({ view: 'home' });
      else if (tab === 'columns') navigate({ view: 'columns', pillar: null });
      else if (tab === 'archive') navigate({ view: 'archive' });
      else if (tab === 'about') navigate({ view: 'about' });
    },
    [navigate],
  );

  const handleOpenPost = useCallback(
    (slug: string, explicitLocale?: Locale) => {
      const targetLocale = explicitLocale ?? localeRef.current;
      prefetchPost(slug, targetLocale);
      navigate({ view: 'post', slug }, false, targetLocale);
    },
    [navigate],
  );

  const handleOpenColumn = useCallback(
    (pillarId: PillarId) => {
      setColumnsKeyword('');
      navigate({ view: 'columns', pillar: pillarId }, false);
    },
    [navigate],
  );

  const handleJumpKeyword = useCallback(
    (keyword: string) => {
      setColumnsKeyword(keyword);
      navigate({ view: 'columns', pillar: null });
    },
    [navigate],
  );

  const handleToggleTheme = useCallback((event?: MouseEvent<HTMLButtonElement>) => {
    const next: 'light' | 'dark' =
      document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';

    const applyTheme = () => {
      document.documentElement.setAttribute('data-theme', next);
      try {
        localStorage.setItem('syscraft-theme', next);
      } catch {
        // Ignore storage errors in sandboxed previews
      }
      setTheme(next);
    };

    const doc = document as ViewTransitionDocument;
    const prefersReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (!doc.startViewTransition || prefersReduced) {
      applyTheme();
      return;
    }

    const rect = event?.currentTarget.getBoundingClientRect();
    const x = rect ? rect.left + rect.width / 2 : window.innerWidth - 60;
    const y = rect ? rect.top + rect.height / 2 : 30;
    const endRadius = Math.hypot(
      Math.max(x, window.innerWidth - x),
      Math.max(y, window.innerHeight - y),
    );

    const transition = doc.startViewTransition(() => {
      flushSync(applyTheme);
    });

    transition.ready
      .then(() => {
        document.documentElement.animate(
          {
            clipPath: [`circle(0px at ${x}px ${y}px)`, `circle(${endRadius}px at ${x}px ${y}px)`],
          },
          {
            duration: 380,
            easing: 'cubic-bezier(0.22, 1, 0.36, 1)',
            pseudoElement: '::view-transition-new(root)',
          },
        );
      })
      .catch(() => {});
  }, []);

  const localeContextValue = useMemo(
    () => ({
      locale,
      setLocale: handleSetLocale,
      toggleLocale: handleToggleLocale,
    }),
    [locale, handleSetLocale, handleToggleLocale],
  );

  const isDocsMode = route.view === 'columns' || route.view === 'post';

  const activeNavTab: NavTab =
    route.view === 'columns' || route.view === 'post'
      ? 'columns'
      : route.view === 'archive'
        ? 'archive'
        : route.view === 'about'
          ? 'about'
          : 'home';

  return (
    <LocaleContext.Provider value={localeContextValue}>
      <div className="app-shell">
        <Header
          activeTab={activeNavTab}
          theme={theme}
          wide={isDocsMode}
          onNavigate={handleNavigate}
          onToggleTheme={handleToggleTheme}
          onToggleLocale={handleToggleLocale}
          onPrefetchLocale={handlePrefetchOtherLocale}
          onOpenSearch={() => setPaletteOpen(true)}
        />

        <main className="app-main">
          {route.view === 'post' && activePost ? (
            <Suspense fallback={<div className="container" style={{ minHeight: '60vh' }} />}>
              <ArticleReader
                key={activePost.slug}
                post={activePost}
                onNavigate={handleNavigate}
                onOpenPost={handleOpenPost}
                onOpenColumn={handleOpenColumn}
                onSelectOverview={() => navigate({ view: 'columns', pillar: null })}
                onSelectKeyword={setColumnsKeyword}
              />
            </Suspense>
          ) : route.view === 'columns' ? (
            <Suspense fallback={<div className="container" style={{ minHeight: '60vh' }} />}>
              <ColumnsView
                focusPillar={route.pillar}
                activeKeyword={columnsKeyword}
                onSelectKeyword={setColumnsKeyword}
                onOpenPost={handleOpenPost}
                onSelectOverview={() => navigate({ view: 'columns', pillar: null })}
              />
            </Suspense>
          ) : route.view === 'archive' ? (
            <Suspense fallback={<div className="container" style={{ minHeight: '60vh' }} />}>
              <ArchiveView onOpenPost={handleOpenPost} />
            </Suspense>
          ) : route.view === 'about' ? (
            <Suspense fallback={<div className="container" style={{ minHeight: '60vh' }} />}>
              <AboutView />
            </Suspense>
          ) : (
            <HomeView
              selectedPillar={selectedPillar}
              onSelectPillar={setSelectedPillar}
              onOpenPost={handleOpenPost}
              onOpenColumn={handleOpenColumn}
            />
          )}
        </main>

        <Footer onNavigate={handleNavigate} wide={isDocsMode} />

        {paletteOpen && (
          <Suspense fallback={null}>
            <CommandPalette
              open={paletteOpen}
              onClose={() => setPaletteOpen(false)}
              onOpenPost={handleOpenPost}
              onOpenColumn={handleOpenColumn}
              onSelectKeyword={handleJumpKeyword}
            />
          </Suspense>
        )}
      </div>
    </LocaleContext.Provider>
  );
}

export default App;
