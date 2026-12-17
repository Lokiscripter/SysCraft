import { useCallback, useEffect, useState, type MouseEvent } from 'react';
import { flushSync } from 'react-dom';
import { BRAND, type PillarId } from './data/brand';
import { getPostBySlug } from './data/posts';
import {
  parseCurrentLocationRoute,
  parseRoutePath,
  pushRoute,
  resolveInitialRoute,
  routeToPath,
  usesHashRouting,
  type RouteState,
} from './lib/router';
import { Header, type NavTab } from './components/Header';
import { HomeView } from './components/HomeView';
import { ColumnsView } from './components/ColumnsView';
import { ArchiveView } from './components/ArchiveView';
import { AboutView } from './components/AboutView';
import { ArticleReader } from './components/ArticleReader';
import { CommandPalette } from './components/CommandPalette';
import { Footer } from './components/Footer';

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

export function App() {
  const [route, setRoute] = useState<RouteState>(() => resolveInitialRoute());
  const [selectedPillar, setSelectedPillar] = useState<PillarId | 'all'>('all');
  const [columnsKeyword, setColumnsKeyword] = useState<string>('');
  const [theme, setTheme] = useState<'light' | 'dark'>(getInitialTheme);
  const [paletteOpen, setPaletteOpen] = useState(false);

  useEffect(() => {
    const onPopState = () => {
      setRoute(parseCurrentLocationRoute());
    };
    const onHashChange = () => {
      if (usesHashRouting()) {
        setRoute(parseRoutePath(window.location.hash));
        return;
      }
      if (window.location.hash.startsWith('#/')) {
        const nextRoute = parseRoutePath(window.location.hash);
        const canonicalPath = routeToPath(nextRoute);
        try {
          window.history.replaceState(null, '', canonicalPath);
        } catch {
          // Ignore History API errors in restricted preview sandboxes
        }
        setRoute(nextRoute);
      }
    };

    window.addEventListener('popstate', onPopState);
    window.addEventListener('hashchange', onHashChange);
    return () => {
      window.removeEventListener('popstate', onPopState);
      window.removeEventListener('hashchange', onHashChange);
    };
  }, []);

  useEffect(() => {
    let nextTitle: string;
    if (route.view === 'post') {
      const post = getPostBySlug(route.slug);
      nextTitle = post ? `${post.title} · ${BRAND.repoName}` : `${BRAND.siteTitle}`;
    } else if (route.view === 'columns') {
      nextTitle = `专栏 · ${BRAND.siteTitle}`;
    } else if (route.view === 'archive') {
      nextTitle = `归档 · ${BRAND.siteTitle}`;
    } else if (route.view === 'about') {
      nextTitle = `关于 · ${BRAND.siteTitle}`;
    } else {
      nextTitle = `${BRAND.repoName} · ${BRAND.zhName}`;
    }
    document.title = nextTitle;

    const canonicalUrl = `${BRAND.siteUrl}${routeToPath(route)}`;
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
  }, [route]);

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

  const navigate = useCallback((nextRoute: RouteState, scrollTop = true) => {
    pushRoute(nextRoute, scrollTop);
    setRoute(nextRoute);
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
    (slug: string) => {
      navigate({ view: 'post', slug }, false);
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

  const isDocsMode = route.view === 'columns' || route.view === 'post';

  const activeNavTab: NavTab =
    route.view === 'columns' || route.view === 'post'
      ? 'columns'
      : route.view === 'archive'
        ? 'archive'
        : route.view === 'about'
          ? 'about'
          : 'home';

  const activePost = route.view === 'post' ? getPostBySlug(route.slug) : undefined;

  return (
    <div className="app-shell">
      <Header
        activeTab={activeNavTab}
        theme={theme}
        wide={isDocsMode}
        onNavigate={handleNavigate}
        onToggleTheme={handleToggleTheme}
        onOpenSearch={() => setPaletteOpen(true)}
      />

      <main className="app-main">
        {route.view === 'post' && activePost ? (
          <ArticleReader
            key={activePost.slug}
            post={activePost}
            onNavigate={handleNavigate}
            onOpenPost={handleOpenPost}
            onOpenColumn={handleOpenColumn}
            onSelectOverview={() => navigate({ view: 'columns', pillar: null })}
            onSelectKeyword={setColumnsKeyword}
          />
        ) : route.view === 'columns' ? (
          <ColumnsView
            focusPillar={route.pillar}
            activeKeyword={columnsKeyword}
            onSelectKeyword={setColumnsKeyword}
            onOpenPost={handleOpenPost}
            onSelectOverview={() => navigate({ view: 'columns', pillar: null })}
          />
        ) : route.view === 'archive' ? (
          <ArchiveView onOpenPost={handleOpenPost} />
        ) : route.view === 'about' ? (
          <AboutView onOpenColumn={handleOpenColumn} />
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
        <CommandPalette
          open={paletteOpen}
          onClose={() => setPaletteOpen(false)}
          onOpenPost={handleOpenPost}
          onOpenColumn={handleOpenColumn}
          onSelectKeyword={handleJumpKeyword}
        />
      )}
    </div>
  );
}

export default App;
