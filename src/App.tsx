import { useCallback, useEffect, useState } from 'react';
import { BRAND, PILLAR_MAP, type PillarId } from './data/brand';
import { getPostBySlug } from './data/posts';
import { Header, type NavTab } from './components/Header';
import { HomeView } from './components/HomeView';
import { ColumnsView } from './components/ColumnsView';
import { ArchiveView } from './components/ArchiveView';
import { AboutView } from './components/AboutView';
import { ArticleReader } from './components/ArticleReader';
import { CommandPalette } from './components/CommandPalette';
import { Footer } from './components/Footer';

type RouteState =
  | { view: 'home' }
  | { view: 'columns'; pillar: PillarId | null }
  | { view: 'archive' }
  | { view: 'about' }
  | { view: 'post'; slug: string };

function parseHashRoute(hash: string): RouteState {
  const cleaned = hash.replace(/^#\/?/, '').trim();
  if (!cleaned) return { view: 'home' };

  const parts = cleaned.split('/').filter(Boolean);
  if (parts[0] === 'columns') {
    const maybePillar = parts[1];
    return {
      view: 'columns',
      pillar: maybePillar && maybePillar in PILLAR_MAP ? (maybePillar as PillarId) : null,
    };
  }
  if (parts[0] === 'archive') return { view: 'archive' };
  if (parts[0] === 'about') return { view: 'about' };
  if (parts[0] === 'post' && parts[1]) {
    return { view: 'post', slug: decodeURIComponent(parts[1]) };
  }
  return { view: 'home' };
}

function getInitialTheme(): 'light' | 'dark' {
  if (typeof document !== 'undefined') {
    const attr = document.documentElement.getAttribute('data-theme');
    if (attr === 'dark' || attr === 'light') return attr;
  }
  return 'light';
}

export function App() {
  const [route, setRoute] = useState<RouteState>(() => parseHashRoute(window.location.hash));
  const [selectedPillar, setSelectedPillar] = useState<PillarId | 'all'>('all');
  const [theme, setTheme] = useState<'light' | 'dark'>(getInitialTheme);
  const [paletteOpen, setPaletteOpen] = useState(false);

  // Sync with browser hash navigation
  useEffect(() => {
    const onHashChange = () => {
      setRoute(parseHashRoute(window.location.hash));
    };
    window.addEventListener('hashchange', onHashChange);
    return () => window.removeEventListener('hashchange', onHashChange);
  }, []);

  // Update document title dynamically
  useEffect(() => {
    if (route.view === 'post') {
      const post = getPostBySlug(route.slug);
      document.title = post ? `${post.title} · ${BRAND.repoName}` : `${BRAND.siteTitle}`;
    } else if (route.view === 'columns') {
      document.title = `专栏 · ${BRAND.siteTitle}`;
    } else if (route.view === 'archive') {
      document.title = `归档 · ${BRAND.siteTitle}`;
    } else if (route.view === 'about') {
      document.title = `关于 · ${BRAND.siteTitle}`;
    } else {
      document.title = `${BRAND.siteTitle} | ${BRAND.zhName}`;
    }
  }, [route]);

  // Global ⌘K / Ctrl+K command palette shortcut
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

  const pushHash = useCallback((nextHash: string, scrollTop = true) => {
    if (window.location.hash !== nextHash) {
      window.location.hash = nextHash;
    } else {
      setRoute(parseHashRoute(nextHash));
    }
    if (scrollTop) {
      window.scrollTo({ top: 0, behavior: 'smooth' });
    }
  }, []);

  const handleNavigate = useCallback(
    (tab: NavTab) => {
      if (tab === 'home') pushHash('#/');
      else if (tab === 'columns') pushHash('#/columns');
      else if (tab === 'archive') pushHash('#/archive');
      else if (tab === 'about') pushHash('#/about');
    },
    [pushHash],
  );

  const handleOpenPost = useCallback(
    (slug: string) => {
      pushHash(`#/post/${encodeURIComponent(slug)}`, false);
    },
    [pushHash],
  );

  const handleOpenColumn = useCallback(
    (pillarId: PillarId) => {
      pushHash(`#/columns/${pillarId}`, false);
    },
    [pushHash],
  );

  const handleToggleTheme = useCallback(() => {
    setTheme((prev) => {
      const next = prev === 'dark' ? 'light' : 'dark';
      document.documentElement.setAttribute('data-theme', next);
      try {
        localStorage.setItem('syscraft-theme', next);
      } catch {
        // Ignore storage errors in sandboxed previews
      }
      return next;
    });
  }, []);

  const activeNavTab: NavTab =
    route.view === 'columns'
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
        onNavigate={handleNavigate}
        onToggleTheme={handleToggleTheme}
        onOpenSearch={() => setPaletteOpen(true)}
      />

      <main className="app-main">
        {route.view === 'post' && activePost ? (
          <ArticleReader
            key={activePost.slug}
            post={activePost}
            onBack={() => pushHash('#/')}
            onOpenPost={handleOpenPost}
            onOpenColumn={handleOpenColumn}
          />
        ) : route.view === 'columns' ? (
          <ColumnsView focusPillar={route.pillar} onOpenPost={handleOpenPost} />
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

      <Footer onNavigate={handleNavigate} />

      {paletteOpen && (
        <CommandPalette
          open={paletteOpen}
          onClose={() => setPaletteOpen(false)}
          onOpenPost={handleOpenPost}
          onOpenColumn={handleOpenColumn}
        />
      )}
    </div>
  );
}

export default App;
