import { useCallback, useEffect, useLayoutEffect, useRef, useState, type MouseEvent } from 'react';
import { Moon, Search, Sun } from './Icons';
import { BRAND } from '../data/brand';
import { getNavLabel, useLocale } from '../lib/i18n';

export type NavTab = 'home' | 'columns' | 'archive' | 'about';

interface HeaderProps {
  activeTab: NavTab;
  theme: 'light' | 'dark';
  wide?: boolean;
  onNavigate: (tab: NavTab) => void;
  onToggleTheme: (event: MouseEvent<HTMLButtonElement>) => void;
  onToggleLocale: () => void;
  onPrefetchLocale: () => void;
  onOpenSearch: () => void;
}

const NAV_TABS: readonly NavTab[] = ['home', 'columns', 'archive', 'about'];

export function Header({
  activeTab,
  theme,
  wide = false,
  onNavigate,
  onToggleTheme,
  onToggleLocale,
  onPrefetchLocale,
  onOpenSearch,
}: HeaderProps) {
  const { locale } = useLocale();
  const isEn = locale === 'en';
  const [scrolled, setScrolled] = useState(false);
  const scrolledRef = useRef(false);
  const navBtnRefs = useRef<Record<string, HTMLButtonElement | null>>({});
  const navBarRef = useRef<HTMLSpanElement>(null);
  const navReadyRef = useRef(false);
  const prevLocaleRef = useRef(locale);

  const syncNavBar = useCallback(
    (instant: boolean) => {
      const btn = navBtnRefs.current[activeTab];
      const bar = navBarRef.current;
      if (!btn || !bar) return;

      const cs = window.getComputedStyle(btn);
      const padLeft = parseFloat(cs.paddingLeft) || 0;
      const padRight = parseFloat(cs.paddingRight) || 0;
      const left = btn.offsetLeft + padLeft;
      const width = Math.max(12, btn.offsetWidth - padLeft - padRight);
      const nextTransform = `translate3d(${left}px, 0, 0)`;

      if (instant || !navReadyRef.current) {
        navReadyRef.current = true;
        bar.style.transition = 'none';
        bar.style.transform = nextTransform;
        bar.style.width = `${width}px`;
        void bar.offsetWidth;
        bar.style.transition = '';
        bar.style.opacity = '1';
        return;
      }

      bar.style.transform = nextTransform;
      bar.style.width = `${width}px`;
      bar.style.opacity = '1';
    },
    [activeTab],
  );

  useLayoutEffect(() => {
    const localeChanged = prevLocaleRef.current !== locale;
    prevLocaleRef.current = locale;
    syncNavBar(localeChanged);
  }, [syncNavBar, locale]);

  useEffect(() => {
    let rafId = 0;
    const schedule = () => {
      if (!rafId) {
        rafId = window.requestAnimationFrame(() => {
          rafId = 0;
          syncNavBar(true);
        });
      }
    };
    window.addEventListener('resize', schedule, { passive: true });
    document.fonts?.addEventListener?.('loadingdone', schedule);
    return () => {
      window.removeEventListener('resize', schedule);
      document.fonts?.removeEventListener?.('loadingdone', schedule);
      if (rafId) window.cancelAnimationFrame(rafId);
    };
  }, [syncNavBar]);

  useEffect(() => {
    let rafId = 0;
    const sync = () => {
      rafId = 0;
      const next = window.scrollY > 10;
      if (next !== scrolledRef.current) {
        scrolledRef.current = next;
        setScrolled(next);
      }
    };
    const onScroll = () => {
      if (!rafId) {
        rafId = window.requestAnimationFrame(sync);
      }
    };
    sync();
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => {
      window.removeEventListener('scroll', onScroll);
      if (rafId) window.cancelAnimationFrame(rafId);
    };
  }, []);

  const themeLabel = isEn
    ? theme === 'dark'
      ? 'Switch to light mode'
      : 'Switch to dark mode'
    : theme === 'dark'
      ? '切换浅色模式'
      : '切换深色模式';

  const langToggleLabel = isEn ? '切换为中文' : 'Switch to English';

  return (
    <header className={`site-header${scrolled ? ' is-scrolled' : ''}`}>
      <div className={`${wide ? 'container-wide' : 'container'} header-inner`}>
        <button
          type="button"
          className="brand-lockup"
          onClick={() => onNavigate('home')}
          aria-label={isEn ? `${BRAND.repoName} Home` : `${BRAND.repoName} 首页`}
        >
          <span className="brand-mark" aria-hidden="true">
            <svg width="14" height="14" viewBox="0 0 16 16" fill="none">
              <path
                d="M2 4h12M2 8h7.5M2 12h12"
                stroke="currentColor"
                strokeWidth="1.75"
                strokeLinecap="square"
              />
              <rect x="12" y="6.8" width="2.4" height="2.4" fill="var(--accent)" />
            </svg>
          </span>
          <span className="brand-wordmark">{BRAND.repoName}</span>
          <span className="brand-byline">by {BRAND.author}</span>
        </button>

        <nav className="header-nav" aria-label={isEn ? 'Primary navigation' : '主导航'}>
          <span ref={navBarRef} className="nav-active-indicator" aria-hidden="true" />
          {NAV_TABS.map((id) => (
            <button
              key={id}
              ref={(el) => {
                navBtnRefs.current[id] = el;
              }}
              type="button"
              id={`nav-${id}`}
              className={`nav-link${activeTab === id ? ' is-active' : ''}`}
              aria-current={activeTab === id ? 'page' : undefined}
              onClick={() => onNavigate(id)}
            >
              {getNavLabel(id, locale)}
            </button>
          ))}
        </nav>

        <div className="header-actions">
          <button
            type="button"
            id="cmd-search-trigger"
            className="cmd-trigger"
            onClick={onOpenSearch}
            aria-label={isEn ? 'Search notes (Command+K)' : '站内搜索（快捷键 Command+K）'}
          >
            <Search size={15} strokeWidth={1.75} aria-hidden="true" />
            <span className="cmd-label">{isEn ? 'Search' : '搜索笔记'}</span>
            <span className="cmd-kbd" aria-hidden="true">⌘K</span>
          </button>

          <button
            type="button"
            id="lang-toggle-btn"
            className="lang-toggle-btn"
            onClick={onToggleLocale}
            onPointerEnter={onPrefetchLocale}
            onFocus={onPrefetchLocale}
            aria-label={langToggleLabel}
            title={langToggleLabel}
          >
            <span className="lang-toggle-desktop" aria-hidden="true">
              <span lang="zh-CN" className={`lang-code${!isEn ? ' is-active' : ''}`}>
                中
              </span>
              <span className="lang-sep">/</span>
              <span lang="en" className={`lang-code${isEn ? ' is-active' : ''}`}>
                EN
              </span>
            </span>
            <span className="lang-toggle-mobile" aria-hidden="true">
              {isEn ? '中' : 'EN'}
            </span>
          </button>

          <button
            type="button"
            id="theme-toggle-btn"
            className="icon-btn"
            onClick={onToggleTheme}
            aria-label={themeLabel}
            title={themeLabel}
          >
            <span key={theme} className="theme-icon-swap" aria-hidden="true">
              {theme === 'dark' ? (
                <Sun size={16} strokeWidth={1.75} />
              ) : (
                <Moon size={16} strokeWidth={1.75} />
              )}
            </span>
          </button>

          <a
            href={BRAND.githubRepo}
            target="_blank"
            rel="noreferrer"
            className="icon-btn header-github-link"
            aria-label={isEn ? 'Visit GitHub repository' : '访问 GitHub 仓库'}
            title={`GitHub · ${BRAND.githubHandle}/${BRAND.githubRepoName}`}
          >
            <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
              <path d="M12 2C6.477 2 2 6.484 2 12.017c0 4.425 2.865 8.18 6.839 9.504.5.092.682-.217.682-.483 0-.237-.008-.868-.013-1.703-2.782.605-3.369-1.343-3.369-1.343-.454-1.158-1.11-1.466-1.11-1.466-.908-.62.069-.608.069-.608 1.003.07 1.53 1.032 1.53 1.032.892 1.53 2.341 1.088 2.91.832.092-.647.35-1.088.636-1.338-2.22-.253-4.555-1.113-4.555-4.951 0-1.093.39-1.988 1.029-2.688-.103-.253-.446-1.272.098-2.65 0 0 .84-.27 2.75 1.026A9.564 9.564 0 0 1 12 6.844a9.59 9.59 0 0 1 2.504.337c1.909-1.296 2.747-1.027 2.747-1.027.546 1.379.202 2.398.1 2.651.64.7 1.028 1.595 1.028 2.688 0 3.848-2.339 4.695-4.566 4.943.359.309.678.92.678 1.855 0 1.338-.012 2.419-.012 2.747 0 .268.18.58.688.482A10.02 10.02 0 0 0 22 12.017C22 6.484 17.522 2 12 2Z" />
            </svg>
          </a>
        </div>
      </div>
    </header>
  );
}
