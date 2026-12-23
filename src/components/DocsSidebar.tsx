import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { ChevronRight, X } from './Icons';
import { PILLARS, type PillarId } from '../data/brand';
import {
  getKeywordsForLocale,
  getPostsByCategory,
  getPostsForLocale,
  prefetchPost,
} from '../data/posts';
import { useLocale, type Locale } from '../lib/i18n';

// Persist sidebar scroll offsets and group collapse state across ColumnsView <-> ArticleReader remounts
let persistedDesktopScrollTop: number | null = null;
let persistedDrawerScrollTop: number | null = null;
let persistedOpenGroups: Record<PillarId, boolean> | null = null;
let preserveExactDesktopScroll = false;
let preserveExactDrawerScroll = false;

function buildInitialOpenGroups(
  locale: Locale,
  activeSlug: string | null,
  activePillar: PillarId | null,
): Record<PillarId, boolean> {
  const base: Record<PillarId, boolean> = persistedOpenGroups
    ? { ...persistedOpenGroups }
    : PILLARS.reduce(
        (acc, pillar) => {
          acc[pillar.id] = getPostsByCategory(pillar.id, locale).length > 0;
          return acc;
        },
        {} as Record<PillarId, boolean>,
      );

  if (activeSlug && activePillar && !base[activePillar]) {
    base[activePillar] = true;
  }
  return base;
}

function revealActiveItemIfOutOfView(container: HTMLElement): number {
  const activeBtn = container.querySelector<HTMLElement>('.sidebar-post-btn.is-active');
  if (!activeBtn) return container.scrollTop;

  const containerRect = container.getBoundingClientRect();
  const btnRect = activeBtn.getBoundingClientRect();
  const isVisible =
    btnRect.top >= containerRect.top + 8 && btnRect.bottom <= containerRect.bottom - 8;

  if (!isVisible) {
    const targetScrollTop =
      container.scrollTop +
      (btnRect.top - containerRect.top) -
      container.clientHeight / 2 +
      btnRect.height / 2;
    container.scrollTop = Math.max(0, Math.round(targetScrollTop));
  }
  return container.scrollTop;
}

interface DocsSidebarProps {
  activeSlug: string | null;
  activePillar: PillarId | null;
  activeKeyword: string;
  isOverviewActive: boolean;
  mobileOpen: boolean;
  onCloseMobile: () => void;
  onSelectOverview: () => void;
  onOpenPost: (slug: string) => void;
  onSelectKeyword: (keyword: string) => void;
}

export function DocsSidebar({
  activeSlug,
  activePillar,
  activeKeyword,
  isOverviewActive,
  mobileOpen,
  onCloseMobile,
  onSelectOverview,
  onOpenPost,
  onSelectKeyword,
}: DocsSidebarProps) {
  const { locale } = useLocale();
  const isEn = locale === 'en';
  const allPosts = getPostsForLocale(locale);
  const allKeywords = getKeywordsForLocale(locale);

  const sidebarRef = useRef<HTMLElement>(null);
  const drawerRef = useRef<HTMLElement>(null);
  const desktopKeepKeyRef = useRef<string | null | undefined>(undefined);
  const desktopKeepValRef = useRef(false);
  const drawerKeepKeyRef = useRef<string | undefined>(undefined);
  const drawerKeepValRef = useRef(false);

  const [openGroups, setOpenGroups] = useState<Record<PillarId, boolean>>(() =>
    buildInitialOpenGroups(locale, activeSlug, activePillar),
  );

  useEffect(() => {
    persistedOpenGroups = openGroups;
  }, [openGroups]);

  // Restore desktop sidebar scroll synchronously before paint to prevent jump-to-top on navigation
  useLayoutEffect(() => {
    const aside = sidebarRef.current;
    if (!aside || aside.clientHeight === 0) return;

    if (persistedDesktopScrollTop !== null) {
      aside.scrollTop = persistedDesktopScrollTop;
    }

    if (desktopKeepKeyRef.current !== activeSlug) {
      desktopKeepKeyRef.current = activeSlug;
      desktopKeepValRef.current = preserveExactDesktopScroll;
      preserveExactDesktopScroll = false;
    }

    if (!desktopKeepValRef.current && activeSlug) {
      persistedDesktopScrollTop = revealActiveItemIfOutOfView(aside);
    }

    return () => {
      if (aside.clientHeight > 0) {
        persistedDesktopScrollTop = aside.scrollTop;
      }
    };
  }, [activeSlug]);

  // Restore mobile drawer scroll synchronously when opening the drawer
  useLayoutEffect(() => {
    if (!mobileOpen) {
      drawerKeepKeyRef.current = undefined;
      return;
    }
    const drawer = drawerRef.current;
    if (!drawer) return;

    if (persistedDrawerScrollTop !== null) {
      drawer.scrollTop = persistedDrawerScrollTop;
    }

    const drawerKey = `${activeSlug ?? ''}`;
    if (drawerKeepKeyRef.current !== drawerKey) {
      drawerKeepKeyRef.current = drawerKey;
      drawerKeepValRef.current = preserveExactDrawerScroll;
      preserveExactDrawerScroll = false;
    }

    if (!drawerKeepValRef.current && activeSlug) {
      persistedDrawerScrollTop = revealActiveItemIfOutOfView(drawer);
    }

    return () => {
      persistedDrawerScrollTop = drawer.scrollTop;
    };
  }, [mobileOpen, activeSlug]);

  const toggleGroup = (id: PillarId) => {
    setOpenGroups((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  const rememberScrollForRemount = (fromDrawer: boolean) => {
    const aside = sidebarRef.current;
    if (aside && aside.clientHeight > 0) {
      persistedDesktopScrollTop = aside.scrollTop;
      preserveExactDesktopScroll = true;
    }
    if (fromDrawer) {
      const drawer = drawerRef.current;
      if (drawer && drawer.clientHeight > 0) {
        persistedDrawerScrollTop = drawer.scrollTop;
        preserveExactDrawerScroll = true;
      }
    }
  };

  const renderTree = (closeOnSelect: boolean) => (
    <>
      <button
        type="button"
        className={`sidebar-overview-link${isOverviewActive && !activeKeyword ? ' is-active' : ''}`}
        onClick={() => {
          if (!isOverviewActive) {
            rememberScrollForRemount(closeOnSelect);
          }
          onSelectOverview();
          if (closeOnSelect) onCloseMobile();
        }}
      >
        <span>{isEn ? 'Columns Overview' : '专栏总览'}</span>
        <span className="sidebar-type-count tabular">
          {isEn ? allPosts.length : `${allPosts.length} 篇`}
        </span>
      </button>

      <div className="sidebar-groups">
        {PILLARS.map((pillar) => {
          const posts = getPostsByCategory(pillar.id, locale);
          const isOpen = openGroups[pillar.id];
          const isCurrentGroup = activePillar === pillar.id;

          return (
            <div
              key={pillar.id}
              className={`sidebar-group${isOpen ? ' is-open' : ''}`}
            >
              <button
                type="button"
                className={`sidebar-group-toggle${isCurrentGroup ? ' is-current-group' : ''}`}
                aria-expanded={isOpen}
                onClick={() => toggleGroup(pillar.id)}
              >
                <span>{pillar.name}</span>
                <ChevronRight
                  size={15}
                  strokeWidth={1.75}
                  className="sidebar-chevron"
                  aria-hidden="true"
                />
              </button>

              <div className="sidebar-group-collapse">
                <div className="sidebar-group-inner">
                  <ul className="sidebar-post-list">
                    {posts.length === 0 ? (
                      <li className="sidebar-empty">{isEn ? 'No articles yet' : '暂无文章'}</li>
                    ) : (
                      posts.map((post) => {
                        const isActive = activeSlug === post.slug;
                        return (
                          <li key={post.slug}>
                            <button
                              type="button"
                              className={`sidebar-post-btn${isActive ? ' is-active' : ''}`}
                              aria-current={isActive ? 'page' : undefined}
                              onPointerEnter={() => prefetchPost(post.slug, locale)}
                              onFocus={() => prefetchPost(post.slug, locale)}
                              onClick={() => {
                                if (!isActive) {
                                  rememberScrollForRemount(closeOnSelect);
                                }
                                onOpenPost(post.slug);
                                if (closeOnSelect) onCloseMobile();
                              }}
                            >
                              <span>{post.title}</span>
                              {isEn && !post.hasEn && (
                                <span
                                  className="badge-zh badge-zh-inline"
                                  title="Currently available in Chinese only"
                                >
                                  ZH
                                </span>
                              )}
                            </button>
                          </li>
                        );
                      })
                    )}
                  </ul>
                </div>
              </div>
            </div>
          );
        })}
      </div>

      {allKeywords.length > 0 && (
        <div className="sidebar-diataxis">
          <div className="sidebar-section-label">{isEn ? 'Keywords' : '关键词索引'}</div>
          {allKeywords.map((item) => {
            const isSelected = activeKeyword === item.name && isOverviewActive;
            return (
              <button
                key={item.name}
                type="button"
                className={`sidebar-type-btn${isSelected ? ' is-active' : ''}`}
                onClick={() => {
                  if (!isOverviewActive) {
                    rememberScrollForRemount(closeOnSelect);
                  }
                  onSelectKeyword(isSelected ? '' : item.name);
                  if (closeOnSelect) onCloseMobile();
                }}
              >
                <span>{item.name}</span>
                <span className="sidebar-type-count tabular">{item.count}</span>
              </button>
            );
          })}
        </div>
      )}
    </>
  );

  return (
    <>
      <aside
        ref={sidebarRef}
        className="docs-sidebar"
        aria-label={isEn ? 'Columns navigation tree' : '专栏文章目录树'}
        onScroll={(e) => {
          persistedDesktopScrollTop = e.currentTarget.scrollTop;
        }}
      >
        {renderTree(false)}
      </aside>

      {mobileOpen && (
        <>
          <div
            className="drawer-backdrop"
            aria-hidden="true"
            onClick={onCloseMobile}
          />
          <aside
            ref={drawerRef}
            className="drawer-panel"
            aria-label={isEn ? 'Mobile navigation drawer' : '移动端文章目录抽屉'}
            onScroll={(e) => {
              persistedDrawerScrollTop = e.currentTarget.scrollTop;
            }}
          >
            <div className="drawer-header">
              <span className="drawer-title">{isEn ? 'Contents' : '专栏目录'}</span>
              <button
                type="button"
                className="icon-btn"
                aria-label={isEn ? 'Close navigation' : '关闭目录'}
                onClick={onCloseMobile}
              >
                <X size={16} strokeWidth={1.75} aria-hidden="true" />
              </button>
            </div>
            {renderTree(true)}
          </aside>
        </>
      )}
    </>
  );
}
