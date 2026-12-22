import { useState } from 'react';
import { ChevronRight, X } from './Icons';
import { PILLARS, type PillarId } from '../data/brand';
import {
  getKeywordsForLocale,
  getPostsByCategory,
  getPostsForLocale,
  prefetchPost,
} from '../data/posts';
import { useLocale } from '../lib/i18n';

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

  const [openGroups, setOpenGroups] = useState<Record<PillarId, boolean>>(() =>
    PILLARS.reduce(
      (acc, pillar) => {
        acc[pillar.id] = getPostsByCategory(pillar.id, locale).length > 0;
        return acc;
      },
      {} as Record<PillarId, boolean>,
    ),
  );

  const toggleGroup = (id: PillarId) => {
    setOpenGroups((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  const renderTree = (closeOnSelect: boolean) => (
    <>
      <button
        type="button"
        className={`sidebar-overview-link${isOverviewActive && !activeKeyword ? ' is-active' : ''}`}
        onClick={() => {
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
        className="docs-sidebar"
        aria-label={isEn ? 'Columns navigation tree' : '专栏文章目录树'}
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
            className="drawer-panel"
            aria-label={isEn ? 'Mobile navigation drawer' : '移动端文章目录抽屉'}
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
