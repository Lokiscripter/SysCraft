import { useEffect, useRef, useState } from 'react';
import '../styles/reader.css';
import { Eye, PanelLeft } from './Icons';
import {
  PILLARS,
  getPillarDescription,
  getPillarSubLabel,
  type PillarId,
} from '../data/brand';
import {
  formatDisplayDate,
  getKeywordsForLocale,
  getPostsByCategory,
  prefetchPost,
} from '../data/posts';
import {
  formatNoteCount,
  formatReadingMinutes,
  formatViewsTitle,
  getOriginalBadgeTitle,
  useLocale,
} from '../lib/i18n';
import { useTocIndicator } from '../lib/useTocIndicator';
import { formatViewCount, useAllPostViews } from '../lib/views';
import { DocsSidebar } from './DocsSidebar';
import { KeywordSelect } from './KeywordSelect';

interface ColumnsViewProps {
  focusPillar: PillarId | null;
  activeKeyword: string;
  onSelectKeyword: (keyword: string) => void;
  onOpenPost: (slug: string) => void;
  onSelectOverview: () => void;
}

export function ColumnsView({
  focusPillar,
  activeKeyword,
  onSelectKeyword,
  onOpenPost,
  onSelectOverview,
}: ColumnsViewProps) {
  const { locale } = useLocale();
  const isEn = locale === 'en';
  const [mobileDrawerOpen, setMobileDrawerOpen] = useState(false);
  const viewsMap = useAllPostViews();
  const [activeSection, setActiveSection] = useState<PillarId>(focusPillar ?? PILLARS[0].id);
  const activeSectionRef = useRef<PillarId>(focusPillar ?? PILLARS[0].id);
  const { listRef: tocListRef, railRef: tocRailRef } = useTocIndicator(activeSection);

  const allKeywords = getKeywordsForLocale(locale);
  const effectiveKeyword = allKeywords.some((k) => k.name === activeKeyword) ? activeKeyword : '';
  const originalTitle = getOriginalBadgeTitle(locale);

  useEffect(() => {
    if (!focusPillar) return;
    const el = document.getElementById(`column-${focusPillar}`);
    if (el) {
      el.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  }, [focusPillar]);

  useEffect(() => {
    let rafId = 0;
    let offsets: Array<{ id: PillarId; top: number }> = [];

    const measure = () => {
      const scrollY = window.scrollY;
      offsets = [];
      for (const pillar of PILLARS) {
        const el = document.getElementById(`column-${pillar.id}`);
        if (el) {
          offsets.push({ id: pillar.id, top: el.getBoundingClientRect().top + scrollY });
        }
      }
    };

    const sync = () => {
      rafId = 0;
      const threshold = window.scrollY + 128;
      let current: PillarId = offsets[0]?.id ?? PILLARS[0].id;
      for (const item of offsets) {
        if (item.top <= threshold) {
          current = item.id;
        }
      }
      if (current !== activeSectionRef.current) {
        activeSectionRef.current = current;
        setActiveSection(current);
      }
    };

    const onScroll = () => {
      if (!rafId) {
        rafId = window.requestAnimationFrame(sync);
      }
    };

    const onLayoutChange = () => {
      if (!rafId) {
        rafId = window.requestAnimationFrame(() => {
          measure();
          sync();
        });
      }
    };

    measure();
    sync();
    window.addEventListener('scroll', onScroll, { passive: true });
    window.addEventListener('resize', onLayoutChange, { passive: true });
    document.fonts?.addEventListener?.('loadingdone', onLayoutChange);
    return () => {
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('resize', onLayoutChange);
      document.fonts?.removeEventListener?.('loadingdone', onLayoutChange);
      if (rafId) window.cancelAnimationFrame(rafId);
    };
  }, [effectiveKeyword, locale]);

  const scrollToVolume = (id: PillarId) => {
    const el = document.getElementById(`column-${id}`);
    if (el) {
      el.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  };

  return (
    <div className="docs-shell view-enter">
      <div className="docs-mobile-bar">
        <button
          type="button"
          className="drawer-trigger"
          onClick={() => setMobileDrawerOpen(true)}
        >
          <PanelLeft size={15} strokeWidth={1.75} aria-hidden="true" />
          <span>{isEn ? 'Contents' : '展开目录'}</span>
        </button>
        <span className="meta-line">
          {effectiveKeyword
            ? isEn
              ? `Keyword: ${effectiveKeyword}`
              : `关键词：${effectiveKeyword}`
            : isEn
              ? 'Columns Overview'
              : '专栏总览'}
        </span>
      </div>

      <div className="docs-grid">
        <DocsSidebar
          activeSlug={null}
          activePillar={focusPillar ?? activeSection}
          activeKeyword={effectiveKeyword}
          isOverviewActive={true}
          mobileOpen={mobileDrawerOpen}
          onCloseMobile={() => setMobileDrawerOpen(false)}
          onSelectOverview={() => {
            onSelectKeyword('');
            onSelectOverview();
          }}
          onOpenPost={onOpenPost}
          onSelectKeyword={onSelectKeyword}
        />

        <div className="docs-main">
          <header className="docs-columns-header">
            <h1 className="page-title">{isEn ? 'Columns' : '系统专栏'}</h1>

            <div className="docs-type-filter">
              <span className="filter-select-label">
                {isEn ? 'Filter by keyword' : '关键词筛选'}
              </span>
              <KeywordSelect
                id="columns-keyword-select"
                ariaLabel={isEn ? 'Filter column articles by keyword' : '按关键词筛选专栏文章'}
                value={effectiveKeyword}
                options={allKeywords}
                align="left"
                onChange={onSelectKeyword}
              />
              {effectiveKeyword && (
                <button
                  type="button"
                  className="inline-link"
                  style={{ fontSize: 'var(--text-sm)' }}
                  onClick={() => onSelectKeyword('')}
                >
                  {isEn ? 'Clear filter' : '清除筛选'}
                </button>
              )}
            </div>
          </header>

          {/* 2x3 Pillar Overview Cards */}
          <div className="docs-card-grid">
            {PILLARS.map((pillar) => {
              const posts = getPostsByCategory(pillar.id, locale).filter((p) =>
                effectiveKeyword ? p.keywords.includes(effectiveKeyword) : true,
              );
              return (
                <button
                  key={pillar.id}
                  type="button"
                  className="docs-pillar-card"
                  onClick={() => scrollToVolume(pillar.id)}
                >
                  <div className="docs-pillar-card-head">
                    <span className="docs-pillar-card-title">{pillar.name}</span>
                    <span className="pillar-cell-count tabular">
                      {formatNoteCount(posts.length, locale, 'short')}
                    </span>
                  </div>
                  <span className="column-detail-zh">{getPillarSubLabel(pillar, locale)}</span>
                  <span className="docs-pillar-card-desc">
                    {getPillarDescription(pillar, locale)}
                  </span>
                </button>
              );
            })}
          </div>

          {/* Categorized Article Lists by Volume */}
          <div className="docs-volume-sections">
            {PILLARS.map((pillar) => {
              const posts = getPostsByCategory(pillar.id, locale).filter((p) =>
                effectiveKeyword ? p.keywords.includes(effectiveKeyword) : true,
              );

              if (effectiveKeyword && posts.length === 0) return null;

              return (
                <section
                  key={pillar.id}
                  id={`column-${pillar.id}`}
                  className="docs-volume-block"
                  aria-labelledby={`col-title-${pillar.id}`}
                >
                  <div className="docs-volume-head">
                    <h2 id={`col-title-${pillar.id}`} className="section-heading">
                      {pillar.name}
                    </h2>
                    <span className="column-detail-zh">{getPillarSubLabel(pillar, locale)}</span>
                  </div>

                  <div className="column-posts">
                    {posts.length === 0 ? (
                      <p className="column-empty">
                        {isEn ? 'No articles published yet.' : '暂未发布文章'}
                      </p>
                    ) : (
                      posts.map((post) => (
                        <button
                          key={post.slug}
                          type="button"
                          className="compact-post-item"
                          onPointerEnter={() => prefetchPost(post.slug, locale)}
                          onFocus={() => prefetchPost(post.slug, locale)}
                          onClick={() => onOpenPost(post.slug)}
                        >
                          <div className="meta-line tabular">
                            {post.original && (
                              <span className="badge-original" title={originalTitle}>
                                Original Method
                              </span>
                            )}
                            {isEn && !post.hasEn && (
                              <span className="badge-zh" title="Currently available in Chinese only">
                                ZH
                              </span>
                            )}
                            <time dateTime={post.date}>{formatDisplayDate(post.date)}</time>
                            <span className="meta-sep" aria-hidden="true">·</span>
                            <span>{formatReadingMinutes(post.readingMinutes, locale)}</span>
                            {viewsMap !== null && (
                              <>
                                <span className="meta-sep" aria-hidden="true">·</span>
                                <span
                                  className="meta-views"
                                  title={formatViewsTitle(viewsMap[post.slug] ?? 0, locale)}
                                >
                                  <Eye size={13} strokeWidth={1.85} aria-hidden="true" />
                                  <span>{formatViewCount(viewsMap[post.slug] ?? 0)}</span>
                                </span>
                              </>
                            )}
                            {post.keywords.length > 0 && (
                              <>
                                <span className="meta-sep" aria-hidden="true">·</span>
                                <span className="meta-pillar">{post.keywords.join(' / ')}</span>
                              </>
                            )}
                          </div>
                          <span className="article-row-title">{post.title}</span>
                          <span className="article-row-summary">{post.summary}</span>
                        </button>
                      ))
                    )}
                  </div>
                </section>
              );
            })}
          </div>
        </div>

        <aside
          className="toc-aside"
          aria-label={isEn ? 'Column navigation on this page' : '本页栏目导航'}
        >
          <div className="toc-heading">{isEn ? 'On this page' : '本页栏目'}</div>
          <ul ref={tocListRef} className="toc-list">
            <span ref={tocRailRef} className="toc-active-rail" aria-hidden="true" />
            {PILLARS.map((pillar) => (
              <li key={pillar.id}>
                <button
                  type="button"
                  data-toc-id={pillar.id}
                  className={`toc-link${activeSection === pillar.id ? ' is-active' : ''}`}
                  onClick={() => scrollToVolume(pillar.id)}
                >
                  {pillar.name}
                </button>
              </li>
            ))}
          </ul>
        </aside>
      </div>
    </div>
  );
}
