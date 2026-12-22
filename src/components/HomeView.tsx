import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { ArrowRight, Eye } from './Icons';
import {
  BRAND,
  PILLARS,
  PILLAR_MAP,
  getPillarDescription,
  type PillarId,
} from '../data/brand';
import {
  formatDisplayDate,
  getKeywordsForPosts,
  getPostsByCategory,
  getPostsForLocale,
  prefetchPost,
  type Post,
} from '../data/posts';
import {
  formatNoteCount,
  formatReadingMinutes,
  formatViewsTitle,
  getOriginalBadgeTitle,
  useLocale,
} from '../lib/i18n';
import { useHoverTracker } from '../lib/useHoverTracker';
import { formatViewCount, useAllPostViews } from '../lib/views';
import { KeywordSelect } from './KeywordSelect';
import { SystemsSchematic } from './SystemsSchematic';

interface HomeViewProps {
  selectedPillar: PillarId | 'all';
  onSelectPillar: (pillar: PillarId | 'all') => void;
  onOpenPost: (slug: string) => void;
  onOpenColumn: (pillarId: PillarId) => void;
}

type FilterOption = {
  id: PillarId | 'all';
  label: string;
};

export function HomeView({
  selectedPillar,
  onSelectPillar,
  onOpenPost,
  onOpenColumn,
}: HomeViewProps) {
  const { locale } = useLocale();
  const isEn = locale === 'en';
  const tabsRef = useRef<HTMLDivElement>(null);
  const buttonRefs = useRef<Record<string, HTMLButtonElement | null>>({});
  const [indicator, setIndicator] = useState({ left: 0, width: 0, ready: false, instant: false });
  const prevLocaleRef = useRef(locale);
  const [selectedKeyword, setSelectedKeyword] = useState<string>('');
  const viewsMap = useAllPostViews();
  const { indicatorRef: listHoverRef, onItemEnter: onRowEnter, onListLeave } = useHoverTracker();

  const filterOptions = useMemo<FilterOption[]>(
    () => [
      { id: 'all', label: isEn ? 'All' : '全部笔记' },
      ...PILLARS.map((p) => ({ id: p.id, label: p.shortName })),
    ],
    [isEn],
  );

  const updateIndicator = useCallback(
    (instant = false) => {
      const activeBtn = buttonRefs.current[selectedPillar];
      const container = tabsRef.current;
      if (!activeBtn || !container) return;
      const nextLeft = activeBtn.offsetLeft;
      const nextWidth = activeBtn.offsetWidth;
      setIndicator((prev) =>
        prev.ready && prev.left === nextLeft && prev.width === nextWidth && prev.instant === instant
          ? prev
          : { left: nextLeft, width: nextWidth, ready: true, instant },
      );
    },
    [selectedPillar],
  );

  useLayoutEffect(() => {
    const localeChanged = prevLocaleRef.current !== locale;
    prevLocaleRef.current = locale;
    updateIndicator(localeChanged);
  }, [updateIndicator, locale]);

  useEffect(() => {
    let rafId = 0;
    const scheduleUpdate = () => {
      if (!rafId) {
        rafId = window.requestAnimationFrame(() => {
          rafId = 0;
          updateIndicator(true);
        });
      }
    };
    window.addEventListener('resize', scheduleUpdate, { passive: true });
    const fonts = document.fonts;
    if (fonts) {
      fonts.ready?.then(scheduleUpdate).catch(() => {});
      fonts.addEventListener?.('loadingdone', scheduleUpdate);
    }
    return () => {
      window.removeEventListener('resize', scheduleUpdate);
      fonts?.removeEventListener?.('loadingdone', scheduleUpdate);
      if (rafId) window.cancelAnimationFrame(rafId);
    };
  }, [updateIndicator]);

  const allPosts = getPostsForLocale(locale);
  const byPillar: readonly Post[] =
    selectedPillar === 'all' ? allPosts : getPostsByCategory(selectedPillar, locale);

  const availableKeywords = getKeywordsForPosts(byPillar, locale);
  const activeKeyword = availableKeywords.some((k) => k.name === selectedKeyword)
    ? selectedKeyword
    : '';

  const filteredPosts = activeKeyword
    ? byPillar.filter((post) => post.keywords.includes(activeKeyword))
    : byPillar;

  const leadPost =
    selectedPillar === 'all' && !activeKeyword
      ? filteredPosts.find((p) => p.featured) ?? filteredPosts[0]
      : undefined;

  const listPosts = leadPost
    ? filteredPosts.filter((p) => p.slug !== leadPost.slug)
    : filteredPosts;

  const activePillarMeta = selectedPillar === 'all' ? null : PILLAR_MAP[selectedPillar];
  const latestPost = allPosts[0];
  const originalTitle = getOriginalBadgeTitle(locale);

  const handleSelectPillar = (next: PillarId | 'all') => {
    onSelectPillar(next);
    setSelectedKeyword('');
  };

  return (
    <div className="container view-enter">
      {/* Opening Editorial Masthead */}
      <section className="masthead-band" aria-labelledby="masthead-h1">
        <div className="masthead-grid">
          <div className="masthead-copy">
            <h1 id="masthead-h1" className="masthead-title">
              {BRAND.repoName}
            </h1>
            <p className="masthead-en">{BRAND.enSlogan}</p>
            {latestPost && (
              <div className="masthead-action-row">
                <button
                  type="button"
                  id="hero-read-featured"
                  className="primary-action"
                  onPointerEnter={() => prefetchPost(latestPost.slug, locale)}
                  onFocus={() => prefetchPost(latestPost.slug, locale)}
                  onClick={() => onOpenPost(latestPost.slug)}
                >
                  <span>{isEn ? 'Read latest note' : '阅读最新文章'}</span>
                  <ArrowRight size={15} strokeWidth={1.75} aria-hidden="true" />
                </button>
              </div>
            )}
          </div>

          <SystemsSchematic
            activePillar={selectedPillar}
            onSelectPillar={handleSelectPillar}
          />
        </div>
      </section>

      {/* Live Engineering Notes Index */}
      <section className="feed-section" aria-labelledby="feed-heading">
        <div className="feed-header">
          <h2 id="feed-heading" className="section-heading">
            {isEn ? 'Engineering Notes' : '工程笔记'}
          </h2>

          <div className="feed-controls">
            <div className="pillar-tabs-wrap">
              <div
                ref={tabsRef}
                className="pillar-tabs"
                role="tablist"
                aria-label={isEn ? 'Filter notes by column' : '按专栏筛选笔记'}
              >
                {indicator.ready && (
                  <span
                    className="pillar-tab-indicator"
                    aria-hidden="true"
                    style={{
                      width: `${indicator.width}px`,
                      transform: `translateX(${indicator.left}px)`,
                      transition: indicator.instant ? 'none' : undefined,
                    }}
                  />
                )}
                {filterOptions.map((opt) => (
                  <button
                    key={opt.id}
                    ref={(el) => {
                      buttonRefs.current[opt.id] = el;
                    }}
                    type="button"
                    role="tab"
                    id={`tab-filter-${opt.id}`}
                    aria-selected={selectedPillar === opt.id}
                    className={`pillar-tab${selectedPillar === opt.id ? ' is-active' : ''}`}
                    onClick={() => handleSelectPillar(opt.id)}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            <KeywordSelect
              id="home-keyword-filter"
              ariaLabel={isEn ? 'Filter notes by keyword' : '按关键词筛选笔记'}
              value={activeKeyword}
              options={availableKeywords}
              align="right"
              onChange={setSelectedKeyword}
            />
          </div>
        </div>

        {activePillarMeta && (
          <div className="pillar-context-bar">
            <span>{getPillarDescription(activePillarMeta, locale)}</span>
            <button
              type="button"
              className="inline-link"
              onClick={() => onOpenColumn(activePillarMeta.id)}
            >
              {isEn ? 'Open column' : '进入专栏阅读'}
            </button>
          </div>
        )}

        {/* Featured Lead Essay */}
        {leadPost && (
          <article
            className="featured-band"
            onPointerEnter={() => prefetchPost(leadPost.slug, locale)}
            onClick={() => onOpenPost(leadPost.slug)}
          >
            <div className="featured-main">
              <div className="meta-line tabular">
                <span className="meta-pillar">{PILLAR_MAP[leadPost.category].name}</span>
                {leadPost.original && (
                  <span className="badge-original" title={originalTitle}>
                    Original Method
                  </span>
                )}
                {isEn && !leadPost.hasEn && (
                  <span className="badge-zh" title="Currently available in Chinese only">
                    ZH
                  </span>
                )}
                <span className="meta-sep" aria-hidden="true">·</span>
                <time dateTime={leadPost.date}>{formatDisplayDate(leadPost.date)}</time>
                <span className="meta-sep" aria-hidden="true">·</span>
                <span>{formatReadingMinutes(leadPost.readingMinutes, locale)}</span>
                {viewsMap !== null && (
                  <>
                    <span className="meta-sep" aria-hidden="true">·</span>
                    <span
                      className="meta-views"
                      title={formatViewsTitle(viewsMap[leadPost.slug] ?? 0, locale)}
                    >
                      <Eye size={13} strokeWidth={1.85} aria-hidden="true" />
                      <span>{formatViewCount(viewsMap[leadPost.slug] ?? 0)}</span>
                    </span>
                  </>
                )}
                {leadPost.keywords.length > 0 && (
                  <>
                    <span className="meta-sep" aria-hidden="true">·</span>
                    <span>{leadPost.keywords.slice(0, 3).join(' / ')}</span>
                  </>
                )}
              </div>
              <h3 className="featured-title">{leadPost.title}</h3>
              <p className="featured-summary">{leadPost.summary}</p>
            </div>
            <span className="read-cue">
              <span>{isEn ? 'Read article' : '阅读全文'}</span>
              <ArrowRight size={15} strokeWidth={1.75} className="row-arrow" aria-hidden="true" />
            </span>
          </article>
        )}

        {/* Chronological List */}
        {filteredPosts.length === 0 ? (
          <div className="palette-empty" style={{ textAlign: 'left', padding: '28px 0' }}>
            {activeKeyword
              ? isEn
                ? 'No matching notes for this keyword. Try another keyword or column.'
                : '当前关键词下暂无匹配笔记，可切换其他关键词或专栏查看。'
              : isEn
                ? 'No articles published in this column yet.'
                : '当前专栏暂未发布文章。'}
          </div>
        ) : listPosts.length > 0 ? (
          <div className="article-list" role="list" onPointerLeave={onListLeave}>
            <span ref={listHoverRef} className="hover-tracker-pill list-hover-pill" aria-hidden="true" />
            {listPosts.map((post, idx) => (
              <button
                key={post.slug}
                type="button"
                role="listitem"
                className="article-row stagger-item"
                style={{ ['--stagger-index' as string]: idx }}
                onPointerEnter={(e) => {
                  prefetchPost(post.slug, locale);
                  onRowEnter(e.currentTarget);
                }}
                onFocus={(e) => {
                  prefetchPost(post.slug, locale);
                  onRowEnter(e.currentTarget);
                }}
                onClick={() => onOpenPost(post.slug)}
              >
                <time className="article-row-date tabular" dateTime={post.date}>
                  {formatDisplayDate(post.date)}
                </time>

                <span className="article-row-body">
                  <span className="article-row-title">
                    {post.title}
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
                  </span>
                  <span className="article-row-summary">{post.summary}</span>
                </span>

                <span className="article-row-aside tabular">
                  <span className="meta-pillar">{PILLAR_MAP[post.category].shortName}</span>
                  {post.keywords[0] && <span>{post.keywords[0]}</span>}
                  <span>{formatReadingMinutes(post.readingMinutes, locale, true)}</span>
                  {viewsMap !== null && (
                    <span
                      className="meta-views"
                      title={formatViewsTitle(viewsMap[post.slug] ?? 0, locale)}
                    >
                      <Eye size={13} strokeWidth={1.85} aria-hidden="true" />
                      <span>{formatViewCount(viewsMap[post.slug] ?? 0)}</span>
                    </span>
                  )}
                  <ArrowRight size={15} strokeWidth={1.75} className="row-arrow" aria-hidden="true" />
                </span>
              </button>
            ))}
          </div>
        ) : null}
      </section>

      {/* Six Core Content Pillars Overview */}
      <section className="pillars-band" aria-labelledby="pillars-heading">
        <div className="band-intro">
          <h2 id="pillars-heading" className="section-heading">
            {isEn ? 'Browse by Column' : '按栏目浏览'}
          </h2>
        </div>

        <div className="pillars-grid">
          {PILLARS.map((pillar) => {
            const count = getPostsByCategory(pillar.id, locale).length;
            return (
              <button
                key={pillar.id}
                type="button"
                className="pillar-cell"
                onClick={() => onOpenColumn(pillar.id)}
              >
                <div className="pillar-cell-head">
                  <h3 className="pillar-cell-title">{pillar.name}</h3>
                  <span className="pillar-cell-count tabular">
                    {formatNoteCount(count, locale, 'full')}
                  </span>
                </div>
                <p className="pillar-cell-desc">{getPillarDescription(pillar, locale)}</p>
              </button>
            );
          })}
        </div>
      </section>
    </div>
  );
}
