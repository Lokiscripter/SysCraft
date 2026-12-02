import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { ArrowRight } from 'lucide-react';
import {
  BRAND,
  DIATAXIS_MAP,
  DIATAXIS_TYPES,
  PILLARS,
  PILLAR_MAP,
  type DiataxisType,
  type PillarId,
} from '../data/brand';
import { ALL_POSTS, formatDisplayDate, getPostsByCategory, type Post } from '../data/posts';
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

const FILTER_OPTIONS: FilterOption[] = [
  { id: 'all', label: '全部笔记' },
  ...PILLARS.map((p) => ({ id: p.id, label: p.shortName })),
];

export function HomeView({
  selectedPillar,
  onSelectPillar,
  onOpenPost,
  onOpenColumn,
}: HomeViewProps) {
  const tabsRef = useRef<HTMLDivElement>(null);
  const buttonRefs = useRef<Record<string, HTMLButtonElement | null>>({});
  const [indicator, setIndicator] = useState({ left: 0, width: 0, ready: false });
  const [selectedDocType, setSelectedDocType] = useState<DiataxisType | 'all'>('all');

  const updateIndicator = useCallback(() => {
    const activeBtn = buttonRefs.current[selectedPillar];
    const container = tabsRef.current;
    if (!activeBtn || !container) return;
    setIndicator({
      left: activeBtn.offsetLeft,
      width: activeBtn.offsetWidth,
      ready: true,
    });
  }, [selectedPillar]);

  useLayoutEffect(() => {
    updateIndicator();
  }, [updateIndicator]);

  useEffect(() => {
    const onResize = () => updateIndicator();
    window.addEventListener('resize', onResize);
    if (document.fonts && document.fonts.ready) {
      document.fonts.ready.then(updateIndicator).catch(() => {});
    }
    return () => window.removeEventListener('resize', onResize);
  }, [updateIndicator]);

  const byPillar: readonly Post[] =
    selectedPillar === 'all' ? ALL_POSTS : getPostsByCategory(selectedPillar);

  const filteredPosts =
    selectedDocType === 'all'
      ? byPillar
      : byPillar.filter((post) => post.docType === selectedDocType);

  const leadPost =
    selectedPillar === 'all' && selectedDocType === 'all'
      ? filteredPosts.find((p) => p.featured) ?? filteredPosts[0]
      : undefined;

  const listPosts = leadPost
    ? filteredPosts.filter((p) => p.slug !== leadPost.slug)
    : filteredPosts;

  const activePillarMeta = selectedPillar === 'all' ? null : PILLAR_MAP[selectedPillar];
  const latestPost = ALL_POSTS[0];

  return (
    <div className="container view-enter">
      {/* Opening Editorial Masthead */}
      <section className="masthead-band" aria-labelledby="masthead-h1">
        <div className="masthead-grid">
          <div className="masthead-copy">
            <h1 id="masthead-h1" className="masthead-title">
              {BRAND.zhName}
            </h1>
            <p className="masthead-slogan">{BRAND.zhSlogan}</p>
            <p className="masthead-en">{BRAND.enSlogan}</p>
            {latestPost && (
              <div className="masthead-action-row">
                <button
                  type="button"
                  id="hero-read-featured"
                  className="primary-action"
                  onClick={() => onOpenPost(latestPost.slug)}
                >
                  <span>阅读最新文章</span>
                  <ArrowRight size={15} strokeWidth={1.75} aria-hidden="true" />
                </button>
              </div>
            )}
          </div>

          <SystemsSchematic
            activePillar={selectedPillar}
            onSelectPillar={onSelectPillar}
          />
        </div>
      </section>

      {/* Live Engineering Notes Index */}
      <section className="feed-section" aria-labelledby="feed-heading">
        <div className="feed-header">
          <h2 id="feed-heading" className="section-heading">
            工程笔记
          </h2>

          <div className="feed-controls">
            <div className="pillar-tabs-wrap">
              <div
                ref={tabsRef}
                className="pillar-tabs"
                role="tablist"
                aria-label="按专栏筛选笔记"
              >
                {indicator.ready && (
                  <span
                    className="pillar-tab-indicator"
                    aria-hidden="true"
                    style={{
                      width: `${indicator.width}px`,
                      transform: `translateX(${indicator.left}px)`,
                    }}
                  />
                )}
                {FILTER_OPTIONS.map((opt) => (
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
                    onClick={() => onSelectPillar(opt.id)}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            <select
              id="home-diataxis-filter"
              className="filter-select"
              aria-label="按 Diátaxis 类型筛选"
              value={selectedDocType}
              onChange={(e) => setSelectedDocType(e.target.value as DiataxisType | 'all')}
            >
              <option value="all">全部类型</option>
              {DIATAXIS_TYPES.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.label}
                </option>
              ))}
            </select>
          </div>
        </div>

        {activePillarMeta && (
          <div className="pillar-context-bar">
            <span>{activePillarMeta.description}</span>
            <button
              type="button"
              className="inline-link"
              onClick={() => onOpenColumn(activePillarMeta.id)}
            >
              进入专栏阅读
            </button>
          </div>
        )}

        {/* Featured Lead Essay */}
        {leadPost && (
          <article
            className="featured-band"
            onClick={() => onOpenPost(leadPost.slug)}
          >
            <div className="featured-main">
              <div className="meta-line tabular">
                <span className="meta-pillar">{PILLAR_MAP[leadPost.category].name}</span>
                <span className="meta-sep" aria-hidden="true">·</span>
                <span>{DIATAXIS_MAP[leadPost.docType].label}</span>
                <span className="meta-sep" aria-hidden="true">·</span>
                <time dateTime={leadPost.date}>{formatDisplayDate(leadPost.date)}</time>
                <span className="meta-sep" aria-hidden="true">·</span>
                <span>约 {leadPost.readingMinutes} 分钟</span>
              </div>
              <h3 className="featured-title">{leadPost.title}</h3>
              <p className="featured-summary">{leadPost.summary}</p>
            </div>
            <span className="read-cue">
              <span>阅读全文</span>
              <ArrowRight size={15} strokeWidth={1.75} className="row-arrow" aria-hidden="true" />
            </span>
          </article>
        )}

        {/* Chronological List */}
        {listPosts.length === 0 ? (
          <div className="palette-empty" style={{ textAlign: 'left', padding: '28px 0' }}>
            当前筛选条件下暂无笔记，可以切换专栏或内容类型查看。
          </div>
        ) : (
          <div className="article-list" role="list">
            {listPosts.map((post, idx) => (
              <button
                key={post.slug}
                type="button"
                role="listitem"
                className="article-row stagger-item"
                style={{ ['--stagger-index' as string]: idx }}
                onClick={() => onOpenPost(post.slug)}
              >
                <time className="article-row-date tabular" dateTime={post.date}>
                  {formatDisplayDate(post.date)}
                </time>

                <span className="article-row-body">
                  <span className="article-row-title">{post.title}</span>
                  <span className="article-row-summary">{post.summary}</span>
                </span>

                <span className="article-row-aside tabular">
                  <span className="meta-pillar">{PILLAR_MAP[post.category].shortName}</span>
                  <span>{DIATAXIS_MAP[post.docType].label}</span>
                  <span>{post.readingMinutes} min</span>
                  <ArrowRight size={15} strokeWidth={1.75} className="row-arrow" aria-hidden="true" />
                </span>
              </button>
            ))}
          </div>
        )}
      </section>

      {/* Four Core Content Pillars Overview */}
      <section className="pillars-band" aria-labelledby="pillars-heading">
        <div className="band-intro">
          <h2 id="pillars-heading" className="section-heading">
            按栏目浏览
          </h2>
          <p className="band-intro-sub">
            按训练、后训练、推理与日常排障四个板块整理，方便按主题查阅。
          </p>
        </div>

        <div className="pillars-grid">
          {PILLARS.map((pillar) => {
            const count = getPostsByCategory(pillar.id).length;
            return (
              <button
                key={pillar.id}
                type="button"
                className="pillar-cell"
                onClick={() => onOpenColumn(pillar.id)}
              >
                <div className="pillar-cell-head">
                  <h3 className="pillar-cell-title">{pillar.name}</h3>
                  <span className="pillar-cell-count tabular">{count} 篇笔记</span>
                </div>
                <p className="pillar-cell-desc">{pillar.description}</p>
                <span className="pillar-cell-topics">{pillar.layerCaption}</span>
              </button>
            );
          })}
        </div>
      </section>
    </div>
  );
}
