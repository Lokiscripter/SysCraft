import { useEffect, useState } from 'react';
import { PanelLeft } from 'lucide-react';
import {
  DIATAXIS_MAP,
  DIATAXIS_TYPES,
  PILLARS,
  type DiataxisType,
  type PillarId,
} from '../data/brand';
import { formatDisplayDate, getPostsByCategory } from '../data/posts';
import { DocsSidebar } from './DocsSidebar';

interface ColumnsViewProps {
  focusPillar: PillarId | null;
  activeDocType: DiataxisType | 'all';
  onSelectDocType: (docType: DiataxisType | 'all') => void;
  onOpenPost: (slug: string) => void;
  onSelectOverview: () => void;
}

export function ColumnsView({
  focusPillar,
  activeDocType,
  onSelectDocType,
  onOpenPost,
  onSelectOverview,
}: ColumnsViewProps) {
  const [mobileDrawerOpen, setMobileDrawerOpen] = useState(false);
  const [activeSection, setActiveSection] = useState<PillarId>(focusPillar ?? PILLARS[0].id);

  useEffect(() => {
    if (!focusPillar) return;
    const el = document.getElementById(`column-${focusPillar}`);
    if (el) {
      el.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  }, [focusPillar]);

  useEffect(() => {
    const onScroll = () => {
      const offset = 128;
      let current: PillarId = PILLARS[0].id;
      for (const pillar of PILLARS) {
        const el = document.getElementById(`column-${pillar.id}`);
        if (!el) continue;
        if (el.getBoundingClientRect().top <= offset) {
          current = pillar.id;
        }
      }
      setActiveSection(current);
    };

    onScroll();
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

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
          <span>展开目录</span>
        </button>
        <span className="meta-line">专栏总览</span>
      </div>

      <div className="docs-grid">
        <DocsSidebar
          activeSlug={null}
          activePillar={focusPillar ?? activeSection}
          activeDocType={activeDocType}
          isOverviewActive={true}
          mobileOpen={mobileDrawerOpen}
          onCloseMobile={() => setMobileDrawerOpen(false)}
          onSelectOverview={() => {
            onSelectDocType('all');
            onSelectOverview();
          }}
          onOpenPost={onOpenPost}
          onSelectDocType={onSelectDocType}
        />

        <div className="docs-main">
          <header className="docs-columns-header">
            <h1 className="page-title">系统专栏</h1>
            <p className="page-lead">
              按预训练并行、强化学习后训练、推理引擎与算子优化以及日常排查笔记四个板块归档，支持配合 Diátaxis 内容类型按需检索。
            </p>

            <div className="docs-type-filter">
              <label htmlFor="columns-diataxis-select" className="filter-select-label">
                内容类型
              </label>
              <select
                id="columns-diataxis-select"
                className="filter-select"
                value={activeDocType}
                onChange={(e) => onSelectDocType(e.target.value as DiataxisType | 'all')}
              >
                <option value="all">全部类型（Diátaxis）</option>
                {DIATAXIS_TYPES.map((item) => (
                  <option key={item.id} value={item.id}>
                    {item.label} · {item.enLabel}
                  </option>
                ))}
              </select>
            </div>
          </header>

          {/* Mintlify-inspired 2x2 Pillar Overview Cards */}
          <div className="docs-card-grid">
            {PILLARS.map((pillar) => {
              const posts = getPostsByCategory(pillar.id).filter((p) =>
                activeDocType === 'all' ? true : p.docType === activeDocType,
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
                    <span className="pillar-cell-count tabular">{posts.length} 篇</span>
                  </div>
                  <span className="column-detail-zh">{pillar.zhLabel}</span>
                  <span className="docs-pillar-card-desc">{pillar.description}</span>
                </button>
              );
            })}
          </div>

          {/* Categorized Article Lists by Volume */}
          <div className="docs-volume-sections">
            {PILLARS.map((pillar) => {
              const posts = getPostsByCategory(pillar.id).filter((p) =>
                activeDocType === 'all' ? true : p.docType === activeDocType,
              );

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
                    <span className="column-detail-zh">{pillar.zhLabel}</span>
                  </div>

                  {posts.length === 0 ? (
                    <p className="palette-empty" style={{ textAlign: 'left', padding: '12px 0' }}>
                      该栏目下暂无「{activeDocType === 'all' ? '' : DIATAXIS_MAP[activeDocType].label}」类型笔记。
                    </p>
                  ) : (
                    <div className="column-posts">
                      {posts.map((post) => (
                        <button
                          key={post.slug}
                          type="button"
                          className="compact-post-item"
                          onClick={() => onOpenPost(post.slug)}
                        >
                          <div className="meta-line tabular">
                            <span className="meta-pillar">{DIATAXIS_MAP[post.docType].label}</span>
                            <span className="meta-sep" aria-hidden="true">·</span>
                            <time dateTime={post.date}>{formatDisplayDate(post.date)}</time>
                            <span className="meta-sep" aria-hidden="true">·</span>
                            <span>约 {post.readingMinutes} 分钟</span>
                          </div>
                          <span className="article-row-title">{post.title}</span>
                          <span className="article-row-summary">{post.summary}</span>
                        </button>
                      ))}
                    </div>
                  )}
                </section>
              );
            })}
          </div>
        </div>

        <aside className="toc-aside" aria-label="本页栏目导航">
          <div className="toc-heading">本页栏目</div>
          <ul className="toc-list">
            {PILLARS.map((pillar) => (
              <li key={pillar.id}>
                <button
                  type="button"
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
