import { useEffect, useRef, useState } from 'react';
import { ArrowUp, PanelLeft } from './Icons';
import { PILLAR_MAP, type PillarId } from '../data/brand';
import {
  ALL_POSTS,
  formatDisplayDate,
  getCachedRender,
  loadRenderedPost,
  type Post,
} from '../data/posts';
import type { RenderedMarkdown, TocItem } from '../lib/markdown';
import { DocsSidebar } from './DocsSidebar';

const EMPTY_TOC: TocItem[] = [];

interface ArticleReaderProps {
  post: Post;
  onOpenPost: (slug: string) => void;
  onOpenColumn: (pillarId: PillarId) => void;
  onSelectOverview: () => void;
  onSelectKeyword: (keyword: string) => void;
}

export function ArticleReader({
  post,
  onOpenPost,
  onOpenColumn,
  onSelectOverview,
  onSelectKeyword,
}: ArticleReaderProps) {
  const progressRef = useRef<HTMLDivElement>(null);
  const proseRef = useRef<HTMLDivElement>(null);
  const [rendered, setRendered] = useState<RenderedMarkdown | null>(
    () => getCachedRender(post.slug) ?? null,
  );
  const initialHeading = getCachedRender(post.slug)?.toc[0]?.id ?? '';
  const [activeHeading, setActiveHeading] = useState<string>(initialHeading);
  const activeHeadingRef = useRef<string>(initialHeading);
  const [mobileDrawerOpen, setMobileDrawerOpen] = useState(false);

  // Lazy load & cache rendered Markdown + KaTeX + syntax highlighting
  useEffect(() => {
    let cancelled = false;
    loadRenderedPost(post).then((result) => {
      if (cancelled) return;
      setRendered(result);
      const firstId = result.toc[0]?.id ?? '';
      activeHeadingRef.current = firstId;
      setActiveHeading(firstId);
    });
    return () => {
      cancelled = true;
    };
  }, [post]);

  // Scroll to top on article mount
  useEffect(() => {
    window.scrollTo(0, 0);
  }, [post.slug]);

  // Unified reading progress + TOC scroll-spy via cached offsets (zero getBoundingClientRect during scroll)
  const toc = rendered?.toc ?? EMPTY_TOC;
  useEffect(() => {
    let rafId = 0;
    let maxScroll = 0;
    let headingOffsets: Array<{ id: string; top: number }> = [];

    const measure = () => {
      const scrollY = window.scrollY;
      maxScroll = Math.max(0, document.documentElement.scrollHeight - window.innerHeight);
      headingOffsets = [];
      for (const item of toc) {
        const el = document.getElementById(item.id);
        if (el) {
          headingOffsets.push({ id: item.id, top: el.getBoundingClientRect().top + scrollY });
        }
      }
    };

    const sync = () => {
      rafId = 0;
      const scrollY = window.scrollY;

      if (headingOffsets.length > 0) {
        const threshold = scrollY + 112;
        let currentId = headingOffsets[0].id;
        for (const item of headingOffsets) {
          if (item.top <= threshold) {
            currentId = item.id;
          }
        }
        if (currentId !== activeHeadingRef.current) {
          activeHeadingRef.current = currentId;
          setActiveHeading(currentId);
        }
      }

      if (progressRef.current) {
        const ratio = maxScroll > 0 ? Math.min(1, Math.max(0, scrollY / maxScroll)) : 0;
        progressRef.current.style.transform = `scaleX(${ratio})`;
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
  }, [post.slug, toc]);

  // Delegated click handler for code copy buttons & heading anchors
  useEffect(() => {
    const container = proseRef.current;
    if (!container) return;

    const onClick = async (event: MouseEvent) => {
      const target = event.target as HTMLElement | null;
      if (!target) return;

      const copyBtn = target.closest('.code-copy-btn') as HTMLButtonElement | null;
      if (copyBtn) {
        const encoded = copyBtn.getAttribute('data-code') ?? '';
        const text = decodeURIComponent(encoded);
        try {
          await navigator.clipboard.writeText(text);
          copyBtn.textContent = '已复制';
          copyBtn.classList.add('is-copied');
          window.setTimeout(() => {
            copyBtn.textContent = '复制';
            copyBtn.classList.remove('is-copied');
          }, 1600);
        } catch {
          copyBtn.textContent = '请手动复制';
        }
        return;
      }

      const anchor = target.closest('a.heading-anchor') as HTMLAnchorElement | null;
      if (anchor) {
        event.preventDefault();
        const hashId = anchor.getAttribute('href')?.slice(1);
        if (hashId) {
          document.getElementById(hashId)?.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
      }
    };

    container.addEventListener('click', onClick);
    return () => container.removeEventListener('click', onClick);
  }, [post.slug]);

  const currentIndex = ALL_POSTS.findIndex((item) => item.slug === post.slug);
  const prevPost = currentIndex > 0 ? ALL_POSTS[currentIndex - 1] : null;
  const nextPost =
    currentIndex >= 0 && currentIndex < ALL_POSTS.length - 1 ? ALL_POSTS[currentIndex + 1] : null;
  const pillar = PILLAR_MAP[post.category];

  return (
    <>
      <div className="reading-progress-track" aria-hidden="true">
        <div ref={progressRef} className="reading-progress-bar" />
      </div>

      <div className="docs-shell view-enter">
        <div className="docs-mobile-bar">
          <button
            type="button"
            className="drawer-trigger"
            onClick={() => setMobileDrawerOpen(true)}
          >
            <PanelLeft size={15} strokeWidth={1.75} aria-hidden="true" />
            <span>文章目录</span>
          </button>
          <span className="meta-line">{pillar.shortName}</span>
        </div>

        <div className="docs-grid">
          <DocsSidebar
            activeSlug={post.slug}
            activePillar={post.category}
            activeKeyword=""
            isOverviewActive={false}
            mobileOpen={mobileDrawerOpen}
            onCloseMobile={() => setMobileDrawerOpen(false)}
            onSelectOverview={onSelectOverview}
            onOpenPost={onOpenPost}
            onSelectKeyword={(keyword) => {
              onSelectKeyword(keyword);
              onSelectOverview();
            }}
          />

          <article className="docs-main">
            <nav className="docs-breadcrumb" aria-label="文章路径">
              <button type="button" onClick={onSelectOverview}>
                专栏
              </button>
              <span aria-hidden="true">/</span>
              <button type="button" onClick={() => onOpenColumn(post.category)}>
                {pillar.name}
              </button>
            </nav>

            <header className="reader-header">
              <div className="meta-line tabular">
                <time dateTime={post.date}>发布于 {formatDisplayDate(post.date)}</time>
                {post.updated !== post.date && (
                  <>
                    <span className="meta-sep" aria-hidden="true">·</span>
                    <time dateTime={post.updated}>修订 {formatDisplayDate(post.updated)}</time>
                  </>
                )}
                <span className="meta-sep" aria-hidden="true">·</span>
                <span>约 {post.readingMinutes} 分钟</span>
              </div>

              <h1 className="reader-title">{post.title}</h1>
              {post.subtitle && <p className="reader-subtitle">{post.subtitle}</p>}

              {post.keywords.length > 0 && (
                <div className="meta-line" aria-label="文章关键词">
                  <span>关键词：</span>
                  {post.keywords.map((kw, idx) => (
                    <span key={kw} className="keyword-inline-item">
                      {idx > 0 && <span className="meta-sep" aria-hidden="true"> / </span>}
                      <button
                        type="button"
                        className="inline-link"
                        onClick={() => {
                          onSelectKeyword(kw);
                          onSelectOverview();
                        }}
                      >
                        {kw}
                      </button>
                    </span>
                  ))}
                </div>
              )}
            </header>

            {rendered ? (
              <div
                ref={proseRef}
                className="md-prose"
                dangerouslySetInnerHTML={{ __html: rendered.html }}
              />
            ) : (
              <div className="md-prose" aria-busy="true">
                <p>正在排版正文与数学公式...</p>
              </div>
            )}

            {(prevPost || nextPost) && (
              <nav className="reader-pager" aria-label="相邻文章导航">
                <div>
                  {prevPost && (
                    <button
                      type="button"
                      className="pager-link"
                      style={{ width: '100%' }}
                      onClick={() => onOpenPost(prevPost.slug)}
                    >
                      <span className="pager-dir">上一篇</span>
                      <span className="pager-title">{prevPost.title}</span>
                    </button>
                  )}
                </div>
                <div>
                  {nextPost && (
                    <button
                      type="button"
                      className="pager-link is-next"
                      style={{ width: '100%' }}
                      onClick={() => onOpenPost(nextPost.slug)}
                    >
                      <span className="pager-dir">下一篇</span>
                      <span className="pager-title">{nextPost.title}</span>
                    </button>
                  )}
                </div>
              </nav>
            )}
          </article>

          {toc.length > 0 && (
            <aside className="toc-aside" aria-label="本页目录">
              <div className="toc-heading">本页目录</div>
              <ul className="toc-list">
                {toc.map((item) => (
                  <li key={item.id}>
                    <a
                      href={`#${item.id}`}
                      className={`toc-link depth-${item.depth}${activeHeading === item.id ? ' is-active' : ''}`}
                      onClick={(e) => {
                        e.preventDefault();
                        document.getElementById(item.id)?.scrollIntoView({
                          behavior: 'smooth',
                          block: 'start',
                        });
                      }}
                    >
                      {item.text}
                    </a>
                  </li>
                ))}
              </ul>

              <button
                type="button"
                className="toc-top-btn"
                onClick={() => window.scrollTo({ top: 0, behavior: 'smooth' })}
              >
                <ArrowUp size={14} strokeWidth={1.75} aria-hidden="true" />
                <span>回到顶部</span>
              </button>
            </aside>
          )}
        </div>
      </div>
    </>
  );
}
