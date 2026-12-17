import { useEffect, useRef, useState } from 'react';
import 'katex/dist/katex.min.css';
import '../styles/reader.css';
import { ArrowUp, Check, Copy, Eye, PanelLeft } from './Icons';
import { BRAND, PILLAR_MAP, type PillarId } from '../data/brand';
import {
  ALL_POSTS,
  formatDisplayDate,
  getCachedRender,
  loadRenderedPost,
  type Post,
} from '../data/posts';
import type { RenderedMarkdown, TocItem } from '../lib/markdown';
import { matchInternalRouteHref } from '../lib/router';
import { useTocIndicator } from '../lib/useTocIndicator';
import { formatViewCount, useTrackPostView } from '../lib/views';
import type { NavTab } from './Header';
import { DocsSidebar } from './DocsSidebar';
import { ImageLightbox } from './ImageLightbox';
import { ArticleComments } from './ArticleComments';

const EMPTY_TOC: TocItem[] = [];
const RING_RADIUS = 17;
const RING_CIRCUMFERENCE = 2 * Math.PI * RING_RADIUS;
const BIBTEX_MONTHS = ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec'] as const;

function buildBibtexCitation(post: Post): string {
  const [yearPart = '2026', monthPart = '01'] = post.date.split('-');
  const monthIdx = Number(monthPart) - 1;
  const monthToken = BIBTEX_MONTHS[monthIdx] ?? `{${monthPart}}`;
  const citeKey = `li${yearPart}${post.slug.replace(/[^a-z0-9]+/gi, '_')}`;
  const cleanTitle = post.title.replace(/[{}]/g, '');
  const url = `${BRAND.siteUrl}/post/${post.slug}`;

  return [
    `@misc{${citeKey},`,
    `  author       = {${BRAND.linkedinLabel}},`,
    `  title        = {{${cleanTitle}}},`,
    `  howpublished = {${BRAND.repoName}},`,
    `  year         = {${yearPart}},`,
    `  month        = ${monthToken},`,
    `  url          = {${url}},`,
    `  note         = {Original method}`,
    `}`,
  ].join('\n');
}

function ArticleOriginalityCard({ post }: { post: Post }) {
  const [copied, setCopied] = useState(false);
  const timerRef = useRef<number | null>(null);
  const bibtex = buildBibtexCitation(post);
  const note =
    post.originalNote ||
    '本文提出的核心方法为作者原创设计，欢迎交流、复现与引用，转载请注明出处。';

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
      }
    };
  }, []);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(bibtex);
    } catch {
      const textarea = document.createElement('textarea');
      textarea.value = bibtex;
      textarea.style.position = 'fixed';
      textarea.style.opacity = '0';
      document.body.appendChild(textarea);
      textarea.select();
      document.execCommand('copy');
      document.body.removeChild(textarea);
    }
    setCopied(true);
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
    }
    timerRef.current = window.setTimeout(() => {
      setCopied(false);
      timerRef.current = null;
    }, 1800);
  };

  return (
    <aside className="reader-original-card" aria-label="原创方法说明与引用">
      <div className="reader-original-head">
        <span className="badge-original" title="原创方法 · 本文提出的核心方法由作者原创设计">
          Original Method
        </span>
        <span className="reader-original-title">原创方法说明与引用</span>
      </div>
      <p className="reader-original-desc">{note}</p>
      <div className="reader-citation-box">
        <div className="reader-citation-bar">
          <span className="reader-citation-label">BibTeX</span>
          <button
            type="button"
            className={`reader-citation-copy${copied ? ' is-copied' : ''}`}
            onClick={handleCopy}
          >
            {copied ? (
              <>
                <Check size={13} strokeWidth={2} aria-hidden="true" />
                <span>已复制</span>
              </>
            ) : (
              <>
                <Copy size={13} strokeWidth={1.85} aria-hidden="true" />
                <span>复制引用</span>
              </>
            )}
          </button>
        </div>
        <pre className="reader-citation-pre">
          <code>{bibtex}</code>
        </pre>
      </div>
    </aside>
  );
}

interface LightboxImage {
  src: string;
  alt: string;
}

function getDocumentTheme(): 'light' | 'dark' {
  return document.documentElement.getAttribute('data-theme') === 'dark' ? 'dark' : 'light';
}

function setMermaidFrameView(frame: HTMLElement, view: 'diagram' | 'source'): void {
  frame.setAttribute('data-view', view);
  const isSource = view === 'source';
  const isRendered = frame.getAttribute('data-state') === 'rendered';
  const diagramEl = frame.querySelector<HTMLElement>('.md-mermaid-diagram');
  const sourceEl = frame.querySelector<HTMLElement>('.md-mermaid-source');
  const toggleBtn = frame.querySelector<HTMLButtonElement>('.md-mermaid-toggle');
  const zoomBtn = frame.querySelector<HTMLButtonElement>('.md-mermaid-zoom');

  if (isRendered) {
    if (diagramEl) diagramEl.hidden = isSource;
    if (sourceEl) sourceEl.hidden = !isSource;
    if (zoomBtn) zoomBtn.hidden = isSource;
  }

  if (toggleBtn) {
    toggleBtn.setAttribute('aria-pressed', isSource ? 'true' : 'false');
    toggleBtn.setAttribute('aria-label', isSource ? '切换回 Mermaid 图表' : '查看 Mermaid 源码');
    const label = toggleBtn.querySelector('.md-mermaid-toggle-label');
    if (label) {
      label.textContent = isSource ? '图表' : '源码';
    }
  }
}

function applyMermaidLoadError(frame: HTMLElement, message: string): void {
  frame.setAttribute('data-state', 'error');
  frame.removeAttribute('data-mermaid-theme');

  const diagramEl = frame.querySelector<HTMLElement>('.md-mermaid-diagram');
  const sourceEl = frame.querySelector<HTMLElement>('.md-mermaid-source');
  const errorEl = frame.querySelector<HTMLElement>('.md-mermaid-error');
  const toggleBtn = frame.querySelector<HTMLButtonElement>('.md-mermaid-toggle');
  const zoomBtn = frame.querySelector<HTMLButtonElement>('.md-mermaid-zoom');

  if (diagramEl) {
    diagramEl.hidden = true;
    diagramEl.innerHTML = '';
  }
  if (sourceEl) sourceEl.hidden = false;
  if (errorEl) {
    errorEl.textContent = '';
    const titleSpan = document.createElement('span');
    titleSpan.className = 'md-mermaid-error-title';
    titleSpan.textContent = '图表渲染失败，已保留 Mermaid 源码';
    const detailSpan = document.createElement('span');
    detailSpan.className = 'md-mermaid-error-detail';
    detailSpan.textContent = message;
    errorEl.append(titleSpan, detailSpan);
    errorEl.hidden = false;
  }
  if (toggleBtn) {
    toggleBtn.disabled = true;
    toggleBtn.setAttribute('aria-pressed', 'true');
  }
  if (zoomBtn) zoomBtn.hidden = true;
}

interface ArticleReaderProps {
  post: Post;
  onNavigate: (tab: NavTab) => void;
  onOpenPost: (slug: string) => void;
  onOpenColumn: (pillarId: PillarId) => void;
  onSelectOverview: () => void;
  onSelectKeyword: (keyword: string) => void;
}

export function ArticleReader({
  post,
  onNavigate,
  onOpenPost,
  onOpenColumn,
  onSelectOverview,
  onSelectKeyword,
}: ArticleReaderProps) {
  const progressRef = useRef<HTMLDivElement>(null);
  const floatBtnRef = useRef<HTMLButtonElement>(null);
  const floatRingRef = useRef<SVGCircleElement>(null);
  const proseRef = useRef<HTMLDivElement>(null);
  const scheduleLayoutMeasureRef = useRef<(() => void) | null>(null);
  const [rendered, setRendered] = useState<RenderedMarkdown | null>(
    () => getCachedRender(post.slug) ?? null,
  );
  const initialHeading = getCachedRender(post.slug)?.toc[0]?.id ?? '';
  const [activeHeading, setActiveHeading] = useState<string>(initialHeading);
  const activeHeadingRef = useRef<string>(initialHeading);
  const [mobileDrawerOpen, setMobileDrawerOpen] = useState(false);
  const [lightbox, setLightbox] = useState<LightboxImage | null>(null);
  const viewCount = useTrackPostView(post.slug);
  const { listRef: tocListRef, railRef: tocRailRef } = useTocIndicator(activeHeading);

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

  // Unified reading progress + floating ring + TOC scroll-spy via cached offsets (zero getBoundingClientRect during scroll)
  const toc = rendered?.toc ?? EMPTY_TOC;
  useEffect(() => {
    let rafId = 0;
    let needsMeasure = false;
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

      const ratio = maxScroll > 0 ? Math.min(1, Math.max(0, scrollY / maxScroll)) : 0;
      if (progressRef.current) {
        progressRef.current.style.transform = `scaleX(${ratio})`;
      }
      if (floatRingRef.current) {
        floatRingRef.current.style.strokeDashoffset = `${RING_CIRCUMFERENCE * (1 - ratio)}`;
      }
      if (floatBtnRef.current) {
        floatBtnRef.current.classList.toggle('is-visible', scrollY > 360);
      }
    };

    const flush = () => {
      rafId = 0;
      if (needsMeasure) {
        needsMeasure = false;
        measure();
      }
      sync();
    };

    const onScroll = () => {
      if (!rafId) {
        rafId = window.requestAnimationFrame(flush);
      }
    };

    const onLayoutChange = () => {
      needsMeasure = true;
      if (!rafId) {
        rafId = window.requestAnimationFrame(flush);
      }
    };

    scheduleLayoutMeasureRef.current = onLayoutChange;

    let resizeObserver: ResizeObserver | null = null;
    if (proseRef.current && typeof ResizeObserver !== 'undefined') {
      resizeObserver = new ResizeObserver(() => {
        onLayoutChange();
      });
      resizeObserver.observe(proseRef.current);
    }

    measure();
    sync();
    window.addEventListener('scroll', onScroll, { passive: true });
    window.addEventListener('resize', onLayoutChange, { passive: true });
    document.fonts?.addEventListener?.('loadingdone', onLayoutChange);
    return () => {
      scheduleLayoutMeasureRef.current = null;
      resizeObserver?.disconnect();
      window.removeEventListener('scroll', onScroll);
      window.removeEventListener('resize', onLayoutChange);
      document.fonts?.removeEventListener?.('loadingdone', onLayoutChange);
      if (rafId) window.cancelAnimationFrame(rafId);
    };
  }, [post.slug, toc, rendered]);

  // Lazy-load and render Mermaid diagrams ONLY when the article DOM contains .md-mermaid-frame
  useEffect(() => {
    const container = proseRef.current;
    if (!container || !rendered) return;

    const frames = Array.from(container.querySelectorAll<HTMLElement>('.md-mermaid-frame'));
    if (frames.length === 0) return;

    let cancelled = false;
    let renderToken = 0;

    const renderAll = async () => {
      const token = ++renderToken;
      const theme = getDocumentTheme();
      try {
        const { renderMermaidFrames } = await import('../lib/mermaid');
        if (cancelled || token !== renderToken) return;
        await renderMermaidFrames(frames, theme, () => cancelled || token !== renderToken);
      } catch (err) {
        if (cancelled || token !== renderToken) return;
        const message =
          err instanceof Error && err.message.trim()
            ? err.message.trim()
            : '无法加载 Mermaid 渲染引擎，请检查网络连接';
        for (const frame of frames) {
          applyMermaidLoadError(frame, message);
        }
      }
      if (!cancelled && token === renderToken) {
        scheduleLayoutMeasureRef.current?.();
      }
    };

    void renderAll();

    let lastTheme = getDocumentTheme();
    const themeObserver = new MutationObserver(() => {
      const nextTheme = getDocumentTheme();
      if (nextTheme !== lastTheme) {
        lastTheme = nextTheme;
        void renderAll();
      }
    });

    themeObserver.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ['data-theme'],
    });

    return () => {
      cancelled = true;
      themeObserver.disconnect();
    };
  }, [post.slug, rendered]);

  // Lazy-load and mount interactive HTML embeds ONLY when the article DOM contains .md-interactive-frame
  useEffect(() => {
    const container = proseRef.current;
    if (!container || !rendered) return;

    const frames = Array.from(container.querySelectorAll<HTMLElement>('.md-interactive-frame'));
    if (frames.length === 0) return;

    let cancelled = false;
    let dispose: (() => void) | null = null;

    void (async () => {
      try {
        const { mountInteractiveFrames } = await import('../lib/interactive');
        if (cancelled) return;
        dispose = mountInteractiveFrames({
          frames,
          postFilePath: post.filePath,
          onLayoutChange: () => {
            scheduleLayoutMeasureRef.current?.();
          },
        });
      } catch {
        if (cancelled) return;
        for (const frame of frames) {
          frame.setAttribute('data-state', 'error');
          const stage = frame.querySelector<HTMLElement>('.md-interactive-stage');
          const placeholder = frame.querySelector<HTMLElement>('.md-interactive-placeholder');
          const errorEl = frame.querySelector<HTMLElement>('.md-interactive-error');
          if (stage) stage.style.minHeight = '';
          if (placeholder) placeholder.hidden = true;
          if (errorEl) {
            errorEl.textContent = '交互演示运行时模块加载失败，请刷新页面重试';
            errorEl.hidden = false;
          }
        }
        scheduleLayoutMeasureRef.current?.();
      }
    })();

    return () => {
      cancelled = true;
      dispose?.();
    };
  }, [post.slug, post.filePath, rendered]);

  // Delegated click & keyboard handler for code copy, Mermaid controls, heading anchors, smooth <details>, and Lightbox
  useEffect(() => {
    const container = proseRef.current;
    if (!container) return;

    const openMermaidLightbox = async (frame: HTMLElement) => {
      if (frame.getAttribute('data-state') !== 'rendered') return;
      const svg = frame.querySelector<SVGSVGElement>('.md-mermaid-diagram svg');
      if (!svg) return;
      try {
        const { serializeMermaidSvgToDataUrl } = await import('../lib/mermaid');
        const dataUrl = serializeMermaidSvgToDataUrl(svg, getDocumentTheme());
        if (dataUrl) {
          const caption = frame.getAttribute('data-caption') || 'Mermaid 图表';
          setLightbox({ src: dataUrl, alt: caption });
        }
      } catch {
        // Ignore serialization failure
      }
    };

    const onClick = async (event: MouseEvent) => {
      const target =
        event.target instanceof Element
          ? event.target
          : event.target instanceof Node
            ? event.target.parentElement
            : null;
      if (!target) return;

      const copyBtn = target.closest('.code-copy-btn') as HTMLButtonElement | null;
      if (copyBtn) {
        const encoded = copyBtn.getAttribute('data-code') ?? '';
        const text = decodeURIComponent(encoded);
        const label = copyBtn.querySelector('.code-copy-label');
        try {
          await navigator.clipboard.writeText(text);
          if (label) label.textContent = '已复制';
          copyBtn.classList.add('is-copied');
          window.setTimeout(() => {
            if (label) label.textContent = '复制';
            copyBtn.classList.remove('is-copied');
          }, 1600);
        } catch {
          if (label) label.textContent = '请手动复制';
        }
        return;
      }

      const mermaidToggle = target.closest('.md-mermaid-toggle') as HTMLButtonElement | null;
      if (mermaidToggle) {
        const frame = mermaidToggle.closest('.md-mermaid-frame') as HTMLElement | null;
        if (frame && !mermaidToggle.disabled) {
          const nextView = frame.getAttribute('data-view') === 'source' ? 'diagram' : 'source';
          setMermaidFrameView(frame, nextView);
          scheduleLayoutMeasureRef.current?.();
        }
        return;
      }

      const mermaidZoomBtn = target.closest('.md-mermaid-zoom') as HTMLButtonElement | null;
      const mermaidDiagram = target.closest('.md-mermaid-diagram') as HTMLElement | null;
      if (mermaidZoomBtn || (mermaidDiagram && !target.closest('a'))) {
        const frame = (mermaidZoomBtn ?? mermaidDiagram)?.closest(
          '.md-mermaid-frame',
        ) as HTMLElement | null;
        if (frame) {
          void openMermaidLightbox(frame);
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
        return;
      }

      const internalLink = target.closest('a[href]') as HTMLAnchorElement | null;
      if (
        internalLink &&
        event.button === 0 &&
        !event.metaKey &&
        !event.ctrlKey &&
        !event.shiftKey &&
        !event.altKey &&
        internalLink.target !== '_blank' &&
        !internalLink.hasAttribute('download')
      ) {
        const rawHref = internalLink.getAttribute('href') ?? '';
        const matched = matchInternalRouteHref(rawHref);
        if (matched) {
          event.preventDefault();
          if (matched.view === 'post') {
            onOpenPost(matched.slug);
          } else if (matched.view === 'columns') {
            if (matched.pillar) onOpenColumn(matched.pillar);
            else onSelectOverview();
          } else {
            onNavigate(matched.view);
          }
          return;
        }
      }

      // Smooth height glide for Markdown <details><summary> blocks
      const summary = target.closest('summary') as HTMLElement | null;
      if (summary && summary.parentElement?.tagName === 'DETAILS') {
        const details = summary.parentElement as HTMLDetailsElement;
        const prefersReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
        if (!prefersReduced && typeof details.animate === 'function') {
          event.preventDefault();
          const startHeight = details.offsetHeight;

          if (details.open) {
            const endHeight = summary.offsetHeight + 26;
            details.style.overflow = 'hidden';
            const anim = details.animate(
              { height: [`${startHeight}px`, `${endHeight}px`] },
              { duration: 200, easing: 'cubic-bezier(0.22, 1, 0.36, 1)' },
            );
            anim.onfinish = () => {
              details.open = false;
              details.style.overflow = '';
            };
          } else {
            details.style.overflow = 'hidden';
            details.open = true;
            const endHeight = details.offsetHeight;
            const anim = details.animate(
              { height: [`${startHeight}px`, `${endHeight}px`] },
              { duration: 220, easing: 'cubic-bezier(0.22, 1, 0.36, 1)' },
            );
            anim.onfinish = () => {
              details.style.overflow = '';
            };
          }
          return;
        }
      }

      // Image click -> open Lightbox zoom
      if (target.tagName === 'IMG') {
        const img = target as HTMLImageElement;
        if (img.src) {
          setLightbox({ src: img.src, alt: img.alt || '' });
        }
      }
    };

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'Enter' && event.key !== ' ') return;
      const target = event.target instanceof Element ? event.target : null;
      if (!target || !target.classList.contains('md-mermaid-diagram')) return;
      const frame = target.closest('.md-mermaid-frame') as HTMLElement | null;
      if (frame && frame.getAttribute('data-state') === 'rendered') {
        event.preventDefault();
        void openMermaidLightbox(frame);
      }
    };

    container.addEventListener('click', onClick);
    container.addEventListener('keydown', onKeyDown);
    return () => {
      container.removeEventListener('click', onClick);
      container.removeEventListener('keydown', onKeyDown);
    };
  }, [post.slug, rendered, onNavigate, onOpenPost, onOpenColumn, onSelectOverview]);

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
                {post.original && (
                  <>
                    <span className="badge-original" title="原创方法 · 本文提出的核心方法由作者原创设计">
                      Original Method
                    </span>
                    <span className="meta-sep" aria-hidden="true">·</span>
                  </>
                )}
                <time dateTime={post.date}>发布于 {formatDisplayDate(post.date)}</time>
                {post.updated !== post.date && (
                  <>
                    <span className="meta-sep" aria-hidden="true">·</span>
                    <time dateTime={post.updated}>修订 {formatDisplayDate(post.updated)}</time>
                  </>
                )}
                <span className="meta-sep" aria-hidden="true">·</span>
                <span>约 {post.readingMinutes} 分钟</span>
                {typeof viewCount === 'number' && (
                  <>
                    <span className="meta-sep" aria-hidden="true">·</span>
                    <span className="meta-views" title={`阅读量 ${viewCount}`}>
                      <Eye size={13} strokeWidth={1.85} aria-hidden="true" />
                      <span>{formatViewCount(viewCount)} 次阅读</span>
                    </span>
                  </>
                )}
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

            {post.original && <ArticleOriginalityCard post={post} />}

            {typeof viewCount === 'number' && (
              <div className="reader-end-meta tabular" aria-label="文章统计信息">
                <span className="meta-views">
                  <Eye size={14} strokeWidth={1.85} aria-hidden="true" />
                  <span>{formatViewCount(viewCount)} 次阅读</span>
                </span>
                <span className="meta-sep" aria-hidden="true">·</span>
                <span>最后更新于 {formatDisplayDate(post.updated)}</span>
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

            <ArticleComments
              key={post.slug}
              slug={post.slug}
              onHeightChange={() => scheduleLayoutMeasureRef.current?.()}
            />
          </article>

          {toc.length > 0 && (
            <aside className="toc-aside" aria-label="本页目录">
              <div className="toc-heading">本页目录</div>
              <ul ref={tocListRef} className="toc-list">
                <span ref={tocRailRef} className="toc-active-rail" aria-hidden="true" />
                {toc.map((item) => (
                  <li key={item.id}>
                    <a
                      href={`#${item.id}`}
                      data-toc-id={item.id}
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

      {/* Floating Scroll Progress Ring Back-to-Top Capsule */}
      <button
        ref={floatBtnRef}
        type="button"
        className="floating-top-btn"
        aria-label="回到顶部"
        title="回到顶部"
        onClick={() => window.scrollTo({ top: 0, behavior: 'smooth' })}
      >
        <svg className="floating-top-ring" width="40" height="40" viewBox="0 0 40 40" aria-hidden="true">
          <circle
            className="floating-ring-track"
            cx="20"
            cy="20"
            r={RING_RADIUS}
            fill="none"
            strokeWidth="1.75"
          />
          <circle
            ref={floatRingRef}
            className="floating-ring-fill"
            cx="20"
            cy="20"
            r={RING_RADIUS}
            fill="none"
            strokeWidth="1.75"
            strokeDasharray={RING_CIRCUMFERENCE}
            strokeDashoffset={RING_CIRCUMFERENCE}
          />
        </svg>
        <ArrowUp size={15} strokeWidth={1.9} className="floating-top-arrow" aria-hidden="true" />
      </button>

      {/* Interactive Pan & Zoom Diagram Lightbox */}
      {lightbox && (
        <ImageLightbox
          src={lightbox.src}
          alt={lightbox.alt}
          onClose={() => setLightbox(null)}
        />
      )}
    </>
  );
}
