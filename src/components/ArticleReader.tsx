import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import 'katex/dist/katex.min.css';
import '../styles/reader.css';
import { ArrowUp, Check, Copy, Eye, PanelLeft } from './Icons';
import { BRAND, PILLAR_MAP, type PillarId } from '../data/brand';
import {
  formatDisplayDate,
  getCachedRender,
  getPostsForLocale,
  loadRenderedPost,
  prefetchPost,
  type Post,
} from '../data/posts';
import {
  formatReadingMinutes,
  formatViewsText,
  formatViewsTitle,
  getOriginalBadgeTitle,
  loadCjkFont,
  useLocale,
  type Locale,
} from '../lib/i18n';
import type { RenderedMarkdown, TocItem } from '../lib/markdown';
import { matchInternalRouteHref, routeToPath } from '../lib/router';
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

const DEFAULT_ZH_CALLOUT_TITLES: Readonly<Record<string, string>> = {
  说明: 'Note',
  实践提示: 'Tip',
  关键结论: 'Important',
  注意事项: 'Warning',
};

function buildBibtexCitation(post: Post): string {
  const [yearPart = '2026', monthPart = '01'] = post.date.split('-');
  const monthIdx = Number(monthPart) - 1;
  const monthToken = BIBTEX_MONTHS[monthIdx] ?? `{${monthPart}}`;
  const citeKey = `li${yearPart}${post.slug.replace(/[^a-z0-9]+/gi, '_')}`;
  const cleanTitle = post.title.replace(/[{}]/g, '');
  const url = `${BRAND.siteUrl}${routeToPath({ view: 'post', slug: post.slug }, post.locale)}`;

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

function ArticleOriginalityCard({ post, locale }: { post: Post; locale: Locale }) {
  const isEn = locale === 'en';
  const [copied, setCopied] = useState(false);
  const timerRef = useRef<number | null>(null);
  const bibtex = buildBibtexCitation(post);
  const note =
    post.originalNote ||
    (isEn
      ? 'The core method presented in this article is an original design by the author. Discussion, reproduction, and citation are welcome with attribution.'
      : '本文提出的核心方法为作者原创设计，欢迎交流、复现与引用，转载请注明出处。');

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
    <aside
      className="reader-original-card"
      aria-label={isEn ? 'Original method note and citation' : '原创方法说明与引用'}
    >
      <div className="reader-original-head">
        <span className="badge-original" title={getOriginalBadgeTitle(locale)}>
          Original Method
        </span>
        <span className="reader-original-title">
          {isEn ? 'Original Method & Citation' : '原创方法说明与引用'}
        </span>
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
                <span>{isEn ? 'Copied' : '已复制'}</span>
              </>
            ) : (
              <>
                <Copy size={13} strokeWidth={1.85} aria-hidden="true" />
                <span>{isEn ? 'Copy citation' : '复制引用'}</span>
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

interface ScrollAnchorSnapshot {
  headingIndex: number;
  offsetInSection: number;
  ratio: number;
}

function getDocumentTheme(): 'light' | 'dark' {
  return document.documentElement.getAttribute('data-theme') === 'dark' ? 'dark' : 'light';
}

function setMermaidFrameView(frame: HTMLElement, view: 'diagram' | 'source', locale: Locale): void {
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
    toggleBtn.setAttribute(
      'aria-label',
      locale === 'en'
        ? isSource
          ? 'Switch back to Mermaid diagram'
          : 'View Mermaid source'
        : isSource
          ? '切换回 Mermaid 图表'
          : '查看 Mermaid 源码',
    );
    const label = toggleBtn.querySelector('.md-mermaid-toggle-label');
    if (label) {
      label.textContent =
        locale === 'en' ? (isSource ? 'Diagram' : 'Source') : isSource ? '图表' : '源码';
    }
  }
}

function applyMermaidLoadError(frame: HTMLElement, message: string, locale: Locale): void {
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
    titleSpan.textContent =
      locale === 'en'
        ? 'Diagram rendering failed; Mermaid source preserved'
        : '图表渲染失败，已保留 Mermaid 源码';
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

/**
 * Synchronize build-time compiled toolbar buttons (code copy, Mermaid, interactive frames)
 * when toggling UI language on an untranslated Chinese fallback article whose HTML stays mounted.
 */
function syncProseChromeLocale(container: HTMLElement, locale: Locale): void {
  const isEn = locale === 'en';

  for (const btn of container.querySelectorAll<HTMLButtonElement>('.code-copy-btn')) {
    const isMermaidCopy = btn.classList.contains('md-mermaid-copy');
    btn.setAttribute(
      'aria-label',
      isEn
        ? isMermaidCopy
          ? 'Copy Mermaid source'
          : 'Copy code'
        : isMermaidCopy
          ? '复制 Mermaid 源码'
          : '复制代码',
    );
    const label = btn.querySelector('.code-copy-label');
    if (label && !btn.classList.contains('is-copied')) {
      label.textContent = isEn ? 'Copy' : '复制';
    }
  }

  for (const zoomBtn of container.querySelectorAll<HTMLButtonElement>('.md-mermaid-zoom')) {
    zoomBtn.setAttribute('aria-label', isEn ? 'Zoom diagram' : '放大查看图表');
    zoomBtn.title = isEn ? 'Zoom' : '放大查看';
    const label = zoomBtn.querySelector('.md-mermaid-btn-label');
    if (label) label.textContent = isEn ? 'Zoom' : '放大';
  }

  for (const toggleBtn of container.querySelectorAll<HTMLButtonElement>('.md-mermaid-toggle')) {
    const isSource = toggleBtn.getAttribute('aria-pressed') === 'true';
    toggleBtn.setAttribute(
      'aria-label',
      isEn
        ? isSource
          ? 'Switch back to Mermaid diagram'
          : 'View Mermaid source'
        : isSource
          ? '切换回 Mermaid 图表'
          : '查看 Mermaid 源码',
    );
    toggleBtn.title = isEn ? 'Toggle diagram and source' : '切换图表与源码';
    const label = toggleBtn.querySelector('.md-mermaid-toggle-label');
    if (label) {
      label.textContent = isEn ? (isSource ? 'Diagram' : 'Source') : isSource ? '图表' : '源码';
    }
  }

  for (const status of container.querySelectorAll<HTMLElement>('.md-mermaid-status')) {
    status.textContent = isEn ? 'Rendering diagram…' : '正在渲染图表…';
  }

  for (const expandBtn of container.querySelectorAll<HTMLButtonElement>('.md-interactive-expand')) {
    expandBtn.setAttribute(
      'aria-label',
      isEn ? 'Expand fullscreen interactive view' : '展开全屏交互视图',
    );
    expandBtn.title = isEn ? 'Fullscreen' : '展开全屏';
    const label = expandBtn.querySelector('.md-interactive-btn-label');
    if (label) label.textContent = isEn ? 'Fullscreen' : '展开全屏';
  }

  for (const openBtn of container.querySelectorAll<HTMLButtonElement>('.md-interactive-open')) {
    openBtn.setAttribute(
      'aria-label',
      isEn ? 'Open interactive demo in a new tab' : '在新窗口打开交互演示',
    );
    openBtn.title = isEn ? 'Open in new tab' : '新窗口打开';
    const label = openBtn.querySelector('.md-interactive-btn-label');
    if (label) label.textContent = isEn ? 'Open in new tab' : '新窗口打开';
  }

  for (const resetBtn of container.querySelectorAll<HTMLButtonElement>('.md-interactive-reset')) {
    resetBtn.setAttribute('aria-label', isEn ? 'Reset interactive demo state' : '重置交互演示状态');
    resetBtn.title = isEn ? 'Reset' : '重置';
    const label = resetBtn.querySelector('.md-interactive-btn-label');
    if (label) label.textContent = isEn ? 'Reset' : '重置';
  }

  for (const status of container.querySelectorAll<HTMLElement>('.md-interactive-status')) {
    status.textContent = isEn ? 'Loading interactive demo…' : '正在加载交互演示…';
  }

  for (const titleEl of container.querySelectorAll<HTMLElement>('.md-callout-title')) {
    const raw = titleEl.textContent?.trim() ?? '';
    if (isEn && raw in DEFAULT_ZH_CALLOUT_TITLES) {
      titleEl.textContent = DEFAULT_ZH_CALLOUT_TITLES[raw];
    } else if (!isEn) {
      const zhEntry = Object.entries(DEFAULT_ZH_CALLOUT_TITLES).find(([, enTitle]) => enTitle === raw);
      if (zhEntry) {
        titleEl.textContent = zhEntry[0];
      }
    }
  }
}

interface ArticleReaderProps {
  post: Post;
  onNavigate: (tab: NavTab) => void;
  onOpenPost: (slug: string, explicitLocale?: Locale) => void;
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
  const { locale, setLocale } = useLocale();
  const isEn = locale === 'en';
  const isFallbackZh = isEn && !post.hasEn;

  const progressRef = useRef<HTMLDivElement>(null);
  const floatBtnRef = useRef<HTMLButtonElement>(null);
  const floatRingRef = useRef<SVGCircleElement>(null);
  const proseRef = useRef<HTMLDivElement>(null);
  const scheduleLayoutMeasureRef = useRef<(() => void) | null>(null);
  const prevLocaleRef = useRef<Locale>(locale);
  const pendingScrollAnchorRef = useRef<ScrollAnchorSnapshot | null>(null);

  const [rendered, setRendered] = useState<RenderedMarkdown | null>(
    () => getCachedRender(post.slug, locale) ?? null,
  );
  const renderedRef = useRef<RenderedMarkdown | null>(rendered);
  const initialHeading = getCachedRender(post.slug, locale)?.toc[0]?.id ?? '';
  const [activeHeading, setActiveHeading] = useState<string>(initialHeading);
  const activeHeadingRef = useRef<string>(initialHeading);
  const [mobileDrawerOpen, setMobileDrawerOpen] = useState(false);
  const [lightbox, setLightbox] = useState<LightboxImage | null>(null);
  const viewCount = useTrackPostView(post.slug);
  const { listRef: tocListRef, railRef: tocRailRef } = useTocIndicator(activeHeading);

  useEffect(() => {
    renderedRef.current = rendered;
  }, [rendered]);

  // Load CJK font on demand when viewing an untranslated Chinese fallback article in EN mode
  useEffect(() => {
    if (isFallbackZh) {
      loadCjkFont(true);
    }
  }, [isFallbackZh]);

  // Lazy load & cache rendered Markdown + KaTeX + syntax highlighting; preserve reading position on locale toggle
  useEffect(() => {
    let cancelled = false;
    const localeChanged = prevLocaleRef.current !== locale;
    prevLocaleRef.current = locale;

    if (localeChanged) {
      const scrollY = window.scrollY;
      if (scrollY > 80) {
        const currentToc = renderedRef.current?.toc ?? EMPTY_TOC;
        const headingIndex = currentToc.findIndex((item) => item.id === activeHeadingRef.current);
        let offsetInSection = -88;
        if (headingIndex >= 0) {
          const activeEl = document.getElementById(currentToc[headingIndex].id);
          if (activeEl) {
            const headingTop = activeEl.getBoundingClientRect().top + scrollY;
            offsetInSection = scrollY - headingTop;
          }
        }
        const maxScroll = Math.max(0, document.documentElement.scrollHeight - window.innerHeight);
        pendingScrollAnchorRef.current = {
          headingIndex,
          offsetInSection,
          ratio: maxScroll > 0 ? Math.min(1, Math.max(0, scrollY / maxScroll)) : 0,
        };
      } else {
        pendingScrollAnchorRef.current = null;
      }
    }

    const applyResult = (result: RenderedMarkdown) => {
      if (renderedRef.current === result) {
        pendingScrollAnchorRef.current = null;
        return;
      }
      setRendered(result);
      if (!pendingScrollAnchorRef.current) {
        const firstId = result.toc[0]?.id ?? '';
        activeHeadingRef.current = firstId;
        setActiveHeading(firstId);
      }
    };

    const cached = getCachedRender(post.slug, locale);
    if (cached) {
      applyResult(cached);
      return;
    }

    void loadRenderedPost(post, locale).then((result) => {
      if (cancelled) return;
      applyResult(result);
    });

    return () => {
      cancelled = true;
    };
  }, [post, locale]);

  // Restore reading position synchronously right after swapping locale HTML
  useLayoutEffect(() => {
    const anchor = pendingScrollAnchorRef.current;
    if (!anchor || !rendered) return;
    pendingScrollAnchorRef.current = null;

    let targetY: number | null = null;
    let targetHeadingId = rendered.toc[0]?.id ?? '';

    if (anchor.headingIndex >= 0 && anchor.headingIndex < rendered.toc.length) {
      const targetItem = rendered.toc[anchor.headingIndex];
      const targetEl = document.getElementById(targetItem.id);
      if (targetEl) {
        const headingTop = targetEl.getBoundingClientRect().top + window.scrollY;
        const clampedOffset = Math.max(-96, Math.min(anchor.offsetInSection, 480));
        targetY = Math.max(0, headingTop + clampedOffset);
        targetHeadingId = targetItem.id;
      }
    }

    if (targetY === null) {
      const maxScroll = Math.max(0, document.documentElement.scrollHeight - window.innerHeight);
      targetY = Math.max(0, Math.round(anchor.ratio * maxScroll));
    }

    window.scrollTo(0, Math.round(targetY));
    activeHeadingRef.current = targetHeadingId;
    setActiveHeading(targetHeadingId);
    scheduleLayoutMeasureRef.current?.();
  }, [rendered]);

  // Scroll to top ONLY when navigating to a different article slug (not on locale toggle)
  useEffect(() => {
    window.scrollTo(0, 0);
  }, [post.slug]);

  // Synchronize compiled prose toolbar labels when viewing or toggling an untranslated fallback post
  useEffect(() => {
    const container = proseRef.current;
    if (!container || !rendered) return;
    if (!post.hasEn || locale !== post.locale) {
      syncProseChromeLocale(container, locale);
    }
  }, [rendered, locale, post.hasEn, post.locale]);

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
  }, [post.slug, toc, rendered, locale]);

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
        await renderMermaidFrames(frames, theme, () => cancelled || token !== renderToken, locale);
      } catch (err) {
        if (cancelled || token !== renderToken) return;
        const message =
          err instanceof Error && err.message.trim()
            ? err.message.trim()
            : locale === 'en'
              ? 'Failed to load Mermaid renderer. Check your network connection.'
              : '无法加载 Mermaid 渲染引擎，请检查网络连接';
        for (const frame of frames) {
          applyMermaidLoadError(frame, message, locale);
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
  }, [post.slug, rendered, locale]);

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
          locale,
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
            errorEl.textContent =
              locale === 'en'
                ? 'Failed to load interactive demo runtime. Please refresh and try again.'
                : '交互演示运行时模块加载失败，请刷新页面重试';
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
  }, [post.slug, post.filePath, rendered, locale]);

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
          const caption =
            frame.getAttribute('data-caption') ||
            (locale === 'en' ? 'Mermaid diagram' : 'Mermaid 图表');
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
          if (label) label.textContent = locale === 'en' ? 'Copied' : '已复制';
          copyBtn.classList.add('is-copied');
          window.setTimeout(() => {
            if (label) label.textContent = locale === 'en' ? 'Copy' : '复制';
            copyBtn.classList.remove('is-copied');
          }, 1600);
        } catch {
          if (label) label.textContent = locale === 'en' ? 'Copy manually' : '请手动复制';
        }
        return;
      }

      const mermaidToggle = target.closest('.md-mermaid-toggle') as HTMLButtonElement | null;
      if (mermaidToggle) {
        const frame = mermaidToggle.closest('.md-mermaid-frame') as HTMLElement | null;
        if (frame && !mermaidToggle.disabled) {
          const nextView = frame.getAttribute('data-view') === 'source' ? 'diagram' : 'source';
          setMermaidFrameView(frame, nextView, locale);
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
          const { route: matchedRoute } = matched;
          if (matchedRoute.view === 'post') {
            onOpenPost(matchedRoute.slug, matched.hasExplicitLocale ? matched.locale : undefined);
          } else if (matchedRoute.view === 'columns') {
            if (matchedRoute.pillar) onOpenColumn(matchedRoute.pillar);
            else onSelectOverview();
          } else {
            onNavigate(matchedRoute.view);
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
  }, [post.slug, rendered, locale, onNavigate, onOpenPost, onOpenColumn, onSelectOverview]);

  const allPosts = getPostsForLocale(locale);
  const currentIndex = allPosts.findIndex((item) => item.slug === post.slug);
  const prevPost = currentIndex > 0 ? allPosts[currentIndex - 1] : null;
  const nextPost =
    currentIndex >= 0 && currentIndex < allPosts.length - 1 ? allPosts[currentIndex + 1] : null;
  const pillar = PILLAR_MAP[post.category];

  return (
    <>
      <div className="reading-progress-track" aria-hidden="true">
        <div ref={progressRef} className="reading-progress-bar" />
      </div>

      <div className="docs-shell">
        <div className="docs-mobile-bar">
          <button
            type="button"
            className="drawer-trigger"
            onClick={() => setMobileDrawerOpen(true)}
          >
            <PanelLeft size={15} strokeWidth={1.75} aria-hidden="true" />
            <span>{isEn ? 'Contents' : '文章目录'}</span>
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

          <article className="docs-main view-enter">
            <nav className="docs-breadcrumb" aria-label={isEn ? 'Article breadcrumb' : '文章路径'}>
              <button type="button" onClick={onSelectOverview}>
                {isEn ? 'Columns' : '专栏'}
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
                    <span className="badge-original" title={getOriginalBadgeTitle(locale)}>
                      Original Method
                    </span>
                    <span className="meta-sep" aria-hidden="true">·</span>
                  </>
                )}
                <time dateTime={post.date}>
                  {isEn ? `Published ${formatDisplayDate(post.date)}` : `发布于 ${formatDisplayDate(post.date)}`}
                </time>
                {post.updated !== post.date && (
                  <>
                    <span className="meta-sep" aria-hidden="true">·</span>
                    <time dateTime={post.updated}>
                      {isEn
                        ? `Updated ${formatDisplayDate(post.updated)}`
                        : `修订 ${formatDisplayDate(post.updated)}`}
                    </time>
                  </>
                )}
                <span className="meta-sep" aria-hidden="true">·</span>
                <span>{formatReadingMinutes(post.readingMinutes, locale)}</span>
                {typeof viewCount === 'number' && (
                  <>
                    <span className="meta-sep" aria-hidden="true">·</span>
                    <span className="meta-views" title={formatViewsTitle(viewCount, locale)}>
                      <Eye size={13} strokeWidth={1.85} aria-hidden="true" />
                      <span>{formatViewsText(viewCount, formatViewCount(viewCount), locale)}</span>
                    </span>
                  </>
                )}
              </div>

              <h1 className="reader-title">{post.title}</h1>
              {post.subtitle && <p className="reader-subtitle">{post.subtitle}</p>}

              {post.keywords.length > 0 && (
                <div className="meta-line" aria-label={isEn ? 'Article keywords' : '文章关键词'}>
                  <span>{isEn ? 'Keywords:' : '关键词：'}</span>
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

            {isFallbackZh && (
              <aside className="reader-lang-notice" role="note">
                <span>This article is currently available in Chinese only.</span>
                <button
                  type="button"
                  className="inline-link"
                  onClick={() => setLocale('zh')}
                >
                  Switch to Chinese
                </button>
              </aside>
            )}

            {isEn && post.hasEn && post.enOutdated && (
              <aside className="reader-lang-notice is-subtle" role="note">
                <span>
                  Chinese original updated {formatDisplayDate(post.updated)}; English version
                  reflects {formatDisplayDate(post.sourceUpdated ?? post.date)}.
                </span>
                <button
                  type="button"
                  className="inline-link"
                  onClick={() => setLocale('zh')}
                >
                  View Chinese original
                </button>
              </aside>
            )}

            {rendered ? (
              <div
                ref={proseRef}
                className="md-prose"
                lang={isFallbackZh ? 'zh-CN' : undefined}
                dangerouslySetInnerHTML={{ __html: rendered.html }}
              />
            ) : (
              <div className="md-prose" aria-busy="true">
                <p>{isEn ? 'Rendering article and math...' : '正在排版正文与数学公式...'}</p>
              </div>
            )}

            {post.original && <ArticleOriginalityCard post={post} locale={locale} />}

            {typeof viewCount === 'number' && (
              <div
                className="reader-end-meta tabular"
                aria-label={isEn ? 'Article statistics' : '文章统计信息'}
              >
                <span className="meta-views">
                  <Eye size={14} strokeWidth={1.85} aria-hidden="true" />
                  <span>{formatViewsText(viewCount, formatViewCount(viewCount), locale)}</span>
                </span>
                <span className="meta-sep" aria-hidden="true">·</span>
                <span>
                  {isEn
                    ? `Last updated ${formatDisplayDate(post.updated)}`
                    : `最后更新于 ${formatDisplayDate(post.updated)}`}
                </span>
              </div>
            )}

            {(prevPost || nextPost) && (
              <nav
                className="reader-pager"
                aria-label={isEn ? 'Adjacent article navigation' : '相邻文章导航'}
              >
                <div>
                  {prevPost && (
                    <button
                      type="button"
                      className="pager-link"
                      style={{ width: '100%' }}
                      onPointerEnter={() => prefetchPost(prevPost.slug, locale)}
                      onFocus={() => prefetchPost(prevPost.slug, locale)}
                      onClick={() => onOpenPost(prevPost.slug)}
                    >
                      <span className="pager-dir">{isEn ? 'Previous' : '上一篇'}</span>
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
                      onPointerEnter={() => prefetchPost(nextPost.slug, locale)}
                      onFocus={() => prefetchPost(nextPost.slug, locale)}
                      onClick={() => onOpenPost(nextPost.slug)}
                    >
                      <span className="pager-dir">{isEn ? 'Next' : '下一篇'}</span>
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
            <aside className="toc-aside" aria-label={isEn ? 'On this page' : '本页目录'}>
              <div className="toc-heading">{isEn ? 'On this page' : '本页目录'}</div>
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
                <span>{isEn ? 'Back to top' : '回到顶部'}</span>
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
        aria-label={isEn ? 'Back to top' : '回到顶部'}
        title={isEn ? 'Back to top' : '回到顶部'}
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
