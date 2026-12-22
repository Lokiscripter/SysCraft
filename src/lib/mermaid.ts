export type MermaidThemeMode = 'light' | 'dark';
export type MermaidLocale = 'zh' | 'en';

interface MermaidRenderResult {
  svg: string;
  bindFunctions?: (element: Element) => void;
}

interface MermaidConfig {
  startOnLoad?: boolean;
  securityLevel?: 'strict' | 'loose' | 'antiscript' | 'sandbox';
  theme?: 'base' | 'default' | 'dark' | 'forest' | 'neutral' | 'null';
  fontFamily?: string;
  suppressErrorRendering?: boolean;
  themeVariables?: Record<string, string | boolean | number>;
  flowchart?: {
    htmlLabels?: boolean;
    useMaxWidth?: boolean;
    curve?: string;
    padding?: number;
  };
  sequence?: {
    useMaxWidth?: boolean;
    wrap?: boolean;
    actorFontFamily?: string;
    noteFontFamily?: string;
    messageFontFamily?: string;
  };
  class?: {
    useMaxWidth?: boolean;
  };
  state?: {
    useMaxWidth?: boolean;
  };
  er?: {
    useMaxWidth?: boolean;
  };
}

interface MermaidAPI {
  initialize: (config: MermaidConfig) => void;
  render: (id: string, text: string, svgContainingElement?: Element) => Promise<MermaidRenderResult>;
}

const MERMAID_CDN_URLS = [
  'https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs',
  'https://unpkg.com/mermaid@11/dist/mermaid.esm.min.mjs',
] as const;

const MERMAID_FONT_FAMILY =
  "'Inter', 'Source Han Sans SC', 'Source Han Sans CN', 'Noto Sans SC', 'PingFang SC', 'Microsoft YaHei', -apple-system, BlinkMacSystemFont, sans-serif";

const LIGHT_CANVAS_BG = '#FAF9F5';
const DARK_CANVAS_BG = '#201F1D';

let mermaidModulePromise: Promise<MermaidAPI> | null = null;
let renderQueue: Promise<void> = Promise.resolve();
let renderSeq = 0;

function getActiveMermaidLocale(locale?: MermaidLocale): MermaidLocale {
  if (locale) return locale;
  if (typeof document !== 'undefined' && document.documentElement.getAttribute('data-lang') === 'en') {
    return 'en';
  }
  return 'zh';
}

function isMermaidAPI(candidate: unknown): candidate is MermaidAPI {
  return (
    typeof candidate === 'object' &&
    candidate !== null &&
    typeof (candidate as Partial<MermaidAPI>).initialize === 'function' &&
    typeof (candidate as Partial<MermaidAPI>).render === 'function'
  );
}

/**
 * Lazily load Mermaid v11 ESM directly from CDN at runtime (zero npm / Vite build dependency).
 * Caches the resolved module promise; resets on failure so later retries can recover.
 */
export function loadMermaid(locale?: MermaidLocale): Promise<MermaidAPI> {
  if (!mermaidModulePromise) {
    mermaidModulePromise = (async () => {
      let lastError: unknown;
      for (const url of MERMAID_CDN_URLS) {
        try {
          const mod = (await import(/* @vite-ignore */ url)) as { default?: unknown };
          const api = mod?.default ?? mod;
          if (isMermaidAPI(api)) {
            return api;
          }
          lastError = new Error(`Unexpected Mermaid ESM exports from ${url}`);
        } catch (err) {
          lastError = err;
        }
      }
      mermaidModulePromise = null;
      const activeLocale = getActiveMermaidLocale(locale);
      throw lastError instanceof Error
        ? lastError
        : new Error(
            activeLocale === 'en'
              ? 'Failed to load Mermaid renderer from CDN. Check your network connection.'
              : '无法从 CDN 加载 Mermaid 渲染引擎，请检查网络连接',
          );
    })();
  }
  return mermaidModulePromise;
}

function buildMermaidConfig(theme: MermaidThemeMode): MermaidConfig {
  const isDark = theme === 'dark';

  const themeVariables: Record<string, string | boolean | number> = isDark
    ? {
        darkMode: true,
        background: DARK_CANVAS_BG,
        fontFamily: MERMAID_FONT_FAMILY,
        fontSize: '14px',

        primaryColor: '#292724',
        primaryTextColor: '#EDEAE2',
        primaryBorderColor: '#DA7756',

        secondaryColor: '#252320',
        secondaryTextColor: '#EDEAE2',
        secondaryBorderColor: '#3E3B36',

        tertiaryColor: '#1B1A18',
        tertiaryTextColor: '#EDEAE2',
        tertiaryBorderColor: '#34322E',

        lineColor: '#B8B3A8',
        textColor: '#EDEAE2',
        mainBkg: '#292724',
        nodeBkg: '#292724',
        nodeBorder: '#DA7756',
        nodeTextColor: '#EDEAE2',
        clusterBkg: '#1B1A18',
        clusterBorder: '#3A3732',
        defaultLinkColor: '#B8B3A8',
        titleColor: '#EDEAE2',
        edgeLabelBackground: DARK_CANVAS_BG,

        actorBkg: '#292724',
        actorBorder: '#DA7756',
        actorTextColor: '#EDEAE2',
        actorLineColor: '#666159',
        signalColor: '#EDEAE2',
        signalTextColor: '#EDEAE2',
        labelBoxBkgColor: '#252320',
        labelBoxBorderColor: '#3E3B36',
        labelTextColor: '#EDEAE2',
        loopTextColor: '#B8B3A8',
        activationBorderColor: '#DA7756',
        activationBkgColor: '#3A2923',
        sequenceNumberColor: '#181816',
        noteBkgColor: '#2C2622',
        noteBorderColor: '#8B5A47',
        noteTextColor: '#EDEAE2',

        classText: '#EDEAE2',
        labelColor: '#EDEAE2',
        altBackground: '#252320',
        attributeBackgroundColorOdd: DARK_CANVAS_BG,
        attributeBackgroundColorEven: '#282623',
        compositeBackground: DARK_CANVAS_BG,
        compositeTitleBackground: '#282623',
        stateBkg: '#292724',
        stateLabelColor: '#EDEAE2',
        transitionColor: '#B8B3A8',
        transitionLabelColor: '#EDEAE2',
        specialStateColor: '#DA7756',
        innerEndBackground: DARK_CANVAS_BG,
      }
    : {
        darkMode: false,
        background: LIGHT_CANVAS_BG,
        fontFamily: MERMAID_FONT_FAMILY,
        fontSize: '14px',

        primaryColor: '#F4F0E6',
        primaryTextColor: '#1F1E1C',
        primaryBorderColor: '#C15F3D',

        secondaryColor: '#EFECE3',
        secondaryTextColor: '#1F1E1C',
        secondaryBorderColor: '#D6CFC2',

        tertiaryColor: '#F2EFE7',
        tertiaryTextColor: '#1F1E1C',
        tertiaryBorderColor: '#E2DDD2',

        lineColor: '#4E4B45',
        textColor: '#1F1E1C',
        mainBkg: '#F4F0E6',
        nodeBkg: '#F4F0E6',
        nodeBorder: '#C15F3D',
        nodeTextColor: '#1F1E1C',
        clusterBkg: '#F2EFE7',
        clusterBorder: '#D6CFC2',
        defaultLinkColor: '#4E4B45',
        titleColor: '#1F1E1C',
        edgeLabelBackground: LIGHT_CANVAS_BG,

        actorBkg: '#F4F0E6',
        actorBorder: '#C15F3D',
        actorTextColor: '#1F1E1C',
        actorLineColor: '#9E988C',
        signalColor: '#1F1E1C',
        signalTextColor: '#1F1E1C',
        labelBoxBkgColor: '#F2EFE7',
        labelBoxBorderColor: '#D6CFC2',
        labelTextColor: '#1F1E1C',
        loopTextColor: '#4E4B45',
        activationBorderColor: '#A64B2C',
        activationBkgColor: '#F5E7E1',
        sequenceNumberColor: LIGHT_CANVAS_BG,
        noteBkgColor: '#FBF3EC',
        noteBorderColor: '#D6A18C',
        noteTextColor: '#1F1E1C',

        classText: '#1F1E1C',
        labelColor: '#1F1E1C',
        altBackground: '#F2EFE7',
        attributeBackgroundColorOdd: LIGHT_CANVAS_BG,
        attributeBackgroundColorEven: '#F2EFE7',
        compositeBackground: LIGHT_CANVAS_BG,
        compositeTitleBackground: '#EFECE3',
        stateBkg: '#F4F0E6',
        stateLabelColor: '#1F1E1C',
        transitionColor: '#4E4B45',
        transitionLabelColor: '#1F1E1C',
        specialStateColor: '#C15F3D',
        innerEndBackground: LIGHT_CANVAS_BG,
      };

  return {
    startOnLoad: false,
    securityLevel: 'strict',
    theme: 'base',
    fontFamily: MERMAID_FONT_FAMILY,
    suppressErrorRendering: true,
    themeVariables,
    flowchart: {
      htmlLabels: true,
      useMaxWidth: true,
      curve: 'basis',
      padding: 14,
    },
    sequence: {
      useMaxWidth: true,
      wrap: true,
      actorFontFamily: MERMAID_FONT_FAMILY,
      noteFontFamily: MERMAID_FONT_FAMILY,
      messageFontFamily: MERMAID_FONT_FAMILY,
    },
    class: {
      useMaxWidth: true,
    },
    state: {
      useMaxWidth: true,
    },
    er: {
      useMaxWidth: true,
    },
  };
}

function decodeMermaidSource(frame: HTMLElement): string {
  const encoded = frame.getAttribute('data-mermaid') ?? '';
  if (!encoded) return '';
  try {
    return decodeURIComponent(encoded);
  } catch {
    return encoded;
  }
}

function formatErrorMessage(err: unknown, locale: MermaidLocale): string {
  if (err instanceof Error && err.message.trim()) {
    return err.message.trim().split('\n')[0].slice(0, 220);
  }
  if (typeof err === 'string' && err.trim()) {
    return err.trim().split('\n')[0].slice(0, 220);
  }
  return locale === 'en' ? 'Failed to parse diagram syntax' : '图表语法解析失败';
}

function cleanupStrayMermaidDom(renderId: string): void {
  const strayWrapper = document.getElementById(`d${renderId}`);
  if (strayWrapper && !strayWrapper.closest('.md-mermaid-frame')) {
    strayWrapper.remove();
  }
  const straySvg = document.getElementById(renderId);
  if (straySvg && !straySvg.closest('.md-mermaid-frame')) {
    straySvg.remove();
  }
}

function showFrameError(frame: HTMLElement, message: string, locale: MermaidLocale): void {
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
  if (sourceEl) {
    sourceEl.hidden = false;
  }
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
  if (zoomBtn) {
    zoomBtn.hidden = true;
  }
}

function showFrameRendered(
  frame: HTMLElement,
  theme: MermaidThemeMode,
  result: MermaidRenderResult,
  locale: MermaidLocale,
): void {
  const diagramEl = frame.querySelector<HTMLElement>('.md-mermaid-diagram');
  const sourceEl = frame.querySelector<HTMLElement>('.md-mermaid-source');
  const errorEl = frame.querySelector<HTMLElement>('.md-mermaid-error');
  const toggleBtn = frame.querySelector<HTMLButtonElement>('.md-mermaid-toggle');
  const zoomBtn = frame.querySelector<HTMLButtonElement>('.md-mermaid-zoom');
  const caption = frame.getAttribute('data-caption') ?? '';

  frame.setAttribute('data-state', 'rendered');
  frame.setAttribute('data-mermaid-theme', theme);

  const isSourceView = frame.getAttribute('data-view') === 'source';

  if (diagramEl) {
    diagramEl.innerHTML = result.svg;
    result.bindFunctions?.(diagramEl);
    diagramEl.hidden = isSourceView;
    diagramEl.setAttribute('tabindex', '0');
    diagramEl.setAttribute('role', 'button');
    diagramEl.setAttribute(
      'aria-label',
      locale === 'en'
        ? caption
          ? `Zoom diagram: ${caption}`
          : 'Zoom Mermaid diagram'
        : caption
          ? `放大查看图表：${caption}`
          : '放大查看 Mermaid 图表',
    );
    diagramEl.setAttribute(
      'title',
      locale === 'en' ? 'Click to zoom and pan' : '点击放大并支持缩放拖拽',
    );
  }

  if (sourceEl) {
    sourceEl.hidden = !isSourceView;
  }

  if (errorEl) {
    errorEl.hidden = true;
    errorEl.textContent = '';
  }

  if (toggleBtn) {
    toggleBtn.disabled = false;
    toggleBtn.setAttribute('aria-pressed', isSourceView ? 'true' : 'false');
    const label = toggleBtn.querySelector('.md-mermaid-toggle-label');
    if (label) {
      label.textContent =
        locale === 'en' ? (isSourceView ? 'Diagram' : 'Source') : isSourceView ? '图表' : '源码';
    }
    toggleBtn.setAttribute(
      'aria-label',
      locale === 'en'
        ? isSourceView
          ? 'Switch back to Mermaid diagram'
          : 'View Mermaid source'
        : isSourceView
          ? '切换回 Mermaid 图表'
          : '查看 Mermaid 源码',
    );
  }

  if (zoomBtn) {
    zoomBtn.hidden = isSourceView;
  }
}

function enqueueRender(task: () => Promise<void>): Promise<void> {
  const next = renderQueue.then(task, task);
  renderQueue = next.catch(() => {});
  return next;
}

/**
 * Render all `.md-mermaid-frame` elements within an article in the active light/dark theme.
 * Serialized through an internal queue because Mermaid's global `initialize()` is stateful.
 */
export function renderMermaidFrames(
  frames: readonly HTMLElement[],
  theme: MermaidThemeMode,
  isCancelled: () => boolean,
  locale?: MermaidLocale,
): Promise<void> {
  const activeLocale = getActiveMermaidLocale(locale);
  return enqueueRender(async () => {
    if (isCancelled() || frames.length === 0) return;

    const mermaid = await loadMermaid(activeLocale);
    if (isCancelled()) return;

    mermaid.initialize(buildMermaidConfig(theme));

    for (const frame of frames) {
      if (isCancelled() || !frame.isConnected) return;

      if (
        frame.getAttribute('data-state') === 'rendered' &&
        frame.getAttribute('data-mermaid-theme') === theme
      ) {
        continue;
      }

      const source = decodeMermaidSource(frame).trim();
      if (!source) {
        showFrameError(
          frame,
          activeLocale === 'en' ? 'Mermaid code block is empty' : 'Mermaid 代码块内容为空',
          activeLocale,
        );
        continue;
      }

      const renderId = `syscraft-mmd-${++renderSeq}`;
      try {
        const result = await mermaid.render(renderId, source);
        if (isCancelled() || !frame.isConnected) return;
        showFrameRendered(frame, theme, result, activeLocale);
      } catch (err) {
        if (isCancelled() || !frame.isConnected) return;
        showFrameError(frame, formatErrorMessage(err, activeLocale), activeLocale);
      } finally {
        cleanupStrayMermaidDom(renderId);
      }
    }
  });
}

function parseViewBox(svg: SVGSVGElement): { minX: number; minY: number; width: number; height: number } | null {
  const raw = svg.getAttribute('viewBox');
  if (raw) {
    const parts = raw
      .trim()
      .split(/[\s,]+/)
      .map(Number);
    if (parts.length === 4 && parts.every(Number.isFinite) && parts[2] > 0 && parts[3] > 0) {
      return { minX: parts[0], minY: parts[1], width: parts[2], height: parts[3] };
    }
  }

  const rect = svg.getBoundingClientRect();
  if (rect.width > 0 && rect.height > 0) {
    return { minX: 0, minY: 0, width: rect.width, height: rect.height };
  }
  return null;
}

/**
 * Serialize a live rendered Mermaid `<svg>` into a self-contained `data:image/svg+xml` URL
 * with explicit numeric dimensions and an opaque theme-matching backdrop so `ImageLightbox`
 * recognizes it as vector SVG and delivers crisp 50%–400% zoom & pan.
 */
export function serializeMermaidSvgToDataUrl(
  svg: SVGSVGElement,
  theme: MermaidThemeMode,
): string | null {
  const box = parseViewBox(svg);
  if (!box) return null;

  const pad = 24;
  const minX = box.minX - pad;
  const minY = box.minY - pad;
  const width = Math.ceil(box.width + pad * 2);
  const height = Math.ceil(box.height + pad * 2);
  const bgColor = theme === 'dark' ? DARK_CANVAS_BG : LIGHT_CANVAS_BG;

  const clone = svg.cloneNode(true) as SVGSVGElement;
  clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
  clone.setAttribute('xmlns:xlink', 'http://www.w3.org/1999/xlink');
  clone.setAttribute('viewBox', `${minX} ${minY} ${width} ${height}`);
  clone.setAttribute('width', String(width));
  clone.setAttribute('height', String(height));
  clone.style.removeProperty('max-width');
  clone.style.removeProperty('max-height');
  clone.style.removeProperty('width');
  clone.style.removeProperty('height');
  clone.style.backgroundColor = bgColor;

  const bgRect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
  bgRect.setAttribute('x', String(minX));
  bgRect.setAttribute('y', String(minY));
  bgRect.setAttribute('width', String(width));
  bgRect.setAttribute('height', String(height));
  bgRect.setAttribute('fill', bgColor);

  let insertBeforeNode: ChildNode | null = clone.firstChild;
  while (
    insertBeforeNode &&
    insertBeforeNode.nodeType === Node.ELEMENT_NODE &&
    ['style', 'defs', 'title', 'desc'].includes(
      (insertBeforeNode as Element).tagName.toLowerCase(),
    )
  ) {
    insertBeforeNode = insertBeforeNode.nextSibling;
  }
  clone.insertBefore(bgRect, insertBeforeNode);

  const serializer = new XMLSerializer();
  const xml = serializer.serializeToString(clone).replace(/&nbsp;/g, '&#160;');
  return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(xml)}`;
}
