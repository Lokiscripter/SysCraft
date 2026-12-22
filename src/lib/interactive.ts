import { loadPostInteractiveHtml } from '../data/posts';

export type InteractiveThemeMode = 'light' | 'dark';
export type InteractiveLocale = 'zh' | 'en';

export interface MountInteractiveOptions {
  frames: readonly HTMLElement[];
  postFilePath: string;
  locale?: InteractiveLocale;
  onLayoutChange?: () => void;
}

export interface PrepareInteractiveHtmlOptions {
  theme: InteractiveThemeMode;
  lang?: InteractiveLocale;
  frameId: string;
  mode: 'inline' | 'modal' | 'standalone';
  resetSeq?: number;
}

interface MountedFrameEntry {
  frame: HTMLElement;
  frameId: string;
  title: string;
  initialHeight: number;
  currentHeight: number;
  rawHtml: string;
  iframe: HTMLIFrameElement;
  resetSeq: number;
}

interface ActiveModalState {
  backdrop: HTMLDivElement;
  iframe: HTMLIFrameElement;
  openTabBtn: HTMLButtonElement;
  resetBtn: HTMLButtonElement;
  closeBtn: HTMLButtonElement;
  frameId: string;
  rawHtml: string;
  title: string;
  resetSeq: number;
  prevBodyOverflow: string;
  prevActiveElement: HTMLElement | null;
  onKeyDown: (event: KeyboardEvent) => void;
}

const DEFAULT_INLINE_HEIGHT = 680;
const MIN_INLINE_HEIGHT = 320;
const MAX_AUTO_INLINE_HEIGHT = 1200;
const MAX_EXPLICIT_INLINE_HEIGHT = 1400;
const BLOB_REVOKE_DELAY_MS = 20_000;

const SVG_OPEN_NEW_TAB =
  '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M15 3h6v6"/><path d="M10 14 21 3"/><path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/></svg>';
const SVG_RESET =
  '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/></svg>';
const SVG_CLOSE =
  '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M18 6 6 18"/><path d="m6 6 12 12"/></svg>';

let frameSeq = 0;

function getDocumentTheme(): InteractiveThemeMode {
  return document.documentElement.getAttribute('data-theme') === 'dark' ? 'dark' : 'light';
}

function getDocumentLang(): InteractiveLocale {
  return document.documentElement.getAttribute('data-lang') === 'en' ? 'en' : 'zh';
}

function getInteractiveCopy(lang: InteractiveLocale) {
  if (lang === 'en') {
    return {
      loadErrorFallback: 'Asset loading error',
      fullscreenTitle: 'Fullscreen interactive demo',
      inlineTitle: 'Interactive demo',
      openNewTab: 'Open in new tab',
      openNewTabAria: 'Open interactive demo in a new tab',
      reset: 'Reset',
      resetModalAria: 'Reset fullscreen interactive demo',
      close: 'Close',
      closeAria: 'Close fullscreen interactive view',
      closeTitle: 'Close (Esc)',
      incompleteConfigTitle: 'Incomplete interactive demo config',
      incompleteConfigDetail: 'Missing HTML asset path (e.g. ./assets/demo.html)',
      loadFailedTitle: 'Failed to load interactive demo',
      notFoundTitle: 'Interactive demo asset not found',
    };
  }
  return {
    loadErrorFallback: '资源加载异常',
    fullscreenTitle: '全屏交互演示',
    inlineTitle: '交互式演示',
    openNewTab: '新窗口打开',
    openNewTabAria: '在新窗口打开交互演示',
    reset: '重置',
    resetModalAria: '重置全屏交互演示',
    close: '关闭',
    closeAria: '关闭全屏交互视图',
    closeTitle: '关闭 (Esc)',
    incompleteConfigTitle: '交互演示配置不完整',
    incompleteConfigDetail: '未指定 HTML 资源路径（例如 ./assets/demo.html）',
    loadFailedTitle: '交互演示加载失败',
    notFoundTitle: '未找到交互演示资源',
  };
}

function escapeAttr(raw: string): string {
  return raw
    .replace(/&/g, '&amp;')
    .replace(/"/g, '&quot;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}

function parseInitialHeight(frame: HTMLElement): number {
  const raw = frame.getAttribute('data-interactive-height') ?? '';
  const parsed = Number.parseInt(raw, 10);
  if (!Number.isFinite(parsed)) return DEFAULT_INLINE_HEIGHT;
  return Math.min(MAX_EXPLICIT_INLINE_HEIGHT, Math.max(MIN_INLINE_HEIGHT, parsed));
}

function formatErrorMessage(err: unknown, lang: InteractiveLocale): string {
  if (err instanceof Error && err.message.trim()) {
    return err.message.trim().split('\n')[0].slice(0, 220);
  }
  if (typeof err === 'string' && err.trim()) {
    return err.trim().split('\n')[0].slice(0, 220);
  }
  return getInteractiveCopy(lang).loadErrorFallback;
}

function applyHtmlRootAttributes(
  html: string,
  theme: InteractiveThemeMode,
  lang: InteractiveLocale,
  frameId: string,
  resetSeq: number,
): string {
  const htmlTagRegex = /<html\b([^>]*)>/i;
  const htmlLang = lang === 'en' ? 'en' : 'zh-CN';
  const frameAttr = frameId ? ` data-syscraft-frame-id="${escapeAttr(frameId)}"` : '';
  const resetAttr = resetSeq > 0 ? ` data-syscraft-reset="${resetSeq}"` : '';

  if (htmlTagRegex.test(html)) {
    return html.replace(htmlTagRegex, (_full, attrs: string) => {
      const cleaned = attrs
        .replace(/\s+lang\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)/gi, '')
        .replace(/\s+data-lang\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)/gi, '')
        .replace(/\s+data-theme\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)/gi, '')
        .replace(/\s+data-syscraft-frame-id\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)/gi, '')
        .replace(/\s+data-syscraft-reset\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)/gi, '');
      return `<html${cleaned} lang="${htmlLang}" data-lang="${lang}" data-theme="${theme}"${frameAttr}${resetAttr}>`;
    });
  }

  return `<!DOCTYPE html><html lang="${htmlLang}" data-lang="${lang}" data-theme="${theme}"${frameAttr}${resetAttr}><head><meta charset="utf-8"></head><body>${html}</body></html>`;
}

function buildBridgeScript(
  frameId: string,
  mode: 'inline' | 'modal',
  enableFallbackResize: boolean,
): string {
  const serializedId = JSON.stringify(frameId);
  const parts = [
    '(function(){',
    `var id=${serializedId};`,
    'window.__SYSCRAFT_FRAME_ID__=id;',
    'try{if(id)window.name=id;}catch(_){}',
    'window.addEventListener("message",function(ev){',
    'var d=ev&&ev.data;',
    'if(!d||typeof d!=="object")return;',
    'if(d.type==="syscraft-theme"&&(d.theme==="dark"||d.theme==="light")){',
    'document.documentElement.setAttribute("data-theme",d.theme);',
    '}',
    'if(d.type==="syscraft-lang"&&(d.lang==="en"||d.lang==="zh")){',
    'document.documentElement.setAttribute("data-lang",d.lang);',
    'document.documentElement.lang=d.lang==="en"?"en":"zh-CN";',
    'try{window.dispatchEvent(new CustomEvent("syscraft-lang",{detail:{lang:d.lang}}));}catch(_){}',
    '}',
    '});',
  ];

  if (mode === 'inline' && enableFallbackResize) {
    parts.push(
      'var lastH=0,raf=0;',
      'function sendH(){',
      'raf=0;',
      'if(!window.parent||window.parent===window)return;',
      'var body=document.body;',
      'var h=Math.ceil(body?Math.max(body.scrollHeight,body.getBoundingClientRect().height):document.documentElement.scrollHeight||0);',
      'if(h>0&&Math.abs(h-lastH)>=2){',
      'lastH=h;',
      'window.parent.postMessage({type:"syscraft-resize",id:id,height:h},"*");',
      '}',
      '}',
      'function sched(){if(!raf)raf=window.requestAnimationFrame(sendH);}',
      'window.addEventListener("load",sched);',
      'document.addEventListener("DOMContentLoaded",function(){',
      'sched();',
      'if(typeof ResizeObserver!=="undefined"&&document.body){',
      'new ResizeObserver(sched).observe(document.body);',
      '}',
      '});',
    );
  } else if (mode === 'modal') {
    parts.push(
      'window.addEventListener("keydown",function(ev){',
      'if(ev.key==="Escape"&&!ev.defaultPrevented&&window.parent&&window.parent!==window){',
      'window.parent.postMessage({type:"syscraft-escape",id:id},"*");',
      '}',
      '});',
    );
  }

  parts.push('})();');
  return `<script data-syscraft-bridge="1">${parts.join('')}</script>`;
}

function injectBridgeIntoHead(html: string, scriptTag: string): string {
  if (/<head\b[^>]*>/i.test(html)) {
    return html.replace(/<head\b[^>]*>/i, (match) => `${match}\n${scriptTag}`);
  }
  if (/<html\b[^>]*>/i.test(html)) {
    return html.replace(/<html\b[^>]*>/i, (match) => `${match}\n<head>${scriptTag}</head>`);
  }
  return `${scriptTag}\n${html}`;
}

/**
 * Prepare a standalone HTML document for sandboxed `srcdoc` or new-tab viewing:
 * sets initial `data-theme` and `data-lang` on `<html>`, exposes `window.__SYSCRAFT_FRAME_ID__`,
 * and injects a tiny non-intrusive theme/lang/resize/escape bridge into `<head>`.
 */
export function prepareInteractiveHtml(
  rawHtml: string,
  options: PrepareInteractiveHtmlOptions,
): string {
  const { theme, lang = getDocumentLang(), frameId, mode, resetSeq = 0 } = options;
  const withRootAttrs = applyHtmlRootAttributes(rawHtml, theme, lang, frameId, resetSeq);
  if (mode === 'standalone') {
    return withRootAttrs;
  }
  const hasNativeResize = /\bsyscraft-resize\b/.test(rawHtml);
  return injectBridgeIntoHead(
    withRootAttrs,
    buildBridgeScript(frameId, mode, !hasNativeResize),
  );
}

function postThemeToIframe(iframe: HTMLIFrameElement, theme: InteractiveThemeMode): void {
  try {
    iframe.contentWindow?.postMessage({ type: 'syscraft-theme', theme }, '*');
  } catch {
    // Ignore detached iframe windows
  }
}

function postLangToIframe(iframe: HTMLIFrameElement, lang: InteractiveLocale): void {
  try {
    iframe.contentWindow?.postMessage({ type: 'syscraft-lang', lang }, '*');
  } catch {
    // Ignore detached iframe windows
  }
}

export function openInteractiveInNewTab(
  rawHtml: string,
  theme: InteractiveThemeMode,
  lang: InteractiveLocale = getDocumentLang(),
): void {
  const html = prepareInteractiveHtml(rawHtml, {
    theme,
    lang,
    frameId: '',
    mode: 'standalone',
  });
  const blob = new Blob([html], { type: 'text/html;charset=utf-8' });
  const blobUrl = URL.createObjectURL(blob);
  window.open(blobUrl, '_blank', 'noopener');
  window.setTimeout(() => {
    URL.revokeObjectURL(blobUrl);
  }, BLOB_REVOKE_DELAY_MS);
}

function createModalActionButton(
  className: string,
  svgMarkup: string,
  label: string,
  ariaLabel: string,
  title: string,
): HTMLButtonElement {
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.className = className;
  btn.setAttribute('aria-label', ariaLabel);
  btn.title = title;

  const iconSpan = document.createElement('span');
  iconSpan.className = 'md-interactive-btn-icon';
  iconSpan.setAttribute('aria-hidden', 'true');
  iconSpan.innerHTML = svgMarkup;

  const labelSpan = document.createElement('span');
  labelSpan.className = 'md-interactive-btn-label';
  labelSpan.textContent = label;

  btn.append(iconSpan, labelSpan);
  return btn;
}

function updateModalActionButton(
  btn: HTMLButtonElement,
  label: string,
  ariaLabel: string,
  title: string,
): void {
  btn.setAttribute('aria-label', ariaLabel);
  btn.title = title;
  const labelSpan = btn.querySelector('.md-interactive-btn-label');
  if (labelSpan) {
    labelSpan.textContent = label;
  }
}

function showFrameError(frame: HTMLElement, title: string, detail: string): void {
  frame.setAttribute('data-state', 'error');

  const stage = frame.querySelector<HTMLElement>('.md-interactive-stage');
  const placeholder = frame.querySelector<HTMLElement>('.md-interactive-placeholder');
  const errorEl = frame.querySelector<HTMLElement>('.md-interactive-error');

  if (stage) {
    stage.style.minHeight = '';
    for (const stale of stage.querySelectorAll('.md-interactive-iframe')) {
      stale.remove();
    }
  }
  if (placeholder) {
    placeholder.hidden = true;
  }
  if (errorEl) {
    errorEl.textContent = '';
    const titleSpan = document.createElement('span');
    titleSpan.className = 'md-interactive-error-title';
    titleSpan.textContent = title;
    const detailSpan = document.createElement('span');
    detailSpan.className = 'md-interactive-error-detail';
    detailSpan.textContent = detail;
    errorEl.append(titleSpan, detailSpan);
    errorEl.hidden = false;
  }

  for (const btn of frame.querySelectorAll<HTMLButtonElement>('.md-interactive-btn')) {
    btn.disabled = true;
  }
}

/**
 * Mount and manage all `.md-interactive-frame` embeds inside an article:
 * - Lazily loads raw HTML assets via `loadPostInteractiveHtml`
 * - Synchronizes `data-theme` (`syscraft-theme`) and `data-lang` (`syscraft-lang`) via injection + `postMessage`
 * - Auto-resizes inline iframes via `postMessage` (`syscraft-resize`) and notifies layout observer
 * - Powers Expand Fullscreen Modal, Open in New Tab, and Reset controls
 * - Returns a cleanup disposer that tears down listeners, observers, and any open modal
 */
export function mountInteractiveFrames(options: MountInteractiveOptions): () => void {
  const { frames, postFilePath, onLayoutChange } = options;

  let disposed = false;
  let activeModal: ActiveModalState | null = null;
  const entriesById = new Map<string, MountedFrameEntry>();
  const cleanups: Array<() => void> = [];

  const getActiveLang = (): InteractiveLocale => options.locale ?? getDocumentLang();

  const closeModal = () => {
    if (!activeModal) return;
    const modal = activeModal;
    activeModal = null;

    window.removeEventListener('keydown', modal.onKeyDown);
    document.body.style.overflow = modal.prevBodyOverflow;
    modal.backdrop.remove();

    if (modal.prevActiveElement && modal.prevActiveElement.isConnected) {
      modal.prevActiveElement.focus();
    }
  };

  const openModal = (entry: MountedFrameEntry) => {
    if (disposed) return;
    closeModal();

    const modalFrameId = `syscraft-interactive-modal-${++frameSeq}`;
    const theme = getDocumentTheme();
    const lang = getDocumentLang();
    const copy = getInteractiveCopy(lang);
    const prevBodyOverflow = document.body.style.overflow;
    const prevActiveElement =
      document.activeElement instanceof HTMLElement ? document.activeElement : null;

    const backdrop = document.createElement('div');
    backdrop.className = 'interactive-modal-backdrop';
    backdrop.setAttribute('role', 'dialog');
    backdrop.setAttribute('aria-modal', 'true');
    backdrop.setAttribute('aria-label', entry.title || copy.fullscreenTitle);

    const dialog = document.createElement('div');
    dialog.className = 'interactive-modal-dialog';

    const bar = document.createElement('div');
    bar.className = 'interactive-modal-bar';

    const meta = document.createElement('div');
    meta.className = 'md-interactive-meta';

    const badge = document.createElement('span');
    badge.className = 'md-interactive-badge';
    badge.textContent = 'interactive';
    meta.append(badge);

    if (entry.title) {
      const sep = document.createElement('span');
      sep.className = 'md-interactive-sep';
      sep.setAttribute('aria-hidden', 'true');
      sep.textContent = '·';

      const titleSpan = document.createElement('span');
      titleSpan.className = 'md-interactive-title';
      titleSpan.textContent = entry.title;

      meta.append(sep, titleSpan);
    }

    const actions = document.createElement('div');
    actions.className = 'md-interactive-actions';

    const openTabBtn = createModalActionButton(
      'md-interactive-btn',
      SVG_OPEN_NEW_TAB,
      copy.openNewTab,
      copy.openNewTabAria,
      copy.openNewTab,
    );
    const resetBtn = createModalActionButton(
      'md-interactive-btn',
      SVG_RESET,
      copy.reset,
      copy.resetModalAria,
      copy.reset,
    );
    const closeBtn = createModalActionButton(
      'md-interactive-btn interactive-modal-close',
      SVG_CLOSE,
      copy.close,
      copy.closeAria,
      copy.closeTitle,
    );

    actions.append(openTabBtn, resetBtn, closeBtn);
    bar.append(meta, actions);

    const stage = document.createElement('div');
    stage.className = 'interactive-modal-stage';

    const modalIframe = document.createElement('iframe');
    modalIframe.className = 'interactive-modal-iframe';
    modalIframe.setAttribute('sandbox', 'allow-scripts');
    modalIframe.title = entry.title || copy.fullscreenTitle;

    modalIframe.addEventListener('load', () => {
      postThemeToIframe(modalIframe, getDocumentTheme());
      postLangToIframe(modalIframe, getDocumentLang());
    });

    modalIframe.srcdoc = prepareInteractiveHtml(entry.rawHtml, {
      theme,
      lang,
      frameId: modalFrameId,
      mode: 'modal',
    });

    stage.append(modalIframe);
    dialog.append(bar, stage);
    backdrop.append(dialog);

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        event.stopPropagation();
        closeModal();
      }
    };

    const modalState: ActiveModalState = {
      backdrop,
      iframe: modalIframe,
      openTabBtn,
      resetBtn,
      closeBtn,
      frameId: modalFrameId,
      rawHtml: entry.rawHtml,
      title: entry.title,
      resetSeq: 0,
      prevBodyOverflow,
      prevActiveElement,
      onKeyDown,
    };

    backdrop.addEventListener('click', (event) => {
      if (event.target === backdrop) {
        closeModal();
      }
    });

    openTabBtn.addEventListener('click', () => {
      openInteractiveInNewTab(modalState.rawHtml, getDocumentTheme(), getDocumentLang());
    });

    resetBtn.addEventListener('click', () => {
      modalState.resetSeq += 1;
      modalState.iframe.srcdoc = prepareInteractiveHtml(modalState.rawHtml, {
        theme: getDocumentTheme(),
        lang: getDocumentLang(),
        frameId: modalState.frameId,
        mode: 'modal',
        resetSeq: modalState.resetSeq,
      });
    });

    closeBtn.addEventListener('click', () => {
      closeModal();
    });

    activeModal = modalState;
    document.body.style.overflow = 'hidden';
    document.body.append(backdrop);
    window.addEventListener('keydown', onKeyDown);
    closeBtn.focus();
  };

  const onMessage = (event: MessageEvent) => {
    if (disposed) return;
    const data = event.data as Record<string, unknown> | null;
    if (!data || typeof data !== 'object') return;

    if (data.type === 'syscraft-escape') {
      if (
        activeModal &&
        (data.id === activeModal.frameId ||
          (activeModal.iframe.contentWindow && event.source === activeModal.iframe.contentWindow))
      ) {
        closeModal();
      }
      return;
    }

    if (data.type !== 'syscraft-resize') return;

    const rawHeight = Number(data.height);
    if (!Number.isFinite(rawHeight) || rawHeight <= 0) return;

    const reportedId = typeof data.id === 'string' ? data.id : '';
    let entry: MountedFrameEntry | undefined = reportedId
      ? entriesById.get(reportedId)
      : undefined;

    if (!entry && event.source) {
      for (const candidate of entriesById.values()) {
        if (candidate.iframe.contentWindow === event.source) {
          entry = candidate;
          break;
        }
      }
    }

    if (!entry || !entry.iframe.isConnected) return;
    if (entry.iframe.contentWindow && event.source && event.source !== entry.iframe.contentWindow) {
      return;
    }

    const maxInlineHeight = Math.min(
      MAX_EXPLICIT_INLINE_HEIGHT,
      Math.max(MAX_AUTO_INLINE_HEIGHT, entry.initialHeight),
    );
    const clampedHeight = Math.round(
      Math.min(maxInlineHeight, Math.max(MIN_INLINE_HEIGHT, rawHeight)),
    );

    if (Math.abs(clampedHeight - entry.currentHeight) >= 2) {
      entry.currentHeight = clampedHeight;
      entry.iframe.style.height = `${clampedHeight}px`;
      onLayoutChange?.();
    }
  };

  window.addEventListener('message', onMessage);

  let lastTheme = getDocumentTheme();
  let lastLang = getDocumentLang();
  const rootObserver = new MutationObserver(() => {
    if (disposed) return;

    const nextTheme = getDocumentTheme();
    if (nextTheme !== lastTheme) {
      lastTheme = nextTheme;
      for (const entry of entriesById.values()) {
        postThemeToIframe(entry.iframe, nextTheme);
      }
      if (activeModal) {
        postThemeToIframe(activeModal.iframe, nextTheme);
      }
    }

    const nextLang = getDocumentLang();
    if (nextLang !== lastLang) {
      lastLang = nextLang;
      for (const entry of entriesById.values()) {
        postLangToIframe(entry.iframe, nextLang);
      }
      if (activeModal) {
        postLangToIframe(activeModal.iframe, nextLang);
        const copy = getInteractiveCopy(nextLang);
        activeModal.backdrop.setAttribute('aria-label', activeModal.title || copy.fullscreenTitle);
        activeModal.iframe.title = activeModal.title || copy.fullscreenTitle;
        updateModalActionButton(
          activeModal.openTabBtn,
          copy.openNewTab,
          copy.openNewTabAria,
          copy.openNewTab,
        );
        updateModalActionButton(
          activeModal.resetBtn,
          copy.reset,
          copy.resetModalAria,
          copy.reset,
        );
        updateModalActionButton(
          activeModal.closeBtn,
          copy.close,
          copy.closeAria,
          copy.closeTitle,
        );
      }
    }
  });

  rootObserver.observe(document.documentElement, {
    attributes: true,
    attributeFilter: ['data-theme', 'data-lang'],
  });

  for (const frame of frames) {
    const rawSrc = (frame.getAttribute('data-interactive-src') ?? '').trim();
    const title = (frame.getAttribute('data-interactive-title') ?? '').trim();
    const initialHeight = parseInitialHeight(frame);

    if (!rawSrc) {
      const copy = getInteractiveCopy(getActiveLang());
      showFrameError(frame, copy.incompleteConfigTitle, copy.incompleteConfigDetail);
      onLayoutChange?.();
      continue;
    }

    void (async () => {
      let rawHtml: string | null;
      try {
        rawHtml = await loadPostInteractiveHtml(postFilePath, rawSrc);
      } catch (err) {
        if (disposed || !frame.isConnected) return;
        const lang = getActiveLang();
        const copy = getInteractiveCopy(lang);
        showFrameError(frame, copy.loadFailedTitle, `${rawSrc} · ${formatErrorMessage(err, lang)}`);
        onLayoutChange?.();
        return;
      }

      if (disposed || !frame.isConnected) return;

      if (rawHtml === null) {
        const copy = getInteractiveCopy(getActiveLang());
        showFrameError(frame, copy.notFoundTitle, rawSrc);
        onLayoutChange?.();
        return;
      }

      const stage = frame.querySelector<HTMLElement>('.md-interactive-stage');
      if (!stage) return;

      for (const existing of stage.querySelectorAll('.md-interactive-iframe')) {
        existing.remove();
      }

      const lang = getDocumentLang();
      const copy = getInteractiveCopy(lang);
      const frameId = `syscraft-interactive-${++frameSeq}`;
      const iframe = document.createElement('iframe');
      iframe.className = 'md-interactive-iframe';
      iframe.setAttribute('sandbox', 'allow-scripts');
      iframe.loading = 'lazy';
      iframe.title = title || copy.inlineTitle;
      iframe.style.height = `${initialHeight}px`;

      const entry: MountedFrameEntry = {
        frame,
        frameId,
        title,
        initialHeight,
        currentHeight: initialHeight,
        rawHtml,
        iframe,
        resetSeq: 0,
      };
      entriesById.set(frameId, entry);

      iframe.addEventListener('load', () => {
        if (!disposed) {
          postThemeToIframe(iframe, getDocumentTheme());
          postLangToIframe(iframe, getDocumentLang());
        }
      });

      iframe.srcdoc = prepareInteractiveHtml(rawHtml, {
        theme: getDocumentTheme(),
        lang,
        frameId,
        mode: 'inline',
      });

      const placeholder = frame.querySelector<HTMLElement>('.md-interactive-placeholder');
      const errorEl = frame.querySelector<HTMLElement>('.md-interactive-error');
      if (placeholder) placeholder.hidden = true;
      if (errorEl) {
        errorEl.hidden = true;
        errorEl.textContent = '';
      }
      stage.style.minHeight = '';
      stage.append(iframe);
      frame.setAttribute('data-state', 'ready');

      const expandBtn = frame.querySelector<HTMLButtonElement>('.md-interactive-expand');
      const openBtn = frame.querySelector<HTMLButtonElement>('.md-interactive-open');
      const resetBtn = frame.querySelector<HTMLButtonElement>('.md-interactive-reset');

      if (expandBtn) {
        expandBtn.disabled = false;
        const onExpand = () => openModal(entry);
        expandBtn.addEventListener('click', onExpand);
        cleanups.push(() => expandBtn.removeEventListener('click', onExpand));
      }

      if (openBtn) {
        openBtn.disabled = false;
        const onOpen = () => openInteractiveInNewTab(entry.rawHtml, getDocumentTheme(), getDocumentLang());
        openBtn.addEventListener('click', onOpen);
        cleanups.push(() => openBtn.removeEventListener('click', onOpen));
      }

      if (resetBtn) {
        resetBtn.disabled = false;
        const onReset = () => {
          entry.resetSeq += 1;
          entry.currentHeight = entry.initialHeight;
          entry.iframe.style.height = `${entry.initialHeight}px`;
          entry.iframe.srcdoc = prepareInteractiveHtml(entry.rawHtml, {
            theme: getDocumentTheme(),
            lang: getDocumentLang(),
            frameId: entry.frameId,
            mode: 'inline',
            resetSeq: entry.resetSeq,
          });
          onLayoutChange?.();
        };
        resetBtn.addEventListener('click', onReset);
        cleanups.push(() => resetBtn.removeEventListener('click', onReset));
      }

      onLayoutChange?.();
    })();
  }

  return () => {
    disposed = true;
    closeModal();
    rootObserver.disconnect();
    window.removeEventListener('message', onMessage);
    for (const fn of cleanups) {
      fn();
    }
    cleanups.length = 0;
    entriesById.clear();
  };
}
