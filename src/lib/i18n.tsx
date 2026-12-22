import { createContext, useContext } from 'react';

export type Locale = 'zh' | 'en';

export interface LocaleContextValue {
  locale: Locale;
  setLocale: (next: Locale) => void;
  toggleLocale: () => void;
}

export const LocaleContext = createContext<LocaleContextValue>({
  locale: 'zh',
  setLocale: () => {},
  toggleLocale: () => {},
});

const LANG_STORAGE_KEY = 'syscraft-lang';
const CJK_FONT_LINK_ID = 'syscraft-cjk-font';
const CJK_FONT_HREF = 'https://fonts.loli.net/css2?family=Noto+Sans+SC:wght@400..600&display=swap';

let cjkFontRequested = false;

export function getInitialLocale(): Locale {
  if (typeof document !== 'undefined') {
    const attr = document.documentElement.getAttribute('data-lang');
    if (attr === 'en' || attr === 'zh') return attr;
  }
  return 'zh';
}

export function applyDocumentLocale(locale: Locale): void {
  if (typeof document === 'undefined') return;
  document.documentElement.lang = locale === 'en' ? 'en' : 'zh-CN';
  document.documentElement.setAttribute('data-lang', locale);
}

export function readSavedLocalePreference(): Locale | null {
  if (typeof window === 'undefined') return null;
  try {
    const saved = window.localStorage.getItem(LANG_STORAGE_KEY);
    return saved === 'en' || saved === 'zh' ? saved : null;
  } catch {
    return null;
  }
}

export function saveLocalePreference(locale: Locale): void {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(LANG_STORAGE_KEY, locale);
  } catch {
    // Ignore storage errors in sandboxed or restricted previews
  }
}

/**
 * Load the variable Noto Sans SC webfont non-blockingly.
 * Skipped on pure English sessions so overseas readers avoid unnecessary CJK font downloads;
 * invoked after idle on Chinese sessions or immediately if an English reader switches to Chinese
 * or opens an untranslated Chinese fallback article.
 */
export function loadCjkFont(immediate = false): void {
  if (typeof document === 'undefined' || cjkFontRequested) return;
  if (document.getElementById(CJK_FONT_LINK_ID)) {
    cjkFontRequested = true;
    return;
  }
  cjkFontRequested = true;

  const inject = () => {
    if (document.getElementById(CJK_FONT_LINK_ID)) return;
    const link = document.createElement('link');
    link.id = CJK_FONT_LINK_ID;
    link.rel = 'stylesheet';
    link.media = 'print';
    link.href = CJK_FONT_HREF;
    link.onload = () => {
      link.media = 'all';
    };
    document.head.appendChild(link);
  };

  if (immediate) {
    inject();
    return;
  }

  const defer = () => {
    if (typeof window.requestIdleCallback === 'function') {
      window.requestIdleCallback(inject, { timeout: 2500 });
    } else {
      globalThis.setTimeout(inject, 300);
    }
  };

  if (document.readyState === 'complete') {
    defer();
  } else {
    window.addEventListener('load', defer, { once: true });
  }
}

export function formatReadingMinutes(minutes: number, locale: Locale, compact = false): string {
  if (compact) return `${minutes} min`;
  return locale === 'en' ? `${minutes} min read` : `约 ${minutes} 分钟`;
}

export function formatViewsTitle(count: number, locale: Locale): string {
  if (locale === 'en') {
    return `${count.toLocaleString('en-US')} ${count === 1 ? 'view' : 'views'}`;
  }
  return `阅读量 ${count}`;
}

export function formatViewsText(count: number, formattedCount: string, locale: Locale): string {
  if (locale === 'en') {
    return `${formattedCount} ${count === 1 ? 'view' : 'views'}`;
  }
  return `${formattedCount} 次阅读`;
}

export function formatNoteCount(count: number, locale: Locale, variant: 'full' | 'short' = 'short'): string {
  if (locale === 'en') {
    if (variant === 'short') return `${count} ${count === 1 ? 'note' : 'notes'}`;
    return `${count} ${count === 1 ? 'note' : 'notes'}`;
  }
  return variant === 'full' ? `${count} 篇笔记` : `${count} 篇`;
}

export function getOriginalBadgeTitle(locale: Locale): string {
  return locale === 'en'
    ? 'Original Method · Core method designed by the author'
    : '原创方法 · 本文提出的核心方法由作者原创设计';
}

export function getNavLabel(id: 'home' | 'columns' | 'archive' | 'about', locale: Locale): string {
  if (locale === 'en') {
    switch (id) {
      case 'home':
        return 'Home';
      case 'columns':
        return 'Columns';
      case 'archive':
        return 'Archive';
      case 'about':
        return 'About';
    }
  }
  switch (id) {
    case 'home':
      return '首页';
    case 'columns':
      return '专栏';
    case 'archive':
      return '归档';
    case 'about':
      return '关于';
  }
}

export function useLocale(): LocaleContextValue {
  return useContext(LocaleContext);
}
