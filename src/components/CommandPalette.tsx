import { useEffect, useMemo, useRef, useState } from 'react';
import { ArrowRight, Search } from './Icons';
import { PILLARS, PILLAR_MAP, getPillarSubLabel, type PillarId } from '../data/brand';
import {
  formatDisplayDate,
  getCachedSearchIndex,
  getKeywordsForLocale,
  getPostsForLocale,
  loadSearchIndex,
} from '../data/posts';
import { useLocale } from '../lib/i18n';

interface CommandPaletteProps {
  open: boolean;
  onClose: () => void;
  onOpenPost: (slug: string) => void;
  onOpenColumn: (pillarId: PillarId) => void;
  onSelectKeyword: (keyword: string) => void;
}

type SearchEntry =
  | {
      kind: 'post';
      id: string;
      title: string;
      meta: string;
      slug: string;
    }
  | {
      kind: 'keyword';
      id: string;
      title: string;
      meta: string;
      keyword: string;
    }
  | {
      kind: 'pillar';
      id: string;
      title: string;
      meta: string;
      pillarId: PillarId;
    };

export function CommandPalette({
  open,
  onClose,
  onOpenPost,
  onOpenColumn,
  onSelectKeyword,
}: CommandPaletteProps) {
  const { locale } = useLocale();
  const isEn = locale === 'en';
  const inputRef = useRef<HTMLInputElement>(null);
  const [query, setQuery] = useState('');
  const [activeIndex, setActiveIndex] = useState(0);
  const cachedSearchIndex = getCachedSearchIndex(locale);
  const [loadedSearch, setLoadedSearch] = useState<{
    locale: 'zh' | 'en';
    index: Readonly<Record<string, string>>;
  } | null>(null);
  const searchIndex =
    cachedSearchIndex ?? (loadedSearch?.locale === locale ? loadedSearch.index : undefined);

  useEffect(() => {
    if (cachedSearchIndex) return;
    let cancelled = false;
    void loadSearchIndex(locale)
      .then((index) => {
        if (!cancelled) setLoadedSearch({ locale, index });
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [locale, cachedSearchIndex]);

  const results = useMemo<SearchEntry[]>(() => {
    const q = query.trim().toLowerCase();
    const posts = getPostsForLocale(locale);
    const keywords = getKeywordsForLocale(locale);

    const matchedPosts: SearchEntry[] = posts
      .filter((post) => {
        if (!q) return true;
        const indexed = searchIndex?.[post.slug];
        if (indexed) return indexed.includes(q);
        const fallbackHaystack =
          `${post.title} ${post.subtitle} ${post.summary} ${post.keywords.join(' ')} ${PILLAR_MAP[post.category].name}`.toLowerCase();
        return fallbackHaystack.includes(q);
      })
      .map((post) => ({
        kind: 'post',
        id: `post-${post.slug}`,
        title: post.title,
        meta: `${PILLAR_MAP[post.category].name} · ${post.keywords.slice(0, 3).join(' / ') || formatDisplayDate(post.date)}`,
        slug: post.slug,
      }));

    const matchedKeywords: SearchEntry[] = keywords
      .filter((kw) => (q ? kw.name.toLowerCase().includes(q) : false))
      .map((kw) => ({
        kind: 'keyword',
        id: `kw-${kw.name}`,
        title: isEn ? `Keyword: ${kw.name}` : `关键词：${kw.name}`,
        meta: isEn
          ? `${kw.count} related ${kw.count === 1 ? 'note' : 'notes'}`
          : `${kw.count} 篇相关笔记`,
        keyword: kw.name,
      }));

    const matchedPillars: SearchEntry[] = PILLARS.filter((p) =>
      q
        ? `${p.name} ${p.zhLabel} ${p.description} ${p.descriptionEn} ${p.layerCaption}`
            .toLowerCase()
            .includes(q)
        : true,
    ).map((p) => ({
      kind: 'pillar',
      id: `pillar-${p.id}`,
      title: isEn ? `Column: ${p.name}` : `专栏：${p.name}`,
      meta: getPillarSubLabel(p, locale),
      pillarId: p.id,
    }));

    return [...matchedPosts, ...matchedKeywords, ...matchedPillars];
  }, [query, locale, isEn, searchIndex]);

  useEffect(() => {
    const timer = window.setTimeout(() => inputRef.current?.focus(), 20);
    return () => window.clearTimeout(timer);
  }, []);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onClose();
        return;
      }
      if (e.key === 'ArrowDown') {
        e.preventDefault();
        setActiveIndex((prev) => (results.length > 0 ? (prev + 1) % results.length : 0));
        return;
      }
      if (e.key === 'ArrowUp') {
        e.preventDefault();
        setActiveIndex((prev) =>
          results.length > 0 ? (prev - 1 + results.length) % results.length : 0,
        );
        return;
      }
      if (e.key === 'Enter' && results[activeIndex]) {
        e.preventDefault();
        const entry = results[activeIndex];
        onClose();
        if (entry.kind === 'post') {
          onOpenPost(entry.slug);
        } else if (entry.kind === 'keyword') {
          onSelectKeyword(entry.keyword);
        } else {
          onOpenColumn(entry.pillarId);
        }
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [results, activeIndex, onClose, onOpenPost, onOpenColumn, onSelectKeyword]);

  if (!open) return null;

  return (
    <div
      className="palette-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label={isEn ? 'Quick site search' : '站内快速检索'}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="palette-dialog">
        <div className="palette-input-row">
          <Search size={17} strokeWidth={1.75} aria-hidden="true" />
          <input
            ref={inputRef}
            type="text"
            className="palette-input"
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setActiveIndex(0);
            }}
            placeholder={
              isEn
                ? 'Search titles, keywords (e.g. MoE / GRPO / MLA), or columns...'
                : '搜索文章标题、关键词（如 MoE / GRPO / MLA）或专栏...'
            }
            aria-label={isEn ? 'Search notes' : '搜索笔记'}
          />
          <span className="cmd-kbd">ESC</span>
        </div>

        <div className="palette-results" role="listbox">
          {results.length === 0 ? (
            <div className="palette-empty">
              {isEn
                ? `No notes, keywords, or columns matching "${query}"`
                : `未找到匹配「${query}」的笔记、关键词或专栏`}
            </div>
          ) : (
            results.map((item, idx) => (
              <button
                key={item.id}
                type="button"
                role="option"
                aria-selected={idx === activeIndex}
                className={`palette-item${idx === activeIndex ? ' is-selected' : ''}`}
                onMouseEnter={() => setActiveIndex(idx)}
                onClick={() => {
                  onClose();
                  if (item.kind === 'post') {
                    onOpenPost(item.slug);
                  } else if (item.kind === 'keyword') {
                    onSelectKeyword(item.keyword);
                  } else {
                    onOpenColumn(item.pillarId);
                  }
                }}
              >
                <span className="palette-item-main">
                  <span className="palette-item-title">{item.title}</span>
                  <span className="palette-item-meta tabular">{item.meta}</span>
                </span>
                <ArrowRight size={15} strokeWidth={1.75} className="row-arrow" aria-hidden="true" />
              </button>
            ))
          )}
        </div>

        <div className="palette-footer">
          <span>{isEn ? '↑↓ Navigate · Enter Open' : '↑↓ 选择 · Enter 打开'}</span>
          <span className="tabular">
            {isEn
              ? `${results.length} ${results.length === 1 ? 'result' : 'results'}`
              : `${results.length} 条结果`}
          </span>
        </div>
      </div>
    </div>
  );
}
