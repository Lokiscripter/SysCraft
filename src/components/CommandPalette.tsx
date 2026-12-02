import { useEffect, useMemo, useRef, useState } from 'react';
import { ArrowRight, Search } from 'lucide-react';
import { PILLARS, PILLAR_MAP, type PillarId } from '../data/brand';
import { ALL_KEYWORDS, ALL_POSTS, formatDisplayDate } from '../data/posts';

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
  const inputRef = useRef<HTMLInputElement>(null);
  const [query, setQuery] = useState('');
  const [activeIndex, setActiveIndex] = useState(0);

  const results = useMemo<SearchEntry[]>(() => {
    const q = query.trim().toLowerCase();

    const matchedPosts: SearchEntry[] = ALL_POSTS.filter((post) =>
      q ? post.searchText.includes(q) : true,
    ).map((post) => ({
      kind: 'post',
      id: `post-${post.slug}`,
      title: post.title,
      meta: `${PILLAR_MAP[post.category].name} · ${post.keywords.slice(0, 3).join(' / ') || formatDisplayDate(post.date)}`,
      slug: post.slug,
    }));

    const matchedKeywords: SearchEntry[] = ALL_KEYWORDS.filter((kw) =>
      q ? kw.name.toLowerCase().includes(q) : false,
    ).map((kw) => ({
      kind: 'keyword',
      id: `kw-${kw.name}`,
      title: `关键词：${kw.name}`,
      meta: `${kw.count} 篇相关笔记`,
      keyword: kw.name,
    }));

    const matchedPillars: SearchEntry[] = PILLARS.filter((p) =>
      q
        ? `${p.name} ${p.zhLabel} ${p.description} ${p.layerCaption}`.toLowerCase().includes(q)
        : true,
    ).map((p) => ({
      kind: 'pillar',
      id: `pillar-${p.id}`,
      title: `专栏：${p.name}`,
      meta: p.zhLabel,
      pillarId: p.id,
    }));

    return [...matchedPosts, ...matchedKeywords, ...matchedPillars];
  }, [query]);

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
      aria-label="站内快速检索"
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
            placeholder="搜索文章标题、关键词（如 MoE / GRPO / MLA）或专栏..."
            aria-label="搜索笔记"
          />
          <span className="cmd-kbd">ESC</span>
        </div>

        <div className="palette-results" role="listbox">
          {results.length === 0 ? (
            <div className="palette-empty">未找到匹配「{query}」的笔记、关键词或专栏</div>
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
          <span>↑↓ 选择 · Enter 打开</span>
          <span className="tabular">{results.length} 条结果</span>
        </div>
      </div>
    </div>
  );
}
