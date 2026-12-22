import { Eye } from './Icons';
import { PILLAR_MAP } from '../data/brand';
import { getPostsForLocale, prefetchPost, type Post } from '../data/posts';
import {
  formatReadingMinutes,
  formatViewsTitle,
  getOriginalBadgeTitle,
  useLocale,
  type Locale,
} from '../lib/i18n';
import { useHoverTracker } from '../lib/useHoverTracker';
import { formatViewCount, useAllPostViews } from '../lib/views';

interface ArchiveViewProps {
  onOpenPost: (slug: string) => void;
}

function ArchiveYearGroup({
  year,
  posts,
  locale,
  viewsMap,
  onOpenPost,
}: {
  year: string;
  posts: Post[];
  locale: Locale;
  viewsMap: Record<string, number> | null;
  onOpenPost: (slug: string) => void;
}) {
  const isEn = locale === 'en';
  const originalTitle = getOriginalBadgeTitle(locale);
  const { indicatorRef, onItemEnter, onListLeave } = useHoverTracker();

  return (
    <section className="archive-year-group" aria-labelledby={`year-${year}`}>
      <h2 id={`year-${year}`} className="archive-year-label tabular">
        {year}
      </h2>
      <div className="archive-items" onPointerLeave={onListLeave}>
        <span ref={indicatorRef} className="hover-tracker-pill list-hover-pill" aria-hidden="true" />
        {posts.map((post) => (
          <button
            key={post.slug}
            type="button"
            className="archive-row"
            onPointerEnter={(e) => {
              prefetchPost(post.slug, locale);
              onItemEnter(e.currentTarget);
            }}
            onFocus={(e) => {
              prefetchPost(post.slug, locale);
              onItemEnter(e.currentTarget);
            }}
            onClick={() => onOpenPost(post.slug)}
          >
            <time className="article-row-date tabular" dateTime={post.date}>
              {post.date.slice(5).replace('-', '.')}
            </time>
            <span className="article-row-title">
              {post.title}
              {post.original && (
                <span className="badge-original" title={originalTitle}>
                  Original Method
                </span>
              )}
              {isEn && !post.hasEn && (
                <span className="badge-zh" title="Currently available in Chinese only">
                  ZH
                </span>
              )}
            </span>
            <span className="article-row-aside tabular">
              <span className="meta-pillar">{PILLAR_MAP[post.category].shortName}</span>
              {post.keywords[0] && <span>{post.keywords[0]}</span>}
              <span>{formatReadingMinutes(post.readingMinutes, locale, true)}</span>
              {viewsMap !== null && (
                <span
                  className="meta-views"
                  title={formatViewsTitle(viewsMap[post.slug] ?? 0, locale)}
                >
                  <Eye size={13} strokeWidth={1.85} aria-hidden="true" />
                  <span>{formatViewCount(viewsMap[post.slug] ?? 0)}</span>
                </span>
              )}
            </span>
          </button>
        ))}
      </div>
    </section>
  );
}

export function ArchiveView({ onOpenPost }: ArchiveViewProps) {
  const { locale } = useLocale();
  const isEn = locale === 'en';
  const viewsMap = useAllPostViews();
  const allPosts = getPostsForLocale(locale);
  const byYear = allPosts.reduce<Record<string, Post[]>>((acc, post) => {
    const year = post.date.slice(0, 4) || '2026';
    if (!acc[year]) acc[year] = [];
    acc[year].push(post);
    return acc;
  }, {});

  const years = Object.keys(byYear).sort((a, b) => (a < b ? 1 : -1));

  return (
    <div className="container view-enter">
      <header className="page-header">
        <h1 className="page-title">{isEn ? 'Archive' : '时间归档'}</h1>
      </header>

      <div>
        {years.map((year) => (
          <ArchiveYearGroup
            key={year}
            year={year}
            posts={byYear[year]}
            locale={locale}
            viewsMap={viewsMap}
            onOpenPost={onOpenPost}
          />
        ))}
      </div>
    </div>
  );
}
