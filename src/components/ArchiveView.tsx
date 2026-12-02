import { PILLAR_MAP } from '../data/brand';
import { ALL_POSTS, prefetchMarkdownEngine, type Post } from '../data/posts';

interface ArchiveViewProps {
  onOpenPost: (slug: string) => void;
}

export function ArchiveView({ onOpenPost }: ArchiveViewProps) {
  const byYear = ALL_POSTS.reduce<Record<string, Post[]>>((acc, post) => {
    const year = post.date.slice(0, 4) || '2026';
    if (!acc[year]) acc[year] = [];
    acc[year].push(post);
    return acc;
  }, {});

  const years = Object.keys(byYear).sort((a, b) => (a < b ? 1 : -1));

  return (
    <div className="container view-enter">
      <header className="page-header">
        <h1 className="page-title">时间归档</h1>
      </header>

      <div>
        {years.map((year) => (
          <section key={year} className="archive-year-group" aria-labelledby={`year-${year}`}>
            <h2 id={`year-${year}`} className="archive-year-label tabular">
              {year}
            </h2>
            <div className="archive-items">
              {byYear[year].map((post) => (
                <button
                  key={post.slug}
                  type="button"
                  className="archive-row"
                  onPointerEnter={prefetchMarkdownEngine}
                  onFocus={prefetchMarkdownEngine}
                  onClick={() => onOpenPost(post.slug)}
                >
                  <time className="article-row-date tabular" dateTime={post.date}>
                    {post.date.slice(5).replace('-', '.')}
                  </time>
                  <span className="article-row-title">{post.title}</span>
                  <span className="article-row-aside tabular">
                    <span className="meta-pillar">{PILLAR_MAP[post.category].shortName}</span>
                    {post.keywords[0] && <span>{post.keywords[0]}</span>}
                    <span>{post.readingMinutes} min</span>
                  </span>
                </button>
              ))}
            </div>
          </section>
        ))}
      </div>
    </div>
  );
}
