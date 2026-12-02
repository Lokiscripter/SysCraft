import { DIATAXIS_MAP, PILLAR_MAP } from '../data/brand';
import { ALL_POSTS, type Post } from '../data/posts';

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
        <p className="page-lead">
          共收录 {ALL_POSTS.length} 篇 Markdown 工程笔记，按发布日期倒序排列，随时可回顾与修订。
        </p>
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
                  onClick={() => onOpenPost(post.slug)}
                >
                  <time className="article-row-date tabular" dateTime={post.date}>
                    {post.date.slice(5).replace('-', '.')}
                  </time>
                  <span className="article-row-title">{post.title}</span>
                  <span className="article-row-aside tabular">
                    <span className="meta-pillar">{PILLAR_MAP[post.category].shortName}</span>
                    <span>{DIATAXIS_MAP[post.docType].label}</span>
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
