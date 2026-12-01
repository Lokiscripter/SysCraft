import { useEffect } from 'react';
import { PILLARS, type PillarId } from '../data/brand';
import { formatDisplayDate, getPostsByCategory } from '../data/posts';

interface ColumnsViewProps {
  focusPillar: PillarId | null;
  onOpenPost: (slug: string) => void;
}

export function ColumnsView({ focusPillar, onOpenPost }: ColumnsViewProps) {
  useEffect(() => {
    if (!focusPillar) return;
    const el = document.getElementById(`column-${focusPillar}`);
    if (el) {
      el.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  }, [focusPillar]);

  return (
    <div className="container view-enter">
      <header className="page-header">
        <h1 className="page-title">系统专栏</h1>
        <p className="page-lead">
          按预训练并行、强化学习后训练、推理引擎与算子优化以及日常排查笔记四个板块归档，方便按主题翻阅。
        </p>
      </header>

      <div className="column-detail-list">
        {PILLARS.map((pillar) => {
          const posts = getPostsByCategory(pillar.id);

          return (
            <section
              key={pillar.id}
              id={`column-${pillar.id}`}
              className="column-detail-block"
              aria-labelledby={`col-title-${pillar.id}`}
            >
              <div className="column-detail-meta">
                <h2 id={`col-title-${pillar.id}`} className="section-heading">
                  {pillar.name}
                </h2>
                <span className="column-detail-zh">{pillar.zhLabel}</span>
                <p className="column-detail-desc">{pillar.description}</p>
                <ul className="column-topic-list">
                  {pillar.topics.map((topic) => (
                    <li key={topic}>{topic}</li>
                  ))}
                </ul>
              </div>

              <div className="column-posts">
                {posts.map((post) => (
                  <button
                    key={post.slug}
                    type="button"
                    className="compact-post-item"
                    onClick={() => onOpenPost(post.slug)}
                  >
                    <div className="meta-line tabular">
                      <time dateTime={post.date}>{formatDisplayDate(post.date)}</time>
                      <span className="meta-sep" aria-hidden="true">·</span>
                      <span>约 {post.readingMinutes} 分钟</span>
                    </div>
                    <span className="article-row-title">{post.title}</span>
                    <span className="article-row-summary">{post.summary}</span>
                  </button>
                ))}
              </div>
            </section>
          );
        })}
      </div>
    </div>
  );
}
