import { BRAND, PILLARS, type PillarId } from '../data/brand';
import { getPostsByCategory } from '../data/posts';

interface AboutViewProps {
  onOpenColumn: (pillarId: PillarId) => void;
}

export function AboutView({ onOpenColumn }: AboutViewProps) {
  return (
    <div className="container view-enter">
      <header className="page-header">
        <h1 className="page-title">关于</h1>
        <p className="page-lead">
          你好，我是 {BRAND.author}，一名长期从事大规模 AI 训练与推理系统工程的开发者。
        </p>
      </header>

      <div className="about-grid">
        <div className="about-prose">
          <p>
            这里是我平时用来整理技术笔记、复盘工程问题的地方。工作与学习中经常会遇到并行通信瓶颈、强化学习后训练异步调度、推理显存与算子优化等具体问题，当时查清楚了如果不记下来，过几个月换个场景很容易又忘记细节。
          </p>
          <p>
            把这些过程写成公开笔记，一方面是给自己留一份可随时翻查的工程备忘，另一方面也希望给正在折腾类似系统的同行提供一点参考。限于个人视野，文中的推导或实现难免有疏漏之处，如果有更好的思路或勘误，非常欢迎在 GitHub 上直接交流。
          </p>

          <h2 className="section-heading" style={{ marginTop: '16px' }}>
            平时记录的内容
          </h2>

          <div className="principles-list">
            {PILLARS.map((pillar) => {
              const count = getPostsByCategory(pillar.id).length;
              return (
                <button
                  key={pillar.id}
                  type="button"
                  className="principle-row about-pillar-link"
                  onClick={() => onOpenColumn(pillar.id)}
                >
                  <span className="principle-title">{pillar.shortName}</span>
                  <span className="principle-detail">
                    {pillar.description}
                    <span className="about-pillar-count tabular">（{count} 篇）</span>
                  </span>
                </button>
              );
            })}
          </div>
        </div>

        <aside className="about-aside" aria-label="联系方式与仓库">
          <div className="aside-panel">
            <h2 className="aside-panel-title">找到我</h2>
            <div className="aside-kv">
              <div className="aside-kv-row">
                <span className="aside-k">作者</span>
                <span className="aside-v">{BRAND.authorExtended}</span>
              </div>
              <div className="aside-kv-row">
                <span className="aside-k">GitHub</span>
                <a
                  className="aside-v inline-link"
                  href={BRAND.githubRepo}
                  target="_blank"
                  rel="noreferrer"
                >
                  {BRAND.githubHandle}/{BRAND.githubRepoName}
                </a>
              </div>
              <div className="aside-kv-row">
                <span className="aside-k">评论与讨论</span>
                <a
                  className="aside-v inline-link"
                  href={`${BRAND.githubRepo}/discussions`}
                  target="_blank"
                  rel="noreferrer"
                >
                  GitHub Discussions
                </a>
              </div>
              <div className="aside-kv-row">
                <span className="aside-k">交流与勘误</span>
                <a
                  className="aside-v inline-link"
                  href={`${BRAND.githubRepo}/issues`}
                  target="_blank"
                  rel="noreferrer"
                >
                  GitHub Issues
                </a>
              </div>
              <div className="aside-kv-row">
                <span className="aside-k">RSS 订阅</span>
                <a
                  className="aside-v inline-link"
                  href="/rss.xml"
                  target="_blank"
                  rel="noreferrer"
                >
                  rss.xml
                </a>
              </div>
            </div>
          </div>
        </aside>
      </div>
    </div>
  );
}
