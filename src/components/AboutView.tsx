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
          你好，我是 {BRAND.author}，一名专注于大模型后训练（RL）与预训练系统的 AI 系统工程师，工作覆盖从 3B–7B 端侧模型到 1T+ MoE 架构。
        </p>
      </header>

      <div className="about-grid">
        <div className="about-prose">
          <p>
            平时主要围绕两条主线做系统与算法协同：一是后训练与分布式 RL 系统（同步 / 异步 RL 架构、训推分离与一致性、多轮 / Agentic RL、策略优化与蒸馏，以及长上下文与 vLLM / SGLang 推理接入）；二是大规模预训练系统（多维并行与 MoE 负载均衡、GPU / NPU 集群通信计算重叠、显存与 MFU 调优、分布式优化器及图编译）。
          </p>
          <p>
            这里是我平时整理技术笔记、复盘一线工程问题的地方。查清楚的底层细节如果不落成文档，过几个月换个场景很容易重新踩坑；公开出来既作个人备忘，也希望能给正在折腾类似系统的同行提供一点参考。文中推导或实现难免有疏漏，欢迎直接在文章评论区或 GitHub 上交流指正。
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
                <span className="aside-k">X</span>
                <a
                  className="aside-v inline-link"
                  href={BRAND.xUrl}
                  target="_blank"
                  rel="noreferrer"
                >
                  {BRAND.xHandle}
                </a>
              </div>
              <div className="aside-kv-row">
                <span className="aside-k">LinkedIn</span>
                <a
                  className="aside-v inline-link"
                  href={BRAND.linkedinUrl}
                  target="_blank"
                  rel="noreferrer"
                >
                  {BRAND.linkedinLabel}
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
