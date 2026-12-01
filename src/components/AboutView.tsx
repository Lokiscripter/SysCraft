import { BRAND, PRINCIPLES } from '../data/brand';

export function AboutView() {
  return (
    <div className="container view-enter">
      <header className="page-header">
        <h1 className="page-title">关于 {BRAND.siteTitle}</h1>
        <p className="page-lead">
          {BRAND.zhSlogan}面向长期经营的 AI 系统工程个人空间与开源知识库。
        </p>
      </header>

      <div className="about-grid">
        <div className="about-prose">
          <h2 className="section-heading">写作与开源原则</h2>
          <p>
            这里记录一线大规模训练、强化学习后训练基础设施与推理内核的工程沉淀。比起追逐短期框架 API，这里更关心硬件约束、数学直觉与真实集群中可复用的因果链。
          </p>

          <div className="principles-list">
            {PRINCIPLES.map((item) => (
              <div key={item.title} className="principle-row">
                <h3 className="principle-title">{item.title}</h3>
                <p className="principle-detail">{item.detail}</p>
              </div>
            ))}
          </div>

          <h2 className="section-heading" style={{ marginTop: '20px' }}>
            新增 Markdown 文章方式
          </h2>
          <p>
            仓库内的 <code>content/</code> 目录按四个核心栏目划分。后续撰写新笔记时，只需在对应子目录新增一个 <code>.md</code> 文件并填写 YAML Frontmatter（<code>title</code>、<code>date</code>、<code>category</code>、<code>summary</code>），构建与开发服务器会自动解析正文、KaTeX 数学公式、代码块高亮以及文章目录。
          </p>
        </div>

        <aside className="about-aside" aria-label="空间信息">
          <div className="aside-panel">
            <h2 className="aside-panel-title">品牌标识</h2>
            <div className="aside-kv">
              <div className="aside-kv-row">
                <span className="aside-k">空间名称</span>
                <span className="aside-v">{BRAND.zhName}</span>
              </div>
              <div className="aside-kv-row">
                <span className="aside-k">作者署名</span>
                <span className="aside-v">{BRAND.authorExtended}</span>
              </div>
              <div className="aside-kv-row">
                <span className="aside-k">英文副标</span>
                <span className="aside-v">{BRAND.repoName}</span>
              </div>
              <div className="aside-kv-row">
                <span className="aside-k">开源仓库</span>
                <a
                  className="aside-v inline-link"
                  href={BRAND.githubRepo}
                  target="_blank"
                  rel="noreferrer"
                >
                  {BRAND.githubHandle}/{BRAND.repoName}
                </a>
              </div>
            </div>
          </div>

          <div className="aside-panel">
            <h2 className="aside-panel-title">内容渲染能力</h2>
            <div className="aside-kv">
              <div className="aside-kv-row">
                <span className="aside-k">内容源</span>
                <span className="aside-v">本地 Markdown 文件</span>
              </div>
              <div className="aside-kv-row">
                <span className="aside-k">公式排版</span>
                <span className="aside-v">KaTeX 行内与块级公式</span>
              </div>
              <div className="aside-kv-row">
                <span className="aside-k">代码高亮</span>
                <span className="aside-v">Python / CUDA / Bash / YAML</span>
              </div>
              <div className="aside-kv-row">
                <span className="aside-k">快速检索</span>
                <span className="aside-v">全局 ⌘K 命令面板</span>
              </div>
            </div>
          </div>
        </aside>
      </div>
    </div>
  );
}
