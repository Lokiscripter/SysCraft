import { BRAND } from '../data/brand';
import { CoastalDrive } from './Icons';

export function AboutView() {
  return (
    <div className="container view-enter">
      <header className="page-header about-header">
        <h1 className="page-title">关于</h1>
        <p className="page-lead">
          你好，我是 {BRAND.author}，一名专注于大模型后训练（RL）与预训练系统的 AI 系统工程师，工作覆盖从 3B–7B 端侧模型到 1T+ MoE 架构。
        </p>
        <CoastalDrive className="about-scenery" aria-hidden="true" />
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
            关于我
          </h2>
          <ul className="about-list">
            <li>大家一般叫我小明</li>
            <li>ISFJ，小护士，天蝎水象，比较容易共情，希望世界和平，人与人真诚善良和谐</li>
            <li>喜欢看书、开车听播客、摄影、电子游戏、研究新事物、去新的地方逛逛</li>
            <li>原来学的是EE，做stereo vision</li>
            <li>接触过的工作内容很杂，做过运营商软件、Serverless，后来误打误撞蹭上了AI</li>
            <li>
              玩过Web3，写过智能合约，还和朋友们一起做了个
              <a
                className="inline-link"
                href="https://github.com/AmazingAng/WTF-Solidity"
                target="_blank"
                rel="noreferrer"
                aria-label="教程（GitHub 上的 WTF-Solidity）"
              >
                教程
              </a>
              ：
              <a className="inline-link" href="https://www.wtf.academy/" target="_blank" rel="noreferrer">
                WTF-Academy
              </a>
              ，参与出过一本书
            </li>
            <li>
              因为上面Web3的经历，
              <span>
                被
                <a className="inline-link" href="https://www.starknet.io/" target="_blank" rel="noreferrer">
                  Starknet
                </a>
                分配过airdrop
              </span>
              ，卖了一半，另一半现在值一个月的<wbr />
              <span>chatgpt pro 5x</span>订阅费，这是做开源唯一挣到的一笔钱
            </li>
            <li>出生在福建，从小到成年，一半时间在福建，一半在广东，因此会听和说一点<wbr />不标准粤语和潮汕话</li>
            <li>有很多文字记录，但大部分都找不到了，希望这次能坚持</li>
          </ul>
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
