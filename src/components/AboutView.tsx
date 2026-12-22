import { BRAND } from '../data/brand';
import { useLocale } from '../lib/i18n';
import { CoastalDrive } from './Icons';

export function AboutView() {
  const { locale } = useLocale();
  const isEn = locale === 'en';

  return (
    <div className="container view-enter">
      <header className="page-header about-header">
        <h1 className="page-title">{isEn ? 'About' : '关于'}</h1>
        <p className="page-lead">
          {isEn
            ? `Hi, I'm ${BRAND.author}, an AI systems engineer focused on LLM post-training (RL) and large-scale pre-training systems, working across models from 3B–7B on-device models to 1T+ MoE architectures.`
            : `你好，我是 ${BRAND.author}，一名专注于大模型后训练（RL）与预训练系统的 AI 系统工程师，工作覆盖从 3B–7B 端侧模型到 1T+ MoE 架构。`}
        </p>
        <CoastalDrive className="about-scenery" aria-hidden="true" />
      </header>

      <div className="about-grid">
        <div className="about-prose">
          {isEn ? (
            <>
              <p>
                My work centers on algorithm-system co-design along two tracks: post-training and
                distributed RL systems (synchronous/asynchronous RL architectures, train-infer
                disaggregation and numerical consistency, multi-turn/agentic RL, policy optimization
                and distillation, and long-context integration with vLLM/SGLang), and large-scale
                pre-training systems (multi-dimensional parallelism and MoE load balancing, GPU/NPU
                communication-compute overlap, memory and MFU optimization, distributed optimizers,
                and graph compilation).
              </p>
              <p>
                This site is where I organize engineering notes and write up production issues.
                Low-level details are easy to forget if you do not write them down—a few months
                later in a different setup, you end up hitting the same pitfalls again. Sharing them
                here serves as a personal reference and, hopefully, a useful resource for engineers
                building similar systems. If you spot errors in any derivation or implementation,
                feel free to leave a comment or open an issue on GitHub.
              </p>

              <h2 className="section-heading" style={{ marginTop: '16px' }}>
                More about me
              </h2>
              <ul className="about-list">
                <li>Most people call me Xiaoming.</li>
                <li>
                  ISFJ (Scorpio, water sign)—pretty empathetic, and generally hoping for a peaceful
                  world where people treat each other with sincerity and kindness.
                </li>
                <li>
                  Enjoy reading, listening to podcasts while driving, photography, video games,
                  tinkering with new things, and exploring new places.
                </li>
                <li>Originally studied Electrical Engineering, working on stereo vision.</li>
                <li>
                  Had a winding career path—telecom software, serverless infrastructure, and
                  eventually stumbled into AI systems.
                </li>
                <li>
                  Dabbled in Web3 and wrote smart contracts; co-created an open-source{' '}
                  <a
                    className="inline-link"
                    href="https://github.com/AmazingAng/WTF-Solidity"
                    target="_blank"
                    rel="noreferrer"
                    aria-label="tutorial (WTF-Solidity on GitHub)"
                  >
                    tutorial
                  </a>{' '}
                  with friends at{' '}
                  <a
                    className="inline-link"
                    href="https://www.wtf.academy/"
                    target="_blank"
                    rel="noreferrer"
                  >
                    WTF-Academy
                  </a>
                  , and contributed to a published book.
                </li>
                <li>
                  Because of that Web3 stint, I received a{' '}
                  <a
                    className="inline-link"
                    href="https://www.starknet.io/"
                    target="_blank"
                    rel="noreferrer"
                  >
                    Starknet
                  </a>{' '}
                  airdrop—sold half, and the remaining half is now worth roughly one month of a{' '}
                  <span>ChatGPT Pro 5x</span> subscription; still the only money I have ever made
                  from open source.
                </li>
                <li>
                  Born in Fujian and split my childhood and early adulthood evenly between Fujian
                  and Guangdong, so I can understand and speak a bit of non-standard Cantonese and
                  Teochew.
                </li>
                <li>
                  I have written plenty of notes over the years, though most of them have been lost—hoping
                  to stick with this one.
                </li>
              </ul>
            </>
          ) : (
            <>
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
            </>
          )}
        </div>

        <aside
          className="about-aside"
          aria-label={isEn ? 'Contact links and repository' : '联系方式与仓库'}
        >
          <div className="aside-panel">
            <h2 className="aside-panel-title">{isEn ? 'Find me' : '找到我'}</h2>
            <div className="aside-kv">
              <div className="aside-kv-row">
                <span className="aside-k">{isEn ? 'Author' : '作者'}</span>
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
                <span className="aside-k">{isEn ? 'Discussions' : '评论与讨论'}</span>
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
                <span className="aside-k">{isEn ? 'Feedback & Errata' : '交流与勘误'}</span>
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
                <span className="aside-k">{isEn ? 'RSS Feed' : 'RSS 订阅'}</span>
                <a
                  className="aside-v inline-link"
                  href={isEn ? '/rss-en.xml' : '/rss.xml'}
                  target="_blank"
                  rel="noreferrer"
                >
                  {isEn ? 'rss-en.xml' : 'rss.xml'}
                </a>
              </div>
            </div>
          </div>
        </aside>
      </div>
    </div>
  );
}
