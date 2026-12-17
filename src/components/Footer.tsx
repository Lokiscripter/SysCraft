import { BRAND } from '../data/brand';
import type { NavTab } from './Header';
import { Rss } from './Icons';

interface FooterProps {
  onNavigate: (tab: NavTab) => void;
  wide?: boolean;
}

export function Footer({ onNavigate, wide = false }: FooterProps) {
  return (
    <footer className="site-footer">
      <div className={`${wide ? 'container-wide' : 'container'} footer-inner`}>
        <div className="footer-brand">
          <span className="footer-title">
            {BRAND.repoName} · {BRAND.zhName}
          </span>
        </div>

        <div className="footer-links">
          <button type="button" onClick={() => onNavigate('home')}>
            首页
          </button>
          <button type="button" onClick={() => onNavigate('columns')}>
            专栏
          </button>
          <button type="button" onClick={() => onNavigate('archive')}>
            归档
          </button>
          <button type="button" onClick={() => onNavigate('about')}>
            关于
          </button>
          <a
            href="/rss.xml"
            target="_blank"
            rel="noreferrer"
            className="footer-rss-link"
            aria-label="订阅 RSS Feed"
            title="订阅 RSS Feed"
          >
            <Rss size={13} strokeWidth={1.9} aria-hidden="true" />
            <span>RSS</span>
          </a>
          <a href={BRAND.githubRepo} target="_blank" rel="noreferrer">
            GitHub
          </a>
        </div>
      </div>
    </footer>
  );
}
