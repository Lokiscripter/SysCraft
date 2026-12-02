import { BRAND } from '../data/brand';
import type { NavTab } from './Header';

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
            {BRAND.siteTitle} · {BRAND.zhName}
          </span>
          <span className="footer-note">{BRAND.footerNote}</span>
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
          <a href={BRAND.githubRepo} target="_blank" rel="noreferrer">
            GitHub
          </a>
        </div>
      </div>
    </footer>
  );
}
