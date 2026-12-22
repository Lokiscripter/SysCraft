import { BRAND } from '../data/brand';
import { getNavLabel, useLocale } from '../lib/i18n';
import type { NavTab } from './Header';
import { Rss } from './Icons';

interface FooterProps {
  onNavigate: (tab: NavTab) => void;
  wide?: boolean;
}

export function Footer({ onNavigate, wide = false }: FooterProps) {
  const { locale } = useLocale();
  const isEn = locale === 'en';
  const rssHref = isEn ? '/rss-en.xml' : '/rss.xml';
  const rssLabel = isEn ? 'Subscribe to English RSS feed' : '订阅 RSS Feed';

  return (
    <footer className="site-footer">
      <div className={`${wide ? 'container-wide' : 'container'} footer-inner`}>
        <div className="footer-brand">
          <span className="footer-title">
            {BRAND.repoName} · {isEn ? BRAND.enName : BRAND.zhName}
          </span>
        </div>

        <div className="footer-links">
          <button type="button" onClick={() => onNavigate('home')}>
            {getNavLabel('home', locale)}
          </button>
          <button type="button" onClick={() => onNavigate('columns')}>
            {getNavLabel('columns', locale)}
          </button>
          <button type="button" onClick={() => onNavigate('archive')}>
            {getNavLabel('archive', locale)}
          </button>
          <button type="button" onClick={() => onNavigate('about')}>
            {getNavLabel('about', locale)}
          </button>
          <a
            href={rssHref}
            target="_blank"
            rel="noreferrer"
            className="footer-rss-link"
            aria-label={rssLabel}
            title={rssLabel}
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
