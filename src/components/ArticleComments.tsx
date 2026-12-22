import { useEffect, useRef } from 'react';
import { BRAND, GISCUS_CONFIG } from '../data/brand';
import { useLocale } from '../lib/i18n';

const GISCUS_ORIGIN = 'https://giscus.app';

interface ArticleCommentsProps {
  slug: string;
  onHeightChange?: () => void;
}

const GISCUS_THEME_VERSION = '1';

function getGiscusTheme(): string {
  const isDark =
    typeof document !== 'undefined' &&
    document.documentElement.getAttribute('data-theme') === 'dark';
  const file = isDark ? 'dark.css' : 'light.css';
  return `${BRAND.siteUrl}/giscus/${file}?v=${GISCUS_THEME_VERSION}`;
}

function getGiscusLang(): string {
  return typeof document !== 'undefined' &&
    document.documentElement.getAttribute('data-lang') === 'en'
    ? 'en'
    : 'zh-CN';
}

function isFilePreview(): boolean {
  return typeof window !== 'undefined' && window.location.protocol === 'file:';
}

export function ArticleComments({ slug, onHeightChange }: ArticleCommentsProps) {
  const { locale } = useLocale();
  const isEn = locale === 'en';
  const hostRef = useRef<HTMLDivElement>(null);
  const onHeightChangeRef = useRef(onHeightChange);
  useEffect(() => {
    onHeightChangeRef.current = onHeightChange;
  }, [onHeightChange]);

  const offlinePreview = isFilePreview();

  useEffect(() => {
    if (offlinePreview) return;
    const host = hostRef.current;
    if (!host) return;

    // Keep Discussions unified per canonical article slug across both ZH and EN routes
    const canonicalBacklink = `${BRAND.siteUrl}/post/${slug}`;
    let backlinkMeta = document.querySelector<HTMLMetaElement>('meta[name="giscus:backlink"]');
    const createdBacklinkMeta = !backlinkMeta;
    if (!backlinkMeta) {
      backlinkMeta = document.createElement('meta');
      backlinkMeta.name = 'giscus:backlink';
      document.head.appendChild(backlinkMeta);
    }
    backlinkMeta.content = canonicalBacklink;

    host.innerHTML = '';

    const script = document.createElement('script');
    script.src = `${GISCUS_ORIGIN}/client.js`;
    script.async = true;
    script.crossOrigin = 'anonymous';
    script.setAttribute('data-repo', GISCUS_CONFIG.repo);
    script.setAttribute('data-repo-id', GISCUS_CONFIG.repoId);
    script.setAttribute('data-category', GISCUS_CONFIG.category);
    script.setAttribute('data-category-id', GISCUS_CONFIG.categoryId);
    script.setAttribute('data-mapping', 'specific');
    script.setAttribute('data-term', slug);
    script.setAttribute('data-strict', '1');
    script.setAttribute('data-reactions-enabled', '1');
    script.setAttribute('data-emit-metadata', '0');
    script.setAttribute('data-input-position', 'top');
    script.setAttribute('data-theme', getGiscusTheme());
    script.setAttribute('data-lang', getGiscusLang());
    script.setAttribute('data-loading', 'lazy');
    host.appendChild(script);

    const postConfigToIframe = () => {
      const iframe = host.querySelector<HTMLIFrameElement>('iframe.giscus-frame');
      iframe?.contentWindow?.postMessage(
        {
          giscus: {
            setConfig: {
              theme: getGiscusTheme(),
              lang: getGiscusLang(),
            },
          },
        },
        GISCUS_ORIGIN,
      );
    };

    const rootObserver = new MutationObserver(() => {
      postConfigToIframe();
    });
    rootObserver.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ['data-theme', 'data-lang'],
    });

    // Re-sync theme and language once when the lazy iframe first boots
    let syncedInitialConfig = false;
    const onMessage = (event: MessageEvent) => {
      if (event.origin !== GISCUS_ORIGIN) return;
      const payload = event.data as { giscus?: Record<string, unknown> } | null;
      if (!payload || typeof payload !== 'object' || !payload.giscus) return;

      if (!syncedInitialConfig) {
        syncedInitialConfig = true;
        postConfigToIframe();
      }
      if ('resizeHeight' in payload.giscus) {
        onHeightChangeRef.current?.();
      }
    };
    window.addEventListener('message', onMessage);

    return () => {
      rootObserver.disconnect();
      window.removeEventListener('message', onMessage);
      host.innerHTML = '';
      if (createdBacklinkMeta && backlinkMeta?.parentNode) {
        backlinkMeta.parentNode.removeChild(backlinkMeta);
      }
    };
  }, [slug, offlinePreview]);

  return (
    <section
      className="reader-comments"
      aria-label={isEn ? 'Comments and reactions' : '评论与表态'}
    >
      <div className="reader-comments-head">
        <div className="reader-comments-heading-group">
          <h2 className="reader-comments-title">
            {isEn ? 'Comments & Reactions' : '评论与表态'}
          </h2>
          <p className="reader-comments-desc">
            {isEn
              ? 'Powered by GitHub Discussions. Supports Markdown, code blocks, and LaTeX.'
              : '基于 GitHub Discussions，支持 Markdown、代码块与公式。'}
          </p>
        </div>
        <a
          className="inline-link reader-comments-link"
          href={GISCUS_CONFIG.discussionsUrl}
          target="_blank"
          rel="noreferrer"
        >
          {isEn ? 'View on GitHub' : '在 GitHub 查看讨论'}
        </a>
      </div>

      {offlinePreview ? (
        <p className="reader-comments-fallback">
          {isEn ? (
            <>
              External comment scripts are disabled in offline single-file preview mode. Visit the
              live site or{' '}
              <a
                className="inline-link"
                href={GISCUS_CONFIG.discussionsUrl}
                target="_blank"
                rel="noreferrer"
              >
                GitHub Discussions
              </a>{' '}
              to join the conversation.
            </>
          ) : (
            <>
              离线单文件预览模式不加载外部评论脚本，请访问线上站点或前往{' '}
              <a
                className="inline-link"
                href={GISCUS_CONFIG.discussionsUrl}
                target="_blank"
                rel="noreferrer"
              >
                GitHub Discussions
              </a>{' '}
              参与讨论。
            </>
          )}
        </p>
      ) : (
        <div ref={hostRef} className="reader-comments-host" />
      )}
    </section>
  );
}
