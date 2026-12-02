import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import './styles/fonts.css';
import './styles/tokens.css';
import './styles/base.css';
import './styles/layout.css';
import './styles/reader.css';
import './styles/motion.css';
import App from './App';
import { prefetchMarkdownEngine } from './data/posts';

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);

// After initial paint, warm up the Markdown/KaTeX chunk and non-blockingly enhance CJK font if Source Han Sans isn't installed locally
const runWhenIdle = (cb: () => void) => {
  if (typeof window.requestIdleCallback === 'function') {
    window.requestIdleCallback(cb, { timeout: 1500 });
  } else {
    globalThis.setTimeout(cb, 500);
  }
};

runWhenIdle(() => {
  prefetchMarkdownEngine();

  try {
    const hasLocalSourceHan =
      document.fonts.check('16px "Source Han Sans SC"') ||
      document.fonts.check('16px "Source Han Sans CN"') ||
      document.fonts.check('16px "Noto Sans CJK SC"');

    if (!hasLocalSourceHan && !document.getElementById('syscraft-cjk-font')) {
      const link = document.createElement('link');
      link.id = 'syscraft-cjk-font';
      link.rel = 'stylesheet';
      link.href = 'https://fonts.loli.net/css2?family=Noto+Sans+SC:wght@400;600&display=swap';
      document.head.appendChild(link);
    }
  } catch {
    // Keep clean system CJK fallback silently if offline
  }
});
