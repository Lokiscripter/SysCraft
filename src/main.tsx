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

// After initial paint, warm up the Markdown/KaTeX chunk and non-blockingly load Noto Sans SC (400/500/600) so CJK headings get true Medium/SemiBold weights
const runWhenIdle = (cb: () => void) => {
  if (typeof window.requestIdleCallback === 'function') {
    window.requestIdleCallback(cb, { timeout: 1500 });
  } else {
    globalThis.setTimeout(cb, 500);
  }
};

runWhenIdle(() => {
  prefetchMarkdownEngine();

  if (!document.getElementById('syscraft-cjk-font')) {
    const link = document.createElement('link');
    link.id = 'syscraft-cjk-font';
    link.rel = 'stylesheet';
    link.href = 'https://fonts.loli.net/css2?family=Noto+Sans+SC:wght@400;500;600&display=swap';
    document.head.appendChild(link);
  }
});
