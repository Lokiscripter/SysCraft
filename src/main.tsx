import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import './styles/fonts.css';
import './styles/tokens.css';
import './styles/base.css';
import './styles/layout.css';
import './styles/reader.css';
import './styles/motion.css';
import App from './App';

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);

// After window.load finishes and main thread is idle, load the single variable Noto Sans SC (400..600) stylesheet non-blockingly
const schedulePostLoad = (cb: () => void) => {
  const defer = () => {
    if (typeof window.requestIdleCallback === 'function') {
      window.requestIdleCallback(cb, { timeout: 2500 });
    } else {
      globalThis.setTimeout(cb, 300);
    }
  };
  if (document.readyState === 'complete') {
    defer();
  } else {
    window.addEventListener('load', defer, { once: true });
  }
};

schedulePostLoad(() => {
  if (!document.getElementById('syscraft-cjk-font')) {
    const link = document.createElement('link');
    link.id = 'syscraft-cjk-font';
    link.rel = 'stylesheet';
    link.media = 'print';
    link.href = 'https://fonts.loli.net/css2?family=Noto+Sans+SC:wght@400..600&display=swap';
    link.onload = () => {
      link.media = 'all';
    };
    document.head.appendChild(link);
  }
});
