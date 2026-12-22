import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import './styles/fonts.css';
import './styles/tokens.css';
import './styles/base.css';
import './styles/layout.css';
import './styles/motion.css';
import { ensureLocaleManifest, prefetchPost } from './data/posts';
import { applyDocumentLocale, loadCjkFont } from './lib/i18n';
import { resolveInitialRoute } from './lib/router';
import App from './App';

const initial = resolveInitialRoute();
applyDocumentLocale(initial.locale);

if (initial.route.view === 'post') {
  prefetchPost(initial.route.slug, initial.locale);
}

async function boot() {
  try {
    await ensureLocaleManifest(initial.locale);
  } catch {
    // Allow app shell to render gracefully even if manifest prefetch hits an error
  }

  createRoot(document.getElementById('root')!).render(
    <StrictMode>
      <App initialRoute={initial.route} initialLocale={initial.locale} />
    </StrictMode>,
  );

  // Only load Noto Sans SC when landing in Chinese; English sessions render in self-hosted Inter
  if (initial.locale === 'zh') {
    loadCjkFont(false);
  }
}

void boot();
