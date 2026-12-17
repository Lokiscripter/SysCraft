// Cloudflare Workers Static Assets configuration for `cf` CLI (`npx cf deploy ./dist`).
// Exported as a plain object so zero extra local npm dependencies are required.
export default {
  worker: {
    name: 'syscrafts',
    compatibilityDate: '2026-12-17',
    assets: {
      notFoundHandling: 'single-page-application',
    },
    domains: ['syscrafts.dev'],
    previewUrls: true,
    observability: {
      enabled: true,
      logs: { enabled: true },
      traces: { enabled: true },
    },
  },
} as const;
