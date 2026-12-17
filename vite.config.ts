import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { viteSingleFile } from 'vite-plugin-singlefile';
import { syscraftsFeedsPlugin } from './scripts/vite-plugin-feeds.ts';

const isSingleFile = process.env.VITE_SINGLEFILE === '1';
const siteUrl = process.env.SITE_URL || 'https://syscrafts.dev';

export default defineConfig({
  plugins: [
    react(),
    ...(isSingleFile ? [viteSingleFile()] : [syscraftsFeedsPlugin({ siteUrl })]),
  ],
  base: isSingleFile ? './' : '/',
  server: {
    host: '0.0.0.0',
    port: 5173,
  },
});
