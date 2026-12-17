/// <reference types="vite/client" />

declare module 'virtual:syscrafts-manifest' {
  import type { PillarId } from './data/brand';
  import type { RenderedMarkdown } from './lib/markdown';

  export interface PostManifestRecord {
    slug: string;
    filePath: string;
    title: string;
    subtitle: string;
    date: string;
    updated: string;
    category: PillarId;
    keywords: string[];
    summary: string;
    featured: boolean;
    original: boolean;
    originalNote: string;
    draft: boolean;
    readingMinutes: number;
    wordCount: number;
    searchText: string;
  }

  export const ALL_POST_RECORDS: readonly PostManifestRecord[];
  export const POST_LOADERS: Readonly<Record<string, () => Promise<RenderedMarkdown>>>;
}
