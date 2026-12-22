/// <reference types="vite/client" />

declare module 'virtual:syscrafts-manifest/zh' {
  export type Locale = 'zh' | 'en';

  export interface PostManifestRecord {
    slug: string;
    filePath: string;
    title: string;
    subtitle: string;
    date: string;
    updated: string;
    category: import('./data/brand').PillarId;
    keywords: string[];
    summary: string;
    featured: boolean;
    original: boolean;
    originalNote: string;
    draft: boolean;
    readingMinutes: number;
    wordCount: number;
    locale: Locale;
    hasEn: boolean;
    sourceUpdated?: string;
    enOutdated?: boolean;
  }

  export const ALL_POST_RECORDS: readonly PostManifestRecord[];
  export const POST_LOADERS: Readonly<
    Record<string, () => Promise<import('./lib/markdown').RenderedMarkdown>>
  >;
}

declare module 'virtual:syscrafts-manifest/en' {
  import type { PostManifestRecord } from 'virtual:syscrafts-manifest/zh';

  export const ALL_POST_RECORDS: readonly PostManifestRecord[];
  export const POST_LOADERS: Readonly<
    Record<string, () => Promise<import('./lib/markdown').RenderedMarkdown>>
  >;
}

declare module 'virtual:syscrafts-search/zh' {
  export const POST_SEARCH_INDEX: Readonly<Record<string, string>>;
}

declare module 'virtual:syscrafts-search/en' {
  export const POST_SEARCH_INDEX: Readonly<Record<string, string>>;
}
