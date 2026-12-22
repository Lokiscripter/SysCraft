import fs from 'node:fs';
import path from 'node:path';

export type Locale = 'zh' | 'en';

export interface FrontmatterResult {
  data: Record<string, string | boolean | string[]>;
  body: string;
}

export interface PillarMeta {
  name: string;
  zhLabel: string;
  enLabel: string;
}

export const PILLAR_META: Record<string, PillarMeta> = {
  'model-architecture': {
    name: 'Model Architecture',
    zhLabel: '模型结构与架构演进',
    enLabel: 'Attention MoE Residuals Normalization Activation',
  },
  'pre-training': {
    name: 'Pre-Training',
    zhLabel: '大规模预训练系统',
    enLabel: 'Distributed Training 3D Parallelism All-to-All MFU',
  },
  'post-training': {
    name: 'Post-Training',
    zhLabel: 'SFT、RL 与策略蒸馏系统',
    enLabel: 'SFT RL PPO GRPO DAPO Distillation Agentic RL',
  },
  inference: {
    name: 'Inference',
    zhLabel: '大模型推理引擎与服务调度',
    enLabel: 'Inference Engine KV Cache Prefix Caching Speculative Decoding',
  },
  'hardware-kernel': {
    name: 'Hardware & Kernel',
    zhLabel: '底层硬件架构与高性能算子',
    enLabel: 'GPU NPU Microarchitecture FlashAttention Triton CUDA Roofline',
  },
  'craft-notes': {
    name: 'Craft & Notes',
    zhLabel: '排查复盘与日常笔记',
    enLabel: 'Debugging Profiling Postmortem Engineering Notes',
  },
};

export const PILLAR_IDS: readonly string[] = Object.keys(PILLAR_META);

export interface DiscoveredLocalePost {
  slug: string;
  absPath: string;
  filePath: string;
  title: string;
  subtitle: string;
  date: string;
  updated: string;
  category: string;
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
  searchText: string;
}

export interface OrphanTranslation {
  slug: string;
  absPath: string;
  filePath: string;
}

export interface DiscoveredContent {
  zhPosts: DiscoveredLocalePost[];
  enPosts: DiscoveredLocalePost[];
  zhSlugToFile: Map<string, string>;
  enSlugToFile: Map<string, string>;
  orphans: OrphanTranslation[];
}

const EN_MD_SUFFIX_RE = /\.en\.md$/i;
const MD_SUFFIX_RE = /\.md$/i;

export function isEnglishMarkdownFile(filePath: string): boolean {
  return EN_MD_SUFFIX_RE.test(path.basename(filePath));
}

export function extractCanonicalSlug(filePath: string): string {
  return path.basename(filePath).replace(EN_MD_SUFFIX_RE, '').replace(MD_SUFFIX_RE, '');
}

export function toPosixPath(fsPath: string): string {
  return fsPath.replace(/\\/g, '/');
}

function unquote(raw: string): string {
  const s = raw.trim();
  if ((s.startsWith('"') && s.endsWith('"')) || (s.startsWith("'") && s.endsWith("'"))) {
    return s.slice(1, -1).trim();
  }
  return s;
}

function parseKeywordList(raw: string): string[] {
  const trimmed = raw.trim();
  const inner =
    trimmed.startsWith('[') && trimmed.endsWith(']') ? trimmed.slice(1, -1) : trimmed;
  if (!inner.trim()) return [];
  return inner
    .split(/[,，]/)
    .map((item) => unquote(item))
    .filter(Boolean);
}

export function parseFrontmatter(raw: string): FrontmatterResult {
  const normalized = raw.replace(/\r\n/g, '\n');
  const match = normalized.match(/^---\n([\s\S]*?)\n---\n?([\s\S]*)$/);
  if (!match) {
    return { data: {}, body: normalized.trim() };
  }

  const yamlBlock = match[1];
  const body = match[2].trim();
  const data: Record<string, string | boolean | string[]> = {};
  let activeListKey: string | null = null;

  for (const line of yamlBlock.split('\n')) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith('#')) continue;

    if (activeListKey && trimmed.startsWith('- ')) {
      const current = Array.isArray(data[activeListKey]) ? (data[activeListKey] as string[]) : [];
      const item = unquote(trimmed.slice(2));
      if (item) current.push(item);
      data[activeListKey] = current;
      continue;
    }

    activeListKey = null;
    const colonIdx = trimmed.indexOf(':');
    if (colonIdx === -1) continue;

    const key = trimmed.slice(0, colonIdx).trim();
    const rawVal = trimmed.slice(colonIdx + 1).trim();

    if (key === 'keywords' || key === 'tags') {
      if (!rawVal) {
        data[key] = [];
        activeListKey = key;
      } else {
        data[key] = parseKeywordList(rawVal);
      }
      continue;
    }

    const val = unquote(rawVal);
    if (val === 'true') {
      data[key] = true;
    } else if (val === 'false') {
      data[key] = false;
    } else {
      data[key] = val;
    }
  }

  return { data, body };
}

export function extractHeadingKeywords(body: string): string {
  const withoutCode = body.replace(/(```[\s\S]*?```|~~~[\s\S]*?~~~)/g, '');
  const matches = withoutCode.match(/^#{2,3}\s+(.+)$/gm);
  if (!matches) return '';
  return matches.map((line) => line.replace(/^#{2,3}\s+/, '').trim()).join(' ');
}

export function estimateReadingTime(text: string): { minutes: number; words: number } {
  const stripped = text
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/\$\$[\s\S]*?\$\$/g, ' ')
    .replace(/[#>*`_\-[\]()]/g, ' ');

  const cjkCount = (stripped.match(/[\u4e00-\u9fff]/g) ?? []).length;
  const latinWords = (stripped.replace(/[\u4e00-\u9fff]/g, ' ').match(/[a-zA-Z0-9_]+/g) ?? []).length;

  const totalUnits = cjkCount + latinWords;
  const minutes = Math.max(2, Math.ceil(cjkCount / 300 + latinWords / 210));
  return { minutes, words: totalUnits };
}

export function walkMarkdownFiles(dir: string, out: string[] = []): string[] {
  if (!fs.existsSync(dir)) return out;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (entry.name.startsWith('.') || entry.name === 'assets') continue;
    const fullPath = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      walkMarkdownFiles(fullPath, out);
    } else if (entry.isFile() && MD_SUFFIX_RE.test(entry.name)) {
      out.push(fullPath);
    }
  }
  return out;
}

function normalizeKeywords(data: Record<string, string | boolean | string[]>): string[] {
  const rawKeywords = Array.isArray(data.keywords)
    ? data.keywords
    : Array.isArray(data.tags)
      ? data.tags
      : [];
  return Array.from(new Set(rawKeywords.map((k) => k.trim()).filter(Boolean)));
}

function resolveCategory(rawCategory: string, parentDir: string): string {
  if (rawCategory in PILLAR_META) return rawCategory;
  if (parentDir in PILLAR_META) return parentDir;
  return 'craft-notes';
}

function sortPosts(posts: DiscoveredLocalePost[]): DiscoveredLocalePost[] {
  return posts.sort((a, b) =>
    a.date < b.date ? 1 : a.date > b.date ? -1 : a.slug.localeCompare(b.slug),
  );
}

export function discoverContent(rootDir: string): DiscoveredContent {
  const contentDir = path.join(rootDir, 'content');
  const allFiles = walkMarkdownFiles(contentDir);

  const zhFiles: string[] = [];
  const enByDirAndSlug = new Map<string, string>();
  const enAll: string[] = [];

  for (const absPath of allFiles) {
    if (isEnglishMarkdownFile(absPath)) {
      const slug = extractCanonicalSlug(absPath);
      const dirKey = toPosixPath(path.dirname(absPath));
      enByDirAndSlug.set(`${dirKey}/${slug}`, absPath);
      enAll.push(absPath);
    } else {
      zhFiles.push(absPath);
    }
  }

  const matchedEnFiles = new Set<string>();
  const zhPosts: DiscoveredLocalePost[] = [];
  const enPosts: DiscoveredLocalePost[] = [];
  const zhSlugToFile = new Map<string, string>();
  const enSlugToFile = new Map<string, string>();

  for (const absPath of zhFiles) {
    const slug = extractCanonicalSlug(absPath);
    const dirKey = toPosixPath(path.dirname(absPath));
    const pairedEnAbsPath = enByDirAndSlug.get(`${dirKey}/${slug}`);
    if (pairedEnAbsPath) {
      matchedEnFiles.add(pairedEnAbsPath);
    }

    const rawZh = fs.readFileSync(absPath, 'utf-8');
    const { data: zhData, body: zhBody } = parseFrontmatter(rawZh);
    if (zhData.draft === true) continue;

    const parentDir = path.basename(path.dirname(absPath));
    const rawCategory = typeof zhData.category === 'string' ? zhData.category : '';
    const category = resolveCategory(rawCategory, parentDir);
    const pillar = PILLAR_META[category] ?? PILLAR_META['craft-notes'];

    const zhKeywords = normalizeKeywords(zhData);
    const zhTitle = typeof zhData.title === 'string' && zhData.title ? zhData.title : slug;
    const zhSubtitle = typeof zhData.subtitle === 'string' ? zhData.subtitle : '';
    const date = typeof zhData.date === 'string' && zhData.date ? zhData.date : '2026-11-01';
    const updated = typeof zhData.updated === 'string' && zhData.updated ? zhData.updated : date;
    const zhSummary =
      typeof zhData.summary === 'string' && zhData.summary
        ? zhData.summary
        : zhBody.replace(/[#>*`]/g, '').slice(0, 140);
    const featured = zhData.featured === true;
    const original = zhData.original === true;
    const zhOriginalNote = typeof zhData.originalNote === 'string' ? zhData.originalNote.trim() : '';
    const zhTime = estimateReadingTime(zhBody);
    const zhHeadings = extractHeadingKeywords(zhBody);
    const zhRelPath = toPosixPath(path.relative(rootDir, absPath));
    const zhSearchText =
      `${zhTitle} ${zhSubtitle} ${zhSummary} ${pillar.name} ${pillar.zhLabel} ${zhKeywords.join(' ')} ${zhHeadings}${original ? ' original method 原创方法' : ''}`.toLowerCase();

    zhSlugToFile.set(slug, absPath);

    let hasEn = false;
    let sourceUpdated: string | undefined;
    let enOutdated: boolean | undefined;
    let enPostRecord: DiscoveredLocalePost | null = null;

    if (pairedEnAbsPath && fs.existsSync(pairedEnAbsPath)) {
      const rawEn = fs.readFileSync(pairedEnAbsPath, 'utf-8');
      const { data: enData, body: enBody } = parseFrontmatter(rawEn);
      if (enData.draft !== true) {
        hasEn = true;
        const enSourceUpdated =
          typeof enData.sourceUpdated === 'string' && enData.sourceUpdated.trim()
            ? enData.sourceUpdated.trim()
            : undefined;
        sourceUpdated = enSourceUpdated;
        enOutdated = Boolean(enSourceUpdated && updated > enSourceUpdated);

        const enKeywords = normalizeKeywords(enData);
        const enTitle = typeof enData.title === 'string' && enData.title ? enData.title : zhTitle;
        const enSubtitle = typeof enData.subtitle === 'string' ? enData.subtitle : '';
        const enSummary =
          typeof enData.summary === 'string' && enData.summary
            ? enData.summary
            : enBody.replace(/[#>*`]/g, '').slice(0, 160);
        const enOriginalNote =
          typeof enData.originalNote === 'string' && enData.originalNote.trim()
            ? enData.originalNote.trim()
            : zhOriginalNote;
        const enTime = estimateReadingTime(enBody);
        const enHeadings = extractHeadingKeywords(enBody);
        const enRelPath = toPosixPath(path.relative(rootDir, pairedEnAbsPath));
        const enSearchText =
          `${enTitle} ${enSubtitle} ${enSummary} ${pillar.name} ${pillar.enLabel} ${(enKeywords.length > 0 ? enKeywords : zhKeywords).join(' ')} ${enHeadings}${original ? ' original method' : ''}`.toLowerCase();

        enSlugToFile.set(slug, pairedEnAbsPath);
        enPostRecord = {
          slug,
          absPath: pairedEnAbsPath,
          filePath: enRelPath,
          title: enTitle,
          subtitle: enSubtitle,
          date,
          updated,
          category,
          keywords: enKeywords.length > 0 ? enKeywords : zhKeywords,
          summary: enSummary,
          featured,
          original,
          originalNote: enOriginalNote,
          draft: false,
          readingMinutes: enTime.minutes,
          wordCount: enTime.words,
          locale: 'en',
          hasEn: true,
          ...(sourceUpdated ? { sourceUpdated } : {}),
          enOutdated,
          searchText: enSearchText,
        };
      }
    }

    const zhPostRecord: DiscoveredLocalePost = {
      slug,
      absPath,
      filePath: zhRelPath,
      title: zhTitle,
      subtitle: zhSubtitle,
      date,
      updated,
      category,
      keywords: zhKeywords,
      summary: zhSummary,
      featured,
      original,
      originalNote: zhOriginalNote,
      draft: false,
      readingMinutes: zhTime.minutes,
      wordCount: zhTime.words,
      locale: 'zh',
      hasEn,
      ...(sourceUpdated ? { sourceUpdated } : {}),
      ...(enOutdated !== undefined ? { enOutdated } : {}),
      searchText: zhSearchText,
    };

    zhPosts.push(zhPostRecord);
    if (enPostRecord) {
      enPosts.push(enPostRecord);
    } else {
      enPosts.push({
        ...zhPostRecord,
        searchText: `${zhSearchText} ${pillar.enLabel}`.toLowerCase(),
      });
    }
  }

  const orphans: OrphanTranslation[] = [];
  for (const enAbsPath of enAll) {
    if (!matchedEnFiles.has(enAbsPath)) {
      orphans.push({
        slug: extractCanonicalSlug(enAbsPath),
        absPath: enAbsPath,
        filePath: toPosixPath(path.relative(rootDir, enAbsPath)),
      });
    }
  }

  if (orphans.length > 0) {
    for (const orphan of orphans) {
      console.warn(
        `[syscrafts-content] Orphan English translation without canonical ZH source: ${orphan.filePath}`,
      );
    }
  }

  return {
    zhPosts: sortPosts(zhPosts),
    enPosts: sortPosts(enPosts),
    zhSlugToFile,
    enSlugToFile,
    orphans,
  };
}
