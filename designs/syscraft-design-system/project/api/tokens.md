# Tokens

Every token is a CSS custom property defined by `tokens.css`.

## Colors

Themes: `light` (Warm Alabaster), `dark` (Warm Obsidian).

| Token | Warm Alabaster | Warm Obsidian | Usage |
|---|---|---|---|
| `--bg-page` | `#faf9f5` | `#181816` | Primary warm paper / obsidian canvas surface |
| `--bg-surface` | `#ffffff` | `#201f1d` | Elevated panels, math blocks, pillar cards, and schematic |
| `--bg-subtle` | `#f2efe7` | `#282623` | Segmented rail, code headers, table headers |
| `--bg-hover` | `#ece8de` | `#302e29` | Interactive row and sidebar hover wash |
| `--ink-primary` | `#1f1e1c` | `#f3f1ec` | Primary headings, wordmark, and active controls |
| `--ink-secondary` | `#4e4b45` | `#b8b3a8` | Long-form technical prose and summaries |
| `--ink-muted` | `#6b675e` | `#8f8a7f` | Dates, reading time, and supporting labels (WCAG AA) |
| `--accent-primary` | `#c15f3d` | `#da7756` | Anthropic Claude Docs terracotta primary accent |
| `--accent-bright` | `#da7756` | `#e07a5f` | Active vertical rails, reading progress bar, focus outlines |
| `--border-hairline` | `rgba(31, 30, 28, 0.09)` | `rgba(243, 241, 236, 0.09)` | 1px architectural dividers |

## Text styles

| Class | Family | Size / line height | Weight | Usage |
|---|---|---|---|---|
| `.masthead-title` | var(--font-sans) | 48px / 1.12 | 600 | Primary masthead H1 |
| `.section-heading` | var(--font-sans) | 22px / 1.32 | 600 | Section H2 headings and lead essay title |
| `.body-prose` | var(--font-sans) | 16px / 1.84 | 400 | Wide 840px Markdown technical reading canvas |
| `.meta-small` | var(--font-sans) | 14px / 1.5 | 400 | Sidebar links, Diátaxis labels, tabular dates, TOC |
| `.code-block` | var(--font-mono) | 14px / 1.64 | 400 | Technical code snippets with optional filename header |

## Font families

- `--font-sans`: 'Inter', 'Source Han Sans SC', 'Noto Sans SC', 'Noto Sans CJK SC', -apple-system, BlinkMacSystemFont, sans-serif
- `--font-mono`: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace

## Spacing

| Token | Value | Usage |
|---|---|---|
| `--space-1` | `4px` | Micro gap |
| `--space-2` | `8px` | Inline metadata gap |
| `--space-3` | `12px` | Sidebar item padding |
| `--space-4` | `16px` | Standard component spacing |
| `--space-6` | `24px` | Row rhythm |
| `--space-8` | `32px` | Section header spacing |
| `--space-12` | `48px` | 3-column workspace gutter |

## Radius

| Token | Value | Usage |
|---|---|---|
| `--radius-sm` | `6px` | Buttons, sidebar links, segmented tabs |
| `--radius-md` | `10px` | Code frames, callouts, accordions, pillar cards |
| `--radius-lg` | `14px` | Systems schematic and command palette |

## Motion

| Token | Value | Usage |
|---|---|---|
| `--duration-fast` | `150ms` | Hover state, chevron rotation, arrow slide |
| `--duration-base` | `210ms` | Sidebar accordion expand, sliding tab indicator, mobile drawer |
| `--ease-out` | `cubic-bezier(0.22, 1, 0.36, 1)` | Precision deceleration curve |
