# Tokens

Every token is a CSS custom property defined by `tokens.css`.

## Colors

Themes: `light` (Architectural Stone), `dark` (Deep Graphite).

| Token | Architectural Stone | Deep Graphite | Usage |
|---|---|---|---|
| `--bg-page` | `#f5f7fa` | `#0b0e14` | Primary page canvas surface |
| `--bg-surface` | `#ffffff` | `#111620` | Elevated optical paper for reading panels and interactive instruments |
| `--bg-subtle` | `#ebeff4` | `#161c28` | Recessed surfaces, segmented tab track, table headers |
| `--bg-hover` | `#edf1f7` | `#1a2232` | Interactive row hover wash |
| `--ink-primary` | `#0e131b` | `#edf1f7` | Primary display headings, wordmark, and active links |
| `--ink-secondary` | `#3f4b5e` | `#aab5c6` | Long-form technical prose and article summaries |
| `--ink-muted` | `#596579` | `#8492a6` | Dates, reading time, file paths, and supporting captions (WCAG AA) |
| `--accent-primary` | `#1a56db` | `#5b9bff` | Lithography cobalt accent for active states, pillar labels, and reading progress |
| `--accent-hover` | `#1445b2` | `#82b4ff` | Hovered link and emphasis state |
| `--border-hairline` | `rgba(14, 19, 27, 0.09)` | `rgba(237, 241, 247, 0.09)` | 1px architectural structural dividers |

## Text styles

| Class | Family | Size / line height | Weight | Usage |
|---|---|---|---|---|
| `.masthead-title` | var(--font-sans) | 48px / 1.12 | 600 | Primary masthead H1 (exempt from 3-size body scale) |
| `.section-heading` | var(--font-sans) | 22px / 1.3 | 600 | Section H2 headings and lead essay title |
| `.body-prose` | var(--font-sans) | 16px / 1.7 | 400 | All body prose, summaries, article list titles (600 weight), and lists |
| `.meta-small` | var(--font-sans) | 14px / 1.5 | 400 | Tabular dates, navigation links, pillar tabs, TOC items |
| `.code-block` | var(--font-mono) | 14px / 1.62 | 400 | Technical code snippets and repository file paths |

## Font families

- `--font-sans`: 'IBM Plex Sans', 'Noto Sans SC', -apple-system, BlinkMacSystemFont, sans-serif
- `--font-mono`: 'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, monospace

## Spacing

| Token | Value | Usage |
|---|---|---|
| `--space-1` | `4px` | Micro gap |
| `--space-2` | `8px` | Inline metadata gap |
| `--space-3` | `12px` | Compact control padding |
| `--space-4` | `16px` | Standard component spacing |
| `--space-6` | `24px` | Row rhythm |
| `--space-8` | `32px` | Section header spacing |
| `--space-12` | `48px` | Major editorial band padding |

## Radius

| Token | Value | Usage |
|---|---|---|
| `--radius-sm` | `6px` | Buttons, segmented controls, rows |
| `--radius-md` | `10px` | Code frames, callout panels, tables |
| `--radius-lg` | `14px` | Systems schematic and command palette |

## Motion

| Token | Value | Usage |
|---|---|---|
| `--duration-fast` | `150ms` | Hover color, micro arrow slide |
| `--duration-base` | `210ms` | Sliding tab indicator, view transition |
| `--ease-out` | `cubic-bezier(0.22, 1, 0.36, 1)` | Precision deceleration curve |
