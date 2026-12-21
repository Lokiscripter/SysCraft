import type { SVGProps } from 'react';

export interface IconProps extends SVGProps<SVGSVGElement> {
  size?: number;
  strokeWidth?: number;
}

function baseProps(size: number, strokeWidth: number, rest: SVGProps<SVGSVGElement>) {
  return {
    width: size,
    height: size,
    viewBox: '0 0 24 24',
    fill: 'none',
    stroke: 'currentColor',
    strokeWidth,
    strokeLinecap: 'round' as const,
    strokeLinejoin: 'round' as const,
    ...rest,
  };
}

export function ArrowRight({ size = 16, strokeWidth = 1.75, ...rest }: IconProps) {
  return (
    <svg {...baseProps(size, strokeWidth, rest)}>
      <path d="M5 12h14" />
      <path d="m12 5 7 7-7 7" />
    </svg>
  );
}

export function ArrowUp({ size = 16, strokeWidth = 1.75, ...rest }: IconProps) {
  return (
    <svg {...baseProps(size, strokeWidth, rest)}>
      <path d="m5 12 7-7 7 7" />
      <path d="M12 19V5" />
    </svg>
  );
}

export function ChevronRight({ size = 16, strokeWidth = 1.75, ...rest }: IconProps) {
  return (
    <svg {...baseProps(size, strokeWidth, rest)}>
      <path d="m9 18 6-6-6-6" />
    </svg>
  );
}

export function Moon({ size = 16, strokeWidth = 1.75, ...rest }: IconProps) {
  return (
    <svg {...baseProps(size, strokeWidth, rest)}>
      <path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z" />
    </svg>
  );
}

export function PanelLeft({ size = 16, strokeWidth = 1.75, ...rest }: IconProps) {
  return (
    <svg {...baseProps(size, strokeWidth, rest)}>
      <rect width="18" height="18" x="3" y="3" rx="2" />
      <path d="M9 3v18" />
    </svg>
  );
}

export function Search({ size = 16, strokeWidth = 1.75, ...rest }: IconProps) {
  return (
    <svg {...baseProps(size, strokeWidth, rest)}>
      <circle cx="11" cy="11" r="8" />
      <path d="m21 21-4.3-4.3" />
    </svg>
  );
}

export function Sun({ size = 16, strokeWidth = 1.75, ...rest }: IconProps) {
  return (
    <svg {...baseProps(size, strokeWidth, rest)}>
      <circle cx="12" cy="12" r="4" />
      <path d="M12 2v2" />
      <path d="M12 20v2" />
      <path d="m4.93 4.93 1.41 1.41" />
      <path d="m17.66 17.66 1.41 1.41" />
      <path d="M2 12h2" />
      <path d="M20 12h2" />
      <path d="m6.34 17.66-1.41 1.41" />
      <path d="m19.07 4.93-1.41 1.41" />
    </svg>
  );
}

export function X({ size = 16, strokeWidth = 1.75, ...rest }: IconProps) {
  return (
    <svg {...baseProps(size, strokeWidth, rest)}>
      <path d="M18 6 6 18" />
      <path d="m6 6 12 12" />
    </svg>
  );
}

export function Check({ size = 16, strokeWidth = 2, ...rest }: IconProps) {
  return (
    <svg {...baseProps(size, strokeWidth, rest)}>
      <path d="M20 6 9 17l-5-5" />
    </svg>
  );
}

export function ChevronDown({ size = 16, strokeWidth = 1.75, ...rest }: IconProps) {
  return (
    <svg {...baseProps(size, strokeWidth, rest)}>
      <path d="m6 9 6 6 6-6" />
    </svg>
  );
}

export function Plus({ size = 16, strokeWidth = 1.85, ...rest }: IconProps) {
  return (
    <svg {...baseProps(size, strokeWidth, rest)}>
      <path d="M5 12h14" />
      <path d="M12 5v14" />
    </svg>
  );
}

export function Minus({ size = 16, strokeWidth = 1.85, ...rest }: IconProps) {
  return (
    <svg {...baseProps(size, strokeWidth, rest)}>
      <path d="M5 12h14" />
    </svg>
  );
}

export function RotateCcw({ size = 16, strokeWidth = 1.8, ...rest }: IconProps) {
  return (
    <svg {...baseProps(size, strokeWidth, rest)}>
      <path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8" />
      <path d="M3 3v5h5" />
    </svg>
  );
}

export function Rss({ size = 16, strokeWidth = 1.75, ...rest }: IconProps) {
  return (
    <svg {...baseProps(size, strokeWidth, rest)}>
      <path d="M4 11a9 9 0 0 1 9 9" />
      <path d="M4 4a16 16 0 0 1 16 16" />
      <circle cx="5" cy="19" r="1" />
    </svg>
  );
}

export function Eye({ size = 16, strokeWidth = 1.75, ...rest }: IconProps) {
  return (
    <svg {...baseProps(size, strokeWidth, rest)}>
      <path d="M2.062 12.348a1 1 0 0 1 0-.696 10.75 10.75 0 0 1 19.876 0 1 1 0 0 1 0 .696 10.75 10.75 0 0 1-19.876 0" />
      <circle cx="12" cy="12" r="3" />
    </svg>
  );
}

export function Copy({ size = 16, strokeWidth = 1.75, ...rest }: IconProps) {
  return (
    <svg {...baseProps(size, strokeWidth, rest)}>
      <rect width="14" height="14" x="8" y="8" rx="2" ry="2" />
      <path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2" />
    </svg>
  );
}

export function CoastalDrive(props: SVGProps<SVGSVGElement>) {
  return (
    <svg {...baseProps(320, 1.5, { viewBox: '0 0 320 92', height: 92, ...props })}>
      <circle cx="212" cy="29" r="14" fill="var(--accent)" stroke="none" />
      <path d="M68 23q5 0 8 4 1-5 7-7m6-5q3 0 5 3 1-3 5-4" />
      <g strokeWidth="1.2" opacity=".55">
        <path d="M87 48l35-17q5-3 10 0l10 5 21-13q5-3 10 0l45 27m-60-12 17 10" />
        <path d="M229 50l20-10 7 1 16-9q4-2 8 0l18 9M35 52h276m-145 8h19m67-2h28m5 0h9m-77 11h29m-8 6h15" />
      </g>
      <path d="M18 45q13-1 26-8t26 0l13 6q6 3 14 0l7-3q5-2 10 0l26 12m-77 0h94m108 0 15-6q8-3 16 0l12 5" />
      <path d="M200 57h22m-16 5h18m-25 5h11" stroke="var(--accent)" />
      <path d="M5 65q60-5 113 4t157 13M48 71q31 0 69 6m9 1 13 2" />
      <g transform="translate(75 42) rotate(7)" stroke="var(--ink-primary)" fill="var(--bg-page)">
        <path d="M1 17V9l4-7q1-2 4-2h14q2 0 4 2l7 6 8 2q3 1 3 4v3z" />
        <path d="M7 4h15l6 5H5zm9 0v5m-1 3h2" strokeWidth="1.2" />
        <circle cx="10" cy="17" r="3.8" strokeWidth="2.5" />
        <circle cx="36" cy="17" r="3.8" strokeWidth="2.5" />
      </g>
    </svg>
  );
}
