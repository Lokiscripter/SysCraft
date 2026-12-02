import { useEffect, useLayoutEffect, useRef } from 'react';

/**
 * GPU-composited vertical sliding rail indicator for the right-hand TOC / section nav.
 * Uses translate3d + scaleY on a 2px-wide bar so scrolling between headings never causes layout reflows.
 */
export function useTocIndicator(activeKey: string) {
  const listRef = useRef<HTMLUListElement>(null);
  const railRef = useRef<HTMLSpanElement>(null);
  const readyRef = useRef(false);

  const syncRail = (instant: boolean) => {
    const list = listRef.current;
    const rail = railRef.current;
    if (!list || !rail || !activeKey) {
      if (rail) rail.style.opacity = '0';
      return;
    }

    const activeEl = list.querySelector<HTMLElement>(`[data-toc-id="${CSS.escape(activeKey)}"]`);
    if (!activeEl) {
      rail.style.opacity = '0';
      return;
    }

    const top = activeEl.offsetTop + 4;
    const height = Math.max(12, activeEl.offsetHeight - 8);
    const nextTransform = `translate3d(0, ${top}px, 0)`;

    if (instant || !readyRef.current) {
      readyRef.current = true;
      rail.style.transition = 'none';
      rail.style.transform = nextTransform;
      rail.style.height = `${height}px`;
      void rail.offsetHeight;
      rail.style.transition = '';
      rail.style.opacity = '1';
      return;
    }

    rail.style.transform = nextTransform;
    rail.style.height = `${height}px`;
    rail.style.opacity = '1';
  };

  useLayoutEffect(() => {
    syncRail(false);
  });

  useEffect(() => {
    let rafId = 0;
    const schedule = () => {
      if (!rafId) {
        rafId = window.requestAnimationFrame(() => {
          rafId = 0;
          syncRail(true);
        });
      }
    };
    window.addEventListener('resize', schedule, { passive: true });
    document.fonts?.addEventListener?.('loadingdone', schedule);
    return () => {
      window.removeEventListener('resize', schedule);
      document.fonts?.removeEventListener?.('loadingdone', schedule);
      if (rafId) window.cancelAnimationFrame(rafId);
    };
  });

  return { listRef, railRef };
}
