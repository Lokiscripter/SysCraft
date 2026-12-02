import { useCallback, useRef } from 'react';

/**
 * Zero-re-render GPU-composited hover highlight tracker for vertical lists.
 * Imperatively positions a shared highlight bar via transform (translate3d + scaleY)
 * so pointer movement across rows stays locked at 60fps without React state updates.
 */
export function useHoverTracker() {
  const indicatorRef = useRef<HTMLSpanElement>(null);
  const activeRef = useRef(false);

  const onItemEnter = useCallback((el: HTMLElement) => {
    const indicator = indicatorRef.current;
    if (!indicator) return;

    const top = el.offsetTop;
    const height = el.offsetHeight;
    const nextTransform = `translate3d(0, ${top}px, 0)`;

    if (!activeRef.current) {
      activeRef.current = true;
      indicator.style.transition = 'none';
      indicator.style.transform = nextTransform;
      indicator.style.height = `${height}px`;
      // Commit initial position before fading opacity in so pill never flies from y=0
      void indicator.offsetHeight;
      indicator.style.transition = '';
      indicator.style.opacity = '1';
      return;
    }

    indicator.style.transform = nextTransform;
    indicator.style.height = `${height}px`;
    indicator.style.opacity = '1';
  }, []);

  const onListLeave = useCallback(() => {
    const indicator = indicatorRef.current;
    activeRef.current = false;
    if (indicator) {
      indicator.style.opacity = '0';
    }
  }, []);

  return { indicatorRef, onItemEnter, onListLeave };
}
