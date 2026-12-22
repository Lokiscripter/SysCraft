import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type MouseEvent as ReactMouseEvent,
  type PointerEvent as ReactPointerEvent,
} from 'react';
import { Minus, Plus, RotateCcw, X } from './Icons';
import { useLocale } from '../lib/i18n';

interface ImageLightboxProps {
  src: string;
  alt: string;
  onClose: () => void;
}

const MIN_SCALE = 0.5;
const MAX_SCALE = 4;
const ZOOM_STEP = 0.25;
const SMOOTH_ZOOM_MS = 190;
const SVG_COMMIT_WHEEL_MS = 110;
const SVG_MAX_PHYSICAL_PX = 6144;

function clamp(val: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, val));
}

function isSvgSource(src: string): boolean {
  return /\.svg(?:$|[?#])/i.test(src) || /^data:image\/svg\+xml/i.test(src);
}

function toEvenPx(val: number): number {
  return Math.max(2, Math.round(val / 2) * 2);
}

export function ImageLightbox({ src, alt, onClose }: ImageLightboxProps) {
  const { locale } = useLocale();
  const isEn = locale === 'en';
  const isSvg = isSvgSource(src);
  const stageRef = useRef<HTMLDivElement>(null);
  const mediaRef = useRef<HTMLDivElement>(null);
  const imgRef = useRef<HTMLImageElement>(null);

  // Imperative transform state for 60fps drag & wheel zoom without React re-renders per pixel
  const stateRef = useRef({ scale: 1, x: 0, y: 0 });
  const committedScaleRef = useRef(1);
  const commitTimerRef = useRef<number>(0);
  const interactTimerRef = useRef<number>(0);

  const dragRef = useRef<{
    active: boolean;
    pointerId: number;
    startX: number;
    startY: number;
    originX: number;
    originY: number;
    moved: boolean;
  }>({
    active: false,
    pointerId: -1,
    startX: 0,
    startY: 0,
    originX: 0,
    originY: 0,
    moved: false,
  });

  const [displayPercent, setDisplayPercent] = useState(100);
  const [dragging, setDragging] = useState(false);
  const [interacting, setInteracting] = useState(false);
  const [baseSize, setBaseSize] = useState<{ width: number; height: number } | null>(null);
  const [renderScale, setRenderScale] = useState(1);
  const baseSizeRef = useRef<{ width: number; height: number } | null>(null);

  const computeBaseSize = useCallback(() => {
    const img = imgRef.current;
    const stage = stageRef.current;
    if (!img || !stage || !img.naturalWidth || !img.naturalHeight) return;

    const maxW = Math.min(stage.clientWidth * 0.9, isSvg ? 1360 : 1280);
    const maxH = Math.max(240, stage.clientHeight - 210);
    const fitRatio = Math.min(maxW / img.naturalWidth, maxH / img.naturalHeight);
    // Vector SVGs have infinite resolution and may report small default intrinsic sizes
    // (e.g. 240x150 when only viewBox is set), so fit cleanly to the stage without the 1.6x raster cap.
    const targetRatio = isSvg ? fitRatio : Math.min(fitRatio, 1.6);

    const nextSize = {
      width: toEvenPx(img.naturalWidth * targetRatio),
      height: toEvenPx(img.naturalHeight * targetRatio),
    };
    baseSizeRef.current = nextSize;
    setBaseSize((prev) =>
      prev && prev.width === nextSize.width && prev.height === nextSize.height ? prev : nextSize,
    );
  }, [isSvg]);

  // Size immediately if the image is already cached in browser memory before onLoad fires
  useLayoutEffect(() => {
    const img = imgRef.current;
    if (img && img.complete && img.naturalWidth > 0) {
      computeBaseSize();
    }
  }, [computeBaseSize, src]);

  useEffect(() => {
    let rafId = 0;
    const onResize = () => {
      if (!rafId) {
        rafId = window.requestAnimationFrame(() => {
          rafId = 0;
          computeBaseSize();
        });
      }
    };
    window.addEventListener('resize', onResize, { passive: true });
    return () => {
      window.removeEventListener('resize', onResize);
      if (rafId) window.cancelAnimationFrame(rafId);
    };
  }, [computeBaseSize]);

  const syncElementTransform = useCallback((smooth: boolean) => {
    const el = mediaRef.current;
    if (!el) return;
    const { scale, x, y } = stateRef.current;
    const relScale = scale / committedScaleRef.current;
    const isUnitScale = Math.abs(relScale - 1) < 1e-4;

    el.style.transition = smooth
      ? `transform ${SMOOTH_ZOOM_MS}ms cubic-bezier(0.22, 1, 0.36, 1)`
      : 'none';

    if (isUnitScale) {
      const rx = Math.round(x);
      const ry = Math.round(y);
      el.style.transform = rx === 0 && ry === 0 ? '' : `translate3d(${rx}px, ${ry}px, 0)`;
    } else {
      el.style.transform = `translate3d(${x}px, ${y}px, 0) scale(${relScale})`;
    }
  }, []);

  // Re-sync relative transform synchronously right before paint whenever committed SVG layout size updates
  useLayoutEffect(() => {
    committedScaleRef.current = renderScale;
    syncElementTransform(false);
  }, [renderScale, syncElementTransform]);

  const scheduleSvgRasterCommit = useCallback(
    (delayMs: number) => {
      if (!isSvg) return;
      if (commitTimerRef.current) {
        window.clearTimeout(commitTimerRef.current);
      }
      commitTimerRef.current = window.setTimeout(() => {
        commitTimerRef.current = 0;
        const size = baseSizeRef.current;
        if (!size) return;
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const maxCssDim = SVG_MAX_PHYSICAL_PX / dpr;
        const maxSide = Math.max(size.width, size.height);
        const maxCommitScale = maxSide > 0 ? Math.max(1, maxCssDim / maxSide) : MAX_SCALE;
        const target = clamp(stateRef.current.scale, MIN_SCALE, maxCommitScale);
        if (Math.abs(target - committedScaleRef.current) > 0.01) {
          setRenderScale(target);
        }
      }, delayMs);
    },
    [isSvg],
  );

  const pulseInteracting = useCallback((durationMs: number) => {
    setInteracting(true);
    if (interactTimerRef.current) {
      window.clearTimeout(interactTimerRef.current);
    }
    interactTimerRef.current = window.setTimeout(() => {
      interactTimerRef.current = 0;
      if (!dragRef.current.active) {
        setInteracting(false);
      }
    }, durationMs);
  }, []);

  useEffect(() => {
    return () => {
      if (commitTimerRef.current) window.clearTimeout(commitTimerRef.current);
      if (interactTimerRef.current) window.clearTimeout(interactTimerRef.current);
    };
  }, []);

  const applyTransform = useCallback(
    (smooth: boolean) => {
      pulseInteracting(smooth ? SMOOTH_ZOOM_MS + 40 : 160);
      syncElementTransform(smooth);
      setDisplayPercent(Math.round(stateRef.current.scale * 100));
      scheduleSvgRasterCommit(smooth ? SMOOTH_ZOOM_MS + 20 : SVG_COMMIT_WHEEL_MS);
    },
    [pulseInteracting, scheduleSvgRasterCommit, syncElementTransform],
  );

  const zoomTo = useCallback(
    (nextScaleRaw: number, smooth: boolean, clientX?: number, clientY?: number) => {
      const prev = stateRef.current;
      const nextScale = clamp(Number(nextScaleRaw.toFixed(3)), MIN_SCALE, MAX_SCALE);
      if (nextScale === prev.scale) return;

      let nextX = prev.x;
      let nextY = prev.y;

      if (clientX !== undefined && clientY !== undefined && stageRef.current) {
        const rect = stageRef.current.getBoundingClientRect();
        const dx = clientX - (rect.left + rect.width / 2);
        const dy = clientY - (rect.top + rect.height / 2);
        const ratio = nextScale / prev.scale;
        nextX = dx - (dx - prev.x) * ratio;
        nextY = dy - (dy - prev.y) * ratio;
      } else {
        const ratio = nextScale / prev.scale;
        nextX = prev.x * ratio;
        nextY = prev.y * ratio;
      }

      if (nextScale <= 1) {
        nextX = 0;
        nextY = 0;
      }

      stateRef.current = { scale: nextScale, x: nextX, y: nextY };
      applyTransform(smooth);
    },
    [applyTransform],
  );

  const handleReset = useCallback(() => {
    stateRef.current = { scale: 1, x: 0, y: 0 };
    applyTransform(true);
  }, [applyTransform]);

  const handleStepZoom = useCallback(
    (delta: number) => {
      zoomTo(stateRef.current.scale + delta, true);
    },
    [zoomTo],
  );

  // Lock body scroll & bind keyboard shortcuts while Lightbox is mounted
  useEffect(() => {
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        onClose();
      } else if (event.key === '+' || event.key === '=') {
        event.preventDefault();
        handleStepZoom(ZOOM_STEP);
      } else if (event.key === '-' || event.key === '_') {
        event.preventDefault();
        handleStepZoom(-ZOOM_STEP);
      } else if (event.key === '0') {
        event.preventDefault();
        handleReset();
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => {
      document.body.style.overflow = prevOverflow;
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [onClose, handleStepZoom, handleReset]);

  // Non-passive wheel listener for cursor-anchored smooth zoom
  useEffect(() => {
    const stage = stageRef.current;
    if (!stage) return;

    const onWheel = (event: WheelEvent) => {
      event.preventDefault();
      const factor = event.deltaY < 0 ? 1.14 : 1 / 1.14;
      const nextScale = stateRef.current.scale * factor;
      zoomTo(nextScale, false, event.clientX, event.clientY);
    };

    stage.addEventListener('wheel', onWheel, { passive: false });
    return () => stage.removeEventListener('wheel', onWheel);
  }, [zoomTo]);

  const handlePointerDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (event.button !== 0) return;
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    dragRef.current = {
      active: true,
      pointerId: event.pointerId,
      startX: event.clientX,
      startY: event.clientY,
      originX: stateRef.current.x,
      originY: stateRef.current.y,
      moved: false,
    };
    setDragging(true);
    setInteracting(true);
  };

  const handlePointerMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    if (!drag.active || drag.pointerId !== event.pointerId) return;

    const dx = event.clientX - drag.startX;
    const dy = event.clientY - drag.startY;
    if (Math.abs(dx) > 3 || Math.abs(dy) > 3) {
      drag.moved = true;
    }

    stateRef.current.x = drag.originX + dx;
    stateRef.current.y = drag.originY + dy;
    syncElementTransform(false);
  };

  const handlePointerUp = (event: ReactPointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    if (!drag.active || drag.pointerId !== event.pointerId) return;
    drag.active = false;
    setDragging(false);
    setInteracting(false);
    syncElementTransform(false);
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
  };

  const handleDoubleClick = (event: ReactMouseEvent<HTMLDivElement>) => {
    event.stopPropagation();
    if (stateRef.current.scale > 1.05) {
      handleReset();
    } else {
      zoomTo(2, true, event.clientX, event.clientY);
    }
  };

  const renderedStyle = baseSize
    ? {
        width: `${toEvenPx(baseSize.width * renderScale)}px`,
        height: `${toEvenPx(baseSize.height * renderScale)}px`,
      }
    : undefined;

  return (
    <div
      className="lightbox-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label={alt || (isEn ? 'Image preview' : '图片预览')}
      onClick={() => {
        if (!dragRef.current.moved) onClose();
        dragRef.current.moved = false;
      }}
    >
      {/* Top-right Close Button */}
      <button
        type="button"
        className="lightbox-close"
        aria-label={isEn ? 'Close image preview' : '关闭大图预览'}
        onClick={(e) => {
          e.stopPropagation();
          onClose();
        }}
      >
        <X size={18} strokeWidth={1.85} aria-hidden="true" />
      </button>

      {/* Interactive Pan & Zoom Stage */}
      <div ref={stageRef} className="lightbox-stage">
        <div
          ref={mediaRef}
          className={`lightbox-media${dragging ? ' is-dragging' : ''}${interacting ? ' is-interacting' : ''}`}
          onClick={(e) => e.stopPropagation()}
          onDoubleClick={handleDoubleClick}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
        >
          <img
            ref={imgRef}
            src={src}
            alt={alt}
            decoding="sync"
            className={`lightbox-img${renderedStyle ? ' is-sized' : ''}`}
            style={renderedStyle}
            draggable={false}
            onLoad={computeBaseSize}
          />
        </div>
      </div>

      {/* Bottom Floating Toolbar + Caption */}
      <div className="lightbox-dock" onClick={(e) => e.stopPropagation()}>
        {alt && (
          <p className={`lightbox-caption${displayPercent > 105 ? ' is-hidden' : ''}`}>{alt}</p>
        )}

        <div
          className="lightbox-toolbar"
          role="toolbar"
          aria-label={isEn ? 'Image zoom controls' : '图片缩放控制'}
        >
          <button
            type="button"
            className="lightbox-tool-btn"
            aria-label={isEn ? 'Zoom out' : '缩小'}
            title={isEn ? 'Zoom out (-)' : '缩小 (-)'}
            disabled={displayPercent <= MIN_SCALE * 100}
            onClick={() => handleStepZoom(-ZOOM_STEP)}
          >
            <Minus size={15} strokeWidth={1.9} aria-hidden="true" />
          </button>

          <button
            type="button"
            className="lightbox-zoom-readout tabular"
            title={isEn ? 'Reset view (0)' : '重置视图 (0)'}
            onClick={handleReset}
          >
            {displayPercent}%
          </button>

          <button
            type="button"
            className="lightbox-tool-btn"
            aria-label={isEn ? 'Zoom in' : '放大'}
            title={isEn ? 'Zoom in (+)' : '放大 (+)'}
            disabled={displayPercent >= MAX_SCALE * 100}
            onClick={() => handleStepZoom(ZOOM_STEP)}
          >
            <Plus size={15} strokeWidth={1.9} aria-hidden="true" />
          </button>

          <span className="lightbox-tool-sep" aria-hidden="true" />

          <button
            type="button"
            className="lightbox-tool-btn"
            aria-label={isEn ? 'Reset zoom and position' : '重置缩放与位置'}
            title={isEn ? 'Reset (0)' : '重置 (0)'}
            onClick={handleReset}
          >
            <RotateCcw size={14} strokeWidth={1.85} aria-hidden="true" />
          </button>
        </div>
      </div>
    </div>
  );
}
