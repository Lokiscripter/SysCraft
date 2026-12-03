import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type MouseEvent as ReactMouseEvent,
  type PointerEvent as ReactPointerEvent,
  type SyntheticEvent,
} from 'react';
import { Minus, Plus, RotateCcw, X } from './Icons';

interface ImageLightboxProps {
  src: string;
  alt: string;
  onClose: () => void;
}

const MIN_SCALE = 0.5;
const MAX_SCALE = 4;
const ZOOM_STEP = 0.25;

function clamp(val: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, val));
}

export function ImageLightbox({ src, alt, onClose }: ImageLightboxProps) {
  const stageRef = useRef<HTMLDivElement>(null);
  const mediaRef = useRef<HTMLDivElement>(null);

  // Imperative transform state for 60fps drag & wheel zoom without React re-renders per pixel
  const stateRef = useRef({ scale: 1, x: 0, y: 0 });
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
  const [baseSize, setBaseSize] = useState<{ width: number; height: number } | null>(null);

  const handleImageLoad = (event: SyntheticEvent<HTMLImageElement>) => {
    const img = event.currentTarget;
    const stage = stageRef.current;
    if (!stage || !img.naturalWidth || !img.naturalHeight) return;
    const maxW = Math.min(stage.clientWidth * 0.88, 1280);
    const maxH = Math.max(240, stage.clientHeight - 160);
    const fitRatio = Math.min(maxW / img.naturalWidth, maxH / img.naturalHeight);
    const targetRatio = Math.min(fitRatio, 1.6);
    setBaseSize({
      width: Math.round(img.naturalWidth * targetRatio),
      height: Math.round(img.naturalHeight * targetRatio),
    });
  };

  const applyTransform = useCallback((smooth: boolean) => {
    const el = mediaRef.current;
    if (!el) return;
    const { scale, x, y } = stateRef.current;
    el.style.transition = smooth ? 'transform 190ms cubic-bezier(0.22, 1, 0.36, 1)' : 'none';
    el.style.transform = `translate3d(${x}px, ${y}px, 0) scale(${scale})`;
    setDisplayPercent(Math.round(scale * 100));
  }, []);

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
    const el = mediaRef.current;
    if (el) {
      el.style.transition = 'none';
      el.style.transform = `translate3d(${stateRef.current.x}px, ${stateRef.current.y}px, 0) scale(${stateRef.current.scale})`;
    }
  };

  const handlePointerUp = (event: ReactPointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    if (!drag.active || drag.pointerId !== event.pointerId) return;
    drag.active = false;
    setDragging(false);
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

  return (
    <div
      className="lightbox-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label={alt || '图片预览'}
      onClick={() => {
        if (!dragRef.current.moved) onClose();
        dragRef.current.moved = false;
      }}
    >
      {/* Top-right Close Button */}
      <button
        type="button"
        className="lightbox-close"
        aria-label="关闭大图预览"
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
          className={`lightbox-media${dragging ? ' is-dragging' : ''}`}
          onClick={(e) => e.stopPropagation()}
          onDoubleClick={handleDoubleClick}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
        >
          <img
            src={src}
            alt={alt}
            className="lightbox-img"
            style={baseSize ? { width: `${baseSize.width}px`, height: `${baseSize.height}px` } : undefined}
            draggable={false}
            onLoad={handleImageLoad}
          />
        </div>
      </div>

      {/* Bottom Floating Toolbar + Caption */}
      <div className="lightbox-dock" onClick={(e) => e.stopPropagation()}>
        {alt && <p className="lightbox-caption">{alt}</p>}

        <div className="lightbox-toolbar" role="toolbar" aria-label="图片缩放控制">
          <button
            type="button"
            className="lightbox-tool-btn"
            aria-label="缩小"
            title="缩小 (-)"
            disabled={displayPercent <= MIN_SCALE * 100}
            onClick={() => handleStepZoom(-ZOOM_STEP)}
          >
            <Minus size={15} strokeWidth={1.9} aria-hidden="true" />
          </button>

          <button
            type="button"
            className="lightbox-zoom-readout tabular"
            title="重置视图 (0)"
            onClick={handleReset}
          >
            {displayPercent}%
          </button>

          <button
            type="button"
            className="lightbox-tool-btn"
            aria-label="放大"
            title="放大 (+)"
            disabled={displayPercent >= MAX_SCALE * 100}
            onClick={() => handleStepZoom(ZOOM_STEP)}
          >
            <Plus size={15} strokeWidth={1.9} aria-hidden="true" />
          </button>

          <span className="lightbox-tool-sep" aria-hidden="true" />

          <button
            type="button"
            className="lightbox-tool-btn"
            aria-label="重置缩放与位置"
            title="重置 (0)"
            onClick={handleReset}
          >
            <RotateCcw size={14} strokeWidth={1.85} aria-hidden="true" />
          </button>
        </div>
      </div>
    </div>
  );
}
