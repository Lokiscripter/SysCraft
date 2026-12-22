import { useEffect, useId, useRef, useState, type KeyboardEvent } from 'react';
import { Check, ChevronDown } from './Icons';
import type { KeywordStat } from '../data/posts';
import { useLocale } from '../lib/i18n';
import { useHoverTracker } from '../lib/useHoverTracker';

interface KeywordSelectProps {
  id?: string;
  ariaLabel?: string;
  value: string;
  options: readonly KeywordStat[];
  align?: 'left' | 'right';
  onChange: (value: string) => void;
}

export function KeywordSelect({
  id,
  ariaLabel,
  value,
  options,
  align = 'right',
  onChange,
}: KeywordSelectProps) {
  const { locale } = useLocale();
  const isEn = locale === 'en';
  const resolvedAriaLabel = ariaLabel ?? (isEn ? 'Filter by keyword' : '按关键词筛选');
  const [open, setOpen] = useState(false);
  const [focusedIndex, setFocusedIndex] = useState(0);
  const rootRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const optionRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const listboxId = useId();
  const { indicatorRef, onItemEnter, onListLeave } = useHoverTracker();

  const items: Array<{ value: string; label: string; count?: number }> = [
    { value: '', label: isEn ? 'All keywords' : '全部关键词' },
    ...options.map((kw) => ({ value: kw.name, label: kw.name, count: kw.count })),
  ];

  const selectedItem = items.find((item) => item.value === value) ?? items[0];
  const selectedIndex = Math.max(
    0,
    items.findIndex((item) => item.value === value),
  );

  // Close on outside click or Escape
  useEffect(() => {
    if (!open) return;

    const onPointerDown = (event: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(event.target as Node)) {
        setOpen(false);
      }
    };
    const onKeyDown = (event: globalThis.KeyboardEvent) => {
      if (event.key === 'Escape') {
        setOpen(false);
        triggerRef.current?.focus();
      }
    };

    document.addEventListener('mousedown', onPointerDown);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('mousedown', onPointerDown);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [open]);

  const toggleOpen = () => {
    if (open) {
      setOpen(false);
    } else {
      setFocusedIndex(selectedIndex);
      setOpen(true);
    }
  };

  const selectValue = (nextValue: string) => {
    onChange(nextValue);
    setOpen(false);
    triggerRef.current?.focus();
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (!open) {
      if (event.key === 'ArrowDown' || event.key === 'ArrowUp' || event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        setFocusedIndex(selectedIndex);
        setOpen(true);
      }
      return;
    }

    if (event.key === 'ArrowDown') {
      event.preventDefault();
      const next = (focusedIndex + 1) % items.length;
      setFocusedIndex(next);
      const el = optionRefs.current[next];
      if (el) {
        onItemEnter(el);
        el.scrollIntoView({ block: 'nearest' });
      }
    } else if (event.key === 'ArrowUp') {
      event.preventDefault();
      const next = (focusedIndex - 1 + items.length) % items.length;
      setFocusedIndex(next);
      const el = optionRefs.current[next];
      if (el) {
        onItemEnter(el);
        el.scrollIntoView({ block: 'nearest' });
      }
    } else if (event.key === 'Home') {
      event.preventDefault();
      setFocusedIndex(0);
      const el = optionRefs.current[0];
      if (el) onItemEnter(el);
    } else if (event.key === 'End') {
      event.preventDefault();
      const last = items.length - 1;
      setFocusedIndex(last);
      const el = optionRefs.current[last];
      if (el) onItemEnter(el);
    } else if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      const target = items[focusedIndex];
      if (target) selectValue(target.value);
    }
  };

  return (
    <div
      ref={rootRef}
      className={`kw-select${open ? ' is-open' : ''}${value ? ' has-value' : ''}`}
      onKeyDown={handleKeyDown}
    >
      <button
        ref={triggerRef}
        id={id}
        type="button"
        className="kw-select-trigger"
        aria-label={resolvedAriaLabel}
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-controls={listboxId}
        onClick={toggleOpen}
      >
        <span className="kw-select-value">{selectedItem.label}</span>
        {selectedItem.count !== undefined && (
          <span className="kw-select-badge tabular">{selectedItem.count}</span>
        )}
        <ChevronDown
          size={14}
          strokeWidth={1.8}
          className="kw-select-chevron"
          aria-hidden="true"
        />
      </button>

      {open && (
        <div
          id={listboxId}
          role="listbox"
          aria-label={resolvedAriaLabel}
          className={`kw-select-menu${align === 'left' ? ' align-left' : ' align-right'}`}
          onPointerLeave={onListLeave}
        >
          <span ref={indicatorRef} className="hover-tracker-pill kw-hover-pill" aria-hidden="true" />
          {items.map((item, idx) => {
            const isSelected = item.value === value;
            const isFocused = idx === focusedIndex;
            return (
              <button
                key={item.value || '__all__'}
                ref={(el) => {
                  optionRefs.current[idx] = el;
                }}
                type="button"
                role="option"
                aria-selected={isSelected}
                className={`kw-select-option${isSelected ? ' is-selected' : ''}${isFocused ? ' is-focused' : ''}`}
                onPointerEnter={(e) => {
                  setFocusedIndex(idx);
                  onItemEnter(e.currentTarget);
                }}
                onClick={() => selectValue(item.value)}
              >
                <span className="kw-option-check" aria-hidden="true">
                  {isSelected && <Check size={13} strokeWidth={2.2} />}
                </span>
                <span className="kw-option-label">{item.label}</span>
                {item.count !== undefined && (
                  <span className="kw-option-count tabular">{item.count}</span>
                )}
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}
