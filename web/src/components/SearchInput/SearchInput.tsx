import { Loader2, Search, X } from 'lucide-react';
import { type InputHTMLAttributes, type KeyboardEvent as ReactKeyboardEvent, type ReactNode, useEffect, useId, useRef } from 'react';

import { cx } from '@/lib/cx';

import { Kbd } from '../Kbd/Kbd';
import styles from './SearchInput.module.css';

export interface SearchInputProps extends Omit<InputHTMLAttributes<HTMLInputElement>, 'value' | 'onChange' | 'size' | 'type' | 'prefix'> {
  value: string;
  onChange: (value: string) => void;
  /** Swaps the search icon for a spinner while results load. */
  loading?: boolean;
  /** `md` is 40px tall (inputs); `sm` 36px matches buttons in a header row. */
  size?: 'sm' | 'md';
  /** A single key that focuses the field from anywhere on the page (`/`), shown as a hint while
   * the field is empty. Ignored while another field has focus or a modifier is held. */
  shortcutKey?: string;
  /** Visible label above the control; use `aria-label` instead for inline search boxes. */
  label?: ReactNode;
  /** Muted helper text under the control. */
  hint?: ReactNode;
  /** Full width of the parent. */
  block?: boolean;
  /** Escape on an already empty field (close a panel, blur). Escape on a filled field clears it. */
  onEscape?: () => void;
}

const EDITABLE = 'input, textarea, select, [contenteditable=""], [contenteditable="true"]';

/** A search field: icon, clear button, optional spinner and a keyboard shortcut. Controlled;
 * debounce the value where it is consumed, not here, so the field always feels immediate. */
export function SearchInput({
  value,
  onChange,
  loading = false,
  size = 'md',
  shortcutKey,
  label,
  hint,
  block = false,
  onEscape,
  className,
  id,
  onKeyDown,
  placeholder = 'Search',
  ...rest
}: SearchInputProps) {
  const autoId = useId();
  const inputId = id ?? autoId;
  const hintId = hint ? `${inputId}-hint` : undefined;
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (!shortcutKey) return;
    const onDocumentKeyDown = (e: KeyboardEvent) => {
      if (e.key !== shortcutKey || e.metaKey || e.ctrlKey || e.altKey || e.defaultPrevented) return;
      if (e.target instanceof Element && e.target.closest(EDITABLE)) return;
      e.preventDefault();
      inputRef.current?.focus();
      inputRef.current?.select();
    };
    document.addEventListener('keydown', onDocumentKeyDown);
    return () => document.removeEventListener('keydown', onDocumentKeyDown);
  }, [shortcutKey]);

  const handleKeyDown = (e: ReactKeyboardEvent<HTMLInputElement>) => {
    onKeyDown?.(e);
    if (e.defaultPrevented || e.key !== 'Escape') return;
    if (value) {
      e.preventDefault();
      onChange('');
    } else {
      onEscape?.();
    }
  };

  return (
    <div className={cx(styles.field, block && styles.block, className)}>
      {label && (
        <label className={styles.label} htmlFor={inputId}>
          {label}
        </label>
      )}
      <div className={cx(styles.control, styles[size])}>
        <span className={cx(styles.icon, loading && styles.spinning)} aria-hidden="true">
          {loading ? <Loader2 /> : <Search />}
        </span>
        <input
          ref={inputRef}
          id={inputId}
          type="search"
          className={styles.input}
          value={value}
          onChange={(e) => onChange(e.currentTarget.value)}
          onKeyDown={handleKeyDown}
          placeholder={placeholder}
          autoComplete="off"
          spellCheck={false}
          aria-describedby={hintId}
          {...rest}
        />
        {value ? (
          <button
            type="button"
            className={styles.clear}
            aria-label="Clear search"
            onClick={() => {
              onChange('');
              inputRef.current?.focus();
            }}
          >
            <X />
          </button>
        ) : (
          shortcutKey && <Kbd className={styles.kbd}>{shortcutKey}</Kbd>
        )}
      </div>
      {hint && (
        <p id={hintId} className={styles.hint}>
          {hint}
        </p>
      )}
    </div>
  );
}
