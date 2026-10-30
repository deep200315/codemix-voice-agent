import { ChevronDown } from 'lucide-react';
import { forwardRef, type ReactNode, type SelectHTMLAttributes, useId } from 'react';

import { cx } from '@/lib/cx';

import styles from './Select.module.css';

export interface SelectOption {
  value: string;
  label: string;
  disabled?: boolean;
}

export interface SelectProps extends Omit<SelectHTMLAttributes<HTMLSelectElement>, 'size' | 'children' | 'prefix'> {
  /** Visible label above the control; use `aria-label` instead for inline selects. */
  label?: ReactNode;
  /** Muted helper text under the control. */
  hint?: ReactNode;
  /** The options; `children` of `<option>` elements also work. */
  options?: readonly SelectOption[];
  /** Shown as the first, disabled option when `value` is empty. */
  placeholder?: string;
  /** Something inside the control, before the text: a status dot, an icon. */
  prefix?: ReactNode;
  /** `md` is 40px tall (inputs); `sm` 36px matches buttons in a header row. */
  size?: 'sm' | 'md';
  /** Full width of the parent. */
  block?: boolean;
  /** Error text; also sets `aria-invalid`. */
  error?: ReactNode;
  children?: ReactNode;
}

/** A native `<select>` with the console's styling. Native keeps keyboard, mobile and screen
 * reader behaviour for free; for rich option rows use a `Popover`. */
export const Select = forwardRef<HTMLSelectElement, SelectProps>(function Select(
  { label, hint, options, placeholder, prefix, size = 'md', block = false, error, className, id, children, value, ...rest },
  ref,
) {
  const autoId = useId();
  const selectId = id ?? autoId;
  const hintId = hint ? `${selectId}-hint` : undefined;
  const errorId = error ? `${selectId}-error` : undefined;
  return (
    <div className={cx(styles.field, block && styles.block, className)}>
      {label && (
        <label className={styles.label} htmlFor={selectId}>
          {label}
        </label>
      )}
      <div className={cx(styles.control, styles[size], error && styles.invalid)}>
        {prefix && <span className={styles.prefix}>{prefix}</span>}
        <select
          ref={ref}
          id={selectId}
          className={cx(styles.select, prefix && styles.withPrefix)}
          value={value}
          aria-invalid={error ? true : undefined}
          aria-describedby={[hintId, errorId].filter(Boolean).join(' ') || undefined}
          {...rest}
        >
          {placeholder !== undefined && (
            <option value="" disabled>
              {placeholder}
            </option>
          )}
          {options?.map((o) => (
            <option key={o.value} value={o.value} disabled={o.disabled}>
              {o.label}
            </option>
          ))}
          {children}
        </select>
        <ChevronDown className={styles.chevron} aria-hidden="true" />
      </div>
      {error ? (
        <p id={errorId} className={styles.error}>
          {error}
        </p>
      ) : (
        hint && (
          <p id={hintId} className={styles.hint}>
            {hint}
          </p>
        )
      )}
    </div>
  );
});
