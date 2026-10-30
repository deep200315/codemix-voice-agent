import { Loader2 } from 'lucide-react';
import { type ButtonHTMLAttributes, forwardRef, type ReactNode } from 'react';

import { cx } from '@/lib/cx';

import styles from './Button.module.css';

export type ButtonVariant = 'primary' | 'secondary' | 'ghost' | 'danger';
export type ButtonSize = 'sm' | 'md' | 'lg';

export interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  /** `primary` is the accent fill: one per view. `secondary` is the outlined default. */
  variant?: ButtonVariant;
  /** `md` is 36px tall (DESIGN.md); `sm` 28px for table rows and chips, `lg` 44px for heroes. */
  size?: ButtonSize;
  /** Shows a spinner, sets `aria-busy` and blocks clicks; the label stays for layout stability. */
  loading?: boolean;
  /** Leading icon, usually a lucide icon at size 16. */
  icon?: ReactNode;
  /** Trailing icon. */
  iconRight?: ReactNode;
  /** Full width. */
  block?: boolean;
}

/** The console's button. Renders a real `<button type="button">` unless `type` is given. */
export const Button = forwardRef<HTMLButtonElement, ButtonProps>(function Button(
  { variant = 'secondary', size = 'md', loading = false, icon, iconRight, block = false, className, children, disabled, type = 'button', ...rest },
  ref,
) {
  return (
    <button
      ref={ref}
      type={type}
      className={cx(styles.button, styles[variant], styles[size], block && styles.block, loading && styles.loading, className)}
      disabled={disabled || loading}
      aria-busy={loading || undefined}
      {...rest}
    >
      {loading ? (
        <span className={styles.spinner} aria-hidden="true">
          <Loader2 size={size === 'sm' ? 14 : 16} />
        </span>
      ) : (
        icon && <span className={styles.icon}>{icon}</span>
      )}
      {children !== undefined && <span className={styles.label}>{children}</span>}
      {iconRight && <span className={styles.icon}>{iconRight}</span>}
    </button>
  );
});
