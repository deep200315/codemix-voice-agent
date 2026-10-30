import { type ButtonHTMLAttributes, forwardRef, type ReactNode } from 'react';

import { cx } from '@/lib/cx';

import styles from './IconButton.module.css';

export type IconButtonVariant = 'ghost' | 'secondary' | 'primary' | 'danger';
export type IconButtonSize = 'sm' | 'md' | 'lg';

export interface IconButtonProps extends Omit<ButtonHTMLAttributes<HTMLButtonElement>, 'children'> {
  /** The accessible name; also the tooltip (`title`) unless one is given. */
  label: string;
  /** A lucide icon; sized by the button. */
  children: ReactNode;
  variant?: IconButtonVariant;
  /** `md` is 36px square; `sm` 28px; `lg` 44px. */
  size?: IconButtonSize;
  /** Pressed / selected look, with `aria-pressed`. */
  active?: boolean;
  /** Circular instead of rounded (the mic button, close buttons). */
  round?: boolean;
}

/** A square button that is only an icon. `label` is required so it always has a name. */
export const IconButton = forwardRef<HTMLButtonElement, IconButtonProps>(function IconButton(
  { label, children, variant = 'ghost', size = 'md', active = false, round = false, className, type = 'button', title, ...rest },
  ref,
) {
  return (
    <button
      ref={ref}
      type={type}
      aria-label={label}
      title={title ?? label}
      aria-pressed={active || undefined}
      className={cx(styles.button, styles[variant], styles[size], active && styles.active, round && styles.round, className)}
      {...rest}
    >
      {children}
    </button>
  );
});
