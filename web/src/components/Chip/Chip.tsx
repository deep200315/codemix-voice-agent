import { type ButtonHTMLAttributes, forwardRef, type HTMLAttributes, type ReactNode, type Ref } from 'react';

import type { Tone } from '@/lib/colors';
import { cx } from '@/lib/cx';

import styles from './Chip.module.css';

export type ChipTone = Tone;

interface ChipBaseProps {
  /** Tint; `neutral` is a hairline chip. */
  tone?: ChipTone;
  /** A leading dot: `true` in the tone color, or any CSS color (emotion / stage colors). */
  dot?: boolean | string;
  /** Pulse the dot (live states). */
  pulse?: boolean;
  /** Monospace text, for ids, ms and scores. */
  mono?: boolean;
  /** `sm` is 20px tall for dense rows; `md` 24px. */
  size?: 'sm' | 'md';
  /** Leading icon (lucide, 12px). */
  icon?: ReactNode;
  children: ReactNode;
}

export interface ChipProps extends ChipBaseProps, Omit<HTMLAttributes<HTMLSpanElement>, 'children'> {
  /** With `onClick` the chip renders as a button and gets hover / focus styles. */
  onClick?: ButtonHTMLAttributes<HTMLButtonElement>['onClick'];
  /** Selected look for clickable chips (filters). */
  selected?: boolean;
  disabled?: boolean;
}

/** A pill label: state, emotion, route, citation, flag. Clickable when `onClick` is set. */
export const Chip = forwardRef<HTMLElement, ChipProps>(function Chip(
  { tone = 'neutral', dot, pulse = false, mono = false, size = 'md', icon, children, onClick, selected = false, disabled, className, ...rest },
  ref,
) {
  const classes = cx(
    styles.chip,
    styles[tone],
    styles[size],
    mono && styles.mono,
    onClick && styles.clickable,
    selected && styles.selected,
    className,
  );
  const dotEl =
    dot !== undefined && dot !== false ? (
      <span
        className={cx(styles.dot, pulse && styles.pulse)}
        style={typeof dot === 'string' ? { background: dot } : undefined}
        aria-hidden="true"
      />
    ) : null;
  const body = (
    <>
      {dotEl}
      {icon && <span className={styles.icon}>{icon}</span>}
      <span className={styles.label}>{children}</span>
    </>
  );
  if (onClick) {
    return (
      <button
        ref={ref as Ref<HTMLButtonElement>}
        type="button"
        className={classes}
        onClick={onClick}
        disabled={disabled}
        aria-pressed={selected || undefined}
        {...(rest as ButtonHTMLAttributes<HTMLButtonElement>)}
      >
        {body}
      </button>
    );
  }
  return (
    <span ref={ref as Ref<HTMLSpanElement>} className={classes} {...rest}>
      {body}
    </span>
  );
});
