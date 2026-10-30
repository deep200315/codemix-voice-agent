import type { HTMLAttributes, ReactNode } from 'react';

import { cx } from '@/lib/cx';

import styles from './Kbd.module.css';

export interface KbdProps extends HTMLAttributes<HTMLElement> {
  children: ReactNode;
}

/** A keyboard key, for hints like "hold <Kbd>Space</Kbd> to talk". */
export function Kbd({ children, className, ...rest }: KbdProps) {
  return (
    <kbd className={cx(styles.kbd, className)} {...rest}>
      {children}
    </kbd>
  );
}
