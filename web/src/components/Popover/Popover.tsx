import {
  cloneElement,
  type CSSProperties,
  type MouseEvent,
  type ReactElement,
  type ReactNode,
  useCallback,
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
  useState,
} from 'react';
import { createPortal } from 'react-dom';

import { cx } from '@/lib/cx';

import styles from './Popover.module.css';

export type PopoverPlacement = 'bottom-start' | 'bottom-end' | 'bottom' | 'top-start' | 'top-end' | 'top';

type TriggerElement = ReactElement<{
  onClick?: (e: MouseEvent<HTMLElement>) => void;
  'aria-expanded'?: boolean;
  'aria-haspopup'?: 'dialog';
  'aria-controls'?: string;
}>;

export interface PopoverProps {
  /** The element that opens it (Button, Chip, IconButton...). It receives `onClick` and the
   * aria attributes; it does not need to forward a ref. */
  trigger: TriggerElement;
  children: ReactNode;
  /** Controlled open state; leave both out for uncontrolled. */
  open?: boolean;
  onOpenChange?: (open: boolean) => void;
  placement?: PopoverPlacement;
  /** Distance from the trigger (default 8px). */
  offset?: number;
  /** CSS width; default `max-content` capped at 360px. */
  width?: number | string;
  /** Accessible name for the dialog. */
  'aria-label'?: string;
  className?: string;
}

const GUTTER = 8;
const FOCUSABLE = 'button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])';

function position(anchor: DOMRect, pop: DOMRect, placement: PopoverPlacement, offset: number): { top: number; left: number; placed: PopoverPlacement } {
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  let side: 'top' | 'bottom' = placement.startsWith('top') ? 'top' : 'bottom';
  const align = placement.endsWith('-start') ? 'start' : placement.endsWith('-end') ? 'end' : 'center';
  // flip when there is no room on the preferred side but there is on the other
  const roomBelow = vh - anchor.bottom - offset - GUTTER;
  const roomAbove = anchor.top - offset - GUTTER;
  if (side === 'bottom' && pop.height > roomBelow && roomAbove > roomBelow) side = 'top';
  else if (side === 'top' && pop.height > roomAbove && roomBelow > roomAbove) side = 'bottom';
  const top = side === 'bottom' ? anchor.bottom + offset : anchor.top - offset - pop.height;
  let left = align === 'start' ? anchor.left : align === 'end' ? anchor.right - pop.width : anchor.left + anchor.width / 2 - pop.width / 2;
  left = Math.max(GUTTER, Math.min(left, vw - pop.width - GUTTER));
  const placed = `${side}${align === 'center' ? '' : `-${align}`}` as PopoverPlacement;
  return { top: Math.max(GUTTER, top), left, placed };
}

/** An anchored floating panel in a portal: click-outside and Escape close it, focus moves in on
 * open and back to the trigger on close, and it flips when it would leave the viewport. The
 * trigger is wrapped in an inline anchor element that the panel positions against. */
export function Popover({ trigger, children, open: controlledOpen, onOpenChange, placement = 'bottom-start', offset = 8, width, className, ...aria }: PopoverProps) {
  const [innerOpen, setInnerOpen] = useState(false);
  const open = controlledOpen ?? innerOpen;
  const setOpen = useCallback(
    (next: boolean) => {
      setInnerOpen(next);
      onOpenChange?.(next);
    },
    [onOpenChange],
  );
  const id = useId();
  const anchorRef = useRef<HTMLSpanElement | null>(null);
  const popRef = useRef<HTMLDivElement | null>(null);
  const [style, setStyle] = useState<CSSProperties>({ top: 0, left: 0, visibility: 'hidden' });
  const [placed, setPlaced] = useState<PopoverPlacement>(placement);

  const reposition = useCallback(() => {
    const anchor = anchorRef.current;
    const pop = popRef.current;
    if (!anchor || !pop) return;
    const { top, left, placed: p } = position(anchor.getBoundingClientRect(), pop.getBoundingClientRect(), placement, offset);
    setStyle({ top, left, visibility: 'visible' });
    setPlaced(p);
  }, [placement, offset]);

  useLayoutEffect(() => {
    if (!open) return;
    reposition();
    const onScroll = () => reposition();
    window.addEventListener('resize', onScroll);
    window.addEventListener('scroll', onScroll, true);
    return () => {
      window.removeEventListener('resize', onScroll);
      window.removeEventListener('scroll', onScroll, true);
    };
  }, [open, reposition]);

  useEffect(() => {
    if (!open) return;
    const onPointerDown = (e: PointerEvent) => {
      const target = e.target as Node | null;
      if (popRef.current?.contains(target) || anchorRef.current?.contains(target)) return;
      setOpen(false);
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.stopPropagation();
        setOpen(false);
        (anchorRef.current?.querySelector<HTMLElement>(FOCUSABLE) ?? anchorRef.current)?.focus();
      }
    };
    document.addEventListener('pointerdown', onPointerDown, true);
    document.addEventListener('keydown', onKeyDown, true);
    // Move focus into the panel so keyboard users land on its content.
    const pop = popRef.current;
    (pop?.querySelector<HTMLElement>(FOCUSABLE) ?? pop)?.focus({ preventScroll: true });
    return () => {
      document.removeEventListener('pointerdown', onPointerDown, true);
      document.removeEventListener('keydown', onKeyDown, true);
    };
  }, [open, setOpen]);

  const triggerEl = cloneElement(trigger, {
    onClick: (e: MouseEvent<HTMLElement>) => {
      trigger.props.onClick?.(e);
      if (!e.defaultPrevented) setOpen(!open);
    },
    'aria-expanded': open,
    'aria-haspopup': 'dialog',
    'aria-controls': open ? id : undefined,
  });

  return (
    <>
      <span ref={anchorRef} className={styles.anchor}>
        {triggerEl}
      </span>
      {open &&
        createPortal(
          <div
            ref={popRef}
            id={id}
            role="dialog"
            aria-label={aria['aria-label']}
            tabIndex={-1}
            data-placement={placed}
            className={cx(styles.popover, className)}
            style={{ ...style, width }}
          >
            {children}
          </div>,
          document.body,
        )}
    </>
  );
}
