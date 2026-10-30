import { BookOpen, FlaskConical, History, PhoneCall } from 'lucide-react';
import type { ReactNode } from 'react';

export interface NavItem {
  to: string;
  label: string;
  icon: ReactNode;
  /** Match the path exactly (the index route). */
  end?: boolean;
}

/** The sidebar's four entries (web/DESIGN.md "Shell"). */
export const NAV_ITEMS: readonly NavItem[] = [
  { to: '/', label: 'Live call', icon: <PhoneCall />, end: true },
  { to: '/calls', label: 'Calls', icon: <History /> },
  { to: '/evals', label: 'Evaluations', icon: <FlaskConical /> },
  { to: '/kb', label: 'Knowledge', icon: <BookOpen /> },
];
