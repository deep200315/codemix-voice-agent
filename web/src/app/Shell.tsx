import { Moon, Sun } from 'lucide-react';
import { NavLink, Outlet } from 'react-router-dom';

import { cx } from '@/lib/cx';

import { useSelectedConfig } from './consoleState';
import { NAV_ITEMS } from './nav';
import styles from './Shell.module.css';
import { resolvedTheme, useTheme } from './theme';
import { type ServerStatus, useServerStatus } from './useServerStatus';

const STATUS_TEXT: Record<ServerStatus, string> = {
  connected: 'Connected',
  reconnecting: 'Reconnecting',
  offline: 'Offline',
  checking: 'Checking',
};

/** The app frame: sidebar (icon rail under 1000px, top bar under 720px) and the page outlet. */
export function Shell() {
  return (
    <div className={styles.shell}>
      <Sidebar />
      <main className={styles.main} id="main">
        <Outlet />
      </main>
    </div>
  );
}

function Sidebar() {
  const { status, checkedAt } = useServerStatus();
  const [selectedConfig] = useSelectedConfig();
  const [theme, setTheme] = useTheme();
  const dark = resolvedTheme(theme) === 'dark';

  return (
    <aside className={styles.sidebar}>
      <NavLink to="/" className={styles.wordmark} aria-label="codemix console">
        <span className={cx(styles.wordmarkText, 'display')}>codemix</span>
        <span className={styles.wordmarkDot} aria-hidden="true" />
      </NavLink>

      <nav className={styles.nav} aria-label="Primary">
        {NAV_ITEMS.map((item) => (
          <NavLink key={item.to} to={item.to} end={item.end} className={({ isActive }) => cx(styles.navLink, isActive && styles.navActive)} title={item.label}>
            <span className={styles.navIcon} aria-hidden="true">
              {item.icon}
            </span>
            <span className={styles.navLabel}>{item.label}</span>
          </NavLink>
        ))}
      </nav>

      <footer className={styles.footer}>
        <div
          className={cx(styles.status, styles[`status-${status}`])}
          role="status"
          aria-live="polite"
          title={checkedAt ? `Server ${STATUS_TEXT[status].toLowerCase()} · checked ${new Date(checkedAt).toLocaleTimeString()}` : 'Checking the server'}
        >
          <span className={cx(styles.statusDot, status === 'reconnecting' && styles.statusPulse)} aria-hidden="true" />
          <span className={styles.statusText}>{STATUS_TEXT[status]}</span>
        </div>
        <div className={styles.system} title={selectedConfig ? `System: ${selectedConfig}` : 'No system selected'}>
          <span className={styles.systemLabel}>System</span>
          <span className={cx(styles.systemName, 'mono')}>{selectedConfig ?? '—'}</span>
        </div>
        <button
          type="button"
          className={styles.themeToggle}
          onClick={() => setTheme(dark ? 'light' : 'dark')}
          aria-label={dark ? 'Switch to light theme' : 'Switch to dark theme'}
          title={dark ? 'Light theme' : 'Dark theme'}
        >
          {dark ? <Sun /> : <Moon />}
          <span className={styles.navLabel}>{dark ? 'Light' : 'Dark'}</span>
        </button>
      </footer>
    </aside>
  );
}
