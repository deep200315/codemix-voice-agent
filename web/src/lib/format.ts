/** Number, duration and time formatting shared by every page. Pure functions, no locale
 * surprises: the console always renders `en-US` style numbers. */

const numberFormats = new Map<string, Intl.NumberFormat>();

function numberFormat(minFrac: number, maxFrac: number): Intl.NumberFormat {
  const key = `${minFrac}:${maxFrac}`;
  let fmt = numberFormats.get(key);
  if (!fmt) {
    fmt = new Intl.NumberFormat('en-US', { minimumFractionDigits: minFrac, maximumFractionDigits: maxFrac });
    numberFormats.set(key, fmt);
  }
  return fmt;
}

/** Milliseconds as the console shows them: `412 ms`, `1.9 s`, `1 min 5 s`. */
export function formatMs(ms: number | null | undefined): string {
  if (ms === null || ms === undefined || !Number.isFinite(ms)) return '—';
  if (ms < 0) return `-${formatMs(-ms)}`;
  if (ms < 1000) return `${Math.round(ms)} ms`;
  if (ms < 60_000) return `${(ms / 1000).toFixed(1)} s`;
  const minutes = Math.floor(ms / 60_000);
  const seconds = Math.round((ms % 60_000) / 1000);
  return seconds ? `${minutes} min ${seconds} s` : `${minutes} min`;
}

/** Seconds as a clock, for players: `0:07`, `1:05`, `1:02:03`. */
export function formatClock(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds) || seconds < 0) return '0:00';
  const total = Math.floor(seconds);
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const mm = h ? String(m).padStart(2, '0') : String(m);
  return `${h ? `${h}:` : ''}${mm}:${String(s).padStart(2, '0')}`;
}

/** Plain number with thousands separators and up to `digits` decimals (`1,284`, `0.86`). */
export function formatNumber(n: number | null | undefined, digits = 2): string {
  if (n === null || n === undefined || !Number.isFinite(n)) return '—';
  return numberFormat(0, digits).format(n);
}

/** Fixed decimals, for scores and confidences (`formatFixed(0.8612, 2)` -> `0.86`). */
export function formatFixed(n: number | null | undefined, digits = 2): string {
  if (n === null || n === undefined || !Number.isFinite(n)) return '—';
  return numberFormat(digits, digits).format(n);
}

/** A ratio in [0, 1] as a percentage (`0.863` -> `86.3%`); pass `digits` 0 for `86%`. */
export function formatPercent(ratio: number | null | undefined, digits = 1): string {
  if (ratio === null || ratio === undefined || !Number.isFinite(ratio)) return '—';
  return `${numberFormat(0, digits).format(ratio * 100)}%`;
}

/** Compact big numbers for stat tiles: `1,284`, `12.9K`, `4.2M`. */
export function formatCompact(n: number | null | undefined): string {
  if (n === null || n === undefined || !Number.isFinite(n)) return '—';
  const abs = Math.abs(n);
  if (abs < 10_000) return numberFormat(0, 0).format(n);
  if (abs < 1_000_000) return `${numberFormat(0, 1).format(n / 1000)}K`;
  if (abs < 1_000_000_000) return `${numberFormat(0, 1).format(n / 1_000_000)}M`;
  return `${numberFormat(0, 1).format(n / 1_000_000_000)}B`;
}

/** Signed delta for stat tiles: `+3.2%`, `−120 ms` (a real minus sign). */
export function formatSigned(n: number, format: (abs: number) => string = (v) => formatNumber(v)): string {
  if (!Number.isFinite(n) || n === 0) return format(0);
  return `${n > 0 ? '+' : '−'}${format(Math.abs(n))}`;
}

function parseDate(iso: string | number | Date): Date | null {
  const d = iso instanceof Date ? iso : new Date(iso);
  return Number.isNaN(d.getTime()) ? null : d;
}

/** Relative time for lists: `just now`, `45 s ago`, `3 min ago`, `2 h ago`, `yesterday`,
 * `5 d ago`, then the date. `now` is injectable for tests. */
export function formatRelative(iso: string | number | Date, now: number = Date.now()): string {
  const d = parseDate(iso);
  if (!d) return '—';
  const diff = now - d.getTime();
  if (diff < 0) return formatDateTime(d);
  const s = Math.floor(diff / 1000);
  if (s < 10) return 'just now';
  if (s < 60) return `${s} s ago`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m} min ago`;
  const h = Math.floor(m / 60);
  if (h < 24) return `${h} h ago`;
  const days = Math.floor(h / 24);
  if (days === 1) return 'yesterday';
  if (days < 7) return `${days} d ago`;
  return formatDate(d);
}

const dateFmt = new Intl.DateTimeFormat('en-US', { month: 'short', day: 'numeric' });
const dateYearFmt = new Intl.DateTimeFormat('en-US', { month: 'short', day: 'numeric', year: 'numeric' });
const timeFmt = new Intl.DateTimeFormat('en-US', { hour: '2-digit', minute: '2-digit', hour12: false });
const timeSecFmt = new Intl.DateTimeFormat('en-US', {
  hour: '2-digit',
  minute: '2-digit',
  second: '2-digit',
  hour12: false,
});

/** `Oct 30` this year, `Oct 30, 2025` otherwise. */
export function formatDate(iso: string | number | Date, now: number = Date.now()): string {
  const d = parseDate(iso);
  if (!d) return '—';
  return d.getFullYear() === new Date(now).getFullYear() ? dateFmt.format(d) : dateYearFmt.format(d);
}

/** `14:05` (24 h); `withSeconds` for `14:05:33`. */
export function formatTime(iso: string | number | Date, withSeconds = false): string {
  const d = parseDate(iso);
  if (!d) return '—';
  return (withSeconds ? timeSecFmt : timeFmt).format(d);
}

/** `Oct 30, 14:05`. */
export function formatDateTime(iso: string | number | Date, now: number = Date.now()): string {
  const d = parseDate(iso);
  if (!d) return '—';
  return `${formatDate(d, now)}, ${formatTime(d)}`;
}

/** Cuts text to `max` characters on a word boundary and adds an ellipsis. */
export function truncate(text: string, max = 80): string {
  if (text.length <= max) return text;
  const cut = text.slice(0, max - 1);
  const space = cut.lastIndexOf(' ');
  return `${(space > max * 0.6 ? cut.slice(0, space) : cut).trimEnd()}…`;
}

/** `1 turn`, `3 turns`. */
export function pluralize(n: number, singular: string, plural = `${singular}s`): string {
  return `${formatNumber(n, 0)} ${n === 1 ? singular : plural}`;
}
