import { History, RefreshCw, Search } from 'lucide-react';
import { type KeyboardEvent as ReactKeyboardEvent, type MouseEvent as ReactMouseEvent, type ReactNode, useCallback, useEffect, useMemo, useState } from 'react';
import { Link, useNavigate, useSearchParams } from 'react-router-dom';

import { PageHeader } from '@/app/PageHeader';
import { Button, Card, Chip, type Column, EmptyState, IconButton, Select, type SelectOption, Skeleton, StatTile, Table, useToast } from '@/components';
import { SearchInput } from '@/components/SearchInput/SearchInput';
import { type CallSummary, listCalls, listConfigs, ROUTES } from '@/lib/api';
import { LANG_LABELS, TOTAL_BUDGET_MS } from '@/lib/colors';
import { cx } from '@/lib/cx';
import { formatDateTime, formatMs, formatNumber, formatRelative, formatTime, pluralize } from '@/lib/format';
import { shortId } from '@/lib/ids';

import { FLAG_LABELS, FLAG_ORDER, matchesCall, summarizeCalls, totalFlags } from './callModel';
import styles from './CallsPage.module.css';
import { describeError } from './describeError';
import { FlagChips } from './FlagChips';
import { useMediaQuery } from './useMediaQuery';
import { useRequest } from './useRequest';

/** Calls fetched at once; "Load more" asks the server for the next hundred on top. */
const PAGE_SIZE = 100;
/** Relative times ("3 min ago") re-render this often. */
const CLOCK_MS = 30_000;
const NO_CALLS: CallSummary[] = [];

function callPath(call: CallSummary): string {
  return `/calls/${encodeURIComponent(call.session_id)}`;
}

/** `3 small · 1 human`, in route order. */
function routeSummary(call: CallSummary): string {
  return ROUTES.filter((r) => (call.routes[r] ?? 0) > 0)
    .map((r) => `${call.routes[r]} ${r}`)
    .join(' · ');
}

function TimeCell({ call }: { call: CallSummary }) {
  const lastTurn = formatTime(call.last_at);
  const title = `Started ${formatDateTime(call.started_at)}${lastTurn === formatTime(call.started_at) ? '' : `, last turn ${lastTurn}`}`;
  return (
    <div className={styles.stack} title={title}>
      <span>{formatRelative(call.started_at)}</span>
      <span className={styles.sub}>{formatTime(call.started_at)}</span>
    </div>
  );
}

function CallerCell({ call, showSystem }: { call: CallSummary; showSystem: boolean }) {
  const routes = routeSummary(call);
  return (
    <div className={styles.stack}>
      {/* A real link, so middle-click and "open in new tab" work; the row carries the tab stop. */}
      <Link to={callPath(call)} className={styles.callerLink} tabIndex={-1}>
        {call.first_caller_text || <span className={styles.faint}>No speech transcribed</span>}
      </Link>
      <span className={cx(styles.sub, 'mono')}>
        {shortId(call.session_id)}
        {showSystem && ` · ${call.config_name}`}
        {routes && ` · ${routes}`}
      </span>
    </div>
  );
}

function LatencyCell({ call }: { call: CallSummary }) {
  const perTurn = call.turns ? call.total_ms / call.turns : 0;
  return (
    <div className={styles.stack} title={`${formatMs(call.total_ms)} over ${pluralize(call.turns, 'turn')}; the budget is ${formatMs(TOTAL_BUDGET_MS)} per turn`}>
      <span className={cx(perTurn > TOTAL_BUDGET_MS && styles.over)}>{formatMs(call.total_ms)}</span>
      <span className={styles.sub}>{formatMs(perTurn)} / turn</span>
    </div>
  );
}

interface ColumnOptions {
  /** Under 1200px there is no room for System and Language beside the caller line (the sidebar
   * is still 232px wide); the system moves into the caller's subline. */
  compact: boolean;
  /** Under 1000px (the icon rail) Turns goes too; the latency cell still says "/ turn". */
  narrow: boolean;
}

/** The columns that fit: the table lays out with fixed widths, so columns are chosen here per
 * breakpoint rather than hidden with CSS. The caller line takes whatever is left. */
function buildColumns({ compact, narrow }: ColumnOptions): Column<CallSummary>[] {
  const columns: Column<CallSummary>[] = [
    { key: 'time', header: 'Time', width: '104px', sortValue: (c) => Date.parse(c.started_at), render: (c) => <TimeCell call={c} /> },
    { key: 'caller', header: 'Caller', render: (c) => <CallerCell call={c} showSystem={compact} /> },
  ];
  if (!compact) {
    columns.push(
      { key: 'system', header: 'System', width: '128px', mono: true, sortValue: (c) => c.config_name, render: (c) => c.config_name },
      {
        key: 'lang',
        header: 'Language',
        width: '104px',
        sortValue: (c) => c.lang ?? '',
        render: (c) => (c.lang ? <Chip size="sm">{LANG_LABELS[c.lang]}</Chip> : <span className={styles.faint}>—</span>),
      },
    );
  }
  if (!narrow) {
    columns.push({ key: 'turns', header: 'Turns', width: '84px', align: 'right', mono: true, sortValue: (c) => c.turns, render: (c) => formatNumber(c.turns, 0) });
  }
  columns.push(
    { key: 'latency', header: 'Latency', width: '120px', align: 'right', mono: true, sortValue: (c) => c.total_ms, render: (c) => <LatencyCell call={c} /> },
    { key: 'flags', header: 'Flags', width: '176px', wrap: true, sortValue: (c) => totalFlags(c.flags), render: (c) => <FlagChips flags={c.flags} /> },
  );
  return columns;
}

/** `/calls`: every logged call as a table, with a system filter (server side) and a text filter
 * (client side) kept in the URL so a filtered view can be shared and survives back navigation. */
export function CallsPage() {
  const navigate = useNavigate();
  const { error: toastError } = useToast();
  const [params, setParams] = useSearchParams();
  const config = params.get('config') ?? '';
  const q = params.get('q') ?? '';
  const [limit, setLimit] = useState(PAGE_SIZE);
  const compact = useMediaQuery('(max-width: 1199px)');
  const narrow = useMediaQuery('(max-width: 999px)');
  const columns = useMemo(() => buildColumns({ compact, narrow }), [compact, narrow]);

  const loadCalls = useCallback((signal: AbortSignal) => listCalls({ limit, config: config || undefined }, { signal }), [limit, config]);
  const calls = useRequest(loadCalls);
  const loadConfigs = useCallback((signal: AbortSignal) => listConfigs({ signal }), []);
  const configs = useRequest(loadConfigs);

  // A toast per failed request, on top of the inline state in the table.
  useEffect(() => {
    if (calls.error !== undefined) toastError('Could not load calls', calls.error);
  }, [calls.error, toastError]);

  // Keep "3 min ago" honest while the page stays open.
  const [, setClock] = useState(0);
  useEffect(() => {
    const id = window.setInterval(() => setClock((n) => n + 1), CLOCK_MS);
    return () => window.clearInterval(id);
  }, []);

  const loaded = calls.data ?? NO_CALLS;
  const rows = useMemo(() => loaded.filter((c) => matchesCall(c, q)), [loaded, q]);
  const stats = useMemo(() => summarizeCalls(rows), [rows]);
  const filtered = q.trim() !== '';
  const showSkeletons = calls.loading && calls.data === undefined;
  const canLoadMore = loaded.length >= limit;

  // The server's configs, plus any name the log mentions (a config since removed still has calls).
  const systemOptions = useMemo<SelectOption[]>(() => {
    const names = new Set<string>(Array.isArray(configs.data?.configs) ? configs.data.configs.map((c) => c.name) : []);
    for (const call of loaded) names.add(call.config_name);
    if (config) names.add(config);
    return [{ value: '', label: 'All systems' }, ...[...names].sort().map((name) => ({ value: name, label: name }))];
  }, [configs.data, loaded, config]);

  const setParam = (key: 'q' | 'config', value: string) => {
    setParams(
      (prev) => {
        const next = new URLSearchParams(prev);
        if (value) next.set(key, value);
        else next.delete(key);
        return next;
      },
      { replace: true },
    );
  };

  const clearFilters = () => {
    setParams(new URLSearchParams(), { replace: true });
    setLimit(PAGE_SIZE);
  };

  const openCall = (call: CallSummary, event: ReactMouseEvent | ReactKeyboardEvent) => {
    // The caller link inside the row navigates by itself.
    if (event.target instanceof Element && event.target.closest('a')) return;
    navigate(callPath(call));
  };

  const flagBreakdown = FLAG_ORDER.filter((name) => stats.flags[name] > 0)
    .map((name) => `${stats.flags[name]} ${FLAG_LABELS[name].toLowerCase()}`)
    .join(' · ');

  let emptyState: ReactNode;
  if (calls.error !== undefined) {
    emptyState = (
      <EmptyState size="sm" tone="danger" title="Could not load calls" body={describeError(calls.error)} actions={<Button onClick={calls.reload}>Retry</Button>} />
    );
  } else if (filtered || config) {
    emptyState = (
      <EmptyState
        size="sm"
        icon={<Search />}
        title="No matching calls"
        body={filtered ? `Nothing matches “${q.trim()}”${config ? ` on ${config}` : ''}.` : `No calls on ${config} yet.`}
        actions={<Button onClick={clearFilters}>Clear filters</Button>}
      />
    );
  } else {
    emptyState = (
      <EmptyState
        size="sm"
        icon={<History />}
        title="No calls yet"
        body="Calls appear here as soon as the agent serves a turn, spoken or typed."
        actions={
          <Button variant="primary" onClick={() => navigate('/')}>
            Start a call
          </Button>
        }
      />
    );
  }

  const scope = config ? ` on ${config}` : '';
  const footerText =
    loaded.length === 0
      ? `No calls${scope}`
      : filtered
        ? `${formatNumber(rows.length, 0)} of ${pluralize(loaded.length, 'call')} match`
        : canLoadMore
          ? `Newest ${formatNumber(loaded.length, 0)} calls${scope}`
          : `${pluralize(loaded.length, 'call')}${scope}, newest first`;

  return (
    <div className={styles.page}>
      <PageHeader
        title="Calls"
        subtitle="Every logged call, newest first, with its turns, latency and flags."
        actions={
          <>
            <SearchInput
              size="sm"
              className={styles.search}
              aria-label="Filter calls"
              placeholder="Filter by caller text, id or system"
              value={q}
              onChange={(value) => setParam('q', value)}
              shortcutKey="/"
            />
            <Select
              size="sm"
              aria-label="System"
              value={config}
              options={systemOptions}
              onChange={(e) => {
                setParam('config', e.currentTarget.value);
                setLimit(PAGE_SIZE);
              }}
            />
            <IconButton label="Refresh" variant="secondary" onClick={calls.reload} disabled={calls.loading}>
              <RefreshCw className={cx(calls.loading && styles.spinning)} />
            </IconButton>
          </>
        }
      />

      <div className={styles.stats} aria-busy={calls.loading || undefined}>
        <StatTile
          size="sm"
          tone="accent"
          label={filtered ? 'Matching calls' : 'Calls'}
          value={showSkeletons ? <Skeleton width={48} height={26} /> : formatNumber(stats.calls, 0)}
          hint={filtered ? `of ${formatNumber(loaded.length, 0)} loaded` : canLoadMore ? `newest ${formatNumber(limit, 0)}` : undefined}
        />
        <StatTile
          size="sm"
          label="Turns"
          value={showSkeletons ? <Skeleton width={48} height={26} /> : formatNumber(stats.turns, 0)}
          hint={stats.calls ? `${formatNumber(stats.turns / stats.calls, 1)} per call` : undefined}
        />
        <StatTile
          size="sm"
          label="Latency per turn"
          tone={stats.avgTurnMs > TOTAL_BUDGET_MS ? 'warn' : 'default'}
          value={showSkeletons ? <Skeleton width={64} height={26} /> : formatMs(stats.turns ? stats.avgTurnMs : null)}
          hint={`budget ${formatMs(TOTAL_BUDGET_MS)}`}
        />
        <StatTile
          size="sm"
          label="Flagged calls"
          value={showSkeletons ? <Skeleton width={48} height={26} /> : formatNumber(stats.flagged, 0)}
          hint={stats.flagged ? flagBreakdown : stats.calls ? 'no flags raised' : undefined}
        />
      </div>

      <Card
        padding="none"
        className={cx(calls.stale && styles.stale)}
        footer={
          <div className={styles.footer}>
            <span>{showSkeletons ? 'Loading calls…' : footerText}</span>
            {canLoadMore && (
              <Button size="sm" variant="ghost" loading={calls.loading && !showSkeletons} onClick={() => setLimit((n) => n + PAGE_SIZE)}>
                Load more
              </Button>
            )}
          </div>
        }
      >
        <Table<CallSummary>
          caption="Logged calls"
          columns={columns}
          rows={rows}
          rowKey={(c) => c.session_id}
          onRowClick={openCall}
          loading={showSkeletons}
          loadingRows={6}
          defaultSort={{ key: 'time', direction: 'desc' }}
          emptyState={emptyState}
        />
      </Card>
    </div>
  );
}
