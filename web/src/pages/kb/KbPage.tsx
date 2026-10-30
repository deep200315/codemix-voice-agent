import { BookOpen, ChevronsDownUp, ChevronsUpDown, RefreshCw } from 'lucide-react';
import { useCallback, useEffect, useMemo, useState } from 'react';

import { useSelectedConfig } from '@/app/consoleState';
import { PageHeader } from '@/app/PageHeader';
import { Button } from '@/components/Button/Button';
import { Card } from '@/components/Card/Card';
import { Chip } from '@/components/Chip/Chip';
import { EmptyState } from '@/components/EmptyState/EmptyState';
import { IconButton } from '@/components/IconButton/IconButton';
import { SearchInput } from '@/components/SearchInput/SearchInput';
import { Select } from '@/components/Select/Select';
import { Skeleton } from '@/components/Skeleton/Skeleton';
import { useToast } from '@/components/Toast/useToast';
import { type ConfigListing, type KbListing, listConfigs, listKb, searchKb } from '@/lib/api';
import { cx } from '@/lib/cx';
import { pluralize } from '@/lib/format';

import { DocumentList } from './DocumentList';
import styles from './KbPage.module.css';
import { errorMessage, groupChunks, queryTerms } from './kbModel';
import { SearchResults } from './SearchResults';
import { useDebouncedValue } from './useDebouncedValue';
import { useResource } from './useResource';

const DEBOUNCE_MS = 300;
/** After this long, the search tells the user the retriever is probably being built. */
const SLOW_SEARCH_MS = 2500;
const DEFAULT_K = 6;
const K_OPTIONS = [4, 6, 8, 12].map((k) => ({ value: String(k), label: `Top ${k}` }));

/** `/kb`: the scenario's chunks by source document, and what the retriever returns for a
 * query (web/DESIGN.md "Knowledge"). */
export function KbPage() {
  const { error: toastError } = useToast();
  const [selected, setSelected] = useSelectedConfig();

  // The systems; the page follows the shared selection and falls back to the server default.
  const loadConfigs = useCallback((signal: AbortSignal) => listConfigs({ signal }), []);
  const configs = useResource<ConfigListing>('configs', loadConfigs);
  const listing = configs.data;
  const selectedKnown = listing !== null && selected !== null && listing.configs.some((c) => c.name === selected);
  const effective = listing === null ? null : selectedKnown ? selected : listing.default;
  const current = listing?.configs.find((c) => c.name === effective);

  useEffect(() => {
    // adopt the server default (or drop a stale stored name) so the sidebar shows the same system
    if (listing !== null && !selectedKnown) setSelected(listing.default);
  }, [listing, selectedKnown, setSelected]);

  // The knowledge base. `''` asks for the server default when the systems could not be listed.
  const kbConfig = configs.status === 'ready' ? effective : configs.status === 'error' ? '' : null;
  const loadKb = useCallback((signal: AbortSignal) => listKb({ config: kbConfig || undefined }, { signal }), [kbConfig]);
  const kb = useResource<KbListing>(kbConfig === null ? null : `kb:${kbConfig}`, loadKb);
  const documents = useMemo(() => (kb.data ? groupChunks(kb.data.chunks) : []), [kb.data]);

  // Search: the field is immediate, the request waits for the debounce and the system.
  const [query, setQuery] = useState('');
  const [k, setK] = useState(DEFAULT_K);
  const debounced = useDebouncedValue(query, DEBOUNCE_MS);
  const searching = query.trim().length > 0;
  const q = debounced.trim();
  const searchKey = searching && q && kbConfig !== null ? JSON.stringify([kbConfig, q, k]) : null;
  const loadSearch = useCallback((signal: AbortSignal) => searchKb(q, { config: kbConfig || undefined, k }, { signal }), [q, kbConfig, k]);
  const search = useResource<KbListing>(searchKey, loadSearch, kbConfig ?? undefined);
  const searchPending = searching && (query.trim() !== q || searchKey === null || search.loading);
  const terms = useMemo(() => queryTerms(q), [q]);

  const [slowKey, setSlowKey] = useState<string | null>(null);
  useEffect(() => {
    if (searchKey === null || !search.loading) return;
    const timer = setTimeout(() => setSlowKey(searchKey), SLOW_SEARCH_MS);
    return () => clearTimeout(timer);
  }, [searchKey, search.loading]);
  const slow = search.loading && slowKey === searchKey;

  useEffect(() => {
    if (configs.error) toastError('Could not load the systems', configs.error);
  }, [configs.error, toastError]);
  useEffect(() => {
    if (kb.error) toastError('Could not load the knowledge base', kb.error);
  }, [kb.error, toastError]);
  useEffect(() => {
    if (search.error) toastError('Search failed', search.error);
  }, [search.error, toastError]);

  // Expanded documents, by source.
  const [expanded, setExpanded] = useState<ReadonlySet<string>>(() => new Set());
  const toggle = (source: string) => {
    setExpanded((prev) => {
      const next = new Set(prev);
      if (!next.delete(source)) next.add(source);
      return next;
    });
  };
  const allExpanded = documents.length > 0 && documents.every((d) => expanded.has(d.source));
  const noneExpanded = !documents.some((d) => expanded.has(d.source));

  const reload = () => {
    kb.reload();
    if (searchKey !== null) search.reload();
  };

  const systemOptions = listing?.configs.map((c) => ({ value: c.name, label: c.name })) ?? [];
  const resultCount = search.data?.chunks.length ?? 0;

  return (
    <>
      <PageHeader
        title="Knowledge"
        subtitle="The scenario's chunks by source document, and what the retriever returns for a query."
        actions={
          <>
            <Select
              size="sm"
              aria-label="System"
              title={current?.description || undefined}
              value={effective ?? ''}
              options={systemOptions}
              placeholder={listing === null ? (configs.status === 'error' ? 'Systems unavailable' : 'Loading systems…') : undefined}
              disabled={listing === null}
              prefix={
                <span
                  className={cx(styles.loadedDot, current?.loaded && styles.loaded)}
                  title={current ? (current.loaded ? 'Pipeline loaded' : 'Pipeline not loaded yet') : undefined}
                />
              }
              onChange={(e) => setSelected(e.currentTarget.value)}
            />
            <IconButton label="Reload" variant="secondary" onClick={reload} disabled={kbConfig === null}>
              <RefreshCw />
            </IconButton>
          </>
        }
      />

      <div className={styles.toolbar}>
        <SearchInput
          className={styles.search}
          block
          value={query}
          onChange={setQuery}
          loading={searchPending}
          shortcutKey="/"
          aria-label="Search the knowledge base"
          placeholder="Search the knowledge base…"
        />
        <Select size="sm" aria-label="Results to return" value={String(k)} options={K_OPTIONS} onChange={(e) => setK(Number(e.currentTarget.value))} />
        <div className={styles.tools}>
          <Button variant="ghost" size="sm" icon={<ChevronsUpDown />} onClick={() => setExpanded(new Set(documents.map((d) => d.source)))} disabled={searching || allExpanded}>
            Expand all
          </Button>
          <Button variant="ghost" size="sm" icon={<ChevronsDownUp />} onClick={() => setExpanded(new Set())} disabled={searching || noneExpanded}>
            Collapse all
          </Button>
        </div>
      </div>

      <p className={styles.meta} aria-live="polite">
        {searching ? (
          searchPending ? (
            <span>Searching for “{query.trim()}”…</span>
          ) : search.error ? (
            <span>Search failed for “{q}”.</span>
          ) : search.data ? (
            <>
              <span className={styles.count}>
                <strong>{pluralize(resultCount, 'result')}</strong> for “{q}”
              </span>
              {resultCount > 1 && <span className={styles.hint}>bars are relative to the best score</span>}
            </>
          ) : null
        ) : kb.data ? (
          <>
            <span className={styles.count}>
              <strong>{pluralize(kb.data.chunks.length, 'chunk')}</strong> in <strong>{pluralize(documents.length, 'document')}</strong>
            </span>
            <Chip size="sm">scenario {kb.data.scenario}</Chip>
          </>
        ) : kb.status === 'error' ? null : (
          <Skeleton width={200} />
        )}
      </p>

      {searching ? (
        <SearchResults
          query={q}
          results={search.data?.chunks ?? null}
          documents={documents}
          terms={terms}
          loading={searchPending}
          slow={slow}
          error={search.error}
          k={k}
          onRetry={search.reload}
        />
      ) : kb.status === 'error' ? (
        <EmptyState
          size="lg"
          tone="danger"
          icon={<BookOpen />}
          title="Could not load the knowledge base"
          body={errorMessage(kb.error)}
          actions={
            <Button variant="primary" onClick={kb.reload}>
              Retry
            </Button>
          }
        />
      ) : kb.data === null ? (
        <DocumentsSkeleton />
      ) : documents.length === 0 ? (
        <EmptyState
          size="lg"
          icon={<BookOpen />}
          title="No knowledge yet"
          body={`The scenario “${kb.data.scenario}” has no markdown documents under kb/, so the agent has nothing to cite.`}
        />
      ) : (
        <DocumentList documents={documents} expanded={expanded} onToggle={toggle} />
      )}
    </>
  );
}

function DocumentsSkeleton() {
  return (
    <Card padding="none" aria-busy="true" aria-label="Loading documents">
      <ul className={styles.skeletonList} aria-hidden="true">
        {Array.from({ length: 5 }, (_, i) => (
          <li key={i} className={styles.skeletonRow}>
            <Skeleton width={16} height={16} />
            <div className={styles.skeletonText}>
              <Skeleton width={i % 2 ? '38%' : '52%'} />
              <Skeleton width={i % 2 ? '60%' : '46%'} height={12} />
            </div>
            <Skeleton width={64} height={20} radius={999} />
          </li>
        ))}
      </ul>
    </Card>
  );
}
