import { Link, isRouteErrorResponse, useRouteError } from 'react-router-dom';

import { Button } from '@/components/Button/Button';
import { EmptyState } from '@/components/EmptyState/EmptyState';

import styles from './RouteError.module.css';

/** The router's `errorElement`: a render error anywhere in the tree lands here instead of a
 * blank page. */
export function RouteError() {
  const error = useRouteError();
  const message = isRouteErrorResponse(error)
    ? `${error.status} ${error.statusText}`
    : error instanceof Error
      ? error.message
      : 'Something went wrong while rendering this page.';
  return (
    <main className={styles.page}>
      <EmptyState
        size="lg"
        tone="danger"
        title="This page broke"
        body={<span className="mono">{message}</span>}
        actions={
          <>
            <Button variant="primary" onClick={() => window.location.reload()}>
              Reload
            </Button>
            <Button onClick={() => window.location.assign('/')}>Back to Live call</Button>
          </>
        }
      />
    </main>
  );
}

/** Unknown paths inside the shell. */
export function NotFound() {
  return (
    <EmptyState
      size="lg"
      title="Nothing at this address"
      body="The page you asked for does not exist. The console has Live call, Calls, Evaluations and Knowledge."
      actions={
        <Link to="/">
          <Button variant="primary">Go to Live call</Button>
        </Link>
      }
    />
  );
}
