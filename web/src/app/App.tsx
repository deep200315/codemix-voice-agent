import { createBrowserRouter, RouterProvider } from 'react-router-dom';

import { ToastProvider } from '@/components/Toast/ToastProvider';

import { PROVIDER_FUTURE, ROUTER_FUTURE, routes } from './routes';

const router = createBrowserRouter(routes, { future: ROUTER_FUTURE });

export function App() {
  return (
    <ToastProvider>
      <RouterProvider router={router} future={PROVIDER_FUTURE} />
    </ToastProvider>
  );
}
