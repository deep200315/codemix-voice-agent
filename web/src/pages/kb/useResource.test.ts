import { act, renderHook } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import { useResource } from './useResource';

interface Deferred {
  resolve: (value: string) => void;
  reject: (error: unknown) => void;
}

interface Props {
  key: string | null;
  within?: string;
}

describe('useResource', () => {
  it('derives loading from the key, keeps data within a token and ignores superseded answers', async () => {
    const calls: Deferred[] = [];
    // one stable loader: every call hands back a promise the test settles
    const load = () =>
      new Promise<string>((resolve, reject) => {
        calls.push({ resolve, reject });
      });
    const settle = async (index: number, value: string) => {
      await act(async () => {
        calls[index]?.resolve(value);
        await Promise.resolve();
      });
    };

    const initialProps: Props = { key: 'a', within: 'x' };
    const { result, rerender } = renderHook(({ key, within }: Props) => useResource(key, load, within), { initialProps });
    expect(result.current).toMatchObject({ status: 'loading', data: null, loading: true });
    expect(calls).toHaveLength(1);

    await settle(0, 'A');
    expect(result.current).toMatchObject({ status: 'ready', data: 'A', loading: false });

    // a new key under the same token keeps the previous answer while loading
    rerender({ key: 'b', within: 'x' });
    expect(result.current).toMatchObject({ status: 'loading', data: 'A', loading: true });
    await settle(1, 'B');
    expect(result.current).toMatchObject({ status: 'ready', data: 'B' });

    // another token drops it
    rerender({ key: 'c', within: 'y' });
    expect(result.current).toMatchObject({ status: 'loading', data: null });

    // the answer for a key that was superseded before it settled is ignored
    rerender({ key: 'd', within: 'y' });
    expect(calls).toHaveLength(4);
    await settle(2, 'C');
    expect(result.current).toMatchObject({ status: 'loading', data: null });
    await settle(3, 'D');
    expect(result.current).toMatchObject({ status: 'ready', data: 'D' });

    // null loads nothing
    rerender({ key: null, within: 'y' });
    expect(result.current).toMatchObject({ status: 'idle', data: null, loading: false });
    expect(calls).toHaveLength(4);
  });

  it('reports errors and reloads the same key on demand', async () => {
    const calls: Deferred[] = [];
    const load = () =>
      new Promise<string>((resolve, reject) => {
        calls.push({ resolve, reject });
      });
    const { result } = renderHook(() => useResource('a', load));

    await act(async () => {
      calls[0]?.reject(new Error('boom'));
      await Promise.resolve();
    });
    expect(result.current.status).toBe('error');
    expect(result.current.error).toBeInstanceOf(Error);

    act(() => result.current.reload());
    expect(result.current).toMatchObject({ status: 'loading', error: null });
    expect(calls).toHaveLength(2);

    await act(async () => {
      calls[1]?.resolve('A');
      await Promise.resolve();
    });
    expect(result.current).toMatchObject({ status: 'ready', data: 'A', error: null });
  });
});
