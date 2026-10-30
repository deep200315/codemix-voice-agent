import { afterEach, describe, expect, it, vi } from 'vitest';

import { ApiError, attrList, callAudioUrl, getCall, getChunks, listCalls, turnLatencyMs } from './api';

function jsonResponse(body: unknown, init: ResponseInit = {}): Response {
  return new Response(JSON.stringify(body), { status: 200, headers: { 'Content-Type': 'application/json' }, ...init });
}

describe('api', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('listCalls builds the query string and unwraps the envelope', async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ calls: [{ session_id: 'abc', turns: 2 }] }));
    vi.stubGlobal('fetch', fetchMock);

    const calls = await listCalls({ limit: 10, config: 'local_best' });

    expect(calls).toEqual([{ session_id: 'abc', turns: 2 }]);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toBe('/v1/calls?limit=10&config=local_best');
    expect((init.headers as Record<string, string>).Accept).toBe('application/json');
  });

  it('throws ApiError with the status and the server detail', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(jsonResponse({ detail: 'unknown call' }, { status: 404 })));

    const err = await getCall('nope').catch((e: unknown) => e);

    expect(err).toBeInstanceOf(ApiError);
    const apiErr = err as ApiError;
    expect(apiErr.status).toBe(404);
    expect(apiErr.detail).toBe('unknown call');
    expect(apiErr.url).toBe('/v1/calls/nope');
    expect(apiErr.message).toBe('404 unknown call');
  });

  it('getChunks skips the request for no ids and encodes the id list', async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ scenario: 'collections', chunks: [{ id: 'a#1' }] }));
    vi.stubGlobal('fetch', fetchMock);

    expect(await getChunks([])).toEqual([]);
    expect(fetchMock).not.toHaveBeenCalled();

    const chunks = await getChunks(['a#1', 'b#2'], { config: 'baseline' });
    expect(chunks).toEqual([{ id: 'a#1' }]);
    expect(fetchMock.mock.calls[0]?.[0]).toBe('/v1/kb?config=baseline&ids=a%231%2Cb%232');
  });

  it('callAudioUrl encodes its parts', () => {
    expect(callAudioUrl('s1', 't/1', 'agent')).toBe('/v1/calls/s1/audio/t%2F1/agent');
  });

  it('helpers read traces and attributes', () => {
    expect(turnLatencyMs({ trace: null, stage_ms: { asr: 100, llm: 250.5 } })).toBe(350.5);
    expect(turnLatencyMs({ trace: { trace_id: 't', spans: [], total_ms: 42 }, stage_ms: { asr: 100 } })).toBe(42);
    const span = { stage: 'rag' as const, ms: 1, cold: false, model_version: null, attributes: { chunk_ids: '["a#1", "b#2"]', scores: '0.9, 0.8', k: 4 } };
    expect(attrList(span, 'chunk_ids')).toEqual(['a#1', 'b#2']);
    expect(attrList(span, 'scores')).toEqual(['0.9', '0.8']);
    expect(attrList(span, 'k')).toEqual([4]);
    expect(attrList(span, 'missing')).toEqual([]);
  });
});
