import { describe, expect, it } from 'vitest';

import { ApiError, type Chunk } from '@/lib/api';

import { bestScore, docIdOf, errorMessage, groupChunks, humanizeDocId, queryTerms, relativeScore, splitChunkText } from './kbModel';

function chunk(id: string, source: string, text: string, score: number | null = null): Chunk {
  return { id, source, text, score };
}

describe('kbModel', () => {
  it('splitChunkText separates the heading path from the body', () => {
    expect(splitChunkText('Late payment charges > Grace period\n\nThe fee applies after 3 days.\n\nIt is capped.')).toEqual({
      crumbs: ['Late payment charges', 'Grace period'],
      body: 'The fee applies after 3 days.\n\nIt is capped.',
    });
    expect(splitChunkText('Late payment charges\n\nA late fee applies when an EMI is missed.')).toEqual({
      crumbs: ['Late payment charges'],
      body: 'A late fee applies when an EMI is missed.',
    });
    // a first paragraph that reads like a sentence is body, not a heading
    expect(splitChunkText('Borrowers can pay in parts.\n\nThe rest is due later.')).toEqual({
      crumbs: [],
      body: 'Borrowers can pay in parts.\n\nThe rest is due later.',
    });
    expect(splitChunkText('  Only one paragraph here  ')).toEqual({ crumbs: [], body: 'Only one paragraph here' });
  });

  it('groupChunks keeps KB order, counts and titles each document', () => {
    const docs = groupChunks([
      chunk('late_fees#0', 'kb/late_fees.md', 'Late payment charges\n\nA late fee applies when an EMI is missed.'),
      chunk('late_fees#1', 'kb/late_fees.md', 'Late payment charges > How much the late fee is\n\n2% of the EMI.'),
      chunk('late_fees#2', 'kb/late_fees.md', 'Late payment charges > Can the late fee be waived\n\nOnce a year.'),
      chunk('partial_payments#0', 'kb/partial_payments.md', 'Partial payments\n\nPart of an EMI can be paid.'),
      chunk('partial_payments#1', 'kb/partial_payments.md', 'Partial payments > Credit score > Reporting\n\nReported monthly.'),
      chunk('partial_payments#2', 'kb/partial_payments.md', 'Partial payments > Credit score > Reporting\n\nStill reported.'),
    ]);

    expect(docs.map((d) => [d.source, d.docId, d.title, d.chunks.length])).toEqual([
      ['kb/late_fees.md', 'late_fees', 'Late payment charges', 3],
      ['kb/partial_payments.md', 'partial_payments', 'Partial payments', 3],
    ]);
    expect(docs[0]?.sections).toEqual(['How much the late fee is', 'Can the late fee be waived']);
    // deepest crumb, de-duplicated
    expect(docs[1]?.sections).toEqual(['Reporting']);
  });

  it('groupChunks falls back to the doc id when a chunk has no source or heading', () => {
    const [doc] = groupChunks([chunk('wrong_debit-disputes#0', '', 'Refunds take 7 days.')]);
    expect(doc).toMatchObject({ source: 'wrong_debit-disputes', docId: 'wrong_debit-disputes', title: 'Wrong debit disputes', sections: [] });
  });

  it('ids and titles', () => {
    expect(docIdOf('late_fees#12')).toBe('late_fees');
    expect(docIdOf('policies/late_fees#3')).toBe('policies/late_fees');
    expect(docIdOf('no-hash')).toBe('no-hash');
    expect(humanizeDocId('policies/wrong_debit-disputes')).toBe('Wrong debit disputes');
  });

  it('queryTerms keeps distinct words of three or more characters', () => {
    expect(queryTerms('Late fee, late FEE waiver? ee')).toEqual(['late', 'fee', 'waiver']);
    expect(queryTerms('   ')).toEqual([]);
  });

  it('scores are relative to the best of the set', () => {
    const results = [chunk('a#0', 'kb/a.md', 'x', 0.8), chunk('b#0', 'kb/b.md', 'y', 0.4), chunk('c#0', 'kb/c.md', 'z', null)];
    expect(bestScore(results)).toBe(0.8);
    expect(bestScore([chunk('c#0', 'kb/c.md', 'z')])).toBeNull();
    expect(relativeScore(0.4, 0.8)).toBe(0.5);
    expect(relativeScore(0.8, 0.8)).toBe(1);
    expect(relativeScore(-0.2, 0.8)).toBe(0);
    expect(relativeScore(0.5, 0)).toBe(0);
    expect(relativeScore(null, 0.8)).toBe(0);
  });

  it('errorMessage prefers the server detail', () => {
    expect(errorMessage(new ApiError(503, "retriever of 'baseline' unavailable", '/v1/kb'))).toBe("retriever of 'baseline' unavailable");
    expect(errorMessage(new TypeError('Failed to fetch'))).toBe('The server is unreachable.');
    expect(errorMessage(new Error('boom'))).toBe('boom');
    expect(errorMessage(undefined)).toBe('Unknown error');
  });
});
