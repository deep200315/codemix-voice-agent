import { describe, expect, it } from 'vitest';

import { formatClock, formatCompact, formatFixed, formatMs, formatPercent, formatRelative, formatSigned, pluralize, truncate } from './format';

describe('format', () => {
  it('formatMs picks ms, seconds and minutes', () => {
    expect(formatMs(412)).toBe('412 ms');
    expect(formatMs(412.4)).toBe('412 ms');
    expect(formatMs(1900)).toBe('1.9 s');
    expect(formatMs(1480)).toBe('1.5 s');
    expect(formatMs(65_000)).toBe('1 min 5 s');
    expect(formatMs(120_000)).toBe('2 min');
    expect(formatMs(null)).toBe('—');
    expect(formatMs(Number.NaN)).toBe('—');
  });

  it('formatClock is m:ss', () => {
    expect(formatClock(7)).toBe('0:07');
    expect(formatClock(65.9)).toBe('1:05');
    expect(formatClock(3723)).toBe('1:02:03');
    expect(formatClock(Number.POSITIVE_INFINITY)).toBe('0:00');
  });

  it('formatRelative buckets by age', () => {
    const now = Date.parse('2026-10-30T12:00:00Z');
    const at = (secondsAgo: number) => new Date(now - secondsAgo * 1000).toISOString();
    expect(formatRelative(at(3), now)).toBe('just now');
    expect(formatRelative(at(45), now)).toBe('45 s ago');
    expect(formatRelative(at(3 * 60), now)).toBe('3 min ago');
    expect(formatRelative(at(2 * 3600), now)).toBe('2 h ago');
    expect(formatRelative(at(30 * 3600), now)).toBe('yesterday');
    expect(formatRelative(at(5 * 86400), now)).toBe('5 d ago');
    expect(formatRelative(at(30 * 86400), now)).toMatch(/^Sep 30/);
    expect(formatRelative('garbage', now)).toBe('—');
  });

  it('number helpers', () => {
    expect(formatPercent(0.8634)).toBe('86.3%');
    expect(formatPercent(0.8634, 0)).toBe('86%');
    expect(formatFixed(0.8612, 2)).toBe('0.86');
    expect(formatCompact(1284)).toBe('1,284');
    expect(formatCompact(12_900)).toBe('12.9K');
    expect(formatCompact(4_200_000)).toBe('4.2M');
    expect(formatSigned(3.2, (v) => `${v}%`)).toBe('+3.2%');
    expect(formatSigned(-120, (v) => formatMs(v))).toBe('−120 ms');
    expect(pluralize(1, 'turn')).toBe('1 turn');
    expect(pluralize(3, 'turn')).toBe('3 turns');
  });

  it('truncate cuts on a word boundary', () => {
    expect(truncate('short', 10)).toBe('short');
    expect(truncate('the quick brown fox jumps', 16)).toBe('the quick brown…');
  });
});
