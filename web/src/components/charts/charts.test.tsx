import { act, fireEvent, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';

import { formatPercent } from '@/lib/format';

import { BarChart } from './BarChart';
import { GroupedBarChart } from './GroupedBarChart';
import { estimateTextWidth, niceMax, ticks, truncateToWidth } from './scale';
import { StackedBar } from './StackedBar';

const pct1 = (v: number) => formatPercent(v, 1);

describe('scale', () => {
  it('rounds the axis end to a clean number and ticks from zero', () => {
    expect(niceMax(1.36, 4)).toBe(1.5);
    expect(niceMax(1950, 5)).toBe(2000);
    expect(ticks(1.5, 4)).toEqual([0, 0.5, 1, 1.5]);
    expect(ticks(0)).toEqual([0, 1]);
  });

  it('estimates and truncates text by the known fonts', () => {
    expect(estimateTextWidth('abcd', 10)).toBeCloseTo(22);
    expect(truncateToWidth('local_mlx_routed_shared', 60, 12.5)).toMatch(/…$/);
    expect(truncateToWidth('short', 600)).toBe('short');
  });
});

describe('BarChart', () => {
  const data = [
    { key: 'baseline', label: 'baseline', value: 1.3619, detail: [{ label: 'Scoring WER', value: '129.3%' }] },
    { key: 'lora', label: 'asr_hf_whisper_lora', value: 0.453 },
    { key: 'none', label: 'no data', value: null },
  ];

  it('renders an accessible title, a row per datum with its value, and a table twin', () => {
    render(<BarChart title="WER per system" valueLabel="WER" data={data} valueFormat={pct1} emphasisKey="lora" references={[{ value: 1, label: '100%' }]} />);

    expect(screen.getByRole('group', { name: 'WER per system' })).toBeInTheDocument();
    expect(screen.getByLabelText('baseline: 136.2%')).toBeInTheDocument();
    expect(screen.getByLabelText('asr_hf_whisper_lora: 45.3%')).toBeInTheDocument();
    expect(screen.getByLabelText('no data: —')).toBeInTheDocument();
    // the reference label and the 100% axis tick
    expect(screen.getAllByText('100%').length).toBeGreaterThanOrEqual(1);
    expect(screen.getByRole('group', { name: 'WER per system' }).querySelector('text.referenceLabel')).toHaveTextContent('100%');

    const table = screen.getByRole('table', { name: 'WER per system' });
    const rows = within(table).getAllByRole('row');
    expect(rows).toHaveLength(4);
    expect(within(rows[1] as HTMLElement).getByText('136.2%')).toBeInTheDocument();
    expect(within(table).getByRole('columnheader', { name: 'WER' })).toBeInTheDocument();
  });

  it('paints the emphasised bar in the accent and the rest in gray', () => {
    render(<BarChart title="WER" data={data} emphasisKey="lora" />);
    const svg = screen.getByRole('group', { name: 'WER' });
    const paths = Array.from(svg.querySelectorAll('path[fill]'));
    expect(paths.map((p) => p.getAttribute('fill'))).toEqual(['var(--text-faint)', 'var(--accent)']);
  });

  it('shows the tooltip on hover and on keyboard focus, and hides it on Escape', async () => {
    const user = userEvent.setup();
    render(<BarChart title="WER" valueLabel="WER" data={data} valueFormat={pct1} />);
    const row = screen.getByLabelText('baseline: 136.2%');

    expect(screen.queryByText('Scoring WER')).not.toBeInTheDocument();
    await user.hover(row);
    expect(screen.getByText('Scoring WER')).toBeInTheDocument();
    expect(screen.getByText('129.3%')).toBeInTheDocument();
    await user.unhover(row);
    expect(screen.queryByText('Scoring WER')).not.toBeInTheDocument();

    act(() => {
      fireEvent.focus(row);
    });
    expect(screen.getByText('Scoring WER')).toBeInTheDocument();
    fireEvent.keyDown(row, { key: 'Escape' });
    expect(screen.queryByText('Scoring WER')).not.toBeInTheDocument();
  });

  it('renders an empty note instead of axes when there is no data', () => {
    render(<BarChart title="Nothing" data={[]} />);
    expect(screen.getByText('No data')).toBeInTheDocument();
    expect(screen.queryByRole('group')).not.toBeInTheDocument();
  });
});

describe('GroupedBarChart', () => {
  const series = [
    { key: 'golden', label: 'Golden' },
    { key: 'redteam', label: 'Red team' },
  ];
  const categories = [
    { key: 'local_best', label: 'local_best', values: { golden: 0.475, redteam: 0.659 }, note: '61 golden cases' },
    { key: 'local_mlx', label: 'local_mlx', values: { golden: 0.082, redteam: null } },
  ];

  it('always shows a legend and one tooltip listing every series per row', async () => {
    const user = userEvent.setup();
    render(<GroupedBarChart title="Pass rate per system" series={series} categories={categories} valueFormat={(v) => formatPercent(v, 0)} domainMax={1} />);

    const legend = screen.getByRole('list', { name: 'Legend' });
    expect(within(legend).getByText('Golden')).toBeInTheDocument();
    expect(within(legend).getByText('Red team')).toBeInTheDocument();

    const row = screen.getByLabelText('local_best: Golden 48%, Red team 66%');
    await user.hover(row);
    expect(screen.getByText('61 golden cases')).toBeInTheDocument();
    expect(screen.getAllByText('66%').length).toBeGreaterThan(1);

    expect(screen.getByLabelText('local_mlx: Golden 8%, Red team —')).toBeInTheDocument();
    const table = screen.getByRole('table', { name: 'Pass rate per system' });
    expect(within(table).getByRole('columnheader', { name: 'Red team' })).toBeInTheDocument();
  });

  it('keeps the series colors in fixed order and honours an override', () => {
    render(
      <GroupedBarChart
        title="Shadow"
        series={[
          { key: 'a', label: 'Logged', color: 'var(--text-faint)' },
          { key: 'b', label: 'Shadow' },
          { key: 'c', label: 'Third' },
        ]}
        categories={[{ key: 'x', label: 'x', values: { a: 0.5, b: 0.9, c: 0.2 } }]}
      />,
    );
    const svg = screen.getByRole('group', { name: 'Shadow' });
    const fills = Array.from(svg.querySelectorAll('path[fill]')).map((p) => p.getAttribute('fill'));
    // the override, then the fixed order continues from the slot the series sits in
    expect(fills).toEqual(['var(--text-faint)', 'var(--info)', 'var(--stage-route)']);
  });
});

describe('StackedBar', () => {
  const series = [
    { key: 'small', label: 'Small model', color: 'var(--route-small)' },
    { key: 'large', label: 'Large model', color: 'var(--route-large)' },
    { key: 'human', label: 'Human handoff', color: 'var(--route-human)' },
  ];

  it('labels only the segments wide enough and describes every share', async () => {
    const user = userEvent.setup();
    render(<StackedBar title="Route mix" series={series} rows={[{ key: 'learned', label: 'learned', values: { small: 85, large: 31, human: 1 } }]} showLabels />);

    const row = screen.getByLabelText('learned: Small model 73%, Large model 26%, Human handoff 1%');
    const inline = Array.from(screen.getByRole('group', { name: 'Route mix' }).querySelectorAll('text.inlineLabel')).map((t) => t.textContent);
    // 1% of a 640px bar is too narrow for an inline label: it lives in the legend, tooltip and table.
    expect(inline).toEqual(['73%', '26%']);

    await user.hover(row);
    expect(screen.getByText('1 · 1%')).toBeInTheDocument();

    const legend = screen.getByRole('list', { name: 'Legend' });
    expect(within(legend).getByText('Human handoff')).toBeInTheDocument();
    expect(within(legend).getByText('1%')).toBeInTheDocument();
    const table = screen.getByRole('table', { name: 'Route mix' });
    expect(within(table).getByText('31 (26%)')).toBeInTheDocument();
  });

  it('is a bare bar in compact mode', () => {
    render(<StackedBar title="Errors" series={series} rows={[{ key: 'r', label: 'r', values: { small: 1, large: 1 } }]} compact />);
    expect(screen.queryByRole('list', { name: 'Legend' })).not.toBeInTheDocument();
    expect(screen.getByRole('group', { name: 'Errors' }).querySelectorAll('rect.segment')).toHaveLength(2);
  });
});
