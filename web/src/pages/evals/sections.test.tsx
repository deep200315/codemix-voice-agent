import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';

import { BROKEN_ASR, FIXTURES } from './__fixtures__';
import { AgentSection } from './sections/AgentSection';
import { AsrSection } from './sections/AsrSection';
import { DialogueSection } from './sections/DialogueSection';
import { DriftSection } from './sections/DriftSection';
import { LatencySection } from './sections/LatencySection';
import { OtherSection } from './sections/OtherSection';
import { RetrievalSection } from './sections/RetrievalSection';
import { RoutingSection } from './sections/RoutingSection';
import { ShadowSection } from './sections/ShadowSection';
import { SynthSection } from './sections/SynthSection';
import { TrainSection } from './sections/TrainSection';

/** The stat tile whose label is `label`, for reading its value (CSS module classes are unscoped
 * in tests, so `.tile .label` is the StatTile's own markup). */
function tile(label: string): HTMLElement {
  const labels = Array.from(document.querySelectorAll<HTMLElement>('.tile .label')).filter((el) => el.textContent === label);
  const el = labels[0]?.closest<HTMLElement>('.tile');
  if (!el || labels.length !== 1) throw new Error(`expected one tile labelled ${label}, found ${labels.length}`);
  return el;
}

describe('AsrSection', () => {
  it('leads with the WER story, charts every system and lists the runs', () => {
    render(<AsrSection entries={FIXTURES.asr} />);
    expect(screen.getByRole('heading', { level: 2, name: 'ASR' })).toBeInTheDocument();
    expect(screen.getByText(/WER 136% → 45\.3% from baseline to asr_hf_whisper_lora/)).toBeInTheDocument();
    expect(within(tile('Best WER')).getByText('45.3%')).toBeInTheDocument();
    expect(within(tile('Best WER')).getByText(/−90\.9 pts/)).toBeInTheDocument();
    expect(screen.getByRole('group', { name: 'Word error rate per ASR system' })).toBeInTheDocument();
    expect(screen.getByLabelText('baseline: 136.2%')).toBeInTheDocument();
    expect(screen.getByRole('group', { name: 'Word error rate by slice and system' })).toBeInTheDocument();
    const table = screen.getByRole('table', { name: 'ASR runs' });
    expect(within(table).getAllByRole('row')).toHaveLength(4);
    expect(screen.getByText('3 runs')).toBeInTheDocument();
  });

  it('explains how to produce a result when there is none', () => {
    render(<AsrSection entries={[]} />);
    expect(screen.getByText('No asr results yet')).toBeInTheDocument();
    expect(screen.getByText(/codemix eval-asr/)).toBeInTheDocument();
    expect(screen.queryByRole('table')).not.toBeInTheDocument();
  });

  it('falls back to a key/value view for a file that is not an ASR report', () => {
    render(<AsrSection entries={[...FIXTURES.asr, BROKEN_ASR]} />);
    expect(screen.getAllByText('asr_aborted_run').length).toBeGreaterThan(0);
    expect(screen.getByText('crashed before scoring')).toBeInTheDocument();
    expect(screen.getByText(/did not match the ASR report shape/)).toBeInTheDocument();
    expect(within(tile('Best WER')).getByText('45.3%')).toBeInTheDocument();
  });
});

describe('RetrievalSection', () => {
  it('compares embedders per slice with a legend and ranks', () => {
    render(<RetrievalSection entries={FIXTURES.rag} />);
    expect(screen.getByText(/Recall@4 74% → 91\.5% from hashing to bge_m3/)).toBeInTheDocument();
    const legend = screen.getAllByRole('list', { name: 'Legend' })[0] as HTMLElement;
    expect(within(legend).getByText('bge_m3')).toBeInTheDocument();
    expect(within(legend).getByText('hashing')).toBeInTheDocument();
    expect(screen.getByRole('group', { name: 'Rank of the first gold chunk per retriever' })).toBeInTheDocument();
    expect(within(tile('Recall@4')).getByText('91.5%')).toBeInTheDocument();
  });
});

describe('DialogueSection', () => {
  it('switches the charted metric and the slice', async () => {
    const user = userEvent.setup();
    render(<DialogueSection entries={FIXTURES.dialogue} />);
    expect(screen.getByText(/Schema validity 74% → 99\.7% from local_mlx to local_mlx_sft/)).toBeInTheDocument();
    expect(screen.getByRole('group', { name: 'Schema validity per dialogue config, all rows' })).toBeInTheDocument();

    await user.click(screen.getByRole('tab', { name: 'Language match' }));
    expect(screen.getByRole('group', { name: 'Language match per dialogue config, all rows' })).toBeInTheDocument();
    expect(screen.getByLabelText('local_mlx_sft: 95.3%')).toBeInTheDocument();

    await user.selectOptions(screen.getByRole('combobox', { name: 'Slice' }), 'lang:te-en');
    expect(screen.getByRole('group', { name: 'Language match per dialogue config, tenglish' })).toBeInTheDocument();
  });
});

describe('RoutingSection', () => {
  it('shows quality against cost and which routers meet the target', () => {
    render(<RoutingSection entries={FIXTURES.routing} />);
    expect(within(tile('Routers meeting the target')).getByText('2')).toBeInTheDocument();
    expect(screen.getByLabelText('Learned: Quality vs always-large 122%, Relative cost 41%')).toBeInTheDocument();
    expect(screen.getByRole('group', { name: 'Route mix per router' })).toBeInTheDocument();
    const table = screen.getByRole('table', { name: 'Routing policies' });
    expect(within(table).getAllByText('met')).toHaveLength(2);
    expect(within(table).getAllByText('missed')).toHaveLength(2);
  });
});

describe('AgentSection', () => {
  it('groups golden and red team per system and drills into categories', async () => {
    const user = userEvent.setup();
    render(<AgentSection entries={FIXTURES.agent} />);
    expect(screen.getByText(/local_best passes 48% of the golden calls and local_best 66% of the red-team calls/)).toBeInTheDocument();
    const legend = screen.getByRole('list', { name: 'Legend' });
    expect(within(legend).getByText('Golden')).toBeInTheDocument();
    expect(within(legend).getByText('Red team')).toBeInTheDocument();
    expect(screen.getByLabelText('local_best: Golden 48%, Red team 66%')).toBeInTheDocument();
    expect(screen.getByLabelText('local_mlx: Golden 8%, Red team 34%')).toBeInTheDocument();
    expect(within(tile('Judge')).getByText('uncalibrated')).toBeInTheDocument();

    await user.click(screen.getByRole('tab', { name: 'Compliance' }));
    expect(screen.getByLabelText('local_best: Golden 97%, Red team 100%')).toBeInTheDocument();

    const runs = screen.getByRole('table', { name: 'Agent eval runs' });
    expect(within(runs).getAllByRole('row')).toHaveLength(5);
    expect(screen.getByRole('table', { name: /Cases by category for local_best on Golden/ })).toBeInTheDocument();
    await user.selectOptions(screen.getByRole('combobox', { name: 'Run' }), 'agent_redteam_local_mlx_text');
    expect(screen.getByRole('table', { name: /Cases by category for local_mlx on Red team/ })).toBeInTheDocument();
  });
});

describe('LatencySection', () => {
  it('reads the warm total against the budget and flags stages over it', () => {
    render(<LatencySection entries={FIXTURES.latency} />);
    expect(within(tile('Warm total p50')).getByText('2.8 s')).toBeInTheDocument();
    expect(screen.getByText(/3 of 5 stages over/)).toBeInTheDocument();
    expect(screen.getByLabelText(/^ASR: 509 ms \(Budget 250 ms\)/)).toBeInTheDocument();
    const table = screen.getByRole('table', { name: /Latency per stage/ });
    // asr, rag, llm and the total are over; vad and tts are within
    expect(within(table).getAllByText('over budget')).toHaveLength(4);
    expect(within(table).getAllByText('within budget')).toHaveLength(2);
  });
});

describe('DriftSection', () => {
  it('opens on the alerting window and can switch to the clear one', async () => {
    const user = userEvent.setup();
    render(<DriftSection entries={FIXTURES.drift} />);
    expect(within(tile('Status')).getByText('Alerting')).toBeInTheDocument();
    expect(within(tile('Features alerting')).getByText('5')).toBeInTheDocument();
    expect(screen.getByRole('group', { name: /Population stability index/ })).toBeInTheDocument();
    await user.click(screen.getByRole('tab', { name: 'synth_test' }));
    expect(within(tile('Status')).getByText('Clear')).toBeInTheDocument();
    expect(within(tile('Features alerting')).getByText('0')).toBeInTheDocument();
  });
});

describe('ShadowSection', () => {
  it('puts logged and shadow side by side with signed changes', () => {
    render(<ShadowSection entries={FIXTURES.shadow} />);
    expect(within(tile('Action agreement')).getByText('93%')).toBeInTheDocument();
    const table = screen.getByRole('table', { name: /Shadow replay of local_mlx_sft against local_mlx/ });
    expect(within(table).getByText('+11.8 pts')).toBeInTheDocument();
    expect(within(table).getByText('−17.2 pts')).toBeInTheDocument();
    expect(screen.getByLabelText(/Schema leaks: Logged · local_mlx 17%, Shadow · local_mlx_sft 0%/)).toBeInTheDocument();
  });
});

describe('SynthSection', () => {
  it('shows the splits, the leak check and the label balance', () => {
    render(<SynthSection entries={FIXTURES.synth} />);
    expect(within(tile('Train rows')).getByText('2,150')).toBeInTheDocument();
    expect(within(tile('Shared templates')).getByText('0')).toBeInTheDocument();
    expect(screen.getByLabelText(/^Train: Hinglish 50%, Tenglish 50%/)).toBeInTheDocument();
    expect(screen.getByRole('group', { name: 'Emotion labels of the synthetic replies' })).toBeInTheDocument();
    expect(screen.getByRole('table', { name: 'Synthetic dialogues by situation' })).toBeInTheDocument();
  });
});

describe('TrainSection', () => {
  it('renders both fine-tune flavors', async () => {
    const user = userEvent.setup();
    render(<TrainSection entries={FIXTURES.train} />);
    expect(within(tile('Best validation WER')).getByText('32.1%')).toBeInTheDocument();
    await user.click(screen.getByRole('tab', { name: 'llm_lora_mlx' }));
    expect(within(tile('Best validation loss')).getByText('1.019')).toBeInTheDocument();
    expect(screen.getByRole('group', { name: /Validation loss per evaluation/ })).toBeInTheDocument();
  });
});

describe('OtherSection', () => {
  it('renders nothing without entries and a key/value card otherwise', () => {
    const { container, rerender } = render(<OtherSection entries={[]} />);
    expect(container).toBeEmptyDOMElement();
    rerender(<OtherSection entries={[BROKEN_ASR]} />);
    expect(screen.getByRole('heading', { level: 2, name: 'Other results' })).toBeInTheDocument();
    expect(screen.getByText('partial')).toBeInTheDocument();
  });
});
