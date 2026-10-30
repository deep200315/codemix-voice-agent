import { render, screen, within } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import { Composer } from './Composer';
import { isPending, type ThreadTurn } from './turn';

const typed: ThreadTurn = { id: 't1', index: 1, at: Date.UTC(2026, 9, 30, 9, 5, 12), kind: 'typed', text: 'Hello andi', status: 'thinking' };
const spoken: ThreadTurn = { id: 't2', index: 2, at: Date.UTC(2026, 9, 30, 9, 5, 40), kind: 'spoken', callerDurationMs: 2100, status: 'transcribing' };

function composer(turn: ThreadTurn | null, speaking = false) {
  return (
    <Composer
      connected
      socketState="open"
      busy={turn !== null && isPending(turn)}
      statusTurn={turn}
      speaking={speaking}
      warmingUp={false}
      lastLatencyMs={1234}
      callId="abc"
      onSendText={() => true}
      onAudioFrame={() => undefined}
      onSpoken={() => true}
      onDiscard={() => undefined}
      onNotify={() => undefined}
    />
  );
}

/** The step the walk is on (`aria-current="step"`), by its text. */
function currentStep(): string | undefined {
  const list = screen.getByRole('list', { name: 'Turn progress' });
  return within(list)
    .getAllByRole('listitem')
    .find((li) => li.getAttribute('aria-current') === 'step')?.textContent;
}

describe('Composer status line', () => {
  it('walks Thinking -> Speaking -> Ready on the turn events, with Speaking pending until the first audio frame', () => {
    const { rerender } = render(composer({ ...typed, status: 'thinking' }));
    expect(currentStep()).toBe('Thinking…');

    // the reply is in, the voice is being synthesized: Thinking is done, Speaking has not begun
    rerender(composer({ ...typed, status: 'synthesizing' }));
    expect(currentStep()).toBe('Speaking');
    const list = screen.getByRole('list', { name: 'Turn progress' });
    expect(within(list).getByText('Thinking')).toHaveClass('step-done');
    expect(within(list).getByText('Speaking')).toHaveClass('step-pending');
    expect(within(list).queryByText('Speaking…')).not.toBeInTheDocument();

    // the first frame
    rerender(composer({ ...typed, status: 'speaking' }));
    expect(currentStep()).toBe('Speaking…');

    // the trace closed the turn, but the reply is still playing
    rerender(composer({ ...typed, status: 'done' }, true));
    expect(currentStep()).toBe('Speaking…');

    // playback over
    rerender(composer({ ...typed, status: 'done' }, false));
    expect(screen.queryByRole('list', { name: 'Turn progress' })).not.toBeInTheDocument();
    expect(screen.getByRole('status')).toHaveTextContent('Ready · last turn 1.2 s');
  });

  it('starts at Transcribing for spoken turns and shows no walk for a failed one', () => {
    const { rerender } = render(composer(spoken));
    expect(currentStep()).toBe('Transcribing…');
    const steps = within(screen.getByRole('list', { name: 'Turn progress' }))
      .getAllByRole('listitem')
      .map((li) => li.textContent);
    expect(steps).toEqual(['Listening', 'Transcribing…', 'Thinking', 'Speaking']);

    rerender(composer({ ...spoken, status: 'thinking', transcript: { text: 'Payment kab tak karna hai?', confidence: 0.86, audio_ms: 2100, lang_tags: ['hi-en'] } }));
    expect(currentStep()).toBe('Thinking…');

    rerender(composer({ ...spoken, status: 'error', error: { code: 'no_audio', message: 'end_of_utterance with no audio' } }));
    expect(screen.queryByRole('list', { name: 'Turn progress' })).not.toBeInTheDocument();
    expect(screen.getByRole('status')).toHaveTextContent('Ready');
  });
});
