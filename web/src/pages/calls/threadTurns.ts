import type { CallDetail } from '@/lib/api';
import { type ThreadTurn, turnFromRecord } from '@/pages/live';

/** Logged records as the thread renders them, in log order with 1-based indexes. Records
 * written before traces were kept have no trace id, so they get a per-call key instead. */
export function toThreadTurns(detail: CallDetail): ThreadTurn[] {
  return detail.turns.map((record, i) => {
    const turn = turnFromRecord(record, i + 1);
    return turn.id ? turn : { ...turn, id: `${detail.session_id}#${i + 1}` };
  });
}
