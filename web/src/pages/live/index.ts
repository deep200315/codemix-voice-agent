/** What other pages may import from the live page (`import { ... } from '@/pages/live'`). The
 * Calls detail page renders a logged call with the same thread and inspector:
 *
 *   const turns = call.turns.map((record, i) => turnFromRecord(record, i + 1));
 *   <CallThread turns={turns} selectedId={id} onSelect={setId} config={configName} pinToNewest={false} />
 *   <TurnInspector turn={turns.find((t) => t.id === id) ?? null} turnCount={turns.length} config={configName} />
 *
 * Both take plain `ThreadTurn` data and never touch the socket; their props are documented in
 * CallThread.tsx and TurnInspector.tsx, the data model in turn.ts. Clips come as URLs from
 * `callAudioUrl` (logged calls) or WAV blobs (the live page). */

export { CallThread, type CallThreadProps } from './CallThread';
export { LivePage } from './LivePage';
export {
  callerText,
  isPending,
  type ThreadTurn,
  type TurnError,
  turnFromRecord,
  turnLang,
  turnRoute,
  type TurnStatus,
} from './turn';
export { type InspectorTab, TurnInspector, type TurnInspectorProps } from './TurnInspector';
