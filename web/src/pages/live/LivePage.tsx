import { Check, Copy, Languages, Layers, Plus } from 'lucide-react';
import { useCallback, useEffect, useId, useRef, useState } from 'react';

import { useSelectedConfig } from '@/app/consoleState';
import { PageHeader } from '@/app/PageHeader';
import { getVoiceSocket } from '@/app/voiceSocket';
import { Button } from '@/components/Button/Button';
import { Chip } from '@/components/Chip/Chip';
import { panelId } from '@/components/Tabs/tabIds';
import { type TabItem, Tabs } from '@/components/Tabs/Tabs';
import { useToast } from '@/components/Toast/useToast';
import type { Lang } from '@/lib/api';
import { Recorder } from '@/lib/audio';
import { LANG_LABELS } from '@/lib/colors';
import { shortId } from '@/lib/ids';

import { CallThread } from './CallThread';
import { Composer, type ComposerNotice } from './Composer';
import { copyText } from '@/lib/clipboard';
import styles from './LivePage.module.css';
import { StartState } from './StartState';
import { SystemPicker } from './SystemPicker';
import { findConfig } from './systems';
import { ThreadNotices } from './ThreadNotices';
import { errorTitle, type ThreadTurn, turnLang } from './turn';
import { TurnInspector } from './TurnInspector';
import { useConfigs } from './useConfigs';
import { useLiveCall } from './useLiveCall';
import { useReplyPlayback } from './useReplyPlayback';

type View = 'thread' | 'inspector';

const VIEW_TABS: readonly TabItem<View>[] = [
  { id: 'thread', label: 'Thread' },
  { id: 'inspector', label: 'Inspector' },
];

/** The language the call is in: the newest turn that identified one. */
function lastLang(turns: readonly ThreadTurn[]): Lang | null {
  for (let i = turns.length - 1; i >= 0; i--) {
    const turn = turns[i];
    const lang = turn ? turnLang(turn) : null;
    if (lang) return lang;
  }
  return null;
}

/** Latency of the newest completed turn. */
function lastLatency(turns: readonly ThreadTurn[]): number | null {
  for (let i = turns.length - 1; i >= 0; i--) {
    const trace = turns[i]?.trace;
    if (trace) return trace.total_ms;
  }
  return null;
}

/** `/`: the thread, the composer and the turn inspector around the shared voice socket
 * (web/DESIGN.md "Live call"). */
export function LivePage() {
  const socket = getVoiceSocket();
  const { toast, error: toastError, dismiss } = useToast();
  const [storedConfig, setStoredConfig] = useSelectedConfig();
  const { listing, loading: configsLoading, error: configsError, reload: reloadConfigs } = useConfigs();
  const configs = listing?.configs ?? null;
  const active = findConfig(configs, storedConfig) ?? findConfig(configs, listing?.default);
  const call = useLiveCall(socket, active?.name);
  const { turns, newCall, select, sendText, socketState } = call;
  // The reply plays as its frames stream in; the clip player only replays it afterwards.
  const playback = useReplyPlayback(socket, call.pendingTurn?.id ?? null);
  const [replaying, setReplaying] = useState(false);
  const [view, setView] = useState<View>('thread');
  const [copied, setCopied] = useState(false);
  const viewPrefix = useId();
  const lostRef = useRef(false);
  const micSupported = Recorder.supported;

  const newest = turns[turns.length - 1] ?? null;
  const lang = lastLang(turns);
  const doneCount = turns.filter((t) => t.status === 'done').length;
  const activeName = active?.name;
  const activeLoaded = active?.loaded ?? true;

  // The sidebar shows the stored name: keep it on a system the server actually lists.
  useEffect(() => {
    if (activeName && activeName !== storedConfig) setStoredConfig(activeName);
  }, [activeName, storedConfig, setStoredConfig]);

  // The first completed turn on a cold system loads its pipeline; refresh the `loaded` dots once.
  useEffect(() => {
    if (doneCount > 0 && activeName && !activeLoaded) reloadConfigs();
  }, [doneCount, activeName, activeLoaded, reloadConfigs]);

  // Toasts for what the thread also shows inline, plus the connection coming and going.
  useEffect(() => {
    const offs = [
      socket.on('error', (event) => {
        toastError(errorTitle({ code: event.code, message: event.message }), event.message);
      }),
      socket.on('close', ({ willReconnect }) => {
        if (!willReconnect) return;
        lostRef.current = true;
        toast({ id: 'socket', tone: 'warn', title: 'Connection lost', description: 'Reconnecting with backoff; the call resumes under the same id.', durationMs: 0 });
      }),
      socket.on('open', () => {
        if (!lostRef.current) return;
        lostRef.current = false;
        dismiss('socket');
        toast({ id: 'socket', tone: 'ok', title: 'Reconnected', durationMs: 3000 });
      }),
    ];
    return () => {
      for (const off of offs) off();
    };
  }, [socket, toast, toastError, dismiss]);

  useEffect(() => {
    if (!copied) return;
    const timer = setTimeout(() => setCopied(false), 1500);
    return () => clearTimeout(timer);
  }, [copied]);

  const stopPlayback = playback.stop;
  const startNewCall = useCallback(() => {
    newCall();
    stopPlayback();
    setReplaying(false);
    setView('thread');
  }, [newCall, stopPlayback]);

  const changeSystem = useCallback(
    (name: string) => {
      if (name === activeName) return;
      setStoredConfig(name);
      if (turns.length > 0) {
        startNewCall();
        toast({ tone: 'info', title: `Switched to ${name}`, description: 'A new call started; the previous one is under Calls.' });
      }
    },
    [activeName, setStoredConfig, turns.length, startNewCall, toast],
  );

  const copyId = useCallback(() => {
    void copyText(call.sessionId).then((ok) => {
      if (ok) {
        setCopied(true);
        toast({ id: 'copy', tone: 'ok', title: 'Call id copied', description: <span className="mono">{call.sessionId}</span>, durationMs: 2500 });
      } else {
        toastError('Could not copy the call id', 'The browser blocked clipboard access.');
      }
    });
  }, [call.sessionId, toast, toastError]);

  const retryTurn = useCallback(
    (turn: ThreadTurn) => {
      if (turn.text && !sendText(turn.text)) toastError('Could not send the turn', 'The connection is not open; try again once it is back.');
    },
    [sendText, toastError],
  );

  const notify = useCallback(
    (notice: ComposerNotice) => {
      if (notice.tone === 'danger') toastError(notice.title, notice.detail);
      else toast({ tone: 'warn', title: notice.title, description: notice.detail });
    },
    [toast, toastError],
  );

  const newestId = newest?.id ?? null;
  const onPlayback = useCallback((turnId: string, playing: boolean) => setReplaying(playing && turnId === newestId), [newestId]);
  // The status line stays on Speaking while the newest reply streams or replays.
  const speaking = replaying || (playback.state === 'playing' && playback.turnId !== null && playback.turnId === newestId);

  return (
    <div className={styles.page}>
      <PageHeader
        title="Live call"
        subtitle="Talk to the agent and inspect every stage of each turn."
        meta={
          <>
            <Chip mono icon={copied ? <Check /> : <Copy />} onClick={copyId} title={`Copy the call id ${call.sessionId}`} aria-label="Copy call id">
              {shortId(call.sessionId, 12)}
            </Chip>
            <Chip icon={<Languages />} tone={lang ? 'info' : 'neutral'} title={lang ? `Last language identification: ${lang}` : 'No language identified yet'}>
              {lang ? LANG_LABELS[lang] : 'Language —'}
            </Chip>
          </>
        }
        actions={
          <>
            <SystemPicker
              configs={configs}
              value={activeName ?? null}
              defaultName={listing?.default}
              loading={configsLoading}
              error={configsError}
              onChange={changeSystem}
              onRetry={reloadConfigs}
            />
            {active && (
              <Chip icon={<Layers />} title="Scenario">
                {active.scenario}
              </Chip>
            )}
            <Button icon={<Plus />} onClick={startNewCall}>
              New call
            </Button>
          </>
        }
      />

      <div className={styles.body} data-view={view}>
        <div className={styles.scroll} id={panelId(viewPrefix, 'thread')}>
          <div className={styles.column}>
            {turns.length === 0 && (
              <StartState
                configs={configs}
                defaultName={listing?.default}
                selected={activeName ?? null}
                loading={configsLoading}
                error={configsError}
                onSelect={changeSystem}
                onRetry={reloadConfigs}
                micSupported={micSupported}
              />
            )}
            <CallThread
              turns={turns}
              selectedId={call.selectedTurn?.id ?? null}
              onSelect={select}
              config={activeName}
              agentName={active?.agent ?? undefined}
              autoPlayLatest={!playback.supported}
              playback={playback}
              onPlaybackChange={onPlayback}
              onRetry={retryTurn}
              footer={<ThreadNotices notices={call.notices} onDismiss={call.dismissNotice} reconnecting={socketState === 'reconnecting'} />}
            />
          </div>
        </div>

        <div className={styles.viewTabs}>
          <Tabs variant="pill" size="sm" stretch aria-label="Panel" idPrefix={viewPrefix} tabs={VIEW_TABS} value={view} onChange={setView} />
        </div>

        <div className={styles.composerWrap}>
          <Composer
            className={styles.composer}
            connected={call.connected}
            socketState={socketState}
            busy={call.pendingTurn !== null}
            statusTurn={call.pendingTurn ?? newest}
            speaking={speaking}
            warmingUp={!activeLoaded}
            lastLatencyMs={lastLatency(turns)}
            callId={call.sessionId}
            onSendText={sendText}
            onAudioFrame={call.sendAudioFrame}
            onSpoken={call.sendSpoken}
            onDiscard={call.restart}
            onNotify={notify}
          />
        </div>

        <div className={styles.inspector} id={panelId(viewPrefix, 'inspector')}>
          <TurnInspector className={styles.inspectorPanel} turn={call.selectedTurn} turnCount={turns.length} config={activeName} />
        </div>
      </div>
    </div>
  );
}
