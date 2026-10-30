# Call 295b5dc3: why the agent answered in gibberish (2026-10-30)

The first spoken Telugu call through the console (`local_demo_te_parler`, 04:38 UTC) produced
this exchange:

| | text |
|---|---|
| caller (Whisper large-v3-turbo, `language=te`, confidence 0.85, 9.3 s) | హాయండి నా పేరు తనుష నాకు యమందు సేల్రీర్ రాలేదు |
| agent (Qwen2.5-3B-4bit + LoRA, `apologetic`, schema valid, guard passed) | చల్పటి, నా ప్రయోగం కాదు. మేన్మీ మేము మేటాం, మేచా మేటాం. ఇటే మే మే మే. |
| caller, typed | naku ardam kaledhu malli chepthara |
| agent | Sare, malli cheppina tappu andi. Ee EMI ki payment adaganu, adi adi. Malli cheppina adi adi, adi adi, adi adi. |

The first reply is syllable salad; the second loops. Kiran spoke both for 9.4 s and 10.8 s.
Full record: `data/traffic/server/turns.jsonl` on the mini (`GET /v1/calls/295b5dc340974bb911b75937fabba2c0`).

## Cause

The dialogue model only ever saw **romanized** code-mix: `data/synth/train.jsonl` (2,150 rows)
and `test.jsonl` (379) contain no Telugu or Devanagari character. Whisper writes Telugu
*speech* in Telugu script, and the prompt said "Mirror their script", so the 3B model had to
write Telugu script, which it cannot do coherently at 4-bit with this adapter. Every earlier
test of the agent was typed Latin text (the agent evals use a text simulator), so the spoken
path was never exercised with a native-script transcript. The second turn then looped because
the gibberish reply sat in the history as the model's own previous turn.

## Reproduction (offline, same models, ASR and TTS stubbed)

`results/2026-10-30/raw/call_295b_repro_replies.jsonl`; script in the session scratchpad
(`call295/repro.py`). Each input: 3 samples at temperature 0.3 and 1 at 0.0. "Gibberish" =
mostly native-script reply or under 70 % of its words in the SFT Tenglish vocabulary (2,728
romanized keys; loanwords in Telugu script count as misses, so the native-script rows are
if anything flattered).

| input | what it is | samples | gibberish | in-vocab | Telugu-script share | LLM time |
|---|---|---|---|---|---|---|
| `asr_native` | the exact Whisper transcript of the call (Telugu script) | 4 | 4/4 | 0.47 | 1.00 | 2.8 s |
| `clean_native` | a well-spelled Telugu-script line | 4 | 4/4 | 0.33 | 1.00 | 2.9 s |
| `ravi_native` | the typed test line, in Telugu script | 4 | 4/4 | 0.43 | 0.89 | 3.3 s |
| `asr_auto_latin` | same, romanized by text/transliterate.to_latin | 4 | 0/4 | 0.96 | 0.00 | 1.9 s |
| `asr_hand_latin` | same utterance typed as Tenglish | 4 | 0/4 | 0.98 | 0.00 | 1.9 s |
| `clean_latin` | the same line in Tenglish | 4 | 0/4 | 1.00 | 0.00 | 2.1 s |
| `ravi_latin` | the typed test line that worked (control) | 4 | 0/4 | 1.00 | 0.00 | 2.2 s |

Every Telugu-script input collapsed in every sample; every Latin-script input got a coherent
Tenglish reply, including the exact transcript romanized by the crude scoring transliterator
("hayandi na peru tanusha naku yamandu selrir raledu"). The Latin replies are coherent but
still the small model's: two of nine invented amounts ("₹2,500 overdue", "2% of ₹12,500").

Two more findings from the record:

- **TTS first-audio 11.4 s** for the first sentence (the gibberish sentence takes 4.4 s when
  the Parler server is warm): the server had been idle 3.5 h and its weights were paged out
  (the mini showed 1.2 GB of swap in use). The first turn after a long idle period pays
  about 7 s extra on the voice. A periodic warm-up request would remove it.
- **Kiran is a male voice** (median f0 166 Hz over 24 clips; Lalitha 222 Hz, Prakash 148 Hz)
  while the persona is "Priya". The speaker was chosen on intelligibility and naturalness
  scores alone; the voice/persona mismatch is being fixed separately (female-speaker screen).

## Fix

1. `text/romanize.py`: caller turns enter the dialogue history in everyday Latin
   ("naaku", "cheppandi"; loanwords spelled back to English through the lexicon, "పేమెంట్" →
   "payment", "ఈఎంఐ" → "EMI"); the transcript as heard stays on the record and in the
   console. `DialogueManager.run_turn` applies it; the LID span records `romanized`.
2. The prompt's Language section now asks for Latin letters, never Telugu or Devanagari.
3. A `degenerate` guard check (repetition loops, low lexical diversity, native-script
   replies) makes the model regenerate once with feedback and, failing that, asks the caller
   to repeat in their language instead of speaking the salad.
4. The MLX runner gained an optional `repetition_penalty` (off by default).
5. Canned replies (handoff, clarify) exist in Tenglish for Telugu calls.

## Verification on the deployed stack (commit e7c79e6, Mac mini, 2026-10-30 ~10:55 IST)

The caller clip of the collapsed call was replayed over the console WebSocket
(`scratchpad/ws_replay.py`, session `diag-295b-fix`, config `local_demo_te_parler`), followed
by the same typed second turn. The GPU was shared with a 13-voice TTS render at the time, so
the stage times below are 3-5x the normal warm figures and are not latency measurements.

| turn | caller (as heard) | agent reply (what the model wrote) | guard | spoken form, Whisper round trip |
|---|---|---|---|---|
| 1, spoken (same clip) | హాయండి నా పేరు తనుష నాకు యమందు సేల్రీర్ ఆలేదు | Sahaj Finance ki thanks andi, naaku kani vellandi. Loan ki details ni cheppanu, kani private data adagadu. Meeru kani ee call ki thanks andi. [cheerful/continue] | 0 violations | CER 17.7 % |
| 2, typed | naku ardam kaledhu malli chepthara | Artham ayindi andi, malli cheppindi ante kadaa. Meeru kani ee call ki thanks andi. Sare naa andi, dhanyavaadalu. [cheerful/end_call] | 0 violations | CER 14.6 % |
| (before the fix, turn 1) | same clip | చల్పటి, నా ప్రయోగం కాదు. మేన్మీ మేము మేటాం, మేచా మేటాం. ఇటే మే మే మే. | 0 violations | CER 12.5 %: the voice spoke the salad clearly |

The LID span now carries `romanized: true` for turn 1 (its logged transcript is still the
Telugu script Whisper wrote). The replies are the small model's usual quality, coherent but
loose (it thanks the caller for a salary complaint and ends the call when asked to repeat),
which is the fine-tune's problem, not a script problem. The spoken forms, with every leftover
Latin word now in Telugu script, round-trip at 15-18 % CER; the same voice on the unchanged
40-line listening set is 27.9 %.

Offline, on the fixed code, the seven reproduction inputs were run again (28 samples): no
native-script reply and no degenerate reply in any sample, with or without `repetition_penalty
1.1`; the penalty is left off (`results/2026-10-30/raw/call_295b_fix_replies*.jsonl`).
