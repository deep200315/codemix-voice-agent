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
*speech* in Telugu script. Given a Telugu-script caller turn, the model copies the caller's
script and writes Telugu script, which neither the base Qwen2.5-3B nor the adapter can do
coherently. Every earlier test of the agent was typed Latin text (the agent evals use a text
simulator), so the spoken path was never exercised with a native-script transcript.

An adversarial review (four Opus agents, commit 2c6f464) sharpened the mechanism with
measurements on the exact deployed prompts (scripts under the session scratchpad
`ml_review/`):

- **In-context script copying, amplified by the LoRA, is the trigger.** The probability that
  the reply's first token is Telugu script is 0.97 with the Telugu-script transcript and 0.00
  with its romanized form; the base model's is 0.41 on the same input, so the adapter more
  than doubled the copying. The SFT rows all paired a Latin caller turn with a Latin reply,
  which cannot tell "always write Latin" from "copy the caller's script".
- **The prompt's "Mirror their script" line is not the mechanism.** Removing it, or replacing
  it with "never in Telugu or Devanagari script", leaves P(Telugu) at 0.96-0.97; the adapter
  ignores a Language section that was constant across its training data. On the base model a
  negated instruction even *raises* P(Telugu) (negation priming). The line therefore stays as
  the SFT data had it, for train/serve parity.
- **Telugu incompetence is the base model's.** Fluent Telugu costs 3.9 bits per character
  under the base model against 1.4 for the same content in English; teacher-forced, both models
  rate the observed gibberish as *more* likely than a correct Telugu reply. Qwen2's
  pre-tokenizer splits Telugu at every vowel sign (1.4 tokens per character; మీ and మే differ
  in one trailing byte token, which is exactly the "మే" that litters the salad). Whether 8-bit or
  bf16 weights would help was not measured.
- **Turn 2's loop is mostly the small model's own habit.** With the gibberish in the history
  8 of 22 replays looped; with a clean Tenglish reply in its place 6 of 22; with no history 4 of
  22 (differences not significant). The poisoned history and poisoned retrieval (the native
  transcript retrieved privacy chunks) made it worse but did not cause it.
- Ruled out: the normalizer (idempotent on the transcript), the detokenizer and chat template
  (0 mismatches in 73 generations), the sampler (greedy also collapses), prompt length, RAG
  content. A latent hazard: 7 of 28 Telugu-script generations hit `max_new_tokens=200`
  (3-byte characters) and the parser salvaged partial text; romanized output runs at 2.8
  characters per token, so the budget is ample once input is Latin.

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
2. The prompt keeps the SFT wording (see above: the line is not the lever, and changing it
   would add train/serve skew).
3. A `degenerate` guard check (native-script replies first, then repetition loops, then low
   lexical diversity; every quoted phrase romanized so the feedback never hands the model
   Telugu script) makes the model regenerate once with feedback and, failing that, says it
   did not follow and asks again, in the call's language, instead of speaking the salad.
4. The MLX runner gained an optional `repetition_penalty` (off by default).
5. Canned replies (handoff, clarify, rephrase) exist in Tenglish for Telugu calls, and the
   parser's Hindi stand-in for unparseable output is replaced in the call's language.
6. The responder receives the model-view transcript, so routing features compare like with
   like; the LID span records `romanized` and `model_text`; shadow quality scores the caller
   side as the model reads it (a Latin reply to a Devanagari transcript is the design, not a
   language miss).
7. Open: a cap on consecutive rephrase replies (a model that fails every turn asks forever),
   SFT augmentation with native-script caller turns (the review's recommended root fix), a
   logit mask that forbids native-script tokens at decode time, dual-script retrieval queries
   for spoken turns, and `finish_reason` on the LLM span.
   (2026-11-03: the cap and `finish_reason` are closed: after `routing.max_consecutive_fallbacks`
   (default 2) clarify / rephrase replies in a row the next one is a human handoff, and every
   llm span records `finish_reason`, "length" for a reply cut off at max_new_tokens.)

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

## The same bug in Hindi, and its fix, on 314 recorded turns

The fix applies to Hinglish too: Whisper with `language=hi` writes Devanagari. A shadow replay of
the 314-turn MUCS traffic log (`codemix shadow --traffic data/traffic/mucs_local_mlx.jsonl
--candidate configs/local_best.yaml`, run on the mini after the fix; `shadow_romanized_local_best.md`,
raw report under `raw/`) shows what the Hindi path had been doing:

| | logged replies (26 Oct stack, native-script input) | shadow replies (local_best, romanized input) |
|---|---:|---:|
| Reply mostly in native script | 93 % | 0 % |
| Flagged by the degenerate check | 92 % | 0 % |
| Schema syntax in the spoken text | 17.2 % | 0 % |
| Cites a KB chunk | 32.8 % | 81.5 % |
| Pure English to a code-mixed caller | 5.1 % | 2.9 % |

The 26 October language-match figures (79-91 %) had been rewarding Devanagari replies to
Devanagari transcripts; most of those replies were the Hindi equivalent of the Telugu salad.
The metric now scores the caller side as the model reads it (commit 2c6f464), so the old and
new percentages are not comparable; the script and degenerate rates above are. (The MUCS
callers read slides aloud, so reply *content* is off-domain either way.)

## The IndicF5 voice on the live stack (commit e53cfbf, mini after a reboot, 13:20 IST)

Same replay, config `local_demo_te_f5`: coherent Tenglish replies, spoken by the IndicF5 clone
and read back by Whisper at **7.5 %** (turn 1, 8.0 s) and **6.3 %** (turn 2, 12.5 s) CER against
the spoken form, against 14.6 % for Anju on the same turn. The price is latency: the first
sentence of audio came 7.7 s and 10.4 s after the reply text (Parler: about 3.5-5 s), with every
model cold after the reboot.
