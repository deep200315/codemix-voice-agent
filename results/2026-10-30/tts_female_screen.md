# Which female Indic Parler-TTS speaker for the Telugu agent (2026-10-30)

The agent's persona is Priya, a woman; the shipped Telugu speaker Kiran turned out to be a
male voice (the user heard it; median f0 166 Hz). Indic Parler-TTS has one native Telugu
female speaker, Lalitha, who scored worst of the three Telugu voices on naturalness, so
this screen tries the model's other female speakers on Telugu: Dravidian-language speakers
first, then Hindi and Indian-English ones, with the two Telugu men as baselines.

## Method

- 20 lines from the 50-line listening set (`scenarios/collections/eval/tts_lines.yaml`): per
  emotion, 3 Tenglish lines and 1 English line in the Telugu voice. Each line went through the
  production front end first (`to_native_script`, then the loanword lexicon), so every English
  word is spelled in Telugu script exactly as the deployed voice hears it.
- One render per speaker and line (seed 0) on the Mac mini, the project's own emotion caption
  with `{speaker}` filled; 15 speakers, 300 clips, loudness-matched to -20 dBFS.
- Intelligibility: Whisper large-v3-turbo (MLX, `language=te`, greedy, no fallback decoding)
  round trip, scored after `normalize(for_scoring=True)` against the better of the line's
  Latin-loanword spelling and its Telugu-script spelling. Naturalness: the NISQA-TTS
  predictor (not human MOS). Gender: median f0 over voiced frames (autocorrelation).
- Raw: `results/2026-10-30/raw/tts_female_screen_scores.jsonl` (+ `_nisqa.jsonl`); clips in
  the session scratchpad (`female_screen/matched/<speaker>/<line>.wav`).

## Results (sorted by intelligibility over all 20 lines)

| speaker | language, gender (model card / measured) | CER, 16 Tenglish lines | CER, 4 English lines | NISQA-TTS (1-5) | f0 median Hz | RTF |
|---|---|---|---|---|---|---|
| **Anju** | Malayalam, female | 13.0% | 43.2% | 4.45 | 226 | 1.60 |
| Kavya | Indian English, female | 13.8% | 45.1% | 4.39 | 240 | 1.61 |
| Rani | Hindi, female | 14.7% | 47.1% | 4.52 | 232 | 1.61 |
| Lalitha | Telugu, female | 25.5% | 26.9% | 3.60 | 231 | 1.60 |
| Vidya | Kannada, female | 12.4% | 68.5% | 4.10 | 219 | 1.57 |
| Kavitha | Tamil, female | 12.6% | 73.4% | 4.78 | 209 | 1.58 |
| Prakash | Telugu, male | 16.2% | 63.0% | 4.59 | 162 | 1.59 |
| Kiran | Telugu, male | 16.1% | 66.8% | 4.33 | 190 | 1.61 |
| Jaya | Tamil, female | 14.4% | 72.3% | 4.06 | 210 | 1.61 |
| Meera | Indian English, female | 10.3% | 95.2% | 4.59 | 248 | 1.61 |
| Priya | Indian English, female | 13.8% | 109.0% | 4.25 | 240 | 2.41 |
| Sneha | Indian English, female | 11.8% | 118.1% | 4.46 | 232 | 1.69 |
| Anu | Kannada, female | 14.3% | 118.4% | 4.31 | 223 | 1.60 |
| Anjali | Malayalam, female | 16.2% | 113.5% | 4.00 | 242 | 1.62 |
| Divya | Hindi, female | 20.4% | 155.6% | 4.50 | 168 | 1.58 |

Everything above the Lalitha row is a female voice that beats the native Telugu female on
intelligibility; Anju, Kavya and Rani also beat both Telugu men. Kavitha (Tamil) is the most
natural voice in the table but no more intelligible than Kiran. Divya, the Hindi default,
is unusable for Telugu. Priya, the English speaker with the persona's name, is mediocre.

## Decision

**Anju (Malayalam, female) is the new Telugu default**: 8 CER points better than Kiran on the
same lines, a higher naturalness score, and a female voice for a persona called Priya. Rani
and Kavya are the runners-up and one config line away (`tts.speakers: {te-en: Rani}`).

Caveats: one seed and 20 lines per speaker, cross-lingual speakers (a Malayalam voice
reading Telugu will carry an accent a predictor does not hear), and NISQA is a predictor.
A listening pass by a Telugu speaker, and the full 40-line set with several seeds for the top
three, are the confirmation steps. The IndicF5 clone of a licensed Telugu female voice
(OpenSLR SLR66, CC BY-SA 4.0) is being measured on the same 20 lines as the next candidate.

## IndicF5 with a licensed Telugu female reference, same 20 lines

Zero-shot clones (IndicF5 through the `f5-tts` package, weights byte-identical to
ai4bharat/IndicF5, nfe 32, cfg 2.0, seed 0, 24 kHz, Mac mini MPS) of four female speakers from
OpenSLR SLR66, "Crowdsourced high-quality Telugu multi-speaker speech data set" (Google,
2018-2019, CC BY-SA 4.0): 6-10 s booth recordings with exact transcripts, fetched as single
files. The text is the same Telugu-script front-end output the Parler voices got. Scored the
same way; raw in `raw/tts_indicf5_slr66_*.jsonl`.

| reference clip (speaker) | CER, all 20 | CER, Latin ref | CER, Telugu-spelled ref | NISQA-TTS | f0 median Hz | RTF (mini) |
|---|---|---|---|---|---|---|
| **tef_06008_00983786389 (speaker 06008)** | **15.7%** | 24.9% | 19.2% | **4.68** | 242 | 2.20 |
| tef_08664_02016400259 (08664) | 21.4% | 30.2% | 27.3% | 4.19 | 256 | 2.14 |
| tef_03910_00913749269 (03910) | 26.4% | 35.4% | 28.5% | 4.83 | 231 | 2.02 |
| tef_03689_01754896634 (03689) | 30.2% | 39.2% | 31.2% | 4.67 | 190 | 2.30 |

Speaker 06008 is the most intelligible voice in either table (Anju: 20.5 %) and, at 4.68,
second in naturalness only to Kavitha (4.78, far less intelligible),
with a native Telugu accent, at about 1.4x Parler's synthesis time (RTF 2.2 vs 1.6: a 4 s
sentence takes 9 s instead of 6.5 s on the mini). It is the strongest candidate for the
"natural voice of our own" the user asked for, pending a listening pass; it is being wired in
as a second selectable voice (`tts: {kind: indicf5}`) so both can be compared in the console.

Attribution for the reference clip, as the licence requires: "Reference voice:
tef_06008_00983786389.wav from 'Crowdsourced high-quality Telugu multi-speaker speech data
set' (OpenSLR SLR66), Copyright 2018, 2019 Google, Inc., https://www.openslr.org/66/, licensed
under CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). Changes: re-saved as
16-bit PCM, trimmed by the model's own edge-silence trimming." The clip and any edit of it stay
CC BY-SA 4.0.

## Deployed (13:20 IST)

Both voices run on the mini and the console offers them per call: `local_demo_te_parler`
(Anju, port 8790) and `local_demo_te_f5` (the IndicF5 clone, port 8791). On the replayed call
295b the clone's replies round-tripped at 6-8 % CER against 14.6 % for Anju, at roughly twice
the time to first audio (8-10 s vs 4-5 s after the reply text). Anju stays the default until a
Telugu listener has compared them.
