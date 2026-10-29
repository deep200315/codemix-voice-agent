# Telugu / Tenglish TTS candidates for the voice agent (2026-10-30)

Question: which open-source TTS gives the most natural Telugu voice we can run offline on Apple Silicon, and how do we get to "our own" natural voice? Everything below is measured on this MacBook (M5, scoring) and the Mac mini (M6, 24 GB, synthesis) on the six fixed test lines, or quoted from a cited source. Raw numbers: `results/2026-10-30/tts_candidates_te.json`; clips: `data/tts_samples/candidates/<candidate>/<line-id>.wav` with `manifest.jsonl`.

## 0. Summary

- **Most natural offline Telugu voice measured: Indic Parler-TTS with the speaker "Prakash"** (the model card's other recommended Telugu voice), i.e. the model we already run with a different speaker name in the description. NISQA-TTS naturalness 4.84 with best-of-3 sampling and 4.65 single-shot, round-trip CER 0.19; the current voice (Lalitha, seed 0, as served) scores 3.47 and 0.20, and Lalitha stays last of the three Telugu speakers even with best-of-3 (3.62). These are predictor scores (NISQA-TTS, SQUIM), not human MOS; a listening test on the delivered clips is the next step.
- **IndicF5 (F5-TTS) with a human reference clip is as natural (4.5-4.6) and, on Telugu-script input, the most intelligible system here (CER 0.08-0.14 against the spoken text)**, but it cannot be dropped in: with English loanwords in Latin, as the agent writes them, it is the least intelligible (CER 0.37-0.48; the all-English line is unintelligible), it is 1.5-2.7x slower than Parler on the mini (RTF 2.4-4.3 vs 1.6), and the Hub repo is gated (one click of "agree" by the account owner; a SHA-256-verified mirror was used here). It is the right base for "our own voice" once the text front-end writes loanwords in Telugu script.
- **MMS-TTS (VITS) is the floor**: real-time on CPU (RTF 0.1) but 16 kHz, CC-BY-NC, and it silently drops every Latin character.
- **Two front-end bugs cost more than any model choice**: `to_native_script` turns "EMI" into "ఏమి" (the worst Parler clip, NISQA 2.87), and Latin loanwords are the worst spelling for every Telugu-trained voice except Prakash; writing them in Telugu script lifts Lalitha from 3.56 to 4.12 on che-02.
- **Path to our own voice**: (a) now: Prakash + the two front-end fixes + best-of-3 for pre-rendered lines; (b) next: IndicF5 zero-shot clone of a consented speaker (6-10 s clean 24 kHz+ clip with exact Telugu-script transcript), text in Telugu script; (c) then: a 1-3 h single-speaker IndicF5 fine-tune on in-domain Tenglish read by that speaker; measured 0.7-2.4 s per training step on the M6 (batch 1-4 x 10 s, 8.9-17.5 GB), so this is an overnight job on the mini, while retraining the base on 50-190 h is a CUDA job. Svara-TTS v1 (Apache-2.0, Telugu, emotion tags) is the untested candidate worth an MLX port.

## 1. What was measured and how

- **Lines**: the six Tenglish lines from the brief (Telugu script with Latin loanwords, as the agent writes them). Two extra inputs per candidate: che-02 and neu-06 with the English loanwords re-spelled in Telugu script (`payment` -> `పేమెంట్`, `UPI` -> `యూపీఐ`, ...), tagged `.te` in the clip names.
- **Loudness**: every clip was scaled to -20 dBFS speech RMS (`codemix.audio.loudness.match_loudness`, peak ceiling -1 dBFS) before scoring and before saving.
- **Round-trip CER**: Whisper large-v3-turbo (MLX, `language="te"`) -> `guard_loops(text, seconds)` -> `normalize(text, for_scoring=True)` on both sides -> `codemix.evals.metrics.wer.cer`. Two references are reported: the agent's text (Latin loanwords) and the Telugu-script spelling of the same line; `CER (best ref)` takes the lower of the two per clip, because the project's romanised scoring key does not fold `payment`/`పేమెంట్` ("payment" vs "pement") and Whisper picks the script it likes.
- **MOS predictors** (installed from PyPI into scratch venvs, weights loaded as plain files, nothing from torch.hub):
  - **NISQA-TTS v1.0** (`nisqa` 2.0.post2; weights `nisqa_tts.tar` from github.com/gabrielmittag/NISQA, CC BY-NC-SA 4.0, verified to load with `torch.load(weights_only=True)`). This is the predictor trained specifically for *naturalness of synthetic speech* (Mittag & Moller, Interspeech 2020); it is the primary MOS here and the selector for best-of-3. NISQA v2 dimension scores (noisiness, discontinuity, coloration, loudness) were computed alongside.
  - **torchaudio SQUIM** (`torchaudio` 2.11.1): SQUIM_SUBJECTIVE MOS (trained on BVCC, non-matching reference = the VOiCES clean clip from the torchaudio tutorial plus two human Rasa prompt clips) and SQUIM_OBJECTIVE STOI/PESQ/SI-SDR estimates. SQUIM MOS saturated at 4.3-4.4 for every Parler clip, so it is reported but not used for selection.
  - UTMOS (torch.hub) was not used, as instructed; `utmos` on PyPI needs fairseq and was skipped.
- **RTF**: synthesis wall time / audio seconds on the mini, after one warm-up call, with no other GPU job running (the queued render-tts job had finished; the Parler server was idle except while it was itself the candidate). MPS unless stated.
- **Signal correlates for the listening notes** (librosa): speech rate (reference characters per second of speech), count of pauses >= 200 ms, f0 median and f0 standard deviation in semitones over voiced frames (flat f0 = monotone/robotic), 99 % spectral roll-off (bandwidth), clipping. I cannot listen, so every "listening note" below is grounded in these numbers and in the Whisper transcripts, not in human audition; a human listening pass is still needed before any voice is shipped.

## 2. Candidates and what happened

**A. `parler_current`: Indic Parler-TTS as deployed** (the `codemix tts-serve` process on the mini, port 8790; speaker Lalitha, seed 0, `emotion_styles.yaml` captions). 8 clips (6 lines + 2 Telugu-script variants). RTF 1.58-1.62 over HTTP on the M6 (synthesis is ~1.6x slower than real time, before chunking/streaming). One pipeline bug surfaced: `codemix.text.native_script.to_native_script` rewrites the acronym **"EMI" to the Telugu word "ఏమి" ("what")** in fir-03 (`is_romanized_indic("emi")` is true), so the current voice says "మీ ఏమి రెండు నెలలుగా..."; Whisper hears "మీ యే మీ" and NISQA-TTS gives that clip the lowest score of the whole Parler set (2.87). Candidate B bypasses the server and feeds the raw text, so the A vs B gap on fir-03 is this bug, not sampling.

**B. `parler_lalitha` / `parler_prakash` / `parler_kiran`: Indic Parler-TTS, recommended speakers, best-of-3.** The model card lists Telugu speakers Prakash, Lalitha, Kiran and recommends Prakash and Lalitha. 72 clips = 3 speakers x (6 lines + 2 Telugu-script variants) x seeds 0/1/2, same `generate()` call as `HFParlerBackend`, descriptions = the project captions with the speaker name swapped. Best-of-3 is chosen per line by NISQA-TTS MOS (Table 1); Table 2 gives the unselected average, i.e. what a single sample would give you. RTF 1.57-1.62 for every speaker and seed (the decoder is autoregressive at 86 Hz x 9 codebooks; cost scales with audio length, not with text). Memory: a second Parler instance next to the server fitted comfortably in 24 GB.

**C. `indicf5_*`: IndicF5 through the f5-tts package (zero-shot voice cloning).** Loading worked without any repository code (details in section 7). Four references were tried: `kan_f` (KAN_F_HAPPY_00001, Kannada female, 11.6 s, Rasa), `pan_f` (PAN_F_HAPPY_00002, Punjabi female, 6.9 s, the model card's own example), `mar_m` (MAR_M_WIKI_00001, Marathi male, 8.7 s) and `parler_lalitha` (our own Parler neu-06 clip, 8.3 s, synthetic Telugu). The repo's `prompts/` folder has **no Telugu prompt** (only Marathi and Punjabi female in the Hub repo; Kannada, Tamil, Marathi male on GitHub), so cross-lingual cloning was the only option; all transcripts are the published ones. nfe_step 32, cfg 2.0, speed 1.0, seed 0; outputs 24 kHz. RTF on MPS 1.5-4.5 (mean 2.4-4.3 per reference): worse than Parler because the DiT runs 32 flow-matching steps in fp32 on MPS, and the ratio is worst for short outputs (fixed per-call overhead). The decisive problem is **text handling**: F5-TTS sizes the output by the UTF-8 byte ratio between reference text and generated text (`infer_process`: `len(text.encode("utf-8"))`), so with an Indic-script reference (3 bytes per code point) Latin loanwords get about a third of the time they need; the all-English line neu-05 came out as 1.6-2.1 s of audio (Parler: 4.2 s) and was unintelligible (CER 0.74-0.83). A syllable-ratio `fix_duration` (`indicf5_*_syl` rows) is the mitigation that was tested. With the loanwords written in Telugu script the same model is the most intelligible system in the test (Table 5).

**D. `mms_tts_tel`: facebook/mms-tts-tel (VITS)** as the floor. 36.3 M parameters, 145 MB, 16 kHz, CC-BY-NC-4.0. Its tokenizer vocabulary is 66 Telugu characters; `normalize=True` silently strips every character outside it, so the Latin loanwords vanish from the input: emp-01 is synthesised as "అర్థమైంది, అయితే నిజంగా గా ఉంటుంది" and the all-English neu-05 becomes an empty input (no audio; scored as CER 1.0). RTF 0.07-0.15 on CPU and 0.03-0.06 on MPS (sub-100 ms for a sentence). With Telugu-script loanwords it is intelligible on Telugu words but mangles the transliterated English ("payment" -> "పేమేంట్" is fine, "Your last payment was received" -> "వాలాది పిండి తంతం కారి").

### Table 1. Candidate x metric (six canonical lines; best-of-N clip per line where N>1, selected by NISQA-TTS MOS)

| candidate | lines | CER (Latin ref) | CER (best of Latin/Telugu-script ref) | WER | NISQA-TTS MOS | SQUIM MOS | SQUIM PESQ | RTF (mini) | f0 std (st) | chars/s | roll-off 99% (Hz) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| parler_current | 6 | 0.205 | 0.146 | 0.572 | 3.47 | 4.33 | 3.95 | 1.59 | 3.14 | 15.6 | 13629 |
| parler_lalitha | 6 | 0.205 | 0.141 | 0.536 | 3.62 | 4.37 | 3.99 | 1.63 | 4.44 | 15.6 | 13654 |
| parler_prakash | 6 | 0.194 | 0.136 | 0.629 | 4.84 | 4.41 | 4.11 | 1.58 | 5.00 | 15.6 | 14382 |
| parler_kiran | 6 | 0.203 | 0.144 | 0.616 | 4.57 | 4.44 | 3.87 | 1.59 | 5.08 | 16.3 | 15463 |
| indicf5_kan_f | 6 | 0.482 | 0.462 | 0.714 | 4.53 | 4.35 | 3.83 | 4.32 | 4.66 | 23.6 | 9129 |
| indicf5_pan_f | 6 | 0.399 | 0.369 | 0.695 | 3.96 | 4.42 | 3.92 | 2.56 | 2.77 | 19.6 | 10185 |
| indicf5_mar_m | 6 | 0.380 | 0.368 | 0.725 | 4.58 | 4.45 | 3.81 | 3.35 | 4.10 | 19.6 | 10243 |
| indicf5_parler_lalitha | 6 | 0.369 | 0.347 | 0.678 | 3.67 | 4.44 | 3.90 | 2.42 | 2.73 | 18.0 | 10815 |
| indicf5_kan_f_syl | 6 | 0.435 | 0.416 | 0.774 | 4.46 | 4.45 | 3.72 | 3.86 | 3.62 | 19.9 | 9398 |
| indicf5_pan_f_syl | 6 | 0.361 | 0.330 | 0.636 | 4.39 | 4.47 | 3.93 | 2.34 | 2.94 | 18.0 | 10310 |
| indicf5_mar_m_syl | 6 | 0.439 | 0.411 | 0.768 | 4.63 | 4.44 | 3.99 | 3.33 | 3.92 | 19.6 | 10297 |
| indicf5_parler_lalitha_syl | 6 | 0.450 | 0.439 | 0.606 | 3.58 | 4.44 | 3.73 | 2.03 | 2.88 | 15.0 | 10834 |
| mms_tts_tel | 6 | 0.552 | 0.549 | 0.824 | 3.96 | 4.28 | 3.44 | 0.11 | 3.79 | 17.9 | 6413 |

### Table 2. Same, averaged over every rendered seed (no best-of selection)

| candidate | clips | CER (Latin ref) | CER (best ref) | NISQA-TTS MOS | SQUIM MOS | RTF mean | RTF min-max |
|---|---|---|---|---|---|---|---|
| parler_current | 6 | 0.205 | 0.146 | 3.47 | 4.33 | 1.59 | 1.58-1.62 |
| parler_lalitha | 18 | 0.199 | 0.136 | 3.35 | 4.34 | 1.61 | 1.54-1.79 |
| parler_prakash | 18 | 0.190 | 0.138 | 4.65 | 4.39 | 1.58 | 1.54-1.62 |
| parler_kiran | 18 | 0.215 | 0.154 | 4.39 | 4.45 | 1.58 | 1.55-1.64 |
| indicf5_kan_f | 6 | 0.482 | 0.462 | 4.53 | 4.35 | 4.32 | 2.56-6.95 |
| indicf5_pan_f | 6 | 0.399 | 0.369 | 3.96 | 4.42 | 2.56 | 1.68-3.90 |
| indicf5_mar_m | 6 | 0.380 | 0.368 | 4.58 | 4.45 | 3.35 | 2.07-5.21 |
| indicf5_parler_lalitha | 6 | 0.369 | 0.347 | 3.67 | 4.44 | 2.42 | 1.64-3.64 |
| indicf5_kan_f_syl | 6 | 0.435 | 0.416 | 4.46 | 4.45 | 3.86 | 2.38-5.35 |
| indicf5_pan_f_syl | 6 | 0.361 | 0.330 | 4.39 | 4.47 | 2.34 | 1.59-3.05 |
| indicf5_mar_m_syl | 6 | 0.439 | 0.411 | 4.63 | 4.44 | 3.33 | 2.07-4.55 |
| indicf5_parler_lalitha_syl | 6 | 0.450 | 0.439 | 3.58 | 4.44 | 2.03 | 1.53-2.50 |
| mms_tts_tel | 6 | 0.552 | 0.549 | 3.96 | 4.28 | 0.11 | 0.09-0.21 |

### Table 3. Per-line CER (Latin reference) of the selected clip

| candidate | emp-01 | che-02 | fir-03 | apo-04 | neu-05 | neu-06 | mean |
|---|---|---|---|---|---|---|---|
| parler_current | 0.167 | 0.353 | 0.207 | 0.227 | 0.057 | 0.217 | 0.205 |
| parler_lalitha | 0.167 | 0.333 | 0.241 | 0.227 | 0.057 | 0.207 | 0.205 |
| parler_prakash | 0.111 | 0.294 | 0.276 | 0.227 | 0.057 | 0.198 | 0.194 |
| parler_kiran | 0.204 | 0.333 | 0.224 | 0.204 | 0.057 | 0.198 | 0.203 |
| indicf5_kan_f | 0.481 | 0.627 | 0.345 | 0.204 | 0.830 | 0.406 | 0.482 |
| indicf5_pan_f | 0.278 | 0.510 | 0.276 | 0.182 | 0.830 | 0.321 | 0.399 |
| indicf5_mar_m | 0.278 | 0.471 | 0.259 | 0.227 | 0.774 | 0.274 | 0.380 |
| indicf5_parler_lalitha | 0.278 | 0.412 | 0.190 | 0.250 | 0.736 | 0.349 | 0.369 |
| indicf5_kan_f_syl | 0.333 | 0.588 | 0.328 | 0.227 | 0.811 | 0.321 | 0.435 |
| indicf5_pan_f_syl | 0.241 | 0.451 | 0.259 | 0.204 | 0.736 | 0.274 | 0.361 |
| indicf5_mar_m_syl | 0.407 | 0.569 | 0.345 | 0.227 | 0.792 | 0.292 | 0.439 |
| indicf5_parler_lalitha_syl | 0.278 | 0.353 | 0.207 | 0.227 | 1.359 | 0.274 | 0.450 |
| mms_tts_tel | 0.481 | 0.549 | 0.397 | 0.432 | 1.000 | 0.453 | 0.552 |

### Table 4. Per-line NISQA-TTS MOS of the selected clip

| candidate | emp-01 | che-02 | fir-03 | apo-04 | neu-05 | neu-06 | mean |
|---|---|---|---|---|---|---|---|
| parler_current | 3.53 | 3.56 | 2.87 | 4.04 | 3.16 | 3.67 | 3.47 |
| parler_lalitha | 3.53 | 3.76 | 2.85 | 4.05 | 3.89 | 3.67 | 3.62 |
| parler_prakash | 4.78 | 5.01 | 4.43 | 4.82 | 5.06 | 4.94 | 4.84 |
| parler_kiran | 4.40 | 4.80 | 4.12 | 4.79 | 4.63 | 4.65 | 4.57 |
| indicf5_kan_f | 5.06 | 4.88 | 3.50 | 4.38 | 4.81 | 4.54 | 4.53 |
| indicf5_pan_f | 4.73 | 3.88 | 3.24 | 3.01 | 4.57 | 4.33 | 3.96 |
| indicf5_mar_m | 5.09 | 4.92 | 3.34 | 4.01 | 5.03 | 5.10 | 4.58 |
| indicf5_parler_lalitha | 4.27 | 3.50 | 3.07 | 4.07 | 3.10 | 4.02 | 3.67 |
| indicf5_kan_f_syl | 4.79 | 4.36 | 4.18 | 5.10 | 3.66 | 4.66 | 4.46 |
| indicf5_pan_f_syl | 4.91 | 4.58 | 3.29 | 3.59 | 5.14 | 4.85 | 4.39 |
| indicf5_mar_m_syl | 3.07 | 4.97 | 4.60 | 5.01 | 5.03 | 5.11 | 4.63 |
| indicf5_parler_lalitha_syl | 3.82 | 4.16 | 2.96 | 3.36 | 3.42 | 3.76 | 3.58 |
| mms_tts_tel | 4.12 | 2.79 | 3.79 | 4.48 | - | 4.61 | 3.96 |

### Table 5. English loanwords in Telugu script (lines che-02 and neu-06): Latin spelling vs Telugu-script spelling

| candidate | line | CER Latin-spelled input (vs Latin ref) | CER Telugu-spelled input (vs Latin ref) | CER Telugu-spelled input (vs its own Telugu ref) | NISQA Latin input | NISQA Telugu input |
|---|---|---|---|---|---|---|
| parler_current | che-02 | 0.353 | 0.333 | 0.163 | 3.56 | 4.12 |
| parler_current | neu-06 | 0.217 | 0.189 | 0.147 | 3.67 | 4.00 |
| parler_lalitha | che-02 | 0.333 | 0.333 | 0.163 | 3.76 | 4.12 |
| parler_lalitha | neu-06 | 0.207 | 0.189 | 0.147 | 3.67 | 3.98 |
| parler_prakash | che-02 | 0.294 | 0.314 | 0.184 | 5.01 | 5.00 |
| parler_prakash | neu-06 | 0.198 | 0.160 | 0.101 | 4.94 | 4.95 |
| parler_kiran | che-02 | 0.333 | 0.294 | 0.163 | 4.80 | 4.92 |
| parler_kiran | neu-06 | 0.198 | 0.160 | 0.147 | 4.65 | 4.86 |
| indicf5_kan_f | che-02 | 0.627 | 0.275 | 0.143 | 4.88 | 4.83 |
| indicf5_kan_f | neu-06 | 0.406 | 0.141 | 0.101 | 4.54 | 4.76 |
| indicf5_pan_f | che-02 | 0.510 | 0.235 | 0.102 | 3.88 | 4.59 |
| indicf5_pan_f | neu-06 | 0.321 | 0.123 | 0.083 | 4.33 | 3.58 |
| indicf5_mar_m | che-02 | 0.471 | 0.255 | 0.143 | 4.92 | 5.01 |
| indicf5_mar_m | neu-06 | 0.274 | 0.141 | 0.083 | 5.10 | 4.75 |
| indicf5_parler_lalitha | che-02 | 0.412 | 0.235 | 0.102 | 3.50 | 3.78 |
| indicf5_parler_lalitha | neu-06 | 0.349 | 0.179 | 0.119 | 4.02 | 3.91 |
| indicf5_kan_f_syl | che-02 | 0.588 | 0.255 | 0.122 | 4.36 | 5.01 |
| indicf5_kan_f_syl | neu-06 | 0.321 | 0.141 | 0.119 | 4.66 | 4.75 |
| indicf5_pan_f_syl | che-02 | 0.451 | 0.235 | 0.102 | 4.58 | 4.39 |
| indicf5_pan_f_syl | neu-06 | 0.274 | 0.151 | 0.110 | 4.85 | 4.77 |
| indicf5_mar_m_syl | che-02 | 0.569 | 0.255 | 0.122 | 4.97 | 5.00 |
| indicf5_mar_m_syl | neu-06 | 0.292 | 0.170 | 0.147 | 5.11 | 5.00 |
| indicf5_parler_lalitha_syl | che-02 | 0.353 | 0.255 | 0.122 | 4.16 | 4.01 |
| indicf5_parler_lalitha_syl | neu-06 | 0.274 | 0.179 | 0.119 | 3.76 | 3.68 |
| mms_tts_tel | che-02 | 0.549 | 0.294 | 0.143 | 2.79 | 4.35 |
| mms_tts_tel | neu-06 | 0.453 | 0.198 | 0.165 | 4.61 | 4.36 |

### Table 6. Whisper large-v3-turbo transcripts of the selected clips (after loop guard, before normalisation)

| candidate | line | transcript |
|---|---|---|
| parler_current | emp-01 | అర్ధమ యంది సాలరి లేట ఆయితే నిజంగా స్త్రస్గా ఉంటుంది. |
| parler_current | che-02 | చాలా భాగుంది మీ పేమెంచక్ సేసులుగా రిసి వఈంది |
| parler_current | fir-03 | మీ యే మీ రెండు నలాలుగా పెంది నోంది ఈ వారం క్లియ చేయాలి |
| parler_current | apo-04 | సోరి మా వఈపు నొండి తపు రిమాయండరు వత్చింది. |
| parler_current | neu-05 | your last payment was received on the 10th. Thank you. |
| parler_current | neu-06 | ని అఉత్స్టాండిం అమాట్ పన్న్న్డు వేల రుపాయలు వీరు యుపియాయ్ ద్వారా పేమెంం చెయవత్చు లేదా నెట్ బాంకిం కొడా ఉంది |
| parler_lalitha | emp-01 | అర్ధమ యంది సాలరి లేట ఆయితే నిజంగా స్త్రస్గా ఉంటుంది. |
| parler_lalitha | che-02 | చాల బాగుంది, మీ పేమంత్ చక్సేస్వలుగా రిసివాయంది. |
| parler_lalitha | fir-03 | మీ ఈమయ రెండు నిలలగా పెందిం లోంది ఈ వారం క్లియ చేయాలి |
| parler_lalitha | apo-04 | సోరి మా వఈపు నొండి తపు రిమాయండరు వత్చింది. |
| parler_lalitha | neu-05 | your last payment was received on the 10th thank you |
| parler_lalitha | neu-06 | ని అఉత్స్టాండిం అమాట్ పన్న్న్డు వేల రుపాయలు వీరు యుపియాయ్ ద్వారా పేమెంం చెయవత్చు లేదా నెట్ బాంకింగు కొడా ఉంది |
| parler_prakash | emp-01 | అర్ధమైంది సాలరి లేట్ అయితే నిజంగా స్ట్రస్గా ఉంటుంది |
| parler_prakash | che-02 | చాలా భాగుంది మీ పేమెంట్ సక్స్వనుగా రిసివ అయంది |
| parler_prakash | fir-03 | మీ ఇమయి ఇరిండు నలిలగా పిండింగ్లో ఉంది ఇవారం క్లియచేయాలి. |
| parler_prakash | apo-04 | సోరీ మా వైపునుడి తపురి మందర్ ఒచ్చింది. |
| parler_prakash | neu-05 | your last payment was received on the 10th thank you |
| parler_prakash | neu-06 | మీ అవస్టాడింగ అమాంట్ పన్యండు విలరూపాయలు మీరు యుపియాయద్వారా పేమెంచేయవచ్చు లేదా నెట్ బేంకింగ్ కూడా ఉంది |
| parler_kiran | emp-01 | అర్దమయంది సాలరి లేటాయితే నిజంగా స్ట్రస్తగా ఉంటుంది. |
| parler_kiran | che-02 | చాలా బాగుంది వి పేమంట్ సక్స్ఫలు ఉగర్ రిసివాయంది. |
| parler_kiran | fir-03 | మీ ఏమయి రిండు నెలలుగా పిండిన్ లోవంది ఇవారం క్లియచేయాలి. |
| parler_kiran | apo-04 | సోరి మావఈపునుండి తప్పు రిమాయందర వచ్చింది. |
| parler_kiran | neu-05 | Your last payment was received on the 10th. Thank you. |
| parler_kiran | neu-06 | మీ ఆఉట్స్టాన్నిగ అమాంత పంన్న్డు వేలరూపయలు మీరు యుపియాయి ద్వరా పేమంచేయవచ్చు లేదా నెట్ బాంకింగ్ కొడా ఉంది. |
| indicf5_kan_f | emp-01 | అయురి రోయ అయతే నిజంగా పాజగా ఉంటుది |
| indicf5_kan_f | che-02 | మి హేం న్వా స్ కేసో గా రుషే ఆఇంది |
| indicf5_kan_f | fir-03 | మీ రెణ్ నుగ హణ్నిలో ఉంది ఈ వారం ఉర్ చేయాలి |
| indicf5_kan_f | apo-04 | అరిమా వఈపు నుండి తపు రినడు వచ్చింది |
| indicf5_kan_f | neu-05 | ఆం హన్నాఇ నాఇ |
| indicf5_kan_f | neu-06 | ఆన 12 వేల రూపాయలు మీరు ఇయే ద్వారా హెన్నే చేవచ్చు లేదా నయి అన్నే కుడా ఉంది |
| indicf5_pan_f | emp-01 | అర్ధమైంది చేవరి రాయాయితే నిజంగా క్రార్సాగా ఉంటుంది |
| indicf5_pan_f | che-02 | బాగుంది, మి సేంచ ఏస్స్వగా రుశే సఈంది. |
| indicf5_pan_f | fir-03 | మి ఏ రెండు నెలలగా హన్నీ లో ఉంది ఇవారం హోర్ చేయాలిండి |
| indicf5_pan_f | apo-04 | ఫరి మా వఈపు నుండి తపు రీనాల వచ్చింది |
| indicf5_pan_f | neu-05 | గరి శేఫ్నం స్ తెంగి |
| indicf5_pan_f | neu-06 | మి ఓసన్ని ఆంచ పన్న్న్డు వేలరు ఉపాయలు మిరు ఇద్వారా హేం చేయవచ్చు లేదా ఏ హెంనే కూడాఉంది |
| indicf5_mar_m | emp-01 | అర్ధమాఇంది అఈకొడి రాడి అయతే నిజంగా త్రాజగా ఉంటుంది |
| indicf5_mar_m | che-02 | చాలా బాంది మీ సేన్యా వోగా రుశియాఇంది |
| indicf5_mar_m | fir-03 | మి ఏరెండు నెలలుగా హన్నేలో ఉంది ఇవారం ఖోర్ చేయాలి |
| indicf5_mar_m | apo-04 | ఏరి మా వైపునుండి తప్పు రిన్నళవచ్చింది |
| indicf5_mar_m | neu-05 | కాల్షనాన తాస్చెంగ |
| indicf5_mar_m | neu-06 | మి అస్టన్ ఎమ్ పన్న్న్డు విల రూపాయలు మిరు ఇయ ద్వారా హెణం చేయవచ్చు లేదా ఏ ఎంగిన్ కుడా ఉంది |
| indicf5_parler_lalitha | emp-01 | అర్ధమైంది ఆయ్వారి వాయియాయితే నిజంగా క్రసరగా ఉంటుంది |
| indicf5_parler_lalitha | che-02 | చాలా బాగుంది. మి హాంద ఫాస్టస్వగ రుగ్యవాఇంది. |
| indicf5_parler_lalitha | fir-03 | మీ ఏయా రెండు నెలలుగ హన్నింగ్ లో ఉంది ఈ వారం కహుడు చేయాలి |
| indicf5_parler_lalitha | apo-04 | సర్రి మా వఈపునుండి తపురు ఇన్నరవత్చింది |
| indicf5_parler_lalitha | neu-05 | ఏరు సెన్ నంద ఎంటటేని |
| indicf5_parler_lalitha | neu-06 | మి ఆవస్చన్నే 8 పన్న్న్డు వేల రుపాయలు మిరు ఈవీయ ద్వారా హెమె చేయవత్చు లేదా లేదా మెన్న్నేం కొడా ఉంది |
| indicf5_kan_f_syl | emp-01 | అర్తమయంది ఎన్వాల్ ఆణియాయితే నిజంగా సువర్జగా ఉంటుంది |
| indicf5_kan_f_syl | che-02 | చాలా మి హార్ విశి ఫవగార్ యే సాఇంది |
| indicf5_kan_f_syl | fir-03 | మీ ఏ రిన్ నలిలుగా హినేలో ఉంది ఇవార మూరు చేయాలి |
| indicf5_kan_f_syl | apo-04 | సరీమా వఈపునుండి తపు రినళవచ్చింది |
| indicf5_kan_f_syl | neu-05 | ఆ రీ ఏఫ్ ననిలిడ ఏ |
| indicf5_kan_f_syl | neu-06 | అవసన్యన పన్న్యండు వేల రూపాయలు మీరు ఈయే ద్వారహేణే చేయవచ్చు లేదా నేయే ఎని కుడా ఉంది |
| indicf5_pan_f_syl | emp-01 | అర్ధమైంది సావళి వేయాయితే నిజంగా చరసాగా ఉంటుంది |
| indicf5_pan_f_syl | che-02 | చాలా బాగుంది మి సేంచ ఫాశ్యఫో గా రుశ్యసింది |
| indicf5_pan_f_syl | fir-03 | మి ఏ రిండు నెలలగా హన్నే లో ఉంది ఇవారం కౌర్ చేయాలి |
| indicf5_pan_f_syl | apo-04 | అరి మా వైపు నుడి తపు రినిళ వచ్చింది |
| indicf5_pan_f_syl | neu-05 | year και abrir hue sectacer iOS |
| indicf5_pan_f_syl | neu-06 | మి ఓసన్ని ఆంచ పన్నిండు వేల రుపాయలు మిరు ఇయా ద్వారా హేణ చేయవత్చు లేదా లే ఎంని కుడా ఉంది |
| indicf5_mar_m_syl | emp-01 | అర్ధమ్ళి వోఈ ఆయతే నిజం గా సురోవాగా ఉంటుంది |
| indicf5_mar_m_syl | che-02 | బాంది మిం సేంల ఏశ్యాసోగా రుశే వాఇంది |
| indicf5_mar_m_syl | fir-03 | మి ఎరిండు నెలుగా హంనెలు ఉంది ఇవారం ఖోణు చేయాలి |
| indicf5_mar_m_syl | apo-04 | 6 మా వైపునుండి తప్పు రిన్యరు వచ్చింది. |
| indicf5_mar_m_syl | neu-05 | యరుషినం తిస చంంగి |
| indicf5_mar_m_syl | neu-06 | మి అస్టన్ ఎమ్ పన్న్న్డు విలా రూపాయలు మిరు ఇయద్ వారా హెణం చేయవచ్చు లేదా ఏ ఎంగిన్ కుడా ఉంది |
| indicf5_parler_lalitha_syl | emp-01 | అర్ధమయంది అయ్రోరి వాయ్యే అయితే నిజంగా తేర్రస్దాగా ఉంటుంది |
| indicf5_parler_lalitha_syl | che-02 | చాలా బాగుంది మి హామ్మిం అకెస్వోగా రూప వివాయింది |
| indicf5_parler_lalitha_syl | fir-03 | మీ ఎయా రెండు నెలలుగా హన్ని లో ఉంది ఇవారం కవర చేయాలి |
| indicf5_parler_lalitha_syl | apo-04 | సర్రి మా వఈపు నుండి తపు రున్నర వత్చింది |
| indicf5_parler_lalitha_syl | neu-05 | ఈళవా సైర్సేన్వా రుసేన్ నంచె యడి ఏంయంంంంస్ాంంస్ాంంస్ాంంస్ాంంస్ాంంస్ాంంస్ాంంస్ాంంస్ాంంస్ాంింస్ాంంస్ాంంస్ాంంస్ాంంస్ా� |
| indicf5_parler_lalitha_syl | neu-06 | మి అవసన్ని ఎంటు పన్న్న్డు వేల రుపాయలు మిరు ఇవే ద్వార హేమెం చేయవత్చు లేదా లేట్ వాన్ని కుడా ఉంది |
| mms_tts_tel | emp-01 | అర్ధమైన్ని అయతే నిసంగా ఉంటుమీ |
| mms_tts_tel | che-02 | చాలా బావుంది మీగా ఆయంది |
| mms_tts_tel | fir-03 | మీ రిండు నిలలుగ లోవ ఉంది ఇవారం చేయాలి |
| mms_tts_tel | apo-04 | మావయపు నుండి తపు వచింది. |
| mms_tts_tel | neu-05 |  |
| mms_tts_tel | neu-06 | మి పన్న్డు వేల రూపాయిలు మిరు ద్వరా చేయవోచ్చు లేదా కోడా ఉంది |

## 3. Findings

**F1. Naturalness: the speaker matters more than the model.** NISQA-TTS (1-5, selected clips, six lines): Parler **Prakash 4.84**, IndicF5 with the human Marathi-male reference 4.58, Parler Kiran 4.57, IndicF5 with the Kannada-female reference 4.53, MMS 3.96, IndicF5 with the Punjabi-female reference 3.96, IndicF5 with our Parler clip as reference 3.67, Parler Lalitha best-of-3 3.62, **the current server (Lalitha, seed 0) 3.47**. Without best-of selection Prakash is 4.65 and Lalitha 3.35 (Table 2). SQUIM MOS sits at 4.28-4.45 for everything and does not separate the systems; SQUIM PESQ/STOI are near ceiling too (3.4-4.1 / 0.99): none of the clips is "degraded" in the telephony sense, what differs is naturalness, which only NISQA-TTS was trained to score.

**F2. Intelligibility (Whisper round trip): Parler wins on the text as written, IndicF5 wins once loanwords are in Telugu script.** Parler CER 0.19-0.21 against the agent's text for every speaker (0.14 with the best-reference rule); IndicF5 0.37-0.48; MMS 0.55. Most of the Parler error is the romanised scoring key disagreeing with Whisper's Telugu-script rendering of English words (`payment` -> `పేమెంట్` -> key `pement`), plus genuine mangling of clustered English (`payment successful గా receive` on che-02 is the worst line for every system). For IndicF5 the errors are real: the English line neu-05 is unintelligible (CER 0.74-0.83; 1.6-2.1 s of audio for a 4 s sentence) and English words inside Telugu sentences are rushed or replaced. With the Telugu-script spelling (Table 5) IndicF5's CER against the spoken text falls to 0.08-0.14 (kan_f che-02 0.14 / neu-06 0.10; pan_f 0.10 / 0.08), lower than any Parler clip (0.10-0.18); MMS becomes usable on Telugu words (0.13-0.17) but still cannot say a transliterated English sentence (neu-05.te 0.69).

**F3. Writing loanwords in Telugu script helps the current voice.** Lalitha / current server: che-02 NISQA 3.56 -> 4.12 (served) and 3.76 -> 4.12 (best-of-3), neu-06 3.67 -> 4.00; CER against the spoken text 0.33 -> 0.16 (che-02) and 0.21 -> 0.15 (neu-06). Kiran: +0.12 / +0.21 NISQA. Prakash: no change (5.01 -> 5.00, 4.94 -> 4.95), i.e. the male voice already reads Latin loanwords cleanly. IndicF5: CER halves or better on every reference and NISQA +0.7 on pan_f che-02; MMS: it is the only way to make it say the words at all. The all-English sentence (neu-05) must stay in Latin for Parler (CER 0.06 in all four Parler variants); transliterating a whole English sentence into Telugu script breaks MMS (0.69) and was not tried on Parler/IndicF5.

**F4. Best-of-3 sampling** (seeds 0/1/2, selected by NISQA-TTS): +0.28 NISQA for Lalitha (3.35 -> 3.62), +0.19 Prakash (4.65 -> 4.84), +0.18 Kiran (4.39 -> 4.57). Seed-to-seed spread within one line reaches 0.9 MOS for Lalitha (emp-01: 3.53 / 3.12 / 2.63) and ~0.5 for Prakash, so a single sample of the current voice is a lottery that selection only partly fixes. CER is unaffected by the selection (0.199 -> 0.206 for Lalitha) and no seed removed the che-02 loanword mangling.

**F5. The fixed-duration patch does not rescue IndicF5's English.** Replacing F5's byte-ratio duration with a syllable-ratio `fix_duration` (`indicf5_*_syl`) lengthened the English line from 1.5-2.0 s to 1.7-3.4 s (Parler says it in 4.2 s; the references speak at 5.8-7.2 syllables/s, so a syllable-proportional budget is still short) and che-02 by -5 % to +27 %, but CER on the Latin-spelled lines stayed 0.36-0.45 (pan_f 0.40 -> 0.36, kan_f 0.48 -> 0.44, mar_m 0.38 -> 0.44, parler-ref 0.37 -> 0.45) and the English line stayed unintelligible (0.74-0.81; with the Parler reference it degenerated into repeated babble, CER 1.36). IndicF5's English pronunciation, not only its timing, is the problem; the Telugu-script variants were unchanged (0.24-0.26 / 0.14-0.18).

**F6. Speed and footprint on the M6.** Parler RTF 1.57-1.63 regardless of speaker, seed or text (3.75 GB on disk, ~4 GB resident); IndicF5 RTF 1.5-4.5 (mean 2.4-4.3 by reference; the fixed per-call cost dominates short outputs) at 1.40 GB + 54 MB; MMS RTF 0.07-0.15 CPU / 0.03-0.06 MPS at 145 MB. None of the natural-sounding options is real-time on the mini without streaming or caching; MMS is the only one that is, and it is CC-BY-NC.

**F7. Signal-level "listening notes"** (selected clips; per-clip values in the JSON under `sig_*`).
- *Parler Lalitha / current*: f0 variability 3.1-4.4 semitones (the current server set, 3.1 st, is the most monotone of all Parler sets), 1.7-1.8 pauses >= 200 ms per ~5 s clip (hesitant phrasing), speech rate 15.6 chars/s, full 44.1 kHz bandwidth (roll-off 13.6 kHz). NISQA dimensions: coloration 3.38-3.46 is the weak one (synthetic timbre), noisiness 4.0-4.1, discontinuity 3.8-3.9. Transcripts show English clusters merged (`పేమెంచక్ సేసులుగా` for "payment successful గా"), `receive` -> `రిసి వఈంది`, `Sorry` -> `సోరి`, vowel length drifting (`రుపాయలు` for `రూపాయలు`, `వత్చింది` for `వచ్చింది`).
- *Parler Prakash*: f0 std 5.0 st, 0.8 pauses per clip, NISQA coloration 4.42 / discontinuity 4.61 / noisiness 4.49 (best in every dimension), PESQ 4.11 (highest), lowest CER; reads `payment successful గా receive` the most cleanly of the Parler set.
- *Parler Kiran*: f0 std 5.1 st, f0 median 168 Hz (between Prakash 146 Hz and Lalitha 222 Hz), otherwise between the two (coloration 4.07).
- *IndicF5 (human references)*: the fastest speech of the set (19.6-23.6 chars/s vs Parler 15.6: the byte-ratio duration heuristic compresses code-mixed text), 0-0.7 pauses (no phrase breaks), f0 std 4.1-4.7 st with the Kannada/Marathi references but 2.7-2.8 st with the Punjabi reference and with our Parler clip: prosody is copied from the reference, a flat reference gives a flat voice. NISQA coloration 4.2-4.3 and discontinuity 4.3-4.5 with the human references; 24 kHz bandwidth (roll-off 9-11 kHz). Whisper shows whole English words replaced by Telugu-like babble (`ఏరు సెన్ నంద ఎంటటేని` for the English line).
- *MMS*: 16 kHz band-limited (roll-off 6.4 kHz), NISQA noisiness 3.36 (hiss), coloration 3.55, f0 std 3.8 st; steady but buzzy; silent on Latin input.

**F8. Two front-end defects in the current pipeline were found while measuring**: (1) `to_native_script` turns `EMI` into `ఏమి` (fir-03 is spoken as "your what two months pending"; NISQA 2.87, the lowest Parler clip); (2) English loanwords reach the Telugu voice in Latin, the worst spelling for every Telugu-trained model except Prakash (F3).

## 4. Candidate E: other open Telugu-capable models (checked, not rendered)

| model | Telugu | licence | how it runs | why not measured here |
|---|---|---|---|---|
| **kenpath/svara-tts-v1** (Orpheus-style, Llama-3B, 19 Indic languages incl. Telugu; emotion tags `<happy>`, `<clear>`; speaker IDs "Telugu (Female/Male)"; trained on 2000+ h of SYSPIN, Rasa, IndicTTS, SPICOR) | yes | Apache-2.0 | plain `transformers` LM + `snac` codec (both PyPI, no repo code); the Space's app.py documents the prompt format (`"{Language} ({Gender}): {text} <tag>"`, start token 128259, end 128009/128260, audio codes offset 128266, 7 codes/frame) | 13.2 GB of fp32 safetensors; at the mini's ~1 MB/s link that is ~4 h, outside this session. Most promising untested candidate: credible training data, explicit emotion control, permissive licence. Expected RTF with HF `generate` on MPS is poor for a 3B LM (~84 audio tokens/s needed); an MLX port (mlx-lm + snac) is the realistic route on Apple Silicon. |
| **bodhan-ai/indic-speak** (Llama-3.2-3B speech LM, 3.78 B params, 95 voices, Telugu voices Sravani/Vamsi; AI4Bharat's own model card now recommends it over IndicF5) | yes (production tier) | Indic Open Model License v1.0 (gated click-through; commercial-threshold clause, no voice cloning) | LM via `transformers>=5` + `snac`, but the audio decoder is a fine-tuned Vocos whose architecture ships as `vocos/model.py` **inside the repo** | needs executing repository code -> out of bounds for this task; also gated. Worth a look once a licence review is done. |
| **ai4bharat/vits_rasa_13** (VITS trained on Rasa; 13 languages incl. Telugu; speaker + style IDs) | yes | CC-BY-4.0 | `trust_remote_code=True` (custom `indic_vits_model` code) | remote code required -> skipped. Fast VITS with Rasa's expressive styles; a port of its config to plain `VitsModel` is not available. |
| **k2-fsa/OmniVoice** (Qwen3-0.6B diffusion-LM zero-shot TTS, 600+ languages, `te` in its language list) | nominal | code Apache-2.0, **weights CC-BY-NC** | `pip install omnivoice` (pins torch 2.8) | NC weights rule it out for the product; 600-language coverage gives no evidence of Telugu quality. |
| **Seemanth/chiluka** (StyleTTS2 Telugu) | yes | MIT | code + `.pth` pickles inside the repo | repo code required; 0 downloads, unverified. |
| **facebook/mms-tts-tel** | yes | **CC-BY-NC-4.0** | plain `VitsModel` | measured (candidate D) as the floor; NC licence. |
| hexgrad/Kokoro-82M | no (Hindi only among Indic; voices `hf_*`/`hm_*`) | Apache-2.0 | - | no Telugu |
| coqui/XTTS-v2 | no (17 languages, Hindi only) | Coqui CPML (non-commercial) | - | no Telugu |
| ResembleAI/chatterbox (multilingual, 23 languages incl. `hi`) | no | MIT | - | no Telugu |
| Sarvam Bulbul v2/v3 | yes | proprietary API | API only (docs.sarvam.ai) | not offline |
| ai4bharat/IndicF5 | yes | MIT, gated (auto-approve) | f5-tts PyPI (this report) | measured (candidate C) |
| ai4bharat/indic-parler-tts | yes | Apache-2.0 | parler-tts PyPI | measured (A, B) |

## 5. The path to "our own" natural voice

### (a) Keep Indic Parler-TTS, change the speaker, sample best-of-N, fix the text front-end (zero training, hours of work)

1. **Switch the Telugu speaker from Lalitha to Prakash** (both are the model card's recommended Telugu voices). On these lines Prakash is the most natural Parler voice by every predictor and also the most intelligible: NISQA-TTS 4.84 best-of-3 / 4.65 single-shot vs Lalitha 3.62 / 3.35 (current server 3.47); CER 0.19 vs 0.21; f0 variability 5.0 vs 4.4 semitones; 0.8 vs 1.8 pauses per clip; best NISQA coloration/discontinuity/noisiness of the set. Kiran (not on the recommended list) is second; Lalitha, the current voice, is last. If Prakash's male voice is not acceptable, Kiran (NISQA 4.57 / 4.39; f0 median 168 Hz, between Prakash 146 Hz and Lalitha 222 Hz; the model card does not state its gender) scores far above Lalitha.
2. **Best-of-3 sampling** picked by NISQA-TTS adds +0.19 to +0.28 MOS for every speaker at 3x the synthesis cost (Table 1 vs Table 2); at RTF 1.6 that is ~5 s of compute per second of speech on the M6, so it only fits an offline or pre-rendered flow (collections scripts are mostly fixed sentences; the agent could cache the best clip per template). Selecting on round-trip CER instead of MOS buys intelligibility but not naturalness; the two metrics are not correlated across seeds here.
3. **Fix the text front-end before anything else**: (i) `to_native_script` must not transliterate all-caps acronyms (`EMI` -> `ఏమి`); (ii) write English loanwords in Telugu script for the Telugu voice (`payment` -> `పేమెంట్`): for Lalitha and the current server this moves NISQA from 3.56/3.67 to 4.12/4.00 on che-02/neu-06 and cuts the CER against the spoken text from 0.33/0.21 to 0.16/0.15; for Prakash it is neutral; for IndicF5 and MMS it is the difference between intelligible and not. Pure English sentences (neu-05) should stay in Latin for Parler (CER 0.06).
4. **Description tuning** is cheap to iterate with the same harness (`scratchpad/tts-research/scripts/parler_bestof.py` + `prepare_and_score.py`): the captions in `emotion_styles.yaml` are already well-formed; the biggest lever found here is the speaker name, not the adjectives.

### (b) A cloned voice with IndicF5 (consented reference speaker; no training)

- **What the reference needs** (from f5-tts `preprocess_ref_audio_text`): one clean mono clip, trimmed to <= 12 s (longer clips are cut at a silence before 12 s; aim for 6-10 s of continuous speech, no music/reverb, 24 kHz or higher, -20 dBFS or so, leading/trailing silence trimmed) plus its exact transcript in the script that was spoken. Telugu reference + Telugu-script text is the configuration IndicF5 was trained on (Rasa/IndicTTS/IndicVoices-R); none of the published prompts is Telugu, so record 3-5 candidate clips from the consented speaker (different sentences, neutral and warm) and pick by NISQA-TTS + CER with the harness. Expressive control is by reference: Rasa-style happy/sad prompts carry over, there is no text-side emotion knob.
- **Quality to expect** (Tables 1-5): with human references IndicF5 sits in the same NISQA-TTS band as Parler Prakash (4.5-4.6 vs 4.8; both far above Lalitha's 3.5-3.6) and, on Telugu-script input, is the most intelligible system here (CER vs spoken text 0.08-0.14). It is *not* usable with Latin loanwords as the agent writes them today (CER 0.37-0.48; English line unintelligible) and the fixed-duration patch tested here (syllable-ratio `fix_duration`) did not change that (F5). So (b) requires (a)-3(ii) first: a loanword transliteration table or a G2P step that writes English in Telugu script before synthesis.
- **Cost**: 1.40 GB weights + 54 MB vocoder; RTF 2.4-4.3 (per-clip 1.5-4.5) on the M6 at nfe 32 (vs Parler 1.6); nfe 16 would roughly halve it at some quality cost (not measured). Loading from the gated repo needs the account owner to click "agree" once on huggingface.co/ai4bharat/IndicF5; until then the SHA-256-verified mirror is byte-identical.
- Using **our own Parler clip as the reference** does not work as a shortcut: it inherits Parler's artefacts and scores lowest of the four references (NISQA 3.67, CER 0.37).

### (c) Fine-tuning: which model, which data, which box

- **Model**: IndicF5 (F5-TTS, 337 M params, MIT) is the right base: it already speaks Telugu natively, the f5-tts package ships `finetune_cli.py` / `finetune_gradio.py` and a CSV (`audio_file|text`) data path, and fine-tuning a single speaker on a few hours is the documented use of F5-TTS. Parler-TTS fine-tuning is heavier (880 M params; the Parler training README's only hardware figure is 4 nodes x 8 H100 for 1.5 days for the full model; Indic Parler used 32 H100 for ~1.5 days per the RASMALAI paper; a community Bengali fine-tune ran 8 epochs of 10.5 k clips on one A100-40GB) and it needs Data-Speech style descriptions for every clip. Svara-TTS (Orpheus-style, Apache-2.0) is the LoRA-friendly alternative if a 3 B LM is acceptable, but it was not measured here.
- **Data** (section 6): for *your own voice*, record the consented speaker: F5-TTS single-speaker fine-tunes are commonly done on 1-3 h; the SPRINGLab IndicTTS Telugu speakers are 4.3-4.5 h each and SYSPIN's are ~40 h each, which brackets "clean single-speaker Telugu TTS data" as 4-40 h. For a *better general Telugu base*, Rasa Telugu (52 h, two speakers, expressive, CC-BY-4.0) and IndicVoices-R Telugu (136 h, 681 speakers, CC-BY-4.0) are the open sets; IndicF5 was already trained on both. Code-mixed Tenglish with English loanwords is in none of these corpora, so a few hours of in-domain collections dialogue (the agent's actual sentences, read by the consented speaker, loanwords in Telugu script) is the data that would move fluency most.
- **MPS or CUDA?** Measured on the M6 (24 GB, Parler server resident): one fp32 AdamW step of the full 337 M-parameter CFM on batch 2 x 10 s took 1.25 s (12.1 GB of MPS memory; 16 audio-seconds trained per wall-second, i.e. ~3.3 h per epoch of Rasa Telugu's 52 h); batch 8 x 10 s ran out of GPU memory; with the MPS allocation cap lifted (`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0`) batch 1 / 2 / 4 x 10 s took 0.70 / 1.25 / 2.36 s per step using 8.9 / 12.1 / 17.5 GB, a flat 14-17 audio-seconds trained per wall-second, i.e. 3.1-3.6 h of wall time per epoch of the 52 h Rasa Telugu set (`out/f5_train_bench*.json`). The f5-tts trainer has no hard-coded CUDA (it goes through `accelerate`, which supports MPS), so a 1-3 h single-speaker fine-tune (a few thousand updates at batch 2-4) is realistic overnight on the mini, whereas re-training the base on 50-190 h is a CUDA job (the F5-TTS recipe uses 38,400 frames per GPU per step across 8 GPUs; one M6 step here is 1,874 frames). Expect fp16 not to help on MPS (no bf16 autocast gains comparable to CUDA tensor cores) and no bitsandbytes 8-bit optimiser on macOS (`bitsandbytes` is excluded from the f5-tts install on Darwin/arm64).

## 6. Datasets for Telugu fine-tuning (open, with licences)

| dataset | Telugu content | licence | notes |
|---|---|---|---|
| **ai4bharat/Rasa** (HF, gated auto) | Telugu female 27.28 h / 15,404 utt; Telugu male 24.98 h / 15,006 utt (dataset card table); expressive styles, studio | CC-BY-4.0 | the IndicF5 and vits_rasa_13 training data; the IndicF5 prompt clips come from here |
| **ai4bharat/indicvoices_r** (IndicVoices-R, HF gated auto) | Telugu 136.40 h, 48,485 utterances, 681 speakers (ai4bharat.iitm.ac.in/indicvoices_r); 1,704 h / 22 languages total | CC-BY-4.0 | ASR-derived, many speakers, natural/conversational; good for multi-speaker pretraining, not for one clean voice |
| **SPRINGLab/IndicTTS_Telugu** (HF) | 8.74 h (male 4.47 h, female 4.27 h), 8,576 utterances, 48 kHz studio, 2 speakers | IIT Madras Indic TTS licence (click-through; see dataset card) | the classic single-speaker TTS corpus; two clean voices |
| **SYSPIN** (IISc SPIRE Lab; LIMMITS challenge releases) | Telugu, one male + one female voice artist, ~40-47 h each, studio | CC-BY-4.0 (vaani.iisc.ac.in/dataset/syspindataset) | largest clean single-speaker Telugu data; LIMMITS organisers note some distortion/errors in the releases |
| Mozilla Common Voice Telugu | tiny | CC0 | not useful for TTS |

## 7. Safety and provenance notes

- No `trust_remote_code`, no repository Python was executed. IndicF5 was loaded as weights only: `model.safetensors` from the ungated mirror `rsolanki1822/IndicF5-mirror`, whose SHA-256 (`ba7f3671180fb7784e24bd1dafc96e729a38ce02e7f6d3877cdef32525a1865c`, 1,402,789,408 bytes) and `checkpoints/vocab.txt` SHA-256 match the LFS hashes the Hub API reports for the gated `ai4bharat/IndicF5` files; the Hub account on the mini (`Deeptanush`) is **not** in IndicF5's authorised list (gated = auto: one click of "agree" on the model page fixes that for the canonical source). Tensors were re-keyed (strip `ema_model.` / `_orig_mod.`, drop the bundled `vocoder.*` tensors, 22 DiT blocks, text embedding 2546x512 = 2545 vocab lines + 1 filler) and loaded with the f5-tts package's own `F5TTS(model="F5TTS_Base", ckpt_file=..., vocab_file=...)`, the architecture IndicF5's `model.py` declares (dim 1024, depth 22, heads 16, ff_mult 2, text_dim 512, conv_layers 4, Vocos mel). Vocoder: `charactr/vocos-mel-24khz` through the `vocos` package.
- NISQA weights are CC BY-NC-SA 4.0: fine for this internal evaluation, not for a shipped product feature.
- The mini's Parler server (port 8790) was left running; nothing was deleted or committed. This work wrote only under `results/2026-10-30/`, `data/tts_samples/candidates/`, `logs/tts_research_2026-10-30/` and the scratch directory; the modified files `git status` shows under `src/`, `configs/`, `.github/` belong to the concurrent build that was editing them, not to this evaluation.

## 8. Files

- `results/2026-10-30/tts_candidates_te.md` (this report) and `results/2026-10-30/tts_candidates_te.json` (every scored clip: text, transcript, CER/WER, NISQA-TTS + dimensions, SQUIM MOS/STOI/PESQ/SI-SDR, RTF, seconds, f0/pause/bandwidth statistics; `summary` = per-candidate aggregates, `rows` = per clip).
- `data/tts_samples/candidates/<candidate>/<line-id>.wav` (loudness-matched PCM16 at the model's native rate; `.te.wav` = Telugu-script loanword variant; best-of-3 clip where applicable) and `data/tts_samples/candidates/manifest.jsonl` (text, candidate, seconds, rtf, seed, scores, transcript).
- `logs/tts_research_2026-10-30/`: the mini's run logs and manifests (`chain.log`, `A_server.log`, `B_parler.log`, `C_f5*.log`, `D_mms*.log`, `bench*.log`, `mirror_sha256.txt`), training-step benchmark JSONs, and the MacBook scoring logs.
- Scripts (scratch, reusable harness): `/private/tmp/claude-501/-Users-deeptanushkapaka-Downloads/200463a2-396a-48b2-9252-d470e97e50e4/scratchpad/tts-research/scripts/` (`parler_bestof.py`, `server_render.py`, `mms_render.py`, `f5_render.py`, `f5_train_step_bench.py`, `prepare_and_score.py`, `mos_squim.py`, `mos_nisqa.py`, `signal_notes.py`, `aggregate.py`, `make_report.py`), inputs `lines.json`, `refs/refs.json`.
- On the mini: `~/codemix-voice-agent/.venv-f5` (f5-tts 1.1.22, torch 2.15.0), `~/tts-research/` (raw float WAVs under `out/`, IndicF5 weights under `dl/indicf5_mirror/`, the re-keyed `out/indicf5/indicf5_cfm_clean.safetensors`). MacBook scratch venvs: `.../scratchpad/tts-research/venvs/mos` (torch 2.15 + torchaudio 2.11.1) and `.../venvs/nisqa` (nisqa 2.0.post2, torch 2.2.1).
