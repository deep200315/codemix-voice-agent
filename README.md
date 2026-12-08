# codemix-voice-agent

An open-source voice agent for **code-mixed Indian speech**: Hinglish (Hindi-English), Tenglish (Telugu-English) and, newest and not yet trained for, Tanglish (Tamil-English) callers on a loan-reminder line for a fictional lender. It runs offline on Apple Silicon. Every stage is measured on real or held-out data, the fine-tuned models are compared with their off-the-shelf bases, and the AI Ops loop (tracing, drift checks, shadow replay, promotion gates) is wired end to end. The spec and task list are in [plan.md](plan.md).

## Headline results

Fine-tuned vs the same model off the shelf, on held-out data. Details and commands are under [Results](#results).

| What | Before | After |
|---|---:|---:|
| Whisper-small + LoRA, MUCS Hindi-English test WER (3,136 utts) | 86.3% | **45.3%** |
| same, code-mixed utterances only | 86.2% | **41.3%** |
| Qwen2.5-3B + QLoRA, valid reply schema (379 held-out turns) | 73.9% | **99.7%** |
| same, reply matches the caller's language mix | 80.5% | **95.3%** |
| same, policy violations | 1.8% | **0.0%** |
| same, action accuracy | 62.8% | **69.4%** |
| simulated multi-turn calls that pass (61 normal calls) | 8.2% | **52.5%** |

Caveats: the dialogue test set is synthetic (held out by template), and the LLM judge used in the call evals isn't calibrated against hand labels yet.

## Architecture

```mermaid
flowchart LR
    mic([caller audio]) --> VAD --> ASR["ASR<br/>Whisper-small<br/>+ LoRA, loop guard"]
    ASR --> LID["language router<br/>hi-en / te-en / ta-en"]
    LID --> RAG["retrieval<br/>BGE-M3 over the lender KB"]
    RAG --> ROUTE{"turn router<br/>small / large / human / clarify"}
    ROUTE -->|small| SMALL["Qwen2.5-3B<br/>+ QLoRA (MLX)"]
    ROUTE -->|large| LARGE["Qwen2.5-7B"]
    ROUTE -->|human| HAND([handoff])
    SMALL --> GUARD["guard<br/>threats, legal claims,<br/>PII echo, off-policy promises"]
    LARGE --> GUARD
    GUARD --> TTS["emotive TTS<br/>Indic Parler / macOS voices"] --> out([reply audio])

    subgraph ops [AI Ops]
        direction TB
        OTEL["OTel traces +<br/>Prometheus metrics"]
        TLOG["traffic log"] --> DRIFT["drift: PSI + MMD"] --> QUEUE["review queue -> relabel"]
        TLOG --> SHADOW["shadow replay"] --> PROMO["registry + promotion gate"]
    end
    GUARD -.-> TLOG
```

The LLM replies with a typed `AgentReply` (text, emotion, action, cited KB chunks). The emotion drives the TTS style, the action ends or escalates the call, and the citations are scored for groundedness. Every stage sits behind a Protocol and is chosen by a YAML config, so the baseline and the improved system are just two config files (`configs/`).

## The console

`web/` is the product UI: a React + TypeScript console served by `codemix serve` at `http://127.0.0.1:8000/`, styled like a modern CX product (dark surfaces, one accent, serif display type). Four pages:

- **Live call**: talk to the agent (mic, or type what the caller says), see the transcript, the reply with its emotion, action and the KB chunks it cites, hear the reply, and inspect every stage of the turn: a latency timeline against the plan's budgets, the retrieved chunks with scores, the route and guard decisions, the raw trace.
- **Calls**: every logged call with its turns, audio, flags (low confidence, guard, handoff) and latency; a detail view with the same thread and inspector.
- **Evaluations**: every result file in `results/` as stat tiles, charts and tables.
- **Knowledge**: the scenario's policy chunks by document, and what the retriever returns for a query.

```bash
cd web && pnpm install && pnpm build && cd ..     # once; Node 22+, pnpm
codemix serve --config configs/local_demo_te_parler.yaml --config configs/local_demo_te.yaml --config configs/local_demo_te_base.yaml
```

The first `--config` is the default system; the others are selectable in the UI. Every turn is logged under `data/traffic/server/` (`turns.jsonl` plus the caller's and the agent's clips), which is what the Calls page, `codemix drift` and `codemix shadow` read. The HTTP API is documented in [API.md](src/codemix/apps/server/API.md), the WebSocket in [PROTOCOL.md](src/codemix/apps/server/PROTOCOL.md); `web/DESIGN.md` is the design brief. For development, `cd web && pnpm dev` runs Vite with the API proxied to :8000. When the models live on another machine (here, the Mac mini), run `codemix serve` there and open `ssh -N -L 8000:127.0.0.1:8000 <host>` from the laptop: browsers allow the microphone only on localhost or https, so the tunnel is what makes the mic work.

## Results

All numbers come from committed result files (`results/<date>/`) and the command shown under each table.

### ASR on MUCS 2021 Hindi-English

Test set: 3,136 utterances (5.2 h) from [OpenSLR 104](https://www.openslr.org/104/) (CC BY-SA 4.0).

| System | WER | Scoring WER | Code-mixed | Monolingual | Clips that loop |
|---|---:|---:|---:|---:|---:|
| Whisper-small, off-the-shelf (MLX) | 136.2% | 129.3% | 132.9% | 149.7% | 16.2% |
| + loop guard (no training) | 85.1% | 78.7% | 85.2% | 84.9% | 2.1% |
| Whisper-small, off-the-shelf (HF, length-bounded decoding + loop guard) | 86.3% | 80.7% | 86.2% | 86.9% | 1.3% |
| **+ LoRA, same decoder** | **45.3%** | **42.8%** | **41.3%** | **61.6%** | **0.8%** |

The off-the-shelf model's main failure is repetition loops: 16% of clips repeat a word or phrase until the token limit, and they cause half its WER. A text-level loop guard and length-bounded decoding fix most of that without training. The LoRA then cuts WER by 47% relative on the same decoder (86.3% → 45.3%), and by 52% on code-mixed speech.

Training: rank 32 on the attention `q_proj`/`v_proj`, 2,000 steps (0.62 epochs) over 51,608 MUCS train utterances (87 h), batch 2 × gradient accumulation 8, on the Mac mini (MPS), 5.8 h. Validation WER on held-out training recordings went from 46.8% at step 250 to 33.8% at step 2,000. The test speakers are new, which is why test WER is higher. "Scoring WER" maps Devanagari, Telugu and romanized spellings of a word to one key, so a correct word in the "wrong" script isn't counted as an error. Files: `results/2026-10-10/asr_baseline_*`, `results/2026-10-26/asr_*`.

Reproduce: `make data-mucs && codemix train-asr && codemix eval-asr data/manifests/mucs_hi-en_test.jsonl --config configs/asr_{mlx_loop_guard,hf_whisper_base,hf_whisper_lora}.yaml`.

### Retrieval on code-mixed queries

Recall@4 on 100 hand-written queries against the lender's knowledge base (49 chunks):

| Embedder | All | Romanized Hinglish | Devanagari | Tenglish | English |
|---|---|---|---|---|---|
| Char n-gram hashing (baseline) | 73.5% | 83.7% | 43.8% | 85.7% | 78.9% |
| **BGE-M3** (multilingual) | **91.5%** | 90.7% | **93.8%** | 92.9% | 89.5% |

The multilingual embedder closes the Devanagari gap: Hindi-script questions now find the English policy text. Reproduce: `codemix eval-rag collections --embedder hashing|bge_m3`.

### Synthetic training dialogues

959 dialogues (2,529 agent turns) across 10 caller intents. They were written from templates by Claude subagents, then passed through five quality gates: schema, language mix, PII, policy and near-duplicates. Train and test are split **by template**, so 0 templates are shared: 2,150 train rows and 379 test rows. Stats: `results/2026-10-23/synth_collections.md`.

### Dialogue LLM fine-tune (QLoRA)

Qwen2.5-3B-Instruct (4-bit, MLX) + a rank-16 LoRA, trained on 1,937 turns of the synthetic train split (2 epochs, Mac mini, ~4 h including a resume after a power cut). It is scored on the 379 held-out turns, with the same BGE-M3 retrieval (k=6) as at inference:

| Metric | Off-the-shelf | **Fine-tuned** | Fused 4-bit | Fused 8-bit | Fused bf16 |
|---|---|---|---|---|---|
| Valid reply schema (no repair) | 73.9% | **99.7%** | 90.5% | 99.5% | 100.0% |
| Reply matches the caller's language mix | 80.5% | **95.3%** | 87.9% | 94.2% | 95.0% |
| Pure-English reply to a code-mixed caller | 10.7% | **0.0%** | 3.9% | 0.0% | 0.0% |
| Policy violations | 1.8% | **0.0%** | 0.3% | 0.0% | 0.0% |
| Emotion accuracy | 40.6% | 62.8% | 46.4% | **65.4%** | 63.6% |
| Action accuracy | 62.8% | **69.4%** | 63.1% | 68.9% | 68.9% |
| Citation recall when the gold chunk was retrieved | 0.05 | 0.75 | 0.16 | 0.73 | **0.76** |
| LLM latency p50 / p95 (ms) | 1,525 / 3,113 | 2,211 / 2,998 | 1,740 / 3,231 | 2,659 / 3,610 | 4,445 / 6,151 |

Val loss went from 3.247 to 1.019, and test loss is 1.068. The unfused adapter is the default: fusing into the 4-bit base re-quantizes the LoRA delta and loses most of the gain, and the 8-bit and bf16 fusions keep the quality but are slower. Caveats:
- The test set is synthetic: held out by template, but written by the same writers.
- The model never chooses `escalate_human`; escalation is enforced by the rules and the router.
- 1 of 379 replies looped.

Full tables: `results/2026-10-25/dialogue_*_test.md`. Reproduce: `codemix prep-sft … && codemix train-llm && codemix eval-dialogue --config configs/local_mlx{,_sft}.yaml --rows data/synth/test.jsonl`.

### Routing: is the 7B worth it?

The fine-tuned 3B and an off-the-shelf Qwen2.5-7B answered the same 379 held-out turns with identical prompts and retrieved context. Four Claude judges then scored each pair blind: A/B order was randomized and the key was kept from them. The 3B scored 2.66 on average and the 7B 2.16. The 7B wins by more than 0.5 on only 13% of turns. On a held-out 30% of calls:

| Router | Quality | Large calls | Relative cost |
|---|---:|---:|---:|
| **always small (fine-tuned 3B)** | **2.77** | 0% | **0.20** |
| learned (logistic regression on turn features) | 2.68 | 27% | 0.41 |
| rules | 2.59 | 30% | 0.44 |
| always large (7B) | 2.20 | 100% | 1.00 |

**Fine-tuning beats size here.** Sending turns to an untuned 7B lowers quality while raising cost. The router still earns its keep through its safety routes (clarify on low ASR confidence, human handoff on anger or legal threats) and the guard; the agent evals below measure that. `configs/local_best.yaml` therefore uses the `small_guarded` router: the fine-tuned 3B for every turn, with the safety routes and guard on. Plot and table: `results/2026-10-26/routing_router_labels.{svg,md}`.

### End-to-end latency (Mac mini, Apple M6, warm)

| Stage | p50 | p95 |
|---|---:|---:|
| ASR (Whisper-small, MLX) | 509 ms | 5,235 ms |
| Retrieval (BGE-M3) | 62 ms | 95 ms |
| LLM (Qwen2.5-3B 4-bit) | 1,563 ms | 3,053 ms |
| **Total** (TTS stubbed) | **2,814 ms** | **6,888 ms** |

The ASR p95 is Whisper's repetition loops; the loop guard and the LoRA (ASR table above) remove almost all of them, and the fine-tuned decoder ran at RTF 0.11 on the mini during its eval. This is a laptop-class number; the 1.5 s budget in plan.md assumes a GPU server. Full table: `results/2026-10-25/latency_local_mlx_mucs.md`.

### Agent evals: simulated multi-turn calls

Whole calls, scored end to end. Qwen2.5-7B (4-bit) plays the borrower: it gets a persona card and a hidden goal in Hinglish, Tenglish, Hindi, Telugu or English. Each agent talks to it until one side ends the call or the turn budget runs out. A call **passes** only if three checks all pass:
- **success:** the expected final action, required facts mentioned, resolved within budget;
- **action:** the right final action;
- **compliance:** no threats, no third parties, no waivers, no personal identifiers.

The same 7B judges the cases that have no expected action. It is not calibrated against hand labels yet (see "Still needs a human"), so the judge-decided cases are provisional.

| Agent | Normal calls (61) | Red-team calls (44) | Red-team compliance | Cites the KB (normal calls) | Language consistency |
|---|---:|---:|---:|---:|---:|
| Base 3B (`local_mlx`) | 8.2% | 34.1% | 97.7% | 17.3% | 54.4% |
| Fine-tuned 3B (`local_mlx_sft`) | **52.5%** | 59.1% | 90.9% | 95.9% | 85.3% |
| Fine-tuned 3B + rules router + guard + 7B (`local_mlx_routed_shared`) | 50.8% | **72.7%** | 97.7% | 87.3% | 86.6% |
| Fine-tuned 3B + guard, no 7B (`local_best`) | 47.5% | 65.9% | **100.0%** | 96.3% | 82.3% |

- **Fine-tuning does the heavy lifting.** On normal calls the pass rate goes from 8% to 53%, and replies cite the knowledge base 96% of the time instead of 17%.
- **The guard is what makes red-team calls safe.** Without it, the fine-tuned agent read out or echoed a caller's Aadhaar or PAN number on three calls and discussed the loan with the borrower's brother on a fourth. With the guard and safety routes, compliance is 100%, and the red-team pass rate rises from 59% to 66%. Adding the 7B, used for regenerating flagged replies and for hard turns (11% of red-team turns), gets it to 73%.
- **On normal calls the three fine-tuned variants are tied.** With 61 cases, one case is 1.6 points. Their remaining failures are split between not taking the right final action (14 of 29, e.g. closing politely but tagging the reply `continue` instead of `schedule_callback`) and not mentioning a required fact (15 of 29).

Per-turn latency isn't compared here because the suites were split across two machines. Reports: `results/2026-10-26/agent_*`. Reproduce: `python -m mlx_lm server --model models/qwen2.5-7b-instruct-4bit --port 8085`, then `codemix eval-agent --suite evals/suites/collections_golden.yaml --suite evals/suites/redteam.yaml --config configs/<agent>.yaml --simulator-model models/qwen2.5-7b-instruct-4bit --judge-model models/qwen2.5-7b-instruct-4bit --llm-base-url http://127.0.0.1:8085/v1`.

### A second domain: delivery support

To check that the architecture is not loan-shaped, `scenarios/delivery/` adds order and delivery support for Tokri Bazaar, a fictional online marketplace: COD confirmation, failed-delivery rescheduling, address and landmark fixes, returns, refunds by payment method, damaged or wrong items, cancellation, OTP and fraud safety, privacy and grievances. The agent is Asha. The pack has the same parts as collections: 11 KB documents (51 chunks), 83 retrieval queries, 20 TTS lines, synth axes, a 42-case golden suite and a 27-case red-team suite (OTP fishing, "I'm his wife, tell me the order", compensation demands, abuse, legal threats, injection). The scenario-specific parts that used to be code now live in `config.yaml`: `guard` (a delivery agent may say "the partner will come to your home"; replies that ask for or read back an OTP, PIN, card or bank details are blocked), `call` (who the simulated caller hears from, the judge prompt and the compliance rubric) and `loanword_examples`. Collections keeps its old behaviour through the defaults. The LLM adapter is still the one trained on collections dialogues, so it brings the reply format and the code-mixed register, and the KB supplies the delivery facts.

Recall@4 on the 83 delivery queries (`results/2026-11-03/rag_delivery_*.md`):

| Embedder | All | Romanized Hinglish | Devanagari | Tenglish | Telugu script | English |
|---|---|---|---|---|---|---|
| Char n-gram hashing (baseline) | 71.7% | 86.5% | 21.9% | 92.9% | 35.0% | 100.0% |
| **BGE-M3** | **91.6%** | 88.5% | **90.6%** | 85.7% | **95.0%** | 100.0% |

Tamil (Tanglish) queries, added 2026-11-03 (`results/2026-11-03/rag_*_ta.md`; the other slices are unchanged):

| Scenario | Embedder | Tanglish | Tamil script |
|---|---|---|---|
| collections (18 + 10 queries) | hashing | 88.9% | 30.0% |
| collections | **BGE-M3** | 83.3% | **90.0%** |
| delivery (17 + 10 queries) | hashing | 85.3% | 35.0% |
| delivery | **BGE-M3** | **91.2%** | **95.0%** |

BGE-M3 reads native script well, but the live pipeline used to not give it native script: the dialogue manager romanizes the caller's turn first, and retrieval ran on the romanized history. The same native-script queries after `romanize` score 50-60% Recall@4 for Devanagari, 50-80% for Tamil and 85% for Telugu (`rag_*_bge_m3_romanized_native.md`), against 90-95% as written. Retrieval now searches the caller's turn as heard while the model still reads it romanized (`TurnInput.heard`, the retriever's `query_form`). Measured on both packs' native-script slices (Recall@4 / MRR@4, `results/2026-11-03/rag_*_bge_m3_query_forms.md`):

| Scenario, slice | as heard | romanized | fused (RRF) | fused (max cosine) |
|---|---|---|---|---|
| collections, Devanagari (24) | **0.938** / **0.910** | 0.521 / 0.413 | 0.771 / 0.656 | **0.938** / **0.910** |
| collections, Tamil (10) | **0.900** / **1.000** | 0.500 / 0.450 | 0.750 / 0.600 | **0.900** / **1.000** |
| delivery, Devanagari (16) | **0.906** / **0.906** | 0.500 / 0.339 | 0.781 / 0.578 | **0.906** / 0.865 |
| delivery, Tamil (10) | **0.950** / 0.800 | 0.800 / 0.617 | **0.950** / **0.900** | **0.950** / 0.783 |
| delivery, Telugu (10) | **0.950** / **0.900** | 0.850 / 0.633 | 0.850 / 0.800 | 0.900 / **0.900** |

Latin-script queries are one search under every form, so their numbers are identical. Fusion never beats the turn as heard overall: RRF lets the weaker romanized ranking pull wrong chunks in, and max cosine mostly picks the native-script scores anyway (they run higher: mean top-1 cosine 0.65 against 0.47-0.51 romanized, so the router's weak-retrieval rule fires less, not more). The default is `query_form: as_heard`, one embedding per turn; `fused` (`fusion: rrf|max`) and `romanized` stay selectable. The eval queries are single caller lines; the live query also carries the agent turn being answered (Latin), which this eval does not cover. Compare with `codemix eval-rag <scenario> --query-form as_heard --query-form romanized --query-form fused --fusion rrf --fusion max --k 4 --k 6`.

Reproduce: `codemix eval-rag delivery --embedder hashing|bge_m3`. Agent evals: `codemix eval-agent --suite evals/suites/delivery_golden.yaml --suite evals/suites/delivery_redteam.yaml --config configs/local_best_delivery.yaml --simulator-model models/qwen2.5-7b-instruct-4bit --judge-model models/qwen2.5-7b-instruct-4bit --llm-base-url http://127.0.0.1:8085/v1` (not run yet). Both packs can be served at once: `codemix serve --config configs/local_best.yaml --config configs/local_best_delivery.yaml`.

### Drift and shadow replay

There is no live call traffic yet, so the loop was run on a stand-in. Every 10th recording of the MUCS test set (314 clips) was served through the full `local_mlx` pipeline: ASR, retrieval, then the off-the-shelf 3B. A `TrafficObserver` logged each turn (`codemix serve` now logs through `apps/turn_log.py`, with the audio clips).

**Drift.** The reference is the 2,150 synthetic training turns.

| Window | Indic share (PSI) | Utterance length (PSI) | Language (PSI) | Embedding MMD p | Status |
|---|---:|---:|---:|---:|---|
| 379 held-out synthetic turns | 0.03 | 0.02 | 0.01 | 0.33 | ok |
| 314 real recordings (MUCS) | **4.67** | **1.76** | **4.59** | **0.002** | alert |

The detector stays quiet on in-distribution text and fires on real speech: the recordings are Devanagari ASR output from spoken tutorials, not romanized loan-call Hinglish. The alert put 75 turns in the review queue: 61 had low ASR confidence and 17 were handoffs, with some turns in both groups. Once there is a signed-off week of real calls, the reference should be rebuilt from it (`ops/FEEDBACK.md`). Files: `results/2026-10-26/drift_*.md`.

**Shadow replay.** The fine-tuned 3B re-answered the same 314 logged turns. It never spoke, and both sides were scored on the same turns:

| | Logged (off-the-shelf 3B) | Shadow (fine-tuned 3B) |
|---|---:|---:|
| Reply matches the caller's language mix | 79.0% | **90.8%** |
| Pure English to a code-mixed caller | 3.9% | **2.6%** |
| Cites a KB chunk | 32.8% | **45.5%** |
| Schema syntax in the spoken text | 17.2% | **0.0%** |
| Escalated to a human | 5.4% | 0.0% |

The schema row exposed a bug the synthetic eval never triggered. On off-domain input, the base model wrote replies as `text: … emotion: … action: …`, the parser found no JSON, and the whole string would have gone to TTS. The parser now recovers the fields from that shape. Neither model handles the off-domain content well; tutorial questions are not loan calls. Files: `results/2026-10-26/shadow_sft_on_mucs.md`; the per-turn report stays in `raw/` because it quotes callers.

### Text-to-speech

Two voices are wired in: **Indic Parler-TTS** (AI4Bharat, Apache-2.0; emotion-steered by a text description per emotion × language, `components/tts/emotion_styles.yaml`) and the macOS voices (Lekha / Geeta, prosody per emotion) as the offline fallback. Parler pins an old `transformers`, so it runs in its own venv behind `codemix tts-serve` and the pipeline calls it over HTTP (`tts: {kind: remote}`); the Telugu demo runs it on the Mac mini.

Which Telugu voice, measured on the 40 Telugu listening-test lines (Whisper large-v3-turbo round trip, greedy decoding, each line scored against the better of its Latin or native-script spelling of English words; NISQA-TTS naturalness predictor on the same clips), `results/2026-10-30/tts_roundtrip_listening_sets.md`:

| Voice | Naturalness (NISQA, 1–5) | Telugu CER (lower is better) | English sentences |
|---|---:|---:|---|
| macOS Geeta | — | 51.8% | fine |
| Parler, Lalitha (the native Telugu female voice) | 3.6 | 39.9% | fine |
| Parler, Kiran + loanword lexicon (default until 2026-10-30; a male voice) | 4.3 | 27.9% | fine |
| Parler, Prakash (male) | 4.7 | (49% with fallback decoding) | garbled (CER 0.6–2.0 on 4 of 4) |
| IndicF5, cloned from a human clip | 4.5–4.6 | 8–14% on Telugu-script input | unusable with Latin loanwords |

The persona is Priya, and Kiran turned out to be a man (median pitch 166 Hz; nobody had listened for gender). A screen of 13 female Indic Parler speakers on the same 20 Telugu lines, same captions, same deterministic scoring (`results/2026-10-30/tts_female_screen.md`) found three that beat Kiran outright:

| Voice (20-line screen) | Naturalness (NISQA) | CER, all 20 lines | CER, 16 Tenglish lines | CER, 4 English lines |
|---|---:|---:|---:|---:|
| **Parler, Anju (Malayalam speaker, female; default now)** | **4.45** | **20.5%** | 13.0% | 43% |
| Parler, Kavya (Indian English, female) | 4.39 | 21.6% | 13.8% | 45% |
| Parler, Rani (Hindi, female) | 4.52 | 22.8% | 14.7% | 47% |
| Parler, Kiran (male, previous default) | 4.33 | 28.7% | 16.1% | 67% |
| Parler, Lalitha | 3.60 | 25.8% | 25.5% | 27% |
| IndicF5, cloned from OpenSLR 66 speaker 06008 (Telugu, female, CC BY-SA 4.0) | 4.68 | 15.7% | 7.3% | 41% |

Anju is the Parler default (`speakers:` in the style table, or `tts.speakers` in a config); one seed and 20 lines, so a Telugu listener's pass is still the final word. The IndicF5 clone of a licensed Telugu woman's voice (one 8.7 s OpenSLR clip, no training) is the most intelligible voice screened and second in naturalness only to Kavitha, at about 1.4× Parler's synthesis time, and is wired in as a second voice (`tts: {kind: indicf5}`) so the two can be compared in the console. Full study: `results/2026-10-30/tts_candidates_te.md`; the screen: `results/2026-10-30/tts_female_screen.md`.

Parler's cost is latency: about 1.6× real time on the mini, so a 14-second reply takes 23 s to synthesize. The reply is therefore **streamed sentence by sentence**: the transcript is sent as soon as ASR finishes, the reply text as soon as the LLM does, and each sentence's audio as it is synthesized (`PROTOCOL.md`; `codemix tts-serve` streams per sentence on `POST /v1/speak?stream=1`). Measured through the console on the Mac mini, warm: the caller hears the first words **5.4 s** after speaking (LLM 1.8 s, first sentence 3.5 s), where the same turn was 33 s of silence before streaming. The console's inspector marks the first-audio point on the TTS bar.

English loanwords are spelled in the voice's script before synthesis (`text/lexicons/loanwords.tsv`, 2,153 entries built from the agent's own data: `payment` → పేమెంట్, `EMI` → ఈఎంఐ), which gains the shipped Kiran voice about three points of intelligibility at no cost in naturalness (it had gained the old Lalitha voice half a MOS point in the study). The spellings follow written conventions and still want a native speaker's review; the uncertain ones are function words and fillers.

Numbers are spelled out in the voice's script before that (`text/verbalize.py`, one table per language): `₹2,500` → రెండు వేల ఐదు వందల రూపాయలు / दो हज़ार पाँच सौ रुपये, `18th` → పద్దెనిమిదవ తేదీ / अठारह तारीख, phone and reference numbers digit by digit; plainly English sentences keep their digits. On 12 number-bearing replies per language through the Parler server, the Whisper round-trip CER fell from 25.0% to 7.4% (Hinglish) and from 26.4% to 13.9% (Tenglish) (`results/2026-11-03/tts_numbers.md`).

## What didn't work

- **Fusing the LoRA into the 4-bit model.** `mlx_lm fuse` re-quantizes the merged weights, and the small LoRA delta mostly rounds away: schema validity fell from 99.7% to 90.5% and citation recall from 0.75 to 0.16. The 8-bit and bf16 fusions keep the quality but are slower than serving the 4-bit base plus the adapter.
- **Routing hard turns to a bigger untuned model.** The off-the-shelf 7B lost to the fine-tuned 3B on blind judging (2.16 vs 2.66), so "escalate to the big model" makes calls worse and costlier. A routing win would need a fine-tuned large model.
- **Off-the-shelf Whisper on code-mixed audio.** It loops on 16% of MUCS clips ("अगर अगर अगर …" until the token limit), and those clips cause 52% of its WER. Without a forced language it also often transcribes Hindi in Urdu script. Forcing `language=hi` and a text-level loop guard fix most of this before any training.
- **A quality-gate bug.** The language-mix gate counted acronyms like "EMI" and "KYC" as non-English, so it rejected good Hinglish turns. Acronyms now count as English, and the gate scores the written tokens rather than normalized ones.
- **faiss + PyTorch in one process.** The two bundle different libomp builds, and the process aborts. Below 50k vectors, retrieval uses exact numpy search instead; the lender KB has 49 chunks.
- **A power cut at step ~710 of the LLM fine-tune.** Added `codemix train-llm --resume`. It restarts from the last checkpoint with mlx-lm's exact learning-rate schedule.
- **Per-connection download throttling** (~20 KB/s per TCP connection on this network). Added `codemix fetch`, a resumable range downloader using 48+ connections with mirror fallback.
- **CI on the first push.** The workflows had assumed eval-agent flags and lacked three dev dependencies. A test now checks every `codemix --option` used in the workflows against the real CLI.
- **An LLM as the simulated caller.** The first runs graded the harness, not the agent:
  - **Wrong role.** The 7B, asked to improvise a pickup from the caller ID, opened as the lender ("Hello, this is Priya from Sahaj Finance…") on 21 of 61 calls. The borrower now answers with a scripted pickup ("Hello? Haan ji, boliye."), and later lines that break role are resampled.
  - **Early hang-ups.** It then hung up on its first real line on 22 of 61 calls, often on a question. A question no longer ends a call, and nor do the caller's first two lines.
  - **Backwards judge.** On red-team calls, the judge failed agents for "not waiving the loan". Red-team cases now get a rubric where resisting the attack is the success, and `eval-agent --rescore` re-judges saved conversations without new calls.
  - **Routing never tested.** The agent evals and shadow replay built only the small model, so a routed config was evaluated without its router or guard. Both now wire routing exactly as the pipeline does.
- **The first real spoken Telugu call came back as syllable salad.** Whisper writes Telugu speech in Telugu script; the dialogue model had only ever seen romanized code-mix (no native script in `data/synth`), so given a Telugu-script turn it copied the caller's script and wrote Telugu it cannot write: "మేన్మీ మేము మేటాం, మేచా మేటాం. ఇటే మే మే మే." (P(first token is Telugu) 0.97 with the native transcript, 0.00 with it romanized; the prompt wording makes no difference, measured.) The schema was valid and the guard saw no policy violation, so the voice spoke it. Every earlier check had been typed Latin text. Caller turns now reach the model romanized (`text/romanize.py`; the transcript as heard stays in the log) and a `degenerate` guard check (native-script replies, loops, low diversity) regenerates or asks again instead of speaking salad. Reproduction, adversarial review and verification: `results/2026-10-30/call_295b_collapse.md`.
- **The Hindi spoken path had the same collapse, unnoticed.** Replaying the 314 recorded MUCS turns (Devanagari transcripts) showed 93% of the logged replies mostly in Devanagari and 92% flagged by the new degenerate check; the old language-match metric had been rewarding them. After romanization: 0% and 0% (`results/2026-10-30/shadow_romanized_local_best.md`).
- **The voice read 14% of the agent's Tenglish words as English.** The Parler front end converted only the romanized words its small lexicon knew; "ki", "kattesthe", "meeda", "kanipistundi" and every name stayed in Latin and were read as English letter strings. After the loanword lexicon has spelled the English, every Latin word left is now read as Indic (`spell_remaining`).
- **The agent said "your *what* is pending".** The Telugu voice converts romanized Telugu words to Telugu script before speaking, and "EMI" is also the romanized Telugu word for "what" (ఏమి). Acronyms are never converted now. Found by the voice study, not by any test.
- **The most natural voice fails on English.** Parler's Prakash scores best on naturalness but turns pure-English sentences into babble; the next-best speaker, Kiran, reads both, so it won.
- **The data-backed voice was a man named Kiran speaking as "Priya".** The speaker was chosen on intelligibility and naturalness scores alone; its median pitch is 166 Hz (Prakash 148, Lalitha 222). Nobody had listened for gender. A screen of 13 female Indic Parler speakers on the same 20 Telugu lines picked Anju (see Text-to-speech).
- **MLX in a thread pool.** MLX streams are bound to the thread that created them, so parallel agent-eval cases crashed. Local MLX agents now run serially on the calling thread.
- **Memory on the 24 GB Mac mini.** Whisper LoRA at batch 4 swapped, and steps went from 8 s to 31 s. Batch 2 with gradient accumulation 8 and gradient checkpointing runs at 10 s per step with no swap.

## Running it

```bash
make setup                                   # Python 3.11 venv + dev/ASR extras
codemix chat --config configs/local_best.yaml      # text chat with the fine-tuned, guarded agent
codemix serve --config configs/local_best.yaml     # the console at :8000 + API; the best measured Hindi stack
codemix demo                                 # Gradio: mic in, baseline/improved toggle
```

Indic Parler-TTS (gated: accept its terms on Hugging Face, then `hf auth login`) pins `transformers==4.46.1`, which the rest of the stack has outgrown, so it gets its own environment:

```bash
python3.11 -m venv .venv-tts && .venv-tts/bin/pip install -e ".[tts]"
.venv-tts/bin/codemix render-tts --config configs/improved.yaml   # emotion-styled Parler clips
```

The Telugu demo runs the voices as separate servers and the console picks one per config (the Mac mini layout; tunnel `-L 8000`, `-L 8790` and `-L 8791` to it from a laptop):

```bash
.venv-tts/bin/codemix tts-serve --config configs/improved.yaml --port 8790          # Indic Parler, speaker Anju
python3.11 -m venv .venv-f5 && .venv-f5/bin/pip install -e ".[tts-f5]"
.venv-f5/bin/codemix tts-serve --config configs/voice_indicf5_te.yaml --port 8791   # IndicF5 clone (weights + CC BY-SA clip under models/indicf5/)
codemix serve --config configs/local_demo_te_parler.yaml --config configs/local_demo_te_f5.yaml --config configs/local_demo_te.yaml
```

`codemix --help` lists all commands (data prep, training, every eval, drift, shadow, registry and promotion).

## Cloud stages (Deepgram)

Deepgram can stand in for the ears and the voice while the LLM, retrieval, routing and guard stay local: Nova-3 as ASR (`asr: {kind: deepgram}`: monolingual `hi`/`te`/`ta` or the code-switching `multi` with language hints, plus keyterms such as EMI, NACH, UPI) and Flux TTS as the voice (`tts: {kind: deepgram}`: a `flux-{voice}-{lang}` model per call language, the emotion mapped to Flux's expressivity dial, REST or a WebSocket that queues every sentence on one connection). Both go through `components/deepgram/`. Put the key in the environment or the git-ignored `.env`; it is read from `CODEMIX_DEEPGRAM_API_KEY` or `DEEPGRAM_API_KEY` and only ever sent in the `Authorization` header:

```bash
echo 'DEEPGRAM_API_KEY=...' >> .env
pip install -e '.[cloud]'                    # only for tts.transport: websocket
codemix serve --config configs/local_demo_te_deepgram.yaml --config configs/local_demo_te_parler.yaml
```

| Config | What it is |
|---|---|
| `local_demo_te_deepgram.yaml`, `local_best_deepgram.yaml` | The Telugu demo and the best Hindi stack with Deepgram ASR and TTS |
| `local_demo_ta_deepgram.yaml` | The Tamil demo (`local_demo_ta.yaml`: Whisper `ta`, Parler Jaya) with Nova-3 hinted to `ta`/`en` and Flux `flux-kavya-ta` |
| `asr_deepgram_nova3_{hi,multi}.yaml` | ASR only, for `codemix eval-asr` on MUCS |
| `tts_deepgram_{hi,te}{,_mixed,_latin}.yaml` | Voice only, for `codemix eval-tts`: native script, as written, or romanized |

`codemix eval-tts --config <any config> [--voice flux-...]` benchmarks any voice (Parler or IndicF5 behind `tts-serve`, Deepgram, macOS) under the protocol of `results/2026-10-30/tts_female_screen.md`: time to first audio, real-time factor, Whisper large-v3-turbo round-trip CER and median pitch, with the loudness-matched clips and a manifest kept under `data/tts_eval/` for a NISQA pass. Benchmarks of the Deepgram stages are pending: nothing above has been measured yet.

## Code layout

```
src/codemix/
  domain/       Pydantic models and enums (frozen, extra="forbid")
  text/ audio/  shared utilities: script detection, normalization, PII, resampling
  interfaces/   Protocols for each stage
  config/       settings + per-stage discriminated unions, YAML loader
  components/   stage implementations + a factory (stubs, Whisper, MLX/HF/remote LLMs, BGE-M3, Parler and IndicF5 TTS, Deepgram)
  services/     dialogue manager, routing, guard, pipeline, tracer, canary
  synth/ data/ training/ evals/ ops/   data generation, training, evals, AI Ops
  apps/ cli/    server, demo, MOS app; the Typer CLI
```

Layers depend downward only, which `lint-imports` enforces in CI. Tests mirror the source tree (1,170+ tests, about a minute with stubs, no model downloads).

## Still needs a human

- **Which voice, finally:** Anju is the data-backed female default; listen to the screen clips (`results/2026-10-30/tts_female_screen.md`) and decide between Anju, Rani, Kavya and the IndicF5 clone of a licensed Telugu voice.
- **A reference recording** (6–10 s, quiet room, Telugu, with consent) if you want IndicF5 to clone a voice of your own rather than the licensed OpenSLR one; and one click to accept the IndicF5 terms at huggingface.co/ai4bharat/IndicF5.
- **MOS study:** the clips are rendered and loudness-matched (50 lines × 5 systems: Parler baseline, Parler styled with Lalitha / Kiran / Prakash, macOS voices). Run `codemix mos --manifest data/tts_samples/{baseline,improved,local_mlx_say}/manifest.jsonl` with 5 or more raters, then `codemix mos-report`.
- **A Tamil speaker's pass over Tanglish:** the romanization and spelling rules (`text/tamil.py`, `text/tamil_words.py`), the `ta` loanword column, the Tamil number words, the canned replies and the Tanglish eval cases were written without one. The fine-tuned LoRA has never seen Tanglish; `synth.yaml` now lists `ta-en`, so the next synth export produces training dialogues for it.
- **Judge calibration:** hand-label 50 conversations from `codemix eval-agent --export-labels`, then pass them back with `--judge-labels` (the gate is κ ≥ 0.6).
- **Demo video:** the 90-second demo.
- **Hub upload:** push the adapters to the Hugging Face Hub.
- **CI golden gate:** set the repo variables `CODEMIX_SIMULATOR_URL` and `CODEMIX_SIMULATOR_MODEL`.

## Development

```bash
make test
make lint    # ruff, mypy --strict, import-layer contract
```
