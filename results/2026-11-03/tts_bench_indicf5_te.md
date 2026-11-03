# TTS benchmark: local_demo_te_f5 (remote)

- Lines: `scenarios/collections/eval/tts_lines.yaml` (40); clips loudness-matched to -20 dBFS in `data/tts_eval/tts_bench_indicf5_te` (`manifest.jsonl` for NISQA).
- Intelligibility: Whisper `models/whisper-large-v3-turbo` round trip (greedy, no fallback), CER after scoring normalization against the better of the line as written and its native-script spelling.
- Time to first audio: call to the first streamed chunk, after one unrecorded warm-up line.
- Run 2026-11-03 10:41 UTC.

| slice | lines | CER best | CER vs written | CER vs native | f0 median Hz | TTFA p50 ms | TTFA p95 ms | RTF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 40 | 16.7% | 24.8% | 19.5% | 244 | 12025 | 15585 | 3.16 |
| te-en code-mixed | 30 | 7.1% | 16.1% | 7.1% | 242 | 11712 | 13976 | 3.26 |
| te-en English | 10 | 45.7% | 50.9% | 56.8% | 249 | 12290 | 15645 | 2.85 |

| line | CER best | TTFA ms | RTF | f0 Hz | Whisper heard |
|---|---:|---:|---:|---:|---|
| neutral-te-en-01 | 4.1% | 11112 | 2.50 | 238 | namaskara nenu demolendnundi priya mataladutunanu |
| neutral-te-en-02 | 19.4% | 11472 | 3.61 | 247 | mi neks imaya du deta padiheno tedi |
| neutral-te-en-03 | 8.1% | 9617 | 3.38 | 255 | miru yu piyayi dvara pement cheyavachchu |
| neutral-te-en-04 | 14.0% | 10106 | 2.67 | 247 | mi autstandi amont panyandu vela rupayalu |
| neutral-te-en-05 | 7.1% | 10217 | 2.68 | 238 | nenu miku pement linka es emes lo panpistanu |
| neutral-te-en-06 | 2.9% | 9755 | 3.22 | 235 | ipudu matladataniki miku taimu unda |
| neutral-te-en-07 | 50.0% | 11479 | 2.51 | 245 | yuvara las pementa varinta monta mo� |
| neutral-te-en-08 | 53.2% | 10789 | 2.43 | 250 | mi pi tudi dimulana apa aura nitabangi |
| empathetic-te-en-01 | 9.4% | 11225 | 2.54 | 239 | ardhamayandi salari letayite nijanga stresga untundi |
| empathetic-te-en-02 | 7.5% | 10316 | 3.04 | 235 | parva ledu manama kalisi oka iji plan cheda |
| empathetic-te-en-03 | 16.7% | 10157 | 2.87 | 242 | miku edet kanvint ga untundo chepapandi |
| empathetic-te-en-04 | 10.7% | 11835 | 2.43 | 250 | int lo medikala emarjansi unte mundu familini chuskondi |
| empathetic-te-en-05 | 7.9% | 12431 | 2.46 | 235 | fula amont ipudu kastamaite parshiyala pement kuda cheyavachchu |
| empathetic-te-en-06 | 4.8% | 10546 | 3.00 | 264 | miru nijayatiga chepinanduku tank yu andi |
| empathetic-te-en-07 | 0.0% | 11451 | 2.66 | 238 | i understand this must be a dificult month for you |
| empathetic-te-en-08 | 65.5% | 12243 | 2.50 | 247 | printu vari vi api ap apa� |
| cheerful-te-en-01 | 10.2% | 8738 | 5.00 | 249 | chalabagundi mi pement saksful ga risivaindi |
| cheerful-te-en-02 | 4.7% | 14000 | 3.59 | 250 | kangrachuleshans mi lon purtiga klos aindi |
| cheerful-te-en-03 | 5.4% | 12765 | 4.26 | 247 | tankyu mito matladata chala bagundi |
| cheerful-te-en-04 | 7.5% | 9289 | 6.34 | 242 | supara mi ato debit ipadu aktivet ayindi |
| cheerful-te-en-05 | 10.6% | 13311 | 3.63 | 255 | miru taima ki peche saru andu ke let fi emi ledu |
| cheerful-te-en-06 | 8.5% | 13947 | 3.11 | 232 | manchi varta mi ekstenshana rikvesta apru aindi |
| cheerful-te-en-07 | 84.4% | 15699 | 3.33 | 264 | gragu kragu � |
| cheerful-te-en-08 | 61.9% | 13220 | 3.79 | 255 | tanku so mach ma� |
| firm-te-en-01 | 8.2% | 13740 | 2.82 | 242 | mi i emya rendu nelaluga pendinglo undi i vara kliyar cheyali |
| firm-te-en-02 | 3.9% | 13218 | 3.29 | 238 | dayachesi e det ki pement chestaro kanfa cheyandi |
| firm-te-en-03 | 0.0% | 11225 | 2.92 | 224 | dyu det tarvata palasi prakara let fi padutundi |
| firm-te-en-04 | 3.9% | 12777 | 3.15 | 258 | idi mudo rimaindara ishukravara lopu pement cheyali |
| firm-te-en-05 | 1.9% | 16698 | 3.43 | 240 | pement alasya ayate mi kredit skor mida efekt untundi |
| firm-te-en-06 | 6.5% | 12701 | 3.67 | 242 | dayachesi i roje kanisa minima amont katandi |
| firm-te-en-07 | 69.6% | 15579 | 3.14 | 247 | vara ema i ava karadu |
| firm-te-en-08 | 0.0% | 13760 | 2.72 | 250 | a late fi vil aply if the payment is not made by the due date |
| apologetic-te-en-01 | 8.3% | 11590 | 3.09 | 250 | kshamin chandi ronga taim lo kal chesinandiku sari |
| apologetic-te-en-02 | 6.7% | 10953 | 3.14 | 231 | sari mavaipu nundi tapu rimaindar ochchindi |
| apologetic-te-en-03 | 1.9% | 12542 | 2.71 | 242 | kshami chandi mi pement sistam lo let ga apdet ayindi |
| apologetic-te-en-04 | 9.1% | 13028 | 2.69 | 242 | inkanvinski kshaminchandi nenu ipude chek chestanu |
| apologetic-te-en-05 | 0.0% | 12215 | 3.45 | 231 | miku mali mali kal vachchinanduku sari andi |
| apologetic-te-en-06 | 1.9% | 13770 | 3.16 | 231 | tapu ma vaipununde jarigindi let fi rivars chestamu |
| apologetic-te-en-07 | 1.7% | 12336 | 2.55 | 245 | i am sory for the trouble let me fix this for you right avay |
| apologetic-te-en-08 | 70.8% | 11730 | 2.87 | 264 | palayisa tarindi marindi to to marindi to to marindi to � |
