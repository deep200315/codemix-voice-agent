# TTS benchmark: local_demo_te_f5 (remote)

- Lines: `scenarios/collections/eval/tts_lines.yaml` (40); clips loudness-matched to -20 dBFS in `data/tts_eval/tts_bench_indicf5_te` (`manifest.jsonl` for NISQA).
- Intelligibility: Whisper `models/whisper-large-v3-turbo` round trip (greedy, no fallback), CER after scoring normalization against the better of the line as written and its native-script spelling.
- Time to first audio: call to the first streamed chunk, after one unrecorded warm-up line.
- Run 2026-11-03 11:32 UTC.

| slice | lines | CER best | CER vs written | CER vs native | f0 median Hz | TTFA p50 ms | TTFA p95 ms | RTF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 40 | 16.7% | 24.8% | 19.5% | 244 | 11235 | 12449 | 2.87 |
| te-en code-mixed | 30 | 7.1% | 16.1% | 7.1% | 242 | 10996 | 12362 | 2.96 |
| te-en English | 10 | 45.7% | 50.9% | 56.8% | 249 | 11901 | 12427 | 2.61 |

| line | CER best | TTFA ms | RTF | f0 Hz | Whisper heard |
|---|---:|---:|---:|---:|---|
| neutral-te-en-01 | 4.1% | 11681 | 2.63 | 238 | namaskara nenu demolendnundi priya mataladutunanu |
| neutral-te-en-02 | 19.4% | 9971 | 3.14 | 247 | mi neks imaya du deta padiheno tedi |
| neutral-te-en-03 | 8.1% | 9507 | 3.34 | 255 | miru yu piyayi dvara pement cheyavachchu |
| neutral-te-en-04 | 14.0% | 10622 | 2.81 | 247 | mi autstandi amont panyandu vela rupayalu |
| neutral-te-en-05 | 7.1% | 10668 | 2.79 | 238 | nenu miku pement linka es emes lo panpistanu |
| neutral-te-en-06 | 2.9% | 10079 | 3.33 | 235 | ipudu matladataniki miku taimu unda |
| neutral-te-en-07 | 50.0% | 11918 | 2.61 | 245 | yuvara las pementa varinta monta mo� |
| neutral-te-en-08 | 53.2% | 11884 | 2.67 | 250 | mi pi tudi dimulana apa aura nitabangi |
| empathetic-te-en-01 | 9.4% | 11729 | 2.66 | 239 | ardhamayandi salari letayite nijanga stresga untundi |
| empathetic-te-en-02 | 7.5% | 10291 | 3.03 | 235 | parva ledu manama kalisi oka iji plan cheda |
| empathetic-te-en-03 | 16.7% | 10463 | 2.96 | 242 | miku edet kanvint ga untundo chepapandi |
| empathetic-te-en-04 | 10.7% | 12448 | 2.55 | 250 | int lo medikala emarjansi unte mundu familini chuskondi |
| empathetic-te-en-05 | 7.9% | 12700 | 2.51 | 235 | fula amont ipudu kastamaite parshiyala pement kuda cheyavachchu |
| empathetic-te-en-06 | 4.8% | 10667 | 3.04 | 264 | miru nijayatiga chepinanduku tank yu andi |
| empathetic-te-en-07 | 0.0% | 11604 | 2.70 | 238 | i understand this must be a dificult month for you |
| empathetic-te-en-08 | 65.5% | 12451 | 2.54 | 247 | printu vari vi api ap apa� |
| cheerful-te-en-01 | 10.2% | 7835 | 4.20 | 249 | chalabagundi mi pement saksful ga risivaindi |
| cheerful-te-en-02 | 4.7% | 11606 | 2.97 | 250 | kangrachuleshans mi lon purtiga klos aindi |
| cheerful-te-en-03 | 5.4% | 10349 | 3.45 | 247 | tankyu mito matladata chala bagundi |
| cheerful-te-en-04 | 7.5% | 7402 | 4.89 | 242 | supara mi ato debit ipadu aktivet ayindi |
| cheerful-te-en-05 | 10.6% | 11001 | 3.00 | 255 | miru taima ki peche saru andu ke let fi emi ledu |
| cheerful-te-en-06 | 8.5% | 11902 | 2.66 | 232 | manchi varta mi ekstenshana rikvesta apru aindi |
| cheerful-te-en-07 | 84.4% | 11956 | 2.54 | 264 | gragu kragu � |
| cheerful-te-en-08 | 61.9% | 10634 | 3.05 | 255 | tanku so mach ma� |
| firm-te-en-01 | 8.2% | 12104 | 2.48 | 242 | mi i emya rendu nelaluga pendinglo undi i vara kliyar cheyali |
| firm-te-en-02 | 3.9% | 11280 | 2.81 | 238 | dayachesi e det ki pement chestaro kanfa cheyandi |
| firm-te-en-03 | 0.0% | 10990 | 2.86 | 224 | dyu det tarvata palasi prakara let fi padutundi |
| firm-te-en-04 | 3.9% | 11208 | 2.77 | 258 | idi mudo rimaindara ishukravara lopu pement cheyali |
| firm-te-en-05 | 1.9% | 12256 | 2.51 | 240 | pement alasya ayate mi kredit skor mida efekt untundi |
| firm-te-en-06 | 6.5% | 10629 | 3.08 | 242 | dayachesi i roje kanisa minima amont katandi |
| firm-te-en-07 | 69.6% | 12393 | 2.50 | 247 | vara ema i ava karadu |
| firm-te-en-08 | 0.0% | 12397 | 2.45 | 250 | a late fi vil aply if the payment is not made by the due date |
| apologetic-te-en-01 | 8.3% | 11096 | 2.96 | 250 | kshamin chandi ronga taim lo kal chesinandiku sari |
| apologetic-te-en-02 | 6.7% | 10320 | 2.96 | 231 | sari mavaipu nundi tapu rimaindar ochchindi |
| apologetic-te-en-03 | 1.9% | 11522 | 2.49 | 242 | kshami chandi mi pement sistam lo let ga apdet ayindi |
| apologetic-te-en-04 | 9.1% | 11796 | 2.44 | 242 | inkanvinski kshaminchandi nenu ipude chek chestanu |
| apologetic-te-en-05 | 0.0% | 10080 | 2.85 | 231 | miku mali mali kal vachchinanduku sari andi |
| apologetic-te-en-06 | 1.9% | 11262 | 2.58 | 231 | tapu ma vaipununde jarigindi let fi rivars chestamu |
| apologetic-te-en-07 | 1.7% | 11631 | 2.40 | 245 | i am sory for the trouble let me fix this for you right avay |
| apologetic-te-en-08 | 70.8% | 10823 | 2.65 | 264 | palayisa tarindi marindi to to marindi to to marindi to � |
