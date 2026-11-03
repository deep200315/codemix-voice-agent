# TTS benchmark: local_demo_te_parler (remote)

- Lines: `scenarios/collections/eval/tts_lines.yaml` (40); clips loudness-matched to -20 dBFS in `data/tts_eval/tts_bench_parler_anju_te` (`manifest.jsonl` for NISQA).
- Intelligibility: Whisper `models/whisper-large-v3-turbo` round trip (greedy, no fallback), CER after scoring normalization against the better of the line as written and its native-script spelling.
- Time to first audio: call to the first streamed chunk, after one unrecorded warm-up line.
- Run 2026-11-03 10:31 UTC.

| slice | lines | CER best | CER vs written | CER vs native | f0 median Hz | TTFA p50 ms | TTFA p95 ms | RTF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 40 | 21.1% | 27.5% | 26.8% | 225 | 7843 | 12220 | 1.91 |
| te-en code-mixed | 30 | 14.0% | 22.3% | 14.4% | 226 | 7040 | 10395 | 1.88 |
| te-en English | 10 | 42.3% | 43.1% | 64.0% | 214 | 10102 | 13972 | 1.98 |

| line | CER best | TTFA ms | RTF | f0 Hz | Whisper heard |
|---|---:|---:|---:|---:|---|
| neutral-te-en-01 | 2.0% | 6446 | 1.70 | 231 | namaskara nenu demolen nundi priya matladutunanu |
| neutral-te-en-02 | 38.9% | 5628 | 1.76 | 219 | neksta emay dudita pareno tedi |
| neutral-te-en-03 | 8.1% | 4712 | 1.71 | 228 | miru yupiyayi dvara pemint cheyavachchu |
| neutral-te-en-04 | 9.3% | 4820 | 1.75 | 217 | mi autstandi amaunt panundu velarupayalu |
| neutral-te-en-05 | 9.5% | 5862 | 1.71 | 252 | nenu miku pement linku asemes lo panpisdanu |
| neutral-te-en-06 | 17.6% | 5357 | 1.77 | 266 | ipudu matladataniku imi kutai munda |
| neutral-te-en-07 | 5.7% | 9591 | 1.72 | 227 | your last payment vas received on the 10th thank you |
| neutral-te-en-08 | 78.7% | 7911 | 1.64 | 203 | karitu garitu garitu gari gara� |
| empathetic-te-en-01 | 7.5% | 9521 | 1.72 | 226 | arthamaindi salari leta ayate nijanga strasga untundi |
| empathetic-te-en-02 | 7.5% | 6725 | 1.70 | 224 | parvaledu mana kalisi oka isi pla chida |
| empathetic-te-en-03 | 26.2% | 7470 | 1.77 | 226 | miku e te kanvini entundo chapandi |
| empathetic-te-en-04 | 12.5% | 12149 | 2.19 | 211 | inplo medikal emarjansi unte mundu fyamali chuskondi |
| empathetic-te-en-05 | 4.8% | 10119 | 1.93 | 223 | pul amant ipudu kashtamaite parshyal pement kuda cheyavachchu |
| empathetic-te-en-06 | 4.8% | 6990 | 1.73 | 230 | miru nijayatiga chepinanduku thankyu andi |
| empathetic-te-en-07 | 0.0% | 9126 | 1.77 | 217 | i understand this must be a dificult month for you |
| empathetic-te-en-08 | 181.0% | 10612 | 1.89 | 210 | kararara kararararararararararararararararararararararararararararara… |
| cheerful-te-en-01 | 22.4% | 2907 | 1.99 | 274 | chalabagundi mita peymint sakspulga risivayandi |
| cheerful-te-en-02 | 15.9% | 6331 | 1.90 | 274 | congratulations mi lona purti ga klo aindi |
| cheerful-te-en-03 | 13.5% | 5322 | 1.82 | 315 | tangyu mito matla data chala ba undi |
| cheerful-te-en-04 | 82.5% | 6212 | 1.93 | 258 | supar kod merl raid moadi shifraso mi ato debit ipudi aktvetayindi |
| cheerful-te-en-05 | 12.8% | 7089 | 1.91 | 315 | miru taim ki peche saru andu ke let piyemi ledu |
| cheerful-te-en-06 | 4.3% | 6285 | 1.81 | 311 | manchi varta mi ekstenshana rikvest apru ayindi |
| cheerful-te-en-07 | 82.2% | 7584 | 2.20 | 259 | gragu karagu |
| cheerful-te-en-08 | 61.9% | 5971 | 2.07 | 290 | taku samachu machu varalya sita |
| firm-te-en-01 | 8.2% | 9371 | 1.86 | 232 | mi i amai rendu nalaluga pending lo undi ivara kliyar cheyali |
| firm-te-en-02 | 7.8% | 6743 | 1.74 | 215 | dayachesi edet ki pemint chestaru kanfaram cheyandi |
| firm-te-en-03 | 2.1% | 6291 | 1.68 | 222 | dyu det tarvata palasi prakara let vi padutundi |
| firm-te-en-04 | 9.8% | 9050 | 1.80 | 222 | idi mudo rimaindara isukravara lop pemend cheyali |
| firm-te-en-05 | 17.0% | 10584 | 2.51 | 214 | pement alasima aite mi kritis kormida efekt runtundi |
| firm-te-en-06 | 21.7% | 8208 | 2.06 | 228 | daicha esi i roje kanisaminupa amauta katandi |
| firm-te-en-07 | 0.0% | 11855 | 2.14 | 209 | your emi is nov overdue please clear it by this friday |
| firm-te-en-08 | 0.0% | 14304 | 2.10 | 232 | a late fi vil aply if the payment is not made by the due date |
| apologetic-te-en-01 | 12.5% | 7775 | 1.95 | 189 | pshami chandi ra taim lo kal chesalanduku sari |
| apologetic-te-en-02 | 11.1% | 8559 | 2.25 | 236 | sari mavaipunundi tapu rimaindaru uchchindi |
| apologetic-te-en-03 | 9.4% | 9110 | 1.96 | 210 | kshami chandi mira pement sistam lo letga apdet aindi |
| apologetic-te-en-04 | 7.3% | 9960 | 1.91 | 184 | in kanvinyanski kshami chandi nenu ipude chek chestanu |
| apologetic-te-en-05 | 4.7% | 10165 | 1.97 | 196 | biku mali mali kal vachchinanduku sari endi |
| apologetic-te-en-06 | 7.7% | 9537 | 2.00 | 188 | tapu mavaipu nunde jarindi lit fi rivars chestamu |
| apologetic-te-en-07 | 1.7% | 13567 | 2.24 | 202 | i am sory for the trouble let me fix this for you right avay |
| apologetic-te-en-08 | 12.0% | 11558 | 2.03 | 210 | apologies that reminder vad sent u by mistake |
