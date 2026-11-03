# TTS benchmark: local_demo_te_parler (remote)

- Lines: `scenarios/collections/eval/tts_lines.yaml` (40); clips loudness-matched to -20 dBFS in `data/tts_eval/tts_bench_parler_anju_te` (`manifest.jsonl` for NISQA).
- Intelligibility: Whisper `models/whisper-large-v3-turbo` round trip (greedy, no fallback), CER after scoring normalization against the better of the line as written and its native-script spelling.
- Time to first audio: call to the first streamed chunk, after one unrecorded warm-up line.
- Run 2026-11-03 11:23 UTC.

| slice | lines | CER best | CER vs written | CER vs native | f0 median Hz | TTFA p50 ms | TTFA p95 ms | RTF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 40 | 21.1% | 27.5% | 26.8% | 225 | 10587 | 14737 | 2.62 |
| te-en code-mixed | 30 | 14.0% | 22.3% | 14.4% | 226 | 10230 | 14045 | 2.63 |
| te-en English | 10 | 42.3% | 43.1% | 64.0% | 214 | 13913 | 17794 | 2.59 |

| line | CER best | TTFA ms | RTF | f0 Hz | Whisper heard |
|---|---:|---:|---:|---:|---|
| neutral-te-en-01 | 2.0% | 10337 | 2.73 | 231 | namaskara nenu demolen nundi priya matladutunanu |
| neutral-te-en-02 | 38.9% | 8678 | 2.71 | 219 | neksta emay dudita pareno tedi |
| neutral-te-en-03 | 8.1% | 7500 | 2.73 | 228 | miru yupiyayi dvara pemint cheyavachchu |
| neutral-te-en-04 | 9.3% | 7446 | 2.71 | 217 | mi autstandi amaunt panundu velarupayalu |
| neutral-te-en-05 | 9.5% | 9260 | 2.70 | 252 | nenu miku pement linku asemes lo panpisdanu |
| neutral-te-en-06 | 17.6% | 8169 | 2.71 | 266 | ipudu matladataniku imi kutai munda |
| neutral-te-en-07 | 5.7% | 13637 | 2.45 | 227 | your last payment vas received on the 10th thank you |
| neutral-te-en-08 | 78.7% | 11371 | 2.36 | 203 | karitu garitu garitu gari gara� |
| empathetic-te-en-01 | 7.5% | 14516 | 2.62 | 226 | arthamaindi salari leta ayate nijanga strasga untundi |
| empathetic-te-en-02 | 7.5% | 9860 | 2.49 | 224 | parvaledu mana kalisi oka isi pla chida |
| empathetic-te-en-03 | 26.2% | 10717 | 2.54 | 226 | miku e te kanvini entundo chapandi |
| empathetic-te-en-04 | 12.5% | 13470 | 2.43 | 211 | inplo medikal emarjansi unte mundu fyamali chuskondi |
| empathetic-te-en-05 | 4.8% | 11813 | 2.25 | 223 | pul amant ipudu kashtamaite parshyal pement kuda cheyavachchu |
| empathetic-te-en-06 | 4.8% | 10127 | 2.50 | 230 | miru nijayatiga chepinanduku thankyu andi |
| empathetic-te-en-07 | 0.0% | 12226 | 2.37 | 217 | i understand this must be a dificult month for you |
| empathetic-te-en-08 | 181.0% | 14189 | 2.53 | 210 | kararara kararararararararararararararararararararararararararararara… |
| cheerful-te-en-01 | 22.4% | 4122 | 2.82 | 274 | chalabagundi mita peymint sakspulga risivayandi |
| cheerful-te-en-02 | 15.9% | 9057 | 2.72 | 274 | congratulations mi lona purti ga klo aindi |
| cheerful-te-en-03 | 13.5% | 7780 | 2.66 | 315 | tangyu mito matla data chala ba undi |
| cheerful-te-en-04 | 82.5% | 8526 | 2.57 | 258 | supar kod merl raid moadi shifraso mi ato debit ipudi aktvetayindi |
| cheerful-te-en-05 | 12.8% | 10097 | 2.72 | 315 | miru taim ki peche saru andu ke let piyemi ledu |
| cheerful-te-en-06 | 4.3% | 10021 | 2.89 | 311 | manchi varta mi ekstenshana rikvest apru ayindi |
| cheerful-te-en-07 | 82.2% | 9518 | 2.76 | 259 | gragu karagu |
| cheerful-te-en-08 | 61.9% | 8062 | 2.80 | 290 | taku samachu machu varalya sita |
| firm-te-en-01 | 8.2% | 14635 | 2.90 | 232 | mi i amai rendu nalaluga pending lo undi ivara kliyar cheyali |
| firm-te-en-02 | 7.8% | 10166 | 2.63 | 215 | dayachesi edet ki pemint chestaru kanfaram cheyandi |
| firm-te-en-03 | 2.1% | 9548 | 2.55 | 222 | dyu det tarvata palasi prakara let vi padutundi |
| firm-te-en-04 | 9.8% | 11510 | 2.29 | 222 | idi mudo rimaindara isukravara lop pemend cheyali |
| firm-te-en-05 | 17.0% | 10478 | 2.49 | 214 | pement alasima aite mi kritis kormida efekt runtundi |
| firm-te-en-06 | 21.7% | 10719 | 2.69 | 228 | daicha esi i roje kanisaminupa amauta katandi |
| firm-te-en-07 | 0.0% | 14456 | 2.60 | 209 | your emi is nov overdue please clear it by this friday |
| firm-te-en-08 | 0.0% | 18722 | 2.74 | 232 | a late fi vil aply if the payment is not made by the due date |
| apologetic-te-en-01 | 12.5% | 10695 | 2.68 | 189 | pshami chandi ra taim lo kal chesalanduku sari |
| apologetic-te-en-02 | 11.1% | 10294 | 2.71 | 236 | sari mavaipunundi tapu rimaindaru uchchindi |
| apologetic-te-en-03 | 9.4% | 12032 | 2.59 | 210 | kshami chandi mira pement sistam lo letga apdet aindi |
| apologetic-te-en-04 | 7.3% | 13391 | 2.57 | 184 | in kanvinyanski kshami chandi nenu ipude chek chestanu |
| apologetic-te-en-05 | 4.7% | 13147 | 2.54 | 196 | biku mali mali kal vachchinanduku sari endi |
| apologetic-te-en-06 | 7.7% | 12956 | 2.71 | 188 | tapu mavaipu nunde jarindi lit fi rivars chestamu |
| apologetic-te-en-07 | 1.7% | 16661 | 2.75 | 202 | i am sory for the trouble let me fix this for you right avay |
| apologetic-te-en-08 | 12.0% | 14583 | 2.56 | 210 | apologies that reminder vad sent u by mistake |
