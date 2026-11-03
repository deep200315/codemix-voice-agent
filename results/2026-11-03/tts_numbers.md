# Spoken numbers for the Indic voices (2026-11-03)

The TTS front end (`components/tts/frontend.spoken_form`) now spells numbers out in the voice's own
script before synthesis (`text/verbalize.py`, flag `verbalize_numbers`, on by default):
"₹2,500" -> Telugu రెండు వేల ఐదు వందల రూపాయలు, Hindi दो हज़ार पाँच सौ रुपये;
"18th" -> పద్దెనిమిదవ తేదీ / अठारह तारीख; "2%" -> రెండు పర్సెంట్ / दो परसेंट.

## Setup

- 12 real agent reply sentences with numbers per language (data/synth, results/*/raw), hand-picked to
  cover rupee amounts, date ordinals, "N tarikh", durations, percentages, times, counts and "4va".
- Voice: the Parler server on the Mac mini (`codemix tts-serve`, :8790, default speakers, seed 0,
  neutral style). Its checkout predates this change, so it runs transliterate + loanwords +
  spell_remaining but no verbalization: "before" sends the reply as written, "after" sends
  `verbalize_numbers(reply)`. Together that is `spoken_form` with the flag off / on.
- Scoring: Whisper large-v3-turbo (MLX), forced language (hi / te), greedy, temperature 0.0,
  compression_ratio_threshold / logprob_threshold / no_speech_threshold = None, loudness-matched,
  loop guard. Whisper writes many numbers as digits, so the hypothesis and both references go
  through `verbalize_numbers` and then the scoring normalizer (lossy romanized key, so script
  differences do not count). CER is the better of the Latin reference and the spoken-form reference,
  as in the 2026-10-30 studies. The references are the same for both conditions; only the audio
  differs. One seed, 12 lines per language: a direction, not a fine-grained ranking.
- Script: `tts_numbers_measure.py`; per-line rows (sent text, Whisper output, CER) in `tts_numbers.json`.

## Result

| Language | Lines | CER before (digits) | CER after (spelled out) | Median before | Median after |
|---|---:|---:|---:|---:|---:|
| Hinglish (hi-en) | 12 | 25.0% | **7.4%** | 20.2% | 6.8% |
| Tenglish (te-en) | 12 | 26.4% | **13.9%** | 23.7% | 12.0% |

Audio gets about 0.6 s longer per line (5.4 -> 6.1 s Hindi, 4.9 -> 5.4 s Telugu): the words are longer
than the digits the voice was skipping or slurring.

What went wrong before: Parler mostly turned amounts into noise ("₹6,400 ka 2 percent, yaani ₹128" ->
"जोर पे चार सो कार आजी ..."; "Mee ₹4,800 EMI" -> "మీ సోర్ పే నాల్గు ఇన్వి"), read "18th" as
"थक"/"సనని", and dropped small numbers ("2 ghante" -> "गंती"). After: Whisper recovers the amounts
("6,400 रुपे का 2% यानी 128 रुपे"; "నాలుగు వేల ఎన్విది వందల రూపాయల").

## Per line

| Lang | Reply | CER before | CER after |
|---|---|---:|---:|
| hi-en | Aapki ₹4,650 ki EMI 6 tarikh ko due thi, aaj 10 hai. | 39% | 8% |
| hi-en | Baki ₹2,500 ke liye 5 tarikh note kar li, tab tak koi reminder call nahi aayegi. | 18% | 7% |
| hi-en | ₹6,400 ka 2 percent, yaani ₹128. | 66% | 3% |
| hi-en | Agar 18th tak payment ho gayi toh no late charge. | 22% | 11% |
| hi-en | Main 18th ko ek reminder call schedule kar rahi hoon. | 20% | 15% |
| hi-en | Aaj UPI se karenge toh 2 ghante mein reflect ho jaayega. | 19% | 17% |
| hi-en | Aur yeh 12 mahine mein ek baar hi milta hai. | 20% | 5% |
| hi-en | Aap chahein toh abhi ₹9,000 EMI pay kar dein, aur bounce charge ka dispute chalne dein. | 26% | 11% |
| hi-en | Calls sirf 8 baje subah se 7 baje shaam ke beech hote hain. | 5% | 2% |
| hi-en | Floating rate loan par koi foreclosure charge nahi, fixed rate par 2% of outstanding principal. | 18% | 0% |
| hi-en | Loan band karne ke baad 7 working days mein NOC bhi mil jata hai. | 8% | 5% |
| hi-en | Aapki ₹3,300 ki EMI 4 tarikh se pending hai. | 39% | 6% |
| te-en | Mee ₹4,800 EMI ippudu varaku raaledu andi. | 50% | 10% |
| te-en | Late fee overdue EMI meeda 2% per month, and oka EMI ki maximum ₹500. | 49% | 19% |
| te-en | 17th lopu kattesthe late fee ledu andi, interest matram normal. | 17% | 9% |
| te-en | Due date mundu EMI date 14 rojulu varaku extend cheyochu. | 19% | 20% |
| te-en | 2,000 ippudu app lo kattandi, 15th ki 3,000 ani note chesanu. | 36% | 8% |
| te-en | Breakup cheptanu: gata nela auto-debit fail ayindi, anduke bounce charge 350. | 28% | 14% |
| te-en | Kani idi 12 nelallo okka sari ne. | 11% | 9% |
| te-en | 25th ki nenu malli call chestanu andi, meeru cheppina time ki. | 21% | 10% |
| te-en | Avunu andi, 4va roju nunchi fee undi. | 10% | 10% |
| te-en | Nenu ippude request pettanu, hardship team 2 working days lo meeku call chestaru. | 26% | 14% |
| te-en | Sare andi, 20 varaku meeku emi calls raavu andi, nenu note chesanu. | 17% | 19% |
| te-en | Mee EMI 2nd ki due, three days grace tarvata late charge start avtundi. | 33% | 25% |

Three Telugu lines did not improve (14 rojulu 19% -> 20%, "20 varaku" 17% -> 19%, "4va roju" 10% -> 10%):
those small numbers were already read acceptably, and the differences are within one-seed noise.
The worst remaining line is "Mee EMI 2nd ki due" (25%), where the voice runs రెండవ తేదీ కి together.

## Caveats

- Whisper's intelligibility, not a listener's. The number spellings (especially Telugu oblique forms,
  ordinals and తేదీ vs తారీఖు) still want a native speaker's pass.
- Plainly English sentences inside a reply keep their digits by design and were not measured here.
