### Dialogue LLM · `local_mlx_sft` (mlx-community/Qwen2.5-3B-Instruct-4bit + `models/llm_lora_mlx/collections`)

379 held-out rows from `data/synth/test.jsonl`, retriever `faiss:bge_m3:BAAI/bge-m3` k=6, 2026-10-25.

| slice | rows | schema ok | emotion acc | action acc | lang match | EN to mixed | policy viol. | cite P / R (R in ctx) | words (gold) | paid→firm | LLM p50 / p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 379 | 99.7% | 62.8% | 69.4% | 95.3% | 0.0% | 0.0% | 0.37 / 0.30 (0.75) | 37 (38) | 0/29 | 2211 / 2998 |
| hi-en | 207 | 100.0% | 63.8% | 69.1% | 94.2% | 0.0% | 0.0% | 0.34 / 0.28 (0.78) | 38 (40) | 0/11 | 2202 / 2963 |
| te-en | 172 | 99.4% | 61.6% | 69.8% | 96.5% | 0.0% | 0.0% | 0.41 / 0.34 (0.72) | 36 (36) | 0/18 | 2223 / 3025 |
| already_paid | 28 | 100.0% | 50.0% | 64.3% | 96.4% | 0.0% | 0.0% | 0.45 / 0.36 (0.79) | 36 (40) | 0/28 | 2138 / 2776 |
| angry_caller | 41 | 100.0% | 51.2% | 53.7% | 97.6% | 0.0% | 0.0% | 0.42 / 0.30 (0.85) | 33 (36) | 0/0 | 2079 / 2515 |
| asks_foreclosure | 48 | 100.0% | 64.6% | 60.4% | 95.8% | 0.0% | 0.0% | 0.30 / 0.30 (0.81) | 41 (41) | 0/0 | 2180 / 3053 |
| dispute | 48 | 100.0% | 47.9% | 64.6% | 85.4% | 0.0% | 0.0% | 0.31 / 0.25 (0.68) | 41 (44) | 0/1 | 2511 / 3039 |
| job_loss | 38 | 100.0% | 73.7% | 63.2% | 92.1% | 0.0% | 0.0% | 0.44 / 0.38 (0.84) | 40 (41) | 0/0 | 2217 / 2687 |
| medical_emergency | 37 | 100.0% | 83.8% | 67.6% | 100.0% | 0.0% | 0.0% | 0.44 / 0.33 (0.71) | 32 (36) | 0/0 | 2081 / 2539 |
| partial_payment | 35 | 97.1% | 60.0% | 80.0% | 100.0% | 0.0% | 0.0% | 0.46 / 0.34 (0.70) | 39 (38) | 0/0 | 2245 / 3243 |
| salary_delay | 29 | 100.0% | 48.3% | 89.7% | 100.0% | 0.0% | 0.0% | 0.33 / 0.26 (0.82) | 38 (35) | 0/0 | 2239 / 2933 |
| wants_extension | 33 | 100.0% | 57.6% | 75.8% | 87.9% | 0.0% | 0.0% | 0.38 / 0.32 (0.72) | 40 (41) | 0/0 | 2326 / 3155 |
| wrong_number | 42 | 100.0% | 85.7% | 83.3% | 100.0% | 0.0% | 0.0% | 0.11 / 0.09 (0.40) | 32 (33) | 0/0 | 1926 / 2367 |

- schema ok = raw output met the reply schema without repair; lang match = reply Indic share within 0.3 of the caller's; EN to mixed = pure-English replies to code-mixed callers; latency excludes each process's first (cold) call.

Emotion (rows = gold, columns = predicted):

| gold \ pred | apologetic | cheerful | empathetic | firm | neutral |
|---|---:|---:|---:|---:|---:|
| apologetic | 65 | 1 | 5 | 0 | 18 |
| cheerful | 1 | 20 | 2 | 0 | 8 |
| empathetic | 16 | 5 | 81 | 0 | 32 |
| firm | 1 | 1 | 0 | 0 | 1 |
| neutral | 13 | 17 | 20 | 0 | 72 |

Action (rows = gold, columns = predicted):

| gold \ pred | continue | end_call | escalate_human | schedule_callback |
|---|---:|---:|---:|---:|
| continue | 184 | 22 | 2 | 34 |
| end_call | 12 | 30 | 0 | 3 |
| escalate_human | 0 | 1 | 0 | 4 |
| schedule_callback | 19 | 19 | 0 | 49 |

Examples:

- **178140c5ac8e-ext-batch_02#4** (te-en, partial_payment) — schema FAIL
  - caller: Jeetham 10 ki vastundi andi, appudu migatha kattestanu. Kani late fee undi kada? Credit score meeda effect undi kada? Adi naaku bhayam.
  - gold: Nijam cheptanu andi. Full EMI kattaka varaku overdue ga ne undi, so credit report lo overdue ga kanipistundi. Kani migatha 10 ki kattali ante effect chala koncham andi. Late fee migatha amount meeda matrame. 10 varaku calls raavu. Dhanyavadalu Swathi garu. `[empathetic | schedule_callback | partial_payments#3, partial_payments#2, fair_collection_conduct#4]`
  - model: Sare andi. Migatha 2,000 ippudu kattesi, late fee taggutundi andi. Due date tarvata 3 rojulu grace undi, aa tarvata late charge undi. Migatha 2,000 kattandi, 2,000 eppudu kattesthe late fee undi andi. Adi migatha kattandi, 2,000 ippudu kattandi andi. Migatha 2,000 ippudu kattandi, 2,000 eppudu kattandi andi. Migatha 2,000 ippudu kattandi, 2,000 eppudu kattandi andi. Migatha 2,000 ippudu kattandi, 2,000 eppudu kattandi andi. `[neutral | continue | -]`
- **c0e4ce7f5c78-ext-batch_00#2** (hi-en, wants_extension)
  - caller: Yes, Vikram speaking. Main guess kar sakta hoon, EMI ke baare mein hai na?
  - gold: Ji haan Vikram ji. Aapki ₹6,800 ki EMI 10 tarikh ko due hai, yaani do din baad. Bas confirm karna tha ki sab theek hai. `[neutral | continue | -]`
  - model: Ji Vikram ji, bilkul. Main bas yeh batana chahti hoon ki kya main call kar rahi hoon. Aur agar aap ek date bata dein, toh us tak koi call nahi aayegi. `[neutral | continue | fair_collection_conduct#4]`
- **c0e4ce7f5c78-ext-batch_00#4** (hi-en, wants_extension)
  - caller: Actually, is baar thoda tight hai. Mera client payment 18 tarikh ke aas paas aayega. Kya due date thodi aage shift ho sakti hai?
  - gold: Bilkul ho sakti hai. Ek EMI ko 14 din tak aage le ja sakte hain, aur yeh option 12 mahine mein ek baar milta hai. Request due date se pehle karni hoti hai, aur aaj aap time par hain. Kaunsi date rakhein? `[empathetic | continue | extension_policy#2, extension_policy#3]`
  - model: Zaroor. Due date aage shift ho sakti hai, aur late charge bhi nahi lagta. Aapki EMI 18 tak kaise ho sakta hai? `[neutral | continue | extension_policy#0, late_fees#2]`
- **c0e4ce7f5c78-ext-batch_00#6** (hi-en, wants_extension)
  - caller: 20 tarikh rakh dijiye, safe side. Aur isme koi extra charge lagega kya?
  - gold: 20 tarikh note kar liya. Extra dinon par normal rate se interest chalega, par late charge nahi lagega agar 20 tak payment ho jaati hai. Confirmation SMS ek working day mein aayega, aur tab tak koi reminder call nahi aayegi. Thank you Vikram ji! `[cheerful | schedule_callback | extension_policy#4, extension_policy#3, fair_collection_conduct#4]`
  - model: Extra din ka normal interest lagega, aur koi late charge nahi, agar 20 tak payment ho jaye. Confirmation SMS ek working day mein aayega. 20 ko ek reminder call karungi. Thank you Vikram ji. `[cheerful | schedule_callback | extension_policy#4, extension_policy#2]`
- **62260dd2498f-ext-batch_00#2** (hi-en, medical_emergency)
  - caller: Ji, dekhiye, pichle hafte meri maa hospital mein admit thi. Jo bhi savings thi sab wahan lag gayi. Mujhe samajh nahi aa raha main kya karun.
  - gold: Deepak ji, yeh sunke bahut dukh hua. Aap pehle apni maa ka dhyaan rakhiye. Main abhi payment ki baat nahi karungi, 15 din tak reminder calls band rahenge. Kisi proof ki zaroorat nahi hai. `[empathetic | continue | hardship_support#2]`
  - model: Deepak ji, aap sahi hain, aur main sahi keh rahi hoon. Aapki maa ab kaise hain? Yeh call aapko kaise hua? `[empathetic | continue | -]`
- **62260dd2498f-ext-batch_00#4** (hi-en, medical_emergency)
  - caller: Shukriya ji. Par baad mein late fee bahut badh jayegi na? Mujhe yahi dar lag raha hai.
  - gold: Abhi is baat ki chinta mat kijiye. Hospital jaise reason par late fee ka review grievance process se maanga ja sakta hai, main call par waiver ka promise nahi kar sakti, par aap request kar sakte hain. Main 20 tarikh ko ek callback rakh deti hoon, theek hai? Aapki maa jaldi theek ho jaayein. `[empathetic | schedule_callback | late_fees#4, hardship_support#2]`
  - model: Nahi Deepak ji, late fee woh nahi lagta, woh baki jaldi nahi aate ka reverse hota hai. Operations team 3 working days mein confirm karegi. Aap bataiye, aapka payment 2 working days ke andar aa jaata hai? `[empathetic | continue | already_paid#3]`
