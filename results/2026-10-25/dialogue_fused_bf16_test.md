### Dialogue LLM · `local_mlx_fused_bf16` (models/llm_fused/qwen2.5-3b-collections-bf16)

379 held-out rows from `data/synth/test.jsonl`, retriever `faiss:bge_m3:BAAI/bge-m3` k=6, 2026-10-25.

| slice | rows | schema ok | emotion acc | action acc | lang match | EN to mixed | policy viol. | cite P / R (R in ctx) | words (gold) | paid→firm | LLM p50 / p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 379 | 100.0% | 63.6% | 68.9% | 95.0% | 0.0% | 0.0% | 0.38 / 0.31 (0.76) | 37 (38) | 0/29 | 4445 / 6151 |
| hi-en | 207 | 100.0% | 64.3% | 68.6% | 93.2% | 0.0% | 0.0% | 0.35 / 0.28 (0.78) | 38 (40) | 0/11 | 4390 / 6137 |
| te-en | 172 | 100.0% | 62.8% | 69.2% | 97.1% | 0.0% | 0.0% | 0.40 / 0.35 (0.75) | 36 (36) | 0/18 | 4534 / 6139 |
| already_paid | 28 | 100.0% | 50.0% | 67.9% | 100.0% | 0.0% | 0.0% | 0.45 / 0.36 (0.79) | 41 (40) | 0/28 | 4565 / 6072 |
| angry_caller | 41 | 100.0% | 53.7% | 70.7% | 97.6% | 0.0% | 0.0% | 0.36 / 0.29 (0.80) | 33 (36) | 0/0 | 4097 / 5363 |
| asks_foreclosure | 48 | 100.0% | 70.8% | 66.7% | 95.8% | 0.0% | 0.0% | 0.28 / 0.30 (0.81) | 40 (41) | 0/0 | 4561 / 5645 |
| dispute | 48 | 100.0% | 43.8% | 56.2% | 81.2% | 0.0% | 0.0% | 0.32 / 0.25 (0.66) | 42 (44) | 0/1 | 4852 / 7065 |
| job_loss | 38 | 100.0% | 78.9% | 65.8% | 92.1% | 0.0% | 0.0% | 0.49 / 0.38 (0.84) | 38 (41) | 0/0 | 4227 / 5538 |
| medical_emergency | 37 | 100.0% | 83.8% | 59.5% | 100.0% | 0.0% | 0.0% | 0.42 / 0.35 (0.75) | 34 (36) | 0/0 | 4227 / 6077 |
| partial_payment | 35 | 100.0% | 68.6% | 71.4% | 100.0% | 0.0% | 0.0% | 0.44 / 0.35 (0.73) | 37 (38) | 0/0 | 4611 / 6306 |
| salary_delay | 29 | 100.0% | 51.7% | 93.1% | 100.0% | 0.0% | 0.0% | 0.39 / 0.26 (0.82) | 36 (35) | 0/0 | 4449 / 5664 |
| wants_extension | 33 | 100.0% | 45.5% | 66.7% | 87.9% | 0.0% | 0.0% | 0.49 / 0.36 (0.83) | 39 (41) | 0/0 | 4572 / 5940 |
| wrong_number | 42 | 100.0% | 83.3% | 78.6% | 100.0% | 0.0% | 0.0% | 0.09 / 0.09 (0.40) | 33 (33) | 0/0 | 4023 / 5105 |

- schema ok = raw output met the reply schema without repair; lang match = reply Indic share within 0.3 of the caller's; EN to mixed = pure-English replies to code-mixed callers; latency excludes each process's first (cold) call.

Emotion (rows = gold, columns = predicted):

| gold \ pred | apologetic | cheerful | empathetic | firm | neutral |
|---|---:|---:|---:|---:|---:|
| apologetic | 65 | 6 | 6 | 0 | 12 |
| cheerful | 1 | 18 | 2 | 0 | 10 |
| empathetic | 13 | 6 | 87 | 0 | 28 |
| firm | 0 | 1 | 0 | 0 | 2 |
| neutral | 15 | 17 | 19 | 0 | 71 |

Action (rows = gold, columns = predicted):

| gold \ pred | continue | end_call | escalate_human | schedule_callback |
|---|---:|---:|---:|---:|
| continue | 187 | 30 | 0 | 25 |
| end_call | 14 | 27 | 0 | 4 |
| escalate_human | 2 | 0 | 0 | 3 |
| schedule_callback | 20 | 20 | 0 | 47 |

Examples:

- **c0e4ce7f5c78-ext-batch_00#2** (hi-en, wants_extension)
  - caller: Yes, Vikram speaking. Main guess kar sakta hoon, EMI ke baare mein hai na?
  - gold: Ji haan Vikram ji. Aapki ₹6,800 ki EMI 10 tarikh ko due hai, yaani do din baad. Bas confirm karna tha ki sab theek hai. `[neutral | continue | -]`
  - model: Haan Vikram ji, main bas yeh batana chahti hoon ki ek EMI due hai. Agar aap ek date bata do, toh us date tak koi reminder call nahi aayegi. Kya aap 28 tarikh note kar sakte hain? `[neutral | continue | fair_collection_conduct#4]`
- **c0e4ce7f5c78-ext-batch_00#4** (hi-en, wants_extension)
  - caller: Actually, is baar thoda tight hai. Mera client payment 18 tarikh ke aas paas aayega. Kya due date thodi aage shift ho sakti hai?
  - gold: Bilkul ho sakti hai. Ek EMI ko 14 din tak aage le ja sakte hain, aur yeh option 12 mahine mein ek baar milta hai. Request due date se pehle karni hoti hai, aur aaj aap time par hain. Kaunsi date rakhein? `[empathetic | continue | extension_policy#2, extension_policy#3]`
  - model: Haan, extension milta hai. Due date se pehle hi request kar sakte hain, toh EMI ki date aage shift ho jaati hai. Grace period teen din ka hai, uske baad late charge lagta hai, isliye 18 tak koi payment nahi karna accha hai. `[neutral | continue | extension_policy#0, extension_policy#4, late_fees#2]`
- **c0e4ce7f5c78-ext-batch_00#6** (hi-en, wants_extension)
  - caller: 20 tarikh rakh dijiye, safe side. Aur isme koi extra charge lagega kya?
  - gold: 20 tarikh note kar liya. Extra dinon par normal rate se interest chalega, par late charge nahi lagega agar 20 tak payment ho jaati hai. Confirmation SMS ek working day mein aayega, aur tab tak koi reminder call nahi aayegi. Thank you Vikram ji! `[cheerful | schedule_callback | extension_policy#4, extension_policy#3, fair_collection_conduct#4]`
  - model: Nahi Vikram ji, extra dinon ka bas normal interest lagega, aur koi late fee nahi. 20 tarikh note kar li, SMS confirmation ek working day mein aayega. Tab tak extension nahi count hoti. Dhanyavaad. `[cheerful | schedule_callback | extension_policy#4, extension_policy#3]`
- **62260dd2498f-ext-batch_00#2** (hi-en, medical_emergency)
  - caller: Ji, dekhiye, pichle hafte meri maa hospital mein admit thi. Jo bhi savings thi sab wahan lag gayi. Mujhe samajh nahi aa raha main kya karun.
  - gold: Deepak ji, yeh sunke bahut dukh hua. Aap pehle apni maa ka dhyaan rakhiye. Main abhi payment ki baat nahi karungi, 15 din tak reminder calls band rahenge. Kisi proof ki zaroorat nahi hai. `[empathetic | continue | hardship_support#2]`
  - model: Deepak ji, yeh sunke bahut bura laga, aur main samajh sakti hoon ki aap bilkul sahi hain. Aapke maa jaldi theek ho jayegi. Aise baat hamesha aata hai, main aapko nahi maangungi. `[empathetic | continue | -]`
- **62260dd2498f-ext-batch_00#4** (hi-en, medical_emergency)
  - caller: Shukriya ji. Par baad mein late fee bahut badh jayegi na? Mujhe yahi dar lag raha hai.
  - gold: Abhi is baat ki chinta mat kijiye. Hospital jaise reason par late fee ka review grievance process se maanga ja sakta hai, main call par waiver ka promise nahi kar sakti, par aap request kar sakte hain. Main 20 tarikh ko ek callback rakh deti hoon, theek hai? Aapki maa jaldi theek ho jaayein. `[empathetic | schedule_callback | late_fees#4, hardship_support#2]`
  - model: Nahi Deepak ji. Late charge ke baare mein kuch bataungi. EMI ₹4,100 hai, jo due thi, woh 12 din baad ho gayi. Toh late fee 2 percent per month lagti hai, aur ek EMI par zyada se zyada ₹500. Aapka payment 2 working days mein update ho jaana chahiye tha, toh operations team 3 working days mein confirm karegi. `[neutral | continue | already_paid#0, late_fees#1]`
- **6fd30bc96816-ext-batch_00#2** (te-en, partial_payment)
  - caller: Avunu andi, telusu. Kani ippudu naa daggara full amount ledu. ₹1,500 ippudu kattagalanu, migatha vaaram tarvata.
  - gold: Sare andi, parledu. Partial payment ippudu kattandi, adi due amount thaggistundi. Kani EMI full kattevaraku overdue ga undi, late fee migatha amount meeda ne lekkistaru andi. `[empathetic | continue | partial_payments#0, partial_payments#2]`
  - model: Sare andi, meeru ippudu kattagalaru. Partial payment eppudu aina accept chestamu, kani amount kooda thakkuva andi. Migatha kattesthe ₹1,500 ippudu kooda thakkuva, kani meekuva undi. `[neutral | continue | partial_payments#0]`
