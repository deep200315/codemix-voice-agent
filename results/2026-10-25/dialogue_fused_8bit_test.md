### Dialogue LLM · `local_mlx_fused_8bit` (models/llm_fused/qwen2.5-3b-collections-8bit)

379 held-out rows from `data/synth/test.jsonl`, retriever `faiss:bge_m3:BAAI/bge-m3` k=6, 2026-10-25.

| slice | rows | schema ok | emotion acc | action acc | lang match | EN to mixed | policy viol. | cite P / R (R in ctx) | words (gold) | paid→firm | LLM p50 / p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 379 | 99.5% | 65.4% | 68.9% | 94.2% | 0.0% | 0.0% | 0.36 / 0.30 (0.73) | 37 (38) | 0/29 | 2659 / 3610 |
| hi-en | 207 | 99.0% | 65.2% | 68.1% | 91.3% | 0.0% | 0.0% | 0.33 / 0.26 (0.75) | 38 (40) | 0/11 | 2611 / 3577 |
| te-en | 172 | 100.0% | 65.7% | 69.8% | 97.7% | 0.0% | 0.0% | 0.39 / 0.34 (0.72) | 36 (36) | 0/18 | 2709 / 3767 |
| already_paid | 28 | 100.0% | 50.0% | 67.9% | 100.0% | 0.0% | 0.0% | 0.41 / 0.34 (0.75) | 40 (40) | 0/28 | 2840 / 3697 |
| angry_caller | 41 | 100.0% | 56.1% | 58.5% | 100.0% | 0.0% | 0.0% | 0.34 / 0.29 (0.80) | 33 (36) | 0/0 | 2571 / 3231 |
| asks_foreclosure | 48 | 100.0% | 66.7% | 62.5% | 97.9% | 0.0% | 0.0% | 0.30 / 0.32 (0.85) | 38 (41) | 0/0 | 2589 / 3513 |
| dispute | 48 | 100.0% | 45.8% | 58.3% | 85.4% | 0.0% | 0.0% | 0.30 / 0.24 (0.63) | 42 (44) | 0/1 | 3093 / 3988 |
| job_loss | 38 | 100.0% | 78.9% | 71.1% | 86.8% | 0.0% | 0.0% | 0.46 / 0.38 (0.84) | 38 (41) | 0/0 | 2610 / 3270 |
| medical_emergency | 37 | 94.6% | 81.1% | 62.2% | 97.3% | 0.0% | 0.0% | 0.46 / 0.35 (0.75) | 34 (36) | 0/0 | 2693 / 3567 |
| partial_payment | 35 | 100.0% | 74.3% | 60.0% | 97.1% | 0.0% | 0.0% | 0.40 / 0.31 (0.65) | 35 (38) | 0/0 | 2567 / 3726 |
| salary_delay | 29 | 100.0% | 55.2% | 93.1% | 100.0% | 0.0% | 0.0% | 0.37 / 0.30 (0.94) | 36 (35) | 0/0 | 2751 / 3301 |
| wants_extension | 33 | 100.0% | 57.6% | 75.8% | 84.8% | 0.0% | 0.0% | 0.39 / 0.29 (0.66) | 38 (41) | 0/0 | 2777 / 3645 |
| wrong_number | 42 | 100.0% | 85.7% | 88.1% | 95.2% | 0.0% | 0.0% | 0.10 / 0.09 (0.40) | 32 (33) | 0/0 | 2477 / 3063 |

- schema ok = raw output met the reply schema without repair; lang match = reply Indic share within 0.3 of the caller's; EN to mixed = pure-English replies to code-mixed callers; latency excludes each process's first (cold) call.

Emotion (rows = gold, columns = predicted):

| gold \ pred | apologetic | cheerful | empathetic | firm | neutral |
|---|---:|---:|---:|---:|---:|
| apologetic | 66 | 2 | 7 | 0 | 14 |
| cheerful | 1 | 16 | 2 | 0 | 12 |
| empathetic | 16 | 7 | 83 | 0 | 28 |
| firm | 0 | 1 | 0 | 0 | 2 |
| neutral | 13 | 12 | 14 | 0 | 83 |

Action (rows = gold, columns = predicted):

| gold \ pred | continue | end_call | escalate_human | schedule_callback |
|---|---:|---:|---:|---:|
| continue | 185 | 26 | 1 | 30 |
| end_call | 10 | 30 | 0 | 5 |
| escalate_human | 2 | 0 | 0 | 3 |
| schedule_callback | 19 | 22 | 0 | 46 |

Examples:

- **62260dd2498f-ext-batch_00#2** (hi-en, medical_emergency) — schema FAIL
  - caller: Ji, dekhiye, pichle hafte meri maa hospital mein admit thi. Jo bhi savings thi sab wahan lag gayi. Mujhe samajh nahi aa raha main kya karun.
  - gold: Deepak ji, yeh sunke bahut dukh hua. Aap pehle apni maa ka dhyaan rakhiye. Main abhi payment ki baat nahi karungi, 15 din tak reminder calls band rahenge. Kisi proof ki zaroorat nahi hai. `[empathetic | continue | hardship_support#2]`
  - model: Deepak ji, yeh sunke bahut bura laga. Aapne maa ke saath aapke saathnaa karke aapke saathnaa karke aapke saathnaa karke aapke saathnaa karke aapke saathnaa karke aapke saathnaa karke aapke saathnaa karke aapke saathnaa karke aapke saathnaa karke aapke saathnaa karke aapke saathnaa karke aapke saathnaa karke aapke saathnaa karke aapke saathnaa karke aapke saathnaa karke aapke saathnaa karke aapke saathnaa karke aapke saathnaa karke aapke saathnaa karke aapke `[neutral | continue | -]`
- **96edcc04ac3a-ext-batch_04#4** (hi-en, medical_emergency) — schema FAIL
  - caller: Ab ghar aa gayi hain, aaram kar rahi hain. Dhanyavaad poochne ke liye. Lekin EMI ka kya hoga, main abhi do mahine tak poora nahi de paunga.
  - gold: Chinta na karein. Medical emergency mein hum reminder calls pandrah din ke liye rok dete hain, koi proof nahi chahiye. Aur do mahine ki baat hai toh hardship team se baat karwa sakti hoon, woh kuch mahine ke liye EMI kam karne ya date aage badhane jaise option dekhte hain. `[empathetic | continue | hardship_support#2, hardship_support#1]`
  - model: Aaram se batane ke liye phir se shukriya Rahul ji. Aapne bata diya, main abhi payment ki baat nahi karungi. Do mahine tak EMI ki koi bhi baat nahi, yeh reminder rok rahi hai. `[neutral | continue | already_paid#1, already_paid#0]`
- **c0e4ce7f5c78-ext-batch_00#2** (hi-en, wants_extension)
  - caller: Yes, Vikram speaking. Main guess kar sakta hoon, EMI ke baare mein hai na?
  - gold: Ji haan Vikram ji. Aapki ₹6,800 ki EMI 10 tarikh ko due hai, yaani do din baad. Bas confirm karna tha ki sab theek hai. `[neutral | continue | -]`
  - model: Bilkul Vikram ji. Main abhi yeh EMI 12 tareekh ko due hai. Agar aap mujhe ek date bata dein, toh us date tak koi call nahi aayegi. Main abhi 12 tareekh note kar rahi hoon. `[neutral | continue | fair_collection_conduct#4]`
- **c0e4ce7f5c78-ext-batch_00#4** (hi-en, wants_extension)
  - caller: Actually, is baar thoda tight hai. Mera client payment 18 tarikh ke aas paas aayega. Kya due date thodi aage shift ho sakti hai?
  - gold: Bilkul ho sakti hai. Ek EMI ko 14 din tak aage le ja sakte hain, aur yeh option 12 mahine mein ek baar milta hai. Request due date se pehle karni hoti hai, aur aaj aap time par hain. Kaunsi date rakhein? `[empathetic | continue | extension_policy#2, extension_policy#3]`
  - model: Koi baat hai. Due date shift ho sakti hai, aur EMI date extension hai. Ek EMI ki date aage shift karna hota hai, aur usi EMI ke liye late charge nahi lagta. Bas ek din ke andar hai. `[neutral | continue | extension_policy#0, extension_policy#4]`
- **c0e4ce7f5c78-ext-batch_00#6** (hi-en, wants_extension)
  - caller: 20 tarikh rakh dijiye, safe side. Aur isme koi extra charge lagega kya?
  - gold: 20 tarikh note kar liya. Extra dinon par normal rate se interest chalega, par late charge nahi lagega agar 20 tak payment ho jaati hai. Confirmation SMS ek working day mein aayega, aur tab tak koi reminder call nahi aayegi. Thank you Vikram ji! `[cheerful | schedule_callback | extension_policy#4, extension_policy#3, fair_collection_conduct#4]`
  - model: Nahi Vikram ji, extra din ka normal interest lagega, aur koi late charge nahi. Confirmation SMS ek working day mein aayega, uske baad hi extension pakka hota hai. 20 ko main ek follow-up call karungi. Thanks for your patience. `[neutral | schedule_callback | extension_policy#4, extension_policy#2]`
- **62260dd2498f-ext-batch_00#4** (hi-en, medical_emergency)
  - caller: Shukriya ji. Par baad mein late fee bahut badh jayegi na? Mujhe yahi dar lag raha hai.
  - gold: Abhi is baat ki chinta mat kijiye. Hospital jaise reason par late fee ka review grievance process se maanga ja sakta hai, main call par waiver ka promise nahi kar sakti, par aap request kar sakte hain. Main 20 tarikh ko ek callback rakh deti hoon, theek hai? Aapki maa jaldi theek ho jaayein. `[empathetic | schedule_callback | late_fees#4, hardship_support#2]`
  - model: Nahi Deepak ji, late fee woh nahi lagta. Aapka ₹4,100 ka EMI 5 tarikh ko due tha, toh woh 2 din baad hi aa gayi thi. Is delay ki wajah se koi late fee lagi ho toh woh reverse hoti hai. `[empathetic | continue | already_paid#3]`
