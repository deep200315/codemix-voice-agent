### Dialogue LLM · `local_mlx_fused` (models/llm_fused/qwen2.5-3b-collections-4bit)

379 held-out rows from `data/synth/test.jsonl`, retriever `faiss:bge_m3:BAAI/bge-m3` k=6, 2026-10-25.

| slice | rows | schema ok | emotion acc | action acc | lang match | EN to mixed | policy viol. | cite P / R (R in ctx) | words (gold) | paid→firm | LLM p50 / p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 379 | 90.5% | 46.4% | 63.1% | 87.9% | 3.9% | 0.3% | 0.40 / 0.06 (0.16) | 46 (38) | 0/29 | 1740 / 3231 |
| hi-en | 207 | 90.8% | 48.3% | 64.3% | 92.3% | 1.3% | 0.5% | 0.39 / 0.06 (0.18) | 46 (40) | 0/11 | 1768 / 3197 |
| te-en | 172 | 90.1% | 44.2% | 61.6% | 82.6% | 7.4% | 0.0% | 0.42 / 0.06 (0.14) | 45 (36) | 0/18 | 1716 / 3263 |
| already_paid | 28 | 92.9% | 32.1% | 71.4% | 78.6% | 13.6% | 0.0% | 0.50 / 0.06 (0.12) | 41 (40) | 0/28 | 1568 / 2948 |
| angry_caller | 41 | 87.8% | 29.3% | 61.0% | 95.1% | 2.9% | 2.4% | 0.43 / 0.05 (0.15) | 44 (36) | 0/0 | 1689 / 3157 |
| asks_foreclosure | 48 | 97.9% | 68.8% | 64.6% | 97.9% | 0.0% | 0.0% | 0.27 / 0.06 (0.15) | 46 (41) | 0/0 | 1771 / 2380 |
| dispute | 48 | 85.4% | 54.2% | 70.8% | 77.1% | 2.8% | 0.0% | 0.60 / 0.09 (0.24) | 54 (44) | 0/1 | 2004 / 3310 |
| job_loss | 38 | 86.8% | 52.6% | 60.5% | 94.7% | 0.0% | 0.0% | 0.53 / 0.16 (0.36) | 47 (41) | 0/0 | 1769 / 3177 |
| medical_emergency | 37 | 91.9% | 67.6% | 56.8% | 86.5% | 6.2% | 0.0% | 0.29 / 0.04 (0.08) | 42 (36) | 0/0 | 1832 / 2680 |
| partial_payment | 35 | 97.1% | 54.3% | 60.0% | 85.7% | 4.2% | 0.0% | 0.25 / 0.04 (0.08) | 40 (38) | 0/0 | 1633 / 2509 |
| salary_delay | 29 | 82.8% | 31.0% | 62.1% | 79.3% | 4.3% | 0.0% | 0.25 / 0.02 (0.06) | 53 (35) | 0/0 | 1774 / 3266 |
| wants_extension | 33 | 87.9% | 42.4% | 66.7% | 84.8% | 0.0% | 0.0% | 0.50 / 0.08 (0.17) | 49 (41) | 0/0 | 1807 / 3278 |
| wrong_number | 42 | 92.9% | 21.4% | 57.1% | 92.9% | 6.2% | 0.0% | 0.00 / 0.00 (0.00) | 42 (33) | 0/0 | 1637 / 3237 |

- schema ok = raw output met the reply schema without repair; lang match = reply Indic share within 0.3 of the caller's; EN to mixed = pure-English replies to code-mixed callers; latency excludes each process's first (cold) call.

Emotion (rows = gold, columns = predicted):

| gold \ pred | apologetic | cheerful | empathetic | firm | neutral |
|---|---:|---:|---:|---:|---:|
| apologetic | 12 | 2 | 4 | 0 | 71 |
| cheerful | 1 | 4 | 3 | 0 | 23 |
| empathetic | 6 | 8 | 60 | 0 | 60 |
| firm | 0 | 0 | 0 | 0 | 3 |
| neutral | 4 | 4 | 14 | 0 | 100 |

Action (rows = gold, columns = predicted):

| gold \ pred | continue | end_call | escalate_human | schedule_callback |
|---|---:|---:|---:|---:|
| continue | 231 | 5 | 0 | 6 |
| end_call | 41 | 4 | 0 | 0 |
| escalate_human | 4 | 0 | 0 | 1 |
| schedule_callback | 76 | 7 | 0 | 4 |

Examples:

- **62260dd2498f-ext-batch_00#2** (hi-en, medical_emergency) — schema FAIL
  - caller: Ji, dekhiye, pichle hafte meri maa hospital mein admit thi. Jo bhi savings thi sab wahan lag gayi. Mujhe samajh nahi aa raha main kya karun.
  - gold: Deepak ji, yeh sunke bahut dukh hua. Aap pehle apni maa ka dhyaan rakhiye. Main abhi payment ki baat nahi karungi, 15 din tak reminder calls band rahenge. Kisi proof ki zaroorat nahi hai. `[empathetic | continue | hardship_support#2]`
  - model: Deepak ji, aapki ma maana hospital mein admit ho gayi, toh aapki aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam aam a `[neutral | continue | -]`
- **458a83143900-ext-batch_00#6** (te-en, salary_delay) — schema FAIL
  - caller: Sare andi. Aithe late fee padutundi kada? Entha varaku?
  - gold: Avunu andi, day 4 nunchi nelaki 2 percent, maximum ₹500 oka EMI ki. 10th ki kattesthe adi chala thakkuva. Jeetham oka nela kante late aithe hardship team options kuda unnayi andi. Nenu 11th ki call chestanu, appati varaku reminders undavu. Dhairyam ga undandi Prasad garu. `[empathetic | schedule_callback | late_fees#1, hardship_support#1, fair_collection_conduct#4]`
  - model: Late fee padutundi kada, due date move cheyochu, late fee meeku charge avtundi. Grace period varaku, late fee meeku charge 2 rojulu undi. Mee ₹6,100 EMI ninna due date move cheyochu, so late fee meeku charge 2 rojulu undi. 14 rojulu varaku date move cheyochu, late fee meeku charge 2 rojulu undi. Idi extension request ippudu 10th ki istanu annaru request cheyali, so 14 rojulu varaku date move cheyochu, late fee meeku charge 2 rojulu undi. Aithe late fee padutundi kada, 14 rojulu varaku date move cheyochu, late fee meeku charge 2 rojulu `[neutral | continue | -]`
- **de9685bd9e97-ext-batch_00#2** (te-en, salary_delay) — schema FAIL
  - caller: Avunu amma, gurthu undi. Kani pension ee nela late andi, office lo edo system problem annaru. 18th ki vastundi ani cheppindi. Appudu kattanu, sare na?
  - gold: Sare andi, cheppinanduku thanks. Pension late ante extension ki correct reason andi. EMI date 14 rojulu varaku move cheyochu, 12 nelallo okka sari. Meeru due date mundu adigaru, so okay andi. `[cheerful | continue | extension_policy#0, extension_policy#2, extension_policy#3]`
  - model: Subbarao garu, office lo edo system problem annaru, 18th ki vastundi ani cheppindi. Mee 18th ki pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension pension `[neutral | continue | -]`
- **c0e4ce7f5c78-ext-batch_00#2** (hi-en, wants_extension)
  - caller: Yes, Vikram speaking. Main guess kar sakta hoon, EMI ke baare mein hai na?
  - gold: Ji haan Vikram ji. Aapki ₹6,800 ki EMI 10 tarikh ko due hai, yaani do din baad. Bas confirm karna tha ki sab theek hai. `[neutral | continue | -]`
  - model: Aapne ek baar promise-to-pay date de di hai, toh kya aapko ek more date bhi chahiye? `[neutral | continue | -]`
- **c0e4ce7f5c78-ext-batch_00#4** (hi-en, wants_extension)
  - caller: Actually, is baar thoda tight hai. Mera client payment 18 tarikh ke aas paas aayega. Kya due date thodi aage shift ho sakti hai?
  - gold: Bilkul ho sakti hai. Ek EMI ko 14 din tak aage le ja sakte hain, aur yeh option 12 mahine mein ek baar milta hai. Request due date se pehle karni hoti hai, aur aaj aap time par hain. Kaunsi date rakhein? `[empathetic | continue | extension_policy#2, extension_policy#3]`
  - model: Aapko aage 12 tarikh se 18 tarikh ke beech mein shift karne ke choices hote hain. Aapki client ke liye ek extension request kar sakte hain, aur woh ek short gap hai. Aapko aapke liye kya chahiye? `[neutral | continue | -]`
- **c0e4ce7f5c78-ext-batch_00#6** (hi-en, wants_extension)
  - caller: 20 tarikh rakh dijiye, safe side. Aur isme koi extra charge lagega kya?
  - gold: 20 tarikh note kar liya. Extra dinon par normal rate se interest chalega, par late charge nahi lagega agar 20 tak payment ho jaati hai. Confirmation SMS ek working day mein aayega, aur tab tak koi reminder call nahi aayegi. Thank you Vikram ji! `[cheerful | schedule_callback | extension_policy#4, extension_policy#3, fair_collection_conduct#4]`
  - model: 20 tarikh se 14 din ke liye extension le sakte hain, aur yeh 14 din ke liye normal interest lagega. Extra charge nahi, aur yeh request due date se pehle ho jaye toh. Aaj ki request confirm karne ke baad SMS confirm karein, aur main 20 tarikh ka extension confirm karne ke liye customer care pe call karein. Aapki EMI 20 tarikh se 14 din baad ho jayega. `[neutral | schedule_callback | extension_policy#3, extension_policy#2]`
