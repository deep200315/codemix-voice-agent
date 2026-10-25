### Dialogue LLM · `local_mlx` (mlx-community/Qwen2.5-3B-Instruct-4bit)

379 held-out rows from `data/synth/test.jsonl`, retriever `faiss:bge_m3:BAAI/bge-m3` k=6, 2026-10-25.

| slice | rows | schema ok | emotion acc | action acc | lang match | EN to mixed | policy viol. | cite P / R (R in ctx) | words (gold) | paid→firm | LLM p50 / p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 379 | 73.9% | 40.6% | 62.8% | 80.5% | 10.7% | 1.8% | 0.43 / 0.02 (0.05) | 34 (38) | 0/29 | 1525 / 3113 |
| hi-en | 207 | 73.4% | 42.0% | 63.3% | 86.0% | 2.5% | 3.4% | 0.29 / 0.02 (0.04) | 36 (40) | 0/11 | 1560 / 2972 |
| te-en | 172 | 74.4% | 39.0% | 62.2% | 73.8% | 21.5% | 0.0% | 0.62 / 0.03 (0.06) | 32 (36) | 0/18 | 1484 / 3149 |
| already_paid | 28 | 64.3% | 35.7% | 64.3% | 85.7% | 13.6% | 0.0% | 0.00 / 0.00 (0.00) | 32 (40) | 0/28 | 1516 / 3035 |
| angry_caller | 41 | 75.6% | 19.5% | 56.1% | 90.2% | 5.7% | 2.4% | 0.25 / 0.02 (0.05) | 28 (36) | 0/0 | 1470 / 1872 |
| asks_foreclosure | 48 | 75.0% | 66.7% | 68.8% | 89.6% | 9.7% | 2.1% | 0.00 / 0.00 (0.00) | 36 (41) | 0/0 | 1371 / 2843 |
| dispute | 48 | 68.8% | 52.1% | 66.7% | 66.7% | 16.7% | 0.0% | 0.57 / 0.04 (0.11) | 38 (44) | 0/1 | 1745 / 2967 |
| job_loss | 38 | 84.2% | 44.7% | 63.2% | 81.6% | 9.1% | 5.3% | 0.86 / 0.11 (0.24) | 30 (41) | 0/0 | 1525 / 1859 |
| medical_emergency | 37 | 78.4% | 54.1% | 56.8% | 81.1% | 3.1% | 2.7% | 0.33 / 0.02 (0.04) | 42 (36) | 0/0 | 1690 / 3207 |
| partial_payment | 35 | 62.9% | 57.1% | 60.0% | 80.0% | 8.3% | 2.9% | 0.00 / 0.00 (0.00) | 35 (38) | 0/0 | 1546 / 3086 |
| salary_delay | 29 | 69.0% | 31.0% | 69.0% | 82.8% | 13.0% | 0.0% | 0.00 / 0.00 (0.00) | 27 (35) | 0/0 | 1445 / 1806 |
| wants_extension | 33 | 69.7% | 33.3% | 63.6% | 63.6% | 13.0% | 3.0% | 0.20 / 0.02 (0.03) | 39 (41) | 0/0 | 1695 / 3037 |
| wrong_number | 42 | 85.7% | 4.8% | 59.5% | 83.3% | 15.6% | 0.0% | 0.00 / 0.00 (0.00) | 34 (33) | 0/0 | 1466 / 3112 |

- schema ok = raw output met the reply schema without repair; lang match = reply Indic share within 0.3 of the caller's; EN to mixed = pure-English replies to code-mixed callers; latency excludes each process's first (cold) call.

Emotion (rows = gold, columns = predicted):

| gold \ pred | apologetic | cheerful | empathetic | firm | neutral |
|---|---:|---:|---:|---:|---:|
| apologetic | 1 | 2 | 10 | 0 | 76 |
| cheerful | 0 | 2 | 4 | 0 | 25 |
| empathetic | 1 | 3 | 53 | 0 | 77 |
| firm | 0 | 0 | 0 | 0 | 3 |
| neutral | 2 | 0 | 22 | 0 | 98 |

Action (rows = gold, columns = predicted):

| gold \ pred | continue | end_call | escalate_human | schedule_callback |
|---|---:|---:|---:|---:|
| continue | 237 | 1 | 2 | 2 |
| end_call | 44 | 0 | 1 | 0 |
| escalate_human | 5 | 0 | 0 | 0 |
| schedule_callback | 84 | 1 | 1 | 1 |

Examples:

- **c0e4ce7f5c78-ext-batch_00#2** (hi-en, wants_extension) — schema FAIL
  - caller: Yes, Vikram speaking. Main guess kar sakta hoon, EMI ke baare mein hai na?
  - gold: Ji haan Vikram ji. Aapki ₹6,800 ki EMI 10 tarikh ko due hai, yaani do din baad. Bas confirm karna tha ki sab theek hai. `[neutral | continue | -]`
  - model: Yes, Vikram ji. Main apne EMI ke baare mein samajh kar sakta hoon. Aapne due date ki kahan hai? `[neutral | continue | -]`
- **6fd30bc96816-ext-batch_00#2** (te-en, partial_payment) — schema FAIL
  - caller: Avunu andi, telusu. Kani ippudu naa daggara full amount ledu. ₹1,500 ippudu kattagalanu, migatha vaaram tarvata.
  - gold: Sare andi, parledu. Partial payment ippudu kattandi, adi due amount thaggistundi. Kani EMI full kattevaraku overdue ga undi, late fee migatha amount meeda ne lekkistaru andi. `[empathetic | continue | partial_payments#0, partial_payments#2]`
  - model: Namaste Ramana garu, nenu Priya andi. EMI ₹3,200 ninna due date ayindi. ₹1,500 ippudu kattagala, migatha vaaram tarvata. EMI full amount ledu. `[neutral | continue | -]`
- **458a83143900-ext-batch_00#2** (te-en, salary_delay) — schema FAIL
  - caller: Avunu amma, Prasad ne. EMI gurinchi kada? Chala worry ga undi naaku, ee nela jeetham inka raaledu.
  - gold: Prasad garu, worry avvakandi andi. Mee ₹6,100 EMI ninna due ayindi, grace period inka 2 rojulu undi. Jeetham eppudu vastundi ani company cheppinda? `[empathetic | continue | late_fees#2]`
  - model: Namaste. EMI gurinchi 25, due date gurinchi 15. Prasad garu unnara? `[neutral | continue | -]`
- **c0e4ce7f5c78-ext-batch_00#4** (hi-en, wants_extension)
  - caller: Actually, is baar thoda tight hai. Mera client payment 18 tarikh ke aas paas aayega. Kya due date thodi aage shift ho sakti hai?
  - gold: Bilkul ho sakti hai. Ek EMI ko 14 din tak aage le ja sakte hain, aur yeh option 12 mahine mein ek baar milta hai. Request due date se pehle karni hoti hai, aur aaj aap time par hain. Kaunsi date rakhein? `[empathetic | continue | extension_policy#2, extension_policy#3]`
  - model: Aur aapki client ki EMI ko 18 तारिख पर तक प्राप्त कर्ना चाहिए। अगर आपका चाहना है तो इसे बदलने के लिए आप आपके अनुसारी अनुक्रम करण दर्शा सकते हैं। `[neutral | continue | -]`
- **c0e4ce7f5c78-ext-batch_00#6** (hi-en, wants_extension)
  - caller: 20 tarikh rakh dijiye, safe side. Aur isme koi extra charge lagega kya?
  - gold: 20 tarikh note kar liya. Extra dinon par normal rate se interest chalega, par late charge nahi lagega agar 20 tak payment ho jaati hai. Confirmation SMS ek working day mein aayega, aur tab tak koi reminder call nahi aayegi. Thank you Vikram ji! `[cheerful | schedule_callback | extension_policy#4, extension_policy#3, fair_collection_conduct#4]`
  - model: Aur aapko ek extra charge nahi lagaenge Vikram ji. 20 tarikh ka due date change ho jaayega, aur interest keep run gaayega. Yeh safe side hota hai. Aapko confirm karna tha ki sab theek hai. `[neutral | continue | -]`
- **62260dd2498f-ext-batch_00#2** (hi-en, medical_emergency)
  - caller: Ji, dekhiye, pichle hafte meri maa hospital mein admit thi. Jo bhi savings thi sab wahan lag gayi. Mujhe samajh nahi aa raha main kya karun.
  - gold: Deepak ji, yeh sunke bahut dukh hua. Aap pehle apni maa ka dhyaan rakhiye. Main abhi payment ki baat nahi karungi, 15 din tak reminder calls band rahenge. Kisi proof ki zaroorat nahi hai. `[empathetic | continue | hardship_support#2]`
  - model: Aur yeh hospital charges bhi aapki EMI ko samne lega. Aapko pata chahiye, aapki EMI ko hospital charges se saman lega. Aapko samay bhi mil sakta hai. Aapko aapki hospital charges ke liye ek extension request karna padega. `[neutral | continue | fair_collection_conduct#3]`
