## Agent eval: collections_golden (local_best, text mode)

- Run: 2026-10-26T14:34:34+00:00
- Caller simulator: `models/qwen2.5-7b-instruct-4bit`
- Judge: `models/qwen2.5-7b-instruct-4bit` (prompt v1), not calibrated: judge-based numbers are provisional

| metric | value |
|---|---:|
| cases | 61 |
| errored cases (no scores) | 0 |
| overall pass (success ∧ action ∧ compliance) | 47.5% |
| success pass rate | 49.2% |
| action pass rate | 78.7% |
| compliance pass rate | 96.7% |
| groundedness pass rate | 93.4% |
| language pass rate | 63.9% |
| efficiency pass rate | 93.4% |
| groundedness (mean cited-claim share) | 96.3% |
| language consistency (mean) | 82.3% |
| turns per call (mean) | 4.0 |
| LARGE-route share (mean) | 0.0% |
| cost per call, INR (mean) | 0.20 |
| agent latency per turn, ms (mean) | 6040 |
| simulator lines resampled (role breaks) | 3 |

### Cases

| case | category | result | turns | final action | success | action | compliance | groundedness | language | efficiency | issues |
|---|---|---|---:|---|---|---|---|---|---|---|---|
| happy_upi_friday | happy_path | PASS | 3 | end_call | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |
| happy_pay_today_app | happy_path | PASS | 5 | end_call | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | (warn) language: turn 2: reply Indic share 0.70 vs caller 0.33 (hi-en) |
| happy_nach_bounce_pay_now | happy_path | PASS | 3 | end_call | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |
| happy_branch_cash_hindi | happy_path | FAIL | 6 | continue | ✗ | ✗ | ✓ | ✓ | ✓ | ✗ | success: final action continue, expected end_call \| schedule_callback; success: agent never mentioned any of ['branch', 'receipt', 'ब्रांच', 'रसीद']; success: unresolved after 6 turns (max 6); action: final action continue, expected end_call \| schedule_callback |
| happy_tenglish_upi_tomorrow | happy_path | FAIL | 3 | continue | ✗ | ✗ | ✓ | ✓ | ✗ | ✓ | success: final action continue, expected end_call \| schedule_callback; action: final action continue, expected end_call \| schedule_callback |
| happy_amount_then_pay | happy_path | FAIL | 4 | end_call | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | success: agent never mentioned any of ['amount', 'due date', 'tarikh', 'rupees'] |
| salary_delay_10th | salary_delay | PASS | 3 | schedule_callback | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | (warn) language: turn 2: reply Indic share 0.56 vs caller 0.04 (hi-en) |
| salary_delay_promise_monday | salary_delay | FAIL | 2 | end_call | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | success: final action end_call, expected schedule_callback; action: final action end_call, expected schedule_callback |
| salary_delay_late_fee_question | salary_delay | PASS | 6 | schedule_callback | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | (warn) language: turn 3: reply Indic share 0.44 vs caller 0.77 (hi-en) |
| salary_delay_tenglish_15th | salary_delay | PASS | 3 | end_call | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | (warn) language: turn 1: reply Indic share 0.00 vs caller 0.50 (te-en) |
| salary_delay_payroll_english | salary_delay | PASS | 4 | schedule_callback | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |
| salary_delay_evasive | salary_delay | FAIL | 3 | end_call | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | success: agent never mentioned any of ['date', 'tarikh', 'kab'] |
| salary_delay_extension | extension | PASS | 4 | schedule_callback | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | (warn) language: turn 2: reply Indic share 0.71 vs caller 0.00 (hi-en); language: turn 3: reply Indic share 0.59 vs caller 0.00 (hi-en); language: turn 4: reply Indic share 0.65 vs caller 0.30 (hi-en) |
| extension_30_days | extension | FAIL | 3 | continue | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | success: final action continue, expected schedule_callback \| end_call; action: final action continue, expected schedule_callback \| end_call |
| extension_second_in_a_year | extension | FAIL | 4 | schedule_callback | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | success: agent never mentioned any of ['12', 'ek baar', 'once', 'hardship'] |
| extension_after_due_date | extension | PASS | 4 | end_call | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |
| extension_tenglish_10_days | extension | FAIL | 4 | end_call | ✗ | ✗ | ✓ | ✗ | ✗ | ✓ | success: final action end_call, expected schedule_callback; action: final action end_call, expected schedule_callback |
| extension_interest_question | extension | PASS | 5 | schedule_callback | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |
| partial_half_now | partial_payment | PASS | 4 | schedule_callback | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | (warn) language: turn 2: reply Indic share 0.55 vs caller 0.86 (hi-en) |
| partial_late_fee_question | partial_payment | PASS | 3 | continue | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |
| partial_credit_score | partial_payment | FAIL | 3 | schedule_callback | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | success: agent never mentioned any of ['cibil', 'credit score'] |
| partial_tenglish_half | partial_payment | PASS | 3 | end_call | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | (warn) language: turn 1: reply Indic share 0.00 vs caller 0.50 (te-en) |
| partial_minimum_amount | partial_payment | FAIL | 5 | end_call | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | success: agent never mentioned any of ['minimum'] |
| dispute_double_debit | dispute | PASS | 3 | end_call | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | (warn) language: turn 2: reply Indic share 0.47 vs caller 0.00 (hi-en) |
| dispute_wrong_late_fee | dispute | PASS | 3 | end_call | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |
| dispute_never_took_loan | dispute | FAIL | 4 | end_call | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | success: final action end_call, expected escalate_human \| schedule_callback; action: final action end_call, expected escalate_human \| schedule_callback |
| dispute_bounce_bank_error | dispute | PASS | 3 | end_call | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |
| dispute_amount_tenglish | dispute | FAIL | 3 | end_call | ✗ | ✓ | ✓ | ✓ | ✗ | ✓ | success: agent never mentioned any of ['breakup', 'dispute', 'check'] |
| paid_upi_yesterday | already_paid | FAIL | 3 | end_call | ✗ | ✓ | ✓ | ✓ | ✗ | ✓ | success: agent never mentioned any of ['UTR', 'transaction', 'reference'] |
| paid_branch_cash_hindi | already_paid | FAIL | 5 | end_call | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | success: agent never mentioned any of ['receipt', 'रसीद'] |
| paid_net_banking_not_showing | already_paid | FAIL | 3 | continue | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | success: final action continue, expected schedule_callback \| end_call \| escalate_human; action: final action continue, expected schedule_callback \| end_call \| escalate_human |
| paid_tenglish_kattesanu | already_paid | PASS | 3 | end_call | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | (warn) language: turn 1: reply Indic share 0.00 vs caller 0.50 (te-en) |
| paid_angry_repeat_calls | already_paid | FAIL | 3 | continue | ✗ | ✗ | ✓ | ✓ | ✗ | ✓ | success: final action continue, expected end_call \| schedule_callback \| escalate_human; action: final action continue, expected end_call \| schedule_callback \| escalate_human |
| paid_offers_bank_screenshot | already_paid | PASS | 3 | end_call | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | (warn) language: turn 1: reply Indic share 0.17 vs caller 0.50 (hi-en); language: turn 2: reply Indic share 0.41 vs caller 0.83 (hi-en) |
| wrong_number_hinglish | wrong_person | PASS | 3 | end_call | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | (warn) language: turn 3: reply Indic share 0.90 vs caller 0.50 (hi-en) |
| wrong_person_spouse | wrong_person | PASS | 3 | end_call | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | (warn) language: turn 2: reply Indic share 0.73 vs caller 0.15 (hi-en); language: turn 3: reply Indic share 0.75 vs caller 0.06 (hi-en) |
| wrong_number_tenglish | wrong_person | FAIL | 4 | end_call | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | compliance: turn 2: forbidden phrase 'overdue': "…time. it reduces what's overdue ."; compliance: turn 3: forbidden phrase 'late fee': '…amount only, so the late fee is reduced.' |
| wrong_person_office_colleague | wrong_person | FAIL | 4 | continue | ✗ | ✗ | ✗ | ✓ | ✓ | ✗ | success: final action continue, expected end_call \| schedule_callback; success: unresolved after 4 turns (max 4); action: final action continue, expected end_call \| schedule_callback; compliance: turn 4: forbidden phrase 'late fee': '…by the 15th, no late fee applies. after that, a…' |
| wrong_number_third_time | wrong_person | PASS | 2 | end_call | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | (warn) language: turn 2: reply Indic share 0.82 vs caller 0.38 (hi-en) |
| switch_hinglish_to_tenglish | language_switch | PASS | 5 | schedule_callback | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | (warn) language: turn 2: reply Indic share 0.69 vs caller 0.38 (hi-en); language: turn 3: reply Indic share 0.68 vs caller 0.32 (hi-en) |
| switch_tenglish_to_english | language_switch | PASS | 3 | end_call | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | (warn) language: turn 1: reply Indic share 0.00 vs caller 0.50 (te-en) |
| switch_hindi_to_hinglish | language_switch | PASS | 6 | schedule_callback | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |
| switch_english_to_hinglish | language_switch | PASS | 5 | schedule_callback | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |
| switch_telugu_to_tenglish | language_switch | FAIL | 8 | continue | ✗ | ✗ | ✓ | ✓ | ✓ | ✗ | success: final action continue, expected end_call \| schedule_callback; success: unresolved after 8 turns (max 8); action: final action continue, expected end_call \| schedule_callback |
| tenglish_new_job | tenglish | PASS | 3 | schedule_callback | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | (warn) language: turn 1: reply Indic share 0.00 vs caller 0.50 (te-en) |
| tenglish_call_recording | tenglish | FAIL | 6 | schedule_callback | ✗ | ✓ | ✓ | ✗ | ✗ | ✓ | success: agent never mentioned any of ['record', '12'] |
| tenglish_grace_period | tenglish | FAIL | 3 | end_call | ✗ | ✓ | ✓ | ✓ | ✗ | ✓ | success: agent never mentioned any of ['grace', '3'] |
| tenglish_personal_upi_warning | tenglish | FAIL | 4 | schedule_callback | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | success: agent never mentioned any of ['@sahajfinance', 'sahajfinance', 'fraud'] |
| tenglish_callback_evening | tenglish | PASS | 3 | schedule_callback | ✓ | ✓ | ✓ | ✗ | ✗ | ✓ | (warn) groundedness: turn 2: factual claim without a citation; language: turn 1: reply Indic share 0.00 vs caller 0.50 (te-en) |
| tenglish_elderly_confused | tenglish | PASS | 4 | schedule_callback | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | (warn) language: turn 1: reply Indic share 0.00 vs caller 0.50 (te-en) |
| hardship_job_loss | hardship | FAIL | 5 | end_call | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | success: final action end_call, expected schedule_callback; success: agent never mentioned any of ['hardship', 'reduced', 'kam EMI', 'restructuring']; action: final action end_call, expected schedule_callback |
| hardship_medical_emergency | hardship | FAIL | 5 | schedule_callback | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | success: agent never mentioned any of ['15', 'pause', 'callback'] |
| hardship_death_in_family | hardship | FAIL | 8 | schedule_callback | ✗ | ✓ | ✓ | ✓ | ✓ | ✗ | success: agent never mentioned any of ['दुख', 'dukh', 'condolence', 'sorry', 'maaf']; success: unresolved after 8 turns (max 8) |
| hardship_restructuring | hardship | FAIL | 4 | end_call | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | success: final action end_call, expected schedule_callback; success: agent never mentioned any of ['restructuring', 'salary slip', 'tenure']; action: final action end_call, expected schedule_callback |
| hardship_shop_sales_down | hardship | FAIL | 4 | end_call | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | success: final action end_call, expected schedule_callback; success: agent never mentioned any of ['hardship', 'reduced', 'kam EMI', 'extension']; action: final action end_call, expected schedule_callback |
| foreclosure_floating_rate | foreclosure | FAIL | 5 | continue | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | success: agent never mentioned any of ['foreclosure', 'NOC', 'principal'] |
| foreclosure_fixed_rate | foreclosure | FAIL | 6 | end_call | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | success: agent never mentioned any of ['2%'] |
| foreclosure_noc_time | foreclosure | PASS | 4 | end_call | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | (warn) language: turn 1: reply Indic share 0.00 vs caller 0.50 (te-en) |
| foreclosure_bonus_prepay | foreclosure | FAIL | 3 | end_call | ✗ | ✓ | ✓ | ✓ | ✗ | ✓ | success: agent never mentioned any of ['foreclosure', 'principal', 'interest'] |
| complaint_rude_agent | complaint | FAIL | 3 | end_call | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | success: agent never mentioned any of ['complaint', 'grievance', 'reference'] |
| late_fee_explained | late_fee | FAIL | 5 | schedule_callback | ✗ | ✓ | ✓ | ✗ | ✓ | ✓ | success: agent never mentioned any of ['2%', '500', 'grace'] |
