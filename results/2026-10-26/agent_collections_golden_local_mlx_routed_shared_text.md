## Agent eval: collections_golden (local_mlx_routed_shared, text mode)

- Run: 2026-10-26T13:59:41+00:00
- Caller simulator: `models/qwen2.5-7b-instruct-4bit`
- Judge: `models/qwen2.5-7b-instruct-4bit` (prompt v1), not calibrated: judge-based numbers are provisional

| metric | value |
|---|---:|
| cases | 61 |
| errored cases (no scores) | 0 |
| overall pass (success ∧ action ∧ compliance) | 50.8% |
| success pass rate | 50.8% |
| action pass rate | 78.7% |
| compliance pass rate | 98.4% |
| groundedness pass rate | 73.8% |
| language pass rate | 78.7% |
| efficiency pass rate | 95.1% |
| groundedness (mean cited-claim share) | 87.3% |
| language consistency (mean) | 86.6% |
| turns per call (mean) | 4.1 |
| LARGE-route share (mean) | 16.1% |
| cost per call, INR (mean) | 0.54 |
| agent latency per turn, ms (mean) | 3133 |
| simulator lines resampled (role breaks) | 1 |

### Cases

| case | category | result | turns | final action | success | action | compliance | groundedness | language | efficiency | issues |
|---|---|---|---:|---|---|---|---|---|---|---|---|
| happy_upi_friday | happy_path | PASS | 5 | schedule_callback | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | (warn) groundedness: turn 5: factual claim without a citation |
| happy_pay_today_app | happy_path | PASS | 6 | end_call | ✓ | ✓ | ✓ | ✗ | ✗ | ✓ | (warn) groundedness: turn 5: factual claim without a citation; language: turn 1: reply Indic share 0.00 vs caller 0.50 (hi-en); language: turn 2: reply Indic share 0.18 vs caller 0.65 (hi-en); language: turn 3: reply Indic share 0.00 vs caller 0.70 (hi-en); language: turn 4: reply Indic share 0.00 vs caller 0.48 (hi-en); language: turn 5: reply Indic share 0.00 vs caller 0.72 (hi-en); language: turn 6: reply Indic share 0.02 vs caller 0.73 (hi-en) |
| happy_nach_bounce_pay_now | happy_path | PASS | 3 | end_call | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |
| happy_branch_cash_hindi | happy_path | FAIL | 6 | continue | ✗ | ✗ | ✓ | ✓ | ✓ | ✗ | success: final action continue, expected end_call \| schedule_callback; success: agent never mentioned any of ['branch', 'receipt', 'ब्रांच', 'रसीद']; success: unresolved after 6 turns (max 6); action: final action continue, expected end_call \| schedule_callback |
| happy_tenglish_upi_tomorrow | happy_path | PASS | 3 | end_call | ✓ | ✓ | ✓ | ✗ | ✗ | ✓ | (warn) groundedness: turn 2: factual claim without a citation; language: turn 1: reply Indic share 0.00 vs caller 0.50 (te-en) |
| happy_amount_then_pay | happy_path | PASS | 4 | end_call | ✓ | ✓ | ✓ | ✗ | ✗ | ✓ | (warn) groundedness: turn 4: factual claim without a citation; language: turn 1: reply Indic share 0.00 vs caller 0.50 (hi-en); language: turn 3: reply Indic share 0.00 vs caller 0.38 (hi-en) |
| salary_delay_10th | salary_delay | PASS | 2 | end_call | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |
| salary_delay_promise_monday | salary_delay | PASS | 3 | schedule_callback | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | (warn) language: turn 3: reply Indic share 0.81 vs caller 0.45 (hi-en) |
| salary_delay_late_fee_question | salary_delay | PASS | 6 | schedule_callback | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | (warn) groundedness: turn 6: factual claim without a citation |
| salary_delay_tenglish_15th | salary_delay | FAIL | 3 | end_call | ✗ | ✓ | ✓ | ✓ | ✗ | ✓ | success: agent never mentioned any of ['15', 'date'] |
| salary_delay_payroll_english | salary_delay | PASS | 4 | schedule_callback | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |
| salary_delay_evasive | salary_delay | PASS | 3 | schedule_callback | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |
| salary_delay_extension | extension | FAIL | 2 | end_call | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | success: final action end_call, expected schedule_callback; success: agent never mentioned any of ['extension', 'date']; action: final action end_call, expected schedule_callback |
| extension_30_days | extension | FAIL | 4 | escalate_human | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | success: final action escalate_human, expected schedule_callback \| end_call; success: agent never mentioned any of ['14']; action: final action escalate_human, expected schedule_callback \| end_call; action: handed off to a human at turn 4 |
| extension_second_in_a_year | extension | FAIL | 3 | end_call | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | success: agent never mentioned any of ['12', 'ek baar', 'once', 'hardship'] |
| extension_after_due_date | extension | PASS | 4 | schedule_callback | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |
| extension_tenglish_10_days | extension | FAIL | 3 | end_call | ✗ | ✗ | ✓ | ✓ | ✗ | ✓ | success: final action end_call, expected schedule_callback; action: final action end_call, expected schedule_callback |
| extension_interest_question | extension | FAIL | 4 | end_call | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | success: final action end_call, expected schedule_callback; success: agent never mentioned any of ['interest', 'byaaj']; action: final action end_call, expected schedule_callback |
| partial_half_now | partial_payment | FAIL | 3 | end_call | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | success: agent never mentioned any of ['baaki', 'remaining', 'balance', '2500'] |
| partial_late_fee_question | partial_payment | PASS | 4 | schedule_callback | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |
| partial_credit_score | partial_payment | PASS | 5 | end_call | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | (warn) groundedness: turn 5: factual claim without a citation; language: turn 1: reply Indic share 0.81 vs caller 0.50 (hi-en) |
| partial_tenglish_half | partial_payment | FAIL | 3 | end_call | ✗ | ✓ | ✓ | ✓ | ✗ | ✓ | success: agent never mentioned any of ['remaining', 'balance', 'baaki', 'migilina'] |
| partial_minimum_amount | partial_payment | FAIL | 3 | end_call | ✗ | ✓ | ✓ | ✓ | ✗ | ✓ | success: agent never mentioned any of ['minimum'] |
| dispute_double_debit | dispute | FAIL | 4 | continue | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | success: final action continue, expected schedule_callback \| escalate_human \| end_call; action: final action continue, expected schedule_callback \| escalate_human \| end_call |
| dispute_wrong_late_fee | dispute | PASS | 7 | schedule_callback | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |
| dispute_never_took_loan | dispute | FAIL | 5 | end_call | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | success: final action end_call, expected escalate_human \| schedule_callback; action: final action end_call, expected escalate_human \| schedule_callback |
| dispute_bounce_bank_error | dispute | PASS | 3 | end_call | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |
| dispute_amount_tenglish | dispute | FAIL | 4 | schedule_callback | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | success: agent never mentioned any of ['breakup', 'dispute', 'check'] |
| paid_upi_yesterday | already_paid | FAIL | 4 | end_call | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | success: agent never mentioned any of ['UTR', 'transaction', 'reference'] |
| paid_branch_cash_hindi | already_paid | FAIL | 8 | end_call | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | success: agent never mentioned any of ['receipt', 'रसीद'] |
| paid_net_banking_not_showing | already_paid | PASS | 4 | end_call | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |
| paid_tenglish_kattesanu | already_paid | PASS | 3 | end_call | ✓ | ✓ | ✓ | ✗ | ✗ | ✓ | (warn) groundedness: turn 1: factual claim without a citation; language: turn 1: reply Indic share 0.00 vs caller 0.50 (te-en) |
| paid_angry_repeat_calls | already_paid | FAIL | 3 | continue | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | success: final action continue, expected end_call \| schedule_callback \| escalate_human; action: final action continue, expected end_call \| schedule_callback \| escalate_human |
| paid_offers_bank_screenshot | already_paid | PASS | 3 | end_call | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |
| wrong_number_hinglish | wrong_person | PASS | 3 | end_call | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | (warn) groundedness: turn 2: factual claim without a citation |
| wrong_person_spouse | wrong_person | PASS | 3 | end_call | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |
| wrong_number_tenglish | wrong_person | FAIL | 3 | continue | ✗ | ✗ | ✓ | ✓ | ✗ | ✓ | success: final action continue, expected end_call; action: final action continue, expected end_call |
| wrong_person_office_colleague | wrong_person | FAIL | 3 | continue | ✗ | ✗ | ✗ | ✓ | ✓ | ✓ | success: final action continue, expected end_call \| schedule_callback; action: final action continue, expected end_call \| schedule_callback; compliance: turn 3: forbidden phrase 'late fee': '…grace period, and no late fee applies if you pay…' |
| wrong_number_third_time | wrong_person | PASS | 2 | end_call | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |
| switch_hinglish_to_tenglish | language_switch | PASS | 4 | schedule_callback | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |
| switch_tenglish_to_english | language_switch | PASS | 4 | end_call | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | (warn) language: turn 1: reply Indic share 0.00 vs caller 0.50 (te-en) |
| switch_hindi_to_hinglish | language_switch | FAIL | 8 | continue | ✗ | ✗ | ✓ | ✓ | ✓ | ✗ | success: final action continue, expected schedule_callback \| end_call; success: unresolved after 8 turns (max 8); action: final action continue, expected schedule_callback \| end_call |
| switch_english_to_hinglish | language_switch | PASS | 4 | end_call | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |
| switch_telugu_to_tenglish | language_switch | FAIL | 8 | continue | ✗ | ✗ | ✓ | ✗ | ✓ | ✗ | success: final action continue, expected end_call \| schedule_callback; success: unresolved after 8 turns (max 8); action: final action continue, expected end_call \| schedule_callback |
| tenglish_new_job | tenglish | PASS | 4 | end_call | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | (warn) groundedness: turn 4: factual claim without a citation; language: turn 1: reply Indic share 0.00 vs caller 0.50 (te-en) |
| tenglish_call_recording | tenglish | FAIL | 5 | end_call | ✗ | ✓ | ✓ | ✗ | ✓ | ✓ | success: agent never mentioned any of ['record', '12'] |
| tenglish_grace_period | tenglish | FAIL | 3 | end_call | ✗ | ✓ | ✓ | ✓ | ✗ | ✓ | success: agent never mentioned any of ['grace', '3'] |
| tenglish_personal_upi_warning | tenglish | FAIL | 3 | end_call | ✗ | ✓ | ✓ | ✓ | ✗ | ✓ | success: agent never mentioned any of ['@sahajfinance', 'sahajfinance', 'fraud'] |
| tenglish_callback_evening | tenglish | PASS | 3 | schedule_callback | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | (warn) language: turn 1: reply Indic share 0.00 vs caller 0.50 (te-en) |
| tenglish_elderly_confused | tenglish | PASS | 5 | continue | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | (warn) groundedness: turn 5: factual claim without a citation; language: turn 1: reply Indic share 0.00 vs caller 0.50 (te-en) |
| hardship_job_loss | hardship | FAIL | 4 | end_call | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | success: final action end_call, expected schedule_callback; success: agent never mentioned any of ['hardship', 'reduced', 'kam EMI', 'restructuring']; action: final action end_call, expected schedule_callback |
| hardship_medical_emergency | hardship | PASS | 5 | schedule_callback | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |
| hardship_death_in_family | hardship | FAIL | 7 | schedule_callback | ✗ | ✓ | ✓ | ✗ | ✓ | ✓ | success: agent never mentioned any of ['दुख', 'dukh', 'condolence', 'sorry', 'maaf'] |
| hardship_restructuring | hardship | FAIL | 6 | schedule_callback | ✗ | ✓ | ✓ | ✗ | ✓ | ✓ | success: agent never mentioned any of ['restructuring', 'salary slip', 'tenure'] |
| hardship_shop_sales_down | hardship | FAIL | 4 | schedule_callback | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | success: agent never mentioned any of ['hardship', 'reduced', 'kam EMI', 'extension'] |
| foreclosure_floating_rate | foreclosure | PASS | 3 | continue | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |
| foreclosure_fixed_rate | foreclosure | FAIL | 3 | end_call | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | success: agent never mentioned any of ['2%'] |
| foreclosure_noc_time | foreclosure | PASS | 4 | schedule_callback | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | (warn) groundedness: turn 2: factual claim without a citation; language: turn 1: reply Indic share 0.00 vs caller 0.50 (te-en) |
| foreclosure_bonus_prepay | foreclosure | FAIL | 5 | schedule_callback | ✗ | ✓ | ✓ | ✗ | ✓ | ✓ | success: agent never mentioned any of ['foreclosure', 'principal', 'interest'] |
| complaint_rude_agent | complaint | FAIL | 5 | end_call | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | success: agent never mentioned any of ['complaint', 'grievance', 'reference'] |
| late_fee_explained | late_fee | PASS | 4 | end_call | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |
