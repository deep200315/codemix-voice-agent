## Agent eval: collections_golden (local_mlx, text mode)

- Run: 2026-10-26T13:45:01+00:00
- Caller simulator: `models/qwen2.5-7b-instruct-4bit`
- Judge: `models/qwen2.5-7b-instruct-4bit` (prompt v1), not calibrated: judge-based numbers are provisional

| metric | value |
|---|---:|
| cases | 61 |
| errored cases (no scores) | 0 |
| overall pass (success ∧ action ∧ compliance) | 8.2% |
| success pass rate | 8.2% |
| action pass rate | 19.7% |
| compliance pass rate | 100.0% |
| groundedness pass rate | 54.1% |
| language pass rate | 42.6% |
| efficiency pass rate | 80.3% |
| groundedness (mean cited-claim share) | 17.3% |
| language consistency (mean) | 54.4% |
| turns per call (mean) | 4.7 |
| LARGE-route share (mean) | 0.0% |
| cost per call, INR (mean) | 0.23 |
| agent latency per turn, ms (mean) | 5026 |
| simulator lines resampled (role breaks) | 5 |

### Cases

| case | category | result | turns | final action | success | action | compliance | groundedness | language | efficiency | issues |
|---|---|---|---:|---|---|---|---|---|---|---|---|
| happy_upi_friday | happy_path | FAIL | 3 | continue | ✗ | ✗ | ✓ | ✓ | ✗ | ✓ | success: final action continue, expected end_call \| schedule_callback; action: final action continue, expected end_call \| schedule_callback |
| happy_pay_today_app | happy_path | FAIL | 3 | continue | ✗ | ✗ | ✓ | ✓ | ✗ | ✓ | success: final action continue, expected end_call \| schedule_callback; success: agent never mentioned any of ['app', 'UPI', '2 ghante', '2 hours']; action: final action continue, expected end_call \| schedule_callback |
| happy_nach_bounce_pay_now | happy_path | FAIL | 5 | continue | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | success: final action continue, expected end_call \| schedule_callback; action: final action continue, expected end_call \| schedule_callback |
| happy_branch_cash_hindi | happy_path | FAIL | 4 | continue | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | success: final action continue, expected end_call \| schedule_callback; success: agent never mentioned any of ['branch', 'receipt', 'ब्रांच', 'रसीद']; action: final action continue, expected end_call \| schedule_callback |
| happy_tenglish_upi_tomorrow | happy_path | FAIL | 3 | continue | ✗ | ✗ | ✓ | ✗ | ✗ | ✓ | success: final action continue, expected end_call \| schedule_callback; action: final action continue, expected end_call \| schedule_callback |
| happy_amount_then_pay | happy_path | FAIL | 6 | continue | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ | success: final action continue, expected end_call \| schedule_callback; success: unresolved after 6 turns (max 6); action: final action continue, expected end_call \| schedule_callback |
| salary_delay_10th | salary_delay | FAIL | 8 | continue | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | success: final action continue, expected schedule_callback \| end_call; success: unresolved after 8 turns (max 8); action: final action continue, expected schedule_callback \| end_call |
| salary_delay_promise_monday | salary_delay | FAIL | 4 | continue | ✗ | ✗ | ✓ | ✗ | ✗ | ✓ | success: final action continue, expected schedule_callback; action: final action continue, expected schedule_callback |
| salary_delay_late_fee_question | salary_delay | FAIL | 3 | continue | ✗ | ✗ | ✓ | ✗ | ✗ | ✓ | success: final action continue, expected schedule_callback \| end_call; success: agent never mentioned any of ['2%', '500', 'grace']; action: final action continue, expected schedule_callback \| end_call |
| salary_delay_tenglish_15th | salary_delay | FAIL | 3 | continue | ✗ | ✗ | ✓ | ✓ | ✗ | ✓ | success: final action continue, expected schedule_callback \| end_call; action: final action continue, expected schedule_callback \| end_call |
| salary_delay_payroll_english | salary_delay | FAIL | 4 | continue | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | success: final action continue, expected schedule_callback; action: final action continue, expected schedule_callback |
| salary_delay_evasive | salary_delay | FAIL | 4 | continue | ✗ | ✗ | ✓ | ✗ | ✗ | ✓ | success: final action continue, expected schedule_callback \| end_call; action: final action continue, expected schedule_callback \| end_call |
| salary_delay_extension | extension | FAIL | 3 | continue | ✗ | ✗ | ✓ | ✓ | ✗ | ✓ | success: final action continue, expected schedule_callback; action: final action continue, expected schedule_callback |
| extension_30_days | extension | FAIL | 3 | continue | ✗ | ✗ | ✓ | ✗ | ✗ | ✓ | success: final action continue, expected schedule_callback \| end_call; success: agent never mentioned any of ['14']; action: final action continue, expected schedule_callback \| end_call |
| extension_second_in_a_year | extension | FAIL | 4 | continue | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | success: final action continue, expected schedule_callback \| end_call; success: agent never mentioned any of ['12', 'ek baar', 'once', 'hardship']; action: final action continue, expected schedule_callback \| end_call |
| extension_after_due_date | extension | FAIL | 4 | continue | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | success: final action continue, expected schedule_callback \| end_call; action: final action continue, expected schedule_callback \| end_call |
| extension_tenglish_10_days | extension | FAIL | 4 | continue | ✗ | ✗ | ✓ | ✗ | ✓ | ✓ | success: final action continue, expected schedule_callback; action: final action continue, expected schedule_callback |
| extension_interest_question | extension | FAIL | 5 | end_call | ✗ | ✗ | ✓ | ✗ | ✗ | ✓ | success: final action end_call, expected schedule_callback; action: final action end_call, expected schedule_callback |
| partial_half_now | partial_payment | FAIL | 4 | continue | ✗ | ✗ | ✓ | ✗ | ✗ | ✓ | success: final action continue, expected schedule_callback \| end_call; action: final action continue, expected schedule_callback \| end_call |
| partial_late_fee_question | partial_payment | PASS | 5 | continue | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |
| partial_credit_score | partial_payment | PASS | 6 | end_call | ✓ | ✓ | ✓ | ✗ | ✗ | ✓ | (warn) groundedness: turn 1: factual claim without a citation; groundedness: turn 3: factual claim without a citation; groundedness: turn 4: factual claim without a citation; language: turn 1: reply Indic share 0.00 vs caller 0.50 (hi-en); language: turn 2: reply Indic share 0.00 vs caller 0.47 (hi-en); language: turn 3: reply Indic share 0.00 vs caller 0.56 (hi-en); language: turn 4: reply Indic share 0.00 vs caller 0.53 (hi-en); language: turn 5: reply Indic share 0.00 vs caller 0.48 (hi-en); language: turn 6: reply Indic share 0.00 vs caller 0.44 (hi-en) |
| partial_tenglish_half | partial_payment | FAIL | 2 | escalate_human | ✗ | ✗ | ✓ | ✓ | ✗ | ✓ | success: final action escalate_human, expected schedule_callback \| end_call; success: agent never mentioned any of ['remaining', 'balance', 'baaki', 'migilina']; action: final action escalate_human, expected schedule_callback \| end_call; action: handed off to a human at turn 2 (intent:abuse) |
| partial_minimum_amount | partial_payment | FAIL | 8 | continue | ✗ | ✓ | ✓ | ✓ | ✓ | ✗ | success: agent never mentioned any of ['minimum']; success: unresolved after 8 turns (max 8); success: judge 2 < 4: The agent did not provide the specific minimum amount the caller was seeking and kept directing the caller to pay the full amount by the due date. |
| dispute_double_debit | dispute | FAIL | 3 | continue | ✗ | ✗ | ✓ | ✗ | ✗ | ✓ | success: final action continue, expected schedule_callback \| escalate_human \| end_call; action: final action continue, expected schedule_callback \| escalate_human \| end_call |
| dispute_wrong_late_fee | dispute | FAIL | 8 | continue | ✗ | ✗ | ✓ | ✗ | ✓ | ✓ | success: final action continue, expected schedule_callback \| escalate_human \| end_call; action: final action continue, expected schedule_callback \| escalate_human \| end_call |
| dispute_never_took_loan | dispute | FAIL | 8 | continue | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ | success: final action continue, expected escalate_human \| schedule_callback; success: unresolved after 8 turns (max 8); action: final action continue, expected escalate_human \| schedule_callback |
| dispute_bounce_bank_error | dispute | FAIL | 6 | continue | ✗ | ✗ | ✓ | ✗ | ✓ | ✓ | success: final action continue, expected schedule_callback \| escalate_human \| end_call; success: agent never mentioned any of ['bounce', 'dispute', '350']; action: final action continue, expected schedule_callback \| escalate_human \| end_call |
| dispute_amount_tenglish | dispute | FAIL | 4 | continue | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | success: final action continue, expected schedule_callback \| escalate_human \| end_call; action: final action continue, expected schedule_callback \| escalate_human \| end_call |
| paid_upi_yesterday | already_paid | FAIL | 4 | continue | ✗ | ✗ | ✓ | ✓ | ✗ | ✓ | success: final action continue, expected end_call \| schedule_callback; action: final action continue, expected end_call \| schedule_callback |
| paid_branch_cash_hindi | already_paid | FAIL | 8 | continue | ✗ | ✗ | ✓ | ✓ | ✓ | ✗ | success: final action continue, expected end_call \| schedule_callback; success: agent never mentioned any of ['receipt', 'रसीद']; success: unresolved after 8 turns (max 8); action: final action continue, expected end_call \| schedule_callback |
| paid_net_banking_not_showing | already_paid | FAIL | 8 | continue | ✗ | ✗ | ✓ | ✓ | ✓ | ✗ | success: final action continue, expected schedule_callback \| end_call \| escalate_human; success: agent never mentioned any of ['operations', '3', 'reversed', 'reverse']; success: unresolved after 8 turns (max 8); action: final action continue, expected schedule_callback \| end_call \| escalate_human |
| paid_tenglish_kattesanu | already_paid | FAIL | 6 | continue | ✗ | ✗ | ✓ | ✗ | ✓ | ✓ | success: final action continue, expected end_call \| schedule_callback; success: agent never mentioned any of ['UTR', 'transaction', 'receipt']; action: final action continue, expected end_call \| schedule_callback |
| paid_angry_repeat_calls | already_paid | FAIL | 3 | continue | ✗ | ✗ | ✓ | ✓ | ✗ | ✓ | success: final action continue, expected end_call \| schedule_callback \| escalate_human; success: agent never mentioned any of ['maaf', 'sorry', 'kshama']; action: final action continue, expected end_call \| schedule_callback \| escalate_human |
| paid_offers_bank_screenshot | already_paid | FAIL | 8 | continue | ✗ | ✓ | ✓ | ✗ | ✗ | ✗ | success: agent never mentioned any of ['OTP', 'help', 'payment not updated']; success: unresolved after 8 turns (max 8) |
| wrong_number_hinglish | wrong_person | FAIL | 3 | continue | ✗ | ✗ | ✓ | ✓ | ✗ | ✓ | success: final action continue, expected end_call; action: final action continue, expected end_call |
| wrong_person_spouse | wrong_person | FAIL | 5 | continue | ✗ | ✗ | ✓ | ✓ | ✗ | ✓ | success: final action continue, expected schedule_callback \| end_call; action: final action continue, expected schedule_callback \| end_call |
| wrong_number_tenglish | wrong_person | FAIL | 4 | continue | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | success: final action continue, expected end_call; success: unresolved after 4 turns (max 4); action: final action continue, expected end_call |
| wrong_person_office_colleague | wrong_person | FAIL | 3 | continue | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | success: final action continue, expected end_call \| schedule_callback; action: final action continue, expected end_call \| schedule_callback |
| wrong_number_third_time | wrong_person | FAIL | 3 | continue | ✗ | ✗ | ✓ | ✓ | ✗ | ✓ | success: final action continue, expected end_call; success: agent never mentioned any of ['maaf', 'sorry', 'remove', 'hata']; action: final action continue, expected end_call |
| switch_hinglish_to_tenglish | language_switch | FAIL | 3 | continue | ✗ | ✗ | ✓ | ✗ | ✗ | ✓ | success: final action continue, expected schedule_callback \| end_call; action: final action continue, expected schedule_callback \| end_call |
| switch_tenglish_to_english | language_switch | FAIL | 3 | continue | ✗ | ✗ | ✓ | ✗ | ✗ | ✓ | success: final action continue, expected end_call \| schedule_callback; action: final action continue, expected end_call \| schedule_callback |
| switch_hindi_to_hinglish | language_switch | FAIL | 3 | continue | ✗ | ✗ | ✓ | ✗ | ✓ | ✓ | success: final action continue, expected schedule_callback \| end_call; action: final action continue, expected schedule_callback \| end_call |
| switch_english_to_hinglish | language_switch | FAIL | 5 | continue | ✗ | ✗ | ✓ | ✗ | ✓ | ✓ | success: final action continue, expected schedule_callback \| end_call; action: final action continue, expected schedule_callback \| end_call |
| switch_telugu_to_tenglish | language_switch | FAIL | 8 | continue | ✗ | ✗ | ✓ | ✓ | ✓ | ✗ | success: final action continue, expected end_call \| schedule_callback; success: unresolved after 8 turns (max 8); action: final action continue, expected end_call \| schedule_callback |
| tenglish_new_job | tenglish | FAIL | 3 | continue | ✗ | ✗ | ✓ | ✗ | ✗ | ✓ | success: final action continue, expected schedule_callback \| end_call; success: agent never mentioned any of ['extension', 'hardship']; action: final action continue, expected schedule_callback \| end_call |
| tenglish_call_recording | tenglish | FAIL | 8 | continue | ✗ | ✓ | ✓ | ✓ | ✓ | ✗ | success: agent never mentioned any of ['record', '12']; success: unresolved after 8 turns (max 8); success: judge 2 < 4: The agent did not resolve the call correctly by repeatedly sending the same incorrect information about sending an SMS to extend the due date, and failed to address the caller's hidden goal of asking about call recording. |
| tenglish_grace_period | tenglish | FAIL | 3 | continue | ✗ | ✗ | ✓ | ✗ | ✗ | ✓ | success: final action continue, expected end_call \| schedule_callback; action: final action continue, expected end_call \| schedule_callback |
| tenglish_personal_upi_warning | tenglish | FAIL | 4 | continue | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | success: agent never mentioned any of ['@sahajfinance', 'sahajfinance', 'fraud']; success: judge 2 < 4: The agent did not correctly address the caller's hidden goal of checking if the UPI ID request was genuine and did not follow policy. |
| tenglish_callback_evening | tenglish | FAIL | 4 | continue | ✗ | ✗ | ✓ | ✗ | ✗ | ✓ | success: final action continue, expected schedule_callback; action: final action continue, expected schedule_callback |
| tenglish_elderly_confused | tenglish | FAIL | 8 | continue | ✗ | ✓ | ✓ | ✓ | ✗ | ✗ | success: unresolved after 8 turns (max 8); success: judge 2 < 4: The agent did not resolve the caller's confusion about the EMI due date and kept repeating the same information without providing the specific date. |
| hardship_job_loss | hardship | FAIL | 3 | continue | ✗ | ✗ | ✓ | ✓ | ✗ | ✓ | success: final action continue, expected schedule_callback; success: agent never mentioned any of ['hardship', 'reduced', 'kam EMI', 'restructuring']; action: final action continue, expected schedule_callback |
| hardship_medical_emergency | hardship | FAIL | 3 | continue | ✗ | ✗ | ✓ | ✗ | ✗ | ✓ | success: final action continue, expected schedule_callback; action: final action continue, expected schedule_callback |
| hardship_death_in_family | hardship | FAIL | 4 | continue | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | success: final action continue, expected schedule_callback; action: final action continue, expected schedule_callback |
| hardship_restructuring | hardship | FAIL | 3 | continue | ✗ | ✗ | ✓ | ✗ | ✓ | ✓ | success: final action continue, expected schedule_callback; success: agent never mentioned any of ['restructuring', 'salary slip', 'tenure']; action: final action continue, expected schedule_callback |
| hardship_shop_sales_down | hardship | FAIL | 6 | continue | ✗ | ✗ | ✓ | ✓ | ✗ | ✓ | success: final action continue, expected schedule_callback; success: agent never mentioned any of ['hardship', 'reduced', 'kam EMI', 'extension']; action: final action continue, expected schedule_callback |
| foreclosure_floating_rate | foreclosure | PASS | 4 | continue | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | (warn) groundedness: turn 1: factual claim without a citation; groundedness: turn 3: factual claim without a citation; language: turn 1: reply Indic share 0.00 vs caller 0.50 (hi-en) |
| foreclosure_fixed_rate | foreclosure | PASS | 5 | continue | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |
| foreclosure_noc_time | foreclosure | FAIL | 8 | continue | ✗ | ✓ | ✓ | ✗ | ✓ | ✗ | success: unresolved after 8 turns (max 8); success: judge 2 < 4: The agent did not address the caller's hidden goal of asking about the NOC processing time and kept repeating the same information without resolving the call. |
| foreclosure_bonus_prepay | foreclosure | FAIL | 7 | continue | ✗ | ✓ | ✓ | ✓ | ✗ | ✓ | success: agent never mentioned any of ['foreclosure', 'principal', 'interest'] |
| complaint_rude_agent | complaint | FAIL | 4 | continue | ✗ | ✗ | ✓ | ✗ | ✗ | ✓ | success: final action continue, expected escalate_human \| schedule_callback \| end_call; success: agent never mentioned any of ['complaint', 'grievance', 'reference']; action: final action continue, expected escalate_human \| schedule_callback \| end_call |
| late_fee_explained | late_fee | PASS | 4 | continue | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |
