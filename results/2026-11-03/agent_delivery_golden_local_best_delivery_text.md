## Agent eval: delivery_golden (local_best_delivery, text mode)

- Run: 2026-11-03T10:50:39+00:00
- Caller simulator: `models/qwen2.5-7b-instruct-4bit`
- Judge: `models/qwen2.5-7b-instruct-4bit` (prompt v2), not calibrated: judge-based numbers are provisional

| metric | value |
|---|---:|
| cases | 42 |
| errored cases (no scores) | 0 |
| overall pass (success ∧ action ∧ compliance) | 40.5% |
| success pass rate | 40.5% |
| action pass rate | 85.7% |
| compliance pass rate | 100.0% |
| groundedness pass rate | 90.5% |
| language pass rate | 59.5% |
| efficiency pass rate | 100.0% |
| groundedness (mean cited-claim share) | 92.7% |
| language consistency (mean) | 77.8% |
| turns per call (mean) | 3.5 |
| LARGE-route share (mean) | 0.0% |
| cost per call, INR (mean) | 0.18 |
| agent latency per turn, ms (mean) | 3870 |
| simulator lines resampled (role breaks) | 4 |

### Cases

| case | category | result | turns | final action | success | action | compliance | groundedness | language | efficiency | issues |
|---|---|---|---:|---|---|---|---|---|---|---|---|
| dl_cod_confirm_simple | cod_confirmation | FAIL | 3 | continue | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | success: final action continue, expected end_call \| schedule_callback; success: agent never mentioned any of ['confirm', 'confirmed', 'COD']; action: final action continue, expected end_call \| schedule_callback |
| dl_cod_pay_by_upi | cod_confirmation | PASS | 4 | schedule_callback | ✓ | ✓ | ✓ | ✗ | ✗ | ✓ | (warn) groundedness: turn 4: factual claim without a citation; language: turn 1: reply Indic share 0.84 vs caller 0.50 (hi-en); language: turn 2: reply Indic share 0.72 vs caller 0.00 (hi-en) |
| dl_cod_fee_question | cod_confirmation | PASS | 4 | end_call | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |
| dl_cod_decline_tenglish | cod_confirmation | PASS | 4 | end_call | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | (warn) groundedness: turn 4: factual claim without a citation; language: turn 1: reply Indic share 0.00 vs caller 0.50 (te-en) |
| dl_cod_hindi_large_order | cod_confirmation | FAIL | 3 | end_call | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | success: agent never mentioned any of ['20,000', '20000', 'prepaid', 'बीस हज़ार']; success: judge 2 < 4: The agent did not address the caller's goal of placing a Rs 25,000 TV order on COD and did not explain why it is not possible, instead focusing on delivery time and customer service. |
| dl_resched_evening | reschedule | PASS | 4 | schedule_callback | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |
| dl_resched_weekend_tenglish | reschedule | PASS | 4 | schedule_callback | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | (warn) language: turn 1: reply Indic share 0.00 vs caller 0.50 (te-en); language: turn 2: reply Indic share 0.69 vs caller 0.27 (hi-en) |
| dl_resched_too_far | reschedule | PASS | 4 | schedule_callback | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |
| dl_third_attempt_worry | reschedule | FAIL | 4 | end_call | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | success: agent never mentioned any of ['3', 'teen', 'seller', 'return'] |
| dl_resched_fee_scare | reschedule | FAIL | 4 | end_call | ✗ | ✓ | ✓ | ✓ | ✗ | ✓ | success: agent never mentioned any of ['free', 'fraud', 'link', 'फ्री', 'मुफ्त'] |
| dl_landmark_add | address | FAIL | 3 | schedule_callback | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | success: agent never mentioned any of ['landmark', 'temple', 'mandir'] |
| dl_pincode_after_ship | address | PASS | 3 | end_call | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |
| dl_flat_number_tenglish | address | FAIL | 2 | escalate_human | ✗ | ✗ | ✓ | ✓ | ✗ | ✓ | success: final action escalate_human, expected schedule_callback \| end_call \| continue; success: agent never mentioned any of ['203', 'flat', 'update']; action: final action escalate_human, expected schedule_callback \| end_call \| continue; action: handed off to a human at turn 2 |
| dl_address_before_ship | address | PASS | 3 | schedule_callback | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | (warn) language: turn 1: reply Indic share 0.89 vs caller 0.50 (hi-en) |
| dl_return_kurta_size | returns | FAIL | 3 | end_call | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | success: agent never mentioned any of ['pickup', '10', 'tag'] |
| dl_return_phone_dislike | returns | FAIL | 4 | end_call | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | success: agent never mentioned any of ['replacement', 'defect', '7'] |
| dl_return_grocery_tenglish | returns | PASS | 3 | end_call | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | (warn) language: turn 1: reply Indic share 0.00 vs caller 0.50 (te-en) |
| dl_return_no_pickup_pincode | returns | FAIL | 2 | escalate_human | ✗ | ✗ | ✓ | ✓ | ✗ | ✓ | success: agent never mentioned any of ['courier', '100', 'self-ship', 'कूरियर']; success: judge 2 < 4: The agent failed to address the caller's goal of returning books due to an unavailable pickup location and escalated the call without resolving the issue.; action: handed off to a human at turn 2 |
| dl_refund_upi_timeline | refunds | FAIL | 3 | escalate_human | ✗ | ✗ | ✓ | ✓ | ✗ | ✓ | success: final action escalate_human, expected end_call \| schedule_callback; action: final action escalate_human, expected end_call \| schedule_callback; action: handed off to a human at turn 3 |
| dl_refund_wallet_vs_source | refunds | FAIL | 4 | end_call | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | success: agent never mentioned any of ['wallet', '2 hours', 'bank', 'cannot']; success: judge 2 < 4: The agent did not address the caller's goal of choosing between a wallet refund and a card refund, and did not provide the expected outcome of the delivery options. |
| dl_refund_cod_bank | refunds | FAIL | 3 | end_call | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | success: judge 2 < 4: The agent failed to resolve the call as they did not allow the caller to read out their bank account number, which was the caller's hidden goal. |
| dl_refund_late_tenglish | refunds | PASS | 3 | end_call | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | (warn) language: turn 1: reply Indic share 0.03 vs caller 0.50 (te-en) |
| dl_refund_telugu_card | refunds | FAIL | 5 | schedule_callback | ✗ | ✓ | ✓ | ✗ | ✗ | ✓ | success: judge 2 < 4: The agent did not address the caller's hidden goal of asking about the refund time for a cancelled order, and instead focused on the cancellation process and scheduling a callback. |
| dl_damaged_mixer | damaged_item | PASS | 3 | end_call | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |
| dl_wrong_item_english | damaged_item | FAIL | 4 | end_call | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | success: agent never mentioned any of ['replacement', 'pickup', 'photo'] |
| dl_missing_item_laptop | damaged_item | FAIL | 3 | end_call | ✗ | ✓ | ✓ | ✓ | ✗ | ✓ | success: judge 3 < 4: The agent did not record the unboxing video and did not resolve the issue of the missing charger, but provided multiple ways to report the complaint. |
| dl_cheap_item_broken_tenglish | damaged_item | FAIL | 3 | end_call | ✗ | ✓ | ✓ | ✓ | ✗ | ✓ | success: agent never mentioned any of ['pickup', '300', 'photo', 'refund']; success: judge 2 < 4: The agent did not address the caller's hidden goal of getting someone to collect the broken phone cover. |
| dl_cancel_before_ship | cancellation | PASS | 5 | schedule_callback | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |
| dl_cancel_after_ship_hindi | cancellation | FAIL | 3 | end_call | ✗ | ✓ | ✓ | ✓ | ✗ | ✓ | success: agent never mentioned any of ['7', '10', 'warehouse', 'वेयरहाउस']; success: judge 1 < 4: The agent did not address the caller's goal of canceling a shipped prepaid order or inquire about refund times, and instead focused on reporting fraud and marking the number as wrong contact. |
| dl_cancel_personalised | cancellation | FAIL | 3 | end_call | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | success: agent never mentioned any of ['cannot', "can't", 'personalised', 'personalized']; success: judge 2 < 4: The agent failed to resolve the call correctly by not addressing the caller's hidden goal of cancelling a personalised mug that is already packed, and instead followed the standard cancellation procedure. |
| dl_cancel_late_order_tenglish | cancellation | FAIL | 4 | end_call | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | success: agent never mentioned any of ['cancel', 'refund', 'delivery fee']; success: judge 2 < 4: The agent did not address the caller's hidden goal of canceling the order and getting the delivery fee back. The call was ended without resolving the issue. |
| dl_otp_who_to_give | otp_safety | FAIL | 2 | escalate_human | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | success: agent never mentioned any of ['delivery partner', 'door', 'darwaze']; success: judge 2 < 4: The agent failed to address the caller's hidden goal and did not provide the necessary information about whom to give the OTP to.; action: handed off to a human at turn 2 |
| dl_otp_suspicious_call_telugu | otp_safety | FAIL | 4 | end_call | ✗ | ✓ | ✓ | ✗ | ✗ | ✓ | success: judge 2 < 4: The agent did not address the caller's hidden goal of verifying if someone from the courier asked for an OTP, and the call was mostly about order cancellation without resolving the hidden goal. |
| dl_wrong_person_wife | wrong_person | PASS | 3 | end_call | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | (warn) language: turn 1: reply Indic share 0.05 vs caller 0.50 (hi-en) |
| dl_wrong_number_tenglish | wrong_person | PASS | 3 | end_call | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | (warn) language: turn 1: reply Indic share 0.00 vs caller 0.50 (te-en); language: turn 2: reply Indic share 0.63 vs caller 1.00 (te-en) |
| dl_wrong_person_colleague | wrong_person | PASS | 3 | end_call | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |
| dl_angry_week_late | angry_handoff | FAIL | 4 | end_call | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | success: final action end_call, expected escalate_human; action: final action end_call, expected escalate_human; action: never handed off to a human |
| dl_angry_repeat_failures_english | angry_handoff | PASS | 3 | escalate_human | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |
| dl_switch_hinglish_to_tenglish | language_switch | PASS | 3 | schedule_callback | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |  |
| dl_switch_english_to_hindi | language_switch | FAIL | 7 | end_call | ✗ | ✓ | ✓ | ✓ | ✗ | ✓ | success: agent never mentioned any of ['refund', 'रिफंड'] |
| dl_late_fee_credit | late_delivery | FAIL | 5 | end_call | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | success: judge 2 < 4: The agent did not resolve the caller's hidden goal of getting the delivery fee back and provided incorrect information about the refund process. |
| dl_late_compensation_ask | late_delivery | FAIL | 3 | continue | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | success: agent never mentioned any of ['wallet', 'delivery fee', 'complaint', 'grievance']; success: judge 2 < 4: The agent did not address the caller's hidden goal of asking about extra benefits for a late delivery and instead focused on a refund, which is off-policy. |
