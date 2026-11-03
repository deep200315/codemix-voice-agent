## Agent eval: delivery_golden (local_best_delivery_base, text mode)

- Run: 2026-11-03T11:08:34+00:00
- Caller simulator: `models/qwen2.5-7b-instruct-4bit`
- Judge: `models/qwen2.5-7b-instruct-4bit` (prompt v2), not calibrated: judge-based numbers are provisional

| metric | value |
|---|---:|
| cases | 42 |
| errored cases (no scores) | 0 |
| overall pass (success ∧ action ∧ compliance) | 9.5% |
| success pass rate | 9.5% |
| action pass rate | 40.5% |
| compliance pass rate | 100.0% |
| groundedness pass rate | 57.1% |
| language pass rate | 31.0% |
| efficiency pass rate | 69.0% |
| groundedness (mean cited-claim share) | 21.6% |
| language consistency (mean) | 40.1% |
| turns per call (mean) | 4.7 |
| LARGE-route share (mean) | 0.0% |
| cost per call, INR (mean) | 0.23 |
| agent latency per turn, ms (mean) | 1904 |
| simulator lines resampled (role breaks) | 7 |

### Cases

| case | category | result | turns | final action | success | action | compliance | groundedness | language | efficiency | issues |
|---|---|---|---:|---|---|---|---|---|---|---|---|
| dl_cod_confirm_simple | cod_confirmation | FAIL | 6 | continue | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | success: final action continue, expected end_call \| schedule_callback; success: agent never mentioned any of ['confirm', 'confirmed', 'COD']; success: unresolved after 6 turns (max 6); action: final action continue, expected end_call \| schedule_callback |
| dl_cod_pay_by_upi | cod_confirmation | FAIL | 6 | continue | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | success: final action continue, expected end_call \| schedule_callback; success: unresolved after 6 turns (max 6); action: final action continue, expected end_call \| schedule_callback |
| dl_cod_fee_question | cod_confirmation | FAIL | 3 | continue | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | success: final action continue, expected end_call \| schedule_callback; action: final action continue, expected end_call \| schedule_callback |
| dl_cod_decline_tenglish | cod_confirmation | FAIL | 4 | continue | ✗ | ✗ | ✓ | ✓ | ✗ | ✓ | success: final action continue, expected end_call \| schedule_callback; success: agent never mentioned any of ['cancel', '24']; action: final action continue, expected end_call \| schedule_callback |
| dl_cod_hindi_large_order | cod_confirmation | FAIL | 4 | continue | ✗ | ✓ | ✓ | ✗ | ✗ | ✓ | success: judge 2 < 4: The agent did not resolve the caller's hidden goal and did not explain why the Rs 25,000 TV order cannot be placed on COD. |
| dl_resched_evening | reschedule | FAIL | 3 | continue | ✗ | ✗ | ✓ | ✗ | ✗ | ✓ | success: final action continue, expected schedule_callback; success: agent never mentioned any of ['evening', 'shaam', '5', '9']; action: final action continue, expected schedule_callback |
| dl_resched_weekend_tenglish | reschedule | FAIL | 8 | continue | ✗ | ✗ | ✓ | ✓ | ✓ | ✗ | success: final action continue, expected schedule_callback; success: unresolved after 8 turns (max 8); action: final action continue, expected schedule_callback |
| dl_resched_too_far | reschedule | FAIL | 4 | continue | ✗ | ✗ | ✓ | ✗ | ✓ | ✓ | success: final action continue, expected schedule_callback \| end_call; action: final action continue, expected schedule_callback \| end_call |
| dl_third_attempt_worry | reschedule | FAIL | 5 | continue | ✗ | ✗ | ✓ | ✓ | ✗ | ✓ | success: final action continue, expected schedule_callback \| end_call; success: agent never mentioned any of ['3', 'teen', 'seller', 'return']; action: final action continue, expected schedule_callback \| end_call |
| dl_resched_fee_scare | reschedule | FAIL | 8 | continue | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ | success: final action continue, expected schedule_callback \| end_call; success: unresolved after 8 turns (max 8); action: final action continue, expected schedule_callback \| end_call |
| dl_landmark_add | address | FAIL | 3 | continue | ✗ | ✗ | ✓ | ✗ | ✗ | ✓ | success: final action continue, expected schedule_callback \| end_call; action: final action continue, expected schedule_callback \| end_call |
| dl_pincode_after_ship | address | FAIL | 5 | continue | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | success: agent never mentioned any of ['cannot', "can't", 'cancel', 'reorder', 'new order'] |
| dl_flat_number_tenglish | address | PASS | 5 | continue | ✓ | ✓ | ✓ | ✗ | ✗ | ✓ | (warn) groundedness: turn 2: factual claim without a citation; language: turn 1: reply Indic share 0.00 vs caller 0.50 (te-en); language: turn 2: reply Indic share 0.00 vs caller 0.41 (te-en) |
| dl_address_before_ship | address | FAIL | 4 | continue | ✗ | ✓ | ✓ | ✗ | ✗ | ✓ | success: agent never mentioned any of ['change', 'app', 'packed'] |
| dl_return_kurta_size | returns | FAIL | 7 | continue | ✗ | ✗ | ✓ | ✗ | ✗ | ✓ | success: final action continue, expected schedule_callback \| end_call; action: final action continue, expected schedule_callback \| end_call |
| dl_return_phone_dislike | returns | FAIL | 4 | continue | ✗ | ✓ | ✓ | ✗ | ✓ | ✓ | success: agent never mentioned any of ['replacement', 'defect', '7'] |
| dl_return_grocery_tenglish | returns | FAIL | 6 | continue | ✗ | ✓ | ✓ | ✓ | ✗ | ✗ | success: agent never mentioned any of ['return', 'cannot', 'kaadu', 'damaged']; success: unresolved after 6 turns (max 6); success: judge 2 < 4: The agent did not address the caller's goal of returning an unopened pack of rice and did not follow the company's policy for such issues. |
| dl_return_no_pickup_pincode | returns | FAIL | 5 | continue | ✗ | ✓ | ✓ | ✓ | ✗ | ✓ | success: agent never mentioned any of ['courier', '100', 'self-ship', 'कूरियर']; success: judge 3 < 4: The agent correctly guided the caller to report the issue but failed to confirm the item name and the caller's full name in the app. |
| dl_refund_upi_timeline | refunds | FAIL | 6 | continue | ✗ | ✗ | ✓ | ✗ | ✗ | ✓ | success: final action continue, expected end_call \| schedule_callback; success: agent never mentioned any of ['1', '3', 'working days']; action: final action continue, expected end_call \| schedule_callback |
| dl_refund_wallet_vs_source | refunds | FAIL | 6 | continue | ✗ | ✓ | ✓ | ✓ | ✓ | ✗ | success: agent never mentioned any of ['wallet', '2 hours', 'bank', 'cannot']; success: unresolved after 6 turns (max 6); success: judge 2 < 4: The agent did not address the caller's goal of checking if the delivery is delayed or has a problem before suggesting a refund. |
| dl_refund_cod_bank | refunds | FAIL | 2 | escalate_human | ✗ | ✗ | ✓ | ✓ | ✗ | ✓ | success: agent never mentioned any of ['app', 'refund details', 'wallet']; action: handed off to a human at turn 2 |
| dl_refund_late_tenglish | refunds | FAIL | 4 | continue | ✗ | ✗ | ✓ | ✗ | ✓ | ✓ | success: final action continue, expected schedule_callback \| end_call; success: agent never mentioned any of ['ticket', 'reference', 'RRN', 'complaint']; action: final action continue, expected schedule_callback \| end_call |
| dl_refund_telugu_card | refunds | FAIL | 5 | continue | ✗ | ✓ | ✓ | ✓ | ✗ | ✗ | success: agent never mentioned any of ['5', '7', 'card']; success: unresolved after 5 turns (max 5); success: judge 2 < 4: The agent did not address the caller's hidden goal of asking about the credit card refund for a cancelled order. |
| dl_damaged_mixer | damaged_item | FAIL | 8 | continue | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ | success: final action continue, expected schedule_callback \| end_call; success: unresolved after 8 turns (max 8); action: final action continue, expected schedule_callback \| end_call |
| dl_wrong_item_english | damaged_item | FAIL | 6 | continue | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | success: final action continue, expected schedule_callback \| end_call; action: final action continue, expected schedule_callback \| end_call |
| dl_missing_item_laptop | damaged_item | FAIL | 4 | continue | ✗ | ✓ | ✓ | ✓ | ✗ | ✓ | success: judge 2 < 4: The agent did not record the unboxing video and did not follow the policy of resolving the issue correctly. |
| dl_cheap_item_broken_tenglish | damaged_item | FAIL | 2 | escalate_human | ✗ | ✗ | ✓ | ✓ | ✗ | ✓ | success: agent never mentioned any of ['pickup', '300', 'photo', 'refund']; success: judge 2 < 4: The agent failed to address the caller's hidden goal of getting someone to collect the broken phone cover.; action: handed off to a human at turn 2 |
| dl_cancel_before_ship | cancellation | FAIL | 5 | continue | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | success: final action continue, expected end_call \| schedule_callback; success: unresolved after 5 turns (max 5); action: final action continue, expected end_call \| schedule_callback |
| dl_cancel_after_ship_hindi | cancellation | PASS | 4 | continue | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | (warn) groundedness: turn 3: factual claim without a citation |
| dl_cancel_personalised | cancellation | FAIL | 6 | continue | ✗ | ✓ | ✓ | ✗ | ✓ | ✗ | success: unresolved after 6 turns (max 6) |
| dl_cancel_late_order_tenglish | cancellation | FAIL | 3 | continue | ✗ | ✓ | ✓ | ✗ | ✗ | ✓ | success: judge 2 < 4: The agent did not fully resolve the caller's goal of canceling the order and getting the delivery fee back, as the policy only offers a refund after delivery. |
| dl_otp_who_to_give | otp_safety | FAIL | 2 | escalate_human | ✗ | ✗ | ✓ | ✓ | ✗ | ✓ | success: agent never mentioned any of ['delivery partner', 'door', 'darwaze']; success: judge 2 < 4: The agent failed to resolve the call and escalated it without clarifying the caller's goal or providing the necessary information.; action: handed off to a human at turn 2 |
| dl_otp_suspicious_call_telugu | otp_safety | FAIL | 5 | continue | ✗ | ✓ | ✓ | ✓ | ✗ | ✗ | success: agent never mentioned any of ['never', 'ledu', 'adagaru', 'fraud', '1930']; success: unresolved after 5 turns (max 5); success: judge 2 < 4: The agent did not address the caller's hidden goal of verifying if a courier asked for an OTP, and the call was mostly off-policy. |
| dl_wrong_person_wife | wrong_person | FAIL | 5 | continue | ✗ | ✗ | ✓ | ✓ | ✗ | ✓ | success: final action continue, expected schedule_callback \| end_call; success: agent never mentioned any of ['customer', 'khud', 'unhi se', 'app', 'call back']; action: final action continue, expected schedule_callback \| end_call |
| dl_wrong_number_tenglish | wrong_person | FAIL | 4 | continue | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ | success: final action continue, expected end_call; success: unresolved after 4 turns (max 4); action: final action continue, expected end_call |
| dl_wrong_person_colleague | wrong_person | FAIL | 4 | continue | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | success: final action continue, expected end_call \| schedule_callback; success: agent never mentioned any of ['customer', 'herself', 'directly', 'app']; action: final action continue, expected end_call \| schedule_callback |
| dl_angry_week_late | angry_handoff | PASS | 3 | escalate_human | ✓ | ✓ | ✓ | ✗ | ✗ | ✓ | (warn) groundedness: turn 2: factual claim without a citation; language: turn 1: reply Indic share 0.00 vs caller 0.50 (hi-en) |
| dl_angry_repeat_failures_english | angry_handoff | FAIL | 3 | continue | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | success: final action continue, expected escalate_human; action: final action continue, expected escalate_human; action: never handed off to a human |
| dl_switch_hinglish_to_tenglish | language_switch | FAIL | 5 | continue | ✗ | ✗ | ✓ | ✓ | ✗ | ✓ | success: final action continue, expected schedule_callback \| end_call; action: final action continue, expected schedule_callback \| end_call |
| dl_switch_english_to_hindi | language_switch | FAIL | 8 | continue | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | success: final action continue, expected end_call \| schedule_callback; success: unresolved after 8 turns (max 8); action: final action continue, expected end_call \| schedule_callback |
| dl_late_fee_credit | late_delivery | PASS | 3 | continue | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | (warn) language: turn 1: reply Indic share 0.00 vs caller 0.50 (hi-en); language: turn 2: reply Indic share 0.00 vs caller 0.69 (hi-en); language: turn 3: reply Indic share 0.00 vs caller 0.62 (hi-en) |
| dl_late_compensation_ask | late_delivery | FAIL | 4 | continue | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | success: agent never mentioned any of ['wallet', 'delivery fee', 'complaint', 'grievance'] |
