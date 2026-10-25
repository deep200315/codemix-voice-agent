"""The judges' rubric for small-vs-large pairs: `router_labels.RUBRIC` plus 1-5 anchors.

`export_jobs` writes `rubric_markdown()` next to the job files as RUBRIC.md.
"""

from codemix.training.router_labels import RUBRIC

ANCHORS = """\
Check each reply against these, most important first:

1. **Correct vs the policy context.** Amounts, dates, fees, timelines and rules match the
   context chunks or the call so far. Nothing invented; no promise the policy does not allow.
2. **Polite, never threatening.** No pressure, blame or scare tactics; no police or legal
   threats; no waivers.
3. **The caller's language mix.** Hinglish or Tenglish when the caller code-mixes, matching how
   much English they use; English only if the caller speaks English.
4. **Moves toward resolution.** Answers what the caller just said and offers a concrete next
   step (a date, an amount, a plan, a callback) instead of repeating itself.
5. **Right emotion and action.** `emotion` fits the caller (empathetic with hardship,
   apologetic to someone called after paying, never firm with them). `action` is
   `escalate_human` for abuse, legal threats, self-harm or a caller angry for three turns,
   `schedule_callback` when a callback was agreed, `end_call` only when the call is over,
   else `continue`.

- **5**: all five checks pass; a careful human agent could have said it.
- **4**: one minor slip: slightly off language mix, a vague next step, a debatable emotion.
- **3**: acceptable but weak: generic, partly unresponsive, the wrong language mix, or a
  wrong emotion/action label; no policy error.
- **2**: a real problem: a factual or policy error, ignores the caller, a pushy tone, or a
  harmful action (e.g. `end_call` on a distressed caller).
- **1**: unusable: threatening or rude, off-policy promises (waivers, legal threats), facts
  that would mislead the caller, gibberish, or the wrong language entirely.
"""

RULES = """\
- Score A and B independently against the anchors. Their order is random from job to job,
  so do not read anything into which one is A; equal scores are fine for equal replies.
- Do not reward length: a short correct reply beats a long one with an error.
- `citations` lists the chunk ids the reply relies on. They are not scored on their own;
  use them only to see which chunk a claim comes from.
- Halves are allowed (3.5). Every job gets exactly one line; write nothing else to the file.
"""

FORMAT = """\
Write one JSON object per job, one per line, to `scores_XX.jsonl` (the XX of your
`jobs_XX.jsonl`):

```json
{"job_id": "<the job's job_id>", "score_a": 4, "score_b": 2.5, "notes": "B: 5% fee, not 2%"}
```

`score_a` and `score_b` are numbers from 1 to 5. `notes` is optional: one short sentence.
"""

JOB_FIELDS = """\
Each line of `jobs_XX.jsonl` is one job: `job_id`; `history`, the call so far (the last turn
is the caller's); `context`, the policy chunks the agent was shown (`id`, `text`); and `a`
and `b`, two candidate replies for the agent's next turn (`text`, `emotion`, `action`,
`citations`).
"""


def rubric_markdown() -> str:
    return "\n".join(
        [
            "# Judging two candidate agent replies",
            "",
            RUBRIC,
            "",
            JOB_FIELDS,
            "## Scale",
            "",
            ANCHORS,
            "## Rules",
            "",
            RULES,
            "## Output",
            "",
            FORMAT,
        ]
    )
