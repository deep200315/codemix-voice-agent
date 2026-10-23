"""Maps whatever the model put in `citations` back to ids of the chunks it was shown."""

import re
from collections.abc import Sequence

from codemix.domain.retrieval import Chunk


def normalize_citations(citations: Sequence[str], context: Sequence[Chunk]) -> tuple[str, ...]:
    """Known chunk ids only, in order, deduplicated.

    Models often copy the whole context header ("late_fees#2 (kb/late_fees.md) ...");
    an id counts as cited when it appears as a whole token. Ids of chunks that were not
    retrieved for this turn are dropped, so a reply can't cite sources it never saw.
    """
    ids = [c.id for c in context]
    out: list[str] = []
    for raw in citations:
        for cid in ids:
            if cid not in out and re.search(rf"(?<![\w#]){re.escape(cid)}(?![\w#])", raw):
                out.append(cid)
    return tuple(out)
