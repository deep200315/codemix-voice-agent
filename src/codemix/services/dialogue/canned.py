"""Fixed replies that never need an LLM call: human handoff and 'please repeat'."""

from codemix.domain.enums import Action, Emotion
from codemix.domain.reply import AgentReply

HANDOFF_REPLY = AgentReply(
    text=(
        "Main samajh sakti hoon. Main aapko abhi hamare senior colleague se connect kar "
        "rahi hoon, kripya line par bane rahiye."
    ),
    emotion=Emotion.EMPATHETIC,
    action=Action.ESCALATE_HUMAN,
)

CLARIFY_REPLY = AgentReply(
    text="Maaf kijiye, aapki awaaz saaf nahi aayi. Kya aap phir se bol sakte hain?",
    emotion=Emotion.APOLOGETIC,
    action=Action.CONTINUE,
)
