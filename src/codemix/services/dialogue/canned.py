"""Fixed replies that never need an LLM call: human handoff and 'please repeat'.

`HANDOFF_REPLY` and `CLARIFY_REPLY` are the Hindi texts; `handoff_reply(lang)` and
`clarify_reply(lang)` pick the call's language (Tenglish for te-en, else Hindi). Like every
agent reply they are in Latin letters, which the TTS front end converts to native script.
"""

from codemix.domain.enums import Action, Emotion, Lang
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

_HANDOFF_TE = AgentReply(
    text=(
        "Naaku ardham ayindi andi. Nenu mimmalni ippude maa senior colleague ki connect "
        "chestunnanu, line lo undandi."
    ),
    emotion=HANDOFF_REPLY.emotion,
    action=HANDOFF_REPLY.action,
)

_CLARIFY_TE = AgentReply(
    text="Sorry andi, mee voice clear ga vinipinchaledu. Malli oka sari cheppagalara?",
    emotion=CLARIFY_REPLY.emotion,
    action=CLARIFY_REPLY.action,
)


def handoff_reply(lang: Lang | None = None) -> AgentReply:
    """The human-handoff reply in the call's language (Hindi when it is not known)."""
    return _HANDOFF_TE if lang is Lang.TE_EN else HANDOFF_REPLY


def clarify_reply(lang: Lang | None = None) -> AgentReply:
    """The 'please repeat' reply in the call's language (Hindi when it is not known)."""
    return _CLARIFY_TE if lang is Lang.TE_EN else CLARIFY_REPLY
