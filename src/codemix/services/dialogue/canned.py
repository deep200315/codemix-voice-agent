"""Fixed replies that never need an LLM call: human handoff and 'please repeat'.

`HANDOFF_REPLY` and `CLARIFY_REPLY` are the Hindi texts; `handoff_reply(lang)`,
`clarify_reply(lang)` (the caller was not heard) and `rephrase_reply(lang)` (the model's own
draft failed) pick the call's language (Tenglish for te-en, Tanglish for ta-en, else Hindi).
Like every agent reply they are in Latin letters, which the TTS front end converts to native
script. The Tanglish ones use the polite -nga register a female agent uses with a customer.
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


_HANDOFF_TA = AgentReply(
    text=(
        "Puriyudhu nga. Naan ungala ippave enga senior colleague kitta connect panren, "
        "konjam line la wait pannunga."
    ),
    emotion=HANDOFF_REPLY.emotion,
    action=HANDOFF_REPLY.action,
)

_CLARIFY_TA = AgentReply(
    text="Sorry nga, unga voice clear ah kekkala. Konjam thirumba sollunga?",
    emotion=CLARIFY_REPLY.emotion,
    action=CLARIFY_REPLY.action,
)


# When the model's own draft failed (degenerate twice, unparseable): neutral, blames nobody.
_REPHRASE_HI = AgentReply(
    text="Maaf kijiye, main theek se samajh nahi paayi. Kya aap phir se bata sakte hain?",
    emotion=Emotion.APOLOGETIC,
    action=Action.CONTINUE,
)
_REPHRASE_TE = AgentReply(
    text="Sorry andi, naaku sariga ardham kaaledu. Malli oka sari cheppagalara?",
    emotion=Emotion.APOLOGETIC,
    action=Action.CONTINUE,
)


_REPHRASE_TA = AgentReply(
    text="Sorry nga, enakku sariya puriyala. Konjam thirumba sollunga?",
    emotion=Emotion.APOLOGETIC,
    action=Action.CONTINUE,
)

_REPHRASE = {Lang.TE_EN: _REPHRASE_TE, Lang.TA_EN: _REPHRASE_TA}
_HANDOFF = {Lang.TE_EN: _HANDOFF_TE, Lang.TA_EN: _HANDOFF_TA}
_CLARIFY = {Lang.TE_EN: _CLARIFY_TE, Lang.TA_EN: _CLARIFY_TA}


def rephrase_reply(lang: Lang | None = None) -> AgentReply:
    """The 'I did not follow, could you say that again' reply for when the model failed."""
    return _REPHRASE.get(lang, _REPHRASE_HI) if lang else _REPHRASE_HI


def handoff_reply(lang: Lang | None = None) -> AgentReply:
    """The human-handoff reply in the call's language (Hindi when it is not known)."""
    return _HANDOFF.get(lang, HANDOFF_REPLY) if lang else HANDOFF_REPLY


def clarify_reply(lang: Lang | None = None) -> AgentReply:
    """The 'please repeat' reply in the call's language (Hindi when it is not known)."""
    return _CLARIFY.get(lang, CLARIFY_REPLY) if lang else CLARIFY_REPLY
