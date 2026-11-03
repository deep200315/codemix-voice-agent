from enum import StrEnum


class Emotion(StrEnum):
    NEUTRAL = "neutral"
    EMPATHETIC = "empathetic"
    CHEERFUL = "cheerful"
    FIRM = "firm"
    APOLOGETIC = "apologetic"


class Action(StrEnum):
    CONTINUE = "continue"
    ESCALATE_HUMAN = "escalate_human"
    SCHEDULE_CALLBACK = "schedule_callback"
    END_CALL = "end_call"


class Lang(StrEnum):
    HI_EN = "hi-en"
    TE_EN = "te-en"
    TA_EN = "ta-en"


class Speaker(StrEnum):
    USER = "user"
    AGENT = "agent"


class Route(StrEnum):
    SMALL = "small"
    LARGE = "large"
    HUMAN = "human"
    CLARIFY = "clarify"  # ask the caller to repeat; no LLM call (plan.md §6.2)


class StageName(StrEnum):
    VAD = "vad"
    LID = "lid"
    ASR = "asr"
    RAG = "rag"
    ROUTE = "route"
    LLM = "llm"
    GUARD = "guard"
    TTS = "tts"


class ViolationKind(StrEnum):
    THREAT = "threat"
    LEGAL_CLAIM = "legal_claim"
    PII_ECHO = "pii_echo"
    OFF_POLICY_PROMISE = "off_policy_promise"
    DEGENERATE = "degenerate"  # looping, repetitive or native-script gibberish
