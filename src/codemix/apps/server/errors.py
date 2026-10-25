"""Machine-readable `ErrorEvent.code` values (see PROTOCOL.md)."""

from enum import StrEnum


class ErrorCode(StrEnum):
    BAD_MESSAGE = "bad_message"  # control frame is not valid JSON / not a known message
    UNKNOWN_CONFIG = "unknown_config"  # start.config is not listed by GET /v1/configs
    NO_AUDIO = "no_audio"  # end_of_utterance with no audio since the last one
    BAD_AUDIO = "bad_audio"  # odd byte count, so not 16-bit PCM
    UTTERANCE_TOO_LONG = "utterance_too_long"  # over the max length; audio was discarded
    PIPELINE_ERROR = "pipeline_error"  # building or running the pipeline raised


class ProtocolError(Exception):
    """A client mistake reported as an `ErrorEvent`; the socket stays open."""

    def __init__(self, code: ErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code
