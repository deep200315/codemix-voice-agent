"""Deepgram, the cloud speech stages: Nova-3 ASR (`asr: {kind: deepgram}`) and Flux TTS
(`tts: {kind: deepgram}`). This package holds what both share: the authenticated HTTP client
(`client.py`) and the Flux TTS transports (`speak.py` REST, `speak_ws.py` WebSocket).

The API key comes from `CODEMIX_DEEPGRAM_API_KEY` or `DEEPGRAM_API_KEY` (env or `.env`) and
only ever travels in the `Authorization` header: never in a URL, config, log, trace or error.
"""
