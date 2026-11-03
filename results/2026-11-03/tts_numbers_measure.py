"""Render number lines through the Parler server with and without verbalization; Whisper round trip.

Usage: PYTHONPATH=src .venv/bin/python measure.py OUT_DIR
The server (an older checkout) applies its own spoken_form (transliterate + loanwords +
spell_remaining) but not verbalization, so 'before' sends the reply, 'after' sends
verbalize_numbers(reply): together the same as the new spoken_form with the flag off / on.
"""
import io, json, os, sys, time, urllib.request
import mlx_whisper, numpy as np, soundfile as sf, soxr
from codemix.audio.loudness import match_loudness
from codemix.components.asr.loop_guard import guard_loops
from codemix.components.tts.frontend import spoken_form
from codemix.domain.enums import Lang
from codemix.evals.metrics.wer import cer
from codemix.text.normalize import normalize
from codemix.text.verbalize import verbalize_numbers

SERVER = "http://127.0.0.1:8790/v1/speak"
WHISPER = "/Users/deeptanushkapaka/Downloads/codemix-voice-agent/models/whisper-large-v3-turbo"
DECODE = dict(temperature=0.0, compression_ratio_threshold=None, logprob_threshold=None,
              no_speech_threshold=None, condition_on_previous_text=False, verbose=None)
LINES = {
    "hi-en": [
        "Aapki ₹4,650 ki EMI 6 tarikh ko due thi, aaj 10 hai.",
        "Baki ₹2,500 ke liye 5 tarikh note kar li, tab tak koi reminder call nahi aayegi.",
        "₹6,400 ka 2 percent, yaani ₹128.",
        "Agar 18th tak payment ho gayi toh no late charge.",
        "Main 18th ko ek reminder call schedule kar rahi hoon.",
        "Aaj UPI se karenge toh 2 ghante mein reflect ho jaayega.",
        "Aur yeh 12 mahine mein ek baar hi milta hai.",
        "Aap chahein toh abhi ₹9,000 EMI pay kar dein, aur bounce charge ka dispute chalne dein.",
        "Calls sirf 8 baje subah se 7 baje shaam ke beech hote hain.",
        "Floating rate loan par koi foreclosure charge nahi, fixed rate par 2% of outstanding principal.",
        "Loan band karne ke baad 7 working days mein NOC bhi mil jata hai.",
        "Aapki ₹3,300 ki EMI 4 tarikh se pending hai.",
    ],
    "te-en": [
        "Mee ₹4,800 EMI ippudu varaku raaledu andi.",
        "Late fee overdue EMI meeda 2% per month, and oka EMI ki maximum ₹500.",
        "17th lopu kattesthe late fee ledu andi, interest matram normal.",
        "Due date mundu EMI date 14 rojulu varaku extend cheyochu.",
        "2,000 ippudu app lo kattandi, 15th ki 3,000 ani note chesanu.",
        "Breakup cheptanu: gata nela auto-debit fail ayindi, anduke bounce charge 350.",
        "Kani idi 12 nelallo okka sari ne.",
        "25th ki nenu malli call chestanu andi, meeru cheppina time ki.",
        "Avunu andi, 4va roju nunchi fee undi.",
        "Nenu ippude request pettanu, hardship team 2 working days lo meeku call chestaru.",
        "Sare andi, 20 varaku meeku emi calls raavu andi, nenu note chesanu.",
        "Mee EMI 2nd ki due, three days grace tarvata late charge start avtundi.",
    ],
}


def speak(text: str, lang: str) -> tuple[np.ndarray, int, float]:
    body = json.dumps({"text": text, "emotion": "neutral", "lang": lang}).encode()
    req = urllib.request.Request(SERVER, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as r:
        audio, sr = sf.read(io.BytesIO(r.read()), dtype="float32")
    return (audio.mean(axis=1) if audio.ndim == 2 else audio), sr, time.perf_counter() - t0


def score_key(text: str, lang: Lang) -> str:
    """Digits (Whisper writes many numbers as digits) -> the same number words, then the
    scoring normalizer (lossy romanized key, so script differences do not count)."""
    return normalize(verbalize_numbers(text, lang), for_scoring=True)


def main() -> None:
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "rows.jsonl")
    done = {(r["lang"], r["i"], r["cond"]) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
    with open(path, "a", encoding="utf-8") as f:
        for lang_s, lines in LINES.items():
            lang = Lang(lang_s)
            for i, line in enumerate(lines):
                for cond in ("before", "after"):
                    if (lang_s, i, cond) in done:
                        continue
                    sent = line if cond == "before" else verbalize_numbers(line, lang)
                    audio, sr, secs = speak(sent, lang_s)
                    wav = os.path.join(out, f"{lang_s}_{i:02d}_{cond}.wav")
                    sf.write(wav, audio, sr, subtype="PCM_16")
                    a16 = soxr.resample(match_loudness(audio, sr), sr, 16000).astype(np.float32)
                    hyp_raw = mlx_whisper.transcribe(a16, path_or_hf_repo=WHISPER, language=lang_s[:2], **DECODE)["text"]
                    hyp_raw = guard_loops(str(hyp_raw).strip(), len(a16) / 16000)
                    spoken = spoken_form(line, lang, transliterate=True, loanwords=True, spell_remaining=True)
                    refs = {"latin": score_key(line, lang), "spoken": score_key(spoken, lang)}
                    hyp = score_key(hyp_raw, lang)
                    c = {k: cer([v], [hyp]) for k, v in refs.items()}
                    row = {"lang": lang_s, "i": i, "cond": cond, "line": line, "sent": sent,
                           "spoken_ref": spoken, "hyp_raw": hyp_raw, "cer_latin": round(c["latin"], 4),
                           "cer_spoken": round(c["spoken"], 4), "cer_best": round(min(c.values()), 4),
                           "synth_s": round(secs, 2), "audio_s": round(len(audio) / sr, 2), "wav": wav}
                    f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()
                    print(f"{lang_s} {i:2d} {cond:6s} cer {row['cer_best']:.2f} :: {hyp_raw[:80]}", flush=True)


if __name__ == "__main__":
    main()
