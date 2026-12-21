# speech_service.py — free, local speech recognition + text-to-speech.
#
# STT: faster-whisper (MIT code + MIT Whisper weights), loaded lazily on the
# first request so the face endpoints stay light.  Two settings matter and
# are on by default here: vad_filter=True (silence never reaches the decoder,
# so Whisper cannot hallucinate text into it) and
# condition_on_previous_text=False (prevents the repetition loop on long
# audio).  Model size/device come from the environment.
#
# TTS: pluggable backends, all local and free:
#   - "piper"  (default): Piper neural voices (ONNX, CPU).  Voice file from
#     PIPER_VOICE_PATH, or models/piper/<PIPER_VOICE>.onnx.  Download one with
#     scripts/download_tts_voice.py.  NOTE: Piper's code is GPL-3.0 and each
#     voice has its own licence — check the voice's MODEL_CARD before
#     commercial use (the Arabic ar_JO-kareem voice's dataset licence is not
#     clearly stated upstream).
#   - "espeak": espeak-ng system binary, if installed.  Robotic, but works
#     offline for Arabic/English with zero downloads.
# Arabic text is normalized to its spoken form first (numbers -> words)
# unless the caller disables it.
import asyncio
import io
import json
import mimetypes
import os
import urllib.error
import urllib.request
import uuid
import shutil
import subprocess
import threading
import wave

from face_verify.services.arabic_text_service import normalize_arabic

_MODELS_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "models"))


class SpeechUnavailable(RuntimeError):
    """Raised when an optional speech dependency/model is not installed."""


# --- Speech recognition (faster-whisper) ---

_whisper_lock = threading.Lock()
_whisper_model = None
_whisper_key = None


def _load_whisper():
    global _whisper_model, _whisper_key
    model_name = os.environ.get("WHISPER_MODEL", "small")
    device = os.environ.get("WHISPER_DEVICE", "cpu")
    compute_type = os.environ.get(
        "WHISPER_COMPUTE_TYPE", "int8" if device == "cpu" else "float16"
    )
    key = (model_name, device, compute_type)
    if _whisper_model is not None and _whisper_key == key:
        return _whisper_model, model_name
    with _whisper_lock:
        if _whisper_model is not None and _whisper_key == key:
            return _whisper_model, model_name
        # The Xet download path times out on some networks; plain HTTPS is
        # slower but reliable.  Must be set before huggingface_hub imports.
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise SpeechUnavailable(
                "faster-whisper is not installed. Run: pip install -r requirements-speech.txt"
            ) from exc
        download_root = os.environ.get(
            "WHISPER_DOWNLOAD_ROOT", os.path.join(_MODELS_DIR, "whisper")
        )
        _whisper_model = WhisperModel(
            model_name, device=device, compute_type=compute_type,
            download_root=download_root,
        )
        _whisper_key = key
    return _whisper_model, model_name


def _stt_backend() -> str:
    chosen = os.environ.get("STT_BACKEND", "auto").lower()
    if chosen == "auto":
        return "groq" if os.environ.get("GROQ_API_KEY") else "local"
    return chosen


def _transcribe_groq(audio_path: str, *, language: str | None,
                     word_timestamps: bool) -> dict:
    """Groq-hosted Whisper (free tier, no card). Audio leaves the server."""
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise SpeechUnavailable(
            "GROQ_API_KEY is not set. Create a free key at console.groq.com "
            "and set it in the environment (on Vercel: Project Settings > "
            "Environment Variables), or use STT_BACKEND=local."
        )
    model_name = os.environ.get("GROQ_WHISPER_MODEL", "whisper-large-v3")
    boundary = uuid.uuid4().hex
    fields = [("model", model_name), ("response_format", "verbose_json"),
              ("timestamp_granularities[]", "segment")]
    if word_timestamps:
        fields.append(("timestamp_granularities[]", "word"))
    if language:
        fields.append(("language", language))
    body = io.BytesIO()
    for name, value in fields:
        body.write(f"--{boundary}\r\nContent-Disposition: form-data; "
                   f'name="{name}"\r\n\r\n{value}\r\n'.encode())
    filename = os.path.basename(audio_path) or "audio.wav"
    content_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    with open(audio_path, "rb") as fh:
        audio_bytes = fh.read()
    body.write(f"--{boundary}\r\nContent-Disposition: form-data; "
               f'name="file"; filename="{filename}"\r\n'
               f"Content-Type: {content_type}\r\n\r\n".encode())
    body.write(audio_bytes)
    body.write(f"\r\n--{boundary}--\r\n".encode())
    request = urllib.request.Request(
        "https://api.groq.com/openai/v1/audio/transcriptions",
        data=body.getvalue(), method="POST",
        headers={"Authorization": f"Bearer {api_key}",
                 # Groq's edge rejects the default Python-urllib agent (403/1010).
                 "User-Agent": "face-api/2.0 (+https://github.com/medo-adel/face-api)",
                 "Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            payload = json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:300]
        raise SpeechUnavailable(f"Groq transcription failed ({exc.code}): {detail}") from exc
    except urllib.error.URLError as exc:
        raise SpeechUnavailable(f"Groq transcription unreachable: {exc.reason}") from exc
    segments = []
    for segment in payload.get("segments") or []:
        segments.append({
            "start": round(float(segment.get("start", 0)), 3),
            "end": round(float(segment.get("end", 0)), 3),
            "text": (segment.get("text") or "").strip(),
        })
    result = {
        "text": (payload.get("text") or "").strip(),
        "language": payload.get("language") or language,
        "language_probability": None,
        "duration_seconds": round(float(payload.get("duration") or 0), 3),
        "segments": segments,
        "model": model_name,
        "engine": "groq",
    }
    if word_timestamps and payload.get("words"):
        result["words"] = [
            {"word": (w.get("word") or "").strip(),
             "start": round(float(w.get("start", 0)), 3),
             "end": round(float(w.get("end", 0)), 3)}
            for w in payload["words"]
        ]
    return result


def transcribe_audio(audio_path: str, *, language: str | None = None,
                     word_timestamps: bool = False, beam_size: int = 5) -> dict:
    backend = _stt_backend()
    if backend == "groq":
        return _transcribe_groq(audio_path, language=language,
                                word_timestamps=word_timestamps)
    if backend != "local":
        raise ValueError("STT_BACKEND must be one of: auto, groq, local")
    model, model_name = _load_whisper()
    segments_iter, info = model.transcribe(
        audio_path,
        language=language or None,
        beam_size=max(1, min(int(beam_size), 10)),
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
        condition_on_previous_text=False,
        word_timestamps=bool(word_timestamps),
    )
    segments = []
    for segment in segments_iter:
        item = {
            "start": round(float(segment.start), 3),
            "end": round(float(segment.end), 3),
            "text": segment.text.strip(),
        }
        if word_timestamps and segment.words:
            item["words"] = [
                {
                    "word": word.word.strip(),
                    "start": round(float(word.start), 3),
                    "end": round(float(word.end), 3),
                    "probability": round(float(word.probability), 4),
                }
                for word in segment.words
            ]
        segments.append(item)
    text = " ".join(s["text"] for s in segments).strip()
    return {
        "text": text,
        "language": info.language,
        "language_probability": round(float(info.language_probability), 4),
        "duration_seconds": round(float(info.duration), 3),
        "segments": segments,
        "model": f"whisper-{model_name}",
        "engine": "faster-whisper",
    }


# --- Text to speech (Piper / espeak-ng) ---

_piper_lock = threading.Lock()
_piper_voices: dict = {}


def _piper_voice_path(voice: str | None) -> str:
    explicit = os.environ.get("PIPER_VOICE_PATH")
    if explicit and not voice:
        return explicit
    name = voice or os.environ.get("PIPER_VOICE", "ar_JO-kareem-medium")
    if name.endswith(".onnx") or os.sep in name:
        return name
    return os.path.join(_MODELS_DIR, "piper", f"{name}.onnx")


def _synthesize_piper(text: str, voice: str | None, speed: float) -> bytes:
    path = _piper_voice_path(voice)
    if not os.path.exists(path):
        raise SpeechUnavailable(
            f"Piper voice not found: {path}. "
            "Run: python scripts/download_tts_voice.py"
        )
    try:
        from piper import PiperVoice, SynthesisConfig
    except ImportError as exc:
        raise SpeechUnavailable(
            "piper-tts is not installed. Run: pip install -r requirements-speech.txt"
        ) from exc
    with _piper_lock:
        if path not in _piper_voices:
            _piper_voices[path] = PiperVoice.load(path)
        piper_voice = _piper_voices[path]
    buffer = io.BytesIO()
    # Piper length_scale > 1 is slower; speed > 1 should be faster.
    syn_config = SynthesisConfig(length_scale=1.0 / speed) if speed != 1.0 else None
    with wave.open(buffer, "wb") as wav_file:
        if syn_config is not None:
            piper_voice.synthesize_wav(text, wav_file, syn_config=syn_config)
        else:
            piper_voice.synthesize_wav(text, wav_file)
    return buffer.getvalue()


def _synthesize_espeak(text: str, language: str, speed: float) -> bytes:
    binary = shutil.which("espeak-ng") or shutil.which("espeak")
    if not binary:
        raise SpeechUnavailable(
            "espeak-ng is not installed (apt install espeak-ng), "
            "or use TTS_BACKEND=piper"
        )
    voice = "ar" if (language or "").startswith("ar") else (language or "en")
    words_per_minute = str(int(175 * speed))
    result = subprocess.run(
        [binary, "-v", voice, "-s", words_per_minute, "--stdout", text],
        capture_output=True, timeout=120, check=False,
    )
    if result.returncode != 0 or not result.stdout:
        raise SpeechUnavailable(
            f"espeak-ng failed: {result.stderr.decode(errors='replace')[:300]}"
        )
    return result.stdout


def _synthesize_edge(text: str, voice: str | None, speed: float) -> bytes:
    """Microsoft Edge neural voices via edge-tts. Free, no key, but an
    unofficial endpoint: it can change or stop without notice."""
    try:
        import edge_tts
    except ImportError as exc:
        raise SpeechUnavailable(
            "edge-tts is not installed. Run: pip install edge-tts"
        ) from exc
    chosen_voice = voice or os.environ.get("EDGE_TTS_VOICE", "ar-EG-SalmaNeural")
    rate = f"{int(round((speed - 1.0) * 100)):+d}%"

    async def _collect() -> bytes:
        chunks = []
        communicate = edge_tts.Communicate(text, chosen_voice, rate=rate)
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio" and chunk.get("data"):
                chunks.append(chunk["data"])
        return b"".join(chunks)

    try:
        audio = asyncio.run(_collect())
    except Exception as exc:
        raise SpeechUnavailable(f"Edge TTS failed: {exc}") from exc
    if not audio:
        raise SpeechUnavailable("Edge TTS returned no audio")
    return audio


def _default_tts_backend() -> str:
    configured = os.environ.get("TTS_BACKEND")
    if configured:
        return configured.lower()
    # Serverless (Vercel) cannot carry Piper; Edge TTS is a network call.
    return "edge" if os.environ.get("VERCEL") else "piper"


def synthesize_speech(text: str, *, language: str = "ar", voice: str | None = None,
                      backend: str | None = None, speed: float = 1.0,
                      normalize: bool = True) -> tuple[bytes, dict]:
    """Return (wav_bytes, metadata). Arabic numbers are verbalized first."""
    text = (text or "").strip()
    if not text:
        raise ValueError("text is required")
    if len(text) > 5000:
        raise ValueError("text is too long (max 5000 characters)")
    speed = float(speed)
    if not 0.5 <= speed <= 2.0:
        raise ValueError("speed must be between 0.5 and 2.0")
    spoken_text = (
        normalize_arabic(text, "tts", remove_tashkeel=False) if normalize else text
    )
    chosen = (backend or _default_tts_backend()).lower()
    audio_format = "wav"
    chosen_voice = voice
    if chosen == "piper":
        audio = _synthesize_piper(spoken_text, voice, speed)
        chosen_voice = voice or os.environ.get("PIPER_VOICE", "ar_JO-kareem-medium")
    elif chosen == "espeak":
        audio = _synthesize_espeak(spoken_text, language, speed)
    elif chosen == "edge":
        audio = _synthesize_edge(spoken_text, voice, speed)
        audio_format = "mp3"
        chosen_voice = voice or os.environ.get("EDGE_TTS_VOICE", "ar-EG-SalmaNeural")
    else:
        raise ValueError("backend must be one of: piper, espeak, edge")
    return audio, {
        "backend": chosen,
        "voice": chosen_voice,
        "language": language,
        "spoken_text": spoken_text,
        "format": audio_format,
    }


def speech_capabilities() -> dict:
    """What is installed/configured, without loading heavy models."""
    import importlib.util

    piper_path = _piper_voice_path(None)
    stt_backend = _stt_backend()
    return {
        "speech_recognition": {
            "backend": stt_backend,
            "engine": "groq" if stt_backend == "groq" else "faster-whisper",
            "installed": (
                bool(os.environ.get("GROQ_API_KEY")) if stt_backend == "groq"
                else importlib.util.find_spec("faster_whisper") is not None
            ),
            "model": (
                os.environ.get("GROQ_WHISPER_MODEL", "whisper-large-v3")
                if stt_backend == "groq"
                else os.environ.get("WHISPER_MODEL", "small")
            ),
            "device": os.environ.get("WHISPER_DEVICE", "cpu"),
        },
        "text_to_speech": {
            "backend": _default_tts_backend(),
            "edge_installed": importlib.util.find_spec("edge_tts") is not None,
            "edge_voice": os.environ.get("EDGE_TTS_VOICE", "ar-EG-SalmaNeural"),
            "piper_installed": importlib.util.find_spec("piper") is not None,
            "piper_voice_path": piper_path,
            "piper_voice_ready": os.path.exists(piper_path),
            "espeak_ready": bool(shutil.which("espeak-ng") or shutil.which("espeak")),
        },
    }
