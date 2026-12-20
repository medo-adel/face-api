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
import io
import os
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


def transcribe_audio(audio_path: str, *, language: str | None = None,
                     word_timestamps: bool = False, beam_size: int = 5) -> dict:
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
    chosen = (backend or os.environ.get("TTS_BACKEND", "piper")).lower()
    if chosen == "piper":
        audio = _synthesize_piper(spoken_text, voice, speed)
    elif chosen == "espeak":
        audio = _synthesize_espeak(spoken_text, language, speed)
    else:
        raise ValueError("backend must be one of: piper, espeak")
    return audio, {
        "backend": chosen,
        "voice": voice or os.environ.get("PIPER_VOICE", "ar_JO-kareem-medium"),
        "language": language,
        "spoken_text": spoken_text,
        "format": "wav",
    }


def speech_capabilities() -> dict:
    """What is installed/configured, without loading heavy models."""
    import importlib.util

    piper_path = _piper_voice_path(None)
    return {
        "speech_recognition": {
            "engine": "faster-whisper",
            "installed": importlib.util.find_spec("faster_whisper") is not None,
            "model": os.environ.get("WHISPER_MODEL", "small"),
            "device": os.environ.get("WHISPER_DEVICE", "cpu"),
        },
        "text_to_speech": {
            "backend": os.environ.get("TTS_BACKEND", "piper"),
            "piper_installed": importlib.util.find_spec("piper") is not None,
            "piper_voice_path": piper_path,
            "piper_voice_ready": os.path.exists(piper_path),
            "espeak_ready": bool(shutil.which("espeak-ng") or shutil.which("espeak")),
        },
    }
