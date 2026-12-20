# download_tts_voice.py — one-time download of a Piper TTS voice (ONNX + config).
# Usage:
#   python scripts/download_tts_voice.py                 # Arabic ar_JO-kareem-medium
#   python scripts/download_tts_voice.py en_US-amy-medium
# Voices land in models/piper/.  Each Piper voice has its own licence —
# read its MODEL_CARD before commercial use.  Piper code itself is GPL-3.0.
import os
import subprocess
import sys

VOICE = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("PIPER_VOICE", "ar_JO-kareem-medium")
BASE = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "models", "piper"))
os.makedirs(BASE, exist_ok=True)

target = os.path.join(BASE, f"{VOICE}.onnx")
if os.path.exists(target) and os.path.getsize(target) > 1_000_000:
    print(f"OK exists: {target} ({os.path.getsize(target)} bytes)")
else:
    print(f"Downloading Piper voice {VOICE} into {BASE} ...")
    subprocess.run(
        [sys.executable, "-m", "piper.download_voices", "--data-dir", BASE, VOICE],
        check=True,
    )
    print(f"Saved {target}: {os.path.getsize(target)} bytes")
print("Done. Set PIPER_VOICE=" + VOICE + " if it is not the default.")
