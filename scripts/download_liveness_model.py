# download_liveness_model.py — one-time download of MiniFASNetV2-SE anti-spoof ONNX (facenox, Apache-2.0)
# Usage: python scripts/download_liveness_model.py
import os, urllib.request
BASE = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(BASE, exist_ok=True)
FILES = {
    "antispoof_minifasnetv2.onnx": "https://github.com/facenox/face-antispoof-onnx/releases/download/v1.0.0/best_model.onnx",
    "antispoof_minifasnetv2_quantized.onnx": "https://github.com/facenox/face-antispoof-onnx/releases/download/v1.0.0/best_model_quantized.onnx",
}
for name, url in FILES.items():
    path = os.path.join(BASE, name)
    if os.path.exists(path) and os.path.getsize(path) > 100_000:
        print(f"OK exists: {name} ({os.path.getsize(path)} bytes)")
        continue
    print(f"Downloading {name} ...")
    urllib.request.urlretrieve(url, path)
    print(f"Saved {name}: {os.path.getsize(path)} bytes")
print("Done.")
