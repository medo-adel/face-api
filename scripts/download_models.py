# download_models.py — one-time download of YuNet + SFace ONNX files from OpenCV Zoo (Hugging Face mirror)
# Usage: python scripts/download_models.py
# Models are NOT bundled in the zip (37MB) — download once per machine, then reused for every request.
import os, urllib.request
BASE = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(BASE, exist_ok=True)
FILES = {
    "face_detection_yunet_2023mar.onnx": "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface_2021dec.onnx": "https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx",
}
MIN_SIZE = {"face_detection_yunet_2023mar.onnx": 100_000, "face_recognition_sface_2021dec.onnx": 10_000_000}
for name, url in FILES.items():
    path = os.path.join(BASE, name)
    if os.path.exists(path) and os.path.getsize(path) >= MIN_SIZE[name]:
        print(f"OK exists: {name} ({os.path.getsize(path)} bytes)")
        continue
    print(f"Downloading {name} ...")
    urllib.request.urlretrieve(url, path)
    size = os.path.getsize(path)
    print(f"Saved {name}: {size} bytes")
    assert size >= MIN_SIZE[name], f"{name} too small ({size}) — probably an HTML/LFS pointer, re-download with -L"
print("Done.")
