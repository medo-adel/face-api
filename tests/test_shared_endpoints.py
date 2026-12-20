# Tests for the shared endpoints: Arabic text/WER, face store, and the new
# routes (with model services mocked, so no downloads are needed).
import io
import os
from unittest.mock import patch

import numpy as np
import pytest

from face_verify import create_app
from face_verify.services import face_store_service as store
from face_verify.services.arabic_text_service import (
    normalize_arabic,
    number_to_arabic_words,
    word_error_rate,
)


# --- Arabic normalization / WER ---

def test_diacritised_word_is_one_word_not_three():
    # The Speech AI From Scratch example: كَتَبَ must not become ك ت ب.
    assert normalize_arabic("كَتَبَ", "wer") == "كتب"
    result = word_error_rate("كَتَبَ", "كتب")
    assert result["wer"] == 0.0
    assert result["errors"] == 0


def test_wer_counts_substitution():
    result = word_error_rate("انا رايح المدرسة بكرة", "انا رايح الشغل بكرة")
    assert result["wer"] == 0.25
    assert result["substitutions"] == 1


def test_tts_normalization_verbalizes_numbers_first():
    spoken = normalize_arabic("عندي ٥ دقائق و50%", "tts", remove_tashkeel=False)
    assert "خمسة" in spoken
    assert "خمسون بالمائة" in spoken
    assert "5" not in spoken and "٥" not in spoken


def test_number_words():
    assert number_to_arabic_words(5) == "خمسة"
    assert number_to_arabic_words(21) == "واحد وعشرون"
    assert number_to_arabic_words(2020) == "ألفان وعشرون"


# --- Face store / identification ---

def _unit(vector):
    vector = np.asarray(vector, dtype=np.float32)
    return vector / np.linalg.norm(vector)


def test_enroll_identify_delete(tmp_path):
    db = str(tmp_path / "faces.db")
    rng = np.random.default_rng(0)
    alice = _unit(rng.standard_normal(128))
    bob = _unit(rng.standard_normal(128))
    store.enroll_person("alice", [alice], name="Alice", path=db)
    store.enroll_person("bob", [bob], path=db)

    result = store.identify(alice, path=db)
    assert result["recognized"] is True
    assert result["person_id"] == "alice"
    assert result["matches"][0]["cosine_score"] > 0.99

    stranger = _unit(rng.standard_normal(128))
    assert store.identify(stranger, path=db)["recognized"] is False

    assert store.delete_person("alice", path=db) is True
    assert [p["person_id"] for p in store.list_persons(path=db)] == ["bob"]


# --- Routes ---

@pytest.fixture()
def client(tmp_path):
    os.environ["FACE_DB_PATH"] = str(tmp_path / "faces.db")

    class TestConfig:
        FACE_ENGINE = "opencv"
        FAST_COSINE_THRESHOLD = 0.363
        LIVENESS_THRESHOLD = 0.90
        CHALLENGE_TTL_SECONDS = 60
        CORS_ORIGINS = "*"
        FACE_MODEL = "ArcFace"
        DETECTOR_BACKEND = "retinaface"
        DISTANCE_METRIC = "cosine"
        WARMUP_MODEL = False
        MAX_IMAGE_SIZE_MB = 5
        MAX_IMAGE_SIZE_BYTES = 5 * 1024 * 1024
        MAX_AUDIO_SIZE_BYTES = 25 * 1024 * 1024
        ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
        MAX_CONTENT_LENGTH = 32 * 1024 * 1024
        API_KEY = ""
        FACE_DB_PATH = str(tmp_path / "faces.db")
        DEBUG = False
        PORT = 5000
        HOST = "127.0.0.1"

    app = create_app(TestConfig)
    app.config["TESTING"] = True
    return app.test_client()


def _png_bytes():
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), color=(200, 180, 160)).save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


def test_capabilities(client):
    response = client.get("/api/v1/capabilities")
    assert response.status_code == 200
    assert any("speech/transcribe" in e for e in response.get_json()["endpoints"])


def test_text_normalize_and_wer_routes(client):
    response = client.post("/api/v1/text/normalize", json={"text": "كَتَبَ", "purpose": "wer"})
    assert response.get_json()["normalized"] == "كتب"

    response = client.post(
        "/api/v1/evaluation/wer",
        json={"reference": "كَتَبَ الطالب", "hypothesis": "كتب الطالب"},
    )
    assert response.get_json()["wer"] == 0.0


def test_enroll_and_identify_routes(client):
    embedding = _unit(np.random.default_rng(1).standard_normal(128))
    with patch(
        "face_verify.routes.shared_routes.get_normalized_embedding",
        return_value=embedding,
    ):
        response = client.post(
            "/api/v1/faces/enroll",
            data={"person_id": "p1", "name": "Person One",
                  "images": (_png_bytes(), "face.png")},
            content_type="multipart/form-data",
        )
        assert response.status_code == 200
        assert response.get_json()["samples"] == 1

        response = client.post(
            "/api/v1/faces/identify",
            data={"image": (_png_bytes(), "face.png")},
            content_type="multipart/form-data",
        )
        body = response.get_json()
        assert body["recognized"] is True
        assert body["person_id"] == "p1"

    response = client.get("/api/v1/faces/persons")
    assert response.get_json()["persons"][0]["person_id"] == "p1"

    response = client.delete("/api/v1/faces/persons/p1")
    assert response.get_json()["deleted"] is True


def test_transcribe_route(client):
    fake = {"text": "اهلا بيك", "language": "ar", "segments": []}
    with patch("face_verify.routes.shared_routes.transcribe_audio", return_value=fake):
        response = client.post(
            "/api/v1/speech/transcribe",
            data={"audio": (io.BytesIO(b"fake-audio"), "voice.wav"), "language": "ar"},
            content_type="multipart/form-data",
        )
    assert response.status_code == 200
    assert response.get_json()["text"] == "اهلا بيك"


def test_synthesize_route_json(client):
    with patch(
        "face_verify.routes.shared_routes.synthesize_speech",
        return_value=(b"RIFFfake", {"backend": "piper", "spoken_text": "اهلا", "format": "wav"}),
    ):
        response = client.post(
            "/api/v1/speech/synthesize",
            json={"text": "اهلا", "response_format": "json"},
        )
    assert response.status_code == 200
    assert response.get_json()["audio_base64"]


def test_identity_check_refuses_spoof_before_matching(client):
    with patch(
        "face_verify.routes.shared_routes.check_liveness",
        return_value={"is_live": False, "live_score": 0.01},
    ), patch(
        "face_verify.routes.shared_routes.get_normalized_embedding"
    ) as embedding_mock:
        response = client.post(
            "/api/v1/identity/check",
            data={"image": (_png_bytes(), "selfie.png")},
            content_type="multipart/form-data",
        )
    assert response.status_code == 403
    assert response.get_json()["reason"] == "spoof_detected"
    embedding_mock.assert_not_called()


def test_db_path_uses_tmp_on_vercel(monkeypatch):
    monkeypatch.delenv("FACE_DB_PATH", raising=False)
    monkeypatch.setenv("VERCEL", "1")
    assert store.db_path() == "/tmp/faces.db"
    monkeypatch.setenv("FACE_DB_PATH", "/data/custom.db")
    assert store.db_path() == "/data/custom.db"
