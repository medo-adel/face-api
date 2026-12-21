# shared_routes.py — the shared AI endpoints added on top of the face API:
# face detect/enroll/identify, speech recognition, text-to-speech,
# Arabic text normalization, WER evaluation, and a combined identity check.
# Everything runs locally with free/open models — no paid APIs.
import base64
import os

from flask import Blueprint, Response, current_app, jsonify, request

from face_verify.services import face_store_service as store
from face_verify.services.arabic_text_service import (
    normalize_arabic,
    phrase_similarity,
    word_error_rate,
)
from face_verify.services.fast_face_service import (
    describe_faces,
    get_normalized_embedding,
)
from face_verify.services.liveness_service import check_liveness
from face_verify.services.speech_service import (
    SpeechUnavailable,
    speech_capabilities,
    synthesize_speech,
    transcribe_audio,
)
from face_verify.utils.image_utils import (
    remove_temp_file,
    save_temp_file,
    validate_audio_file,
    validate_image_file,
)

shared_bp = Blueprint("shared", __name__)


def _cfg():
    return current_app.config


def _db_path():
    return _cfg().get("FACE_DB_PATH") or None


def _validated_image(field):
    """Return (file, error_response) for a required image form field."""
    cfg = _cfg()
    file = request.files.get(field)
    if file is None:
        return None, (jsonify({"error": f"{field} is required"}), 400)
    err = validate_image_file(file, cfg["ALLOWED_EXTENSIONS"], cfg["MAX_IMAGE_SIZE_BYTES"])
    if err:
        return None, (jsonify({"error": err}), 400)
    return file, None


def _float_field(name, default=None):
    raw = (request.form.get(name) or "").strip()
    if not raw:
        return default, None
    try:
        return float(raw), None
    except ValueError:
        return None, (jsonify({"error": f"{name} must be a number"}), 400)


def _no_face(exc):
    return "Face could not be detected" in str(exc)


# --- Capabilities ---

@shared_bp.route("/capabilities", methods=["GET"])
def capabilities():
    """List the shared endpoints and which speech backends are ready.
    ---
    tags: [Shared]
    responses:
      200: {description: Endpoint catalogue and backend readiness}
    """
    return jsonify({
        "endpoints": [
            "POST /api/v1/verify",
            "POST /api/v1/verify-secure",
            "POST /api/v1/liveness",
            "POST /api/v1/liveness/challenge",
            "POST /api/v1/liveness/verify-active",
            "POST /api/v1/faces/detect",
            "POST /api/v1/faces/enroll",
            "GET /api/v1/faces/persons",
            "DELETE /api/v1/faces/persons/<person_id>",
            "POST /api/v1/faces/identify",
            "POST /api/v1/speech/transcribe",
            "POST /api/v1/speech/synthesize",
            "POST /api/v1/text/normalize",
            "POST /api/v1/evaluation/wer",
            "POST /api/v1/identity/check",
        ],
        "speech": speech_capabilities(),
        "face_store": {
            "backend": "sqlite-embeddings",
            # On Vercel the DB lives in ephemeral /tmp (warm instance only).
            "persistent": not bool(os.environ.get("VERCEL")),
        },
    }), 200


# --- Faces: detect / enroll / identify ---

@shared_bp.route("/faces/detect", methods=["POST"])
def faces_detect():
    """Detect faces in one image (bbox, landmarks, quality warnings).
    ---
    tags: [Faces]
    consumes: [multipart/form-data]
    parameters:
      - {name: image, in: formData, type: file, required: true}
    responses:
      200: {description: Detected faces}
      400: {description: Missing or invalid image}
    """
    file, err = _validated_image("image")
    if err:
        return err
    path = None
    try:
        path = save_temp_file(file)
        return jsonify(describe_faces(path)), 200
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        current_app.logger.exception("faces/detect failed")
        return jsonify({"error": "Face detection failed", "detail": str(exc)}), 500
    finally:
        remove_temp_file(path)


@shared_bp.route("/faces/enroll", methods=["POST"])
def faces_enroll():
    """Enroll a person from one or more face images (embeddings only are stored).
    ---
    tags: [Faces]
    consumes: [multipart/form-data]
    parameters:
      - {name: person_id, in: formData, type: string, required: true}
      - {name: name, in: formData, type: string, required: false}
      - {name: images, in: formData, type: file, required: true, description: "One or more images (repeat the field)"}
      - {name: replace, in: formData, type: boolean, required: false, description: "Replace existing samples instead of adding"}
    responses:
      200: {description: Enrolled}
      400: {description: Missing person_id or images}
      422: {description: No face detected in an image}
    """
    person_id = (request.form.get("person_id") or "").strip()
    if not person_id:
        return jsonify({"error": "person_id is required"}), 400
    files = [f for f in request.files.getlist("images") if f and f.filename]
    single = request.files.get("image")
    if single is not None and single.filename:
        files.append(single)
    if not files:
        return jsonify({"error": "at least one image is required (field: images)"}), 400
    cfg = _cfg()
    for file in files:
        err = validate_image_file(file, cfg["ALLOWED_EXTENSIONS"], cfg["MAX_IMAGE_SIZE_BYTES"])
        if err:
            return jsonify({"error": err}), 400
    paths = []
    try:
        embeddings = []
        for file in files:
            path = save_temp_file(file)
            paths.append(path)
            embeddings.append(get_normalized_embedding(path))
        result = store.enroll_person(
            person_id,
            embeddings,
            name=(request.form.get("name") or "").strip() or None,
            replace=(request.form.get("replace") or "").lower() in {"1", "true", "yes"},
            path=_db_path(),
        )
        return jsonify(result), 200
    except ValueError as exc:
        if _no_face(exc):
            return jsonify({"error": "No face detected in one of the images", "detail": str(exc)}), 422
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        current_app.logger.exception("faces/enroll failed")
        return jsonify({"error": "Enrollment failed", "detail": str(exc)}), 500
    finally:
        for path in paths:
            remove_temp_file(path)


@shared_bp.route("/faces/persons", methods=["GET"])
def faces_persons():
    """List enrolled persons (ids, names, sample counts — no embeddings).
    ---
    tags: [Faces]
    responses:
      200: {description: Enrolled persons}
    """
    try:
        return jsonify({"persons": store.list_persons(path=_db_path())}), 200
    except Exception as exc:
        current_app.logger.exception("faces/persons failed")
        return jsonify({"error": "Face store unavailable", "detail": str(exc)}), 503


@shared_bp.route("/faces/persons/<person_id>", methods=["DELETE"])
def faces_delete_person(person_id):
    """Delete an enrolled person and all their face samples.
    ---
    tags: [Faces]
    parameters:
      - {name: person_id, in: path, type: string, required: true}
    responses:
      200: {description: Deleted}
      404: {description: Person not found}
    """
    try:
        deleted = store.delete_person(person_id, path=_db_path())
    except Exception as exc:
        current_app.logger.exception("faces/delete failed")
        return jsonify({"error": "Face store unavailable", "detail": str(exc)}), 503
    if deleted:
        return jsonify({"person_id": person_id, "deleted": True}), 200
    return jsonify({"error": "person not found"}), 404


@shared_bp.route("/faces/identify", methods=["POST"])
def faces_identify():
    """Identify a face against the enrolled persons (1:N recognition).
    ---
    tags: [Faces]
    consumes: [multipart/form-data]
    parameters:
      - {name: image, in: formData, type: file, required: true}
      - {name: top_k, in: formData, type: integer, required: false}
      - {name: threshold, in: formData, type: number, required: false}
    responses:
      200: {description: Ranked matches; recognized=false means unknown person}
      400: {description: Missing or invalid image}
      422: {description: No face detected}
    """
    file, err = _validated_image("image")
    if err:
        return err
    threshold, err = _float_field("threshold", float(_cfg().get("FAST_COSINE_THRESHOLD", 0.363)))
    if err:
        return err
    try:
        top_k = int(request.form.get("top_k") or 5)
    except ValueError:
        return jsonify({"error": "top_k must be an integer"}), 400
    path = None
    try:
        path = save_temp_file(file)
        embedding = get_normalized_embedding(path)
        result = store.identify(embedding, top_k=top_k, threshold=threshold, path=_db_path())
        return jsonify(result), 200
    except ValueError as exc:
        if _no_face(exc):
            return jsonify({"error": "No face detected in the image", "detail": str(exc)}), 422
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        current_app.logger.exception("faces/identify failed")
        return jsonify({"error": "Identification failed", "detail": str(exc)}), 500
    finally:
        remove_temp_file(path)


# --- Speech: transcribe / synthesize ---

@shared_bp.route("/speech/transcribe", methods=["POST"])
def speech_transcribe():
    """Transcribe an audio file to text (local faster-whisper, VAD on).
    ---
    tags: [Speech]
    consumes: [multipart/form-data]
    parameters:
      - {name: audio, in: formData, type: file, required: true}
      - {name: language, in: formData, type: string, required: false, description: "e.g. ar or en; omit to auto-detect"}
      - {name: word_timestamps, in: formData, type: boolean, required: false}
    responses:
      200: {description: Transcript with segments}
      400: {description: Missing or invalid audio}
      503: {description: Speech dependency not installed}
    """
    cfg = _cfg()
    file = request.files.get("audio")
    if file is None:
        return jsonify({"error": "audio is required"}), 400
    err = validate_audio_file(file, cfg.get("MAX_AUDIO_SIZE_BYTES", 25 * 1024 * 1024))
    if err:
        return jsonify({"error": err}), 400
    path = None
    try:
        path = save_temp_file(file)
        result = transcribe_audio(
            path,
            language=(request.form.get("language") or "").strip() or None,
            word_timestamps=(request.form.get("word_timestamps") or "").lower() in {"1", "true", "yes"},
        )
        return jsonify(result), 200
    except SpeechUnavailable as exc:
        return jsonify({"error": str(exc)}), 503
    except Exception as exc:
        current_app.logger.exception("speech/transcribe failed")
        return jsonify({"error": "Transcription failed", "detail": str(exc)}), 500
    finally:
        remove_temp_file(path)


@shared_bp.route("/speech/synthesize", methods=["POST"])
def speech_synthesize():
    """Synthesize speech from text. Returns WAV audio, or JSON+base64 if asked.
    ---
    tags: [Speech]
    consumes: [application/json]
    parameters:
      - name: body
        in: body
        required: true
        schema:
          type: object
          properties:
            text: {type: string, example: "عندي ٥ دقائق"}
            language: {type: string, example: ar}
            voice: {type: string}
            backend: {type: string, enum: [piper, espeak]}
            speed: {type: number, example: 1.0}
            response_format: {type: string, enum: [wav, json]}
    responses:
      200: {description: WAV audio (or JSON with audio_base64)}
      400: {description: Missing text or bad options}
      503: {description: TTS backend/voice not installed}
    """
    payload = request.get_json(silent=True) or {}
    # Also accept form fields, for simple curl -F usage.
    text = payload.get("text") or request.form.get("text") or ""
    try:
        audio, meta = synthesize_speech(
            text,
            language=payload.get("language") or request.form.get("language") or "ar",
            voice=payload.get("voice") or request.form.get("voice") or None,
            backend=payload.get("backend") or request.form.get("backend") or None,
            speed=float(payload.get("speed") or request.form.get("speed") or 1.0),
            normalize=payload.get("normalize", True) is not False,
        )
    except SpeechUnavailable as exc:
        return jsonify({"error": str(exc)}), 503
    except (ValueError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        current_app.logger.exception("speech/synthesize failed")
        return jsonify({"error": "Synthesis failed", "detail": str(exc)}), 500
    response_format = (
        payload.get("response_format") or request.form.get("response_format") or "wav"
    ).lower()
    if response_format == "json":
        return jsonify({**meta, "audio_base64": base64.b64encode(audio).decode()}), 200
    audio_format = meta.get("format", "wav")
    response = Response(audio, mimetype=f"audio/{audio_format}")
    response.headers["Content-Disposition"] = (
        f'attachment; filename="speech.{audio_format}"'
    )
    response.headers["X-TTS-Backend"] = meta["backend"]
    return response


# --- Text: normalize / WER ---

@shared_bp.route("/text/normalize", methods=["POST"])
def text_normalize():
    """Normalize Arabic text for WER scoring or for TTS spoken form.
    ---
    tags: [Text]
    consumes: [application/json]
    parameters:
      - name: body
        in: body
        required: true
        schema:
          type: object
          properties:
            text: {type: string, example: "كَتَبَ الطالبُ ٥ دروس"}
            purpose: {type: string, enum: [wer, tts, general]}
    responses:
      200: {description: Normalized text}
      400: {description: Missing text or bad purpose}
    """
    payload = request.get_json(silent=True) or {}
    text = payload.get("text")
    if text is None:
        return jsonify({"error": "text is required"}), 400
    purpose = payload.get("purpose", "wer")
    try:
        normalized = normalize_arabic(
            text,
            purpose,
            remove_tashkeel=payload.get("remove_tashkeel", purpose != "tts"),
            loose=bool(payload.get("loose", False)),
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify({"text": text, "normalized": normalized, "purpose": purpose}), 200


@shared_bp.route("/evaluation/wer", methods=["POST"])
def evaluation_wer():
    """Word Error Rate with Arabic-safe normalization (tashkeel removed, not spaced).
    ---
    tags: [Text]
    consumes: [application/json]
    parameters:
      - name: body
        in: body
        required: true
        schema:
          type: object
          properties:
            reference: {type: string, example: "كَتَبَ"}
            hypothesis: {type: string, example: "كتب"}
            normalize: {type: boolean, example: true}
    responses:
      200: {description: WER with substitution/deletion/insertion counts}
      400: {description: Missing reference or hypothesis}
    """
    payload = request.get_json(silent=True) or {}
    if payload.get("reference") is None or payload.get("hypothesis") is None:
        return jsonify({"error": "reference and hypothesis are required"}), 400
    try:
        result = word_error_rate(
            payload["reference"],
            payload["hypothesis"],
            normalize=payload.get("normalize", True) is not False,
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(result), 200


# --- Combined identity check ---

@shared_bp.route("/identity/check", methods=["POST"])
def identity_check():
    """One-shot identity check: liveness first, then recognition, then voice phrase.

    Send a live selfie (image). Optionally pin an expected person_id, and/or
    an audio recording of expected_phrase for a spoken-phrase check. A spoof
    is refused with 403 before any matching happens.
    ---
    tags: [Identity]
    consumes: [multipart/form-data]
    parameters:
      - {name: image, in: formData, type: file, required: true}
      - {name: person_id, in: formData, type: string, required: false}
      - {name: audio, in: formData, type: file, required: false}
      - {name: expected_phrase, in: formData, type: string, required: false}
      - {name: language, in: formData, type: string, required: false}
    responses:
      200: {description: Identity result with per-layer details}
      400: {description: Missing or invalid input}
      403: {description: Spoof detected — refused before matching}
      422: {description: No face detected}
    """
    cfg = _cfg()
    file, err = _validated_image("image")
    if err:
        return err
    audio_file = request.files.get("audio")
    expected_phrase = (request.form.get("expected_phrase") or "").strip()
    if audio_file is not None and audio_file.filename:
        err = validate_audio_file(audio_file, cfg.get("MAX_AUDIO_SIZE_BYTES", 25 * 1024 * 1024))
        if err:
            return jsonify({"error": err}), 400
    else:
        audio_file = None
    expected_person = (request.form.get("person_id") or "").strip() or None
    image_path = audio_path = None
    try:
        image_path = save_temp_file(file)
        liveness = check_liveness(
            image_path, threshold=float(cfg.get("LIVENESS_THRESHOLD", 0.90))
        )
        if not liveness["is_live"]:
            return jsonify({
                "verified": False, "reason": "spoof_detected", "liveness": liveness,
            }), 403
        embedding = get_normalized_embedding(image_path)
        identity = store.identify(
            embedding,
            top_k=5,
            threshold=float(cfg.get("FAST_COSINE_THRESHOLD", 0.363)),
            path=_db_path(),
        )
        person_ok = identity["recognized"] and (
            expected_person is None or identity["person_id"] == expected_person
        )
        voice = None
        voice_ok = True
        if audio_file is not None:
            audio_path = save_temp_file(audio_file)
            transcript = transcribe_audio(
                audio_path,
                language=(request.form.get("language") or "").strip() or None,
            )
            voice = {"transcript": transcript["text"], "language": transcript["language"]}
            if expected_phrase:
                similarity = phrase_similarity(expected_phrase, transcript["text"])
                voice["expected_phrase"] = expected_phrase
                voice["phrase_similarity"] = similarity
                voice_ok = similarity >= 0.8
        return jsonify({
            "verified": bool(person_ok and voice_ok),
            "liveness": liveness,
            "identity": identity,
            "expected_person_id": expected_person,
            "voice": voice,
        }), 200
    except SpeechUnavailable as exc:
        return jsonify({"error": str(exc)}), 503
    except ValueError as exc:
        if _no_face(exc):
            return jsonify({"error": "No face detected in the image", "detail": str(exc)}), 422
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        current_app.logger.exception("identity/check failed")
        return jsonify({"error": "Identity check failed", "detail": str(exc)}), 500
    finally:
        remove_temp_file(image_path)
        remove_temp_file(audio_path)
