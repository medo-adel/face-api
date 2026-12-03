# liveness_routes.py — endpoints الـ Anti-Spoofing الكامل: Passive + Active + Secure Verify
# الترتيب الصح في الأبلكيشن: 1) خد تحدي من /liveness/challenge 2) نفذ الحركة وابعت الـ frames لـ /liveness/verify-active
# 3) ابعت صورتين لـ /verify-secure مع الـ challenge_id — هيرفض أي spoof قبل المقارنة أصلاً
from flask import Blueprint, current_app, jsonify, request  # أساسيات Flask
from face_verify.services.liveness_service import DEFAULT_LIVE_THRESHOLD, check_liveness  # طبقة Passive
from face_verify.services.challenge_service import create_challenge, is_challenge_passed, verify_challenge  # طبقة Active
from face_verify.services.fast_face_service import verify_faces_fast  # المقارنة السريعة (SFace)
from face_verify.utils.image_utils import remove_temp_file, save_temp_file, validate_image_file  # التحقق والملفات المؤقتة


# Blueprint جديد — كل الـ endpoints دي تحت /api/v1
liveness_bp = Blueprint("liveness", __name__)  # اسم الـ Blueprint


# دالة مساعدة: خد صورة من الـ form وتحقق منها — ترجع (file, error_response)
def _get_validated_image(field: str, cfg):  # field: اسم الحقل في الـ form
    file = request.files.get(field)  # هات الملف
    if file is None:  # لو مش موجود
        return None, (jsonify({"error": f"{field} is required"}), 400)  # ارجع 400
    err = validate_image_file(file, cfg["ALLOWED_EXTENSIONS"], cfg["MAX_IMAGE_SIZE_BYTES"])  # تحقق من النوع والحجم
    if err:  # لو فيه مشكلة
        return None, (jsonify({"error": err}), 400)  # ارجع 400 برسالة المشكلة
    return file, None  # الملف صالح


# POST /api/v1/liveness — طبقة Passive بس: صورة واحدة، هل هي شخص حقيقي ولا spoof؟
@liveness_bp.route("/liveness", methods=["POST"])  # POST مع multipart/form-data
def liveness():  # دالة الـ endpoint
    """Check if a face image is a live person (passive anti-spoofing).
    ---
    tags:
      - Liveness
    consumes:
      - multipart/form-data
    parameters:
      - name: image
        in: formData
        type: file
        required: true
      - name: threshold
        in: formData
        type: number
        required: false
    responses:
      200:
        description: Liveness result (is_live + live_score)
      400:
        description: Missing or invalid image
      422:
        description: No face detected
    """
    cfg = current_app.config  # الإعدادات الحالية
    file, err_resp = _get_validated_image("image", cfg)  # هات الصورة وتحقق منها
    if err_resp:  # لو فيه خطأ
        return err_resp  # ارجعه
    threshold_raw = (request.form.get("threshold") or "").strip()  # حد مخصص اختياري
    threshold = None  # None تعني الافتراضي 0.90
    if threshold_raw:  # لو المستخدم بعت حد
        try:  # حوّله لرقم
            threshold = float(threshold_raw)  # تحويل
        except ValueError:  # لو مش رقم
            return jsonify({"error": "threshold must be a number"}), 400  # ارجع 400
        if not 0 < threshold < 1:  # لازم يكون بين 0 و 1
            return jsonify({"error": "threshold must be between 0 and 1"}), 400  # ارجع 400
    path = None  # مسار الملف المؤقت
    try:  # قارن داخل try
        path = save_temp_file(file)  # احفظ الصورة مؤقتاً
        result = check_liveness(path, threshold=threshold)  # شغّل الـ Passive
        return jsonify(result), 200  # ارجع النتيجة 200
    except ValueError as exc:  # خطأ "مفيش وش" أو ملف مش صالح
        if "Face could not be detected" in str(exc):  # تأكد أنه خطأ وش
            return jsonify({"error": "No face detected in the image", "detail": str(exc)}), 422  # ارجع 422
        return jsonify({"error": str(exc)}), 400  # أي ValueError تاني 400
    except Exception as exc:  # أي خطأ غير متوقع
        current_app.logger.exception("liveness failed")  # سجّله
        return jsonify({"error": "Liveness check failed", "detail": str(exc)}), 500  # ارجع 500
    finally:  # في كل الأحوال
        remove_temp_file(path)  # احذف الملف المؤقت


# POST /api/v1/liveness/challenge — أنشئ تحدي عشوائي جديد (خطوة Active الأولى)
@liveness_bp.route("/liveness/challenge", methods=["POST"])  # POST بدون body
def new_challenge():  # دالة الـ endpoint
    """Create a random one-time active liveness challenge.
    ---
    tags:
      - Liveness
    responses:
      200:
        description: New challenge (challenge_id + action + instructions)
    """
    return jsonify(create_challenge()), 200  # أنشئ تحدي وارجعه


# POST /api/v1/liveness/verify-active — تحقق من التحدي بـ frameين (خطوة Active الثانية)
@liveness_bp.route("/liveness/verify-active", methods=["POST"])  # POST مع multipart/form-data
def verify_active():  # دالة الـ endpoint
    """Verify an active liveness challenge with two frames (before/after the action).
    ---
    tags:
      - Liveness
    consumes:
      - multipart/form-data
    parameters:
      - name: challenge_id
        in: formData
        type: string
        required: true
      - name: frame_start
        in: formData
        type: file
        required: true
      - name: frame_end
        in: formData
        type: file
        required: true
    responses:
      200:
        description: Challenge verification result (passed + per-layer details)
      400:
        description: Invalid/expired/used challenge or missing frames
      422:
        description: No face detected in a frame
    """
    cfg = current_app.config  # الإعدادات الحالية
    challenge_id = (request.form.get("challenge_id") or "").strip()  # معرّف التحدي
    if not challenge_id:  # لو مش مبعوت
        return jsonify({"error": "challenge_id is required"}), 400  # ارجع 400
    file1, err_resp = _get_validated_image("frame_start", cfg)  # الـ frame الأول
    if err_resp:  # لو فيه خطأ
        return err_resp  # ارجعه
    file2, err_resp = _get_validated_image("frame_end", cfg)  # الـ frame الأخير
    if err_resp:  # لو فيه خطأ
        return err_resp  # ارجعه
    path1 = path2 = None  # مسارات الملفات المؤقتة
    try:  # تحقق داخل try
        path1 = save_temp_file(file1)  # احفظ الأول
        path2 = save_temp_file(file2)  # احفظ الثاني
        result = verify_challenge(challenge_id, path1, path2)  # تحقق من التحدي (حركة + نفس الشخص + Passive)
        return jsonify(result), 200  # ارجع النتيجة 200 — حتى لو passed=False (الفشل هنا نتيجة مش خطأ طلب)
    except ValueError as exc:  # خطأ تحدي غير صالح/منتهي/مستخدم، أو مفيش وش
        if "Face could not be detected" in str(exc):  # مفيش وش في frame
            return jsonify({"error": "No face detected in one of the frames", "detail": str(exc)}), 422  # ارجع 422
        return jsonify({"error": str(exc)}), 400  # أي ValueError تاني 400
    except Exception as exc:  # أي خطأ غير متوقع
        current_app.logger.exception("verify-active failed")  # سجّله
        return jsonify({"error": "Active verification failed", "detail": str(exc)}), 500  # ارجع 500
    finally:  # في كل الأحوال
        remove_temp_file(path1)  # احذف الأول
        remove_temp_file(path2)  # احذف الثاني


# POST /api/v1/verify-secure — المقارنة الآمنة: Passive أولاً، وبعدين Active لو اتبعت، وبعدين SFace
@liveness_bp.route("/verify-secure", methods=["POST"])  # POST مع multipart/form-data
def verify_secure():  # دالة الـ endpoint
    """Verify two face images only after anti-spoofing passes (passive + optional active challenge).
    ---
    tags:
      - Liveness
    consumes:
      - multipart/form-data
    parameters:
      - name: image1
        in: formData
        type: file
        required: true
      - name: image2
        in: formData
        type: file
        required: true
      - name: challenge_id
        in: formData
        type: string
        required: false
    responses:
      200:
        description: Secure verification result (match + liveness + active)
      400:
        description: Missing images or invalid challenge
      403:
        description: Spoof detected — verification refused before matching
      422:
        description: No face detected
    """
    cfg = current_app.config  # الإعدادات الحالية
    file1, err_resp = _get_validated_image("image1", cfg)  # الصورة المرجعية
    if err_resp:  # لو فيه خطأ
        return err_resp  # ارجعه
    file2, err_resp = _get_validated_image("image2", cfg)  # صورة الـ live selfie
    if err_resp:  # لو فيه خطأ
        return err_resp  # ارجعه
    challenge_id = (request.form.get("challenge_id") or "").strip() or None  # معرّف التحدي (اختياري)
    active = None  # نتيجة الـ Active — None لو متبعتش تحدي
    if challenge_id:  # لو المستخدم بعت تحدي
        if not is_challenge_passed(challenge_id):  # لازم يكون نجح ولسه صالح
            return jsonify({"error": "challenge_id is not a passed active challenge — complete /liveness/verify-active first"}), 400  # ارجع 400
        active = {"challenge_id": challenge_id, "passed": True}  # سجّل أن الـ Active عدّى
    path1 = path2 = None  # مسارات الملفات المؤقتة
    try:  # تحقق داخل try
        path1 = save_temp_file(file1)  # احفظ الأولى
        path2 = save_temp_file(file2)  # احفظ الثانية
        liveness = check_liveness(path2, threshold=float(cfg.get("LIVENESS_THRESHOLD", DEFAULT_LIVE_THRESHOLD)))  # طبقة Passive على الـ selfie أولاً
        if not liveness["is_live"]:  # لو spoof
            return jsonify({"verified": False, "is_same_person": False, "reason": "spoof_detected", "liveness": liveness, "active": active}), 403  # ارفض قبل المقارنة — 403 ومفيش match أصلاً
        result = verify_faces_fast(path1, path2, threshold=float(cfg.get("FAST_COSINE_THRESHOLD", 0.363)))  # الـ Passive عدّى — قارن بـ SFace
        result["verified"] = True  # علّم أن التحقق الآمن اكتمل
        result["liveness"] = liveness  # ضمّن نتيجة الـ Passive
        result["active"] = active  # ضمّن نتيجة الـ Active (أو None)
        return jsonify(result), 200  # ارجع النتيجة 200
    except ValueError as exc:  # مفيش وش أو threshold غلط
        if "Face could not be detected" in str(exc):  # مفيش وش
            return jsonify({"error": "No face detected in one of the images", "detail": str(exc)}), 422  # ارجع 422
        return jsonify({"error": str(exc)}), 400  # أي ValueError تاني 400
    except Exception as exc:  # أي خطأ غير متوقع
        current_app.logger.exception("verify-secure failed")  # سجّله
        return jsonify({"error": "Secure verification failed", "detail": str(exc)}), 500  # ارجع 500
    finally:  # في كل الأحوال
        remove_temp_file(path1)  # احذف الأولى
        remove_temp_file(path2)  # احذف الثانية
