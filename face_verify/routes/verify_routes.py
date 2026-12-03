# verify_routes.py — الـ endpoints الخاصة بالمقارنة: POST /api/v1/verify و GET /api/v1/models
from flask import Blueprint, current_app, jsonify, request  # Blueprint: تجميع الـ routes، jsonify: تحويل dict لـ JSON، request: بيانات الطلب
# ملحوظة: DeepFace مستوردة Lazy داخل list_models فقط — عشان التطبيق يشتغل ويتختبر بدون TensorFlow
from face_verify.services.face_service import verify_faces, warmup_model  # دالة المقارنة البطيئة (DeepFace) ودالة التسخين من طبقة الخدمة
from face_verify.services.fast_face_service import load_models as warmup_fast_models, verify_faces_fast  # المحرك السريع الافتراضي (YuNet + SFace)
from face_verify.utils.image_utils import remove_temp_file, save_temp_file, validate_image_file  # أدوات التحقق والحفظ المؤقت


# أنشئ Blueprint باسم verify — كل الـ routes هنا هتبدأ بـ /api/v1
verify_bp = Blueprint("verify", __name__)  # __name__ هو اسم الموديول الحالي


# دالة مساعدة: طلّع خطأ NO_FACE_DETECTED من رسالة DeepFace — رسالتها بتختلف حسب الإصدار فبنفحص الكلمة المفتاحية
def _is_no_face_error(message: str) -> bool:  # message: رسالة الخطأ من DeepFace
    text = (message or "").lower()  # حوّل الرسالة لحروف صغيرة عشان المقارنة متتأثرش بحالة الحروف
    return "face could not be detected" in text or "no face" in text  # True لو الرسالة بتقول مفيش وش


# POST /api/v1/verify — الـ endpoint الرئيسي: استقبل صورتين وقارنهم
@verify_bp.route("/verify", methods=["POST"])  # POST فقط — GET مش منطقي هنا لأننا بنرفع ملفات
def verify():  # دالة الـ endpoint — Flasgger بيقرأ الـ docstring اللي تحت كـ Swagger spec
    """Verify if two face images belong to the same person.
    ---
    tags:
      - Verification
    consumes:
      - multipart/form-data
    parameters:
      - name: image1
        in: formData
        type: file
        required: true
        description: First face image (jpg, jpeg, png, webp - max 5MB)
      - name: image2
        in: formData
        type: file
        required: true
        description: Second face image (jpg, jpeg, png, webp - max 5MB)
      - name: model_name
        in: formData
        type: string
        required: false
        default: ArcFace
        description: Face recognition model - ArcFace (default), Facenet512, VGG-Face, Facenet, OpenFace, DeepFace, DeepID, Dlib, SFace, GhostFaceNet
      - name: detector_backend
        in: formData
        type: string
        required: false
        default: retinaface
        description: Face detector - retinaface (default), mtcnn, opencv, ssd, dlib, mediapipe, yolov8, centerface
      - name: distance_metric
        in: formData
        type: string
        required: false
        default: cosine
        description: Distance metric - cosine (default), euclidean, euclidean_l2
      - name: threshold
        in: formData
        type: number
        required: false
        description: Custom decision threshold (optional). If omitted, DeepFace default for the model is used.
    responses:
      200:
        description: Comparison completed successfully
        schema:
          type: object
          properties:
            is_same_person:
              type: boolean
              example: true
            similarity_percentage:
              type: number
              example: 87.5
            distance:
              type: number
              example: 0.32
            threshold:
              type: number
              example: 0.68
            model:
              type: string
              example: ArcFace
            detector_backend:
              type: string
              example: retinaface
            distance_metric:
              type: string
              example: cosine
      400:
        description: Bad request - missing or invalid image
      413:
        description: File too large
      422:
        description: No face detected in one of the images
      500:
        description: Internal server error
    """
    cfg = current_app.config  # خد إعدادات التطبيق (الموديل الافتراضي، الحدود، الصيغ المسموحة)
    file1 = request.files.get("image1")  # الصورة الأولى من الـ form-data (None لو مش مبعوتة)
    file2 = request.files.get("image2")  # الصورة الثانية من الـ form-data
    if file1 is None or file2 is None:  # لو أي صورة ناقصة
        return jsonify({"error": "Both image1 and image2 are required"}), 400  # ارجع 400 مع رسالة واضحة
    err1 = validate_image_file(file1, cfg["ALLOWED_EXTENSIONS"], cfg["MAX_IMAGE_SIZE_BYTES"])  # تحقق من الصورة الأولى (نوع + حجم + صورة حقيقية)
    if err1:  # لو فيها مشكلة
        return jsonify({"error": err1}), 400  # ارجع 400 برسالة المشكلة
    err2 = validate_image_file(file2, cfg["ALLOWED_EXTENSIONS"], cfg["MAX_IMAGE_SIZE_BYTES"])  # تحقق من الصورة الثانية بنفس الطريقة
    if err2:  # لو فيها مشكلة
        return jsonify({"error": err2}), 400  # ارجع 400 برسالة المشكلة
    model_name = (request.form.get("model_name") or cfg["FACE_MODEL"]).strip()  # الموديل من الطلب أو الافتراضي من الإعدادات
    detector_backend = (request.form.get("detector_backend") or cfg["DETECTOR_BACKEND"]).strip()  # محرك الكشف من الطلب أو الافتراضي
    distance_metric = (request.form.get("distance_metric") or cfg["DISTANCE_METRIC"]).strip()  # مقياس المسافة من الطلب أو الافتراضي
    threshold_raw = (request.form.get("threshold") or "").strip()  # الـ threshold المخصص كنص (فاضي لو مش مبعوت)
    threshold = None  # القيمة النهائية — None تعني استخدم الافتراضي بتاع المحرك
    if threshold_raw:  # لو المستخدم بعت threshold
        try:  # جرّب تحويله لرقم
            threshold = float(threshold_raw)  # حوّل النص لرقم عشري
        except ValueError:  # لو مش رقم
            return jsonify({"error": "threshold must be a number"}), 400  # ارجع 400
        if threshold <= 0:  # الـ threshold لازم يكون موجب
            return jsonify({"error": "threshold must be greater than 0"}), 400  # ارجع 400
    engine = str(cfg.get("FACE_ENGINE", "opencv")).lower()  # محرك المقارنة من الإعدادات — opencv هو السريع الافتراضي
    path1 = path2 = None  # مسارات الملفات المؤقتة — None في البداية عشان الـ finally يعرف يحذف اللي اتعمل بس
    try:  # كل خطوات المقارنة داخل try عشان أي خطأ نرجعه كـ JSON نظيف بدل صفحة خطأ HTML
        path1 = save_temp_file(file1)  # احفظ الصورة الأولى في ملف مؤقت على القرص
        path2 = save_temp_file(file2)  # احفظ الصورة الثانية في ملف مؤقت على القرص
        if engine == "deepface":  # المحرك القديم البطيء — فقط لو FACE_ENGINE=deepface صراحة
            if threshold is not None and threshold >= 1:  # في DeepFace الـ threshold هو distance ولازم يكون أقل من 1 عادة
                pass  # سيبه — DeepFace هيتعامل معاه، والتحقق التفصيلي في طبقة الخدمة
            warmup_model(model_name)  # تأكد أن موديل DeepFace متحمل (أول مرة هتحمله، بعد كده هتعدي فوراً)
            result = verify_faces(path1, path2, model_name=model_name, detector_backend=detector_backend, distance_metric=distance_metric, threshold=threshold)  # قارن الصورتين بـ DeepFace ورجّع النتيجة
        else:  # المحرك السريع الافتراضي (YuNet + SFace) — صورتين، نفس شكل الرد، بدون TensorFlow
            if threshold is None:  # لو المستخدم مبعتش threshold مخصص
                threshold = float(cfg.get("FAST_COSINE_THRESHOLD", 0.363))  # استخدم حد SFace الرسمي 0.363 من الإعدادات
            warmup_fast_models()  # تأكد أن YuNet + SFace متحملين (أول مرة أقل من ثانية، بعد كده فوراً)
            result = verify_faces_fast(path1, path2, threshold=threshold)  # قارن الصورتين بالمحرك السريع ورجّع النتيجة
        return jsonify(result), 200  # ارجع النتيجة 200 — is_same_person + similarity_percentage + distance + threshold
    except ValueError as exc:  # DeepFace بيرمي ValueError لما ميلاقيش وش في صورة
        if _is_no_face_error(str(exc)):  # تأكد أن الخطأ فعلاً "مفيش وش"
            return jsonify({"error": "No face detected in one of the images", "detail": str(exc)}), 422  # ارجع 422 — الطلب سليم بس الصورة مفيهاش وش
        return jsonify({"error": str(exc)}), 400  # أي ValueError تاني ارجعه 400
    except Exception as exc:  # أي خطأ غير متوقع
        current_app.logger.exception("verify failed")  # سجّل الخطأ كامل في الـ logs عشان نعرف نصلّحه
        return jsonify({"error": "Verification failed", "detail": str(exc)}), 500  # ارجع 500 مع رسالة عامة + التفاصيل
    finally:  # في كل الأحوال — نجاح أو فشل
        remove_temp_file(path1)  # احذف الملف المؤقت الأول (لو اتعمل)
        remove_temp_file(path2)  # احذف الملف المؤقت الثاني (لو اتعمل)


# GET /api/v1/models — رجّع الموديلات المتاحة والإعدادات الحالية (مفيد للـ frontend والـ Swagger)
@verify_bp.route("/models", methods=["GET"])  # GET فقط — قراءة معلومات بدون رفع ملفات
def list_models():  # دالة الـ endpoint
    """List supported face recognition models and current defaults.
    ---
    tags:
      - Verification
    responses:
      200:
        description: Supported models and current configuration
    """
    cfg = current_app.config  # خد الإعدادات الحالية
    engine = str(cfg.get("FACE_ENGINE", "opencv")).lower()  # محرك المقارنة الحالي
    if engine == "deepface":  # المحرك القديم — موديلات DeepFace
        models = ["VGG-Face", "Facenet", "Facenet512", "OpenFace", "DeepFace", "DeepID", "ArcFace", "Dlib", "SFace", "GhostFaceNet"]  # القايمة الثابتة المعروفة من توثيق DeepFace
        default_model, default_detector = cfg["FACE_MODEL"], cfg["DETECTOR_BACKEND"]  # الافتراضي من إعدادات DeepFace
    else:  # المحرك السريع الافتراضي — موديل واحد فقط هو المستخدم فعلياً
        models = ["SFace"]  # SFace هو موديل المحرك السريع الوحيد
        default_model, default_detector = "SFace", "YuNet"  # الافتراضي: SFace + YuNet
    return jsonify({  # ارجع JSON فيه كل المعلومات
        "engine": engine,  # محرك المقارنة الحالي
        "models": models,  # كل الموديلات المدعومة في المحرك الحالي
        "default_model": default_model,  # الموديل الافتراضي الحالي
        "default_detector": default_detector,  # محرك الكشف الافتراضي
        "default_distance_metric": cfg["DISTANCE_METRIC"],  # مقياس المسافة الافتراضي
        "fast_cosine_threshold": cfg.get("FAST_COSINE_THRESHOLD", 0.363),  # حد الـ cosine للمحرك السريع
    }), 200  # ارجع 200
