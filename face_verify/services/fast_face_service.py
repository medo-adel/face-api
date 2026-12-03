# fast_face_service.py — المحرك السريع: YuNet (كشف) + SFace (تعرف) عبر OpenCV DNN — بدون TensorFlow وبدون DeepFace
# الفكرة: YuNet بيكشف الوجه + 5 landmarks، SFace بيطلع embedding من 128 رقم، والمقارنة cosine بين الـ embeddings
# النتيجة: warm inference حوالي 0.1 ثانية بدل 35 ثانية، والموديلين على بعض 37MB بدل 2.8GB بيئة TensorFlow
import os  # مسارات ملفات الموديلات
import threading  # قفل لمنع تحميل الموديلين مرتين في نفس اللحظة
import cv2  # OpenCV — فيه FaceDetectorYN و FaceRecognizerSF جاهزين، وبيشغلوا ملفات ONNX مباشرة
import numpy as np  # عمليات رقمية (اختيار أكبر وجه)


# مجلد الموديلات — جنب جذر المشروع في models/ (الملفات مش مضمّنة في الـ zip، نزّلها بـ python scripts/download_models.py)
_MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "models")  # من services/ اطلع مستويين لجذر المشروع ثم models/
YUNET_PATH = os.path.join(_MODELS_DIR, "face_detection_yunet_2023mar.onnx")  # مسار موديل الكشف (232KB)
SFACE_PATH = os.path.join(_MODELS_DIR, "face_recognition_sface_2021dec.onnx")  # مسار موديل التعرف (37MB)
# حد القرار الرسمي من OpenCV لـ SFace cosine — LFW accuracy 99.60% عنده: cosine >= 0.363 يعني نفس الشخص
COSINE_THRESHOLD = 0.363  # القيمة المنشورة في توثيق OpenCV — لا تغيرها بدون اختبار على صورك
# ملحوظة مهمة: في SFace العكس عن DeepFace — الـ cosine كل ما زاد كل ما التشابه زاد (1.0 تطابق تام)


# قفل + متغيرات Singleton — الموديلين يتحملوا مرة واحدة في الذاكرة ويتشاركوا بين كل الطلبات
_load_lock = threading.Lock()  # قفل التحميل — طلب واحد بس اللي يحمّل
_detector = None  # الـ detector بعد تحميله (None قبل التحميل)
_recognizer = None  # الـ recognizer بعد تحميله (None قبل التحميل)


# دالة تحميل الموديلين مرة واحدة — سريعة (أقل من ثانية) لأن الموديلين صغيرين، عكس ArcFace + RetinaFace
def load_models() -> None:  # لا ترجع حاجة — بتحمّل وتحفظ في المتغيرات العامة
    global _detector, _recognizer  # هنعدّل المتغيرات العامة من داخل الدالة
    if _detector is not None and _recognizer is not None:  # لو الموديلين متحملين أصلاً
        return  # اخرج فوراً
    with _load_lock:  # ادخل منطقة محمية
        if _detector is not None and _recognizer is not None:  # أعد الفحص داخل القفل
            return  # اخرج — طلب تاني حمّلهم وإحنا مستنيين
        if not os.path.exists(YUNET_PATH):  # تأكد أن ملف YuNet موجود
            raise FileNotFoundError(f"YuNet model not found: {YUNET_PATH}. Run: python scripts/download_models.py")  # رسالة واضحة بالحل
        if not os.path.exists(SFACE_PATH):  # تأكد أن ملف SFace موجود
            raise FileNotFoundError(f"SFace model not found: {SFACE_PATH}. Run: python scripts/download_models.py")  # رسالة واضحة بالحل
        _detector = cv2.FaceDetectorYN.create(YUNET_PATH, "", (320, 320), 0.9, 0.3, 5000)  # أنشئ الـ detector: score_threshold=0.9 (ارفض الوش الضعيف)، nms=0.3، top_k=5000
        _recognizer = cv2.FaceRecognizerSF.create(SFACE_PATH, "")  # أنشئ الـ recognizer من ملف SFace


# دالة تحويل cosine score إلى نسبة تشابه مئوية — نفس فكرة DeepFace بس معكوسة الاتجاه
# المعادلة: lower = 2*threshold - 1 = -0.274، similarity = (cos - lower) / (1 - lower) * 100
# cos = threshold (0.363) -> 50% (الحد الفاصل)، cos = 1.0 -> 100%، cos = -0.274 -> 0%
def cosine_to_similarity(cosine_score: float, threshold: float = COSINE_THRESHOLD) -> float:  # cosine_score: من recognizer.match، threshold: حد نفس الشخص
    lower = 2.0 * float(threshold) - 1.0  # الحد الأدنى اللي عنده النسبة صفر (متماثل مع معادلة DeepFace)
    similarity = (float(cosine_score) - lower) / (1.0 - lower) * 100.0  # طبّق المعادلة الخطية
    similarity = max(0.0, min(100.0, similarity))  # قصّ بين 0 و 100
    return round(similarity, 2)  # قرّب لرقمين عشريين


# دالة استخراج embedding صورة واحدة — detect ثم align ثم feature
def get_embedding(img_path: str) -> np.ndarray:  # img_path: مسار الصورة، ترجع embedding من 128 رقم
    load_models()  # تأكد أن الموديلين متحملين (أول مرة هتحملهم، بعد كده هتعدي فوراً)
    img = cv2.imread(img_path)  # اقرأ الصورة من القرص كمصفوفة BGR
    if img is None:  # لو OpenCV مقدرش يقرأها (ملف تالف أو مش صورة)
        raise ValueError("Could not read image file")  # ارمِ خطأ واضح
    h, w = img.shape[:2]  # خد ارتفاع وعرض الصورة — الـ detector لازم يعرف حجم الإدخال الفعلي
    _detector.setInputSize((w, h))  # ظبّط حجم إدخال الـ detector على حجم الصورة دي (مهم: الحجم بيتغير من صورة لصورة)
    _, faces = _detector.detect(img)  # كشف الوجوه: faces مصفوفة كل صف فيها [x, y, w, h, landmarks..., score]
    if faces is None or len(faces) == 0:  # لو مفيش وش خالص
        raise ValueError("Face could not be detected")  # ارمِ نفس رسالة DeepFace عشان الـ route يرجع 422 بنفس الطريقة
    face = max(faces, key=lambda f: f[2] * f[3])  # خد أكبر وجه (أكبر مساحة w*h) — لو فيه أكتر من وش نتجاهل الباقي
    aligned = _recognizer.alignCrop(img, face)  # قصّ الوجه وظبّط اتجاهه بمحاذاة الـ landmarks (112x112) — خطوة الـ align المهمة
    embedding = _recognizer.feature(aligned)  # طلّع الـ embedding (128 رقم) من الوجه المظبوط
    return embedding  # رجّع الـ embedding


# الدالة الرئيسية: قارن صورتين بصورهم وارجع نفس شكل رد DeepFace (عشان الأبلكيشن ميتغيرش فيه حاجة)
def verify_faces_fast(img1_path: str, img2_path: str, threshold: float | None = None) -> dict:  # ترجع dict جاهز للـ JSON
    result_threshold = float(threshold) if threshold is not None else COSINE_THRESHOLD  # الـ threshold المستخدم (مخصص أو 0.363)
    if result_threshold <= 0 or result_threshold >= 1:  # الـ cosine threshold لازم يكون بين 0 و 1
        raise ValueError("threshold must be between 0 and 1 for the fast engine")  # ارفض أي قيمة خارج النطاق
    emb1 = get_embedding(img1_path)  # embedding الصورة الأولى (detect + align + feature)
    emb2 = get_embedding(img2_path)  # embedding الصورة الثانية
    cosine_score = float(_recognizer.match(emb1, emb2, cv2.FaceRecognizerSF_FR_COSINE))  # قارن الـ embeddings بـ cosine — أعلى يعني أكثر تشابهاً
    is_same = cosine_score >= result_threshold  # القرار: cosine أكبر من الحد يعني نفس الشخص
    similarity = cosine_to_similarity(cosine_score, result_threshold)  # حوّل الـ cosine لنسبة مئوية بالمعادلة فوق
    return {  # رجّع النتيجة بنفس مفاتيح رد DeepFace + cosine_score الإضافي
        "is_same_person": bool(is_same),  # True/False: هل الصورتين لنفس الشخص؟
        "similarity_percentage": similarity,  # نسبة التشابه 0-100 — فوق 50% تعني نفس الشخص
        "cosine_score": round(cosine_score, 4),  # الـ cosine الخام (أعلى = أكثر تشابهاً، الحد 0.363)
        "distance": round(1.0 - cosine_score, 4),  # المسافة = 1 - cosine (عشان تفضل متوافقة مع معنى distance في النسخة القديمة: أقل = أكثر تشابهاً)
        "threshold": round(result_threshold, 4),  # حد الـ cosine المستخدم في القرار
        "model": "SFace",  # اسم موديل التعرف
        "detector_backend": "YuNet",  # اسم موديل الكشف
        "distance_metric": "cosine",  # مقياس المقارنة
    }  # نهاية الـ dict
