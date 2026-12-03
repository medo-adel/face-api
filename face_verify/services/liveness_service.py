# liveness_service.py — Passive Anti-Spoofing: MiniFASNetV2-SE (ONNX) — بدون TensorFlow
# الفكرة: YuNet بيكشف الوجه، نقصّ الوش بمقياسين (1.6 و 2.7) زي الـ ensemble الأصلي،
# وكل crop يعدي على MiniFASNetV2-SE (128x128 RGB /255) فيرجع احتمالين [live, spoof] — live = prob[0]
# النتيجة النهائية = متوسط الـ live في الـ cropين. دي طبقة Passive بس — الصورة المطبوعة النظيفة
# ممكن تعدي منها، عشان كده فيه طبقة Active (تحدي عشوائي) في challenge_service.py لازم تتطبق معاها.
import os  # مسارات ملفات الموديلات
import threading  # قفل التحميل
import cv2  # قراءة الصور وتغيير الحجم
import numpy as np  # عمليات رقمية و softmax
import onnxruntime as ort  # تشغيل موديل ONNX الخفيف — بدون PyTorch وبدون TensorFlow
import face_verify.services.fast_face_service as fast  # YuNet للكشف — نفس الـ detector بتاع الـ verify


# مسار موديل الـ anti-spoof — FP32 هو الأساسي (1.9MB)، والـ quantized (612KB) موجود كبديل في نفس المجلد
_MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "models")  # جذر المشروع ثم models/
LIVENESS_MODEL_PATH = os.path.join(_MODELS_DIR, "antispoof_minifasnetv2.onnx")  # FP32 — الأدق
# حد الـ live الافتراضي — 0.90 قاسي بس عملي: وجوه حقيقية مقاسة 0.94-0.996 عدّت، وهجمات الشاشة (0.003) والورق بإطار (0.001) اترفضت
# 0.99 كان هيرفض وجه حقيقي (woman = 0.937)، فـ 0.90 هو التوازن الصح — عدّله من LIVENESS_THRESHOLD في .env
DEFAULT_LIVE_THRESHOLD = 0.90  # حد القبول الافتراضي


# قفل + جلسة ONNX واحدة — الموديل يتحمل مرة واحدة ويتشارك بين الطلبات
_load_lock = threading.Lock()  # قفل التحميل
_session = None  # جلسة onnxruntime بعد التحميل (None قبل التحميل)
_input_name = None  # اسم مدخل الـ ONNX (يُقرأ من الموديل نفسه)


# تحميل جلسة ONNX مرة واحدة
def load_liveness_model() -> None:  # لا ترجع حاجة
    global _session, _input_name  # هنعدّل المتغيرات العامة
    if _session is not None:  # لو متحملة أصلاً
        return  # اخرج فوراً
    with _load_lock:  # منطقة محمية
        if _session is not None:  # أعد الفحص داخل القفل
            return  # اخرج
        if not os.path.exists(LIVENESS_MODEL_PATH):  # تأكد أن الملف موجود
            raise FileNotFoundError(f"Anti-spoof model not found: {LIVENESS_MODEL_PATH}. Run: python scripts/download_liveness_model.py")  # رسالة واضحة بالحل
        _session = ort.InferenceSession(LIVENESS_MODEL_PATH, providers=["CPUExecutionProvider"])  # أنشئ الجلسة على CPU
        _input_name = _session.get_inputs()[0].name  # خد اسم المدخل من الموديل (مش hardcoded)


# قصّ مربع حول الوجه بمقياس معين — نفس طريقة تدريب MiniFAS (مربع 1.6x صندوق الوجه)
def _crop_face(img: np.ndarray, face: np.ndarray, scale: float) -> np.ndarray:  # ترجع crop RGB مقاس 128x128
    x, y, w, h = float(face[0]), float(face[1]), float(face[2]), float(face[3])  # صندوق الوجه من YuNet
    cx, cy = x + w / 2.0, y + h / 2.0  # مركز الوجه
    size = int(max(w, h) * scale)  # حجم المربع = أكبر ضلع × المقياس
    x1 = max(0, int(cx - size / 2))  # حد الشمال (مقصوص على الصورة)
    y1 = max(0, int(cy - size / 2))  # حد الفوق
    x2 = min(img.shape[1], x1 + size)  # حد اليمين
    y2 = min(img.shape[0], y1 + size)  # حد التحت
    crop = img[y1:y2, x1:x2]  # قصّ من الصورة الأصلية (BGR)
    crop = cv2.resize(crop, (128, 128))  # غيّر الحجم لـ 128x128 — مدخل الموديل
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)  # حوّل BGR إلى RGB — الموديل اتدرب على RGB


# شغّل الموديل على crop واحد وارجع احتمال الـ live
def _live_prob_for_crop(rgb128: np.ndarray) -> float:  # rgb128: صورة RGB 128x128
    arr = rgb128.astype(np.float32) / 255.0  # قسّم على 255 — التطبيع الصح للموديل ده (اتأكدنا بالقياس: 0-1 بيدي live ~0.99 للوجوه الحقيقية)
    x = np.transpose(arr, (2, 0, 1))[None, :, :, :]  # حوّل NHWC إلى NCHW مع batch=1 — شكل المدخل [1,3,128,128]
    logits = _session.run(None, {_input_name: x})[0]  # شغّل الموديل — خرج [1,2] logits
    e = np.exp(logits - logits.max(axis=1, keepdims=True))  # softmax: اطرح الأقصى أولاً عشان الاستقرار العددي
    probs = e / e.sum(axis=1, keepdims=True)  # احتمالات [live, spoof] — المجموع 1.0
    return float(probs[0][0])  # index 0 = live (اتأكدنا بالقياس على وجوه حقيقية)


# الدالة الرئيسية: قارن صورة واحدة وقول live ولا spoof — ترجع dict جاهز للـ JSON
def check_liveness(img_path: str, threshold: float | None = None) -> dict:  # img_path: مسار الصورة
    load_liveness_model()  # تأكد أن الموديل متحمل
    fast.load_models()  # تأكد أن YuNet متحمل (للكشف)
    result_threshold = float(threshold) if threshold is not None else DEFAULT_LIVE_THRESHOLD  # الحد المستخدم
    img = cv2.imread(img_path)  # اقرأ الصورة
    if img is None:  # لو مش صورة صالحة
        raise ValueError("Could not read image file")  # ارمِ خطأ واضح
    h, w = img.shape[:2]  # أبعاد الصورة
    fast._detector.setInputSize((w, h))  # ظبّط الـ detector على حجم الصورة
    _, faces = fast._detector.detect(img)  # كشف الوجوه
    if faces is None or len(faces) == 0:  # لو مفيش وش
        raise ValueError("Face could not be detected")  # نفس رسالة الـ verify عشان الـ route يرجع 422
    face = max(faces, key=lambda f: f[2] * f[3])  # أكبر وجه (لو فيه أكتر من وش)
    scores = [_live_prob_for_crop(_crop_face(img, face, scale)) for scale in (1.6, 2.7)]  # شغّل الموديل على cropين — ensemble
    live_score = float(np.mean(scores))  # متوسط الـ live — النتيجة النهائية
    is_live = live_score >= result_threshold  # القرار: live لو الاحتمال فوق الحد
    return {  # رجّع النتيجة
        "is_live": bool(is_live),  # True = شخص حقيقي، False = spoof (صورة/شاشة/قناع)
        "live_score": round(live_score, 4),  # احتمال الـ live 0-1 — أعلى يعني أكثر ثقة أنه حقيقي
        "spoof_score": round(1.0 - live_score, 4),  # احتمال الـ spoof = 1 - live
        "threshold": round(result_threshold, 4),  # الحد المستخدم في القرار
        "crop_scores": [round(s, 4) for s in scores],  # نتيجة كل crop (1.6 و 2.7) — للتشخيص
        "model": "MiniFASNetV2-SE",  # اسم الموديل
        "detector_backend": "YuNet",  # اسم الكاشف
    }  # نهاية الـ dict
