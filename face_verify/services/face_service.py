# face_service.py — قلب المشروع: كل التعامل مع DeepFace والمقارنة وحساب نسبة التشابه
import threading  # قفل لمنع تحميل الموديل مرتين في نفس اللحظة من طلبين متوازيين
# ملحوظة: DeepFace مستوردة بشكل Lazy داخل الدوال (مش في أعلى الملف) — عشان اختبارات الـ API
# تشتغل بدون تحميل TensorFlow، والتطبيق نفسه يفشل برسالة واضحة فقط عند أول verify لو المكتبة مش مثبّتة


# قفل عام — أول طلب بيحمّل الموديل، وأي طلب تاني بيستنى بدل ما يحمّله تاني ويضرب الذاكرة
_model_lock = threading.Lock()  # Lock واحد لكل عمليات تحميل الموديل
_model_loaded: dict[str, bool] = {}  # سجل بالموديلات اللي اتحمّلت فعلاً (المفتاح اسم الموديل، والقيمة True)


# دالة تحميل (تسخين) موديل معين مرة واحدة فقط — DeepFace بتحمّل الموديل تلقائياً عند أول verify، بس التسخين المسبق يخلي أول طلب سريع
def warmup_model(model_name: str) -> None:  # model_name: اسم الموديل مثل ArcFace
    if _model_loaded.get(model_name):  # لو الموديل اتحمّل قبل كده
        return  # اخرج فوراً — مفيش داعي نحمّله تاني
    with _model_lock:  # ادخل منطقة محمية — طلب واحد بس اللي يحمّل في اللحظة دي
        if _model_loaded.get(model_name):  # أعد الفحص داخل القفل (طلب تاني ممكن يكون حمّله وإحنا مستنيين)
            return  # اخرج — الموديل بقى جاهز
        from deepface import DeepFace  # استيراد Lazy — المكتبة الرئيسية بتغلّف ArcFace و Facenet512 وغيرها
        DeepFace.build_model(model_name)  # حمّل أوزان الموديل في الذاكرة (أول مرة بتنزّلها من الإنترنت)
        _model_loaded[model_name] = True  # سجّل أن الموديل جاهز


# دالة تحويل المسافة إلى نسبة تشابه مئوية — أهم معادلة في المشروع، وموثقة هنا وفي README
# الفكرة: distance = 0 تعني تطابق تام (100%)، و distance = threshold تعني الحد الفاصل (50%)، و distance = 2*threshold تعني اختلاف تام (0%)
# المعادلة: similarity = (1 - distance / (2 * threshold)) * 100 — ثم قصّ النتيجة بين 0 و 100
def distance_to_similarity(distance: float, threshold: float) -> float:  # distance: المسافة من DeepFace، threshold: حد نفس الشخص
    if threshold <= 0:  # حماية من القسمة على صفر لو الـ threshold جاي غلط
        return 0.0  # ارجع صفر كقيمة آمنة
    similarity = (1.0 - float(distance) / (2.0 * float(threshold))) * 100.0  # طبّق المعادلة
    similarity = max(0.0, min(100.0, similarity))  # قصّ النتيجة بين 0 و 100 (لا سالب ولا فوق 100)
    return round(similarity, 2)  # قرّب لرقمين عشريين عشان الـ JSON يبقى نظيف


# الدالة الرئيسية: قارن صورتين من مسارين على القرص ورجّع النتيجة كاملة
def verify_faces(img1_path: str, img2_path: str, model_name: str = "ArcFace", detector_backend: str = "retinaface", distance_metric: str = "cosine", threshold: float | None = None) -> dict:  # ترجع dict فيه كل تفاصيل المقارنة
    # جهّز المتغيرات اللي هنرجعها — القيم الافتراضية صفر حتى لو حصل خطأ قبل ما DeepFace يرجع threshold
    result_threshold = float(threshold) if threshold is not None else 0.0  # الـ threshold المستخدم (من المستخدم أو من DeepFace)
    result_distance = 0.0  # المسافة بين الصورتين (0 تعني متطابقتان تماماً)
    result_verified = False  # هل هما نفس الشخص؟ — False افتراضياً لحد ما DeepFace تأكد
    from deepface import DeepFace  # استيراد Lazy — لازم المكتبة تكون مثبّتة (pip install -r requirements.txt) قبل أول verify حقيقي
    # استدعِ DeepFace.verify — هي اللي بتعمل: كشف الوجه + align + استخراج embedding + حساب المسافة
    raw = DeepFace.verify(  # raw: النتيجة الخام من DeepFace (dict)
        img1_path=img1_path,  # مسار الصورة الأولى
        img2_path=img2_path,  # مسار الصورة الثانية
        model_name=model_name,  # الموديل المطلوب (ArcFace افتراضياً)
        detector_backend=detector_backend,  # محرك كشف الوجوه (retinaface افتراضياً)
        distance_metric=distance_metric,  # مقياس المسافة (cosine افتراضياً)
        enforce_detection=True,  # True تعني: لو مفيش وش في أي صورة ارمِ خطأ بدل ما ترجع نتيجة وهمية
        align=True,  # True تعني: ظبّط اتجاه الوجه قبل المقارنة (مهم للوش المايل)
    )  # نهاية استدعاء DeepFace.verify
    if isinstance(raw, list):  # في إصدارات DeepFace الحديثة النتيجة ممكن ترجع list لو فيه أكتر من وش
        raw = raw[0] if raw else {}  # خد أول عنصر (أكبر وش) أو dict فاضي لو القايمة فاضية
    result_verified = bool(raw.get("verified", False))  # verified من DeepFace: True لو المسافة أقل من الـ threshold
    result_distance = float(raw.get("distance", 0.0))  # المسافة الفعلية بين الـ embeddings
    deepface_threshold = float(raw.get("threshold", 0.0))  # الـ threshold اللي DeepFace استخدمته للموديل والمقياس ده
    if threshold is not None:  # لو المستخدم بعت threshold مخصص
        result_threshold = float(threshold)  # استخدم threshold المستخدم في حساب النسبة وفي القرار النهائي
        result_verified = result_distance < result_threshold  # أعد حساب القرار بالـ threshold المخصص (المسافة أقل = نفس الشخص)
    else:  # لو المستخدم مبعتش threshold
        result_threshold = deepface_threshold  # استخدم threshold DeepFace الافتراضي للموديل ده
    similarity = distance_to_similarity(result_distance, result_threshold)  # حوّل المسافة لنسبة مئوية بالمعادلة الموثقة فوق
    return {  # رجّع النتيجة النهائية كـ dict جاهز للـ JSON
        "is_same_person": result_verified,  # True/False: هل الصورتين لنفس الشخص؟
        "similarity_percentage": similarity,  # نسبة التشابه من 0 إلى 100 — فوق 50% تعني نفس الشخص
        "distance": round(result_distance, 4),  # المسافة الخام (كل ما قلّت كل ما التشابه زاد)
        "threshold": round(result_threshold, 4),  # الحد الفاصل المستخدم في القرار
        "model": model_name,  # اسم الموديل المستخدم
        "detector_backend": detector_backend,  # محرك كشف الوجوه المستخدم
        "distance_metric": distance_metric,  # مقياس المسافة المستخدم
    }  # نهاية الـ dict
