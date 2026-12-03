# challenge_service.py — Active Liveness: تحدي عشوائي لمرة واحدة (One-Time Challenge)
# الفكرة: السيرفر يولّد حركة عشوائية (لف يمين/يسار، فوق/تحت، ابتسامة) بصلاحية 60 ثانية،
# والأبلكيشن يبعت frame قبل الحركة و frame بعدها. السيرفر يقيس الحركة من landmarks بتاعة YuNet
# ويتأكد أن نفس الشخص (SFace cosine) وأن الصورة live (Passive) — صورة مطبوعة أو فيديو مسجل
# مش هيقدر ينفذ حركة عشوائية اتولدت دلوقتي. الـ blink مش من ضمن التحديات لأن YuNet بيدي
# مركز العين بس (5 landmarks) ومفيش قياس موثوق لفتح/قفل العين منها — فاستخدمنا حركات قابلة للقياس.
import secrets  # توليد challenge_id عشوائي آمن
import threading  # قفل مخزن التحديات
import time  # الوقت الحالي وانتهاء الصلاحية
import cv2  # قراءة الصور وحساب الفرق بين الـ frames
import numpy as np  # عمليات رقمية
import face_verify.services.fast_face_service as fast  # YuNet + SFace
from face_verify.services.liveness_service import check_liveness  # طبقة Passive على الـ frame الأخير


# التحديات المتاحة — كل واحد فيه التعليمات بالعربي والإنجليزي واتجاه الحركة المتوقع
# ملحوظة: left/right هنا باتجاه الصورة (الكاميرا) عشان الأبلكيشن يعرض السهم صح
CHALLENGES = {  # action: (instruction_ar, instruction_en)
    "turn_left": ("لف راسك لليسار", "Turn your head to your left"),  # الأنف تتحرك لليسار في الصورة
    "turn_right": ("لف راسك لليمين", "Turn your head to your right"),  # الأنف تتحرك لليمين في الصورة
    "look_up": ("ارفع راسك لفوق", "Look up"),  # الأنف تتحرك لفوق في الصورة
    "look_down": ("نزّل راسك لتحت", "Look down"),  # الأنف تتحرك لتحت في الصورة
    "smile": ("ابتسم ابتسامة كبيرة", "Smile wide"),  # عرض الفم يزيد
}  # نهاية التحديات
CHALLENGE_TTL_SECONDS = 60  # صلاحية التحدي 60 ثانية — بعدها لازم تحدي جديد (عشان فيديو مسجل قديم مينفعش)
TURN_MIN = 0.06  # أقل تغير في إزاحة الأنف (نسبة من عرض/ارتفاع الوجه) يعتبر حركة حقيقية
SMILE_MIN = 0.05  # أقل زيادة في عرض الفم (نسبة من عرض الوجه) تعتبر ابتسامة
FRAME_DIFF_MIN = 5.0  # أقل فرق متوسط بين الـ frameين (0-255) — صفر يعني نفس الصورة اتبعتت مرتين


# مخزن التحديات في الذاكرة — challenge_id: {action, created_at, used, passed}
# ملحوظة: مخزن ذاكرة يعني التحديات بتضيع لو السيرفر اتعمل restart، ولو فيه أكتر من worker لازم Redis — موثق كـ limitation
_challenges: dict = {}  # مخزن التحديات
_store_lock = threading.Lock()  # قفل المخزن


# أنشئ تحدي عشوائي جديد
def create_challenge() -> dict:  # ترجع بيانات التحدي للأبلكيشن
    action = secrets.choice(list(CHALLENGES.keys()))  # اختر حركة عشوائية من الخمسة
    challenge_id = secrets.token_urlsafe(16)  # معرّف عشوائي آمن (22 حرف تقريباً)
    with _store_lock:  # منطقة محمية
        _challenges[challenge_id] = {"action": action, "created_at": time.time(), "used": False, "passed": False}  # خزّن التحدي
    instruction_ar, instruction_en = CHALLENGES[action]  # خد التعليمات
    return {  # رجّع للأبلكيشن
        "challenge_id": challenge_id,  # المعرّف — يتبعت مع الـ verify-active
        "action": action,  # اسم الحركة بالإنجليزي
        "instruction_ar": instruction_ar,  # التعليمات بالعربي — اعرضها للمستخدم
        "instruction_en": instruction_en,  # التعليمات بالإنجليزي
        "expires_in_seconds": CHALLENGE_TTL_SECONDS,  # الصلاحية — نفّذ الحركة وابعت قبل ما تخلص
    }  # نهاية الـ dict


# اقرأ صورة وارجع الوجه (أكبر وجه) + الصورة نفسها — helper مشترك
def _detect_face(img_path: str):  # ترجع (img, face_array) أو ترفع ValueError لو مفيش وش
    fast.load_models()  # تأكد أن YuNet متحمل
    img = cv2.imread(img_path)  # اقرأ الصورة
    if img is None:  # لو مش صورة
        raise ValueError("Could not read image file")  # ارمِ خطأ
    h, w = img.shape[:2]  # الأبعاد
    fast._detector.setInputSize((w, h))  # ظبّط الـ detector
    _, faces = fast._detector.detect(img)  # كشف الوجوه
    if faces is None or len(faces) == 0:  # لو مفيش وش
        raise ValueError("Face could not be detected")  # ارمِ خطأ
    return img, max(faces, key=lambda f: f[2] * f[3])  # رجّع الصورة وأكبر وجه


# احسب مقاييس الحركة من landmarks بتاعة YuNet — ترتيب الـ landmarks في YuNet:
# [x, y, w, h, right_eye_x, right_eye_y, left_eye_x, left_eye_y, nose_x, nose_y,
#  mouth_right_x, mouth_right_y, mouth_left_x, mouth_left_y, score]
def _movement_metrics(face: np.ndarray) -> dict:  # ترجع إزاحة الأنف وعرض الفم (نسب من حجم الوجه)
    w, h = float(face[2]), float(face[3])  # عرض وارتفاع الوجه
    eye_mid_x = (float(face[4]) + float(face[6])) / 2.0  # منتصف العينين (x)
    eye_mid_y = (float(face[5]) + float(face[7])) / 2.0  # منتصف العينين (y)
    nose_x, nose_y = float(face[8]), float(face[9])  # طرف الأنف
    mouth_w = abs(float(face[12]) - float(face[10]))  # عرض الفم = المسافة بين زاويتي الفم
    return {  # رجّع المقاييس
        "nose_offset_x": (nose_x - eye_mid_x) / w,  # إزاحة الأنف أفقياً نسبة لعرض الوجه (سالب = يسار، موجب = يمين)
        "nose_offset_y": (nose_y - eye_mid_y) / h,  # إزاحة الأنف عمودياً نسبة لارتفاع الوجه (سالب = فوق، موجب = تحت)
        "mouth_width": mouth_w / w,  # عرض الفم نسبة لعرض الوجه
    }  # نهاية الـ dict


# احسب الفرق بين الـ frameين — صفر يعني نفس الصورة اتبعتت مرتين (هجوم إعادة)
def _frame_difference(img1: np.ndarray, img2: np.ndarray) -> float:  # ترجع متوسط الفرق المطلق 0-255
    g1 = cv2.cvtColor(cv2.resize(img1, (64, 64)), cv2.COLOR_BGR2GRAY)  # صغّر الأول وحوله رمادي
    g2 = cv2.cvtColor(cv2.resize(img2, (64, 64)), cv2.COLOR_BGR2GRAY)  # صغّر الثاني وحوله رمادي
    return float(np.mean(cv2.absdiff(g1, g2)))  # متوسط الفرق المطلق بين البكسلات


# تحقق من التحدي: الحركة + نفس الشخص + Passive live + الـ frames مختلفة
def verify_challenge(challenge_id: str, frame_start_path: str, frame_end_path: str) -> dict:  # ترجع نتيجة التحقق
    with _store_lock:  # منطقة محمية
        challenge = _challenges.get(challenge_id)  # هات التحدي من المخزن
        if challenge is None:  # لو المعرّف مش موجود أصلاً
            raise ValueError("Invalid challenge_id — request a new challenge first")  # ارمِ خطأ
        if challenge["used"]:  # لو التحدي اتستخدم قبل كده (محاولة إعادة)
            raise ValueError("Challenge already used — request a new challenge")  # ارمِ خطأ — التحدي لمرة واحدة
        if time.time() - challenge["created_at"] > CHALLENGE_TTL_SECONDS:  # لو الصلاحية خلصت (60 ثانية)
            raise ValueError("Challenge expired — request a new challenge")  # ارمِ خطأ
        challenge["used"] = True  # علّم التحدي كمستخدم فوراً — حتى لو فشل التحقق مينفعش يتعاد
    action = challenge["action"]  # الحركة المطلوبة
    img1, face1 = _detect_face(frame_start_path)  # وجه الـ frame الأول
    img2, face2 = _detect_face(frame_end_path)  # وجه الـ frame الأخير
    m1, m2 = _movement_metrics(face1), _movement_metrics(face2)  # مقاييس الحركة في الـ frameين
    dx = m2["nose_offset_x"] - m1["nose_offset_x"]  # تغير إزاحة الأنف أفقياً
    dy = m2["nose_offset_y"] - m1["nose_offset_y"]  # تغير إزاحة الأنف عمودياً
    d_mouth = m2["mouth_width"] - m1["mouth_width"]  # تغير عرض الفم
    movement = 0.0  # قيمة الحركة المقاسة في اتجاه التحدي
    if action == "turn_left":  # لف يسار: الأنف تتحرك يسار (dx سالب)
        movement = -dx  # اقلب الإشارة عشان القيمة الموجبة تعني نجاح
    elif action == "turn_right":  # لف يمين: الأنف تتحرك يمين (dx موجب)
        movement = dx  # القيمة نفسها
    elif action == "look_up":  # فوق: الأنف تتحرك فوق (dy سالب)
        movement = -dy  # اقلب الإشارة
    elif action == "look_down":  # تحت: الأنف تتحرك تحت (dy موجب)
        movement = dy  # القيمة نفسها
    elif action == "smile":  # ابتسامة: عرض الفم يزيد
        movement = d_mouth  # الزيادة في عرض الفم
    min_required = SMILE_MIN if action == "smile" else TURN_MIN  # الحد الأدنى حسب نوع الحركة
    movement_passed = movement >= min_required  # الحركة نجحت لو عدّت الحد
    frame_diff = _frame_difference(img1, img2)  # الفرق بين الـ frameين
    frames_different = frame_diff >= FRAME_DIFF_MIN  # الـ frames مختلفة فعلاً
    emb1 = fast.get_embedding(frame_start_path)  # embedding الـ frame الأول (SFace)
    emb2 = fast.get_embedding(frame_end_path)  # embedding الـ frame الأخير
    cosine_score = float(fast._recognizer.match(emb1, emb2, cv2.FaceRecognizerSF_FR_COSINE))  # قارن — نفس الشخص؟
    same_person = cosine_score >= fast.COSINE_THRESHOLD  # نفس الشخص لو cosine فوق 0.363
    liveness = check_liveness(frame_end_path)  # طبقة Passive على الـ frame الأخير — لازم يكون live
    passed = bool(movement_passed and frames_different and same_person and liveness["is_live"])  # النجاح = كل الطبقات عدّت
    if passed:  # لو نجح
        with _store_lock:  # منطقة محمية
            _challenges[challenge_id]["passed"] = True  # سجّل أن التحدي ده نجح — عشان verify-secure يقبله
    return {  # رجّع النتيجة الكاملة — كل طبقة لوحدها عشان تعرف إيه اللي فشل
        "challenge_id": challenge_id,  # معرّف التحدي
        "action": action,  # الحركة المطلوبة
        "passed": passed,  # النتيجة النهائية — True يعني Active Liveness نجح
        "movement": {"value": round(float(movement), 4), "required": min_required, "passed": bool(movement_passed)},  # تفاصيل الحركة
        "frames_different": {"value": round(frame_diff, 2), "required": FRAME_DIFF_MIN, "passed": bool(frames_different)},  # تفاصيل اختلاف الـ frames
        "same_person": {"cosine_score": round(cosine_score, 4), "threshold": fast.COSINE_THRESHOLD, "passed": bool(same_person)},  # تفاصيل نفس الشخص
        "liveness": liveness,  # نتيجة الـ Passive كاملة
    }  # نهاية الـ dict


# هل التحدي ده نجح ولسه صالح؟ — بيستخدمه verify-secure عشان يربط الـ Active بالـ Verify
def is_challenge_passed(challenge_id: str) -> bool:  # ترجع True لو التحدي نجح ولسه في الصلاحية
    with _store_lock:  # منطقة محمية
        challenge = _challenges.get(challenge_id)  # هات التحدي
        if challenge is None or not challenge.get("passed"):  # لو مش موجود أو منجحش
            return False  # ارجع False
        if time.time() - challenge["created_at"] > CHALLENGE_TTL_SECONDS:  # لو الصلاحية خلصت بعد النجاح
            return False  # ارجع False — لازم تحدي جديد
        return True  # التحدي نجح ولسه صالح
