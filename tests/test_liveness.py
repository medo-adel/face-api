# test_liveness.py — اختبارات وحدة للـ Anti-Spoofing (بدون تحميل موديلات حقيقية إلا في الـ API Mock)
import time  # لتزوير وقت انتهاء التحدي
import numpy as np  # مصفوفات الـ landmarks الوهمية
import pytest  # استثناءات متوقعة
from face_verify.services.challenge_service import CHALLENGES, CHALLENGE_TTL_SECONDS, _challenges, _movement_metrics, create_challenge, verify_challenge  # الدوال المراد اختبارها
from face_verify.services.liveness_service import DEFAULT_LIVE_THRESHOLD  # حد الـ live الافتراضي


# حد الـ live الافتراضي لازم يكون 0.90 — القيمة المقاسة عملياً (وجوه حقيقية 0.94-0.996 عدّت، شاشة 0.003 اترفضت)
def test_default_live_threshold_is_strict_but_usable():  # تحقق من الحد
    assert DEFAULT_LIVE_THRESHOLD == 0.90  # 0.90 هو التوازن الصح — 0.99 كان هيرفض وجه حقيقي


# وجه أمامي وهمي — landmarks بصيغة YuNet: [x,y,w,h, re, le, nose, mouth_r, mouth_l, score]
def _frontal_face():  # ترجع وجه أمامي
    return np.array([100, 100, 200, 200, 150, 150, 250, 150, 200, 200, 170, 250, 230, 250, 0.95], dtype=np.float32)  # عينين 150/250، أنف 200، فم 170-230


# الوجه الأمامي: إزاحة الأنف الأفقية صفر، والعمودية 0.25، وعرض الفم 0.3
def test_frontal_face_metrics():  # تحقق من حساب المقاييس
    m = _movement_metrics(_frontal_face())  # احسب المقاييس
    assert m["nose_offset_x"] == pytest.approx(0.0)  # الأنف في المنتصف أفقياً
    assert m["nose_offset_y"] == pytest.approx(0.25)  # الأنف تحت العينين بربع ارتفاع الوجه
    assert m["mouth_width"] == pytest.approx(0.3)  # عرض الفم 60/200


# لف يمين: الأنف تتحرك يمين 20 بكسل — الإزاحة تزيد 0.1 وهي فوق حد 0.06
def test_turn_right_increases_nose_offset_x():  # تحقق من قياس اللف
    face = _frontal_face()  # وجه أمامي
    face[8] = 220  # حرّك الأنف يمين 20 بكسل
    m = _movement_metrics(face)  # احسب المقاييس
    assert m["nose_offset_x"] == pytest.approx(0.1)  # الإزاحة 0.1 — فوق حد الحركة 0.06


# ابتسامة: الفم يتسع من 60 إلى 80 بكسل — الزيادة 0.1 وهي فوق حد 0.05
def test_smile_increases_mouth_width():  # تحقق من قياس الابتسامة
    face = _frontal_face()  # وجه أمامي
    face[10] = 160  # وسّع زاوية الفم اليمين
    face[12] = 240  # وسّع زاوية الفم اليسار
    m = _movement_metrics(face)  # احسب المقاييس
    assert m["mouth_width"] == pytest.approx(0.4)  # عرض الفم بقى 80/200
    assert m["mouth_width"] - 0.3 == pytest.approx(0.1)  # الزيادة 0.1 — فوق حد الابتسامة 0.05


# إنشاء تحدي: لازم يرجع action من الخمسة + instruction عربي + صلاحية 60 ثانية + id فريد
def test_create_challenge_shape():  # تحقق من شكل التحدي
    c1 = create_challenge()  # تحدي أول
    c2 = create_challenge()  # تحدي ثاني
    assert c1["action"] in CHALLENGES  # الحركة من القايمة المعروفة
    assert c1["instruction_ar"]  # فيه تعليمات عربي
    assert c1["expires_in_seconds"] == CHALLENGE_TTL_SECONDS == 60  # الصلاحية 60 ثانية
    assert c1["challenge_id"] != c2["challenge_id"]  # كل تحدي id مختلف


# تحدي ناجح كامل (بـ landmarks محاكاة): لف يمين حقيقي + نفس الشخص + Passive live — لازم passed=True
def test_verify_challenge_turn_right_passes(monkeypatch):  # تحقق من المسار الناجح كامل
    import face_verify.services.challenge_service as cs  # الموديول المراد تزوير دواله
    c = create_challenge()  # أنشئ تحدي عشوائي
    cs._challenges[c["challenge_id"]]["action"] = "turn_right"  # ثبّت الحركة على لف يمين (عشان الاختبار حتمي)
    start = _frontal_face()  # وجه أمامي
    end = _frontal_face()  # وجه بعد الحركة
    end[8] = 230  # حرّك الأنف يمين 30 بكسل — الإزاحة تزيد 0.15 وهي فوق حد 0.06
    fake_img = np.zeros((480, 480, 3), dtype=np.uint8)  # صورة وهمية للفرق بين الـ frames
    fake_img2 = fake_img.copy()  # نسخة ثانية
    fake_img2[100:200, 100:200] = 255  # غيّر منطقة كبيرة عشان الفرق بين الـ frames يعدّي الحد
    calls = {"n": 0}  # عدّاد استدعاءات الكشف
    def fake_detect(path):  # دالة كشف وهمية — ترجع start أول مرة و end ثاني مرة
        calls["n"] += 1  # عدّ الاستدعاء
        return (fake_img if calls["n"] == 1 else fake_img2, start if calls["n"] == 1 else end)  # أول استدعاء start، الثاني end
    monkeypatch.setattr(cs, "_detect_face", fake_detect)  # زوّر الكشف
    monkeypatch.setattr(cs.fast, "get_embedding", lambda p: np.zeros((1, 128), dtype=np.float32))  # embedding وهمي ثابت — نفس الشخص
    class _FakeRecognizer:  # recognizer وهمي — match ترجع cosine عالي دائماً
        def match(self, a, b, dist):  # توقيع match الحقيقي
            return 0.9  # cosine 0.9 — فوق حد 0.363 يعني نفس الشخص
    monkeypatch.setattr(cs.fast, "_recognizer", _FakeRecognizer())  # زوّر الـ recognizer (مش متحمل في بيئة الاختبار)
    monkeypatch.setattr(cs, "check_liveness", lambda p: {"is_live": True, "live_score": 0.99})  # Passive وهمي ناجح
    result = verify_challenge(c["challenge_id"], "a.jpg", "b.jpg")  # تحقق من التحدي
    assert result["passed"] is True  # لازم ينجح
    assert result["movement"]["passed"] is True  # الحركة عدّت
    assert result["same_person"]["passed"] is True  # نفس الشخص عدّى
    assert result["liveness"]["is_live"] is True  # الـ Passive عدّى
    assert cs._challenges[c["challenge_id"]]["passed"] is True  # والتحدي اتسجل ناجح — عشان verify-secure يقبله


# تحدي بمعرّف وهمي لازم يرفض بـ ValueError (قبل أي تحميل موديلات)
def test_verify_unknown_challenge_raises():  # تحقق من رفض المعرّف الغلط
    with pytest.raises(ValueError, match="Invalid challenge_id"):  # لازم يرمي ValueError
        verify_challenge("no-such-id", "a.jpg", "b.jpg")  # معرّف مش موجود


# تحدي منتهي الصلاحية لازم يرفض — زوّر وقت الإنشاء في المخزن
def test_verify_expired_challenge_raises():  # تحقق من انتهاء الصلاحية
    c = create_challenge()  # أنشئ تحدي
    _challenges[c["challenge_id"]]["created_at"] = time.time() - 61  # زوّر أنه اتعمل من 61 ثانية (الصلاحية 60)
    with pytest.raises(ValueError, match="expired"):  # لازم يرمي خطأ انتهاء
        verify_challenge(c["challenge_id"], "a.jpg", "b.jpg")  # جرّب التحقق
