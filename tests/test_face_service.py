# test_face_service.py — اختبارات وحدة لدالة حساب نسبة التشابه (بدون تحميل DeepFace أو موديلات)
import pytest  # إطار الاختبار
from face_verify.services.face_service import distance_to_similarity  # الدالة المراد اختبارها


# المسافة صفر تعني تطابق تام — النسبة لازم تكون 100%
def test_zero_distance_is_100_percent():  # اسم الاختبار يوصف المتوقع
    assert distance_to_similarity(0.0, 0.68) == 100.0  # distance=0, threshold=0.68 -> 100%


# المسافة = الـ threshold تعني الحد الفاصل — النسبة لازم تكون 50%
def test_threshold_distance_is_50_percent():  # الحد الفاصل = 50% بالتعريف
    assert distance_to_similarity(0.68, 0.68) == 50.0  # distance يساوي threshold -> 50%


# المسافة = ضعف الـ threshold تعني اختلاف تام — النسبة لازم تكون 0%
def test_double_threshold_is_0_percent():  # ضعف الحد = صفر تشابه
    assert distance_to_similarity(1.36, 0.68) == 0.0  # 1.36 = 2 * 0.68 -> 0%


# مسافة أكبر من ضعف الـ threshold لا ترجع سالب — لازم تتقص عند صفر
def test_huge_distance_clamped_to_zero():  # القص عند 0 مهم عشان الـ JSON ميرجعش سالب
    assert distance_to_similarity(5.0, 0.68) == 0.0  # أي مسافة ضخمة -> 0%


# مثال واقعي: distance=0.32 مع threshold=0.68 — النسبة لازم تكون بين 50 و 100
def test_realistic_distance_between_50_and_100():  # 0.32 أقل من الحد فهي نفس الشخص
    result = distance_to_similarity(0.32, 0.68)  # احسب النسبة
    assert 50.0 < result < 100.0  # لازم تكون فوق الحد الفاصل وتحت التطابق التام
    assert result == 76.47  # القيمة الدقيقة من المعادلة: (1 - 0.32/1.36) * 100 = 76.47


# threshold صفر أو سالب حماية من القسمة على صفر — لازم ترجع 0 مش Exception
def test_zero_threshold_returns_zero():  # حماية القسمة على صفر
    assert distance_to_similarity(0.3, 0.0) == 0.0  # threshold=0 -> 0% بأمان
