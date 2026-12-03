# test_fast_face_service.py — اختبارات وحدة لمعادلة cosine -> نسبة تشابه في المحرك السريع (بدون تحميل موديلات)
from face_verify.services.fast_face_service import COSINE_THRESHOLD, cosine_to_similarity  # الدالة والحد المراد اختبارهما


# الحد الرسمي من OpenCV لازم يكون 0.363 — لو اتغير يبقى حد غيّر الكود بدون اختبار
def test_cosine_threshold_is_opencv_official():  # تحقق من قيمة الحد
    assert COSINE_THRESHOLD == 0.363  # 0.363 هو الحد المنشور في توثيق OpenCV لـ SFace


# cosine = threshold يعني الحد الفاصل — النسبة لازم تكون 50%
def test_threshold_cosine_is_50_percent():  # الحد الفاصل = 50% بالتعريف
    assert cosine_to_similarity(0.363, 0.363) == 50.0  # cosine يساوي الحد -> 50%


# cosine = 1.0 يعني تطابق تام — النسبة لازم تكون 100%
def test_perfect_cosine_is_100_percent():  # تطابق تام
    assert cosine_to_similarity(1.0, 0.363) == 100.0  # cosine=1 -> 100%


# cosine عند الحد الأدنى (-0.274) يعني اختلاف تام — النسبة لازم تكون 0%
def test_min_cosine_is_0_percent():  # الحد الأدنى من المعادلة: 2*0.363-1 = -0.274
    assert cosine_to_similarity(-0.274, 0.363) == 0.0  # cosine عند الحد الأدنى -> 0%


# cosine أقل من الحد الأدنى لا يرجع سالب — لازم يتقص عند صفر
def test_very_low_cosine_clamped_to_zero():  # القص عند 0 مهم عشان الـ JSON ميرجعش سالب
    assert cosine_to_similarity(-1.0, 0.363) == 0.0  # أي cosine منخفض جداً -> 0%


# مثال واقعي: cosine=0.8 مع threshold=0.363 — النسبة لازم تكون بين 50 و 100
def test_realistic_cosine_between_50_and_100():  # 0.8 أكبر من الحد فهي نفس الشخص
    result = cosine_to_similarity(0.8, 0.363)  # احسب النسبة
    assert 50.0 < result < 100.0  # لازم تكون فوق الحد الفاصل وتحت التطابق التام
    assert result == 84.3  # القيمة الدقيقة: (0.8+0.274)/(1+0.274)*100 = 84.3
