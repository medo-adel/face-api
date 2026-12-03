# test_real_verify_fast.py — اختبار حقيقي للمحرك السريع مع قياس الوقت (مش Mock)
# Usage: .venv-fast/bin/python scripts/test_real_verify_fast.py
# المتوقع: man/man = True ~100%، man/woman = False <50%، والطلب الدافئ أقل من ثانية
import os  # مسارات الملفات
import sys  # إضافة جذر المشروع للـ path
import time  # قياس زمن كل مقارنة
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))  # جذر المشروع
from face_verify.services.fast_face_service import verify_faces_fast  # دالة المقارنة السريعة الحقيقية

BASE = os.path.join(os.path.dirname(__file__), "test-images")  # مجلد صور الاختبار
man = os.path.join(BASE, "man.jpg")  # صورة رجل (Unsplash)
woman = os.path.join(BASE, "woman.jpg")  # صورة امرأة مختلفة (Unsplash)


def timed(label, a, b):  # قارن صورتين واطبع النتيجة مع الزمن
    start = time.perf_counter()  # ابدأ المؤقت
    result = verify_faces_fast(a, b)  # قارن فعلياً
    elapsed = time.perf_counter() - start  # احسب الزمن
    print(f"{label}: {elapsed:.2f}s -> {result}")  # اطبع الزمن والنتيجة
    return result  # رجّع النتيجة


print("1) Warmup + same image (man vs man) — expected: True, ~100%")  # أول طلب يشمل التحميل
timed("man/man (cold, incl. model load)", man, man)  # نفس الصورة مرتين
print("2) Warm same image again — expected: True, <1s")  # الطلب الدافئ هو المهم للأبلكيشن
timed("man/man (warm)", man, man)  # نفس الصورة مرتين بعد التحميل
print("3) Different people (man vs woman) — expected: False, <50%")  # شخصان مختلفان
timed("man/woman (warm)", man, woman)  # رجل وامرأة
