# test_real_verify.py — اختبار حقيقي (مش Mock): قارن صورتين من scripts/test-images
# Usage: .venv/bin/python scripts/test_real_verify.py
# المتوقع: man.jpg vs man.jpg = نفس الشخص 100%، man.jpg vs woman.jpg = شخص مختلف
import os  # مسارات الملفات
import sys  # إضافة جذر المشروع للـ path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))  # جذر المشروع
from face_verify.services.face_service import verify_faces  # دالة المقارنة الحقيقية

BASE = os.path.join(os.path.dirname(__file__), "test-images")  # مجلد صور الاختبار
man = os.path.join(BASE, "man.jpg")  # صورة رجل (Unsplash)
woman = os.path.join(BASE, "woman.jpg")  # صورة امرأة مختلفة (Unsplash)

print("1) Same image twice (man vs man) — expected: True, 100%")  # الحالة الأولى
print(verify_faces(man, man))  # نفس الصورة مرتين
print("2) Different people (man vs woman) — expected: False, <50%")  # الحالة الثانية
print(verify_faces(man, woman))  # شخصان مختلفان
