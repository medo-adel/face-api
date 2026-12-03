# conftest.py — إعدادات pytest: أضف مجلد المشروع للـ path عشان الـ imports تشتغل من أي مكان
import os  # عمليات النظام والمسارات
import sys  # التلاعب في sys.path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))  # أضف جذر المشروع لأول sys.path
