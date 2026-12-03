# real_liveness_test.py — اختبار حقيقي للـ Passive Anti-Spoofing مع قياس الوقت (مش Mock)
# Usage: .venv-fast/bin/python scripts/real_liveness_test.py
# المتوقع: man/woman live > 0.90، screen-sim و print-border-sim spoof < 0.10، والطلب أقل من ثانية
import os  # مسارات الملفات
import sys  # إضافة جذر المشروع
import time  # قياس الزمن
import cv2  # توليد صور الـ spoof المحاكاة
import numpy as np  # أنماط الـ moire
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))  # جذر المشروع
from face_verify.services.liveness_service import check_liveness  # دالة الـ Passive الحقيقية

BASE = os.path.join(os.path.dirname(__file__), "test-images")  # مجلد صور الاختبار


def make_spoof_images():  # ولّد صور spoof محاكاة وحفظها في test-images (عشان الـ HTTP test يستخدمها)
    base = cv2.imread(os.path.join(BASE, "man.jpg"))  # الصورة الحقيقية
    h, w, _ = base.shape  # الأبعاد
    yy, xx = np.mgrid[0:h, 0:w]  # شبكة إحداثيات
    moire = (np.sin(xx * 0.35) * np.sin(yy * 0.35) * 18).astype(np.float32)  # نمط moire بتاع الشاشة
    screen = np.clip(base.astype(np.float32) + moire[:, :, None], 0, 255).astype(np.uint8)  # ضيف الـ moire
    screen = cv2.GaussianBlur(screen, (3, 3), 0)  # بلور خفيف زي إعادة التصوير
    cv2.imwrite(os.path.join(BASE, "spoof_screen.jpg"), screen)  # احفظ محاكاة الشاشة
    paper = base.copy()  # نسخة للورق
    cv2.rectangle(paper, (0, 0), (w - 1, h - 1), (255, 255, 255), 18)  # إطار أبيض — حافة الورقة
    glare = np.clip(120 - np.abs(xx - yy) * 0.4, 0, 60).astype(np.float32)  # شريط لمعان قطري
    paper = np.clip(paper.astype(np.float32) + glare[:, :, None], 0, 255).astype(np.uint8)  # ضيف اللمعان
    cv2.imwrite(os.path.join(BASE, "spoof_print.jpg"), paper)  # احفظ محاكاة الورق
    return screen, paper  # رجّع الصور


def timed(label, path):  # قيس الـ liveness واطبع النتيجة مع الزمن
    start = time.perf_counter()  # ابدأ المؤقت
    result = check_liveness(path)  # شغّل الـ Passive فعلياً
    elapsed = time.perf_counter() - start  # احسب الزمن
    print(f"{label}: {elapsed:.2f}s -> is_live={result['is_live']} live_score={result['live_score']} crops={result['crop_scores']}")  # اطبع
    return result  # رجّع النتيجة


print("Generating spoof simulations...")  # ولّد صور الـ spoof
make_spoof_images()  # احفظ spoof_screen.jpg و spoof_print.jpg
print("1) Real man — expected: live True, score > 0.90")  # وجه حقيقي
timed("man (real)", os.path.join(BASE, "man.jpg"))  # رجل حقيقي
print("2) Real woman — expected: live True, score > 0.90")  # وجه حقيقي ثاني
timed("woman (real)", os.path.join(BASE, "woman.jpg"))  # امرأة حقيقية
print("3) Screen spoof sim (moire) — expected: live False, score < 0.10")  # هجوم شاشة محاكى
timed("screen-sim", os.path.join(BASE, "spoof_screen.jpg"))  # شاشة
print("4) Print spoof sim (border+glare) — expected: live False, score < 0.10")  # هجوم ورق محاكى
timed("print-sim", os.path.join(BASE, "spoof_print.jpg"))  # ورق
print("5) Real man again (warm) — expected: live True, <1s")  # الطلب الدافئ
timed("man (warm)", os.path.join(BASE, "man.jpg"))  # رجل مرة تانية
