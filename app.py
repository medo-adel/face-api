# app.py — نقطة تشغيل المشروع: python app.py
import os  # لقراءة متغيرات البيئة (اختياري هنا)
from dotenv import load_dotenv  # تحميل ملف .env إلى متغيرات البيئة تلقائياً
from face_verify import create_app  # App Factory من الباكدج
from config import Config  # الإعدادات (لقراءة WARMUP_MODEL و HOST و PORT)


load_dotenv()  # حمّل .env لو موجود (لو مش موجود مفيش مشكلة — الإعدادات ليها قيم افتراضية)
app = create_app(Config)  # ابنِ التطبيق بالإعدادات الافتراضية


if __name__ == "__main__":  # الكود ده يتنفذ فقط لما نشغّل الملف مباشرة (مش لما نستورده)
    if Config.WARMUP_MODEL:  # لو WARMUP_MODEL=1 في البيئة (الافتراضي 1 للمحرك السريع)
        if str(Config.FACE_ENGINE).lower() == "deepface":  # المحرك القديم البطيء
            from face_verify.services.face_service import warmup_model  # تسخين موديل DeepFace عند التشغيل
            warmup_model(Config.FACE_MODEL)  # حمّل الموديل قبل أول طلب (أول طلب هيبقى سريع، بس التشغيل هياخد وقت أطول)
        else:  # المحرك السريع الافتراضي (YuNet + SFace)
            from face_verify.services.fast_face_service import load_models  # تسخين YuNet + SFace عند التشغيل
            load_models()  # حمّل الموديلين قبل أول طلب — أقل من ثانية لأنهم 37MB بس
    app.run(host=Config.HOST, port=Config.PORT, debug=Config.DEBUG)  # شغّل سيرفر التطوير على HOST:PORT
