# face_verify/__init__.py — الـ App Factory: بناء تطبيق Flask كامل (إعدادات + Swagger + Blueprints)
from flask import Flask  # الكلاس الرئيسي لتطبيق Flask
from flasgger import Swagger  # Flasgger — بيحوّل docstrings الـ YAML لـ Swagger UI على /apidocs
from flask_cors import CORS  # CORS — لازم عشان صفحة الـ HTML (أي origin) تقدر تنادي الـ API من المتصفح
from config import Config  # إعدادات المشروع من config.py


# قالب Swagger — المعلومات اللي بتظهر فوق في صفحة /apidocs
_SWAGGER_TEMPLATE = {  # dict بيوصف الـ API كله
    "swagger": "2.0",  # إصدار Swagger (Flasgger بيستخدم 2.0)
    "info": {  # معلومات الـ API
        "title": "Face Verify API",  # العنوان اللي بيظهر في Swagger UI
        "description": "Verify if two face images belong to the same person (DeepFace + ArcFace). Returns is_same_person and similarity_percentage.",  # وصف مختصر بالإنجليزية
        "version": "1.0.0",  # إصدار الـ API
    },  # نهاية info
    "basePath": "/api/v1",  # المسار الأساسي لكل endpoints المقارنة (الـ health على الجذر خارجها)
    "schemes": ["https", "http"],  # البروتوكول — https للإنتاج (مثل Vercel) و http للتطوير المحلي
}  # نهاية القالب


# دالة بناء التطبيق — App Factory Pattern: كل مرة نستدعيها ترجع تطبيق جديد جاهز (مفيد للاختبارات)
def create_app(config_class=Config):  # config_class: كلاس الإعدادات (ممكن نمرر إعدادات اختبار مختلفة)
    app = Flask(__name__)  # أنشئ تطبيق Flask جديد
    app.config.from_object(config_class)  # حمّل كل الإعدادات من الكلاس إلى app.config
    app.config["MAX_CONTENT_LENGTH"] = config_class.MAX_CONTENT_LENGTH  # حد حجم الطلب — Flask بيرفض أي request أكبر منه بـ 413 تلقائياً
    # CORS: افتح الـ API لأي origin (افتراضياً) عشان صفحة الـ HTML تناديه من المتصفح — في الإنتاج قيّدها بـ CORS_ORIGINS
    CORS(app, origins=getattr(config_class, "CORS_ORIGINS", "*"))  # origins="*" افتراضياً للتطوير المحلي
    Swagger(app, template=_SWAGGER_TEMPLATE)  # فعّل Flasgger على التطبيق — Swagger UI هتبقى على /apidocs
    from face_verify.routes.health_routes import health_bp  # استورد Blueprint الصحة (الاستيراد هنا عشان نتجنب circular import)
    from face_verify.routes.verify_routes import verify_bp  # استورد Blueprint المقارنة
    from face_verify.routes.liveness_routes import liveness_bp  # استورد Blueprint الـ Anti-Spoofing (Passive + Active + Secure)
    app.register_blueprint(health_bp)  # سجّل /health (على الجذر مباشرة)
    app.register_blueprint(verify_bp, url_prefix="/api/v1")  # سجّل /verify و /models تحت /api/v1
    app.register_blueprint(liveness_bp, url_prefix="/api/v1")  # سجّل /liveness و /verify-secure تحت /api/v1
    return app  # رجّع التطبيق الجاهز
