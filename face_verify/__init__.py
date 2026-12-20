# face_verify/__init__.py — الـ App Factory: بناء تطبيق Flask كامل (إعدادات + Swagger + Blueprints)
from flask import Flask, jsonify, request  # الكلاس الرئيسي لتطبيق Flask + أدوات الرد والطلب
from flasgger import Swagger  # Flasgger — بيحوّل docstrings الـ YAML لـ Swagger UI على /apidocs
from flask_cors import CORS  # CORS — لازم عشان صفحة الـ HTML (أي origin) تقدر تنادي الـ API من المتصفح
from config import Config  # إعدادات المشروع من config.py


# قالب Swagger — المعلومات اللي بتظهر فوق في صفحة /apidocs
_SWAGGER_TEMPLATE = {  # dict بيوصف الـ API كله
    "swagger": "2.0",  # إصدار Swagger (Flasgger بيستخدم 2.0)
    "info": {  # معلومات الـ API
        "title": "Shared Face + Speech AI API",  # العنوان اللي بيظهر في Swagger UI
        "description": "Free, local AI endpoints: face verify/recognize/liveness (YuNet + SFace + MiniFASNet), speech recognition (faster-whisper), text-to-speech (Piper/espeak), Arabic text normalization and WER.",  # وصف مختصر بالإنجليزية
        "version": "2.0.0",  # إصدار الـ API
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
    from face_verify.routes.shared_routes import shared_bp  # استورد Blueprint الـ endpoints المشتركة (وجه + صوت + نص)
    app.register_blueprint(health_bp)  # سجّل /health (على الجذر مباشرة)
    app.register_blueprint(verify_bp, url_prefix="/api/v1")  # سجّل /verify و /models تحت /api/v1
    app.register_blueprint(liveness_bp, url_prefix="/api/v1")  # سجّل /liveness و /verify-secure تحت /api/v1
    app.register_blueprint(shared_bp, url_prefix="/api/v1")  # سجّل /faces و /speech و /text و /identity تحت /api/v1

    # Optional API key: only enforced when API_KEY is set in the environment.
    # Health and the home page stay open so load balancers can probe them.
    @app.before_request
    def _require_api_key():
        api_key = app.config.get("API_KEY") or ""
        if not api_key or not request.path.startswith("/api/v1"):
            return None
        if request.headers.get("X-API-Key") != api_key:
            return jsonify({"error": "missing or invalid X-API-Key header"}), 401
        return None

    return app  # رجّع التطبيق الجاهز
