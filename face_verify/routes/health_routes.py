# health_routes.py — endpoint فحص الصحة: GET /health (لـ Docker و Kubernetes و أي monitoring) + الصفحة الرئيسية GET /
from flask import Blueprint, current_app, jsonify, render_template  # Blueprint للتجميع، jsonify لتحويل dict لـ JSON، render_template للصفحة الرئيسية


# أنشئ Blueprint باسم health — الـ route هنا خارج /api/v1 عمداً (الـ health check تقليدياً على الجذر)
health_bp = Blueprint("health", __name__)  # __name__ هو اسم الموديول الحالي


# GET / — الصفحة الرئيسية: كاميرا + فحص liveness مباشر + روابط الـ endpoints والـ Swagger
# كانت بترجع 404 قبل كده لأن مفيش route على الجذر — دلوقتي دي الصفحة الرئيسية للـ API
@health_bp.route("/", methods=["GET"])  # GET فقط — صفحة HTML ثابتة
def home():  # دالة الـ endpoint
    return render_template("home.html"), 200  # اعرض الصفحة الرئيسية من face_verify/templates/home.html


# GET /health — رجّع حالة السيرفر والإعدادات الحالية
@health_bp.route("/health", methods=["GET"])  # GET فقط — قراءة حالة بدون أي تعديل
def health():  # دالة الـ endpoint
    """Health check.
    ---
    tags:
      - Health
    responses:
      200:
        description: Service is up
    """
    cfg = current_app.config  # خد الإعدادات الحالية
    return jsonify({  # ارجع JSON بسيط
        "status": "ok",  # ok تعني السيرفر شغال وبيرد
        "service": "face-verify-api",  # اسم الخدمة
        "engine": cfg.get("FACE_ENGINE", "opencv"),  # محرك المقارنة الحالي — opencv هو السريع الافتراضي
        "model": "SFace" if str(cfg.get("FACE_ENGINE", "opencv")).lower() != "deepface" else cfg["FACE_MODEL"],  # موديل المحرك الحالي
        "detector": "YuNet" if str(cfg.get("FACE_ENGINE", "opencv")).lower() != "deepface" else cfg["DETECTOR_BACKEND"],  # محرك الكشف الحالي
        "distance_metric": cfg["DISTANCE_METRIC"],  # مقياس المسافة الحالي
    }), 200  # ارجع 200 — أي كود تاني معناه السيرفر واقع
