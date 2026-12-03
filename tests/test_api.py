# test_api.py — اختبارات الـ API كاملة (Flask test_client + Mock لـ DeepFace عشان الاختبار سريع وبدون إنترنت)
import io  # لعمل ملفات صور وهمية في الذاكرة
import pytest  # إطار الاختبار
from unittest.mock import patch  # Mock — استبدال DeepFace.verify بنتيجة وهمية ثابتة
from PIL import Image  # لتوليد صور PNG حقيقية صغيرة للاختبار
from face_verify import create_app  # App Factory لبناء تطبيق اختبار


# fixture: ابنِ تطبيق Flask اختبار جديد لكل اختبار (عزل كامل بين الاختبارات)
@pytest.fixture
def client():  # اسم الـ fixture المستخدم في كل اختبار
    app = create_app()  # ابنِ التطبيق بالإعدادات الافتراضية
    app.config["TESTING"] = True  # فعّل وضع الاختبار (أخطاء أوضح، لا سيرفر حقيقي)
    with app.test_client() as test_client:  # أنشئ test client — بيحاكي requests بدون شبكة
        yield test_client  # سلّم الـ client للاختبار، ثم نظّف بعده


# دالة مساعدة: ولّد صورة PNG حقيقية صغيرة (10×10 بيضاء) في الذاكرة — الـ API بيحتاج صورة صالحة مش ملف فاضي
def _make_image_bytes():  # ترجع BytesIO جاهز للرفع
    img = Image.new("RGB", (10, 10), color="white")  # صورة بيضاء 10×10
    buf = io.BytesIO()  # مخزن مؤقت في الذاكرة
    img.save(buf, format="PNG")  # احفظ الصورة كـ PNG في المخزن
    buf.seek(0)  # رجّع المؤشر للبداية
    return buf  # رجّع المخزن


# اختبار /health — لازم يرجع 200 و status=ok
def test_health_ok(client):  # client: الـ fixture من فوق
    response = client.get("/health")  # ابعت GET /health
    assert response.status_code == 200  # لازم 200
    assert response.get_json()["status"] == "ok"  # ولازم status تساوي ok


# اختبار الصفحة الرئيسية GET / — لازم ترجع 200 و HTML فيه الكاميرا والـ liveness (مش 404)
def test_home_page_returns_200_with_camera(client):  # client: الـ fixture
    response = client.get("/")  # ابعت GET /
    assert response.status_code == 200  # لازم 200 — الجذر مينفعش يبقى Not Found
    html = response.get_data(as_text=True)  # خد الـ HTML كنص
    assert "Face Verify API" in html  # العنوان لازم يكون موجود
    assert "/api/v1/liveness" in html  # لازم الصفحة تنادي endpoint الـ liveness
    assert "/apidocs" in html  # ولازم فيها لينك للـ Swagger


# اختبار /api/v1/models — المحرك السريع الافتراضي لازم يرجع SFace + YuNet
def test_models_lists_arcface(client):  # client: الـ fixture
    response = client.get("/api/v1/models")  # ابعت GET /api/v1/models
    assert response.status_code == 200  # لازم 200
    data = response.get_json()  # خد الـ JSON
    assert data["engine"] == "opencv"  # المحرك الافتراضي لازم يكون opencv السريع
    assert "SFace" in data["models"]  # SFace لازم يكون في القايمة
    assert data["default_model"] == "SFace"  # والافتراضي لازم يكون SFace
    assert data["default_detector"] == "YuNet"  # والكاشف الافتراضي YuNet


# اختبار /verify بدون صور — لازم يرجع 400
def test_verify_missing_images_returns_400(client):  # client: الـ fixture
    response = client.post("/api/v1/verify", data={})  # ابعت POST فاضي بدون ملفات
    assert response.status_code == 400  # لازم 400
    assert "image1" in response.get_json()["error"]  # والرسالة تذكر أن الصور مطلوبة


# اختبار /verify بصورة واحدة فقط — لازم يرجع 400
def test_verify_one_image_returns_400(client):  # client: الـ fixture
    data = {"image1": (_make_image_bytes(), "a.png")}  # صورة واحدة فقط
    response = client.post("/api/v1/verify", data=data, content_type="multipart/form-data")  # ابعتها
    assert response.status_code == 400  # لازم 400 — الصورة التانية ناقصة


# اختبار /verify بنجاح مع Mock — DeepFace الحقيقية مش هتشتغل هنا، بنستبدلها بنتيجة ثابتة
def test_verify_same_person_mocked(client):  # client: الـ fixture
    fake_result = {  # النتيجة الوهمية اللي المحرك السريع هيرجعها
        "is_same_person": True,  # نفس الشخص
        "similarity_percentage": 87.5,  # نسبة تشابه 87.5%
        "cosine_score": 0.8,  # cosine عالي يعني تشابه عالي
        "distance": 0.2,  # مسافة صغيرة (1 - cosine)
        "threshold": 0.363,  # حد SFace الرسمي
        "model": "SFace",  # الموديل السريع
        "detector_backend": "YuNet",  # محرك الكشف السريع
        "distance_metric": "cosine",  # المقياس
    }  # نهاية النتيجة الوهمية
    data = {"image1": (_make_image_bytes(), "a.png"), "image2": (_make_image_bytes(), "b.png")}  # صورتين وهميتين صالحتين
    with patch("face_verify.routes.verify_routes.verify_faces_fast", return_value=fake_result), patch("face_verify.routes.verify_routes.warmup_fast_models", return_value=None):  # استبدل المحرك السريع والتسخين مؤقتاً — الاختبار بدون تحميل موديل حقيقي
        response = client.post("/api/v1/verify", data=data, content_type="multipart/form-data")  # ابعت الطلب
    assert response.status_code == 200  # لازم 200
    body = response.get_json()  # خد الـ JSON
    assert body["is_same_person"] is True  # لازم نفس الشخص
    assert body["similarity_percentage"] == 87.5  # ولازم النسبة 87.5
    assert body["model"] == "SFace"  # ولازم الموديل يكون SFace السريع


# اختبار /verify مع threshold مش رقم — لازم يرجع 400
def test_verify_bad_threshold_returns_400(client):  # client: الـ fixture
    data = {"image1": (_make_image_bytes(), "a.png"), "image2": (_make_image_bytes(), "b.png"), "threshold": "abc"}  # threshold نص مش رقم
    response = client.post("/api/v1/verify", data=data, content_type="multipart/form-data")  # ابعت الطلب
    assert response.status_code == 400  # لازم 400
