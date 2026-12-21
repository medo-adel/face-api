# config.py — كل إعدادات المشروع في مكان واحد (تتغير من Environment Variables بدون تعديل الكود)
import os  # مكتبة النظام لقراءة متغيرات البيئة


class Config:  # كلاس الإعدادات الرئيسي — Flask بيقرأ منه عن طريق app.config.from_object
    # محرك المقارنة الافتراضي — "opencv" هو السريع (YuNet + SFace، أقل من ثانية)، و "deepface" هو القديم البطيء (ArcFace + TensorFlow)
    FACE_ENGINE = os.environ.get("FACE_ENGINE", "opencv")  # قراءة FACE_ENGINE أو opencv كافتراضي
    # حد الـ cosine لمحرك OpenCV السريع — 0.363 هو الحد الرسمي من OpenCV لـ SFace (LFW 99.60%)
    FAST_COSINE_THRESHOLD = float(os.environ.get("FAST_COSINE_THRESHOLD", "0.363"))  # قراءة الحد أو 0.363
    # حد الـ live للـ Passive Anti-Spoofing — 0.90 قاسي بس عملي: وجوه حقيقية 0.94-0.996 عدّت، وشاشة 0.003 اترفضت
    LIVENESS_THRESHOLD = float(os.environ.get("LIVENESS_THRESHOLD", "0.90"))  # قراءة الحد أو 0.90
    # صلاحية التحدي العشوائي (Active) بالثواني — 60 ثانية وبعدها لازم تحدي جديد
    CHALLENGE_TTL_SECONDS = int(os.environ.get("CHALLENGE_TTL_SECONDS", "60"))  # قراءة الصلاحية أو 60
    # الـ origins المسموح لها تنادي الـ API من المتصفح — "*" افتراضياً للتطوير المحلي، وفي الإنتاج حط دومين صفحتك بس
    CORS_ORIGINS = os.environ.get("CORS_ORIGINS", "*")  # قراءة CORS_ORIGINS أو "*" كافتراضي
    # اسم موديل التعرف على الوجوه الافتراضي — ArcFace هو الأدق والمتوازن، ويمكن تغييره لـ Facenet512 من .env
    FACE_MODEL = os.environ.get("FACE_MODEL", "ArcFace")  # قراءة FACE_MODEL من البيئة أو ArcFace كافتراضي
    # محرك كشف الوجوه — retinaface أدق من opencv و mtcnn في الوش المايل والإضاءة الضعيفة
    DETECTOR_BACKEND = os.environ.get("DETECTOR_BACKEND", "retinaface")  # قراءة DETECTOR_BACKEND أو retinaface
    # مقياس المسافة بين الـ embeddings — cosine هو الأنسب لـ ArcFace و Facenet512
    DISTANCE_METRIC = os.environ.get("DISTANCE_METRIC", "cosine")  # قراءة DISTANCE_METRIC أو cosine
    # هل نسخّن الموديل عند بدء السيرفر؟ — 1 يعني تحميله فوراً (أول طلب هيكون سريع)، 0 يعني تحميله عند أول طلب
    # الافتراضي 1 هنا لأن تحميل YuNet+SFace سريع (أقل من ثانية) — عكس ArcFace اللي تحميله دقائق
    WARMUP_MODEL = os.environ.get("WARMUP_MODEL", "1") == "1"  # تحويل القيمة النصية إلى True/False
    # أقصى حجم مسموح لكل صورة بالبايت — 5 ميجا كافية لصورة وجه عالية الجودة وتمنع إغراق السيرفر
    MAX_IMAGE_SIZE_MB = int(os.environ.get("MAX_IMAGE_SIZE_MB", "5"))  # قراءة الحد وتحويله لرقم صحيح
    MAX_IMAGE_SIZE_BYTES = MAX_IMAGE_SIZE_MB * 1024 * 1024  # تحويل الميجا إلى بايت للمقارنة الفعلية
    # الصيغ المسموح بها فقط — نرفض أي ملف غير صورة حتى لو امتداده مزيف
    ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}  # مجموعة الصيغ المقبولة
    # حد Flask نفسه لحجم الطلب الكلي — لازم يكفي أكبر ملف صوت + صور في طلب واحد
    MAX_CONTENT_LENGTH = int(os.environ.get("MAX_CONTENT_LENGTH_MB", "32")) * 1024 * 1024
    # أقصى حجم لملف الصوت الواحد (تسجيل كلام) بالميجا
    MAX_AUDIO_SIZE_MB = int(os.environ.get("MAX_AUDIO_SIZE_MB", "25"))
    MAX_AUDIO_SIZE_BYTES = MAX_AUDIO_SIZE_MB * 1024 * 1024
    # مفتاح API اختياري — لو اتحط، كل طلبات /api/v1 لازم تبعت X-API-Key بنفس القيمة
    # فاضي (الافتراضي) يعني بدون مصادقة — مناسب للتطوير المحلي بس
    API_KEY = os.environ.get("API_KEY", "")
    # مسار قاعدة بيانات الأشخاص المسجلين (embeddings فقط، بدون صور)
    FACE_DB_PATH = os.environ.get("FACE_DB_PATH", "")
    # إعدادات التعرف على الكلام — small توازن كويس للعربي على CPU، و large-v3 أدق بس أتقل
    WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "small")
    WHISPER_DEVICE = os.environ.get("WHISPER_DEVICE", "cpu")
    # إعدادات تحويل النص لكلام — piper (صوت عصبي محلي) أو espeak (احتياطي خفيف)
    # STT: auto = Groq-hosted Whisper when GROQ_API_KEY is set, else local.
    STT_BACKEND = os.environ.get("STT_BACKEND", "auto")
    GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
    GROQ_WHISPER_MODEL = os.environ.get("GROQ_WHISPER_MODEL", "whisper-large-v3")
    # TTS: edge on Vercel (Piper cannot run serverless), piper elsewhere.
    TTS_BACKEND = os.environ.get(
        "TTS_BACKEND", "edge" if os.environ.get("VERCEL") else "piper"
    )
    EDGE_TTS_VOICE = os.environ.get("EDGE_TTS_VOICE", "ar-EG-SalmaNeural")
    PIPER_VOICE = os.environ.get("PIPER_VOICE", "ar_JO-kareem-medium")
    # هل نفعّل وضع الـ Debug؟ — لازم يكون 0 في الإنتاج لأنه يعرض تفاصيل الأخطاء
    DEBUG = os.environ.get("FLASK_DEBUG", "0") == "1"  # قراءة FLASK_DEBUG وتحويلها لـ True/False
    # بورت التشغيل الافتراضي — 5000 هو بورت Flask التقليدي
    PORT = int(os.environ.get("PORT", "5000"))  # قراءة PORT أو 5000
    # عنوان الاستماع — 0.0.0.0 يعني السيرفر متاح من أي جهاز على الشبكة (مطلوب داخل Docker)
    HOST = os.environ.get("HOST", "0.0.0.0")  # قراءة HOST أو 0.0.0.0
