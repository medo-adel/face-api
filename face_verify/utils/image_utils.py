# image_utils.py — التحقق من الصور المرفوعة وحفظها مؤقتاً بشكل آمن
import os  # عمليات نظام الملفات والمسارات
import tempfile  # إنشاء ملفات مؤقتة تُحذف بعد الاستخدام
from werkzeug.utils import secure_filename  # تنظيف اسم الملف من أي محاولة Path Traversal
from werkzeug.datastructures import FileStorage  # نوع ملف Flask المرفوع
from PIL import Image  # Pillow — للتأكد أن الملف فعلاً صورة صالحة وليس مجرد امتداد مزيف


# دالة التحقق من امتداد الملف — ترجع True فقط لو الامتداد ضمن المسموح
def allowed_file(filename: str, allowed_extensions: set) -> bool:  # filename: اسم الملف، allowed_extensions: الصيغ المقبولة
    if not filename or "." not in filename:  # لو مفيش اسم أو مفيش نقطة (مفيش امتداد أصلاً)
        return False  # ارفض فوراً
    ext = filename.rsplit(".", 1)[1].lower()  # خد الجزء بعد آخر نقطة وحوّله لحروف صغيرة
    return ext in allowed_extensions  # True لو الامتداد موجود في المجموعة المسموحة


# دالة التحقق الكامل من ملف مرفوع — الحجم + الامتداد + أن المحتوى صورة حقيقية
def validate_image_file(file: FileStorage, allowed_extensions: set, max_bytes: int) -> str | None:  # ترجع رسالة خطأ أو None لو سليم
    if file is None or file.filename == "":  # لو مفيش ملف أصلاً أو اسمه فاضي
        return "No file uploaded"  # رسالة خطأ واضحة بالإنجليزية (الـ API بيرجع إنجليزي، والشرح في README عربي)
    if not allowed_file(file.filename, allowed_extensions):  # لو الامتداد مش مسموح
        return f"Unsupported file type. Allowed: {', '.join(sorted(allowed_extensions))}"  # اذكر الصيغ المسموحة في الرسالة
    file.seek(0, os.SEEK_END)  # حرّك مؤشر القراءة لنهاية الملف عشان نعرف حجمه
    size = file.tell()  # حجم الملف بالبايت = موضع المؤشر الحالي
    file.seek(0)  # رجّع المؤشر للبداية عشان القراءة اللاحقة تبدأ من أول الملف
    if size == 0:  # لو الملف فاضي تماماً
        return "Empty file"  # ارفض الملف الفارغ
    if size > max_bytes:  # لو الحجم أكبر من الحد المسموح
        return f"File too large. Max {max_bytes // (1024 * 1024)}MB"  # اذكر الحد في الرسالة
    try:  # جرّب تفتح الملف كصورة فعلاً
        img = Image.open(file.stream)  # افتح الـ stream كصورة Pillow
        img.verify()  # verify() بتقرأ الهيدر وتتأكد أن الصورة سليمة بدون تحميلها كاملة في الذاكرة
    except Exception:  # لو Pillow مقدرتش تفتحه يبقى مش صورة حقيقية
        return "Invalid image file"  # ارفض الملف
    finally:  # في كل الأحوال
        file.seek(0)  # رجّع المؤشر للبداية لأن verify() حرّكته
    return None  # None تعني: الملف سليم، مفيش خطأ


# دالة حفظ الملف المرفوع في ملف مؤقت على القرص — DeepFace بيحتاج مسار ملف مش Bytes في الذاكرة
def save_temp_file(file: FileStorage) -> str:  # ترجع مسار الملف المؤقت
    suffix = os.path.splitext(secure_filename(file.filename))[1].lower() or ".jpg"  # خد الامتداد بعد تنظيف الاسم، أو .jpg لو مفيش
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)  # أنشئ ملف مؤقت لا يُحذف تلقائياً (هنحذفه يدوياً بعد المقارنة)
    try:  # جرّب الكتابة
        file.save(tmp.name)  # احفظ محتوى الملف المرفوع في المسار المؤقت
    finally:  # في كل الأحوال
        tmp.close()  # اقفل مقبض الملف المؤقت
    return tmp.name  # رجّع المسار عشان DeepFace يستخدمه


# دالة حذف ملف مؤقت بأمان — تتجاهل الخطأ لو الملف اتحذف أصلاً
def remove_temp_file(path: str) -> None:  # path: مسار الملف المراد حذفه
    try:  # جرّب الحذف
        if path and os.path.exists(path):  # تأكد أن المسار موجود ومش فاضي
            os.remove(path)  # احذف الملف من القرص
    except OSError:  # لو حصل خطأ نظام (مثلاً صلاحيات)
        pass  # تجاهله — ملف مؤقت واحد مش هيضر، والأهم أن الطلب نفسه لا يفشل


# --- Audio uploads (speech endpoints) ---

AUDIO_EXTENSIONS = {"wav", "mp3", "m4a", "ogg", "opus", "flac", "webm", "mp4"}


def validate_audio_file(file: FileStorage, max_bytes: int) -> str | None:
    """Validate an uploaded audio file by extension and size (decoder checks content)."""
    if file is None or file.filename == "":
        return "No file uploaded"
    if not allowed_file(file.filename, AUDIO_EXTENSIONS):
        return f"Unsupported audio type. Allowed: {', '.join(sorted(AUDIO_EXTENSIONS))}"
    file.seek(0, os.SEEK_END)
    size = file.tell()
    file.seek(0)
    if size == 0:
        return "Empty file"
    if size > max_bytes:
        return f"File too large. Max {max_bytes // (1024 * 1024)}MB"
    return None
