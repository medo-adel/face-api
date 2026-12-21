# Face Verify API — التحقق من الوجه بصورتين (النسخة السريعة) + Anti-Spoofing كامل

مشروع Python كامل: **Flask + Flasgger (Swagger) + YuNet + SFace (OpenCV DNN) + MiniFASNetV2-SE (Anti-Spoofing)**.
بتبعت صورتين للـ endpoint، ويرجع `true/false` + نسبة التشابه % — في **أقل من ثانية**، وبعد ما يتأكد أن الصورة لشخص حقيقي مش صورة مطبوعة أو شاشة.

## Anti-Spoofing الكامل (Passive + Active) — جديد

مفيش موديل واحد بيمنع 100% من الـ spoofing، فالنظام هنا **3 طبقات** لازم كلها تعدّي:

| الطبقة | إيه هي | بتمنع إيه |
|---|---|---|
| **1. Passive** | MiniFASNetV2-SE (ONNX، 1.9MB) على cropين للوجه (1.6x و 2.7x)، حد live = 0.90 | صورة مطبوعة، شاشة موبايل/تابلت (moire)، فيديو معروض على شاشة |
| **2. Active** | تحدي عشوائي لمرة واحدة (60 ثانية): لف يمين/يسار، فوق/تحت، ابتسامة — يُقاس من landmarks بتاعة YuNet | فيديو مسجل، صورة ثابتة (مش هتقدر تنفذ حركة عشوائية)، إعادة استخدام نفس الـ frames |
| **3. Secure Verify** | `POST /api/v1/verify-secure` — الـ Passive أولاً، وبعدين الـ Active لو اتبعت، وبعدين SFace | الـ spoof يترفض بـ **403 قبل المقارنة أصلاً** — مفيش تسريب لنتيجة الـ match |

### أرقام حقيقية مقاسة (نفس صور الاختبار)

| الحالة | النتيجة | الزمن |
|---|---|---|
| وجه حقيقي (man) — Passive | live **0.9958** | 0.23s أول مرة، 0.09s دافئ |
| وجه حقيقي (woman) — Passive | live **0.9372** | 0.08s |
| شاشة محاكاة (moire) — Passive | spoof **0.0042** — مرفوض | 0.11s |
| ورق محاكاة (إطار + لمعان) — Passive | spoof **0.0015** — مرفوض | 0.11s |
| نفس الصورة مرتين — Active | **مرفوض**: حركة 0.0 (المطلوب 0.06)، فرق frames 0.0 | 0.28s |
| إعادة استخدام تحدي — Active | **400** Challenge already used | — |
| verify-secure man/man | **200** verified=True، نفس الشخص 100% | 0.38s |
| verify-secure spoof كـ image2 | **403** spoof_detected — قبل المقارنة | 0.03s |
| verify-secure man/woman | **200** verified=True، بس is_same_person=False 35.12% | 0.32s |
| pytest | **26/26 passed** | 0.67s |

> **حدود صادقة، لازم تعرفها قبل الإنتاج:**
> - محاكاة الطباعة الضعيفة (halftone خفيف بيتمسح عند تصغير الصورة لـ 128) عدّت من الـ Passive بـ 0.96 — الـ Passive لوحده مش كفاية للورق النظيف، والـ Active هو اللي بيوقفه (ورقة مش هتلف راسها). عشان كده استخدم `verify-secure` مع تحدي دايماً في الأبلكيشن.
> - الـ blink مش من التحديات لأن YuNet بيدي مركز العين بس ومفيش قياس موثوق لفتح/قفل العين — التحديات المتاحة: لف يمين/يسار، فوق/تحت، ابتسامة.
> - التحديات بتتخزن في الذاكرة — لو السيرفر اتعمل restart بتضيع، ولو فيه أكتر من worker لازم Redis.
> - قناع سيليكون 3D عالي الجودة و deepfake injection (فيديو مزيف يتحقن بدل الكاميرا) ممكن يعدوا من أي نظام RGB عادي — الحل التجاري المعتمد ISO 30107-3 (FaceTec / iProov) هو الضمان الوحيد لمستوى البنك.
> - **أهم نقطة:** الـ endpoint بيقبل صور مرفوعة، فالـ Anti-Spoofing الحقيقي لازم الصور تيجي من كاميرا حية في الأبلكيشن نفسه، مش ملف من أي حتة.

### تدفق الأبلكيشن الصح

```
1. POST /api/v1/liveness/challenge  →  {challenge_id, action: "turn_right", instruction_ar: "لف راسك لليمين"}
2. المستخدم ينفذ الحركة قدام الكاميرا، الأبلكيشن يبعت frame_start + frame_end
3. POST /api/v1/liveness/verify-active  →  {passed: true}  (لو false، اطلب تحدي جديد)
4. POST /api/v1/verify-secure  (image1=المرجع، image2=السيلفي، challenge_id)  →  verified + match
```

## ليه النسخة السريعة؟ (المشكلة والحل)

النسخة الأولى كانت DeepFace + Facenet512 + RetinaFace + TensorFlow، وأول request خد **35.31 ثانية** في Postman — مش مقبول لأبلكيشن.
المحرك السريع الجديد بيستخدم نفس الصورتين ونفس شكل الرد، بس:
- **YuNet** للكشف (232KB) + **SFace** للتعرف (37MB) — بدل ArcFace 137MB + RetinaFace 119MB + TensorFlow 2.8GB.
- **بدون TensorFlow وبدون DeepFace** — بيئة الـ venv نزلت من 2.8GB إلى 263MB.
- الموديلين بيتحملوا مرة واحدة عند الـ startup (warmup)، فكل request بعد كده detect + embedding بس.

### أرقام حقيقية (مقاسة على نفس الصور، CPU)

| الحالة | DeepFace Facenet512 | YuNet + SFace (الجديد) |
|---|---|---|
| نفس الشخص (man/man) | True 100% | True 100%، cosine 1.0 |
| شخصين مختلفين (man/woman) | False | False 35.12%، cosine 0.1734 |
| زمن أول request | **35.31s** | **0.24s** عبر HTTP |
| زمن الطلب الدافئ | — | **0.09 - 0.12s** عبر HTTP |
| pytest | 12 passed | **18 passed في 1.65s** |

> **ملحوظة:** YuNet هو الـ detector و SFace هو الـ recognizer و OpenCV هو المحرك اللي بيشغل الاتنين (ملفات ONNX). فـ "YuNet+SFace" و "SFace+OpenCV" نفس الحاجة، مش اختيارين.

## التشغيل السريع (المحرك السريع — الافتراضي)

```bash
# 1. أنشئ بيئة افتراضية
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 2. ثبّت المكتبات (خفيفة — مفيش TensorFlow)
pip install -r requirements.txt

# 3. نزّل الموديلين مرة واحدة (37MB — مش مضمّنين في الـ zip)
python scripts/download_models.py
# وموديل الـ Anti-Spoofing (1.9MB — مش مضمّن في الـ zip)
python scripts/download_liveness_model.py

# 4. شغّل السيرفر (بيسخّن الموديلين تلقائياً عند التشغيل)
python app.py
```

افتح Swagger: **http://localhost:5000/apidocs** — جرّب الـ endpoint من المتصفح مباشرة (Upload صورتين واضغط Try it out).

> للإنتاج استخدم gunicorn بدل سيرفر التطوير:
> `gunicorn --bind 0.0.0.0:5000 --workers 2 --threads 4 --timeout 60 app:app`

## الـ Endpoints

| Endpoint | Method | الوصف |
|---|---|---|
| `/health` | GET | فحص الصحة — `{"status": "ok", "engine": "opencv", "model": "SFace"}` |
| `/api/v1/verify` | POST | قارن صورتين (multipart/form-data) — نفس العقد في المحركين |
| `/api/v1/models` | GET | المحرك الحالي والموديلات المدعومة |
| `/api/v1/liveness` | POST | Passive Anti-Spoofing — صورة واحدة → `is_live` + `live_score` |
| `/api/v1/liveness/challenge` | POST | أنشئ تحدي Active عشوائي (60 ثانية، لمرة واحدة) |
| `/api/v1/liveness/verify-active` | POST | تحقق من التحدي بـ frame_start + frame_end |
| `/api/v1/verify-secure` | POST | المقارنة الآمنة — Passive + Active (اختياري) + SFace — الـ spoof يترفض 403 |

### POST /api/v1/verify

**Form fields:**

| Field | Required | Default | الوصف |
|---|---|---|---|
| `image1` | ✅ | — | الصورة الأولى (jpg/jpeg/png/webp — max 5MB) |
| `image2` | ✅ | — | الصورة الثانية |
| `model_name` | ❌ | — | يُتجاهل في المحرك السريع، ويُستخدم فقط مع `FACE_ENGINE=deepface` |
| `detector_backend` | ❌ | — | يُتجاهل في المحرك السريع |
| `distance_metric` | ❌ | `cosine` | مقياس المقارنة |
| `threshold` | ❌ | `0.363` | حد الـ cosine المخصص (اختياري) — في المحرك السريع لازم يكون بين 0 و 1 |

**مثال cURL:**

```bash
curl -X POST http://localhost:5000/api/v1/verify \
  -F "image1=@person1.jpg" \
  -F "image2=@person2.jpg"
```

**الرد (200) — المحرك السريع:**

```json
{
  "is_same_person": true,
  "similarity_percentage": 100.0,
  "cosine_score": 1.0,
  "distance": 0.0,
  "threshold": 0.363,
  "model": "SFace",
  "detector_backend": "YuNet",
  "distance_metric": "cosine"
}
```

**الأخطاء:**

| Code | المعنى |
|---|---|
| 400 | صورة ناقصة / نوع غير مدعوم / threshold مش رقم أو خارج النطاق |
| 413 | الملف أكبر من الحد |
| 422 | مفيش وش في واحدة من الصور |
| 500 | خطأ داخلي (التفاصيل في الـ logs) — مثلاً الموديلين مش منزلين، شغّل `download_models.py` |

## معادلة نسبة التشابه — المحرك السريع

في SFace العكس عن DeepFace: الـ **cosine كل ما زاد كل ما التشابه زاد** (1.0 تطابق تام).
الحد الرسمي من OpenCV هو **0.363** (LFW accuracy 99.60%)، والمعادلة:

```
lower = 2 × 0.363 - 1 = -0.274
similarity = (cosine - lower) / (1 - lower) × 100
```

- `cosine = 1.0` ← تطابق تام ← **100%**
- `cosine = 0.363` ← الحد الفاصل ← **50%** (فوق 50% = نفس الشخص)
- `cosine = -0.274` ← اختلاف تام ← **0%**

الـ `distance` في الرد = `1 - cosine` عشان يفضل متوافق مع معنى distance في النسخة القديمة (أقل = أكثر تشابهاً).

## الإعدادات (.env)

انسخ `.env.example` إلى `.env` وعدّل:

```
FACE_ENGINE=opencv              # opencv = السريع الافتراضي | deepface = القديم البطيء
FAST_COSINE_THRESHOLD=0.363     # حد SFace الرسمي
LIVENESS_THRESHOLD=0.90         # حد الـ live للـ Passive — 0.90 قاسي بس عملي (وجوه حقيقية 0.94-0.996 عدّت)
CHALLENGE_TTL_SECONDS=60        # صلاحية التحدي العشوائي بالثواني
WARMUP_MODEL=1                  # 1 = حمّل الموديلين عند التشغيل (أقل من ثانية)
MAX_IMAGE_SIZE_MB=5
PORT=5000
```

## الاختبارات

```bash
pip install pytest
pytest -v
```

26 اختبار: معادلة DeepFace (6) + معادلة SFace cosine (6) + الـ API كامل (6) + الـ Anti-Spoofing (8: حد الـ live، مقاييس الحركة، التحدي، المسار الناجح، المنتهي، المجهول) مع Mock — سريعة وبدون إنترنت أو تحميل موديلات.
اختبار حقيقي بالموديلات (بعد `download_models.py` + `download_liveness_model.py`):
```bash
python scripts/real_verify_fast.py
# man/man cold 0.35s True 100% | man/man warm 0.12s True 100% | man/woman warm 0.12s False 35.12%
python scripts/real_liveness_test.py
# man live 0.9958 | woman live 0.9372 | screen-sim spoof 0.0042 | print-sim spoof 0.0015
```

## المحرك القديم (DeepFace — للتوافق فقط)

لو عايز ترجع للمحرك القديم لأي سبب:
```bash
pip install -r requirements-deepface.txt
FACE_ENGINE=deepface python app.py
```
هيستخدم ArcFace + RetinaFace + TensorFlow، وهيحتاج `tf-keras` (موجود في `requirements-deepface.txt`)، وأول request هياخد وقت طويل لتحميل الموديلات (~250MB في `~/.deepface`).

## Docker

```bash
docker build -t face-verify-api .
docker run -p 5000:5000 face-verify-api
```
ملحوظة: الـ Dockerfile الحالي بيبني المحرك السريع، والموديلات بتنزل عند التشغيل الأول عبر `download_models.py` — أو انسخ مجلد `models/` في الصورة لو عايزها جاهزة.

## بنية المشروع

```
face-verify-api/
├── app.py                          # نقطة التشغيل (warmup حسب المحرك)
├── config.py                       # FACE_ENGINE + كل الإعدادات من Environment Variables
├── requirements.txt                # المحرك السريع (OpenCV — الافتراضي)
├── requirements-deepface.txt       # المحرك القديم (DeepFace — اختياري)
├── pytest.ini                      # testpaths = tests
├── Dockerfile
├── models/                         # YuNet + SFace + MiniFASNet .onnx (تنزيل عبر download_*.py — مش في الـ zip)
├── face_verify/
│   ├── __init__.py                 # App Factory + Swagger template
│   ├── services/
│   │   ├── fast_face_service.py    # المحرك السريع: YuNet + SFace + cosine 0.363
│   │   ├── face_service.py         # المحرك القديم: DeepFace.verify + معادلة distance
│   │   ├── liveness_service.py     # Passive: MiniFASNetV2-SE (cropين 1.6x/2.7x، حد live 0.90)
│   │   └── challenge_service.py    # Active: تحدي عشوائي لمرة واحدة + قياس الحركة من YuNet landmarks
│   ├── routes/
│   │   ├── verify_routes.py        # POST /api/v1/verify + GET /api/v1/models (يختار المحرك من FACE_ENGINE)
│   │   ├── liveness_routes.py      # POST /liveness + /liveness/challenge + /liveness/verify-active + /verify-secure
│   │   └── health_routes.py        # GET /health
│   └── utils/image_utils.py        # التحقق من الصور + الحفظ المؤقت الآمن
├── scripts/
│   ├── download_models.py          # تنزيل YuNet + SFace مرة واحدة
│   ├── download_liveness_model.py  # تنزيل MiniFASNetV2-SE مرة واحدة (من GitHub Releases)
│   ├── real_verify_fast.py         # اختبار حقيقي للمحرك السريع مع قياس الوقت
│   ├── real_liveness_test.py       # اختبار حقيقي للـ Passive (حقيقي vs شاشة/ورق محاكاة)
│   ├── real_verify_deepface.py     # اختبار حقيقي للمحرك القديم
│   └── test-images/                # man.jpg / woman.jpg / spoof_screen.jpg / spoof_print.jpg للاختبار
└── tests/
    ├── test_fast_face_service.py   # اختبارات معادلة cosine
    ├── test_face_service.py        # اختبارات معادلة DeepFace distance
    ├── test_liveness.py            # اختبارات الـ Anti-Spoofing (حد live، حركة، تحدي، مسار ناجح/منتهي)
    └── test_api.py                 # اختبارات الـ API مع Mock
```

## الخطوة الجاية (اقتراح)

الـ Anti-Spoofing خلص. الخطوة الجاية اللي تستاهل: **تكامل Ionic** — صفحة في الأبلكيشن بتاعك تفتح الكاميرا الحية، تعرض التحدي العشوائي، تلتقط الـ frames، وتبعتها لـ `/verify-secure` — عشان الصور تيجي من كاميرا حقيقية مش من ملف مرفوع، وده الشرط اللي بدونه الـ Anti-Spoofing كله مالوش لازمة.

---

## Shared AI Endpoints — وجه + صوت (جديد)

نفس الخدمة بقت Shared API فيها كل الـ endpoints دي، وكلها **محلية ومجانية** (مفيش APIs مدفوعة):

| Endpoint | Method | الوصف |
| --- | --- | --- |
| `/api/v1/capabilities` | GET | قائمة الـ endpoints وحالة محركات الصوت |
| `/api/v1/faces/detect` | POST | كشف الوجوه + landmarks + تحذيرات جودة (blur/إضاءة/زاوية) |
| `/api/v1/faces/enroll` | POST | تسجيل شخص بصورة أو أكثر (`person_id` + `images`) — بيتحفظ embedding بس، مش الصورة |
| `/api/v1/faces/persons` | GET / DELETE | قائمة المسجلين / حذف شخص وبياناته |
| `/api/v1/faces/identify` | POST | التعرف على وجه من قائمة المسجلين (1:N) — `recognized=false` يعني شخص غير معروف |
| `/api/v1/speech/transcribe` | POST | تحويل صوت لنص: Groq Whisper Large v3 لو `GROQ_API_KEY` موجود، أو faster-whisper محلياً (VAD شغال، وبدون repetition loop) |
| `/api/v1/speech/synthesize` | POST | تحويل نص لصوت: Edge TTS بصوت مصري على Vercel، أو Piper WAV محلياً (espeak كاحتياطي) — الأرقام بتتحول لكلمات عربي قبل النطق |
| `/api/v1/text/normalize` | POST | تطبيع نص عربي لغرض `wer` أو `tts` |
| `/api/v1/evaluation/wer` | POST | حساب Word Error Rate بتطبيع عربي صحيح: `كَتَبَ` ضد `كتب` = صفر أخطاء، مش 3 |
| `/api/v1/identity/check` | POST | فحص هوية مجمّع: Liveness الأول (الـ spoof يترفض 403 قبل المقارنة)، ثم التعرف، ثم جملة منطوقة اختيارية |

### تشغيل الصوت

**على Vercel (من غير كارت):** الصوت بيشتغل بطلبات شبكة خفيفة بدل الموديلات
المحلية — الـ transcribe عن طريق Groq (Whisper Large v3، مجاني من غير كارت
من console.groq.com) والـ synthesize عن طريق Edge TTS بصوت مصري
(`ar-EG-SalmaNeural`). المطلوب بس: إضافة `GROQ_API_KEY` في
Vercel → Project Settings → Environment Variables ثم إعادة النشر.
حدود Groq المجانية وقت الكتابة: ~8 ساعات صوت/يوم و20 طلب/دقيقة و25MB للملف.
Edge TTS خدمة غير رسمية ممكن تتغير أو تقف من غير إشعار، والصوت في الحالتين
بيتبعت لخدمة خارجية — للتشغيل المحلي الكامل استخدم Docker مع
`STT_BACKEND=local` و`TTS_BACKEND=piper`.

**محلياً / Docker:**

```bash
pip install -r requirements.txt -r requirements-speech.txt
python scripts/download_tts_voice.py   # صوت Piper العربي ar_JO-kareem-medium (~63MB)
python app.py
# أول طلب transcribe هينزّل موديل Whisper (WHISPER_MODEL=small افتراضياً، ~500MB) مرة واحدة
```

أمثلة:

```bash
curl -F person_id=ahmed -F name=Ahmed -F images=@ahmed1.jpg -F images=@ahmed2.jpg localhost:5000/api/v1/faces/enroll
curl -F image=@selfie.jpg localhost:5000/api/v1/faces/identify
curl -F audio=@voice.wav -F language=ar localhost:5000/api/v1/speech/transcribe
curl -H 'Content-Type: application/json' -d '{"text":"عندي ٥ دقائق"}' localhost:5000/api/v1/speech/synthesize -o out.wav
curl -H 'Content-Type: application/json' -d '{"reference":"كَتَبَ","hypothesis":"كتب"}' localhost:5000/api/v1/evaluation/wer
```

### ملاحظات مهمة

- **التراخيص:** YuNet (MIT) وSFace (Apache-2.0) وMiniFASNet (Apache-2.0) وWhisper/faster-whisper (MIT) تنفع تجارياً. كود Piper نفسه GPL-3.0، وكل صوت Piper له ترخيصه — صوت `ar_JO-kareem-medium` ترخيص بيانات تدريبه مش واضح رسمياً، فلو الاستخدام تجاري راجع الـ MODEL_CARD أو اختر صوتاً آخر (`PIPER_VOICE`) أو backend آخر قبل الإطلاق.
- **الخصوصية:** الـ enroll بيحفظ embeddings في SQLite (`data/faces.db` افتراضياً) ومش بيحفظ الصور. دي بيانات بيومترية — احمِ ملف القاعدة، وفعّل `API_KEY` في الإنتاج (كل `/api/v1/*` هيطلب هيدر `X-API-Key`).
- **جودة الصوت:** Whisper `small` توازن عملي للعربي على CPU، و`large-v3` أدق بس أتقل. صوت Piper العربي فصحى/أردني، مش مصري.
- الاختبارات: `pytest -q` — 38 اختبار (القديمة + تطبيع عربي/WER + enroll/identify + routes الصوت والهوية بـ mocks).
