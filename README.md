# مساعدي الذكي: نسخة الاستضافة (Streamlit Cloud + Groq)

ارفع ملفاتك (PDF / DOCX / TXT / MD) واسأل. التقنيات: Multi-Query + RRF ← Self-RAG (LangGraph).

## النشر (مرة واحدة)

### 1) مفتاح Groq
سجّل في https://console.groq.com ← API Keys ← Create API Key، وانسخ المفتاح.

### 2) GitHub
1. أنشئ repository جديد (مثلًا `smart-assistant`)، يفضّل **Public** (النسخة المجانية من Streamlit بتشتغل مع الـ public بسهولة).
2. ارفع **كل محتويات** الفولدر ده (`app.py`, `rag_core.py`, `requirements.txt`, `.streamlit/config.toml`, `.gitignore`) على الـ repo.
   (من الموقع: Add file ← Upload files. تأكد إن فولدر `.streamlit` اترفع.)
   ⚠️ متحطش المفتاح في الكود أو في الـ repo أبدًا.

### 3) Streamlit Community Cloud
1. ادخل https://share.streamlit.io وسجّل بحساب GitHub.
2. Create app ← اختار الـ repo ← Branch: `main` ← Main file path: `app.py`.
3. Advanced settings:
   - Python version: **3.12** (أو 3.11).
   - Secrets (الصق ده بعد ما تحط مفتاحك):
     ```toml
     GROQ_API_KEY = "gsk_xxxxxxxxxxxxxxxx"
     APP_PASSWORD = "اختار-كلمة-سر"   # اختياري: بيمنع أي حد يستهلك الـ API بتاعك
     ```
4. Deploy. أول تشغيل بياخد كام دقيقة لتثبيت الحزم، وأول فهرسة بتحمّل موديل الـ embeddings.
5. هتاخد لينك ثابت `https://<اسم>.streamlit.app` تبعته لأي حد.

## ملاحظات
- **"يفضل شغال":** على النسخة المجانية التطبيق بينام لو محدش فتحه فترة طويلة (حوالي 12 ساعة)، وأي حد يفتح اللينك بيصحّيه بضغطة زر في ثواني. مفيش استضافة مجانية 24/7 فعليًا.
- موديلات Groq بتتغير. الافتراضي `openai/gpt-oss-120b` (للإجابة) و`openai/gpt-oss-20b` (للباقي). لو ظهر خطأ موديل، غيّرهم من Secrets بدون تعديل الكود:
  ```toml
  GROQ_MODEL_MAIN = "اسم-الموديل"
  GROQ_MODEL_FAST = "اسم-الموديل"
  ```
  والأسماء الحالية في https://console.groq.com/docs/models
- الحد المجاني لـ Groq محدود (طلبات في الدقيقة/اليوم). كل سؤال بيعمل حوالي 8 طلبات داخلية، فلو كذا شخص سألوا في نفس الوقت ممكن يظهر خطأ "حد الاستخدام" ويتعاد بعد دقيقة.
- كل زائر له فهرس منفصل في الذاكرة، ومفيش ملفات بتتحفظ. بس أجزاء منها بتتبعت لـ Groq، فمتحطش ملفات حساسة.
- الـ re-ranking مقفول هنا (تقيل على السيرفر المجاني). فعّله بـ `RERANK_MODEL` في Secrets لو نقلت لسيرفر أقوى.
