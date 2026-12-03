import hmac
import os
import tempfile
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="مساعدي الذكي", page_icon="🤖", layout="centered")


def secret(name):
    try:
        return st.secrets[name]
    except Exception:
        return os.environ.get(name)


# المفاتيح لازم تتحط قبل استيراد rag_core
for k in ("GROQ_API_KEY", "GROQ_MODEL_MAIN", "GROQ_MODEL_FAST"):
    if v := secret(k):
        os.environ[k] = str(v)

import rag_core as rc  # noqa: E402

st.markdown("<style>.stApp{direction:rtl;text-align:right} pre,code{direction:ltr;text-align:left}</style>",
            unsafe_allow_html=True)
st.title("🤖 مساعدي الذكي")
st.caption("ارفع ملفاتك (PDF / DOCX / TXT / MD) واسألني عنها. الإجابات من الملفات بس، ومع المصدر.")

ss = st.session_state
ss.setdefault("vs", None)
ss.setdefault("messages", [])
ss.setdefault("auth", False)

if not os.environ.get("GROQ_API_KEY"):
    st.error("GROQ_API_KEY مش متضاف في الـ Secrets. راجع خطوات النشر في README.")
    st.stop()

# كلمة سر اختيارية (لو ضفت APP_PASSWORD في Secrets) عشان محدش يستهلك الـ API بتاعك
pw = secret("APP_PASSWORD")
if pw and not ss.auth:
    entered = st.text_input("كلمة السر", type="password")
    if entered and hmac.compare_digest(str(entered), str(pw)):
        ss.auth = True
        st.rerun()
    st.stop()

STEP_LABELS = {"retrieve": "🔎 بدوّر في الملفات", "grade_documents": "🧪 بفحص صلة النتائج",
               "transform_query": "✏️ بعيد صياغة السؤال", "generate": "✍️ بكتب الإجابة",
               "give_up": "⚠️ مفيش معلومات كافية"}
MAX_FILES = 5

with st.sidebar:
    st.header("📁 الملفات")
    files = st.file_uploader("ارفع ملفاتك (لحد 5)", type=[e.strip(".") for e in rc.SUPPORTED],
                             accept_multiple_files=True)
    if files and len(files) > MAX_FILES:
        st.warning(f"هاخد أول {MAX_FILES} ملفات بس.")
        files = files[:MAX_FILES]
    if st.button("ابني الفهرس", type="primary", disabled=not files):
        with st.spinner("بقرا الملفات وببني الفهرس... (أول مرة بتاخد وقت أطول لتحميل الموديل)"):
            tmp = Path(tempfile.mkdtemp())
            paths = []
            for f in files:
                p = tmp / Path(f.name).name
                p.write_bytes(f.getvalue())
                paths.append(p)
            ss.vs, report, truncated = rc.build_index(paths)
            ss.messages = []
        for name, n, chars in report:
            st.write(f"{'✅' if chars else '⚠️ فاضي'} {name}: {n} صفحة، {chars:,} حرف")
        if truncated:
            st.warning("الملفات كبيرة، اتفهرس جزء منها بس.")
        if ss.vs is None:
            st.error("مفيش نص قابل للقراءة (ممكن الملفات سكان/صور).")
    if ss.vs is not None:
        st.success("الفهرس جاهز، اسأل 👇")
    st.caption("ملفاتك بتتعالج في جلستك بس ومش بتتحفظ. وبتتبعت أجزاء منها لخدمة Groq للإجابة، "
               "فمترفعش ملفات حساسة.")

for m in ss.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander("المصادر"):
                for s in m["sources"]:
                    st.markdown(f"**{s['label']}**\n\n{s['text']}")

if q := st.chat_input("اكتب سؤالك عن الملفات..."):
    ss.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        srcs = []
        if ss.vs is None:
            ans = "ارفع ملفاتك من القايمة الجانبية واضغط **ابني الفهرس** الأول."
            st.markdown(ans)
        else:
            state = {"documents": [], "generation": ""}
            try:
                with st.status("بفكر...", expanded=False) as status:
                    for node, update in rc.stream_ask(q, ss.vs):
                        state.update(update)
                        status.update(label=STEP_LABELS.get(node, node))
                    status.update(label="خلصت", state="complete")
                ans = state["generation"]
            except Exception as e:  # غالبًا حد الاستخدام أو اسم موديل
                ans = "حصل خطأ أثناء الإجابة، غالبًا حد الاستخدام المجاني. جرّب تاني بعد دقيقة."
                st.error(ans)
                with st.expander("تفاصيل الخطأ"):
                    st.code(f"{type(e).__name__}: {e}")
            else:
                st.markdown(ans)
                if ans != rc.NO_ANSWER:
                    srcs = [{"label": d.metadata["source"] + (f" - ص {d.metadata['page']}" if d.metadata.get("page") else ""),
                             "text": d.page_content[:600]} for d in state["documents"]]
                    if srcs:
                        with st.expander("المصادر"):
                            for s in srcs:
                                st.markdown(f"**{s['label']}**\n\n{s['text']}")
    ss.messages.append({"role": "assistant", "content": ans, "sources": srcs})
