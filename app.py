
import hmac
import os
import tempfile
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Your Smart Assistant", page_icon="🤖", layout="centered")


def secret(name):
    try:
        return st.secrets[name]
    except Exception:
        return os.environ.get(name)


# Keys must be set before importing rag_core
for k in ("GROQ_API_KEY", "GROQ_MODEL_MAIN", "GROQ_MODEL_FAST"):
    if v := secret(k):
        os.environ[k] = str(v)

import rag_core as rc  # noqa: E402

st.markdown("<style>.stApp{direction:ltr;text-align:left} pre,code{direction:ltr;text-align:left}</style>",
            unsafe_allow_html=True)
st.title("🤖 My Smart Assistant")
st.caption("Upload your files (PDF / DOCX / TXT / MD) and ask me about them. Answers will be drawn exclusively from the files, with sources provided.")

ss = st.session_state
ss.setdefault("vs", None)
ss.setdefault("messages", [])
ss.setdefault("auth", False)

if not os.environ.get("GROQ_API_KEY"):
    st.error("GROQ_API_KEY is not configured in Secrets. Please check the deployment instructions in README.")
    st.stop()

# Optional password (add APP_PASSWORD to Secrets) to prevent unauthorized API usage
pw = secret("APP_PASSWORD")
if pw and not ss.auth:
    entered = st.text_input("Password", type="password")
    if entered and hmac.compare_digest(str(entered), str(pw)):
        ss.auth = True
        st.rerun()
    st.stop()

STEP_LABELS = {"retrieve": "🔎 Searching through files", "grade_documents": "🧪 Checking the relevance of results",
               "transform_query": "✏️ Reformulating the question", "generate": "✍️ Drafting the answer",
               "give_up": "⚠️ Not enough information"}
MAX_FILES = 5

with st.sidebar:
    st.header("📁 Your Files")
    files = st.file_uploader("Upload your files (up to 5)", type=[e.strip(".") for e in rc.SUPPORTED],
                             accept_multiple_files=True)
    if files and len(files) > MAX_FILES:
        st.warning(f"I'll take only the first {MAX_FILES} files.")
        files = files[:MAX_FILES]
    if st.button("Build the index", type="primary", disabled=not files):
        with st.spinner("Reading the files and building the index... (the first time takes longer because the model needs to be loaded)"):
            tmp = Path(tempfile.mkdtemp())
            paths = []
            for f in files:
                p = tmp / Path(f.name).name
                p.write_bytes(f.getvalue())
                paths.append(p)
            ss.vs, report, truncated = rc.build_index(paths)
            ss.messages = []
        for name, n, chars in report:
            st.write(f"{'✅' if chars else '⚠️ Empty'} {name}: {n} pages, {chars:,} characters")
        if truncated:
            st.warning("The files are too large, so only part of their content was indexed.")
        if ss.vs is None:
            st.error("No readable text found (the files might be scanned documents or images).")
    if ss.vs is not None:
        st.success("Index is ready! Start asking questions 👇")
    st.caption("Your files are processed only during your session and are not stored. Parts of them are sent to Groq to generate answers, so please don't upload sensitive files.")

for m in ss.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander("Sources"):
                for s in m["sources"]:
                    st.markdown(f"**{s['label']}**\n\n{s['text']}")

if q := st.chat_input("Ask a question about your files..."):
    ss.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        srcs = []
        if ss.vs is None:
            ans = "Please upload your files from the sidebar and click **Build the index** first."
            st.markdown(ans)
        else:
            state = {"documents": [], "generation": ""}
            try:
                with st.status("Thinking...", expanded=False) as status:
                    for node, update in rc.stream_ask(q, ss.vs):
                        state.update(update)
                        status.update(label=STEP_LABELS.get(node, node))
                    status.update(label="Done", state="complete")
                ans = state["generation"]
            except Exception as e:  # Usually a usage limit or an invalid model name
                ans = "An error occurred while generating the answer, probably due to the free usage limit. Please try again in a minute."
                st.error(ans)
                with st.expander("Error Details"):
                    st.text(f"{type(e).__name__}: {e}")
            else:
                st.markdown(ans)
                if ans != rc.NO_ANSWER:
                    srcs = [{"label": d.metadata["source"] + (f" - Page {d.metadata['page']}" if d.metadata.get("page") else ""),
                             "text": d.page_content[:600]} for d in state["documents"]]
                    if srcs:
                        with st.expander("Sources"):
                            for s in srcs:
                                st.markdown(f"**{s['label']}**\n\n{s['text']}")
    ss.messages.append({"role": "assistant", "content": ans, "sources": srcs})
