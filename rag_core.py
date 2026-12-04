"""RAG: Multi-Query + RRF -> (Re-ranking اختياري) -> Self-RAG (LangGraph).
نسخة الاستضافة: LLM عبر Groq API، وembeddings خفيفة على CPU، وفهرس في الذاكرة لكل مستخدم."""
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import List, TypedDict

try:
    import pymupdf as fitz
except ImportError:  # نسخ قديمة
    import fitz
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, StateGraph

# ───── الإعدادات (تقدر تغيّرها من Secrets/Environment بدون تعديل الكود) ─────
MODEL_MAIN = os.getenv("GROQ_MODEL_MAIN", "openai/gpt-oss-120b")   # الإجابة + فحص الهلوسة
MODEL_FAST = os.getenv("GROQ_MODEL_FAST", "openai/gpt-oss-20b")    # الباقي (أسرع وأرخص في الـ limit)
EMBED_MODEL = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-small")
RERANK_MODEL = os.getenv("RERANK_MODEL", "")  # مقفول افتراضيًا (تقيل على CPU)

CHUNK_SIZE, CHUNK_OVERLAP = 1000, 150
MAX_CHUNKS = 1500                      # حد أعلى لحماية الـ CPU/الذاكرة
TOP_K_PER_QUERY, RERANK_CANDIDATES, FINAL_K, N_VARIANTS = 6, 12, 4, 3
MAX_REWRITES, MAX_GENERATIONS = 2, 2
SUPPORTED = (".pdf", ".docx", ".txt", ".md")

NO_ANSWER = ("I couldn't find enough information in the uploaded files to answer this.\n"
             "مقدرتش ألاقي معلومات كافية في الملفات اللي رفعتها للإجابة على سؤالك.")


# ───── موارد مشتركة ─────
class E5Embeddings(HuggingFaceEmbeddings):
    """موديلات e5 محتاجة بادئة query:/passage:"""
    def embed_documents(self, texts):
        return super().embed_documents([f"passage: {t}" for t in texts])

    def embed_query(self, text):
        return super().embed_query(f"query: {text}")


@lru_cache
def get_embeddings():
    cls = E5Embeddings if "e5" in EMBED_MODEL.lower() else HuggingFaceEmbeddings
    return cls(model_name=EMBED_MODEL, encode_kwargs={"normalize_embeddings": True})


@lru_cache
def get_llm(fast: bool = False):
    return ChatGroq(model=MODEL_FAST if fast else MODEL_MAIN, temperature=0, max_retries=3,
                    reasoning_effort="low")


@lru_cache
def get_reranker():
    if not RERANK_MODEL:
        return None
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANK_MODEL)


# ───── قراءة الملفات وبناء الفهرس ─────
def load_file(path) -> List[Document]:
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".pdf":
        with fitz.open(p) as pdf:
            return [Document(page_content=pg.get_text(), metadata={"source": p.name, "page": i + 1})
                    for i, pg in enumerate(pdf)]
    if ext == ".docx":
        import docx
        text = "\n".join(par.text for par in docx.Document(str(p)).paragraphs)
        return [Document(page_content=text, metadata={"source": p.name, "page": 0})]
    if ext in (".txt", ".md"):
        return [Document(page_content=p.read_text(encoding="utf-8", errors="ignore"),
                         metadata={"source": p.name, "page": 0})]
    return []


def build_index(paths):
    """بيرجّع (vectorstore, تقرير لكل ملف, هل اتقصّ). الفهرس في الذاكرة ومعزول لكل مستخدم."""
    pages, report = [], []
    for path in paths:
        docs = [d for d in load_file(path) if d.page_content.strip()]
        report.append((Path(path).name, len(docs), sum(len(d.page_content) for d in docs)))
        pages += docs
    if not pages:
        return None, report, False
    chunks = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP).split_documents(pages)
    truncated = len(chunks) > MAX_CHUNKS
    vs = InMemoryVectorStore.from_documents(chunks[:MAX_CHUNKS], get_embeddings())
    return vs, report, truncated


# ───── Multi-Query + RRF ─────
def multi_query(question: str) -> List[str]:
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Write {n} different rephrasings of the user's question to improve document search. "
                   "Keep the same language as the question. One per line, no numbering, no explanation."),
        ("human", "{question}")])
    out = (prompt | get_llm(True) | StrOutputParser()).invoke({"question": question, "n": N_VARIANTS})
    lines = [re.sub(r"^[\s\-\*\d\.\)]+", "", l).strip() for l in out.splitlines()]
    return [l for l in lines if l][:N_VARIANTS]


def rrf(ranked_lists, k=60):
    scores, by_key = {}, {}
    for docs in ranked_lists:
        for rank, d in enumerate(docs):
            by_key[d.page_content] = d
            scores[d.page_content] = scores.get(d.page_content, 0.0) + 1.0 / (k + rank + 1)
    return [by_key[x] for x in sorted(scores, key=scores.get, reverse=True)]


def rerank(question, docs):
    model = get_reranker()
    if model is None or not docs:
        return docs[:FINAL_K]
    scores = model.predict([(question, d.page_content) for d in docs])
    return [d for d, _ in sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)[:FINAL_K]]


# ───── Self-RAG graders ─────
def _yes_no(system, human, inputs, fast=True):
    """بيسأل الموديل سؤال yes/no ويحلل الرد نصيًا (من غير tool calling)."""
    prompt = ChatPromptTemplate.from_messages(
        [("system", system + "\nAnswer with exactly one word: yes or no."), ("human", human)])
    out = (prompt | get_llm(fast) | StrOutputParser()).invoke(inputs)
    return re.match(r"\W*yes", out.strip().lower()) is not None


def grade_doc(question, doc):
    return _yes_no("You grade whether a retrieved passage is relevant to a user question. It does not need to be "
                   "a strict test; the goal is to filter out wrong retrievals. If the passage has keywords or "
                   "meaning related to the question answer 'yes', otherwise 'no'.",
                   "Passage:\n{document}\n\nQuestion: {question}",
                   {"question": question, "document": doc.page_content})


def grade_grounded(docs_text, generation):
    return _yes_no("You grade whether an answer is fully supported by the given passages. 'yes' = every claim in "
                   "the answer is supported by the passages. 'no' = it contains unsupported information.",
                   "Passages:\n{documents}\n\nAnswer: {generation}",
                   {"documents": docs_text, "generation": generation}, fast=False)


def grade_answer(question, generation):
    return _yes_no("You grade whether an answer actually addresses the user's question. 'yes' or 'no'.",
                   "Question: {question}\n\nAnswer: {generation}",
                   {"question": question, "generation": generation})


def rewrite_question(question):
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Rewrite the question to be better for searching documents, keeping its meaning and "
                   "language. Return only the rewritten question."),
        ("human", "{question}")])
    return (prompt | get_llm(True) | StrOutputParser()).invoke({"question": question}).strip()


def format_docs(docs):
    out = []
    for d in docs:
        page = f", p.{d.metadata['page']}" if d.metadata.get("page") else ""
        out.append(f"[{d.metadata['source']}{page}]\n{d.page_content}")
    return "\n\n".join(out)


GEN_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Answer ONLY from the provided context, in the same language as the "
               "user's question, clearly and concisely. After each fact cite the source in brackets like "
               "[file.pdf, p.3]. If the context is not enough, say so explicitly and do not guess."),
    ("human", "Context:\n{context}\n\nQuestion: {question}")])


# ───── Graph ─────
class GraphState(TypedDict):
    vs: object
    original_question: str
    question: str
    documents: list
    generation: str
    rewrites: int
    generations: int


def n_retrieve(state):
    q = state["question"]
    lists = [state["vs"].similarity_search(x, k=TOP_K_PER_QUERY) for x in [q] + multi_query(q)]
    return {"documents": rerank(q, rrf(lists)[:RERANK_CANDIDATES])}


def n_grade_documents(state):
    return {"documents": [d for d in state["documents"] if grade_doc(state["question"], d)]}


def n_transform_query(state):
    return {"question": rewrite_question(state["question"]), "rewrites": state["rewrites"] + 1}


def n_generate(state):
    gen = (GEN_PROMPT | get_llm(False) | StrOutputParser()).invoke(
        {"context": format_docs(state["documents"]), "question": state["original_question"]})
    return {"generation": gen, "generations": state["generations"] + 1}


def n_give_up(state):
    return {"generation": NO_ANSWER}


def e_decide(state):
    if state["documents"]:
        return "generate"
    return "give_up" if state["rewrites"] >= MAX_REWRITES else "transform_query"


def e_check_generation(state):
    if not grade_grounded(format_docs(state["documents"]), state["generation"]):
        return "give_up" if state["generations"] >= MAX_GENERATIONS else "not supported"
    if grade_answer(state["original_question"], state["generation"]):
        return "useful"
    return "give_up" if state["rewrites"] >= MAX_REWRITES else "not useful"


@lru_cache
def get_app():
    wf = StateGraph(GraphState)
    for name, fn in [("retrieve", n_retrieve), ("grade_documents", n_grade_documents),
                     ("generate", n_generate), ("transform_query", n_transform_query),
                     ("give_up", n_give_up)]:
        wf.add_node(name, fn)
    wf.set_entry_point("retrieve")
    wf.add_edge("retrieve", "grade_documents")
    wf.add_conditional_edges("grade_documents", e_decide, {
        "generate": "generate", "transform_query": "transform_query", "give_up": "give_up"})
    wf.add_edge("transform_query", "retrieve")
    wf.add_conditional_edges("generate", e_check_generation, {
        "useful": END, "not supported": "generate", "not useful": "transform_query", "give_up": "give_up"})
    wf.add_edge("give_up", END)
    return wf.compile()


def stream_ask(question: str, vs):
    init = {"vs": vs, "original_question": question, "question": question, "documents": [],
            "generation": "", "rewrites": 0, "generations": 0}
    for event in get_app().stream(init):
        for node, update in event.items():
            yield node, update
