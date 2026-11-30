import os
import torch
import chromadb
import streamlit as st
from transformers import AutoTokenizer, AutoModel
from dotenv import load_dotenv
from openai import OpenAI

# =========================
# 0) 설정
# =========================
load_dotenv()

EMBED_MODEL_NAME = "jhgan/ko-sroberta-multitask"
PERSIST_DIR = "D:/jungmin_workspace/rag-demo/mychroma"
COLLECTION_NAME = "HYWU-RuleDocuments"
DEFAULT_TOP_K = 3
LLM_MODEL = "gpt-5.5"

SYSTEM_PROMPT = (
    "한양여자대학교의 학칙 규정에 대한 내용입니다. "
    "질문과 관련되어 제공된 아래 내용을 참고해서 답변해 주세요."
)

st.set_page_config(page_title="한양여대 학칙 RAG", page_icon="📚")
st.title("📚 한양여자대학교 학칙 RAG 챗봇")


# =========================
# 1) 리소스 로드 (캐시: 재실행 시 중복 로딩 방지)
# =========================
@st.cache_resource(show_spinner="임베딩 모델 로딩 중...")
def load_embedder():
    tok = AutoTokenizer.from_pretrained(EMBED_MODEL_NAME)
    model = AutoModel.from_pretrained(EMBED_MODEL_NAME)
    model.eval()
    return tok, model


@st.cache_resource(show_spinner="ChromaDB 로딩 중...")
def load_collection():
    c = chromadb.PersistentClient(path=PERSIST_DIR)
    return c.get_collection(name=COLLECTION_NAME)


@st.cache_resource
def load_llm_client():
    api_key = (
        st.secrets.get("OPENAI_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
    )
    if not api_key:
        raise ValueError("OPENAI_API_KEY가 설정되지 않았습니다.")
    return OpenAI(
        api_key=api_key,
        base_url="https://factchat-cloud.mindlogic.ai/v1/gateway",
    )


tokenizer, embed_model = load_embedder()
collection = load_collection()
client = load_llm_client()


def embed_text(text: str) -> list[float]:
    with torch.no_grad():
        tokens = tokenizer(text, return_tensors="pt", truncation=True,
                           padding=True, max_length=512)
        outputs = embed_model(**tokens)
        vec = outputs.last_hidden_state.mean(dim=1).squeeze()
    return vec.tolist()


# =========================
# 2) Retriever / RAG
# =========================
def retrieve(question: str, k: int) -> list[dict]:
    result = collection.query(
        query_embeddings=[embed_text(question)],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    return [
        {"id": i, "content": t, "metadata": m, "distance": d}
        for i, t, m, d in zip(result["ids"][0], result["documents"][0],
                              result["metadatas"][0], result["distances"][0])
    ]


def rag_chain(question: str, k: int):
    docs = retrieve(question, k)
    context = "\n".join(d["content"] for d in docs)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Question: {question}\nContext:\n{context}\nAnswer:"},
    ]
    response = client.chat.completions.create(
        model=LLM_MODEL, messages=messages, temperature=0
    )
    return response.choices[0].message.content, docs, response.usage


# =========================
# 3) UI
# =========================
with st.sidebar:
    st.header("설정")
    top_k = st.slider("검색 문서 수 (TOP_K)", 1, 10, DEFAULT_TOP_K)
    st.caption(f"컬렉션: {COLLECTION_NAME} ({collection.count()}건)")
    if st.button("대화 초기화"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("docs"):
            with st.expander("RAG 검색 결과"):
                for d in m["docs"]:
                    st.markdown(f"**{d['id']}** (distance={d['distance']:.4f})")
                    st.text(d["content"])
        if m.get("usage"):
            st.caption(m["usage"])

if question := st.chat_input("질문을 입력하세요"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("검색 및 답변 생성 중..."):
            try:
                answer, docs, usage = rag_chain(question, top_k)
            except Exception as e:
                answer, docs, usage = f"오류가 발생했습니다: {e}", [], None
        st.markdown(answer)
        usage_txt = (f"input_tokens={usage.prompt_tokens}, output_tokens="
                     f"{usage.completion_tokens}, total_tokens={usage.total_tokens}"
                     if usage else "")
        if docs:
            with st.expander("RAG 검색 결과"):
                for d in docs:
                    st.markdown(f"**{d['id']}** (distance={d['distance']:.4f})")
                    st.text(d["content"])
        if usage_txt:
            st.caption(usage_txt)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "docs": docs, "usage": usage_txt}
    )
