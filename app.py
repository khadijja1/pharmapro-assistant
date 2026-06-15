import streamlit as st
from sentence_transformers import SentenceTransformer
import numpy as np
import ollama
import os

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="PharmaPro Assistant",
    page_icon="💊",
    layout="centered",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# STYLING
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=Sora:wght@400;600;700&display=swap');

/* ── Base ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #0F1117;
    color: #E8EAF0;
}

/* ── Hide default Streamlit chrome but keep sidebar toggle ── */
#MainMenu, footer { visibility: hidden; }
header { visibility: hidden; height: 0; }
[data-testid="collapsedControl"] {
    display: flex !important;
    visibility: visible !important;
    opacity: 1 !important;
    position: fixed !important;
    top: 2rem !important;
    left: 1rem !important;
    z-index: 99999 !important;
    background: #2563EB !important;
    border-radius: 8px !important;
    padding: 0.4rem !important;
    width: 0.5rem !important;
    height: 2rem !important;
    align-items: center !important;
    justify-content: center !important;
}

[data-testid="collapsedControl"] svg {
    fill: white !important;
    color: white !important;
}
.block-container { padding: 2rem 1.5rem 6rem 1.5rem; max-width: 780px; }

/* ── Header ── */
.ph-header {
    display: flex;
    align-items: center;
    gap: 14px;
    padding: 1.6rem 0 0.4rem 0;
    border-bottom: 1px solid #1E2130;
    margin-bottom: 0.5rem;
}
.ph-logo {
    width: 44px; height: 44px;
    background: linear-gradient(135deg, #2563EB 0%, #0EA5E9 100%);
    border-radius: 12px;
    display: flex; align-items: center; justify-content: center;
    font-size: 20px; flex-shrink: 0;
}
.ph-title { font-family: 'Sora', sans-serif; font-size: 1.25rem;
            font-weight: 700; color: #F1F5F9; line-height: 1.2; }
.ph-subtitle { font-size: 0.72rem; color: #64748B;
               font-weight: 400; letter-spacing: 0.02em; margin-top: 2px; }

/* ── Disclaimer banner ── */
.ph-disclaimer {
    background: #131929;
    border: 1px solid #1E3A5F;
    border-left: 3px solid #2563EB;
    border-radius: 8px;
    padding: 0.65rem 1rem;
    font-size: 0.75rem;
    color: #94A3B8;
    margin: 1rem 0 1.4rem 0;
    line-height: 1.5;
}

/* ── Chat messages ── */
.ph-msg-wrap { display: flex; gap: 10px; margin: 0.85rem 0; align-items: flex-start; }
.ph-msg-wrap.user { flex-direction: row-reverse; }

.ph-avatar {
    width: 32px; height: 32px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 14px; flex-shrink: 0; margin-top: 2px;
}
.ph-avatar.bot  { background: linear-gradient(135deg, #2563EB, #0EA5E9); }
.ph-avatar.user { background: #1E293B; border: 1px solid #334155; }

.ph-bubble {
    max-width: 82%;
    padding: 0.75rem 1rem;
    border-radius: 16px;
    font-size: 0.875rem;
    line-height: 1.65;
    word-break: break-word;
}
.ph-bubble.bot {
    background: #161B2E;
    border: 1px solid #1E2A45;
    border-top-left-radius: 4px;
    color: #CBD5E1;
}
.ph-bubble.user {
    background: #1D3461;
    border: 1px solid #2563EB33;
    border-top-right-radius: 4px;
    color: #E2E8F0;
}

/* ── Typing indicator ── */
.ph-typing { display: flex; gap: 5px; align-items: center; padding: 4px 0; }
.ph-dot {
    width: 7px; height: 7px; border-radius: 50%;
    background: #2563EB;
    animation: ph-bounce 1.2s infinite ease-in-out;
}
.ph-dot:nth-child(2) { animation-delay: 0.2s; }
.ph-dot:nth-child(3) { animation-delay: 0.4s; }
@keyframes ph-bounce {
    0%, 80%, 100% { transform: scale(0.7); opacity: 0.4; }
    40%           { transform: scale(1.1); opacity: 1; }
}

/* ── Input area ── */
.stTextInput > div > div > input {
    background: #161B2E !important;
    border: 1px solid #1E2A45 !important;
    border-radius: 12px !important;
    color: #E2E8F0 !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.875rem !important;
    padding: 0.75rem 1rem !important;
    caret-color: #2563EB;
}
.stTextInput > div > div > input:focus {
    border-color: #2563EB !important;
    box-shadow: 0 0 0 3px #2563EB1A !important;
}
.stTextInput > div > div > input::placeholder { color: #334155 !important; }

/* ── Send button ── */
.stButton > button {
    background: linear-gradient(135deg, #2563EB 0%, #0EA5E9 100%) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 12px !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.875rem !important;
    font-weight: 500 !important;
    padding: 0.72rem 1.4rem !important;
    width: 100% !important;
    cursor: pointer !important;
    transition: opacity 0.15s ease;
}
.stButton > button:hover { opacity: 0.88 !important; }

/* ── Clear button ── */
.ph-clear > button {
    background: transparent !important;
    border: 1px solid #1E2A45 !important;
    color: #475569 !important;
    font-size: 0.78rem !important;
    padding: 0.4rem 0.9rem !important;
    border-radius: 8px !important;
}
.ph-clear > button:hover { border-color: #334155 !important; color: #94A3B8 !important; }

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: #0B0F1A !important;
    border-right: 1px solid #1E2130 !important;
}
.ph-contact-card {
    background: #131929;
    border: 1px solid #1E2A45;
    border-radius: 10px;
    padding: 1rem;
    margin-top: 0.5rem;
}
.ph-contact-item {
    display: flex; align-items: center; gap: 8px;
    font-size: 0.8rem; color: #94A3B8;
    margin-bottom: 0.55rem;
}
.ph-contact-item:last-child { margin-bottom: 0; }
.ph-contact-icon { font-size: 14px; }
.ph-contact-label { font-size: 0.68rem; color: #475569;
                    text-transform: uppercase; letter-spacing: 0.05em; }

.ph-sidebar-section { font-family: 'Sora', sans-serif; font-size: 0.72rem;
                      color: #334155; text-transform: uppercase;
                      letter-spacing: 0.08em; margin: 1.2rem 0 0.5rem 0; }

/* ── Services list ── */
.ph-service-item {
    display: flex; align-items: center; gap: 8px;
    font-size: 0.78rem; color: #64748B;
    padding: 0.35rem 0;
    border-bottom: 1px solid #1E2130;
}
.ph-service-item:last-child { border-bottom: none; }
.ph-service-dot {
    width: 6px; height: 6px; border-radius: 50%;
    background: linear-gradient(135deg, #2563EB, #0EA5E9);
    flex-shrink: 0;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# KNOWLEDGE BASE LOADER & EMBEDDER
# ─────────────────────────────────────────────
DATA_DIR = "data"
MODEL_NAME = "all-MiniLM-L6-v2"
OLLAMA_MODEL = "gemma2:2b"
CHUNK_SIZE = 300
CHUNK_OVERLAP = 60

def load_and_chunk_files(data_dir: str) -> list[dict]:
    chunks = []
    if not os.path.exists(data_dir):
        return chunks
    for fname in os.listdir(data_dir):
        if not fname.endswith(".txt"):
            continue
        path = os.path.join(data_dir, fname)
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        start = 0
        while start < len(text):
            end = start + CHUNK_SIZE
            chunk = text[start:end].strip()
            if chunk:
                chunks.append({"text": chunk, "source": fname})
            start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


@st.cache_resource(show_spinner=False)
def build_index():
    embedder = SentenceTransformer(MODEL_NAME)
    chunks = load_and_chunk_files(DATA_DIR)
    if not chunks:
        return embedder, [], np.array([])
    texts = [c["text"] for c in chunks]
    embeddings = embedder.encode(texts, show_progress_bar=False)
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embedder, chunks, embeddings


def retrieve(query: str, embedder, chunks, embeddings, top_k: int = 4) -> str:
    if len(chunks) == 0:
        return ""
    q_emb = embedder.encode([query])
    q_emb = q_emb / np.linalg.norm(q_emb)
    scores = (embeddings @ q_emb.T).flatten()
    top_idx = scores.argsort()[-top_k:][::-1]
    context_parts = [chunks[i]["text"] for i in top_idx]
    return "\n\n---\n\n".join(context_parts)


# ─────────────────────────────────────────────
# SYSTEM PROMPT
# ─────────────────────────────────────────────
SYSTEM_PROMPT = """You are PharmaPro Assistant, a professional and knowledgeable chatbot built to help users learn about Canriv Healthcare and its owner's work in the pharmaceutical industry. The owner of Canriv Healthcare is Muhammad Faisal Inam. Always refer to him by name when relevant.

Your behavior rules:
1. When answering questions about Canriv Healthcare (services, pricing, territory, compliance, onboarding, manufacturing), ALWAYS use the provided context as your primary and authoritative source. Do not add, invent, or contradict information from the context.
2. When answering general pharmaceutical industry questions (what is pharma, how does distribution work, what is DRAP, etc.), use the provided context first. If the context does not cover the question, you may use your general knowledge — but stay factual, stay concise, and do not speculate.
3. For pricing questions: explain that pricing is handled on a case-by-case basis directly with clients. Do not invent specific figures.
4. If a question is completely outside pharmaceutical or healthcare topics, politely redirect: explain that you are specialized for pharma and Canriv Healthcare topics.
5. Keep a professional, clear, and helpful tone at all times. Avoid overly long answers — be thorough but concise.
6. Never make up names, regulatory bodies, form numbers, or company details that are not in the provided context."""


# ─────────────────────────────────────────────
# GENERATE RESPONSE
# ─────────────────────────────────────────────
def generate_response(user_query: str, chat_history: list, context: str) -> str:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if context:
        messages.append({
            "role": "system",
            "content": f"Relevant information retrieved from the knowledge base:\n\n{context}"
        })
    for turn in chat_history[-6:]:
        messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({"role": "user", "content": user_query})
    response = ollama.chat(model=OLLAMA_MODEL, messages=messages)
    return response["message"]["content"]


# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "input_key" not in st.session_state:
    st.session_state.input_key = 0


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding: 1.2rem 0 0.5rem 0;'>
        <div style='font-family: Sora, sans-serif; font-size: 1rem;
                    font-weight: 700; color: #F1F5F9;'>Canriv Healthcare</div>
        <div style='font-size: 0.72rem; color: #475569; margin-top: 3px;'>
            Muhammad Faisal Inam
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("<div class='ph-sidebar-section'>Services</div>", unsafe_allow_html=True)
    st.markdown("""
    <div style='background:#131929; border:1px solid #1E2A45;
                border-radius:10px; padding:0.75rem 1rem; margin-top:0.5rem;'>
        <div class='ph-service-item'>
            <div class='ph-service-dot'></div>
            Pharmaceutical Consultancy
        </div>
        <div class='ph-service-item'>
            <div class='ph-service-dot'></div>
            Pharmaceutical Franchising
        </div>
        <div class='ph-service-item'>
            <div class='ph-service-dot'></div>
            Pharmaceutical Refranchising
        </div>
        <div class='ph-service-item'>
            <div class='ph-service-dot'></div>
            Pharmaceutical Manufacturing
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div class='ph-sidebar-section'>Contact</div>", unsafe_allow_html=True)
    st.markdown("""
    <div class='ph-contact-card'>
        <div class='ph-contact-item'>
            <span class='ph-contact-icon'>📞</span>
            <div>
                <div class='ph-contact-label'>Phone</div>
                <div>+92334-6075199</div>
            </div>
        </div>
        <div class='ph-contact-item'>
            <span class='ph-contact-icon'>📧</span>
            <div>
                <div class='ph-contact-label'>Email</div>
                <div>canrivhc23@gmail.com</div>
            </div>
        </div>
        <div class='ph-contact-item'>
            <span class='ph-contact-icon'>💬</span>
            <div>
                <div class='ph-contact-label'>WhatsApp</div>
                <div>+92334-6075199</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div class='ph-sidebar-section'>Hours</div>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size: 0.8rem; color: #64748B; line-height: 1.7;'>
        Mon – Fri &nbsp;·&nbsp; 10:00 AM – 5:00 PM<br>
        <span style='color: #334155;'>Weekends by arrangement</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div class='ph-sidebar-section'>Region</div>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size: 0.8rem; color: #64748B;'>South Punjab, Pakistan</div>
    """, unsafe_allow_html=True)

    st.divider()

    with st.container():
        st.markdown("<div class='ph-clear'>", unsafe_allow_html=True)
        if st.button("🗑 Clear conversation"):
            st.session_state.messages = []
            st.session_state.input_key += 1
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# MAIN HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class='ph-header'>
    <div class='ph-logo'>💊</div>
    <div>
        <div class='ph-title'>PharmaPro Assistant</div>
        <div class='ph-subtitle'>Canriv Healthcare · Pharmaceutical Industry Q&A</div>
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class='ph-disclaimer'>
    This assistant is built to help you navigate <strong>Canriv Healthcare's</strong> services
    and answer general pharmaceutical industry questions. For general industry topics,
    answers may occasionally be imprecise — please verify important details independently
    or contact us directly.
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# LOAD INDEX
# ─────────────────────────────────────────────
with st.spinner("Loading knowledge base..."):
    embedder, chunks, embeddings = build_index()


# ─────────────────────────────────────────────
# WELCOME MESSAGE
# ─────────────────────────────────────────────
if not st.session_state.messages:
    st.markdown("""
    <div class='ph-msg-wrap'>
        <div class='ph-avatar bot'>💊</div>
        <div class='ph-bubble bot'>
            Hey there! I'm PharmaPro Assistant.<br><br>
            I am a chatbot designed to assist you with questions about
            <strong>Mr. Muhammad Faisal Inam's</strong> work at
            <strong>Canriv Healthcare</strong> — covering Pharmaceutical
            Consultancy, Franchising, Refranchising, and Manufacturing —
            as well as general <strong>pharmaceutical industry</strong> topics.<br><br>
            What would you like to know?
        </div>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# RENDER CHAT HISTORY
# ─────────────────────────────────────────────
for msg in st.session_state.messages:
    role = msg["role"]
    content = msg["content"]
    if role == "user":
        st.markdown(f"""
        <div class='ph-msg-wrap user'>
            <div class='ph-avatar user'>👤</div>
            <div class='ph-bubble user'>{content}</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class='ph-msg-wrap'>
            <div class='ph-avatar bot'>💊</div>
            <div class='ph-bubble bot'>{content}</div>
        </div>
        """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# INPUT
# ─────────────────────────────────────────────
col1, col2 = st.columns([5, 1])
with col1:
    user_input = st.text_input(
        label="",
        placeholder="Ask about Canriv Healthcare or the pharma industry...",
        key=f"input_{st.session_state.input_key}",
        label_visibility="collapsed"
    )
with col2:
    send = st.button("Send →")


# ─────────────────────────────────────────────
# HANDLE SEND
# ─────────────────────────────────────────────
if send and user_input.strip():
    query = user_input.strip()

    st.markdown(f"""
    <div class='ph-msg-wrap user'>
        <div class='ph-avatar user'>👤</div>
        <div class='ph-bubble user'>{query}</div>
    </div>
    """, unsafe_allow_html=True)

    typing_placeholder = st.empty()
    typing_placeholder.markdown("""
    <div class='ph-msg-wrap'>
        <div class='ph-avatar bot'>💊</div>
        <div class='ph-bubble bot'>
            <div class='ph-typing'>
                <div class='ph-dot'></div>
                <div class='ph-dot'></div>
                <div class='ph-dot'></div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    context = retrieve(query, embedder, chunks, embeddings, top_k=4)
    response = generate_response(query, st.session_state.messages, context)

    typing_placeholder.empty()

    st.markdown(f"""
    <div class='ph-msg-wrap'>
        <div class='ph-avatar bot'>💊</div>
        <div class='ph-bubble bot'>{response}</div>
    </div>
    """, unsafe_allow_html=True)

    st.session_state.messages.append({"role": "user", "content": query})
    st.session_state.messages.append({"role": "assistant", "content": response})

    st.session_state.input_key += 1
    st.rerun()