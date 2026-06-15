# 💊 PharmaPro Assistant

A locally-deployed, RAG-powered conversational AI chatbot built to answer questions about **Canriv Healthcare** — a pharmaceutical consultancy and franchising business owned by Mr. Muhammad Faisal Inam — and general pharmaceutical industry topics.

Built with Python, Streamlit, Ollama (Gemma2:2b), and Sentence-Transformers.

---

## 📌 Project Scope

This project was developed to fulfill a course requirement: build a chatbot around a parent's occupation. The scope covers two areas:

**Primary (Canriv Healthcare specific):**
- Services: Pharmaceutical Consultancy, Franchising, Refranchising, and Manufacturing
- Client onboarding workflow and Form 11 requirements
- Territorial distribution policy (South Punjab region)
- Compliance rules, anti-trespassing policy, Form 7 regulatory compliance
- Pricing policy and contact information

**Secondary (General pharmaceutical industry):**
- Overview of the pharmaceutical industry
- Pakistan's regulatory framework (DRAP, Drugs Act 1976)
- Industry terminology (distributors, franchise models, GMP, etc.)
- Licensing forms (Form 7, Form 11) in Pakistani pharma context

> ⚠️ General industry answers are supplementary. Since a small 2B parameter model is used, general pharma answers may occasionally be imprecise. Independent verification is advised for critical information.

---

## 🔧 Tech Stack

| Technology | Version | Purpose |
|---|---|---|
| Python | 3.11 | Core language |
| Streamlit | 1.45.1 | Web UI framework |
| Ollama | 0.3.3 | Local LLM runtime |
| Gemma2:2b | — | AI language model (Google, 2B params) |
| Sentence-Transformers | 3.0.1 | Text embedding for retrieval |
| NumPy | 1.26.4 | Cosine similarity calculations |
| PyTorch | 2.3.1 | Backend for Sentence-Transformers |

---

## 🏗️ System Architecture

PharmaPro Assistant uses **Retrieval-Augmented Generation (RAG)** — a technique that grounds the model's responses in a verified knowledge base rather than relying solely on the model's training data.

```
User Query
    │
    ▼
Sentence-Transformer Embedder
    │  (encodes query into a vector)
    ▼
Cosine Similarity Search
    │  (over pre-embedded knowledge base chunks)
    ▼
Top 4 Relevant Chunks Retrieved
    │
    ▼
Context + System Prompt + Chat History
    │  (injected into Ollama prompt)
    ▼
Gemma2:2b (via Ollama)
    │  (generates grounded response)
    ▼
Streamlit UI → User
```

### Why RAG over a plain chatbot?
Pre-build testing of Gemma2:2b revealed critical hallucinations on Pakistan-specific pharma topics:
- Invented a fictional regulatory body "PM&HR" instead of DRAP
- Fabricated completely wrong definitions for Form 7 and Form 11
- Had no knowledge of Canriv Healthcare whatsoever

RAG solves this by feeding verified document chunks as context, making the model summarize known facts rather than generating from training memory.

---

## 🗂️ System Design

### Knowledge Base (data/)
Two separate `.txt` files serve as the retrieval source:

**`knowledge_base.txt`** — Authoritative source for all Canriv Healthcare information:
- Business profile, operating hours, contact details
- Services and Standard Operating Procedures
- Client onboarding workflow
- Manufacturing segments (6 formulation types)
- Target audience and client personas
- FAQs with verified answers
- Compliance and territorial integrity policies
- Pricing policy

**`general_pharma_knowledge.txt`** — Supplementary general industry knowledge:
- What the pharmaceutical industry is
- DRAP and Pakistan's regulatory framework (Drugs Act 1976)
- Form 7 and Form 11 in Pakistani licensing context
- Industry terminology (GMP, pharmacovigilance, distributors, franchises)

### Retrieval Logic
- Documents are chunked into 300-character overlapping segments (60-char overlap)
- All chunks are embedded once at startup using `all-MiniLM-L6-v2` and cached via `@st.cache_resource`
- At query time, the user's question is embedded and compared against all chunks using cosine similarity
- Top 4 scoring chunks are retrieved and injected into the prompt

### System Prompt Priority Rules
1. Canriv Healthcare KB answers take strict priority — model cannot contradict or invent beyond context
2. General industry questions use KB first, then base model knowledge as fallback
3. Pricing: explain case-by-case approach, never invent figures
4. Off-topic questions are redirected politely
5. Owner's name (Muhammad Faisal Inam) is hardcoded in system prompt as a guaranteed fact

### Conversation Memory
Last 6 turns of chat history are included in each request to maintain conversational context without overloading the model's context window.

---

## ❗ Problem It Solves

Small local LLMs are excellent at general conversation but fail on domain-specific and region-specific knowledge. Without RAG:
- The model has zero knowledge of Canriv Healthcare
- It hallucinates Pakistani regulatory facts with high confidence
- It cannot answer business-specific questions like onboarding workflow or territorial policies

With RAG + a well-structured knowledge base:
- Business-specific answers are accurate and grounded
- The model's role shifts from "knower of facts" to "summarizer of verified facts"
- Hallucination risk is significantly reduced for all Canriv-specific queries

---

## ⚙️ Technical Constraints

| Constraint | Detail |
|---|---|
| **Model size** | Gemma2:2b is a 2B parameter model — efficient but limited in general knowledge depth |
| **Local only** | Requires Ollama running locally; not suitable for cloud deployment without model hosting |
| **RAM** | Gemma2:2b requires ~2GB RAM minimum; 8GB recommended alongside Streamlit and browser |
| **No GPU required** | Runs on CPU, though responses are slower (10–30 seconds per answer on average hardware) |
| **Single document scope** | RAG is only as good as the knowledge base — unanswered topics fall back to base model |
| **English only** | Current knowledge base and prompts are in English only |
| **Context window** | Conversation history is capped at 6 turns to manage Gemma2:2b's context window limits |

---

## 🚀 Local Setup & Running

### Prerequisites
- Python 3.11+
- [Ollama](https://ollama.com) installed and running
- Gemma2:2b pulled via Ollama

### Steps

```powershell
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/pharmapro-assistant.git
cd pharmapro-assistant

# 2. Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Pull the model (if not already done)
ollama pull gemma2:2b

# 5. Make sure Ollama is running
ollama serve

# 6. Run the app
streamlit run app.py
```

Then open `http://localhost:8501` in your browser.

---

## 📁 Project Structure

```
pharmapro-assistant/
├── app.py                        # Main Streamlit application
├── requirements.txt              # Python dependencies
├── README.md                     # This file
├── .gitignore                    # Git ignore rules
└── data/
    ├── knowledge_base.txt        # Canriv Healthcare knowledge base
    └── general_pharma_knowledge.txt  # General pharma industry knowledge
```

---

## 🔮 Future Improvements

- Add Urdu language support for broader accessibility
- Expand knowledge base with product catalogue and brand listings
- Integrate a larger model (e.g., Llama3:8b) for better general knowledge accuracy
- Add conversation export functionality
- Deploy with a hosted model endpoint for public access

---

## 👤 Author: Khadija Faisal
    **Email:** khadijafaysal44@gmail.com
    **Github:** https://github.com/khadijja1
    **linkedin:** www.linkedin.com/in/khadijjafaisal
