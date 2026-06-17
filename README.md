# 🤖 End-to-End Agentic RAG App

A practical project combining **RAG**, **real-time web search**, and **multi-agent AI**
using LangChain, FAISS, Groq, Tavily, and CrewAI.

---

## 📁 Project Structure

```
rag-project/
├── analysis.ipynb      ← Main notebook (run this first)
├── app.py              ← Streamlit web app (bonus task)
├── requirements.txt    ← All Python dependencies
├── Dockerfile          ← Container definition
├── .env.example        ← API key template
├── crew_data/          ← Knowledge base documents
│   ├── ai_overview.txt
│   ├── llm_basics.txt
│   ├── rag_guide.txt
│   ├── crewai_guide.txt
│   └── ai_future_trends.txt  ← created during Task 2
└── faiss_index/        ← created automatically when notebook runs
```

---

## 🚀 Setup

### 1. Get API Keys (both free)
- **Groq:** https://console.groq.com
- **Tavily:** https://tavily.com

### 2. Create your `.env` file
```bash
cp .env.example .env
# then open .env and paste your keys
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the notebook
```bash
jupyter notebook analysis.ipynb
```
Run all cells top-to-bottom. The notebook will:
- Download the embedding model on first run (~90MB, automatic)
- Build a FAISS vector index from the `crew_data/` documents
- Run RAG queries, Tavily searches, and CrewAI agents

### 5. Run the Streamlit app (bonus)
```bash
streamlit run app.py
```
Open http://localhost:8501 in your browser.

---

## 🐳 Docker (optional)
```bash
docker build -t rag-app .
docker run -p 8501:8501 --env-file .env rag-app
```

---

## 🧠 What's in the Notebook

| Section | Description |
|---------|-------------|
| Setup | Load API keys, init Groq LLM |
| Data Loading | Load `.txt` files from `crew_data/` |
| Chunking | Split into 500-char chunks with 50-char overlap |
| FAISS Index | Embed chunks + build similarity search index |
| RAG QA | Answer questions grounded in local documents |
| **Task 1** | Similarity search + PCA embedding visualisation |
| **Task 2** | Add new document + rebuild FAISS index |
| Tavily | Real-time web search integration |
| Multi-Agent | Researcher → Writer → Critic agent pipeline |
| **Task 3** | Trend Analyst agent (latest AI news) |
| **Task 4** | Report Generator agent (saves Markdown file) |
| **Bonus** | FAISS vs Chroma comparison + chunk size experiments |

---

## 🔑 Key Concepts

**RAG** — Retrieval-Augmented Generation grounds LLM answers in real documents,
reducing hallucinations and enabling access to private or recent data.

**FAISS** — Facebook's library for fast similarity search over embedding vectors.

**Groq** — Cloud inference platform for open-source LLMs (LLaMA 3, Mixtral).
Fast, free tier available.

**Tavily** — AI-optimised web search API. Returns clean, relevant results.

**CrewAI** — Multi-agent framework where each agent has a role, goal, and toolset.
Agents collaborate sequentially to produce high-quality outputs.
