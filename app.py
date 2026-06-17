"""
app.py – Agentic RAG Streamlit App (Bonus Task)
Run with: streamlit run app.py
"""

import os
import warnings
warnings.filterwarnings('ignore')

from dotenv import load_dotenv
load_dotenv()

import streamlit as st
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from tavily import TavilyClient

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Agentic RAG App", page_icon="🤖", layout="wide")
st.title("🤖 Agentic RAG App")
st.markdown("Ask questions answered by your **local knowledge base** or the **live web**.")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️  Configuration")
    groq_key   = st.text_input("Groq API Key",   value=os.getenv("GROQ_API_KEY", ""),   type="password")
    tavily_key = st.text_input("Tavily API Key", value=os.getenv("TAVILY_API_KEY", ""), type="password")
    st.divider()
    st.markdown("**Get free API keys:**")
    st.markdown("- [Groq Console](https://console.groq.com)")
    st.markdown("- [Tavily](https://tavily.com)")
    st.divider()
    n_results = st.slider("Chunks to retrieve", 1, 6, 3)

# ── Load RAG pipeline (cached) ────────────────────────────────────────────────
@st.cache_resource
def load_rag_pipeline(groq_api_key: str, k: int):
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    if os.path.exists("faiss_index"):
        vectorstore = FAISS.load_local(
            "faiss_index", embeddings, allow_dangerous_deserialization=True
        )
    else:
        from langchain_community.document_loaders import DirectoryLoader, TextLoader
        loader   = DirectoryLoader('crew_data/', glob="*.txt", loader_cls=TextLoader,
                                   loader_kwargs={'encoding': 'utf-8'})
        docs     = loader.load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks   = splitter.split_documents(docs)
        vectorstore = FAISS.from_documents(chunks, embeddings)
        vectorstore.save_local("faiss_index")

    llm       = ChatGroq(groq_api_key=groq_api_key, model_name="llama-3.1-8b-instant",
                         temperature=0.1)
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})

    rag_prompt = ChatPromptTemplate.from_template("""
You are a helpful AI assistant. Answer based only on the context below.

Context:
{context}

Question: {question}

Answer:""")

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | rag_prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain, retriever

# ── Query UI ──────────────────────────────────────────────────────────────────
query   = st.text_area("Your question",
                        placeholder="e.g. What is Retrieval-Augmented Generation?",
                        height=80)
col1, col2 = st.columns(2)
ask_rag = col1.button("🔍 Ask Knowledge Base", use_container_width=True)
ask_web = col2.button("🌐 Search the Web",      use_container_width=True)
st.divider()

# ── RAG answer ────────────────────────────────────────────────────────────────
if ask_rag:
    if not groq_key:
        st.error("Please enter your Groq API key in the sidebar.")
    elif not query.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Searching knowledge base…"):
            try:
                rag_chain, retriever = load_rag_pipeline(groq_key, n_results)
                answer  = rag_chain.invoke(query)
                sources = retriever.invoke(query)

                st.subheader("📖 Answer")
                st.write(answer)

                st.subheader("📂 Source Chunks")
                for i, doc in enumerate(sources, 1):
                    with st.expander(f"Chunk {i} — {doc.metadata['source'].split('/')[-1]}"):
                        st.write(doc.page_content)
            except Exception as e:
                st.error(f"Error: {e}")

# ── Web search ────────────────────────────────────────────────────────────────
if ask_web:
    if not tavily_key:
        st.error("Please enter your Tavily API key in the sidebar.")
    elif not query.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Searching the web…"):
            try:
                tavily  = TavilyClient(api_key=tavily_key)
                results = tavily.search(query=query, max_results=4)
                st.subheader("🌐 Web Results")
                for r in results.get("results", []):
                    with st.expander(f"📰 {r['title']}"):
                        st.markdown(f"**URL:** {r['url']}")
                        st.write(r["content"])
            except Exception as e:
                st.error(f"Error: {e}")

st.divider()
st.caption("Built with LangChain · FAISS · Groq · Tavily · Streamlit")
