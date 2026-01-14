import os
import tempfile
from datetime import datetime
from typing import List

import streamlit as st
import bs4
import hnswlib

from dotenv import load_dotenv

from agno.agent import Agent
from agno.models.openai import OpenAIChat
from agno.tools.exa import ExaTools

from openai import OpenAI

from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

import chromadb
from chromadb.config import Settings
import logging

logging.basicConfig(    level=logging.INFO,    format="%(asctime)s | %(levelname)s | %(message)s")

logging.info("Application started")
logging.warning("This is a warning")
logging.error("This is an error")

# =========================================================
# ENV SETUP
# =========================================================
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

EXA_API_KEY = os.getenv("EXA_API_KEY")
os.environ["EXA_API_KEY"] = OPENAI_API_KEY


openai_client = OpenAI(api_key=OPENAI_API_KEY)

# hnswlib safety patch
if not hasattr(hnswlib.Index, "file_handle_count"):
    hnswlib.Index.file_handle_count = 0

# =========================================================
# CONSTANTS
# =========================================================
COLLECTION_NAME = "agentic_rag_2"
CHROMA_PATH = "./chroma_db_2"

# =========================================================
# STREAMLIT INIT
# =========================================================
st.set_page_config(page_title="Agentic RAG", layout="wide")
st.title("🤔 Agentic RAG with OpenAI (Reasoning + Embeddings)")

# =========================================================
# SESSION STATE
# =========================================================
default_session_values = {
    "processed_documents": [],
    "history": [],
    "exa_api_key": "",
    "force_web_search": False,
}
for key, value in default_session_values.items():
    st.session_state.setdefault(key, value)

# =========================================================
# SIDEBAR
# =========================================================
st.sidebar.header("🔑 API Configuration")

st.session_state.exa_api_key = st.sidebar.text_input(
    "Exa API Key (optional)",
    type="password",
    value=st.session_state.exa_api_key,
)

st.session_state.force_web_search = st.sidebar.toggle(
    "🌐 Force Web Search",
    value=False
)

# =========================================================
# OPENAI CHAT LLM (UNCHANGED)
# =========================================================
openai_llm = OpenAIChat(
    id="gpt-4o-mini",
    temperature=1,
    max_completion_tokens=1024,
)

# =========================================================
# OPENAI EMBEDDINGS (NEW – v1 SAFE)
# =========================================================
def embed_texts(texts: List[str]) -> List[List[float]]:
    response = openai_client.embeddings.create(
        model="text-embedding-3-small",  # 1536 dims
        input=texts
    )
    return [e.embedding for e in response.data]

# =========================================================
# CHROMADB (NO OPENAI INSIDE)
# =========================================================
@st.cache_resource
def init_chroma():
    client = chromadb.Client(
        Settings(
            persist_directory=CHROMA_PATH,
            anonymized_telemetry=False,
        )
    )
    return client.get_or_create_collection(name=COLLECTION_NAME)

collection_chroma = init_chroma()



# =========================================================
# DOCUMENT PROCESSING (UNCHANGED)
# =========================================================
def process_pdf(file) -> List:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file.getvalue())
        loader = PyPDFLoader(tmp.name)
        docs = loader.load()

    for d in docs:
        d.metadata.update({
            "source_type": "pdf",
            "file_name": file.name,
            "timestamp": datetime.now().isoformat(),
        })

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=300,
    )
    return splitter.split_documents(docs)


def process_web(url: str) -> List:
    loader = WebBaseLoader(url)
    docs = loader.load()

    for d in docs:
        d.metadata.update({
            "source_type": "url",
            "url": url,
            "timestamp": datetime.now().isoformat(),
        })

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    return splitter.split_documents(docs)

# =========================================================
# VECTOR STORE (UPDATED – MANUAL EMBEDDINGS)
# =========================================================
def create_vector_store(collection, texts):
    try:
        with st.spinner("📤 Uploading documents to Chroma..."):
            contents = [t.page_content for t in texts]
            
            embeddings = embed_texts(contents)

            collection.add(
                documents=contents,
                embeddings=embeddings,
                metadatas=[t.metadata for t in texts],
                ids=[str(hash(t.page_content)) for t in texts],
            )


            st.success("✅ Documents stored successfully!")
            return collection
    except Exception as e:
        st.error(f"🔴 Chroma vector store error: {str(e)}")
        return None

# =========================================================
# AGENTS - This agent rewrite the query in a better manner if not propery entered by usre
# =========================================================
def get_query_rewriter_agent() -> Agent:
    return Agent(
        name="Query Rewriter",
        model=openai_llm,
        instructions="Rewrite questions to be more precise and search-friendly.",
        #show_tool_calls=False,
        markdown=True,
    )

# =========================================================
# AGENTS - This agent serach the web for the query if documents are not found
# =========================================================
def get_web_search_agent() -> Agent:
    return Agent(
        name="Web Search Agent",
        model=openai_llm,
        tools=[ExaTools(api_key=EXA_API_KEY, num_results=5)],
        instructions="Search the web and summarize results with sources.",
    )
# =========================================================a
# AGENTS - This agent uses RAG to answer from documents
# =========================================================

def get_rag_agent() -> Agent:
    return Agent(
        name="RAG Agent",
        model=openai_llm,
        instructions="""
        Use the provided document context to answer accurately.
        If context is insufficient, say so clearly.
        """,
    )
#====================================================================
# DOCUMENT RETRIEVAL (UPDATED – CHROMADB SEARCH)    
#====================
def retrieve_documents(prompt, collection_chroma, COLLECTION_NAME):
    print("Retrieving documents for prompt:", prompt    )
    results = collection_chroma.search(query=prompt, limit=5)
    print("lenth of result ",len(results))
    has_docs = len(results) > 0
    return results, has_docs

#================================================
# EMBEDDING QUERY 
#=============== ============================================    

def embed_query(text: str) -> list[float]:

    response = openai_client.embeddings.create(
        model="text-embedding-3-small",  # 1536 dimensions
        input=[text]
    )
    return response.data[0].embedding


# =========================================================
# UI – DATA INGESTION (UNCHANGED)
# =========================================================
st.sidebar.header("📁 Data Upload")

uploaded_file = st.sidebar.file_uploader("Upload PDF", type=["pdf"])
web_url = st.sidebar.text_input("Or enter URL")

if uploaded_file:
    if uploaded_file.name not in st.session_state.processed_documents:
        texts = process_pdf(uploaded_file)
        if texts:
            create_vector_store(collection_chroma, texts)
            st.session_state.processed_documents.append(uploaded_file.name)

if web_url:
    if web_url not in st.session_state.processed_documents:
        texts = process_web(web_url)
        if texts:
            create_vector_store(collection_chroma, texts)
            st.session_state.processed_documents.append(web_url)

if st.session_state.processed_documents:
    st.sidebar.header("📚 Processed Sources")
    for src in st.session_state.processed_documents:
        icon = "📄" if src.endswith(".pdf") else "🌐"
        st.sidebar.text(f"{icon} {src}")

chat_col, toggle_col = st.columns([0.9, 0.1])


with chat_col:
        prompt = st.chat_input("Ask about your documents...")

with toggle_col:
        st.session_state.force_web_search = st.toggle('🌐', help="Force web search")

if prompt:
      st.session_state.history.append({"role": "user", "content": prompt})
      with st.chat_message("user"):
          st.write(prompt)

      with st.spinner("🤔 Accessing Query..."):
          try:
              with st.spinner("📄 Retrieving documents..."):
                  print("Generating embedding for the prompt############ 1 prompt>>",prompt)

                  query_rewrite_agent=get_query_rewriter_agent()
                  rewritten_prompt = query_rewrite_agent.run(prompt).content
                  print("Generating embedding for the prompt############ 2 prompt>[rewritten ]>  ::",rewritten_prompt)

                  #results, has_docs = retrieve_documents(prompt, collection_chroma, COLLECTION_NAME)
                  query_embedding = embed_query(prompt)
                  #print("Generating embedding for the prompt############ 1 query_embedding>>",query_embedding)

                  results = collection_chroma.query(
                    query_embeddings=[query_embedding],
                    n_results=5,
                  )
                  print("Documents retrieved from ChromaDB############ ",len(results))
                

                  docs = results["documents"][0] if results["documents"] else []
                  print("Documents retrieved from ChromaDB############ doc len ",len(docs))
                 

                  final_answer = None
                  print("Force Web Search:", st.session_state.force_web_search)
                  print("Documents found:", len(docs)   )

                  if docs and not st.session_state.force_web_search:
                    print("Going in RAG Agent"  )
                  
                    rag_agent = get_rag_agent()
                    print("Context for RAG Agent:prompt 1 ")
                    #context = "\n\n".join([doc['document'] for doc in results['documents']])
                    docs = results["documents"][0] if results["documents"] else []
                    context = "\n\n".join(docs)
                    print("Context for RAG Agent:prompt  2")
                    final_answer = rag_agent.run(f"{prompt}\n\nContext:\n{context}").content
                    print("Context for RAG Agent:prompt  3")
                  else:
                    print("Going in Web Search")
                    web_search_agent = get_web_search_agent()
                    final_answer = web_search_agent.run(prompt).content
                    print("going for web search ########",final_answer)

              st.session_state.history.append({"role": "assistant", "content": final_answer})
              with st.chat_message("assistant"):
                    st.markdown(final_answer)

          except Exception as e:
              st.error(f"⚠️ Error: {str(e)}")

