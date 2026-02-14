import streamlit as st
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI

# Page title
st.set_page_config(page_title="My RAG Chat", page_icon="🤖")

st.title("📄 Chat with your PDF (RAG + OpenAI)")

DB_DIR = "db"
COLLECTION_NAME = "rag_guide"

@st.cache_resource
def load_db():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vectordb = Chroma(
        persist_directory=DB_DIR,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings
    )
    return vectordb

@st.cache_resource
def load_llm():
    return ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )

vectordb = load_db()
llm = load_llm()

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Show old messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# User input
if question := st.chat_input("Ask something from your PDF..."):

    # Show user message
    st.chat_message("user").write(question)
    st.session_state.messages.append({"role": "user", "content": question})

    # Retrieve context
    docs = vectordb.similarity_search(question, k=4)
    context = "\n\n".join(d.page_content for d in docs)

    prompt = f"""
Answer ONLY from the provided context.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

    # Get response
    response = llm.invoke(prompt)
    answer = response.content

    # Show assistant message
    st.chat_message("assistant").write(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
