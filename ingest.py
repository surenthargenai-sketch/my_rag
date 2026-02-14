import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

PDF_PATH = os.path.join("data", "RAG_Implementation_Guide.pdf")
DB_DIR = "db"
COLLECTION_NAME = "rag_guide"

def main():
    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError(
            f"❌ PDF not found: {PDF_PATH}\n"
            f"Put the file here: data/RAG_Implementation_Guide.pdf"
        )

    print("📄 Loading PDF...")
    docs = PyPDFLoader(PDF_PATH).load()

    print("✂️ Splitting into chunks...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(docs)

    print("🧠 Creating embeddings + saving to Chroma DB...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_DIR,
        collection_name=COLLECTION_NAME
    )
    vectordb.persist()

    print(f"✅ Done! Pages: {len(docs)} | Chunks: {len(chunks)} | Saved in: {DB_DIR}")

if __name__ == "__main__":
    main()
