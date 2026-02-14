from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

DB_DIR = "db"
COLLECTION_NAME = "rag_guide"

def main():
    print("🔄 Loading vector database...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    vectordb = Chroma(
        persist_directory=DB_DIR,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings
    )

    while True:
        question = input("\nAsk a question from the PDF (type 'exit' to stop): ").strip()
        if question.lower() == "exit":
            break

        docs = vectordb.similarity_search(question, k=4)

        print("\n📌 Top matches from PDF:\n")
        for i, d in enumerate(docs, 1):
            source = d.metadata.get("source", "unknown")
            page = d.metadata.get("page", "unknown")
            print(f"--- Match {i} | source: {source} | page: {page} ---")
            print(d.page_content[:900])
            print()

if __name__ == "__main__":
    main()
