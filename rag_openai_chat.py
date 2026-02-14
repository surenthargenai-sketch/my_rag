from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI

DB_DIR = "db"
COLLECTION_NAME = "rag_guide"

SYSTEM_RULES = """You are a helpful assistant.
Answer ONLY using the provided context from the PDF.
If the answer is not in the context, say: "I don't know from this PDF."
"""

def main():
    print("Loading vector DB...")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectordb = Chroma(
        persist_directory=DB_DIR,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings
    )

    print("Connecting to OpenAI...")

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )

    while True:
        question = input("\nAsk from PDF (type exit to stop): ")

        if question.lower() == "exit":
            break

        docs = vectordb.similarity_search(question, k=4)

        context = "\n\n".join(doc.page_content for doc in docs)

        prompt = f"""{SYSTEM_RULES}

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

        response = llm.invoke(prompt)

        print("\nAnswer:\n")
        print(response.content)


if __name__ == "__main__":
    main()
