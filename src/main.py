
from src.ingestion.document_loader import load_documents

from src.retrieval.keyword_search import BM25Retriever

from src.retrieval.hybrid_search import hybrid_search

from llm import generate_response


# ---------------------------------
# 1. Load documents
# ---------------------------------

print("Loading documents...")

chunks = load_documents()

print(f"Loaded {len(chunks)} chunks.")


# ---------------------------------
# 2. Initialize BM25
# ---------------------------------

print("Initializing BM25 index...")

bm25_retriever = BM25Retriever(chunks)

print("BM25 index ready.")


# ---------------------------------
# 3. Answer user questions
# ---------------------------------

def answer_question(question):

    # Retrieve relevant chunks using hybrid search
    results = hybrid_search(
        query=question,
        chunks=chunks,
        bm25_retriever=bm25_retriever,
        top_k=5,
        candidate_k=20
    )

    if not results:
        return "No relevant documents were found."

    # Build context
    context = ""

    for result in results:

        context += (
            f"\nSource: {result['source']}\n"
            f"Content: {result['text']}\n"
        )

    # Construct prompt
    prompt = f"""
You are an enterprise AI assistant.

Answer the question using only the
information provided in the context.

If the answer is not available in the context,
say that you do not have enough information.

Context:
{context}

Question:
{question}

Answer:
"""

    # Generate response using Ollama
    answer = generate_response(prompt)

    return answer


# ---------------------------------
# 4. Main application
# ---------------------------------

if __name__ == "__main__":

    print("\nEnterprise Intelligence Hub")
    print("---------------------------")

    while True:

        question = input(
            "\nAsk a question (type exit to quit): "
        )

        if question.lower().strip() == "exit":
            break

        answer = answer_question(question)

        print("\nAI Response:")
        print(answer)
