
from ingestion.document_loader import load_documents

from retrieval.semantic_search import (
    generate_embeddings,
    search_documents
)

from llm import generate_response


# ---------------------------------
# 1. Load documents
# ---------------------------------

chunks = load_documents()


# ---------------------------------
# 2. Generate document embeddings
# ---------------------------------

document_embeddings = generate_embeddings(chunks)


# ---------------------------------
# 3. Answer user questions
# ---------------------------------

def answer_question(question):

    # Retrieve relevant chunks
    results = search_documents(
        question,
        chunks,
        document_embeddings,
        top_k=3
    )

    if not results:
        return "No relevant documents were found."

    # Build context
    context = ""

    for result in results:

        context += (
            f"\nSource: {result['source']}\n"
            f"Content: {result['content']}\n"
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

    # Generate response using Llama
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
