
from llm import generate_response


def rewrite_query(question):
    """
    Rewrite an employee question into a search-friendly query
    using the local Ollama model.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string")

    original_query = question.strip()

    prompt = f"""
You are a query rewriting component in an enterprise RAG system.

Rewrite the employee's question into one concise,
search-friendly query that preserves the original meaning.

Rules:
- Preserve the employee's intent.
- Use terminology likely to appear in enterprise policy documents.
- Do not answer the question.
- Do not introduce facts or assumptions.
- Return only the rewritten query.
- If the question is already clear, return it unchanged.

Original question:
{original_query}

Rewritten query:
"""

    try:
        rewritten_query = generate_response(prompt)

        if not isinstance(rewritten_query, str):
            return original_query

        rewritten_query = rewritten_query.strip().strip('"').strip("'")

        # Handle errors returned by the existing Ollama wrapper.
        if (
            not rewritten_query
            or rewritten_query.lower().startswith("error communicating")
            or len(rewritten_query) > 500
        ):
            return original_query

        return rewritten_query

    except Exception:
        return original_query
