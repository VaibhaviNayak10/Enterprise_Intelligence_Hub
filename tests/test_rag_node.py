
from unittest.mock import patch, MagicMock

from src.agents.nodes import rag_node as rag_module


def test_rag_node():

    # Mock document chunks
    chunks = [
        {
            "id": "chunk_1",
            "text": "Employees receive annual leave.",
            "source": "leave_policy.txt",
            "metadata": {}
        }
    ]

    retrieved_results = [
        {
            "id": "chunk_1",
            "text": "Employees receive annual leave.",
            "source": "leave_policy.txt",
            "metadata": {}
        }
    ]

    compressed_results = [
        {
            "id": "chunk_1",
            "text": "Employees receive annual leave.",
            "source": "leave_policy.txt",
            "metadata": {}
        }
    ]

    # Mock ChromaDB
    collection = MagicMock()
    collection.get.return_value = {
        "ids": ["chunk_1"]
    }

    with patch.object(
        rag_module,
        "load_documents",
        return_value=chunks
    ), patch.object(
        rag_module,
        "get_collection",
        return_value=collection
    ), patch.object(
        rag_module,
        "BM25Retriever"
    ), patch.object(
        rag_module,
        "hybrid_search",
        return_value=retrieved_results
    ), patch.object(
        rag_module,
        "compress_documents",
        return_value=compressed_results
    ):

        rag_module.get_rag_resources.cache_clear()

        state = {
            "question": "What is the annual leave policy?"
        }

        result = rag_module.rag_node(state)

        assert result["execution_status"] == "rag_completed"

        assert len(result["retrieved_documents"]) == 1

        assert "annual leave" in result["compressed_context"]

        assert "leave_policy.txt" in result["compressed_context"]

        print("PASS: RAG retrieval")
        print("PASS: Context compression")
        print("PASS: Source metadata preservation")
        print("PASS: LangGraph state update")

        rag_module.get_rag_resources.cache_clear()


if __name__ == "__main__":

    test_rag_node()

    print("\nAll RAG node tests passed.")
