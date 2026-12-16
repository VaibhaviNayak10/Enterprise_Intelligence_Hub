
from src.vectorstore.chroma_store import add_documents


# --------------------------------------------------
# Test 1: Duplicate IDs
# --------------------------------------------------

chunks = [
    {
        "id": "test_001",
        "text": "First document",
        "source": "test.txt",
        "metadata": {
            "department": "HR"
        }
    },
    {
        "id": "test_001",
        "text": "Second document",
        "source": "test.txt",
        "metadata": {
            "department": "HR"
        }
    }
]

embeddings = [
    [0.1] * 384,
    [0.2] * 384
]

try:

    add_documents(chunks, embeddings)

    raise AssertionError(
        "Duplicate ID validation failed!"
    )

except ValueError as error:

    assert "Duplicate chunk IDs" in str(error)

    print("Duplicate ID validation passed!")


# --------------------------------------------------
# Test 2: Mismatched chunk and embedding counts
# --------------------------------------------------

try:

    add_documents(
        chunks[:1],
        []
    )

    raise AssertionError(
        "Count validation failed!"
    )

except ValueError as error:

    assert "must match" in str(error)

    print("Embedding count validation passed!")


# --------------------------------------------------
# Test 3: Incorrect embedding dimension
# --------------------------------------------------

valid_chunk = {
    "id": "test_002",
    "text": "Test document",
    "source": "test.txt",
    "metadata": {
        "department": "HR"
    }
}

try:

    add_documents(
        [valid_chunk],
        [[0.1] * 100]
    )

    raise AssertionError(
        "Embedding dimension validation failed!"
    )

except ValueError as error:

    assert "384-dimensional" in str(error)

    print("Embedding dimension validation passed!")


print("\nAll validation tests passed!")
