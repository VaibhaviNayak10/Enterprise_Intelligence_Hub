
from src.ingestion.document_loader import load_documents


# Load all documents
chunks = load_documents()


# --------------------------------------------------
# 1. Display first chunk details
# --------------------------------------------------

print("\nFirst chunk details:")

if chunks:
    print("Source:", chunks[0]["source"])
    print("Metadata:", chunks[0]["metadata"])
    print("Content:", chunks[0]["text"])
else:
    print("No chunks found!")


# --------------------------------------------------
# 2. Display PDF chunk example
# --------------------------------------------------

print("\nPDF chunk examples:")

for chunk in chunks:

    if chunk["source"].endswith(".pdf"):

        print("Source:", chunk["source"])
        print("Page:", chunk["metadata"]["page_number"])
        print("Chunk Index:", chunk["metadata"]["chunk_index"])

        break


# --------------------------------------------------
# 3. Validate unique chunk IDs
# --------------------------------------------------

chunk_ids = [chunk["id"] for chunk in chunks]

assert len(chunk_ids) == len(set(chunk_ids)), \
    "Duplicate chunk IDs found!"


# --------------------------------------------------
# 4. Validate required fields
# --------------------------------------------------

for chunk in chunks:

    assert chunk["id"], "Missing chunk ID"

    assert chunk["text"].strip(), "Empty chunk content"

    assert chunk["source"], "Missing source"

    assert chunk["metadata"]["document_id"], \
        "Missing document ID"

    assert chunk["metadata"]["document_version"], \
        "Missing document version"

    assert chunk["metadata"]["chunk_index"] >= 0, \
        "Invalid chunk index"


# --------------------------------------------------
# 5. Final validation result
# --------------------------------------------------

print("\nAll ingestion validation tests passed!")
print("Total chunks validated:", len(chunks))
