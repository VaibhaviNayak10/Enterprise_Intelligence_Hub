from src.ingestion.document_loader import load_documents

chunks = load_documents()

print("\nFirst chunk details:")

print("Source:", chunks[0]["source"])

print("Metadata:", chunks[0]["metadata"])

print("Content:", chunks[0]["text"])


# Display PDF chunks
print("\nPDF chunk examples:")

for chunk in chunks:

    if chunk["source"].endswith(".pdf"):

        print("Source:", chunk["source"])
        print("Page:", chunk["metadata"]["page_number"])
        print("Chunk ID:", chunk["metadata"]["chunk_id"])

        break