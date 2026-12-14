from src.ingestion.document_loader import load_documents

chunks = load_documents()

print("\nFirst three chunks:\n")

for chunk in chunks[:3]:

    print("Source:", chunk["source"])
    print("Content:", chunk["text"])
    print("-" * 50)
