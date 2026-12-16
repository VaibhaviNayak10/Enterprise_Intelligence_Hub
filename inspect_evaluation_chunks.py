
from src.ingestion.document_loader import load_documents

chunks = load_documents()

search_topics = {
    "leave": ["leave", "vacation", "sick"],
    "attendance": ["attendance", "late", "absent"],
    "probation": ["probation", "new employee"],
    "working_days": ["working week", "working days", "monday"],
    "reimbursement": ["reimbursement", "expenses", "claim"],
    "resignation": ["resignation", "resign"],
    "retirement": ["retirement", "retired"],
}

for topic, keywords in search_topics.items():

    print(f"\n{'=' * 70}")
    print(f"TOPIC: {topic.upper()}")
    print("=" * 70)

    matching_chunks = []

    for chunk in chunks:
        text = chunk["text"].lower()

        if any(keyword in text for keyword in keywords):
            matching_chunks.append(chunk)

    for chunk in matching_chunks:
        print("\nChunk ID:", chunk["id"])
        print("Source:", chunk["source"])
        print("Content:", chunk["text"][:500])
        print("-" * 60)
