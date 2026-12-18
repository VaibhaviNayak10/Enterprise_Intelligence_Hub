
from src.embeddings.embedding_generator import embed_query

from src.vectorstore.chroma_store import (
    query_documents,
    get_collection
)


collection = get_collection()

print("Total database records:", collection.count())


# --------------------------------------------------
# 1. Finance department search
# --------------------------------------------------

query = "What is the reimbursement policy?"

query_embedding = embed_query(query)

results = query_documents(
    query_embedding=query_embedding,
    top_k=3,
    where={
        "department": "Finance"
    }
)

print("\nFinance Department Results:")

for index, result in enumerate(results, start=1):

    print(f"\nResult {index}")

    print("Source:", result["source"])

    print("Department:", result["metadata"]["department"])

    print("Similarity:", result["similarity"])

    print("Content:", result["text"])


# --------------------------------------------------
# 2. Category filtering
# --------------------------------------------------

results = query_documents(
    query_embedding=query_embedding,
    top_k=3,
    where={
        "category": "Reimbursement Policy"
    }
)

print("\nReimbursement Category Results:")

for index, result in enumerate(results, start=1):

    print("Source:", result["source"])

    print("Category:", result["metadata"]["category"])

    print("Content:", result["text"])


print("\nMetadata filtering test completed!")
