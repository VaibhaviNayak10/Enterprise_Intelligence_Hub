
from src.embeddings.embedding_generator import embed_query

from src.vectorstore.chroma_store import (
    query_documents,
    get_collection
)


# --------------------------------------------------
# 1. Check database
# --------------------------------------------------

collection = get_collection()

print("Collection:", collection.name)
print("Stored documents:", collection.count())


# --------------------------------------------------
# 2. Define user query
# --------------------------------------------------

query = "What is the reimbursement policy?"

print("\nUser Query:", query)


# --------------------------------------------------
# 3. Generate query embedding
# --------------------------------------------------

query_embedding = embed_query(query)

print(
    "Query embedding dimensions:",
    len(query_embedding)
)


# --------------------------------------------------
# 4. Retrieve relevant documents
# --------------------------------------------------

results = query_documents(
    query_embedding=query_embedding,
    top_k=3
)


# --------------------------------------------------
# 5. Display retrieved documents
# --------------------------------------------------

print("\nRetrieved Documents:")

if not results:

    print("No relevant documents found.")

else:

    for index, result in enumerate(results, start=1):

        print(f"\nResult {index}")

        print("ID:", result["id"])

        print("Source:", result["source"])

        print("Distance:", result["distance"])

        print("Similarity:", result["similarity"])

        print("Metadata:", result["metadata"])

        print("Content:", result["text"])


print("\nVector retrieval test completed!")
