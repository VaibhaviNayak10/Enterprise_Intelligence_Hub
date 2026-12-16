
from src.retrieval.semantic_search import search_documents


query = "What is the employee leave policy?"

results = search_documents(
    query=query,
    top_k=3
)

print("\nSemantic Search Results")
print("-----------------------")

for result in results:

    print("\nSource:", result["source"])
    print("Distance:", result["distance"])
    print("Similarity:", result["similarity"])
    print("Content:", result["text"][:300])
