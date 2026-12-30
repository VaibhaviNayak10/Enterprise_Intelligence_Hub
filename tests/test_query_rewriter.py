
from src.retrieval.query_rewriter import rewrite_query

test_queries = [
    "What if I don't use all my leaves?",
    "How do I get my travel money back?",
    "What happens when someone comes late to work?",
    "How long do I need to work before becoming permanent?"
]

print("\n========== QUERY REWRITING TEST ==========")

for question in test_queries:

    rewritten = rewrite_query(question)

    print("\nOriginal Query:")
    print(question)

    print("\nRewritten Query:")
    print(rewritten)

    print("-" * 70)
