from pathlib import Path

import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

DOCUMENT_FOLDER = Path("data/documents")
MODEL_NAME = "all-MiniLM-L6-v2"


# --------------------------------------------------
# 2. Load the embedding model
# --------------------------------------------------

print("Loading embedding model...")

model = SentenceTransformer(MODEL_NAME)

print("Model loaded successfully!")


# --------------------------------------------------
# 3. Load documents and create chunks
# --------------------------------------------------

chunks = []


def load_documents():

    for file_path in DOCUMENT_FOLDER.iterdir():

        text = ""

        # Read TXT files
        if file_path.suffix.lower() == ".txt":

            text = file_path.read_text(encoding="utf-8")

        # Read PDF files
        elif file_path.suffix.lower() == ".pdf":

            reader = PdfReader(file_path)

            text = "\n".join(
                page.extract_text() or ""
                for page in reader.pages
            )

        else:
            continue

        # Split documents into paragraphs
        paragraphs = [
            paragraph.strip()
            for paragraph in text.split("\n")
            if paragraph.strip()
        ]

        # Store each paragraph as a chunk
        for paragraph in paragraphs:

            chunks.append({
                "text": paragraph,
                "source": file_path.name
            })


# --------------------------------------------------
# 4. Generate document embeddings
# --------------------------------------------------

def generate_embeddings():

    if not chunks:
        raise ValueError("No documents or text found.")

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        convert_to_numpy=True
    )

    print("\nEmbedding information:")
    print("Number of chunks:", len(chunks))
    print("Embedding shape:", embeddings.shape)
    print("Embedding dimension:", embeddings.shape[1])

    return embeddings


# --------------------------------------------------
# 5. Semantic search function
# --------------------------------------------------

def search_documents(query, top_k=3):

    if not query.strip():
        print("Please enter a valid question.")
        return

    if not chunks:
        print("No documents available.")
        return

    # Generate embedding for user query
    query_embedding = model.encode(
        [query],
        convert_to_numpy=True
    )

    # Calculate cosine similarity
    scores = cosine_similarity(
        query_embedding,
        document_embeddings
    )[0]

    # Sort results by similarity (highest first)
    ranked_indices = np.argsort(scores)[::-1]

    # Display top matching chunks
    print("\nSearch Results")
    print("=" * 60)

    for index in ranked_indices[:min(top_k, len(chunks))]:

        print(f"\nSource: {chunks[index]['source']}")

        print(f"Similarity Score: {scores[index]:.4f}")

        print(f"Content: {chunks[index]['text']}")

        print("-" * 60)


# --------------------------------------------------
# 6. Main execution
# --------------------------------------------------

if __name__ == "__main__":

    print("\nLoading documents...")

    load_documents()

    print(f"Loaded {len(chunks)} chunks.")

    # Generate embeddings
    document_embeddings = generate_embeddings()

    print("\nSemantic Search System Ready!")

    # Interactive search loop
    while True:

        query = input(
            "\nEnter your question (or type 'exit'): "
        )

        if query.lower().strip() == "exit":
            print("Exiting semantic search.")
            break

        search_documents(query, top_k=3)
