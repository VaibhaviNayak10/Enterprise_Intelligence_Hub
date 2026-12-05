from pathlib import Path
from pypdf import PdfReader
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer


document_folder = Path("data/documents")

chunks=[]

for file_path in document_folder.iterdir():

    if file_path.suffix == ".txt":
        text = file_path.read_text(encoding="utf-8")
    elif file_path.suffix == ".pdf":
        reader = PdfReader(file_path)
        text = "\n" . join(page.extract_text() or "" for page in reader.pages)

    else:
        continue

    paragraphs = [
        paragraph.strip()
        for paragraph in text.split("\n")
        if paragraph.strip()
    ]

    for parapraph in paragraphs:
        chunks.append({
            "text":parapraph,
            "source":file_path.name
        })

print(f"Loaded {len(chunks)} chunks")

def search_documents(query,top_k=3):
    if not query.strip():
        print("Please enter a valid question")
        return
    if not chunks:
        print("No documents found")
        return

    query_embedding = model.encode([query])

    scores = cosine_similarity(
        query_embedding,
        document_embeddings
    )[0]
