
from src.vectorstore.chroma_store import (
    get_chroma_client,
    get_collection,
    CHROMA_DB_PATH
)


print("Initializing ChromaDB...")

client = get_chroma_client()

print("ChromaDB client initialized!")

collection = get_collection()

print("Collection created/retrieved successfully!")

print("Collection name:", collection.name)

print("Database location:", CHROMA_DB_PATH)

print("Collection count:", collection.count())

print("ChromaDB initialization test passed!")
