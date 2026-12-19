
import logging

from src.ingestion.document_loader import load_documents
from src.embeddings.embedding_generator import embed_chunks
from src.vectorstore.chroma_store import (
    get_collection,
    add_documents
)


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)


def index_documents():

    logger.info("Starting document indexing...")

    # 1. Load and process documents
    chunks = load_documents()

    if not chunks:
        raise RuntimeError(
            "No document chunks found. "
            "Aborting to protect existing ChromaDB data."
        )

    current_ids = [chunk["id"] for chunk in chunks]

    if len(current_ids) != len(set(current_ids)):
        raise ValueError("Duplicate chunk IDs found.")

    logger.info("Total document chunks: %d", len(chunks))

    # 2. Connect to ChromaDB
    collection = get_collection()

    # 3. Retrieve existing chunk IDs
    existing_data = collection.get(
        include=["metadatas"]
    )

    existing_ids = set(existing_data["ids"])
    current_id_set = set(current_ids)

    # 4. Identify chunks that need indexing
    new_chunks = [
        chunk for chunk in chunks
        if chunk["id"] not in existing_ids
    ]

    unchanged_count = len(chunks) - len(new_chunks)

    logger.info("Unchanged chunks: %d", unchanged_count)
    logger.info("New/modified chunks: %d", len(new_chunks))

    # 5. Generate embeddings only for new chunks
    if new_chunks:

        logger.info("Generating embeddings...")

        embeddings = embed_chunks(new_chunks)

        logger.info("Storing new chunks in ChromaDB...")

        stored_count = add_documents(
            new_chunks,
            embeddings
        )

        if stored_count != len(new_chunks):
            raise RuntimeError(
                "Not all new chunks were stored. "
                "Skipping stale record deletion."
            )

    else:
        logger.info("No new embeddings required.")

    # 6. Identify outdated chunks
    stale_ids = existing_ids - current_id_set

    # 7. Remove outdated chunks only after successful indexing
    if stale_ids:

        logger.info(
            "Removing %d outdated chunks...",
            len(stale_ids)
        )

        collection.delete(
            ids=list(stale_ids)
        )

    else:
        logger.info("No outdated chunks found.")

    # 8. Verify final database state
    final_count = collection.count()

    if final_count != len(current_id_set):
        raise RuntimeError(
            f"Index verification failed. "
            f"Expected {len(current_id_set)} records, "
            f"found {final_count}."
        )

    logger.info("Document indexing completed successfully.")

    print("\n========== INDEXING SUMMARY ==========")
    print("Total document chunks:", len(chunks))
    print("Unchanged chunks:", unchanged_count)
    print("New/modified chunks:", len(new_chunks))
    print("Outdated chunks removed:", len(stale_ids))
    print("Final ChromaDB records:", final_count)


if __name__ == "__main__":
    index_documents()
