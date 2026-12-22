from src.document_processing.txt_loader import load_knowledge_base
from src.vector_store.qdrant_store import (create_qdrant_client,create_collection_if_missing,create_vector_store,
                                           NomicEmbeddings,COLLECTION_NAME)

def main():
    print("Loading knowledge base...")

    documents=load_knowledge_base(r"documents\quadra_knowledge_base.txt")
    print("Documents loaded:", len(documents))

    client = create_qdrant_client()

    # Prevent accidental re-ingestion.
    if (client.collection_exists(COLLECTION_NAME)
        and client.count(COLLECTION_NAME, exact=True).count > 0):
        print(
            "Collection already exists. "
            "Skipping ingestion to avoid unnecessary embedding."
        )
        print("Existing points:", client.count(
            collection_name=COLLECTION_NAME,
            exact=True
        ).count)
        return

    create_collection_if_missing(client)

    embeddings=NomicEmbeddings()

    vector_store=create_vector_store(client,embeddings)

    ids = [document.metadata["chunk_id"]
        for document in documents]
    print("Storing documents in Qdrant...")

    vector_store.add_documents(documents=documents,ids=ids)

    result = client.count(collection_name=COLLECTION_NAME,exact=True)

    print("\nIngestion completed!")
    print("Stored points:", result.count)


if __name__ == "__main__":
    main()


