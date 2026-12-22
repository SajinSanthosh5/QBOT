from src.vector_store.qdrant_store import (
    create_qdrant_client,
    COLLECTION_NAME
)

client = create_qdrant_client()

if not client.collection_exists(COLLECTION_NAME):
    print("Nothing to delete.")
elif input(f"Delete '{COLLECTION_NAME}'? (yes/no): ") == "yes":
    client.delete_collection(COLLECTION_NAME)
    print("Collection deleted.")
else:
    print("Cancelled.")