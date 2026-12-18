import math
from langchain_ollama import OllamaEmbeddings
from src.document_processing.txt_loader import load_knowledge_base


# Configuration
EMBEDDING_MODEL = "nomic-embed-text"

def create_embedding_model():
    embeddings=OllamaEmbeddings(model=EMBEDDING_MODEL)

    return embeddings


def generate_document_embeddings(documents,embeddings):
    # Add Nomic's document prefix
    
    texts = [f"search_document: {doc.page_content}"for doc in documents]

    # Generate embeddings for all documents
    vectors=embeddings.embed_documents(texts)

    return vectors

def main():

    # 1. Load knowledge base
    documents=load_knowledge_base(r"documents\quadra_knowledge_base.txt")

    print("Documents loaded:", len(documents))

     # 2. Initialize embedding model
    embeddings=create_embedding_model()
    print("Embedding model initialized.")

    # 3. Generate document vectors
    vectors =generate_document_embeddings(documents,embeddings)


    # 4. Validate the result
    print("\nEmbedding generation completed.")

    print("Total document vectors:", len(vectors))

    print("Vector dimensions:", len(vectors[0]))

    print("\nFirst vector sample:")
    print(vectors[0][:10])

    # 5. Verify document and vector alignment
    assert len(documents) == len(vectors)

    print("\nAll embedding checks passed!")











def cosine_similarity(vector_a, vector_b):

    dot_product = sum(
        a * b for a, b in zip(vector_a, vector_b)
    )

    magnitude_a = math.sqrt(sum(a * a for a in vector_a))
    magnitude_b = math.sqrt(sum(b * b for b in vector_b))

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product / (magnitude_a * magnitude_b)


def test_semantic_search(documents, vectors, embeddings):

    question = "What software does Quadra provide for shopping malls?"

    # Embed the user question
    query_vector = embeddings.embed_query(
        f"search_query: {question}"
    )

    # Compare question against all document vectors
    results = []

    for document, document_vector in zip(documents, vectors):

        score = cosine_similarity(
            query_vector,
            document_vector
        )

        results.append({
            "chunk_id": document.metadata["chunk_id"],
            "title": document.metadata["title"],
            "score": score
        })

    # Highest similarity first
    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    print("\nSemantic Search Results:")

    for result in results[:5]:

        print("\nChunk:", result["chunk_id"])
        print("Title:", result["title"])
        print("Similarity:", round(result["score"], 4))



if __name__ == "__main__":
    main()

    