from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance,VectorParams
from langchain_ollama import OllamaEmbeddings
from langchain_core.embeddings import Embeddings


QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "quadra_knowledge"
EMBEDDING_MODEL = "nomic-embed-text"
VECTOR_SIZE = 768


class NomicEmbeddings(Embeddings):
    def __init__(self):
        self.model=OllamaEmbeddings(model=EMBEDDING_MODEL)

    def embed_documents(self,texts):
        prepared_texts = [f"search_document: {text}"for text in texts]
        return self.model.embed_documents(prepared_texts)


    def embed_query(self,text):
        prepared_text = f"search_query: {text}"
        return self.model.embed_query(prepared_text)


def create_qdrant_client():
    return QdrantClient(url=QDRANT_URL)



def create_vector_store(client,embeddings):
    return QdrantVectorStore(client=client,collection_name=COLLECTION_NAME,embedding=embeddings)



def create_collection_if_missing(client):
    if client.collection_exists(COLLECTION_NAME):
        print("Qdrant collection already exists.")
        return False

    client.create_collection(collection_name=COLLECTION_NAME,
                             vectors_config=VectorParams(size=VECTOR_SIZE,distance=Distance.COSINE))
    print("Qdrant collection created.")
    return True

    
    