import chromadb
from chromadb.config import Settings
from .embeddings import embed
from .config import CHROMA_PATH, COLLECTION_NAME

client = chromadb.Client(Settings(persist_directory=CHROMA_PATH))
collection = client.get_or_create_collection(COLLECTION_NAME)

def add_docs(docs):
    embeddings = embed(docs)
    ids = [str(i) for i in range(len(docs))]
    collection.add(documents=docs, embeddings=embeddings, ids=ids)

def retrieve(query, k=4):
    q_emb = embed([query])
    results = collection.query(query_embeddings=q_emb, n_results=k)
    return results["documents"][0]
