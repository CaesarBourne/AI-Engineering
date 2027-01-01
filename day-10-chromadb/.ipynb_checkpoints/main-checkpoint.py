import chromadb
from sentence_transformers import SentenceTransformer

## crete chrma database
client  =  chromadb.PersistentClient(
    path='./chroma_db'
)

# load embedding model 
model  =  SentenceTransformer("all-MiniLM-L6-v2")

collection = client.get_or_create_collection(
    name="fintech_knowledge_v1",
    metadata={"hnsw.space": "cosine"}
)

# documents to be added to chroma db
documents = [
    {
        "id": "DOC001",
        "text": "Mobile money allows customers to transfer funds between wallets.",
        "category": "payments"
    },
    {
        "id": "DOC002",
        "text": "Payment reconciliation compares payment records against settlement records.",
        "category": "payments"
    },
    {
        "id": "DOC003",
        "text": "Fraud detection identifies suspicious financial transactions using behavioural patterns.",
        "category": "fraud"
    },
    {
        "id": "DOC004",
        "text": "Database indexing improves query performance by reducing the records that must be examined.",
        "category": "database"
    },
    {
        "id": "DOC005",
        "text": "API authentication verifies the identity of a requesting client.",
        "category": "security"
    },
    {
        "id": "DOC006",
        "text": "Idempotency prevents duplicate payment processing when clients retry requests.",
        "category": "payments"
    },
    {
        "id": "DOC007",
        "text": "Payment gateways securely process online card transactions.",
        "category": "payments"
    },
    {
        "id": "DOC008",
        "text": "Redis is commonly used for caching and distributed rate limiting.",
        "category": "infrastructure"
    }
]

textlist =  [ doc["text"] for doc in documents]

embeddings = model.encode(textlist, normalize_embeddings=True)

collection.upsert(
    ids=[doc["id"] for doc in documents],
    documents=textlist,
    embeddings=embeddings.tolist(),
    metadatas=[ { "category" :  doc["category"]} for doc in documents]
)

print("Number of documents stored : ", collection.count())

def semantic_search(query : str, top_k : int = 3 ):

    query_embedding = model.encode([query], normalize_embeddings=True)

    results = collection.query(query_embeddings=query_embedding.tolist(), n_results=top_k)

    for i in range(len(results["ids"][0])):
        print("\n Document ID: ", results["ids"][0][i])
        print(" Document : ",results["documents"][0][i])
        print(" Metadata : ",results["metadatas"][0][i])
        print(" Distance : ",results["distances"][0][i])


def main():

    while True:
        query = input("\nAsk a fintech related question: ")
        
        if query.lower() == "exit":
            break
            
        semantic_search(query)

if __name__ == "__main__":
    main()