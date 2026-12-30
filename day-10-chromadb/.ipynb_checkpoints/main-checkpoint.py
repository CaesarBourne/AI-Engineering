import chromadb
from sentence_transformers import SentenceTransformer

## crete chrma database
client  =  chromadb.PersistentClient(
    path='./chroma_db'
)

# load embedding model 
model  =  SentetnceTransformers("all-MiiniLM-L6-V2")

collection = client.get_or_create_collection(
    collection=fintech_knowledged_v1,
    metadata={"hnsw.space": "cosine"}
)

#docuemnts to be added to chroma db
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

model.encode(textlist, normalize_embeddings=True)

collection.upsert(
    ids=[doc["id"] for doc in documents],
    textlist,
    metadata=[ { "category" :  doc["category"]} for doc in documents]
)