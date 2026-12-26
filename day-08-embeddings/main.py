from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

#! load embedding model
model =  SentenceTransformer("all-MiniLM-L6-v2")


sentences =  [
    "I want to transfer money",
    "How can I send cash",
    "Who is th best Deeplearning Engineer"
]
embeddings =  model.encode(sentences)

print(embeddings.shape)

#build my semantic model
# 2. Knowledge base
documents = [
    "Mobile money allows customers to transfer funds between wallets.",
    "Payment reconciliation compares payment records against settlement records.",
    "Fraud detection identifies suspicious financial transactions.",
    "A database index improves query performance.",
    "API authentication verifies the identity of a requesting client.",
    "Transaction idempotency prevents duplicate payment processing.",
    "Payment gateways securely process online card transactions.",
    "Redis is commonly used for caching and rate limiting."
]

# 3 Convert document into embeddings 
document_embeddings =  model.encode(documents)

print("Embedding shape is her : ", document_embeddings.shape)

# 4 search and compar to dicument embeddings

def semantic_search(query : str, top_k : int = 3):

     # conver query to embedding

    model.encode([query])

    #compare query with document embedding
    
    similarities = cosine_similarity