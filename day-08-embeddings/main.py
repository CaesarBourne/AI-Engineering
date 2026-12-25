from sentence_transformers import SentenceTransformer

model =  SentenceTransformer("all-MiniLM-L6-v2")

sentences =  [
    "I want to transfer money",
    "How can I send cash",
    "Who is th best Deeplearning Engineer"
]
embeddings =  model.encode(sentences)

print(embeddings.shape)