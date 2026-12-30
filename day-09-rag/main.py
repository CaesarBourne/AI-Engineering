import numpy as np
import torch

from sentence_transformers import SentenceTransformer
from transformers import (AutoTokenizer, AutoModelForCausalLM)

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "distilgpt2"

embedding_model = SentenceTransformer(EMBEDDING_MODEL)

tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
model =  AutoModelForCausalLM.from_pretrained(LLM_MODEL)

documents = [
    {
        "id": 1,
        "text": """
        Mobile money transfers allow customers to send funds
        from one wallet to another. The transaction is initiated
        by the sender and validated by the payment platform.
        """
    },
    {
        "id": 2,
        "text": """
        Before processing a payment, the platform should validate
        the sender's account, available balance and transaction limits.
        """
    },
    {
        "id": 3,
        "text": """
        Idempotency prevents duplicate payment processing.
        An idempotency key allows repeated requests to be recognised
        as belonging to the same logical transaction.
        """
    },
    {
        "id": 4,
        "text": """
        Payment reconciliation compares transaction records
        against payment gateway and settlement records to identify
        discrepancies.
        """
    },
    {
        "id": 5,
        "text": """
        Fraud detection systems identify suspicious financial
        transactions using behavioural patterns and machine learning.
        """
    },
    {
        "id": 6,
        "text": """
        Redis can be used for caching, distributed rate limiting
        and temporary storage of frequently accessed information.
        """
    }
]

# Generate document embeddings

texts = [ doc["text"] for doc in documents ]

document_embeddings = embedding_model.encode(texts, normalize_embeddings=True)

print(" Document embeddings: ", document_embeddings.shape)

def retrieve_documents(query: str, top_k : int=3):

    query_embedding = embedding_model.encode([query], normalize_embeddings=True)

    similarities = (query_embedding @ document_embeddings.T)[0]

    ranked_indices = np.argsort(similarities)[::-1]

    results = []

    for index in ranked_indices[:top_k]:
        results.append({
            "document": documents[index]["text"],
            "score": float(similarities[index]),
            "id": documents[index]["id"]
            
        })

    return results;

def generate_answer(query: str, retrieved_docs : list) -> str:

    

    context = "\n".join(
        doc["document"] for doc in retrieved_docs
    )

    prompt  = f"""

    Context: {context}

    Query:{query}

   Answer using the provided context
    """

    inputs= tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=900
    )

    with torch.no_grad():

        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )
#shape is the column here which is 7
    generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]

    return tokenizer.decode(generated_tokens, skip_special_tokens=True)


def main(): 
    while True:

        query = input("\n Ask a  fintech related question: ")

        if query.lower() == "exit":
            break

        retrieved_docs = retrieve_documents(query)

        print("\n Retreived Docuemnts: ")

        # just list nd print document lsit out her
        for doc in retrieved_docs:
            print(  
                f"\n Document ID: {doc['id']} ",
                f"\n Similarity: {doc['score']:.4f} ",
                f"\n Content: {doc['document']} ",
                
            )
            

        # use the first element to see if ot at least matched the query nd not empty
        if not retrieved_docs or retrieved_docs[0]["score"] < 0.35:

            print("\n No document sufficiently matches your query")
            continue

            
        answer = generate_answer(query, retrieved_docs)
        print("\n Generated LLM Answer: ")
        print(answer)


if __name__ == "__main__":
    main()
        