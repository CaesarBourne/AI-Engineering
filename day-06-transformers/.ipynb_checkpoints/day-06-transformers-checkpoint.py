from transformers import pipeline, AutoTokenizer

generator = pipeline(
    "text-generation",
    model="distilgpt2"
)

response =  generator(
    "Artificial Intelligence in telecommunication",
    max_new_tokens=50,
    do_sample=True,
    temperature=0.7,
    top_k=50,
    top_p=0.9,
    repetition_penalty=1.2
)

print(response[0]["generated_text"])

tokenizer = AutoTokenizer.from_pretrained("distilgpt2")

text = "The customer transfered money"

tokens = tokenizer.tokenize(text)

token_ids =  tokenizer.encode(text)

print("Original text:", text)
print("Tokens:", tokens)
print("Token IDs:", token_ids)
