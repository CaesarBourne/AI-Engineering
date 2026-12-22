from transformers import pipeline

generator = pipeline(
    "text-genration",
    model="distilgpt2"
)

response =  generator(
    "Airtificial Intelligence in telecommunication"
)