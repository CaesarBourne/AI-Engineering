import torch
from transformers import ( AutoTokenizer, AutoModelForCausalLM)

MODEL_NAME= "distilgpt2"

model =  AutoModelForCausalLM.from_pretrained(MODEL_NAME)

tokenier = AutoTokenizer.from_pretrained(MODEL_NAME)

def generate_response(prompt :str) -> str:

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    )

    with torch.no_grad():

        outputs = model.generate(
            **inputs,
            max_new_tokens=120,
            do_sample=True,
            temperature=0.7,
            top_k=50,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id
        )

    response =  tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    return response


def main():

    while True:

        question =  input("\n Ask me a fintech question(or 'exit')")

        if queston.lower() == "exit":
            break

        prompt
    