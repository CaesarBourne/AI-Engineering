import torch
from transformers import ( AutoTokenizer, AutoModelForCausalLM)

MODEL_NAME= "distilgpt2"

model =  AutoModelForCausalLM.from_pretrained(MODEL_NAME)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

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
            pad_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.2,
            
        )
    generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    response =  tokenizer.decode(
        # outputs[0],
        generated_tokens,
        skip_special_tokens=True
    )

    return response


def main():

    while True:

        question =  input("\n Ask me a fintech question(or 'exit'): ")

        if question.lower() == "exit":
            break

        prompt = f"""

        You are a financial technical assistant

        Answer the following questions very clearly:

        {question}

        Provide a technical explanation.

        """

        answer =  generate_response(prompt)

        print("\nAssistant:")
        print(answer)


if __name__ == "__main__":
        main()