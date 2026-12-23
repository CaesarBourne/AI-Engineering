import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
    )

MODEL_NAME = "distilgpt2"

#load tokenizer
tokenizer  =  AutoTokenizer.from_pretrained(MODEL_NAME)

#load pretrained model
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

#INPUT Prompt
prompt = "Explain how Online Payments work"

#convert text into token IDS
inputs = tokenizer(
    prompt,
    return_tensors="pt"
)

#generate response

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=80,
        do_sample=True,
        temperature=0.7,
        pad_token_id=tokenizer.eos_token_id
    )


#convert the generated token IDs back into text
response = tokenizer.decode(
    outputs[0],
    skip_special_tokens=True
)

print(response)
