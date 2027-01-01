import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

name = "HuggingFaceTB/SmolLM2-360M"                  # a small, free AI (about 730 MB)
tokenizer = AutoTokenizer.from_pretrained(name)
ai = AutoModelForCausalLM.from_pretrained(name).float().eval()

def chances(text):                                   # one chance for every possible next token
    tokens = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        scores = ai(**tokens).logits[0, -1]          # only the last point matters
    return scores.softmax(dim=0)
