import torch
from model import tokenizer, ai

def places(text):                                    # the place of the last word, after every layer
    with torch.no_grad():
        out = ai(**tokenizer(text, return_tensors="pt"), output_hidden_states=True)
    return torch.stack([layer[0, -1] for layer in out.hidden_states])

sky, person = "The sky is so", "I've been so"
words = ["green", "red", "sad", "lonely"]
compare = {w: (places(f"{sky} {w}") + places(f"{person} {w}")) / 2 for w in words}
middle = sum(compare.values()) / 4

def mood(place, layer):                              # below zero: near the colors, above zero: near sad
    near = [torch.cosine_similarity(place[layer] - middle[layer], compare[w][layer] - middle[layer], dim=0) for w in words]
    return ((near[2] + near[3] - near[0] - near[1]) / 2).item()

a, b = places(sky + " blue"), places(person + " blue")
print("after layer   sky is so blue   I've been so blue")
for layer in [0, 8, 16, 24, 28]:                     # the very last layers prepare the next word
    print(f"{layer:11}   {mood(a, layer):14.2f}   {mood(b, layer):17.2f}")
