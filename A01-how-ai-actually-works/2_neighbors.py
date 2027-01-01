import torch
from model import tokenizer, ai

words = ["Monday", "Tuesday", "Friday", "blue", "green", "red", "sea", "river", "lake", "milk", "cheese", "butter"]
places = ai.get_input_embeddings().weight.detach()   # the place of every token
def place(word): return places[tokenizer.encode(" " + word)[0]]

for word in words:
    near = {w: torch.cosine_similarity(place(word), place(w), dim=0).item() for w in words if w != word}
    best = sorted(near, key=near.get, reverse=True)[:2]
    print(f"{word:8} is closest to", " and ".join(best))
