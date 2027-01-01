import torch
from model import tokenizer, chances

text = "The sky appears blue because"
for ticket in [1, 2, 3]:                             # three tries, three sentences
    torch.manual_seed(ticket)
    answer = text
    print(f"{ticket}: {text}", end="", flush=True)
    for step in range(20):
        drawn = torch.multinomial(chances(answer), 1)    # the raffle: a likely token has more tickets
        new = tokenizer.decode(drawn)
        answer += new
        print(new.replace("\n", " "), end="", flush=True)   # you're watching it being calculated
    print("\n")
