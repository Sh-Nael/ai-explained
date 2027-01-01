import torch
from model import tokenizer, chances

text = "The sky appears blue because"
for ticket in [1, 2, 3]:                             # three tries, three sentences
    torch.manual_seed(ticket)
    answer = text
    for step in range(25):
        c = chances(answer)
        drawn = torch.multinomial(c, 1)              # the raffle: a likely token has more tickets
        answer += tokenizer.decode(drawn)
    print(f"{ticket}: {answer}\n")
