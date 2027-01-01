from model import tokenizer, chances

def guess(text, how_many=8):
    c = chances(text)
    print(text, "...")
    for chance, token in zip(*c.topk(how_many)):
        print(f"  {chance:5.1%}  {'#' * int(chance * 60):30} {tokenizer.decode(token)!r}")

guess("Did you remember to buy the")
guess("The sky is")
guess("I've been so")
