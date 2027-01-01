from model import tokenizer, chances

def digits(text):                                    # how sure is it about the next digit?
    c = chances(text)
    print(text + "_")
    for d in "0123456789":
        chance = c[tokenizer.encode(d)[0]].item()
        print(f"  {d}  {chance:6.1%}  {'#' * int(chance * 50)}")

digits("World War II ended in the year 194")
digits("The lighthouse in the village of Penmorvick was built in the year 188")
