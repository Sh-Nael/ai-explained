from model import tokenizer, ai

text = "Why is the sky blue?"
pieces = tokenizer.tokenize(text)
print(len(pieces), "tokens:", [p.replace("Ġ", " ") for p in pieces])
print("different tokens it knows:", ai.config.vocab_size)
print("numbers for each token:   ", ai.config.hidden_size)
print("layers:                   ", ai.config.num_hidden_layers)
print("parameters:               ", f"{sum(p.numel() for p in ai.parameters()):,}")
