# How AI Actually Works

The lab from episode 1 of **AI, Explained**. A small, free AI guesses the next word, and six small programs let you look inside while it does that.

## Run it in your browser

Nothing to install. You only need a Google account. Click, wait for the page, and press the play button next to a program:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sh-Nael/ai-explained/blob/main/A01-how-ai-actually-works/lab.ipynb)

The first time you use Google Colab, Google asks you to accept its terms. Google Colab shows a warning that the notebook wasn't written by Google. That's normal for everything that's opened from GitHub. It's a normal Jupyter notebook, so if you already use Jupyter or VS Code, download `lab.ipynb` and open it there.

## Run it on your own computer

You need [Python 3](https://www.python.org/downloads/). Download this folder, open a terminal in it, and type:

```
python -m pip install -r requirements.txt
python 4_next_word.py
```

On Linux and macOS the command may be `python3` instead of `python`. The first start downloads the AI (about 730 MB). A graphics card isn't needed.

## What each program does

| Program | What it shows |
|---|---|
| `1_tokens.py` | A question is cut into pieces, and how many numbers this AI has |
| `2_neighbors.py` | Words that belong together stand close together: Monday and Tuesday, sea and lake, butter and cheese |
| `3_blue.py` | The word *blue* starts at the same place in two sentences, and moves towards *sad* in one of them, layer by layer |
| `4_next_word.py` | The eight most likely next words, with their chances |
| `5_write.py` | The raffle: three tries, three different sentences |
| `6_flat.py` | A year it knows, and a lighthouse that doesn't exist |

## Good to know

- The AI is [SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M) by Hugging Face, license Apache 2.0. It's much smaller than the one in the video, it only continues texts, and it often says things that are wrong.
- `3_blue.py` is an honest experiment, not a law. It worked in four of the five pairs of sentences that I tried. With *The widow is blue*, it didn't.
- The results in the lab come from Python 3.12, PyTorch 2.11 and Transformers 5.2. With other versions a number can differ slightly.
