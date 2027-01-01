# How Machines Learn

Ten small programs from episode 2 of **AI, Explained**. They teach a machine to read handwritten digits in several ways, test it on pictures it has never seen, sort pictures without any labels, find a way through a maze by trying, and let six methods take the same exam.

## Run them in your browser

Nothing to install. You only need a Google account. Click, wait for the page, and press the play button next to a program:

| | |
|---|---|
| **Part 1**, learning from examples (programs 1 to 6) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sh-Nael/ai-explained/blob/main/A02-how-machines-learn/lab_part_1.ipynb) |
| **Part 2**, trust, and learning without answers (programs 7 to 10) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sh-Nael/ai-explained/blob/main/A02-how-machines-learn/lab_part_2.ipynb) |

They're normal Jupyter notebooks, so if you already use Jupyter or VS Code, download the two `.ipynb` files and open them there.

The first time you use Google Colab, Google asks you to accept its terms. Google Colab shows a warning that the notebook wasn't written by Google. That's normal for everything that's opened from GitHub.

## Run them on your own computer

You need [Python 3](https://www.python.org/downloads/). Download this folder, open a terminal in it, and install the two toolboxes:

```
python -m pip install -r requirements.txt
```

Then start any program:

```
python 1_rule.py
```

On Linux and macOS the command may be `python3` instead of `python`. Keep all files in the same folder: every program except `2_line.py` and `9_reward.py` loads its pictures through `data.py`.

## What each one does

| Program | What it shows | Method | Output |
|---|---|---|---|
| `1_rule.py` | A rule written by hand: little ink in the middle means zero | no learning | `zeros found: 49 of 54`, `false alarms: 10` |
| `2_line.py` | Guessing a number: what should an apartment cost, if you know what three friends pay? | linear regression | `rent for 50: 1033` |
| `3_remember.py` | Learning by remembering: find the closest known picture | nearest neighbor | `right: 531 of 540` |
| `4_adjust.py` | Learning by adjusting 650 numbers: guess, compare, correct | logistic regression | `right: 525 of 540` |
| `5_svm.py` | The widest street between two groups, and the few pictures that hold it | support vector machine | `held by 16 of 251 pictures`, `linear right: 532 of 540`, `rbf right: 533 of 540` |
| `6_exam.py` | Learned by heart or understood? Known pictures against new ones | decision tree | `15 known 100% new 84%` (last line) |
| `7_groups.py` | Finding groups without any labels | k-means | `finished after 17 steps` and the ten group sizes |
| `8_pca.py` | Squeezing 64 numbers into a few | principal component analysis (PCA) | `10 numbers: keeps 74%, right: 526` |
| `9_reward.py` | Learning by trying, with a small prize nearby and a big one far away | reinforcement learning (Q-learning) | `attempt 1000 prize 10 steps 10` (last line) |
| `10_compare.py` | Six methods, one exam, and the same exam with every picture moved by one pixel | the methods from programs 3 to 6, plus random forest and gradient boosting | `support vector machine 533 275` (first number: normal, second: moved) |

These results come from Python 3.12, NumPy 1.26 and scikit-learn 1.10. With other versions a number can differ slightly.

## Now change them

**Make the steps tiny.** In `4_adjust.py`, change `rate = 0.1` to `rate = 0.0001`. The machine still learns, but very slowly.

**Move the pictures by one pixel.** Add these lines at the end of `4_adjust.py`:

```python
moved = np.zeros((len(X_test), 8, 8))
moved[:, :, 1:] = X_test.reshape(-1, 8, 8)[:, :, :-1]    # one pixel to the right
guess = (moved.reshape(-1, 64) @ W.T + b).argmax(axis=1)
print("moved by one pixel:", (guess == y_test).sum(), "of", len(y_test))
```

**Take away the curiosity.** In `9_reward.py`, change the line that starts with `curious =` to `curious = 0`. See which prize it finds.

**Keep fewer numbers.** In `8_pca.py`, add `5` to the list `[2, 3, 10, 20, 30]`. How many digits can the machine still read?

## The pictures

The 1,797 digits come with scikit-learn. They are a copy of the test set of the [Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) data by E. Alpaydin and C. Kaynak, UCI Machine Learning Repository, [doi.org/10.24432/C50P49](https://doi.org/10.24432/C50P49), license [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
