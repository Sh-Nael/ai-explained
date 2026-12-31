# How Machines Learn

Six small programs from episode 2 of **AI, Explained**. They teach a machine to read handwritten digits, test it on pictures it has never seen, sort pictures without any labels, and find a way through a maze by trying.

## Run them

You need [Python 3](https://www.python.org/downloads/). Download this folder, open a terminal in it, and install the two toolboxes:

```
python -m pip install -r requirements.txt
```

Then start any program:

```
python 1_rule.py
```

On Linux and macOS the command may be `python3` instead of `python`. Keep all files in the same folder: programs 1 to 5 load their pictures through `data.py`.

## What each one does

| Program | What it shows | Output |
|---|---|---|
| `1_rule.py` | A rule written by hand: little ink in the middle means zero | `zeros found: 49 of 54`, `false alarms: 10` |
| `2_remember.py` | Learning by remembering: find the closest known picture | `right: 531 of 540` |
| `3_adjust.py` | Learning by adjusting 650 numbers: guess, compare, correct | `right: 525 of 540` |
| `4_exam.py` | Learned by heart or understood? Known pictures against new ones | `15 known 100% new 84%` (last line) |
| `5_groups.py` | Finding groups without any labels | `finished after 17 steps` |
| `6_reward.py` | Learning by trying, with a small prize nearby and a big one far away | `attempt 1000 prize 10 steps 10` (last line) |

These results come from Python 3.12, NumPy 1.26 and scikit-learn 1.10. With other versions a number can differ slightly.

## Now change them

**Make the steps tiny.** In `3_adjust.py`, change `rate = 0.1` to `rate = 0.0001`. The machine still learns, but very slowly.

**Move the pictures by one pixel.** Add these lines at the end of `3_adjust.py`:

```python
moved = np.zeros((len(X_test), 8, 8))
moved[:, :, 1:] = X_test.reshape(-1, 8, 8)[:, :, :-1]    # one pixel to the right
guess = (moved.reshape(-1, 64) @ W.T + b).argmax(axis=1)
print("moved by one pixel:", (guess == y_test).sum(), "of", len(y_test))
```

**Take away the curiosity.** In `6_reward.py`, change the line that starts with `curious =` to `curious = 0`. See which prize it finds.

## The pictures

The 1,797 digits come with scikit-learn. They are a copy of the test set of the [Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) data by E. Alpaydin and C. Kaynak, UCI Machine Learning Repository, [doi.org/10.24432/C50P49](https://doi.org/10.24432/C50P49), license [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
