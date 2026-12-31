import numpy as np
from data import X_train, X_test, y_train, y_test

W = np.zeros((10, 64))                   # one sheet of 64 weights per digit
b = np.zeros(10)                         # and one extra number per digit
rate = 0.1

def shares(picture):
    score = W @ picture + b              # ink times weight, added up
    e = np.exp(score - score.max())
    return e / e.sum()                   # ten shares, together 1

for lap in range(30):
    for i in np.random.default_rng(lap).permutation(len(X_train)):
        target = np.zeros(10)
        target[y_train[i]] = 1
        error = target - shares(X_train[i])
        W += rate * np.outer(error, X_train[i])
        b += rate * error

guess = (X_test @ W.T + b).argmax(axis=1)
print("right:", (guess == y_test).sum(), "of", len(y_test))
