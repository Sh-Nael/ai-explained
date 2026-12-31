import numpy as np
from data import X_train, X_test, y_train, y_test

def read(picture):
    distance = ((X_train - picture) ** 2).sum(axis=1)
    return y_train[distance.argmin()]    # label of the closest example

guess = np.array([read(p) for p in X_test])
print("right:", (guess == y_test).sum(), "of", len(y_test))
