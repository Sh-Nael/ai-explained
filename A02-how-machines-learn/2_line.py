import numpy as np
from sklearn.linear_model import LinearRegression
from data import X_train, X_test

middle = 36                              # the pixel we want to guess
others = [i for i in range(64) if i != middle]

for name, inputs in [("one neighbor", [44]), ("two neighbors", [28, 44]), ("all others", others)]:
    line = LinearRegression()
    line.fit(X_train[:, inputs], X_train[:, middle])
    miss = np.abs(line.predict(X_test[:, inputs]) - X_test[:, middle])
    print(f"{name}: off by {16 * miss.mean():.1f} of 16")
