import numpy as np
from data import X

rng = np.random.default_rng(3)
center = X[rng.choice(len(X), 10, replace=False)]   # ten pictures as a start

for step in range(100):
    distance = ((X[:, None] - center) ** 2).sum(axis=2)
    group = distance.argmin(axis=1)                 # join the nearest center
    new = np.array([X[group == g].mean(axis=0) for g in range(10)])
    if np.allclose(new, center): break
    center = new                                    # move to the middle
print("finished after", step, "steps, group sizes", np.bincount(group))
