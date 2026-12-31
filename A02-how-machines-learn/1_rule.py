from data import X_test, y_test

middle = X_test[:, [27, 28, 35, 36]].mean(axis=1)
says_zero = middle < 0.125               # hardly any ink in the middle

is_zero = y_test == 0
print("zeros found:   ", (says_zero & is_zero).sum(), "of", is_zero.sum())
print("false alarms:  ", (says_zero & ~is_zero).sum())
