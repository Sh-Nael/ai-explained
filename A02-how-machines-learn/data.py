from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

X, y = load_digits(return_X_y=True)      # 1,797 pictures, 64 numbers each
X = X / 16                               # 0 = paper, 1 = full ink

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0, stratify=y)
