import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB
from data import X_train, X_test, y_train, y_test

moved = np.zeros((len(X_test), 8, 8))
moved[:, :, 1:] = X_test.reshape(-1, 8, 8)[:, :, :-1]    # one pixel to the right
moved = moved.reshape(-1, 64)

machines = {
    "nearest neighbor": KNeighborsClassifier(1),
    "logistic regression": LogisticRegression(max_iter=5000),
    "support vector machine": SVC(),
    "decision tree": DecisionTreeClassifier(random_state=0),
    "random forest": RandomForestClassifier(300, random_state=0),
    "gradient boosting": HistGradientBoostingClassifier(random_state=0),
    "naive bayes": GaussianNB(),
}
for name, machine in machines.items():
    machine.fit(X_train, y_train)
    print(f"{name:24}", (machine.predict(X_test) == y_test).sum(),
          (machine.predict(moved) == y_test).sum())
