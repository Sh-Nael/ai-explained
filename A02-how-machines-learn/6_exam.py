from sklearn.tree import DecisionTreeClassifier
from data import X_train, X_test, y_train, y_test

for depth in [1, 3, 5, 8, 12, 15]:
    tree = DecisionTreeClassifier(max_depth=depth, random_state=0)
    tree.fit(X_train, y_train)
    print(depth, f"known {tree.score(X_train, y_train):.0%}",
                 f"new {tree.score(X_test, y_test):.0%}")
