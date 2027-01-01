from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from data import X_train, X_test, y_train, y_test

for n in [2, 3, 10, 20, 30]:
    squeeze = PCA(n).fit(X_train)
    small, small_test = squeeze.transform(X_train), squeeze.transform(X_test)
    reader = KNeighborsClassifier(1).fit(small, y_train)
    print(n, "numbers: keeps", f"{squeeze.explained_variance_ratio_.sum():.0%},",
          "right:", (reader.predict(small_test) == y_test).sum())
