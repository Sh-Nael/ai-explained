import numpy as np
from sklearn.svm import SVC
from data import X_train, X_test, y_train, y_test

two = y_train < 2                        # only the zeros and the ones
border = SVC(kernel="linear", C=1000).fit(X_train[two], y_train[two])
edge = border.support_                   # the pictures that hold the border
print("held by", len(edge), "of", two.sum(), "pictures")

again = SVC(kernel="linear", C=1000).fit(X_train[two][edge], y_train[two][edge])
print("same border without the others:", np.allclose(border.coef_, again.coef_, atol=0.001))

for kernel in ["linear", "rbf"]:         # straight borders, curved borders
    machine = SVC(kernel=kernel).fit(X_train, y_train)
    print(kernel, "right:", (machine.predict(X_test) == y_test).sum(), "of", len(y_test))
