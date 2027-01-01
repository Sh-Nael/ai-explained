from sklearn.linear_model import LinearRegression

size = [[40], [50], [60]]        # three friends: square meters
rent = [800, 1100, 1200]         # and what they pay

line = LinearRegression()
line.fit(size, rent)             # learn from the examples

answer = line.predict([[50]])    # 50 square meters?
print("rent for 50:", round(answer[0]))
print("for every square meter:", round(line.coef_[0]))
