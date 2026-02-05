from sklearn.linear_model import LinearRegression

def train_baseline(X, y):
    model = LinearRegression()
    model.fit(X, y)
    return model
