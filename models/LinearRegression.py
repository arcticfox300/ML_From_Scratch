import numpy as np

class LinearRegression:
    def __init__(self, max_iter=100, lr=1e-1, verbose=False):
        self.W = None
        self.b = None
        self.verbose = verbose

        self.max_iter = max_iter
        self.lr = lr

    def fit(self, X, y):
        y = np.asarray(y).reshape(-1, 1)
        self.W = np.random.rand(X.shape[1], 1)
        self.b = np.random.random()

        for epoch in range(self.max_iter):
            y_pred = X @ self.W + self.b
            error = (y - y_pred)

            w_gradient = -2 * (X.T @ error) / X.shape[0]
            b_gradient = -2 * np.mean(error)

            self.W -= self.lr * w_gradient
            self.b -= self.lr * b_gradient

            if epoch % 10 == 0 and self.verbose is True:
                print(f"Epoch: {epoch}", np.mean(error ** 2))

    def predict(self, X):
        return X @ self.W + self.b
