import numpy as np

class LassoRegression:
    def __init__(self, max_iter=100, lr=1e-4, penalty=1.0, verbose=False):
        self.max_iter = max_iter
        self.lr = lr
        self.penalty = penalty
        self.verbose = verbose

        self.W = None
        self.b = None

    def fit(self, X, y):
        y = np.asarray(y).reshape(-1, 1)
        self.W = np.random.rand(X.shape[1], 1)
        self.b = np.random.random()

        for epoch in range(self.max_iter):
            y_pred = X @ self.W + self.b
            error = y - y_pred

            w_gradient = -2 * (X.T @ error) / X.shape[0] + self.penalty * np.sign(self.W)
            b_gradient = -2 * error.mean()

            self.W -= self.lr * w_gradient
            self.b -= self.lr * b_gradient

            if self.verbose and epoch % 10 == 0:
                mse = np.mean(error ** 2)
                loss = mse + self.penalty * np.sum(np.abs(self.W))
                print(f"Epoch: {epoch}, loss: {loss:.6f}")

    def predict(self, X):
        return X @ self.W + self.b