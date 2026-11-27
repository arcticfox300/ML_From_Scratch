import numpy as np

class LogisticRegression:
    def __init__(self, max_iter=100, lr=1e-4, threshold=0.5, verbose=False):
        self.max_iter = max_iter
        self.lr = lr
        self.threshold = threshold
        self.verbose = True

        self.W = None
        self.b = None

    @staticmethod
    def _sigmoid(x):
        return 1 / (1 + np.exp(-x))

    @staticmethod
    def _log_loss(y_true, y_pred):
        return - (y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred)).mean()

    def fit(self, X, y):
        y = np.asarray(y).reshape(-1, 1)
        self.W = np.random.rand(X.shape[1], 1)
        self.b = np.random.random()

        for epoch in range(self.max_iter):
            y_pred = self._sigmoid(X @ self.W + self.b)
            error = y_pred - y

            w_gradient = (X.T @ error) / X.shape[0]
            b_gradient = error.mean()

            self.W -= self.lr * w_gradient
            self.b -= self.lr * b_gradient

            if epoch % 10 == 0 and self.verbose:
                print(f"Epoch: {epoch} ", self._log_loss(y, y_pred))

    def predict(self, X):
        y = self._sigmoid(X @ self.W + self.b)
        return y > self.threshold