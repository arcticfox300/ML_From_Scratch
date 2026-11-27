import numpy as np
from collections import Counter

class KNearestNeighbours:
    def __init__(self, k):
        self.X = None
        self.y = None

        self.k = k

    def fit(self, X, y):
        self.X = np.asarray(X)
        self.y = np.asarray(y)

    def predict(self, X):
        X = np.asarray(X)
        predictions = [self._predict(x) for x in X]
        return predictions

    @staticmethod
    def euclidean_distance(x1, x2):
        return np.sqrt(np.sum((x1 - x2) ** 2))

    def _predict(self, x):
        # compute the distances
        distances = [self.euclidean_distance(x, x_train) for x_train in self.X]

        # get the closes k
        k_indices = np.argsort(distances)[:self.k]
        k_nearest_labels = [self.y[i] for i in k_indices]

        # majority vote
        most_common = Counter(k_nearest_labels).most_common()
        return most_common[0][0]
