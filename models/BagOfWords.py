import numpy as np
import re

class BagOfWords:
    def __init__(self):
        self.vocabulary = None

    @staticmethod
    def _tokenize(text):
        return re.findall(r"\b\w+\b", text.lower())

    def fit(self, X):
        # get all unique words
        words = set()
        for text in X:
            words.update(self._tokenize(text))

        # assign a column to each word
        self.vocabulary = {word: idx for idx, word in enumerate(sorted(words))}
        return self

    def transform(self, X):
        if self.vocabulary is None:
            raise ValueError("Call fit before transform")

        counts = np.zeros((len(X), len(self.vocabulary)), dtype=int)

        # count known words in each document
        for i, text in enumerate(X):
            for word in self._tokenize(text):
                if word in self.vocabulary:
                    idx = self.vocabulary[word]
                    counts[i, idx] += 1

        return counts

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)