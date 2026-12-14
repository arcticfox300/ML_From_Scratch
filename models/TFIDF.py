import numpy as np

class TFIDF:
    def __init__(self):
        self.vocabulary = None
        self.idf = None

    @staticmethod
    def _tokenize(text):
        text = text.lower()

        for char in ".,!?;:":
            text = text.replace(char, " ")

        return text.split()

    def fit(self, X):
        # tokenize all documents
        documents = [self._tokenize(text) for text in X]

        # create the vocabulary
        words = set()
        for document in documents:
            words.update(document)

        self.vocabulary = {word: i for i, word in enumerate(sorted(words))}

        # count how many documents contain each word
        df = np.zeros(len(self.vocabulary))

        for document in documents:
            for word in set(document):
                idx = self.vocabulary[word]
                df[idx] += 1

        # calculate inverse document frequency
        self.idf = np.log((len(X) + 1) / (df + 1)) + 1

    def transform(self, X):
        tf = np.zeros((len(X), len(self.vocabulary)))

        # count word frequencies
        for i, text in enumerate(X):
            for word in self._tokenize(text):
                if word in self.vocabulary:
                    idx = self.vocabulary[word]
                    tf[i, idx] += 1

        # calculate tf-idf
        tfidf = tf * self.idf

        # normalize each document
        for i in range(len(X)):
            norm = np.linalg.norm(tfidf[i])

            if norm > 0:
                tfidf[i] /= norm

        return tfidf

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)