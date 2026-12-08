#!/usr/bin/env python

import numpy as np


def weighted_distance(w, a, b):
    """ Calculate the weighted Euclidean distance of two feature vectors. """
    return np.sqrt(np.sum(w * (a - b) ** 2))


class KNN:
    def __init__(self, k=3):
        self.k = k
        self.X_train = None
        self.y_train = None
        self.w = None

    def fit(self, X, y, w):
        self.X_train = np.asarray(X, dtype=float)
        self.y_train = np.asarray(y, dtype=float)
        self.w = np.asarray(w, dtype=float)

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:               # a single feature vector
            X = X.reshape(1, -1)
        return np.array([self._predict(x) for x in X])

    def _predict(self, x):
        # 1. compute the distance
        distances = [weighted_distance(self.w, x, x_train) for x_train in self.X_train]
        k_indices = np.argsort(distances)[:self.k]
        return np.mean(self.y_train[k_indices])


