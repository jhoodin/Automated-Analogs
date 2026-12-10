#!/usr/bin/env python

import numpy as np


def weighted_distance(w, a, b):
    """
    Calculate the weighted Euclidean distance between two feature vectors.

    Each squared feature difference is multiplied by its weight before
    summing, so features with larger weights have more influence on the
    distance.

    Parameters
    ----------
    w : array-like of shape (n_features,)
        Non-negative weight for each feature.
    a : array-like of shape (n_features,)
        First feature vector.
    b : array-like of shape (n_features,)
        Second feature vector.

    Returns
    -------
    float
        The weighted Euclidean distance, ``sqrt(sum(w * (a - b) ** 2))``.
    """
    return np.sqrt(np.sum(w * (a - b) ** 2))


class KNN:
    """
        K-nearest-neighbors regressor that uses a weighted Euclidean distance.

        A prediction is the unweighted mean of the target values of the ``k``
        training points closest to the query point.

        Parameters
        ----------
        k : int, default=3
            Number of nearest neighbors used to make each prediction.

        Attributes
        ----------
        X_train : numpy.ndarray of shape (n_samples, n_features)
            Training feature matrix, stored by ``fit``.
        y_train : numpy.ndarray of shape (n_samples,)
            Training target values, stored by ``fit``.
        w : numpy.ndarray of shape (n_features,)
            Feature weights used in the distance calculation.
        closest_points : numpy.ndarray of shape (k,)
            Row positions in ``X_train`` of the nearest neighbors of the most
            recently predicted point.
        closest_distances : numpy.ndarray of shape (k,)
            Weighted distances to those neighbors, in the same order as
            ``closest_points``.
        """

    def __init__(self, k=3):
        """
        Initialize the model with the number of neighbors to use.

        Parameters
        ----------
        k : int, default=3
            Number of nearest neighbors used to make each prediction.
        """
        self.k = k
        self.X_train = None
        self.y_train = None
        self.w = None
        self.closest_points = None
        self.closest_distances = None

    def fit(self, X, y, w):
        """
        Store the training data and feature weights.

        KNN is a lazy learner: no model is estimated here. The data is
        converted to float arrays and kept for use at prediction time.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training feature matrix.
        y : array-like of shape (n_samples,)
            Training target values.
        w : array-like of shape (n_features,)
            Weight for each feature in the distance calculation.
        """
        self.X_train = np.asarray(X, dtype=float)
        self.y_train = np.asarray(y, dtype=float)
        self.w = np.asarray(w, dtype=float)

    def predict(self, X):
        """
        Predict target values for one or more feature vectors.

        Parameters
        ----------
        X : array-like of shape (n_queries, n_features) or (n_features,)
            Points to predict. A single 1-D feature vector is treated as
            one query.

        Returns
        -------
        numpy.ndarray of shape (n_queries,)
            Predicted target value for each query point.

        Notes
        -----
        ``closest_points`` and ``closest_distances`` are overwritten for
        each query, so after this call they describe only the last point
        in ``X``.
        """
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:               # a single feature vector
            X = X.reshape(1, -1)
        return np.array([self._predict(x) for x in X])

    def _predict(self, x):
        """
        Predict the target value for a single feature vector.

        Computes the weighted distance from ``x`` to every training point,
        records the ``k`` nearest neighbors and their distances, and returns
        the mean of their target values.

        Parameters
        ----------
        x : numpy.ndarray of shape (n_features,)
            A single query point.

        Returns
        -------
        float
            Mean target value of the ``k`` nearest training points.
        """
        distances = [weighted_distance(self.w, x, x_train) for x_train in self.X_train]
        k_indices = np.argsort(distances)[:self.k]
        self.closest_points = k_indices
        self.closest_distances = np.asarray(distances)[k_indices]
        return np.mean(self.y_train[k_indices])


