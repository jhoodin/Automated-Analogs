#!/usr/bin/env python

import numpy as np


def weighted_distance_matrix(w, X_query, X_train):
    """
    Calculate weighted Euclidean distances between every query point and
    every training point in one vectorized operation.

    Parameters
    ----------
    w : numpy.ndarray of shape (n_features,)
        Non-negative weight for each feature.
    X_query : numpy.ndarray of shape (n_queries, n_features)
        Points to measure distances from.
    X_train : numpy.ndarray of shape (n_samples, n_features)
        Training points to measure distances to.

    Returns
    -------
    numpy.ndarray of shape (n_queries, n_samples)
        Element ``[q, s]`` is the weighted distance from query ``q`` to
        training point ``s``.
    """
    # Broadcasting (n_queries, 1, n_features) - (1, n_samples, n_features)
    # gives a (n_queries, n_samples, n_features) array of feature differences
    diff = X_query[:, np.newaxis, :] - X_train[np.newaxis, :, :]
    # Weight the squared differences and sum across the feature axis
    return np.sqrt(np.sum(w * diff ** 2, axis=2))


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
        self.all_closest_points = None
        self.all_closest_distances = None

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
        in ``X``. ``all_closest_points`` and ``all_closest_distances``
        hold the neighbors of every point.
        """
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:               # a single feature vector
            X = X.reshape(1, -1)

        distances = weighted_distance_matrix(self.w, X, self.X_train)

        # kind='stable' makes ties resolve to the lower row position.
        k_indices = np.argsort(distances, axis=1, kind='stable')[:, :self.k]
        k_distances = np.take_along_axis(distances, k_indices, axis=1)

        # Store neighbors for every query, plus the last one for
        # backward compatibility with code that reads closest_points
        self.all_closest_points = k_indices
        self.all_closest_distances = k_distances
        self.closest_points = k_indices[-1]
        self.closest_distances = k_distances[-1]

        # Indexing gives a (n_queries, k) array of neighbor targets;
        # average across the neighbor axis
        return self.y_train[k_indices].mean(axis=1)