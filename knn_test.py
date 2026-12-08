#!/usr/bin/env python

import numpy as np
from sklearn import datasets
from sklearn.model_selection import train_test_split

from knn import KNN


def mse(y_true, y_predicted):
    return np.mean((y_true - y_predicted)**2)


X, y = datasets.make_regression(n_samples=100, n_features=3, noise=20, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


regressor = KNN(k=3)
regressor.fit(X_train, y_train)
predictions = regressor.predict(X_test)

mse_value = mse(y_test, predictions)
print('MSE:', round(mse_value, 0))
