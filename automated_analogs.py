#!/usr/bin/env python

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from knn_parameters import *
from knn import KNN

class AutoAnalogs:

    def __init__(self, X, y):
        self.X = X
        self.y = y
        self.d1w = None
        self.d2w = None

    def fit(self, d1w1=D1_W1, d1w2=D1_W2, d1w3=D1_W3, d2w1=D2_W1, d2w2=D2_W2, d2w3=D2_W2, analog_count=3):
        self.d1w = np.array([d1w1, d1w2, d1w3])
        self.d2w = np.array([d2w1, d2w2, d2w3])
        self.analog_count = analog_count

    def predict(self, X):
        predicted_sales = [self._predict(row) for _, row in X.iterrows()]
        return np.array(predicted_sales)

    def _predict(self, x):
        dens_class = x['dens_class_id']
        if dens_class == 1:
            w, cols = self.d1w, [D1_RET, D1_INC, D1_EMP]
        elif dens_class == 2:
            w, cols = self.d2w, [D2_RET, D2_INC, D2_EMP]
        else:
            raise ValueError(f'Unknown density class ID {dens_class}')

        X_train, y_train = self._create_Xy_train(x, cols)

        mu = X_train.mean()
        sd = X_train.std(ddof=0).replace(0, 1)
        X_train_s = (X_train - mu) / sd
        x_s = (x[cols].astype(float) - mu) / sd

        knn = KNN(k=self.analog_count)
        knn.fit(X_train_s, y_train, w=w)
        return knn.predict(x_s.to_numpy())[0]

    def _create_Xy_train(self, x, cols):
        # Same location type + density class, excluding the site itself
        mask = ((self.X['loc_type_id'] == x['loc_type_id'])
                & (self.X['dens_class_id'] == x['dens_class_id'])
                & (self.X['store_id'] != x['store_id']))
        X_train = self.X.loc[mask, cols].astype(float)
        y_train = self.y.loc[mask]
        return X_train, y_train
