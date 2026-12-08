#!/usr/bin/env python

import numpy as np
import pandas as pd

from automated_analogs import AutoAnalogs


def mse(y_true, y_predicted):
    return np.mean((y_true - y_predicted)**2)


data = pd.read_csv('example_stores.csv')

X = data.drop(columns='sales')
y = data['sales']

analog_engine = AutoAnalogs(X, y)
analog_engine.fit(d1w1=0.30, d1w2=0.30, d1w3=0.40, d2w1=0.4, d2w2=0.4, d2w3=0.2, analog_count=3)
predictions = analog_engine.predict(X)

mse_value = mse(y, predictions)
print('MSE:', round(mse_value, 0))
print('RMSE:', round(np.sqrt(mse_value), 0))
print('Mean Absolute Percent Error (MAPE): %.1f%%' % (100 * np.mean(np.abs((y - predictions) / y))))
print('Median Absolute Percent Error (MAPE): %.1f%%' % (100 * np.median(np.abs((y - predictions) / y))))
print('Baseline RMSE (predict the mean):', round(y.std(ddof=0), 0))
print('Improvement from Baseline: %.1f%%' % (100 * (((y.std(ddof=0) - np.sqrt(mse_value)) / (y.std(ddof=0))) )))
