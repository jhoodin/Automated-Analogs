#!/usr/bin/env python

import pandas as pd #

from automated_analogs import AutoAnalogs

data = pd.read_csv('example_stores.csv')  # Existing stores

X = data.drop(columns='sales')
y = data['sales']

analog_engine = AutoAnalogs(X, y)
analog_engine.fit()
analog_engine.predict(X)
analog_engine.show_error()
analog_engine.predict_new_site('new_site1.csv')
