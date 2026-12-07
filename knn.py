#!/usr/bin/env python


import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d import axes3d
import matplotlib.pyplot as plt

from knn_parameters import *


class AutoAnalogs:
    """
    Finds analog stores for a new site and predicts its sales.

    Loads store and new-site data from CSV files, filters stores to the same
    location type and density class as the new site, normalizes the
    variables, and ranks stores by weighted distance to the site. The
    closest stores are the analogs, and predicted sales is their mean sales.

    AutoAnalogs(store_path, site_path, analog_count=3)
    - stores_path: str
        the pathname to the stores file (must be in .csv format)
    - site_path: str
        the pathname to the new site file (must be in .csv format)
    - analog_count: int
        the number of closest stores to be returned as analogs

    Attributes:
    closest_stores: pd.DataFrame
        The analog stores
    other_stores: pd.DataFrame
        The remaining stores in the training set (with the same density and location type).
    predicted_sales: int
        Mean sales of the analog stores, rounded

    Methods:
    show_analogs(): returns the new site attributes along with the attributes of the selected analog stores
    show_graph(): plots a 3-dimensional display of the site relative to the existing stores of the same
                    type and density class. The three axis display retail density, income, and employment.
                    The chosen analog stores and the new site are displayed in orange.
    export_analogs(pathname): exports the analog stores to a .csv file at the provided 'pathname'.
    """
    def __init__(self, stores_path, site_path, analog_count=3):
        self.stores_path = stores_path
        self.site_path = site_path
        self.analog_count = analog_count
        self.all_stores = None
        self.new_site = None
        self.site_loc_type = None
        self.site_dens_class = None
        self.training_set = None
        self.Y1 = None
        self.Y2 = None
        self.Y3 = None
        self.closest_store_ids = None
        self.other_store_ids = None
        self.closest_stores = None
        self.other_stores = None
        self.predicted_sales = None
        self.__import_data()
        self.__create_training_set()
        self.__normalize_data()
        self.__calculate_weighted_distance()
        self.__find_closest_stores()
        self.__predict_sales()

    def __import_data(self):
        self.all_stores = pd.read_csv(self.stores_path, index_col='store_id')
        print('Store file has been imported!')
        self.new_site = pd.read_csv(self.site_path, index_col='site_id')
        print('New site file has been imported!')

    def __create_training_set(self):
        self.site_loc_type = self.new_site['loc_type_id'].iloc[0]
        self.site_dens_class = self.new_site['dens_class_id'].iloc[0]
        self.training_set = self.all_stores[
            (self.all_stores['loc_type_id'] == self.site_loc_type)
            &
            (self.all_stores['dens_class_id'] == self.site_dens_class)
        ].copy()
        print('Training set has been created!')

    def __normalize_data(self):
        ret = None
        inc = None
        emp = None
        if self.site_dens_class == 1:
            ret = D1_RET
            inc = D1_INC
            emp = D1_EMP
        elif self.site_dens_class == 2:
            ret = D2_RET
            inc = D2_INC
            emp = D2_EMP

        self.training_set['x1'] = \
            (self.training_set[ret] - self.training_set[ret].mean()) \
            / self.training_set[ret].std()
        self.training_set['x2'] = \
            (self.training_set[inc] - self.training_set[inc].mean()) \
            / self.training_set[inc].std()
        self.training_set['x3'] = \
            (self.training_set[emp] - self.training_set[emp].mean()) \
            / self.training_set[emp].std()

        self.Y1 = \
            ((self.new_site[ret] - self.training_set[ret].mean())
                / self.training_set[ret].std()).iloc[0]
        self.Y2 = \
            ((self.new_site[inc] - self.training_set[inc].mean())
                / self.training_set[inc].std()).iloc[0]
        self.Y3 = \
            ((self.new_site[emp] - self.training_set[emp].mean())
                / self.training_set[emp].std()).iloc[0]

        print('Values have been normalized!')

    def __calculate_weighted_distance(self):
        w1 = None
        w2 = None
        w3 = None
        if self.site_dens_class == 1:
            w1 = D1_W1
            w2 = D1_W2
            w3 = D1_W3
        elif self.site_dens_class == 2:
            w1 = D2_W1
            w2 = D2_W2
            w3 = D2_W3

        self.training_set['distance'] = np.sqrt(
            w1 * (self.training_set['x1'] - self.Y1)**2 +
            w2 * (self.training_set['x2'] - self.Y2)**2 +
            w3 * (self.training_set['x3'] - self.Y3)**2
        )
        print('Distances have been calculated!')

    def __find_closest_stores(self):
        self.closest_store_ids = self.training_set.sort_values('distance',ascending=True).iloc[:self.analog_count].index
        self.other_store_ids = self.training_set.sort_values('distance',ascending=True).iloc[self.analog_count:].index
        self.closest_stores = self.all_stores.loc[self.closest_store_ids].copy()
        self.other_stores = self.all_stores.loc[self.other_store_ids].copy()
        print('Analogs stores have been selected!')

    def __predict_sales(self):
        self.predicted_sales = int(round(self.closest_stores['sales'].mean(), 0))
        print(f'Predicted sales: ${self.predicted_sales:,}')

    def show_analogs(self):
        print(self.new_site.transpose(), '\n\n\n', self.closest_stores.transpose())

    def export_analogs(self, pathname):
        self.closest_stores.to_csv(pathname)
        print('The analog stores have been exported!')

    def show_graph(self):

        ret = None
        inc = None
        emp = None
        if self.site_dens_class == 1:
            ret = D1_RET
            inc = D1_INC
            emp = D1_EMP
            lab = D1_LABELS
        elif self.site_dens_class == 2:
            ret = D2_RET
            inc = D2_INC
            emp = D2_EMP
            lab = D2_LABELS

        fig = plt.figure(figsize=(15, 12), dpi=100)
        ax = fig.add_subplot(projection='3d')
        ax.grid(True, color='#323232')
        ax.set_facecolor('white')
        ax.figure.set_facecolor('#121212')
        ax.tick_params(axis='x', color='white')
        ax.tick_params(axis='y', color='white')
        ax.set_xlabel(lab[0])
        ax.set_ylabel(lab[1])
        ax.set_zlabel(lab[2])

        ax.scatter(self.closest_stores[ret], self.closest_stores[inc], self.closest_stores[emp],
                   color='orange', s=60, depthshade=False)

        ax.scatter(self.other_stores[ret], self.other_stores[inc], self.other_stores[emp],
                   color='#104DCA', s=60, depthshade=False)

        ax.scatter(self.new_site[ret], self.new_site[inc], self.new_site[emp],
                   color='orange', marker='*', s=200, zorder=100, depthshade=False)

        for i in range(len(self.closest_stores[ret])):
            ax.plot([self.new_site[ret].iloc[0], self.closest_stores[ret].iloc[i]],
                    [self.new_site[inc].iloc[0], self.closest_stores[inc].iloc[i]],
                    [self.new_site[emp].iloc[0], self.closest_stores[emp].iloc[i]],
                    color='orange', linestyle='--', linewidth=1)

        for i in range(len(self.other_stores[ret])):
            ax.plot([self.new_site[ret].iloc[0], self.other_stores[ret].iloc[i]],
                    [self.new_site[inc].iloc[0], self.other_stores[inc].iloc[i]],
                    [self.new_site[emp].iloc[0], self.other_stores[emp].iloc[i]],
                    color='#104DCA', linestyle='--', linewidth=1)

        for _, row in self.closest_stores.iterrows():
            ax.text(row[ret]+0.5, row[inc], row[emp]+300, str(row['store_name']), color='#B36B00', fontsize=9)

        for _, row in self.other_stores.iterrows():
            ax.text(row[ret]+0.5, row[inc], row[emp]+300, str(row['store_name']), color='#104DCA', fontsize=9)

        for store_name, row in self.new_site.iterrows():
            ax.text(row[ret]+0.5, row[inc], row[emp]+300, 'New Site', color='black', fontsize=9)

        plt.tight_layout()
        plt.show()
