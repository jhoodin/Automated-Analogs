#!/usr/bin/env python

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from knn_parameters import *
from knn import KNN


class AutoAnalogs:
    """
    Analog-based sales forecasting for retail sites.

    Each site's sales are predicted from its most similar existing stores
    ("analogs"). Analogs are found with a weighted k-nearest-neighbors search
    over three trade-area features (retail, income and employment). Only
    stores with the same location type and density class are candidates, and
    each density class has its own feature columns and weights.

    Parameters
    ----------
    X : pandas.DataFrame
        Store attributes. Must include ``store_id``, ``store_name``,
        ``loc_type_id``, ``dens_class_id`` and the feature columns named in
        ``knn_parameters`` for each density class.
    y : pandas.Series
        Sales for each store, aligned with the index of ``X``.

    Attributes
    ----------
    d1w : numpy.ndarray of shape (3,)
        Feature weights for density class 1, set by ``fit``.
    d2w : numpy.ndarray of shape (3,)
        Feature weights for density class 2, set by ``fit``.
    analog_count : int
        Number of analog stores used per prediction, set by ``fit``.
    predicted_sales : list of float
        In-sample predictions from the most recent call to ``predict``.
    new_site_data : pandas.DataFrame
        The single-row new-site data loaded by ``predict_new_site``.
    """

    def __init__(self, X, y):
        """
        Store the existing-store data used to find analogs.

        Parameters
        ----------
        X : pandas.DataFrame
            Store attributes, including IDs, location type, density class
            and the feature columns.
        y : pandas.Series
            Sales for each store, aligned with the index of ``X``.
        """
        self.X = X
        self.y = y
        self.d1w = None
        self.d2w = None
        self.predicted_sales = None
        self.new_site = None
        self.analog_count = None  # so predict_new_site can check that fit() was called
        self.new_site_data = None

        # NEW: precompute everything the leave-one-out search needs that does not
        # depend on the weights, so each fit/predict during tuning is just a few
        # small matrix operations
        self._groups = self._build_loo_groups()

    def _build_loo_groups(self):
        """
        Precompute scaled squared feature differences for every candidate pool.

        Stores are grouped by location type and density class. For store ``i``
        in a group, its candidate pool is every other store in the group, and
        its features are standardized with the mean and population standard
        deviation of that pool (the same leave-one-out scaling ``_predict``
        uses). When both stores are scaled with the same mean and standard
        deviation, the mean cancels out of the difference:

            (x_i - mu) / sd - (x_j - mu) / sd  =  (x_i - x_j) / sd

        so only the leave-one-out standard deviation is needed. This method
        stores ``(x_i - x_j)**2 / sd_i**2`` for every pair, which does not
        depend on the weights. The squared weighted distance is then that
        array multiplied by the weight vector.

        Returns
        -------
        list of dict
            One dict per group with keys ``positions`` (row positions in
            ``self.X``), ``dens_class``, ``scaled_sq_diff`` (array of shape
            (n, n, 3)) and ``y`` (sales of the group's stores).
        """
        groups = []
        keys = self.X[['loc_type_id', 'dens_class_id']]
        for (_, dens_class), idx in keys.groupby(['loc_type_id', 'dens_class_id']).indices.items():
            if dens_class == 1:
                cols = [D1_RET, D1_INC, D1_EMP]
            elif dens_class == 2:
                cols = [D2_RET, D2_INC, D2_EMP]
            else:
                # raise at predict time (like _predict), not when the class is created
                groups.append({'positions': idx, 'dens_class': dens_class})
                continue

            Xg = self.X.iloc[idx][cols].to_numpy(dtype=float)   # (n, 3)
            n = len(Xg)

            if n > 1:
                # Leave-one-out population variance for each store's pool.
                # Centering on the group mean first keeps the arithmetic accurate.
                c = Xg - Xg.mean(axis=0)
                ss = (c ** 2).sum(axis=0)                       # group sum of squares
                ss_loo = ss - (n / (n - 1)) * c ** 2            # sum of squares without store i
                var_loo = np.clip(ss_loo / (n - 1), 0, None)    # clip tiny negative rounding errors
                sd_loo = np.sqrt(var_loo)
                sd_loo[sd_loo < 1e-12] = 1.0                    # same zero-sd rule as _predict
            else:
                sd_loo = np.ones_like(Xg)                       # pool is empty; never used

            diff = Xg[:, np.newaxis, :] - Xg[np.newaxis, :, :]  # (n, n, 3): x_i - x_j
            scaled_sq_diff = (diff / sd_loo[:, np.newaxis, :]) ** 2

            groups.append({
                'positions': idx,
                'dens_class': dens_class,
                'scaled_sq_diff': scaled_sq_diff,
                'y': self.y.iloc[idx].to_numpy(dtype=float),
            })
        return groups

    def _predict_all_loo(self):
        """
        Leave-one-out predictions for every store in ``self.X`` at once.

        Returns
        -------
        numpy.ndarray of shape (len(self.X),)
            Predicted sales in the row order of ``self.X``. NaN for a store
            with no other store in its pool.
        """
        preds = np.full(len(self.X), np.nan)
        for g in self._groups:
            if 'scaled_sq_diff' not in g:
                raise ValueError(f"Unknown density class ID {g['dens_class']}")
            n = len(g['positions'])
            if n < 2:
                continue  # no candidates; the original code also gave NaN here
            w = self.d1w if g['dens_class'] == 1 else self.d2w

            # Squared weighted distances can be skipped because it does not change which stores are nearest.
            dist_sq = g['scaled_sq_diff'] @ w
            np.fill_diagonal(dist_sq, np.inf)   # exclude each store from its own pool

            k = min(self.analog_count, n - 1)   # pool has only n - 1 stores
            # kind='stable' breaks ties by row order, matching the KNN class
            nearest = np.argsort(dist_sq, axis=1, kind='stable')[:, :k]
            preds[g['positions']] = g['y'][nearest].mean(axis=1)
        return preds

    def fit(self, d1w1=D1_W1, d1w2=D1_W2, d1w3=D1_W3, d2w1=D2_W1, d2w2=D2_W2, d2w3=D2_W3, analog_count=K):
        """
        Set the feature weights and the number of analogs.

        Defaults come from ``knn_parameters``. No model is estimated here;
        the analog search happens at prediction time.

        Parameters
        ----------
        d1w1, d1w2, d1w3 : float
            Weights for the retail, income and employment features of
            density class 1.
        d2w1, d2w2, d2w3 : float
            Weights for the retail, income and employment features of
            density class 2.
        analog_count : int
            Number of analog stores averaged to make each prediction.
        """
        self.d1w = np.array([d1w1, d1w2, d1w3])
        self.d2w = np.array([d2w1, d2w2, d2w3])
        self.analog_count = analog_count

    def predict(self, X):
        """
        Predict sales for each existing store from its analogs.

        Each store is excluded from its own candidate pool, so the results
        behave like leave-one-out predictions. They are also kept in
        ``predicted_sales`` for use by ``show_error``.

        NEW: predictions for all stores are computed at once by
        ``_predict_all_loo`` and matched to ``X`` by ``store_id``. Results
        are the same as calling ``_predict`` on each row, but much faster.

        Parameters
        ----------
        X : pandas.DataFrame
            Stores to predict, with the same columns as the training data
            (including ``store_id``).

        Returns
        -------
        numpy.ndarray of shape (n_stores,)
            Predicted sales for each row of ``X``.
        """
        # Compute every store's leave-one-out prediction at once, then look each row of X up by store_id
        all_preds = pd.Series(self._predict_all_loo(), index=self.X['store_id'].to_numpy())
        known = X['store_id'].isin(all_preds.index).to_numpy()

        preds = np.empty(len(X))
        preds[known] = all_preds.loc[X.loc[known, 'store_id']].to_numpy()

        # Any row whose store_id is not in the store data uses the
        # original row-by-row method (this is used for new sites only)
        for pos in np.flatnonzero(~known):
            preds[pos] = self._predict(X.iloc[pos])

        self.predicted_sales = list(preds)
        return preds

    def _predict(self, x):
        """
        Predict sales for a single existing store.

        Selects the feature columns and weights for the store's density
        class, builds a candidate pool of comparable stores (excluding the
        store itself), z-score standardizes the features using that pool,
        and runs a weighted KNN search.

        Parameters
        ----------
        x : pandas.Series
            One row of store data.

        Returns
        -------
        float
            Mean sales of the store's ``analog_count`` nearest analogs.

        Raises
        ------
        ValueError
            If ``dens_class_id`` is not 1 or 2.
        """
        dens_class = x['dens_class_id']
        if dens_class == 1:
            w, cols = self.d1w, [D1_RET, D1_INC, D1_EMP]
        elif dens_class == 2:
            w, cols = self.d2w, [D2_RET, D2_INC, D2_EMP]
        else:
            raise ValueError(f'Unknown density class ID {dens_class}')

        X_train, y_train = self._create_Xy_train(x, cols)

        # standardize values (z-score)
        mu = X_train.mean()
        sd = X_train.std(ddof=0).replace(0, 1)
        X_train_s = (X_train - mu) / sd
        x_s = (x[cols].astype(float) - mu) / sd

        knn = KNN(k=self.analog_count)
        knn.fit(X_train_s, y_train, w=w)
        return knn.predict(x_s.to_numpy())[0]

    def _create_Xy_train(self, x, cols, exclude_self=True):
        """
        Build the pool of candidate analog stores for a site.

        Candidates share the site's location type and density class.

        Parameters
        ----------
        x : pandas.Series
            The site being predicted.
        cols : list of str
            Feature columns to return.
        exclude_self : bool, default=True
            If True, drop the store whose ``store_id`` matches ``x``. Set
            to False for a new site, which is not in the store data.

        Returns
        -------
        X_train : pandas.DataFrame
            Feature values (as float) of the candidate stores.
        y_train : pandas.Series
            Sales of the candidate stores.
        """
        # Same location type + density class, excluding the site itself
        mask = ((self.X['loc_type_id'] == x['loc_type_id'])
                & (self.X['dens_class_id'] == x['dens_class_id']))
        if exclude_self:  # a new site isn't in the store file and has not store_id to exclude
            mask = mask & (self.X['store_id'] != x['store_id'])
        X_train = self.X.loc[mask, cols].astype(float)
        y_train = self.y.loc[mask]
        return X_train, y_train

    def show_error(self):
        """
        Print fit statistics for the most recent in-sample predictions.

        Reports MSE, RMSE, R-squared, the baseline RMSE from predicting the
        mean, the percent improvement over that baseline, and the mean and
        median absolute percent errors.

        Raises
        ------
        RuntimeError
            If ``fit`` or ``predict`` has not been called.
        """
        if self.d1w is None or self.analog_count is None:
            raise RuntimeError('Call fit() and predict() before calculating error.')
        elif self.predicted_sales is None:
            raise RuntimeError('Call predict() before calculating error.')

        mse_value = self._mse(self.y, self.predicted_sales)
        r2_value = self._r_squared(self.y, self.predicted_sales)

        print(f'Mean Square Error: {mse_value:,.0f}')
        print(f'Root Mean Square Error: {np.sqrt(mse_value):,.0f}')
        print(f'R-squared: {r2_value:.3f}')
        print(f'Baseline RMSE (predict the mean): {self.y.std(ddof=0):,.0f}')
        print(f'Improvement from Baseline: {(100 * ((self.y.std(ddof=0) - np.sqrt(mse_value)) / (self.y.std(ddof=0)))):.1f}%')
        print(f'Mean Absolute Percent Error: {(100 * np.mean(np.abs((self.y - self.predicted_sales) / self.y))):.1f}%')
        print(f'Median Absolute Percent Error: {(100 * np.median(np.abs((self.y - self.predicted_sales) / self.y))):.1f}%')
        print()

    def _mse(self, y_true, y_predicted):
        """
        Calculate the mean square error.

        Parameters
        ----------
        y_true : array-like
            Actual values.
        y_predicted : array-like
            Predicted values.

        Returns
        -------
        float
            Mean of the squared differences between actual and predicted.
        """
        return np.mean((y_true - y_predicted) ** 2)

    def _r_squared(self, y_true, y_predicted):
        """
        Calculate the coefficient of determination (R-squared).

        Parameters
        ----------
        y_true : array-like
            Actual values.
        y_predicted : array-like
            Predicted values.

        Returns
        -------
        float
            ``1 - RSS / TSS``. A value of 1 is a perfect fit, 0 matches
            predicting the mean, and negative values are worse than the mean.
        """
        rss = np.sum((y_true - y_predicted) ** 2)  # residual sum of squares
        tss = np.sum((y_true - np.mean(y_true)) ** 2)  # total sum of squares
        return 1 - (rss / tss)

    def predict_new_site(self, site_path):
        """
        Load a single new site from a CSV file, predict its sales and plot
        its analog stores.

        The predicted sales are printed, and a 3-D chart shows the new site,
        its analog stores and the other candidate stores.

        Parameters
        ----------
        site_path : str or path-like
            Path to a CSV file containing exactly one site, with the same
            columns as the store data (plus ``site_name``) but no sales.

        Returns
        -------
        None

        Raises
        ------
        RuntimeError
            If ``fit`` has not been called.
        ValueError
            If the file does not contain exactly one site, or the site has
            an unknown density class.
        """
        if self.d1w is None or self.analog_count is None:
            raise RuntimeError('Call fit() before predicting a new site.')

        site = pd.read_csv(site_path)
        if len(site) != 1:
            raise ValueError(f'Expected exactly one site in {site_path}, found {len(site)}.')
        self.new_site_data = site
        print('New site file has been imported!')

        pred_sales, closest_stores = self._predict_new(site.iloc[0])  # pass in a row Series
        print(f'New Site Predicted Sales: ${pred_sales:,.0f}')
        print()

        self._show_graph(site, closest_stores)

    def _predict_new(self, new_site):
        """
        Predict sales for a new site and identify its analog stores.

        Works like ``_predict``, but every comparable store is a candidate
        (no self-exclusion), and the details of the chosen analogs are
        returned with the prediction.

        Parameters
        ----------
        new_site : pandas.Series
            One row of new-site data.

        Returns
        -------
        pred_sales : float
            Mean sales of the nearest analog stores.
        closest_stores : pandas.DataFrame
            All store columns for the analogs.

        Raises
        ------
        ValueError
            If ``dens_class_id`` is not 1 or 2.
        """
        dens_class = new_site['dens_class_id']
        if dens_class == 1:
            w, cols = self.d1w, [D1_RET, D1_INC, D1_EMP]
        elif dens_class == 2:
            w, cols = self.d2w, [D2_RET, D2_INC, D2_EMP]
        else:
            raise ValueError(f'Unknown density class ID {dens_class}')

        X_train, y_train = self._create_Xy_train(new_site, cols, exclude_self=False)
        X_train_s, new_site_s = self._standardize(X_train, new_site, cols)

        knn = KNN(k=self.analog_count)
        knn.fit(X_train_s, y_train, w=w)
        pred_sales = knn.predict(new_site_s.to_numpy())[0]

        # Map the neighbor positions back to rows of the store data, then attach sales and distance
        # .ravel() guarantees a flat 1-D array positions (Pandas won't index with a 2-D array)
        closest_positions = np.asarray(knn.closest_points, dtype=int).ravel()
        closest_rows = X_train.index[closest_positions]
        closest_stores = self.X.loc[closest_rows].copy()  # all store columns: id, name, density class, etc.
        return pred_sales, closest_stores

    def _standardize(self, X_train, new_site, cols):
        """
        Standardize features for both candidate stores and the new site.

        Z-scores are calculated based on the mean and population standard
        deviation of the features for the candidate stores. both the
        candidates and the new site are scaled with those same values.
        Standardizing puts every feature on a comparable scale, so no single
        feature dominates the KNN distance calculation. A feature with zero
        standard deviation is divided by 1 to avoid division by zero.

        Parameters
        ----------
        X_train : pandas.DataFrame
            Feature values (as float) of the candidate stores.
        new_site : pandas.Series
            One row of new-site data.
        cols : list of str
            Names of feature columns to standardize.

        Returns
        -------
        X_train_s : pandas.DataFrame
            Standardized feature values of the candidate stores.
        new_site_s : pandas.Series
            Standardized feature values of the new site, indexed by ``cols``.
        """
        mu = X_train.mean()
        sd = X_train.std(ddof=0).replace(0, 1)
        X_train_s = (X_train - mu) / sd
        new_site_s = (new_site[cols].astype(float) - mu) / sd
        return X_train_s, new_site_s

    def _show_graph(self, site, closest_stores):
        """
        Plot a new site and its candidate stores in 3-D feature space.

        Axes are the retail, income and employment features for the site's
        density class (in original, unstandardized units). The new site is
        an orange star. Analog stores are orange and other comparable stores
        are blue, each joined to the site by a dashed line and labeled by
        store name.

        Parameters
        ----------
        site : pandas.DataFrame
            Single-row DataFrame for the new site, including ``site_name``.
        closest_stores : pandas.DataFrame
            Analog stores returned by ``_predict_new``.
        """
        site_row = site.iloc[0]  # convert the DataFrame to a Series

        mask = ((self.X['loc_type_id'] == site_row['loc_type_id'])
                & (self.X['dens_class_id'] == site_row['dens_class_id'])
                & ~self.X['store_id'].isin(closest_stores['store_id']))
        other_stores = self.X[mask]

        ret = None
        inc = None
        emp = None
        lab = None

        dens_class = site_row['dens_class_id']
        if dens_class == 1:
            ret, inc, emp, lab = D1_RET, D1_INC, D1_EMP, D1_LABELS
        elif dens_class == 2:
            ret, inc, emp, lab = D2_RET, D2_INC, D2_EMP, D2_LABELS

        # Initialize the figure
        fig = plt.figure(figsize=(20, 12), dpi=100)
        ax = fig.add_subplot(projection='3d')
        fig.subplots_adjust(left=0, right=1, bottom=0, top=0.95)
        ax.set_box_aspect(None, zoom=0.85)
        ax.grid(True, color='#323232')
        ax.set_facecolor('white')
        ax.figure.set_facecolor('#121212')
        ax.tick_params(axis='x', color='white')
        ax.tick_params(axis='y', color='white')
        ax.set_xlabel(lab[0])
        ax.set_ylabel(lab[1])
        ax.set_zlabel(lab[2])

        # Extra padding so the tick labels don't run into the axis labels
        ax.xaxis.labelpad = 12
        ax.yaxis.labelpad = 20
        ax.zaxis.labelpad = 20

        # Format tick labels
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, pos: f'{v:,.0f}'))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: f'${v:,.0f}'))
        ax.zaxis.set_major_formatter(FuncFormatter(lambda v, pos: f'{v:,.0f}'))

        # Chart title
        fig.suptitle(f"New Site ({site['site_name'].iloc[0]}) and Its Analog Stores", color='white', fontsize=18)

        ax.scatter(closest_stores[ret], closest_stores[inc], closest_stores[emp],
                   color='orange', s=60, depthshade=False)

        ax.scatter(other_stores[ret], other_stores[inc], other_stores[emp],
                   color='#104DCA', s=60, depthshade=False)

        ax.scatter(site[ret], site[inc], site[emp],
                   color='orange', marker='*', s=200, zorder=100, depthshade=False)

        for i in range(len(closest_stores[ret])):
            ax.plot([site[ret].iloc[0], closest_stores[ret].iloc[i]],
                    [site[inc].iloc[0], closest_stores[inc].iloc[i]],
                    [site[emp].iloc[0], closest_stores[emp].iloc[i]],
                    color='orange', linestyle='--', linewidth=1)

        for i in range(len(other_stores[ret])):
            ax.plot([site[ret].iloc[0], other_stores[ret].iloc[i]],
                    [site[inc].iloc[0], other_stores[inc].iloc[i]],
                    [site[emp].iloc[0], other_stores[emp].iloc[i]],
                    color='#104DCA', linestyle='--', linewidth=1)

        for _, row in closest_stores.iterrows():
            ax.text(row[ret]+0.5, row[inc], row[emp]+300, str(row['store_name']), color='#B36B00', fontsize=9)

        for _, row in other_stores.iterrows():
            ax.text(row[ret]+0.5, row[inc], row[emp]+300, str(row['store_name']), color='#104DCA', fontsize=9)

        for store_name, row in site.iterrows():
            ax.text(row[ret]+0.5, row[inc], row[emp]+300, 'New Site', color='black', fontsize=9)

        plt.show()
