![Banner with the Title "Automated Analog Sales Forecasting"](https://github.com/jhoodin/Automated-Analogs/blob/62cd0ac800b4181e38ece8bc2033d5ea79759c7f/images/banner2.png)

Analog-based sales forecasting for retail sites, built on a k-nearest neighbors model written from [scratch](#why-build-knn-from-scratch) in Python.

## Table of Contents

* [Project Overview](#project-overview)
* [How the Algorithm Works](#how-the-algorithm-works)
* [Usage](#usage)
* [Repository Contents](#repository-contents)
* [Installation](#installation)
* [Input Data Format](#input-data-format)
* [Possible Extensions](#possible-extensions)
* [FAQs](#faqs)
* [Author](#author)

## Project Overview

In retail real estate, **analog forecasting** is a method of predicting sales for a proposed site by finding the existing stores that are most similar to it and assuming the new site will perform like them. Analog forecasting is old-fashioned and simple but effective. Over the last decade retail sales forecasting has moved towards more complex and opaque model types (random forests, neural networks, etc.). But for the deal-makers and executives involved in the decision-making process, simplicity and transparency are desirable. There is a demand for simple and intuitive sales models (like analog forecasting) to be run alongside the more modern models. This project automates the process of analog forecasting. For any site, it:

1. Narrows the store base to comparable stores: the same **location type** (street retail or shopping center) and **density class** (urban or suburban).
2. Standardizes relevant features (in this case **retail density**, **median household income** and **employment**) so they are on the same scale.
3. Finds the *k* most similar or 'closest' stores using a **weighted Euclidean distance**, where the weights reflect how much each feature matters in that density class.
4. Predicts sales as the average sales of those *k* analog stores.

> **Note:** The 'closest' stores are those that are most similar to the proposed site, not the stores that are geographically closest to the physical site.

I have included functionality to:
* Report model accuracy
* Tune the feature weights and number of analogs
* Plot a new site along with its analogs in three dimensions
* Create a simulated dataset

> **Note:** All data in this repository is **simulated**. No real store, sales or location data is included.

![3-D Plot of a new site and its analog stores](https://github.com/jhoodin/Automated-Analogs/blob/a4cde2b8ca8ca1084d110547538f3717582d1e0f/images/new_site_rotation_v2.gif)

---

## How the Algorithm Works

### Partitioning Stores

Retail environments vary drastically, so it doesn't make sense to compare a site to all the stores in a network. If we consider a potential store site in a mall in the suburbs of Chicago, it would not make logical sense to compare it to an existing store on Fifth Avenue in Manhattan. In the database (`example_stores.csv`), stores are assigned either an urban or suburban density environment and either a street retail or shopping center location type. A site is only ever compared to stores with the same location type **and** density class.

> **Note:** Partitioning the stores in this way reduces the effective sample size for a given site to only those stores that are a match. In the database used for this project, the sample size is reduced from 80 total stores to 20 comparable stores. 

### Feature Selection

The [selection](#why-these-features-and-why-three) of features to predict store performance is an extensive topic and is outside of the scope of this project. For the sake of simplicity I have selected [three](#why-these-features-and-why-three) features measuring retail density, income, and employment. 

Urban and suburban stores draw customers from different trade area extents. To reflect this difference, varying radii are used for the features in each density environment:

| Feature | Urban (Density Class 1) | Suburban (Density Class 2) |
|---|---|---|
| Retail Density | Retail stores within 1/4 mile (`retail_025mi`) | Retail stores within 1/2 mile (`retail_05mi`) |
| Income | Median household income within 1 mile (`mhi_1mi`) | Median household income within 3 miles (`mhi_3mi`) |
| Employment | Employment within 1/2 mile (`employment_05mi`) | Employment within 1 mile (`employment_1mi`) |

### Standardization

Within the candidate pool, each feature j for store i is converted to a z-score using the pool's mean and population standard deviation. When an existing store is predicted, it is removed from the pool before the mean and SD are computed.

$$
z_{ij} = \frac{x_{ij} - \bar{x}_j}{s_j}
$$

The site being predicted is scaled with the same values. Without this step, income (tens of thousands of dollars) would swamp retail counts (tens of stores) in the distance calculation.

### Weighted Distance

The distance between a site *a* and a comparable store *b* is

$$
d(a, b) = \sqrt{\sum_{j=1}^{3} w_j (a_j - b_j)^2}
$$

A larger weight makes a feature count more when deciding which stores are "similar". The weights do **not** need to add up to 1 for a given density class. Only their relative magnitude is important. The weights default to the values in `knn_parameters.py`. These weights, along with the default number of analog stores, are based on the results of the tuning process discussed [below](#tune-the-weights-and-analog-count):

| | Retail | Income | Employment |
|---|---|---|---|
| Urban (`D1_W1`–`D1_W3`) | 0.4 | 0.3 | 0.4 |
| Suburban (`D2_W1`–`D2_W3`) | 0.5 | 0.4 | 0.6 |

The default number of analogs is `K = 3`.

### Prediction

The predicted sales figure is the [simple](#why-use-a-simple-average-to-predict-sales) (unweighted) mean of the *k* nearest analogs' sales.

### Evaluation

When predicting existing stores, each store is **excluded from its own candidate pool**. That makes the in-sample results behave like [leave-one-out cross-validation](#why-use-leave-one-out-cross-validation), so the error statistics are a fair estimate for a site the model has never seen, though somewhat optimistic once the parameters are tuned on the same errors.

`show_error()` reports:

- Mean squared error (MSE) and root mean squared error (RMSE)
- R-squared
- Baseline RMSE (predicting the average store's sales) and the percent improvement over it
- Mean and median absolute percent error (MAPE / MdAPE)

---

## Usage

### Explore the Data

Open `explore_data.ipynb` in Jupyter. It includes:

- Box plots of every feature and of sales, split by location type and density class
- Bivariate and partial correlation heatmaps of sales and the model features for each density class and location type
- Pair Grids (scatter, KDE and histograms) by location type

The [findings of the EDA](#what-are-the-results-of-the-eda) support both the segmentation of stores into groups and the selection of the chosen features.

![A pair grid of scatter plots, KDE's, and histograms for the features and target variable](https://github.com/jhoodin/Automated-Analogs/blob/6dd50366a482d218d17b4e567dd9f22d9f5784dc/images/pairplot.png)

### Tune the Weights and Analog Count

```bash
python tune_params.py
```

The script runs a brute-force grid search over combinations of the following:

- **Analog count:** from 1 to 5
- **Each feature weight:** 0.2 to 0.7 in steps of 0.1

Because each site is only compared with stores in its own density class, the urban and suburban weights don't affect each other's predictions. The script takes advantage of this by searching each class's weight grid separately (holding the other class at its defaults), which is much faster than searching every combination of all six weights together. For each analog count it then combines the best set of weights and keeps the count with the lowest overall RMSE.

Grid search is computationally taxing, and the code was refactored to improve efficiency and [scalability](#is-the-model-scalable).

The following figures are generated to illustrate the improvements gained by the tuned parameters relative to the other values:

- **RMSE vs. analog count** to illustrate the optimal analog count
- **Heatmaps** of RMSE across retail and income weights for each density class (with employment fixed at its best value), and the best cell starred
- **Predicted vs. actual sales**, colored by density class

![Heatmap of RMSE for different weight combinations](https://github.com/jhoodin/Automated-Analogs/blob/e72e331d37e3fd02115837d5024e1f2a72c5434a/images/error_by_weight_combination_v1.png)

In order to use the tuned values by default they have been copied into `knn_parameters.py`.

> **Note:** The tuned parameters are chosen using the same leave-one-out errors they are scored on, so the reported error after tuning will be somewhat optimistic. With a larger store base, holding out a separate test set would give a cleaner estimate.


### Evaluate the Model

```python
import pandas as pd
from automated_analogs import AutoAnalogs

data = pd.read_csv('example_stores.csv')
X = data.drop(columns='sales')
y = data['sales']

analog_engine = AutoAnalogs(X, y)
analog_engine.fit()          # uses the defaults in knn_parameters.py
analog_engine.predict(X)     # leave-one-out predictions for every store
analog_engine.show_error()
```

Output with the default parameters on `example_stores.csv`:

```
Mean Square Error: 104,713,289,820
Root Mean Square Error: 323,594
R-squared: 0.508
Baseline RMSE (predict the mean): 461,440
Improvement from Baseline: 29.9%
Mean Absolute Percent Error: 11.8%
Median Absolute Percent Error: 10.1%
```

You can override any parameter in `fit()`:

```python
analog_engine.fit(d1w1=0.5, d1w2=0.3, d1w3=0.4,
                  d2w1=0.5, d2w2=0.5, d2w3=0.6,
                  analog_count=4)
```

### Predict a New Site

```python
analog_engine.predict_new_site('new_site1.csv')
```

This prints the predicted sales and opens a 3-D chart showing the new site (star), its analog stores (orange) and the other comparable stores (blue), each connected to the site by a dashed line.

The new-site CSV must contain **exactly one row** with:

- `site_name`
- `loc_type_id` (1 = Street Retail, 2 = Shopping Center)
- `dens_class_id` (1 = Urban, 2 = Suburban)
- The three feature columns for that density class (see the table above)

For example, an urban street-retail site:

```csv
site_name,loc_type_id,dens_class_id,retail_025mi,mhi_1mi,employment_05mi
Main & 5th,1,1,48,72000,12500
```

It's simplest to include all six feature columns so the same file layout works for either density class.

### Generate Simulated Data

```bash
python store_simulation.py
```

This writes `simulated_stores.csv`. For each of the four location type × density class groups, the script:

- Draws retail counts from a Poisson distribution, income from a normal distribution, and employment from a uniform distribution
- Builds the larger-radius version of each measure from the smaller one, plus noise (or the reverse for suburban stores)
- Creates sales from a weighted combination of the standardized features, scaled to a target mean and standard deviation, with multiplicative noise

The random seed is fixed (`42`), so the output can be reproduced. Edit the sample size per group `n`, the `B` coefficients or the noise level `E` at the top of the file to change the simulation results.

| Variable Name | Description | Default Value |
|---|---|---|
| `n` | Store count per density environment and location type combination | 20 |
| `D1_B1` | The retail density beta coefficient for urban stores | 0.4 |
| `D1_B2` | The income beta coefficient for urban stores | 0.5 |
| `D1_B3` | The employment beta coefficient for urban stores | 0.3 |
| `D1_STD` | The standard deviation of sales for urban stores | 400,000 |
| `D2_B1` | The retail density beta coefficient for suburban stores | 0.4 |
| `D2_B2` | The income beta coefficient for suburban stores | 0.4 |
| `D2_B3` | The employment beta coefficient for suburban stores | 0.3 |
| `D2_STD` | The standard deviation of sales for suburban stores | 400,000 |
| `E` | The multiplicative noise term | 0.1 |

Feel free to change the seed and any of the variables and then point `explore_data.ipynb` and `tune_params.py` to the simulated data (`simulated_stores.csv`) and see what happens!

> **Note:** The beta coefficients (0.4, 0.5, 0.3, 0.4, 0.4, 0.3) are different from the tuned weights (0.4, 0.3, 0.4, 0.5, 0.4, 0.6). This is due to the randomization introduced to sales (`E`), the small sample size, and the difference in the functional form of the linear combination (in the simulation) and the k-nearest neighbors algorithm.

---

## Repository Contents

| File | Description |
|---|---|
| `automated_analogs.py` | `AutoAnalogs` class: candidate filtering, standardization, prediction, error reporting, new-site prediction, and the 3-D analog chart. |
| `knn.py` | Lightweight k-nearest neighbors regressor with a weighted Euclidean distance. Records the nearest neighbors and their distances so analogs can be reported. |
| `knn_parameters.py` | Configuration: feature columns, axis labels, feature weights for each density class, and the default number of analogs (`K`). |
| `main.py` | Example workflow: fit the model, evaluate it on the existing stores, and predict a new site. |
| `tune_params.py` | Grid search over feature weights and analog count, with heatmaps and diagnostic plots. |
| `store_simulation.py` | Generates a synthetic store dataset with known relationships between features and sales. |
| `explore_data.ipynb` | Exploratory data analysis: box plots, correlation heatmaps and pair plots by density class and location type. |
| `example_stores.csv` | Sample dataset of 80 simulated stores (20 in each location type × density class group). |
| `new_site1.csv` | Example new site so that a new-site prediction can be produced (urban street retail). |
| `new_site2.csv` | Example new site so that a new-site prediction can be produced (suburban shopping center). |

---

## Installation

Requires Python 3.9+.

```bash
git clone https://github.com/jhoodin/automated-analogs.git
cd automated-analogs
pip install numpy pandas matplotlib seaborn tqdm
```

`seaborn` is only needed for the notebook, and `tqdm` only for `tune_params.py`.

---

## Input Data Format

The store file needs one row per store with these columns:

| Column | Type | Description |
|---|---|---|
| `store_id` | int | Unique store identifier |
| `store_name` | str | Display name (used for chart labels) |
| `loc_type_id` | int | 1 = Street Retail, 2 = Shopping Center |
| `loc_type` | str | Location type label |
| `dens_class_id` | int | 1 = Urban, 2 = Suburban |
| `dens_class` | str | Density class label |
| `retail_025mi`, `retail_05mi` | int | Retail store counts within 1/4 and 1/2 mile |
| `mhi_1mi`, `mhi_3mi` | float | Median household income within 1 and 3 miles |
| `employment_05mi`, `employment_1mi` | int | Employment within 1/2 and 1 mile |
| `sales` | float | Annual store sales (the target) |

To use your own features or trade-area definitions, change the column names and labels in `knn_parameters.py`.

---

## Possible Extensions

- Allowing for the use of different weights depending on location type and not just density
- Expand to more than two density classes or location types
- Predicting a batch of new sites in one call
- Exploration of other methods of tuning, such as random search or successive halving

---

## FAQs

### What is special about this project?

I have worked in location choice modeling for over 20 years and in my opinion there are three things that make this project special:
1. **The k-nearest neighbors model is presented as a graph in three-dimensional space.** I have rarely seen KNN depicted in more than two dimensions. Furthermore, I have never seen the results of analog forecasting presented graphically at all (in two or three dimensions).
2. **There is an automated method of tuning the feature weights.** The weights for analog forecast features are usually set either by consensus or by bivariate correlations with sales. I have never seen the weights or analog count optimized to minimize error.
3. **The sample data generation code is included.** I purposefully included the code to generate sample data so that a user can change the sample size, noise, and underlying relationships - and then see how those changes impact the tuning of the parameters and the resulting model accuracy.

Go back to the top [here](#table-of-contents)

### Why build KNN from scratch?
For this project I wanted some non-standard functionality from the k-nearest neighbors model:
1. To use weighted Euclidean distance (instead of Euclidean distance)
2. To make it simpler to get the neighbors and predictions together

There are workarounds that can be applied to produce these effects from the typical statistics libraries (for example in scikit-learn, the Minkowski metric can be used with a vector of weights), but I decided that it would be simple enough to code it up myself.

Go back to the top [here](#table-of-contents)

### Why these features and why three?
In the industry it is more common to use four or five features. As more features are added, the variance of weighted average distance becomes reduced (decreasing the accuracy of the predictions). I have used three features for three reasons:
1. So that they could be displayed in a three-dimensional graph.
2. To keep the model relatively simple and transparent.
3. To avoid reducing the variance in distance.

When selecting features care should be taken to use uncorrelated measures. If one of the features is highly correlated with another it will increase the random variation (noise) of the data without adding to predictive power (signal). The [exploratory data analysis](#what-are-the-results-of-the-eda) in this project shows that the features are not closely correlated with each other. The features chosen for the model (retail, income, and employment) are often important predictors of retail store sales. In practical application additional factors would be considered, such as:
* Mass (residential population or in-profile households, etc.)
* Quality (demographics and psychographics)
* Competition (counts, per capita, and/or relative position)
* Site Attributes (store size, signage, co-tenants, etc.)

Go back to the Feature Selection [here](#feature-selection)

### Why use a simple average to predict sales?
It is common in machine learning to predict the target using a distance weighted average (also known as a weighted KNN model). The most similar observations get a higher weight in calculating the predicted sales. I have found through experience that most end-users (without a math or CS background) prefer a simple arithmetic average that they can validate themselves. There is more acceptance of weighting the features to calculate the distance between observations.

Go back to Prediction [here](#prediction)

### Why use leave-one-out cross-validation?
Cross-validation is required when assessing a k-nearest neighbors model because an observation should never be included as its own nearest neighbor, especially if the count of nearest neighbors is low (k=3 for example). The distance to itself would always be zero, and so it would always be selected and error would be ***drastically*** underestimated. I have elected to use leave-one-out cross-validation because I think that in this case, the pros outweigh the cons. 

#### Pros:
1. The candidate pools are small. Because the analogs are only selected from stores with matching density class and location type, each group only has 20 stores. Using a cross-validation method like k-fold or a hold-out set would reduce the count below the 19 resulting from leave-one-out cross-validation. This would generate overly pessimistic error estimates. 
2. The results are stable. Because leave-one-out cross-validation has no randomization the same data will always produce the same error and the same tuning results. The randomization used in other cross-validation methods would produce differing results each pass and would require repeated passes. Because of the low counts mentioned in 1. above, the sparse data would produce volatile results.

#### Cons:
1. The error after tuning is too optimistic. With only 80 stores, part of the "best" result is luck: the winning weights fit these particular stores.

The importance of the single con should not be underestimated. However, the alternatives (k-fold or a hold-out set) would produce error estimates that are overly pessimistic and volatile.

> **Note:** In retail sales forecasting it is very common to have candidate pools this small (or smaller).

Go back to Evaluation [here](#evaluation)

### What are the results of the EDA?
* **Data quality:** The dataset is made up of 80 stores, evenly split across density (urban/suburban) and location type (street retail/shopping center), 20 per segment, with no missing values.
* **Segmentation:** The features differ sharply by density. Urban stores have about 3 times the nearby retail and about twice the employment, and lower income. Location types differ little within density groups, and sales are similar in all four segments.
* **Radius choice:** The two radii for each feature are strongly correlated within density groups, so only one radius per feature is kept.
* **Correlations:** The bivariate correlations of features with sales and with each other have mixed significance. 
* **Partial correlations:** After controlling for the other features, all three features are positively and significantly related to sales in each of the four store partitions. Each feature contributes distinct information, which supports including all three in the KNN model.

Go back to Explore the Data [here](#explore-the-data)

### Is the model scalable?
In short yes, the model is scalable. 

Without optimizing the code, a single fit on a small sample (the `example_stores.csv` data set for example) would not be very demanding. As the sample size grows however, the number of calculations grows quadratically. If the model is fit many times for the purposes of parameter tuning, the run time quickly balloons out of control. For example, the grid search in `tune_params.py` evaluates |K| × 2 × |W|³ = 5 × 2 × 6³ = 2,160 fits, and each fit would run through the algorithm for each of the 80 stores totaling 172,800 predicted sales values.

In order to make the model scalable, three major improvements have been made:

#### 1. Lookup Tables Instead of Loops
* A given store or site is only compared to stores within its own density class and location type. A table of the sum of squares for each group of stores is generated. The sum of squares can then be adjusted for each store to get the relevant leave-one-out standard deviation by applying the following equation to the group's sum of squares:

$$
SS_{-i} = SS - \frac{n}{n-1} \ c_i^2
$$

&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;where: $c_{i}$ is the store's centered value:

$$
c_i = x_i - \bar{x}
$$

* For each store in a peer group, a table of scaled distances to each other store is created for each feature. Then the weights can be applied to each of these distances through a simple matrix multiplication.
* The distance of a store to itself is set to infinity so that the store won't be chosen as a nearest neighbor. This is computationally less expensive than filtering with a conditional statement.

#### 2. Simplified Calculations
* Distances are only calculated on observations that are standardized with the same mean and standard deviation. So, the difference can be simplified to remove the mean:

$$
\frac{x_i - \bar{x}}{s} - \frac{x_j - \bar{x}}{s} = \frac{x_i - x_j}{s}
$$

* When calculating Euclidean distance the square root is taken, however the rank of each distance is not changed if the square root is not taken, so that step can be skipped.

#### 3. Vectorized Distance Calculations
* In order to calculate the distance of a store to all of the other stores in its group, NumPy broadcasting is used rather than a `for` loop.

Prior to optimization, tuning the parameters would take about 6.5 minutes. After optimization the same process now takes 2.5 seconds, an improvement of about 150x. 

Go back to Tune the Weights and Analog Count [here](#tune-the-weights-and-analog-count)

---

## Author

**Joshua Hoodin** — [github.com/jhoodin](https://github.com/jhoodin)

Go back to the top [here](#table-of-contents)
