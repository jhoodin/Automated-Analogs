#!/usr/bin/env python

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import sys
from tqdm import tqdm

from automated_analogs import AutoAnalogs
from knn_parameters import *


def rmse(y_true, y_predicted):
    return np.sqrt(np.mean((y_true - y_predicted) ** 2))


DENSITY_COL = 'dens_class'

# 1. Import data and initialize analog model
data = pd.read_csv('example_stores.csv')

X = data.drop(columns='sales')
y = data['sales']

analog_engine = AutoAnalogs(X, y)

# ======================================================================================
# 2 through 6: TUNING
# ======================================================================================

# 2. Define parameters (weights) and values to try

analog_count_list = [1, 2, 3, 4, 5]

w1_list = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
w2_list = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
w3_list = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]

total_fits = len(analog_count_list) * 2 * len(w1_list) * len(w2_list) * len(w3_list)
progress = tqdm(total=total_fits, unit='fit', file=sys.stdout, colour='blue')

# 3. Track the best result across all analog_count values
best_overall = {'rmse': np.inf}
rmse_d1_by_count = {}  # keeps each count's urban RMSE cube for the heatmaps
rmse_d2_by_count = {}  # keeps each count's suburban RMSE cube for the heatmaps
combined_rmse_by_count =[]  # combined RMSE for each count, for the RMSE-vs-count curve

# 4. Outer loop: analog count is shared by both density classes, so it sits above the weight loops
for analog_count in analog_count_list:

    progress.set_description(f'Tuning (analog_count={analog_count})')

    # Create empty 3D arrays to hold error results for a given analog count
    rmse_d1 = np.zeros((len(w1_list), len(w2_list), len(w3_list)))
    rmse_d2 = np.zeros((len(w1_list), len(w2_list), len(w3_list)))

    # 4a. Nested loop: density class 1 (urban) weights, class 2 weights held at defaults
    for i, w1 in enumerate(w1_list):
        for j, w2 in enumerate(w2_list):
            for l, w3 in enumerate(w3_list):
                analog_engine.fit(d1w1=w1, d1w2=w2, d1w3=w3, d2w1=D2_W1, d2w2=D2_W2, d2w3=D2_W3,
                                  analog_count=analog_count)
                predictions = analog_engine.predict(X)
                rmse_d1[i, j, l] = rmse(y, predictions)
                progress.update(1)

    # 4b. Nested loop: density class 2 (suburban) weights, class 1 weights held at defaults
    for i, w1 in enumerate(w1_list):
        for j, w2 in enumerate(w2_list):
            for l, w3 in enumerate(w3_list):
                analog_engine.fit(d1w1=D1_W1, d1w2=D1_W2, d1w3=D1_W3, d2w1=w1, d2w2=w2, d2w3=w3,
                                  analog_count=analog_count)
                predictions = analog_engine.predict(X)
                rmse_d2[i, j, l] = rmse(y, predictions)
                progress.update(1)

    # Save this count's information for the heatmaps
    rmse_d1_by_count[analog_count] = rmse_d1.copy()
    rmse_d2_by_count[analog_count] = rmse_d2.copy()

    # 4c. Best weights for this analog count (lowest RMSE within each group)
    best_i1, best_j1, best_l1 = np.unravel_index(rmse_d1.argmin(), rmse_d1.shape)
    best_i2, best_j2, best_l2 = np.unravel_index(rmse_d2.argmin(), rmse_d2.shape)

    candidate = {
        'analog_count': analog_count,
        'd1w1': w1_list[best_i1], 'd1w2': w2_list[best_j1], 'd1w3': w3_list[best_l1],
        'd2w1': w1_list[best_i2], 'd2w2': w2_list[best_j2], 'd2w3': w3_list[best_l2],
    }

    # 4d. Evaluate the two best weight sets together. The group searches above each held the
    # other group at defaults, so this combined RMSE is what we compare across analog_count values.
    analog_engine.fit(analog_count=analog_count,
                      d1w1=candidate['d1w1'], d1w2=candidate['d1w2'], d1w3=candidate['d1w3'],
                      d2w1=candidate['d2w1'], d2w2=candidate['d2w2'], d2w3=candidate['d2w3'])
    candidate['rmse'] = rmse(y, analog_engine.predict(X))

    combined_rmse_by_count.append(candidate['rmse'])

    progress.write(f" analog_count={analog_count}: RMSE = {candidate['rmse']:.2f}")

    if candidate['rmse'] < best_overall['rmse']:
        best_overall = candidate
progress.close()
print()

# 5. Report the best combination across all analog_count values
best_analog_count = best_overall['analog_count']
best_d1w1, best_d1w2, best_d1w3 = best_overall['d1w1'], best_overall['d1w2'], best_overall['d1w3']
best_d2w1, best_d2w2, best_d2w3 = best_overall['d2w1'], best_overall['d2w2'], best_overall['d2w3']

print("Best analog_count:", best_analog_count)
print("Best d1w1:", best_d1w1)
print("Best d1w2:", best_d1w2)
print("Best d1w3:", best_d1w3)

print("Best d2w1:", best_d2w1)
print("Best d2w2:", best_d2w2)
print("Best d2w3:", best_d2w3)
print()

# 6. Report the error for best weights
analog_engine.fit(d1w1=best_d1w1, d1w2=best_d1w2, d1w3=best_d1w3, d2w1=best_d2w1, d2w2=best_d2w2, d2w3=best_d2w3,
                  analog_count=best_analog_count)
predictions = analog_engine.predict(X)
analog_engine.show_error()

# ======================================================================================
# 7. VISUALS
# ======================================================================================

# 7a. RMSE vs. analog_count: combined RMSE of the best weights at each count
baseline_rmse = y.std(ddof=0)

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(analog_count_list, combined_rmse_by_count, marker='o', label='Tuned model (combined RMSE)')
ax.axhline(baseline_rmse, color='gray', linestyle='--', label='Baseline (predict the mean)')
ax.scatter([best_analog_count], [best_overall['rmse']], s=200, marker='*', color='gold',
           edgecolor='black', zorder=3, label=f'Best (analog_count = {best_analog_count})')
ax.set_xticks(analog_count_list)
ax.set_xlabel('Analog Count')
ax.set_ylabel('Root Mean Square Error')
ax.set_title('Error vs. Analog Count')
ax.legend()
ax.grid(alpha=0.3)
plt.show()

# 7b. Side-by-side heatmaps: urban vs. suburban RMSE for the best analog_count.
# Each cube is 3D (w1 x w2 x w3), so each panel shows w1 vs. w2 at that group's best w3.
# The star marks the lowest-RMSE cell. Both panels share one color scale so they can be compared.
heatmap_panels = [
    ('Urban (Density Class 1)', rmse_d1_by_count[best_analog_count], best_d1w1, best_d1w2, best_d1w3),
    ('Suburban (Density Class 2)', rmse_d2_by_count[best_analog_count], best_d2w1, best_d2w2, best_d2w3),
]

slices = [cube[:, :, w3_list.index(w3_best)] for _, cube, _, _, w3_best in heatmap_panels]
vmin = min(s.min() for s in slices)
vmax = max(s.max() for s in slices)

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
for ax, (title, cube, w1_best, w2_best, w3_best), grid in zip(axes, heatmap_panels, slices):
    im = ax.imshow(grid, cmap='YlOrRd', vmin=vmin, vmax=vmax, origin='lower')

    # Label every cell with its RMSE (white text on dark cells, black on light cells)
    for r in range(grid.shape[0]):
        for c in range(grid.shape[1]):
            shade = (grid[r, c] - vmin) / (vmax - vmin) if vmax > vmin else 0
            ax.text(c, r, f'{grid[r, c]:,.0f}', ha='center', va='center', fontsize=8,
                    color='white' if shade > 0.6 else 'black')

    # Star the best cell
    ax.plot(w2_list.index(w2_best), w1_list.index(w1_best), marker='*', markersize=18,
            markerfacecolor='gold', markeredgecolor='black')

    ax.set_xticks(range(len(w2_list)))
    ax.set_xticklabels(w2_list)
    ax.set_yticks(range(len(w1_list)))
    ax.set_yticklabels(w1_list)
    ax.set_xlabel('Weight 2: Income')
    ax.set_title(f'{title}\nWeight 3: Employment Fixed at {w3_best}')
axes[0].set_ylabel('Weight 1: Retail Density')
fig.suptitle(f'Error by Weight Combination (Analog Count = {best_analog_count})', fontsize=14)
fig.colorbar(im, ax=axes, label='Root Mean Square Error', shrink=0.9,
             format=StrMethodFormatter('{x:,.0f}'))
plt.show()

# 7c. Predicted vs. actual sales for the final model, colored by density class when available
pred_series = pd.Series(np.asarray(predictions), index=y.index)
axis_min = min(y.min(), pred_series.min())
axis_max = max(y.max(), pred_series.max())

fig, ax = plt.subplots(figsize=(7, 7))
if DENSITY_COL in X.columns:
    for group in sorted(X[DENSITY_COL].unique()):
        mask = X[DENSITY_COL] == group
        ax.scatter(pred_series[mask], y[mask], alpha=0.7, label=f'{DENSITY_COL} = {group}')
    ax.legend()
else:
    ax.scatter(pred_series, y, alpha=0.7)
ax.plot([axis_min, axis_max], [axis_min, axis_max], color='black', linestyle='--', label='Perfect prediction')
ax.set_xlim(axis_min, axis_max)
ax.set_ylim(axis_min, axis_max)
ax.set_xlabel('Predicted Sales ($ mil)')
ax.set_ylabel('Actual Sales ($ mil)')
ax.set_title(f'Actual vs. Predicted (MAPE): %.1f%%' % (100 * np.mean(np.abs((y - predictions) / y))))
ax.grid(alpha=0.3)
plt.show()
