#!/usr/bin/env python

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 12

D1_B1 = 0.4
D1_B2 = 0.5
D1_B3 = 0.3
D1_STD = 400_000

D2_B1 = 0.4
D2_B2 = 0.4
D2_B3 = 0.3
D2_STD = 400_000

FI = 0.1

######################################################
# Urban Street Retail Stores
######################################################

# Store Attributes ################################################

store_id = np.arange(1101, 1101 + n)

store_name = np.array([f'Urban Street {i}' for i in range(1, n+1)])

loc_type_id = np.ones(n)

loc_type = np.full(n, 'Street Retail')

dens_class_id = np.ones(n)

dens_class = np.full(n, 'Urban')

# Simulated Measures ################################################

retail_025mi = rng.poisson(45, n)
retail_05mi = np.clip(retail_025mi * 3 * (1 + rng.normal(0, 0.1, n)), 0, None)
retail_05mi = retail_05mi.astype(int)
mu_ret = retail_025mi.mean()
sd_ret = retail_025mi.std()
z_ret = (retail_025mi - mu_ret) / sd_ret

z_mhi = rng.normal(0, 1, n)
mhi_1mi = np.clip(65_000 + 25_000 * z_mhi, 25_000, None)
mhi_3mi = np.clip(mhi_1mi * (1 + rng.normal(0, 0.2, n)), 30_000, None)

employment_05mi = rng.uniform(0, 25_000, n)
employment_05mi = employment_05mi.astype(int)
employment_1mi = np.clip(employment_05mi * 3 * (1 + rng.normal(0, 0.1, n)), 0, None)
employment_1mi = employment_1mi.astype(int)
mu_emp = employment_05mi.mean()
sd_emp = employment_05mi.std()
z_emp = (employment_05mi - mu_emp) / sd_emp

wtd_z = (D1_B1 * z_ret + D1_B2 * z_mhi + D1_B3 * z_emp)
z_score = (wtd_z - np.mean(wtd_z)) / np.std(wtd_z)

sales = np.clip((2_500_000 + D1_STD * z_score) * (1 + rng.normal(0, FI, n)), 0, None)

df_d1_t1 = pd.DataFrame({
    'store_id': store_id,
    'store_name': store_name,
    'loc_type_id': loc_type_id,
    'loc_type': loc_type,
    'dens_class_id': dens_class_id,
    'dens_class': dens_class,
    'retail_025mi': retail_025mi,
    'retail_05mi': retail_05mi,
    'mhi_1mi': mhi_1mi,
    'mhi_3mi': mhi_3mi,
    'employment_05mi': employment_05mi,
    'employment_1mi': employment_1mi,
    'sales': sales,
})

######################################################
# Urban Shopping Center Stores
######################################################

# Store Attributes ################################################

store_id = np.arange(1201, 1201 + n)

store_name = np.array([f'Urban Center {i}' for i in range(1, n+1)])

loc_type_id = np.ones(n) * 2

loc_type = np.full(n, 'Shopping Center')

dens_class_id = np.ones(n)

dens_class = np.full(n, 'Urban')

# Simulated Measures ################################################

retail_025mi = np.clip(rng.poisson(45, n), 10, None)
retail_05mi = np.clip(retail_025mi * 3 * (1 + rng.normal(0, 0.1, n)), 30, None)
retail_05mi = retail_05mi.astype(int)
mu_ret = retail_025mi.mean()
sd_ret = retail_025mi.std()
z_ret = (retail_025mi - mu_ret) / sd_ret

z_mhi = rng.normal(0, 1, n)
mhi_1mi = np.clip(65_000 + 25_000 * z_mhi, 25_000, None)
mhi_3mi = np.clip(mhi_1mi * (1 + rng.normal(0, 0.2, n)), 30_000, None)

employment_05mi = rng.uniform(0, 25_000, n)
employment_05mi = employment_05mi.astype(int)
employment_1mi = np.clip(employment_05mi * 3 * (1 + rng.normal(0, 0.1, n)), 0, None)
employment_1mi = employment_1mi.astype(int)
mu_emp = employment_05mi.mean()
sd_emp = employment_05mi.std()
z_emp = (employment_05mi - mu_emp) / sd_emp

wtd_z = (D1_B1 * z_ret + D1_B2 * z_mhi + D1_B3 * z_emp)
z_score = (wtd_z - np.mean(wtd_z)) / np.std(wtd_z)

sales = np.clip((2_500_000 + D1_STD * z_score) * (1 + rng.normal(0, FI, n)), 0, None)

df_d1_t2 = pd.DataFrame({
    'store_id': store_id,
    'store_name': store_name,
    'loc_type_id': loc_type_id,
    'loc_type': loc_type,
    'dens_class_id': dens_class_id,
    'dens_class': dens_class,
    'retail_025mi': retail_025mi,
    'retail_05mi': retail_05mi,
    'mhi_1mi': mhi_1mi,
    'mhi_3mi': mhi_3mi,
    'employment_05mi': employment_05mi,
    'employment_1mi': employment_1mi,
    'sales': sales,
})

######################################################
# Suburban Street Retail Stores
######################################################

# Store Attributes ################################################

store_id = np.arange(2101, 2101 + n)

store_name = np.array([f'Suburban Street {i}' for i in range(1, n+1)])

loc_type_id = np.ones(n)

loc_type = np.full(n, 'Street Retail')

dens_class_id = np.ones(n) * 2

dens_class = np.full(n, 'Suburban')

# Simulated Measures ################################################

retail_05mi = rng.poisson(45, n)
retail_025mi = np.clip((retail_05mi / 3) * (1 + rng.normal(0, 0.1, n)), 0, None)
retail_025mi = retail_025mi.astype(int)
mu_ret = retail_05mi.mean()
sd_ret = retail_05mi.std()
z_ret = (retail_05mi - mu_ret) / sd_ret

z_mhi = rng.normal(0, 1, n)
mhi_3mi = np.clip(87460 + 20_000 * z_mhi, 35_000, None)
mhi_1mi = np.clip(mhi_3mi * (1 + rng.normal(0, 0.2, n)), 30_000, None)

employment_1mi = rng.uniform(0, 30_000, n)
employment_1mi = employment_1mi.astype(int)
employment_05mi = np.clip((employment_1mi / 3) * (1 + rng.normal(0, 0.1, n)), 0, None)
employment_05mi = employment_05mi.astype(int)
mu_emp = employment_1mi.mean()
sd_emp = employment_1mi.std()
z_emp = (employment_1mi - mu_emp) / sd_emp

wtd_z = (D2_B1 * z_ret + D2_B2 * z_mhi + D2_B3 * z_emp)
z_score = (wtd_z - np.mean(wtd_z)) / np.std(wtd_z)

sales = np.clip((2_400_000 + D2_STD * z_score) * (1 + rng.normal(0, FI, n)), 0, None)

df_d2_t1 = pd.DataFrame({
    'store_id': store_id,
    'store_name': store_name,
    'loc_type_id': loc_type_id,
    'loc_type': loc_type,
    'dens_class_id': dens_class_id,
    'dens_class': dens_class,
    'retail_025mi': retail_025mi,
    'retail_05mi': retail_05mi,
    'mhi_1mi': mhi_1mi,
    'mhi_3mi': mhi_3mi,
    'employment_05mi': employment_05mi,
    'employment_1mi': employment_1mi,
    'sales': sales,
})

######################################################
# Suburban Shopping Stores
######################################################

# Store Attributes ################################################

store_id = np.arange(2201, 2201 + n)

store_name = np.array([f'Suburban Center {i}' for i in range(1, n+1)])

loc_type_id = np.ones(n) * 2

loc_type = np.full(n, 'Shopping Center')

dens_class_id = np.ones(n) * 2

dens_class = np.full(n, 'Suburban')

# Simulated Measures ################################################

retail_05mi = np.clip(rng.poisson(45, n), 20, None)
retail_025mi = np.clip((retail_05mi / 3) * (1 + rng.normal(0, 0.1, n)), 10, None)
retail_025mi = retail_025mi.astype(int)
mu_ret = retail_05mi.mean()
sd_ret = retail_05mi.std()
z_ret = (retail_05mi - mu_ret) / sd_ret

z_mhi = rng.normal(0, 1, n)
mhi_3mi = np.clip(87460 + 20_000 * z_mhi, 35_000, None)
mhi_1mi = np.clip(mhi_3mi * (1 + rng.normal(0, 0.2, n)), 30_000, None)

employment_1mi = rng.uniform(0, 30_000, n)
employment_1mi = employment_1mi.astype(int)
employment_05mi = np.clip((employment_1mi / 3) * (1 + rng.normal(0, 0.1, n)), 0, None)
employment_05mi = employment_05mi.astype(int)
mu_emp = employment_1mi.mean()
sd_emp = employment_1mi.std()
z_emp = (employment_1mi - mu_emp) / sd_emp

wtd_z = (D2_B1 * z_ret + D2_B2 * z_mhi + D2_B3 * z_emp)
z_score = (wtd_z - np.mean(wtd_z)) / np.std(wtd_z)

sales = np.clip((2_400_000 + D2_STD * z_score) * (1 + rng.normal(0, FI, n)), 0, None)

df_d2_t2 = pd.DataFrame({
    'store_id': store_id,
    'store_name': store_name,
    'loc_type_id': loc_type_id,
    'loc_type': loc_type,
    'dens_class_id': dens_class_id,
    'dens_class': dens_class,
    'retail_025mi': retail_025mi,
    'retail_05mi': retail_05mi,
    'mhi_1mi': mhi_1mi,
    'mhi_3mi': mhi_3mi,
    'employment_05mi': employment_05mi,
    'employment_1mi': employment_1mi,
    'sales': sales,
})

####################################################################################
# Combine DataFrames and Export
####################################################################################

df = pd.concat([df_d1_t1, df_d1_t2, df_d2_t1, df_d2_t2], ignore_index=True)

df.to_csv('simulated_stores.csv', index=False)
