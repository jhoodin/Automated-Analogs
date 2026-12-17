#!/usr/bin/env python

D1_RET = 'retail_025mi'  # urban retail measure
D2_RET = 'retail_05mi'  # suburban retail measure

D1_INC = 'mhi_1mi'  # urban income measure
D2_INC = 'mhi_3mi'  # suburban income measure

D1_EMP = 'employment_05mi'  # urban employment measure
D2_EMP = 'employment_1mi'  # suburban employment measure

D1_LABELS = ['Retail Stores in 1/4 Mile', 'Median Household Income in 1 Mile', 'Employment in 1/2 Mile']
D2_LABELS = ['Retail Stores in 1/2 Mile', 'Median Household Income in 3 Miles', 'Employment in 1 Mile']

D1_W1 = 0.4  # urban retail weight
D1_W2 = 0.3  # urban income weight
D1_W3 = 0.4  # urban employment weight

D2_W1 = 0.5  # suburban retail weight
D2_W2 = 0.4  # suburban income weight
D2_W3 = 0.6  # suburban employment weight

K = 3  # Count of closest stores
