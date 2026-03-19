import pandas as pd
import numpy as np

data = pd.read_csv("../data/processed_data/monthly_data.csv")

data = data[data['Open'] > 0]
data.fillna(0, inplace=True)
# to put the month in circular coordination
data['Month_sin'] = np.sin(2 * np.pi * data['Month']/12)
data['Month_cos'] = np.cos(2 * np.pi * data['Month']/12)
# sales depend on the seosinality
data['Quarter'] = ((data['Month'] - 1) // 3 + 1)
# Each store has different popularity so we have to know the popularity
# All this is to make it learn the pattern
store_avg = data.groupby('Store')['Sales'].mean().rename('StoreAvgSales')
store_std = data.groupby('Store')['Sales'].std().rename('StoreSalesStd')
data = data.merge(store_avg, on='Store')
data = data.merge(store_std, on='Store')

# order matters
data = data.sort_values(['Store','Year','Month'])

data['Sales_last_month'] = data.groupby('Store')['Sales'].shift(1)
# same pattern repeat every cycle
data['Sales_last_3_months'] = data.groupby('Store')['Sales'].shift(3)
data['Sales_rolling_3'] = data.groupby('Store')['Sales'].rolling(3).mean().reset_index(0,drop=True)
data['HasPromo'] = (data['Promo'] > 0).astype(int)
data['HasHoliday'] = (data['StateHoliday'] > 0).astype(int)
data['PromoHoliday'] = data['HasPromo'] * data['HasHoliday']
# gucci
data['Customers_per_Sale'] = data['Customers'] / (data['Sales'] + 1)  # +1 to avoid div by zero

data.to_csv("../data/processed_data/monthly_features.csv", index=False)

"""Shape of dataset: (33466, 22)
Index(['Store', 'Year', 'Month', 'Sales', 'Customers', 'Open', 'Promo',
       'StateHoliday', 'SchoolHoliday', 'RevenueAboveMedian', 'Month_sin',
       'Month_cos', 'Quarter', 'StoreAvgSales', 'StoreSalesStd',
       'Sales_last_month', 'Sales_last_3_months', 'Sales_rolling_3',
       'HasPromo', 'HasHoliday', 'PromoHoliday', 'Customers_per_Sale'],
      dtype='str')
(33466, 22)"""