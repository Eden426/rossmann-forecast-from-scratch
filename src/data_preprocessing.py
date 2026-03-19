import pandas as pd
# dtype={'StateHoliday': str} : Forces this column to be string.
data = pd.read_csv("../data/raw_data/train.csv", dtype={'StateHoliday': str}, low_memory=False)
"""Index(['Store', 'DayOfWeek', 'Date', 'Sales', 'Customers', 'Open', 'Promo',
       'StateHoliday', 'SchoolHoliday'],
      dtype='str')
(1017209, 9)"""
data['Date'] = pd.to_datetime(data['Date'])
data['Year'] = data['Date'].dt.year
data['Month'] = data['Date'].dt.month

monthly_data = data.groupby(['Store','Year','Month']).agg({
    'Sales':'sum',
    'Customers':'sum',
    'Open':'sum',
    'Promo':'sum',
    'StateHoliday':'max',
    'SchoolHoliday':'max'
}).reset_index()

monthly_data['StateHoliday'] = monthly_data['StateHoliday'].replace({'0':0,'a':1,'b':2,'c':3})

median_sales = monthly_data['Sales'].median()

monthly_data['RevenueAboveMedian'] = (monthly_data['Sales'] > median_sales).astype(int)

print("Shape after aggregation:", monthly_data.shape)

monthly_data.to_csv("../data/processed_data/monthly_data.csv", index=False)

"""(33485, 10)
Index(['Store', 'Year', 'Month', 'Sales', 'Customers', 'Open', 'Promo',
       'StateHoliday', 'SchoolHoliday', 'RevenueAboveMedian'],
      dtype='str')
Shape after aggregation: (33485, 10)"""