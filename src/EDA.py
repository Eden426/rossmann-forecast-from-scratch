import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")



daily_data = pd.read_csv(
    "../data/raw_data/train.csv",
    dtype={'StateHoliday': str},
    low_memory=False
)

daily_data['Date'] = pd.to_datetime(daily_data['Date'])

print(daily_data.isnull().sum())

plt.figure(figsize=(8,4))
sns.histplot(daily_data['Sales'], bins=50, kde=True)
plt.show()

plt.figure(figsize=(8,4))
sns.boxplot(x='DayOfWeek', y='Sales', data=daily_data)
plt.show()


monthly_data = pd.read_csv("../data/processed_data/monthly_data.csv")

plt.figure(figsize=(8,4))
sns.histplot(monthly_data['Sales'], bins=50, kde=True)
plt.show()

numeric_cols = monthly_data.select_dtypes(include=['int64','float64']).columns

corr = monthly_data[numeric_cols].corr()

plt.figure(figsize=(10,8))
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.show()

features = [c for c in numeric_cols if c != "Sales"]

for col in features:
    plt.figure(figsize=(5,4))
    sns.scatterplot(x=monthly_data[col], y=monthly_data['Sales'])
    plt.show()

monthly_trend = (
    monthly_data
    .groupby(['Year','Month'])['Sales']
    .sum()
    .reset_index()
)

plt.figure(figsize=(10,5))
sns.lineplot(x=range(len(monthly_trend)), y='Sales', data=monthly_trend)
plt.show()

sales_corr = corr['Sales'].sort_values(ascending=False)
print(sales_corr)