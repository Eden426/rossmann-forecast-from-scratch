import pandas as pd
import numpy as np


data = pd.read_csv("../data/processed_data/monthly_features.csv")

features = [
    'Customers', 'Open', 'Promo', 'SchoolHoliday',
    'Month_sin', 'Month_cos', 'Quarter',
    'StoreAvgSales', 'StoreSalesStd',
    'Sales_last_month', 'Sales_rolling_3',
    'Customers_per_Sale'
]

median_sales = data["Sales"].median()

data["RevenueAboveMedian"] = (data["Sales"] > median_sales).astype(int)

target = "RevenueAboveMedian"

data = data.dropna(subset=features + [target])


train = data[data["Year"] < 2015]
test = data[data["Year"] >= 2015]

X_train = train[features].values
y_train = train[target].values.reshape(-1,1)

X_test = test[features].values
y_test = test[target].values.reshape(-1,1)

mean = X_train.mean(axis=0)
std = X_train.std(axis=0)

std[std == 0] = 1

X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

X_train = np.hstack([np.ones((X_train.shape[0],1)), X_train])
X_test = np.hstack([np.ones((X_test.shape[0],1)), X_test])

def sigmoid(z):
    return 1 / (1 + np.exp(-z))


lr = 0.01
epochs = 2000

n_samples, n_features = X_train.shape

beta = np.zeros((n_features,1))

for i in range(epochs):

    z = X_train @ beta
    predictions = sigmoid(z)

    gradient = (X_train.T @ (predictions - y_train)) / n_samples

    beta -= lr * gradient

prob_test = sigmoid(X_test @ beta)
y_pred = (prob_test >= 0.5).astype(int)


accuracy = np.mean(y_pred == y_test)


print("\nLogistic Regression Coefficients")

for name, value in zip(['Intercept'] + features, beta.flatten()):
    print(f"{name}: {value:.4f}")

print("\nModel Performance")
print(f"Test Accuracy: {accuracy:.4f}")
# --- Calculate Confusion Matrix ---
TP = np.sum((y_pred == 1) & (y_test == 1))
TN = np.sum((y_pred == 0) & (y_test == 0))
FP = np.sum((y_pred == 1) & (y_test == 0))
FN = np.sum((y_pred == 0) & (y_test == 1))

print("\nConfusion Matrix")
print(f"TP: {TP}, FP: {FP}")
print(f"FN: {FN}, TN: {TN}")
