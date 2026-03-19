import pandas as pd
import numpy as np

data = pd.read_csv("../data/processed_data/monthly_features.csv")
data = data[data['Open'] > 0].dropna()
features = [
    'Customers', 'Open', 'Promo', 'SchoolHoliday',
    'Month_sin', 'Month_cos', 'Quarter',
    'StoreAvgSales', 'StoreSalesStd',
    'Sales_last_month', 'Sales_rolling_3',
    'Customers_per_Sale'
]
target = 'Sales'

X = data[features].values
y = data[target].values.reshape(-1, 1)   #reshape(-1,1) converts it into a column vector.

train_mask = data['Year'] < 2015
X_train, X_test = X[train_mask], X[~train_mask]
y_train, y_test = y[train_mask], y[~train_mask]
# feature scaling. Linear regression works better when features are on similar scales.
X_mean, X_std = X_train.mean(axis=0), X_train.std(axis=0)
X_std[X_std == 0] = 1
X_train_scaled = (X_train - X_mean) / X_std
X_test_scaled = (X_test - X_mean) / X_std
# Training data scaled with its own mean/std
# Test data scaled with training mean/std → prevents “data leakage”
y_mean, y_std = y_train.mean(), y_train.std()
y_train_scaled = (y_train - y_mean) / y_std
y_test_scaled = (y_test - y_mean) / y_std
# stacks the column on the left of the matrix adding bias
X_train_scaled = np.hstack([np.ones((X_train_scaled.shape[0], 1)), X_train_scaled])
X_test_scaled = np.hstack([np.ones((X_test_scaled.shape[0], 1)), X_test_scaled])

learning_rate = 0.01
epochs = 500
n_features = X_train_scaled.shape[1]

beta = np.zeros((n_features, 1))
train_losses = []

print("Epoch\tMSE Loss\tFirst 5 βs")

for epoch in range(1, epochs + 1):
    y_pred = X_train_scaled @ beta
    grad = (2 / X_train_scaled.shape[0]) * (X_train_scaled.T @ (y_pred - y_train_scaled))
    # β_new = β_old − learning_rate * gradient
    beta -= learning_rate * grad
    mse = np.mean((y_train_scaled - X_train_scaled @ beta) ** 2)
    train_losses.append(mse)

    if epoch % 50 == 0 or epoch == 1:
        print(f"{epoch}\t{mse:.4f}\t{beta.flatten()[:5]}")

# matrix multiplication y_pred_train_scaled = np.dot(X_train_scaled, beta)
y_pred_train_scaled = X_train_scaled @ beta
y_pred_test_scaled = X_test_scaled @ beta
# Reverse standardization:
y_pred_train = y_pred_train_scaled * y_std + y_mean
y_pred_test = y_pred_test_scaled * y_std + y_mean

def r2_score(y_true, y_pred):
    return 1 - np.sum((y_true - y_pred)**2) / np.sum((y_true - y_true.mean())**2)

def rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred)**2))

print("\nFinal β (weights, including intercept):")
for name, value in zip(['Intercept'] + features, beta.flatten()):
    print(f"{name}: {value:.4f}")

print("\nModel Performance:")
print(f"Train R²: {r2_score(y_train, y_pred_train):.4f}, RMSE: {rmse(y_train, y_pred_train):.2f}")
print(f"Test  R²: {r2_score(y_test, y_pred_test):.4f}, RMSE: {rmse(y_test, y_pred_test):.2f}")

