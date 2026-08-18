import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor

df = pd.read_csv("../data/raw.csv")
df['yyyymmdd'] = pd.to_datetime(df['yyyymmdd'], format='%Y%m%d')
df = df.sort_values('yyyymmdd')

#EDA
plt.figure()
plt.plot(df['yyyymmdd'],df['CEA.DGR.TOT'])
plt.title('india daily generation')
plt.xlabel('date')
plt.ylabel('total generation')
plt.show()
print(f"duplicate values:{df.duplicated().sum()}")
print(f"null values: {df.isnull().sum().sort_values(ascending=False)}")
print(df[df['CEA.DGR.TOT'].isnull()]['yyyymmdd'].head(20))

# features
df['lag_1'] = df['CEA.DGR.TOT'].shift(1)
df['lag_7'] = df['CEA.DGR.TOT'].shift(7)
df['rolling_7'] = df['CEA.DGR.TOT'].shift(1).rolling(7).mean()
df['dayofweek'] = df['yyyymmdd'].dt.dayofweek
df['month'] = df['yyyymmdd'].dt.month

# naive baselines
baseline_1 = df.dropna(subset=['CEA.DGR.TOT', 'lag_1'])
baseline_1_mae = mean_absolute_error(baseline_1['CEA.DGR.TOT'], baseline_1['lag_1'])

baseline_2 = df.dropna(subset=['CEA.DGR.TOT', 'lag_7'])
baseline_2_mae = mean_absolute_error(baseline_2['CEA.DGR.TOT'], baseline_2['lag_7'])

print(f"Naive (yesterday) MAE: {baseline_1_mae:.1f}")
print(f"Naive (last week) MAE: {baseline_2_mae:.1f}")

# modeling data
features = ['lag_1', 'lag_7', 'rolling_7', 'dayofweek', 'month']
model_df = df.dropna(subset=features + ['CEA.DGR.TOT'])
X = model_df[features]
y = model_df['CEA.DGR.TOT']

tscv = TimeSeriesSplit(n_splits=5)

rf_maes, xgb_maes = [], []
lr_maes = []

for train_idx, test_idx in tscv.split(X):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    # Random Forest
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    rf_preds = rf_model.predict(X_test)
    rf_mae = mean_absolute_error(y_test, rf_preds)
    rf_maes.append(rf_mae)

    # XGBoost
    xgb_model = XGBRegressor(n_estimators=100, random_state=42)
    xgb_model.fit(X_train, y_train)
    xgb_preds = xgb_model.predict(X_test)
    xgb_mae = mean_absolute_error(y_test, xgb_preds)
    xgb_maes.append(xgb_mae)
  # Linear Regression
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    lr_preds = lr_model.predict(X_test)
    lr_mae = mean_absolute_error(y_test, lr_preds)
    lr_maes.append(lr_mae)

    print(f"RF MAE: {rf_mae:.1f} | XGB MAE: {xgb_mae:.1f} | LR MAE: {lr_mae:.1f}")
    rf_avg = np.mean(rf_maes)
    xgb_avg = np.mean(xgb_maes)
    lr_avg = np.mean(lr_maes)

print("\nComparison")
print(f"Naive (yesterday) MAE: {baseline_1_mae:.1f}")
print(f"Naive (last week) MAE: {baseline_2_mae:.1f}")
print(f"Random Forest MAE:     {rf_avg:.1f}")
print(f"XGBoost MAE:            {xgb_avg:.1f}")
print(f"Linear Regression MAE: {lr_avg:.1f}")

# actual vs predicted plot — final fold, both models
plt.figure(figsize=(14, 5))
plt.plot(model_df['yyyymmdd'].iloc[test_idx], y_test, label='Actual')
plt.plot(model_df['yyyymmdd'].iloc[test_idx], rf_preds, label='RF Predicted')
plt.plot(model_df['yyyymmdd'].iloc[test_idx], xgb_preds, label='XGB Predicted')
plt.plot(model_df['yyyymmdd'].iloc[test_idx], lr_preds, label='LR Predicted')
plt.legend()
plt.title('Actual vs Predicted (final fold): RF vs XGBoost vs Linear Regression')
plt.xlabel('date')
plt.ylabel('total generation')
plt.tight_layout()
plt.savefig('../results/model_comparison_predicted.png')
plt.show()

# feature importances side by side (final fold's models)
rf_importances = pd.Series(rf_model.feature_importances_, index=features, name='RF')
xgb_importances = pd.Series(xgb_model.feature_importances_, index=features, name='XGB')
lr_coefs = pd.Series(lr_model.coef_, index=features)
print("\nLinear Regression coefficients (final fold):")
print(lr_coefs.sort_values(ascending=False))
print(f"\nIntercept: {lr_model.intercept_:.2f}")
importance_comparison = pd.concat([rf_importances, xgb_importances], axis=1)
print("\nFeature importances (final fold's models):")
print(importance_comparison.sort_values('RF', ascending=False))