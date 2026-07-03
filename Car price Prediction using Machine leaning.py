# Task 3: Car Price Prediction Using Machine Learning
# Using Pandas, Scikit-learn, and Matplotlib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ── 1. Create Sample Dataset ──────────────────────────────────────────────────
np.random.seed(42)
n = 500

brands      = ['Maruti', 'Hyundai', 'Honda', 'Toyota', 'Ford',
                'BMW', 'Audi', 'Tata', 'Mahindra', 'Kia']
fuel_types  = ['Petrol', 'Diesel', 'Electric', 'CNG']
brand_base  = {'Maruti':4, 'Hyundai':6, 'Honda':7, 'Toyota':8, 'Ford':7,
               'BMW':25,  'Audi':28,  'Tata':5,  'Mahindra':6, 'Kia':9}

brand_col   = np.random.choice(brands, n)
fuel_col    = np.random.choice(fuel_types, n, p=[0.5, 0.3, 0.1, 0.1])
year_col    = np.random.randint(2010, 2024, n)
mileage_col = np.round(np.random.uniform(8, 25, n), 1)   # kmpl
engine_col  = np.random.choice([800,1000,1200,1500,1800,2000,2500,3000], n)
power_col   = np.round(engine_col * np.random.uniform(0.05, 0.08, n), 1)  # bhp
seats_col   = np.random.choice([4, 5, 6, 7], n, p=[0.1, 0.6, 0.1, 0.2])
km_driven   = np.random.randint(1000, 150000, n)

# Price formula (realistic)
price_col = (
    np.array([brand_base[b] for b in brand_col])
    + (year_col - 2010) * 0.3
    + power_col * 0.05
    - km_driven / 50000
    + np.random.normal(0, 1.5, n)
)
price_col = np.round(np.clip(price_col, 2, 80), 2)   # in Lakhs

df = pd.DataFrame({
    'Brand':       brand_col,
    'Year':        year_col,
    'Km_Driven':   km_driven,
    'Fuel_Type':   fuel_col,
    'Mileage':     mileage_col,
    'Engine_CC':   engine_col,
    'Power_BHP':   power_col,
    'Seats':       seats_col,
    'Price_Lakh':  price_col
})

print("=== Dataset Overview ===")
print(df.head(10))
print(f"\nShape: {df.shape}")
print(f"\nData Types:\n{df.dtypes}")
print(f"\nMissing Values:\n{df.isnull().sum()}")
print(f"\nBasic Stats:\n{df.describe().round(2)}")

# ── 2. EDA ────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
fig.suptitle('Car Price EDA', fontsize=14)

# Price distribution
axes[0,0].hist(df['Price_Lakh'], bins=30, color='steelblue', edgecolor='black')
axes[0,0].set_title('Price Distribution')
axes[0,0].set_xlabel('Price (Lakhs)')

# Price by Brand
brand_avg = df.groupby('Brand')['Price_Lakh'].mean().sort_values()
brand_avg.plot(kind='barh', ax=axes[0,1], color='coral', edgecolor='black')
axes[0,1].set_title('Avg Price by Brand')
axes[0,1].set_xlabel('Price (Lakhs)')

# Price by Fuel Type
df.boxplot(column='Price_Lakh', by='Fuel_Type', ax=axes[1,0])
axes[1,0].set_title('Price by Fuel Type')
axes[1,0].set_xlabel('')

# Correlation: Power vs Price
axes[1,1].scatter(df['Power_BHP'], df['Price_Lakh'], alpha=0.4, color='green')
axes[1,1].set_title('Power vs Price')
axes[1,1].set_xlabel('Power (BHP)')
axes[1,1].set_ylabel('Price (Lakhs)')

plt.tight_layout()
plt.savefig('car_eda.png', dpi=150)
plt.show()
print("EDA plot saved as car_eda.png")

# ── 3. Correlation Heatmap ────────────────────────────────────────────────────
plt.figure(figsize=(9, 6))
sns.heatmap(df.select_dtypes(include=np.number).corr(),
            annot=True, fmt='.2f', cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.savefig('car_correlation.png', dpi=150)
plt.show()
print("Heatmap saved.")

# ── 4. Preprocessing ──────────────────────────────────────────────────────────
df_model = df.copy()
le = LabelEncoder()
for col in ['Brand', 'Fuel_Type']:
    df_model[col] = le.fit_transform(df_model[col])

X = df_model.drop('Price_Lakh', axis=1)
y = df_model['Price_Lakh']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ── 5. Train Multiple Models ──────────────────────────────────────────────────
models = {
    'Linear Regression':       LinearRegression(),
    'Random Forest':           RandomForestRegressor(n_estimators=100, random_state=42),
    'Gradient Boosting':       GradientBoostingRegressor(n_estimators=100, random_state=42),
}

results = {}
print("\n=== Model Comparison ===")
for name, model in models.items():
    model.fit(X_train_sc, y_train)
    y_pred = model.predict(X_test_sc)
    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)
    results[name] = {'MAE': mae, 'RMSE': rmse, 'R2': r2, 'model': model, 'pred': y_pred}
    print(f"\n{name}:")
    print(f"  MAE  = {mae:.2f} Lakhs")
    print(f"  RMSE = {rmse:.2f} Lakhs")
    print(f"  R²   = {r2:.4f}")

# ── 6. Best Model — Actual vs Predicted ──────────────────────────────────────
best_name = max(results, key=lambda k: results[k]['R2'])
best_pred = results[best_name]['pred']
print(f"\nBest Model: {best_name}  (R² = {results[best_name]['R2']:.4f})")

plt.figure(figsize=(8, 6))
plt.scatter(y_test, best_pred, alpha=0.5, color='darkorange')
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Prediction')
plt.xlabel('Actual Price (Lakhs)')
plt.ylabel('Predicted Price (Lakhs)')
plt.title(f'Actual vs Predicted — {best_name}')
plt.legend()
plt.tight_layout()
plt.savefig('car_actual_vs_predicted.png', dpi=150)
plt.show()
print("Actual vs Predicted plot saved.")

# ── 7. Feature Importance ─────────────────────────────────────────────────────
rf_model = results['Random Forest']['model']
feat_imp = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values()
feat_imp.plot(kind='barh', color='steelblue', figsize=(9, 5))
plt.title('Feature Importances — Random Forest')
plt.tight_layout()
plt.savefig('car_feature_importance.png', dpi=150)
plt.show()
print("Feature importance plot saved.")

# ── 8. Model Comparison Bar Chart ────────────────────────────────────────────
r2_scores = {k: v['R2'] for k, v in results.items()}
plt.figure(figsize=(8, 4))
plt.bar(r2_scores.keys(), r2_scores.values(),
        color=['steelblue','coral','green'], edgecolor='black')
plt.title('Model Comparison — R² Score')
plt.ylabel('R² Score')
plt.ylim(0, 1)
for i, (k, v) in enumerate(r2_scores.items()):
    plt.text(i, v + 0.01, f'{v:.3f}', ha='center')
plt.tight_layout()
plt.savefig('car_model_comparison.png', dpi=150)
plt.show()
print("Model comparison saved.")
print("\n✅ Task 3 Complete!")