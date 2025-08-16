# Predictive Analytics Project: House Price Prediction

# ==============================
# 1. IMPORT LIBRARIES
# ==============================
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# ==============================
# 2. LOAD DATASET
# ==============================
# Example dataset from Kaggle or CSV file
# You can replace 'house_prices.csv' with your file
df = pd.read_csv("house_prices.csv")

print("📌 Dataset Shape:", df.shape)
print("\n📌 First 5 Rows:")
print(df.head())

# ==============================
# 3. DATA CLEANING
# ==============================
# Drop missing values
df = df.dropna()

# Select features (example: Size, Bedrooms, Bathrooms)
features = ["size_sqft", "bedrooms", "bathrooms"]
target = "price"

# ==============================
# 4. EDA (Exploratory Data Analysis)
# ==============================
print("\n📊 Dataset Description:")
print(df.describe())

# Plot correlations
plt.figure(figsize=(6,5))
sns.heatmap(df[features + [target]].corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# ==============================
# 5. TRAIN-TEST SPLIT
# ==============================
X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==============================
# 6. MODEL TRAINING
# ==============================
model = LinearRegression()
model.fit(X_train, y_train)

# ==============================
# 7. PREDICTIONS
# ==============================
y_pred = model.predict(X_test)

# ==============================
# 8. EVALUATION
# ==============================
print("\n📌 Model Coefficients:", model.coef_)
print("📌 Model Intercept:", model.intercept_)
print("📌 RMSE:", mean_squared_error(y_test, y_pred, squared=False))
print("📌 R² Score:", r2_score(y_test, y_pred))

# ==============================
# 9. VISUALIZATION
# ==============================
plt.figure(figsize=(6,6))
plt.scatter(y_test, y_pred, alpha=0.6)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted House Prices")
plt.plot([y.min(), y.max()], [y.min(), y.max()], color="red")
plt.show()
