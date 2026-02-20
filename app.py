# ==========================================
# Simple Linear Regression - Boston Housing
# ==========================================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

# ------------------------------------------
# Step 1: Load Boston Housing Dataset
# ------------------------------------------
print("Loading Boston Housing Dataset...\n")

boston = fetch_openml(name='Boston', version=1, as_frame=False)
df = pd.DataFrame(boston.data, columns=boston.feature_names)
df['PRICE'] = boston.target

print("First 5 Rows of Dataset:")
print(df.head())

# ------------------------------------------
# Step 2: Check Missing Values
# ------------------------------------------
print("\nChecking Missing Values:")
print(df.isnull().sum())

# ------------------------------------------
# Step 3: Feature Selection
# Using only ONE feature for Simple Linear Regression
# We'll use RM (Average number of rooms)
# ------------------------------------------
X = df[['RM']]      # Independent Variable
y = df['PRICE']     # Dependent Variable

# ------------------------------------------
# Step 4: Normalize Feature
# ------------------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ------------------------------------------
# Step 5: Train-Test Split
# ------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# ------------------------------------------
# Step 6: Build Linear Regression Model
# ------------------------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# ------------------------------------------
# Step 7: Predictions
# ------------------------------------------
y_pred = model.predict(X_test)

# ------------------------------------------
# Step 8: Model Evaluation
# ------------------------------------------
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print("Mean Squared Error (MSE):", mse)
print("R2 Score:", r2)

# ------------------------------------------
# Step 9: Visualization
# ------------------------------------------
plt.figure(figsize=(8,6))
plt.scatter(X_test, y_test, color='blue', label='Actual Prices')
plt.plot(X_test, y_pred, color='red', linewidth=2, label='Regression Line')
plt.xlabel("Average Number of Rooms (Normalized)")
plt.ylabel("House Price")
plt.title("Simple Linear Regression - Boston Housing")
plt.legend()
plt.show()

# ------------------------------------------
# Step 10: Model Coefficients
# ------------------------------------------
print("\nModel Details:")
print("Intercept:", model.intercept_)
print("Slope (Coefficient):", model.coef_[0])

print("\nProject Completed Successfully!")