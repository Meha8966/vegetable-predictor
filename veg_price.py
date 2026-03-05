# veg_price_train.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
import pickle

# ===== 1. Read Dataset =====
df = pd.read_csv("Vegetable_market.csv")
df.columns = df.columns.str.strip()
print("Columns in dataset:", df.columns)

# ===== 2. Create Features and Target =====
X = df[['Temp']].values
y = df[['Price per kg']].values

# ===== 3. Train-Test Split =====
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0
)

# ===== 4. Polynomial Transformation =====
degree = 2
poly = PolynomialFeatures(degree=degree)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

# ===== 5. Train Model =====
regressor = LinearRegression()
regressor.fit(X_train_poly, y_train)

# ===== 6. Evaluate =====
score = regressor.score(X_train_poly, y_train)
print(f"Training Score (R^2): {score:.4f}")

# ===== 7. Predict Example =====
while True:
    temp_input = input("Enter temperature (°C) to predict price or 'q' to quit: ")
    if temp_input.lower() == 'q':
        break
    try:
        temp_val = float(temp_input)
        prediction = regressor.predict(poly.transform([[temp_val]]))[0][0]
        print(f"Predicted Price per kg at {temp_val}°C: {prediction:.2f}")
    except ValueError:
        print("Please enter a valid number.")

# ===== 8. Visualization =====
plt.scatter(X_train, y_train, color="orange", label="Training Data")
X_grid = np.arange(min(X_train[:,0]), max(X_train[:,0]), 0.1).reshape(-1,1)
plt.plot(X_grid, regressor.predict(poly.transform(X_grid)), color="blue", label=f"Polynomial Fit (deg={degree})")
plt.title("Polynomial Regression - Vegetable Market")
plt.xlabel("Temperature (°C)")
plt.ylabel("Price per kg")
plt.legend()
plt.show()

# ===== 9. Save Model =====
with open('model.pkl', 'wb') as f:
    pickle.dump({'model': regressor, 'poly': poly}, f)
print("Model saved as model.pkl")