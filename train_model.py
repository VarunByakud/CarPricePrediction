import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import pickle
import os

# ===== LOAD DATA =====
DATA_PATH = "car data.csv"
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

# ===== RENAME COLUMNS =====
df.rename(columns={
    'Year': 'year',
    'Selling_Price': 'selling_price',
    'Kms_Driven': 'kms_driven',
    'Fuel_Type': 'fuel_type',
    'Seller_Type': 'seller_type',
    'Transmission': 'transmission',
    'Owner': 'owner'
}, inplace=True)

# ===== ENCODE CATEGORICAL DATA =====
df['fuel_type'] = df['fuel_type'].astype('category').cat.codes
df['seller_type'] = df['seller_type'].astype('category').cat.codes
df['transmission'] = df['transmission'].astype('category').cat.codes
df['owner'] = df['owner'].astype('category').cat.codes

# ===== FEATURES & TARGET =====
X = df[['year', 'kms_driven', 'fuel_type', 'seller_type', 'transmission', 'owner']]
y = df['selling_price']

# ===== SPLIT DATA =====
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ===== TRAIN MODEL =====
model = DecisionTreeRegressor()
model.fit(X_train, y_train)

# ===== PREDICT & EVALUATE =====
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Model trained — MSE: {mse}, R2: {r2}")

# ===== SAVE PERFORMANCE IMAGE =====
os.makedirs('static/img', exist_ok=True)
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, c='blue')
plt.xlabel('Actual Price')
plt.ylabel('Predicted Price')
plt.title('Actual vs Predicted Price')
plt.grid(True)
plt.savefig('static/img/actual_vs_predicted.png')

# ===== SAVE METRICS =====
os.makedirs("model", exist_ok=True)
with open('model/performance.txt', 'w') as f:
    f.write(f"MSE: {mse}\nR2 Score: {r2}")

# ===== SAVE MODEL =====
MODEL_PATH = os.path.join("model", "car.pkl")
with open(MODEL_PATH, "wb") as f:
    pickle.dump(model, f)

print(f"✅ Model trained and saved to '{MODEL_PATH}'")
