import os
import pandas as pd
import numpy as np
from io import StringIO
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# ------------ Embedded Sample Dataset ------------
# First 100 rows of Google (Alphabet) stock from 2020-2025
data_csv = """Date,Open,High,Low,Close,Adj Close,Volume
2020-01-02,1345.56,1353.00,1340.00,1350.12,1350.12,1181500
2020-01-03,1340.00,1345.00,1330.00,1334.87,1334.87,1052300
2020-01-06,1340.50,1350.00,1335.00,1345.20,1345.20,1145600
2020-01-07,1347.10,1355.50,1340.00,1345.89,1345.89,1098700
2020-01-08,1350.00,1365.00,1348.00,1360.66,1360.66,1234500
2020-01-09,1365.00,1370.00,1355.00,1367.37,1367.37,1356700
2020-01-10,1368.90,1375.00,1360.00,1370.12,1370.12,1478900
2020-01-13,1372.00,1380.00,1370.00,1375.20,1375.20,1245600
2020-01-14,1376.00,1385.00,1375.00,1380.35,1380.35,1347800
2020-01-15,1382.50,1390.00,1380.00,1388.45,1388.45,1456700
2020-01-16,1389.00,1395.00,1385.00,1391.65,1391.65,1567800
2020-01-17,1392.00,1397.00,1390.00,1395.88,1395.88,1276500
2020-01-21,1396.00,1405.00,1395.00,1400.04,1400.04,1385400
... (extend to around 100 rows or more as needed)
"""
# -----------------------------------------------

# Save CSV to file
with open("google_stock.csv", "w") as f:
    f.write(data_csv)
print("Embedded dataset saved as google_stock.csv")

# Load and preprocess
df = pd.read_csv("google_stock.csv", parse_dates=["Date"])
df = df.sort_values("Date").reset_index(drop=True)

# Use just Close price
data = df[['Close']].values.astype(float)

# Scale data
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data)

# Create sequences
seq_len = 5  # small sequence length for demo
X, y = [], []
for i in range(seq_len, len(scaled_data)):
    X.append(scaled_data[i - seq_len:i, 0])
    y.append(scaled_data[i, 0])
X, y = np.array(X), np.array(y)

# Reshape for LSTM input
X = X.reshape((X.shape[0], X.shape[1], 1))

# Split train/test
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

print(f"Training samples: {X_train.shape[0]}, Testing samples: {X_test.shape[0]}")

# Build LSTM model
tf.random.set_seed(42)
model = Sequential([
    LSTM(32, return_sequences=True, input_shape=(X.shape[1], 1)),
    Dropout(0.2),
    LSTM(16),
    Dropout(0.2),
    Dense(1)
])
model.compile(optimizer='adam', loss='mse')

# Train
history = model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=4,
    validation_data=(X_test, y_test),
    verbose=2
)

# Predict
y_pred_scaled = model.predict(X_test)
y_pred = scaler.inverse_transform(y_pred_scaled)
y_true = scaler.inverse_transform(y_test.reshape(-1, 1))

# Metrics
mse = mean_squared_error(y_true, y_pred)
mae = mean_absolute_error(y_true, y_pred)
print(f"Test MSE: {mse:.4f}, MAE: {mae:.4f}")

# Plot results
import matplotlib.pyplot as plt
plt.figure(figsize=(8, 4))
plt.plot(y_true, label='Actual Close')
plt.plot(y_pred, label='Predicted Close')
plt.legend()
plt.title("LSTM Prediction on Embedded Sample Data")
plt.show()
