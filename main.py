import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LTSM, Dense, Dropout
from tensorflow.keras.optimizers import Adam


data = yf.download("MU", start="2020-01-01", end="2026-30-01")
prices = data["Close"].values.reshape(-1, 1)


#normalize
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(prices)

X, y = [], []
for i in range(60, len(scaled_data)):
    X.append(scaled_data[i-60:i, 0])
    y.append(scaled_data[i, 0])

X, y = np.array(X), np.array(y)
X = np.reshape(X, (X.shape[0], X.shape[1], 1)) #formatul cerut de LSTM: [samples, time_steps, features]

model = Sequential([
    LSTM(units=50, return_sequences=True, input_shape=(X.shape[1], 1)),
    Dropout(0.2),
    LSTM(units=50, return_sequence=False),
    Dropout(0.2),
    Dense(units=25),
    Dense(units=1)
])

opt = Adam(learning_rate=0.001)
model.compile(optimizer=opt, loss="mean_squared_error")