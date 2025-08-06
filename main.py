


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models

# Load and flatten data
df = pd.read_csv('anomaly_data.txt', header=None)
raw_data = df.values.flatten()

# Split data
train_data, test_data = train_test_split(raw_data, test_size=0.2, random_state=100)

# Reshape to (samples, features)
train_data = train_data.reshape(-1, 1)
test_data = test_data.reshape(-1, 1)

# Autoencoder
def build_autoencoder(shape_input):
    model = models.Sequential()
    model.add(layers.InputLayer(input_shape=(shape_input,)))
    model.add(layers.Dense(128, activation='relu'))
    model.add(layers.Dense(64, activation='relu'))
    model.add(layers.Dense(128, activation='relu'))
    model.add(layers.Dense(shape_input, activation='relu'))
    return model

shape_input = train_data.shape[1]
autoencoder = build_autoencoder(shape_input)

autoencoder.compile(optimizer='adam', loss='mean_squared_error')
autoencoder.summary()
# Train
history = autoencoder.fit(train_data, train_data, epochs=10, batch_size=64, shuffle=False)


#Reconstruct the raw data using the autoencoder
raw_data_reshaped = raw_data.reshape(-1, 1)
reconstructed = autoencoder.predict(raw_data_reshaped)

#Compute Mean Squared Error (reconstruction error) for each point
reconstruction_error = np.mean(np.square(raw_data_reshaped - reconstructed), axis=1)

#Set anomaly threshold (can be tuned!)
threshold = np.percentile(reconstruction_error, 99.5)

#Identify anomalies
anomalies = reconstruction_error > threshold

#Plot everything
plt.figure(figsize=(15, 5))
plt.plot(raw_data, label='Raw Data', color='blue')
plt.scatter(np.where(anomalies)[0], raw_data[anomalies], color='red', label='Anomalies', marker='x')
plt.title('Anomaly Detection in Time Series')
plt.xlabel('Time Step')
plt.ylabel('Value')
plt.legend()
plt.tight_layout()
plt.show()
