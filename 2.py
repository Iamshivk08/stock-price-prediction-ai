import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Load and preprocess data
# Using mnist_train_small.csv from sample data
data = pd.read_csv('/content/sample_data/mnist_train_small.csv', header=None)

# Assuming the first column is the label and the rest are features for MNIST
X = data.iloc[:, 1:]
y = data.iloc[:, 0]

# No need for pd.get_dummies for MNIST as features are numerical

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Define a function to build and train the model
def build_and_train_mlp(learning_rate):
    model = Sequential([
        Dense(128, activation='relu', input_dim=X_train.shape[1]), # Increased units for MNIST
        Dense(64, activation='relu'),
        Dense(10, activation='softmax') # 10 classes for MNIST, softmax activation
    ])
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss='sparse_categorical_crossentropy', metrics=['accuracy']) # Changed loss for multi-class integer labels
    history = model.fit(X_train, y_train, epochs=10, batch_size=32, validation_split=0.2, verbose=0) # Reduced epochs for quicker execution
    return model, history

# Train and evaluate models with different learning rates
learning_rates = [0.001, 0.01, 0.1]
results = {}
for lr in learning_rates:
    print(f"\nTraining with learning rate: {lr}")
    model, history = build_and_train_mlp(learning_rate=lr)
    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1) # Get the class with the highest probability
    acc = accuracy_score(y_test, y_pred)
    # ROC-AUC calculation is complex for multi-class and removed for simplicity
    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred))
    results[lr] = {'accuracy': acc, 'history': history}
