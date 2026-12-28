# This file provides details about the machine learning models implemented in the project, including descriptions and usage instructions.

# Stock Price Prediction AI Models

## Overview
This project implements various machine learning models to predict stock prices based on historical data. The models aim to capture trends and patterns in the stock market to provide accurate predictions.

## Models Implemented

1. **Linear Regression**
   - Description: A simple linear model that predicts stock prices based on linear relationships between features.
   - Usage: Suitable for datasets with a linear trend.

2. **Decision Tree Regressor**
   - Description: A non-linear model that splits the data into subsets based on feature values, making predictions based on the average of the target variable in each subset.
   - Usage: Effective for capturing non-linear relationships in the data.

3. **Random Forest Regressor**
   - Description: An ensemble method that combines multiple decision trees to improve prediction accuracy and control overfitting.
   - Usage: Recommended for datasets with complex patterns.

4. **Long Short-Term Memory (LSTM)**
   - Description: A type of recurrent neural network (RNN) that is well-suited for time series forecasting, capturing long-term dependencies in the data.
   - Usage: Ideal for sequential data like stock prices.

## Model Training
Each model is trained using the `src/model_training.py` script. The training process includes:
- Data loading and preprocessing
- Model selection and hyperparameter tuning
- Saving the trained models for future use

## Model Evaluation
The performance of each model can be evaluated using the `src/model_evaluation.py` script, which provides various metrics such as:
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- R-squared (R²)

## Usage Instructions
To use the models:
1. Ensure all dependencies are installed as per the `requirements.txt`.
2. Run the training script to train the models.
3. Use the evaluation script to assess model performance.

For detailed instructions on each model's implementation, refer to the respective sections in the `src` directory.