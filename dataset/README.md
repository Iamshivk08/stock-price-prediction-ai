# This file contains information about the datasets used in the project, including their sources and formats.

# Datasets for Stock Price Prediction AI Project

## Dataset Overview
This project utilizes historical stock price data to train machine learning models for predicting future stock prices. The datasets include daily stock prices, trading volumes, and other relevant financial indicators.

## Sources
The primary source of the datasets is Yahoo Finance, which provides comprehensive historical stock price data. Additional datasets may be sourced from financial APIs or other financial data providers.

## Formats
The datasets are typically available in CSV format, which includes the following columns:
- Date: The date of the stock price entry.
- Open: The price at which the stock opened on that day.
- High: The highest price of the stock during the day.
- Low: The lowest price of the stock during the day.
- Close: The price at which the stock closed on that day.
- Volume: The number of shares traded during the day.

## Usage
The datasets will be loaded and preprocessed using the `data_preprocessing.py` script in the `src` directory. Ensure that the data files are placed in the appropriate directory for successful loading and analysis.