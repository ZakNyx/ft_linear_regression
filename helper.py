import json
import csv
import os

def load_theta():
    """
    Load the theta values from the JSON file theta.json."""
    if not os.path.exists('theta.json'):
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    try:
        with open('theta.json' , 'r') as f:
            theta = json.load(f)

            theta0 = theta.get('theta0', 0.0)
            theta1 = theta.get('theta1', 0.0)

            min_mileage = theta.get('min_mileage', 0.0)
            max_mileage = theta.get('max_mileage', 0.0)

            min_price = theta.get('min_price', 0.0)
            max_price = theta.get('max_price', 0.0)

            return theta0, theta1, min_mileage, max_mileage, min_price, max_price

    except Exception as e:
        print(f"Error loading theta values: {e}")
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0


def load_data():
    """
    Load the training data from the CSV file data.csv.
    Returns a list of tuples containing mileage and price.
    """
    data = []
    if not os.path.exists('data.csv'):
        print("The file data.csv does not exist.")
        return data
    try: 
        with open("data.csv", 'r') as f:
            reader = csv.reader(f)
            for row in reader:
                try:
                    mileage = float(row[0])
                    price= float(row[1])
                    data.append((mileage, price))
                except ValueError:
                    print(f"Skipping invalid row: {row}")
    except Exception as e:
        print(f"An error occurred while loading data: {e}")
    return data


def get_min (data) :
    """Get the minimum mileage and price from the data."""
    if not data:
        return 0.0, 0.0

    min_mileage = float('inf')
    min_price = float('inf')

    for mileage, price in data:
        if mileage < min_mileage:
            min_mileage = mileage
        if price < min_price:
            min_price = price
    return min_mileage, min_price

def get_max (data) :
    """Get the maximum mileage and price from the data."""
    if not data:
        return 0.0, 0.0

    max_mileage = float('-inf')
    max_price  = float('-inf')

    for mileage, price in data:
        if mileage > max_mileage:
            max_mileage = mileage
        if price > max_price:
            max_price = price
    return max_mileage, max_price

def get_min_max(data) :
    """Get the minimum and maximum mileage and price from the data."""

    min_mileage, min_price = get_min(data)
    max_mileage, max_price = get_max(data)
    return min_mileage, max_mileage, min_price, max_price

def normalize_data(data) :
    """Normalize the mileage and price in the data to a range of [0, 1]."""

    min_mileage, max_mileage, min_price, max_price = get_min_max(data)
    normalized_data = []

    for mileage, price in data:
        if max_mileage != min_mileage:
            normalized_mileage = (mileage - min_mileage) / (max_mileage - min_mileage)
        else:
            normalized_mileage = 0
        if max_price != min_price:
            normalized_price = (price - min_price) / (max_price - min_price)
        else:
            normalized_price = 0
        normalized_data.append((normalized_mileage, normalized_price))
    return normalized_data

def train_model(normalized_data, epochs, learning_rate) :
    """Train the linear regression model using the normalized data and return theta0 and theta1."""
    theta0, theta1 = 0.0, 0.0
    m = len(normalized_data)
    for epoch in range(epochs):
        sum_errors_theta0 , sum_errors_theta1 = 0.0, 0.0
        for mileage, price in normalized_data:
            predicted_price = theta0 + theta1 * mileage
            error = predicted_price - price

            sum_errors_theta0 += error
            sum_errors_theta1 += error * mileage
        
        theta0 = theta0 - (learning_rate / m) * sum_errors_theta0
        theta1 = theta1 - (learning_rate / m) * sum_errors_theta1
        
    return theta0, theta1