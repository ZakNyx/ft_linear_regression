import os
import csv
import helper
import json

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

def main():
    data = load_data()
    if not data:
        print("No valid data to train on.")
        return
    
    min_mileage, max_mileage, min_price, max_price = helper.get_min_max(data)
    normalized_data = helper.normalize_data(data)
    epochs = 1000
    learning_rate = 0.01

    theta0, theta1 = helper.train_model(normalized_data, epochs, learning_rate)
    
    train_output = {
        "theta0": theta0,
        "theta1": theta1,
        "min_mileage" : min_mileage,
        "max_mileage" : max_mileage,
        "min_price" : min_price,
        "max_price" : max_price
    }

    try:
        with open('theta.json', 'w') as f:
            json.dump(train_output, f, indent=4)
    except Exception as e:
        print(f"An error occurred while saving theta values: {e}")

if __name__ == "__main__":
    main()