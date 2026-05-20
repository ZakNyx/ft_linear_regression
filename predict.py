import json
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

def predict_price(theta0, theta1, mileage):
    """
    Predict the price of a car based on the mileage using the linear regression formula."""
    predict_price = theta0 + theta1 * mileage
    return predict_price
 
def normalize_mileage(min_mileage, max_mileage, mileage):
    """
    Normalize the mileage to a range of [0, 1] based on the minimum and maximum mileage."""
    if max_mileage != min_mileage:
        return (mileage - min_mileage) / (max_mileage - min_mileage)
    else:
        return 0.0

def main(): 
    """ 
    Main function to load theta values, get mileage input from user, normalize it, and predict the price of the car."""
    theta0 , theta1, min_mileage, max_mileage, min_price, max_price = load_theta()

    # Prompt to get mileage from user
    try:
        mileage = float(input("Enter the mileage of the car in kilometers: "))

        # we normalize the mileage using the min and max mileage from the training data
        normalized_mileage = normalize_mileage(min_mileage, max_mileage, mileage)

        # predict the price using the normalized mileage and the theta values from the training
        normalized_price = predict_price(theta0, theta1, normalized_mileage)
        print(f"The normalized price of the car is: {normalized_price:.2f} falls between [0,1]")

        # revert the normalization to get the actual predicted price in dollars
        if max_price != min_price:
            predicted_price = min_price + normalized_price * (max_price - min_price)
            print(f"The actual predicted price of the car is: ${predicted_price:.2f}")
        else:
            print("Cannot calculate actual price due to zero price range.")

    except ValueError:
        print("Please enter a valid number for the mileage.")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()