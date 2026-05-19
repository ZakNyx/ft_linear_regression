import json
import os

def load_theta():
    """
    Load the theta values from the JSON file theta.json."""
    if not os.path.exists('theta.json'):
        return 0.0, 0.0
    try:
        with open('theta.json' , 'r') as f:
            theta = json.load(f)

            theta0 = theta.get('theta0', 0.0)
            theta1 = theta.get('theta1', 0.0)

            return theta0, theta1

    except Exception as e:
        print(f"Error loading theta values: {e}")
        return 0.0, 0.0

def predict_price(theta0, theta1, mileage):
    """
    Predict the price of a car based on the mileage using the linear regression formula."""
    return theta0 + theta1 * mileage
 
def main():
    theta0 , theta1 = load_theta()

    # Prompt to get mileage from user
    try:
        mileage = float(input("🚗 Enter the mileage of the car in kilometers: "))


        # Calculate the predicted price using the linear regression formula
        predicted_price = predict_price(theta0, theta1, mileage)
        print(f"💰 The predicted price of the car is: ${predicted_price:.2f}")
    except ValueError:
        print("❌ Please enter a valid number for the mileage.")
    except Exception as e:
        print(f"❌ An error occurred: {e}")

if __name__ == "__main__":
    main()