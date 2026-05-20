def get_min (data) :
    """Get the minimum mileage and price from the data."""

    min_mileage = float('inf')
    min_price  = float('inf')

    for mileage, price in data: 
        if mileage < min_mileage:
            min_mileage = mileage
        if price < min_price:
            min_price = price
    return min_mileage, min_price

def get_max (data) :
    """Get the maximum mileage and price from the data."""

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