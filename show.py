import helper
import matplotlib.pyplot as plt
import math
import statistics


def normalize(value, minimum, maximum):
    """Normalize a value into [0,1] given min and max."""
    if maximum != minimum:
        return (value - minimum) / (maximum - minimum)
    return 0.0


def denormalize(norm_value, minimum, maximum):
    """Map a normalized value back to original scale."""
    return minimum + norm_value * (maximum - minimum)


def calculate_metrics(data, theta0, theta1, min_mileage, max_mileage, min_price, max_price):
    """Calculate MSE and R^2 on the original scale using pure Python.

    Returns (mse, r2, actuals, predictions)
    """
    actuals = []
    predictions = []

    for mileage, price in data:
        norm_m = normalize(mileage, min_mileage, max_mileage)
        norm_pred = theta0 + theta1 * norm_m
        pred = denormalize(norm_pred, min_price, max_price)
        actuals.append(price)
        predictions.append(pred)

    # Mean Squared Error
    n = len(actuals)
    if n == 0:
        return float('nan'), float('nan'), [], []

    sq_errors = [(a - p) ** 2 for a, p in zip(actuals, predictions)]
    mse = sum(sq_errors) / n

    # R^2 (coefficient of determination)
    mean_actual = statistics.mean(actuals)
    ss_res = sum(sq_errors)
    ss_tot = sum((a - mean_actual) ** 2 for a in actuals)
    r2 = 1 - ss_res / ss_tot if ss_tot != 0 else float('nan')

    return mse, r2, actuals, predictions


def prepare_regression_line(theta0, theta1, min_mileage, max_mileage, min_price, max_price, points=200):
    """Prepare X and Y coordinates for plotting the regression line (original scale)."""
    if points < 2:
        points = 2
    step = (max_mileage - min_mileage) / (points - 1) if max_mileage != min_mileage else 0
    xs = [min_mileage + i * step for i in range(points)]
    ys = []
    for x in xs:
        norm_x = normalize(x, min_mileage, max_mileage)
        norm_y = theta0 + theta1 * norm_x
        y = denormalize(norm_y, min_price, max_price)
        ys.append(y)
    return xs, ys


def plot_data_and_line(data, line_x, line_y, mse, r2):
    """Plot scatter data and regression line, then display metrics."""
    if not data:
        print("No data to plot.")
        return

    mileages = [m for m, _ in data]
    prices = [p for _, p in data]

    plt.figure(figsize=(8, 6))
    plt.scatter(mileages, prices, label='Data', color='tab:blue')
    plt.plot(line_x, line_y, label='Regression line', color='tab:red')
    plt.xlabel('Mileage')
    plt.ylabel('Price')
    title_r2 = f'{r2:.4f}' if not math.isnan(r2) else 'N/A'
    title_mse = f'{mse:.2f}' if not math.isnan(mse) else 'N/A'
    plt.title(f'Linear Regression Fit (MSE={title_mse}, R²={title_r2})')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    print(f"Entries: {len(data)}")
    print(f"MSE: {title_mse}")
    print(f"R²: {title_r2}")
    plt.show()


def visualize_with_line():
    """High-level function: load data, load model, compute metrics and plot results."""
    data = helper.load_data()
    if not data:
        print("No valid data to visualize.")
        return

    theta0, theta1, min_mileage, max_mileage, min_price, max_price = helper.load_theta()

    line_x, line_y = prepare_regression_line(theta0, theta1, min_mileage, max_mileage, min_price, max_price)

    mse, r2, actuals, preds = calculate_metrics(data, theta0, theta1, min_mileage, max_mileage, min_price, max_price)

    plot_data_and_line(data, line_x, line_y, mse, r2)


def main():
    visualize_with_line()


if __name__ == "__main__":
    main()