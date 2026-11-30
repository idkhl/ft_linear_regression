import math

from predict import estimate_price, load_thetas
from train import DATA_FILE, load_dataset, mean


def main():
    mileages, prices = load_dataset(DATA_FILE)
    theta0, theta1 = load_thetas()
    m = len(prices)
    errors = [estimate_price(theta0, theta1, mileages[i]) - prices[i] for i in range(m)]
    squared_errors = sum(e * e for e in errors)

    mae = sum(abs(e) for e in errors) / m
    rmse = math.sqrt(squared_errors / m)
    print(f"MAE  : {mae:.0f} € (en moyenne, le modèle se trompe de cette somme)")
    print(f"RMSE : {rmse:.0f} € (pareil, mais les grosses erreurs comptent plus)")

    average_price = mean(prices)
    total = sum((p - average_price) * (p - average_price) for p in prices)
    if total == 0:
        print("R²   : non défini (tous les prix sont identiques)")
    else:
        r2 = 1 - squared_errors / total
        print(f"R²   : {r2:.3f} (1 = parfait, 0 = pas mieux que toujours prédire le prix moyen)")

    if theta0 == 0 and theta1 == 0:
        print("Attention : modèle non entraîné, lancez train.py")


if __name__ == "__main__":
    main()
