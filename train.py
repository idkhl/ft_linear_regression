import csv
import json
import math
import os
import sys

from predict import HERE, THETAS_FILE, estimate_price

DATA_FILE = os.path.join(HERE, "data.csv")
LEARNING_RATE = 0.1
ITERATIONS = 1000


def load_dataset(path):
    mileages = []
    prices = []
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for line_number, row in enumerate(reader, start=2):
                try:
                    mileage = float(row["km"])
                    price = float(row["price"])
                except (KeyError, TypeError, ValueError):
                    sys.exit(f"Erreur : {path}, ligne {line_number} : il faut deux nombres, km et price")
                if not (math.isfinite(mileage) and math.isfinite(price)):
                    sys.exit(f"Erreur : {path}, ligne {line_number} : il faut deux nombres, km et price")
                mileages.append(mileage)
                prices.append(price)
    except OSError as error:
        sys.exit(f"Erreur : impossible de lire {path} ({error.strerror})")
    except (UnicodeDecodeError, csv.Error):
        sys.exit(f"Erreur : {path} n'est pas un fichier csv valide")
    if len(mileages) < 2:
        sys.exit(f"Erreur : {path} doit contenir au moins 2 voitures")
    return mileages, prices


def gradient_descent(mileages, prices, learning_rate, iterations):
    m = len(mileages)
    theta0 = 0.0
    theta1 = 0.0
    for _ in range(iterations):
        sum0 = 0.0
        sum1 = 0.0
        for i in range(m):
            error = estimate_price(theta0, theta1, mileages[i]) - prices[i]
            sum0 += error
            sum1 += error * mileages[i]
        tmp_theta0 = learning_rate * sum0 / m
        tmp_theta1 = learning_rate * sum1 / m
        theta0 = theta0 - tmp_theta0
        theta1 = theta1 - tmp_theta1
        if not (math.isfinite(theta0) and math.isfinite(theta1)):
            sys.exit("Erreur : les valeurs explosent, le learning rate est trop grand (rien n'a été sauvegardé)")
    return theta0, theta1


def mean(values):
    return sum(values) / len(values)


def standard_deviation(values):
    mu = mean(values)
    return math.sqrt(sum((v - mu) * (v - mu) for v in values) / len(values))


def train(mileages, prices, learning_rate, iterations):
    mu = mean(mileages)
    sigma = standard_deviation(mileages)
    if sigma == 0:
        sys.exit("Erreur : tous les kilométrages sont identiques, impossible de trouver une pente")
    scaled = [(km - mu) / sigma for km in mileages]
    a, b = gradient_descent(scaled, prices, learning_rate, iterations)
    theta1 = b / sigma
    theta0 = a - b * mu / sigma
    if not (math.isfinite(theta0) and math.isfinite(theta1)):
        sys.exit("Erreur : les valeurs explosent après conversion (rien n'a été sauvegardé)")
    return theta0, theta1


def save_thetas(theta0, theta1):
    try:
        with open(THETAS_FILE, "w") as f:
            json.dump({"theta0": theta0, "theta1": theta1}, f)
    except OSError as error:
        sys.exit(f"Erreur : impossible d'écrire {THETAS_FILE} ({error.strerror})")


def main():
    try:
        mileages, prices = load_dataset(DATA_FILE)
        theta0, theta1 = train(mileages, prices, LEARNING_RATE, ITERATIONS)
        save_thetas(theta0, theta1)
    except KeyboardInterrupt:
        sys.exit("\nEntraînement interrompu, rien n'a été sauvegardé")
    print(f"Entraînement terminé : theta0 = {theta0:.2f}, theta1 = {theta1:.6f} ({ITERATIONS} itérations)")


if __name__ == "__main__":
    main()
