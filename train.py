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
