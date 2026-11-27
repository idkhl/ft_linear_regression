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
