import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
THETAS_FILE = os.path.join(HERE, "thetas.json")
INVALID_THETAS = "Erreur : thetas.json est invalide, relancez train.py"


def load_thetas():
    try:
        with open(THETAS_FILE) as f:
            data = json.load(f)
    except FileNotFoundError:
        return 0.0, 0.0
    except (OSError, ValueError):
        sys.exit(INVALID_THETAS)
    try:
        raw0 = data["theta0"]
        raw1 = data["theta1"]
        if isinstance(raw0, bool) or isinstance(raw1, bool):
            sys.exit(INVALID_THETAS)
        theta0 = float(raw0)
        theta1 = float(raw1)
    except (TypeError, KeyError, ValueError):
        sys.exit(INVALID_THETAS)
    if not (math.isfinite(theta0) and math.isfinite(theta1)):
        sys.exit(INVALID_THETAS)
    return theta0, theta1


def estimate_price(theta0, theta1, mileage):
    return theta0 + (theta1 * mileage)


def ask_mileage():
    while True:
        text = input("Entrez un kilométrage : ")
        try:
            mileage = float(text)
        except ValueError:
            print("Erreur : entrez un nombre, par exemple 50000")
            continue
        if not math.isfinite(mileage) or mileage < 0:
            print("Erreur : le kilométrage doit être un nombre positif")
            continue
        return mileage


def main():
    theta0, theta1 = load_thetas()
    try:
        mileage = ask_mileage()
    except (EOFError, KeyboardInterrupt):
        print("\nAu revoir")
        return
    price = estimate_price(theta0, theta1, mileage)
    print(f"Prix estimé pour {mileage:g} km : {price:.2f} €")
    if price < 0:
        print("Attention : ce kilométrage est trop loin des données, l'estimation n'a pas de sens")


if __name__ == "__main__":
    main()

