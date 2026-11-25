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
        theta0 = float(data["theta0"])
        theta1 = float(data["theta1"])
    except (TypeError, KeyError, ValueError):
        sys.exit(INVALID_THETAS)
    if not (math.isfinite(theta0) and math.isfinite(theta1)):
        sys.exit(INVALID_THETAS)
    return theta0, theta1



def estimate_price(theta0, theta1, mileage):
    return theta0 + (theta1 * mileage)

