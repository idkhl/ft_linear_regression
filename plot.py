import sys

from predict import estimate_price, load_thetas
from train import DATA_FILE, load_dataset

try:
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit("Erreur : matplotlib n'est pas installé, lancez : pip install --user matplotlib")


def main():
    mileages, prices = load_dataset(DATA_FILE)
    theta0, theta1 = load_thetas()

    plt.scatter(mileages, prices, label="données")
    if theta0 == 0 and theta1 == 0:
        print("Modèle non entraîné : lancez train.py pour voir la droite")
    else:
        line_x = [min(mileages), max(mileages)]
        line_y = [estimate_price(theta0, theta1, x) for x in line_x]
        plt.plot(line_x, line_y, color="red", label="régression")

    plt.title("Prix d'une voiture selon son kilométrage")
    plt.xlabel("Kilométrage (km)")
    plt.ylabel("Prix (€)")
    plt.legend()
    try:
        plt.show()
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
