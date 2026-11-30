import sys

from predict import estimate_price, load_thetas
from train import DATA_FILE, load_dataset

try:
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit("Erreur : matplotlib n'est pas installé, lancez : pip install --user matplotlib")

BG_DARK = "#121218"
AX_DARK = "#181822"
GRID_COLOR = "#2A2A3C"
TEXT_COLOR = "#E4E4F0"
CYAN = "#00E5FF"
MAGENTA = "#FF2E93"


def main():
    mileages, prices = load_dataset(DATA_FILE)
    theta0, theta1 = load_thetas()

    fig, ax = plt.subplots(figsize=(9, 5.5), facecolor=BG_DARK)
    ax.set_facecolor(AX_DARK)

    ax.scatter(mileages, prices, color=CYAN, s=55, edgecolors=BG_DARK, linewidths=0.8, label="données", zorder=4)

    if theta0 == 0 and theta1 == 0:
        print("Modèle non entraîné : lancez train.py pour voir la droite")
    else:
        line_x = [min(mileages), max(mileages)]
        line_y = [estimate_price(theta0, theta1, x) for x in line_x]
        label = f"régression (prix = {theta0:.0f} {theta1:+.4f} · km)"
        ax.plot(line_x, line_y, color=MAGENTA, linewidth=2.5, label=label, zorder=5)

    ax.set_title("Prix d'une voiture selon son kilométrage", color="#FFFFFF", fontsize=14, fontweight="bold", pad=14)
    ax.set_xlabel("Kilométrage (km)", color=TEXT_COLOR, fontsize=11, labelpad=8)
    ax.set_ylabel("Prix (€)", color=TEXT_COLOR, fontsize=11, labelpad=8)
    ax.tick_params(colors="#B8B8CC")
    ax.grid(color=GRID_COLOR, linestyle="--", linewidth=0.8, alpha=0.7, zorder=0)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#44445C")
    ax.spines["bottom"].set_color("#44445C")

    legend = ax.legend(facecolor=BG_DARK, edgecolor="#3A3A52", labelcolor=TEXT_COLOR, frameon=True)
    legend.get_frame().set_alpha(0.9)

    fig.tight_layout()
    try:
        plt.show()
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
