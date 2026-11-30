import math
import sys

from predict import estimate_price
from train import DATA_FILE, LEARNING_RATE, load_dataset, mean, standard_deviation

try:
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
except ImportError:
    sys.exit("Erreur : matplotlib n'est pas installé, lancez : pip install --user matplotlib")

from plot import AX_DARK, BG_DARK, CYAN, GRID_COLOR, MAGENTA, TEXT_COLOR

ANIMATION_ITERATIONS = 80


def compute_cost(mileages, prices, theta0, theta1):
    m = len(mileages)
    total = 0.0
    for i in range(m):
        error = estimate_price(theta0, theta1, mileages[i]) - prices[i]
        total += error * error
    return total / (2 * m)


def record_training(mileages, prices, learning_rate, iterations):
    mu = mean(mileages)
    sigma = standard_deviation(mileages)
    if sigma == 0:
        sys.exit("Erreur : tous les kilométrages sont identiques, impossible de trouver une pente")
    scaled = [(km - mu) / sigma for km in mileages]

    m = len(scaled)
    a = 0.0
    b = 0.0
    history = [(0.0, 0.0, compute_cost(mileages, prices, 0.0, 0.0))]

    for _ in range(iterations):
        sum0 = 0.0
        sum1 = 0.0
        for i in range(m):
            error = estimate_price(a, b, scaled[i]) - prices[i]
            sum0 += error
            sum1 += error * scaled[i]
        tmp_theta0 = learning_rate * sum0 / m
        tmp_theta1 = learning_rate * sum1 / m
        a = a - tmp_theta0
        b = b - tmp_theta1
        if not (math.isfinite(a) and math.isfinite(b)):
            sys.exit("Erreur : les valeurs explosent, le learning rate est trop grand")
        theta1 = b / sigma
        theta0 = a - b * mu / sigma
        if not (math.isfinite(theta0) and math.isfinite(theta1)):
            sys.exit("Erreur : les valeurs explosent après conversion")
        cost = compute_cost(mileages, prices, theta0, theta1)
        history.append((theta0, theta1, cost))

    return history


def style_axes(ax, title, xlabel, ylabel):
    ax.set_facecolor(AX_DARK)
    ax.set_title(title, color="#FFFFFF", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel, color=TEXT_COLOR, fontsize=10, labelpad=8)
    ax.set_ylabel(ylabel, color=TEXT_COLOR, fontsize=10, labelpad=8)
    ax.tick_params(colors="#B8B8CC")
    ax.grid(color=GRID_COLOR, linestyle="--", linewidth=0.8, alpha=0.7, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#44445C")
    ax.spines["bottom"].set_color("#44445C")


def main():
    mileages, prices = load_dataset(DATA_FILE)
    history = record_training(mileages, prices, LEARNING_RATE, ANIMATION_ITERATIONS)

    fig, (ax_reg, ax_cost) = plt.subplots(1, 2, figsize=(13, 5.5), facecolor=BG_DARK)

    # Panneau gauche : nuage de points + droite animée
    ax_reg.scatter(mileages, prices, color=CYAN, s=55, edgecolors=BG_DARK, linewidths=0.8, label="données", zorder=4)
    line_x = [min(mileages), max(mileages)]
    (reg_line,) = ax_reg.plot(line_x, [0.0, 0.0], color=MAGENTA, linewidth=2.5, label="régression", zorder=5)
    ax_reg.set_ylim(-500, max(prices) * 1.15)
    style_axes(ax_reg, "Descente de gradient en direct", "Kilométrage (km)", "Prix (€)")
    info_text = ax_reg.text(
        0.04, 0.06, "", transform=ax_reg.transAxes, color=TEXT_COLOR, fontsize=9.5,
        bbox={"facecolor": BG_DARK, "edgecolor": "#3A3A52", "alpha": 0.9},
    )
    legend = ax_reg.legend(facecolor=BG_DARK, edgecolor="#3A3A52", labelcolor=TEXT_COLOR, frameon=True, loc="upper right")
    legend.get_frame().set_alpha(0.9)

    # Panneau droit : évolution de la fonction de coût J
    costs = [entry[2] for entry in history]
    (cost_line,) = ax_cost.plot([], [], color=MAGENTA, linewidth=2.5, zorder=4)
    (cost_dot,) = ax_cost.plot([], [], marker="o", color=CYAN, markersize=7, zorder=5)
    ax_cost.set_xlim(0, ANIMATION_ITERATIONS)
    ax_cost.set_ylim(0, costs[0] * 1.08)
    style_axes(ax_cost, "Convergence de la fonction de coût J", "Itération", "Coût J")

    def update(frame):
        theta0, theta1, cost = history[frame]
        reg_line.set_ydata([estimate_price(theta0, theta1, x) for x in line_x])
        info_text.set_text(f"Itération : {frame}/{ANIMATION_ITERATIONS}\nθ0 = {theta0:.2f} | θ1 = {theta1:.6f}\nJ = {cost:,.0f}")
        xs = list(range(frame + 1))
        cost_line.set_data(xs, costs[:frame + 1])
        cost_dot.set_data([frame], [cost])
        return reg_line, info_text, cost_line, cost_dot

    _anim = FuncAnimation(fig, update, frames=len(history), interval=50, blit=False, repeat=False)
    fig.tight_layout()
    try:
        plt.show()
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
