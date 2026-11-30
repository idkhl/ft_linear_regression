# ft_linear_regression

A univariate linear regression model implemented from scratch in Python (42 School project) to predict car prices based on mileage using gradient descent — with feature standardization, evaluation metrics, static plotting, and a live convergence animation.

## Overview

The project consists of two core programs and three bonus visualization/evaluation scripts:

- **`train.py`** — Loads `data.csv`, standardizes mileage values (z-score normalization), runs batch gradient descent with simultaneous parameter updates, converts $(\theta_0, \theta_1)$ back to the original scale, and saves the learned weights to `thetas.json`.
- **`predict.py`** — Loads `thetas.json` (defaulting to $\theta_0 = 0, \theta_1 = 0$ before training) and interactively estimates the price for a given mileage:
  $$\hat{y} = \theta_0 + \theta_1 \cdot \text{mileage}$$
- **`precision.py`** — Evaluates the trained model on `data.csv` using **MAE**, **RMSE**, and **$R^2$** (coefficient of determination).
- **`plot.py`** — Displays a scatter plot of the dataset overlaid with the learned regression line.
- **`animate.py`** — Renders a dual-panel real-time animation showing both the regression line fitting the data and the Mean Squared Error cost function $J(\theta_0, \theta_1)$ converging across iterations.

## Requirements

- Python 3.8+ (core `train.py`, `predict.py`, and `precision.py` use the Python standard library only)
- `matplotlib` *(optional, required only for `plot.py` and `animate.py`)*:

```bash
pip install matplotlib
```

## Usage

### 1. Train the model

```bash
python3 train.py
```

Reads `data.csv`, runs 1,000 iterations of gradient descent ($\alpha = 0.1$) on standardized inputs, and writes `thetas.json`.

### 2. Predict a car price

```bash
python3 predict.py
```

Prompts for a mileage (in km) and outputs the estimated price in euros.

### 3. Evaluate model accuracy

```bash
python3 precision.py
```

Prints **MAE**, **RMSE**, and **$R^2$** for the current weights in `thetas.json`.

### 4. Visualize the regression & gradient descent

```bash
# Static scatter plot + regression line
python3 plot.py

# Live gradient descent & cost convergence animation
python3 animate.py
```

## Project Structure

```text
ft_linear_regression/
├── train.py        # Gradient descent training with z-score standardization
├── predict.py      # Interactive price estimation CLI
├── precision.py    # Model evaluation metrics (MAE, RMSE, R²)
├── plot.py         # Static dataset & regression line plot
├── animate.py      # Live gradient descent & cost curve animation
└── data.csv        # Training dataset (mileage vs. price)
```
