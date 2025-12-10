# src/plot_results.py

import pandas as pd
import joblib
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

from train_baseline import load_splits   # 재사용

PROC_DIR = Path("data") / "processed"
PLOT_DIR = Path("plots")
PLOT_DIR.mkdir(exist_ok=True, parents=True)


def plot_scatter(y_true, y_pred, filename: str, title: str):
    plt.figure()
    plt.scatter(y_true, y_pred, s=5, alpha=0.5)
    plt.xlabel("True AC Power")
    plt.ylabel("Predicted AC Power")
    plt.title(title)
    plt.grid(True)
    plt.savefig(PLOT_DIR / filename, bbox_inches="tight")
    plt.close()


def main():
    (X_train, y_train), (X_val, y_val), (X_test, y_test), feature_cols = load_splits()

    # RF
    rf = joblib.load(Path("models") / "rf_baseline.joblib")
    y_test_pred_rf = rf.predict(X_test)
    plot_scatter(
        y_test,
        y_test_pred_rf,
        filename="rf_test_scatter.png",
        title="Random Forest: True vs Predicted (Test)",
    )

    # 간단히 몇 시간 subset 시계열도 그릴 수 있음
    n_plot = 200
    plt.figure()
    plt.plot(y_test[:n_plot], label="True")
    plt.plot(y_test_pred_rf[:n_plot], label="RF Pred")
    plt.xlabel("Time index")
    plt.ylabel("AC Power")
    plt.title("Random Forest: First 200 Test Samples")
    plt.legend()
    plt.grid(True)
    plt.savefig(PLOT_DIR / "rf_timeseries.png", bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
