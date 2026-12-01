"""
House Price Prediction
=======================
End-to-end pipeline:
  1. Load data
  2. Clean data (missing values, duplicates, outliers)
  3. Exploratory visualization (Matplotlib)
  4. Feature engineering + scaling
  5. Train Linear Regression and Random Forest Regressor
  6. Evaluate with RMSE and R2
  7. Save plots, comparison chart, and metrics report to outputs/

Usage:
    python src/train.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
DATA_PATH = "data/housing.csv"
OUTPUT_DIR = "outputs"
TARGET = "price"
RANDOM_STATE = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)
plt.rcParams["figure.dpi"] = 110
sns_palette = ["#2E5EAA", "#E8743B", "#3A9D75", "#C24C4C"]


def load_data(path):
    df = pd.read_csv(path)
    print(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns.")
    return df


def clean_data(df):
    print("\n--- Cleaning data ---")
    before = len(df)
    df = df.drop_duplicates()
    print(f"Dropped {before - len(df)} duplicate rows.")

    # Report missing values
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if len(missing):
        print("Missing values before imputation:")
        print(missing)

    # Impute numeric missing values with median (robust to outliers)
    num_cols = df.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    # Cap extreme price outliers using IQR method
    q1, q3 = df[TARGET].quantile([0.25, 0.75])
    iqr = q3 - q1
    upper_bound = q3 + 3 * iqr
    outliers = (df[TARGET] > upper_bound).sum()
    df = df[df[TARGET] <= upper_bound]
    print(f"Removed {outliers} extreme price outliers (> {upper_bound:,.0f}).")

    print(f"Final cleaned shape: {df.shape}")
    return df.reset_index(drop=True)


def visualize(df):
    print("\n--- Generating exploratory visualizations ---")

    # 1. Price distribution
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(df[TARGET], bins=40, color=sns_palette[0], edgecolor="white")
    ax.set_title("Distribution of House Prices")
    ax.set_xlabel("Price ($)")
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/01_price_distribution.png")
    plt.close(fig)

    # 2. Price vs sqft
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(df["sqft"], df[TARGET], alpha=0.4, s=14, color=sns_palette[1])
    ax.set_title("Price vs. Square Footage")
    ax.set_xlabel("Square Footage")
    ax.set_ylabel("Price ($)")
    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/02_price_vs_sqft.png")
    plt.close(fig)

    # 3. Price by neighborhood (boxplot)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    order = df.groupby("neighborhood")[TARGET].median().sort_values().index
    data_by_group = [df.loc[df["neighborhood"] == n, TARGET] for n in order]
    ax.boxplot(data_by_group, tick_labels=order, patch_artist=True,
               boxprops=dict(facecolor=sns_palette[2], alpha=0.7))
    ax.set_title("Price Distribution by Neighborhood")
    ax.set_ylabel("Price ($)")
    plt.xticks(rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/03_price_by_neighborhood.png")
    plt.close(fig)

    # 4. Correlation heatmap
    num_df = df.select_dtypes(include=[np.number])
    corr = num_df.corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=90)
    ax.set_yticks(range(len(corr.columns)))
    ax.set_yticklabels(corr.columns)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Correlation")
    ax.set_title("Feature Correlation Heatmap")
    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/04_correlation_heatmap.png")
    plt.close(fig)

    print(f"Saved 4 exploratory plots to {OUTPUT_DIR}/")


def prepare_features(df):
    print("\n--- Feature engineering & scaling ---")
    df = pd.get_dummies(df, columns=["neighborhood"], drop_first=True)

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"Train set: {X_train.shape}, Test set: {X_test.shape}")
    return X_train_scaled, X_test_scaled, y_train, y_test, X.columns, scaler


def evaluate(name, y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"{name:22s} | RMSE: {rmse:>12,.2f} | R2: {r2:.4f}")
    return rmse, r2


def plot_predictions(y_test, preds_dict):
    fig, axes = plt.subplots(1, len(preds_dict), figsize=(6 * len(preds_dict), 5), sharey=True)
    if len(preds_dict) == 1:
        axes = [axes]
    for ax, (name, preds) in zip(axes, preds_dict.items()):
        ax.scatter(y_test, preds, alpha=0.4, s=14, color=sns_palette[0])
        lims = [min(y_test.min(), preds.min()), max(y_test.max(), preds.max())]
        ax.plot(lims, lims, color=sns_palette[3], linestyle="--", linewidth=1.5, label="Perfect prediction")
        ax.set_title(f"{name}: Actual vs. Predicted")
        ax.set_xlabel("Actual Price ($)")
        ax.set_ylabel("Predicted Price ($)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/05_actual_vs_predicted.png")
    plt.close(fig)


def plot_metric_comparison(results):
    models = list(results.keys())
    rmses = [results[m]["rmse"] for m in models]
    r2s = [results[m]["r2"] for m in models]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].bar(models, rmses, color=sns_palette[:len(models)])
    axes[0].set_title("RMSE by Model (lower is better)")
    axes[0].set_ylabel("RMSE ($)")

    axes[1].bar(models, r2s, color=sns_palette[:len(models)])
    axes[1].set_title("R2 Score by Model (higher is better)")
    axes[1].set_ylabel("R2")
    axes[1].set_ylim(0, 1)

    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/06_model_comparison.png")
    plt.close(fig)


def plot_feature_importance(model, feature_names):
    importances = model.feature_importances_
    idx = np.argsort(importances)[::-1][:12]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh([feature_names[i] for i in idx][::-1], importances[idx][::-1], color=sns_palette[2])
    ax.set_title("Random Forest — Top Feature Importances")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/07_feature_importance.png")
    plt.close(fig)


def main():
    df = load_data(DATA_PATH)
    df = clean_data(df)
    visualize(df)

    X_train, X_test, y_train, y_test, feature_names, scaler = prepare_features(df)

    print("\n--- Training models ---")
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_preds = lr.predict(X_test)

    rf = RandomForestRegressor(n_estimators=300, max_depth=None, random_state=RANDOM_STATE, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_preds = rf.predict(X_test)

    print("\n--- Evaluation (test set) ---")
    results = {}
    for name, preds in [("Linear Regression", lr_preds), ("Random Forest", rf_preds)]:
        rmse, r2 = evaluate(name, y_test, preds)
        results[name] = {"rmse": rmse, "r2": r2}

    plot_predictions(y_test, {"Linear Regression": lr_preds, "Random Forest": rf_preds})
    plot_metric_comparison(results)
    plot_feature_importance(rf, feature_names)

    # Save a text report
    report_path = f"{OUTPUT_DIR}/metrics_report.txt"
    with open(report_path, "w") as f:
        f.write("House Price Prediction — Model Evaluation Report\n")
        f.write("=" * 50 + "\n\n")
        for name, m in results.items():
            f.write(f"{name}\n")
            f.write(f"  RMSE: {m['rmse']:,.2f}\n")
            f.write(f"  R2 Score: {m['r2']:.4f}\n\n")
        best = min(results, key=lambda k: results[k]["rmse"])
        f.write(f"Best model by RMSE: {best}\n")

    print(f"\nSaved metrics report to {report_path}")
    print("All plots saved to outputs/. Done.")


if __name__ == "__main__":
    main()
