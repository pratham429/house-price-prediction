# House Price Prediction

A regression project that estimates house prices from property features and
location data, using **Python, NumPy, Pandas, Scikit-Learn, and Matplotlib**.

## What it does

- **Data cleaning** — drops duplicates, imputes missing values (median),
  caps extreme price outliers with the IQR method.
- **Visualization** — price distribution, price vs. square footage, price by
  neighborhood, and a full feature correlation heatmap.
- **Feature engineering & scaling** — one-hot encodes `neighborhood`,
  standardizes numeric features with `StandardScaler`.
- **Modeling** — trains both a `LinearRegression` and a
  `RandomForestRegressor`.
- **Evaluation** — compares both models on held-out test data using
  **RMSE** and **R²**, plus an actual-vs-predicted plot and a feature
  importance chart for the Random Forest.

## Project structure

```
house_price_prediction/
├── data/
│   ├── generate_data.py   # creates a synthetic sample dataset
│   └── housing.csv        # the dataset used by the pipeline
├── src/
│   └── train.py           # full pipeline: clean -> visualize -> train -> evaluate
├── outputs/                # generated plots + metrics_report.txt
└── README.md
```

## Using your own data

The pipeline currently runs on a synthetic dataset (`data/generate_data.py`)
since no real dataset was provided. To use your own data:

1. Replace `data/housing.csv` with your real dataset.
2. Make sure it has a `price` column (the target) and update the
   `TARGET`/column names at the top of `src/train.py` if your column names
   differ.
3. Run `python src/train.py` — everything else (cleaning, scaling, training,
   evaluation, plots) works automatically as long as columns are numeric or
   easily one-hot-encodable (like `neighborhood`).

## Setup

```bash
pip install numpy pandas scikit-learn matplotlib
```

## Run

```bash
# (optional) regenerate the synthetic dataset
python data/generate_data.py

# run the full pipeline
python src/train.py
```

## Sample results (synthetic dataset)

| Model              | RMSE ($)    | R² Score |
|--------------------|-------------|----------|
| Linear Regression  | ~34,000     | ~0.94    |
| Random Forest       | ~46,000     | ~0.89    |

*(Linear Regression outperforms Random Forest here because the synthetic
price-generating function is largely linear/additive by design — a good
teaching example of how tree ensembles aren't always the better choice.
With real, noisier, non-linear data, Random Forest typically wins. Try it
with your own dataset and compare!)*

## Outputs

Running `train.py` populates `outputs/` with:

- `01_price_distribution.png`
- `02_price_vs_sqft.png`
- `03_price_by_neighborhood.png`
- `04_correlation_heatmap.png`
- `05_actual_vs_predicted.png`
- `06_model_comparison.png`
- `07_feature_importance.png`
- `metrics_report.txt`
