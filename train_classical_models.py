"""Train and save the 5 classical/tree sklearn pipelines required by train_load_best_models_with_markdown.ipynb."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from eeg_bis.common import ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train & save the 5 joblib models in results/models/")
    parser.add_argument("--features", type=str, default="data/processed/features.csv")
    parser.add_argument("--out-dir", type=str, default="results/models")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    features_path = Path(args.features)
    if not features_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {features_path.resolve()}. Hãy chạy build_features.py trước."
        )

    out_dir = ensure_dir(args.out_dir)
    df = pd.read_csv(features_path)
    df["BIS"] = pd.to_numeric(df["BIS"], errors="coerce")
    df = df[df["BIS"].between(0, 100)].copy()
    if "SQI_mean" in df.columns:
        df["SQI_mean"] = pd.to_numeric(df["SQI_mean"], errors="coerce")
        df = df[df["SQI_mean"] >= 50].copy()

    dup_cols = [c for c in ("case_id", "start_sec", "end_sec", "label_sec") if c in df.columns]
    if dup_cols:
        df = df.drop_duplicates(subset=dup_cols)

    meta_cols = {"case_id", "start_sec", "end_sec", "label_sec", "BIS", "SQI_mean"}
    feat_cols = [c for c in df.columns if c not in meta_cols]

    X = df[feat_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    y = df["BIS"].astype(np.float64)
    groups = df["case_id"]

    # Loại bỏ cột toàn NaN hoặc hằng số (giống hệt notebook train_load_best_models)
    drop_cols = [c for c in X.columns if X[c].isna().all() or X[c].nunique(dropna=True) <= 1]
    if drop_cols:
        print("Removing constant/empty features:", drop_cols)
        X = X.drop(columns=drop_cols)

    splitter = GroupShuffleSplit(n_splits=1, test_size=args.test_size, random_state=args.seed)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    X_train, y_train = X.iloc[train_idx].copy(), y.iloc[train_idx].copy()
    X_test, y_test = X.iloc[test_idx].copy(), y.iloc[test_idx].copy()

    print(
        f"Patient-wise split: train={len(X_train)} rows ({groups.iloc[train_idx].nunique()} cases) | "
        f"test={len(X_test)} rows ({groups.iloc[test_idx].nunique()} cases) | features={X.shape[1]}"
    )

    models = {
        "ridge.joblib": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=10.0)),
            ]
        ),
        "svr.joblib": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", SVR(C=10.0, epsilon=1.0, kernel="rbf")),
            ]
        ),
        "random_forest.joblib": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=200,
                        max_depth=18,
                        min_samples_leaf=3,
                        n_jobs=-1,
                        random_state=args.seed,
                    ),
                ),
            ]
        ),
        "extra_trees.joblib": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    ExtraTreesRegressor(
                        n_estimators=200,
                        max_depth=22,
                        min_samples_leaf=2,
                        n_jobs=-1,
                        random_state=args.seed,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting.joblib": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_iter=300,
                        learning_rate=0.05,
                        max_leaf_nodes=31,
                        min_samples_leaf=20,
                        l2_regularization=1.0,
                        random_state=args.seed,
                    ),
                ),
            ]
        ),
    }

    print(f"\n{'Model':32s} | {'Test MAE':>8s} | {'Test RMSE':>9s} | {'Test R2':>8s} | {'Time':>6s}")
    print("-" * 76)
    for fname, pipe in models.items():
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        mae = mean_absolute_error(y_test, pred)
        rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
        r2 = r2_score(y_test, pred)
        dt = time.perf_counter() - t0
        save_path = out_dir / fname
        joblib.dump(pipe, save_path)
        print(f"{fname:32s} | {mae:8.3f} | {rmse:9.3f} | {r2:8.3f} | {dt:5.1f}s")

    print(f"\nĐã lưu đủ 5 model tại: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
