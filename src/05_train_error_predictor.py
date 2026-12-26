import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ACOUSTIC_FEATURES = [
    "duration_s",
    "rms_mean",
    "rms_std",
    "zcr_mean",
    "centroid_mean",
]

METADATA_FEATURES = [
    "has_code_switch",
    "has_noise_markup",
    "has_inline_tags",
    "noise_persistent",
    "noise_intermittent",
    "is_noisy",
]

TEXT_PROXY_FEATURES = [
    "ref_words_clean",
    "speaking_rate_wps",
]


def build_models() -> dict:
    return {
        "dummy_mean": DummyRegressor(strategy="mean"),
        "dummy_median": DummyRegressor(strategy="median"),
        "ridge": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=10.0))]),
        "huber": Pipeline([("scaler", StandardScaler()), ("model", HuberRegressor(alpha=1.0, max_iter=1000))]),
        "gbr_mae": GradientBoostingRegressor(
            loss="absolute_error",
            n_estimators=60,
            learning_rate=0.05,
            max_depth=2,
            min_samples_leaf=5,
            random_state=42,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Robust cross-validated ASR error prediction.")
    parser.add_argument("--features-csv", default="results/features.csv", help="Input features CSV")
    parser.add_argument(
        "--target",
        default="wer_cap1",
        choices=["wer_cap1", "cer_cap1", "wer_clean", "cer_clean"],
        help="Target error metric to predict",
    )
    parser.add_argument("--lang-filter", default=None, help="Optional single language (e.g. hindi)")
    parser.add_argument(
        "--drop-text-proxies",
        action="store_true",
        help="Exclude ref_words_clean and speaking_rate_wps to test acoustic+metadata only",
    )
    parser.add_argument("--n-splits", type=int, default=5, help="Max CV folds")
    parser.add_argument("--out-metrics", default="results/model_metrics.csv", help="Output CV metrics CSV")
    parser.add_argument("--out-importance", default="results/feature_importances.csv", help="Output feature importance CSV")
    parser.add_argument("--out-preds", default="results/cv_predictions.csv", help="Output OOF predictions CSV")
    args = parser.parse_args()

    feat_path = Path(args.features_csv)
    if not feat_path.exists():
        raise FileNotFoundError(f"Missing {feat_path}. Run src/04_compute_metrics_features.py first.")

    df = pd.read_csv(feat_path)
    if args.lang_filter:
        df = df[df["language"].astype(str).str.lower() == args.lang_filter.strip().lower()].copy()
    df = df.dropna(subset=[args.target]).reset_index(drop=True)

    if len(df) < 6:
        raise ValueError(f"Need at least 6 valid rows for CV, found {len(df)}.")

    candidates = list(ACOUSTIC_FEATURES) + list(METADATA_FEATURES)
    if not args.drop_text_proxies:
        candidates += list(TEXT_PROXY_FEATURES)

    feature_cols = [c for c in candidates if c in df.columns]
    X = df[feature_cols].fillna(0.0).astype(float).copy()

    if "language" in df.columns and df["language"].nunique(dropna=True) > 1:
        lang_dummies = pd.get_dummies(
            df["language"].fillna("unknown").astype(str),
            prefix="lang",
            drop_first=True,
            dtype=float,
        )
        X = pd.concat([X, lang_dummies], axis=1)

    zero_var = [c for c in X.columns if X[c].nunique(dropna=False) <= 1]
    if zero_var:
        print(f"Dropped zero-variance features: {zero_var}")
        X = X.drop(columns=zero_var)

    kept_cols, dropped_dupes = [], []
    for col in X.columns:
        if any(X[col].equals(X[k]) for k in kept_cols):
            dropped_dupes.append(col)
        else:
            kept_cols.append(col)
    if dropped_dupes:
        print(f"Dropped exact duplicate features: {dropped_dupes}")
        X = X[kept_cols]

    if X.shape[1] == 0:
        raise ValueError("All candidate features were dropped.")

    y = df[args.target].astype(float).to_numpy()
    n_speakers = df["speaker_id"].fillna("unknown").nunique() if "speaker_id" in df.columns else 0
    n_splits = min(args.n_splits, len(df))

    if (
        "speaker_id" in df.columns
        and df["speaker_id"].fillna("unknown").duplicated().any()
        and n_speakers >= 2
    ):
        groups = df["speaker_id"].fillna("unknown").astype(str)
        n_splits = min(n_splits, n_speakers)
        splitter = GroupKFold(n_splits=n_splits)
        split_iter = list(splitter.split(X, y, groups=groups))
        cv_name = f"GroupKFold(speaker_id, k={n_splits})"
    else:
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        split_iter = list(splitter.split(X, y))
        cv_name = f"KFold(k={n_splits}, shuffle=True)"

    lang_label = args.lang_filter or "all"
    print(
        f"Target: {args.target} | lang={lang_label} | n={len(df)} | "
        f"speakers={n_speakers} | active_features={X.shape[1]} | CV={cv_name}"
    )
    print(f"Target summary: mean={y.mean():.4f}, median={np.median(y):.4f}, std={y.std():.4f}, min={y.min():.4f}, max={y.max():.4f}")

    if n_speakers < 15:
        print(f"NOTE: Only {n_speakers} unique speakers; expect high variance across speaker-grouped folds.")

    print("\nFold balance:")
    for fold_idx, (_, val_idx) in enumerate(split_iter, start=1):
        lang_counts = df.iloc[val_idx]["language"].value_counts().to_dict() if "language" in df.columns else {}
        print(f"  Fold {fold_idx}: n_val={len(val_idx)} | y_mean={y[val_idx].mean():.4f} | langs={lang_counts}")

    oof_preds = {}
    metrics_rows = []

    for model_name in build_models().keys():
        preds = np.zeros(len(df), dtype=float)
        fold_maes = []

        for train_idx, val_idx in split_iter:
            model = build_models()[model_name]
            model.fit(X.iloc[train_idx], y[train_idx])
            val_pred = model.predict(X.iloc[val_idx])
            preds[val_idx] = val_pred
            fold_maes.append(mean_absolute_error(y[val_idx], val_pred))

        oof_preds[model_name] = preds
        mae = float(mean_absolute_error(y, preds))
        rmse = float(np.sqrt(mean_squared_error(y, preds)))
        r2 = float(r2_score(y, preds)) if np.var(y) > 0 else np.nan

        metrics_rows.append(
            {
                "model": model_name,
                "target": args.target,
                "lang_filter": lang_label,
                "drop_text_proxies": args.drop_text_proxies,
                "n": len(df),
                "cv": cv_name,
                "oof_mae": round(mae, 4),
                "fold_mae_std": round(float(np.std(fold_maes)), 4),
                "oof_rmse": round(rmse, 4),
                "oof_r2": round(r2, 4) if pd.notna(r2) else np.nan,
            }
        )

    metrics_df = pd.DataFrame(metrics_rows)
    out_metrics = Path(args.out_metrics)
    out_metrics.parent.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(out_metrics, index=False, encoding="utf-8")

    # Full-data fit strictly for post-CV feature importance inspection
    full_models = build_models()
    ridge_pipe = full_models["ridge"]
    huber_pipe = full_models["huber"]
    gbr_model = full_models["gbr_mae"]
    ridge_pipe.fit(X, y)
    huber_pipe.fit(X, y)
    gbr_model.fit(X, y)

    imp_df = pd.DataFrame(
        {
            "feature": X.columns,
            "ridge_std_coef": np.round(ridge_pipe.named_steps["model"].coef_, 4),
            "huber_std_coef": np.round(huber_pipe.named_steps["model"].coef_, 4),
            "gbr_importance": np.round(gbr_model.feature_importances_, 4),
        }
    ).sort_values("gbr_importance", ascending=False)
    out_imp = Path(args.out_importance)
    imp_df.to_csv(out_imp, index=False, encoding="utf-8")

    preds_df = pd.DataFrame(
        {
            "utt_id": df["utt_id"] if "utt_id" in df.columns else np.arange(len(df)),
            "language": df["language"] if "language" in df.columns else "unknown",
            "condition": df["condition"] if "condition" in df.columns else "unknown",
            "y_true": y,
            "pred_dummy_mean": np.round(oof_preds["dummy_mean"], 4),
            "pred_dummy_median": np.round(oof_preds["dummy_median"], 4),
            "pred_ridge": np.round(oof_preds["ridge"], 4),
            "pred_huber": np.round(oof_preds["huber"], 4),
            "pred_gbr_mae": np.round(oof_preds["gbr_mae"], 4),
        }
    )
    preds_df["abs_err_gbr"] = np.round(np.abs(preds_df["y_true"] - preds_df["pred_gbr_mae"]), 4)
    out_preds = Path(args.out_preds)
    preds_df.to_csv(out_preds, index=False, encoding="utf-8")

    print("\nOut-of-fold CV metrics:")
    print(metrics_df.to_string(index=False))
    print("\nFeature importances (full-dataset fit for diagnostics):")
    print(imp_df.to_string(index=False))
    print(f"\nSaved -> {out_metrics}, {out_imp}, {out_preds}")


if __name__ == "__main__":
    main()