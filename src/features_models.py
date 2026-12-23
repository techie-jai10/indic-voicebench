import argparse
from pathlib import Path
import re

import librosa
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract audio features and fit a baseline WER model.")
    parser.add_argument("--eval-csv", default="results/eval_results.csv", help="Input evaluation CSV")
    parser.add_argument("--out-csv", default="results/features.csv", help="Output feature table CSV")
    args = parser.parse_args()

    eval_path = Path(args.eval_csv)
    if not eval_path.exists():
        raise FileNotFoundError(f"Missing {eval_path}. Run src/02_transcribe_eval.py first.")

    df = pd.read_csv(eval_path)
    rows = []

    for _, row in df.iterrows():
        wav_path = Path(row["wav_path"])
        y, sr = librosa.load(wav_path, sr=16000, mono=True)
        duration = float(librosa.get_duration(y=y, sr=sr))

        rms = librosa.feature.rms(y=y)[0]
        zcr = librosa.feature.zero_crossing_rate(y=y)[0]
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]

        ref = str(row.get("text_norm_clean") or "")
        ref_words = len(ref.split())
        has_code_switch = int(bool(re.search(r"\[[^\]]+\]", ref)))
        noise_persistent = int(bool(row.get("noise_persistent", False)))

        rows.append({
            "wav_path": str(wav_path),
            "wer": float(row["wer"]),
            "cer": float(row["cer"]),
            "duration_s": round(duration, 4),
            "rms_mean": float(np.mean(rms)),
            "rms_std": float(np.std(rms)),
            "zcr_mean": float(np.mean(zcr)),
            "centroid_mean": float(np.mean(centroid)),
            "ref_words": ref_words,
            "has_code_switch": has_code_switch,
            "noise_persistent": noise_persistent,
        })

    feat_df = pd.DataFrame(rows)
    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    feat_df.to_csv(out_path, index=False, encoding="utf-8")

    feature_cols = [
        "duration_s", "rms_mean", "rms_std", "zcr_mean",
        "centroid_mean", "ref_words", "has_code_switch", "noise_persistent",
    ]
    X = feat_df[feature_cols].fillna(0.0)
    y_target = feat_df["wer"].fillna(feat_df["wer"].median())

    model = Ridge(alpha=1.0)
    model.fit(X, y_target)
    preds = model.predict(X)
    mae = mean_absolute_error(y_target, preds)

    print(f"Saved {len(feat_df)} rows -> {out_path}")
    print(f"In-sample Ridge MAE (smoke test only, n={len(feat_df)}): {mae:.4f}")


if __name__ == "__main__":
    main()