import argparse
import re
from pathlib import Path

import jiwer
import librosa
import numpy as np
import pandas as pd


BRACKET_TAG_RE = re.compile(r"\[([^\]]+)\]")
NON_SPEECH_TAG_RE = re.compile(
    r"(?i)(?:-start$|-end$|\b(?:noise|horn|uhh+|umm+|um+|ah+|eh+|cough|laugh|laughter|"
    r"applause|music|babble|silence|gasp|sigh|sneeze|ringing|siren|click|bell|static|"
    r"inaudible|unintelligible|overlap|overlapping|crosstalk)\b)"
)
STRAY_SCRIPT_RE = re.compile(r"[\u0D00-\u0D7F\u4E00-\u9FFF]")
SCRIPT_PATTERNS = {
    "devanagari": re.compile(r"[\u0900-\u097F]"),
    "telugu": re.compile(r"[\u0C00-\u0C7F]"),
    "arabic_urdu": re.compile(r"[\u0600-\u06FF]"),
    "latin": re.compile(r"[A-Za-z]"),
}
EXPECTED_SCRIPT = {"hindi": "devanagari", "telugu": "telugu"}


def safe_str(val) -> str:
    return str(val).strip() if pd.notna(val) else ""


def safe_int_bool(val) -> int:
    return int(bool(val)) if pd.notna(val) else 0


def clean_spoken(text: str) -> str:
    s = text.replace("\u200d", "").replace("\u200c", "")
    s = BRACKET_TAG_RE.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def clean_hyp(text: str) -> str:
    return text.replace("\u200d", "").replace("\u200c", "").strip()


def classify_bracket_tags(raw_ref: str) -> tuple[int, int]:
    """Return (has_noise_markup, has_code_switch) excluding single-char tags like [P]."""
    has_noise_markup = 0
    has_code_switch = 0
    for match in BRACKET_TAG_RE.findall(raw_ref):
        inner = match.strip()
        if NON_SPEECH_TAG_RE.search(inner):
            has_noise_markup = 1
        elif len(inner) > 1:
            has_code_switch = 1
    return has_noise_markup, has_code_switch


def detect_dominant_script(text: str) -> str:
    counts = {name: len(pat.findall(text)) for name, pat in SCRIPT_PATTERNS.items()}
    best_script, best_count = max(counts.items(), key=lambda kv: kv[1])
    return best_script if best_count > 0 else "other"


def classify_failure(
    is_empty: int,
    has_bad_utf8: int,
    has_stray_script: int,
    script_match: int,
    wer_clean: float,
) -> str:
    if is_empty:
        return "empty"
    if has_bad_utf8 or has_stray_script:
        return "byte_or_script_corruption"
    if not script_match:
        return "script_drift"
    if pd.notna(wer_clean) and wer_clean > 1.0:
        return "hallucination_gt1"
    return "ok_or_partial"


def build_ablation_summary(csv_paths: list[str]) -> pd.DataFrame:
    rows = []
    for path_str in csv_paths:
        p = Path(path_str)
        if not p.exists():
            print(f"Skipping missing ablation CSV: {p}")
            continue
        df = pd.read_csv(p)
        for lang, grp in df.groupby("language"):
            refs_clean = [clean_spoken(safe_str(x)) for x in grp["text_norm_clean"]]
            hyps = [clean_hyp(safe_str(x)) for x in grp["hyp_text"]]
            valid = [(r, h) for r, h in zip(refs_clean, hyps) if r]
            if not valid:
                continue
            rs, hs = zip(*valid)
            utt_wers = [jiwer.wer(r, h) for r, h in valid]
            exp_script = EXPECTED_SCRIPT.get(str(lang).lower(), "other")
            script_matches = [
                int(detect_dominant_script(h) == exp_script) if exp_script != "other" else 0
                for h in hs
            ]
            rows.append(
                {
                    "run": p.stem,
                    "language": lang,
                    "n_valid": len(valid),
                    "corpus_wer_clean": round(float(jiwer.wer(list(rs), list(hs))), 4),
                    "corpus_cer_clean": round(float(jiwer.cer(list(rs), list(hs))), 4),
                    "mean_wer_cap1": round(float(np.mean([min(w, 1.0) for w in utt_wers])), 4),
                    "script_match_pct": round(float(np.mean(script_matches) * 100), 1),
                    "empty_pct": round(float(np.mean([h == "" for h in hs]) * 100), 1),
                    "wer_gt1_cnt": int(sum(w > 1.0 for w in utt_wers)),
                    "bad_utf8_cnt": int(sum("\ufffd" in h for h in hs)),
                    "stray_ml_cjk_cnt": int(sum(bool(STRAY_SCRIPT_RE.search(h)) for h in hs)),
                    "decode_sec_total": round(float(grp["decode_sec"].sum()), 1) if "decode_sec" in grp.columns else np.nan,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute clean tag-stripped metrics, failure audit, and librosa features."
    )
    parser.add_argument("--eval-csv", default="results/eval_small_prompt.csv", help="Primary eval CSV for features")
    parser.add_argument(
        "--ablation-csvs",
        nargs="*",
        default=[],
        help="Optional list of eval CSVs to compare cleanly in ablation_summary.csv",
    )
    parser.add_argument("--out-features", default="results/features.csv", help="Output feature table CSV")
    parser.add_argument("--out-summary", default="results/error_summary.csv", help="Output grouped error summary CSV")
    parser.add_argument("--out-worst", default="results/worst_cases.csv", help="Output top-10 worst cases CSV")
    parser.add_argument("--out-ablation", default="results/ablation_summary.csv", help="Output ablation summary CSV")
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

        raw_ref = safe_str(row.get("text_norm_clean"))
        clean_ref = clean_spoken(raw_ref)
        hyp = clean_hyp(safe_str(row.get("hyp_text")))

        has_noise_markup, has_code_switch = classify_bracket_tags(raw_ref)
        has_inline_tags = safe_int_bool(row.get("has_inline_tags", False))
        noise_persistent = safe_int_bool(row.get("noise_persistent", False))
        noise_intermittent = safe_int_bool(row.get("noise_intermittent", False))
        is_noisy = int(bool(noise_persistent or noise_intermittent))

        raw_condition = safe_str(row.get("condition"))
        condition = raw_condition if raw_condition else ("noisy" if is_noisy else "clean")

        ref_words_clean = len(clean_ref.split())
        speaking_rate_wps = ref_words_clean / max(duration, 1e-6)

        ref_script = detect_dominant_script(clean_ref)
        hyp_script = detect_dominant_script(hyp)
        script_match = int(ref_script == hyp_script and ref_script != "other")

        is_empty = int(hyp == "")
        has_bad_utf8 = int("\ufffd" in hyp)
        has_stray_script = int(bool(STRAY_SCRIPT_RE.search(hyp)))

        wer_raw = float(row["wer"]) if pd.notna(row.get("wer")) else np.nan
        cer_raw = float(row["cer"]) if pd.notna(row.get("cer")) else np.nan
        wer_clean = round(float(jiwer.wer(clean_ref, hyp)), 4) if clean_ref else np.nan
        cer_clean = round(float(jiwer.cer(clean_ref, hyp)), 4) if clean_ref else np.nan
        wer_cap1 = round(min(wer_clean, 1.0), 4) if pd.notna(wer_clean) else np.nan
        cer_cap1 = round(min(cer_clean, 1.0), 4) if pd.notna(cer_clean) else np.nan
        is_hallucination_loop = int(pd.notna(wer_clean) and wer_clean > 1.0)

        failure_mode = classify_failure(
            is_empty, has_bad_utf8, has_stray_script, script_match, wer_clean
        )

        utt_id = safe_str(row.get("utt_id")) or wav_path.stem
        base_utt_id = safe_str(row.get("base_utt_id")) or utt_id

        rows.append(
            {
                "utt_id": utt_id,
                "base_utt_id": base_utt_id,
                "language": safe_str(row.get("language")) or "unknown",
                "speaker_id": safe_str(row.get("speaker_id")) or "unknown",
                "condition": condition,
                "model_size": safe_str(row.get("model_size")) or "unknown",
                "used_prompt": safe_int_bool(row.get("used_prompt", False)),
                "wav_path": str(wav_path),
                "wer_raw": wer_raw,
                "cer_raw": cer_raw,
                "wer_clean": wer_clean,
                "cer_clean": cer_clean,
                "wer_cap1": wer_cap1,
                "cer_cap1": cer_cap1,
                "ref_script": ref_script,
                "hyp_script": hyp_script,
                "script_match": script_match,
                "is_empty": is_empty,
                "has_bad_utf8": has_bad_utf8,
                "has_stray_script": has_stray_script,
                "is_hallucination_loop": is_hallucination_loop,
                "failure_mode": failure_mode,
                "duration_s": round(duration, 4),
                "rms_mean": float(np.mean(rms)),
                "rms_std": float(np.std(rms)),
                "zcr_mean": float(np.mean(zcr)),
                "centroid_mean": float(np.mean(centroid)),
                "ref_words_clean": ref_words_clean,
                "speaking_rate_wps": round(speaking_rate_wps, 4),
                "has_code_switch": has_code_switch,
                "has_noise_markup": has_noise_markup,
                "has_inline_tags": has_inline_tags,
                "noise_persistent": noise_persistent,
                "noise_intermittent": noise_intermittent,
                "is_noisy": is_noisy,
            }
        )

    feat_df = pd.DataFrame(rows)
    out_features = Path(args.out_features)
    out_features.parent.mkdir(parents=True, exist_ok=True)
    feat_df.to_csv(out_features, index=False, encoding="utf-8")

    summary_parts = []
    for slice_name, group_cols in [
        ("by_condition", ["language", "condition"]),
        ("by_code_switch", ["language", "has_code_switch"]),
        ("by_noise_markup", ["language", "has_noise_markup"]),
        ("by_failure_mode", ["language", "failure_mode"]),
    ]:
        grp = (
            feat_df.groupby(group_cols, dropna=False)
            .agg(
                n=("utt_id", "count"),
                mean_wer_clean=("wer_clean", "mean"),
                mean_wer_cap1=("wer_cap1", "mean"),
                mean_cer_clean=("cer_clean", "mean"),
                script_match_rate=("script_match", "mean"),
                empty_rate=("is_empty", "mean"),
            )
            .reset_index()
        )
        grp.insert(0, "slice_type", slice_name)
        summary_parts.append(grp)

    summary_df = pd.concat(summary_parts, ignore_index=True)
    out_summary = Path(args.out_summary)
    summary_df.to_csv(out_summary, index=False, encoding="utf-8")

    worst_df = feat_df.sort_values(["wer_clean", "cer_clean"], ascending=False).head(10)
    out_worst = Path(args.out_worst)
    worst_df.to_csv(out_worst, index=False, encoding="utf-8")

    print(f"Primary eval CSV: {eval_path}")
    print(f"Saved {len(feat_df)} rows -> {out_features}")
    print(f"Saved grouped audit -> {out_summary}")
    print(f"Saved top-10 worst cases -> {out_worst}")
    print("\nGrouped summary:")
    print(summary_df.round(4).to_string(index=False))

    if args.ablation_csvs:
        ab_df = build_ablation_summary(args.ablation_csvs)
        out_ab = Path(args.out_ablation)
        ab_df.to_csv(out_ab, index=False, encoding="utf-8")
        print(f"\nSaved ablation table -> {out_ab}")
        print(ab_df.to_string(index=False))


if __name__ == "__main__":
    main()