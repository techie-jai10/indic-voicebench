import argparse
import ast
import io
import json
import os
import re
from pathlib import Path

from datasets import load_dataset
from dotenv import load_dotenv
import librosa
import numpy as np
import pandas as pd
import soundfile as sf


TAG_PATTERN = re.compile(r"<[^>]+>")
BRACKET_TAG_PATTERN = re.compile(r"\[[^\]]+\]")


def parse_verification_report(raw_val) -> dict:
    if isinstance(raw_val, dict):
        return raw_val
    if not raw_val or not isinstance(raw_val, str):
        return {}
    try:
        parsed = json.loads(raw_val)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        try:
            parsed = ast.literal_eval(raw_val)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}


def clean_text(text: str | None) -> str:
    if not text:
        return ""
    stripped = TAG_PATTERN.sub(" ", text)
    return re.sub(r"\s+", " ", stripped).strip()


def extract_audio_bytes(sample: dict) -> tuple[bytes | None, str | None]:
    for _, val in sample.items():
        if isinstance(val, dict) and val.get("bytes"):
            return val["bytes"], val.get("path")
    return None, None


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch an IndicVoices subset via streaming.")
    parser.add_argument("--langs", nargs="+", default=["hindi", "telugu"], help="Configs to stream (e.g. hindi telugu)")
    parser.add_argument("--split", default="valid", help="Dataset split")
    parser.add_argument("--n-per-lang", type=int, default=40, help="Clips to save per language")
    parser.add_argument("--out-dir", default="data", help="Output directory")
    args = parser.parse_args()

    load_dotenv()
    hf_token = os.getenv("HF_TOKEN")
    if not hf_token or "your_read_token" in hf_token:
        raise ValueError("Set your real HF_TOKEN inside .env first.")

    out_dir = Path(args.out_dir)
    wav_dir = out_dir / "raw_wav"
    wav_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for lang in args.langs:
        ds = load_dataset(
            "ai4bharat/IndicVoices",
            lang,
            split=args.split,
            streaming=True,
            token=hf_token,
        ).decode(False)

        saved = 0
        skipped_empty = 0
        for idx, sample in enumerate(ds):
            if saved >= args.n_per_lang:
                break

            audio_bytes, src_path = extract_audio_bytes(sample)
            if not audio_bytes:
                continue

            raw_norm = sample.get("unsanitized_normalized") or sample.get("text") or ""
            raw_verb = sample.get("unsanitized_verbatim") or raw_norm
            norm_clean = clean_text(raw_norm)
            if not norm_clean:
                skipped_empty += 1
                continue

            audio, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
            if audio.ndim > 1:
                audio = np.mean(audio, axis=1)

            orig_sr = int(sr)
            if orig_sr != 16000:
                audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=16000)
                sr = 16000

            duration_sec = float(len(audio) / sr)
            utt_id = f"{lang}_{args.split}_{saved:04d}"
            wav_path = wav_dir / f"{utt_id}.wav"
            sf.write(wav_path, audio, sr, subtype="PCM_16")

            report = parse_verification_report(sample.get("verification_report"))
            noise_persistent = bool(report.get("noise_persistent", False))
            noise_intermittent = bool(report.get("noise_intermittent", False))
            condition = "noisy" if (noise_persistent or noise_intermittent) else "clean"

            rows.append(
                {
                    "utt_id": utt_id,
                    "base_utt_id": utt_id,
                    "source_idx": idx,
                    "language": lang,
                    "split": args.split,
                    "speaker_id": sample.get("speaker_id", ""),
                    "orig_sr": orig_sr,
                    "duration_sec": round(duration_sec, 3),
                    "has_inline_tags": bool(TAG_PATTERN.search(str(raw_norm))),
                    "has_bracket_tags": bool(BRACKET_TAG_PATTERN.search(str(raw_norm))),
                    "text_norm_raw": raw_norm,
                    "text_verbatim_raw": raw_verb,
                    "text_norm_clean": norm_clean,
                    "text_verbatim_clean": clean_text(raw_verb),
                    "decision": report.get("decision", ""),
                    "noise_persistent": noise_persistent,
                    "noise_intermittent": noise_intermittent,
                    "condition": condition,
                    "factual_inaccuracy": bool(report.get("factual_inaccuracy", False)),
                    "wav_path": str(wav_path),
                    "src_path": src_path or "",
                }
            )
            saved += 1

        print(f"[{lang}] Saved {saved} clips (skipped empty ref: {skipped_empty}) -> {wav_dir}", flush=True)

    meta_path = out_dir / "metadata.csv"
    df = pd.DataFrame(rows)
    df.to_csv(meta_path, index=False, encoding="utf-8")
    print(f"\nWrote {len(df)} rows -> {meta_path}")

    if not df.empty:
        summary = df.groupby("language").agg(
            n=("utt_id", "count"),
            unique_speakers=("speaker_id", "nunique"),
            noise_persistent=("noise_persistent", "sum"),
            noise_intermittent=("noise_intermittent", "sum"),
            has_inline_tags=("has_inline_tags", "sum"),
            has_bracket_tags=("has_bracket_tags", "sum"),
        )
        print("\nSlice summary:")
        print(summary.to_string())


if __name__ == "__main__":
    main()