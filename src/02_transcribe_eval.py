import argparse
from pathlib import Path

from faster_whisper import WhisperModel
import jiwer
import numpy as np
import pandas as pd
import soundfile as sf


def main() -> None:
    parser = argparse.ArgumentParser(description="Run faster-whisper and compute WER/CER.")
    parser.add_argument("--metadata", default="data/metadata.csv", help="Input metadata CSV")
    parser.add_argument("--out-csv", default="results/eval_results.csv", help="Output CSV path")
    parser.add_argument("--model-size", default="small", help="Whisper model size (tiny, base, small, medium)")
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument("--compute-type", default="int8", help="int8, float16, or float32")
    parser.add_argument("--language", default="hi", help="ISO language code for Whisper (e.g. hi)")
    args = parser.parse_args()

    meta_path = Path(args.metadata)
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing {meta_path}. Run src/01_fetch_data.py first.")

    df = pd.read_csv(meta_path)
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    model = WhisperModel(args.model_size, device=args.device, compute_type=args.compute_type)

    hyp_texts = []
    utt_wers = []
    utt_cers = []

    for _, row in df.iterrows():
        wav_path = Path(row["wav_path"])
        audio, sr = sf.read(wav_path, dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        segments, _ = model.transcribe(audio, language=args.language, beam_size=5)
        hyp = " ".join(seg.text.strip() for seg in segments).strip()
        ref = str(row.get("text_norm_clean") or "").strip()

        hyp_texts.append(hyp)

        if ref:
            utt_wers.append(round(float(jiwer.wer(ref, hyp)), 4))
            utt_cers.append(round(float(jiwer.cer(ref, hyp)), 4))
        else:
            utt_wers.append(np.nan)
            utt_cers.append(np.nan)

    df["hyp_text"] = hyp_texts
    df["wer"] = utt_wers
    df["cer"] = utt_cers
    df.to_csv(out_csv, index=False, encoding="utf-8")

    valid_mask = df["text_norm_clean"].fillna("").str.strip().ne("")
    refs = df.loc[valid_mask, "text_norm_clean"].tolist()
    hyps = df.loc[valid_mask, "hyp_text"].fillna("").tolist()

    corpus_wer = jiwer.wer(refs, hyps)
    corpus_cer = jiwer.cer(refs, hyps)

    print(f"Saved {len(df)} rows -> {out_csv}")
    print(f"Corpus WER: {corpus_wer:.4f} | Corpus CER: {corpus_cer:.4f}")


if __name__ == "__main__":
    main()
