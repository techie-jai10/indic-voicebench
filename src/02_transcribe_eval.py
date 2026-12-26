import argparse
import time
from pathlib import Path

from faster_whisper import WhisperModel
import jiwer
import numpy as np
import pandas as pd
import soundfile as sf


LANG_TO_ISO = {
    "hindi": "hi",
    "telugu": "te",
    "tamil": "ta",
    "bengali": "bn",
    "marathi": "mr",
    "kannada": "kn",
    "malayalam": "ml",
    "gujarati": "gu",
    "punjabi": "pa",
    "odia": "or",
    "assamese": "as",
    "urdu": "ur",
}

SCRIPT_PROMPTS = {
    "hi": "यह हिंदी भाषा में एक ऑडियो रिकॉर्डिंग है।",
    "te": "ఇది తెలుగు భాషలో ఒక ఆడియో రికార్డింగ్.",
}


def resolve_language(row_lang: str, cli_lang: str) -> str | None:
    choice = cli_lang.strip().lower()
    if choice == "none":
        return None
    if choice != "auto":
        return choice
    raw = str(row_lang).strip().lower()
    if raw in LANG_TO_ISO:
        return LANG_TO_ISO[raw]
    return raw if len(raw) == 2 else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Run faster-whisper and compute WER/CER.")
    parser.add_argument("--metadata", default="data/metadata.csv", help="Input metadata CSV")
    parser.add_argument("--out-csv", default="results/eval_base.csv", help="Output CSV path")
    parser.add_argument("--model-size", default="base", help="Whisper model size (tiny, base, small, medium)")
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument("--compute-type", default="int8", help="int8, float16, or float32")
    parser.add_argument("--language", default="auto", help="auto (from row), none (Whisper detect), or ISO code like hi/te")
    parser.add_argument("--beam-size", type=int, default=5, help="Beam size for decoding")
    parser.add_argument("--use-script-prompt", action="store_true", help="Pass a native-script initial_prompt per language")
    parser.add_argument("--initial-prompt", default=None, help="Manual override initial_prompt for all clips")
    parser.add_argument("--limit-per-lang", type=int, default=None, help="Max clips per language")
    parser.add_argument("--limit", type=int, default=None, help="Max total clips")
    args = parser.parse_args()

    meta_path = Path(args.metadata)
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing {meta_path}. Run src/01_fetch_data.py first.")

    df = pd.read_csv(meta_path)
    if args.limit_per_lang is not None and "language" in df.columns:
        df = df.groupby("language", group_keys=False).head(args.limit_per_lang).reset_index(drop=True)
    if args.limit is not None:
        df = df.head(args.limit).reset_index(drop=True)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading faster-whisper '{args.model_size}' ({args.device}, {args.compute_type})...", flush=True)
    model = WhisperModel(args.model_size, device=args.device, compute_type=args.compute_type)

    hyp_texts, utt_wers, utt_cers = [], [], []
    decode_langs, detected_langs, used_prompts, decode_secs = [], [], [], []
    total_start = time.perf_counter()

    for i, (_, row) in enumerate(df.iterrows(), start=1):
        wav_path = Path(row["wav_path"])
        audio, sr = sf.read(wav_path, dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        if sr != 16000:
            print(f"Warning: {wav_path} has sr={sr} (expected 16000)", flush=True)

        iso_lang = resolve_language(row.get("language", ""), args.language)
        prompt = args.initial_prompt
        if prompt is None and args.use_script_prompt and iso_lang in SCRIPT_PROMPTS:
            prompt = SCRIPT_PROMPTS[iso_lang]

        t0 = time.perf_counter()
        segments, info = model.transcribe(
            audio,
            language=iso_lang,
            beam_size=args.beam_size,
            initial_prompt=prompt,
        )
        hyp = " ".join(seg.text.strip() for seg in segments).strip()
        dt = time.perf_counter() - t0

        raw_ref = row.get("text_norm_clean")
        ref = str(raw_ref).strip() if pd.notna(raw_ref) else ""

        if ref:
            w = round(float(jiwer.wer(ref, hyp)), 4)
            c = round(float(jiwer.cer(ref, hyp)), 4)
        else:
            w, c = np.nan, np.nan

        hyp_texts.append(hyp)
        utt_wers.append(w)
        utt_cers.append(c)
        decode_langs.append(iso_lang or "auto")
        detected_langs.append(getattr(info, "language", ""))
        used_prompts.append(bool(prompt))
        decode_secs.append(round(dt, 2))

        utt_id = row.get("utt_id", wav_path.stem)
        print(f"[{i}/{len(df)}] {utt_id} | lang={iso_lang or 'auto'} | prompt={bool(prompt)} | wer={w} | cer={c} | {dt:.2f}s", flush=True)

    df["model_size"] = args.model_size
    df["decode_language"] = decode_langs
    df["detected_language"] = detected_langs
    df["used_prompt"] = used_prompts
    df["decode_sec"] = decode_secs
    df["hyp_text"] = hyp_texts
    df["wer"] = utt_wers
    df["cer"] = utt_cers
    df.to_csv(out_csv, index=False, encoding="utf-8")

    total_dt = time.perf_counter() - total_start
    valid_mask = df["text_norm_clean"].fillna("").astype(str).str.strip().ne("")
    refs = df.loc[valid_mask, "text_norm_clean"].astype(str).tolist()
    hyps = df.loc[valid_mask, "hyp_text"].fillna("").astype(str).tolist()

    corpus_wer = jiwer.wer(refs, hyps)
    corpus_cer = jiwer.cer(refs, hyps)

    print(f"\nSaved {len(df)} rows -> {out_csv} (total {total_dt:.1f}s)")
    print(f"Overall Corpus WER: {corpus_wer:.4f} | Corpus CER: {corpus_cer:.4f}")
    print(f"Overall Mean Utterance WER: {df['wer'].mean():.4f} | Mean CER: {df['cer'].mean():.4f}")

    if "language" in df.columns and df["language"].nunique() > 1:
        print("\nPer-language summary:")
        for lang, grp in df[valid_mask].groupby("language"):
            lw = jiwer.wer(grp["text_norm_clean"].astype(str).tolist(), grp["hyp_text"].fillna("").astype(str).tolist())
            lc = jiwer.cer(grp["text_norm_clean"].astype(str).tolist(), grp["hyp_text"].fillna("").astype(str).tolist())
            print(f"  {lang}: n={len(grp)} | corpus WER={lw:.4f} | corpus CER={lc:.4f}")


if __name__ == "__main__":
    main()