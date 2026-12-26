# Indic-VoiceBench

Reproducible CPU evaluation, failure-mode auditing, and error-prediction pipeline for Indic ASR (`ai4bharat/IndicVoices` Hindi & Telugu + `faster-whisper`, `int8`).

## Dataset Slice (`n = 80`)
| Language | Clips | Speakers | Persistent Noise | Inline `<...>` Tags | Bracket `[...]` Tags | Mean Duration |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Hindi | 40 | 8 | 2 | 31 | 15 | 7.88s |
| Telugu | 40 | 4 | 22 | 6 | 36 | 2.44s |

*Slice note:* Telugu clips are shorter, fewer-speaker, and noisier than Hindi, with 21/40 containing non-speech markup (`[Persistent-noise-start/end]`, `[umm]`, `[horn]`). Metrics below strip ZWJ/ZWNJ and bracket markup prior to scoring (`jiwer`).

## Controlled Ablation (Clean Tag-Stripped Scoring)
| Run | Language | Corpus WER | Corpus CER | Mean WER (cap 1) | Script Match | Empty % | `WER > 1` Loops | Bad UTF-8 | Decode Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` (unprompted) | Hindi | 1.0807 | 0.8878 | 0.9926 | 22.5% | 2.5% | 14 | 1 | 346.6s |
| `base` (prompted) | Hindi | 0.9161 | 0.6236 | 0.8901 | 97.5% | 0.0% | 4 | 0 | 521.7s |
| `small` (prompted) | Hindi | **0.6725** | **0.3474** | **0.6609** | **97.5%** | 2.5% | 3 | 2 | 695.3s |
| `base` (unprompted) | Telugu | 2.0000 | 1.5555 | 1.0000 | 0.0% | 0.0% | 19 | 5 | 531.7s |
| `base` (prompted) | Telugu | 1.5026 | 1.4578 | 1.0000 | 67.5% | 30.0% | 15 | 4 | 934.5s |
| `small` (prompted) | Telugu | **1.0933** | **1.2492** | **0.9986** | **80.0%** | 17.5% | 7 | 1 | 2268.2s |

**Key takeaways:**
- Native-script `initial_prompt` resolved Hindi script drift (`22.5% -> 97.5%`) and cut WER by `15.2%` (`base`). Scaling to `small` dropped Hindi WER `37.8%` and CER `60.9%` overall vs. unprompted `base`.
- Telugu remained severely degraded even with `small` (`25/40` `ok_or_partial` clips still averaged `0.9978` WER / `1.4469` CER), with noisy clips doubling the empty rate (`22.7%` vs. `11.1%` clean).

## Utterance-Level Error Prediction (`GroupKFold(speaker_id, k=5)`, Target: `wer_cap1`)
| Split | `Dummy` Best MAE (`R²`) | `Ridge` MAE (`R²`) | `Huber` MAE (`R²`) | `GBR` MAE-loss (`R²`) |
| :--- | :---: | :---: | :---: | :---: |
| Pooled (`n=80`, 12 speakers, all features) | 0.2402 (-0.3840) | 0.2181 (-0.1944) | 0.1964 (0.0141) | **0.1168 (0.4001)** |
| Hindi-only (`n=40`, 8 speakers, acoustic + metadata only) | 0.1728 (-0.0061) | **0.1521 (0.1248)** | 0.1554 (0.0463) | 0.1965 (-0.2201) |

*Interpretability note:* In the pooled run, `lang_telugu` accounted for `84.77%` of GBR importance because Telugu clusters near `1.0` WER. On Hindi alone without text-length proxies, regularized linear models outperformed both baselines while GBR overfit (small sample, uneven speaker folds). Top linear drivers: `has_inline_tags`, `centroid_mean`, `noise_persistent` (`n=2`), `zcr_mean`, and quieter `rms_mean`.

## Setup & Reproduce (Windows PowerShell)
```powershell
.\venv\Scripts\Activate.ps1
# Put HF_TOKEN=... in .env (gitignored)

python .\src\01_fetch_data.py --langs hindi telugu --n-per-lang 40
python .\src\02_transcribe_eval.py --model-size base --language auto --out-csv results\eval_base.csv
python .\src\02_transcribe_eval.py --model-size base --language auto --use-script-prompt --out-csv results\eval_base_prompt.csv
python .\src\02_transcribe_eval.py --model-size small --language auto --use-script-prompt --out-csv results\eval_small_prompt.csv
python .\src\04_compute_metrics_features.py --eval-csv results\eval_small_prompt.csv --ablation-csvs results\eval_base.csv results\eval_base_prompt.csv results\eval_small_prompt.csv
python .\src\05_train_error_predictor.py --features-csv results\features.csv --target wer_cap1
python .\src\05_train_error_predictor.py --features-csv results\features.csv --lang-filter hindi --target wer_cap1 --drop-text-proxies --out-metrics results\model_metrics_hindi.csv --out-importance results\feature_importances_hindi.csv --out-preds results\cv_predictions_hindi.csv
```

*Known limitations & next steps:* Larger balanced speaker count (20+ speakers per language), synthetic SNR noise sweeps (`02_add_noise.py`), and benchmarking Indic-specialized ASR models on Telugu.
