import io
import os
from dotenv import load_dotenv
from datasets import load_dataset
import soundfile as sf

load_dotenv()
hf_token = os.getenv("HF_TOKEN")
if not hf_token or "your_read_token" in hf_token:
    raise ValueError("Set your real HF_TOKEN inside .env first.")

ds = load_dataset(
    "ai4bharat/IndicVoices",
    "hindi",
    split="valid",
    streaming=True,
    token=hf_token,
).decode(False)

sample = next(iter(ds))

print("=== Columns found ===")
for key, value in sample.items():
    if isinstance(value, dict):
        print(f"  {key}: {list(value.keys())}")
    else:
        print(f"  {key}: {value!r}")

audio_col = next(
    (k for k, v in sample.items() if isinstance(v, dict) and "bytes" in v),
    None,
)
if audio_col and sample[audio_col].get("bytes"):
    audio, sr = sf.read(io.BytesIO(sample[audio_col]["bytes"]), dtype="float32")
    print(f"\nAudio decoded OK via soundfile -> {sr} Hz, {len(audio) / sr:.2f} s, shape={audio.shape}")
else:
    print(f"\nAudio column info: {audio_col} -> {sample.get(audio_col)}")
