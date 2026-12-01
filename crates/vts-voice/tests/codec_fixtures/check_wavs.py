"""After the Rust parity tests ran: spectrograms of the reference and the Rust
WAVs (and their difference x1000) into spectrograms.png, and Whisper-small
transcripts of the Rust WAVs, as a listening check that needs no ears."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import librosa
import numpy as np
import soundfile as sf
import torch
from common import OUT
from PIL import Image, ImageDraw
from scipy import signal

torch.set_num_threads(6)
W, H = 900, 220


def spec(x):
    _, _, s = signal.spectrogram(x, fs=24000, nperseg=1024, noverlap=768)
    s = np.clip((10 * np.log10(s + 1e-10) + 100) / 80, 0, 1)
    return Image.fromarray((s[::-1] * 255).astype(np.uint8)).resize((W, H))


TAGS = [("speech", "english"), ("vd_ko", "korean"), ("vd_ja", "japanese")]
rows = []
for tag, _ in TAGS:
    py, _ = sf.read(f"{OUT}/{tag}_py.wav", dtype="float32")
    rs, _ = sf.read(f"{OUT}/{tag}_rs.wav", dtype="float32")
    print(tag, "max |diff|", np.abs(rs - py).max())
    rows += [(f"{tag} reference (Python)", spec(py)), (f"{tag} vts-voice (Rust)", spec(rs)),
             (f"{tag} difference x1000", spec((rs - py) * 1000))]
canvas = Image.new("L", (W, len(rows) * (H + 18)), 255)
draw = ImageDraw.Draw(canvas)
for i, (label, im) in enumerate(rows):
    draw.text((4, i * (H + 18) + 2), label, fill=0)
    canvas.paste(im, (0, i * (H + 18) + 16))
canvas.save(f"{OUT}/spectrograms.png")

from transformers import pipeline

asr = pipeline("automatic-speech-recognition", model="openai/whisper-small", device="cpu")
for tag, lang in TAGS:
    x, sr = sf.read(f"{OUT}/{tag}_rs.wav", dtype="float32")
    x = librosa.resample(y=x, orig_sr=sr, target_sr=16000)
    out = asr({"raw": x, "sampling_rate": 16000}, return_timestamps=True,
              generate_kwargs={"language": lang, "task": "transcribe"})
    print(tag, "->", out["text"])
