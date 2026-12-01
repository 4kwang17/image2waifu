"""Draw a strip of spectrograms (0-12 kHz) of WAVs into one PNG.

    python -I spectro.py out.png a.wav b.wav ...
"""
import sys
import numpy as np
import soundfile as sf
import librosa
from PIL import Image, ImageDraw

out, files = sys.argv[1], sys.argv[2:]
rows = []
for f in files:
    y, sr = sf.read(f, dtype="float32")
    S = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=1024, hop_length=256)), ref=np.max)
    S = np.clip((S + 80) / 80, 0, 1)[::-1]  # low frequencies at the bottom
    img = (np.stack([S ** 0.8, S ** 2.0, 0.3 + 0.4 * S], -1) * 255).astype(np.uint8)
    im = Image.fromarray(img).resize((900, 200))
    canvas = Image.new("RGB", (900, 222), "white")
    canvas.paste(im, (0, 22))
    ImageDraw.Draw(canvas).text((4, 4), f"{f.split('/')[-1]}  {len(y)/sr:.2f} s  (0-12 kHz)", fill="black")
    rows.append(canvas)
strip = Image.new("RGB", (900, 222 * len(rows)), "white")
for i, r in enumerate(rows):
    strip.paste(r, (0, 222 * i))
strip.save(out)
