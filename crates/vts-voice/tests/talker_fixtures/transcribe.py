"""Transcribe WAVs with Whisper-small (from the Hugging Face cache) on the
CPU, a listening check that needs no ears.

    python -I transcribe.py korean|japanese a.wav b.wav ...
"""
import sys
import numpy as np
import soundfile as sf
import librosa
import torch
from transformers import WhisperProcessor, WhisperForConditionalGeneration

torch.set_num_threads(6)
lang = sys.argv[1]
proc = WhisperProcessor.from_pretrained("openai/whisper-small")
model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small").eval()
for path in sys.argv[2:]:
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(-1)
    peak = float(np.abs(audio).max())
    rms = float(np.sqrt((audio ** 2).mean()))
    audio16 = librosa.resample(audio, orig_sr=sr, target_sr=16000)
    feats = proc(audio16, sampling_rate=16000, return_tensors="pt").input_features
    with torch.no_grad():
        ids = model.generate(feats, language=lang, task="transcribe")
    text = proc.batch_decode(ids, skip_special_tokens=True)[0]
    print(f"{path}: {len(audio)/sr:.2f}s peak {peak:.3f} rms {rms:.4f}\n  -> {text}")
