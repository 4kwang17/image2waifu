"""Encode real speech with the reference Qwen3-TTS 12 Hz tokenizer (CPU,
float32), decode it, and save the codes and waveforms as .npy for
tests/codec_parity.rs.

    python -I tokenizer_fixtures.py [--intermediates]

Needs the reference environment (qwen_tts, librosa, soundfile). The speech
is the ALSA speaker-test voice (/usr/share/sounds/alsa/*.wav): eight short
clips, 13 s together. --intermediates also saves the decoder's stage outputs
(about 400 MB) for chasing a mismatch layer by layer.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import librosa
import numpy as np
import soundfile as sf
import torch
from common import OUT, speech_tokenizer

torch.set_num_threads(6)
from qwen_tts import Qwen3TTSTokenizer

os.makedirs(OUT, exist_ok=True)
tok = Qwen3TTSTokenizer.from_pretrained(speech_tokenizer(), device_map="cpu", dtype=torch.float32)
dec = tok.model.decoder

names = ["Front_Left", "Front_Center", "Front_Right", "Side_Left", "Side_Right", "Rear_Left", "Rear_Center", "Rear_Right"]
parts = []
for n in names:
    y, sr = sf.read(f"/usr/share/sounds/alsa/{n}.wav", dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(-1)
    parts += [librosa.resample(y=y, orig_sr=sr, target_sr=24000), np.zeros(4800, np.float32)]
speech = np.concatenate(parts).astype(np.float32)
sf.write(f"{OUT}/speech_in.wav", speech, 24000, subtype="FLOAT")
np.save(f"{OUT}/speech_in.npy", speech)

caps = {}
if "--intermediates" in sys.argv:
    def hook(name):
        def f(mod, inp, out):
            o = out.last_hidden_state if hasattr(out, "last_hidden_state") else out
            caps.setdefault(name, o.detach().float().cpu().numpy())
        return f
    dec.pre_conv.register_forward_hook(hook("pre_conv"))
    dec.pre_transformer.register_forward_hook(hook("pre_transformer"))
    for i, blk in enumerate(dec.upsample):
        blk[1].register_forward_hook(hook(f"upsample{i}"))
    for i, blk in enumerate(dec.decoder):
        blk.register_forward_hook(hook(f"decoder{i}"))
    orig = dec.quantizer.decode

    def quantizer_decode(codes):
        out = orig(codes)
        caps.setdefault("quantized", out.detach().cpu().numpy())
        return out
    dec.quantizer.decode = quantizer_decode

with torch.inference_mode():
    enc = tok.encode(speech, sr=24000)
codes = enc.audio_codes[0].cpu().numpy().astype(np.int64)  # (frames, 16)
# C order: candle's .npy reader refuses Fortran order (the codes are a transpose).
np.save(f"{OUT}/speech_codes.npy", np.ascontiguousarray(codes))
wavs, sr = tok.decode(enc)
np.save(f"{OUT}/speech_py.npy", wavs[0].astype(np.float32))
sf.write(f"{OUT}/speech_py.wav", wavs[0], sr, subtype="FLOAT")
print("speech", codes.shape, wavs[0].shape)
for k, v in caps.items():
    np.save(f"{OUT}/speech_{k}.npy", v.astype(np.float32))

# Over 300 frames, so the reference's chunked decode restarts once.
long_codes = np.ascontiguousarray(np.concatenate([codes, codes, codes], axis=0))
np.save(f"{OUT}/long_codes.npy", long_codes)
wavs, sr = tok.decode({"audio_codes": torch.from_numpy(long_codes)})
np.save(f"{OUT}/long_py.npy", wavs[0].astype(np.float32))
print("long", long_codes.shape, wavs[0].shape)

# The encoder's input (the feature extractor only pads), for the encoder port.
fe = tok.feature_extractor(raw_audio=[speech], sampling_rate=24000, return_tensors="pt")
np.save(f"{OUT}/speech_enc_input.npy", fe["input_values"].squeeze(1).numpy().astype(np.float32))
