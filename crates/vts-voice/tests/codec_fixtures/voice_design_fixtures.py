"""Generate a Korean and a Japanese sentence once with the reference
Qwen3-TTS VoiceDesign model, save the codec tokens, then decode them with the
reference tokenizer on CPU in float32 for tests/codec_parity.rs.

    python -I voice_design_fixtures.py [cuda:0]

CPU when no device is given. Check nvidia-smi first: the 1.7B model needs
about 5 GB in bfloat16. Sampling is seeded but GPU kernels may still vary, so
a rerun can give other (equally valid) codes.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import soundfile as sf
import torch
from common import OUT, snapshot, speech_tokenizer

device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
os.makedirs(OUT, exist_ok=True)
torch.manual_seed(1234)
torch.set_num_threads(6)
from qwen_tts import Qwen3TTSModel, Qwen3TTSTokenizer

INSTRUCT = ("A bright, cheerful young female anime VTuber voice, friendly and energetic, "
            "clear articulation, medium-high pitch.")
ITEMS = [
    ("ko", "Korean", "안녕하세요! 오늘도 같이 방송 재미있게 즐겨 봐요. 질문이 있으면 채팅에 편하게 남겨 주세요."),
    ("ja", "Japanese", "みなさん、こんにちは！今日も一緒に配信を楽しみましょうね。質問があったら、気軽にコメントしてください。"),
]

dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
tts = Qwen3TTSModel.from_pretrained(snapshot(), device_map=device, dtype=dtype, attn_implementation="sdpa")
captured = []
orig = tts.model.speech_tokenizer.decode


def capture(items):
    captured.extend(it["audio_codes"].detach().cpu().numpy().astype(np.int64) for it in items)
    return orig(items)


tts.model.speech_tokenizer.decode = capture
for tag, lang, text in ITEMS:
    captured.clear()
    with torch.inference_mode():
        tts.generate_voice_design(text=text, language=lang, instruct=INSTRUCT)
    np.save(f"{OUT}/vd_{tag}_codes.npy", np.ascontiguousarray(captured[0]))
    with open(f"{OUT}/vd_{tag}.txt", "w") as f:
        f.write(text + "\n")
    print(tag, captured[0].shape)
del tts

# The reference waveforms: the same codes through the float32 tokenizer on CPU.
tok = Qwen3TTSTokenizer.from_pretrained(speech_tokenizer(), device_map="cpu", dtype=torch.float32)
for tag, _, _ in ITEMS:
    codes = np.load(f"{OUT}/vd_{tag}_codes.npy")
    wavs, sr = tok.decode({"audio_codes": torch.from_numpy(codes)})
    np.save(f"{OUT}/vd_{tag}_py.npy", wavs[0].astype(np.float32))
    sf.write(f"{OUT}/vd_{tag}_py.wav", wavs[0], sr, subtype="FLOAT")

# The reference encoder's codes for those waveforms, for the encoder's parity test.
for tag, _, _ in ITEMS:
    wav = np.load(f"{OUT}/vd_{tag}_py.npy")
    with torch.inference_mode():
        enc = tok.encode(wav, sr=24000)
    codes = enc.audio_codes[0].cpu().numpy().astype(np.int64)
    np.save(f"{OUT}/vd_{tag}_reenc_codes.npy", np.ascontiguousarray(codes))
