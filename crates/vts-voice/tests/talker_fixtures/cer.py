"""Character error rate of synthesized speech: transcribe each WAV with
Whisper and compare with the text it was asked to say. An intelligibility
check that needs no ears (docs/design/voice.md, "End to end").

    HF_HUB_OFFLINE=1 python -I cer.py manifest.json results.json [--device cuda]

manifest.json is a list of {"wav": path, "text": what was said,
"lang": "ko" | "ja"}. Every clip is transcribed by openai/whisper-small;
Japanese clips also by kotoba-tech/kotoba-whisper-v2.0 (both from the
Hugging Face cache). CER is the edit distance over the reference length
after NFKC, with punctuation and spaces removed. For Japanese, "kana_cer"
compares pyopenjtalk's katakana readings as well, so 皆さん and みなさん
agree (only when pyopenjtalk is installed).
"""
import json
import sys
import unicodedata

import librosa
import numpy as np
import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

try:
    import pyopenjtalk
except ImportError:  # kana CER is optional
    pyopenjtalk = None

MODELS = {"whisper-small": "openai/whisper-small", "kotoba-whisper-v2.0": "kotoba-tech/kotoba-whisper-v2.0"}
LANGUAGES = {"ko": "korean", "ja": "japanese"}


def normalise(text):
    text = unicodedata.normalize("NFKC", text)
    return "".join(c for c in text if not (unicodedata.category(c)[0] in "PZS" or c.isspace()))


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def cer(reference, hypothesis):
    ref, hyp = normalise(reference), normalise(hypothesis)
    return distance(ref, hyp) / max(len(ref), 1)


def kana(text):
    return pyopenjtalk.g2p(normalise(text), kana=True)


def main():
    manifest, out = sys.argv[1], sys.argv[2]
    device = sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else "cpu"
    torch.set_num_threads(6)
    clips = json.load(open(manifest, encoding="utf-8"))
    results = []
    loaded = {}
    for name, repo in MODELS.items():
        wanted = [c for c in clips if name == "whisper-small" or c["lang"] == "ja"]
        if not wanted:
            continue
        if name not in loaded:
            loaded.clear()  # one model resident at a time
            proc = WhisperProcessor.from_pretrained(repo)
            model = WhisperForConditionalGeneration.from_pretrained(repo).to(device).eval()
            loaded[name] = (proc, model)
        proc, model = loaded[name]
        for clip in wanted:
            audio, sr = sf.read(clip["wav"], dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(-1)
            audio16 = librosa.resample(audio, orig_sr=sr, target_sr=16000)
            feats = proc(audio16, sampling_rate=16000, return_tensors="pt").input_features.to(device)
            with torch.no_grad():
                ids = model.generate(feats, language=LANGUAGES[clip["lang"]], task="transcribe")
            text = proc.batch_decode(ids, skip_special_tokens=True)[0].strip()
            row = {
                "wav": clip["wav"],
                "lang": clip["lang"],
                "asr": name,
                "reference": clip["text"],
                "transcript": text,
                "seconds": round(len(audio) / sr, 2),
                "cer": round(cer(clip["text"], text), 4),
            }
            if clip["lang"] == "ja" and pyopenjtalk is not None:
                row["kana_cer"] = round(cer(kana(clip["text"]), kana(text)), 4)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            results.append(row)
    json.dump(results, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
