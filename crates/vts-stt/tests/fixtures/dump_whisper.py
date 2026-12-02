"""Reference dumps from transformers for vts-stt's parity tests
(docs/design/stt.md, "Parity"). Read-only use of a Python environment with
torch, transformers, numpy and soundfile:

    HF_HUB_OFFLINE=1 python -I dump_whisper.py mel-fixture crates/vts-stt/tests/fixtures/mel_synthetic.json
    HF_HUB_OFFLINE=1 python -I dump_whisper.py mel OUT_DIR clip16k.wav ...
    HF_HUB_OFFLINE=1 python -I dump_whisper.py model REPO clip16k.wav OUT.json --lang ko
    HF_HUB_OFFLINE=1 python -I dump_whisper.py transcribe REPO manifest.json OUT.json [--device cuda] [--dtype f16]

mel-fixture: the features of a synthetic signal that the Rust test makes the
same way (a 440 Hz tone, a rising 1234.5 Hz tone and LCG noise, 1.5 s),
every 13th value of the first 160 frames, for 80 and 128 filters.

mel: the full features of 16 kHz WAVs as raw little-endian f32
([n_mels][3000]) for 80 and 128 filters, named <stem>.mel80.f32 and
<stem>.mel128.f32.

model: for one 16 kHz WAV, the encoder output's summary, the logits after
the forced prompt and the greedy tokens (no fallback), so the Rust port can
be checked layer by layer.

transcribe: every clip of a manifest ([{"wav16k": path, "text", "lang"}])
transcribed with the settings vts-stt uses by default: language forced,
no timestamps, temperatures 0.0-1.0 in steps of 0.2, compression ratio
threshold 1.35, log-probability threshold -1.0, no-speech threshold 0.6.
Writes text, token ids and seconds per clip.
"""
import json
import sys
import time

import numpy as np
import soundfile as sf
import torch
from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperProcessor

torch.set_num_threads(6)


def synthetic():
    n = 24000
    state = 12345
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        state = (state * 6364136223846793005 + 1442695040888963407) % (1 << 64)
        noise = ((state >> 40) / float(1 << 24)) * 2.0 - 1.0
        t = i / 16000.0
        x = 0.3 * np.sin(2 * np.pi * 440.0 * t) + 0.2 * np.sin(2 * np.pi * 1234.5 * t) * (i / n) + 0.05 * noise
        out[i] = np.float32(x)
    return out


def features(audio, n_mels):
    fe = WhisperFeatureExtractor(feature_size=n_mels)
    return fe(audio, sampling_rate=16000, return_tensors="np").input_features[0]


def mel_fixture(out):
    audio = synthetic()
    result = {"samples": len(audio), "frames": 160, "stride": 13, "first_samples": audio[:8].tolist()}
    for n_mels in (80, 128):
        f = features(audio, n_mels)[:, :160].reshape(-1)
        result[f"mel{n_mels}"] = [round(float(v), 6) for v in f[::13]]
    json.dump(result, open(out, "w"), indent=0)


def mel(out_dir, wavs):
    for wav in wavs:
        audio, sr = sf.read(wav, dtype="float32")
        assert sr == 16000, wav
        stem = wav.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        for n_mels in (80, 128):
            features(audio, n_mels).astype("<f4").tofile(f"{out_dir}/{stem}.mel{n_mels}.f32")


def model_dump(repo, wav, out, lang):
    proc = WhisperProcessor.from_pretrained(repo)
    model = WhisperForConditionalGeneration.from_pretrained(repo, torch_dtype=torch.float32).eval()
    audio, sr = sf.read(wav, dtype="float32")
    assert sr == 16000
    feats = proc(audio, sampling_rate=16000, return_tensors="pt").input_features
    gc = model.generation_config
    prompt = [gc.decoder_start_token_id, gc.lang_to_id[f"<|{lang}|>"], gc.task_to_id["transcribe"], gc.no_timestamps_token_id]
    with torch.no_grad():
        enc = model.model.encoder(feats).last_hidden_state
        logits = model(encoder_outputs=(enc,), decoder_input_ids=torch.tensor([prompt])).logits[0]
        ids = model.generate(feats, language=lang, task="transcribe", do_sample=False, num_beams=1)[0].tolist()
    e = enc[0]
    result = {
        "encoder": {
            "shape": list(e.shape),
            "mean": float(e.mean()),
            "std": float(e.std()),
            "first": e[0, :8].tolist(),
            "frame100": e[100, :8].tolist(),
            "last": e[-1, :8].tolist(),
        },
        "prompt": prompt,
        "logits_sot_top": torch.topk(logits[0], 5).indices.tolist(),
        "logits_sot_values": torch.topk(logits[0], 5).values.tolist(),
        "logits_last_top": torch.topk(logits[-1], 5).indices.tolist(),
        "logits_last_values": torch.topk(logits[-1], 5).values.tolist(),
        "greedy_ids": ids,
        "greedy_text": proc.batch_decode([ids], skip_special_tokens=True)[0].strip(),
    }
    json.dump(result, open(out, "w"), ensure_ascii=False, indent=1)


def transcribe(repo, manifest, out, device, dtype):
    torch_dtype = {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16}[dtype]
    proc = WhisperProcessor.from_pretrained(repo)
    model = WhisperForConditionalGeneration.from_pretrained(repo, torch_dtype=torch_dtype).to(device).eval()
    clips = json.load(open(manifest, encoding="utf-8"))
    rows = []
    for clip in clips:
        audio, sr = sf.read(clip["wav16k"], dtype="float32")
        assert sr == 16000
        t0 = time.time()
        feats = proc(audio, sampling_rate=16000, return_tensors="pt").input_features.to(device, torch_dtype)
        with torch.no_grad():
            ids = model.generate(
                feats,
                language=clip["lang"],
                task="transcribe",
                temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
                compression_ratio_threshold=1.35,
                logprob_threshold=-1.0,
                no_speech_threshold=0.6,
            )[0].tolist()
        if device == "cuda":
            torch.cuda.synchronize()
        secs = time.time() - t0
        text = proc.batch_decode([ids], skip_special_tokens=True)[0].strip()
        row = {"wav16k": clip["wav16k"], "lang": clip["lang"], "text": text, "ids": ids, "seconds": round(secs, 3),
               "audio_seconds": round(len(audio) / 16000, 3)}
        print(json.dumps(row, ensure_ascii=False), flush=True)
        rows.append(row)
    json.dump(rows, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def main():
    cmd = sys.argv[1]
    flag = lambda name, default: sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default
    if cmd == "mel-fixture":
        mel_fixture(sys.argv[2])
    elif cmd == "mel":
        mel(sys.argv[2], sys.argv[3:])
    elif cmd == "model":
        model_dump(sys.argv[2], sys.argv[3], sys.argv[4], flag("--lang", "ko"))
    elif cmd == "transcribe":
        transcribe(sys.argv[2], sys.argv[3], sys.argv[4], flag("--device", "cpu"), flag("--dtype", "f32"))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
