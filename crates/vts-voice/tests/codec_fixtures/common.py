"""Shared helpers for the codec parity fixtures (reference side, Python)."""
import glob
import os

# Where tests/codec_parity.rs looks for the fixtures.
OUT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../../workspace/out/voice/codec"))


def hub():
    if os.environ.get("HF_HUB_CACHE"):
        return os.environ["HF_HUB_CACHE"]
    if os.environ.get("HF_HOME"):
        return os.path.join(os.environ["HF_HOME"], "hub")
    return os.path.expanduser("~/.cache/huggingface/hub")


def snapshot(model="Qwen3-TTS-12Hz-1.7B-VoiceDesign"):
    """The cached snapshot directory of a Qwen3-TTS model."""
    found = sorted(glob.glob(os.path.join(hub(), f"models--Qwen--{model}", "snapshots", "*")))
    if not found:
        raise SystemExit(f"Qwen/{model} is not in {hub()}")
    return found[-1]


def speech_tokenizer():
    """Every 12 Hz model ships the same tokenizer."""
    return os.path.join(snapshot(), "speech_tokenizer")
