"""Dump the IDs the Python Qwen3-TTS tokenizer gives a set of strings, for
tests/tokenizer_parity.rs (committed as tests/fixtures/tokenizer_ids.json,
one case per line).

    python -I dump_tokenizer.py <snapshot dir> <out.json>
"""
import json
import sys
import unicodedata

from transformers import AutoConfig, AutoProcessor

from qwen_tts.core.models import Qwen3TTSConfig, Qwen3TTSProcessor

model_dir, out = sys.argv[1], sys.argv[2]
AutoConfig.register("qwen3_tts", Qwen3TTSConfig)
AutoProcessor.register(Qwen3TTSConfig, Qwen3TTSProcessor)
proc = AutoProcessor.from_pretrained(model_dir, fix_mistral_regex=True)
tok = proc.tokenizer
print(type(tok).__name__, file=sys.stderr)

texts = [
    "안녕하세요! 오늘 날씨가 정말 좋네요.",
    "저는 버튜버 스튜디오에서 태어난 캐릭터예요. 반가워요~",
    "こんにちは、今日はいい天気ですね。",
    "私はバーチャルYouTuberです！よろしくお願いします。",
    "Hello, world! It's a test: they're here, we'll see, I'd go, you've done, I'm fine.",
    "Mixed: 오늘은 Rust로 TTS를 만들어요, そして日本語も話します 123 456.",
    "Numbers 2026-12-01, 3.14159 and 1,000,000원 / ¥5000 / $12.50",
    "Spaces   and\ttabs\nnew lines\r\n  indented\n\n\nend   ",
    "Emoji 😀🎉 and symbols ★☆♪ ~~~ ... !!! ???",
    unicodedata.normalize("NFD", "한국어 자모 분해 테스트"),
    "ＡＢＣ　全角スペース　ｶﾀｶﾅ",
    "<|im_start|>assistant\n안녕하세요.<|im_end|>\n<|im_start|>assistant\n",
    "<|im_start|>user\nA cheerful young woman's voice, bright and energetic, speaking quickly.<|im_end|>\n",
    "<|im_start|>user\n밝고 명랑한 20대 여성의 목소리, 약간 높은 톤.<|im_end|>\n",
    "<tts_pad><tts_text_bos><tts_text_eod><tts_text_bos_single> <think></think>",
    "'S 'T 'RE 'Ve 'll 'D's",
    "",
    " ",
    "a",
    " non-breaking　ideographic line sep",
]
cases = []
for t in texts:
    ids = proc(text=t, return_tensors="pt", padding=True)["input_ids"][0].tolist()
    cases.append({"text": t, "ids": ids})
source = "Qwen3TTSProcessor (Qwen2TokenizerFast, transformers 4.57.3) on Qwen3-TTS-12Hz-0.6B-Base"
lines = [json.dumps(c, ensure_ascii=False) for c in cases]
with open(out, "w", encoding="utf-8") as f:
    f.write(f'{{"source": {json.dumps(source)}, "cases": [\n  ' + ",\n  ".join(lines) + "\n]}\n")
print(len(cases), "cases", file=sys.stderr)
