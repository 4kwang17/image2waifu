"""Dump reference tensors from Qwen3-TTS-12Hz-1.7B-VoiceDesign (CPU,
float32) for tests/talker_parity.rs: a Korean prompt with a voice
description, every fourth layer's prefill input, the first logits, the code
predictor heads of frame 0 and the greedy codes. The model is built without
its speech tokenizer and with the text embedding table left in bf16, so the
process needs about 7 GB.

    python -I dump_talker_17b.py <snapshot dir> \
        workspace/out/voice/fixtures/talker_1.7b_design.safetensors [max_new_tokens=24]
"""
import json
import sys
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig, AutoProcessor

from qwen_tts.core.models import Qwen3TTSConfig, Qwen3TTSForConditionalGeneration, Qwen3TTSProcessor

model_dir, out = sys.argv[1], sys.argv[2]
max_new = int(sys.argv[3]) if len(sys.argv) > 3 else 24
torch.set_num_threads(8)

AutoConfig.register("qwen3_tts", Qwen3TTSConfig)
AutoProcessor.register(Qwen3TTSConfig, Qwen3TTSProcessor)
config = Qwen3TTSConfig.from_pretrained(model_dir)
config._attn_implementation = "eager"
config.talker_config._attn_implementation = "eager"
config.talker_config.code_predictor_config._attn_implementation = "eager"
proc = AutoProcessor.from_pretrained(model_dir, fix_mistral_regex=True)

t0 = time.time()
with torch.device("meta"):
    model = Qwen3TTSForConditionalGeneration(config)


class Bf16Embedding(torch.nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = weight

    def forward(self, ids):
        return torch.nn.functional.embedding(ids, self.weight).float()


params = dict(model.named_parameters())
with safe_open(f"{model_dir}/model.safetensors", framework="pt") as f:
    for name in f.keys():
        t = f.get_tensor(name)
        if name == "talker.model.text_embedding.weight":
            model.talker.model.text_embedding = Bf16Embedding(t)
            continue
        p = params[name]
        new = torch.nn.Parameter(t.float(), requires_grad=False)
        mod_name, _, attr = name.rpartition(".")
        setattr(model.get_submodule(mod_name), attr, new)
        del t
model.eval()
# Buffers (rotary inv_freq) were created on meta: rebuild them on the CPU.
for mod in model.modules():
    if hasattr(mod, "rope_init_fn") and hasattr(mod, "inv_freq"):
        inv_freq, scaling = mod.rope_init_fn(mod.config, torch.device("cpu"))
        mod.register_buffer("inv_freq", inv_freq, persistent=False)
        mod.original_inv_freq = inv_freq
        mod.attention_scaling = scaling
left = [n for n, p in model.named_parameters() if p.device.type == "meta"]
left += [n for n, b in model.named_buffers() if b.device.type == "meta"]
print("loaded", time.time() - t0, "meta left:", left[:10], file=sys.stderr)
if left:
    sys.exit(1)


def tok(text):
    return proc(text=text, return_tensors="pt", padding=True)["input_ids"]


captured = {}
orig_generate = model.talker.generate


def capture_generate(*args, **kwargs):
    captured.setdefault("inputs_embeds", kwargs["inputs_embeds"].clone())
    captured.setdefault("trailing", kwargs["trailing_text_hidden"].clone())
    captured.setdefault("tts_pad", kwargs["tts_pad_embed"].clone())
    return orig_generate(*args, **kwargs)


model.talker.generate = capture_generate
heads = {}


def hook(i):
    def f(mod, inp, outp):
        if i not in heads:
            heads[i] = outp[0, -1].detach().clone()
    return f


for i, h in enumerate(model.talker.code_predictor.lm_head):
    h.register_forward_hook(hook(i))

tensors = {}
text = "안녕하세요, 저는 가상 유튜버예요. 오늘도 즐겁게 이야기해요!"
instruct = "A bright, cheerful young woman's voice, slightly high-pitched, speaking clearly and warmly."
input_ids = tok(f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n")
instruct_ids = tok(f"<|im_start|>user\n{instruct}<|im_end|>\n")
t1 = time.time()
with torch.no_grad():
    codes, _ = model.generate(input_ids=[input_ids], instruct_ids=[instruct_ids], languages=["korean"],
                              non_streaming_mode=True, do_sample=False, subtalker_dosample=False,
                              max_new_tokens=max_new, repetition_penalty=1.05)
print("generate", time.time() - t1, codes[0].shape, file=sys.stderr)
name = "design_ko"
tensors[f"{name}.input_ids"] = input_ids[0].to(torch.int64)
tensors[f"{name}.embeds"] = captured["inputs_embeds"][0]
tensors[f"{name}.trailing"] = captured["trailing"][0]
tensors[f"{name}.tts_pad"] = captured["tts_pad"].reshape(-1)
tensors[f"{name}.codes"] = codes[0].to(torch.int64)
for i in sorted(heads):
    tensors[f"{name}.head{i}"] = heads[i]
with torch.no_grad():
    o = model.talker.model(inputs_embeds=captured["inputs_embeds"], output_hidden_states=True, use_cache=False)
    for i, h in enumerate(o.hidden_states):
        if i % 4 == 0 or i == len(o.hidden_states) - 1:
            tensors[f"{name}.hidden{i}"] = h[0]
    tensors[f"{name}.logits0"] = model.talker.codec_head(o.last_hidden_state[:, -1])[0]
save_file({k: v.detach().clone().contiguous() for k, v in tensors.items()}, out)
print("saved", out, len(tensors), file=sys.stderr)
