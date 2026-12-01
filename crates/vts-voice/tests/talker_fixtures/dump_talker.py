"""Dump reference tensors from Qwen3-TTS-12Hz-0.6B-Base (CPU, float32) for
tests/talker_parity.rs: the speaker encoder's mel and embedding of a test
signal, and for three prompts (x-vector Korean streaming, instruction
Japanese non-streaming, auto) the prompt embeddings, every layer's prefill
input, the first logits, the code predictor's 15 head logits of frame 0 and
the greedy codes.

    python -I dump_talker.py <snapshot dir> \
        workspace/out/voice/fixtures/talker_0.6b.safetensors [max_new_tokens=40 \
        [reference.wav "its transcript"]]

With a reference clip it also dumps two in-context (ICL) prompts, streaming
and not, with the reference's codes and speaker embedding.
"""
import math
import sys
import time

import numpy as np
import torch
from safetensors.torch import save_file

from qwen_tts import Qwen3TTSModel

model_dir, out = sys.argv[1], sys.argv[2]
max_new = int(sys.argv[3]) if len(sys.argv) > 3 else 40
# Optional: a 24 kHz reference clip and its transcript for the in-context
# (ICL) cases.
ref_wav = sys.argv[4] if len(sys.argv) > 4 else None
ref_text = sys.argv[5] if len(sys.argv) > 5 else None
torch.set_num_threads(8)
torch.manual_seed(0)

t0 = time.time()
tts = Qwen3TTSModel.from_pretrained(model_dir, dtype=torch.float32, device_map="cpu", attn_implementation="eager")
model = tts.model
print("loaded", time.time() - t0, model.tts_model_type, file=sys.stderr)
tensors = {}

# A speech-like test signal: a gliding harmonic tone with an envelope and a
# little noise, 3 s at 24 kHz.
sr = 24000
n = 3 * sr
t = np.arange(n) / sr
f0 = 180 + 40 * np.sin(2 * math.pi * 0.7 * t)
phase = 2 * math.pi * np.cumsum(f0) / sr
sig = sum((0.6 / k) * np.sin(k * phase) for k in range(1, 8))
env = 0.5 * (1 + np.sin(2 * math.pi * 3.1 * t)) * np.minimum(1, t * 4) * np.minimum(1, (3 - t) * 4)
rng = np.random.default_rng(0)
audio = (0.3 * sig * env + 0.01 * rng.standard_normal(n)).astype(np.float32)
tensors["audio"] = torch.from_numpy(audio)

if model.speaker_encoder is not None:
    from qwen_tts.core.models.modeling_qwen3_tts import mel_spectrogram

    mel = mel_spectrogram(torch.from_numpy(audio).unsqueeze(0), n_fft=1024, num_mels=128, sampling_rate=24000,
                          hop_size=256, win_size=1024, fmin=0, fmax=12000).transpose(1, 2)
    tensors["mel"] = mel[0].contiguous()
    spk = model.extract_speaker_embedding(audio, 24000)
    tensors["speaker_embedding"] = spk.float().contiguous()
else:
    spk = None

captured = {}
orig_generate = model.talker.generate


def capture_generate(*args, **kwargs):
    captured.setdefault("inputs_embeds", kwargs["inputs_embeds"].clone())
    captured.setdefault("trailing", kwargs["trailing_text_hidden"].clone())
    captured.setdefault("tts_pad", kwargs["tts_pad_embed"].clone())
    return orig_generate(*args, **kwargs)


model.talker.generate = capture_generate

# Code predictor head outputs for the first frame.
heads = {}


def hook(i):
    def f(mod, inp, outp):
        if i not in heads:
            heads[i] = outp[0, -1].detach().clone()
    return f


for i, h in enumerate(model.talker.code_predictor.lm_head):
    h.register_forward_hook(hook(i))

text = "안녕하세요, 저는 가상 유튜버예요. 오늘도 즐겁게 이야기해요!"
gen = dict(do_sample=False, subtalker_dosample=False, max_new_tokens=max_new, repetition_penalty=1.05)


def run(name, language, non_streaming, instruct=None, voice_clone=None):
    captured.clear()
    heads.clear()
    input_ids = tts._tokenize_texts([tts._build_assistant_text(text)])
    instruct_ids = None
    if instruct is not None:
        instruct_ids = [tts._tokenize_texts([tts._build_instruct_text(instruct)])[0]]
    t1 = time.time()
    codes, _ = model.generate(input_ids=input_ids, instruct_ids=instruct_ids, languages=[language],
                              voice_clone_prompt=voice_clone, non_streaming_mode=non_streaming, **gen)
    print(name, "generate", time.time() - t1, "frames", codes[0].shape, file=sys.stderr)
    tensors[f"{name}.input_ids"] = input_ids[0][0].to(torch.int64)
    tensors[f"{name}.embeds"] = captured["inputs_embeds"][0].contiguous()
    tensors[f"{name}.trailing"] = captured["trailing"][0].contiguous()
    tensors[f"{name}.tts_pad"] = captured["tts_pad"].reshape(-1).contiguous()
    tensors[f"{name}.codes"] = codes[0].to(torch.int64).contiguous()
    for i in sorted(heads):
        tensors[f"{name}.head{i}"] = heads[i]
    # Prefill hidden states of every layer and the first logits.
    with torch.no_grad():
        o = model.talker.model(inputs_embeds=captured["inputs_embeds"], output_hidden_states=True, use_cache=False)
        for i, h in enumerate(o.hidden_states):
            tensors[f"{name}.hidden{i}"] = h[0].contiguous()
        tensors[f"{name}.logits0"] = model.talker.codec_head(o.last_hidden_state[:, -1])[0].contiguous()


if spk is not None:
    vc = dict(ref_code=[None], ref_spk_embedding=[spk], x_vector_only_mode=[True], icl_mode=[False])
    run("xvec_ko", "korean", False, voice_clone=vc)
run("design_ja", "japanese", True,
    instruct="明るく元気な若い女性の声。少し高めで、はきはきと話す。")
run("auto", "auto", False)

if ref_wav is not None and spk is not None:
    import soundfile as sf

    ref_audio, ref_sr = sf.read(ref_wav, dtype="float32")
    assert ref_sr == 24000
    items = tts.create_voice_clone_prompt(ref_audio=(ref_audio, ref_sr), ref_text=ref_text, x_vector_only_mode=False)
    vc = tts._prompt_items_to_voice_clone_prompt(items)
    tensors["icl.ref_audio"] = torch.from_numpy(ref_audio)
    tensors["icl.ref_codes"] = vc["ref_code"][0].to(torch.int64)
    tensors["icl.speaker_embedding"] = vc["ref_spk_embedding"][0].float()
    ref_ids = [tts._tokenize_texts([tts._build_ref_text(ref_text)])[0]]
    for name, non_streaming in [("icl_ko", False), ("icl_ko_ns", True)]:
        captured.clear()
        heads.clear()
        input_ids = tts._tokenize_texts([tts._build_assistant_text(text)])
        t1 = time.time()
        codes, _ = model.generate(input_ids=input_ids, ref_ids=ref_ids, voice_clone_prompt=vc, languages=["korean"],
                                  non_streaming_mode=non_streaming, **gen)
        print(name, "generate", time.time() - t1, "frames", codes[0].shape, file=sys.stderr)
        tensors[f"{name}.embeds"] = captured["inputs_embeds"][0].contiguous()
        tensors[f"{name}.trailing"] = captured["trailing"][0].contiguous()
        tensors[f"{name}.codes"] = codes[0].to(torch.int64).contiguous()

save_file({k: v.detach().clone().contiguous() for k, v in tensors.items()}, out)
print("saved", out, len(tensors), file=sys.stderr)
