# vtuber-studio

[English](./README.md) | 한국어

**2D 애니 캐릭터 그림 한 장**을 **한국어·일본어로 말하는 AI 버튜버**로 만들어 주는
오픈소스 파이프라인입니다. 완성된 버튜버는 웹 브라우저와 Windows·Ubuntu·macOS
데스크톱 동반자 앱에서 돌아갑니다.

> 상태: 초기 프로토타입입니다. 모든 단계가 실제 그림에서 돌아갑니다. 캐릭터
> 만들기 마법사와 명령줄 모두에서 레이어 분리(See-through, 아직은 외부 Python
> 명령으로 실행), 자동 리깅, 성격(OpenAI 호환 비전 LLM 아무거나), 목소리(Rust로
> 이식한 Qwen3-TTS)를 거칩니다. 리깅한 모델은 데스크톱 뷰어, 데스크톱 동반자,
> 브라우저에서 움직입니다. 캐릭터와 대화하기(목소리와 립싱크가 붙은 채팅)는 다음
> 단계이고, 아직 일반 사용자가 쓸 단계는 아닙니다.

## 파이프라인

각 단계는 결과를 보여 주고 사용자가 확인·수정한 뒤에 다음 단계로 넘어갑니다.
자동 결과가 잘못되면 다음 단계로 넘기지 않고 그 자리에서 고칩니다.

```
그림 ──► 1. 레이어 분리 ──► 2. 자동 리깅 ──► 3. 성격 ──► 4. 목소리 ──► 버튜버
         확산 모델          기하 계산       LLM 아무거나   TTS 모델      웹 + 데스크톱
         (GPU, 한 번)       (ML 없음)       (로컬/클라우드) (한·일)
         ✔ 레이어 확인      ✔ 움직임 확인    ✔ 카드 수정    ✔ 목소리 선택
```

1. **레이어 분리:** 그림을 부위 이름이 붙은 투명 레이어(앞머리, 뒷머리, 얼굴,
   눈, 입, 몸 등)로 나누고, 가려진 부분을 채운 뒤 정면 상반신으로 잘라냅니다.
2. **자동 리깅:** 레이어를 측정해서 눈 깜빡임, 시선, 립싱크, 고개 돌리기
   (약 ±30°), 호흡, 머리카락 흔들림을 붙입니다.
3. **성격:** 비전 LLM이 그림을 보고 캐릭터 카드 초안을 만듭니다. 이름, 성격,
   한국어 말투(반말·존댓말, 말끝 습관), 일본어 말투(1인칭, 어미)까지 정합니다.
   OpenAI 호환 주소면 무엇이든 됩니다. 로컬의 Ollama·LM Studio도, 클라우드도
   됩니다.
4. **목소리:** 글로 쓴 설명으로 목소리를 만들고, 그 목소리를 다시 써서 한국어와
   일본어를 같은 목소리로 말하게 합니다.

3D VRM 아바타는 나중에 두 번째 아바타 방식으로 추가할 예정입니다. 성격과
목소리는 아바타와 분리해 두어서 어느 아바타로든 쓸 수 있습니다.

## Rust로 구현

모든 코드는 Rust로 작성합니다. 브라우저(WebAssembly)와 데스크톱 앱이 렌더러
하나(wgpu)를 공유하고, 모델 추론은 [candle](https://github.com/huggingface/candle)로
합니다. 아래 프로젝트는 실행 시 의존하는 대상이 아니라, 동작 방식을 공부하고
이식하는 참고 자료입니다.

| 참고 프로젝트 | 배우는 것 |
|---|---|
| [See-through](https://github.com/shitagaki-lab/see-through) | 애니 캐릭터 그림 한 장의 레이어 분리. 1단계에서 공개 가중치를 사용 |
| [Iki](https://github.com/zeikar/iki) | 웹용 오픈 2D 리그 형식과 ML 없는 자동 리거 |
| [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) | 한·일 음성 합성, 목소리 디자인·복제. 4단계에서 공개 가중치를 사용 |
| [AIRI](https://github.com/moeru-ai/airi) | LLM 기반 버튜버 앱: 대화, 음성, 데스크톱 동반자 |

| 크레이트 | 역할 |
|---|---|
| `vts-layers` | 레이어 세트(한 캔버스 위의 부위별 RGBA 레이어), 분리 결과 → 부위 변환(원본 그림과 대조), 상반신 자르기 |
| `vts-model` | 모델 형식: 파츠, 모프, 디포머, 물리, 표정을 담은 JSON 파일 하나; 읽기, 쓰기, 검증 |
| `vts-engine` | 모델의 CPU 계산: 파라미터, 디포머, 물리, 대기 모션, 표정, 립싱크 입력; 네이티브와 wasm |
| `vts-rig` | 레이어 세트로부터 자동 리깅: 메시, 아틀라스, 디포머, 모션, 물리, 표정, 접힘 검사와 보고서 |
| `vts-render` | 네이티브와 브라우저(WebGPU, WebGL2)용 wgpu 렌더러, 오프스크린 PNG 렌더 |
| `vts-project` | 캐릭터 프로젝트: 캐릭터마다 폴더 하나에 단계별 결과, 검토 상태, 피드백 기록 |
| `vts-persona` | 캐릭터 카드(한국어·일본어 말투, 목소리 설명), OpenAI 호환 LLM 클라이언트, 초안과 부분 수정, 대화용 언어 처리 |
| `vts-voice` | candle 위의 Qwen3-TTS: 텍스트 토크나이저, 토커, 화자 인코더, 12Hz 코덱; 목소리 디자인과 재사용, 스트리밍 |
| `vts-studio` | 캐릭터 만들기 마법사, 뷰어, 데스크톱 동반자(eframe); 브라우저용 플레이어(WebGPU, WebGL2) |
| `vts` (`crates/vts-cli`) | 명령줄 도구: `layers`, `rig`, `render`, `persona`, `voice`, `project` |

설계 문서: [rig](./docs/design/rig.md)(형식, 엔진, 자동 리거, 렌더러, 뷰어),
[app](./docs/design/app.md)(프로젝트, 마법사, 웹 플레이어),
[persona](./docs/design/persona.md), [voice](./docs/design/voice.md).

## 써 보기

```sh
cargo build --release -p vts-cli -p vts-studio      # vts-studio는 Rust 1.95 필요 (eframe 0.37)
```

- **마법사**: `vts-studio --wizard`로 캐릭터 프로젝트를 만들고 그림 → 레이어 →
  리깅 → 성격 → 목소리를 차례로 거칩니다. 단계마다 결과를 보여 주고, 승인하거나
  조정해서 다시 하거나 피드백을 남길 수 있습니다. `vts-studio --project 폴더
  [--step persona]`로 기존 프로젝트를 엽니다.
- **뷰어와 동반자**: `vts-studio model.vts.json [--companion]`.
- **브라우저**: `cd crates/vts-studio && trunk build --release --offline`으로
  빌드한 `dist/`를 서버에 올리고 `index.html?model=<주소>`를 엽니다(도구와
  자세한 내용은 [app.md 4](./docs/design/app.md)).
- **명령줄**:

```sh
vts layers from-seethrough SEE_THROUGH_출력 layers/       # See-through 출력 변환
vts rig layers/ -o mika.vts.json                          # 자동 리깅과 보고서
vts render mika.vts.json --sheet -o sheet.png             # 검사 포즈; --motion demo -o 폴더/ 로 GIF
export VTS_LLM_BASE_URL=http://127.0.0.1:8080/v1 VTS_LLM_MODEL=qwen3-vl-8b    # llama-server. 또는 --base-url, --model
vts persona draft picture.png -o mika.persona.json        # 비전 LLM이 카드 초안 작성
vts persona refine mika.persona.json --field voice.pitch --feedback "더 낮게"
vts persona chat mika.persona.json --lang ja
vts voice design --card mika.persona.json -o voices/mika.voice.json
vts voice say --voice voices/mika.voice.json --lang ja --text "こんにちは！" -o hello.wav
vts project new mika/ Mika                                # 프로젝트 폴더에서 전부
```

성격 초안에는 비전 모델이 있는 OpenAI 호환 서버가 필요합니다. 로컬의 llama.cpp
`llama-server`, Ollama, LM Studio나 키를 환경 변수에 넣은 클라우드 서비스를 쓰면
됩니다. 로컬 초안 모델로는 Qwen3-VL-8B-Instruct(`Q4_K_M`과 `Q8_0` mmproj, GPU
메모리 약 7GB, 설정은 [persona.md 5.2](./docs/design/persona.md))를 권합니다. 2B
모델도 되지만 고칠 곳이 많습니다.
목소리에는 Hugging Face 캐시에 Qwen3-TTS 체크포인트가 있어야 합니다
(`hf download Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign`, 그리고
`Qwen/Qwen3-TTS-12Hz-0.6B-Base` 또는 `-1.7B-Base`).

## 필요 사양

- **빌드:** Rust 1.88 이상, `vts-studio`는 1.95 이상(eframe 0.37). 리눅스에서는
  목소리 재생용 ALSA 헤더(`libasound2-dev`)
- **캐릭터 만들기:** 레이어 분리용 GPU(See-through, VRAM 8GB 이상 NVIDIA).
  목소리는 CPU에서 거의 실시간으로 돌아갑니다. 1.7B VoiceDesign 모델은 메모리
  약 4.5GB, 0.6B Base 모델은 2.5GB가 필요합니다. NVIDIA GPU에서는(아래처럼
  `--features cuda`로 빌드) 실시간보다 4~5배 빠르고 GPU 메모리를 5GB 넘게 쓰지
  않습니다.
- **버튜버 실행:** WebGL2를 지원하는 최신 브라우저 또는 데스크톱 앱. GPU 필요 없음

### NVIDIA GPU에서 목소리 돌리기

선택 사항입니다. 없으면 모두 CPU에서 돌아갑니다. `vts-cli`와 `vts-studio`의
`cuda` 기능을 켜면 목소리 모델의 GPU 커널을 빌드하는데, 빌드할 때 CUDA 툴킷이
필요합니다.

- 툴킷을 지원하는 NVIDIA 드라이버(CUDA 13.4는 R615 이상. `nvidia-smi`가
  드라이버가 지원하는 가장 새 CUDA 버전을 보여 줍니다). RTX 50 시리즈
  (Blackwell)는 CUDA 12.8 이상이 필요합니다.
- CUDA 툴킷만(NVIDIA의 `cuda-toolkit-13-4` 패키지. 드라이버는 따로 설치합니다),
  그리고 `PATH`에 `nvcc`:

```sh
export PATH=/usr/local/cuda-13.4/bin:$PATH
export CUDA_COMPUTE_CAP=120            # 선택: 내 GPU용으로만 빌드 (120 = RTX 50)
cargo build --release -p vts-cli -p vts-studio --features vts-cli/cuda,vts-studio/cuda
```

GPU 빌드는 GPU가 있으면 GPU를, 없으면 CPU를 씁니다. `--device cpu`(또는
`VTS_DEVICE=cpu`)와 마법사의 "Runs on" 설정으로 고를 수 있습니다. 자세한 내용과
측정값은 [voice.md의 GPU 절](./docs/design/voice.md#gpu)에 있습니다.

## 외부 구성 요소 라이선스

이 저장소는 Apache-2.0입니다. 모델 가중치는 저장소에 들어 있지 않고 처음 쓸 때
내려받으며, 각자의 라이선스를 따릅니다.

| 가중치 | 라이선스 |
|---|---|
| See-through 레이어 분리 | CreativeML OpenRAIL++-M (사용 제한 조항 있음) |
| Qwen3-TTS | Apache-2.0 |

MIT·Apache-2.0 참고 프로젝트에서 이식한 코드는 [NOTICE](./NOTICE)에 고지를
남깁니다.

## 책임 있는 사용

- 권리가 있는 그림만 사용하세요.
- 목소리는 기본적으로 글로 디자인한 목소리를 씁니다. 실제 사람의 목소리는
  본인의 동의가 있을 때만 복제하세요.

## 라이선스

[Apache-2.0](./LICENSE)
