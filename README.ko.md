# image2waifu

[English](./README.md) | 한국어 | [日本語](./README.ja.md)

**2D 애니 캐릭터 그림 한 장**을 **한국어·일본어로 말하는 AI 버튜버**로 만들어 주는
오픈소스 파이프라인입니다. 완성된 버튜버는 웹 브라우저와 Windows·Ubuntu·macOS
데스크톱 동반자 앱에서 돌아갑니다.

> 상태: 초기 프로토타입입니다. 모든 단계가 실제 그림에서 돌아갑니다. 캐릭터
> 만들기 마법사와 명령줄 모두에서 레이어 분리(See-through, 아직은 외부 Python
> 명령으로 실행), 자동 리깅, 성격(OpenAI 호환 비전 LLM 아무거나), 목소리(Rust로
> 이식한 Qwen3-TTS)를 거칩니다. 리깅한 모델은 데스크톱 뷰어, 데스크톱 동반자,
> 브라우저에서 움직입니다. 데스크톱에서는 캐릭터와 대화할 수 있습니다. 글로 쓰거나
> 말로 하면(Rust로 이식한 Whisper, 누르고 말하기 또는 항상 듣기) 답이 스트리밍되는
> 대로 소리 내어 대답하고, 입 모양과 표정이 따라 움직입니다. 웹 앱(`vts serve`)은
> 대화까지 이 모든 과정을 브라우저에서 할 수 있어서 가장 쉽게 시작하는 방법입니다.
> 다만 아직 소스에서 직접 빌드해야 하고, 일반 사용자용으로 포장된 것은 없습니다.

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

그다음은 **대화**입니다. 글로 쓰거나 말로 한 내용(Whisper가 알아듣습니다)이
캐릭터를 연기하는 LLM으로 가고, 답은 문장이 하나 완성될 때마다 바로 소리로
나옵니다. 입은 들리는 소리에 맞춰 움직이고, 얼굴은 답이 고른 표정을 짓습니다.
말을 걸거나 키를 누르면 잠시 멈추고, 한 말이 들리면 그 말에 답합니다(기침
같은 소리였다면 하던 말을 이어 갑니다).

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
| [AIRI](https://github.com/moeru-ai/airi) | LLM 기반 버튜버 앱: 대화, 음성, 데스크톱 동반자. 음성 파이프라인, 끼어들기, 립싱크 |
| [Whisper](https://github.com/openai/whisper) | 한국어·일본어 음성 인식. 공개 가중치로 사용자의 말을 알아들음 |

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
| `vts-stt` | candle 위의 Whisper(한국어, 일본어): 로그 멜 전처리, 인코더, 디코더; 음성 구간 검출, 마이크, 발화를 찾는 리스너 |
| `vts-live` | 대화: 스트리밍되는 LLM 답을 문장마다 바로 말하기, 끼어들기, 재생 시계에 맞춘 립싱크와 표정, 음성 인식 입력 |
| `vts-studio` | 캐릭터 만들기 마법사, 뷰어, 말하는 데스크톱 동반자(eframe); 브라우저용 플레이어(WebGPU, WebGL2) |
| `vts-web` | 웹 앱: 내 컴퓨터에서 도는 서버. 페이지를 따라 캐릭터를 단계별로 만들고 대화하며, 컴퓨터에 아직 없는 것을 찾아 알려 줌 |
| `vts` (`crates/vts-cli`) | 명령줄 도구: `serve`(웹 앱), `layers`, `rig`, `render`, `persona`, `voice`, `listen`, `talk`, `project` |

설계 문서: [rig](./docs/design/rig.md)(형식, 엔진, 자동 리거, 렌더러, 뷰어),
[app](./docs/design/app.md)(프로젝트, 마법사, 웹 플레이어, 동반자와 대화),
[persona](./docs/design/persona.md), [voice](./docs/design/voice.md),
[stt](./docs/design/stt.md)(음성 인식), [live](./docs/design/live.md)(대화),
[web](./docs/design/web.md)(웹 앱).

## 써 보기

가장 쉬운 방법은 웹 앱입니다. 명령 하나를 실행하면 나머지는 브라우저에서 합니다.

```sh
cargo build --release -p vts-cli                    # NVIDIA GPU가 있으면 --features vts-cli/cuda 추가
(cd crates/vts-studio && trunk build --release --offline)    # 한 번만: 페이지에 나오는 플레이어
vts serve                                           # http://127.0.0.1:3939/ 가 열립니다
```

이름과 그림을 넣으면 그림 → 레이어 → 리깅 → 성격 → 목소리 순서로 안내합니다.
단계마다 결과를 보여 주고, 승인하거나 다시 만들 수 있습니다. 다 되면 글이나
마이크로 캐릭터와 대화합니다. **Setup** 페이지는 단계마다 내 컴퓨터에 아직 없는
것(레이어 분리 도구, 언어 모델, 목소리 모델)과 받는 방법을 알려 주고, 내 컴퓨터에
떠 있는 Ollama, LM Studio, llama.cpp 서버는 알아서 찾습니다. 모든 것이 내
컴퓨터에서 돌고, 서버는 내 컴퓨터의 요청에만 답합니다. 화면 글은 아직 영어입니다.
자세한 내용은 [web.md](./docs/design/web.md), trunk에 필요한 도구는
[app.md 4](./docs/design/app.md)를 보세요.

데스크톱 앱과 명령줄로도 같은 일을 더 세밀하게 할 수 있습니다.

```sh
cargo build --release -p vts-cli -p vts-studio      # vts-studio는 Rust 1.95 필요 (eframe 0.37)
```

- **마법사**: `vts-studio --wizard`로 캐릭터 프로젝트를 만들고 그림 → 레이어 →
  리깅 → 성격 → 목소리를 차례로 거칩니다. 단계마다 결과를 보여 주고, 승인하거나
  조정해서 다시 하거나 피드백을 남길 수 있습니다. `vts-studio --project 폴더
  [--step persona]`로 기존 프로젝트를 엽니다.
- **뷰어와 동반자**: `vts-studio model.vts.json [--companion]`.
- **캐릭터와 대화하기**: `vts-studio --companion --project 폴더`로 캐릭터를 투명한
  동반자 창에 띄우고, 그 아래 입력창으로 대화합니다. 글을 쓰고 Enter를 누르거나,
  F2(또는 🎤 버튼)를 누른 채 말하고 떼면 됩니다(누르면 잠시 멈추고, 한 말이
  들리면 끼어듭니다). Esc나 새 말을 걸면 말을 멈춥니다. ⚙에서 LLM 서버(내 설정에
  저장, 키는 저장하지 않음), 목소리를 돌릴 장치, 듣는 방식(누르고 말하기, 항상
  듣기이되 캐릭터가 말하는 동안은 듣지 않기, 헤드폰을 쓸 때 항상 듣기이며 말을
  걸면 끼어들기)을 고릅니다. 자세한 내용은
  [app.md 5](./docs/design/app.md)와 [live.md](./docs/design/live.md)에 있습니다.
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
vts listen question.wav                                   # 음성 인식. 파일이 없으면 마이크
vts talk --project mika/ --listen ptt                     # 터미널에서 대화: 글로 쓰거나 Enter 후 말하기
```

성격 초안에는 비전 모델이 있는 OpenAI 호환 서버가 필요합니다. 로컬의 llama.cpp
`llama-server`, Ollama, LM Studio나 키를 환경 변수에 넣은 클라우드 서비스를 쓰면
됩니다. 로컬 초안 모델로는 Qwen3-VL-8B-Instruct(`Q4_K_M`과 `Q8_0` mmproj, GPU
메모리 약 7GB, 설정은 [persona.md 5.2](./docs/design/persona.md))를 권합니다. 2B
모델도 되지만 고칠 곳이 많습니다.
목소리에는 Hugging Face 캐시에 Qwen3-TTS 체크포인트가 있어야 합니다
(`hf download Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign`, 그리고
`Qwen/Qwen3-TTS-12Hz-0.6B-Base` 또는 `-1.7B-Base`). 음성 인식에는 Whisper가
필요합니다(`hf download openai/whisper-small`. GPU에서는 한국어에
`openai/whisper-large-v3-turbo`가 더 정확합니다).

**대화할 때 무엇을 어디서 돌릴까** (GPU 8GB 기준, 측정값은
[live.md 7](./docs/design/live.md)): LLM은 GPU(또는 클라우드)가 필요합니다. 작은
로컬 LLM(2~4B) 옆에는 목소리도 GPU에 들어가고 여유 있게 따라갑니다(말을 마친 뒤
첫 소리까지 약 3~4초, 그중 2.6초는 글자를 기다리는 시간: 말이 끝났다고 보는 0.6초의
침묵과 CPU의 Whisper). 8B LLM(7GB) 옆에서는 목소리와
Whisper를 CPU에서 돌리며, 이때 목소리는 거의 실시간이라 문장 사이에 쉼이 생깁니다.
클라우드 LLM을 쓰면 목소리와 Whisper를 GPU에 두세요(말을 마친 뒤 약 1초 만에
글자가 나옵니다).

## 필요 사양

- **빌드:** Rust 1.88 이상, `vts-studio`는 1.95 이상(eframe 0.37). 리눅스에서는
  목소리 재생용 ALSA 헤더(`libasound2-dev`)
- **캐릭터 만들기:** 레이어 분리용 GPU(See-through, VRAM 8GB 이상 NVIDIA).
  목소리는 CPU에서 거의 실시간으로 돌아갑니다. 1.7B VoiceDesign 모델은 메모리
  약 4.5GB, 0.6B Base 모델은 2.5GB가 필요합니다. NVIDIA GPU에서는(아래처럼
  `--features cuda`로 빌드) 실시간보다 4~5배 빠르고 GPU 메모리를 5GB 넘게 쓰지
  않습니다.
- **버튜버 실행:** WebGL2를 지원하는 최신 브라우저 또는 데스크톱 앱. 보여 주기만
  하는 데는 GPU가 필요 없습니다. 대화에는 LLM(GPU 또는 클라우드), 목소리(CPU에서
  거의 실시간, 또는 GPU 메모리 2.6GB), 말로 하려면 마이크와 Whisper(small: 메모리
  1.3GB, 노트북 CPU에서 한 번에 약 2초)가 필요합니다.

### NVIDIA GPU에서 목소리 돌리기

선택 사항입니다. 없으면 모두 CPU에서 돌아갑니다. `vts-cli`와 `vts-studio`의
`cuda` 기능을 켜면 목소리 모델과 Whisper의 GPU 커널을 빌드하는데, 빌드할 때 CUDA
툴킷이 필요합니다.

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
`VTS_DEVICE=cpu`)와 마법사의 "Runs on" 설정으로 고를 수 있습니다. Whisper는
따로 요청하지 않으면(`--stt-device cuda`) CPU에 둡니다. GPU는 LLM과 목소리가
먼저입니다. 자세한 내용과 측정값은 [voice.md의 GPU 절](./docs/design/voice.md#gpu)과
[stt.md](./docs/design/stt.md)에 있습니다.

## 외부 구성 요소 라이선스

이 저장소는 Apache-2.0입니다. 모델 가중치는 저장소에 들어 있지 않고 처음 쓸 때
내려받으며, 각자의 라이선스를 따릅니다.

| 가중치 | 라이선스 |
|---|---|
| See-through 레이어 분리 | CreativeML OpenRAIL++-M (사용 제한 조항 있음) |
| Qwen3-TTS | Apache-2.0 |
| Whisper (small, large-v3-turbo) | MIT |
| kotoba-whisper-v2.0 (선택, 일본어) | Apache-2.0 |

MIT·Apache-2.0 참고 프로젝트에서 이식한 코드는 [NOTICE](./NOTICE)에 고지를
남깁니다.

## 책임 있는 사용

- 권리가 있는 그림만 사용하세요.
- 목소리는 기본적으로 글로 디자인한 목소리를 씁니다. 실제 사람의 목소리는
  본인의 동의가 있을 때만 복제하세요.
- 말소리는 내 컴퓨터에서 알아듣고, 내가 고른 LLM 서버로는 글자만 갑니다. 마이크는
  듣기를 켰을 때만 열리고, 누르고 말하기에서는 키를 누르고 있는 동안 한 말만
  글자로 바꿉니다.

## 라이선스

[Apache-2.0](./LICENSE)
