# image2waifu

[English](./README.md) | [한국어](./README.ko.md) | 日本語

**2D アニメキャラクターのイラスト 1 枚**を、**韓国語・日本語で話す AI VTuber** に変えるオープンソースのパイプラインです。できあがった VTuber は、ブラウザと、Windows・Ubuntu・macOS のデスクトップコンパニオンで動きます。

> 状態：初期のプロトタイプです。すべての工程が実際のイラストで動きます。作成ウィザードとコマンドラインのどちらからでも、レイヤー分け（See-through。今のところ外部の Python コマンドとして実行します）、自動リギング、ペルソナ（OpenAI 互換のビジョン LLM ならどれでも）、声（Rust に移植した Qwen3-TTS）を順に行えます。リギングしたモデルは、デスクトップのビューア、デスクトップコンパニオン、ブラウザで動きます。デスクトップではキャラクターと会話できます。文字で入力するか、声で話しかけると（Rust に移植した Whisper。プッシュトゥトークまたは常時聞き取り）、返答がストリーミングされるそばから声に出して答え、リップシンクと表情が付きます。Web アプリ（`vts serve`）なら、会話まで含めたすべてをブラウザで行えます。いちばん手軽な始め方ですが、今のところソースからビルドする必要があり、一般のユーザー向けに配布できる形にはなっていません。

## パイプライン

各工程は結果を表示し、確認と手直しを済ませてから次の工程に進みます。自動処理の結果が悪ければ、次の工程に持ち越さず、その場で直します。

```
イラスト ──► 1. レイヤー分け ──► 2. 自動リギング ──► 3. ペルソナ ───────► 4. 声 ────► VTuber
             拡散モデル          幾何計算のみ        任意の LLM           TTS モデル  Web + デスクトップ
             (GPU、1 回)         (ML なし)           (ローカル/クラウド)  (韓・日)
             ✔ レイヤーを確認    ✔ 動きを確認        ✔ カードを編集       ✔ 声を選ぶ
```

1. **レイヤー分け**：イラストを、役割名の付いた透明レイヤー（前髪、後ろ髪、顔、目、口、体など）に分け、各レイヤーの隠れていた部分を描き足したうえで、正面向きのバストアップに切り抜きます。
2. **自動リギング**：レイヤーを計測してリグを組みます。まばたき、視線、リップシンク、首振り（約 ±30°）、呼吸、髪の揺れが付きます。
3. **ペルソナ**：ビジョン LLM がイラストを見て、キャラクターカードの下書きを作ります。名前と性格に加えて、韓国語の話し方（ため口の 반말 か丁寧な 존댓말 か、文末の癖）と日本語の話し方（一人称、語尾）まで決めます。OpenAI 互換のエンドポイントならどれでも使えます。ローカルの Ollama や LM Studio でも、クラウドのプロバイダーでも構いません。
4. **声**：文章で書いた説明から声をデザインし、その声を使い回すことで、韓国語でも日本語でも同じ声で話します。

そのあとは**会話**です。あなたの言葉（文字で入力するか、声で話して Whisper が聞き取ります）が、キャラクターを演じる LLM に送られます。返答は 1 文書き上がるたびにすぐ読み上げられ、口は聞こえている音に合わせて動き、顔は返答が指定した表情になります。話しかけるかキーを押すとキャラクターはいったん黙り、あなたの発言が割り込みます（咳ばらい程度なら、そのまま話を続けます）。

3D の VRM アバターは、2 つ目のアバター方式としてあとから追加する予定です。ペルソナと声はアバターから切り離してあるので、どちらのアバターでも使えます。

## Rust で実装

すべて Rust で書いています。レンダラーは 1 つ（wgpu）で、ブラウザ（WebAssembly）とデスクトップアプリの両方に使い、モデルの推論は [candle](https://github.com/huggingface/candle) で行います。以下のプロジェクトは実行時の依存先ではなく、考え方を学んで移植するための参考資料です。

| 参考プロジェクト | 学んでいること |
|---|---|
| [See-through](https://github.com/shitagaki-lab/see-through) | アニメキャラクターのイラスト 1 枚からのレイヤー分解。工程 1 で、公開されている重みを使用 |
| [Iki](https://github.com/zeikar/iki) | Web 向けのオープンな 2D リグ形式と、幾何計算だけで動く自動リガー |
| [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) | 韓国語・日本語の音声合成、声のデザイン、声のクローン。工程 4 で、公開されている重みを使用 |
| [AIRI](https://github.com/moeru-ai/airi) | LLM で動く VTuber アプリ（チャット、音声、デスクトップコンパニオン）。音声パイプライン、割り込み、リップシンク |
| [Whisper](https://github.com/openai/whisper) | 音声認識（韓国語、日本語）。公開されている重みでユーザーの声を聞き取る |

| クレート | 役割 |
|---|---|
| `vts-layers` | レイヤーセット（1 つのキャンバス上にある、役割名付きの RGBA レイヤー）。分解結果を役割に対応付け、元のイラストと照合。バストアップの切り抜き |
| `vts-model` | モデル形式：パーツ、モーフ、デフォーマー、物理、表情を収めた JSON ファイル 1 つ。読み込み、保存、検証 |
| `vts-engine` | モデルの CPU 評価：パラメーター、デフォーマー、物理、待機モーション、表情、リップシンク入力。ネイティブと wasm |
| `vts-rig` | レイヤーセットからの自動リガー：メッシュ、アトラス、デフォーマー、モーション、物理、表情、メッシュの折れのチェックとレポート |
| `vts-render` | ネイティブとブラウザ（WebGPU、WebGL2）向けの wgpu レンダラー。オフスクリーンの PNG 出力 |
| `vts-project` | キャラクタープロジェクト：キャラクターごとにフォルダー 1 つ。各工程の結果、レビューの状態、フィードバックの履歴を保存 |
| `vts-persona` | キャラクターカード（韓国語・日本語の話し方、声の説明）、OpenAI 互換の LLM クライアント、下書きと部分修正、会話用の言語処理 |
| `vts-voice` | candle 上の Qwen3-TTS：テキストトークナイザー、talker、話者エンコーダー、12 Hz コーデック。声のデザインと再利用、ストリーミング |
| `vts-stt` | candle 上の Whisper（韓国語、日本語）：ログメルの前処理、エンコーダー、デコーダー。音声区間検出、マイク入力、発話の区切りを見つけるリスナー |
| `vts-live` | 会話：ストリーミングされる LLM の返答を 1 文ずつ読み上げ、割り込み、再生時刻に合わせたリップシンクと表情、音声認識による入力 |
| `vts-studio` | 作成ウィザード、ビューア、話せるデスクトップコンパニオン（eframe）。ブラウザ用プレーヤー（WebGPU、WebGL2） |
| `vts-web` | Web アプリ：自分のパソコンで動くサーバー。ページの案内に沿ってキャラクターを工程ごとに作り、会話できます。パソコンに足りないものも調べて知らせます |
| `vts`（`crates/vts-cli`） | コマンドラインツール：`serve`（Web アプリ）、`layers`、`rig`、`render`、`persona`、`voice`、`listen`、`talk`、`project` |

設計ドキュメント（英語）：[rig](./docs/design/rig.md)（形式、エンジン、自動リガー、レンダラー、ビューア）、[app](./docs/design/app.md)（プロジェクト、ウィザード、Web プレーヤー、コンパニオンとの会話）、[persona](./docs/design/persona.md)、[voice](./docs/design/voice.md)、[stt](./docs/design/stt.md)（音声認識）、[live](./docs/design/live.md)（会話）、[web](./docs/design/web.md)（Web アプリ）。

## 試してみる

いちばん手軽なのは Web アプリです。コマンドを 1 つ実行すれば、あとはブラウザで進められます。

```sh
cargo build --release -p vts-cli                    # NVIDIA GPU があれば --features vts-cli/cuda を追加
(cd crates/vts-studio && trunk build --release --offline)    # 最初の 1 回だけ：ページに表示するプレーヤー
vts serve                                           # http://127.0.0.1:3939/ が開きます
```

名前とイラストを入れると、イラスト → レイヤー → リグ → ペルソナ → 声の順に案内されます。工程ごとに結果が表示され、承認するか作り直すかを選べます。終わったら、文字かマイクでキャラクターと会話できます。**Setup** ページでは、各工程でパソコンにまだ足りないもの（レイヤー分けのツール、言語モデル、声のモデル）と入手方法がわかります。パソコンで動いている Ollama、LM Studio、llama.cpp のサーバーは自動で見つけます。すべて自分のパソコンの中で動き、サーバーは自分のパソコンからの要求にしか応えません。画面の文言は今のところ英語です。詳しくは [web.md](./docs/design/web.md) を、trunk に必要なツールは [app.md 4](./docs/design/app.md) をご覧ください。

デスクトップアプリとコマンドラインでも、同じことをより細かく行えます。

```sh
cargo build --release -p vts-cli -p vts-studio      # vts-studio には Rust 1.95 が必要（eframe 0.37）
```

- **ウィザード**：`vts-studio --wizard` でキャラクタープロジェクトを作り、イラスト → レイヤー → リグ → ペルソナ → 声の順に進みます。工程ごとに結果が表示され、承認する、調整してやり直す、フィードバックを残す、のいずれかを選べます。既存のプロジェクトは `vts-studio --project DIR [--step persona]` で開きます。
- **ビューアとコンパニオン**：`vts-studio model.vts.json [--companion]`。
- **キャラクターと話す**：`vts-studio --companion --project DIR` で、キャラクターが透明なコンパニオンウィンドウに表示され、その下に入力欄が付きます。文字を入力して Enter を押すか、F2（または 🎤 ボタン）を押したまま話して離します（押すとキャラクターはいったん黙り、話した内容が割り込みます）。Esc か新しい発言で、キャラクターは話すのをやめます。⚙ では、LLM サーバー（設定に保存されます。キーは保存しません）、声を動かすデバイス、聞き取り方を設定します。聞き取り方は、プッシュトゥトーク、キャラクターが話している間は聞かない常時聞き取り、ヘッドホン向けの、話しかけると割り込める常時聞き取りの 3 つです。詳しくは [app.md 5](./docs/design/app.md) と [live.md](./docs/design/live.md) をご覧ください。
- **ブラウザ**：`cd crates/vts-studio && trunk build --release --offline` でビルドし、`dist/` を配信して `index.html?model=<url>` を開きます（必要なツールと詳細は [app.md 4](./docs/design/app.md)）。
- **コマンドライン**：

```sh
vts layers from-seethrough SEE_THROUGH_OUTPUT layers/     # See-through の出力を変換
vts rig layers/ -o mika.vts.json                          # 自動リギングとレポート
vts render mika.vts.json --sheet -o sheet.png             # ポーズの確認。GIF にするなら --motion demo -o dir/
export VTS_LLM_BASE_URL=http://127.0.0.1:8080/v1 VTS_LLM_MODEL=qwen3-vl-8b    # llama-server。--base-url、--model でも指定可
vts persona draft picture.png -o mika.persona.json        # ビジョン LLM がカードの下書きを作成
vts persona refine mika.persona.json --field voice.pitch --feedback "もっと低く"
vts persona chat mika.persona.json --lang ja
vts voice design --card mika.persona.json -o voices/mika.voice.json
vts voice say --voice voices/mika.voice.json --lang ja --text "こんにちは！" -o hello.wav
vts project new mika/ Mika                                # ここまでをプロジェクトフォルダーでまとめて行う場合
vts listen question.wav                                   # 音声認識。ファイルを省くとマイク
vts talk --project mika/ --listen ptt                     # ターミナルで会話：文字で入力するか、Enter を押して話す
```

ペルソナの下書きには、ビジョンモデルを載せた OpenAI 互換サーバーが必要です。ローカルなら llama.cpp の `llama-server`、Ollama、LM Studio、クラウドならキーを環境変数に入れたプロバイダーを使えます。ローカルでのおすすめは Qwen3-VL-8B-Instruct です（`Q4_K_M` と `Q8_0` の mmproj。GPU メモリ約 7 GB。セットアップは [persona.md 5.2](./docs/design/persona.md)）。2B クラスのモデルでも動きますが、手直しが増えます。声には、Hugging Face のキャッシュに Qwen3-TTS のチェックポイントが必要です（`hf download Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` と、`Qwen/Qwen3-TTS-12Hz-0.6B-Base` または `-1.7B-Base`）。音声認識には Whisper が必要です（`hf download openai/whisper-small`。GPU があるなら、韓国語には `openai/whisper-large-v3-turbo` のほうが向いています）。

**会話中、何をどこで動かすか**（GPU 8 GB の場合。計測値は [live.md 7](./docs/design/live.md)）：LLM には GPU（またはクラウドのプロバイダー）が必要です。小さなローカル LLM（2〜4B）と一緒なら、声も GPU に載り、余裕で追いつきます。話し終えてから最初の音が出るまで約 3〜4 秒で、そのうち 2.6 秒はテキストを待つ時間です（発話の終わりと判断する 0.6 秒の無音と、CPU 上の Whisper）。8B の LLM（7 GB）と一緒の場合は、声と Whisper を CPU で動かします。このとき声はほぼ実時間の速さなので、文と文の間に間が空きます。クラウドの LLM を使う場合は、声と Whisper を GPU に置いてください（話し終えてから約 1 秒でテキストになります）。

## 必要な環境

- **ビルド**：Rust 1.88 以降。`vts-studio` は 1.95（eframe 0.37）。Linux では、声の再生に ALSA のヘッダー（`libasound2-dev`）が必要です。
- **キャラクターの作成**：レイヤー分けに GPU（See-through。VRAM 8 GB 以上の NVIDIA）。声は CPU でほぼ実時間で動きます。1.7B の VoiceDesign モデルは約 4.5 GB、0.6B の Base モデルは 2.5 GB のメモリを使います。NVIDIA GPU では（下記の `--features cuda` でビルドした場合）、実時間の 4〜5 倍の速さで動き、GPU メモリは 5 GB 未満で済みます。
- **VTuber の実行**：WebGL2 に対応した最近のブラウザ、またはデスクトップアプリ。表示するだけなら GPU は不要です。会話には、LLM（GPU またはクラウドのプロバイダー）、声（CPU でほぼ実時間、または GPU メモリ 2.6 GB）、声で話しかけるならマイクと Whisper（small：メモリ 1.3 GB、ノート PC の CPU で 1 回の発話あたり約 2 秒）が必要です。

### NVIDIA GPU で声を動かす

任意です。なくても、すべて CPU で動きます。`vts-cli` と `vts-studio` の `cuda` フィーチャーを有効にすると、声のモデルと Whisper の GPU カーネルがビルドされます。ビルド時に CUDA ツールキットが必要です。

- ツールキットに対応した新しさの NVIDIA ドライバー（CUDA 13.4 なら R615 以降。ドライバーが対応する最新の CUDA バージョンは `nvidia-smi` で確認できます）。RTX 50 シリーズ（Blackwell）には CUDA 12.8 以降が必要です。
- CUDA ツールキットのみ（NVIDIA の `cuda-toolkit-13-4` パッケージ。ドライバーは別にインストールします）。`nvcc` に `PATH` を通しておきます。

```sh
export PATH=/usr/local/cuda-13.4/bin:$PATH
export CUDA_COMPUTE_CAP=120            # 任意：自分の GPU 向けだけをビルド（120 = RTX 50）
cargo build --release -p vts-cli -p vts-studio --features vts-cli/cuda,vts-studio/cuda
```

GPU 対応のビルドは、GPU があれば GPU を、なければ CPU を使います。`--device cpu`（または `VTS_DEVICE=cpu`）と、ウィザードの「Runs on」設定で切り替えられます。Whisper は、指定しない限り CPU のままです（`--stt-device cuda`）。GPU は LLM と声を優先します。詳細と計測値は [voice.md の GPU の節](./docs/design/voice.md#gpu) と [stt.md](./docs/design/stt.md) にあります。

## サードパーティのライセンス

このリポジトリは Apache-2.0 です。モデルの重みは**含まれていません**。初回の使用時にダウンロードされ、それぞれのライセンスに従います。

| 重み | ライセンス |
|---|---|
| See-through（レイヤー分解） | CreativeML OpenRAIL++-M（用途に基づく制限あり） |
| Qwen3-TTS | Apache-2.0 |
| Whisper（small、large-v3-turbo） | MIT |
| kotoba-whisper-v2.0（任意、日本語） | Apache-2.0 |

MIT または Apache-2.0 の参考プロジェクトから移植したコードは、その表示を [NOTICE](./NOTICE) に残しています。

## 責任ある利用

- 権利を持っているイラストだけを使ってください。
- 声は、標準では文章からデザインします。実在の人物の声をクローンするのは、本人の同意がある場合に限ってください。
- 音声の認識は自分のコンピューター上で行われ、選んだ LLM サーバーに送られるのはテキストだけです。マイクが開くのは聞き取りがオンの間だけで、プッシュトゥトークでは、キーを押している間に話した内容だけが文字に起こされます。

## ライセンス

[Apache-2.0](./LICENSE)
