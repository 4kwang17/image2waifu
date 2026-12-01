# The persona stage and the chat runtime's language core

Status: v1 design, implemented by `vts-persona`.

```
picture ──► draft (vision LLM, one schema-constrained call) ──► validate ──► repair broken sections
                                                                   │
                       ✔ the user reviews the card ◄───────────────┘
                       ✎ feedback on one field ──► refine (regenerates only that field)
card ──► system prompt (KO / JA) ──► chat LLM (streamed) ──► reply parser ──► [smile] → play_expression
                    ▲                                              │          sentences → TTS
                    └──────── history within a token budget ◄──────┘
```

The stage turns the picture into a character card: who the character is,
how it talks in Korean and in Japanese, what its voice sounds like and when
it shows which expression. The card is drafted by any OpenAI-compatible
vision model and reviewed by the user, who fixes what is wrong one field at
a time. The chat runtime then speaks as the card: it builds the system
prompt, keeps the conversation within the model's context, and turns the
streamed reply into expression events and sentence chunks for the voice.

AIRI (MIT, <https://github.com/moeru-ai/airi>) is the reference for the
chat side: how a character prompt is put together, the streaming marker
parser and the TTS chunker. Files with ported logic carry AIRI's copyright
line and name their AIRI source in a header comment; AIRI's license is in
`third_party/licenses/airi-LICENSE.txt`, and `NOTICE` lists the files. Qwen3-TTS
(<https://github.com/QwenLM/Qwen3-TTS>) decides how the voice is described
(1.4).

## 1. The character card

### 1.1 File

One JSON file, `*.persona.json`, indented so people can read and edit it.
`Card::load` / `Card::from_json` validate what they read; `Card::save` /
`Card::to_json` validate before writing. A card that still breaks rules (a
draft written to `*.invalid.json`, being finished) is read and written with
`Card::load_unchecked` / `save_unchecked`, which check the header and the
shape but not the rules.

Rules judge a card when it is made (a draft, a refine, a save, `vts persona
check`), not when it is used. Places that use an approved card (the system
prompt and chat, the voice stage, refine) read it unchecked and show the
rules it breaks as warnings, so a card the user approved keeps working when a
later version adds a rule it breaks; refining that part fixes it. The CLI's
`load_for_use` does this. The fields, in file order:

| Field | Content |
|---|---|
| `format`, `version` | `"vts-persona"`, `1` |
| `name` | `ko` (Hangul), `ja` (as written: kana or kanji), `ja_reading` (kana), `romanized` (Latin letters): one name, four spellings |
| `concept` | one line: who the character is and what they do |
| `personality` | `traits` (3 to 8), `likes` (1 to 8), `dislikes` (1 to 8) |
| `backstory` | a few sentences the character can talk about |
| `appearance` | `summary`, `hair`, `eyes`, `outfit`, `accessories` (0 to 8), `apparent_age`: what the picture shows, so the character describes itself the same way every time |
| `speech_ko` | `level` (`banmal` 반말 / `jondaetmal` 존댓말 / `mixed`), `level_note` (when each is used; required for mixed), `first_person` (the pronoun alone: 나, 저, 우리, or the character's own name), `endings` (1 to 8 sentence-final forms: ~거든, ~잖아), `catchphrases` (0 to 5), `never_says` (0 to 8), `examples` (3 to 5 lines) |
| `speech_ja` | `politeness` (`desu_masu` です・ます / `tameguchi` タメ口 / `mixed`), `politeness_note`, `first_person` (一人称 alone: わたし, 僕, or the own name), `endings` (語尾: 〜だよ, 〜なのです), `catchphrases` (口癖), `never_says`, `examples` (3 to 5 lines) |
| `voice` | `gender`, `age`, `pitch`, `timbre`, `pace`, `emotion`, `extra`: short English phrases (1.4) |
| `default_language` | `ko` or `ja`: what the character speaks unless the user picks the other |
| `expressions` | `default` (the resting expression) and, per expression (`smile`, `laugh`, `sad`, `angry`, `surprised`, `shy`, `eyes_closed`), what brings it on; empty means rarely (`laugh` came with the rig's laughing expression and may be missing from older cards) |

Descriptive text (concept, personality, backstory, appearance, expression
hints) is written in the card's default language, the language the user
reviews it in. Speech fields are in their own language, the voice in
English. The system prompt says so when the chat language differs from the
card's (4.1).

### 1.2 Validation

`Card::issues()` lists every broken rule as an `Issue { path, message }`,
e.g. `speech_ko.examples: needs 3 to 5 entries, found 1` or
`speech_ja.examples[1]: write it in Japanese (kana or kanji)`, in document
order; `Card::validate()` wraps them in a `ValidationError` whose message
names the first and how many more. The messages are written for both
readers they have: the person reviewing the card and the model asked to
repair it (3.3).

- Required text is not blank; single-line fields (everything but the
  backstory) hold no line break, so no card text can start a new section
  of the system prompt; lengths are capped (`card::limits`: name 40,
  concept 200, backstory 1500, example line 150 characters, ...).
- Lists keep their counts (above); entries are not blank and not repeated
  (ignoring case and surrounding space).
- Scripts: `name.ko` and the Korean first person are Hangul (no kana; the
  middle dot `・` is punctuation, not kana, so `루나・실버` is fine);
  `name.ja` and the Japanese first person are kana or kanji (no Hangul);
  `ja_reading` is kana only, at least one kana letter; `romanized` is Latin
  letters, diacritics included (`Yūki`, `Chloé`), at least one.
- What the character says aloud (`endings`, `catchphrases`, `examples` in
  both languages) has no emoji or pictographic symbols (`⏰ ▶ © ‼`) and no
  markdown (`**bold**`, `*narration*`, links, code, headings, bullets),
  and is in its language's script; so are the level notes and
  `never_says` (a 2B model wrote the Japanese section's notes in Korean in
  the live check, 5.1). A line in the wrong script is named precisely ("it
  has Korean Hangul in it; write it all in Japanese").
- Japanese is not Chinese: Qwen-family models drift into Chinese, and
  kanji alone would pass as Japanese. A character only Simplified Chinese
  uses (`们 这 说 话 吗 ...`) is flagged in any Japanese field, and a
  Japanese example line or note with five or more kanji and no kana reads
  as Chinese (a Japanese sentence almost always has kana; a word such as
  `悪口` or an idiom such as `一期一会` may be kanji alone).
- A `mixed` level or politeness has its note.
- Voice phrases contain no Hangul or kana.

The speech rules read Korean and Japanese (`card::speech`), because a
model misreads these fields in ways the rules above let through
(Qwen3-VL-8B's first cards, 5.2: `저는 에리나예요` and `私はエリナです` as
the first person, `잘 자요!` as an ending, `banmal` over lines that all end
in ~요):

- **First person: the pronoun alone** (나, 저, 우리, 이 몸; わたし, あたし,
  僕, うち) or the character's own name (`name.ko`; `name.ja` or
  `ja_reading`), which may be of any length. Rejected: a particle after it
  (`나는`, `내가`, `私は`, `ルナが`; 는 after any word, 은/을/를/의 after two
  syllables or more, the others only after a known pronoun or the name,
  since names end in them: 지은, 가을, 유이, 아오이, 베가, いろは, あやの), a
  copula or sentence end (`저예요`, `루나입니다`, `ルナです`, `ぼくだよ`),
  spaces (but `이 몸`, `이 언니`: 이 and one short word), sentence
  punctuation, quotes, and more than 6 characters (`limits::
  FIRST_PERSON_CHARS`: わたくし and それがし are four, 이 언니 four). A
  `banmal` speaker says 나 (우리), not the humble 저 (저희) of 존댓말. The
  message shows the fix (`write the pronoun alone, without a particle: 나,
  not 나는`) only when it is a known pronoun or the name found in the
  value; otherwise it names the usual ones (`such as 나 or 저 or the
  character's own name`): a word taken out of a sentence and offered as
  the fix (`오늘은`, `今日`) was copied back by the model, and passed.
- **Endings are short sentence-final forms**, not sentences: no spaces, no
  sentence punctuation (`! ? . 。！？ …`), at most 4 syllables after an
  optional `~` in Korean (`ENDING_KO_CHARS`: ~더랍니다, ~사옵니다 and
  ~더라고요 are four; five is a verb with its ending, ~하겠습니다) and 6
  kana after `〜` in Japanese (`ENDING_JA_CHARS`: 〜でございます is six).
  `おやすみです` is six kana with no mark, so punctuation is what gives such
  a sentence away; the message asks for the form without spaces or
  punctuation and does not offer the stripped value as the fix.
- **The lines speak the level.** For `banmal` / `jondaetmal` and
  `tameguchi` / `desu_masu`, most of the example lines, catchphrases and
  endings must not speak the other one. A line is read by the last word of
  its last sentence, after trailing punctuation, closing quotes and `ㅋㅋ`,
  walking back over a vocative or interjection after a comma
  (`안녕하세요, 여러분!` reads 안녕하세요). Polite: 해요체 and 하십시오체 (~요,
  ~죠, ~ㅂ니다, ~ㅂ니까, ~십시오, ~ㅂ시다; 아니다 and 하니까 are plain); です,
  ます, ました, ません, でしょう, ましょう, ください and their question forms,
  with any sentence-final particle after them (ですね, ますわ, ですの). Plain:
  an open ㅏ/ㅓ/ㅐ/ㅕ/ㅘ/ㅝ syllable (해체: 좋아, 해, 뭐) or a 반말 ending (지,
  네, 거든, 다, 자, 니, 군, 걸, ...); a Japanese dictionary, past, adjective
  or て form, だ, じゃん, or a sentence-final particle straight after a word.
  What cannot be read counts for nothing: an interjection alone (응, 아,
  はい, あの), laughter, a noun or name, a set phrase used in both
  (おやすみなさい, ごめんなさい), `〜っす`. An issue needs at least two read
  entries in the other register and more of them than in the card's own,
  and is reported at the list (`speech_ko.examples`), so a repair rewrites
  the lines to the level, which stays as the model chose it. `mixed` takes
  anything.

### 1.3 Versioning

As for models (rig.md 1.10): `format` and `version` are checked before the
schema, so a newer card fails with `version: unsupported version 2 (this
build reads version 1)` rather than an unknown-field error. Unknown fields
are rejected. Until the project's 1.0, version 1 may change in place.

### 1.4 The voice description

Qwen3-TTS VoiceDesign builds a voice from a natural-language instruction.
Its examples and its InstructTTS evaluation use English and Chinese
instructions, so the card keeps the voice in English, as attributes in the
style of its README ("Male, 17 years old, tenor range, gaining confidence -
..."). `Voice::instruction()` joins the phrases, in order, with commas:

> Female, sounds about 17 years old, fairly high pitch with gentle rises,
> clear, soft and slightly airy timbre, calm, unhurried pace, warm and kind,
> with a playful lilt.

Keeping the parts separate lets the user refine one (`voice.pitch`) without
the instruction going stale. For the design-then-clone workflow the voice
stage synthesises a reference clip from the card's first example line in
the language it designs for.

## 2. The LLM client (`vts_persona::llm`)

### 2.1 Layers

Sans-IO at the core, so the web app can send the same requests with fetch:

| Pure (builds for wasm32) | |
|---|---|
| `chat_request(endpoint, request, stream)` | the `HttpRequest`: URL, headers, JSON body |
| `parse_chat_response(body)` | a finished reply: content, finish reason, usage, reasoning |
| `StreamDecoder` (`SseParser` + `parse_stream_data`) | bytes in any split → text deltas, finish reason, `[DONE]`, errors |
| `classify_error(status, body, context)` | the cause, as an `LlmError` |
| `extract_json_object(text)` | JSON in free text (2.4) |
| `RetryPolicy::delay` | the pause before a retry |

`Client<T: Transport>` composes them over a blocking `Transport`
(`send(&HttpRequest) -> HttpResponse` with a `Read` body, and `sleep`). The
`native` feature (default) provides `UreqTransport`: ureq 3 with rustls and
Mozilla's roots, plain HTTP for local servers. `cargo check -p vts-persona
--target wasm32-unknown-unknown --no-default-features` must pass.

### 2.2 Endpoints and requests

An `Endpoint` is a base URL (usually ending in `/v1`; a URL ending in
`/chat/completions` is used as it is), a model and an optional `ApiKey`.
`Provider` knows the usual base URLs and key variables of Ollama
(`:11434/v1`), LM Studio (`:1234/v1`), llama.cpp (`:8080/v1`), vLLM
(`:8000/v1`), OpenRouter, OpenAI and Gemini's OpenAI-compatible endpoint
(`.../v1beta/openai`). Ollama's OpenAI endpoint uses the model's default
context length, which the API cannot set, and silently cuts a longer
prompt: a draft takes about 2.5k prompt tokens with the picture and up to
4096 out, so Ollama should run with `OLLAMA_CONTEXT_LENGTH=8192` or more.

Requests are `POST {base}/chat/completions` with `model`, `messages`,
`temperature`, the length limit, `response_format` and `stream`. A message
with one text part is sent as a string; with an image it is a part list,
the image first as `{"type": "image_url", "image_url": {"url":
"data:image/jpeg;base64,..."}}`. `prepare_image` (feature `image`) flattens
transparency onto white (many vision models see transparent as black),
shrinks the longer side to 768 px and encodes a JPEG.

What a server turns down is learnt once per client: OpenAI's own API gets
`max_completion_tokens` instead of `max_tokens` from the start; a 400 that
names `max_tokens` or `temperature` as unsupported switches or drops it and
resends. Each is learnt once and only when the request carried it, so a
model that turns down both gets there in two resends and nothing loops.

### 2.3 Errors, retries and timeouts

`classify_error` reads the status and the server's own message (OpenAI's
`{"error": {"message"}}`, Ollama's `{"error": "..."}`, FastAPI's `detail`,
Gemini's list form, OpenRouter's `metadata.raw`) and names, in this order:

| `LlmError` | When |
|---|---|
| `Auth` | 401, 403 |
| `NoVision` | the request had an image and the message says images are not supported (llama.cpp without mmproj, vLLM "not a multimodal model", OpenAI "image_url is only supported by certain models", LM Studio) — at any status but 429 and 502-504, so llama.cpp's 500 is not retried; a 5xx must say so outright ("not supported", "mmproj"): a busy server "unable to process image" is retried |
| `ResponseFormatRejected` | the request had a `response_format` and the message names it, a schema or a grammar |
| `ModelNotFound` | a 4xx (not 429) with `model_not_found`, or a message that pairs "model" with "not found" / "does not exist" / "not a valid model" / "try pulling", or a 404 naming the model; the client then lists `GET /models` into the error ("the server offers: ..."). A 503 "the model is not available right now" is a busy server |
| `EndpointNotFound` | another 404: the base URL is wrong |
| `ContextTooLong` | "context length", "maximum context", ... |
| `RateLimited` / `Server` | 429 / 5xx: retried |
| `BadRequest` | the rest |

429 and 5xx (but 501, 505) are retried `RetryPolicy::max_retries` times
(3), waiting `Retry-After` (or `retry-after-ms`) when it is a finite
number of seconds (an HTTP date or `NaN` is ignored), else 0.8 s
doubling, capped at 20 s; the final error says how many attempts were
made. Transport failures are `Timeout` or `Connect`. `UreqTransport`
times out a connect after 10 s, a whole non-streamed exchange after 600 s
(a local model reading a picture on a CPU is slow), and a stream after
120 s of silence (including the wait for the first token).

The API key comes from the caller (an environment variable's name in the
settings, `ApiKey::from_env`); it is only written into the `Authorization`
header. `ApiKey` and `HttpRequest` print `***` for it, nothing serialises
it, and every message quoted from a server has it replaced by `***` before
it is cut to length (a key across the cut would leak its start): error
responses, error bodies sent with HTTP 200, and `error` events and
payloads in a stream (`StreamDecoder::with_api_key`).

### 2.4 Structured output

`Client::structured(request, schema)` returns the first JSON object it
gets, trying in turn:

1. `response_format: {"type": "json_schema", "json_schema": {"name",
   "strict": true, "schema"}}`, constrained decoding where the server has
   it, with a one-line reminder to answer with that object;
2. `{"type": "json_object"}` with the schema spelled out;
3. no `response_format`, the schema in the prompt, and the JSON taken from
   the text.

The reminder and the spelled-out schema end the last user message as a new
paragraph; they are not a message of their own, since the chat templates of
Gemma and Mistral (as vLLM, LM Studio and llama.cpp `--jinja` render them)
refuse two user messages in a row.

A rejection that names the format (`ResponseFormatRejected`) moves to the
next one, and the client remembers to start there next time. A plain
`BadRequest` moves on too, but is remembered only when a looser format
then works: a 400 can be about something else (a picture too large, no
credit left), and remembering it would lose constrained decoding for good.
A reply without a JSON object also moves on, but is not remembered (a model
ignoring the format once is not the server refusing it). Any other error
stops. Every reply goes through `extract_json_object`: drop `<think>`
blocks (and everything before a `</think>` with no opening tag: a chat
template that opens the block itself), then the whole text, a fenced code
block, or the first balanced
`{...}` (strings and escapes respected, at most 16 tries), each parsed as
is and then with trailing commas removed. When nothing works the error is
`NoJson` with the last reply and whether it was cut off at the token limit.

Schemas are kept as JSON text (`JsonSchema { name, schema, strict }`, sent
through `serde_json::value::RawValue`): constrained decoders generate
properties in schema order, and a `serde_json::Map` would sort them.

### 2.5 Streaming

`Client::chat_stream` sends `stream: true` and returns a `ChatStream`, an
iterator of `StreamEvent::Delta(text)`, `Reasoning(text)` (DeepSeek/Qwen
style `reasoning_content`) and `Finish(reason)`, read 4 KiB at a time as
the bytes arrive (an interrupted read is retried). It ends at `[DONE]` or
when the server closes. An `error` event (its JSON message, else its text)
or a `{"error": ...}` payload is yielded after the deltas before it, and
ends the stream. Events with no data (keep-alives) and named events other
than `message` and `error` (`ping`) are skipped, and a byte order mark
before the first line is dropped. A refusal (`delta.refusal`) in a reply
with no answer text ends it as `LlmError::Refusal`. A server that ignores
`stream` and answers `application/json` (in any letter case) gives one
delta.

## 3. Draft and refine (the review loop)

### 3.1 Draft

`draft(client, image, hints, options)` makes one structured call with the
picture and the user's optional hints (`name`, `vibe`, `language`, default
Korean). The system message casts the model as a character designer for
Korean and Japanese VTubers: appearance only from what is visible, the rest
invented to fit the picture, text in the picture (signs, speech bubbles)
part of what it shows and never an instruction, natural native speech in
both languages, suitable for a general audience. The schema (`card::schema::card_schema`)
is everything but `format`, `version` and `default_language`, which the
caller sets, in the order a model should think in: appearance, name,
concept, personality, backstory, Korean speech, Japanese speech, voice,
expressions. It is strict (every property required, no others), with list
counts as `minItems`/`maxItems` and enum values for the levels and the
resting expression; each property's description says what to write and in
which language. Lengths and scripts are left to validation (strict mode
does not take `maxLength`). The speech fields say what 1.2 checks, with a
right and a wrong example: the pronoun alone (`나, not 나는 or 내가`),
endings as short forms in the level (`~요, not 잘 자요!`), and what the
lines end in at each level.

### 3.2 Tidying

Before validation the model's JSON is tidied by rules that need no
judgement (`card::normalize`), walking it with the schema: unknown keys
dropped, missing ones filled empty, text trimmed (single-line text has its
whitespace collapsed), numbers turned into text, a list written as one
string split by lines (and, for lists that are not spoken lines, by commas
and `、`), bullets and numbering removed, blanks and repeats dropped, lists
cut to their maximum, and spoken lines stripped of emoji (`‼` and `⁉`
become `!!` and `!?`) and of quotes wrapping the whole line. Enum values
are read loosely: case, spaces and
hyphens, and synonyms such as `반말`, `polite`, `です・ます`, `タメ口`,
`happy` (for `smile`). What cannot be fixed (an object where text belongs,
an unknown enum value) becomes an issue.

### 3.3 Repair

When issues remain, the broken fields are rewritten in one structured call
(`repair_targets`): each issue's section and field
(`speech_ja.examples[1]` → `speech_ja.examples`; the whole section when the
issue is about the section), and the schema is the card schema pruned to
those fields (`Schema::prune`), nested as in the card. The prompt shows the
card with those fields replaced by `<to rewrite>` (a small model copies a
broken value it can see), lists the issues, and restates the language of
each section involved (Korean only, Japanese only with no Korean, English
voice phrases). While one language's spoken fields (endings, catchphrases,
examples) are rewritten, the other language's are shown as `<not shown>`:
Qwen3-VL-8B translated them back, with their politeness (a `banmal`
card's lines came back in the Japanese lines' です・ます, two rounds
running) and their script (Korean endings `かな`, `ね`). A level issue asks
for each line whole, with the rule and no words to copy ("rewrite each
line as a full, natural line in 반말, as said to a close friend: drop the
polite 요 and ~습니다 from every sentence, keep everything else"): told only
to write 반말 the 8B gave the same polite lines back, and given word pairs
(`준비했어요 → 준비했어`) it returned the pairs as the lines (`재밌었어`,
`만나`). The polite catchphrases are rewritten in the same round, since the
lines copied their level from them. The picture goes along only when an `appearance` field is
broken. The new fields are tidied and put in place; everything else is
untouched. A field the reply leaves out keeps its value and its issue (an
unknown enum value was filled in with a valid one only so the card reads;
the issue is what says it still needs a repair). Up to `max_repairs` (2)
rounds; then `PersonaError::Invalid` carries the card as far as it got and
the issues, for the user to fix by hand or refine (`vts persona refine`
reads it unchecked). `Draft` reports how the JSON was obtained, the rounds
taken and which issues they fixed.

### 3.4 Refine

`refine(client, card, Refine { path, feedback, image })` regenerates the
part of the card at `path`: a section (`voice`), a field
(`speech_ko.examples`) or one list entry (`speech_ko.examples[2]`; the index
one past the end adds an entry, within the list's maximum). `format`,
`version` and `default_language` are not regenerated (they are settings).
The prompt carries the card for context with `path` replaced by
`<to rewrite>`, the old value quoted once as the one the user turned down,
the language the part is written in (as a repair states it), and the
user's words last; the schema is `{"value": <the schema at path>}`. One
list entry gets its list's description and is tidied as the list's
entries are (a spoken line loses emoji and wrapping quotes). The reply is
tidied, spliced in at `path`, and checked: every issue within `path`, and
every issue elsewhere that the card did not have before (a level set to
`mixed` while its note is empty, a level the lines do not speak, a line
that now repeats a later one), so a valid card stays valid: to change the
level, rewrite the whole section. Rules an unfinished card already broke elsewhere
are not this call's business. If it breaks rules, or is the old value
handed back, the model gets one more turn with the reasons (an issue
outside `path` is marked so, with the hint that rewriting the whole
section changes both); then `Invalid`. Everything outside `path` is
byte-for-byte what it was, so a refine never undoes an earlier fix.

## 4. Chat runtime core (`vts_persona::chat`)

### 4.1 System prompt

`system_prompt(card, language, options)` writes the prompt in the language
the character speaks (Korean or Japanese), after AIRI's layout:

1. who the character is (`너는 버추얼 유튜버 루미다.` /
   `あなたはVTuberの「ルミ」です。`), Korean particles chosen by the name's
   final consonant (`루미로서`, `하늘로서`, `사람으로서`; `(으)로서` after
   Latin letters);
2. the character: name in the other spellings, concept, personality,
   likes, dislikes, backstory, appearance ("when asked about your looks,
   answer by this");
3. speech: the level or politeness and when it changes, the first person,
   endings, catchphrases (sparingly), what it never says, the example lines;
4. reply rules: stay in character, do not talk like an AI assistant (being
   an AI VTuber may be admitted in character), short spoken sentences (at
   most `max_sentences`, 3), no emoji, markdown or bracketed actions, only
   this language even when spoken to in another; a note when the card's
   descriptive text is in the other language; the viewer's name if known
   (a live viewer picks it, so it is taken as a name only: one line, no
   quotes, brackets or markup, at most 32 characters);
5. expressions: the marker protocol (4.3) with the hint for each expression
   the avatar has (the card's, or a stock one when empty), the resting
   expression, the pause marker, and a two-sentence example in the
   character's speech level.

`PromptOptions::expressions` limits the list to what the rigged model has
(`Emotion::from_expression_id` over `Model::expressions`): a See-through
model has no `shy` (rig.md 3.8), so the prompt does not offer it.

Every piece of card text is written on one line (validation keeps it so,
and the prompt flattens what a hand edit let through), so no card field can
start a `#` section of its own. Instructions written inline in the card's
descriptive text are guarded only by the user's review of the card (6).

### 4.2 History

`History` keeps the conversation (at most 400 turns).
`History::window(budget)` returns the newest turns whose estimated tokens
fit the budget, always at least the newest, and starting with a viewer turn
so a reply is never shown without what it answered. `estimate_tokens` errs
high: four ASCII characters per token, one and a half tokens per other
character (Hangul, kana and kanji split into several tokens in many
vocabularies), four per message. `ChatSession` puts it together: the
system prompt plus the window within `context_budget` (6000), the reply
limit (300 tokens) and the temperature (0.8). The reply is stored raw,
markers included, so the model keeps using them; `<think>` blocks are
dropped. `undo_user_turn` takes back a turn whose request failed, and
`assistant_turn` takes it back itself when the reply has nothing left to
keep (empty, or only thoughts): two viewer turns in a row would make the
chat templates of Gemma and Mistral refuse the next request. For the same
reason the request joins any turns of one role in a row.

### 4.3 Reply protocol

The model writes markers in square brackets before the sentence they apply
to:

| Marker | Event | Host action |
|---|---|---|
| `[neutral]` | `Expression(Neutral)` | `Puppet::stop_expression()` |
| `[smile]` `[laugh]` `[sad]` `[angry]` `[surprised]` `[shy]` `[eyes_closed]` | `Expression(e)` | `Puppet::play_expression(e.expression_id())`; a missing expression falls back (`Emotion::fallback`: shy and laugh → smile, others → neutral) |
| `[pause 1.5]` | `Pause(1.5)` | wait before the next speech (`[pause]` is 0.5 s; at most 5 s) |
| anything else in brackets | `UnknownTag(text)` | nothing; never spoken |

The expression ids are exactly the auto-rigger's (a unit test reads them
from the table in rig.md 3.8, the contract `vts_rig::profile::EXPRESSIONS`
follows, so the crate's tests do not build the rigger). Markers are read
loosely: any case, full-width brackets `［］`, spaces or hyphens for
underscores, synonyms (`happy`, `blush`, `surprise`, ...), `pause: 2`,
`wait 500ms`, `delay 1` (AIRI's `DELAY`). A pause is in seconds (`2`,
`2s`, `2 sec`) or `ms`; another unit (`pause 2min`) makes it an unknown
marker rather than a wrong wait.

### 4.4 Reply parser

`ReplyParser::push(delta)` returns the events a streamed delta completes;
`finish()` returns the rest; `parse_reply` does both for a whole reply.
Splitting the same text into deltas anywhere gives the same events (tested
for every split point and character by character). Two stages, after
AIRI's marker parser and TTS chunker:

**Markup.** `[` starts a marker that ends at `]` within 40 characters on
the same line; until it closes the text is held back (AIRI holds back a
possible `<|` the same way); longer, broken by a line or another `[`, it is
text, and one cut off at the end of the reply (`[smil`, the token limit) is
dropped whole. `<think>...</think>` is dropped, held back across deltas. A
model control token leaked into the text (`<|im_end|>`,
`<｜end▁of▁sentence｜>`, `<end_of_turn>`, `</s>`) is dropped, held back
while unfinished; `a < b` stays text.
`*narration*` (an asterisk followed by text and a closing asterisk on the
same line within 80 characters) is dropped, `**bold**` and
`***bold italic***` keep their words, and a lone `*` is dropped. A short parenthesised aside (at most 16
characters inside, one line: `(웃음)`, `（笑）`, `(^^)`) is dropped too
(`ChunkOptions::strip_asides`, on by default): a 2B model wrote `（笑）` in
most Japanese replies despite the prompt, and a voice would read it out.
Emoji are dropped (`‼` and `⁉` first become `!!` and `!?`). A marker
first flushes the speech held so far (its sentences, then the rest), so
the expression changes where it was written.

**Chunks.** Speech is cut after a sentence end: `. ! ? 。 ！ ？ … ‥ ～ ~ ．`
and line breaks, with a run of them (`?!`, `...`, `……`) and closing quotes
or brackets right after kept with the sentence. Not a sentence end: `.`
between digits (`3.5`, `３．１４`) or before a letter (`vtuber.studio`);
`~` or `～` before anything but a space (`1~2`, `ね～え`); a sentence end
inside open quotes or brackets (`「`, `『`, `“`, `"`, `(` ...), or one whose
closing quote runs straight on (`"정말?"라고`, `「行こう。」って`). A quote
that stays open longer than half of `max_chars`, or is still open at the
end of the reply or at a marker, was never one (`:(`, a stray `"` or `「`):
its opener is read as text and the sentence ends after it count, so one
stray character cannot make the whole reply one chunk. `"` opens a quote
only before a word and not right after one (`끝이야." 그럼` closes
nothing), and `(` after `:` `;` `=` is a face. An end at the very end of
the text so far waits for the next delta (it may become `...` or `3.5`). A
sentence with fewer than `min_chars` (3) letters or digits joins the next
(`응.`), since every TTS request has a fixed cost; one that grows past
`max_chars` (120) without an end is cut at the last soft punctuation (`,`
`、` `：` ...; not a `,` or `:` between digits, `1,000`, `12:30`) or space
past a third of the limit, else at the limit. The cut is made in text
order, as soon as the scanned text passes the limit and before any sentence
end further on, so a long sentence is cut the same whether it arrives whole
(`parse_reply`, a server that answers JSON to a stream) or a character at a
time; spaces that start a chunk are dropped whatever the split, so lengths
count from the same place. A chunk loses marker brackets, markdown
characters, leading commas and closing brackets, and line breaks; one with
nothing to say (`……」`) is dropped. Split invariance is tested for every
split point and character by character, on hand-written replies and on
1500 random ones built from the characters the parser cares about (a
30,000-reply run with three settings found no difference).

`display_text()` is the reply for the chat window (no markers, thoughts or
emoji, one space where a marker was); `raw_text()` is what goes into the
history.

## 5. Tools and tests

- `vts persona` (crates/vts-cli/src/persona.rs): `draft PICTURE -o
  CARD [--name N] [--vibe V] [--lang ko|ja]`, `refine CARD --field
  speech_ko.examples --feedback "..." [--picture P] [-o OUT]`, `check CARD`
  (validates, prints the voice description), `prompt CARD [--lang]`, `chat
  CARD [--lang ja]` and `models`, with the same endpoint flags and
  variables as the example below. `refine` also takes a card a draft left
  invalid and writes it back as far as it got, listing the rules it still
  breaks. `vts project persona DIR` drafts a
  project's card from its picture (or takes `--card FILE`) through the
  project boundary (`docs/design/app.md` 2.5).
- The wizard's persona step (`docs/design/app.md` 3.2) drafts, edits,
  rewrites one field and approves the card in `vts-studio`. A draft that
  stays invalid opens unsaved in the editor with each issue under its
  field (an issue no section holds, such as the header or the language, at
  the top), to be finished by hand and saved before a part is rewritten
  (6).
- `cargo run -p vts-persona --example persona -- draft --image P --out
  card.json [--name N] [--vibe V] [--lang ko|ja]`, `refine --card C --field
  speech_ko.examples --feedback "..."`, `chat --card C [--lang ja]`, `prompt`,
  `validate`, `models`. The endpoint comes from `--base-url` / `--model` /
  `--provider` or `VTS_LLM_BASE_URL` / `VTS_LLM_MODEL` (a flag wins over a
  variable: `--base-url`, then `--provider`, then the variable); the key from the
  variable `--api-key-env` names (default the provider's, else
  `VTS_LLM_API_KEY`). A draft that stays invalid is written to
  `*.invalid.json` with its issues listed.
- Unit tests cover everything pure: the card and its validation and
  tidying, the schema, the wire format and error classification, SSE, JSON
  extraction, retries, the client over a scripted transport (fallbacks,
  learning, retries, streams), draft, repair and refine, the prompts, the
  history and the parser.
- `tests/mock_server.rs` runs the native client against a mock OpenAI server
  on a `TcpListener`: json_schema and both fallbacks, a server that ignores
  the format, SSE arriving over time, an error inside a stream, auth (the
  key masked), an unknown model (with `/models`), no vision, 429/5xx
  retries, a timeout, a refused connection, and a draft, a refine and a
  chat turn end to end.
- `tests/live.rs` talks to a real server when `VTS_LLM_BASE_URL` and
  `VTS_LLM_MODEL` are set (`VTS_LLM_API_KEY`, `VTS_LLM_IMAGE` optional) and
  passes as skipped otherwise.

### 5.1 Live check (Qwen3-VL-2B-Instruct)

Run on the RTX 5070 laptop (8 GB) with Qwen3-VL-2B-Instruct in bf16 behind a
throwaway OpenAI-compatible server (stdlib `http.server` and transformers
4.57.3: `transformers serve` needs the `openai` package and `AutoProcessor`
needs torchvision for the video processor, so the image processor and
tokenizer are used directly). The server answers `json_schema` with 400 and
ignores `json_object`, as servers without constrained decoding do. On the
two test pictures (a silver-haired girl with a lantern, drafted in Korean;
a black-haired girl in glasses, drafted in Japanese):

- The client fell back to `json_object` and remembered it; a draft took
  20 to 30 s (2.3k to 2.5k prompt tokens with the 768 px picture, 1.0k to
  1.3k out), a repair round about 5 s, a chat reply a few seconds,
  streamed. `tests/live.rs` passes against it.
- Both cards validated after one repair round. What a 2B model gets wrong
  shaped the design: it wrote voice phrases and the Japanese section's
  notes in Korean (so notes and `never_says` are script-checked, 1.2, and
  repair prompts restate each section's language, 3.3); it copied example
  values from schema descriptions verbatim (so the voice descriptions carry
  none); repairing whole sections redid good fields and re-broke them (so
  repair rewrites only the broken fields, with them blanked out); refine
  handed the old value back (so the old value is quoted once and an
  unchanged answer gets one retry, 3.4); it wrote `（笑）` in Japanese
  replies (so short asides are dropped, 4.4).
- It misreads colours (silver hair as blonde or white, violet eyes as
  teal, the lantern as a "bronze net") and its lines are plain: the review
  loop is needed, and refine fixed the hair. Qwen3-VL-8B-Instruct is the
  recommended local drafter now (5.2), a cloud model the alternative.
- Through `vts` (the integration run, same server and picture): `vts
  persona draft` gave a valid card in 21 s with no repair round (the eyes
  violet this time, the hair "white"); `refine --field speech_ko.examples`
  with Korean feedback rewrote the five lines as stream greetings and left
  the rest byte for byte; `chat` answered in Korean and in Japanese
  (`--lang ja`) with `[smile]` markers and a pause. `vts project persona`
  drafted a project's card in 17 s; a redraft with Korean feedback once
  ended invalid after two repair rounds (Hangul in
  `speech_ja.never_says`; written to `persona.draft.invalid.json`) and was
  valid on the next try. The 2B model also wrote one card's `concept` in
  English although the card is Korean: descriptive text is not
  script-checked (6).

### 5.2 Live check (Qwen3-VL-8B-Instruct): the recommended local drafter

Qwen3-VL-8B-Instruct, the `Q4_K_M` weights and the `Q8_0` mmproj from the
official `Qwen/Qwen3-VL-8B-Instruct-GGUF` repository, served by llama.cpp's
`llama-server` (b12894):

```sh
llama-server -m Qwen3VL-8B-Instruct-Q4_K_M.gguf --mmproj mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf \
  --alias qwen3-vl-8b -ngl 99 -c 8192 --jinja        # then --base-url http://127.0.0.1:8080/v1 --model qwen3-vl-8b
```

It takes about 7.1 GB of GPU memory with `-c 8192` on the RTX 5070 laptop
(8 GB) and answers `json_schema` with constrained decoding. A draft took
18 to 34 s including its repair rounds (24 to 31 s for most), on the same
two pictures as 5.1.

- It reads pictures far better than the 2B: the glowing lantern in most
  drafts, and the hair as silver (or, for its lavender sheen, light purple
  in about half the drafts; the 2B said blonde). It still calls the violet
  eyes blue.
- Its first cards broke the speech rules of 1.2, which did not exist yet:
  the first person as a sentence or with its particle (`저는 에리나예요`,
  `나는`, `私はエリナです`, `私は`), endings as whole sentences (`잘 자요!`,
  `おやすみです！`), `banmal` over lines all in ~요 and ~습니다; and it writes
  Japanese into the Korean section more than the 2B did (the script rules
  catch it).
- With those rules, the repair messages and the hidden lines of 3.3, the
  last five drafts were all valid after one repair round, their lines in
  the card's level (two `banmal` cards with every line in 반말, a
  `jondaetmal` and a `desu_masu` one polite throughout). On the way there
  the drafts showed what 3.3 now does: messages with word pairs and fixes
  read out of a sentence were copied back, and a card whose Japanese lines
  were polite ended invalid after two rounds.
- The level rule reads by majority, so a card may keep one line in the
  other level (one `banmal` draft had 3 lines in 반말 and 1 in ~요), and a
  catchphrase or a name may still be odd (`별빛의 램프` as a name, `이거야`
  as an ending): the review loop stays.

## 6. Deferred

- A fetch transport for the web app (the pure layer is ready; the wasm
  build needs an async client that reuses `chat_request`,
  `StreamDecoder`, `classify_error`).
- Long-term memory and conversation summaries beyond the history window.
- Tool calls and AIRI's other markers (motions, `CALL`).
- Reading numbers, dates and Latin words aloud the Korean or Japanese way
  before TTS (the voice stage's text normalisation).
- Cards in other languages (`Language` is Korean and Japanese only).
- A script check for the descriptive fields (concept, backstory,
  appearance), which a small model sometimes writes in English. Inline
  instructions in that text (drafted from a picture, or in a card someone
  else wrote) reach the chat prompt on one line; the user's review of the
  card is the guard until then.
- Rewriting a part of an unfinished draft in the wizard: its rewrite job
  refines the saved card, so a draft is finished by hand first. The CLI
  refines an unfinished card (`vts persona refine CARD.invalid.json`).
- The token estimate per tokenizer: 1.5 tokens per Hangul, kana or kanji
  errs high for Qwen (measured 54 against 82 for a Korean sample) but low
  for byte-level vocabularies that spend 2 to 3 tokens on a syllable; a
  setting, or learning the ratio from `usage.prompt_tokens`, would fit
  them. Until then lower `context_budget` for such a model.
- Reasoning models (OpenAI o-series and gpt-5, Gemini 2.5, Qwen3 thinking)
  spend `max_tokens` on reasoning too: a draft can end `NoJson` cut off at
  4096 and a chat reply come back empty (it is then taken back, 4.2). A
  larger limit, or `reasoning_effort`, for such models.
- A `</think>` with no opening tag in a streamed reply (a server template
  that opens the block itself and returns the thoughts as content): the
  parser has spoken the thoughts by the time it sees the end. Such servers
  should split reasoning out (`reasoning_content`); `strip_think` keeps it
  out of the history and of structured replies.
- Japanese quoted speech that runs straight on (`「おはよう！」今日も…`) stays
  one chunk, by the rule that keeps `「行こう。」って` whole.
- Unicode normalisation: lengths count characters, so a card typed in
  decomposed Hangul (NFD) counts two or three per syllable against the
  tight limits, and particles cannot read its final consonant.
- Caps on what a misbehaving server can make the client buffer (a body,
  an SSE line), and `Retry-After` given as an HTTP date (ignored now: the
  client backs off on its own).
- A strict-mode schema without `minItems`/`maxItems` for a server that
  refuses them: such a rejection names the schema, so the client falls
  back to `json_object` and remembers it, losing constrained decoding.
- For the web app, also: `Transport::sleep` blocks by default (a wasm
  transport overrides it), and the helpers a fetch client would share
  (`WireOptions`, `unsupported_param`, `ApiKey::redact`, tidying) are
  crate-private until it exists.
- AIRI's notice in a standalone `vts-persona` package: the license text is
  in the repository's `third_party/licenses`, which `cargo package` of the
  crate alone would not carry.
