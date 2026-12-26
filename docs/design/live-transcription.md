# Live transcription

Status: for review, 2026-12-26. Nothing here is built, and nothing gets built
until scagood has agreed the interface.

**Goal:** text appears while the person is still talking, as it does on a voice
call with an assistant. This is a second interface beside the OpenAI-style one,
which doesn't change. It serves any client, and is not shaped around one app.

**Every model is offered live, and the client names the one it wants.** There is no
main model and no default, as with files. [The guide](#choosing-a-model) says what
each one costs, so that people can choose.

The main GPU target is AMD ROCm, on a Radeon AI PRO R9700. No number below comes
from that card, which arrives on 2026-12-28.

## The interface

One WebSocket for every model, at the address files already use:

    GET /v1/audio/transcriptions      upgraded to a WebSocket: live
    POST /v1/audio/transcriptions     a finished file, as today

The method tells them apart, so live needs no path of its own. This follows
scagood's choice for tts-api, whose live endpoint is `GET /v1/audio/speech`. A plain
`GET` that doesn't ask for a WebSocket gets 426 and `{"detail": "..."}`. OpenAPI can't
describe a WebSocket, so `/docs` will show the `GET` with a link to its messages.

The first message names the model, in the same form as a file request:
`parakeet-v3`, `whisper-base:int8`. Leaving it out is an error. One endpoint serves
every kind, so changing model changes one word and nothing else.

```
client → {"type":"session.config","model":"parakeet-v3","language":"en"}
server ← {"type":"session.ready","model":"parakeet-v3:fp32","language":"en",
          "sample_rate":16000,"update_ms":500,"streams":false}
client → audio, as binary messages, for as long as the microphone is on
server ← {"type":"speech.start","turn":1,"at_ms":640}
server ← {"type":"text.update","turn":1,"settled":"","tentative":"I want to sea"}
server ← {"type":"text.update","turn":1,"settled":"I want to","tentative":" see the inter"}
server ← {"type":"speech.end","turn":1,"at_ms":2980}
server ← {"type":"turn.done","turn":1,"start_ms":640,"end_ms":2980,
          "text":"I want to see the interface first."}
```

JSON messages are text frames. Audio is binary: raw 16-bit little-endian mono PCM
at 16 kHz, in pieces of any size (20 to 100 ms is sensible). Every `_ms` time counts
from the first audio byte of the connection.

### Client to server

| Message | Meaning |
|---|---|
| `session.config` | Always first. Its fields are below |
| binary | Audio. It may follow `session.config` straight away |
| `input.flush` | End this turn now. For push to talk, or a client that finds turns itself |
| `input.done` | No more audio. The server finishes the turn, sends `turn.done` and closes |

`session.config` takes:

| Field | | Meaning |
|---|---|---|
| `model` | required | Any model in `GET /v1/models` |
| `language` | optional | One the model lists, or it is refused as `unsupported`. `session.ready` repeats it only if the model uses it. Parakeet and today's Whisper don't; [Nemotron](#nemotron-parked) does |
| `update_ms` | optional | How often you would like new text. The server uses the nearest the model can do and says so in `session.ready` |
| `turns` | optional | `"auto"` (the default): the server finds where turns end. `"manual"`: only `input.flush` ends one |
| `silence_ms` | optional | With `"auto"`, the silence that [ends a turn](#where-a-turn-starts-and-ends) |

### Server to client

| Message | Meaning |
|---|---|
| `session.ready` | The settings in force. `streams` says whether the model was built for streaming |
| `speech.start` | Someone started talking. Sent before there is any text |
| `text.update` | The turn's whole text so far, in two parts. Show `settled` followed by `tentative` |
| `speech.end` | The turn is over, and its final text is on its way. Not sent for a pause within a turn |
| `turn.done` | The final text of the turn. This is what a client hands to a language model |
| `input.flushed` | Answers `input.flush`: everything sent before it has had its `turn.done`. Sent even if nobody was talking, so a client never waits for nothing |
| `error` | `{"type":"error","code":...,"message":...}`. A bad message doesn't close the connection. A failed `session.config` does |

Error codes are shared with tts-api: `bad_message`, `not_configured` (audio before
`session.config`), `unknown_model`, `unsupported` (such as a language the model doesn't
have), `busy` and `internal`.

### The rules a client can rely on

1. **`settled` only grows at its end.** It holds whole words, and nothing in it changes
   or disappears before `turn.done`.
2. **`tentative` can change completely** in the next update.
3. **Each update holds the whole turn**, so a client replaces what it shows. A
   missed or repeated update does no harm.
4. **`turn.done` has the last word.** Its text can differ from `settled`, because
   most models hear the whole turn once more ([below](#the-final-text)).
5. **Every turn gets one `turn.done`, in order**, with empty text if it was only a
   cough. The next turn can start before it arrives, so go by `turn`.

### When things go wrong

| What happens | What the client sees |
|---|---|
| The model is still loading, or downloading | Nothing until `session.ready`. Audio sent meanwhile is kept, up to the longest turn, then heard faster than real time |
| Audio before `session.config` | `not_configured`, and that audio is dropped |
| One update fails | Nothing. The next update makes up for it |
| The final text fails | `error` with the `turn`, then `turn.done` with the text so far and `"incomplete":true` |
| The connection drops | The unfinished turn is lost. There is no resuming: a new connection starts again at turn 1 and 0 ms |
| No message of any kind for 60 s | The server closes it, so that dead clients don't use up the limit. A silent microphone still sends audio |
| Someone wants to discard a recording | Send `input.flush` and ignore that `turn.done` |

The socket closes with 1000 after `input.done`, 1008 after a refused `session.config`,
1013 after `busy`, and 1001 when the server stops or the client has gone quiet.

### Why not OpenAI's realtime protocol

- [Its transcription events](https://developers.openai.com/api/docs/guides/realtime-transcription)
  only add text. They can't say "that word was wrong", which every model except
  the streaming ones needs.
- It sends audio as base64 at 24 kHz, and our models hear 16 kHz.
- vLLM and others offer their own variants, so matching one wouldn't make every
  client work.

An adapter could sit in front of this one later, sending only settled text.

### With text to speech

tts-api is getting the same style of connection: the same opening messages, binary
audio, and errors of the same shape. The two services never call each other. The
client joins them, and stops the spoken reply when it sees `speech.start`.

Removing the assistant's own voice from the microphone is the client's job.
Browsers and phones already do it.

### Left out for now

- **Aligners.** They need the finished text.
- **Word times.** They could be added to `turn.done` later without breaking
  anything. scagood is still thinking about both.
- **Who is speaking**, and more than one microphone on a connection.
- **Streaming the text of a finished file.** `POST` could send it piece by piece, as
  OpenAI's can. That is a separate change.

## Choosing a model

Measured on a CPU, on one thread of a 2.1 GHz Xeon, in int8. **None of this is the
R9700.** Whisper was timed on three clips only.

| Model | Delay before a word appears | Cost of each update | Words missed, clear reading | Words missed, meetings |
|---|---|---|---|---|
| `parakeet-v3` | 0.1 to 0.3 s, plus the decode | 0.6 s for 2 s of speech, 1.8 s for 10 s | 1 of 772 | 57 of 1,211 |
| Nemotron streaming (not in the service yet), 320 ms chunks | 0.4 to 0.6 s, plus the decode | 0.2 s, always | 2 of 772 | 301 of 1,211, or 133 with [help](#nemotron-parked) |
| `whisper-base` | not measured | 1.2 s for 2 s, 2.1 s for 10 s | not measured | not measured |
| `whisper-large-v3-turbo` | not measured | 9 s for 2 s, 11 s for 10 s | not measured | not measured |
| Bark, Qwen3-ASR (not in the service yet) | not measured | not measured | not measured | not measured |

- **Delay** is the median wait after the end of a word, reading first and meetings
  second. It leaves out the time the decode itself takes. For Parakeet that was the
  larger part on this CPU: with it, the median rose to 1.4 s and 1.2 s.
- **Clear reading** is 40 LibriSpeech clips. **Meetings** is 100 AMI clips from
  headset microphones: interrupted, mumbled and often quiet. Parakeet's error rate
  was 1.8% and 14.5%. Nemotron's was 2.5% and 32.4%.
- **On a CPU like this one**, Parakeet int8 is usable for short turns, Nemotron keeps
  up at any length, and `whisper-large-v3-turbo` is too slow to feel live. It is still
  offered.

`GET /v1/models` gains `"streams": true` or `false` on each model.

## How each kind of model fits

The [speech engine](asr-engine.md) (#138) gives every model the same
`open_stream()`, which takes audio and returns settled and tentative text. The
endpoint treats every kind alike until the turn ends, when only a rolling model gets
[a final decode](#the-final-text).

| Kind | How it makes live text | What limits it |
|---|---|---|
| **Nemotron streaming** | Takes fixed-size chunks and keeps its own memory of what came before. Its text never changes, but can stop inside a word, so the last word stays tentative until the next one starts. `update_ms` picks the chunk size | Hears only 0.08 to 1.12 s ahead |
| **Parakeet, Bark** | The rolling wrapper | Every decode repeats work |
| **Qwen3-ASR** | The rolling wrapper, given its own earlier text so that it writes only what follows. Qwen's own package streams this way | The language model is the slow part |
| **Whisper** | The rolling wrapper | Processes 30 s every time, however little was said, and silently ignores anything past it |

### The rolling wrapper

For any model that wasn't built for streaming:

1. Keep the audio of the turn. Decode it again every `update_ms`. Never queue: if a
   decode takes longer, the next one starts when it finishes, with all the audio that
   has arrived.
2. **Line the new text up with the settled words**, by the best match of words. What
   comes after the last settled word is the tentative text. Where the two disagree, the
   settled word stays. If they don't line up at all, or the decode comes back empty,
   this decode is ignored and the client keeps what it has.
3. **A word settles when three decodes in a row put it next.** Capitals and punctuation
   don't count when comparing. The newest decode's spelling is the one that settles.
4. **After about 10 s, start a new window at the next pause.** With no pause, cut at the
   quietest gap before 25 s, as files are. The old window is decoded once more and all
   of its text settles. If that decode comes back empty, the text already shown settles
   instead. So no model needs word times, and Whisper never reaches 30 s. The turn's
   audio is still kept for the final text.

**An empty decode never means silence.** Parakeet v3 often returns nothing for a short
clip that has speech in it, above all one that starts inside a word:

| Clips | Came back empty |
|---|---|
| Starting where speech starts, 2 to 6 s (int8, the traces used below) | 18 of 567 |
| Cut at random places in LibriVox, 1 to 6 s (fp32, measured for the AMD work) | 87 of 300 |

So windows start at pauses wherever they can, and an empty answer never clears what is
shown.

Why three, with Parakeet v3 decoding every 0.5 s:

| A word settles after | Wrong words, reading | Wrong words, meetings | Exact text differs | Median wait to settle |
|---|---|---|---|---|
| 2 decodes | 0.5% | 4.1% | 4.4% and 8.1% | 0.7 to 0.8 s |
| **3 decodes** | **0.2%** | **2.6%** | **2.0% and 6.3%** | **1.2 to 1.3 s** |
| 4 decodes | 0.2% | 1.7% | 1.8% and 4.1% | 1.7 to 1.8 s |

"Wrong" compares the settled words with the same model's text for the whole clip,
ignoring capitals and punctuation; "exact text" counts those too. A later decode
contradicted a settled word in 9 of 40 reading clips and 12 of 100 meeting clips. Lining
up handled those without repeating a word. The waits were measured with a simpler rule
that stopped settling at a contradiction.

Waiting to settle doesn't delay what is shown: the word is already there as tentative
text. **The 10 s and 25 s are guesses**, and rule 4 hasn't been tried. Parakeet v3 loses
more speech in short windows than in long ones, which is one more reason for the final
decode.

### The final text

**A rolling model.** When the turn ends, the endpoint sends all of its audio down the
same path as a file: the same cutting, and the same second look at stretches the model
skipped. So `turn.done` starts from exactly what a file request would return.

**Then no settled word is lost.** If settled words are missing from that text, with
nothing in their place, they are put back. This is needed: when each update was treated
as the end of a turn, the last decode had dropped settled words in 6 of 439 cases in
reading and 16 of 471 in meetings, before any second look. All 11 of those words in reading
were really said, and at least 15 of the 26 in meetings. The cost is keeping a few false
starts. If the final text is empty although words were shown, the words last shown are
sent instead.

**A streaming model.** Nothing hears the turn twice. `turn.done` is its settled text plus
what it was still holding, and speech it skipped stays lost.

The final text always comes from the model the client named. Showing one model live
and using another for the final text is possible, but would be a new, explicit
field, never something the server does by itself.

## Where a turn starts and ends

One stream is one turn, so no model has to find the end itself.

**`"auto"`:** the server decides.

- **Start:** Silero, on the CPU, listening all the time. The model also gets about half
  a second of audio from before the start.
- **End:** when a pause begins, a small second model,
  [Smart Turn](https://github.com/pipecat-ai/smart-turn) v3.2 (BSD licence, 9 MB,
  23 languages), judges whether the person has finished. If so, the turn ends at once.
  If not, it ends after `silence_ms`.
- **Speech that Silero misses is not transcribed.** On 373 AMI headset clips (3,058
  words), it never opened a turn for 23 words at its usual threshold of 0.5, and 16 at
  0.3. With the same audio 20 dB quieter that became 259 and 170. So the threshold for
  opening a turn is 0.3, and these words count in the check below. A client that can't
  accept it uses `"manual"`.

**`"manual"`:** the client decides, and nothing is filtered out.

- A turn is all the audio since the last `input.flush`, and every bit of it reaches the
  model, whatever Silero heard. It is the same as sending that recording as a file,
  including that a model may make up a word for silence.
- `speech.start` is still sent if Silero hears someone, and live updates begin then.
  `speech.end` is sent once, at the flush. A turn nobody was heard in still gets its
  `turn.done`.

**The longest turn is 5 minutes** in both. After that the server ends it at the quietest
gap nearby and starts the next, so no audio is lost and memory stays bounded. The
number is a guess.

**Why a second model.** Silence alone forces a bad choice: a short wait cuts people off while they think, and a
long one makes every reply late. Smart Turn's
[own figures](https://huggingface.co/pipecat-ai/smart-turn-v3/blob/main/benchmarks/smart-turn-v3.2-cpu.md)
for English are 94% right, 4% cutting in and 2% waiting for nothing. It is weaker in
some languages, such as Vietnamese at 79%. One check took 45 ms on one CPU thread
here, plus its features. I haven't checked its accuracy, or how long `silence_ms`
should be. My starting guess is 1,200 ms.

## Sharing the machine with files

Live audio can't wait behind files. While reviewing #139, a 2 s clip in the GPU
queue waited 17.9 s behind three clips of about a minute, against 0.24 s without
batching (measured on a CPU).

- **Live work has its own queue, and it goes first.** It never joins a batch of file
  chunks.
- **It can still wait for one run that has already started**, because a run can't be
  interrupted. When live sessions are open, file batches are kept to one chunk. On the
  CPU, live gets a worker of its own on top of the ones for files, which slows files
  while someone is talking but never stops them.
- **There is a limit on live sessions.** Past it, `session.config` gets
  `{"type":"error","code":"busy","message":...}` at once and the socket closes, rather
  than making everyone slow. The number needs the R9700.

This covers work inside stt-api only. tts-api and other programs will use the same card,
and nothing yet decides between them. Whatever does should put live work first.

## What the R9700 changes

MIGraphX, AMD's compiler, compiles a program for each input shape. That can be slow: one
person [reported 13 to 150 s each](https://github.com/ROCm/AMDMIGraphX/issues/4618) for a
text to speech model on an older card. Live audio
is a different length every time, so each kind needs fixed shapes:

| | Shapes to compile |
|---|---|
| Nemotron streaming | **One for each chunk size offered.** Every chunk and memory tensor has the same size. Its fp32 encoder at 320 ms loaded in MIGraphX 2.19 and, on the CPU reference target, matched ONNX Runtime on one chunk of made-up input |
| Rolling Parakeet, Bark | A few set lengths, padded, as in the [AMD design](amd-gpu.md) (#137). It needs the export with a padding mask |
| Rolling Whisper | One for the encoder, always 30 s. Its decoder grows with each word and stays on the CPU |
| Qwen3-ASR | Not suited: its decoder is most of the work. It waits for the second runtime in the engine plan |

**To measure on the card:** the time for one Parakeet decode at each set length, one
Nemotron chunk, and how many sessions run at once before updates fall behind.

## Nemotron, parked

It lost far more words than Parakeet on meeting speech. scagood said on 2026-12-26 that
this isn't essential, so it stops here. What was found on the 100 AMI clips:

| Change | Words missed |
|---|---|
| None, language left to the model | 301 |
| Language named | 258 |
| Language named, level raised | 261 |
| Language named, level raised, 0.5 s of silence in front | **133** |
| For comparison, Parakeet v3 | 57 |

- **Left to detect the language, it wrote one English clip in Hindi script.** So
  `language` is worth sending.
- **It needs a run-up.** Silence in front was where most of the gain came from. With
  `"auto"` every model gets half a second of real audio there, which hasn't been measured.
  With push to talk the microphone may only just have opened, so this model's driver
  should add the silence itself.

If it is picked up again, check next: fp32 instead of int8, 1,120 ms chunks, real audio
in front instead of silence, and NVIDIA's own code on the same clips, in case the
export or the runtime (sherpa-onnx 2.0.4) is at fault.

GigaAM Multilingual v2 and v4 also stream, and are MIT licensed. Neither has been tried.

## Building it

After the first steps of the engine plan, each as its own pull request:

1. **The endpoint with Parakeet and Whisper**, through the rolling wrapper, with
   `"turns":"manual"` and a silence timeout. Middling Chonk (M).
2. **Its own queue**, and the session limit. Plucky Sprat (S).
3. **Smart Turn.** Plucky Sprat (S).
4. **A streaming model**, once its driver exists. Middling Chonk (M).
5. **A microphone button on the transcribe page.** Itsy (XS).

Bark, Qwen3-ASR and every later model work live as soon as they have a driver.

Each step is checked on real audio, played in at the speed of speech. The bar:

- **`"manual"`, rolling models:** `turn.done` never misses more words than the same audio
  sent as a file.
- **`"auto"`:** the same, counting the words Silero and the end of turn lost separately.
- **Streaming models:** no more words lost than the model's own code loses on that audio.

## Open questions for scagood

1. Is the interface right?
2. Word times and aligners on the live path: leave out, as here, or add?
