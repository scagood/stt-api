# Live transcription

Status: draft for review, 2026-12-25. Nothing here is built, and nothing gets
built until scagood has agreed the interface.

**Goal:** text appears while the person is still talking, as it does on a voice
call with an assistant. This is a second interface beside the OpenAI-style one,
which doesn't change. It serves any client, and is not shaped around one app.

The main GPU target is AMD ROCm, on a Radeon AI PRO R9700. No number below comes
from that card, which arrives on 2026-12-28.

## The interface

One WebSocket for every model:

    WS /v1/audio/transcriptions/stream

The client names the model in its first message, as a file request does today.
There is no endpoint per kind of model.

```
client → {"type":"session.config","model":"parakeet-v3","language":"en"}
server ← {"type":"session.ready","model":"parakeet-v3:fp32","language":"en",
          "sample_rate":16000,"streams":false}
client → audio, as binary messages, for as long as the microphone is on
server ← {"type":"speech.start","turn":1,"at_ms":640}
server ← {"type":"text.update","turn":1,"settled":"","tentative":"I want to sea"}
server ← {"type":"text.update","turn":1,"settled":"I want to","tentative":" see the inter"}
server ← {"type":"speech.end","turn":1,"at_ms":2980}
server ← {"type":"turn.done","turn":1,"start_ms":640,"end_ms":2980,
          "text":"I want to see the interface first."}
```

JSON messages are text frames. Audio is binary: raw 16-bit little-endian mono PCM
at 16 kHz, in pieces of any size (20 to 100 ms is sensible).

### Client to server

| Message | Meaning |
|---|---|
| `session.config` | Always first. `model` is required. `language` is optional. `turns` is `"auto"` (the default) or `"manual"` |
| binary | Audio |
| `input.flush` | End this turn now. For push to talk, or a client that finds turns itself |
| `input.done` | No more audio. The server finishes the turn, sends `turn.done` and closes |

### Server to client

| Message | Meaning |
|---|---|
| `session.ready` | The settings in force. `streams` says whether the model was built for streaming |
| `speech.start` | Someone started talking. Sent before there is any text |
| `text.update` | The turn's whole text so far, in two parts. Show `settled` followed by `tentative` |
| `speech.end` | They stopped. The final text is on its way |
| `turn.done` | The final text of the turn. This is what a client hands to a language model |
| `error` | `{"type":"error","code":...,"message":...}`. A bad message doesn't close the connection |

### The rules a client can rely on

1. **`settled` only grows at its end.** A word in it never changes or disappears
   while the turn lasts.
2. **`tentative` can change completely** in the next update.
3. **Each update holds the whole turn**, so a client replaces what it shows. A
   missed or repeated update does no harm.
4. **`turn.done` has the last word.** Its text can differ from `settled`, because
   the whole turn may be decoded once more ([below](#the-final-text)).
5. **Every `speech.start` gets one `turn.done`**, with empty text if it was only a
   cough.

### Why not OpenAI's realtime protocol

- [Its transcription events](https://developers.openai.com/api/docs/guides/realtime-transcription)
  only add text. They can't say "that word was wrong", which every model except
  the streaming ones needs.
- It sends audio as base64 at 24 kHz, and our models hear 16 kHz.
- vLLM and others offer their own variants, so matching one wouldn't make every
  client work.

An adapter could sit in front of this one later, with updates held back until
they settle.

### With text to speech

tts-api is getting the same style of connection: the same opening messages, binary
audio, and errors of the same shape. The two services never call each other. The
client joins them, and stops the spoken reply when it sees `speech.start`.

Removing the assistant's own voice from the microphone is the client's job.
Browsers and phones already do it.

### Left out for now

- **Aligners.** They need the finished text.
- **Word times.** They could be added to `turn.done` later without breaking
  anything. Open question: scagood is still thinking about both.
- **Who is speaking**, and more than one microphone on a connection.

## How each kind of model fits

The [speech engine](asr-engine.md) (#138) gives every model the same
`open_stream()`, which takes audio and returns settled and tentative text. The
endpoint never knows which sort it has.

| Kind | How it makes live text | What limits it |
|---|---|---|
| **Nemotron streaming** | Takes fixed-size chunks and keeps its own memory of what came before. Everything it says is settled | Hears only 0.08 to 1.12 s ahead, so it is less accurate |
| **Parakeet, Bark** | The rolling wrapper. Its tokens have times, so audio behind the settled words can be dropped | Every decode repeats work |
| **Qwen3-ASR** | The rolling wrapper, given its own earlier text so that it writes only what follows | The language model is the slow part |
| **Whisper** | The rolling wrapper. No token times, so audio is dropped only at a pause | Processes 30 s every time, however little was said. The poorest fit |

### The rolling wrapper

For any model that wasn't built for streaming:

1. Keep the audio of the current turn.
2. Every half second or so, decode it again. Never queue: if a decode takes longer,
   the next one starts when it finishes, with all the audio that has arrived.
3. Text that several decodes in a row agree on becomes settled. The rest is
   tentative.
4. When the turn gets long, drop the audio behind settled words, cutting only at a
   pause. A cut inside speech can make Parakeet lose whole sentences.

## Where a turn starts and ends

One stream is one turn, so no model has to find the end itself.

- **Start:** Silero, on the CPU, running all the time. The turn also gets a little
  audio from before it, so the first word isn't clipped.
- **End:** see [the measurements](#measurements). The choice is between waiting
  for a fixed silence and a small model that hears whether the person has
  finished, such as [Smart Turn](https://github.com/pipecat-ai/smart-turn).
- **Manual:** with `"turns":"manual"`, only `input.flush` ends a turn.

### The final text

When a turn ends, the server can decode all of it once more with full context, and
send that as `turn.done`. The live text only has to be good enough to read; the
final text is what gets used.

## What the R9700 changes

MIGraphX, AMD's compiler, compiles a program for each input shape, and that can
take from seconds to minutes
([one report](https://github.com/ROCm/AMDMIGraphX/issues/4618): 13 to 150 s). Live
audio is a different length every time, so this decides the design:

| | Shapes to compile |
|---|---|
| Streaming model | **One.** Every chunk and every memory tensor has the same size |
| Rolling Parakeet | A few set lengths, padded, as in the [AMD design](amd-gpu.md) (#137). It needs the export with a padding mask |
| Rolling Whisper | One for the encoder, always 30 s. Its decoder grows with each word and stays on the CPU |

## Measurements

In progress. This section fills in as results arrive.
