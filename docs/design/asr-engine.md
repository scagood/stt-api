# Our own speech engine

Written 2026-12-25 against main `2104e32`.

**Decided:** the service gets its own interface for every kind of speech model,
and its own code for Parakeet and Whisper. The aim is to support many kinds of
model, live as well as from files, with AMD ROCm as the main GPU target. A lower
word error rate is not the aim.

**As many models as we can, and no favourite.** The request names the model, for live
text as for files. A model that is weak at something is still offered, with that noted.

**Agreed on 2026-12-25:** the steps below, each its own pull request. The first
four change no transcript on the CPU, and steps 2 to 4 prove it by exact
comparison. The fifth is a decision: whether onnx-asr goes, or stays behind the
interface for other models. New models wait for it. Overall size: Chonkadonk (L).

| # | Pull request | Size | Output check |
|---|---|---|---|
| 1 | `providers.py`: one place that decides where a session runs (done, #137) | Itsy (XS) | Code only moves; existing tests |
| 2 | Our own model interface, with onnx-asr behind it | Plucky Sprat (S) | Identical responses, Parakeet and Whisper |
| 3 | Our own Parakeet driver | Middling Chonk (M) | Identical tokens, times and log-probabilities |
| 4 | Our own Whisper driver | Middling Chonk (M) | Identical token ids and text |
| 5 | [Decide](#5-decide-whether-onnx-asr-goes), then remove onnx-asr or keep it as one backend | Itsy (XS) | The checks saved in steps 3 and 4 |
| 6 | The first new model, on the Parakeet driver | Itsy (XS) | [Loses no speech](#checking-a-new-model) |
| 7+ | A second runtime, chosen on the R9700, then one new kind at a time | Hefty Wodge (L) | [Loses no speech](#checking-a-new-model) |

Running on the card itself is designed in the AMD document (#137). The live
endpoint has its own design too. This one covers what both of them stand on.

## Why this is practical

onnx-asr no longer does much for us. Since #41 and #89 the service picks,
downloads and opens the model files itself. What is left:

| Job | Where it is in onnx-asr | What we do about it |
|---|---|---|
| Audio to features (log-mel) | `numpy_preprocessor.py`, `fbanks.npz` | Copy two classes and the tables |
| Parakeet decoding | `models/nemo.py`, `asr.py` | Write our own |
| Whisper decoding | `models/whisper.py` | Write our own |
| Matching files to roles | `loader.py` | Drop: `models.yaml` already names every file |
| Resampling, reading WAVs | `resampler.py`, `utils.py` | Drop: `audio.py` always hands over 16 kHz mono |
| TensorRT profiles | `onnx.py` | Drop: we never select TensorRT |
| Voice activity, speaker models | `vad.py`, `se.py` | Drop: unused |

How much of the shared code we need, measured by running Parakeet and Whisper
through onnx-asr 0.13.0 and counting the lines in every function that ran:

| File | Lines | In functions that ran | Worth keeping |
|---|---|---|---|
| `adapters.py` | 858 | 18 | None: it pads a list of clips into a batch |
| `asr.py` | 239 | 69 | The result type, vocab reading and the greedy transducer loop |
| `onnx.py` | 209 | 76 | About 12: which device a session is on, for Whisper |
| `models/nemo.py` | 246 | 37 | All 37 |
| `models/whisper.py` | 213 | 93 | All 93 |
| `numpy_preprocessor.py` | 272 | 63 | All 63 |

A throwaway Parakeet driver using only NumPy and onnxruntime came to 36 dense
lines. On LibriVox audio on the CPU it gave the same tokens, times and
log-probabilities as onnx-asr, bit for bit:

| Model | onnx-asr | Clips | Result |
|---|---|---|---|
| parakeet-v2 int8 | 0.12.0 | 36, batches included | all identical |
| parakeet-v2 int8 | 0.13.0 | 11, batches included | all identical |
| parakeet-v3 int8 | 0.12.0 | 10, batches included | all identical, [including a fault](#padding-and-batches) |

That was on onnxruntime 1.31.1. The review of this plan wrote a second driver
separately, and it matched too: 16 clips each of v2 and v3 int8, on 1.32.0, which
main now uses. Not tried: fp32, fp16, Whisper, or any GPU.

Staying on onnx-asr also has a running cost. We build on its internals, because
its public `load_model()` can't take files from the Hugging Face cache the way
we need. Version 0.13.0 moved those internals, so no model loaded until
`model.py` was changed (#134). It also lags: Qwen3-ASR has no driver (#27), and
the onnx-asr export of Cohere Transcribe 2 Nano asks for version 0.14.0, which
isn't on PyPI yet.

## The interface

A driver takes audio and returns a result. Nothing outside it knows which
runtime it uses. The interface is
[`driver.py`](../../parakeet_service/driver.py), and this is its shape:

```python
class Driver(Protocol):
    traits: Traits

    def transcribe(self, clips: list[Clip]) -> list[Result]: ...

    def open_stream(self, language: str | None = None) -> Stream: ...

    def placement(self) -> dict[str, list[str]]: ...   # each session's providers


class Clip:                         # a batch can mix requests, so these go per clip
    samples: Audio
    language: str | None = None
    prefix: str = ""


class Stream(Protocol):
    def feed(self, samples: Audio) -> Partial: ...
    def finish(self) -> Partial: ...


class Result:                       # the shape routes.py already read
    text: str
    tokens: list[str] | None        # None when the model gives no times
    timestamps: list[float] | None
    logprobs: list[float] | None


class Partial:
    settled: str                    # the turn so far that won't change again
    tentative: str                  # the rest of it, which may


class Traits:                       # stated by the driver, not guessed from a name
    token_times: bool               # also decides whether context past a cut can be used
    step_samples: int | None        # encoder step; None when there isn't one
    streams: bool                   # built for streaming; the API reports it
```

`Audio` is 16 kHz mono float32. A trait is added when something first asks for it.
Likely next: the most audio one call can hear, and whether a model can carry on from
a prefix.

- **`transcribe()` takes clips of any lengths.** Whether a file can hear them padded
  together is the driver's business, not the caller's. The Parakeet driver tries its
  encoder the first time it matters (see "Padding and batches").
- **`transcribe()` is called from several threads at once** on one driver, by
  `InferencePool`. A driver keeps nothing between calls, except inside a stream.
- **`placement()` replaces reading onnx-asr's attributes.** With
  `PARAKEET_USE_GPU=true` a model is refused unless its sessions are on the GPU, so
  a driver that reported nothing would never load.
- **Main never tells Whisper the language.** Step 2 must not start to, or the output
  changes. It can come later as its own change.

The code used to ask `family == "parakeet"` instead. Each of these is now a question
to the driver or the catalogue:

- in `routes.py`: chunk context, the encoder step, redoing skipped speech, the check
  for made-up endings, and whether word times are offered
- in `model.py`: whether to ask for token times
- `owned_by` in the model list, which was "nvidia" for anything that isn't Whisper,
  is a catalogue key. The transcribe page read it to tell which models have no word
  times. It now reads `word_times`, which the model list gains.

Without this, a Qwen or Cohere entry would be taken for a Parakeet.

**Kinds are shared parts, not one class per model.** Features, a decoding loop
and a text decoder are separate pieces, and a driver joins three of them. A
Parakeet fine-tune then needs no new loop, and Canary and Cohere can share one.

### Live text from every kind

`open_stream()` is part of every driver, so a new model isn't finished until its live
text works. A model built for streaming implements it
and keeps its own state between calls. For the rest, one shared wrapper collects
the audio, decodes the unsettled part again every so often through
`transcribe()`, and returns the same `Partial`.

| | Runs by | How live text is made | What limits it |
|---|---|---|---|
| **Parakeet** and its fine-tunes | Our driver; encoder on MIGraphX | Shared wrapper. Tokens carry times, so audio behind the settled words is dropped and the window stays short | Each decode repeats the encoder, on a padded length. **A short window may lose speech:** v3 loses more in 20 to 30 s chunks than in 60 s ones (`models.yaml`) |
| **Whisper** | Our driver; CPU until step 7 | Shared wrapper. No token times, so audio is dropped at a pause, **or by a forced cut before 30 s**. What two decodes agree on can settle | The encoder always processes 30 s, however short the audio, and silently ignores anything past it |
| **Qwen3-ASR** | Step 7 runtime | Shared wrapper, using `prefix`: it is given its own earlier text, less the last few tokens, and writes only what follows | The audio is encoded again each time, and the language model is the slow part |
| **Nemotron streaming** | Step 7 runtime, or our Parakeet loop with a cached encoder | Its own `open_stream()` | Its chunk size, 80 ms to 1.12 s |

- **The Qwen method is Qwen's own.** Its package calls it streaming, but it decodes
  all the audio so far every 2 s, with its earlier text as the prefix, less the last
  5 tokens. The package offers it only through vLLM (checked in `qwen-asr` 0.0.6).
  Our wrapper does the same with any runtime that accepts a prefix.
- **One stream is one turn.** The endpoint opens a stream when speech starts and
  finishes it when the turn ends, so a driver never looks for the end of a turn and
  its state stays small.
- **`Partial` holds the whole turn so far**, not only what is new. `settled` only
  ever grows at the end.
- **`feed()` takes any number of samples** and keeps what doesn't fill a chunk. It
  runs in a worker thread, never twice at once for one stream.
- **The live design owns the rest**: the wrapper, how often it decodes, when text
  settles and where a turn ends. That is `live-transcription.md` (#140).
- **Skipped speech needs its own answer.** For files, `routes.py` decodes a skipped
  stretch again. A stream doesn't pass through there, so the live design has to cover
  it.
- **Aligners stay out of it.** They need finished text.

None of this has been run. How quickly each one shows text on the R9700 is for the
live design to measure.

### Around the driver

**Not only ONNX.** The interface never mentions onnxruntime, so a driver can use
another runtime. ONNX stays the default.
[Runtimes on the R9700](#runtimes-on-the-r9700) says where a second one is
likely to be needed.

**The GPU stays out of the drivers.** The AMD work brings two modules:

- `providers.py` decides where each session runs. A driver asks **per session**,
  because on AMD the encoder runs on the GPU while Parakeet's decoder and every
  int8 model stay on the CPU.
- `fixed_length.py` wraps an encoder so that it always sees one of a few set
  lengths. It has the same `run()` and `get_providers()` as a session, so a
  driver can't tell the difference.

**Catalogue.** `driver` in `models.yaml` replaces `onnx_asr_type` and `family`. Both
arrived after v1.5.0, so changing them before 2.0.0 is released breaks no released
configuration. After 2.0.0 it would be a breaking change.

## Runtimes on the R9700

**Nothing here has run on the card.** It arrives on 2026-12-28. The verdicts come
from documentation and from CPU trials.

| Runtime | For | Against | Verdict |
|---|---|---|---|
| MIGraphX, called directly | AMD's own compiler. Keeps our ONNX files and decoders. The Parakeet v3 fp32 encoder gave the same output on its CPU target | Compiles for each input length. Can't load Parakeet v3's int8 files; v2's not tried | **Encoders**, starting with Parakeet |
| ONNX Runtime with AMD's plugin | Closest to today's code | Needs ONNX Runtime 1.29; we are on 1.32. Runs on the CPU without saying so when set up the usual way | No |
| ggml, through [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) (MIT) | One small library lists nearly every model below, several of them streaming. Any length. Its PyPI wheel has a Vulkan build | The wheel has no ROCm build, so that needs compiling. Decoding is theirs, not ours. Young, and changes quickly | **First to try** for step 7 |
| PyTorch for ROCm | AMD supports it on this card. Any length. Usually the model's own reference code | A very large install. Each model's own package can pull in others | **Second to try** for step 7 |
| vLLM for ROCm | Fast for speech LLMs, and streams Voxtral | A separate server that holds most of the card's memory | Only if a speech LLM is too slow otherwise |

**Why one runtime may not be enough.** MIGraphX suits an encoder, which takes the
whole clip once and can be padded to a set length. A decoder with a cache grows
by one step for each token, so its input shape changes every time. That covers
Whisper, Cohere, Canary and every speech LLM. Their decoders could stay on the
CPU, as Parakeet's does, but in a speech LLM the decoder is most of the work. This is
reasoning, not a measurement.

**ggml works on the CPU.** transcribe.cpp 0.6.0 ran three kinds of model from one
wheel, each on the same 30 s of LibriVox and on 5 s of silence, in 8-bit:

| Model | Kind | Time for 30 s | On silence |
|---|---|---|---|
| Parakeet v3 | Transducer | 3.4 s | nothing |
| Cohere Transcribe 2 Nano | Encoder-decoder | 3.3 s | nothing |
| Granite TurboCTC | CTC | 2.8 s | "the" |

The first few sentences of each read correctly by eye. One clip shows that it works, not
how good it is.

It is another library in the place onnx-asr had, so the terms differ: we use only
its public API, only behind our interface, and only for kinds we don't write
ourselves. Parakeet and Whisper stay ours.

**Step 7 picks one.** Run Cohere 2 Nano and Qwen3-ASR on the card through ggml,
on both Vulkan and ROCm. Compare words against each model's reference code on the
CPU, then speed and memory. If ggml loses words or is unstable, try PyTorch for
ROCm. Take one, not both. If the
Parakeet work has already had to move from MIGraphX to PyTorch, start with PyTorch, so
that there is still only one.

### Keeping CUDA

**CUDA stays, because it costs little here.** Parakeet and Whisper keep running
on it through ONNX Runtime.

| Part | What keeping it costs |
|---|---|
| Choosing CUDA, loading its libraries, its settings | Nothing new: it is one part of `providers.py`, and drivers never see it |
| Whisper's cache on the GPU | About 15 lines, and the CPU runs the same ones |
| onnx-asr's feature graphs for CUDA | A small ONNX file for each kind of features, and a branch to choose it. Kept, because NumPy's features could lose words there |
| New kinds from step 7 | **The one place it would hurt.** A second runtime needs its own CUDA build and checks, so step 7 is built for the R9700 and the CPU only |

The graphs matter more than they look. The review ran them on the CPU against the
NumPy code: text changed on 23 of 80 whisper-tiny int8 clips and 3 of 60 parakeet-v3
int8 clips, one of which lost a whole sentence.

Nobody here can test CUDA, so its output is kept by copying what main does there, not
by a check.

## What each kind of model needs

| | Transducer | CTC | Encoder-decoder | Speech LLM |
|---|---|---|---|---|
| Examples | Parakeet and its fine-tunes, GigaAM, Nemotron | Granite TurboCTC, Parakeet CTC | Whisper, Canary, Cohere | Qwen3-ASR, Granite 2B, VibeVoice |
| Features | 128-bin NeMo log-mel; GigaAM has its own | Varies by model | Whisper log-mel, or NeMo's | Whisper log-mel for Qwen |
| Decoding | Small network, once per frame or token | None: best token per frame | Decoder run once per token, with a cache | Full language model, once per token, with a cache |
| Word times | From the tokens, 80 ms steps (40 ms for GigaAM) | From the frames | Aligner, or a timing head where one exists | Aligner |
| Batching | Encoder batches; decoding is per clip | Batches fully | Batches, but waits for the longest | One at a time in the exports checked |
| Precisions | fp32, fp16, int8 | fp32, fp16, int8 | fp32, fp16, int8, q4 | q4 and int8 are the practical ones; int8 can drift |
| On the R9700 | Encoder on MIGraphX, decoder on the CPU | All of it should fit MIGraphX | Encoder could; decoder suits ggml or PyTorch | ggml, PyTorch or vLLM |
| Main hazard | Skips stretches of speech | Weaker on unclear speech | Repeats or invents text on silence | Invents text on silence; slow on a CPU |
| New code | Step 3 | Small: `aligner.py` already runs CTC models | Step 4, plus one more loop | The largest: prompt, embeddings, cache |

The last two kinds both need the silence check that short Parakeet clips already
get. sherpa-onnx has had to fix invented text on silent audio for
[Qwen3-ASR, Cohere Transcribe and FunASR Nano](https://pub.dev/packages/sherpa_onnx_linux/changelog).

## The steps

### 1. `providers.py`

Moves the CUDA preload, session options and provider choice out of `model.py`,
with no AMD code. It was #137, together with the AMD design, so the AMD
branch and this work don't wait for each other.

### 2. The interface

Adds the interface and wraps today's onnx-asr model in it. Replaces the
`family` checks and renames the catalogue key. onnx-asr still does all the work,
so any difference in output is a bug in the wrapping. The interface includes
`open_stream()` from the start, so live text needs no second redesign. What sits
behind it comes with the live endpoint.

### 3. Parakeet

Our own features, encoder call and transducer loop, for v2 and v3 at every
precision. `fbanks.npz` is copied **byte for byte**, with onnx-asr's MIT licence.

- **The tables must not change.** The 0.12.0 and 0.13.0 tables differ by at most
  2e-7. That alone changed single words on parakeet-v3 int8 and whisper-tiny
  (measured in #134).
- **Copy the tables from 0.12.0**, the version main uses.
- **Keep each host's way of computing features.** onnx-asr uses NumPy on the CPU
  and its own `_conv` graphs on CUDA. Copy both, and use each where main does. AMD
  uses NumPy.
- **Clamp the encoder's reported length** to the frames it returned. fp16
  encoders can report too many.

### 4. Whisper

Our own features, tokenizer decoding, language detection and cached decoding
loop. On CUDA, keep the cache on the device between steps, as onnx-asr does. On
the R9700, Whisper stays on the CPU until step 7.

### 5. Decide whether onnx-asr goes

By now Parakeet and Whisper no longer use it. scagood has left this decision to
Claude, to be made once steps 3 and 4 are done.

| | Remove it | Keep it as one backend |
|---|---|---|
| What we gain | One less library. Every ONNX model can use the R9700 through our own session code | Models it already runs need no driver from us, such as GigaAM and Canary |
| What we pay | We write a driver for each kind we add | It makes its own sessions, so its models run on the CPU on an R9700 host. We keep following its internals |

Either way, an upgrade can no longer change Parakeet's or Whisper's words.

**What settles it:**

1. **Do our drivers match?** Exact equality for every model and precision in the
   catalogue, and no slower. If one can't match, that model stays on onnx-asr until
   it can.
2. **Do we want a model that only onnx-asr runs, and how much code is it?** A driver
   that reuses the Parakeet loop is small. A new loop is not.
3. **Can its models reach the R9700?** Try one with its encoder swapped for the
   fixed-length wrapper, without touching its internals.

**As things stand, removing it looks right.** Our drivers have to run on the
R9700, and the third answer is probably no. That is a guess until it is tried.

If it goes, the requirement goes, and so does `test_onnx_asr_contract.py`. **The CI job
that runs it stays**, because it also runs the Silero and model cache tests against
the real packages. If onnx-asr stays, only the models behind it use it.

### 6 and 7. New models

See [New models](#new-models). A Parakeet fine-tune comes before the second runtime
because it needs the least: same driver, same encoder shape, same GPU route.

## Proving the output doesn't change

The bar is **exact equality, not a similar error rate**. The trial above shows
it can be met, and an error rate would hide one lost sentence in an hour.

1. **Driver level.** Run both drivers in one process on the same clips. Tokens,
   times and log-probabilities must be equal to the last bit. For Whisper, token
   ids and text.
2. **Service level.** Send the same files to main and to the branch. Text, words,
   segments and times must be identical, with vad_filter, an aligner and spoken
   numbers each on once.
3. **What to run.** Every model and precision in the catalogue at least once.
   parakeet-v3, parakeet-v2 and whisper-large-v3-turbo at every precision on at
   least an hour of LibriVox, English and one other language. Include silence,
   noise, clips under 1 s, and batches of mixed lengths.
4. **In CI, once onnx-asr is no longer the reference.** Save each stage's input, not
   only the final text. Features are checked to a tolerance. The decoding loop is
   checked exactly, from saved encoder output. The Docker smoke test already starts
   real parakeet-v3 fp32 and int8.

**Why not save the transcripts and compare them exactly?** Because they depend on the
CPU. NumPy picks its matrix code by processor. The review forced another processor's
code and changed nothing else: features moved by up to 6e-6 on 30 of 30 clips,
parakeet-v3 int8 changed text on 5 of 60, and one of those lost a whole sentence. I
repeated the features part and they moved on 8 of 8 clips. So steps 1 to 3 above run
both sides on the same machine.

This also shows that int8 can lose words over differences far too small to matter in
themselves. fp32 hasn't been tested this way.

**On the GPU, the check runs on the R9700.** CI has no GPU. The encoder's numbers
will differ slightly from the CPU's, so exact equality doesn't apply there. The
bar is the AMD design's: the same words as the same files on the CPU, on real
audio.

### Checking a new model

A new model has no "main" to equal, and its maker's code isn't always right. On one
Bark clip the maker's own pipeline drops the first sentence and ours keeps it. So
compare with the reference code on real audio, look at every difference, and accept
our version only if it **loses no speech that the better of the two hears**.

This checks our copy of the model, not how good the model is. A weaker model is still
offered, with its results beside it.

## New models

The aim is to offer all of these. **The order is only the order of building**: cheapest
first, then whatever opens up a new kind.

Licences and files checked on Hugging Face on 2026-12-25. Run here so far:
our Bark Pro export, and Cohere Nano and Granite TurboCTC as GGUF files on one
clip.

| Order | Model | Kind | Licence | ONNX files | R9700 route | Why |
|---|---|---|---|---|---|---|
| 1 | [Fluid Speech Pro](https://huggingface.co/FluidVoice-Labs/fluid-speech-pro-onnx) | Transducer | CC-BY-4.0 | Already hosted: fp32, int8 | **Likely.** Same as Parakeet v3, if its export has a padding mask, which its graph hints at | Parakeet v3 fine-tune with the same 25 languages; uses the step 3 driver |
| 2 | [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0), [Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | Encoder-decoder | Apache-2.0 | [2B](https://huggingface.co/onnx-community/cohere-transcribe-2.0-ONNX): fp32, q4. [Nano](https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx): fp32, fp16, int8 (0.5 GB) | **Likely**, by ggml or PyTorch | 14 languages, and its own word times |
| 3 | [Granite Speech 5.0 TurboCTC](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc) | CTC | Apache-2.0 | [Community](https://huggingface.co/diarizeapp/granite-speech-5.0-470m-turboctc-onnx): fp16, int8 (0.55 GB) | **Likely**, by any of the three; its ONNX file not tried in MIGraphX | Cheapest new kind; 7 languages |
| 4 | [Qwen3-ASR 0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) (#27) | Speech LLM | Apache-2.0 | [Community](https://huggingface.co/OpenVoiceOS-Model-Exports/qwen3-asr-0.6b-onnx): fp32, int8 | **Likely**, by ggml, PyTorch or vLLM | 30 languages, and opens up the last kind |

"Likely" means that a runtime AMD supports, or one with a Vulkan or ROCm build,
lists the model. None has been seen working on this card.

Fluid Speech Pro is first because its fp32 file should need only a catalogue entry.
Its int8 also needs `validate_catalog` and `_model_files` to accept the separate
weights file it comes with, `encoder-model.int8.onnx.data`. Cohere is
second because it replaces the model on the earlier shortlist: Cohere reports 4.97%
average error against 6.72% for the March release, and the new one adds word times.

**Bark 3.0 Pro was first, and now waits for scagood's choice.** Its page changed from CC-BY-4.0
to CC-BY-NC-4.0, which rules out commercial use, on 2026-11-05. Our export came from
the earlier commit
[`4b5c51e`](https://huggingface.co/ConwayResearch/Underdog-Bark-3.0-Pro/tree/4b5c51e04aa8d16dda9ecdff71bc29f7360149e4),
which says CC-BY-4.0. It is English only, needs hosting, and wants 0.25 s of silence in
front, so something has to add that and take 0.25 s off every time.

The catalogue insists on an fp32 file today. Granite TurboCTC's export has none, so
that rule has to change first.

None of these four streams by itself, so their live text comes from
[the wrapper](#live-text-from-every-kind). These do stream, and are wanted too:

| Model | Kind | Licence | Delay | R9700 route |
|---|---|---|---|---|
| [Nemotron 3.5 streaming 0.6B](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) | Transducer | OpenMDW-1.1 | 80 ms to 1.12 s chunks. 32 of its 40 locales work as shipped | Fixed-size chunks may suit MIGraphX; ggml also lists it |
| [Voxtral Mini 4B Realtime](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602) | Speech LLM | Apache-2.0 | Under 500 ms | ggml or vLLM |
| [Parakeet Unified 0.6B](https://huggingface.co/nvidia/parakeet-unified-en-0.6b) | Transducer, English | NVIDIA open model licence | Set by chunk size | Not checked |
| [GigaAM v4](https://huggingface.co/ai-sage/GigaAM-v4), [Multilingual v2](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2) | Transducer | MIT | 160, 320 or 640 ms | See [below](#models-new-in-onnx-asr-0130) |
| VibeVoice streaming (#29) | Speech LLM | MIT | Not checked | Not checked |
| Moonshine Streaming | Encoder-decoder | Not checked | Not checked | ggml lists it |

Nemotron and GigaAM are the closest to what we have, because both are transducers,
so they come first of these. The live design measures each one's delay and errors.

### Models new in onnx-asr 0.13.0

Rated from their model cards. None has been run here.

| Model | Languages | Licence | Streams | R9700 route | Word times | What it takes |
|---|---|---|---|---|---|---|
| [GigaAM Multilingual v2](https://huggingface.co/istupakov/gigaam-multilingual-v2-onnx), 776M | 21, with English | MIT | **Yes**, in its own package. onnx-asr's files are the offline version; it can export a streaming ONNX | Encoder may suit MIGraphX, not tried; GGUF files exist | From its tokens | A driver on the Parakeet loop, plus its own features and language input. **The most useful here**, because it streams and covers so much |
| [GigaAM v4](https://huggingface.co/istupakov/gigaam-v4-onnx), 238M | Russian, English | MIT | **Yes**, the same way | The same | From its tokens | The same driver. The smallest that streams |
| [Orukeet](https://huggingface.co/oruk/orukeet), 627M | 25, as Parakeet v3 | CC-BY-SA-4.0 | No | Its ONNX file is int8 only, which MIGraphX can't be expected to load; GGUF and PyTorch versions exist | From its tokens | A catalogue entry: a Parakeet v3 fine-tune on the step 3 driver. It needs the fp32 rule changed too |
| [Vosk Tajik](https://huggingface.co/alphacep/vosk-model-tajik) | Tajik | Apache-2.0 | No | Not checked | From its tokens | A new loop, for one language. Last |
| Wav2Vec2 and XLS-R | Depends on the model | Varies | No | Encoder only. wav2vec2-base already loads in MIGraphX | From the frames | A kind, not one model. Small: `aligner.py` already runs it |

onnx-asr's documentation also lists Fluid Speech Pro, which is first in the queue
above. It doesn't stream.

By GigaAM's own figures, streaming costs it words: English error rises from 5.42%
to 7.48% for Multilingual v2 at 640 ms. For GigaAM v4 it rises from 7.28% to
8.49%, against 9.51% for Nemotron at 1.12 s.

After those:

| Model | What it takes |
|---|---|
| [Granite Speech 5.0 2B](https://huggingface.co/ibm-granite/granite-speech-5.0-2b-ONNX) (Apache-2.0, IBM's own q4 ONNX) | The Qwen3-ASR driver's parts. Newer than the [4.0 1B](https://huggingface.co/onnx-community/granite-4.0-1b-speech-ONNX) |
| [Canary 1B v2](https://huggingface.co/istupakov/canary-1b-v2-onnx) (CC-BY-4.0; fp32, fp16, int8) | The Cohere loop. Covers the same 25 languages as Parakeet v3, and can translate |
| [VibeVoice-ASR](https://huggingface.co/microsoft/VibeVoice-ASR) (#29, MIT, community ONNX) | The Qwen3-ASR driver's parts. Text can come first; it also names speakers, which our responses can't express yet |

## Padding and batches

Whether a file can be padded matters twice: clips of different lengths are padded
to share a batch, and on AMD every clip is padded to a set length.

**The parakeet-v3 files on main can't be padded.** They are
[Olicorne's export](https://huggingface.co/Olicorne/parakeet-tdt-0.6b-v3-optimized-onnx),
which has no padding mask. Its README says it is valid only for one clip, or for
clips of equal length.

| Encoder | One clip | Equal lengths | Mixed lengths |
|---|---|---|---|
| parakeet-v3 fp32, fp16, int8 (Olicorne, on main) | fine | fine | **all NaN** |
| parakeet-v3 int8 (istupakov) | fine | fine | fine |
| parakeet-v2 int8 (istupakov) | fine | fine | fine |

- **In a batch of mixed lengths** every clip comes back as garbage. A 5 s clip came
  back as 630 tokens. This affects servers with `PARAKEET_BATCHED` on, the GPU
  default. The fix is #139 and doesn't wait for this plan.
- **A single padded clip loses words with no error.** The AMD work measured a 3 s
  clip padded to 15 s that came back empty.
- **istupakov's export has the mask.** 29 clips padded to 15 or 30 s gave identical
  tokens and times (#137), so AMD uses it for fp32 and fp16.

All of it was measured on the CPU. So a driver asks its encoder
before it pads clips together, and runs them one at a time when the encoder can't tell
padding from speech. The same question goes on the checklist for every new export.

## Risks

- **The R9700 is unproven** for every model here until it runs on the card.
- **A second runtime is a second set of faults.** That is why step 7 takes one.
- **We maintain the drivers.** Fixes made in onnx-asr no longer reach Parakeet and
  Whisper by themselves. What we use of it is small and rarely changes.
- **Community exports vary.** Pin each by commit, as now, and compare each with
  the model's own code before it enters the catalogue. A pinned commit can also
  vanish: parakeet-v2's did (#135).

## Staying on onnx-asr 0.12.0

**#134 (onnx-asr 0.13.0) doesn't merge.** Its new tables change some int8 and
Whisper words, which would blur the comparison that steps 2 to 4 rely on. The
fp16 clamp it adds comes with step 3, and its new models wait for step 5. If
onnx-asr stays, it can move to a newer version then.
