# AMD GPU support (ROCm)

Status: design, 2026-12-25. Nothing here has run on an AMD GPU yet. The code
stays on a branch, unmerged, until it passes on the card.

ROCm is the main GPU target. The card is a Radeon AI PRO R9700 (`gfx1201`,
32 GB), arriving on 2026-12-28. The CUDA support that exists stays as it is.

"Measured" below means measured on a CPU, in a cloud container without a GPU.

## Summary

- **MIGraphX, AMD's inference engine, runs the Parakeet encoder.** We call it
  directly, not through ONNX Runtime.
- **Everything else stays on the CPU:** features, the Parakeet decoder, Silero,
  every int8 model, and for now Whisper and the aligners.
- **Audio is padded to a few fixed lengths**, because MIGraphX compiles a
  program for each input shape.
- **On AMD, Parakeet v3 uses a different export of the same weights.** The one we
  use elsewhere loses words when it is padded.

## What is there today

Nothing for AMD. `Dockerfile.gpu` installs `onnxruntime-gpu`, and provider
selection knows only CUDA and the CPU. On an AMD host that image refuses to start
(`PARAKEET_USE_GPU=true`) or runs on the CPU (`auto`).

## Ways to run on the card

| Way | Verdict |
|---|---|
| ONNX Runtime's ROCm provider | Gone. [Removed in 1.23](https://onnxruntime.ai/docs/execution-providers/ROCm-ExecutionProvider.html). |
| ONNX Runtime with AMD's MIGraphX plugin | Works on paper, with the problems below. |
| **MIGraphX's own Python API** | **Chosen.** |
| PyTorch for ROCm | The fallback. Takes any length without compiling, but needs our own Parakeet in PyTorch. |
| ggml over Vulkan | Not looked into. |

The plugin, `onnxruntime-ep-migraphx` 1.0.0 for ROCm 10.2, has three problems:

- It needs ONNX Runtime 1.29. We are on 1.32.0, so AMD would hold every other
  model back.
- Named in `providers=`, it is
  [silently dropped and the session runs on the CPU](https://github.com/onnxruntime/onnxruntime-ep-amdgpu/issues/151).
- It hides the compiling, which is the part we most need to control.

MIGraphX's Python API leaves ONNX Runtime alone, reads the `.onnx` file with its
separate weights, and lets us compile, save and load each program ourselves. Its
cost is that a call holds Python's global lock (measured), so the web server
stalls for as long as the call lasts. That should not matter for one encoder run,
and compiling, which could take minutes, happens in a separate process.

Everything installs with pip into the same `python:3.14-slim` base as the other
images, from AMD's index: `migraphx[device-gfx1201]==2.19.0+rocm10.2.0`. It adds
about 4.5 GB. AMD publishes a Python 3.14 wheel, though its documentation names
only 3.12. The host needs the `amdgpu` driver, not ROCm.

## What MIGraphX accepts

Measured by loading each file at a fixed shape. "Same output" compares it with
ONNX Runtime on random input, using MIGraphX's CPU reference target. It shows
that the graph is understood, not that the GPU code is right.

| File | Loads | Same output |
|---|---|---|
| Parakeet v3 encoder, Olicorne fp32 | yes | yes (within 3e-7) |
| Parakeet v3 encoder, Olicorne fp16 | yes | not run |
| Parakeet v3 encoder, istupakov fp32 | yes | yes (within 2e-6, on a padded clip) |
| Parakeet v3 encoder, istupakov fp16 | yes | same words, on one padded clip |
| Parakeet v3 decoder, fp32 | yes | yes, for the outputs we use |
| Parakeet v3 int8 encoder, Olicorne | **no** (8-bit `MatMulNBits`) | |
| Parakeet v3 int8 encoder, istupakov | yes | not run |
| Parakeet v3 int8 decoder, both | **no** (`DynamicQuantizeLSTM`) | |
| wav2vec2-base-960h fp32, fp16 | yes | yes (fp16 within 0.03 of 17) |
| omnilingual-ctc-300m fp32 | yes | not run |
| Whisper, Parakeet v2, the other two aligners | not tried | |

## Fixed lengths without losing speech

This was the main risk, and with today's files it was real.

The Parakeet v3 files in `models.yaml` (Olicorne's export) have no padding mask.
Its README says it is valid only for one clip, or for clips of equal length.
Padding one clip gives no error, but words go missing. Measured on LibriVox
(*Alice*, chapter 1, fp32), a 3 s clip padded to 15 s went from "But she could not
even get her head through the doorway." to nothing.

istupakov's export of the same model keeps the mask. The same test, 29 clips of
0.5 to 29 s padded to 15 or 30 s, gave **identical tokens and times on all 29**.
The review of this design repeated it for all five lengths below: 91 of 91 in
fp32, and 40 of 40 in fp16. So on AMD, fp32 and fp16 come from
`istupakov/parakeet-tdt-0.6b-v3-onnx`. Its word error rate was close to the
current files' when they replaced it in #42 (1.20% against 1.13% for fp32, on
one English chapter). That was an earlier revision, since deleted, so the new
one needs the same check.

The price is that fp32 text on AMD can differ slightly from fp32 on other hosts.
Today the same request gives the same result everywhere. If we want that back,
the way is to use the masked export everywhere.

The rules the code keeps:

- Pad the features, after they are computed and normalised, never the audio.
- Run one clip at a time.
- Trim the output to the clip's real length.
- Refuse to pad a file that isn't marked as having a mask.
- Compute features with NumPy, as on the CPU, so both hosts see the same input.

Two other ways were set aside. Cutting audio to exact lengths needs neighbouring
audio, and a short clip has none. Compiling for every length means a compile
whenever a new length turns up.

**The lengths** are 5, 15, 30, 60 and 75 s, up to the longest piece the model is
given. 75 s is the longest for Parakeet v3. The 5 s one is for live use, where
audio arrives in short pieces. Each loaded length may hold its own copy of the
weights (about 2.5 GB in fp32, 1.3 GB in fp16), so all five could take about
12 GB in fp32. The card will show whether they do.

## How it fits the code

- `providers.py` decides where things run. It holds what `model.py` did for CUDA,
  and `make_session()`, which makes every ONNX Runtime session of ours. (Those
  onnx-asr makes go away with it.)
- `fixed_length.py` (on the AMD branch) holds the encoder wrapper. It has the
  `run()` and `get_providers()` of a session, so whatever holds an encoder need
  not know it is on AMD. It doesn't depend on onnx-asr.
- **Compiled programs are kept on disk**, beside the model cache. The key covers
  the model file, length, GPU type and MIGraphX version, so an upgrade or another
  card never picks up a stale one.
- **A GPU is usable** when `migraphx` is installed, the kernel lists an AMD GPU
  and `/dev/kfd` can be opened. With `PARAKEET_USE_GPU=true` anything less stops
  startup and says which part is missing. With `auto` it runs on the CPU.
- **`true` means the encoder must be on the GPU.** What this design keeps on the
  CPU is allowed there, and `/health` says so.

## What to test on the card

`scripts/amd_check.py`, on the AMD branch, runs these and prints one report.

| Question | Passes when |
|---|---|
| Does it start at all? | The GPU is listed, and a program compiles and runs |
| Does it lose speech? | fp32 on the GPU gives the same words as the same files on the CPU, on real audio |
| Does the other export lose speech? | It loses no more words than the files we use elsewhere, on the same audio, short clips included. Runs on a CPU, before the card arrives |
| Is fp16 accurate enough? | No words lost against fp32. If some are, fp16 stays off |
| Compile time | Reported for each length, then loaded from disk on the second start |
| Speed | Reported as seconds of audio per second, against the CPU |
| Memory | Stays level over a few hundred clips of mixed lengths |
| Would the decoder gain from the GPU? | Reported, to decide later |

Memory is there because
[another Parakeet project](https://github.com/achetronic/parakeet/pull/28) saw
MIGraphX reach 22 GB during one short request, on a different AMD GPU and through
ONNX Runtime. It stopped there.

If the GPU loses words or memory keeps growing, this doesn't merge, and PyTorch
for ROCm is the next thing to try.

## Later

- Whisper: its encoder always takes 30 s, so it suits fixed lengths. Its decoder
  grows with each word, which does not.
- Aligners: they have no mask either, so they need exact windows of real audio.
  Only fp16 and fp32 could move; the default, int8, stays on the CPU.
