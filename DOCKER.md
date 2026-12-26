# Docker Deployment Guide

How to run stt-api in Docker, from the published images or built from this repo.

## Quick Start

### Prebuilt images

CI publishes three images to `ghcr.io/scagood/stt-api`: `latest-cpu`,
`latest-gpu` (NVIDIA) and `latest-amd` track `main`, and each release is tagged
`<version>-cpu`, `<version>-gpu` and `<version>-amd`. The CPU image is built for
`linux/amd64` and `linux/arm64`, the others for `linux/amd64`.

```bash
docker run -d --name parakeet-cpu -p 5092:5092 -v parakeet-models:/app/models \
    -e PARAKEET_PRELOAD_MODELS=parakeet-v3 ghcr.io/scagood/stt-api:latest-cpu

docker run -d --name parakeet-gpu -p 5092:5092 --gpus all -v parakeet-models:/app/models \
    -e PARAKEET_PRELOAD_MODELS=parakeet-v3:fp16 ghcr.io/scagood/stt-api:latest-gpu
```

With `PARAKEET_PRELOAD_MODELS` set, the server downloads and loads that model
before it reports ready; without it, the first request for each model waits for
the download.

### CPU Deployment (Recommended for most users)

```bash
# Build and run
docker compose up parakeet-cpu -d

# Or build manually
docker build -f Dockerfile.cpu -t parakeet-tdt:cpu .
docker run -d --name parakeet-cpu -p 5092:5092 -v parakeet-models:/app/models parakeet-tdt:cpu
```

### GPU Deployment (Requires NVIDIA GPU)

**Prerequisites:**
- NVIDIA GPU of compute capability 7.5 or newer (Turing: RTX 20 series, GTX 16
  series, T4; or later), with driver 580 or newer. The pinned `onnxruntime-gpu`
  1.30.0 is built for CUDA 13 and has no GPU code for older cards, such as the
  GTX 10 series (Pascal) or the V100 (Volta).
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)

```bash
# Build and run with Docker Compose
docker compose up parakeet-gpu -d

# Or build manually
docker build -f Dockerfile.gpu -t parakeet-tdt:gpu .
docker run -d --name parakeet-gpu -p 5092:5092 --gpus all \
    -v parakeet-models:/app/models parakeet-tdt:gpu
```

### AMD GPU Deployment

**Prerequisites:**
- A Radeon AI PRO R9700 or RX 9070 (`gfx1201`). Another AMD GPU needs its own
  `device-gfx` name in `Dockerfile.amd`.
- The `amdgpu` driver on the host, with `/dev/kfd` there. ROCm itself is in the
  image. [AMD supports](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/reference/system-requirements.html)
  the R9700 on Ubuntu 26.04.1, 24.04.5 and 22.04.5, and RHEL 10.3 and 9.9.

Check that the driver sees the card before building. This lists `/dev/kfd` and a
`renderD` device, or shows what the driver said:

```bash
uname -r; ls -l /dev/kfd /dev/dri/renderD* || sudo dmesg | grep -i amdgpu | tail -20
```

```bash
# Build and run with Docker Compose
export KFD_GID=$(stat -c %g /dev/kfd)
docker compose up parakeet-amd -d

# Or build manually
docker build -f Dockerfile.amd -t parakeet-tdt:amd .
docker run -d --name parakeet-amd -p 5092:5092 \
    --device /dev/kfd --device /dev/dri --group-add "$(stat -c %g /dev/kfd)" \
    -e PARAKEET_PRELOAD_MODELS=parakeet-v3 \
    -v parakeet-models:/app/models parakeet-tdt:amd
```

Preload the models you use: the first start compiles the encoder for each audio
length, and later starts load the result from the models volume
(`/app/models/migraphx`, about 2.5 GB a length for fp32 and half that for fp16).
An upgrade of MIGraphX compiles them again beside the old ones; that folder can
be deleted at any time while the server is stopped.

On the GPU: the encoder of `parakeet-v3` in `fp32` and `fp16`. Everything else
runs on the CPU, and `/health` says which. Why, and what is left to test, is in
[the design](docs/design/amd-gpu.md).

To check a new card, which prints a report and takes the server's place while it
runs:

```bash
docker run --rm --device /dev/kfd --device /dev/dri \
    --group-add "$(stat -c %g /dev/kfd)" \
    -v parakeet-models:/app/models parakeet-tdt:amd python scripts/amd_check.py
```

## Endpoints

| Endpoint | Description |
|----------|-------------|
| `http://localhost:5092/health` | Health and configuration details |
| `http://localhost:5092/healthz` | Readiness: 200 once preloaded models are warm (the container healthcheck) |
| `http://localhost:5092/v1/audio/transcriptions` | OpenAI-compatible API |
| `http://localhost:5092/v1/models`, `/v1/aligners` | What the catalog serves |
| `http://localhost:5092/docs` | Swagger documentation |
| `http://localhost:5092/compare` | Compare models and aligners by ear, with `PARAKEET_COMPARE_UI=true` |
| `http://localhost:5092/` (or `/transcribe`) | Transcribe a file or a recording in the browser, with `PARAKEET_TRANSCRIBE_UI=true` |

## Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `HF_HOME` | `/app/models` | HuggingFace model cache |
| `HF_HUB_CACHE` | `/app/models` | HuggingFace hub cache |
| `PARAKEET_MODEL_CATALOG` | built-in `parakeet_service/models.yaml` | YAML file that replaces the model catalog (e.g. a mounted ConfigMap); validated at startup. See the README's "Your own model catalog". |
| `PARAKEET_PRELOAD_MODELS` | empty | Comma-separated `model` (fp32) or `model:quantization` entries loaded and warmed up before `/healthz` reports ready, e.g. `parakeet-v3` or `parakeet-v3:fp16`. Requests must still name `model=`. `docker-compose.yml` sets `parakeet-v3`. |

The images also set the CPU or GPU defaults (`PARAKEET_USE_GPU`,
`PARAKEET_BATCHED`, ...). Every other variable is in
[the README's configuration section](README.md#configuration). Pass them with
`docker run -e NAME=value`, or for compose, in a `docker-compose.override.yml`
next to `docker-compose.yml`, which compose merges in automatically:

```yaml
services:
  parakeet-cpu:
    environment:
      PARAKEET_PRELOAD_MODELS: "parakeet-v3:int8"
      PARAKEET_MODEL_CACHE_SIZE: "2"
```

### Persistent Model Cache

Models are cached in a Docker volume to avoid re-downloading:

```bash
# List volumes
docker volume ls | grep parakeet

# Inspect volume
docker volume inspect parakeet-models

# Remove volume (forces model re-download)
docker volume rm parakeet-models
```

The volume must be writable even when every model is already in it: each load
links the model's files into a temporary folder there. To run with
`PARAKEET_HF_OFFLINE=true`, seed it first: start once online with
`PARAKEET_PRELOAD_MODELS` listing every model you serve, and send one word
request naming each aligner your clients use, since aligners aren't preloaded.

## Testing

```bash
# Check health
curl http://localhost:5092/health

# Transcribe audio (OpenAI-compatible)
curl -X POST http://localhost:5092/v1/audio/transcriptions \
    -F "file=@audio.mp3" \
    -F "model=parakeet-v3"
```

## Troubleshooting

**Container won't start:**
- Check logs: `docker logs parakeet-cpu` (or `parakeet-gpu`)
- On first start, every model in `PARAKEET_PRELOAD_MODELS` is downloaded and
  loaded before `/healthz` is ready. The compose healthchecks allow 180 s (CPU)
  and 240 s (GPU) for this; raise `start_period` on a slow connection.

**GPU not detected (AMD):**
- `docker logs parakeet-amd` names what is missing: the kernel's driver, the
  `--device` options, or the group that owns `/dev/kfd`.
- With an AMD GPU built into the processor as well, set `PARAKEET_GPU_DEVICE_ID`
  to the card's number in the list `scripts/amd_check.py` prints. The script
  picks the card by itself.
- Docker says `empty group name`: `/dev/kfd` isn't there. See the driver check
  under [AMD GPU Deployment](#amd-gpu-deployment).

**GPU not detected (NVIDIA):**
- Verify NVIDIA Container Toolkit: `nvidia-smi` should work inside container
- Run: `docker run --rm --gpus all nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi`

**Out of memory:**
- With `parakeet-v3` loaded, the server uses about 2.5 GB of RAM at fp32 and
  about 1 GB at int8 (measured on CPU with a short clip; long audio needs
  more). Each aligner on the CPU adds, once it has aligned a 30 s chunk, about
  0.65 GB at int8 for `wav2vec2-base-960h` and 1.1 GB for the others, or 1 GB
  and 2.5–3 GB at fp32; about 0.45 GB of that is working memory, which it
  keeps. Every other model loaded adds its own share; cap them with
  `PARAKEET_MODEL_CACHE_SIZE`.
- A model or aligner no request has used for 6 hours is unloaded; lower
  `PARAKEET_MODEL_IDLE_TIMEOUT_SEC` to free memory sooner. On the CPU,
  unloading `parakeet-v3:int8` and the `wav2vec2-base-960h:int8` aligner, after
  a few 30 s calls, took the server from 2.2 GiB to 0.15 GiB of RAM. How much GPU
  memory unloading returns hasn't been measured.
- GPU memory hasn't been measured for the current `parakeet-v3` export. On a
  GPU, `fp16` roughly halves it. An `fp16` or `fp32` aligner on a GPU server
  takes GPU memory too, also not measured: from the CPU figures, roughly its
  download size plus 0.2–0.45 GB, and more for cuDNN's scratch space. `int8`
  aligners stay in RAM.
