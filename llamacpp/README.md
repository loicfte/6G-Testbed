# llama.cpp Compose Runner

This directory runs the 6G AI Traffic Characterization Testbed against a local
llama.cpp server for the `multimodal_llamacpp` scenario.

The compose stack starts three services:

- `llama`: llama.cpp `llama-server` with the CUDA server image.
- `file-server`: upload/serve images for multimodal prompts.
- `testbed`: the 6G testbed orchestrator running `multimodal_llamacpp`.

## Prerequisites

- Docker or Podman with `docker-compose` or `podman-compose` available on `PATH`.
- NVIDIA GPU container support, because the compose file requests a GPU.
- The LLaVA model files mounted at `~/llava/model`.

Expected model paths inside `~/llava/model`:  
[Hugging face;  cjpais/llava-v1.6-mistral-7b.Q5_K_M.gguf](https://huggingface.co/cjpais/llava-1.6-mistral-7b-gguf)

```text
llava-v1.6-mistral-7b.Q5_K_M/llava-v1.6-mistral-7b.Q5_K_M.gguf
llava-v1.6-mistral-7b.Q5_K_M/mmproj-model-f16.gguf
```

The runner creates `results/logs`, `results/reports`, `results/captures`, and
`results/l7_captures` if they do not already exist. It also creates
`llamacpp/configs` as a symlink to `../aitestbed/configs` when needed.

## Quick Start

From this directory:

```bash
./run_compose.sh up 5g_urban --build
```

Run detached:

```bash
./run_compose.sh up 5g_urban --build -d
```

The profile can also be passed as the first argument:

```bash
./run_compose.sh 5g_urban -d
```

## Common Commands

```bash
# Start or rebuild the stack for a network profile
./run_compose.sh up 5g_urban --build

# Follow logs
./run_compose.sh logs -f

# Stop containers and keep named volumes
./run_compose.sh down

# Stop containers and remove named volumes
./run_compose.sh down --volumes

# Kill all compose containers, then bring the stack down
./run_compose.sh kill
```

`run_compose.sh` writes the selected profile to `.env` as `PROFILE=<name>`.
The testbed container then runs:

```bash
python orchestrator.py --scenario multimodal_llamacpp --profile ${PROFILE} -r 10 --capture-pcap --db logs/${PROFILE}.db
```

## Network Profiles

Profiles are defined in `../aitestbed/configs/profiles.yaml`. Current profile
names include:

```text
no_emulation
6g_itu_hrllc
5g_urban
wifi_good
cell_edge
satellite_leo
satellite_geo
congested
5qi_7
5qi_80
```

## Ports

- `8090`: llama.cpp OpenAI-compatible API.
- `8091`: file upload server.
- `8080`: mitmproxy.
- `8081`: mitmproxy web UI.

Inside the compose network, the testbed uses:

- `LLAMACPP_BASE_URL=http://llama:8090`
- `UPLOAD_IMAGE_URL=http://file-server:8091`
- `LLAMA_IMAGE_URL=http://file-server:8091`

## Outputs

Runtime artifacts are written under `llamacpp/results`:

- `results/logs`: logs and SQLite DB files.
- `results/reports`: generated reports.
- `results/captures`: packet captures.
- `results/l7_captures`: layer-7 capture artifacts.

The default database for a profile is `results/logs/<profile>.db`.

## Notes

- The compose file mounts `./assets` to `/app/examples/assets`, so the
  `multimodal_llamacpp` scenario can read the images in `assets/mmlive`.
- If you change the model path or llama.cpp server settings, update the
  `LLAMA_ARG_*` environment variables in `docker-compose.yml`.
