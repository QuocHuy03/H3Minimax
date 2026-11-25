# MiniMax-H3 Video Studio

A self-hosted UI for the open-weight **MiniMax-H3 (Hailuo 3.0)** model — text→video
and image→video, with native stereo audio.

The model runs on **a GPU you rent by the hour** (Colab, RunPod, anywhere Linux).
Your machine only runs the UI, so a laptop is enough. Three profiles trade size for
output quality -- the default is the unpruned 33B DiT at 50 steps, 67 GB of int8
weights that need ~40 GB of VRAM; `balanced` and `fast` go down to 42 and 37 GB.
See **[COLAB.md](COLAB.md)** for what machine to provide.

- **Backend**: FastAPI, single-worker job queue, drives ComfyUI over HTTP, serves the mp4.
- **Frontend**: React + Vite + TypeScript. T2V / I2V tabs, live job status, preview + download.
- **Colab side**: one script installs ComfyUI + the weights and exposes them through an
  authenticated tunnel.

```
E:\H3Minimax
├─ colab\        scripts that run on the rented GPU
├─ backend\      FastAPI + the ComfyUI client
└─ frontend\     React + Vite UI
```

## Start here

**[COLAB.md](COLAB.md)** — rent the GPU, install H3, connect this repo. About 10
minutes end to end, most of it the download.

The short version:

```python
# in a Colab GPU notebook (G4), having uploaded colab/h3_colab_setup.py
!python h3_colab_setup.py
# -> READY / COMFY_URL=https://….trycloudflare.com / COMFY_TOKEN=…
```

```powershell
cd E:\H3Minimax\backend
.\setup-colab.ps1 -Url https://….trycloudflare.com -Token …   # writes .env + builds workflows
.\run.ps1                                                      # :8000

cd E:\H3Minimax\frontend
npm install ; npm run dev                                      # http://localhost:5173
```

The Vite dev server proxies `/api` → `:8000`, so you only open
**http://localhost:5173**. The **Live** badge lights up when the Colab ComfyUI answers.

## How the workflow gets built

`python -m app.tpl2api t2v i2v` pulls the official Comfy-Org MiniMax-H3 templates,
flattens their subgraph into ComfyUI **API format**, switches the turbo LoRA on, and
writes `backend\workflows\{t2v,i2v}.json` plus the `mapping.json` that says which node
fields the UI's params patch. It reads the node schemas from your running ComfyUI
instead of guessing them, so it fails with a readable error rather than producing a
graph that renders garbage. See [backend/workflows/README.md](backend/workflows/README.md)
to override any of it by hand.

### Model facts the UI respects
- 24 fps, **5–15 s**; `num_frames` snaps to the next `17·n + 5`.
- Short edge 768 (native: 1344×768 / 768×1344) or 544 (fast). Multiples of 32.
- **Crop your input image to the output aspect ratio** — the H3 node stretches it.
- **No** negative prompt and **no** guidance scale: the checkpoint is guidance-distilled.
- 8 steps with the turbo LoRA; `res_multistep` sampler.
- Video + stereo audio (32 kHz) are generated jointly in one pass.
- Dialogue goes in the prompt as `<d>[Vietnamese] line</d>`. See COLAB.md for the
  prompting rules that actually matter.
- 2K output needs the separate H3-Regenerate-2K step (not included here).

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/config` | backend / ComfyUI status |
| POST | `/api/generate` | multipart: `mode`, `prompt`, `num_frames`, `num_inference_steps`, `seed`, `width`, `height`, `image`, `last_image` |
| GET | `/api/jobs` | recent jobs |
| GET | `/api/jobs/{id}` | one job (status, logs) |
| GET | `/api/outputs/{file}` | the generated mp4 |

## Other ways to run it

- **Your own ComfyUI** (local GPU, any machine): set `COMFY_URL` to it and run
  `app.tpl2api`. Nothing about the backend is Colab-specific — Colab is just where the
  GPU is cheapest. A 16 GB card needs the INT8/GGUF weights and group offload; there is
  no fp8 on Turing.
- **Local diffusers**, full bf16 — `H3_BACKEND=diffusers`, ~130 GB of weights and 80 GB
  VRAM (or 32 GB + ~75 GB host RAM). Kept for people who own the hardware:
  see [DEPLOY.md](DEPLOY.md).
- **`H3_MOCK=1`** renders a placeholder clip with no model at all, to smoke-test the UI.

## Notes
- Check MiniMax-H3's community license before self-hosting in your region.
- Generation is serialized (one GPU); jobs queue behind each other.
- Job history is in memory — it resets when the backend restarts (mp4s stay on disk in
  `backend\outputs`).
- A rented GPU bills while idle. Shut it down when you stop: `colab/h3-colab.sh down`.
