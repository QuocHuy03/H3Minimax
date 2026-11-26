# MiniMax-H3 Video Studio

A self-hosted UI for the open-weight **MiniMax-H3 (Hailuo 3.0)** model — text→video
and image→video, with native stereo audio.

The model runs on **a GPU you rent by the hour** (Colab, RunPod, anywhere Linux).
Your machine only runs the UI, so a laptop is enough. Three profiles trade size for
output quality -- the default is the unpruned 33B DiT at 30 steps: **64 GiB of
weights with a 39 GiB peak on the card**, because the text encoder runs and is
freed before the DiT loads. `balanced` and `fast` are smaller.
See **[COLAB.md](COLAB.md)** for what machine to provide.

On Artificial Analysis's blind-vote leaderboard H3 is the top open-weight model
(1164 Elo, text-to-video) and sits within the confidence interval of the best
closed models. Every open alternative checked -- Wan 2.2, HunyuanVideo 1.5,
LTX-2.5, Kandinsky 6 -- is either silent, shorter, or lower-ranked.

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

### Draft and final, on the same weights

The default profile also builds `<mode>.draft.json`: the same DiT, encoder and
VAE with the turbo 8-step LoRA patched in. Nothing reloads between a draft and
its final render, so finding a seed is cheap and what you judged on the draft is
what the final keeps. The UI shows a **Pass** selector and, on a finished draft,
a **Render final at this seed** button.

Every job records the seed it actually used, including the random ones. Without
that a result you liked could not be reproduced.

### Building the graphs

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
- 30 steps on the base model, `res_multistep` + `simple`. Comfy's H3 docs default
  to 20 and suggest ~25 when motion matters; detail keeps improving to about 50.
  The turbo 8-step LoRA costs little (identity 2.90 -> 2.82 in the one measured
  study) and is worth it for drafts; the 4-step one visibly loses realism.
- Shift (12 video / 3 audio) is built into the model -- don't add a sampling node.
  Avoid the `normal` scheduler, which applies shift twice, and `res_multistep`
  with `beta`, which renders speckle.
- **Don't enable Sage Attention for finals.** It is the most-recommended H3
  speedup and also the cause of grayscale output at high resolution and int32
  overflow that silently corrupts long sequences -- H3's token counts reach that
  range at 768p x 362 frames.
- Video + stereo audio (32 kHz) are generated jointly in one pass.
- Dialogue goes in the prompt as `<d>[Language] line</d>`, with the voice described
  *outside* the tag next to a `(S1)` speaker id. **Vietnamese is not one of H3's 11
  stably-supported languages** -- for Vietnamese speech, generate silent video and
  dub it (see COLAB.md). See COLAB.md for the prompting rules that actually matter.
- 2K: MiniMax's own H3-Regenerate-2K is still API-only, but NVIDIA released
  **Open-H3-Regenerate-2K-IC** with open weights -- a refiner LoRA that takes the
  768p draft to 2560x1440 in 3 Euler steps, keeping the draft in context so faces,
  lip sync and sign text follow it. Audio is copied through untouched. Not wired
  into this repo yet.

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
- **Read [LICENSE-NOTES.md](LICENSE-NOTES.md) before commercial use.** H3 is
  open-weight, not open-source, and the licence reportedly restricts not just
  where you may run the weights but **where the finished video may be shown** —
  not the US, EU, UK or South Korea. The hosted API reportedly carries no such
  limit, so a global audience can make the API the compliant route and
  self-hosting the wrong one. That inverts the usual cost argument.
- Generation is serialized (one GPU); jobs queue behind each other.
- Job history is in memory — it resets when the backend restarts (mp4s stay on disk in
  `backend\outputs`).
- A rented GPU bills while idle. Shut it down when you stop: `colab/h3-colab.sh down`.
