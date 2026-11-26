# Generate on a rented Colab GPU

This is the path to use. ComfyUI and the MiniMax-H3 weights live on a Colab GPU you
rent by the hour; this repo's backend talks to it over an authenticated tunnel and
the UI behaves exactly as if the model were local. Your own machine never loads a
model, so a laptop is enough.

| | local `diffusers` (DEPLOY.md) | **Colab + ComfyUI (here)** |
|---|---|---|
| weights to download | ~130 GB bf16 | **42 GB** int8-convrot |
| GPU needed | 80 GB VRAM, or 32 GB + 75 GB RAM | **none of your own** |
| first setup | hours | **3–6 min** |
| per 6–8 s clip | minutes, if it fits at all | **1–2.5 min** |
| cost | your hardware | ~10 compute units/hour |

On a Google AI Ultra plan that is roughly 100–200 GPU hours a month (1,000–2,000 CU),
AI Pro about 50. Idle time bills too, so step 4 matters.

Approach and numbers follow [ISEMI's MiniMax-H3 on Colab guide](https://isemi.io/blog/run-minimax-h3-google-colab);
the scripts here are this repo's own implementation of it.

---

## What machine to provide

The default profile is `quality`: the unpruned 33B DiT, an int8 text encoder, an
fp16 VAE and 30 undistilled steps, plus the 8-step turbo LoRA for draft passes.
Weights load in turn, so what the card has to hold is the **biggest single stage
(39 GiB)**, not the 64 GiB download.

| Component | GiB |
|---|---|
| `minimax_h3_fl2va_int8_convrot` (unpruned DiT) | 31.70 |
| `qwen3vl_32b_minimax_h3_int8_convrot` (encoder) | 25.28 |
| `minimax_h3_video_vae_fp16` | 4.85 |
| `minimax_h3_fl2v_turbo_8step` (drafts only) | 1.82 |
| `minimax_h3_audio_vae_fp32` | 0.56 |
| **download** | **64.21** |
| **peak resident** (encoder alone, or everything else) | **38.93** |

GiB throughout, matching what `nvidia-smi` reports. On a card with room for it,
`--encoder bf16` swaps the 25.28 GiB encoder for the 47.97 GiB one: 86.90 GiB to
download and a 47.97 GiB peak. The encoder is what reads the prompt, and the one
published measurement puts a bf16 encoder at LPIPS 0.044 from the bf16 reference
against 0.079 for a quantized one behind the same denoiser -- it roughly halved
the drift. The script says so when the card fits it.

| GPU | Verdict |
|---|---|
| **80–96 GiB** — H100 80G, A100 80G, RTX PRO 6000 | Everything stays resident, `--highvram`, and `--encoder bf16` fits. What to aim for. |
| **48 GiB** — A6000, L40S, RTX 6000 Ada | Weights fit with room over the 39 GiB peak, but one reported 362-frame run at 1344×768 asked for a single 47 GiB allocation. Fine for ~5 s clips, tight at 15 s. |
| 40 GiB — A100 40G | Borderline: 39 GiB of weights leaves nothing for activations. Expect offload. |
| under 40 GiB | `quality` thrashes host RAM. Use `--profile balanced` (39 GiB down, 25 GiB peak) or `fast` (35 / 20). |

The script measures this and warns before it starts.

### What to actually rent

**RunPod Community, RTX PRO 6000 (96 GB), ~$1.69/hr**, with a **network volume**
so the 67 GB downloads once instead of every session ($0.07/GB-month, so ~$10.50
for 150 GB; it survives teardown, and RunPod charges no egress). Start from an
official PyTorch template on a CUDA 13.0 base and set the pod's allowed-CUDA
filter to 13.0+, then confirm with `python -c "import torch; print(torch.version.cuda)"`.

Two things to know about that card. It is Blackwell (sm_120), and Blackwell has
open ComfyUI reports of illegal-address crashes on video models and black output
under Sage Attention -- so test a short clip before a long session, and leave
Sage off (the script already does). If you hit any of that, **H100 PCIe community
(~$1.99/hr)** is the boring, well-tested answer; **A100 80G (~$1.19/hr)** is
cheaper and slower.

Rough cost: a 15 s clip at 1344x768 and 30 steps lands around **$0.60-1.10**,
extrapolated from a measured H200 run at lower resolution -- nobody has published
a 15 s / high-res / full-model benchmark, so treat it as an estimate, not a quote.

One more consideration, not legal advice: the H3 community license excludes the
US, EU, UK and South Korea, and a rented GPU sits in a datacenter somewhere.
Prefer a region outside those four if the card is in stock there.

Also on the machine:

- **Linux.** The script shells out to `nvidia-smi` and fetches `cloudflared-linux-amd64`.
- **PyTorch built for CUDA 13.0.** Comfy-Org's own note: prefer `int8_convrot`
  "if you are able to use pytorch with cu130". Without it you fall back to
  `fp8_scaled`, which is worse.
- **64 GB+ host RAM** — offload staging, and the download itself.
- **100 GB+ free disk** for `quality` (67 GB of weights plus ComfyUI).
- Outbound HTTPS, for Hugging Face and the cloudflared tunnel.

Nothing else: no ComfyUI, no Python packages, no model files. The script installs
all of it. On a non-Colab box, point it at the right root:

```bash
H3_COLAB_ROOT=/workspace python h3_colab_setup.py
```

## 0. Rehearse first (optional, almost free)

Before spending compute units on 42 GB, you can prove the whole chain — tunnel,
token, workflow build — on a **CPU runtime**:

```python
# Colab, Runtime -> Change runtime type -> CPU
!python h3_colab_setup.py --dry-run
```

It installs ComfyUI, starts it with `--cpu` and tunnels it. No GPU, no weights, so it
cannot render — but it serves `/object_info`, which is all `app.tpl2api` needs. Run
step 2 against it and you will know the token works and the workflows build before any
GPU is involved. Then switch the runtime to G4 and do it for real.

## 1. Rent the GPU and install H3

Ask for **G4** (RTX PRO 6000, 96 GB, Blackwell). It runs the NVFP4 text encoder, which
is 15.7 GB instead of 27.1 GB — that is what makes the download 42 GB and the setup a
few minutes. **H100** works too; the script then picks the INT8 encoder automatically.

### Option A — notebook (works on Windows, no CLI)

1. Open <https://colab.research.google.com> → new notebook → **Runtime → Change runtime
   type → GPU → G4**.
2. Upload `colab/h3_colab_setup.py` (the file-tray on the left), or paste its contents
   into a cell.
3. Run one cell:

   ```python
   !python h3_colab_setup.py                       # quality (default)
   # !python h3_colab_setup.py --encoder bf16      # + better prompt adherence, 80 GiB+ card
   # !python h3_colab_setup.py --profile balanced  # smaller, pruned DiT + 8-step LoRA
   # !python h3_colab_setup.py --profile fast      # smallest
   # !python h3_colab_setup.py --ref2v             # + voice-sample mode
   ```

   | Profile | DiT | Steps | Download | Peak | Use it when |
   |---|---|---:|---:|---:|---|
   | `fast` | pruned w6a8 `14.89` | 4 | 34.50 | 19.89 | the card is tight |
   | `balanced` | pruned int8 `19.53` | 8 | 39.14 | 24.53 | a 24–32 GiB card |
   | `quality` *(default)* | **unpruned 33B** int8 `31.70` | 30 | 64.21 | 38.93 | 48 GiB+ card |

   All GiB. `quality` also keeps the video VAE in fp16 instead of int8 — it is the
   last step before pixels, so quantizing it shows up directly — uses the int8
   text encoder rather than the 4-bit one, and samples the base model with no
   turbo LoRA. It still downloads the 8-step LoRA, because that is what the
   draft pass runs on.

4. Wait for `READY` and copy the two lines it prints:

   ```
   READY
   COMFY_URL=https://something-random.trycloudflare.com
   COMFY_TOKEN=xJ3f…
   ```

Keep the notebook tab open. The cell finishes but ComfyUI, the proxy and the tunnel
keep running — the script starts them detached on purpose.

### Option B — Colab CLI (Linux, macOS, or WSL)

```bash
uv tool install google-colab-cli      # or: pip install google-colab-cli
colab auth                            # opens a sign-in link
cd colab && ./h3-colab.sh up          # rents a G4, installs, prints URL + token
```

`./h3-colab.sh status` shows the GPU and your CU balance, `logs` tails ComfyUI,
`down` releases the machine. The CLI is Linux/macOS only, which is why Option A
exists.

---

## 2. Point this repo at it

```powershell
cd E:\H3Minimax\backend
.\setup-colab.ps1 -Url https://something-random.trycloudflare.com -Token xJ3f…
```

That writes `COMFY_URL` / `COMFY_TOKEN` into `.env` and then builds the workflows,
which also proves the tunnel and token work. On Linux/macOS do it by hand:

```bash
cd backend
cp .env.example .env            # then edit COMFY_URL and COMFY_TOKEN
COMFY_URL=… COMFY_TOKEN=… python -m app.tpl2api t2v i2v
```

`app.tpl2api` downloads the official Comfy-Org H3 templates, flattens their subgraph
into API format (what the ComfyUI web UI's "Save (API Format)" would give you), turns
the turbo LoRA **on**, and writes `workflows/t2v.json`, `workflows/i2v.json` and a
matching `workflows/mapping.json`. It asks the Colab ComfyUI for its node schemas
rather than guessing them, so a mismatch is an error you can read instead of a video
that renders nonsense. Re-run it with `--refresh` after Comfy updates a template.

You should see something like:

```
[t2v] video_minimax_h3_t2v
  folded ComfyMathExpression -> 124
  folded ComfySwitchNode -> 8
  wrote t2v.json (15 nodes) and mapping.json
```

## 3. Run the UI

```powershell
cd E:\H3Minimax\backend ;  .\run.ps1      # terminal A -> :8000
cd E:\H3Minimax\frontend ; npm install ; npm run dev   # terminal B -> :5173
```

Open <http://localhost:5173>. The **Live** badge lights up when the Colab ComfyUI
answers. Generate, and the mp4 (with stereo audio) lands in `backend\outputs`.

You can also open ComfyUI itself in a browser — the script prints a `BROWSER_UI` link
with the token in it. Handy for editing the graph by hand; `tpl2api` keeps working
against whatever node classes that ComfyUI has.

## 4. Release the machine

It bills while idle, so this is not optional:

```bash
./h3-colab.sh down      # CLI
```

or, in the notebook: `!python h3_colab_setup.py --stop`, then **Runtime → Disconnect
and delete runtime**. Check for strays with `colab sessions` — a duplicate session is
the usual reason a balance drops fast.

---

## Draft, then final — on the same weights

`quality` installs the 8-step turbo LoRA even though the final graph doesn't use
it, and `app.tpl2api` builds a second graph, `<mode>.draft.json`, that does. Both
graphs load the **same** DiT, encoder and VAE, so switching between them patches
a LoRA and reloads nothing.

That makes seed-hunting cheap without making it misleading. The one measured
study of H3's turbo LoRAs (100 clips per setting, VLM-judged) found the 8-step
LoRA held its usable-clip rate and moved identity only 2.90 → 2.82, while the
4-step one visibly lost realism and detail. So a draft is close enough to judge
framing, motion and timing by — then you spend the 30 steps on the one you kept.

In the UI: a **Pass** selector, and on any finished draft a **Render final at
this seed** button. Every job prints and records the seed it used, random ones
included — a result you can't reproduce isn't worth much.

Comfy's own H3 docs give the same advice from the other direction: turn Turbo
off for final renders.

## Where the speed actually comes from

Nothing in this repo's Python affects render time — `comfy.py` queues a job and
polls. Every lever is on the ComfyUI side, and they multiply:

| Lever | Effect | How |
|---|---|---|
| **Steps** | 30 → 8 → 4 is **4–8× fewer forward passes**. Biggest lever by far. | the draft pass, or `--profile` |
| No CFG | halves the passes *per* step | built in — the checkpoint samples at CFG 1 |
| **DiT size** | less weight moved per step | `fast` 14.89 GiB vs `quality` 31.70 GiB |
| **Resolution** | the 544 short edge is ~2.3× faster per step than 768 | "Quality: Fast" in the UI |
| **Offload** | staying inside VRAM is far faster than spilling to host RAM | set automatically from detected VRAM |
| Frame count | linear in render time | the duration slider |

`h3_colab_setup.py` picks ComfyUI's memory mode from your card against the
weights it just downloaded: `--highvram` when everything fits with room to
spare, ComfyUI's normal load-and-evict in the middle, `--lowvram` when it does
not fit. Add anything else with `--comfy-arg`, e.g.
`--comfy-arg --use-sage-attention` if you installed SageAttention.

Keep the step count and the LoRA in agreement — an 8-step LoRA sampled at 4
steps looks half-finished, and 4-step weights at 8 steps just burns time. The
setup script prints the `tpl2api` line that matches the profile it installed.

## Settings that matter

- **24 fps, frame count must be `17k + 5`.** 5 s = 124, 6 s = 158, 8 s = 192,
  10 s = 243, max ~15 s. The UI's duration slider already snaps to this grid.
- **Resolution**: 768 short edge — `1344×768` landscape, `768×1344` portrait. The
  H3 node *stretches* its input image, so **crop your image to that aspect ratio
  before uploading** or the result is visibly squashed.
- **Steps**: 8, with the 8-step turbo LoRA (`res_multistep` sampler). `tpl2api`
  wires this up; pass `--no-turbo` for the template's slower 20-step path.
- **No negative prompt, no CFG** — the checkpoint is guidance-distilled.
- 2K output needs the separate H3-Regenerate-2K step, which is not part of this repo.

## Writing prompts for H3

Audio is generated jointly with the video, so the prompt describes both.

### Vietnamese dialogue: don't let H3 speak it

H3's model card names **11 stably-supported languages** — Arabic, Chinese,
English, French, German, Italian, Japanese, Korean, Portuguese, Russian,
Spanish. **Vietnamese is not among them.** The only published non-English audit
(Mandarin, vendor-run) found ~83% accuracy with *tone flattening* on high-motion
shots as a named failure mode — and Vietnamese has six tones, so that is the
failure that matters most. Nobody has published a Vietnamese test either way.

So for Vietnamese speech, don't ask H3 for it. Write the video silent and dub:

1. **TTS** — [VieNeu-TTS v3 Turbo](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo)
   (Apache-2.0, 48 kHz, 23 preset northern/central/southern voices, zero-shot
   cloning from a 3–8 s sample). The only confirmed native-Vietnamese model with
   open weights. Re-roll bad takes; it is cheap, unlike a re-render.
2. **Video** — prompt the shot with no `<d>` tag at all, and add *"lips closed,
   nobody speaks"* so H3 doesn't invent mouth movement.
3. **Lip-sync** — drive the mouth from the TTS track with
   [InfiniteTalk](https://github.com/MeiGen-AI/InfiniteTalk) (Apache-2.0,
   video-to-video dubbing, works through ComfyUI-WanVideoWrapper), or
   LatentSync 1.6 for a face-only fix.
4. **Mux** — the TTS track is the source of truth for timing. Snap the clip to
   `17n+5` frames at 24 fps nearest the audio length, then
   `ffmpeg -i v.mp4 -i line.wav -c:v copy -c:a aac -ar 48000 -shortest out.mp4`.

Before committing to that pipeline, it is worth one 8-second test: give H3 a
Vietnamese line and have a native speaker listen. If it passes, native audio is
far simpler. The prediction is that it won't, but nobody has checked.

### The documented format

The model was trained against a **structured three-field prompt**, which is also
what MiniMax's own Context IR prompt-expander emits:

```
integrated_multimodal_description: [Shot 1] Live-action, cinematic. Medium
  close-up of a woman in her 30s (S1) … she says <d>[English] I get off at the
  next station.</d> Then silent, lips closed. The camera pushes in with small
  amplitude at slow speed. One continuous shot, no cuts.
overall_soundscape: Steady rain on the shelter roof, distant traffic hiss.
non_diegetic_music: N/A
```

- `<d>[Language] words</d>` holds **only** the language tag and the spoken words.
  Voice, delivery and identity go *outside* it, next to a `(S1)` speaker id.
- `(S1)`, `(S2)` are stable ids, assigned in order of first speaking and kept
  across shots. Non-speaking characters get none.
- `[Shot 1]` has no timestamp; later shots carry strictly increasing `MM:SS.mmm`
  cut times. Budget roughly one cut per 3 s.
- **Always write `non_diegetic_music: N/A`** unless you want a score. This is the
  most-cited fix for unwanted music.
- Camera moves use the documented vocabulary (Push In, Pan Left, Arc Shot,
  Tracking Shot, Shake Slightly, …) plus an amplitude and a speed. Bare "slow
  dolly-in" barely moves the camera at 768p; naming the framing change does.
- Length: 150–250 words for a single shot, 350–450 for a complex one. Under ~100
  words gives flat results. Dialogue runs about 2.5 words per second.

### Rules that hold regardless of format

- **Describe the voice** (gender, age, accent, deep/bright) and add *"nobody says
  anything else"* — otherwise other characters start talking.
- **Do not write emphatic instructions** like `IMPORTANT — she says EXACTLY…`. H3
  reads those words out loud.
- **Quotes are reserved for on-screen text.** Putting speech in quotation marks
  burns in subtitles; speech belongs in `<d>` and nowhere else.
- **Lock the scene down** for image-to-video: the video starts exactly from the input
  frame, only people already in it appear, nobody walks in, nobody is duplicated, the
  camera moves only when the scene calls for it.
- If the clip is much longer than the line, add *"then silent, lips closed"*.
- There is **no negative prompt** — the checkpoint is guidance-distilled and
  samples at CFG 1. Everything above is positive phrasing for that reason.
- Dialogue timing is not reliable: a line scheduled at 3.5 s has been observed
  landing at 5.8 s. Leave slack rather than packing lines.

MiniMax's own [prompt guide](https://huggingface.co/MiniMaxAI/MiniMax-H3) goes further.

## When something goes wrong

| Symptom | Cause / fix |
|---|---|
| Cell prints `ERROR …` | the message says what failed; `h3-logs/comfyui.log` on the VM has the detail |
| Cell got cut off mid-download | it went quiet too long. The script heartbeats every 20 s; re-run it, nothing re-downloads |
| `G4` unavailable | take `H100` (`--gpu H100`); the INT8 encoder is picked for you |
| Can't rent another GPU | about 3 concurrent GPUs is the cap |
| `tpl2api` says *not installed on this ComfyUI* | the VM is on an older ComfyUI. Re-run setup with `--comfy-tag v0.46.1` or newer |
| `tpl2api` says *no longer line up with the template* | A node class gained or lost a widget in the middle, so values would shift onto the wrong inputs. `--refresh` to re-pull the template; if it persists, pin ComfyUI to the tag the template targets. (Widgets merely *added at the end* are fine — those take ComfyUI's own defaults.) |
| Backend says *ComfyUI not reachable* | the tunnel hostname changes every session — re-run `setup-colab.ps1` with the new URL |
| 401 from the tunnel | `COMFY_TOKEN` in `.env` does not match what the cell printed |
| Character reads its own name, or says the line twice | use only the `<d>` tag, and *"says exactly once"* |
| A stranger appears / camera wanders | add the lock-in sentences above, then re-roll with a new seed |
| Output looks squashed | the input image was not cropped to 1344×768 / 768×1344 |
| Balance dropping fast | a duplicate or forgotten session. `colab sessions`, then stop the extras |

## What runs where

```
your machine                          Colab GPU (G4 / H100)
┌───────────────────────────┐         ┌──────────────────────────────────┐
│ frontend  :5173           │         │ cloudflared  (public https)      │
│   └─ backend :8000        │ ──────► │   └─ token proxy :8189           │
│        comfy.py           │  https  │        └─ ComfyUI :8188          │
│        tpl2api.py         │         │             MiniMax-H3, 42 GB    │
└───────────────────────────┘         └──────────────────────────────────┘
```

The proxy is there because a `trycloudflare.com` hostname is public and ComfyUI has
no authentication of its own: without it, anyone who learned the URL could queue jobs
on your GPU and read files through `/view`. It accepts the token as a bearer header
(the backend), a `?token=` query (your browser, which then gets a cookie), and relays
WebSockets so the ComfyUI UI still works. `--no-auth` skips it, and says so loudly.
