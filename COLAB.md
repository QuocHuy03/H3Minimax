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

**Unpruned is not a free win.** ComfyUI issue #15426 (open) reports every 17th
frame coming out ~30 brightness units darker — 17 is the video VAE's temporal
chunk, so a 362-frame clip would flicker 21 times. The reporters saw it on the
**full INT8 and full BF16** builds and *not* on the pruned INT8 one, and
MiniMax-AI issue #85 says the same. Two causes are proposed: `encode_temporal`
encoding each chunk independently, or a `.to(dtype)` cast on the time embedding
in `comfy/ldm/minimax/model.py` (diffusers keeps it fp32); one commenter says
removing that cast fixed it. Against that, a Chinese deployment guide reports
the pruned build has weaker detail on people and photoreal shots. So it is a
genuine trade: unpruned for detail, pruned to dodge the flicker.

Rather than guess, the backend now **measures it**. Every finished job runs
`app/qc.py`, which reads per-frame luma and warns when dark frames land on the
17-frame grid, or when the clip comes back nearly black (the Blackwell bf16
fault). The warning shows up in the job log and in `/api/jobs`, so a bad render
is caught before it is used rather than after it is published.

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

### Running it free

**Modal's Starter plan includes $30 of compute a month**, which at $1.95/hr for
a 48 GiB L40S is about **15 hours** — enough to render, not enough to work all
day. Volumes are $0.09/GiB-month with the first TiB free, so the 64 GiB of
weights costs nothing to keep between sessions. Don't start from scratch:
[caru-ini/modal-comfyui](https://github.com/caru-ini/modal-comfyui) (55★, last
pushed 2026-10-31) wraps ComfyUI in `modal.web_server(8000)`, so it serves the
real UI **and** the HTTP API this backend talks to, with models pulled into a
Volume by a `models.py` you edit. Two catches: Modal's billing doc says a
payment method must be on file, and a cold start reloads 64 GiB from the Volume
as billed seconds.

A correction to an earlier version of this file: **Lightning AI is not the free
answer.** Its pricing page offers "up to 30 credits to start" — one grant, not
monthly — the billing FAQ says free credits "do not accumulate", and the page
never states which GPUs the free plan may use. At the L40S rates it lists
(inconsistently: $2.97, $3.54 and $4.21 per hour) 30 credits is about 8 hours
*once*, if a 48 GiB card is even allowed. Its terms page wouldn't render, so
whether the free plan permits a long-lived server and an outbound tunnel is
unknown — and ComfyUI plus cloudflared is exactly that shape.

### Running it on Novita

Novita is a straightforward fit, and in one way better than Colab: you can
**expose an HTTP port on a running instance**, so there is no tunnel at all.
Run the installer with `--no-tunnel`, expose the proxy port, and point the
backend at the address Novita gives you.

The architecture already matches that. ComfyUI binds `127.0.0.1:8188` and stays
private; only the token proxy listens on `0.0.0.0:8189`. **Expose 8189, never
8188** — ComfyUI has no authentication of its own, and an open 8188 is an open
shell on your GPU for anyone who finds it. Novita's port range is 1–65535 with
2222/2223/2224 reserved and a limit of 10 exposed ports per template.

```bash
# on the Novita GPU instance
pip install -q huggingface_hub
H3_COLAB_ROOT=/workspace python h3_colab_setup.py --no-tunnel --profile quality
# -> READY / COMFY_PORT=8189 / COMFY_TOKEN=...
```

```powershell
# on your machine, using the public address Novita maps to port 8189
cd E:\H3Minimax\backend
.\setup-colab.ps1 -Url https://<novita-host>:<mapped-port> -Token <token>
```

**Pick the GPU by the peak, not the price.** An RTX 5090 is 32 GiB and the
quality profile peaks at 38.93 GiB, so it does not fit — it runs by offloading
to host RAM, which is the slow path. On a 5090 use `--profile balanced` (24.53
GiB peak), which fits with room to spare. For the quality profile rent something
with 48 GiB or more.

Rough current rates, from third-party trackers rather than Novita's own page, so
check before you commit: RTX 5090 around **$0.365/hr spot** and $0.56–0.73
on-demand; H100 SXM around **$3.39/hr**. Sources disagree on H100 availability
on the self-serve page.

**Download the weights on a CPU instance first.** Novita has a separate
create-CPU-instance API and `networkStorages` that mounts by storage id and
mount point. Pulling 64 GiB takes 11–22 minutes, and there is no reason to pay
GPU rates for it. Download once onto network storage, then mount that storage on
the GPU instance. Volume disk size can be increased on a running instance but
**not decreased**, so size it right the first time.

Two things to check after the instance boots, because nothing in Novita's docs
answers them:

```bash
nvidia-smi                                    # driver must be r580+ for CUDA 13
python -c "import torch; print(torch.version.cuda)"
```

If torch is not a cu130 build, `int8_convrot` still works — it falls back to
eager `torch._int_mm`, same math, slower — so this is a speed check, not a
blocker. No Novita ComfyUI template or CUDA 13 image is documented, so assume
you are installing into a plain PyTorch image.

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

### How long it actually takes

Measured s/step at 1344x768 x 362 frames (15.08 s of video), and what 30 s of
video costs as two such passes:

| GPU | s/step | 30 s @ 8 steps | 30 s @ 30 steps | $ @ 30 steps | Source |
|---|---:|---:|---:|---:|---|
| B200 (fp8) | 6.3 | 5 min | 9 min | $1.22 | measured |
| H200 | ~19 | 8 min | 22 min | $1.31 | inferred from a 4x H200 run |
| **RTX PRO 6000 96 GiB** | **21.5** | 9 min | **24 min** | **$0.69** | measured |
| RTX 5090 (NVFP4) | ~30 | 11 min | 33 min | $0.38 | measured, with caveats |
| RTX 5090 (int8/bf16) | ~42 | 14 min | 45 min | $0.52 | inferred |
| RTX 4090 | ~45 | 15 min | 48 min | $0.27 | measured 59 s/step on GGUF |

**A6000, L40S, A100 and H100 have no published H3 measurement at all.** An
earlier version of this file recommended an A6000 at $0.33/hr as the cheapest
card that runs the quality profile; that was an extrapolation from memory
bandwidth presented as if it were known. It may still be true — the architecture
argument for int8 on Ampere holds — but nobody has timed it.

Time is **linear in steps plus a fixed cost**, which is what you would expect at
CFG 1 with no doubled passes. Fitting the one clean sweep (an H200 at 864x480 x
124 frames: 43.6 s at 20 steps, 20.5 s at 8, 13.0 s at 4) gives **1.875 s/step +
5.5 s**, which predicts 43.0 s at 20 steps against the 43.6 s measured. That
fixed term is why a 4-step LoRA buys 3.3x rather than 5x.

Frame count scales with an exponent near **1.3**, so 362 frames costs about 4x
per step what 124 does, not 2.9x.

One operational trap: on a 4090 at 345 frames, one tester had **6 of 7 runs
stall 3-17x slower** than the healthy 59 s/step, while 328 frames stayed stable.
That is a memory/offload cliff, and it means one successful run near the VRAM
limit does not prove the setup works.

One more consideration, not legal advice: the H3 community license excludes the
US, EU, UK and South Korea, and a rented GPU sits in a datacenter somewhere.
Prefer a region outside those four if the card is in stock there.

Also on the machine:

- **Linux.** The script shells out to `nvidia-smi` and fetches `cloudflared-linux-amd64`.
- **PyTorch built for CUDA 13.0 — for speed, not to work at all.** Comfy-Org says
  to prefer `int8_convrot` "if you are able to use pytorch with cu130", and
  ComfyUI's `quant_ops.py` disables the comfy-kitchen CUDA backend when torch's
  CUDA is below 13, logging that you need cu130 for the optimized path. But it
  then falls back to **eager `torch._int_mm`**: the same int8 math on the same
  weights, just slower. So cu130 buys speed (one measured 5090 run went from
  13.5 to 7.4 s/step), and *not* having it does **not** force you down to
  `fp8_scaled`. Driver must be r580+ for CUDA 13 either way.
- **Any architecture from Turing up, but pick by format.** CUDA 13.0 dropped
  Maxwell, Pascal and Volta; Ampere (sm_80/sm_86) is still supported, and
  comfy-kitchen's prebuilt wheels ship an sm_80 cubin. Its int8 kernels gate at
  sm≥7.5, and the rowwise quantizer at sm≥8.0, so an **A6000 or A100 clears
  both**. That matters because **fp8 needs sm≥8.9 — Ampere has no fp8 hardware
  at all**, which makes `int8_convrot` the *best* choice there rather than a
  compromise. An RTX A6000 48 GiB at RunPod community prices (~$0.33/hr) is the
  cheapest card that holds the full quality profile. Nobody has published an
  H3-on-Ampere run, so smoke-test one clip before a long session.
- **On Blackwell, do not load the plain bf16 DiT.** ComfyUI issue #15563 (open)
  reports all-black frames from bf16 H3 checkpoints on an RTX PRO 6000, while
  `int8_convrot` renders fine on the same card. The 4-step turbo LoRA merged
  into a bf16 build goes black too. Use `int8_convrot` and keep bf16 for an
  Ampere or Hopper card if you ever want a reference render.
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

### Don't buy speed with resolution

It is the obvious lever and it is the worst one. Two measurements say so.

A tester rendered the same scene at 864x480 on a 5090: the **close-up came out
clean and the wide shot came out mush**, and upscaling afterwards did not bring
the faces back. What matters is not the frame's resolution but **how many pixels
the face gets** — a face filling 10% of frame height is 48 px tall at a 480
short edge and 77 px at 768. The Comfy-Org thread on this converges on ~1.0 MP
as the floor for anything wider than a close-up.

So reframe instead. A close-up at 544 beats a wide shot at 544 followed by an
upscale, and it beats paying for 768p on a shot that didn't need it.

And **render-low-then-upscale is not the shortcut it sounds like**: nobody has
published a controlled comparison of it against a native 768p render; the H3
latent upscaler only resizes the latent and adds no detail, so it needs a second
sampling pass; and one measured hybrid run came in at 40.3 s against 51.5 s
native for a 5 s clip — an 11 s gap its own author called too small to matter
next to ~4 s of run-to-run jitter. Open-H3-Regenerate-2K-IC does accept 384/512/
576p drafts via `--lq`, but that path outputs **768p, not 2K**.

One footnote on limits: the documented native-area ceiling is 1,032,192 px, so
1344x768 (0.98 MP) is inside it and 1376x768 is 2.4% over. Nothing enforces it —
ComfyUI has accepted a 1920x1088 graph, twice the native area, without a warning
— but someone reported badly distorted faces at exactly 1376x768, so stay at or
below 1344x768.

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

## Steering the motion instead of describing it

Prompt words are a weak handle on camera movement. The Fun ControlNet Union
patch gives a real one: you hand it a **pose skeleton, depth map or edge map**
per frame and the model follows it.

```bash
python h3_colab_setup.py --profile quality --control     # +2.3 GiB
python -m app.tpl2api t2v i2v --profile quality --control
```

Then upload the control frames in the **Control frames** field. Three things
decide whether this works:

- **It wants preprocessed frames, not footage.** The docs are explicit that the
  skeleton sequence is the control video, not the RGB it came from. Feed raw
  video and you are asking the model to copy a picture of a person, not a pose.
  Canny comes from ComfyUI's Detect Edges; depth from Depth Anything 3 or MoGe;
  pose from an SDPose extractor.
- **One frame is legal** and holds for the whole clip, which is a cheap way to
  lock composition without constraining motion. A shorter control clip holds
  its last frame; a longer one is cut from the start.
- **Strength 1.0 is strongest.** `--control-strength 0.6` loosens it when the
  control is fighting the prompt. `start_percent`/`end_percent` restrict it to
  part of the denoising run, which is how you get a controlled opening that
  then moves freely.

It patches the MODEL exactly like a LoRA, so it stacks onto any profile. The
graph is built from Comfy-Org's own published template, and `validate()` refuses
to write a workflow if `ModelPatchLoader` or `MiniMaxH3FunControlNetApply` is
absent — ComfyUI **0.35.0+** is required (0.38.0+ for the undocumented "2.0"
patch variant, which is **not** what this wires).

This is also the honest answer to dull cuts. [`chain.py`](backend/app/chain.py)
hides a join inside prompted motion; a control sequence *is* the motion, so the
two work together: pick the join in **Ends on**, and give the outgoing clip a
control sequence that actually performs it.

## Where the speed actually comes from

Nothing in this repo's Python affects render time — `comfy.py` queues a job and
polls. Every lever is on the ComfyUI side, and they multiply:

| Lever | Effect | How |
|---|---|---|
| **Steps** | 30 → 8 → 4 is **4–8× fewer forward passes**. Biggest lever by far. | the draft pass, or `--profile` |
| No CFG | halves the passes *per* step | built in — the checkpoint samples at CFG 1 |
| **DiT size** | less weight moved per step | `fast` 14.89 GiB vs `quality` 31.70 GiB |
| **Resolution** | a 544 short edge runs at **0.40–0.55×** the time — not the ~2.3×-per-step figure that gets repeated | "Draft · 544" in the UI, but read the warning below |
| **Duration** | **superlinear**: 124 → 362 frames measured 5.6× the time for 2.9× the frames (exponent ≈1.6), because attention is quadratic in tokens and 15 s at 768p is ~91.7k of them | nothing to set; it is why a 15 s clip costs more than three 5 s ones |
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

## Making a 16 GiB Turing card beat a 12 GiB Ampere one

A Quadro RTX 5000 (sm_75, 16 GiB) is the wrong shape for H3 on paper: no BF16
tensor cores, no TF32, no `cp.async`, INT8 only at `m8n8k16`, 64 KiB of shared
memory per block. The published 3060 12GB runs look better than it should
manage. There is still a way to win, and it is not about the chip.

### 1. Fit the whole stack on the card

A GGUF stack fits at 16 GiB and **does not fit at 12 GiB**, so this is the one
advantage the card has over the 3060 by construction:

| Component | File | GiB |
|---|---|---|
| DiT | `minimax_h3_fl2va_pruned-Q4_K.gguf` | 10.64 |
| Encoder | `MiniMax-H3-TextEncoder-Qwen3VL-32B-11.5G_vis.gguf` | 11.78 |
| Video VAE | `minimax_h3_video_vae_int8_convrot` | 2.62 |
| Audio VAE | `minimax_h3_audio_vae_fp32` | 0.56 |
| Turbo LoRA | 4-step | 1.82 |
| **Peak stage** | DiT + VAE + LoRA | **15.08** |
| **Download** | | **27.42** |

15.08 GiB against a 16 GiB card: **resident, no offload**. The same stack on a
3060's 12 GiB does not fit. The download is also 7 GiB *smaller* than `fast`.

**How much that is worth is not measured, and the arithmetic argues against
the obvious story.** Streaming 10-15 GiB across PCIe 4.0 at a realistic
25 GB/s is roughly 0.6 s per step, against steps that take 60-250 s — under 2%.
So residency alone is not where a 2-4x would come from. What it buys that is
real: VRAM left over for activations, which is what stops the thrash that the
community reports describe (a 12 GiB card with 16 GB of system RAM freezes;
with 32 GB it finishes). Treat this as the fix that lets the larger canvases
run at all, not as the fix that makes them fast.

Swap the int8 VAE for fp16 and the peak goes to 17.31 GiB, which does not fit.
Drop to `Q3_K` (8.16 GiB) for 12.60 GiB peak and real headroom for activations.

Sizes above are from the Hugging Face API, not from a blog. The DiT quants are
in `unsloth/MiniMax-H3-GGUF`; the encoder is `pottokao/…-TextEncoder-16GB-GGUF`
(Apache-2.0, and the repo is named for this exact case).

**Unverified part:** this needs GGUF loader nodes (`ComfyUI-GGUF`), and the
sources disagree on whether the stock pack lists H3 or whether the `leejet`
fork is required. Check `/object_info` on the machine before planning around
it — `tpl2api` will refuse to write a graph naming a node class that is absent.

### 2. Sparse attention built for sm_75

`kanglehao/Veda-on-ComfyUI-sm75-2080ti` (MIT) is a Veda fork with a hand-written
Turing kernel, because Triton will not emit int8 `mma` for sm_75. Its published
dense-vs-sparse numbers on one 2080 Ti:

| Resolution | dense | with Veda | speed-up |
|---|---|---|---|
| 512×512 ×124 | 63.3 s/step | 34.6 s/step | 1.83× |
| 768×768 ×124 | 251.6 s/step | 60.5 s/step | **4.16×** |

It adds a `VedaSparseAttention` node, MODEL in and MODEL out, which sits after
the LoRA loaders and before the guider — the same slot as the ControlNet apply
node. ComfyUI ≥ 0.37, `ninja` on PATH, kernel JIT-compiled on first use, and a
275 MB predictor in `ComfyUI/models/veda/`.

**What is verified and what is not.** The repo is socially thin — 5 stars, one
squashed commit, no issues — so the table above was worth checking at source.
The kernel is real: `kernels/sage_cuda/src/sparse_int8_mma.cu` is 39 KB and
carries

```
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
  "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
```

which is exactly the Turing int8 path its README claims, plus a `__dp4a`
fallback, a unit and GPU test suite, a CI workflow and `tools/bench_attention.py`.
That also explains the contradiction: the import was one squashed commit of
upstream, so `docs/hardware.md` is upstream's stale table saying sm_75 errors,
while the README documents what the fork added.

The **speed-up numbers are still unreproduced prose from one README.** A real
kernel is not a checked benchmark. So turn on `verbose`, confirm it reports the
`cuda-int8-mma-sm75` backend rather than a fallback, confirm `skipped` is not 0
(on a short clip it has nothing to skip and should be bypassed), and time it
yourself before believing 4.16×.

### 3. SageAttention is a maybe, not a given

Upstream SageAttention does not build for sm_75. Forks and a Triton path exist,
and one report has SageAttention 2.2.0.post3 with `triton-windows<3.3` working
on Windows Turing while 3.4.0 and 3.8.0 fail to compile. So
`--comfy-arg --use-sage-attention` may simply do nothing here. Try it, read the
log, and move on — the 3060 reports that look fastest had Sage, which is part of
why they look fast.

### 4. Stay at 864×480

This matters more on Turing than anywhere else, and it is why the cost model's
resolution exponent was raised to 1.70 (see `costs.py`). The Veda dense pair
above is 2.25× the pixels for 3.975× the time. At the native 1344×768 canvas the
real cost is roughly **1.9× what linear scaling predicts**:

| Clip | 864×480-class | native 1344×768 |
|---|---|---|
| 10 s, `fast` 4 steps | ~8 min | **~25 min** |

Every fast community number is at 864×480. That is not a coincidence.

## Settings that matter

- **24 fps, frame count must be `17k + 5`.** 5 s = 124, 6 s = 158, 8 s = 192,
  10 s = 243, max ~15 s. The UI's duration slider already snaps to this grid.
- **Resolution**: 768 short edge — `1344×768` landscape, `768×1344` portrait. The
  H3 node *stretches* its input image, so **crop your image to that aspect ratio
  before uploading** or the result is visibly squashed.
- **Steps**: 30 on the base model by default (`res_multistep` + `simple`), or 8
  with the turbo LoRA on the draft graph. `tpl2api --profile <name>` wires
  whichever matches the weights that were installed.
- **No negative prompt, no CFG** — the checkpoint samples at CFG 1.
- 2K: MiniMax's own H3-Regenerate-2K is API-only, but NVIDIA's
  **Open-H3-Regenerate-2K-IC** has open weights and runs on core ComfyUI nodes
  (≥0.46). It is a second workflow fed by the finished mp4, built on the
  **Ref2VA** DiT with three LoRAs stacked, and it is not wired into this repo yet.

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

1. **TTS.** There is one real head-to-head, [ViTTS-Bench](https://github.com/yoonjae26/vietnamese-tts)
   — 50 sentences scored by PhoWhisper, one author, one reference voice, so read
   it as indicative rather than settled:

   | Model | WER | Tongue-twister WER | Speaker similarity | License |
   |---|---:|---:|---:|---|
   | IndexTTS-2 Vietnamese | **1.8%** | 12.2% | **0.741** | commercial use needs permission |
   | F5-TTS-Vietnamese-1000h | 3.0% | 14.9% | 0.731 | CC-BY-NC-SA |
   | **VieNeu-TTS v3 Turbo** | 3.3% | 18.9% | 0.656 | **Apache-2.0** |
   | viXTTS | 9.2% | 41.9% | 0.638 | non-commercial |
   | VietTTS | 12.0% | 41.9% | 0.728 | models CC-BY-NC |

   **VieNeu v3 Turbo is the pick** — third on accuracy, but the only one that is
   Apache-2.0 with no strings, runs in 0.9 GB, and has a ComfyUI node
   (`comfy-vieneu`). It also has the only preset Northern/Central/Southern
   voices. Known faults worth testing before you commit: issue #168 reports a
   southern voice drifting Northern, "ch"/"tr" confusion (*chưởng* read as
   *trưởng*), and some voices briefly reading in Thai; #173 reports pitch and
   tone drifting between sentences when cloning long passages. The maintainer
   says 3.6.2 fixed short sentences and code-switching.

   If the licence allows it, `zalopay/vietnamese-tts` (F5-based, **CC-BY-4.0**,
   so commercially usable) is the one to benchmark next — no published numbers.

   **No model anywhere has a published tone-accuracy metric.** WER through
   PhoWhisper is the only proxy, because a wrong tone usually decodes as a wrong
   word. Render your real script through two or three of these and listen.
2. **Video** — prompt the shot with no `<d>` tag at all, and add *"lips closed,
   nobody speaks"* so H3 doesn't invent mouth movement.
3. **Lip-sync** — drive the mouth from the TTS track with
   [InfiniteTalk](https://github.com/MeiGen-AI/InfiniteTalk) (Apache-2.0,
   video-to-video dubbing, works through ComfyUI-WanVideoWrapper), or
   LatentSync 1.6 for a face-only fix.
4. **Mux** — the TTS track is the source of truth for timing. Snap the clip to
   `17n+5` frames at 24 fps nearest the audio length, then
   `ffmpeg -i v.mp4 -i line.wav -c:v copy -c:a aac -ar 48000 -shortest out.mp4`.

**Do not expect Ref2VA to dub for you.** An audio reference there is a *voice
timbre* reference: the model generates new speech in that voice, it does not
replay your clip, so Vietnamese words and tones do not travel through it. HF
discussion #64 also reports garbled speech — "a mysterious language" — in the
silent stretches when the reference is longer than the line, with trimming the
reference to the line's length as the workaround.

Before committing to that pipeline, it is worth one 8-second test: give H3 a
Vietnamese line and have a native speaker listen. Make the line *diagnostic*:
put all six tones in it, ideally as minimal pairs (`ma má mả mã mạ mà`), on a
calm close-up with little motion — the one published non-English audit found
tone flattening specifically on high-motion shots. If it passes, native audio is
far simpler than this whole section. The prediction is that it won't, but after
searching Vietnamese, Thai and Cantonese sources, the honest position is that
**nobody has published a test either way**.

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
