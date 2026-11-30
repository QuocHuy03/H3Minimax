#!/usr/bin/env python3
"""Provision MiniMax-H3 + ComfyUI on a Google Colab GPU runtime.

One self-contained file on purpose: it is meant to be pasted into a single Colab
cell, or shipped with ``colab exec -s h3 -f h3_colab_setup.py``. It:

  1. reads the GPU and picks the text encoder that fits it (NVFP4 needs Blackwell),
  2. installs ComfyUI at a pinned tag -- that tag already ships the MiniMax H3 nodes,
  3. downloads the lightweight int8-convrot build (~42 GB) into the right model dirs,
  4. starts ComfyUI detached on 127.0.0.1:8188,
  5. puts a token-checking proxy in front of it and opens a cloudflared tunnel,
  6. prints ``READY`` with ``COMFY_URL`` / ``COMFY_TOKEN`` for the local backend.

Safe to re-run: nothing already on disk is downloaded twice, and an already
healthy ComfyUI is reused instead of started again.

Usage (Colab cell):
    !python h3_colab_setup.py                 # i2v + t2v models
    !python h3_colab_setup.py --models all    # + ref2va (voice-sample mode)
    !python h3_colab_setup.py --status
    !python h3_colab_setup.py --stop
"""
from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
# Native H3 nodes landed back in 0.30.0; this pin is for what came after, and
# the H3 fixes are spread across releases: 0.43.0 fixed H3 LoRAs, 0.44.0 added
# the latent upscaler and context windows, 0.45.0 added H3-image. 0.31.0/0.31.1
# are worth avoiding -- distorted audio was reported on both.
COMFY_TAG = "v0.46.3"
COMFY_REPO = "https://github.com/comfyanonymous/ComfyUI.git"
HF_REPO = "Comfy-Org/MiniMax-H3"
ROOT = Path(os.environ.get("H3_COLAB_ROOT", "/content"))
COMFY_DIR = ROOT / "ComfyUI"
STATE_FILE = ROOT / ".h3-colab-state.json"
LOG_DIR = ROOT / "h3-logs"

# Speed/quality profiles. Every file lives in the one HF repo, so a profile is
# just a different pick of DiT, turbo LoRA and video VAE.
#
# Where the speed actually comes from, largest lever first:
#   1. steps      -- 50 -> 8 -> 4 via the turbo LoRA. Linear in render time.
#   2. DiT size   -- a smaller quant moves less weight per step.
#   3. resolution -- the 544 short edge is ~2.3x faster per step than 768.
#   4. offload    -- spilling to host RAM is what makes a small card work at all,
#                    and also what makes it slow. Fit in VRAM if you can.
PROFILES = {
    "fast": {
        "dit": "diffusion_models/minimax_h3_fl2va_pruned_w6a8.safetensors",
        "lora": "loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
        "video_vae": "vae/minimax_h3_video_vae_int8_convrot.safetensors",
        "steps": 4,
        "encoder": "nvfp4",
        "fast_flags": True,
        "note": "6-bit DiT + 4-step LoRA: the quickest that still looks like H3",
    },
    "balanced": {
        "dit": "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        "lora": "loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
        "video_vae": "vae/minimax_h3_video_vae_int8_convrot.safetensors",
        "steps": 8,
        "encoder": "nvfp4",
        "fast_flags": True,
        "note": "int8 pruned DiT + 8-step LoRA",
    },
    "quality": {
        # The full 33B DiT, and the VAE left in fp16 -- it is the last step before
        # pixels, so quantizing it shows up directly in the output.
        "dit": "diffusion_models/minimax_h3_fl2va_int8_convrot.safetensors",
        "lora": None,  # no turbo LoRA: sample the base model directly
        "video_vae": "vae/minimax_h3_video_vae_fp16.safetensors",
        # 30, not 50. Comfy's own H3 docs default to 20 and suggest ~25 when
        # motion matters; the only report of anything beyond that puts the gain
        # in fine repeating detail up to ~50, measured on one seed. 30 covers
        # the documented range with margin instead of paying 2.5x the sampling
        # time for a number nobody has benchmarked.
        "steps": 30,
        # int8, not the 4-bit nvfp4: the text encoder is what the model reads the
        # prompt with, so its precision shows up as how well the shot matches.
        "encoder": "int8",
        # fp16_accumulation is NOT on here. It is widely assumed free, but no
        # one has measured it on a video DiT, ComfyUI documents --fast as
        # experimental and possibly quality-reducing, and Sparse VideoGen2
        # measured Wan2.1 at only 27-28 dB PSNR between attention backends --
        # video DiTs are precision-sensitive. The fast profiles keep it.
        "fast_flags": False,
        # Downloaded but not wired into the final graph. It is 1.8 GiB on top of
        # 37, and it buys a draft pass on the *same* weights: the turbo LoRA is
        # a patch on this exact DiT, so a draft and its final render share the
        # encoder, the DiT and the VAE, with nothing to reload between them.
        # That is what makes exploring seeds cheap -- the measured cost of the
        # 8-step LoRA is small (usable-clip rate held, identity 2.90 -> 2.82),
        # so a draft is close enough to judge framing and motion by, then the
        # keeper re-renders at 30 steps on the same seed.
        "draft_lora": "loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
        "draft_steps": 8,
        "note": "unpruned 33B DiT, int8 encoder, fp16 VAE, no turbo -- best output",
    },
}
# Needed by every profile.
COMMON_FILES = ["vae/minimax_h3_audio_vae_fp32.safetensors"]
# Fun ControlNet Union, added with --control: pose, depth or edge frames steer
# the motion instead of a prompt describing it. 2.3 GB, so it stacks onto any
# profile cheaply. The repo path's first segment is model_patches, which is
# exactly the ComfyUI folder ModelPatchLoader reads, so nothing special is
# needed to place it.
#
# This is the non-"2.0" file on purpose: it is the one Comfy-Org's published
# template and the ComfyUI docs wire up. A larger 2.0 variant exists in the same
# folder but has no documented graph, and the loader builds the patch from the
# file's own metadata, so it is not a drop-in swap.
CONTROL_FILES = [
    "model_patches/minimax_h3_fun_controlnet_union_pruned_int8_convrot.safetensors",
]
# Reference/voice-sample mode, added with --ref2v.
REF2V_FILES = [
    "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
    "loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
]
TEXT_ENCODERS = {
    # 15.7 GB. The repo's own README says this one "does not require Blackwell
    # GPU to use", so it is the default everywhere -- 11.4 GB lighter than int8.
    "nvfp4": "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    # 27.1 GB. What the quality profile uses: 8-bit holds the prompt better.
    "int8": "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
    # 51.5 GB. Unquantized. Only worth it if VRAM is genuinely free.
    "bf16": "text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors",
}


# --------------------------------------------------------------------------- #
# Output helpers
#
# The Colab CLI kills a cell that stays silent for too long, so every slow step
# runs under ``heartbeat()`` and prints a line every ~20 s.
# --------------------------------------------------------------------------- #
def say(msg: str) -> None:
    print(f"[h3] {msg}", flush=True)


def die(msg: str) -> "NoReturn":  # noqa: F821
    print(f"ERROR {msg}", flush=True)
    sys.exit(1)


class heartbeat:
    """Print ``label`` every ``every`` seconds while the block runs."""

    def __init__(self, label: str, every: int = 20):
        self.label = label
        self.every = every
        self._stop = threading.Event()
        self._t0 = 0.0

    def __enter__(self) -> "heartbeat":
        self._t0 = time.time()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def _loop(self) -> None:
        while not self._stop.wait(self.every):
            say(f"{self.label}… {int(time.time() - self._t0)}s elapsed")

    def __exit__(self, *_exc) -> None:
        self._stop.set()
        self._thread.join(timeout=1)


def run(cmd: "list[str]", cwd: "Path | None" = None, check: bool = True) -> int:
    """Run a command, streaming its output into this cell."""
    say("$ " + " ".join(cmd))
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None)
    if check and proc.returncode != 0:
        die(f"command failed ({proc.returncode}): {' '.join(cmd)}")
    return proc.returncode


# --------------------------------------------------------------------------- #
# GPU
# --------------------------------------------------------------------------- #
CPU_ONLY = {"name": "cpu", "compute_cap": "0.0", "cc_major": 0, "vram_mb": 0, "encoder": "int8"}


def gpu_info(allow_cpu: bool = False) -> dict:
    """Name + compute capability + VRAM, read from nvidia-smi (no torch needed)."""
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,compute_cap,memory.total",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        if allow_cpu:
            return dict(CPU_ONLY)
        die(f"cannot run nvidia-smi ({exc}). Is this a GPU runtime?")
    if out.returncode != 0 or not out.stdout.strip():
        if allow_cpu:
            return dict(CPU_ONLY)
        die("no GPU found. In Colab: Runtime -> Change runtime type -> GPU (G4 or H100).")
    name, cap, mem = (p.strip() for p in out.stdout.strip().splitlines()[0].split(","))
    major = int(float(cap)) if cap and cap[0].isdigit() else 0
    return {
        "name": name,
        "compute_cap": cap,
        "cc_major": major,
        "vram_mb": int(re.sub(r"[^0-9]", "", mem) or 0),
    }


def free_disk_gib(path: Path) -> float:
    return shutil.disk_usage(str(path)).free / 2**30


def host_ram_gib() -> float:
    """Total host RAM, or 0.0 when it cannot be read.

    This is the ceiling on CPU offload: weights evicted from the card land here,
    and below the total weight size they fall through to disk instead. Reads
    /proc/meminfo on Linux and falls back to os.sysconf, so it returns 0.0 on
    Windows rather than guessing.
    """
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / 2**20  # kB -> GiB
    except OSError:
        pass
    try:
        return (
            os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
        )
    except (ValueError, OSError, AttributeError):
        return 0.0


# --------------------------------------------------------------------------- #
# Install
# --------------------------------------------------------------------------- #
def pip_install(args: "list[str]") -> None:
    """Install with uv when present (much faster on Colab), else pip."""
    if shutil.which("uv"):
        if run(["uv", "pip", "install", "--system", *args], check=False) == 0:
            return
        say("uv failed, falling back to pip")
    run([sys.executable, "-m", "pip", "install", "-q", *args])


def install_comfy(tag: str) -> None:
    if (COMFY_DIR / "main.py").is_file():
        have = subprocess.run(
            ["git", "describe", "--tags", "--exact-match"],
            cwd=str(COMFY_DIR),
            capture_output=True,
            text=True,
        ).stdout.strip()
        if have == tag:
            say(f"ComfyUI {tag} already installed")
            return
        say(f"ComfyUI is at '{have or 'unknown'}', switching to {tag}")
        with heartbeat(f"fetching ComfyUI {tag}"):
            run(
                ["git", "fetch", "--depth", "1", "origin", f"refs/tags/{tag}:refs/tags/{tag}"],
                cwd=COMFY_DIR,
            )
            run(["git", "checkout", "-f", f"tags/{tag}"], cwd=COMFY_DIR)
    else:
        with heartbeat(f"cloning ComfyUI {tag}"):
            run(
                ["git", "clone", "--depth", "1", "--branch", tag, COMFY_REPO, str(COMFY_DIR)],
                cwd=ROOT,
            )

    with heartbeat("installing ComfyUI dependencies"):
        pip_install(["-r", str(COMFY_DIR / "requirements.txt")])


def file_sizes(paths: "list[str]") -> "dict[str, float]":
    """Size in GiB per repo path, straight from the Hub so the totals are real.

    GiB, not decimal GB, because these numbers get compared against VRAM, and
    nvidia-smi reports MiB. Mixing the two overstated every weight by 7.4% and
    printed "~40 GB against 48 GB" with two different gigabytes in one line.

    Returns what it could look up; a network hiccup here should not stop a setup
    that is otherwise fine, so missing entries just read as 0.
    """
    try:
        with urllib.request.urlopen(
            f"https://huggingface.co/api/models/{HF_REPO}/tree/main?recursive=true", timeout=30
        ) as r:
            tree = json.loads(r.read().decode())
    except (urllib.error.URLError, OSError, ValueError) as exc:
        say(f"could not read file sizes from the Hub ({exc}); continuing")
        return {}
    by_path = {f["path"]: (f.get("size") or 0) / 2**30 for f in tree if f.get("type") == "file"}
    return {p: by_path[p] for p in paths if p in by_path}


def profile_files(
    profile: str, encoder: "str | None", ref2v: bool, control: bool = False
) -> "list[str]":
    """Repo paths this profile needs, in download order."""
    conf = PROFILES[profile]
    paths = [conf["dit"], TEXT_ENCODERS[encoder or conf["encoder"]], conf["video_vae"], *COMMON_FILES]
    if conf["lora"]:
        paths.append(conf["lora"])
    if conf.get("draft_lora"):
        paths.append(conf["draft_lora"])
    if ref2v:
        paths += REF2V_FILES
    if control:
        paths += CONTROL_FILES
    return paths


def download_models(paths: "list[str]") -> None:
    """Fetch the weights straight into ComfyUI's model folders.

    ``local_dir`` writes real files (no cache copy), and files already on disk are
    skipped, which is what makes re-running this script cheap.
    """
    with heartbeat("installing huggingface_hub"):
        pip_install(["-U", "huggingface_hub[hf_transfer]"])
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

    from huggingface_hub import hf_hub_download  # noqa: PLC0415  (installed above)

    # The repo path's first segment is already ComfyUI's folder name.
    wanted = [(p, p.split("/")[0]) for p in paths]
    todo = [(p, sub) for p, sub in wanted if not (COMFY_DIR / "models" / sub / Path(p).name).is_file()]
    if not todo:
        say(f"all {len(wanted)} model files already on disk")
        return

    say(f"downloading {len(todo)}/{len(wanted)} model files ({free_disk_gib(ROOT):.0f} GiB free)")
    # Staged under models/ so the final move stays on one filesystem, and so an
    # interrupted download resumes from its own metadata on the next run.
    staging = COMFY_DIR / "models" / "_hf"
    for i, (repo_path, sub) in enumerate(todo, 1):
        dest_dir = COMFY_DIR / "models" / sub
        dest_dir.mkdir(parents=True, exist_ok=True)
        label = f"[{i}/{len(todo)}] {Path(repo_path).name}"
        with heartbeat(f"downloading {label}"):
            hf_hub_download(repo_id=HF_REPO, filename=repo_path, local_dir=str(staging))
            src = staging / repo_path
            dest = dest_dir / src.name
            shutil.move(str(src), str(dest))
        say(f"{label} -> {dest.relative_to(COMFY_DIR)} ({dest.stat().st_size / 1e9:.2f} GB)")
    shutil.rmtree(staging, ignore_errors=True)


# --------------------------------------------------------------------------- #
# The token proxy (written to disk, then run as its own process)
#
# A trycloudflare hostname is public, and ComfyUI has no auth of its own: without
# this, anyone who learns the URL can queue jobs and read files through /view.
# Accepts the token as "Authorization: Bearer", "?token=" or a cookie, so both the
# backend and a browser can get in. WebSockets are relayed raw so the ComfyUI web
# UI keeps working through the tunnel.
# --------------------------------------------------------------------------- #
PROXY_SRC = r'''
import os, select, socket, sys, urllib.error, urllib.request
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, parse_qs

TOKEN = os.environ["H3_PROXY_TOKEN"]
UPSTREAM_HOST, UPSTREAM_PORT = "127.0.0.1", int(os.environ.get("H3_UPSTREAM_PORT", "8188"))
LISTEN_PORT = int(os.environ.get("H3_PROXY_PORT", "8189"))
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
       "te", "trailers", "transfer-encoding", "upgrade", "host", "content-length"}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "h3-proxy"

    def log_message(self, fmt, *args):  # quieter cell output
        if "401" in (fmt % args):
            sys.stderr.write("[proxy] denied %s\n" % (fmt % args))

    # -- auth ------------------------------------------------------------- #
    def _token_from_request(self):
        auth = self.headers.get("Authorization", "")
        if auth.startswith("Bearer "):
            return auth[7:].strip()
        if self.headers.get("X-H3-Token"):
            return self.headers["X-H3-Token"].strip()
        q = parse_qs(urlsplit(self.path).query).get("token")
        if q:
            return q[0]
        raw = self.headers.get("Cookie")
        if raw:
            c = SimpleCookie()
            c.load(raw)
            if "h3_token" in c:
                return c["h3_token"].value
        return None

    def _authed(self):
        got = self._token_from_request()
        if got is not None and got == TOKEN:
            return True
        body = b"401 - append ?token=YOUR_TOKEN to this URL, or send it as a Bearer token.\n"
        self.send_response(401)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        return False

    # -- websocket (raw relay once upstream accepts the upgrade) ----------- #
    def _relay_websocket(self):
        head = "GET %s HTTP/1.1\r\n" % self.path
        for k, v in self.headers.items():
            if k.lower() != "host":
                head += "%s: %s\r\n" % (k, v)
        head += "Host: %s:%d\r\n\r\n" % (UPSTREAM_HOST, UPSTREAM_PORT)
        try:
            up = socket.create_connection((UPSTREAM_HOST, UPSTREAM_PORT), timeout=30)
        except OSError:
            self.send_error(502, "upstream refused the websocket")
            return
        up.sendall(head.encode("latin-1"))
        down = self.connection
        up.settimeout(None)
        down.settimeout(None)
        try:
            while True:
                ready, _, _ = select.select([up, down], [], [], 300)
                if not ready:
                    break
                for src in ready:
                    dst = down if src is up else up
                    data = src.recv(65536)
                    if not data:
                        return
                    dst.sendall(data)
        except OSError:
            pass
        finally:
            up.close()
            self.close_connection = True

    # -- plain http -------------------------------------------------------- #
    def _forward(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else None
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
        req = urllib.request.Request(
            "http://%s:%d%s" % (UPSTREAM_HOST, UPSTREAM_PORT, self.path),
            data=body, headers=headers, method=self.command)
        try:
            resp = urllib.request.urlopen(req, timeout=3600)
        except urllib.error.HTTPError as e:
            resp = e
        except OSError as e:
            self.send_error(502, "upstream unreachable: %s" % e)
            return
        with resp:
            payload = resp.read()
            self.send_response(resp.status)
            for k, v in resp.headers.items():
                if k.lower() not in HOP:
                    self.send_header(k, v)
            # Hand a browser a cookie so the UI keeps working after ?token=.
            if parse_qs(urlsplit(self.path).query).get("token"):
                self.send_header("Set-Cookie", "h3_token=%s; Path=/; SameSite=Lax" % TOKEN)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(payload)

    def _handle(self):
        if not self._authed():
            return
        if self.headers.get("Upgrade", "").lower() == "websocket":
            self._relay_websocket()
            return
        self._forward()

    do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = do_HEAD = _handle


if __name__ == "__main__":
    ThreadingHTTPServer.daemon_threads = True
    ThreadingHTTPServer(("0.0.0.0", LISTEN_PORT), Handler).serve_forever()
'''


# --------------------------------------------------------------------------- #
# Processes
# --------------------------------------------------------------------------- #
def _http_ok(url: str, timeout: float = 4.0, token: "str | None" = None) -> bool:
    req = urllib.request.Request(url)
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError):
        return False


def _spawn(cmd: "list[str]", log_name: str, env: "dict | None" = None) -> subprocess.Popen:
    """Start a process detached from this cell, with its output in a log file."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = (LOG_DIR / log_name).open("ab", buffering=0)
    say("$ " + " ".join(cmd) + f"   (log: {LOG_DIR / log_name})")
    return subprocess.Popen(
        cmd,
        cwd=str(COMFY_DIR),
        stdout=log,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,  # survives the cell finishing
        env={**os.environ, **(env or {})},
    )


# ComfyUI >= 0.36 ships a fused VAE encoder kernel (lossless -- same values, fewer
# passes over memory) and a custom convolution that honours fp16 accumulation.
# Comfy measured a 1344x768 / 129-frame VAE round trip at 24.3 s -> 12.7 s on a
# 5090 with this flag. The fused VAE kernel itself is lossless; fp16 accumulation
# is the part nobody has measured on a video model, so profiles opt in via
# "fast_flags" and the quality profile declines.
SPEED_FLAGS = ["--fast", "fp16_accumulation"]

# Sage Attention is deliberately absent. It is the most-recommended H3 speedup
# and it is also behind grayscale-video reports at 1088x1920 (KJNodes #759) and
# int32 overflow that silently corrupts long sequences (SageAttention #386/#388)
# -- H3's token counts at 768p x 362 frames are in that range.


def vram_flags(vram_mb: int, peak_gib: float) -> "list[str]":
    """Pick ComfyUI's memory mode from how much of the job fits on the card.

    Compared against the *peak resident* stage, not the download: the text
    encoder runs and is freed before the DiT loads, so the two never share the
    card. Keeping that stage resident is the single biggest speed difference on
    a card big enough for it; forcing offload on one that is not is what keeps
    it running at all.
    """
    vram_gib = vram_mb / 1024
    if vram_gib >= peak_gib + 16:
        return ["--highvram"]
    if vram_gib >= peak_gib:
        return []  # ComfyUI's normal mode: load and evict as it goes
    # Below the peak stage the card cannot hold it at all, which is exactly the
    # case the docstring above describes. The threshold used to be 0.6 * peak,
    # so a 16 GiB card asked to hold a 19.89 GiB stage was told to run in normal
    # mode and OOM'd at the first sampler step instead of offloading.
    return ["--lowvram"]


def start_comfy(port: int, cpu: bool = False, extra: "list[str] | None" = None) -> int:
    if _http_ok(f"http://127.0.0.1:{port}/system_stats"):
        say(f"ComfyUI already serving on :{port}")
        return -1
    cmd = [sys.executable, "main.py", "--listen", "127.0.0.1", "--port", str(port)]
    if cpu:
        cmd.append("--cpu")
    cmd += extra or []
    proc = _spawn(cmd, "comfyui.log")
    with heartbeat("waiting for ComfyUI to load"):
        for _ in range(240):  # up to ~8 min: it mmaps ~40 GB of weights lazily
            if _http_ok(f"http://127.0.0.1:{port}/system_stats"):
                say("ComfyUI is up")
                return proc.pid
            if proc.poll() is not None:
                tail = (LOG_DIR / "comfyui.log").read_text(errors="replace")[-1500:]
                die(f"ComfyUI exited ({proc.returncode}). Log tail:\n{tail}")
            time.sleep(2)
    die("ComfyUI did not answer in time; see h3-logs/comfyui.log")


def start_proxy(token: str, listen: int, upstream: int) -> int:
    if _http_ok(f"http://127.0.0.1:{listen}/system_stats", token=token):
        say(f"token proxy already serving on :{listen}")
        return -1
    path = ROOT / "h3_proxy.py"
    path.write_text(PROXY_SRC, encoding="utf-8")
    proc = _spawn(
        [sys.executable, str(path)],
        "proxy.log",
        env={
            "H3_PROXY_TOKEN": token,
            "H3_PROXY_PORT": str(listen),
            "H3_UPSTREAM_PORT": str(upstream),
        },
    )
    for _ in range(30):
        if _http_ok(f"http://127.0.0.1:{listen}/system_stats", token=token):
            say(f"token proxy up on :{listen}")
            return proc.pid
        if proc.poll() is not None:
            die(f"proxy exited: {(LOG_DIR / 'proxy.log').read_text(errors='replace')[-800:]}")
        time.sleep(1)
    die("proxy did not come up; see h3-logs/proxy.log")


def _ensure_cloudflared() -> Path:
    exe = ROOT / "cloudflared"
    if exe.is_file():
        return exe
    url = (
        "https://github.com/cloudflare/cloudflared/releases/latest/download/"
        "cloudflared-linux-amd64"
    )
    with heartbeat("downloading cloudflared"):
        urllib.request.urlretrieve(url, str(exe))
    exe.chmod(0o755)
    return exe


def start_tunnel(port: int) -> "tuple[str, int]":
    exe = _ensure_cloudflared()
    log_path = LOG_DIR / "tunnel.log"
    if log_path.exists():
        log_path.unlink()
    proc = _spawn(
        [str(exe), "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
        "tunnel.log",
    )
    with heartbeat("opening the cloudflared tunnel"):
        for _ in range(60):
            if log_path.exists():
                m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", log_path.read_text(errors="replace"))
                if m:
                    return m.group(0), proc.pid
            if proc.poll() is not None:
                die(f"cloudflared exited: {log_path.read_text(errors='replace')[-800:]}")
            time.sleep(2)
    die("cloudflared printed no URL; see h3-logs/tunnel.log")


# --------------------------------------------------------------------------- #
# State
# --------------------------------------------------------------------------- #
def read_state() -> dict:
    if STATE_FILE.is_file():
        try:
            return json.loads(STATE_FILE.read_text())
        except ValueError:
            pass
    return {}


def write_state(**kw) -> None:
    STATE_FILE.write_text(json.dumps({**read_state(), **kw}, indent=2), encoding="utf-8")


def stop_all() -> None:
    state = read_state()
    for key in ("tunnel_pid", "proxy_pid", "comfy_pid"):
        pid = state.get(key)
        if not pid or pid < 0:
            continue
        try:
            os.killpg(os.getpgid(pid), 15)
            say(f"stopped {key} ({pid})")
        except OSError as exc:
            say(f"{key} ({pid}) was not running ({exc})")
    STATE_FILE.unlink(missing_ok=True)
    say("stopped. The Colab VM itself is still billing -- run `colab stop -s h3` to release it.")


def print_status() -> None:
    state = read_state()
    gpu = gpu_info(allow_cpu=True)
    alive = _http_ok(f"http://127.0.0.1:{state.get('comfy_port', 8188)}/system_stats")
    print(json.dumps({**state, "gpu": gpu, "comfy_alive": alive}, indent=2), flush=True)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", choices=list(PROFILES), default="quality",
                    help="; ".join(f"{k}: {v['note']}" for k, v in PROFILES.items()))
    ap.add_argument("--ref2v", action="store_true",
                    help="also fetch the reference/voice-sample model (~+23 GB)")
    ap.add_argument("--control", action="store_true",
                    help="also fetch the Fun ControlNet Union patch (~+2.3 GB) so "
                         "pose/depth/edge frames can steer the motion")
    ap.add_argument("--comfy-arg", action="append", default=[], metavar="FLAG",
                    help="extra flag for ComfyUI, repeatable (e.g. --comfy-arg --use-sage-attention)")
    ap.add_argument("--comfy-tag", default=COMFY_TAG, help=f"ComfyUI tag to install (default {COMFY_TAG})")
    ap.add_argument("--port", type=int, default=8188, help="ComfyUI port (local to the VM)")
    ap.add_argument("--proxy-port", type=int, default=8189, help="token proxy port (tunnelled)")
    ap.add_argument("--token", default=None, help="reuse a token instead of generating one")
    ap.add_argument("--no-auth", action="store_true",
                    help="tunnel straight to ComfyUI with NO token. Anyone with the URL gets your GPU.")
    ap.add_argument("--no-tunnel", action="store_true", help="skip cloudflared (VM-local use only)")
    ap.add_argument("--encoder", choices=list(TEXT_ENCODERS), default=None,
                    help="override the profile's text encoder: nvfp4 15.7 GB, int8 27.1 GB, bf16 51.5 GB")
    ap.add_argument("--skip-models", action="store_true", help="install ComfyUI and serve, download nothing")
    ap.add_argument("--dry-run", action="store_true",
                    help="rehearse on a CPU runtime: no GPU, no weights, but a real ComfyUI "
                         "behind a real tunnel, so you can check the token and build the "
                         "workflows before spending compute units on 42 GB")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--stop", action="store_true")
    args = ap.parse_args()

    if args.stop:
        return stop_all()
    if args.status:
        return print_status()

    t0 = time.time()
    ROOT.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        args.skip_models = True
        say("DRY RUN: no weights, ComfyUI on CPU. It will serve /object_info (enough to "
            "build the workflows) but cannot render anything.")

    gpu = gpu_info(allow_cpu=args.dry_run)
    cpu_only = gpu["name"] == "cpu"
    conf = PROFILES[args.profile]
    say(f"GPU: {gpu['name']} (compute {gpu['compute_cap']}, {gpu['vram_mb'] / 1024:.0f} GiB VRAM)")
    say(f"profile '{args.profile}': {conf['note']}")

    paths = profile_files(args.profile, args.encoder, args.ref2v, args.control)
    sizes = file_sizes(paths)
    weights_gib = sum(sizes.values())
    for path in paths:
        say(f"  {sizes.get(path, 0):6.2f} GiB  {Path(path).name}")
    say(f"  {weights_gib:6.2f} GiB  total")

    have_gib = free_disk_gib(ROOT)
    if not args.skip_models and have_gib < weights_gib + 5:
        die(f"need ~{weights_gib + 5:.0f} GiB free under {ROOT}, only {have_gib:.0f} GiB available.")

    install_comfy(args.comfy_tag)
    if not args.skip_models:
        download_models(paths)

    # Weights load in turn, so the floor is the biggest single stage, not the
    # download. Below that the card thrashes host RAM on every step.
    encoder_name = args.encoder or conf["encoder"]
    encoder_gib = sizes.get(TEXT_ENCODERS[encoder_name], 0)
    peak_gib = max(encoder_gib, weights_gib - encoder_gib)

    # Say plainly when the card cannot hold the biggest stage. ComfyUI will
    # still try, streaming blocks from host RAM, but the user deserves to know
    # before a 34-64 GiB download rather than at the first sampler step.
    if not cpu_only:
        vram_gib = gpu["vram_mb"] / 1024
        if vram_gib < peak_gib:
            say(
                f"WARNING: this card has {vram_gib:.1f} GiB but the biggest stage of "
                f"'{args.profile}' is {peak_gib:.2f} GiB -- short by "
                f"{peak_gib - vram_gib:.2f} GiB."
            )
            say(
                "  ComfyUI will run with --lowvram and stream weights from host RAM. "
                "Expect it to be slow, and expect OOM on the larger canvases."
            )
            smaller = [
                p for p in PROFILES
                if p != args.profile and PROFILES[p].get("steps", 99) <= conf.get("steps", 0)
            ]
            if smaller:
                say(f"  A lighter profile may fit better: {', '.join(sorted(smaller))}.")
            say(
                "  If no profile fits, this machine is still the right place to run "
                "the UI: set COMFY_URL at a rented ComfyUI and drive it over HTTP."
            )
        # Offloaded weights live in host RAM, so that is the second ceiling.
        ram_gib = host_ram_gib()
        if ram_gib and vram_gib < peak_gib and ram_gib < weights_gib:
            say(
                f"WARNING: host RAM is {ram_gib:.1f} GiB against {weights_gib:.2f} GiB of "
                "weights, so offload will fall through to disk and crawl."
            )

    flags = args.comfy_arg
    if not cpu_only:
        vram_gib = gpu["vram_mb"] / 1024
        say(f"peak resident weights ~{peak_gib:.0f} GiB against {vram_gib:.0f} GiB of VRAM")
        if vram_gib < peak_gib:
            say(f"WARNING: '{args.profile}' does not fit. It will run by offloading to host "
                f"RAM, which is slow. A card with {peak_gib + 8:.0f} GiB+ keeps it resident, "
                "or use --profile balanced / fast.")
        # The encoder is the single biggest stage and it loads alone, so a card
        # with room for the bf16 one can have it for nothing but download time.
        # It is worth offering: the one measurement anybody has published put a
        # bf16 encoder at LPIPS 0.044 from the bf16 reference against 0.079 for
        # a quantized one behind the same denoiser -- the encoder roughly
        # doubled the drift. Prompt adherence is what it buys.
        bf16_gib = sizes.get(TEXT_ENCODERS["bf16"], 0) or 48.0
        if encoder_name != "bf16" and vram_gib >= bf16_gib + 4:
            say(f"TIP: this card fits the bf16 text encoder ({bf16_gib:.0f} GiB). It reads the "
                f"prompt, so its precision shows up as how well the shot matches. "
                f"Re-run with --encoder bf16 to use it.")
        flags = vram_flags(gpu["vram_mb"], peak_gib) + flags
        if conf.get("fast_flags"):
            flags = SPEED_FLAGS + flags
    if flags:
        say(f"ComfyUI flags: {' '.join(flags)}")
    comfy_pid = start_comfy(args.port, cpu=cpu_only, extra=flags)
    write_state(comfy_pid=comfy_pid, comfy_port=args.port, gpu=gpu["name"],
                profile=args.profile, encoder=args.encoder or conf["encoder"], steps=conf["steps"],
                lora=Path(conf["lora"]).name if conf["lora"] else "")

    if args.no_auth:
        token, proxy_pid, tunnel_target = "", -1, args.port
        say("WARNING: --no-auth, the tunnel URL alone grants full access to this GPU.")
    else:
        token = args.token or read_state().get("token") or secrets.token_urlsafe(24)
        proxy_pid = start_proxy(token, args.proxy_port, args.port)
        tunnel_target = args.proxy_port
    write_state(token=token, proxy_pid=proxy_pid)

    tunnel_pid = -1
    public_url = None
    if not args.no_tunnel:
        public_url, tunnel_pid = start_tunnel(tunnel_target)
    write_state(tunnel_pid=tunnel_pid, url=public_url or "")

    print("", flush=True)
    print("READY", flush=True)
    if public_url:
        print(f"COMFY_URL={public_url}", flush=True)
    else:
        # No tunnel: the proxy is listening on 0.0.0.0, so whatever public
        # address the host maps to this port is the URL. Printing
        # http://127.0.0.1:PORT here would be worse than printing nothing --
        # it looks like an answer and is useless from another machine.
        print(f"COMFY_PORT={tunnel_target}", flush=True)
        print("COMFY_URL=<the public address your provider maps to that port>", flush=True)
    print(f"COMFY_TOKEN={token}", flush=True)
    print(f"GPU={gpu['name']}  PROFILE={args.profile}  STEPS={conf['steps']}", flush=True)
    print(f"LORA={Path(conf['lora']).name if conf['lora'] else '(none, base model)'}", flush=True)
    print(f"SETUP_SECONDS={int(time.time() - t0)}", flush=True)
    if token and public_url:
        print(f"BROWSER_UI={public_url}/?token={token}", flush=True)
    print("", flush=True)
    say("Put COMFY_URL and COMFY_TOKEN in backend/.env, then:")
    say(
        f"  python -m app.tpl2api t2v i2v --profile {args.profile}"
        + (" --control" if args.control else "")
    )
    if not public_url:
        say(f"ComfyUI is private on 127.0.0.1:{args.port}; only the token proxy on "
            f"{tunnel_target} listens on 0.0.0.0. Expose {tunnel_target}, not {args.port}.")
    say("Remember to release the machine when you are done, or it keeps billing.")


if __name__ == "__main__":
    main()
