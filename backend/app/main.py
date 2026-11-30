"""FastAPI entrypoint for the MiniMax-H3 video UI backend."""
from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from . import chain, comfy, config, jobs, model

app = FastAPI(title="MiniMax-H3 Video UI", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1):\d+",
    allow_methods=["*"],
    allow_headers=["*"],
)

_ALLOWED_IMAGE = {"image/png", "image/jpeg", "image/jpg", "image/webp"}


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/config")
def get_config():
    info = {
        "backend": config.BACKEND,
        "mock": config.MOCK,
        "fps": config.FPS,
        "min_frames": config.MIN_FRAMES,
        "max_frames": config.MAX_FRAMES,
        # The join vocabulary, so the UI lists what the backend actually knows.
        "transitions": chain.listing(),
        "default_transition": chain.DEFAULT_TRANSITION,
    }
    if config.BACKEND == "comfy":
        info["comfy_url"] = config.COMFY_URL
        info["comfy_online"] = comfy.ping()
        # Which weights the installed graph asks for, and whether that ComfyUI
        # has them. A graph built for one profile against a GPU holding another
        # otherwise fails only at render time, after the user has waited.
        info["steps"] = comfy.installed_steps("t2v")
        info["has_draft"] = comfy.has_draft("t2v")
        info["draft_steps"] = comfy.installed_steps("t2v", draft=True)
        if info["comfy_online"]:
            try:
                info["missing_files"] = comfy.missing_files("t2v")
            except Exception as exc:  # noqa: BLE001 - surfaced, not swallowed
                info["missing_files_error"] = str(exc)
    else:
        info["model_id"] = config.MODEL_ID
        info["device_mode"] = config.DEVICE_MODE
        info["device"] = config.DEVICE
    return info


def _save_upload(upload: UploadFile) -> str:
    if upload.content_type not in _ALLOWED_IMAGE:
        raise HTTPException(400, f"Unsupported image type: {upload.content_type}")
    suffix = Path(upload.filename or "").suffix or ".png"
    dest = config.UPLOAD_DIR / f"{uuid.uuid4().hex[:12]}{suffix}"
    with dest.open("wb") as f:
        shutil.copyfileobj(upload.file, f)
    return str(dest)


@app.post("/api/generate")
async def generate(
    mode: str = Form(...),  # "t2v" | "i2v"
    prompt: str = Form(...),
    num_frames: int = Form(124),
    # Only a fallback: the UI seeds this from the installed graph via
    # /api/config, so the number sent is the number that graph samples.
    num_inference_steps: int = Form(30),
    # Render through <mode>.draft.json if it was built: same weights, turbo
    # LoRA patched in, for exploring seeds and prompts cheaply.
    draft: bool = Form(False),

    seed: Optional[int] = Form(None),
    width: Optional[int] = Form(None),
    height: Optional[int] = Form(None),
    # Continue a finished job: its last frame becomes this clip's first frame, so
    # the two meet on a shared image instead of being cut together as strangers.
    continue_from: Optional[str] = Form(None),
    # The join this clip comes out of, and the one it leads into. See chain.py --
    # a transition prompted on only one side of a join does not exist.
    transition_in: Optional[str] = Form(None),
    transition_out: Optional[str] = Form(None),

    image: Optional[UploadFile] = File(None),
    last_image: Optional[UploadFile] = File(None),
    # Preprocessed control frames for the Fun ControlNet: a pose skeleton, a
    # depth map or an edge map, not raw footage. Ignored unless the installed
    # graph was built with --control.
    control_image: Optional[UploadFile] = File(None),
):
    if mode not in {"t2v", "i2v"}:
        raise HTTPException(400, "mode must be 't2v' or 'i2v'")
    if not prompt.strip():
        raise HTTPException(400, "prompt is required")

    # Resolve the continuation before the i2v check, because it is what supplies
    # the first frame in that case.
    carried_frame: Optional[str] = None
    if continue_from:
        parent = jobs.get(continue_from)
        if parent is None:
            raise HTTPException(404, f"continue_from: no job {continue_from}")
        if parent.status != "done" or not parent.output_file:
            raise HTTPException(
                400,
                f"continue_from: job {continue_from} is '{parent.status}', "
                "so it has no last frame to carry",
            )
        src = config.OUTPUT_DIR / parent.output_file
        try:
            carried_frame = str(chain.last_frame(src, config.UPLOAD_DIR))
        except Exception as exc:  # noqa: BLE001 - a bad chain must say so, not guess
            raise HTTPException(500, f"could not read the last frame of {src.name}: {exc}")
        mode = "i2v"

    if mode == "i2v" and image is None and last_image is None and carried_frame is None:
        raise HTTPException(400, "image-to-video needs a first and/or last frame")

    params = {
        "prompt": chain.apply(prompt, tail_of=transition_out, head_of=transition_in),
        "num_frames": model.snap_num_frames(num_frames),
        "num_inference_steps": max(1, min(100, int(num_inference_steps))),
        "seed": int(seed) if seed is not None else None,
        "width": int(width) if width else None,
        "height": int(height) if height else None,
        # A carried frame wins over an upload: asking to continue a clip is a
        # statement about which image frame one is.
        "image_path": carried_frame
        or (_save_upload(image) if (mode == "i2v" and image) else None),
        "last_image_path": _save_upload(last_image) if (mode == "i2v" and last_image) else None,
        # Control frames are independent of mode: they steer motion in t2v too.
        "control_path": _save_upload(control_image) if control_image else None,
        "draft": bool(draft),
        # Kept so the UI can show the chain and the user can see what the
        # transition actually added to their words.
        "prompt_written": prompt.strip(),
        "continue_from": continue_from,
        "transition_in": transition_in,
        "transition_out": transition_out,
    }

    job = jobs.submit(mode, params)
    return job.to_dict()


@app.get("/api/jobs")
def list_jobs():
    return {"jobs": [j.to_dict() for j in jobs.recent()]}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    return job.to_dict()


@app.get("/api/outputs/{filename}")
def get_output(filename: str):
    # Prevent path traversal: only a bare basename is allowed.
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(400, "bad filename")
    path = config.OUTPUT_DIR / filename
    if not path.is_file():
        raise HTTPException(404, "not found")
    return FileResponse(path, media_type="video/mp4", filename=filename)
