"""Drive a running ComfyUI instance via its HTTP API.

The UI sends plain params (prompt, frames, steps, seed, images). This module:
  1. loads an exported ComfyUI **API-format** workflow for the mode,
  2. patches the chosen nodes with those params (and uploads any images),
  3. queues it, waits for completion, and downloads the produced video.

You never hand-edit the graph here — you describe, once, *which* node fields to
override in ``workflows/mapping.json``. That keeps us decoupled from the exact
graph (which node does what), so your turbo/quantized H3 workflow works as-is.
"""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import requests

from . import config


class ComfyError(RuntimeError):
    pass


# One session for every call. When ComfyUI sits behind the Colab token proxy the
# bearer token travels on all of them -- including /view, which is how the mp4
# comes back.
_http = requests.Session()
if config.COMFY_TOKEN:
    _http.headers["Authorization"] = f"Bearer {config.COMFY_TOKEN}"


# --------------------------------------------------------------------------- #
# Workflow + mapping loading
# --------------------------------------------------------------------------- #
def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_workflow(mode: str, draft: bool = False) -> Dict[str, Any]:
    """Load the API-format workflow for ``mode`` (falls back to workflow.json).

    ``draft`` picks the fast graph if one was built. It is the same weights with
    the turbo LoRA patched in, so a draft and its final render reload nothing.
    Asking for a draft that was never built falls through to the final graph
    rather than failing -- a slower render is not an error.
    """
    candidates = []
    if draft:
        candidates.append(config.WORKFLOW_DIR / f"{mode}.draft.json")
    candidates += [
        config.WORKFLOW_DIR / f"{mode}.json",
        config.WORKFLOW_DIR / "workflow.json",
    ]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise ComfyError(
            f"No workflow file. Put your ComfyUI API-format JSON at "
            f"{config.WORKFLOW_DIR / f'{mode}.json'} (or workflow.json)."
        )
    wf = _read_json(path)
    # UI-format export has a top-level "nodes" array; the API needs the flat dict.
    if isinstance(wf, dict) and "nodes" in wf and isinstance(wf["nodes"], list):
        raise ComfyError(
            f"{path.name} looks like a UI export, not API format. In ComfyUI enable "
            "Dev mode, then use 'Save (API Format)'."
        )
    if not isinstance(wf, dict) or not all(isinstance(v, dict) and "class_type" in v for v in wf.values()):
        raise ComfyError(f"{path.name} is not a valid ComfyUI API workflow.")
    return wf


def load_mapping() -> Dict[str, Any]:
    path = config.WORKFLOW_DIR / "mapping.json"
    if not path.is_file():
        raise ComfyError(
            f"Missing {path}. Copy mapping.example.json to mapping.json and fill in "
            "the node ids/titles for your workflow."
        )
    return _read_json(path)


def drop_node(workflow: Dict[str, Any], node_id: str) -> None:
    """Remove a node and every input that referenced it.

    ``tpl2api`` wires up a loader for both the first and the last frame, but a job
    usually sends only one. Queuing the unused loader would make ComfyUI fail on a
    filename nobody uploaded, so it goes away instead. Only ever used on optional
    inputs (the H3 node takes first_frame/last_frame optionally).
    """
    workflow.pop(node_id, None)
    for node in workflow.values():
        for field, value in list(node.get("inputs", {}).items()):
            if isinstance(value, list) and len(value) == 2 and value[0] == node_id:
                del node["inputs"][field]


def _resolve_node_id(workflow: Dict[str, Any], spec: Dict[str, Any]) -> Optional[str]:
    """A spec targets a node by "node" (id) or by "title" (_meta.title)."""
    if "node" in spec:
        nid = str(spec["node"])
        return nid if nid in workflow else None
    if "title" in spec:
        for nid, node in workflow.items():
            if node.get("_meta", {}).get("title") == spec["title"]:
                return nid
    return None


# --------------------------------------------------------------------------- #
# HTTP helpers
# --------------------------------------------------------------------------- #
def ping() -> bool:
    try:
        r = _http.get(f"{config.COMFY_URL}/system_stats", timeout=4)
        return r.ok
    except requests.RequestException:
        return False


def _upload_image(path: str) -> str:
    p = Path(path)
    with p.open("rb") as f:
        files = {"image": (p.name, f, "application/octet-stream")}
        r = _http.post(
            f"{config.COMFY_URL}/upload/image",
            files=files,
            data={"overwrite": "true"},
            timeout=30,
        )
    if not r.ok:
        raise ComfyError(f"Image upload failed: {r.status_code} {r.text}")
    data = r.json()
    name = data.get("name")
    sub = data.get("subfolder")
    return f"{sub}/{name}" if sub else name


def _queue(workflow: Dict[str, Any], client_id: str) -> str:
    r = _http.post(
        f"{config.COMFY_URL}/prompt",
        json={"prompt": workflow, "client_id": client_id},
        timeout=30,
    )
    if r.status_code != 200:
        raise ComfyError(f"Queue rejected ({r.status_code}): {r.text}")
    data = r.json()
    if data.get("node_errors"):
        raise ComfyError(f"Workflow node errors: {json.dumps(data['node_errors'])[:800]}")
    return data["prompt_id"]


def _wait(prompt_id: str, on_log: Callable[[str], None], timeout_s: int = 1800) -> Dict[str, Any]:
    t0 = time.time()
    last = -1.0
    while True:
        if time.time() - t0 > timeout_s:
            raise ComfyError("Timed out waiting for ComfyUI.")
        try:
            r = _http.get(f"{config.COMFY_URL}/history/{prompt_id}", timeout=10)
            if r.ok and prompt_id in r.json():
                return r.json()[prompt_id]
        except requests.RequestException:
            pass
        now = time.time()
        if now - last >= 5:
            on_log(f"Waiting on ComfyUI… {int(now - t0)}s")
            last = now
        time.sleep(1.5)


_VIDEO_EXT = (".mp4", ".webm", ".mkv", ".mov", ".gif")


def _find_output(history: Dict[str, Any], output_node: Optional[str]) -> Dict[str, str]:
    """Return {filename, subfolder, type} of the produced video from history outputs."""
    outputs = history.get("outputs", {})
    nodes = [output_node] if output_node and output_node in outputs else list(outputs.keys())
    best: Optional[Dict[str, str]] = None
    for nid in nodes:
        for items in outputs[nid].values():  # 'gifs' / 'videos' / 'images' lists
            if not isinstance(items, list):
                continue
            for it in items:
                if not isinstance(it, dict) or "filename" not in it:
                    continue
                fn = it["filename"].lower()
                cand = {
                    "filename": it["filename"],
                    "subfolder": it.get("subfolder", ""),
                    "type": it.get("type", "output"),
                }
                if fn.endswith(_VIDEO_EXT):
                    return cand  # a real video wins immediately
                best = best or cand  # fall back to an image if nothing else
    if best is None:
        raise ComfyError("ComfyUI finished but produced no downloadable file.")
    return best


def _download(ref: Dict[str, str], dest: Path) -> None:
    r = _http.get(
        f"{config.COMFY_URL}/view",
        params={"filename": ref["filename"], "subfolder": ref["subfolder"], "type": ref["type"]},
        timeout=120,
    )
    if not r.ok:
        raise ComfyError(f"Download failed: {r.status_code}")
    dest.write_bytes(r.content)


# --------------------------------------------------------------------------- #
# Public entrypoint (same shape as model.generate)
# --------------------------------------------------------------------------- #
def generate(
    *,
    mode: str,
    prompt: str,
    num_frames: int,
    num_inference_steps: int,
    seed: Optional[int],
    width: Optional[int],
    height: Optional[int],
    image_path: Optional[str],
    last_image_path: Optional[str],
    control_path: Optional[str] = None,
    output_path: Path,
    draft: bool = False,
    on_log: Callable[[str], None] = lambda _m: None,
) -> Path:
    if not ping():
        raise ComfyError(f"ComfyUI not reachable at {config.COMFY_URL}. Is it running?")

    workflow = load_workflow(mode, draft=draft)
    mapping = load_mapping()
    conf = mapping.get(mode) or mapping.get("default") or {}

    values: Dict[str, Any] = {
        "prompt": prompt,
        "seed": seed if seed is not None else uuid.uuid4().int % (2**31),
        "steps": num_inference_steps,
        "num_frames": num_frames,
        "frames": num_frames,
        "width": width,
        "height": height,
    }

    # 1) scalar overrides
    for spec in conf.get("set", []):
        nid = _resolve_node_id(workflow, spec)
        if nid is None:
            on_log(f"[warn] node not found for {spec}; skipping")
            continue
        raw = spec.get("value")
        val = values.get(raw[1:], raw) if isinstance(raw, str) and raw.startswith("$") else raw
        if val is None:
            continue
        workflow[nid]["inputs"][spec["field"]] = val

    # 2) image inputs (upload then set the node field to the uploaded name)
    chosen = {"first": image_path, "last": last_image_path, "control": control_path}
    for spec in conf.get("images", []):
        src = chosen.get(spec.get("from", "first"))
        if not src:
            if spec.get("prune_if_missing"):
                nid = _resolve_node_id(workflow, spec)
                if nid is not None:
                    drop_node(workflow, nid)
                    on_log(f"No {spec.get('from')} frame: dropped loader node {nid}.")
            continue
        nid = _resolve_node_id(workflow, spec)
        if nid is None:
            on_log(f"[warn] image node not found for {spec}; skipping")
            continue
        name = _upload_image(src)
        on_log(f"Uploaded {spec.get('from')} frame -> {name}")
        workflow[nid]["inputs"][spec["field"]] = name

    client_id = uuid.uuid4().hex
    on_log("Queuing workflow on ComfyUI…")
    prompt_id = _queue(workflow, client_id)
    on_log(f"Queued (prompt_id={prompt_id}).")

    history = _wait(prompt_id, on_log)
    ref = _find_output(history, conf.get("output_node"))
    on_log(f"Downloading {ref['filename']}…")
    _download(ref, output_path)
    on_log("Done.")
    return output_path


# --------------------------------------------------------------------------- #
# Pre-flight: do the files the workflow names actually exist on that ComfyUI?
# --------------------------------------------------------------------------- #
# Every loader whose filename is a dropdown ComfyUI fills from disk. If a
# workflow was built against one weight profile and the GPU installed another,
# ComfyUI only says so when you press generate -- it answers /prompt with
# value_not_in_list and the job dies after the user has written a prompt and
# waited. Checking at startup turns that into one clear message.
_FILE_INPUTS = {
    "UNETLoader": "unet_name",
    "CLIPLoader": "clip_name",
    "VAELoader": "vae_name",
    "LoraLoaderModelOnly": "lora_name",
    "CheckpointLoaderSimple": "ckpt_name",
    # The Fun ControlNet patch, which lives in ComfyUI/models/model_patches and
    # is missed by the loaders above because it is neither a UNET nor a LoRA.
    "ModelPatchLoader": "name",
}


def missing_files(mode: str) -> List[Dict[str, str]]:
    """Names the workflow asks for that this ComfyUI cannot offer.

    Returns one entry per bad reference. An empty list means every loader
    resolves. Raises ComfyError if ComfyUI cannot be reached at all, so a
    network problem is never reported as a missing file.
    """
    workflow = load_workflow(mode)
    resp = _http.get(f"{config.COMFY_URL}/object_info", timeout=30)
    resp.raise_for_status()
    object_info = resp.json()

    bad: List[Dict[str, str]] = []
    for node_id, node in workflow.items():
        field = _FILE_INPUTS.get(node.get("class_type", ""))
        if field is None:
            continue
        wanted = node.get("inputs", {}).get(field)
        if not isinstance(wanted, str):
            continue  # fed by a link, not a filename
        spec = (
            object_info.get(node["class_type"], {})
            .get("input", {})
            .get("required", {})
            .get(field)
        )
        # A combo's spec is [[option, ...], {...}]; anything else means the node
        # changed shape and we should not guess.
        options = spec[0] if isinstance(spec, list) and spec and isinstance(spec[0], list) else None
        if options is None or wanted in options:
            continue
        bad.append({
            "node": node_id,
            "class_type": node["class_type"],
            "field": field,
            "wanted": wanted,
            # Mentioning what IS there turns "missing file" into "wrong profile".
            "available": ", ".join(str(o) for o in options[:6]) or "(nothing installed)",
        })
    return bad


def installed_steps(mode: str, draft: bool = False) -> Optional[int]:
    """The step count baked into the installed graph, for the UI's slider.

    The UI used to hardcode 8 while the default profile sampled 30, so the
    number on screen was not the number being run.
    """
    try:
        workflow = load_workflow(mode, draft=draft)
    except Exception:  # noqa: BLE001 - no workflow yet is not an error here
        return None
    for node in workflow.values():
        if node.get("class_type") == "BasicScheduler":
            steps = node.get("inputs", {}).get("steps")
            if isinstance(steps, int):
                return steps
    return None


def has_draft(mode: str) -> bool:
    """Whether a fast draft graph was built for this mode."""
    return (config.WORKFLOW_DIR / f"{mode}.draft.json").is_file()
