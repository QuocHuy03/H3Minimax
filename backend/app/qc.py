"""Post-render checks on the generated clip.

H3 has a reported fault (ComfyUI issue #15426, open) where every 17th frame comes
out around 30 brightness units darker than its neighbours. 17 is the video VAE's
temporal chunk size -- the same 17 that makes frame counts land on 17n+5 -- and
the two candidate causes both sit on that boundary: ``encode_temporal`` encoding
each chunk independently so causal convolutions zero-pad at the seams, or a
``.to(dtype)`` cast on the time embedding in ``comfy/ldm/minimax/model.py``
(diffusers keeps that embedding in fp32). Reports say full INT8 and full BF16
both show it while the pruned INT8 build does not.

A 15-second clip is 362 frames, so that is 21 dark flashes. Nobody watching a
progress bar notices; everybody watching the video does. This module measures it
instead of hoping, so a bad render is caught before it is used rather than after
it is published.

Nothing here imports torch. It reads the finished mp4.
"""
from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional

# The VAE's temporal chunk. Dips land on multiples of this.
CHUNK = 17

# How far below the local average a frame has to sit to count as a dip. The
# issue reports ~30 units out of 255, so 8 is well inside the signal while
# staying above the frame-to-frame noise of ordinary motion (reported frame
# diffs of 2.2-3.5 on clean clips).
DIP_THRESHOLD = 8.0


def frame_luma(path: Path, max_frames: int = 400) -> List[float]:
    """Mean luma per frame, 0-255. Empty if the clip cannot be read."""
    try:
        import imageio.v2 as imageio
        import numpy as np
    except Exception:  # noqa: BLE001 - QC is optional, never fatal
        return []

    values: List[float] = []
    try:
        reader = imageio.get_reader(str(path))
    except Exception:  # noqa: BLE001
        return []
    try:
        for i, frame in enumerate(reader):
            if i >= max_frames:
                break
            arr = np.asarray(frame, dtype="float32")
            if arr.ndim == 3 and arr.shape[2] >= 3:
                # Rec.601 luma: the eye weights green most, and a plain mean
                # would call a green flash and a red one equally bright.
                luma = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
            else:
                luma = arr
            values.append(float(luma.mean()))
    except Exception:  # noqa: BLE001 - a truncated file still tells us something
        pass
    finally:
        try:
            reader.close()
        except Exception:  # noqa: BLE001
            pass
    return values


def find_dips(luma: List[float], threshold: float = DIP_THRESHOLD) -> List[int]:
    """Frame indices sitting at least ``threshold`` below both neighbours.

    Compared against the neighbours rather than the clip mean, so a genuinely
    dark shot or a fade does not read as a fault.
    """
    dips: List[int] = []
    for i in range(1, len(luma) - 1):
        local = (luma[i - 1] + luma[i + 1]) / 2
        if local - luma[i] >= threshold:
            dips.append(i)
    return dips


def check(path: Path) -> Dict[str, Any]:
    """Look for the periodic dark-frame fault and for a dead clip.

    Returns a dict that is always safe to log and to put in a job's record. The
    ``warnings`` list is what a human should read.
    """
    luma = frame_luma(path)
    out: Dict[str, Any] = {"frames_read": len(luma), "warnings": []}
    if len(luma) < 3 * CHUNK:
        # Too short to say anything about a 17-frame period.
        return out

    out["mean_luma"] = round(statistics.fmean(luma), 2)
    dips = find_dips(luma)
    out["dip_count"] = len(dips)

    if dips:
        on_chunk = [i for i in dips if i % CHUNK == 0]
        out["dips_on_17_frame_grid"] = len(on_chunk)
        # Two or more dips landing exactly on the chunk boundary is the
        # signature; one could be a cut.
        if len(on_chunk) >= 2:
            out["warnings"].append(
                f"{len(on_chunk)} dark frames land exactly on the 17-frame VAE chunk "
                f"boundary (indices {on_chunk[:6]}{'...' if len(on_chunk) > 6 else ''}). "
                "This is ComfyUI issue #15426; it is reported on the full INT8 and BF16 "
                "builds and absent on the pruned INT8 one."
            )
        elif len(dips) >= 3:
            out["warnings"].append(
                f"{len(dips)} dark frames, not on the 17-frame grid - check for a "
                "mid-clip blackout (the 'iris-out' fault) or an unintended cut."
            )

    # A clip that is almost entirely black renders as 'done' and plays as nothing.
    if out["mean_luma"] < 4.0:
        out["warnings"].append(
            f"the clip is nearly black (mean luma {out['mean_luma']}). On Blackwell "
            "cards a bf16 H3 checkpoint is reported to output black frames "
            "(ComfyUI #15563) - use int8_convrot there."
        )
    return out


def summary(path: Path) -> Optional[str]:
    """One line for the job log, or None when nothing looks wrong."""
    result = check(path)
    if not result["warnings"]:
        return None
    return " | ".join(result["warnings"])
