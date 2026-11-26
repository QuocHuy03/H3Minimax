"""Joining clips, and the prompt language that makes a join worth watching.

H3 renders one continuous take of at most 362 frames (15.08 s). Anything longer
is several renders joined, and that join is where AI video usually gives itself
away: two clips generated from the same prompt share a style and nothing else,
so cutting between them reads as a mistake rather than as editing.

Two things fix it, and this module holds both.

**The mechanical half.** The ``fl2va`` partition already loaded by this repo
takes a first *and* a last keyframe. Feed the last frame of clip N as the first
frame of clip N+1 and the two clips meet on a shared image, so the motion
carries across instead of restarting. ``last_frame`` pulls that frame out of a
finished mp4.

**The authored half.** A shared join frame is only invisible if that frame is
*cheap to continue from*. A sharp, detailed frame pins down every pixel the next
clip has to agree with, and the small disagreements are what the eye catches. So
the transitions worth prompting are the ones that end on a deliberately
low-detail frame -- smeared by a whip pan, filled by a foreground body, blown
out by a light sweep, thrown out of focus. Those are also, not coincidentally,
the transitions a film editor reaches for: the cut hides inside motion the
audience is already following. ``TRANSITIONS`` names them, and each one says
both how the outgoing clip should end and how the incoming clip should begin,
because a transition prompted on only one side of the join does not exist.

What this does **not** fix: audio. H3 generates video and audio jointly, per
clip, so two joined clips have two unrelated audio takes and the seam is audible
even when it is invisible. Carrying audio context across the join needs the
context-window path in core ComfyUI (v0.44.0+), not a keyframe. Until that is
wired, join on a sound that is allowed to change -- a door, a step, a cut of
music -- or lay one audio bed over the whole sequence in post.

Nothing here imports torch. It reads and writes files.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass(frozen=True)
class Transition:
    """How to end one clip and open the next so the join carries motion."""

    key: str
    label: str
    # Appended to the outgoing clip's prompt.
    tail: str
    # Prepended to the incoming clip's prompt, because it describes frame one.
    head: str
    # Why it survives a shared join frame.
    note: str


# Ordered roughly by how forgiving each one is of a mismatch at the join.
TRANSITIONS: Dict[str, Transition] = {
    t.key: t
    for t in [
        Transition(
            key="whip_pan",
            label="Whip pan",
            tail="The camera whips sharply to the right, the frame smearing into "
            "horizontal motion blur as the shot ends.",
            head="The shot opens mid-whip, blurred horizontally from the same "
            "rightward motion, and settles as the camera comes to rest.",
            note="Ends on pure motion blur, so there is almost no detail for the "
            "next clip to contradict. The most reliable join there is.",
        ),
        Transition(
            key="object_wipe",
            label="Object wipe",
            tail="A dark out-of-focus shape passes close across the lens, filling "
            "the frame completely as the shot ends.",
            head="The shot opens filled by that same dark out-of-focus shape, "
            "which clears away to reveal the scene.",
            note="The join frame is a near-solid colour. Works with a passing "
            "body, a car, a pillar, a sleeve.",
        ),
        Transition(
            key="push_through",
            label="Push through",
            tail="The camera pushes forward into a doorway's shadow until the "
            "frame is almost entirely dark.",
            head="The camera continues pushing forward out of darkness, the new "
            "scene opening up ahead.",
            note="Near-black join frame. Reads as one unbroken move through a "
            "threshold, so nobody looks for the cut.",
        ),
        Transition(
            key="light_wipe",
            label="Light wipe",
            tail="A sweep of hard light crosses the lens and blows the frame out "
            "to white.",
            head="The frame starts blown out to white and the light falls away, "
            "exposure settling onto the new scene.",
            note="Mirror of the push-through: a near-white join frame. Use it "
            "when the scene is bright and a dark wipe would look wrong.",
        ),
        Transition(
            key="rack_focus",
            label="Rack focus",
            tail="Focus pulls off the subject onto a foreground shape until the "
            "whole frame is soft and unreadable.",
            head="The shot opens entirely soft, then focus pulls back to find the "
            "new subject sharp.",
            note="Keeps the camera still, so it suits dialogue. Softer than a "
            "whip pan but less forgiving of a colour mismatch.",
        ),
        Transition(
            key="match_cut",
            label="Match cut",
            tail="The shot ends holding a strong simple shape centred in frame.",
            head="The shot opens on a different object of that same shape, in the "
            "same position in frame, in a new place.",
            note="The only one here that is a real cut rather than a hidden one. "
            "It needs the two shapes to actually match, so prompt the shape on "
            "both sides and expect to re-roll.",
        ),
        Transition(
            key="hard_cut",
            label="Hard cut (no join)",
            tail="",
            head="",
            note="No keyframe carried, no motion matched. Honest, and right when "
            "the story wants a jolt -- but using it for everything is what makes "
            "a sequence feel like separate renders.",
        ),
    ]
}

DEFAULT_TRANSITION = "whip_pan"


def transition(kind: Optional[str]) -> Transition:
    """Look up a transition, falling back to the default rather than raising.

    A bad name arriving from a UI should not lose a render.
    """
    if not kind:
        return TRANSITIONS[DEFAULT_TRANSITION]
    return TRANSITIONS.get(kind, TRANSITIONS[DEFAULT_TRANSITION])


def listing() -> List[Dict[str, str]]:
    """The vocabulary, for /api/config, so the UI does not hardcode it."""
    return [{"key": t.key, "label": t.label, "note": t.note} for t in TRANSITIONS.values()]


def apply(
    prompt: str,
    *,
    tail_of: Optional[str] = None,
    head_of: Optional[str] = None,
) -> str:
    """Append the transition sentence(s) to a prompt.

    ``tail_of`` is the transition this clip leads *into*; ``head_of`` is the one
    it comes *out of*. A middle clip in a sequence has both.
    """
    body = prompt.strip()
    if not body:
        return body
    parts: List[str] = [body.rstrip(".") + "."]
    if head_of:
        head = transition(head_of).head
        if head:
            parts.insert(0, head)
    if tail_of:
        tail = transition(tail_of).tail
        if tail:
            parts.append(tail)
    return " ".join(parts)


def last_frame(video: Path, out_dir: Path, name: Optional[str] = None) -> Path:
    """Write the final frame of ``video`` as a PNG and return its path.

    This is the keyframe that makes the next clip continuous. It raises on
    failure rather than returning a silent placeholder, because a chain built on
    the wrong frame is worse than one that refuses to start.
    """
    import imageio.v2 as imageio

    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / (name or f"{video.stem}_last.png")

    reader = imageio.get_reader(str(video))
    frame = None
    try:
        for frame in reader:  # noqa: B007 - the loop variable is the point
            pass
    finally:
        try:
            reader.close()
        except Exception:  # noqa: BLE001
            pass
    if frame is None:
        raise ValueError(f"no frames could be read from {video.name}")
    imageio.imwrite(str(dest), frame)
    return dest
