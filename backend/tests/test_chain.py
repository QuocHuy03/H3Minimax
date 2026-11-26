"""Checks on the clip-joining layer.

The point of ``last_frame`` is that the frame it writes is *exactly* the frame
the next clip will start from. So the test builds a clip whose final frame is a
known colour and asserts that colour comes back, rather than asserting that a
file merely appeared.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import chain  # noqa: E402


def _write_clip(path: Path, colours: list[tuple[int, int, int]]) -> None:
    """One frame per colour, 64x64, so the last frame is unambiguous."""
    import imageio.v2 as imageio

    frames = [
        np.full((64, 64, 3), c, dtype=np.uint8) for c in colours
    ]
    imageio.mimwrite(str(path), frames, fps=24, macro_block_size=1)


def test_last_frame_is_the_last_frame(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"
    # A ramp ending on a colour that appears nowhere else.
    _write_clip(clip, [(10, 10, 10)] * 5 + [(20, 120, 220)])

    out = chain.last_frame(clip, tmp_path / "frames")
    assert out.is_file()

    import imageio.v2 as imageio

    got = np.asarray(imageio.imread(str(out)), dtype="int16")[..., :3]
    # H.264 is lossy, so compare with a tolerance instead of demanding equality.
    mean = got.reshape(-1, 3).mean(axis=0)
    assert abs(mean[0] - 20) < 12, mean
    assert abs(mean[1] - 120) < 12, mean
    assert abs(mean[2] - 220) < 12, mean


def test_last_frame_refuses_an_unreadable_clip(tmp_path: Path) -> None:
    bad = tmp_path / "not-a-video.mp4"
    bad.write_bytes(b"this is not an mp4")
    # Must raise rather than hand back a placeholder: a chain built on the wrong
    # frame is worse than one that will not start.
    with pytest.raises(Exception):
        chain.last_frame(bad, tmp_path / "frames")


def test_apply_puts_the_opening_first_and_the_ending_last() -> None:
    out = chain.apply(
        "A woman walks along a wet street",
        head_of="object_wipe",
        tail_of="whip_pan",
    )
    head = chain.TRANSITIONS["object_wipe"].head
    tail = chain.TRANSITIONS["whip_pan"].tail
    assert out.startswith(head), out
    assert out.endswith(tail), out
    assert "A woman walks along a wet street." in out


def test_apply_is_a_no_op_without_transitions() -> None:
    assert chain.apply("Just this.") == "Just this."


def test_hard_cut_adds_nothing() -> None:
    out = chain.apply("A shot.", head_of="hard_cut", tail_of="hard_cut")
    assert out == "A shot."


def test_unknown_transition_falls_back_rather_than_raising() -> None:
    # A stale name from a UI must not lose a render.
    assert chain.transition("no_such_thing").key == chain.DEFAULT_TRANSITION
    assert chain.transition(None).key == chain.DEFAULT_TRANSITION


def test_every_transition_prompts_both_sides_or_neither() -> None:
    # A transition described on only one side of a join does not exist.
    for t in chain.TRANSITIONS.values():
        assert bool(t.tail) == bool(t.head), t.key
        assert t.note, t.key


def test_listing_matches_the_table() -> None:
    keys = [row["key"] for row in chain.listing()]
    assert keys == list(chain.TRANSITIONS)
