"""Checks on the cost model.

The model's job is to be *falsifiable*, so the tests pin the one measured point
it is built on and the monotonicity the conclusions rest on. If someone retunes
an exponent, the H200 fit must still come back out.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import costs, tpl2api  # noqa: E402


def test_profile_steps_match_the_installed_profiles() -> None:
    """The cost table must price the profiles the repo actually builds.

    costs.py promises this is guarded by a test rather than by hope.
    """
    for name, steps in costs.PROFILE_STEPS.items():
        assert name in tpl2api.PROFILES, f"{name} is priced but not buildable"
        assert tpl2api.PROFILES[name]["steps"] == steps, (
            f"{name}: cost model says {steps} steps, "
            f"tpl2api installs {tpl2api.PROFILES[name]['steps']}"
        )


def test_reproduces_the_measured_h200_point() -> None:
    """1.875 s/step + 5.5 s at 864x480x124 predicted 43.0 s; keep predicting it."""
    shape = costs.Shape(width=864, height=480, frames=124)
    got = costs.render_seconds(shape, steps=20, speed=1.0)
    expected = 1.875 * 20 + 5.5  # 43.0
    assert abs(got - expected) < 0.05, got


def test_362_frames_costs_about_four_times_124_per_step() -> None:
    """The second measured data point, and the only basis for FRAME_EXP."""
    small = costs.Shape(width=864, height=480, frames=124)
    big = costs.Shape(width=864, height=480, frames=362)
    # Strip the fixed term to isolate per-step cost.
    per_step_small = (
        costs.render_seconds(small, 30) - costs.render_seconds(small, 29)
    )
    per_step_big = costs.render_seconds(big, 30) - costs.render_seconds(big, 29)
    ratio = per_step_big / per_step_small
    assert 3.8 < ratio < 4.2, ratio


def test_cost_rises_with_steps_and_falls_with_utilisation() -> None:
    shape = costs.Shape(1344, 768, 362)
    rig = costs.Rig(hourly_usd=2.25)
    cheap = costs.cost_per_clip(shape, 4, rig)["usd"]
    dear = costs.cost_per_clip(shape, 30, rig)["usd"]
    assert dear > cheap

    busy = costs.Rig(hourly_usd=2.25, utilisation=0.95)
    assert costs.cost_per_clip(shape, 30, busy)["usd"] < dear


def test_quality_never_breaks_even_on_a_dear_card() -> None:
    """The finding that matters: volume does not rescue a bad hourly rate.

    At $2.25/hr and 60% utilisation the marginal cost of a quality clip is above
    the API's $0.45, so more clips widen the loss instead of repaying setup.
    """
    shape = costs.Shape(1344, 768, 362)
    rig = costs.Rig(hourly_usd=2.25, utilisation=0.6)
    assert costs.breakeven_clips(shape, 30, rig) is None
    # And the same card does repay setup on the cheap profiles.
    assert costs.breakeven_clips(shape, 4, rig) is not None


def test_a_cheap_spot_card_wins_on_every_profile() -> None:
    shape = costs.Shape(1344, 768, 362)
    rig = costs.Rig(hourly_usd=0.90, utilisation=0.9)
    for steps in costs.PROFILE_STEPS.values():
        be = costs.breakeven_clips(shape, steps, rig)
        assert be is not None and be < 5, (steps, be)


def test_api_cost_is_per_second_of_video() -> None:
    shape = costs.Shape(1344, 768, 362)
    assert abs(costs.api_cost(shape) - 15.0833 * 0.03) < 0.01


def test_canvases_stay_under_the_documented_area_ceiling() -> None:
    # H3's documented maximum is 1,032,192 px.
    for name, (w, h) in costs.CANVAS.items():
        assert w * h <= 1_032_192, (name, w * h)
