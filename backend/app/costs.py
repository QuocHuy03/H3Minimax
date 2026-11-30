"""What a self-hosted clip actually costs, and when the API is cheaper.

The usual claim is that renting a GPU beats a per-second API "at volume". That
is true, but the volume at which it becomes true depends almost entirely on
which profile you render, and the gap is far narrower at ``quality`` than the
claim implies. This module computes it instead of asserting it.

Three things the simple version leaves out, each of which moves the answer by
more than the price difference it is arguing about:

* **Setup is billed.** The weights are 64.21 GiB and peak at 38.93 GiB resident
  (see COLAB.md). Downloading and loading them happens on the clock, before a
  single frame exists. Twenty-five minutes on a $2.25/hr card is $0.94 -- two
  API clips -- spent on nothing.
* **Idle is billed.** You rent an hour, not a render. A card at 40% utilisation
  costs 2.5x what its $/hr suggests per clip. This is the single largest term
  and the one most often dropped.
* **Re-rolls are billed.** H3 has a reported 17-frame brightness flicker
  (ComfyUI #15426) and an all-black bf16 output on Blackwell (#15563), which is
  why ``qc.py`` exists. A re-roll on a rented card is paid twice; several API
  vendors refund a failed task.

MEASUREMENT HONESTY. Exactly one timing fit here is measured, and it is from an
H200 at 864x480x124 frames: 1.875 s/step plus 5.5 s fixed, which predicted
43.0 s against 43.6 s observed. Everything else is extrapolation, and is flagged
as such:

* The frame-count exponent (1.3) comes from one further data point: 362 frames
  costs about 4x per step what 124 frames does.
* The resolution exponent defaults to 1.0 (linear in pixel count). This is
  **not measured**. Attention is superlinear in sequence length, so 1.0 is
  likely optimistic for the native 1344x768 canvas.
* Card speed relative to the H200 is **not measured for any other card**. There
  is no published H3 timing for H100, A100, L40S, A6000 or 5090. So ``speed``
  is an input, not a table: render one clip, divide, and pass the real number.

Run it:

    python -m app.costs --hourly 2.25 --clips 50
    python -m app.costs --hourly 1.73 --utilisation 0.9 --speed 0.7
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Dict, List, Optional

# --------------------------------------------------------------------------- #
# The one measured point, and the exponents that stretch it.
# --------------------------------------------------------------------------- #
REF_S_PER_STEP = 1.875   # H200, 864x480, 124 frames
REF_FIXED_S = 5.5        # H200, same shape: VAE encode/decode + setup per job
REF_PIXELS = 864 * 480   # 414,720
REF_FRAMES = 124

FRAME_EXP = 1.3          # from 362 frames costing ~4x per step vs 124

# Resolution scaling. This was 1.0 (linear in pixel count), flagged as unmeasured
# and "probably optimistic". It was: the Veda sm_75 project published a dense
# baseline for two resolutions on one card, same setup, only resolution changing
#
#     512x512 x124 frames   63.3 s/step
#     768x768 x124 frames  251.6 s/step
#
# which is 2.25x the pixels for 3.975x the time, so ln(3.975)/ln(2.25) = 1.70.
# Attention being superlinear in sequence length is exactly the expected shape.
#
# Treat 1.70 as an UPPER bound, not a measurement. Two reasons to discount it:
# that card has 11 GiB, so the 768x768 run was very likely offloading while the
# 512x512 run was not, and offload thrash inflates the exponent; and the figures
# are prose in one small repo's README, not output anyone has reproduced. (The
# repo's sm_75 kernel itself *is* verifiable -- its source carries the Turing
# `mma.sync.aligned.m8n8k16...s8.s8.s32` instruction behind a
# `__CUDA_ARCH__ >= 750` gate -- but a working kernel is not a checked
# benchmark.)
#
# A rough independent cross-check from the RTX 3060 reports: 864x480 at 4 steps
# with turbo took 296 s, and 1344x768 at 4 steps with turbo *plus* SageAttention
# took 600 s. That is 2.489x the pixels for 2.03x the time, but the larger run
# had an accelerator the smaller one did not; backing out a 1.5-2x Sage gain puts
# the unaccelerated ratio at 3.0-4.05, so the exponent lands at 1.20-1.53.
#
# So two independent paths both exclude 1.0, and the plausible range is about
# 1.2 to 1.7. The default sits at the pessimistic end on purpose: a plan that
# comes in early beats a card bill that does not. Use --pixel-exp to see the
# other end.
PIXEL_EXP = 1.70

FPS = 24

# Throughput relative to the H200 the one real fit came from, back-fitted from
# community-reported runs. These are a step up from bandwidth arithmetic and a
# step below a measurement: each is somebody's reported wall-clock divided
# through this model's own scaling, so the unmeasured PIXEL_EXP is baked into
# them. Use them to pick a card, not to quote a deadline -- and replace the
# number with your own the moment you have rendered one clip.
#
# RTX 3060 12GB, five reports at 864x480 and 1344x768, 4 to 20 steps, implied
# 0.038-0.093 with a mean of 0.062. The spread is the point: the same card is
# 2.4x apart depending on turbo LoRA and attention backend, which is far more
# than the gap between neighbouring cards.
CARD_SPEED = {
    "h200": 1.0,          # the fit itself
    "rtx3060-12g": 0.062,  # mean of five community reports
    "rtx5000-16g": 0.090,  # Turing: 1.24x the 3060's bandwidth, 1.75x its INT8,
                           # but no BF16 tensor cores and SageAttention support
                           # on sm_75 is unverified. Not independently reported.
}

# The native canvas and the draft canvas, both on H3's documented area ceiling.
CANVAS = {
    "native": (1344, 768),   # 1,032,192 px -- the documented maximum
    "draft": (960, 544),     # 522,240 px
}

# Steps per profile. Kept in step with tpl2api.PROFILES by a test rather than by
# hope; see tests/test_costs_profiles.py.
PROFILE_STEPS = {"fast": 4, "balanced": 8, "quality": 30}

# The cheapest H3 route verified on a vendor's own pricing page: MiniMax's
# "extended models" section, H3-NC at $0.03/s for 768P. See LICENSE-NOTES.md.
API_USD_PER_SECOND = 0.03


@dataclass
class Shape:
    """What is being rendered."""

    width: int
    height: int
    frames: int

    @property
    def pixels(self) -> int:
        return self.width * self.height

    @property
    def seconds(self) -> float:
        return self.frames / FPS


@dataclass
class Rig:
    """What it is being rendered on, and how well that card is kept busy."""

    hourly_usd: float
    # Throughput relative to the H200 the fit came from. 1.0 means "as fast as
    # that H200". Measure it; do not guess it.
    speed: float = 1.0
    # Fraction of rented wall-clock spent rendering. Prompt writing, watching
    # results, sleeping and queue gaps all land in the other fraction.
    utilisation: float = 0.6
    # Minutes of billed time before the first frame: download + load.
    setup_minutes: float = 25.0
    # Share of renders thrown away (flicker, black frames, bad seeds).
    reroll_rate: float = 0.15


def render_seconds(shape: Shape, steps: int, speed: float = 1.0) -> float:
    """Extrapolated GPU seconds for one render. See the docstring's caveats."""
    pixel_factor = (shape.pixels / REF_PIXELS) ** PIXEL_EXP
    frame_factor = (shape.frames / REF_FRAMES) ** FRAME_EXP
    per_step = REF_S_PER_STEP * pixel_factor * frame_factor
    # The fixed term is mostly VAE work, so it scales with the volume of pixels
    # rather than staying constant.
    fixed = REF_FIXED_S * pixel_factor * (shape.frames / REF_FRAMES)
    return (per_step * steps + fixed) / max(speed, 1e-6)


def cost_per_clip(shape: Shape, steps: int, rig: Rig) -> Dict[str, float]:
    """Marginal cost of one delivered clip, setup excluded."""
    gpu_s = render_seconds(shape, steps, rig.speed)
    # A re-roll is a second render of the same clip, paid for.
    billed_s = gpu_s * (1.0 + rig.reroll_rate)
    # And the card is rented while it is not rendering.
    wall_s = billed_s / max(rig.utilisation, 1e-6)
    usd = wall_s / 3600.0 * rig.hourly_usd
    return {
        "gpu_seconds": gpu_s,
        "billed_seconds": billed_s,
        "wall_seconds": wall_s,
        "usd": usd,
        "usd_per_video_second": usd / shape.seconds,
    }


def api_cost(shape: Shape, usd_per_second: float = API_USD_PER_SECOND) -> float:
    return shape.seconds * usd_per_second


def breakeven_clips(
    shape: Shape, steps: int, rig: Rig, usd_per_second: float = API_USD_PER_SECOND
) -> Optional[float]:
    """How many clips before self-hosting has repaid its setup.

    ``None`` when it never does, because the marginal cost per clip is already
    above the API's price -- in which case "at volume" makes it worse, not
    better.
    """
    marginal = cost_per_clip(shape, steps, rig)["usd"]
    api = api_cost(shape, usd_per_second)
    if marginal >= api:
        return None
    setup_usd = rig.setup_minutes / 60.0 * rig.hourly_usd
    return setup_usd / (api - marginal)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _table(rig: Rig, shape: Shape, clips: int, usd_per_second: float) -> List[str]:
    api_each = api_cost(shape, usd_per_second)
    setup_usd = rig.setup_minutes / 60.0 * rig.hourly_usd

    lines = [
        f"Shape      {shape.width}x{shape.height}, {shape.frames} frames "
        f"({shape.seconds:.2f} s at {FPS} fps)",
        f"Rig        ${rig.hourly_usd:.2f}/hr, speed {rig.speed:.2f} x H200, "
        f"{rig.utilisation:.0%} utilised, {rig.reroll_rate:.0%} re-rolls",
        f"Setup      {rig.setup_minutes:.0f} min billed before frame one "
        f"= ${setup_usd:.2f}",
        f"API        ${usd_per_second:.3f}/s = ${api_each:.2f} per clip "
        f"(no setup, no idle, no territory limit)",
        "",
        f"{'profile':<10} {'steps':>5} {'gpu':>8} {'wall':>8} {'$/clip':>8} "
        f"{'$/s video':>10} {'vs API':>9} {'break-even':>11}",
        "-" * 76,
    ]
    for name, steps in PROFILE_STEPS.items():
        c = cost_per_clip(shape, steps, rig)
        be = breakeven_clips(shape, steps, rig, usd_per_second)
        ratio = api_each / c["usd"] if c["usd"] > 0 else float("inf")
        be_txt = f"{be:.1f} clips" if be is not None else "never"
        lines.append(
            f"{name:<10} {steps:>5} {c['gpu_seconds']:>7.0f}s "
            f"{c['wall_seconds']:>7.0f}s {c['usd']:>8.3f} "
            f"{c['usd_per_video_second']:>10.4f} {ratio:>8.1f}x {be_txt:>11}"
        )

    lines += ["", f"Total for {clips} clips:", ""]
    lines.append(f"{'profile':<10} {'self-host':>12} {'API':>10} {'saving':>12}")
    lines.append("-" * 48)
    for name, steps in PROFILE_STEPS.items():
        own = setup_usd + clips * cost_per_clip(shape, steps, rig)["usd"]
        api_total = clips * api_each
        lines.append(
            f"{name:<10} {own:>11.2f}$ {api_total:>9.2f}$ "
            f"{api_total - own:>11.2f}$"
        )
    return lines


def main(argv: Optional[List[str]] = None) -> int:
    # --pixel-exp rebinds this, and the help text below reads it.
    global PIXEL_EXP

    ap = argparse.ArgumentParser(
        description="Cost of a self-hosted H3 clip against the per-second API.",
        epilog="Only the H200 fit is measured. --speed for any other card is "
        "yours to measure: render one clip, divide the predicted gpu seconds "
        "by what you observed.",
    )
    ap.add_argument("--hourly", type=float, default=2.25, help="GPU $/hour")
    ap.add_argument("--speed", type=float, default=None, help="throughput vs the H200 fit")
    ap.add_argument("--card", choices=sorted(CARD_SPEED), default=None,
                    help="use a back-fitted speed for a known card instead of --speed")
    ap.add_argument("--utilisation", type=float, default=0.6, help="0-1, rented time spent rendering")
    ap.add_argument("--setup-minutes", type=float, default=25.0)
    ap.add_argument("--reroll-rate", type=float, default=0.15)
    ap.add_argument("--pixel-exp", type=float, default=None, metavar="E",
                    help=f"resolution scaling exponent (default {PIXEL_EXP}, the "
                         "pessimistic bound; 1.0 is the optimistic one)")
    ap.add_argument("--canvas", choices=sorted(CANVAS), default="native")
    ap.add_argument("--frames", type=int, default=362, help="17n+5; 362 = 15.08 s")
    ap.add_argument("--clips", type=int, default=50)
    ap.add_argument(
        "--api-usd-per-second",
        type=float,
        default=API_USD_PER_SECOND,
        help="per-second API price to compare against",
    )
    args = ap.parse_args(argv)

    w, h = CANVAS[args.canvas]
    shape = Shape(width=w, height=h, frames=args.frames)
    if args.speed is not None and args.card is not None:
        ap.error("pass --speed or --card, not both")
    if args.pixel_exp is not None:
        # Module-level so render_seconds picks it up; this is a CLI knob for
        # exploring the bound, not something library callers set per call.
        PIXEL_EXP = args.pixel_exp
    speed = args.speed if args.speed is not None else CARD_SPEED.get(args.card or "", 1.0)
    rig = Rig(
        hourly_usd=args.hourly,
        speed=speed,
        utilisation=args.utilisation,
        setup_minutes=args.setup_minutes,
        reroll_rate=args.reroll_rate,
    )
    for line in _table(rig, shape, args.clips, args.api_usd_per_second):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
