# Self-hosting against the API, with the arithmetic shown

The common claim is that renting a GPU is "cheapest at volume". Run the numbers
and that turns out to be the wrong axis. **The hourly rate decides it, not the
volume** — and at the `quality` profile on a mid-priced card, more clips make
self-hosting worse, not better.

Everything below comes out of `backend/app/costs.py`. Re-run it with your own
numbers rather than trusting this snapshot:

```bash
python -m app.costs --hourly 2.25 --clips 50
python -m app.costs --hourly 0.90 --utilisation 0.9     # spot
```

## What a 15-second 768p clip costs

Baseline: $2.25/hr, 60% utilisation, 15% re-rolls, 25 minutes of billed setup.
The API comparison is MiniMax's own "extended models" row — H3-NC at **$0.03/s
= $0.45/clip** (see [LICENSE-NOTES.md](LICENSE-NOTES.md)).

| profile | steps | GPU time | $/clip | vs API | break-even |
|---|---|---|---|---|---|
| fast | 4 | 115 s | **$0.138** | 3.3× cheaper | 3 clips |
| balanced | 8 | 190 s | **$0.228** | 2.0× cheaper | 4 clips |
| quality | 30 | 604 s | **$0.723** | **1.6× dearer** | **never** |

"Never" is not a rounding artefact. At 30 steps the marginal cost of one clip
already exceeds what the API charges for it, so setup is never repaid and 50
clips lose **$14.47** against simply buying them.

## The hourly rate is the whole decision

Same shape, same profiles, three real market prices:

| Card / route | $/hr | fast | balanced | quality |
|---|---|---|---|---|
| vast.ai H100 spot, 90% utilised | $0.90 | $0.037 | $0.061 | **$0.193** ✅ |
| mid-market on-demand | $2.25 | $0.138 | $0.228 | $0.723 ❌ |
| RunPod Secure H100 SXM | $4.39 | $0.269 | $0.445 | $1.411 ❌ |

A cheap spot card wins on **every** profile inside 5 clips. A Secure-Cloud card
at $4.39/hr loses on `quality` outright and needs 235 clips to repay itself on
`balanced` — by which point the price will have changed.

So the question to ask before provisioning is not "how many videos will I
make?" but "can I get this card below about **$1.40/hr**, and can I keep it
busy?" At $2.25/hr, `quality` needs ~96% utilisation to break even, which no
human-driven workflow achieves.

## Three terms the simple comparison drops

Each of these moves the answer by more than the price gap being argued about.

1. **Setup is billed.** 64.21 GiB of weights, 38.93 GiB resident peak
   ([COLAB.md](COLAB.md)). Twenty-five minutes before frame one is $0.94 at
   $2.25/hr — two API clips spent on nothing. It is why short sessions lose
   even on cheap profiles.
2. **Idle is billed.** You rent an hour, not a render. 60% utilisation
   multiplies every per-clip figure by 1.67. This is the largest term and the
   one most often left out.
3. **Re-rolls are billed.** H3 has a reported 17-frame brightness flicker
   (ComfyUI #15426) and all-black bf16 output on Blackwell (#15563) — which is
   why [`qc.py`](backend/app/qc.py) measures the output instead of trusting it.
   A re-roll on your own card is paid twice; apiyi, Novita and Segmind document
   not billing failed tasks.

## The consequence for this repo

The repo already splits draft from final (`--profile`, `--no-draft`, the draft
pass in `jobs.py`). The cost model says that split is also the right **billing**
boundary:

- **Draft and bulk → self-host.** `fast` and `balanced` beat the API by 2–3×
  even on a mid-priced card, and by 7–12× on spot. Exploring seeds and
  transitions is exactly the high-volume, low-stakes work a rented card is for.
- **Final `quality` renders → the API,** unless the card is genuinely under
  ~$1.40/hr. Paying $0.72 to render what costs $0.45 to buy is a worse picture
  for more money.

There is also a non-cost term that can override all of the above: **Section V.4
reportedly restricts the self-hosted model's *outputs* from the US, EU, UK and
South Korea, while the hosted API reportedly carries no such limit**
([LICENSE-NOTES.md](LICENSE-NOTES.md)). For anything with a global audience the
API may be the only compliant route at any price.

## What is measured and what is not

Be clear about this before betting money on the table above.

**Measured:** one timing fit on an H200 at 864×480×124 frames — 1.875 s/step
plus 5.5 s fixed, which predicted 43.0 s against 43.6 s observed. Plus one
further point: 362 frames costs about 4× per step what 124 frames does, which
is the sole basis for the 1.3 frame exponent.

**Not measured:**

- **Resolution scaling.** `PIXEL_EXP = 1.0` assumes cost is linear in pixel
  count. Attention is superlinear in sequence length, so the native 1344×768
  figures are probably *optimistic* — which makes the `quality` case worse, not
  better.
- **Every card other than that H200.** There is no published H3 timing for
  H100, A100, L40S, A6000 or 5090. `--speed` is an input for that reason:
  render one clip, divide predicted GPU seconds by observed, pass the result.
  Until then the absolute numbers are extrapolation and only the *ratios*
  between profiles are solid.
- **GPU prices move weekly.** The three rates above were sampled 2026-11-30
  from aggregators, not from the providers' own pages.
