# What the H3 licence asks of you

MiniMax-H3 is **open-weight, not open-source**. The weights come under the
MiniMax H3 Community Licence, and the obligations below are the ones that change
what you can build and who you can show it to.

**These are notes from a secondary summary, not legal advice, and not the licence
text.** Read the licence on the model card before you rely on any of it. The
section numbers come from that summary and may not match the current document.

## The one that decides your architecture

**Section I.5 excludes the US, EU, UK and South Korea** for self-hosted weights.
That part is widely repeated and not surprising.

**Section V.4 reportedly extends the restriction to the outputs** — a video
generated from the self-hosted weights may not be used or displayed in those
territories *even if it was rendered somewhere else*.

If that reading is right, it is the most consequential line in the licence for
anyone publishing video, because an upload to YouTube, TikTok, Instagram or a
client's website is visible in all four. A Vietnamese studio rendering in
Vietnam for a Vietnamese audience is fine. A Vietnamese studio rendering an ad
that runs globally is not, and no amount of choosing a datacentre fixes it.

**The hosted API reportedly carries no territorial restriction.** So the choice
is not simply "self-host to save money":

| | Self-hosted weights | Hosted API |
|---|---|---|
| Cost per 15 s 768p clip | ~$0.30–1.30 (rented GPU) | ~$1.05 official RMB, ~$1.20 international |
| Territory of the **output** | Not US / EU / UK / KR | Reported unrestricted |
| Revenue ceiling | Written authorisation above $20M/yr (IV.1) | Reported none |
| Attribution in your UI | Required (IV.2) | Reported not required |

A global audience may make the API the compliant route and self-hosting the
non-compliant one, which is the opposite of the usual cost reasoning. Verify
this against the licence text before committing either way; it is the single
question worth a lawyer's hour.

And the cost argument for self-hosting is weaker than it looks, because the API
is cheaper than its own list price if you read MiniMax's pricing page properly.
That page carries an "extended models" section: third-party deployments billed
through MiniMax, on MiniMax's invoice. **H3-NC (Nunchux AI) is $0.03/s at 768P**
against the official $0.08/s, so a 15-second clip is **$0.45**. apiyi.com's own
docs quote the same $0.03/s for its open-weights deployment, 768P only, which is
two independent sources agreeing. That is below most of the $0.30-1.30 range for
renting a GPU yourself, with no territorial limit on the output and nothing to
install.

Two things to check before switching, both of which cost more than a 10% price
gap. First, **failed-task billing**: H3 has a reported mid-clip blackout fault
and a content filter, so rejected jobs happen. apiyi documents full automatic
refunds; Novita and Segmind say failures are not billed; fal bills some 4xx;
Atlas Cloud's own pages contradict each other and one of its blog posts
describes a task charged $0.70 despite a broken reference image. MiniMax
official, WaveSpeed, SiliconFlow and Replicate publish no policy at all.
Second, **which resolution the cheap price actually buys**: Atlas Cloud
advertises H3 "from $0.038/s" alongside text about 2K, but $0.038 matches
exactly the 480P row for a RunningHub-backed route on MiniMax's own page. A
cheap headline is usually a lower resolution, not a discount.

## The rest

- **IV.1 — revenue.** Above about **US$20M annual revenue**, commercial use needs
  MiniMax's prior written authorisation.
- **IV.2 — attribution.** A commercial product must display **"MiniMax H3"** in
  its UI. This repo's header reads "MiniMax-H3 Video Studio", which is intended
  to satisfy that; don't rename it to something generic without replacing the
  credit somewhere visible.
- **V.2 — downstream users.** If you give others access, you have to bind them to
  the same licence terms. A public tool built on this needs its own terms page.
- **VI.3 — indemnity.** You indemnify MiniMax.
- **VI.4 — outputs.** MiniMax claims no ownership of what you generate. Good, and
  it is separate from the territorial question above: you own the video and may
  still be restricted in where you may show it.
- **API terms, separately.** MiniMax's user agreement prohibits "abuse of
  reselling our services via API KEY and similar means" without written
  permission. That is why a cheap third-party relay is fragile: the relay is
  acting against that clause, so its key can be revoked, and your access dies
  with it.

## MiniMax H3-Image is a different model with a different licence

Easy to conflate, so: **MiniMax-H3** (video, this repo) and **MiniMax-H3-Image**
are separate releases with separate licences, and the numbers differ.

| | H3 (video) | H3-Image |
|---|---|---|
| Revenue threshold needing written authorisation | ~US$20M | **~US$1M** |
| Territorial exclusion on outputs | US / EU / UK / KR | same |
| Attribution string | "MiniMax H3" | **"MiniMax-H3-Image"** |

The image model's licence also reportedly requires written authorisation if you
offer a **hosted service to third parties** at any revenue. So a public image
tool built on it needs permission regardless of size.

H3-Image is worth knowing about on its own merits: 33.1B DiT plus the same
Qwen3-VL-32B encoder, **native 16 MP** (about 4096x4096), 6 steps, euler/simple,
CFG 1, supported in ComfyUI from 0.45.0. On Artificial Analysis it scores 1066
Elo, the best open-weight image model that is not research-only — but still 109
Elo behind Nano Banana 2.1, which is roughly a 65/35 preference loss.

## Derivatives and community builds

The quantized and pruned builds (Comfy-Org, Kijai, RunningHub mirrors) inherit
the H3 licence. Several community re-quants on Hugging Face **declare no licence
at all**, which does not make them freer — it makes their status unclear. For
commercial work prefer files from Comfy-Org or Kijai, who state what they are.

NVIDIA's `Open-H3-Regenerate-2K` refiner also follows the H3 Community Licence,
with the same territorial exclusions, and its third-party components keep their
own licences.
