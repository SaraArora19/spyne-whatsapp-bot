# WhatsApp Dealer Reconditioning Benchmark Bot

A WhatsApp bot for internal dealer use: a dealer sends a raw photo of a car,
the bot asks what they need, and replies with a **target preview** image —
how the car should look once reconditioned — in studio finish and/or in
natural lighting on the original background, a list of the issues found, or
any mix of these. It's a benchmark for the dealer's own repair/detailing
team, not a customer-facing before/after.

## Conversation flow

1. **Dealer sends a photo.** The webhook answers 200 straight away; in the
   background the photo is downloaded at once (media URLs expire) and kept
   as that sender's *pending photo*. The pipeline does **not** run yet.
2. **Bot replies with a menu:**

   ```
   Got your photo. What do you need?
   1 - Studio-finish target image
   2 - Issue list only
   3 - Both (studio image + issue list)
   4 - Natural-lighting target image (original background, no studio)
   Reply with one or several, like 1 4.
   ```

3. **Dealer replies.**
   - `1` to `4` (also words: *studio*, *issues*, *both*, and *natural* /
     *original* / *outdoor* for `4`): that option runs on the pending
     photo. Several can go in one reply — `1 2`, `1,2`, `1 and 3`, `1 4`,
     `4 2`, `3 4`, `studio and issues`. `3` means `1` + `2`; `4` is
     separate. If the reply adds up to `1` + `2`, the combined result
     (studio image + issue caption) is sent once. Numbers inside ordinary
     sentences ("I have 4 cars") are ignored.
   - Anything else while a photo is pending: the menu is sent again.
   - Text with no pending photo (or after it expired): "Please send a photo of the car."
   - If Gemini says the photo isn't a car, any option gets that message
     instead of a result (and no "for more" hint).
4. **Options**
   - `1` Studio: the target image with a short caption ("Target preview.",
     plus a tip when the photo cuts the car off).
   - `2` Issues: Gemini analysis only, sent as text — no background removal,
     OpenCV fixes or studio background, so it is fast.
   - `3` Both: the studio target image with the issue list as its caption.
   - `4` Natural lighting: the photo keeps **its own lighting**. The same
     Gemini analysis drives **only the targeted OpenCV fixes** (scratch,
     scuff, dirt, tyre mud) inside Gemini's boxes on the car — no
     white-balance / exposure correction (`_correct_lighting`), no general
     detailing pass (`detail()`: CLAHE, denoise, vibrance, gloss), and no
     cutout, studio background or shadow. The original background and
     framing are kept (nothing cropped; rotation still applies). Caption:
     "Target preview (natural lighting)." plus the issue list (dents /
     broken parts marked "needs repair"), and never the "send a full-car
     photo" tip, since nothing was skipped by mistake. Implemented as
     `keep_background=True, correct_lighting=False` on
     `pipeline.process_image_with_stats` (stats: `studio_skipped="requested"`,
     `background="original"`, `lighting_corrected=False`) and refurb
     skipping `detail()`; unlike `force_interior` the fixes stay inside the
     car mask. Options 1–3 are unchanged: they still get the lighting
     correction and `detail()`.
   - The issue list goes out **once per reply**: `4 2` sends just the
     natural image with the list as caption; `1 4` sends the studio image
     with the short caption and the natural image with the list; `3 4` puts
     the list on the studio image and gives the natural image the short
     caption. If an image fails, the dealer gets a short error message and
     the rest of the reply (e.g. the issue list for `3`) is still sent.
5. **After each result** the bot adds: "Reply 1, 2, 3 or 4 for more on this
   photo, or send a new photo." The photo is **kept**, so the dealer can
   reply `2` and later `1` or `4` without uploading it again.

**One photo, several choices.** Each pending photo caches its Gemini
analysis, its studio image, its natural-lighting image (separately) and its
issue-list text. A later choice only does the work that is still missing —
`2` then `1` or `4` runs the Gemini analysis once and reuses it for the
image — and asking for the same option again resends the cached result
instead of recomputing. This matters because Gemini's free tier allows only
about 5 requests a minute. A failed analysis (or a failed image) is not
cached, so the next choice retries it. Choices that arrive while a job is
still running on the same photo are queued for that job, so two replies
sent at nearly the same time never cause two Gemini calls.

The studio and natural images are separate files (`<name>_target.jpg`,
`<name>_natural.jpg`) and never stand in for each other: even when option
`1` fell back to the original background, its image has corrected lighting
and detailing, which option `4` leaves out.

A pending photo expires **15 minutes after it was last used**: the timer
starts when the photo is stored and restarts on every choice (and again
when a job on it finishes), so a dealer can keep asking for more as long as
they reply within 15 minutes of the last use. A new photo from the same
sender replaces the pending one and its cached results. The conversation
logic is shared by both providers in
`common.py` (`accept_photo`, `accept_text`, `parse_choices`, `run_choice`,
`PendingPhotos`); `refurb.py` exposes `analyse_photo`, `issue_list_text`,
`target_caption` and `make_target_image_with_info(..., analysis=...,
keep_background=...)` so the analysis can be run once and reused.

**Measured on the live demo run:** image processing (Gemini analysis +
OpenCV fixes) took **9.5 s**; the reply was sent **~11.5 s** after the photo
arrived and showed as delivered on the dealer's phone **~16 s** after sending.

## Why no generative image model

The brief hints at "AI polishing" raw photos, which suggested a generative
image-editing model. I tried two routes before settling on the OpenCV
hybrid below:

- **Google AI Studio / Gemini image-generation models**
  (`gemini-3.1-flash-image`, `gemini-nano-banana-2.1`) — both returned
  `429` with `limit: 0 requests per day` on the free tier. Image
  *generation* is gated behind billing, even though the free tier covers
  Gemini's vision models (which I use for analysis).
- **Hugging Face Inference Providers** (`Qwen/Qwen-Image-Edit` via the
  `fal-ai` provider) — returned `402 Payment Required`; it needs pre-paid
  credits even on a free account.

Rather than add billing for a take-home assignment, I built a **hybrid
deterministic pipeline**: Gemini Vision (free tier, via Google AI Studio)
for *understanding* the photo — what's wrong, where, what shot type — and
OpenCV for *fixing* it. This is arguably a better fit for an internal
benchmark tool anyway: it's explainable, repeatable, and every edit traces
back to a specific detected issue rather than a black-box regeneration.

## Architecture

```
WhatsApp (dealer)
      │
      ▼
Flask webhook (app.py / vonage_bot.py, shared logic in common.py)
      │   downloads the photo, replies with the 1-4 menu, then runs
      │   the chosen option(s) in a background thread, caching the
      │   results on the pending photo for follow-up choices
      ▼
refurb.py: analyse_photo() once, then make_target_image_with_info()
           (studio, or keep_background=True for option 4) and/or
           issue_list_text() (option 2: analysis only)
      ├─ Gemini Vision analysis (shot type, issues, bounding boxes, rotation)
      ├─ targeted_fixes.py — per-issue OpenCV repairs inside each box
      │    (scratch inpainting, mud/tyre cleanup, dirt/paint smoothing)
      │    — all image options
      ├─ pipeline.py lighting correction — scene white balance + exposure
      │    (options 1/3 only)
      ├─ detailing.py — car-mask-only CLAHE, denoise, vibrance, gloss,
      │    sharpening (options 1/3 only)
      └─ pipeline.py — background removal (rembg) + studio background
           (options 1/3, only when the mask-quality gate passes; otherwise,
           and always for option 4, the original background is kept)
      │
      ▼
Reply sent back via WhatsApp: studio and/or natural-lighting target
image, issue list, or a mix
```

Dents and broken parts are not "fixed" in the image — they're listed in the
caption as needing repair, so the benchmark never pretends a repair is
cosmetic.

## Providers: Meta vs Vonage

Two WhatsApp integrations are included, selected via the `PROVIDER` env var:

- **Meta WhatsApp Cloud API** (`app.py`) — the production path. Fully built
  and tested: webhook verification, signature check, inbound media
  download, outbound image send, delivery-status logging. **Blocked at the
  final send step** by Meta's business-verification requirement (error
  131031, "Business Account locked"), which needs business documents I
  don't have as a student. Receive → process was confirmed working via
  logs; only the outbound send is blocked.
- **Vonage Messages API Sandbox** (`vonage_bot.py`) — used for the live
  demo. No business verification needed for sandbox use. Served through an
  ngrok tunnel; for Vonage, both the sandbox-page webhook and the
  account-level webhook (dashboard.vonage.com/settings) must point at it.

Both share duplicate-message handling, download/error handling and the
background job runner via `common.py`. (I started on Twilio's WhatsApp
sandbox, but its new console no longer exposes sandbox webhook settings.)

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in your own keys
python app.py
ngrok http 5000        # in a second terminal
```

`.env` variables: `GEMINI_API_KEY`, `PUBLIC_BASE_URL`, `PROVIDER`
(`vonage` or `meta`), `VONAGE_API_KEY`, `VONAGE_API_SECRET`,
`VONAGE_SANDBOX_NUMBER`, and for Meta `WHATSAPP_TOKEN`,
`WHATSAPP_PHONE_NUMBER_ID`, `WHATSAPP_VERIFY_TOKEN`, `WHATSAPP_APP_SECRET`.

Point your provider's webhook at `<PUBLIC_BASE_URL>/vonage/inbound` and
`<PUBLIC_BASE_URL>/vonage/status` (Vonage) or `<PUBLIC_BASE_URL>/whatsapp`
(Meta). `PUBLIC_BASE_URL` must be publicly reachable — it's also the URL
WhatsApp uses to fetch the finished image.

## Testing

```bash
python -m unittest discover -s tests -v   # all mocked, no network
python test_pipeline.py [folder]          # runs the pipeline over samples/,
                                          # writes targets + captions to out/
```

## Known limitations

- **Gemini free-tier rate limit** (5 req/min) caps throughput at roughly
  2 photos/min — fine for a demo; real dealer volume needs a paid tier or
  a queue.
- **Scratch detection** is intentionally conservative (OpenCV thin-line
  heuristics, not a trained model): it misses some faint scratches to
  avoid false positives on trim lines and badges.
- **Tyre visibility** depends on camera angle; high angles can hide tyres
  in shadow. The caption suggests a bumper-height, full-car photo.
- **Ground-shadow removal** is a conservative safety net and rarely fires
  by design (so it never erases a dark bumper).
- **Pending photos are in memory only**: they are lost on restart and are
  not shared between processes, so run a single process (one worker).
  Downloaded photos in `static/outputs/` are not cleaned up.
- **Demo environment**: the live bot runs from a dev container + ngrok,
  not a permanent deployment.

## What I'd do with more time

- Paid Gemini tier or a request queue for throughput.
- Business-verify a Meta account to unblock the production send path.
- Replace the heuristic scratch detector with a small trained model once
  there's labelled dealer photo data.
- A review step where dealer ops can approve or redo a target before it
  becomes the benchmark.
