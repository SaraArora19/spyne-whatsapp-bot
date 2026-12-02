# WhatsApp Dealer Reconditioning Benchmark Bot

A WhatsApp bot for internal dealer use: a dealer sends a raw photo of a car,
the bot asks what they need, and replies with a **target preview** image —
how the car should look once reconditioned, in studio finish — a list of the
issues found, or both. It's a benchmark for the dealer's own repair/detailing
team, not a customer-facing before/after.

## Conversation flow

1. **Dealer sends a photo.** The webhook answers 200 straight away; in the
   background the photo is downloaded at once (media URLs expire) and kept
   as that sender's *pending photo*. The pipeline does **not** run yet.
2. **Bot replies with a menu:**

   ```
   Got your photo. What do you need?
   1 - Studio-finish target image
   2 - Issue list only (what to fix before reconditioning)
   3 - Both
   Reply 1, 2 or 3. You can reply with several, like 1 2.
   ```

3. **Dealer replies.**
   - `1`, `2` or `3` (also words such as *studio*, *issues*, *both*): that
     option runs on the pending photo. Several can go in one reply —
     `1 2`, `1,2`, `1 and 3`, `studio and issues` — and `3` means `1` + `2`;
     if the reply adds up to both, the combined result (image + issue
     caption) is sent once.
   - Anything else while a photo is pending: the menu is sent again.
   - Text with no pending photo (or after it expired): "Please send a photo of the car."
4. **Options**
   - `1` Studio: the target image with a short caption ("Target preview.",
     plus a tip when the photo cuts the car off).
   - `2` Issues: Gemini analysis only, sent as text — no background removal,
     OpenCV fixes or studio background, so it is fast.
   - `3` Both: the target image with the issue list as its caption.
5. **After each result** the bot adds: "Reply 1, 2 or 3 for more on this
   photo, or send a new photo." The photo is **kept**, so the dealer can
   reply `2` and later `1` without uploading it again.

**One photo, several choices.** Each pending photo caches its Gemini
analysis, its target image and its issue-list text. A later choice only
does the work that is still missing — `2` then `1` runs the Gemini analysis
once and reuses it for the image — and asking for the same option again
resends the cached result instead of recomputing. This matters because
Gemini's free tier allows only about 5 requests a minute. A failed analysis
is not cached, so the next choice retries it. Choices that arrive while a
job is still running on the same photo are queued for that job, so two
replies sent at nearly the same time never cause two Gemini calls.

A pending photo expires 15 minutes after it was last used (the timer
restarts on every choice); a new photo from the same sender replaces it and
its cached results. The conversation logic is shared by both providers in
`common.py` (`accept_photo`, `accept_text`, `parse_choices`, `run_choice`,
`PendingPhotos`); `refurb.py` exposes `analyse_photo`, `issue_list_text`
and `make_target_image_with_info(..., analysis=...)` so the analysis can be
run once and reused.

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
      │   downloads the photo, replies with the 1/2/3 menu, then runs
      │   the chosen option(s) in a background thread, caching the
      │   results on the pending photo for follow-up choices
      ▼
refurb.py: analyse_photo() once, then make_target_image_with_info()
           and/or issue_list_text() (option 2: analysis only)
      ├─ Gemini Vision analysis (shot type, issues, bounding boxes, rotation)
      ├─ targeted_fixes.py — per-issue OpenCV repairs inside each box
      │    (scratch inpainting, mud/tyre cleanup, dirt/paint smoothing)
      ├─ detailing.py — car-mask-only white balance, CLAHE, vibrance, gloss
      └─ pipeline.py — background removal (rembg) + studio background
           (only when the mask-quality gate passes; otherwise the original
           background is kept and only targeted fixes + detailing run)
      │
      ▼
Reply sent back via WhatsApp: target image, issue list, or both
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
