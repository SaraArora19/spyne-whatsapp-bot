# spyne-whatsapp-bot

WhatsApp bot for used-car dealers: send a photo of a car, get a
studio-finish "target" image of how it should look after reconditioning,
a list of the issues to fix, or both.

## Flow

1. **Dealer sends a photo.** The webhook answers 200 straight away. In the
   background the photo is downloaded at once (media URLs expire) and kept as
   that sender's *pending photo*. The pipeline does **not** run yet.
2. **Bot replies with a menu:**

   ```
   Got your photo. What do you need?
   1 - Studio-finish target image
   2 - Issue list only (what to fix before reconditioning)
   3 - Both
   Reply 1, 2 or 3.
   ```

3. **Dealer replies.**
   - `1`, `2` or `3` (also words such as *studio*, *issues*, *both*): the job
     runs in that mode and the pending photo is cleared.
   - Anything else while a photo is pending: the menu is sent again.
   - Text with no pending photo (or after it expired): "Please send a photo of the car."
4. **Modes**
   - `1` Studio: the target image with a short caption ("Target preview.",
     plus a tip when the photo cuts the car off).
   - `2` Issues: Gemini analysis only, sent as text. No background removal,
     OpenCV fixes or studio background, so it is fast.
   - `3` Both: the target image with the issue list as its caption (a list
     longer than WhatsApp's caption limit follows as a text message).

Rules that apply in every mode: the studio background is used only when the
mask-quality gate passes; dents and broken parts are listed as "needs
repair" (never edited); if the analysis fails the reply says the issue list
is unavailable.

A pending photo expires 15 minutes after it arrived. A new photo from the
same sender replaces the pending one. Duplicate deliveries of the same
message ID are ignored.

The conversation logic is shared by both providers in `common.py`
(`accept_photo`, `accept_text`, `run_target_job`, `PendingPhotos`); the
pipeline is in `refurb.py` (`make_target_image`, `list_issues`).

## Providers

`PROVIDER` in `.env` picks one:

| PROVIDER | Module | Routes |
|---|---|---|
| `meta` (default) | `app.py` | `GET/POST /whatsapp` |
| `vonage` | `vonage_bot.py` | `POST /vonage/inbound`, `POST /vonage/status` |

The required `.env` variables are listed in the docstrings at the top of
`app.py` and `vonage_bot.py` (plus `GEMINI_API_KEY` and `PUBLIC_BASE_URL`).
Never commit `.env`.

## Run

```
pip install -r requirements.txt
python app.py
```

## Tests

```
python -m unittest discover -s tests -v
```

Everything is mocked (no network, no Gemini, no rembg).

## Known limitations

- **Pending photos are in memory only.** They are lost on restart, and they
  are not shared between processes: run a single process (one worker), or
  a dealer's reply may reach a process that never saw the photo. Moving them
  to Redis or a database would lift this.
- Downloaded photos are saved under `static/outputs/` and are not cleaned up,
  including ones that expire without a reply.
