# SmartLane — Browser capture mode (zero-install testers)

This adds a second way to feed the two road-end cameras into SmartLane,
alongside the existing USB/RTSP vision worker:

**`VISION_CAPTURE_MODE=browser`** — testers open `/capture` in any browser
(laptop or phone, no install), grant camera access, pick North or South, and
the page pushes JPEG snapshots to the hosted backend. YOLO detection runs
in-process in the backend instead of in a separate `vision_worker.py`
process. The dashboard, Live Control, and signal logic are all unchanged —
they keep reading from the same `DecisionModule`/`SignalController` and the
same `/api/v1/vision/inference/status` endpoint as before.

## What changed

| File | Change |
|---|---|
| `backend/app/vision/browser_capture.py` | **New.** Resident YOLO detector + per-camera tracker fed by uploaded frames. |
| `backend/app/services/browser_vision_adapter.py` | **New.** Makes the runner above a drop-in replacement for `VisionWorkerClient`. |
| `backend/app/routers/capture.py` | **New.** Serves `/capture` and `POST /api/v1/capture/frame`. |
| `frontend/public/capture.html` | **New.** The zero-install camera page (getUserMedia + periodic upload). |
| `backend/app/routers/vision.py` | `get_vision_worker_client()` now returns the adapter above when `VISION_CAPTURE_MODE=browser`. |
| `backend/app/main.py` | Starts the browser capture runner at startup; skips the worker-polling detection-event consumer in browser mode; registers the new router. |
| `env_template.txt` | Documents the new `VISION_CAPTURE_MODE` variable. |

## How to use it

1. Deploy the backend (+ Postgres) online as usual — see the hosting
   options discussed in chat (e.g. Oracle Cloud Always Free, or Render +
   Neon/Supabase for a lighter setup).
2. In the server's `.env`, set:
   ```
   VISION_CAPTURE_MODE=browser
   ```
   You still need `VISION_MODEL_PATH` pointed at a real weights file — the
   backend loads the YOLO model itself now, at startup.
3. You do **not** need to run `start_vision.bat` / the standalone worker in
   this mode — the backend handles detection in-process.
4. As an Administrator, open **Live Control → Settings** and assign any two
   existing camera rows to the North and South road ends, same as before.
   The `source` field value is cosmetic in this mode (no OpenCV device is
   ever opened) — only the North/South assignment matters.
5. Each tester opens `https://<your-host>/capture` in their own browser,
   signs in, picks North or South, clicks **Start sending camera**, and
   grants camera permission. Camera status on Live Control flips to ONLINE
   within a few seconds of the first frame arriving.

## Known trade-offs (scope cut, flagged on purpose)

- **Recent/unique detection history (Reports page, "Recent unique
  detections" tables) stays empty in this mode.** Those are populated by
  the pull/ack pipeline that talks to the standalone worker
  (`DetectionEventConsumer`), which this mode intentionally skips since
  frames are processed synchronously instead of queued. The *live* Go/Wait
  signal and the Live Control detection boxes work fully — only the
  persisted history table does not. Say if you want that wired up too; it
  would mean teaching the capture route to also write directly into
  `detection_events` using the Re-ID/track-event logic the real worker uses.
- A camera only shows ONLINE once its first frame has actually arrived —
  before any tester opens `/capture`, Live Control will show OFFLINE/FAULT
  for that end, which is expected.
- This has **not been run against a live Postgres/YOLO environment** — I
  don't have Python/Postgres/a camera available here to execute it. Read
  through `browser_capture.py` and `capture.py` once before your first test
  session, and watch the backend logs on first boot (YOLO model loading can
  take a few seconds and will error loudly if `VISION_MODEL_PATH` is wrong).
