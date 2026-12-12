"""Web app: the dashboard plus a live rate predictor.

    python src/serve.py                   # http://127.0.0.1:8000
    python src/serve.py --port 8765 --no-browser
    PORT=10000 python src/serve.py --host 0.0.0.0        # how Render runs it

The model is loaded from models/model.json.gz. If that file is missing but the CSV
files are present, it is trained and saved first.

This is the standard library's threading HTTP server: no framework, no build step, and
enough for one reviewer at a time. It is not meant to carry production traffic.
"""
import argparse
import json
import logging
import os
import signal
import sys
import threading
import time
import webbrowser
from collections import deque
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

import numpy as np
import pandas as pd

import bundle
from breakdown import explain
from data import DATA_DIR
from features import EQUIPMENT

ROOT = SRC.parent
FRONTEND = ROOT / "frontend"
MAX_BODY_BYTES = 10_000
RATE_LIMIT = (60, 60.0)  # at most 60 predictions per minute per address
log = logging.getLogger("freight")

# Files a visitor may download, mapped to their place in the repository.
DOWNLOADS = {
    "report.pdf": (ROOT / "reports" / "Freight Rate Prediction Report.pdf", "application/pdf"),
    "validation_predictions.csv": (ROOT / "outputs" / "validation_predictions.csv", "text/csv"),
    "december_chart.png": (ROOT / "outputs" / "candidate_december.png", "image/png"),
}
DOWNLOAD_LABELS = {"report.pdf": "Full report (PDF)",
                   "validation_predictions.csv": "12,000 predictions (CSV)",
                   "december_chart.png": "December chart (PNG)"}


def load_model() -> dict:
    """Saved model if there is one, otherwise train from the CSV files and save it."""
    if bundle.ARTIFACT.exists():
        loaded = bundle.read()
        log.info("loaded model trained %s on %s loads",
                 loaded["trained_at"], f"{loaded['trained_on']['rows']:,}")
        return loaded
    if not (DATA_DIR / "train_test.csv").exists():
        raise SystemExit(
            f"No model at {bundle.ARTIFACT.relative_to(ROOT)} and no data to train one.\n"
            "Put train_test.csv and validation.csv in data/, then run: python src/export_model.py")
    log.info("no saved model; training one now (about a minute)")
    bundle.save(bundle.build())
    return bundle.read()


# --------------------------------------------------------------------------- predicting

def estimate_miles(a: dict, b: dict) -> float:
    """Great-circle distance with the typical road factor seen in the data."""
    lat1, lat2 = np.radians(a["lat"]), np.radians(b["lat"])
    dlon = np.radians(b["lon"] - a["lon"])
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return float(max(70.0, 1.18 * 3958.8 * 2 * np.arcsin(np.sqrt(h))))


def number(payload: dict, key: str, low: float, high: float):
    """An optional numeric field. Returns None when it is left blank."""
    value = payload.get(key)
    if value in (None, ""):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{key.replace('_', ' ')} must be a number")
    if not np.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{key.replace('_', ' ')} must be between {low:g} and {high:g}")
    return value


def predict(model: dict, payload: dict) -> dict:
    """Price one load and describe every step taken to get there."""
    pickup, delivery = payload.get("pickup"), payload.get("delivery")
    coords = model["coords"]
    if pickup not in coords or delivery not in coords:
        raise ValueError("choose a pickup and delivery city from the list")
    if pickup == delivery:
        raise ValueError("pickup and delivery must be different cities")
    equipment = payload.get("equipment")
    if equipment not in EQUIPMENT:
        raise ValueError("unknown equipment type")
    date = pd.to_datetime(payload.get("date"), errors="coerce")
    if pd.isna(date) or date.year != 2025:
        raise ValueError("date must be in 2025, the period the data covers")

    steps = []
    distance = number(payload, "distance", 50, 4000)
    if distance is None:
        known = model["lanes"].get((pickup, delivery))
        distance = float(known) if known else estimate_miles(coords[pickup], coords[delivery])
        steps.append(f"Distance not given: used {distance:,.0f} miles "
                     + ("(median for this lane)." if known else "(estimated from coordinates)."))
    weight = number(payload, "weight", -60000, 60000)
    if weight is None:
        steps.append("Weight missing: filled with the median for this equipment type.")
    elif weight < 0:
        steps.append("Negative weight: treated as a sign error and made positive.")

    override = number(payload, "market_index", 0.5, 2.0)
    if override is not None:
        day_market = override
        steps.append(f"Market index set by you: {override:.3f}.")
    else:
        day_market = float(model["market"].get(date, np.nan))
        if np.isnan(day_market):
            raise ValueError("no market index for that date; enter one")
        steps.append(f"Market index: {day_market:.3f}, the median of loads dated {date:%d %b}.")

    unseen = [c for c in (pickup, delivery) if c not in model["known_cities"]]
    if unseen:
        steps.append(f"{' and '.join(unseen)} not in the training data: only map position is used.")

    row = pd.DataFrame([{
        "date": date, "pickup": pickup, "delivery": delivery, "distance": distance,
        "equipment": equipment, "weight": np.nan if weight is None else weight,
        "market_index": day_market,
        "pickup_lat": coords[pickup]["lat"], "pickup_lon": coords[pickup]["lon"],
        "delivery_lat": coords[delivery]["lat"], "delivery_lon": coords[delivery]["lon"],
    }])
    clean = model["cleaner"].transform(row, pd.Series({date: day_market}))
    result = explain(model["model"], clean, model["reference"])
    result.update(distance=distance, steps=steps)
    return result


# --------------------------------------------------------------------------- serving

class RateLimiter:
    """A small fixed-window limiter, so a public deployment cannot be hammered."""

    def __init__(self, limit: int, window: float):
        self.limit, self.window = limit, window
        self.seen: dict[str, deque] = {}
        self.lock = threading.Lock()

    def allow(self, who: str) -> bool:
        now = time.monotonic()
        with self.lock:
            if len(self.seen) > 10_000:  # forget everything rather than grow without bound
                self.seen.clear()
            hits = self.seen.setdefault(who, deque())
            while hits and now - hits[0] > self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                return False
            hits.append(now)
            return True


class Handler(SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "freight-rate"
    sys_version = ""

    def __init__(self, *args, model, limiter, **kwargs):
        self.model, self.limiter = model, limiter
        super().__init__(*args, directory=str(FRONTEND), **kwargs)

    def log_message(self, fmt, *args):
        log.info("%s %s", self.address_string(), fmt % args)

    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        super().end_headers()

    def send_body(self, status: int, body: bytes, content_type: str):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def reply(self, status: int, payload: dict):
        self.send_body(status, json.dumps(payload).encode(), "application/json")

    def serve_download(self, name: str):
        entry = DOWNLOADS.get(name)
        if entry is None or not entry[0].is_file():
            return self.reply(HTTPStatus.NOT_FOUND, {"error": "not found"})
        path, content_type = entry
        self.send_body(HTTPStatus.OK, path.read_bytes(), content_type)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/healthz":
            return self.reply(HTTPStatus.OK, {"status": "ok"})
        if path == "/api/options":
            return self.reply(HTTPStatus.OK, {
                "cities": sorted(self.model["coords"]),
                "new_cities": sorted(set(self.model["coords"]) - set(self.model["known_cities"])),
                "equipment": EQUIPMENT,
                "trained_at": self.model["trained_at"],
                "files": [{"name": DOWNLOAD_LABELS[n], "href": f"/files/{n}"}
                          for n, (p, _) in DOWNLOADS.items() if p.is_file()],
            })
        if path.startswith("/files/"):
            return self.serve_download(path[len("/files/"):])
        return super().do_GET()

    do_HEAD = do_GET

    def do_POST(self):
        if self.path.split("?", 1)[0] != "/api/predict":
            return self.reply(HTTPStatus.NOT_FOUND, {"error": "not found"})
        if not self.limiter.allow(self.client_address[0]):
            return self.reply(HTTPStatus.TOO_MANY_REQUESTS, {"error": "too many requests; wait a moment"})
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= MAX_BODY_BYTES:
                raise ValueError("invalid request size")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("invalid request")
            self.reply(HTTPStatus.OK, predict(self.model, payload))
        except (ValueError, TypeError, KeyError) as error:
            self.reply(HTTPStatus.BAD_REQUEST, {"error": str(error)})
        except Exception:  # never leak a traceback to a visitor
            log.exception("prediction failed")
            self.reply(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "something went wrong"})


def main() -> None:
    parser = argparse.ArgumentParser(description="Dashboard and live rate predictor.")
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"),
                        help="0.0.0.0 to accept outside connections (set by the Dockerfile)")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")

    handler = partial(Handler, model=load_model(), limiter=RateLimiter(*RATE_LIMIT))
    server = ThreadingHTTPServer((args.host, args.port), handler)
    server.daemon_threads = True
    shown = "127.0.0.1" if args.host in ("0.0.0.0", "") else args.host
    log.info("ready at http://%s:%d  (Ctrl+C to stop)", shown, args.port)
    if not args.no_browser and args.host == "127.0.0.1":
        threading.Timer(0.5, webbrowser.open, [f"http://{shown}:{args.port}"]).start()

    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown).start())
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        log.info("stopped")


if __name__ == "__main__":
    main()
