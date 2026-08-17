"""
Flask front end for the fake news detector.

    python app.py            http://127.0.0.1:5000
    python app.py --port 8000

If the models have not been trained yet the page still loads and explains what
to run, rather than throwing a 500 at whoever opened it.
"""

from __future__ import annotations

import argparse
import csv
import io
import json

from flask import Flask, Response, jsonify, render_template, request

from src import config
from src.inference import DetectionService


app = Flask(__name__)
app.json.sort_keys = False

SERVICE: DetectionService | None = None
LOAD_ERROR: str | None = None

MAX_ARTICLE_CHARS = 60_000
MAX_BATCH_ROWS = 200


def get_service() -> DetectionService:
    global SERVICE, LOAD_ERROR
    if SERVICE is None:
        try:
            SERVICE = DetectionService()
            LOAD_ERROR = None
        except Exception as exc:
            LOAD_ERROR = str(exc)
            raise
    return SERVICE


# --------------------------------------------------------------- pages ----

@app.route("/")
def index():
    ready, status = True, {}
    try:
        status = get_service().status()
    except Exception as exc:
        ready, status = False, {"ready": False, "error": str(exc)}

    return render_template(
        "index.html",
        ready=ready,
        status=status,
        meta={
            "title": config.PROJECT_TITLE,
            "student": config.STUDENT_NAME,
            "reg": config.STUDENT_REG,
            "partner": config.GROUP_MEMBER,
            "partner_reg": config.GROUP_MEMBER_REG,
            "faculty": config.FACULTY,
            "subject": config.SUBJECT,
            "subject_code": config.SUBJECT_CODE,
            "university": config.UNIVERSITY,
            "department": config.DEPARTMENT,
        },
    )


# ----------------------------------------------------------------- api ----

@app.route("/api/health")
def health():
    try:
        return jsonify(get_service().status())
    except Exception as exc:
        return jsonify({"ready": False, "error": str(exc)}), 503


@app.route("/api/analyze", methods=["POST"])
def analyze():
    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or "").strip()

    if not text:
        return jsonify({"error": "Paste an article first."}), 400
    if len(text) > MAX_ARTICLE_CHARS:
        return jsonify({"error": "Article is too long (60,000 character limit)."}), 413
    if len(text.split()) < 5:
        return jsonify({"error": "Need at least a few words to work with."}), 400

    try:
        service = get_service()
    except Exception as exc:
        return jsonify({"error": f"Models not loaded: {exc}"}), 503

    try:
        return jsonify(service.analyse(text))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/batch", methods=["POST"])
def batch():
    """Accepts either a JSON list of strings or an uploaded CSV."""
    try:
        service = get_service()
    except Exception as exc:
        return jsonify({"error": f"Models not loaded: {exc}"}), 503

    texts: list[str] = []

    upload = request.files.get("file")
    if upload is not None:
        try:
            raw = upload.read().decode("utf-8", errors="replace")
        except Exception:
            return jsonify({"error": "Could not read that file."}), 400

        reader = csv.reader(io.StringIO(raw))
        rows = list(reader)
        if not rows:
            return jsonify({"error": "The CSV is empty."}), 400

        header = [h.strip().lower() for h in rows[0]]
        # Prefer a column actually called text/content/article/title.
        column = next(
            (header.index(c) for c in ("text", "content", "article", "title")
             if c in header),
            None,
        )
        body = rows[1:] if column is not None else rows
        if column is None:
            column = 0

        for row in body:
            if len(row) > column and row[column].strip():
                texts.append(row[column])
    else:
        payload = request.get_json(silent=True) or {}
        texts = [t for t in (payload.get("texts") or []) if str(t).strip()]

    if not texts:
        return jsonify({"error": "No usable rows found."}), 400

    truncated = len(texts) > MAX_BATCH_ROWS
    texts = texts[:MAX_BATCH_ROWS]

    results = service.analyse_many(texts)
    fake = sum(1 for r in results if r["verdict"] == "FAKE")
    real = sum(1 for r in results if r["verdict"] == "REAL")

    return jsonify(
        {
            "results": results,
            "total": len(results),
            "fake": fake,
            "real": real,
            "truncated": truncated,
            "limit": MAX_BATCH_ROWS,
        }
    )


@app.route("/api/batch/export", methods=["POST"])
def batch_export():
    rows = (request.get_json(silent=True) or {}).get("results") or []
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["#", "verdict", "confidence_%", "fake_probability", "preview"])
    for row in rows:
        writer.writerow(
            [
                row.get("index", "") + 1 if isinstance(row.get("index"), int) else "",
                row.get("verdict", ""),
                row.get("confidence", ""),
                row.get("fake_probability", ""),
                row.get("preview", "").replace("\n", " "),
            ]
        )
    return Response(
        buffer.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=batch_results.csv"},
    )


def _serve_artifact(path, label):
    if not path.exists():
        return jsonify({"error": f"{label} not found - run train.py"}), 404
    with open(path, encoding="utf-8") as handle:
        return Response(handle.read(), mimetype="application/json")


@app.route("/api/metrics")
def metrics():
    return _serve_artifact(config.METRICS_FILE, "metrics.json")


@app.route("/api/dataset")
def dataset():
    return _serve_artifact(config.DATASET_STATS_FILE, "dataset_stats.json")


@app.route("/api/gaps")
def gap_analysis():
    return _serve_artifact(config.GAP_FILE, "gap_analysis.json")


@app.route("/api/samples")
def samples():
    """Sample articles for the demo buttons, plus genuinely live headlines
    for the wire ticker.

    `samples` is a wide, topic-diverse pool (28 real + 28 fake, spanning
    several subjects) drawn from a pre-extracted snapshot
    (artifacts/sample_articles.json) rather than the raw dataset CSVs,
    since those are excluded from the deployed bundle (~110MB, not needed
    for inference) and wouldn't exist on a hosted server that only ships
    trained artifacts. The frontend picks randomly from this pool rather
    than always the same one or two entries.

    `live` is a handful of current headlines pulled from a real news feed
    at request time and run through the trained classifier, so the ticker
    shows the model's own verdict on news that didn't exist when it was
    trained - not just a replay of the training set.
    """
    if config.SAMPLE_ARTICLES_FILE.exists():
        with open(config.SAMPLE_ARTICLES_FILE, encoding="utf-8") as handle:
            payload = json.load(handle)
    else:
        # Local dev fallback: pull fresh samples straight from the CSVs if present.
        payload = {"samples": []}
        try:
            import pandas as pd

            picks = []
            for path, verdict in ((config.TRUE_CSV, "REAL"), (config.FAKE_CSV, "FAKE")):
                if not path.exists():
                    continue
                frame = pd.read_csv(path, nrows=400)
                frame = frame[frame["text"].astype(str).str.len().between(900, 3200)]
                for _, row in frame.head(3).iterrows():
                    picks.append(
                        {
                            "label": verdict,
                            "title": str(row["title"])[:120],
                            "text": f"{row['title']} {row['text']}"[:5000],
                        }
                    )
            payload = {"samples": picks}
        except Exception as exc:
            payload = {"samples": [], "error": str(exc)}

    payload["live"] = _live_headlines_with_verdicts()
    return jsonify(payload)


_LIVE_SCORED_CACHE: dict = {"items": [], "scored_at": 0.0}
_LIVE_CACHE_TTL = 600  # seconds - matches src.live_news's own fetch cache
_LIVE_SCORE_LIMIT = 4  # headlines to run through the classifier per request
_LIVE_SCORE_BUDGET = 3.0  # seconds - stop scoring and return what we have.
# Measured on Vercel: get_service() ~2.3s cold, each analyse() call ~1-2.3s
# for a real headline's worth of text (Hobby-tier CPU, not a local dev box).
# Worst case here is ~2.3 + 3.0 + fetch ≈ 5.5s, well inside the 10s hard
# limit on serverless hosts - the first version of this used no budget at
# all and came in at ~27s, which would have timed out for real visitors.


def _live_headlines_with_verdicts() -> list[dict]:
    import sys
    import time

    from src.live_news import fetch_live_headlines

    t0 = time.perf_counter()
    now = time.time()
    if _LIVE_SCORED_CACHE["items"] and now - _LIVE_SCORED_CACHE["scored_at"] < _LIVE_CACHE_TTL:
        print(f"[live] cache hit, {time.perf_counter() - t0:.2f}s", file=sys.stderr)
        return _LIVE_SCORED_CACHE["items"]

    headlines = fetch_live_headlines(limit=_LIVE_SCORE_LIMIT)
    t1 = time.perf_counter()
    print(f"[live] fetch: {t1 - t0:.2f}s, got {len(headlines)} headlines", file=sys.stderr)
    if not headlines:
        return _LIVE_SCORED_CACHE["items"]  # stale-but-scored beats nothing

    try:
        service = get_service()
    except Exception as exc:
        print(f"[live] get_service failed: {exc}", file=sys.stderr)
        return headlines  # no trained models loaded; show headlines unscored
    t2 = time.perf_counter()
    print(f"[live] get_service: {t2 - t1:.2f}s", file=sys.stderr)

    started = time.perf_counter()
    live = []
    for item in headlines:
        if time.perf_counter() - started > _LIVE_SCORE_BUDGET:
            print("[live] scoring budget exceeded, stopping early", file=sys.stderr)
            break  # a slow classifier pass must never make this endpoint time out
        item_t0 = time.perf_counter()
        try:
            result = service.analyse(item["text"], want_trace=False)
            item = {**item, "verdict": result["verdict"], "confidence": result["confidence"]}
        except Exception as exc:
            print(f"[live] analyse failed: {exc}", file=sys.stderr)
        print(f"[live] scored 1 item: {time.perf_counter() - item_t0:.2f}s", file=sys.stderr)
        live.append(item)
    print(f"[live] total scoring: {time.perf_counter() - t2:.2f}s | grand total: {time.perf_counter() - t0:.2f}s", file=sys.stderr)

    if live:
        _LIVE_SCORED_CACHE["items"] = live
        _LIVE_SCORED_CACHE["scored_at"] = now
    return live or _LIVE_SCORED_CACHE["items"]


@app.errorhandler(404)
def not_found(_):
    return jsonify({"error": "Not found"}), 404


def main():
    parser = argparse.ArgumentParser(description="Run the dashboard")
    parser.add_argument("--host", default=config.HOST)
    parser.add_argument("--port", type=int, default=config.PORT)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    print("=" * 66)
    print(" FAKE NEWS DETECTION - WEB DASHBOARD")
    print("=" * 66)
    try:
        status = get_service().status()
        print(f" models   : {', '.join(status['models'])}")
        print(f" accuracy : {status['accuracy']:.4f}")
        print(f" trained  : {status['trained_on']:,} articles")
    except Exception as exc:
        print(f" WARNING: {exc}")
        print(" The page will load but analysis is disabled until you train.")

    print(f"\n Open http://{args.host}:{args.port}\n")
    # threaded=True: a real page load fires several requests in parallel
    # (static assets plus /api/metrics, /api/dataset, /api/gaps, /api/samples)
    # -- Werkzeug's dev server serialises them without this, which reads as a
    # hung request from the browser's side while a slower call is in flight.
    app.run(host=args.host, port=args.port, debug=args.debug,
           use_reloader=False, threaded=True)


if __name__ == "__main__":
    main()
