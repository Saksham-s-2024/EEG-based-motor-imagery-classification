"""Record the live /stream output for the hold-out subjects so the dashboard can run as a static site.

    python -m src.export_demo            # writes dashboard/demo/S026.json ... S030.json

Threshold-dependent fields (evidence, command, cursor, stats) are dropped: dashboard/replay.js
recomputes them, so the threshold slider still works. The final stats are kept to test that port.
"""
import asyncio
import json
import os

from config.config import BASE_DIR, DEMO_HOLDOUT_SUBJECTS
from src.api import stream

OUT_DIR = os.path.join(BASE_DIR, "dashboard", "demo")
KEEP = ("t", "cue", "window_label", "sqi", "artifact", "p_right")
THRESHOLD = 0.62


async def record(subject: int) -> dict:
    response = await stream(subject, speed=8.0, threshold=THRESHOLD, smoothing=0.35, explain_every=4, start_s=0.0)
    out = {"subject": subject, "threshold": THRESHOLD, "events": []}
    async for chunk in response.body_iterator:
        evt = json.loads(chunk.removeprefix("data: "))
        if evt.get("done"):
            out["expected_stats"] = evt["stats"]
            break
        out["duration"] = evt["duration"]
        row = {k: evt[k] for k in KEEP}
        row["traces"] = {c: [round(v, 1) for v in vals] for c, vals in evt["traces"].items()}
        if "xai" in evt:
            row["xai"] = {k: evt["xai"][k] for k in ("explanation", "region_relevance", "channel_relevance")}
        out["events"].append(row)
    return out


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    for s in DEMO_HOLDOUT_SUBJECTS:
        rec = asyncio.run(record(s))
        path = os.path.join(OUT_DIR, f"S{s:03d}.json")
        with open(path, "w") as f:
            json.dump(rec, f, separators=(",", ":"))
        print(f"{path}: {len(rec['events'])} windows, {os.path.getsize(path) / 1e6:.1f} MB, {rec['expected_stats']}",
              flush=True)
