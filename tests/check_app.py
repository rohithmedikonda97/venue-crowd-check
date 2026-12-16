"""Run all the checks for the report: python tests/check_app.py

The files go through /api/count, which uses the same code as the web page.
The results are printed and saved in tests/results.json.
"""
import io
import json
import platform
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from app import app, model  # noqa: E402
from crowd_model import open_photo  # noqa: E402

PARITY = ROOT / "samples" / "parity"
UNSEEN = ROOT / "samples" / "unseen"
RUNS = 15
client = app.test_client()
results, problems = {}, []


def send(data, name="photo.jpg", path="/api/count", **form):
    if data is not None:
        form["photo"] = (io.BytesIO(data), name)
    return client.post(path, data=form, content_type="multipart/form-data")


def check(good, text):
    if not good:
        problems.append(text)
    return "ok" if good else "PROBLEM"


def parity():
    print("\n1. PARITY: the notebook and the app must give the same numbers")
    rows = []
    for saved in json.loads((PARITY / "notebook_answers.json").read_text(encoding="utf-8")):
        path = PARITY / saved["file"]
        if not path.is_file():
            check(False, f"{saved['file']} is missing from samples/parity")
            continue
        reply = send(path.read_bytes(), path.name).get_json()
        zones = float(np.abs(np.array(reply["zones"]) - np.array(saved["zones"])).max())
        row = {"file": saved["file"], "people_in_labels": saved["people_in_labels"], "notebook": saved["count"],
               "app": reply["count"], "difference": abs(reply["count"] - saved["count"]), "largest_zone_difference": zones}
        rows.append(row)
        state = check(max(row["difference"], zones) < 0.005, f"parity of {row['file']}")
        print(f"  {row['file']:<14} labels {row['people_in_labels']:>4} | notebook {row['notebook']:.4f} | "
              f"app {row['app']:.4f} | difference {row['difference']:.6f} | {state}")
    check(len(rows) >= 3, "fewer than three parity photos")
    results["parity"] = rows


def unseen():
    print("\n2. UNSEEN PHOTOS: not from ShanghaiTech")
    rows = []
    for path in sorted(p for p in UNSEEN.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}):
        number = re.search(r"_(\d+)$", path.stem)  # station_34.jpg means I counted 34 people
        reply = send(path.read_bytes(), path.name)
        answer = reply.get_json()
        if reply.status_code != 200:
            check(False, f"{path.name}: {answer['error']}")
            continue
        mine = int(number.group(1)) if number else None
        row = {"file": path.name, "counted_by_hand": mine, "app": answer["count"], "low": answer["low"],
               "high": answer["high"], "zones": answer["zones"]}
        rows.append(row)
        print(f"  {row['file']:<26} app {row['app']:7.1f} | range {row['low']} to {row['high']} | "
              f"by hand: {'not counted' if mine is None else mine}")
    print(f"  {len(rows)} photos")
    check(len(rows) >= 3, "put at least three of your own photos in samples/unseen")
    results["unseen"] = rows


def picture(width=320, height=240, kind="JPEG"):
    buffer = io.BytesIO()
    pixels = np.random.default_rng(1).integers(0, 255, (height, width, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(buffer, kind)
    return buffer.getvalue()


def invalid():
    print("\n3. WRONG INPUTS: a message, not a crash")
    photo = picture()
    cases = [
        ("No file chosen", 400, dict(data=None)),
        ("A text file", 400, dict(data=b"This is not a photo", name="notes.txt")),
        ("A text file renamed to .jpg", 400, dict(data=b"This is not a photo", name="notes.jpg")),
        ("An empty .jpg file", 400, dict(data=b"")),
        ("Half of a photo", 400, dict(data=photo[:len(photo) // 2])),
        ("A photo of 40 x 40 pixels", 400, dict(data=picture(40, 40))),
        ("A limit that is not a number", 400, dict(data=photo, limit="many")),
        ("A file over 15 MB", 413, dict(data=b"0" * (16 * 1024 * 1024))),
    ]
    rows = []
    for title, expected, request in cases:
        reply = send(**request)
        page = send(**request, path="/count")
        message = (reply.get_json() or {}).get("error", "")
        alive = client.get("/health").status_code == 200
        good = reply.status_code == page.status_code == expected and bool(message) and message in page.text and alive
        rows.append({"input": title, "status": reply.status_code, "message": message, "app_still_running": alive})
        print(f"  {title:<30} {reply.status_code} | {message} | {check(good, title)}")
    for kind in ("PNG", "WEBP"):
        check(send(picture(kind=kind), f"photo.{kind.lower()}").status_code == 200, f"a normal {kind} should work")
    results["invalid"] = rows


def timing():
    print(f"\n4. TIME for one photo on this CPU ({RUNS} runs)")
    photos = sorted(PARITY.glob("*.jpg"))
    if not photos:
        return check(False, "no parity photo for the timing")
    data = photos[0].read_bytes()
    photo = open_photo(data)
    model.count(photo)  # the first run is slower, so it does not count

    def measure(job):
        times = []
        for _ in range(RUNS):
            start = time.perf_counter()
            job()
            times.append(time.perf_counter() - start)
        return {"median_s": statistics.median(times), "slowest_s": max(times)}

    results["timing"] = {
        "cpu": platform.processor() or platform.machine(), "system": platform.platform(),
        "python": platform.python_version(), "runs": RUNS, "photo_size": photo.size,
        "model": measure(lambda: model.count(photo)), "whole_page": measure(lambda: send(data, path="/count")),
    }
    for name in ("model", "whole_page"):
        value = results["timing"][name]
        print(f"  {name:<11} median {value['median_s']:.2f} s | slowest {value['slowest_s']:.2f} s")


for job in (parity, unseen, invalid, timing):
    job()
results["problems"] = problems
(ROOT / "tests" / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
print("\nALL CHECKS PASSED" if not problems else "\nFIX THESE:\n- " + "\n- ".join(problems))
sys.exit(bool(problems))
