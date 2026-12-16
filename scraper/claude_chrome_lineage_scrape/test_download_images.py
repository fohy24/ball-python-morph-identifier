#!/usr/bin/env python
"""Test that lineage-scrape listing images download quickly and arrive intact.

Reads the ``image_urls`` column of ``output/processed/listings_clean.csv`` (a JSON
list per listing), samples N image URLs (default 100, seeded random so the test
covers many sellers and upload years), downloads them concurrently from the
CloudFront CDN, then re-opens every saved file with Pillow and fully decodes it.
Prints a timing/throughput report with an estimate for every image in the CSV,
and writes:

    <out-dir>/images/<morphmarket_id>-<img_idx>.<ext>   ext taken from the file's magic bytes
    <out-dir>/manifest.csv                              one row per sampled image
    <out-dir>/summary.json                              the report as JSON

Files are written atomically (``.part`` then rename) and existing ones are
skipped, so a rerun only fetches what is missing (--overwrite re-downloads).
Exits with status 1 if any image failed to download or decode.

Usage (from the repo root):
    .venv\\Scripts\\python.exe scraper\\claude_chrome_lineage_scrape\\test_download_images.py
    .venv\\Scripts\\python.exe scraper\\claude_chrome_lineage_scrape\\test_download_images.py --limit 500 --workers 16
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import threading
import time
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import requests
from PIL import Image
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

HERE = Path(__file__).resolve().parent
DEFAULT_CSV = HERE / "output" / "processed" / "listings_clean.csv"
DEFAULT_OUT = HERE / "output" / "images_test"

# Some uploads are genuine ~100 MP photos, which trip Pillow's decompression-bomb
# *warning* (> 89 MP). Its hard limit (DecompressionBombError, > 179 MP) still applies
# and shows up as a failed decode in the report.
warnings.simplefilter("ignore", Image.DecompressionBombWarning)


def sniff_ext(head: bytes) -> str | None:
    """File extension from magic bytes; None for anything that is not an image
    (e.g. an HTML error page served with HTTP 200), which is then not saved."""
    if head.startswith(b"\xff\xd8\xff"):
        return "jpg"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    if head[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    return None


def load_jobs(csv_path: Path) -> tuple[list[dict], int]:
    """One job per (listing, image position). Returns (jobs, n_listings_with_images)."""
    df = pd.read_csv(csv_path, usecols=["morphmarket_id", "image_urls"], dtype={"morphmarket_id": str})
    jobs: list[dict] = []
    listings = 0
    for mid, raw in zip(df["morphmarket_id"], df["image_urls"]):
        urls = json.loads(raw) if isinstance(raw, str) and raw.strip() else []
        listings += bool(urls)
        jobs.extend({"morphmarket_id": mid, "img_idx": i, "url": u} for i, u in enumerate(urls))
    return jobs, listings


_tls = threading.local()


def _session(retries: int) -> requests.Session:
    """One keep-alive session per worker thread (requests.Session is not thread-safe)."""
    s = getattr(_tls, "session", None)
    if s is None:
        retry = Retry(
            total=retries, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset({"GET"}), respect_retry_after_header=True, raise_on_status=False,
        )
        s = requests.Session()
        s.mount("https://", HTTPAdapter(max_retries=retry, pool_connections=1, pool_maxsize=1))
        s.mount("http://", HTTPAdapter(max_retries=retry, pool_connections=1, pool_maxsize=1))
        _tls.session = s
    return s


def fetch(job: dict, images_dir: Path, timeout: tuple[float, float], retries: int) -> dict:
    row = dict(job, status="", http_status=None, bytes=0, seconds=None, ttfb_seconds=None,
               content_type="", x_cache="", file="", error="")
    t0 = time.perf_counter()
    try:
        with _session(retries).get(job["url"], timeout=timeout, stream=True) as resp:
            row["http_status"] = resp.status_code
            row["ttfb_seconds"] = round(resp.elapsed.total_seconds(), 4)
            row["content_type"] = resp.headers.get("Content-Type", "")
            row["x_cache"] = resp.headers.get("X-Cache", "")
            if resp.status_code != 200:
                row.update(status="http_error", error=f"HTTP {resp.status_code}",
                           seconds=round(time.perf_counter() - t0, 4))
                return row
            data = resp.content
    except requests.RequestException as e:
        row.update(status="request_error", error=f"{type(e).__name__}: {e}"[:300],
                   seconds=round(time.perf_counter() - t0, 4))
        return row
    row["seconds"] = round(time.perf_counter() - t0, 4)
    row["bytes"] = len(data)

    ext = sniff_ext(data[:16])
    if ext is None:
        row.update(status="not_image", error=f"first bytes {data[:16]!r}")
        return row
    out = images_dir / f"{job['morphmarket_id']}-{job['img_idx']}.{ext}"
    tmp = out.with_name(out.name + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, out)
    row.update(status="ok", file=out.name)
    return row


def verify(path: Path) -> dict:
    """Structural check, then a full decode (catches truncated pixel data)."""
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im.load()
            return {"verify_ok": True, "width": im.width, "height": im.height,
                    "pil_format": im.format, "mode": im.mode, "verify_error": ""}
    except Exception as e:  # Pillow raises many exception types for bad files
        return {"verify_ok": False, "width": None, "height": None, "pil_format": "",
                "mode": "", "verify_error": f"{type(e).__name__}: {e}"[:300]}


def pct(values: list[float], q: int) -> float:
    if len(values) < 2:
        return values[0] if values else float("nan")
    return statistics.quantiles(values, n=100, method="inclusive")[q - 1]


def fmt_duration(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} s"
    if seconds < 5400:
        return f"{seconds / 60:.1f} min"
    return f"{seconds / 3600:.1f} h"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="listings_clean.csv with an image_urls JSON column")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--limit", type=int, default=100, help="Images to sample; 0 = every image in the CSV")
    p.add_argument("--workers", type=int, default=8, help="Concurrent download threads")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-shuffle", action="store_true", help="Take the first N images in CSV order instead of a random sample")
    p.add_argument("--timeout", type=float, default=30.0, help="Read timeout per request, seconds (connect timeout is 10 s)")
    p.add_argument("--retries", type=int, default=3, help="Retries on connection errors and HTTP 429/5xx")
    p.add_argument("--overwrite", action="store_true", help="Re-download images that already exist")
    args = p.parse_args()

    all_jobs, n_listings = load_jobs(args.csv)
    if args.limit and args.limit < len(all_jobs):
        jobs = all_jobs[: args.limit] if args.no_shuffle else random.Random(args.seed).sample(all_jobs, args.limit)
    else:
        jobs = list(all_jobs)

    images_dir = args.out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    for stale in images_dir.glob("*.part"):
        stale.unlink()
    existing = {} if args.overwrite else {f.stem: f.name for f in images_dir.iterdir() if f.is_file()}

    print(f"Sampled {len(jobs):,} of {len(all_jobs):,} image URLs ({n_listings:,} listings with images) "
          f"from {args.csv.name}", flush=True)

    results: list[dict] = []
    todo = []
    for job in jobs:
        name = existing.get(f"{job['morphmarket_id']}-{job['img_idx']}")
        if name:
            results.append(dict(job, status="exists", file=name))
        else:
            todo.append(job)
    if existing and len(todo) < len(jobs):
        print(f"Skipping {len(jobs) - len(todo):,} already on disk (use --overwrite to re-download)", flush=True)

    # ---- Phase 1: download -------------------------------------------------------
    timeout = (10.0, args.timeout)
    progress_every = max(1, len(todo) // 10)
    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fetch, job, images_dir, timeout, args.retries) for job in todo]
        for done, fut in enumerate(as_completed(futures), 1):
            results.append(fut.result())
            if done % progress_every == 0 or done == len(todo):
                el = time.perf_counter() - t_start
                print(f"  [{done:>5}/{len(todo)}] {el:6.1f} s elapsed, {done / el:5.1f} images/s", flush=True)
    wall = time.perf_counter() - t_start

    # ---- Phase 2: verify every file on disk with Pillow ---------------------------
    on_disk = [r for r in results if r.get("file")]
    t_verify = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        checks = list(pool.map(lambda r: verify(images_dir / r["file"]), on_disk))
    verify_secs = time.perf_counter() - t_verify
    for r, c in zip(on_disk, checks):
        r.update(c)

    # ---- Report ------------------------------------------------------------------
    fresh = [r for r in results if r["status"] not in ("exists",)]
    ok = [r for r in fresh if r["status"] == "ok"]
    failed = [r for r in fresh if r["status"] != "ok"]
    bad_decode = [r for r in on_disk if not r.get("verify_ok")]
    total_bytes = sum(r["bytes"] for r in ok)
    lat = [r["seconds"] for r in ok]
    ttfb = [r["ttfb_seconds"] for r in ok]

    summary: dict = {
        "csv": str(args.csv), "images_in_csv": len(all_jobs), "listings_with_images": n_listings,
        "sampled": len(jobs), "skipped_existing": len(jobs) - len(todo), "attempted": len(todo),
        "downloaded_ok": len(ok), "download_failed": len(failed),
        "failures_by_status": dict(Counter(r["status"] for r in failed)),
        "workers": args.workers, "wall_seconds": round(wall, 2),
    }
    print()
    print(f"Downloaded {len(ok)}/{len(todo)} OK, {len(failed)} failed, "
          f"{len(jobs) - len(todo)} skipped (already on disk)")
    if not todo:
        print("Nothing new was downloaded, so there are no speed numbers. Pass a different --seed to time "
              "fresh URLs (--overwrite re-fetches the same ones, which CloudFront may now serve from cache).")
    if ok and wall > 0:
        rate = len(ok) / wall
        mb = total_bytes / 1e6
        per_conn = statistics.median(r["bytes"] / r["seconds"] / 1e6 for r in ok if r["seconds"])
        est_secs = len(all_jobs) / rate
        est_gb = total_bytes / len(ok) * len(all_jobs) / 1e9
        summary.update({
            "images_per_second": round(rate, 2), "mb_per_second": round(mb / wall, 2),
            "total_mb": round(mb, 2), "mean_kb_per_image": round(total_bytes / len(ok) / 1e3, 1),
            "latency_s": {"median": round(statistics.median(lat), 3), "p90": round(pct(lat, 90), 3),
                          "p99": round(pct(lat, 99), 3), "max": round(max(lat), 3)},
            "ttfb_median_s": round(statistics.median(ttfb), 3),
            "per_connection_mb_per_second_median": round(per_conn, 2),
            "estimate_all_images_seconds": round(est_secs), "estimate_all_images_gb": round(est_gb, 2),
            "cloudfront_x_cache": dict(Counter(r["x_cache"] or "(none)" for r in ok)),
        })
        print(f"Wall time {wall:.1f} s with {args.workers} workers -> {rate:.1f} images/s, "
              f"{mb / wall:.1f} MB/s ({mb:.1f} MB total, mean {total_bytes / len(ok) / 1e3:.0f} KB/image)")
        print(f"Per-image time: median {statistics.median(lat):.2f} s, p90 {pct(lat, 90):.2f} s, "
              f"p99 {pct(lat, 99):.2f} s, max {max(lat):.2f} s (time to first byte: median "
              f"{statistics.median(ttfb):.2f} s)")
        print(f"Per-connection speed: median {per_conn:.1f} MB/s while {args.workers} downloads ran at once")
        print(f"CloudFront cache: " + ", ".join(f"{k} {v}" for k, v in summary["cloudfront_x_cache"].items()))
        print(f"Estimate for all {len(all_jobs):,} images in the CSV at this rate: "
              f"{fmt_duration(est_secs)}, ~{est_gb:.1f} GB")

    if on_disk:
        good = [r for r in on_disk if r.get("verify_ok")]
        fmts = Counter(r["pil_format"] for r in good)
        # MPO = multi-frame JPEG written by phone cameras; frame 0 is an ordinary JPEG.
        url_vs_real = sum(
            1 for r in good
            if {"jpg": "JPEG", "jpeg": "JPEG", "png": "PNG", "webp": "WEBP", "gif": "GIF"}.get(
                urlparse(r["url"]).path.rsplit(".", 1)[-1].lower()) != {"MPO": "JPEG"}.get(r["pil_format"], r["pil_format"])
        )
        summary.update({
            "decoded_ok": len(good), "decode_failed": len(bad_decode), "verify_seconds": round(verify_secs, 2),
            "formats": dict(fmts), "url_extension_mismatches": url_vs_real,
        })
        print(f"Pillow full decode: {len(good)}/{len(on_disk)} files OK in {verify_secs:.1f} s; formats "
              + ", ".join(f"{k} {v}" for k, v in fmts.most_common()))
        if good:
            ws = [r["width"] for r in good]
            hs = [r["height"] for r in good]
            px = sorted(good, key=lambda r: r["width"] * r["height"])
            lo, mid, hi = px[0], px[len(px) // 2], px[-1]
            summary["dimensions"] = {"min": f"{lo['width']}x{lo['height']}", "median": f"{mid['width']}x{mid['height']}",
                                     "max": f"{hi['width']}x{hi['height']}",
                                     "median_width": statistics.median(ws), "median_height": statistics.median(hs)}
            print(f"Dimensions (by pixel count): min {lo['width']}x{lo['height']}, median "
                  f"{mid['width']}x{mid['height']}, max {hi['width']}x{hi['height']}")
            if url_vs_real:
                print(f"Note: {url_vs_real} file(s) are a different format than their URL extension says")

    for r in failed[:10]:
        print(f"  FAILED {r['morphmarket_id']}-{r['img_idx']} [{r['status']}] {r['error']}  {r['url']}")
    for r in bad_decode[:10]:
        print(f"  BAD IMAGE {r['file']}: {r['verify_error']}")

    cols = ["morphmarket_id", "img_idx", "url", "status", "http_status", "bytes", "seconds", "ttfb_seconds",
            "content_type", "x_cache", "file", "error", "verify_ok", "width", "height", "pil_format", "mode",
            "verify_error"]
    pd.DataFrame(results).reindex(columns=cols).sort_values(["morphmarket_id", "img_idx"]).to_csv(
        args.out_dir / "manifest.csv", index=False)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nImages:   {images_dir}\nManifest: {args.out_dir / 'manifest.csv'}\nSummary:  {args.out_dir / 'summary.json'}")
    return 1 if failed or bad_decode else 0


if __name__ == "__main__":
    sys.exit(main())
