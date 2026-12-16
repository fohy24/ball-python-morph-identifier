#!/usr/bin/env python
"""Merge Chrome-exported lineage batch files into the scrape deliverables.

Reads <batches>/*.jsonl -- listings and failures files downloaded by the browser extractor
(browser_extractor_template.js). Re-exports may overlap earlier batches, so rows are
deduplicated on morphmarket_id (the latest scrape wins). Writes into <out-dir>:

  lineage_listings.jsonl   one record per listing, in scrape order
  scrape_failures.jsonl    failures whose listing was never scraped successfully
  scrape_state.json        resumable-state mirror: browser counters + visited ids + failed urls

Usage (from the repo root):
  .venv/Scripts/python.exe -I scraper/claude_chrome_lineage_scrape/merge_batches.py \
      --batches scraper/claude_chrome_lineage_scrape/output/batches \
      --out-dir scraper/claude_chrome_lineage_scrape/output \
      --browser-state '{"run": "main", "index_state": "for_sale", "last_index_page": 5,
                        "next_index_page": 5, "clutches_completed": 50, "singleton_seeds": 40}'

--browser-state takes the counters from `await mmLineage.status()` in the scraping tab; they only
exist in the browser's IndexedDB, so they cannot be derived from the files.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

STATE_KEYS = ("run", "index_state", "last_index_page", "next_index_page",
              "clutches_completed", "singleton_seeds", "stopped_reason", "index_exhausted")


def read_jsonl(fp: Path) -> list[dict]:
    with fp.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(fp: Path, rows: list[dict]) -> None:
    with fp.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--batches", required=True, type=Path, help="Folder of downloaded *.jsonl batch files")
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--browser-state", default="{}", help="JSON object with counters from mmLineage.status()")
    a = p.parse_args()

    files = sorted(a.batches.glob("*.jsonl"))
    if not files:
        raise SystemExit(f"no .jsonl files in {a.batches}")

    records: dict[str, dict] = {}
    failures: dict[str, dict] = {}
    raw_listing_rows = 0
    for fp in files:
        rows = read_jsonl(fp)
        is_failures = "failure" in fp.name.lower()
        for r in rows:
            rid = str(r["morphmarket_id"])
            if is_failures:
                failures[rid] = r
                continue
            raw_listing_rows += 1
            prev = records.get(rid)
            if prev is None or r.get("scraped_at_utc", "") >= prev.get("scraped_at_utc", ""):
                records[rid] = r

    listing_rows = sorted(records.values(), key=lambda r: r.get("scraped_at_utc", ""))  # stable: ties keep file order
    failure_rows = sorted((f for fid, f in failures.items() if fid not in records), key=lambda f: f.get("at_utc", ""))

    browser = json.loads(a.browser_state)
    state = {k: browser.get(k) for k in STATE_KEYS}
    state.update({
        "visited_ids": sorted(set(records) | {str(f["morphmarket_id"]) for f in failure_rows}, key=int),
        "failed_urls": [f["url"] for f in failure_rows],
        "record_count": len(listing_rows),
        "failure_count": len(failure_rows),
        "source_files": [fp.name for fp in files],
        "written_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    })

    a.out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(a.out_dir / "lineage_listings.jsonl", listing_rows)
    write_jsonl(a.out_dir / "scrape_failures.jsonl", failure_rows)
    (a.out_dir / "scrape_state.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")

    print(f"files: {len(files)}  listing rows read: {raw_listing_rows}  unique listings: {len(listing_rows)}  "
          f"duplicates dropped: {raw_listing_rows - len(listing_rows)}  failures kept: {len(failure_rows)}")
    print(f"wrote {a.out_dir / 'lineage_listings.jsonl'}, scrape_failures.jsonl, scrape_state.json")


if __name__ == "__main__":
    main()
