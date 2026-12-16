"""Validate and post-process MorphMarket lineage JSONL scraped via Claude in Chrome.

Checks every record against `schema.json`, catches trait/sibling leakage,
builds canonical `clutch_id` groups via Union-Find connected components,
splits visual vs. recessive het traits using `wrangle_labels.py`, tags passive
RGI/shed-test mentions, and cross-checks overlap against `data/top37_clean_df.csv`
and `data/top37_clean_splits.csv` to prevent train/test leakage and avoid
re-downloading images already present in `samfhy/morphmarket-512`.

Usage:
    python scraper/claude_chrome_lineage_scrape/validate_and_postprocess.py \
        --input scraper/claude_chrome_lineage_scrape/output/lineage_listings.jsonl \
        --out-dir scraper/claude_chrome_lineage_scrape/output/processed
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from wrangle_labels import is_recessive_het

VALID_STATES = frozenset({"available", "sold", "expired", "on_hold", "unknown"})
VALID_SIB_STATES = frozenset({"available", "sold", "expired", "on_hold", "not_for_sale", "unknown"})
VALID_SEX = frozenset({"male", "female", "mixed", "unknown"})
VALID_DISCOVERY = frozenset({"index", "sibling_bfs", "recon"})
ID_RE = re.compile(r"^[0-9]+$")
URL_ID_RE = re.compile(r"/c/reptiles/pythons/ball-pythons/(\d+)")
HTTP_RE = re.compile(r"^https?://", re.IGNORECASE)

RGI_PATTERNS = [
    re.compile(r"\bRGI\b", re.IGNORECASE),
    re.compile(r"\bRare\s+Genetics\b", re.IGNORECASE),
    re.compile(r"\bPhenome\b", re.IGNORECASE),
    re.compile(r"@shedtesting\b", re.IGNORECASE),
    re.compile(r"\bshed[\s-]*test(?:ed|ing|s)?\b", re.IGNORECASE),
    re.compile(r"\bDNA[\s-]*test(?:ed|ing|s)?\b", re.IGNORECASE),
    re.compile(r"\bgenetic(?:ally)?[\s-]*test(?:ed|ing)\b", re.IGNORECASE),
    re.compile(r"\blab[\s-]*test(?:ed|ing)\b", re.IGNORECASE),
]

RGI_NEGATIVE_RE = re.compile(
    r"\b(?:without\s+(?:genetic|dna|shed)\s+test(?:ing|s)?|"
    r"not\s+(?:yet\s+)?(?:shed|dna|genetic(?:ally)?|rgi)[\s-]*tested|"
    r"untested|no\s+(?:shed|dna|genetic|rgi)\s+test)\b",
    re.IGNORECASE,
)
RGI_PENDING_RE = re.compile(
    r"\b(?:pending\s+(?:shed|dna|genetic|rgi)?\s*test|"
    r"(?:shed|dna|genetic|rgi)[\s-]*test(?:s|ing)?\b.{0,35}\b(?:pending|in\s+process|in\s+progress|submitted|sent\s+(?:in|off|out))|"
    r"awaiting\s+(?:shed|dna|genetic|rgi)?\s*(?:test|results)|"
    r"sent\s+(?:shed|in|off|out)\s+for\s+(?:shed|dna|genetic|rgi)?\s*test)\b",
    re.IGNORECASE,
)
RGI_PARENT_TESTED_RE = re.compile(
    r"\b(?:sire|dam|mom|dad|father|mother|parents?)\b.{0,20}\b(?:was|were|is|are|has\s+been)\s+"
    r"(?:shed|dna|genetic(?:ally)?|rgi)[\s-]*tested\b",
    re.IGNORECASE,
)
RGI_SELF_RESULT_RE = re.compile(
    r"\b(?:results?\s*:|confirmed\s+(?:het|pos|positive|neg|negative|via|with|by)|"
    r"tested\s+(?:positive|negative|pos|neg|het|hom|for)|"
    r"(?:he|she|this\s+(?:snake|animal|baby|boy|girl|male|female))\s+(?:was|is|has\s+been)\s+(?:shed|dna|genetic(?:ally)?|rgi)[\s-]*tested|"
    r"shed\s+tested\s+(?:with|via|by|through|at)\s+(?:rgi|rare\s+genetics|phenome|charlie))\b",
    re.IGNORECASE,
)
DESC_PARENT_PHOTO_RE = re.compile(
    r"\b(?:(?:pic|picture|photo|image)s?\s+of\s+(?:the\s+)?(?:sire|dam|mom|dad|parents?)|"
    r"(?:sire|dam|mom|dad|parents?)\s+(?:pic|picture|photo|image|in\s+(?:the\s+)?last)|"
    r"last\s+(?:pic|picture|photo|image)s?\s+(?:is|are|shows?)\s+(?:the\s+)?(?:sire|dam|mom|dad|parents?))\b",
    re.IGNORECASE,
)
DESC_TEST_PHOTO_RE = re.compile(
    r"(?:shed|rgi|dna|genetic)\s*(?:test|panel|result)s?.{0,35}(?:pic|picture|photo|image|screenshot|attached|shown|included)|"
    r"(?:pic|picture|photo|image|screenshot).{0,25}(?:rgi|shed\s*test|genetic\s*test|test\s*result)",
    re.IGNORECASE,
)

REQUIRED_KEYS = frozenset({
    "schema_version", "scraped_at_utc", "morphmarket_id", "url",
    "listing_state", "seller", "clutch_id_native", "clutch_url",
    "title", "own_traits_raw", "sex", "birth", "origin", "price_usd",
    "image_urls", "siblings", "parents", "description_text",
    "genetic_test_signals", "scrape_meta",
})


def load_jsonl_inputs(input_path: Path) -> list[tuple[str, int, dict[str, Any]]]:
    files = sorted(input_path.glob("*.jsonl")) if input_path.is_dir() else [input_path]
    records: list[tuple[str, int, dict[str, Any]]] = []
    for fp in files:
        if "failure" in fp.name.lower():
            continue
        with fp.open(encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                records.append((fp.name, lineno, json.loads(line)))
    return records


def validate_record(rec: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Return (hard_errors, soft_warnings) for one listing record."""
    errors: list[str] = []
    warnings: list[str] = []

    missing = REQUIRED_KEYS - set(rec.keys())
    if missing:
        errors.append(f"missing_keys:{sorted(missing)}")
    extra = set(rec.keys()) - REQUIRED_KEYS
    if extra:
        warnings.append(f"extra_keys:{sorted(extra)}")

    if rec.get("schema_version") != "1.0":
        errors.append(f"bad_schema_version:{rec.get('schema_version')}")

    mm_id = rec.get("morphmarket_id")
    if not isinstance(mm_id, str) or not ID_RE.match(mm_id):
        errors.append(f"bad_morphmarket_id:{mm_id}")

    url = rec.get("url")
    if not isinstance(url, str) or not URL_ID_RE.search(url):
        errors.append(f"bad_url:{url}")
    elif isinstance(mm_id, str) and URL_ID_RE.search(url).group(1) != mm_id:
        errors.append(f"url_id_mismatch:{mm_id}_vs_{url}")

    if rec.get("listing_state") not in VALID_STATES:
        errors.append(f"bad_listing_state:{rec.get('listing_state')}")
    if rec.get("sex") not in VALID_SEX:
        errors.append(f"bad_sex:{rec.get('sex')}")

    if not isinstance(rec.get("seller"), dict):
        errors.append("seller_not_dict")
    else:
        if not rec["seller"].get("handle") and not rec["seller"].get("name"):
            warnings.append("missing_seller_identity")

    own_traits = rec.get("own_traits_raw")
    if not isinstance(own_traits, list) or not all(isinstance(t, str) and t.strip() for t in own_traits):
        errors.append("bad_own_traits_raw")
    else:
        if len(own_traits) != len(set(own_traits)):
            warnings.append("duplicate_own_traits")
        visual = [t.strip() for t in own_traits if not is_recessive_het(t)]
        vis_set = set(visual)
        if "Normal" in vis_set and len(vis_set) > 1:
            warnings.append("biological_contradiction_normal_plus_morph")
        if "Pastel" in vis_set and "Super Pastel" in vis_set:
            warnings.append("biological_contradiction_pastel_plus_super_pastel")

    imgs = rec.get("image_urls")
    if not isinstance(imgs, list) or not all(isinstance(u, str) and HTTP_RE.match(u) for u in imgs):
        errors.append("bad_image_urls")
    elif len(imgs) == 0:
        warnings.append("zero_images")

    sibs = rec.get("siblings")
    if not isinstance(sibs, list):
        errors.append("siblings_not_list")
    else:
        if len(sibs) > 25:
            warnings.append(f"suspicious_sibling_count:{len(sibs)}_check_similar_listings_leak")
        for s in sibs:
            if not isinstance(s, dict):
                errors.append("sibling_item_not_dict")
                continue
            sid = s.get("morphmarket_id")
            if sid is not None and (not isinstance(sid, str) or not ID_RE.match(sid)):
                errors.append(f"bad_sibling_id:{sid}")
            if sid is not None and sid == mm_id:
                warnings.append("self_loop_in_siblings")
            if s.get("listing_state") not in VALID_SIB_STATES:
                errors.append(f"bad_sibling_state:{s.get('listing_state')}")
            if s.get("sex") not in VALID_SEX:
                errors.append(f"bad_sibling_sex:{s.get('sex')}")

    sm = rec.get("scrape_meta")
    if not isinstance(sm, dict) or sm.get("discovered_from") not in VALID_DISCOVERY:
        errors.append("bad_scrape_meta")

    return errors, warnings


def detect_rgi_mention(description: str | None, test_widget_text: str | None) -> tuple[bool, str, str | None]:
    """Return (has_mention, status, snippet).

    status is one of: 'none', 'confirmed_self', 'pending', 'parent_only', 'negative_or_untested'.
    """
    blob = " | ".join(x for x in (description, test_widget_text) if x)
    if not blob:
        return False, "none", None
    match = None
    for pat in RGI_PATTERNS:
        m = pat.search(blob)
        if m:
            match = m
            break
    if match is None:
        return False, "none", None

    lo = max(0, match.start() - 40)
    hi = min(len(blob), match.end() + 80)
    snippet = blob[lo:hi].replace("\n", " ").strip()

    has_self = bool(RGI_SELF_RESULT_RE.search(blob))
    if RGI_NEGATIVE_RE.search(blob) and not has_self:
        status = "negative_or_untested"
    elif RGI_PENDING_RE.search(blob) and not has_self:
        status = "pending"
    elif RGI_PARENT_TESTED_RE.search(blob) and not has_self:
        status = "parent_only"
    else:
        status = "confirmed_self"
    return True, status, snippet


def extract_raw_state(rec: dict[str, Any]) -> str:
    """Recover MorphMarket's exact state (e.g. holdback/nfs/archived) from scrape_meta.warnings."""
    warns = (rec.get("scrape_meta") or {}).get("warnings") or []
    for w in warns:
        if isinstance(w, str) and w.startswith("raw_state:"):
            raw = w.split(":", 1)[1].strip().lower()
            if raw:
                return raw
    return str(rec.get("listing_state") or "unknown")


def normalize_visual_traits(visual_traits: list[str]) -> tuple[list[str], bool]:
    """Resolve deterministic biological contradictions without mutating own_traits_raw."""
    out = list(visual_traits)
    changed = False
    if "Normal" in out and len(out) > 1:
        out = [t for t in out if t != "Normal"]
        changed = True
    if "Pastel" in out and "Super Pastel" in out:
        out = [t for t in out if t != "Pastel"]
        changed = True
    if not out:
        out = ["Normal"]
    return out, changed


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def load_existing_repo_lookup() -> tuple[dict[str, str], set[str]]:
    """Map morphmarket_id -> split in top37_clean_df.csv, and set of IDs in wrangled_gene_df.csv."""
    top37_splits: dict[str, str] = {}
    wrangled_ids: set[str] = set()

    top37_csv = _REPO_ROOT / "data" / "top37_clean_df.csv"
    split_csv = _REPO_ROOT / "data" / "top37_clean_splits.csv"
    if top37_csv.exists():
        df = pd.read_csv(top37_csv, usecols=["index", "url"])
        df["lid"] = df["index"].astype(str).str.split("-").str[0]
        lid_to_split = {}
        if split_csv.exists():
            sp = pd.read_csv(split_csv, dtype=str)
            lid_to_split = dict(zip(sp["listing_id"], sp["split"]))
        for lid, u in df.drop_duplicates("lid")[["lid", "url"]].itertuples(index=False):
            m = URL_ID_RE.search(str(u))
            if m:
                top37_splits[m.group(1)] = lid_to_split.get(str(lid), "in_top37")

    wrangled_csv = _REPO_ROOT / "data" / "wrangled_gene_df.csv"
    if wrangled_csv.exists():
        w = pd.read_csv(wrangled_csv, usecols=["url"]).drop_duplicates()
        for u in w["url"].dropna().astype(str):
            m = URL_ID_RE.search(u)
            if m:
                wrangled_ids.add(m.group(1))

    return top37_splits, wrangled_ids


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, help="Path to lineage_listings.jsonl or folder of .jsonl batches")
    p.add_argument("--out-dir", default="scraper/claude_chrome_lineage_scrape/output/processed")
    p.add_argument("--skip-repo-overlap", action="store_true", help="Skip scanning local data/top37_clean_df.csv")
    args = p.parse_args()

    raw_items = load_jsonl_inputs(Path(args.input))
    print(f"Loaded {len(raw_items):,} raw JSONL records from {args.input}")

    # Deduplicate by morphmarket_id (prefer record with more images / siblings)
    valid_by_id: dict[str, dict[str, Any]] = {}
    error_rows = []
    warning_counts: dict[str, int] = defaultdict(int)

    for fname, lineno, rec in raw_items:
        errs, warns = validate_record(rec)
        for w in warns:
            warning_counts[w.split(":")[0]] += 1
        if errs:
            error_rows.append({"file": fname, "line": lineno, "id": rec.get("morphmarket_id"), "errors": errs})
            continue
        mid = rec["morphmarket_id"]
        prev = valid_by_id.get(mid)
        if prev is None or (len(rec["image_urls"]), len(rec["siblings"])) > (len(prev["image_urls"]), len(prev["siblings"])):
            valid_by_id[mid] = rec

    print(f"Valid unique listings: {len(valid_by_id):,} | Schema errors: {len(error_rows):,}")

    # Build canonical clutch graph via Union-Find (guarded against cross-seller merges)
    uf = UnionFind()
    native_clutch_anchor: dict[tuple[str, str], str] = {}
    for mid, rec in valid_by_id.items():
        uf.find(mid)
        seller_key = (rec["seller"].get("handle") or rec["seller"].get("name") or "").strip().lower()
        ncid = rec.get("clutch_id_native")
        if ncid and seller_key:
            key = (seller_key, str(ncid))
            if key in native_clutch_anchor:
                uf.union(mid, native_clutch_anchor[key])
            else:
                native_clutch_anchor[key] = mid

    for mid, rec in valid_by_id.items():
        s_a = (rec["seller"].get("handle") or rec["seller"].get("name") or "").strip().lower()
        for sib in rec["siblings"]:
            sid = sib.get("morphmarket_id")
            if not sid or sid == mid:
                continue
            if sid in valid_by_id:
                s_b = (valid_by_id[sid]["seller"].get("handle") or valid_by_id[sid]["seller"].get("name") or "").strip().lower()
                if s_a and s_b and s_a != s_b:
                    warning_counts["cross_seller_sibling_edge_blocked"] += 1
                    continue
            uf.union(mid, sid)

    top37_splits, wrangled_ids = ({}, set()) if args.skip_repo_overlap else load_existing_repo_lookup()

    # Assemble clean listing table & missing image download queue
    listing_rows = []
    missing_img_rows = []
    clutch_members_scraped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    clutch_all_ids: dict[str, set[str]] = defaultdict(set)

    for mid, rec in sorted(valid_by_id.items()):
        root = uf.find(mid)
        clutch_id = f"clutch_{root}"
        clutch_all_ids[clutch_id].add(mid)
        for sib in rec["siblings"]:
            if sib.get("morphmarket_id"):
                clutch_all_ids[clutch_id].add(sib["morphmarket_id"])

        raw_traits = [t.strip() for t in rec["own_traits_raw"] if t.strip()]
        visual_traits_raw = list(dict.fromkeys([t for t in raw_traits if not is_recessive_het(t)]))
        visual_traits, traits_normalized = normalize_visual_traits(visual_traits_raw)
        het_traits = list(dict.fromkeys([t for t in raw_traits if is_recessive_het(t)]))

        rgi_flag, rgi_status, rgi_snip = detect_rgi_mention(
            rec.get("description_text"),
            (rec.get("genetic_test_signals") or {}).get("raw_test_text"),
        )
        raw_state = extract_raw_state(rec)
        parents = rec.get("parents") or {}
        sire = parents.get("sire") or {}
        dam = parents.get("dam") or {}
        sire_traits = [t.strip() for t in (sire.get("traits_raw") or []) if isinstance(t, str) and t.strip()]
        dam_traits = [t.strip() for t in (dam.get("traits_raw") or []) if isinstance(t, str) and t.strip()]
        desc_text = rec.get("description_text") or ""
        desc_parent_photo = bool(DESC_PARENT_PHOTO_RE.search(desc_text))
        desc_test_photo = bool(DESC_TEST_PHOTO_RE.search(desc_text))

        t37_split = top37_splits.get(mid, "")
        in_wrangled = mid in wrangled_ids

        row = {
            "morphmarket_id": mid,
            "clutch_id": clutch_id,
            "clutch_id_native": rec.get("clutch_id_native") or "",
            "url": rec["url"],
            "listing_state": rec["listing_state"],
            "raw_state": raw_state,
            "seller_handle": rec["seller"].get("handle") or "",
            "seller_name": rec["seller"].get("name") or "",
            "sex": rec["sex"],
            "birth": rec.get("birth") or "",
            "origin": rec.get("origin") or "",
            "price_usd": rec.get("price_usd"),
            "n_images": len(rec["image_urls"]),
            "n_siblings_listed": len(rec["siblings"]),
            "own_traits_raw": json.dumps(raw_traits),
            "own_traits_visual": json.dumps(visual_traits),
            "own_traits_het": json.dumps(het_traits),
            "traits_normalized": traits_normalized,
            "n_visual_genes": 0 if visual_traits == ["Normal"] else len(visual_traits),
            "has_sire": bool(parents.get("sire")),
            "has_dam": bool(parents.get("dam")),
            "sire_traits_raw": json.dumps(sire_traits),
            "dam_traits_raw": json.dumps(dam_traits),
            "rgi_mention": rgi_flag,
            "rgi_status": rgi_status,
            "rgi_snippet": rgi_snip or "",
            "desc_mentions_parent_photo": desc_parent_photo,
            "desc_mentions_test_photo": desc_test_photo,
            "existing_top37_split": t37_split,
            "in_existing_wrangled": in_wrangled,
            "image_urls": json.dumps(rec["image_urls"]),
        }
        listing_rows.append(row)
        clutch_members_scraped[clutch_id].append({**row, "_visual_list": visual_traits})

        if not t37_split:
            for img_i, img_url in enumerate(rec["image_urls"]):
                missing_img_rows.append({
                    "morphmarket_id": mid,
                    "clutch_id": clutch_id,
                    "img_idx": img_i,
                    "image_url": img_url,
                })

    # Build clutch summary table
    clutch_rows = []
    usable_clutch_ids: set[str] = set()
    for cid, members in sorted(clutch_members_scraped.items()):
        sellers = sorted({m["seller_handle"] for m in members if m["seller_handle"]})
        births = sorted({m["birth"] for m in members if m["birth"]})
        unique_genos = sorted({tuple(sorted(m["_visual_list"])) for m in members})
        gene_pool = sorted({g for m in members for g in m["_visual_list"] if g != "Normal"})
        usable = len(members) >= 3 and len(unique_genos) >= 2
        if usable:
            usable_clutch_ids.add(cid)
        clutch_rows.append({
            "clutch_id": cid,
            "n_scraped_siblings": len(members),
            "n_total_linked_siblings": len(clutch_all_ids[cid]),
            "n_unique_visual_genotypes": len(unique_genos),
            "usable_for_sibling_screening": usable,
            "seller_handles": "|".join(sellers),
            "births": "|".join(births),
            "inferred_gene_pool": json.dumps(gene_pool),
            "n_rgi_mentions": sum(1 for m in members if m["rgi_mention"]),
            "n_rgi_confirmed_self": sum(1 for m in members if m["rgi_status"] == "confirmed_self"),
            "max_visual_genes": max(m["n_visual_genes"] for m in members),
            "total_images": sum(m["n_images"] for m in members),
        })

    all_img_rows = []
    for row in listing_rows:
        urls = json.loads(row["image_urls"])
        n_imgs = len(urls)
        in_usable = row["clutch_id"] in usable_clutch_ids
        for img_i, img_url in enumerate(urls):
            all_img_rows.append({
                "morphmarket_id": row["morphmarket_id"],
                "clutch_id": row["clutch_id"],
                "img_idx": img_i,
                "n_images": n_imgs,
                "listing_state": row["listing_state"],
                "raw_state": row["raw_state"],
                "in_usable_clutch": in_usable,
                "image_url": img_url,
            })

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    listings_df = pd.DataFrame(listing_rows)
    clutches_df = pd.DataFrame(clutch_rows).sort_values(
        ["usable_for_sibling_screening", "n_scraped_siblings"], ascending=[False, False]
    ) if clutch_rows else pd.DataFrame()
    missing_df = pd.DataFrame(missing_img_rows)
    all_imgs_df = pd.DataFrame(all_img_rows)

    listings_df.to_csv(out_dir / "listings_clean.csv", index=False)
    if len(listings_df) > 0:
        listings_df.to_parquet(out_dir / "listings_clean.parquet", index=False)
    clutches_df.to_csv(out_dir / "clutches_summary.csv", index=False)
    missing_df.to_csv(out_dir / "missing_image_urls.csv", index=False)
    all_imgs_df.to_csv(out_dir / "all_image_urls.csv", index=False)

    rgi_status_counts = listings_df["rgi_status"].value_counts().to_dict() if len(listings_df) else {}
    raw_state_counts = listings_df["raw_state"].value_counts().to_dict() if len(listings_df) else {}

    report = {
        "raw_records_read": len(raw_items),
        "valid_unique_listings": len(valid_by_id),
        "schema_error_count": len(error_rows),
        "schema_errors_sample": error_rows[:20],
        "warning_counts": dict(warning_counts),
        "raw_state_counts": raw_state_counts,
        "traits_normalized_count": int(listings_df["traits_normalized"].sum()) if len(listings_df) else 0,
        "total_clutches": len(clutch_rows),
        "clutches_with_ge2_scraped": sum(1 for c in clutch_rows if c["n_scraped_siblings"] >= 2),
        "clutches_usable_for_screening_ge3_sibs_ge2_genos": sum(1 for c in clutch_rows if c["usable_for_sibling_screening"]),
        "rgi_or_shed_test_mentions": int(listings_df["rgi_mention"].sum()) if len(listings_df) else 0,
        "rgi_status_counts": rgi_status_counts,
        "desc_mentions_parent_photo": int(listings_df["desc_mentions_parent_photo"].sum()) if len(listings_df) else 0,
        "desc_mentions_test_photo": int(listings_df["desc_mentions_test_photo"].sum()) if len(listings_df) else 0,
        "already_in_top37_clean": int((listings_df["existing_top37_split"] != "").sum()) if len(listings_df) else 0,
        "already_in_wrangled_347": int(listings_df["in_existing_wrangled"].sum()) if len(listings_df) else 0,
        "total_image_urls": len(all_imgs_df),
        "new_images_to_download": len(missing_df),
    }
    with (out_dir / "validation_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== Validation & Clutch Graph Summary ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
