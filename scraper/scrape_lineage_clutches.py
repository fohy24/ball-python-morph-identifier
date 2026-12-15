"""Restrained, resumable 2-pass worldwide MorphMarket lineage & sibling clutch scraper.

Designed to run on a cloud CPU environment (e.g. Google Colab CPU runtime — NOT a
residential IP) and persist all checkpoints, metadata, and 512px 4:4:4 JPEG tar
shards directly to Google Drive.

Architecture:
  - Probe mode (`--mode probe`):
      Loads ONLY 1 index page + 1 listing page to verify that MorphMarket serves
      public pages cleanly from the current IP and dumps a sanitized DOM/JSON
      summary of the Lineage / Siblings section before any batch scraping starts.
  - Pass 1 (`--mode pass1`):
      Paginates MorphMarket's worldwide + available + "Has Lineage" index URL
      with polite delays (default 7–10s/page, single worker) to collect all
      available listing URLs that belong to a clutch with lineage.
      (Guarantees every scraped clutch has >= 1 available offspring.)
  - Pass 2 (`--mode pass2`):
      Iterates through Pass 1's available URLs with smart clutch deduplication:
      visiting 1 offspring discovers its clutch/siblings (including sold siblings
      in that clutch), records structured clutch & sibling metadata, downloads
      512px 4:4:4 JPEG images into Drive-friendly `.tar` shards (500 imgs/shard),
      and skips re-scraping already-visited listings/clutches.

Restraint & Safety Policy:
  - Single worker only, polite randomized delays (default 8–12s/page), optional
    per-session cap (`--max-pages`).
  - Uses standard Selenium Chrome (NO anti-bot evasion or CAPTCHA/challenge bypass).
  - Immediately flushes state to Drive and exits cleanly if HTTP 429/403, login
    redirect, or any anti-bot challenge page is encountered.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import random
import re
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

import pandas as pd
import requests
from bs4 import BeautifulSoup
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

MORPHMARKET_BASE = "https://www.morphmarket.com"
DEFAULT_INDEX_URL = (
    "https://www.morphmarket.com/all/c/reptiles/pythons/ball-pythons"
    "?state=for_sale&has_lineage=true&view=grid"
)

# MorphMarket CSS-in-JS class regexes (resilient to hash rotation)
ANIMAL_CARD_RE = re.compile(r"^animalCard--")
THUMB_CLASS_RE = re.compile(r"^thumbCarouselImage--")
TRAIT_LINK_HREF_RE = re.compile(r"/c/reptiles/pythons/ball-pythons/trait/")
CHIP_LABEL_CLASS_RE = re.compile(r"chipLabel--")
LABEL_VAL_CONTAINER_RE = re.compile(r"^labelValueContainer--")
PRICE_RE = re.compile(r"^salePrice--")
ORIGIN_PATTERNS = [
    re.compile(r"^warning--"),
    re.compile(r"^success--"),
    re.compile(r"^danger--"),
]
LISTING_LINK_HREF_RE = re.compile(r"(?:^|/)(?:([a-z]{2,3})/)?c/reptiles/pythons/ball-pythons/(\d+)")
CLUTCH_LINK_HREF_RE = re.compile(r"/clutches?/([A-Za-z0-9_-]+)", re.IGNORECASE)
SELLER_LINK_HREF_RE = re.compile(r"/stores/([A-Za-z0-9_.-]+)")
NON_ANIMAL_SECTION_RE = re.compile(
    r"(lineage|parent|sire|dam|clutch|sibling|similar|related|recommend|otherListings|moreFrom)",
    re.IGNORECASE,
)
SIBLING_HEADING_RE = re.compile(r"\b(sibling|clutchmate|clutch\s*mate|same\s*clutch|litter)\b", re.IGNORECASE)
LINEAGE_HEADING_RE = re.compile(r"\b(lineage|pedigree|parents?|sire|dam|clutch)\b", re.IGNORECASE)
SIMILAR_HEADING_RE = re.compile(r"\b(similar|related|recommend|more\s+from|other\s+listings)\b", re.IGNORECASE)
RGI_MENTION_RE = re.compile(
    r"\b(rare\s*genetics|rgi\b|shed\s*test(?:ed)?|dna\s*test(?:ed)?|genetic\s*test(?:ed)?)\b",
    re.IGNORECASE,
)
CHALLENGE_MARKERS = (
    "just a moment",
    "cf-challenge",
    "challenge-platform",
    "verify you are human",
    "attention required! | cloudflare",
    "captcha",
)


def is_blocked_or_challenge(html: str, title: str = "") -> str | None:
    """Detect anti-bot challenges, login walls, or rate-limit responses (never bypass)."""
    low_title = (title or "").lower()
    low_html = (html or "").lower()[:25000]
    for marker in CHALLENGE_MARKERS:
        if marker in low_title or marker in low_html:
            return f"anti_bot_challenge:{marker}"
    if "too many requests" in low_title or "429 too many requests" in low_html:
        return "http_429_rate_limited"
    if "access denied" in low_title or "403 forbidden" in low_title:
        return "http_403_blocked"
    if "log in" in low_title or "sign in" in low_title:
        return "login_required"
    return None


def with_page_param(base_url: str, page: int) -> str:
    """Safely set/replace `page=<N>` on any MorphMarket filtered search URL."""
    parsed = urlparse(base_url)
    params = [(k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True) if k != "page"]
    params.append(("page", str(page)))
    return urlunparse(parsed._replace(query=urlencode(params)))


def extract_listing_id_and_region(url_or_href: str) -> tuple[str | None, str]:
    path = urlparse(url_or_href or "").path
    m = re.match(r"^/(?:([a-z]{2,3})/)?c/reptiles/pythons/ball-pythons/(\d+)", path)
    if not m:
        return None, ""
    return m.group(2), (m.group(1) or "all")


def _atomic_write_json(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _normalize_trait_list(raw: Any) -> list[str]:
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if isinstance(item, dict):
            name = str(item.get("name") or item.get("label") or item.get("trait") or "").strip()
        else:
            name = str(item or "").strip()
        if name and name not in seen:
            seen.add(name)
            out.append(name)
    return out


def canonical_url(href: str) -> str:
    if not href:
        return ""
    full = urljoin(MORPHMARKET_BASE, href)
    parsed = urlparse(full)
    # Strip query/fragment for canonical listing URL
    return urlunparse(parsed._replace(query="", fragment="")).rstrip("/")


# -------------------- Pure HTML / JSON Parsers (Unit-Testable Offline) --------------------

def parse_index_page_urls(html: str) -> list[dict[str, str]]:
    """Extract listing URLs, listing IDs, and region codes from a MorphMarket grid index page."""
    soup = BeautifulSoup(html, "html.parser")
    results: list[dict[str, str]] = []
    seen_ids: set[str] = set()

    # Primary: animalCard--* anchors
    cards = soup.find_all("a", class_=ANIMAL_CARD_RE)
    # Fallback: any anchor matching ball-pythons/<digits> inside main
    if not cards:
        main = soup.find("main") or soup
        cards = main.find_all("a", href=LISTING_LINK_HREF_RE)

    for a in cards:
        href = a.get("href") or ""
        lid, region = extract_listing_id_and_region(href)
        if not lid or lid in seen_ids:
            continue
        seen_ids.add(lid)
        results.append({
            "listing_id": lid,
            "region": region,
            "url": canonical_url(href),
        })
    return results


def _extract_chip_texts(container) -> list[str]:
    out, seen = [], set()
    for a in container.find_all("a", href=TRAIT_LINK_HREF_RE):
        chip = a.find("span", class_=CHIP_LABEL_CLASS_RE)
        text = chip.get_text(strip=True) if chip else a.get_text(strip=True)
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return out


def _has_excluded_ancestor(tag) -> bool:
    for parent in tag.parents:
        if parent is None or parent.name in ("[document]", "html", "body"):
            break
        classes = " ".join(parent.get("class") or [])
        el_id = str(parent.get("id") or "")
        aria = str(parent.get("aria-label") or "")
        if NON_ANIMAL_SECTION_RE.search(f"{classes} {el_id} {aria}"):
            return True
    return False


def parse_own_traits(soup: BeautifulSoup) -> list[str]:
    """Extract morph traits strictly from THIS listing's own Traits container (zero parent leakage)."""
    for div in soup.find_all("div", class_=LABEL_VAL_CONTAINER_RE):
        b = div.find("b", string=lambda s: s and s.strip().rstrip(":").lower() in ("traits", "trait"))
        if b:
            traits = _extract_chip_texts(div)
            if traits:
                return traits

    first_chip_link = None
    for a in soup.find_all("a", href=TRAIT_LINK_HREF_RE):
        if not a.find("span", class_=CHIP_LABEL_CLASS_RE):
            continue
        if _has_excluded_ancestor(a):
            continue
        first_chip_link = a
        break
    if first_chip_link is None:
        return []

    scope = first_chip_link.parent
    for _ in range(2):
        parent = scope.parent if scope is not None else None
        if parent is None or parent.name in ("[document]", "html", "body", "main", "section"):
            break
        classes = " ".join(parent.get("class") or [])
        el_id = str(parent.get("id") or "")
        if NON_ANIMAL_SECTION_RE.search(f"{classes} {el_id}"):
            break
        if parent.find("a", href=LISTING_LINK_HREF_RE) is not None:
            break
        if parent.find(["h1", "h2", "h3", "h4"]) is not None:
            break
        if len(parent.find_all("a", href=TRAIT_LINK_HREF_RE)) > len(scope.find_all("a", href=TRAIT_LINK_HREF_RE)):
            scope = parent
        else:
            break
    return _extract_chip_texts(scope)


def parse_pic_urls(soup: BeautifulSoup) -> list[str]:
    imgs = soup.find_all("img", class_=THUMB_CLASS_RE)
    urls = [
        img["srcset"].split(", ")[0].split(" ")[0]
        for img in imgs
        if "srcset" in img.attrs and img["srcset"].strip()
    ]
    if not urls:
        for img in imgs:
            if img.get("src"):
                urls.append(img["src"])
    if not urls:
        sources = soup.find_all("source")
        if sources and "srcset" in sources[0].attrs:
            urls = [sources[0]["srcset"].split(", ")[0].split(" ")[0]]
    # Deduplicate preserving order
    return list(dict.fromkeys(u for u in urls if u))


def parse_sex(soup: BeautifulSoup) -> str:
    for div in soup.find_all("div", class_=LABEL_VAL_CONTAINER_RE):
        if _has_excluded_ancestor(div):
            continue
        b = div.find("b", string=lambda s: s and s.strip().rstrip(":") == "Sex")
        if not b:
            continue
        html = str(div)
        if "fa-venus-mars" in html:
            return "mixed"
        if "fa-mars" in html:
            return "male"
        if "fa-venus" in html:
            return "female"
        span = div.find("span")
        if span:
            t = span.get_text(strip=True).lower()
            if t in ("male", "female", "mixed", "unknown"):
                return t
        break
    return "unknown"


def parse_birth(soup: BeautifulSoup) -> str:
    for div in soup.find_all("div", class_=LABEL_VAL_CONTAINER_RE):
        if _has_excluded_ancestor(div):
            continue
        if div.find("b", string=lambda s: s and s.strip().rstrip(":").lower() in ("birth", "hatched", "dob")):
            span = div.find("span")
            if span:
                return span.get_text(strip=True)
    return ""


def parse_origin(soup: BeautifulSoup) -> str:
    for pat in ORIGIN_PATTERNS:
        for span in soup.find_all("span", class_=pat):
            if _has_excluded_ancestor(span):
                continue
            t = span.get_text(strip=True)
            if t:
                return t
    return "unknown"


def parse_price(soup: BeautifulSoup) -> float:
    candidates = []
    h = soup.find("h1", class_=PRICE_RE)
    if h and not _has_excluded_ancestor(h):
        candidates.append(h.get_text(strip=True))
    for el in soup.find_all(class_=re.compile(r"[Pp]rice--")):
        if _has_excluded_ancestor(el):
            continue
        candidates.append(el.get_text(strip=True))
    for text in candidates:
        m = re.search(r"[\d,]+(?:\.\d+)?", (text or "").replace("\xa0", " "))
        if m:
            try:
                return float(m.group().replace(",", ""))
            except ValueError:
                continue
    return 0.0


def parse_listing_state(soup: BeautifulSoup) -> str:
    """Detect whether THIS listing page is available or sold (ignoring sibling/similar badges)."""
    text_top = " ".join(
        el.get_text(" ", strip=True)
        for el in soup.find_all(["h1", "h2", "span", "div"], class_=re.compile(r"(status|sold|state|banner|badge|price)", re.I))
        if not _has_excluded_ancestor(el)
    ).lower()
    if re.search(r"\b(sold|not\s+for\s+sale|expired|removed)\b", text_top):
        return "sold"
    return "available"


def parse_seller(soup: BeautifulSoup) -> str:
    a = soup.find("a", href=SELLER_LINK_HREF_RE)
    if a and a.get("href"):
        m = SELLER_LINK_HREF_RE.search(a["href"])
        if m:
            return m.group(1)
    return ""


def _parse_next_data_lineage(soup: BeautifulSoup, self_lid: str) -> dict[str, Any]:
    """Check Next.js __NEXT_DATA__ script payload (if present) for clean clutch/sibling JSON."""
    script = soup.find("script", id="__NEXT_DATA__")
    if not script or not script.string:
        return {}
    try:
        data = json.loads(script.string)
    except Exception:
        return {}

    found_clutch_id = None
    sibling_urls: list[dict[str, Any]] = []
    sire_info: dict[str, Any] = {}
    dam_info: dict[str, Any] = {}

    def _walk(obj: Any) -> None:
        nonlocal found_clutch_id, sire_info, dam_info
        if isinstance(obj, dict):
            for k, v in obj.items():
                kl = k.lower()
                if kl in ("clutch_id", "clutchid") and v is not None and not found_clutch_id:
                    found_clutch_id = str(v)
                elif kl in ("siblings", "clutchmates", "clutch_mates") and isinstance(v, list):
                    for item in v:
                        if isinstance(item, dict):
                            sid = str(item.get("id") or item.get("listing_id") or "")
                            surl = item.get("url") or item.get("href") or ""
                            if not sid and surl:
                                sid, _ = extract_listing_id_and_region(str(surl))
                            if sid and sid != self_lid:
                                _, sreg = extract_listing_id_and_region(str(surl))
                                sibling_urls.append({
                                    "listing_id": sid,
                                    "region": sreg or "all",
                                    "url": canonical_url(str(surl)) if surl else f"{MORPHMARKET_BASE}/all/c/reptiles/pythons/ball-pythons/{sid}",
                                    "state": str(item.get("state") or item.get("status") or ""),
                                    "card_traits": _normalize_trait_list(item.get("traits") or item.get("genes") or []),
                                })
                elif kl == "sire" and isinstance(v, dict) and not sire_info:
                    sire_info = {k2: v.get(k2) for k2 in ("id", "name", "traits", "genes") if k2 in v}
                elif kl == "dam" and isinstance(v, dict) and not dam_info:
                    dam_info = {k2: v.get(k2) for k2 in ("id", "name", "traits", "genes") if k2 in v}
                else:
                    _walk(v)
        elif isinstance(obj, list):
            for item in obj:
                _walk(item)

    _walk(data)
    return {
        "clutch_id": found_clutch_id,
        "siblings": sibling_urls,
        "sire": sire_info,
        "dam": dam_info,
    }


def parse_lineage_and_siblings(soup: BeautifulSoup, self_lid: str) -> dict[str, Any]:
    """Extract structured clutch ID, sibling listing links, and any parent notes from a listing page.

    Combines __NEXT_DATA__ inspection (when hydrated) with careful DOM scoping that
    strictly includes Siblings/Clutchmate sections and EXCLUDES Similar/Related sidebars.
    """
    nd = _parse_next_data_lineage(soup, self_lid)
    clutch_id = nd.get("clutch_id")
    siblings_by_id: dict[str, dict[str, Any]] = {}
    for s in nd.get("siblings", []):
        siblings_by_id[str(s["listing_id"])] = s

    # 1. Explicit clutch link in DOM (e.g. /clutches/<id>)
    if not clutch_id:
        for a in soup.find_all("a", href=CLUTCH_LINK_HREF_RE):
            m = CLUTCH_LINK_HREF_RE.search(a.get("href") or "")
            if m:
                clutch_id = m.group(1)
                break

    # 2. Locate explicit Siblings / Clutchmates section in DOM (strictly excluding Similar/Related!)
    candidate_containers = []
    # Strategy A: headings mentioning Sibling / Clutchmate
    for h in soup.find_all(["h1", "h2", "h3", "h4", "h5", "div", "span", "p"]):
        txt = h.get_text(" ", strip=True)
        if len(txt) > 80:
            continue
        if SIBLING_HEADING_RE.search(txt) and not SIMILAR_HEADING_RE.search(txt):
            # Walk up 1–2 levels to the container holding sibling cards
            cur = h.parent
            for _ in range(3):
                if cur is None or cur.name in ("[document]", "html", "body", "main"):
                    break
                links = cur.find_all("a", href=LISTING_LINK_HREF_RE)
                if links:
                    # Make sure this container isn't a huge wrapper pulling in Similar listings
                    sec_txt = cur.get_text(" ", strip=True)
                    if not SIMILAR_HEADING_RE.search(sec_txt[:200]):
                        candidate_containers.append(cur)
                        break
                cur = cur.parent

    # Strategy B: class/id explicitly containing "sibling" or "clutch"
    for el in soup.find_all(attrs={"class": re.compile(r"(sibling|clutch)", re.I)}):
        if el.find("a", href=LISTING_LINK_HREF_RE):
            candidate_containers.append(el)

    for container in candidate_containers:
        for a in container.find_all("a", href=LISTING_LINK_HREF_RE):
            href = a.get("href") or ""
            lid, region = extract_listing_id_and_region(href)
            if not lid or lid == self_lid:
                continue
            card_txt = a.get_text(" ", strip=True)
            card_state = "sold" if re.search(r"\b(sold|not for sale)\b", card_txt, re.I) else "available"
            card_traits = _extract_chip_texts(a)
            if lid not in siblings_by_id:
                siblings_by_id[lid] = {
                    "listing_id": lid,
                    "region": region,
                    "url": canonical_url(href),
                    "state": card_state,
                    "card_traits": card_traits,
                }
            elif card_traits and not siblings_by_id[lid].get("card_traits"):
                siblings_by_id[lid]["card_traits"] = card_traits

    # 3. Also detect if any Lineage section exists at all & check for passive RGI/shed-test mention
    lineage_sections = [
        h.get_text(" ", strip=True)[:80]
        for h in soup.find_all(["h2", "h3", "h4", "button", "a"])
        if LINEAGE_HEADING_RE.search(h.get_text(" ", strip=True)) and len(h.get_text(" ", strip=True)) < 80
    ]
    full_text = soup.get_text(" ", strip=True)
    rgi_matches = list(dict.fromkeys(m.group(0) for m in RGI_MENTION_RE.finditer(full_text)))

    return {
        "clutch_id": clutch_id,
        "siblings": list(siblings_by_id.values()),
        "sire": nd.get("sire", {}),
        "dam": nd.get("dam", {}),
        "lineage_headings_seen": list(dict.fromkeys(lineage_sections))[:10],
        "rgi_or_dna_mentions": rgi_matches[:5],
    }


def parse_listing_page(html: str, url: str) -> dict[str, Any]:
    """Parse all animal metadata, image URLs, and lineage/sibling links from one listing HTML."""
    soup = BeautifulSoup(html, "html.parser")
    lid, region = extract_listing_id_and_region(url)
    lid = lid or hashlib.md5(url.encode("utf-8")).hexdigest()[:10]
    lineage = parse_lineage_and_siblings(soup, self_lid=lid)
    return {
        "listing_id": lid,
        "region": region,
        "url": canonical_url(url),
        "state": parse_listing_state(soup),
        "seller": parse_seller(soup),
        "genes": parse_own_traits(soup),
        "sex": parse_sex(soup),
        "origin": parse_origin(soup),
        "price": parse_price(soup),
        "birth": parse_birth(soup),
        "pic_urls": parse_pic_urls(soup),
        "clutch_id": lineage["clutch_id"],
        "siblings": lineage["siblings"],
        "sire": lineage["sire"],
        "dam": lineage["dam"],
        "lineage_headings_seen": lineage["lineage_headings_seen"],
        "rgi_or_dna_mentions": lineage["rgi_or_dna_mentions"],
        "has_rgi_mention": bool(lineage["rgi_or_dna_mentions"]),
    }


def make_stable_clutch_key(clutch_id: str | None, member_listing_ids: list[str], seller: str = "") -> str:
    """Deterministic clutch key: uses MorphMarket's clutch_id when present, else sorted member hash."""
    if clutch_id:
        return f"mm_{clutch_id}"
    canonical = "|".join(sorted(set(str(x) for x in member_listing_ids)))
    digest = hashlib.sha1(f"{seller}:{canonical}".encode("utf-8")).hexdigest()[:12]
    return f"sib_{digest}"


# -------------------- Standard Polite Browser Driver (Zero Bypass) --------------------

def make_standard_driver(headless: bool = True, page_load_timeout: int = 45):
    """Create a standard Selenium Chrome WebDriver (NO undetected-chromedriver evasion)."""
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options

    opts = Options()
    if headless:
        opts.add_argument("--headless=new")
    opts.add_argument("--no-sandbox")
    opts.add_argument("--disable-dev-shm-usage")
    opts.add_argument("--disable-gpu")
    opts.add_argument("--window-size=1440,1080")
    opts.page_load_strategy = "eager"
    driver = webdriver.Chrome(options=opts)
    driver.set_page_load_timeout(page_load_timeout)
    return driver


def fetch_html_polite(
    driver,
    url: str,
    delay: float,
    jitter: float,
    wait_selector: str | None = None,
    wait_timeout: int = 12,
    click_lineage_tab: bool = False,
) -> tuple[str | None, str | None]:
    """Load one page politely using standard Chrome; return (html, block_reason_or_None)."""
    from selenium.common.exceptions import TimeoutException, WebDriverException
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support import expected_conditions as EC
    from selenium.webdriver.support.ui import WebDriverWait

    try:
        driver.get(url)
    except TimeoutException:
        return None, "page_load_timeout"
    except WebDriverException as exc:
        return None, f"webdriver_error:{type(exc).__name__}"

    if wait_selector:
        try:
            WebDriverWait(driver, wait_timeout).until(
                EC.presence_of_element_located((By.CSS_SELECTOR, wait_selector))
            )
        except TimeoutException:
            pass

    time.sleep(max(1.5, delay * 0.35))
    title = ""
    try:
        title = driver.title or ""
    except Exception:
        pass
    html = driver.page_source or ""
    blocked = is_blocked_or_challenge(html, title)
    if blocked:
        return None, blocked

    # If the page has a collapsed/tabbed Lineage button, click it politely to load siblings
    if click_lineage_tab:
        try:
            btns = driver.find_elements(
                By.XPATH,
                "//button[contains(translate(., 'LINEAGE', 'lineage'), 'lineage')] | "
                "//a[contains(translate(., 'LINEAGE', 'lineage'), 'lineage')]",
            )
            for b in btns[:2]:
                if b.is_displayed():
                    try:
                        b.click()
                        time.sleep(1.5)
                        html = driver.page_source or html
                        break
                    except Exception:
                        continue
        except Exception:
            pass

    # Polite post-load pacing with jitter
    remaining = max(0.5, delay * 0.65) + random.random() * max(0.0, jitter)
    time.sleep(remaining)
    return html, None


# -------------------- Drive-Friendly 512px 4:4:4 JPEG Tar Shard Writer --------------------

class ImageTarShardWriter:
    """Packs resized 512px 4:4:4 JPEGs locally and flushes clean `.tar` shards to Google Drive."""

    def __init__(self, shards_dir: Path, shard_size: int = 500, max_size: int = 512, quality: int = 95):
        self.shards_dir = shards_dir
        self.shards_dir.mkdir(parents=True, exist_ok=True)
        self.shard_size = shard_size
        self.max_size = max_size
        self.quality = quality
        self.buffer: list[tuple[str, bytes]] = []
        self.packed_names: set[str] = set()
        self.next_shard_idx = 0
        self._scan_existing()

    def _scan_existing(self) -> None:
        existing = sorted(self.shards_dir.glob("lineage_img_*.tar"))
        for tp in existing:
            m = re.search(r"lineage_img_(\d+)\.tar$", tp.name)
            if m:
                self.next_shard_idx = max(self.next_shard_idx, int(m.group(1)) + 1)
            try:
                with tarfile.open(tp, "r") as tf:
                    self.packed_names.update(tf.getnames())
            except Exception:
                pass

    def has_image(self, filename: str) -> bool:
        return filename in self.packed_names

    def add_image_bytes(self, filename: str, raw_bytes: bytes) -> bool:
        """Resize raw image bytes to max_size 4:4:4 JPEG and stage for shard flush."""
        if filename in self.packed_names:
            return False
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im = im.convert("RGB")
            w, h = im.size
            if max(w, h) > self.max_size:
                scale = self.max_size / max(w, h)
                im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BICUBIC)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=self.quality, subsampling=0, optimize=True)
            jpg_bytes = buf.getvalue()
        self.buffer.append((filename, jpg_bytes))
        self.packed_names.add(filename)
        if len(self.buffer) >= self.shard_size:
            self.flush()
        return True

    def flush(self) -> Path | None:
        if not self.buffer:
            return None
        out_path = self.shards_dir / f"lineage_img_{self.next_shard_idx:04d}.tar"
        tmp_path = self.shards_dir / f".lineage_img_{self.next_shard_idx:04d}.tar.tmp"
        with tarfile.open(tmp_path, "w") as tf:
            for fname, data in self.buffer:
                info = tarfile.TarInfo(name=fname)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
        os.replace(tmp_path, out_path)
        n = len(self.buffer)
        self.buffer.clear()
        self.next_shard_idx += 1
        print(f"  [shard] Flushed {n} 512px JPEGs -> {out_path.name}", flush=True)
        return out_path


# -------------------- Modes: Probe, Pass 1, Pass 2 --------------------

def run_probe(args: argparse.Namespace) -> None:
    """Load ONLY 1 index page + 1 listing page to verify access and inspect Lineage DOM."""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    driver = make_standard_driver(headless=not args.no_headless)
    try:
        idx_url = with_page_param(args.index_url, args.start_page)
        print(f"[PROBE] Loading 1 index page: {idx_url}", flush=True)
        html, err = fetch_html_polite(
            driver, idx_url, delay=args.delay, jitter=args.jitter, wait_selector='a[class^="animalCard--"]'
        )
        if err:
            print(f"[PROBE STOPPED] Blocked/error on index page: {err}", flush=True)
            sys.exit(2)

        cards = parse_index_page_urls(html or "")
        print(f"[PROBE] Index page returned {len(cards)} listing cards. First 3: {cards[:3]}", flush=True)
        probe_out: dict[str, Any] = {
            "probed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "index_url": idx_url,
            "n_cards_found": len(cards),
            "sample_cards": cards[:5],
        }
        if cards:
            test_url = cards[0]["url"]
            print(f"[PROBE] Loading 1 listing page: {test_url}", flush=True)
            lhtml, lerr = fetch_html_polite(
                driver,
                test_url,
                delay=args.delay,
                jitter=args.jitter,
                wait_selector='img[class^="thumbCarouselImage--"]',
                click_lineage_tab=True,
            )
            if lerr:
                print(f"[PROBE STOPPED] Blocked/error on listing page: {lerr}", flush=True)
                sys.exit(2)
            parsed = parse_listing_page(lhtml or "", test_url)
            probe_out["sample_listing"] = parsed
            print(
                f"[PROBE OK] listing={parsed['listing_id']} | state={parsed['state']} | "
                f"genes={parsed['genes']} | imgs={len(parsed['pic_urls'])} | "
                f"clutch_id={parsed['clutch_id']} | siblings_found={len(parsed['siblings'])} | "
                f"lineage_headings={parsed['lineage_headings_seen']}",
                flush=True,
            )
        out_json = out_dir / "probe_lineage_dom.json"
        out_json.write_text(json.dumps(probe_out, indent=2), encoding="utf-8")
        print(f"[PROBE] Saved diagnostic summary -> {out_json}", flush=True)
    finally:
        try:
            driver.quit()
        except Exception:
            pass


def run_pass1(args: argparse.Namespace) -> None:
    """Pass 1: Politely collect worldwide available listing URLs with 'Has Lineage'."""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    urls_csv = out_dir / "pass1_available_urls.csv"
    state_json = out_dir / "pass1_state.json"

    seen_ids: set[str] = set()
    if urls_csv.exists():
        df_old = pd.read_csv(urls_csv, dtype=str)
        if "listing_id" in df_old.columns:
            seen_ids.update(df_old["listing_id"].dropna().tolist())

    start_page = args.start_page
    if state_json.exists() and not args.restart:
        st = json.loads(state_json.read_text(encoding="utf-8"))
        start_page = max(start_page, int(st.get("last_completed_page", 0)) + 1)

    print(
        f"[PASS 1] Resuming at page {start_page} (existing={len(seen_ids):,} URLs | "
        f"delay={args.delay}s+{args.jitter}s | max_pages={args.max_pages})",
        flush=True,
    )
    driver = make_standard_driver(headless=not args.no_headless)
    consecutive_empty = 0
    pages_done = 0
    added_this_run = 0
    try:
        for page in range(start_page, start_page + args.max_pages):
            url = with_page_param(args.index_url, page)
            html, err = fetch_html_polite(
                driver, url, delay=args.delay, jitter=args.jitter, wait_selector='a[class^="animalCard--"]'
            )
            if err:
                print(f"[PASS 1 STOPPED CLEANLY] page={page} reason={err}. Progress saved.", flush=True)
                break

            cards = parse_index_page_urls(html or "")
            new_rows = [c for c in cards if c["listing_id"] not in seen_ids]
            if not cards:
                consecutive_empty += 1
                print(f"  page {page}: 0 cards (consecutive_empty={consecutive_empty})", flush=True)
                if consecutive_empty >= 2:
                    print(f"[PASS 1 COMPLETE] Reached end of search results at page {page}.", flush=True)
                    break
                continue

            consecutive_empty = 0
            if new_rows:
                is_new = not urls_csv.exists()
                with urls_csv.open("a", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=["listing_id", "region", "url", "discovered_page"])
                    if is_new:
                        w.writeheader()
                    for r in new_rows:
                        seen_ids.add(r["listing_id"])
                        w.writerow({**r, "discovered_page": page})
                added_this_run += len(new_rows)

            pages_done += 1
            _atomic_write_json(
                state_json,
                {
                    "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "index_url": args.index_url,
                    "last_completed_page": page,
                    "total_unique_urls": len(seen_ids),
                },
            )
            print(
                f"  page {page:3d}: {len(cards):2d} cards, {len(new_rows):2d} new "
                f"(total={len(seen_ids):,}, +{added_this_run:,} this run)",
                flush=True,
            )
    finally:
        try:
            driver.quit()
        except Exception:
            pass
    print(f"[PASS 1 DONE] pages={pages_done} | total_unique_urls={len(seen_ids):,} -> {urls_csv}", flush=True)


def run_pass2(args: argparse.Namespace) -> None:
    """Pass 2: Clutch-deduplicated lineage, sibling metadata (incl. sold), and 512px image scrape."""
    out_dir = Path(args.out_dir)
    urls_csv = out_dir / "pass1_available_urls.csv"
    if not urls_csv.exists():
        raise FileNotFoundError(f"Missing {urls_csv} — run Pass 1 first.")

    clutches_jsonl = out_dir / "clutches.jsonl"
    listings_csv = out_dir / "clutch_listings.csv"
    state_json = out_dir / "pass2_state.json"
    shard_writer = ImageTarShardWriter(out_dir / "img_shards", shard_size=args.shard_size)

    # Optional: skip re-downloading images for listing IDs already present in existing dataset
    existing_img_lids: set[str] = set()
    if args.skip_existing_images_csv and os.path.exists(args.skip_existing_images_csv):
        hdr = pd.read_csv(args.skip_existing_images_csv, nrows=0).columns.tolist()
        if "listing_id" in hdr:
            df_ex = pd.read_csv(args.skip_existing_images_csv, usecols=["listing_id"], dtype=str)
            existing_img_lids.update(df_ex["listing_id"].dropna().tolist())
        elif "url" in hdr:
            df_ex = pd.read_csv(args.skip_existing_images_csv, usecols=["url"], dtype=str)
            for u in df_ex["url"].dropna().astype(str):
                lid, _ = extract_listing_id_and_region(u)
                if lid:
                    existing_img_lids.add(lid)
        print(f"[PASS 2] Will reuse existing images for {len(existing_img_lids):,} already-owned listing IDs.", flush=True)

    visited_listings: set[str] = set()
    visited_clutches: set[str] = set()
    # Clutch-in-progress map for lossless cross-session resume when hitting --max-pages or rate limits mid-clutch
    in_progress_clutches: dict[str, dict[str, Any]] = {}
    if state_json.exists() and not args.restart:
        st = json.loads(state_json.read_text(encoding="utf-8"))
        visited_listings.update(st.get("visited_listings", []))
        visited_clutches.update(st.get("visited_clutches", []))
        in_progress_clutches.update(st.get("in_progress_clutches", {}))

    seed_df = pd.read_csv(urls_csv, dtype=str).drop_duplicates(subset=["listing_id"])
    seeds = list(zip(seed_df["listing_id"].tolist(), seed_df["url"].tolist()))
    print(
        f"[PASS 2] {len(seeds):,} available seed listings | already visited={len(visited_listings):,} | "
        f"clutches done={len(visited_clutches):,} | in_progress={len(in_progress_clutches):,} | "
        f"max_pages={args.max_pages}",
        flush=True,
    )

    http_sess = requests.Session()
    http_sess.headers.update({"User-Agent": "Mozilla/5.0 (compatible; academic-morph-research/1.0)"})

    def _append_listing_row(clutch_key: str, rec: dict[str, Any], saved_files: list[str], reused_existing: bool) -> None:
        is_new = not listings_csv.exists()
        with listings_csv.open("a", newline="", encoding="utf-8") as f:
            cols = [
                "clutch_key", "listing_id", "region", "state", "seller",
                "genes", "sex", "origin", "price", "birth",
                "has_rgi_mention", "rgi_mentions", "n_images", "image_files",
                "reused_existing_images", "url",
            ]
            w = csv.DictWriter(f, fieldnames=cols)
            if is_new:
                w.writeheader()
            w.writerow({
                "clutch_key": clutch_key,
                "listing_id": rec["listing_id"],
                "region": rec["region"],
                "state": rec["state"],
                "seller": rec["seller"],
                "genes": repr(rec["genes"]),
                "sex": rec["sex"],
                "origin": rec["origin"],
                "price": rec["price"],
                "birth": rec["birth"],
                "has_rgi_mention": rec["has_rgi_mention"],
                "rgi_mentions": "|".join(rec.get("rgi_or_dna_mentions", [])),
                "n_images": len(saved_files),
                "image_files": "|".join(saved_files),
                "reused_existing_images": reused_existing,
                "url": rec["url"],
            })

    def _download_listing_images(rec: dict[str, Any]) -> tuple[list[str], bool]:
        lid = rec["listing_id"]
        if args.metadata_only:
            return [], False
        if lid in existing_img_lids:
            return [], True
        saved: list[str] = []
        for idx_i, pic_url in enumerate(rec.get("pic_urls", [])[: args.max_images_per_listing]):
            fname = f"{lid}-{idx_i}.jpg"
            if shard_writer.has_image(fname):
                saved.append(fname)
                continue
            try:
                resp = http_sess.get(pic_url, timeout=20)
                if resp.status_code == 429:
                    print("  [image] HTTP 429 on CDN — skipping remaining images for this listing.", flush=True)
                    break
                resp.raise_for_status()
                shard_writer.add_image_bytes(fname, resp.content)
                saved.append(fname)
            except Exception:
                continue
            time.sleep(0.35 + 0.35 * random.random())
        return saved, False

    def _save_state() -> None:
        _atomic_write_json(
            state_json,
            {
                "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "visited_listings": sorted(visited_listings),
                "visited_clutches": sorted(visited_clutches),
                "in_progress_clutches": in_progress_clutches,
            },
        )

    def _finalize_clutch(clutch_key: str, cobj: dict[str, Any]) -> None:
        members = cobj["members"]
        n_avail = sum(1 for m in members if m.get("state") == "available")
        n_sold = sum(1 for m in members if m.get("state") != "available")
        record = {
            "clutch_key": clutch_key,
            "clutch_id": cobj.get("clutch_id"),
            "seller": cobj.get("seller", ""),
            "seed_available_listing": cobj.get("seed_available_listing", ""),
            "sire": cobj.get("sire", {}),
            "dam": cobj.get("dam", {}),
            "n_members": len(members),
            "n_available": n_avail,
            "n_sold": n_sold,
            "has_siblings": len(members) >= 2,
            "members": members,
        }
        with clutches_jsonl.open("a", encoding="utf-8") as cf:
            cf.write(json.dumps(record) + "\n")
        visited_clutches.add(clutch_key)
        in_progress_clutches.pop(clutch_key, None)

    driver = make_standard_driver(headless=not args.no_headless)
    pages_loaded = 0
    clutches_added = 0
    stopped_early = False

    def _drain_clutch(clutch_key: str) -> bool:
        """Process remaining pending siblings for one in-progress clutch. Returns False if stopped early."""
        nonlocal pages_loaded, clutches_added, stopped_early
        cobj = in_progress_clutches[clutch_key]
        remaining: list[dict[str, Any]] = []
        pending_list = list(cobj.get("pending_siblings", []))
        for idx_s, sib in enumerate(pending_list):
            slid = str(sib["listing_id"])
            if slid in visited_listings:
                continue
            if pages_loaded >= args.max_pages:
                remaining = pending_list[idx_s:]
                stopped_early = True
                break
            surl = sib["url"]
            shtml, serr = fetch_html_polite(
                driver,
                surl,
                delay=args.delay,
                jitter=args.jitter,
                wait_selector='img[class^="thumbCarouselImage--"]',
                click_lineage_tab=False,
            )
            pages_loaded += 1
            if serr:
                if serr != "page_load_timeout":
                    print(f"[PASS 2 STOPPED CLEANLY] sibling={slid} reason={serr}. Flushing state.", flush=True)
                    remaining = pending_list[idx_s:]
                    stopped_early = True
                    break
                continue
            srec = parse_listing_page(shtml or "", surl)
            if not srec["genes"] and sib.get("card_traits"):
                srec["genes"] = _normalize_trait_list(sib["card_traits"])
            visited_listings.add(slid)
            s_imgs, s_reused = _download_listing_images(srec)
            _append_listing_row(clutch_key, srec, s_imgs, s_reused)
            cobj["members"].append({
                "listing_id": slid,
                "state": srec["state"],
                "genes": srec["genes"],
                "n_images": len(s_imgs),
            })

        if remaining:
            cobj["pending_siblings"] = remaining
            _save_state()
            return False

        _finalize_clutch(clutch_key, cobj)
        clutches_added += 1
        return True

    try:
        # 1. Resume any clutch interrupted in an earlier session first (lossless!)
        for ck in list(in_progress_clutches.keys()):
            if not _drain_clutch(ck):
                break

        # 2. Continue through available seed listings
        if not stopped_early:
            for seed_lid, seed_url in seeds:
                if pages_loaded >= args.max_pages:
                    print(f"[PASS 2 SESSION CAP] Reached --max-pages={args.max_pages}. Safe to resume later!", flush=True)
                    break
                if seed_lid in visited_listings:
                    continue

                html, err = fetch_html_polite(
                    driver,
                    seed_url,
                    delay=args.delay,
                    jitter=args.jitter,
                    wait_selector='img[class^="thumbCarouselImage--"]',
                    click_lineage_tab=True,
                )
                pages_loaded += 1
                if err:
                    if err != "page_load_timeout":
                        print(f"[PASS 2 STOPPED CLEANLY] seed={seed_lid} reason={err}. Flushing state.", flush=True)
                        break
                    continue

                seed_rec = parse_listing_page(html or "", seed_url)
                sibs = seed_rec["siblings"]
                member_ids = [seed_lid] + [str(s["listing_id"]) for s in sibs]
                clutch_key = make_stable_clutch_key(seed_rec["clutch_id"], member_ids, seed_rec["seller"])

                # Save seed listing itself
                visited_listings.add(seed_lid)
                seed_imgs, seed_reused = _download_listing_images(seed_rec)
                _append_listing_row(clutch_key, seed_rec, seed_imgs, seed_reused)

                if clutch_key not in visited_clutches and clutch_key not in in_progress_clutches:
                    in_progress_clutches[clutch_key] = {
                        "clutch_id": seed_rec["clutch_id"],
                        "seller": seed_rec["seller"],
                        "seed_available_listing": seed_lid,
                        "sire": seed_rec["sire"],
                        "dam": seed_rec["dam"],
                        "members": [{
                            "listing_id": seed_lid,
                            "state": seed_rec["state"],
                            "genes": seed_rec["genes"],
                            "n_images": len(seed_imgs),
                        }],
                        "pending_siblings": [
                            s for s in sibs[: args.max_siblings_per_clutch]
                            if str(s["listing_id"]) not in visited_listings
                        ],
                    }
                    _save_state()
                    ok = _drain_clutch(clutch_key)
                    if not ok:
                        break

                if clutches_added % 5 == 0 or pages_loaded % 25 == 0:
                    _save_state()
                    print(
                        f"  [PASS 2] pages={pages_loaded}/{args.max_pages} | clutches={len(visited_clutches):,} "
                        f"(+{clutches_added}) | listings={len(visited_listings):,} | "
                        f"last_clutch={clutch_key}",
                        flush=True,
                    )
    finally:
        _save_state()
        shard_writer.flush()
        try:
            driver.quit()
        except Exception:
            pass
    print(
        f"[PASS 2 DONE] pages_loaded={pages_loaded} | total_clutches={len(visited_clutches):,} | "
        f"in_progress={len(in_progress_clutches):,} | total_listings={len(visited_listings):,}",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["probe", "pass1", "pass2"], required=True)
    p.add_argument("--index-url", default=DEFAULT_INDEX_URL, help="Exact MorphMarket worldwide available + Has Lineage search URL.")
    p.add_argument("--out-dir", default="/content/drive/MyDrive/bp_runs/lineage_scrape")
    p.add_argument("--start-page", type=int, default=1)
    p.add_argument("--max-pages", type=int, default=300, help="Polite per-session page cap (default 300).")
    p.add_argument("--delay", type=float, default=8.0, help="Base polite delay between page loads in seconds.")
    p.add_argument("--jitter", type=float, default=4.0, help="Random jitter added to delay in seconds.")
    p.add_argument("--shard-size", type=int, default=500, help="512px JPEGs per Drive tar shard.")
    p.add_argument("--max-images-per-listing", type=int, default=4)
    p.add_argument("--max-siblings-per-clutch", type=int, default=12)
    p.add_argument("--skip-existing-images-csv", default=None, help="Optional CSV of already-owned listing URLs to skip re-downloading images.")
    p.add_argument("--metadata-only", action="store_true", help="Scrape clutch & sibling metadata without downloading images.")
    p.add_argument("--no-headless", action="store_true", help="Run visible Chrome (e.g. under Xvfb).")
    p.add_argument("--restart", action="store_true", help="Ignore prior resume state.")
    args = p.parse_args()

    if args.mode == "probe":
        run_probe(args)
    elif args.mode == "pass1":
        run_pass1(args)
    elif args.mode == "pass2":
        run_pass2(args)


if __name__ == "__main__":
    main()
