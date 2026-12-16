# Instructions for Claude in Chrome — MorphMarket Ball Python Sibling-Lineage Scrape

## 1. Mission & Context

We are building a **Clutch Screening & Sibling-Comparison ML dataset** for ball pythons (*Python regius*). Our existing dataset (`top37_clean_df.csv`, 186k photos) has individual listings but **no sibling/clutch groupings**.

Your job is to use the user's single local Chrome browser session (already logged into MorphMarket) to scrape **Ball Python listings that have structured Lineage / Sibling data** (~6k available, ~20k including sold), exporting **metadata + sibling graph links + high-resolution image URLs** as newline-delimited JSON (**JSONL**) strictly conforming to `schema.json`.

**Do NOT download image files inside Chrome.** Only record the high-resolution image URLs in JSONL — a local Python script (`validate_and_postprocess.py`) will validate the data, deduplicate against images we already own, and download any missing images separately.

---

## 2. Hard Rules (Read Before Doing Anything)

1. **Single tab, polite human pacing:**
   - Use **one tab** (no parallel fan-out tabs).
   - Wait **2.5–4.5 seconds** (with random jitter) between listing navigations and **4–6 seconds** between search-index pages.
2. **Zero Trait Contamination (Most Important Data Quality Rule!):**
   - MorphMarket reuses the exact same `/trait/<slug>` chip markup in **four different places** on a listing page: (a) the animal's own `Traits:` row, (b) Sire/Dam parent cards, (c) Sibling cards, and (d) `Similar Listings` / `More from this store` cards.
   - `own_traits_raw` MUST come **strictly** from this listing's own `Traits:` container — NEVER from parents, siblings, or similar listings.
   - `siblings` MUST come **strictly** from the **Lineage → Siblings** section — NEVER from `Similar Listings` or `More from this store`.
   - `image_urls` MUST come **strictly** from this listing's own main photo gallery/carousel — NEVER sibling or sidebar thumbnails.
3. **Keep raw trait strings intact (including `Het ...` tags):**
   - Record traits verbatim as displayed (e.g. `["Pastel", "Enchi", "Clown", "100% Het Piebald"]`). Do NOT strip `Het` tags — our local Python post-processor separates visual traits from recessive hets while keeping het tags for Mendelian clutch validation.
4. **No hallucinated fields:**
   - If a field is absent on the page (e.g., `price_usd` on a sold snake, `clutch_url`, `parents.sire`), set it to `null` (or `[]` for empty arrays) — never invent values.
   - Always use the in-page JS extractor (`browser_extractor_template.js`, refined in Phase 1) rather than manually transcribing URLs, IDs, or long descriptions.

---

## 3. Target Scope & Clutch-First BFS Strategy (Critical!)

### Why Clutch-First BFS Matters
If you scrape search-result pages sequentially and stop halfway, you end up with hundreds of **incomplete 1-baby clutches**, which are useless for sibling comparison.

Instead, use **Clutch-First BFS Expansion**:
1. Start on the MorphMarket Ball Pythons index filtered to **Has Lineage** (both `Available` and `Sold` via `state=any` when logged in; verify the exact filter URL in Phase 1).
2. Pick the next unvisited listing `L` on the index page and open it.
3. Extract `L`'s full JSON record (including its `siblings` list of `morphmarket_id`s and URLs). Mark `L` as visited.
4. **Before moving to the next search-index listing**, immediately visit every unvisited sibling URL listed in `L.siblings` (up to 15 siblings per clutch) and extract each sibling's full JSON record too!
   - If a sibling links to another unvisited sibling from the same clutch (same seller + same/nearby hatch date), visit that sibling as well.
   - Skip any `morphmarket_id` already in `visited_ids`.
5. Once the entire clutch is complete, return to the search index and pick the next unvisited listing.

**Result:** Even if the run pauses after 50 clutches, we get **50 complete, multi-baby clutches** rather than 300 scattered singletons!

### Priority Morphs (Optional Filter If Doing a Scoped Run First)
If the user asks for a targeted batch rather than all 20k listings, prioritize clutches whose listings include our hardest high-value subtle morphs in 3–5 gene stacks (from our benchmark):
- **Top priority subtle genes:** `Orange Dream`, `Yellow Belly`, `Fire`, `Vanilla`, `Red Stripe`, `Enchi`, `Pastel`, `Gravel`, `Asphalt`
- **High-value multi-gene bases:** `Clown`, `Piebald`, `Desert Ghost`, `Spotnose`, `Black Pastel`, `Cinnamon`, `Mojave`, `Lesser`, `Butter`, `Leopard`, `GHI`, `Hypo`, `Ultramel`, `Banana`, `Lavender Albino`, `Albino`, `Axanthic (VPI)`
- **Target clutch size:** Clutches with **$\ge 3$ siblings** (ideally 4–10 siblings) are highest value; still keep 2-sibling clutches if already encountered.

---

## 4. Three-Phase Execution Plan

### Phase 1 — Live DOM Recon & Selector Verification (5 Sample Listings — STOP FOR REVIEW!)
Before scraping in bulk:
1. Navigate to MorphMarket Ball Pythons (`https://www.morphmarket.com/all/c/reptiles/pythons/ball-pythons?state=any&view=grid&page=1` — or `/us/...` if redirected) and apply the **Lineage** filter in the UI.
   - Record the **exact resulting URL & query parameters** (both for `state=available` and `state=any`) and total result count shown.
2. Check whether listing pages embed structured JSON (e.g., `<script id="__NEXT_DATA__">`, GraphQL payload, or JSON-LD) that already contains traits, siblings, seller, and high-res image URLs cleanly without fragile CSS selectors.
3. Open **5 diverse listings** that have Lineage → Siblings:
   - At least 1 **available** multi-gene listing (3+ traits)
   - At least 1 **sold** listing
   - At least 1 listing with **multiple gallery photos** (verify high-res URL vs. thumbnail URL in `srcset`)
   - At least 1 listing that also displays **Sire/Dam** or a **Clutch ID / Clutch link**
   - At least 1 listing whose description mentions **RGI / shed testing / DNA testing** (if encountered quickly)
4. Inspect the live DOM against `dom_selectors_reference.md` and `browser_extractor_template.js`. Update any selectors in `browser_extractor_template.js` that differ from the live DOM (especially the **Lineage / Siblings** container, **Seller** link, **Description** block, and **High-Res Image URL** extraction).
5. Save/export:
   - `output/dom_recon_report.json` (verified search filter URL, exact live selectors used, whether embedded page JSON exists, any edge cases observed)
   - `output/pilot_5_listings.jsonl` (5 complete records validating against `schema.json`)
6. **STOP and show the user a quick summary** of the 5 extracted records (listing ID, own traits count, sibling count, image count, seller, birth, any warnings) so the user can confirm everything looks clean before Phase 2.

### Phase 2 — 50-Clutch Pilot Scrape (~200–350 Listings)
Once the user approves Phase 1:
1. Run the **Clutch-First BFS** loop starting from Page 1 of the verified Lineage index URL until **50 complete clutches** (each with $\ge 2$ scraped siblings) are collected.
2. Checkpoint/export every 10 clutches to `output/lineage_listings.jsonl` (JSONL format, 1 JSON object per line, UTF-8) and maintain `output/scrape_state.json` (`last_index_page`, `visited_ids`, `failed_urls`, `clutches_completed`).
3. Log failed/removed/404/no-photo listings cleanly in `output/scrape_failures.jsonl` (never crash the run on a single dead sibling link).
4. Stop at 50 clutches so the user can run `validate_and_postprocess.py` locally and verify 0 schema errors, clean clutch components, and high-res image reachability.

### Phase 3 — Scaled Single-Browser Scrape (Resumable Batches)
1. Load `visited_ids` and `last_index_page` from `output/scrape_state.json` / `output/lineage_listings.jsonl` so zero work is repeated.
2. Continue Clutch-First BFS in user-approved batches (e.g., 200–500 clutches per session — roughly 1,000–2,500 listings per session at polite pacing), checkpointing every 10 clutches.
3. Sweep `state=available` (~6k listings) first, then `state=sold` / `state=any` (~14k additional listings), skipping any `morphmarket_id` already collected.

---

## 5. Exact Output Format (`schema.json`)

Every line of `output/lineage_listings.jsonl` MUST be a single JSON object matching `schema.json` (see `example_record.jsonl` for concrete examples). Required top-level keys:
- `schema_version` (`"1.0"`)
- `scraped_at_utc` (ISO-8601 UTC string)
- `morphmarket_id` (digit string from `/ball-pythons/<id>`)
- `url` (canonical `https://www.morphmarket.com/...` URL)
- `listing_state` (`"available" | "sold" | "expired" | "unknown"`)
- `seller` (`{ "name", "handle", "url" }`)
- `clutch_id_native` (string or `null`) & `clutch_url` (string or `null`)
- `title` (string)
- `own_traits_raw` (array of strings — strictly THIS animal's `Traits:` container!)
- `sex` (`"male" | "female" | "mixed" | "unknown"`)
- `birth` (string or `null`)
- `origin` (string or `null`)
- `price_usd` (number or `null`)
- `image_urls` (array of high-res image URLs for THIS animal only)
- `siblings` (array of `{ "morphmarket_id", "url", "traits_raw", "thumbnail_url", "listing_state", "sex" }` strictly from Lineage → Siblings)
- `parents` (`{ "sire": {...}|null, "dam": {...}|null, "raw_lineage_parent_text": string|null }`)
- `description_text` (string or `null`)
- `genetic_test_signals` (`{ "has_structured_test_widget": bool, "raw_test_text": string|null }`)
- `scrape_meta` (`{ "discovered_from": "index"|"sibling_bfs", "index_page": int|null, "source_listing_id": string|null, "warnings": [string] }`)

---

## 6. If You Cannot Write Directly to Local Disk

If your Chrome extension sandbox cannot write directly to `scraper/claude_chrome_lineage_scrape/output/`:
- Accumulate records in memory / `localStorage` or `IndexedDB` on a scratch helper object (keyed by `morphmarket_id`) and trigger a browser Blob download of `lineage_listings_batch_NNN.jsonl` + `scrape_state.json` every 10 clutches (using `URL.createObjectURL(new Blob(...))` and a synthetic `<a download>` click).
- Tell the user the downloaded filenames so they can drop them straight into `scraper/claude_chrome_lineage_scrape/output/` and run `validate_and_postprocess.py` (which accepts multiple `.jsonl` files or a directory!).
