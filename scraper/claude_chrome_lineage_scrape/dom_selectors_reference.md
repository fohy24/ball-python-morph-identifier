# MorphMarket DOM Selectors & Known Pitfalls Reference

> **Phase 1 live verification (2026-12-15) — read this first.** Listing pages are now a React app and the
> listing-page selectors in section 2 (`labelValueContainer--*`, `thumbCarouselImage--*`, `salePrice--*`,
> `animalTitle--*`) match **0 elements**. The page loads clean JSON instead, which `browser_extractor_template.js`
> now uses (verified field-by-field against the rendered page for 5 listings):
> - Listing: `GET /api/v1/listings/<id>/?order_initiator=buyer` → `cached_traits`, `siblings`, `offspring_group`, `sires`/`dams`, `images`, `owner`, `desc`, `usd_price`, `state`.
> - Index: `GET /api/v1/listings/?category=bps&has_lineage=true&page=N&page_size=22&region=all&state=for_sale|sold|any&view=grid` (`results[].key` = listing id).
> - Clutch: `GET /api/v1/stores/<store>/offspring_groups/<id>/` → every offspring with its own traits.
> - The availability value is `state=for_sale` (not `available`); the lineage filter is `has_lineage=true`. `state=any`/`sold` need login.
> - Still-valid DOM hooks (for cross-checks only): `a[class^="animalCard--"]` (index), `div[class*="row--"]` labelled `Traits`/`Sex`/`Origin`/`Birth`, `h2` "Siblings" strip, `a[href*="/offspring/"]`.
> Full details: `output/dom_recon_report.json`.

Everything below is distilled directly from this repo's working scrapers (`scraper/rescrape_images.py` and `scraper/rescrape_urls.py`). **Verify every selector live during Phase 1** — MorphMarket rotates CSS-in-JS hash suffixes on deploys.

---

## 1. Golden Rule: Never Hardcode `--<hash>` Class Suffixes

MorphMarket uses CSS Modules / CSS-in-JS classes such as `thumbCarouselImage--QhAGV` or `chipLabel--xYz12`. The 5-character suffix rotates across deploys.

Always match by **prefix**:
- CSS: `[class^="thumbCarouselImage--"]` or `[class*="chipLabel--"]`
- Regex: `/^thumbCarouselImage--/`

---

## 2. Known Working Selectors (from `scraper/rescrape_images.py` & `rescrape_urls.py`)

| Target | Known Pattern | Notes / Pitfalls |
|---|---|---|
| **Index URL (All Active + Sold)** | `https://www.morphmarket.com/all/c/reptiles/pythons/ball-pythons?state=any&view=grid&page={page}` | Requires logged-in Chrome session for `state=any` (sold + available). In Phase 1, toggle the **Lineage** filter in the sidebar and record the exact added query param (e.g. `has_lineage=true` or similar). |
| **Index Animal Cards** | `a[class^="animalCard--"]` | Extract `href` matching `/c/reptiles/pythons/ball-pythons/\d+`. |
| **Listing Title** | `h1[class^="animalTitle--"]` | Fallback to main `h1`. |
| **Key-Value Info Rows** | `div[class^="labelValueContainer--"]` containing `<b>Traits:</b>`, `<b>Sex:</b>`, `<b>Birth:</b>`, `<b>Clutch:</b>`, etc. | **Most reliable anchor on the page!** Scope `own_traits_raw`, `sex`, and `birth` strictly inside their matching `labelValueContainer--*` row. |
| **Own Trait Chips** | Inside `Traits:` `labelValueContainer--*`: `a[href*="/c/reptiles/pythons/ball-pythons/trait/"] span[class*="chipLabel--"]` | **CRITICAL:** Do NOT query `a[href*="/trait/"]` across the whole `document` — that pulls Sire, Dam, Sibling, and Similar-Listing traits and contaminates the baby's label! |
| **Sex Icon** | Inside `Sex:` `labelValueContainer--*`: `i.fa-mars` / `svg.fa-mars` (`male`), `fa-venus` (`female`), `fa-venus-mars` (`mixed`) | Sidebar/related cards also have FontAwesome sex icons — only read inside the `Sex:` row. |
| **Birth Date** | Inside `Birth:` `labelValueContainer--*`: `span` text | Keep verbatim (`"July 2025"`, `"2025"`, etc.) — helps verify true clutchmates! |
| **Origin Badge** | `span[class^="warning--"]`, `span[class^="success--"]`, `span[class^="danger--"]` | Typically `"Self Produced"`, `"Captive Bred"`, `"Captive Hatched/Born"`. |
| **Price** | `h1[class^="salePrice--"]` (fallback `[class*="price--" i]`) | MorphMarket formats prices as `"US$\u00a03,500.00"` (non-breaking space `\u00a0`). Strip currency & commas; set `null` if `"Sold"` / `"Inquire"` / missing. |
| **Main Gallery Images** | `img[class^="thumbCarouselImage--"]` (`srcset` / `src`) or main carousel `<picture> <source srcset>` | **Check resolution in Phase 1!** In `srcset` (`url1 1x, url2 2x` or `url1 320w, url2 1420w`), pick the **highest resolution URL** (largest `w`/`x` descriptor, or inspect the main large carousel `<img>` rather than tiny thumbnails). Never grab images from Sibling or Similar-Listing sections! |

---

## 3. Sections Claude MUST Verify Live in Phase 1

These fields were NOT extracted by the older `rescrape_images.py` (in fact, the old scraper intentionally skipped them!) — inspect 5 live pages in Phase 1 and record exact selectors in `output/dom_recon_report.json`:

1. **Lineage Filter URL Parameter:**
   - What exact URL query param appears when toggling Lineage on `/all/c/reptiles/pythons/ball-pythons?state=any&view=grid`?
2. **Lineage → Siblings Container:**
   - Find the exact heading (`Lineage`, `Siblings`, `Clutchmates`) and its enclosing `<section>` / `<div>`.
   - Verify whether sibling cards link to `/c/reptiles/pythons/ball-pythons/<id>` (for listed siblings) OR `/stores/<seller>/animals/...` / non-clickable Animal Manager cards (for unlisted/holdback siblings — note if `url` is `null` on holdbacks!).
   - Verify how to distinguish **Lineage → Siblings** from **Sire / Dam** cards and from **Similar Listings / More from this Store** (which MUST be excluded!).
   - Check if there is a `"Show all siblings"` / `"View more"` button or horizontal carousel pagination inside the Siblings block that hides siblings beyond the first 4–6 cards!
3. **Seller / Store Link:**
   - Usually an `<a href="/stores/<handle>/">` near the top right / seller card. Record `name`, `handle`, and `url`.
4. **Description Block:**
   - Exact selector for the seller's free-text description (`Description` heading / paragraph block), so we capture verbatim text cleanly without nav/footer noise.
5. **Listing State (`available` vs. `sold` vs. `on_hold` vs. `expired`):**
   - Check the exact DOM badge/banner when a listing is `Sold`, `On Hold`, or `Expired`.
6. **Embedded JSON Shortcut (High-Value Recon Check!):**
   - Check `document.getElementById('__NEXT_DATA__')`, `window.__INITIAL_STATE__`, or `<script type="application/ld+json">` on a live listing page. If MorphMarket already hydrates the full listing + sibling array as clean JSON in the DOM, extracting from that JSON (verified against rendered HTML) is cleaner and immune to CSS class renames!

---

## 4. Known Data Quality Edge Cases in MorphMarket

- **Visual "Het" Morphs (NOT silent recessive carriers):** `Het Red Axanthic`, `Het Daddy`, and `Het Russo` are visual morphs whose canonical names start with `"Het "`. Keep ALL trait strings verbatim in `own_traits_raw` — `validate_and_postprocess.py` handles the whitelist automatically.
- **Non-snake images:** Occasionally a listing's gallery contains a screenshot of a price list or an RGI shed-test envelope photo. Record all gallery image URLs faithfully (do not try to filter images manually in Chrome — our downstream `BiRefNet` mask pipeline flags non-snake images automatically!).
- **Biologically impossible combos:** If a page ever appears to have `Normal` alongside visual morphs, or both `Pastel` and `Super Pastel`, double-check that your trait selector did NOT leak out of the `Traits:` container into Sire/Dam/Siblings!
