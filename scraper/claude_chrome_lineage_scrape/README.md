# MorphMarket Ball Python Sibling-Lineage Scrape — Handoff Folder for Claude in Chrome

This folder contains everything **Claude in Chrome** needs to run a clean, polite, single-browser MorphMarket lineage scrape on your local machine — plus a local Python validator to turn the exported JSONL into clean sibling-clutch groups for model training and evaluation.

## Contents

| File | Purpose |
|---|---|
| `PROMPT_FOR_CLAUDE.md` | **Start here.** Complete, copy-paste-ready instructions, politeness/CAPTCHA rules, 3-phase workflow (DOM recon → 50-clutch pilot → scaled run), and clutch-first BFS strategy for Claude in Chrome. |
| `schema.json` | Strict JSON Schema (Draft 2020-12) for every listing record exported to `output/lineage_listings.jsonl`. |
| `example_record.jsonl` | Two valid concrete sample records (available + sold siblings from one clutch) showing exact formatting. |
| `dom_selectors_reference.md` | Verified MorphMarket DOM patterns and pitfalls carried over from `scraper/rescrape_images.py` and `scraper/rescrape_urls.py` (rotating CSS-in-JS hashes, strict trait scoping, `srcset` high-res images). |
| `browser_extractor_template.js` | Read-only in-page JavaScript extractor Claude can verify/refine during Phase 1 and run on listing tabs to guarantee zero-typo JSON extraction matching `schema.json`. |
| `merge_batches.py` | Merges the batch files Chrome downloads into `output/batches/` into `lineage_listings.jsonl`, `scrape_failures.jsonl` and `scrape_state.json` (dedupes overlapping re-exports). |
| `validate_and_postprocess.py` | Local Python script you run after Claude finishes: validates schema, builds canonical `clutch_id` connected components, separates visual vs. het traits, tags passive RGI/shed-test mentions, and checks overlap with existing `data/top37_clean_df.csv` images. |
| `output/` | Destination folder for `dom_recon_report.json`, `lineage_listings.jsonl`, and post-processed clutch tables (ignored by git via `output/.gitignore`). |

## How to Use

1. **Log into MorphMarket** in your local Chrome browser (required for `state=any` to include both ~6k available and ~14k sold lineage listings).
2. **Give this folder to Claude in Chrome:**
   - If using Claude Desktop / Claude Code connected to Chrome: point it to `scraper/claude_chrome_lineage_scrape/PROMPT_FOR_CLAUDE.md` and tell it to read the files in this folder.
   - If using the standalone Claude in Chrome extension sidebar: paste the contents of `PROMPT_FOR_CLAUDE.md` (and `schema.json` + `dom_selectors_reference.md` if needed).
3. **Review Phase 1 (DOM Recon) before scaling:** Claude will inspect 5 diverse lineage listings and verify exact live selectors first.
4. **Validate outputs locally after Phase 2 (50-clutch pilot) and Phase 3 (full batch):**
   ```powershell
   .venv\Scripts\python.exe scraper\claude_chrome_lineage_scrape\validate_and_postprocess.py `
       --input scraper\claude_chrome_lineage_scrape\output\lineage_listings.jsonl `
       --out-dir scraper\claude_chrome_lineage_scrape\output\processed
   ```
   *(When records arrive as Chrome downloads, move the `mm_<run>_*.jsonl` files into `output\batches\` and merge them first; take the `--browser-state` counters from `await mmLineage.status()` in the scraping tab:)*
   ```powershell
   .venv\Scripts\python.exe scraper\claude_chrome_lineage_scrape\merge_batches.py `
       --batches scraper\claude_chrome_lineage_scrape\output\batches `
       --out-dir scraper\claude_chrome_lineage_scrape\output `
       --browser-state '{"run": "main", "index_state": "for_sale", "last_index_page": 7, "next_index_page": 7, "clutches_completed": 50}'
   ```
   Chrome allows one automatic download per tab, so run each chunk in a fresh tab (see the header of `browser_extractor_template.js`).
