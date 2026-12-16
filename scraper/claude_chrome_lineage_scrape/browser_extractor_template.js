/**
 * MorphMarket Ball Python Lineage extractor — API-first (verified live 2026-12-15, Phase 1 recon).
 *
 * WHY API-FIRST: MorphMarket listing pages are now a React app. The old CSS hooks
 * (`labelValueContainer--*`, `thumbCarouselImage--*`, `salePrice--*`) no longer exist.
 * Every listing page instead loads ONE clean JSON payload from the same origin:
 *     GET /api/v1/listings/<id>/?order_initiator=buyer
 * and the index grid loads:
 *     GET /api/v1/listings/?category=bps&has_lineage=true&page=N&page_size=22&region=all&state=<for_sale|sold|any>&view=grid
 * This script reads those same payloads with the user's own session (single tab, polite
 * jittered pacing) and maps them to schema.json. Field provenance (each verified against
 * the rendered listing page in Phase 1 via verifyDom()):
 *   own_traits_raw   <- cached_traits[].name   (== chip text of the listing's own "Traits" row)
 *   siblings         <- siblings[]             (== cards in the "Siblings" strip; NEVER suggested_ads / "More From This Seller")
 *   clutch_id_native <- offspring_group.id     (clutch page /stores/<store>/offspring/<id>/)
 *   image_urls       <- images[].image         (original full-resolution upload, unsigned CDN URL)
 *   parents          <- sires[] / dams[]
 *   seller           <- owner.clean_name / store / owner.store_path
 *
 * Paste this whole file into the MorphMarket tab once per page load, then e.g.:
 *   await mmLineage.init('pilot5');                          // IndexedDB namespace (survives reloads)
 *   await mmLineage.scrapeListing(3874719, {discoveredFrom: 'recon'});
 *   mmLineage.verifyDom(record);                             // only while on that listing's own page
 *   mmLineage.startBFS({indexState: 'for_sale', maxClutches: 50});   // detached clutch-first BFS run
 *   await mmLineage.waitFor(45000);                          // poll progress
 *   await mmLineage.exportPending();                         // Blob download(s) of not-yet-exported records
 *   await mmLineage.exportRecords({batches: [2, 3], label: 'reexport'});   // re-download exported rows
 *
 * CHROME DOWNLOAD LIMITER (seen in Phase 2): Chrome allows ONE automatic download per tab; every
 * later one waits behind a "download multiple files" prompt (reloading the tab does not reset it),
 * and is cancelled when the tab navigates/closes. Rows are still marked exported in IndexedDB.
 * So: run each chunk in a FRESH tab with exportFailures:false (its final export is that tab's one
 * download), export failures / re-exports from further fresh tabs, and verify every file landed
 * locally. If the user clicks "Allow" on that prompt, later downloads are no longer held.
 *
 * Safety: read-only GETs only; stops immediately (and exports what it has) on HTTP 401/403/429,
 * a non-JSON/anti-bot challenge response, or mmLineage.stop(). Never solves challenges.
 */
(() => {
  const ORIGIN = 'https://www.morphmarket.com';
  const LISTING_PATH_RE = /\/c\/reptiles\/pythons\/ball-pythons\/(\d+)/;
  const SCHEMA_URL_RE = /^https:\/\/www\.morphmarket\.com\/.*\/c\/reptiles\/pythons\/ball-pythons\/[0-9]+\/?$/;
  const RGI_RE = /\bRGI\b|rare\s+genetics|shed[\s-]*test|dna[\s-]*test|genetic(?:ally)?[\s-]*test|lab[\s-]*test/i;
  const TEST_KEY_RE = /genetic_test|dna_test|test_result|lab_result|shed_test/i;
  const DB_PREFIX = 'mm_lineage_';

  const listingApi = id => `/api/v1/listings/${id}/?order_initiator=buyer`;
  const clutchApi = (store, id) => `/api/v1/stores/${encodeURIComponent(store)}/offspring_groups/${id}/`;
  const indexApi = (state, page, pageSize) => '/api/v1/listings/?' + new URLSearchParams({
    category: 'bps', has_lineage: 'true', page: String(page), page_size: String(pageSize),
    region: 'all', state, view: 'grid',
  }).toString();

  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const jitter = ([lo, hi]) => lo + Math.random() * (hi - lo);
  const nowIso = () => new Date().toISOString().replace(/\.\d{3}Z$/, 'Z');
  const abs = href => { if (!href) return null; try { return new URL(href, ORIGIN).href; } catch { return null; } };

  class StopError extends Error {}

  // ---------------------------------------------------------------- HTTP
  async function apiGet(path) {
    const r = await fetch(path, { credentials: 'include', headers: { Accept: 'application/json' } });
    if (r.status === 401) throw new StopError('http_401_login_required');
    if (r.status === 403) {
      // JSON 403 = this one listing is private/hidden -> per-listing failure.
      // HTML 403 (WAF/CDN block) or 3 JSON 403s in a row -> stop the run.
      if ((r.headers.get('content-type') || '').toLowerCase().includes('json')) {
        apiGet.forbiddenStreak = (apiGet.forbiddenStreak || 0) + 1;
        if (apiGet.forbiddenStreak >= 3) throw new StopError('http_403_repeated');
        return { status: 403, json: null };
      }
      throw new StopError('http_403_forbidden');
    }
    if (r.status === 429) throw new StopError('http_429_rate_limited');
    const ct = (r.headers.get('content-type') || '').toLowerCase();
    if (r.status === 404 || r.status === 410) return { status: r.status, json: null };
    if (!ct.includes('json')) {
      const t = (await r.text()).slice(0, 4000).toLowerCase();
      if (/just a moment|captcha|verify you are human|cf-challenge|challenge-platform/.test(t)) throw new StopError('anti_bot_challenge');
      if (/log ?in|sign ?in/.test(t)) throw new StopError('login_wall_html');
      throw new Error(`non_json_http_${r.status}`);
    }
    if (!r.ok) throw new Error(`http_${r.status}`);
    apiGet.forbiddenStreak = 0;
    return { status: r.status, json: await r.json() };
  }

  // ---------------------------------------------------------------- mapping
  function mapListingState(j) {
    if (j.is_sold || j.state === 'sold') return 'sold';
    if (j.is_on_hold || j.state === 'on_hold') return 'on_hold';
    if (j.is_expired || j.state === 'expired') return 'expired';
    if (j.state === 'for_sale') return 'available';
    return 'unknown';
  }
  function mapSiblingState(s) {
    if (s.is_sold || s.state === 'sold') return 'sold';
    if (s.is_on_hold || s.state === 'on_hold') return 'on_hold';
    if (s.is_not_for_sale || s.state === 'not_for_sale') return 'not_for_sale';
    if (s.is_expired || s.state === 'expired') return 'expired';
    if (s.state === 'for_sale') return 'available';
    return 'unknown';
  }
  function mapSex(s) {
    s = String(s || '').toLowerCase();
    return s === 'male' || s === 'female' || s === 'mixed' ? s : 'unknown';
  }
  const traitNames = arr => {
    const out = [];
    const seen = new Set();
    for (const t of arr || []) {
      const n = String(typeof t === 'string' ? t : (t && t.name) || '').trim();
      if (n && !seen.has(n)) { seen.add(n); out.push(n); }
    }
    return out;
  };
  const firstThumb = x => {
    if (!x) return null;
    if (Array.isArray(x.thumb_image) && x.thumb_image[0] && x.thumb_image[0].src) return x.thumb_image[0].src;
    if (x.image && typeof x.image === 'object') return x.image.image || x.image.url || null;
    if (typeof x.image === 'string') return x.image;
    if (x.best_detail_image) return x.best_detail_image.original_url || x.best_detail_image.url || null;
    return null;
  };

  function mapParent(p) {
    if (!p || typeof p !== 'object') return null;
    const path = p.path || p.share_url || p.url || p.public_url || null;
    const m = path ? String(path).match(LISTING_PATH_RE) : null;
    const rawId = p.id != null ? String(p.id) : (p.key != null ? String(p.key) : null);
    return {
      morphmarket_id: m ? m[1] : (rawId && /^\d+$/.test(rawId) ? rawId : null),
      url: path ? abs(String(path).replace(/[?#].*$/, '')) : null,
      name: (p.clean_title || p.title || p.name || p.title_display || null),
      traits_raw: traitNames(p.cached_traits || p.traits),
      thumbnail_url: firstThumb(p),
    };
  }

  function mapSibling(s) {
    const m = s.path ? String(s.path).match(LISTING_PATH_RE) : null;
    const id = s.id != null && /^\d+$/.test(String(s.id)) ? String(s.id) : (m ? m[1] : null);
    return {
      morphmarket_id: id,
      url: s.path ? abs(String(s.path).replace(/[?#].*$/, '')) : null,
      traits_raw: traitNames(s.cached_traits || s.traits),
      thumbnail_url: firstThumb(s),
      listing_state: mapSiblingState(s),
      sex: mapSex(s.sex),
    };
  }

  function findTestSignals(j) {
    for (const [k, v] of Object.entries(j)) {
      if (TEST_KEY_RE.test(k) && v && !(Array.isArray(v) && !v.length)) {
        return { has_structured_test_widget: true, raw_test_text: (typeof v === 'string' ? v : JSON.stringify(v)).slice(0, 500) };
      }
    }
    return { has_structured_test_widget: false, raw_test_text: null };
  }

  function buildRecord(j, meta = {}) {
    const warnings = [];
    const id = String(j.id);

    let url = null;
    if (j.share_url) { try { const u = new URL(j.share_url, ORIGIN); url = (u.origin + u.pathname).replace(/\/$/, ''); } catch { /* ignore */ } }
    if (!url || !SCHEMA_URL_RE.test(url) || (url.match(LISTING_PATH_RE) || [])[1] !== id) {
      url = meta.listingUrl && SCHEMA_URL_RE.test(meta.listingUrl) ? meta.listingUrl.replace(/\/$/, '') : `${ORIGIN}/us/c/reptiles/pythons/ball-pythons/${id}`;
    }
    if (j.category && j.category.id !== 2) warnings.push(`non_ball_python_category:${j.category && j.category.name}`);

    const listingState = mapListingState(j);
    if (listingState === 'unknown') warnings.push(`raw_state:${j.state}`);

    const owner = j.owner || {};
    const handle = j.store || owner.id || null;
    const seller = {
      name: owner.clean_name || j.store_name || handle || null,
      handle,
      url: owner.store_path ? abs(owner.store_path) : (handle ? `${ORIGIN}/stores/${handle}/` : null),
    };

    const og = j.offspring_group && typeof j.offspring_group === 'object' ? j.offspring_group : null;
    if (Array.isArray(j.offspring_groups) && j.offspring_groups.length > 1) warnings.push(`multiple_offspring_groups:${j.offspring_groups.length}`);

    const images = [];
    const seenImg = new Set();
    for (const im of j.images || []) {
      if (!im) continue;
      const u = im.image
        || (Array.isArray(im.x_large_image) && im.x_large_image.length ? im.x_large_image[im.x_large_image.length - 1].src : null)
        || (Array.isArray(im.urls) && im.urls.length ? im.urls[im.urls.length - 1].src : null);
      if (u && /^https?:\/\//i.test(u) && !seenImg.has(u)) { seenImg.add(u); images.push(u); }
    }
    if (!images.length) warnings.push('no_gallery_images');

    const siblings = [];
    const seenSib = new Set([id]);
    for (const s of j.siblings || []) {
      if (!s) continue;
      const ms = mapSibling(s);
      const key = ms.morphmarket_id || ms.url;
      if (!key || seenSib.has(key)) continue;
      seenSib.add(key);
      siblings.push(ms);
    }
    if (og && typeof og.siblings_count === 'number' && og.siblings_count - 1 > siblings.length) {
      warnings.push(`api_siblings_fewer_than_clutch_count:${siblings.length}_of_${og.siblings_count - 1}`);
    }

    const sires = (j.sires || []).map(mapParent).filter(Boolean);
    const dams = (j.dams || []).map(mapParent).filter(Boolean);
    if (sires.length > 1) warnings.push(`multiple_sires:${sires.length}`);
    if (dams.length > 1) warnings.push(`multiple_dams:${dams.length}`);
    if (j.private_dams_and_sires) warnings.push('parents_marked_private');
    const describe = ps => ps.map(p => [p.name, p.traits_raw.length ? `[${p.traits_raw.join(', ')}]` : null, p.morphmarket_id ? `#${p.morphmarket_id}` : null].filter(Boolean).join(' ')).join(' / ');
    const parentParts = [];
    if (sires.length) parentParts.push(`Sire: ${describe(sires)}`);
    if (dams.length) parentParts.push(`Dam: ${describe(dams)}`);

    let price = typeof j.usd_price === 'number' && Number.isFinite(j.usd_price) && j.usd_price > 0 ? j.usd_price : null;
    if (j.inquire_for_price) price = null;

    const desc = typeof j.desc === 'string' && j.desc.trim() ? j.desc : null;
    const ownTraits = traitNames(j.cached_traits);
    if (!ownTraits.length) warnings.push('no_own_traits');

    return {
      schema_version: '1.0',
      scraped_at_utc: nowIso(),
      morphmarket_id: id,
      url,
      listing_state: listingState,
      seller,
      clutch_id_native: og && og.id != null ? String(og.id) : null,
      clutch_url: og && og.public_url ? abs(og.public_url) : null,
      title: String(j.clean_title || j.title || '').trim(),
      own_traits_raw: ownTraits,
      sex: mapSex(j.sex),
      birth: (j.birth_date_display && String(j.birth_date_display).trim()) || null,
      origin: (j.item_origin_display && String(j.item_origin_display).trim()) || null,
      price_usd: price,
      image_urls: images,
      siblings,
      parents: { sire: sires[0] || null, dam: dams[0] || null, raw_lineage_parent_text: parentParts.length ? parentParts.join(' | ') : null },
      description_text: desc,
      genetic_test_signals: findTestSignals(j),
      scrape_meta: {
        discovered_from: meta.discoveredFrom || 'recon',
        index_page: Number.isInteger(meta.indexPage) && meta.indexPage >= 1 ? meta.indexPage : null,
        source_listing_id: meta.sourceListingId != null ? String(meta.sourceListingId) : null,
        warnings,
      },
    };
  }

  // ---------------------------------------------------------------- IndexedDB persistence
  let DB = null;
  let RUN = null;
  const reqP = r => new Promise((res, rej) => { r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error); });
  function openDb(run) {
    return new Promise((resolve, reject) => {
      const req = indexedDB.open(DB_PREFIX + run, 1);
      req.onupgradeneeded = () => {
        const d = req.result;
        if (!d.objectStoreNames.contains('records')) d.createObjectStore('records', { keyPath: 'id' });
        if (!d.objectStoreNames.contains('failures')) d.createObjectStore('failures', { keyPath: 'id' });
        if (!d.objectStoreNames.contains('kv')) d.createObjectStore('kv');
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  }
  const one = (store, mode, fn) => reqP(fn(DB.transaction(store, mode).objectStore(store)));
  const getAll = store => one(store, 'readonly', s => s.getAll());
  const getKeys = store => one(store, 'readonly', s => s.getAllKeys());
  const putRow = (store, row, key) => one(store, 'readwrite', s => (key === undefined ? s.put(row) : s.put(row, key)));
  async function getState() {
    return (await one('kv', 'readonly', s => s.get('state'))) || {
      run: RUN, seq: 0, batch_counter: 0, index_state: null, next_index_page: 1, last_index_page: null,
      clutches_completed: 0, singleton_seeds: 0, exports: [], stopped_reason: null, updated_at: null,
    };
  }
  async function putState(st) { st.updated_at = nowIso(); await putRow('kv', st, 'state'); }

  async function addRecord(rec) {
    const st = await getState();
    st.seq += 1;
    await putRow('records', { id: rec.morphmarket_id, seq: st.seq, batch: null, record: rec });
    await putState(st);
  }
  async function addFailure(id, reason, httpStatus, meta = {}) {
    const st = await getState();
    st.seq += 1;
    await putRow('failures', {
      id: String(id), seq: st.seq, batch: null,
      failure: {
        morphmarket_id: String(id), url: `${ORIGIN}/us/c/reptiles/pythons/ball-pythons/${id}`, reason, http_status: httpStatus || null,
        at_utc: nowIso(), discovered_from: meta.discoveredFrom || null, source_listing_id: meta.sourceListingId != null ? String(meta.sourceListingId) : null,
        index_page: meta.indexPage || null,
      },
    });
    await putState(st);
  }

  function download(name, text) {
    const blob = new Blob([text], { type: 'application/x-ndjson;charset=utf-8' });
    const href = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = href; a.download = name; a.style.display = 'none';
    document.body.appendChild(a); a.click();
    setTimeout(() => { URL.revokeObjectURL(href); a.remove(); }, 15000);
    return blob.size;
  }

  async function exportPending({ prefix = null, includeFailures = true } = {}) {
    const st = await getState();
    const recs = (await getAll('records')).filter(w => w.batch == null).sort((a, b) => a.seq - b.seq);
    const fails = includeFailures ? (await getAll('failures')).filter(w => w.batch == null).sort((a, b) => a.seq - b.seq) : [];
    if (!recs.length && !fails.length) return { batch: null, files: [] };
    st.batch_counter += 1;
    const n = String(st.batch_counter).padStart(3, '0');
    const stamp = nowIso().replace(/[-:]/g, '');
    const base = prefix || `mm_${RUN}`;
    const files = [];
    if (recs.length) {
      const name = `${base}_listings_batch_${n}_${stamp}.jsonl`;
      files.push({ name, rows: recs.length, bytes: download(name, recs.map(w => JSON.stringify(w.record)).join('\n') + '\n') });
    }
    if (fails.length) {
      await sleep(800);
      const name = `${base}_failures_batch_${n}_${stamp}.jsonl`;
      files.push({ name, rows: fails.length, bytes: download(name, fails.map(w => JSON.stringify(w.failure)).join('\n') + '\n') });
    }
    for (const w of recs) { w.batch = st.batch_counter; await putRow('records', w); }
    for (const w of fails) { w.batch = st.batch_counter; await putRow('failures', w); }
    st.exports.push({ batch: st.batch_counter, at_utc: nowIso(), files });
    await putState(st);
    return { batch: st.batch_counter, files };
  }

  // Re-download rows that are already marked exported (e.g. a checkpoint file Chrome's download
  // limiter held back) as ONE file, without touching batch markers. all:true = every row.
  // Merge locally with a dedupe on morphmarket_id.
  async function exportRecords({ batches = null, all = false, kind = 'listings', label = 'reexport', prefix = null } = {}) {
    const store = kind === 'failures' ? 'failures' : 'records';
    const want = Array.isArray(batches) ? new Set(batches.map(Number)) : null;
    const rows = (await getAll(store))
      .filter(w => all || (want ? want.has(w.batch) : w.batch == null))
      .sort((a, b) => a.seq - b.seq);
    if (!rows.length) return { files: [] };
    const name = `${prefix || `mm_${RUN}`}_${kind}_${label}_${nowIso().replace(/[-:]/g, '')}.jsonl`;
    const bytes = download(name, rows.map(w => JSON.stringify(store === 'failures' ? w.failure : w.record)).join('\n') + '\n');
    return { files: [{ name, rows: rows.length, bytes }] };
  }

  // ---------------------------------------------------------------- clutch enrichment
  // One request per clutch (cached): /api/v1/stores/<store>/offspring_groups/<id>/ lists every
  // offspring with ITS OWN trait chips -> fills siblings[].traits_raw and finds clutch members
  // missing from the listing's sibling strip (they are queued for BFS too).
  const clutchCache = new Map();
  let clutchDelayMs = [2500, 4500];
  async function getClutch(store, clutchId) {
    const key = String(clutchId);
    if (clutchCache.has(key)) return clutchCache.get(key);
    await sleep(jitter(clutchDelayMs));
    const entry = { ok: false, offspring: new Map(), childrenCount: null, error: null };
    try {
      const { status, json } = await apiGet(clutchApi(store, key));
      if (json && Array.isArray(json.offsprings)) {
        entry.ok = true;
        entry.childrenCount = json.children_count != null ? json.children_count : null;
        for (const o of json.offsprings) {
          const oid = String(o.key != null ? o.key : ((String(o.path || '').match(LISTING_PATH_RE) || [])[1] || ''));
          if (/^\d+$/.test(oid)) entry.offspring.set(oid, { traits: traitNames(o.traits), state: o.state, sex: o.sex });
        }
      } else entry.error = `no_offsprings_http_${status}`;
    } catch (e) {
      if (e instanceof StopError) throw e;
      entry.error = String((e && e.message) || e);
    }
    clutchCache.set(key, entry);
    return entry;
  }
  async function enrichFromClutch(rec) {
    if (!rec.clutch_id_native || !rec.seller.handle) return null;
    const c = await getClutch(rec.seller.handle, rec.clutch_id_native);
    const w = rec.scrape_meta.warnings;
    if (!c.ok) { w.push(`clutch_api_unavailable:${c.error}`); return c; }
    for (const s of rec.siblings) {
      const o = s.morphmarket_id ? c.offspring.get(s.morphmarket_id) : null;
      if (o) { if (!s.traits_raw.length && o.traits.length) s.traits_raw = o.traits.slice(); }
      else w.push(`sibling_not_in_clutch_api:${s.morphmarket_id}`);
    }
    const self = c.offspring.get(rec.morphmarket_id);
    if (!self) w.push('self_not_in_clutch_api');
    else if (JSON.stringify(self.traits) !== JSON.stringify(rec.own_traits_raw)) w.push('own_traits_differ_from_clutch_api');
    const listed = new Set(rec.siblings.map(s => s.morphmarket_id).concat([rec.morphmarket_id]));
    const extra = [...c.offspring.keys()].filter(k => !listed.has(k));
    if (extra.length) w.push(`clutch_api_extra_offspring:${extra.join('|')}`);
    return c;
  }

  // ---------------------------------------------------------------- scraping
  async function scrapeListing(id, meta = {}) {
    id = String(id);
    const { status, json } = await apiGet(listingApi(id));
    if (!json) { await addFailure(id, status === 403 ? 'forbidden_or_private' : 'removed_or_404', status, meta); return null; }
    const rec = buildRecord(json, meta);
    if (rec.morphmarket_id !== id) rec.scrape_meta.warnings.push(`requested_${id}_got_${rec.morphmarket_id}`);
    if (meta.enrichClutch !== false) await enrichFromClutch(rec);
    await addRecord(rec);
    return rec;
  }

  let stopFlag = false;
  const run = { running: false };

  async function runBFS(opts = {}) {
    const o = Object.assign({
      indexState: 'for_sale', maxClutches: 50, maxListings: 450, maxSiblingsPerClutch: 15,
      autoExportEveryClutches: 10, listingDelayMs: [2500, 4500], indexDelayMs: [4000, 6000],
      maxIndexPages: 1000, pageSize: 22, startPage: null,
      lane: 0, lanes: 1, // lanes>1: this tab takes pages startPage, startPage+lanes, ... (run one tab per lane)
    }, opts);
    stopFlag = false;
    Object.assign(run, {
      running: true, startedAt: nowIso(), opts: o, clutchesThisRun: 0, listingsThisRun: 0,
      failuresThisRun: 0, lastEvent: 'starting', stopReason: null, currentPage: null,
      lastIndexFirstKey: null,
    });
    const st = await getState();
    const visited = new Set([...(await getKeys('records')), ...(await getKeys('failures'))].map(String));
    const laneKey = o.lanes > 1 ? `lane_${o.indexState}_${o.lanes}_${o.lane}` : null;
    let page = (laneKey && st[laneKey]) || o.startPage || (st.index_state === o.indexState && st.next_index_page ? st.next_index_page : 1);
    st.index_state = o.indexState;
    st.stopped_reason = null;
    await putState(st);
    let clutchesSinceExport = 0;
    const budgetLeft = () => run.clutchesThisRun < o.maxClutches && run.listingsThisRun < o.maxListings && !stopFlag;

    let consecutiveErrors = 0;
    const scrapeOne = async (id, meta) => {
      if (o.lanes > 1) { // another lane's tab may have saved it already: skip without a request
        const prior = await one('records', 'readonly', s => s.get(String(id)));
        const priorFail = prior ? null : await one('failures', 'readonly', s => s.get(String(id)));
        if (prior || priorFail) { visited.add(String(id)); run.lastEvent = `skip_other_lane:${id}`; return prior && meta.discoveredFrom !== 'index' ? prior.record : null; }
      }
      await sleep(jitter(o.listingDelayMs));
      if (stopFlag) throw new StopError('stopped_by_user');
      let rec = null;
      for (let attempt = 1; ; attempt++) {
        try { rec = await scrapeListing(id, meta); consecutiveErrors = 0; break; } catch (e) {
          if (e instanceof StopError) throw e;
          if (attempt < 2) { await sleep(jitter([10000, 15000])); continue; } // one polite retry
          consecutiveErrors += 1;
          await addFailure(id, `error:${(e && e.message) || e}`, null, meta);
          if (consecutiveErrors >= 3) throw new StopError('repeated_errors');
          break;
        }
      }
      visited.add(String(id));
      if (rec) run.listingsThisRun += 1; else run.failuresThisRun += 1;
      run.lastEvent = `${meta.discoveredFrom}:${id}`;
      return rec;
    };

    try {
      outer: while (page <= o.maxIndexPages && budgetLeft()) {
        run.currentPage = page;
        await sleep(jitter(o.indexDelayMs));
        let json = null;
        for (let attempt = 1; ; attempt++) {
          try { ({ json } = await apiGet(indexApi(o.indexState, page, o.pageSize))); break; } catch (e) {
            if (e instanceof StopError || attempt >= 2) throw e;
            await sleep(jitter([10000, 15000]));
          }
        }
        const results = json && Array.isArray(json.results) ? json.results : [];
        // Past the end, the index API repeats the last page instead of returning an empty one,
        // so a page whose first key was already seen on an earlier page also means "exhausted".
        const firstKey = results.length ? String(results[0].key) : null;
        const repeated = firstKey != null && firstKey === run.lastIndexFirstKey;
        run.lastIndexFirstKey = firstKey;
        if (!results.length || repeated) {
          run.lastEvent = `index_exhausted_at_page_${page}`;
          const stx = await getState(); stx.index_exhausted = true; await putState(stx);
          break;
        }
        // Always re-read state before writing: `st` above is stale once records/clutches were added.
        const stp = await getState(); stp.last_index_page = Math.max(stp.last_index_page || 0, page); await putState(stp);
        for (const item of results) {
          const seedId = String(item.key != null ? item.key : (String(item.path || '').match(LISTING_PATH_RE) || [])[1] || '');
          if (!/^\d+$/.test(seedId) || visited.has(seedId)) continue;
          if (!budgetLeft()) break outer;
          const seed = await scrapeOne(seedId, { discoveredFrom: 'index', indexPage: page, listingUrl: item.path });
          if (!seed) continue;
          let members = 1;
          const clutchId = seed.clutch_id_native;
          const clutchIds = clutchId && clutchCache.get(clutchId) && clutchCache.get(clutchId).ok ? [...clutchCache.get(clutchId).offspring.keys()] : [];
          const queue = [...new Set(seed.siblings.map(s => s.morphmarket_id).concat(clutchIds))]
            .filter(x => x && x !== seed.morphmarket_id && !visited.has(x)).map(x => [x, seed.morphmarket_id]);
          const queued = new Set(queue.map(q => q[0]));
          let sibVisits = 0;
          while (queue.length && sibVisits < o.maxSiblingsPerClutch) {
            const [sid, src] = queue.shift();
            if (visited.has(sid)) continue;
            const rec = await scrapeOne(sid, { discoveredFrom: 'sibling_bfs', indexPage: page, sourceListingId: src });
            sibVisits += 1;
            if (!rec) continue;
            members += 1;
            if (clutchId && rec.clutch_id_native && rec.clutch_id_native !== clutchId) {
              rec.scrape_meta.warnings.push(`sibling_in_different_clutch:${rec.clutch_id_native}_vs_${clutchId}`);
              continue;
            }
            for (const s of rec.siblings) {
              if (s.morphmarket_id && !visited.has(s.morphmarket_id) && !queued.has(s.morphmarket_id)) {
                queued.add(s.morphmarket_id);
                queue.push([s.morphmarket_id, rec.morphmarket_id]);
              }
            }
          }
          const st2 = await getState();
          if (members >= 2) { st2.clutches_completed += 1; run.clutchesThisRun += 1; clutchesSinceExport += 1; }
          else st2.singleton_seeds += 1;
          await putState(st2);
          if (clutchesSinceExport >= o.autoExportEveryClutches) { await exportPending(); clutchesSinceExport = 0; }
        }
        page += o.lanes > 1 ? o.lanes : 1;
        const st3 = await getState();
        if (laneKey) st3[laneKey] = page; else st3.next_index_page = page;
        await putState(st3);
      }
      if (!run.stopReason) run.stopReason = stopFlag ? 'stopped_by_user' : (budgetLeft() ? run.lastEvent : 'batch_budget_reached');
    } catch (e) {
      run.stopReason = e instanceof StopError ? e.message : `error:${(e && e.message) || e}`;
    } finally {
      try {
        const st4 = await getState();
        st4.stopped_reason = run.stopReason;
        await putState(st4);
        // exportFailures:false keeps each chunk to ONE download (Chrome prompts on a 2nd automatic
        // download per page load); export failures once at the end instead.
        if (o.finalExport !== false) run.finalExport = await exportPending({ includeFailures: o.exportFailures !== false });
      } catch (e2) { run.exportError = String(e2 && e2.message || e2); }
      run.running = false;
      run.finishedAt = nowIso();
    }
    return status();
  }

  async function status() {
    const st = await getState();
    const recs = await getAll('records');
    const fails = await getKeys('failures');
    return {
      run: RUN, running: !!run.running, stopReason: run.stopReason || null, lastEvent: run.lastEvent || null,
      currentPage: run.currentPage || null, clutchesThisRun: run.clutchesThisRun || 0, listingsThisRun: run.listingsThisRun || 0,
      failuresThisRun: run.failuresThisRun || 0, totalRecords: recs.length, unexported: recs.filter(w => w.batch == null).length,
      totalFailures: fails.length, clutches_completed: st.clutches_completed, singleton_seeds: st.singleton_seeds,
      index_state: st.index_state, next_index_page: st.next_index_page, last_index_page: st.last_index_page,
      exports: st.exports.slice(-3).map(e => ({ batch: e.batch, files: e.files.map(f => `${f.name} (${f.rows} rows)`) })),
    };
  }

  async function waitFor(ms = 45000) {
    const t0 = Date.now();
    while (run.running && Date.now() - t0 < ms) await sleep(1000);
    return status();
  }

  // ---------------------------------------------------------------- DOM cross-check (Phase 1)
  function verifyDom(rec) {
    const here = (location.pathname.match(LISTING_PATH_RE) || [])[1];
    const out = { id: rec.morphmarket_id, on_page: here === rec.morphmarket_id };
    if (!out.on_page) return out;
    const rowLabel = re => Array.from(document.querySelectorAll('div[class*="row--"]'))
      .find(e => e.children.length >= 2 && re.test((e.children[0].textContent || '').trim()));
    const traitsRow = rowLabel(/^Traits$/i);
    out.dom_traits = traitsRow ? Array.from(traitsRow.querySelectorAll('a[href*="/trait/"]')).map(a => (a.textContent || '').trim()).filter(Boolean) : null;
    out.traits_match = out.dom_traits ? JSON.stringify(out.dom_traits) === JSON.stringify(rec.own_traits_raw) : null;
    for (const [k, re] of [['dom_sex', /^Sex$/i], ['dom_origin', /^Origin$/i], ['dom_birth', /^(Birth|Born|Birth Date|Hatch Date|Hatched)$/i]]) {
      const row = rowLabel(re);
      out[k] = row ? (row.children[row.children.length - 1].textContent || '').trim() : null;
    }
    const sibH = Array.from(document.querySelectorAll('h2')).find(h => /^Siblings$/i.test((h.textContent || '').trim()));
    let box = sibH ? sibH.parentElement : null;
    for (let i = 0; i < 4 && box && !box.querySelector('a[href*="/ball-pythons/"]'); i++) box = box.parentElement;
    const domSib = box ? Array.from(new Set(Array.from(box.querySelectorAll('a[href]'))
      .map(a => ((a.getAttribute('href') || '').match(LISTING_PATH_RE) || [])[1]).filter(Boolean))) : [];
    const apiSib = new Set(rec.siblings.map(s => s.morphmarket_id));
    out.dom_sibling_cards = domSib.length;
    out.api_siblings = rec.siblings.length;
    out.dom_siblings_all_in_api = domSib.every(x => apiSib.has(x));
    out.dom_siblings_missing_from_api = domSib.filter(x => !apiSib.has(x));
    out.other_strips_excluded = Array.from(document.querySelectorAll('h2')).map(h => (h.textContent || '').trim())
      .filter(t => /more from this seller|similar|you may also like|recommended/i.test(t));
    const bases = rec.image_urls.map(u => (u.split('/').pop() || '').replace(/\.[a-z0-9]+$/i, ''));
    out.api_images = bases.length;
    out.dom_gallery_images_found = bases.filter(b => b && document.querySelector(`img[src*="${CSS.escape(b)}"], source[srcset*="${CSS.escape(b)}"]`)).length;
    // Parent cards render in the right-hand "Animal ID / Registry ID" panel under a "Lineage" row
    // with sex icons (no "Sire"/"Dam" words), so compare by listing id instead of label text.
    const pageIds = new Set(Array.from(document.querySelectorAll('a[href]'))
      .map(a => ((a.getAttribute('href') || '').match(LISTING_PATH_RE) || [])[1]).filter(Boolean));
    out.api_has_sire = !!rec.parents.sire;
    out.api_has_dam = !!rec.parents.dam;
    out.dom_links_to_sire = rec.parents.sire && rec.parents.sire.morphmarket_id ? pageIds.has(rec.parents.sire.morphmarket_id) : null;
    out.dom_links_to_dam = rec.parents.dam && rec.parents.dam.morphmarket_id ? pageIds.has(rec.parents.dam.morphmarket_id) : null;
    // NOTE: no structured genetic-test widget exists in the listing API or page (Phase 1); a page-text
    // search is useless because the site nav always contains "Genetic Testing". RGI/shed-test
    // mentions are tagged offline from description_text by validate_and_postprocess.py.
    const h1 = document.querySelector('h1');
    out.title_match = !!h1 && (h1.textContent || '').trim() === rec.title;
    out.description_rgi_mention = RGI_RE.test(rec.description_text || '');
    return out;
  }

  // Compact recon probe (no persistence)
  async function probe(id) {
    const { status, json: j } = await apiGet(listingApi(id));
    if (!j) return { id: String(id), status };
    const parentKeys = (j.sires && j.sires[0]) ? Object.keys(j.sires[0]) : ((j.dams && j.dams[0]) ? Object.keys(j.dams[0]) : null);
    return {
      id: String(j.id), state: j.state, nTraits: (j.cached_traits || []).length, nImages: (j.images || []).length,
      nSiblings: (j.siblings || []).length, clutchCount: j.offspring_group ? j.offspring_group.siblings_count : null,
      nSires: (j.sires || []).length, nDams: (j.dams || []).length, privateParents: !!j.private_dams_and_sires,
      parentKeys, rgi: RGI_RE.test(j.desc || ''), testKeys: Object.keys(j).filter(k => TEST_KEY_RE.test(k)),
    };
  }

  window.mmLineage = {
    async init(runName) { RUN = String(runName || 'main'); DB = await openDb(RUN); return status(); },
    buildRecord, scrapeListing, verifyDom, probe, exportPending, exportRecords, status, waitFor,
    startBFS(opts) { if (run.running) return 'already running'; if (opts && opts.listingDelayMs) clutchDelayMs = opts.listingDelayMs; runBFS(opts); return 'started'; },
    stop() { stopFlag = true; return 'stop requested'; },
    async getRecord(id) { const w = await one('records', 'readonly', s => s.get(String(id))); return w ? w.record : null; },
    async listRecordIds() { return (await getAll('records')).sort((a, b) => a.seq - b.seq).map(w => w.id); },
  };
  console.log('[mmLineage] loaded');
})();
