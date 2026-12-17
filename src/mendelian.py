"""Exact Mendelian genetics engine, Bayesian posterior updater, and clutch screening.

Uses the 37-morph taxonomy and confirmed Mendelian allelic complexes bundled in
`unsupervised_genetics/morph_genetics_metadata.json` to:
  1. Compute exact Mendelian offspring visual probabilities P(morph | Sire, Dam)
     across recessive loci, incomplete-dominant / dominant loci, the Pastel /
     Super Pastel dosage locus, and all 5 multi-allelic complexes (BEL, EDNRB2,
     8-Ball, BlEL, Spider with homozygous-Spider lethality).
  2. Apply post-hoc Platt calibration + Bayesian prior adjustment to v3 logits
     (zero retraining required!) to both eliminate biologically impossible genes
     and boost accuracy on rare morphs whose within-clutch prior is 25%–100%.
  3. Rank 2–10 sibling hatchlings in a clutch to identify likely extra-gene
     anomalies for prioritized lab sequencing, including a Null-Clutch uniformity
     indicator and exact Mendelian expected-count guidance.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_METADATA_PATH = str(_REPO_ROOT / "unsupervised_genetics" / "morph_genetics_metadata.json")
DEFAULT_CALIBRATION_PATH = str(_REPO_ROOT / "src" / "v3_calibration.json")

# Recessive morphs across Top-37 (8) and Top-60 (12) vocabularies
RECESSIVE_MORPHS: tuple[str, ...] = (
    "Albino",
    "Axanthic (TSK)",
    "Axanthic (VPI)",
    "Clown",
    "Desert Ghost",
    "Genetic Stripe",
    "Hypo",
    "Lavender Albino",
    "Piebald",
    "Puzzle",
    "Sunset",
    "Ultramel",
)

# Canonical single-mutation aliases normalized to one model class
MORPH_ALIASES: dict[str, str] = {
    "Coral Glow": "Banana",
    "Super Coral Glow": "Super Banana",
}

# Explicit 1-copy <-> 2-copy (Super) dosage loci when both appear as labels
DOSAGE_SUPER_PAIRS: tuple[tuple[str, str], ...] = (
    ("Pastel", "Super Pastel"),
    ("Orange Dream", "Super Orange Dream"),
    ("Enchi", "Super Enchi"),
    ("Yellow Belly", "Super Yellow Belly"),
)

# Multi-allelic complexes (exact 2x2 diploid Punnett square per complex!)
MULTI_ALLELIC_COMPLEXES: dict[str, tuple[str, ...]] = {
    "BEL (Blue-Eyed Leucistic)": (
        "Lesser", "Butter", "Mojave", "Special", "Phantom", "Bamboo", "Mystic", "Russo",
    ),
    "Yellowbelly (EDNRB2)": ("Yellow Belly", "Gravel", "Asphalt", "Specter"),
    "8-Ball": ("Black Pastel", "Cinnamon", "Het Red Axanthic"),
    "BlEL (Black-Eyed Leucistic)": ("Fire", "Vanilla"),
    "Spider": (
        "Spider", "Spotnose", "Black Head", "Chocolate", "Cypress",
        "Champagne", "Hidden Gene Woma", "Wookie",
    ),
    "Acid": ("Acid", "Confusion"),
    "Calico / Sugar": ("Calico", "Sugar"),
}

# Morphs that are visually near-identical twins at the same locus
# (Butter/Lesser are genetically distinct per RGI, kept as separate classes)
VISUAL_TWIN_GROUPS: tuple[tuple[str, ...], ...] = (
    ("Lesser", "Butter"),
    ("Black Pastel", "Cinnamon"),
    ("Fire", "Vanilla"),
    ("Yellow Belly", "Gravel", "Asphalt", "Specter"),
    ("Calico", "Sugar"),
)

# Morphs with homozygous-lethal super forms (Spider complex lethals)
HOMOZYGOUS_LETHAL: frozenset[str] = frozenset({"Spider", "Champagne", "Hidden Gene Woma"})

# Subtle morphs in 3->4 / 4->5 gene stacks (from empirical clutch benchmark)
SUBTLE_STACK_MORPHS: frozenset[str] = frozenset({
    "Orange Dream", "Yellow Belly", "Red Stripe", "Fire", "Vanilla", "Asphalt", "Gravel",
    "Specter", "Blade", "Special", "Russo", "Het Red Axanthic",
})

# Morphs that can be passed as homozygous ("Super") by a parent in addition to explicit Super classes
INCOMPLETE_DOM_SUPER_ELIGIBLE: tuple[str, ...] = (
    "Yellow Belly", "Enchi", "Leopard", "Orange Dream", "Fire", "Mojave",
    "Spotnose", "Banana", "Black Pastel", "GHI", "Lesser", "Cinnamon",
    "Red Stripe", "Black Head", "Chocolate", "Cypress", "Vanilla", "Gravel",
    "Butter", "Asphalt", "Calico", "Stranger", "Hurricane", "Mahogany",
    "Special", "Phantom", "Lace", "Blade", "Confusion", "Bamboo", "Wookie",
    "Mystic", "Het Red Axanthic", "Specter", "Acid", "Bongo", "Russo", "Sugar",
)


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _logit(p: np.ndarray | float, eps: float = 1e-5) -> np.ndarray | float:
    pc = np.clip(p, eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def compute_mendelian_offspring_priors(
    labels: Sequence[str],
    sire_visual: Sequence[str] = (),
    sire_hets: Sequence[str] = (),
    sire_supers: Sequence[str] = (),
    dam_visual: Sequence[str] = (),
    dam_hets: Sequence[str] = (),
    dam_supers: Sequence[str] = (),
) -> dict[str, Any]:
    """Compute exact Mendelian visual priors P(morph=1 | Sire, Dam) for all 37 labels.

    Returns a dict with:
      - priors: {label: float in [0, 1]} exact visual probability per morph
      - guaranteed: list of morphs with prior == 1.0
      - segregating: list of morphs with 0 < prior < 1.0 (the candidate genes to test!)
      - impossible: list of morphs with prior == 0.0
      - possible_hets: {recessive_morph: het_prob_among_non_visuals}
      - warnings: list of biological validation notes (e.g. >2 alleles in one complex)
    """
    label_set = set(labels)
    sv = {MORPH_ALIASES.get(m, m) for m in sire_visual if MORPH_ALIASES.get(m, m) in label_set and m != "Normal"}
    dv = {MORPH_ALIASES.get(m, m) for m in dam_visual if MORPH_ALIASES.get(m, m) in label_set and m != "Normal"}
    sh = {m for m in sire_hets if m in RECESSIVE_MORPHS}
    dh = {m for m in dam_hets if m in RECESSIVE_MORPHS}
    ss = {MORPH_ALIASES.get(m, m) for m in sire_supers if MORPH_ALIASES.get(m, m) in label_set and MORPH_ALIASES.get(m, m) not in HOMOZYGOUS_LETHAL}
    ds = {MORPH_ALIASES.get(m, m) for m in dam_supers if MORPH_ALIASES.get(m, m) in label_set and MORPH_ALIASES.get(m, m) not in HOMOZYGOUS_LETHAL}

    # If a caller passes "Super Banana" / "Super Coral Glow" in visual (not a standalone class),
    # promote its base morph into homozygous-super flags when eligible.
    for raw_list, sup_set in ((sire_visual, ss), (dam_visual, ds)):
        for m in raw_list:
            canon = MORPH_ALIASES.get(m, m)
            if canon == "Super Banana" and canon not in label_set and "Banana" in label_set:
                sup_set.add("Banana")

    # Normalize explicit "Super <Morph>" selections into both visual and homozygous-super flags
    warnings: list[str] = []
    active_dosage: dict[str, str] = {}
    for base_m, super_m in DOSAGE_SUPER_PAIRS:
        if base_m in label_set and super_m in label_set:
            active_dosage[base_m] = super_m
            if super_m in sv:
                if base_m in sv:
                    warnings.append(f"Sire cannot be both {base_m} and {super_m}; treating as {super_m} (2 copies).")
                sv.discard(super_m)
                ss.add(base_m)
            if super_m in dv:
                if base_m in dv:
                    warnings.append(f"Dam cannot be both {base_m} and {super_m}; treating as {super_m} (2 copies).")
                dv.discard(super_m)
                ds.add(base_m)

    # Supers imply visual presence for incomplete-dominant traits
    sv |= ss
    dv |= ds

    priors: dict[str, float] = {m: 0.0 for m in labels}
    possible_hets: dict[str, float] = {}
    wt_prob_product = 1.0
    handled: set[str] = {"Normal"}

    # 1. Recessive loci (8 in top-37, 12 in top-60)
    for m in RECESSIVE_MORPHS:
        if m not in label_set:
            continue
        handled.add(m)
        s_copies = 2 if m in sv else (1 if m in sh else 0)
        d_copies = 2 if m in dv else (1 if m in dh else 0)
        p_s = s_copies / 2.0
        p_d = d_copies / 2.0
        p_vis = p_s * p_d
        p_het = p_s * (1.0 - p_d) + (1.0 - p_s) * p_d
        p_nonvis = 1.0 - p_vis
        priors[m] = float(p_vis)
        wt_prob_product *= p_nonvis
        if p_het > 0.0 and p_nonvis > 1e-9:
            possible_hets[m] = round(float(p_het / p_nonvis), 4)

    # 2. Multi-allelic complexes (exact 2x2 diploid Punnett square per complex,
    #    including explicit dosage Super classes like Yellow Belly / Super Yellow Belly!)
    def _parent_complex_alleles(parent_name: str, cname: str, members: tuple[str, ...], vis: set[str], sup: set[str]) -> tuple[str, str]:
        present = [m for m in members if m in vis]
        sup_present = [m for m in members if m in sup]
        if len(present) == 0:
            return ("WT", "WT")
        if len(present) == 1:
            a = present[0]
            return (a, a) if a in sup_present else (a, "WT")
        if len(present) == 2:
            if sup_present:
                warnings.append(f"{parent_name} carries 2 alleles ({present[0]}, {present[1]}) in {cname}; ignoring Super flag.")
            return (present[0], present[1])
        warnings.append(
            f"{parent_name} has {len(present)} alleles selected in {cname} ({', '.join(present)}); "
            f"a diploid snake can carry at most 2 — using the first two."
        )
        return (present[0], present[1])

    for cname, members in MULTI_ALLELIC_COMPLEXES.items():
        active_members = tuple(m for m in members if m in label_set)
        if not active_members:
            continue
        handled.update(active_members)
        for m in active_members:
            if m in active_dosage:
                handled.add(active_dosage[m])
        s1, s2 = _parent_complex_alleles("Sire", cname, active_members, sv, ss)
        d1, d2 = _parent_complex_alleles("Dam", cname, active_members, dv, ds)

        outcomes: list[tuple[str, str]] = [(s1, d1), (s1, d2), (s2, d1), (s2, d2)]
        # Drop homozygous lethal & Spider/Champagne/HGW compound lethal outcomes
        viable = [
            o for o in outcomes
            if not (o[0] in HOMOZYGOUS_LETHAL and o[1] in HOMOZYGOUS_LETHAL)
        ]
        if len(viable) < len(outcomes):
            warnings.append(f"Lethal {cname} combination detected; viable offspring odds renormalized over {len(viable)}/4 outcomes.")
        denom = max(len(viable), 1)
        for m in active_members:
            if m in active_dosage:
                sup_m = active_dosage[m]
                priors[sup_m] = float(sum(1 for u, v in viable if (u == m and v == m)) / denom)
                priors[m] = float(sum(1 for u, v in viable if ((u == m) ^ (v == m))) / denom)
            else:
                priors[m] = float(sum(1 for u, v in viable if (u == m or v == m)) / denom)
        p_wt_c = sum(1 for u, v in viable if (u == "WT" and v == "WT")) / denom
        wt_prob_product *= p_wt_c

    # 3. Remaining explicit standalone dosage loci (Pastel, Orange Dream, Enchi)
    for base_m, super_m in active_dosage.items():
        if base_m in handled:
            continue
        handled.update((base_m, super_m))
        s_p = 2 if base_m in ss else (1 if base_m in sv else 0)
        d_p = 2 if base_m in ds else (1 if base_m in dv else 0)
        p_s, p_d = s_p / 2.0, d_p / 2.0
        priors[super_m] = float(p_s * p_d)
        priors[base_m] = float(p_s * (1.0 - p_d) + (1.0 - p_s) * p_d)
        wt_prob_product *= (1.0 - p_s) * (1.0 - p_d)

    # 4. Remaining independent dominant / incomplete-dominant loci (incl. Banana, Enchi, OD, etc.)
    for m in labels:
        if m in handled:
            continue
        handled.add(m)
        s_c = 2 if (m in ss) else (1 if m in sv else 0)
        d_c = 2 if (m in ds) else (1 if m in dv else 0)
        p_s, p_d = s_c / 2.0, d_c / 2.0
        p_wt = (1.0 - p_s) * (1.0 - p_d)
        priors[m] = float(1.0 - p_wt)
        wt_prob_product *= p_wt

    if "Normal" in label_set:
        priors["Normal"] = float(wt_prob_product)

    guaranteed = [m for m in labels if m != "Normal" and priors[m] >= 1.0 - 1e-9]
    segregating = [m for m in labels if m != "Normal" and 1e-9 < priors[m] < 1.0 - 1e-9]
    impossible = [m for m in labels if m != "Normal" and priors[m] <= 1e-9]

    return {
        "priors": priors,
        "guaranteed": guaranteed,
        "segregating": segregating,
        "impossible": impossible,
        "possible_hets": possible_hets,
        "warnings": warnings,
    }


def load_calibration(path: str = DEFAULT_CALIBRATION_PATH) -> dict[str, Any] | None:
    p = Path(path)
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def compute_calibrated_llr(
    raw_probs: np.ndarray,
    labels: Sequence[str],
    calibration: dict[str, Any] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert raw model probabilities (..., C) into calibrated global probs & prior-free LLRs.

    Under Platt calibration fit on val split with prevalence pi_cal:
        logit(P_cal) = a * logit(p_raw) + b = LLR(x) + logit(pi_cal)
    Therefore:
        LLR(x) = a * logit(p_raw) + b - logit(pi_cal)
    """
    raw_logits = _logit(np.asarray(raw_probs, dtype=np.float64))
    if calibration is None or "per_morph" not in calibration:
        return np.asarray(raw_probs, dtype=np.float64), raw_logits

    cal_map = calibration["per_morph"]
    a = np.array([cal_map[m]["a"] for m in labels], dtype=np.float64)
    b = np.array([cal_map[m]["b"] for m in labels], dtype=np.float64)
    pi = np.array([cal_map[m]["pi_cal"] for m in labels], dtype=np.float64)

    cal_logits = a * raw_logits + b
    cal_probs = _sigmoid(cal_logits)
    llr = cal_logits - _logit(pi)
    return cal_probs, llr


def apply_mendelian_bayes(
    raw_probs: np.ndarray,
    labels: Sequence[str],
    mendelian: dict[str, Any],
    calibration: dict[str, Any] | None = None,
    llr_scale: float = 1.0,
    prior_weight: float = 1.0,
    enable_twin_transfer: bool = False,
) -> dict[str, Any]:
    """Compute exact Bayesian posterior probabilities P(morph=1 | image, Sire, Dam).

    - Impossible morphs (prior == 0): posterior = 0.0
    - Guaranteed morphs (prior == 1): posterior = 1.0
    - Segregating morphs (0 < prior < 1):
        posterior = sigmoid(llr_scale * LLR_k(x) + prior_weight * logit(prior_k)
                            + (1 - prior_weight) * logit(pi_cal_k))
      where prior_weight=1.0 is full Mendelian Bayes and prior_weight in (0, 1)
      conservatively tempers the prior shift for optimal F1/precision balance.
    """
    raw_probs = np.asarray(raw_probs, dtype=np.float64)
    cal_probs, llr = compute_calibrated_llr(raw_probs, labels, calibration)
    priors_map = mendelian["priors"]
    cal_map = calibration["per_morph"] if (calibration and "per_morph" in calibration) else None
    lbl_to_i = {m: i for i, m in enumerate(labels)}

    # Optional allelic-twin transfer for impossible twins
    eff_llr = llr.copy()
    if enable_twin_transfer:
        for group in VISUAL_TWIN_GROUPS:
            present_g = [m for m in group if m in lbl_to_i]
            possible_g = [m for m in present_g if priors_map[m] > 1e-9]
            impossible_g = [m for m in present_g if priors_map[m] <= 1e-9]
            if len(possible_g) == 1 and len(impossible_g) >= 1:
                ti = lbl_to_i[possible_g[0]]
                imp_idxs = [lbl_to_i[m] for m in impossible_g]
                twin_max = np.max(llr[..., imp_idxs], axis=-1)
                eff_llr[..., ti] = np.maximum(eff_llr[..., ti], twin_max)

    post = np.zeros_like(raw_probs, dtype=np.float64)
    for i, m in enumerate(labels):
        if m == "Normal":
            continue
        pr = priors_map[m]
        if pr <= 1e-9:
            post[..., i] = 0.0
        elif pr >= 1.0 - 1e-9:
            post[..., i] = 1.0
        else:
            pi_k = float(cal_map[m]["pi_cal"]) if (cal_map and m in cal_map) else 0.05
            eff_prior_logit = prior_weight * _logit(pr) + (1.0 - prior_weight) * _logit(pi_k)
            post[..., i] = _sigmoid(llr_scale * eff_llr[..., i] + eff_prior_logit)

    # Normal = probability that zero non-Normal morphs are expressed
    if "Normal" in lbl_to_i:
        ni = lbl_to_i["Normal"]
        if priors_map["Normal"] <= 1e-9:
            post[..., ni] = 0.0
        elif priors_map["Normal"] >= 1.0 - 1e-9:
            post[..., ni] = 1.0
        else:
            non_norm = [i for i, m in enumerate(labels) if m != "Normal" and priors_map[m] > 1e-9]
            p_none = np.prod(1.0 - post[..., non_norm], axis=-1) if non_norm else np.ones(post.shape[:-1])
            pi_n = float(cal_map["Normal"]["pi_cal"]) if (cal_map and "Normal" in cal_map) else 0.15
            eff_n_logit = prior_weight * _logit(priors_map["Normal"]) + (1.0 - prior_weight) * _logit(pi_n)
            p_norm_direct = _sigmoid(llr_scale * eff_llr[..., ni] + eff_n_logit)
            post[..., ni] = np.clip(0.5 * p_none + 0.5 * p_norm_direct, 0.0, 1.0)

    return {
        "posterior_probs": post,
        "calibrated_global_probs": cal_probs,
        "llr": eff_llr,
    }


def screen_clutch(
    baby_names: Sequence[str],
    raw_probs_matrix: np.ndarray,
    labels: Sequence[str],
    mendelian: dict[str, Any],
    calibration: dict[str, Any] | None = None,
    llr_scale: float = 1.0,
    prior_weight: float = 0.5,
    enable_twin_transfer: bool = False,
    strong_spread_thresh: float = 2.5,
    moderate_spread_thresh: float = 1.2,
) -> dict[str, Any]:
    """Analyze a clutch of N (2–10) sibling hatchlings to triage top lab-sequencing candidates.

    Combines:
      1. Exact Mendelian Bayesian posteriors per baby (eliminating impossible morphs
         and adjusting for within-clutch Mendelian priors).
      2. Within-clutch sibling differential scoring on each segregating parent gene:
         identifies babies whose visual LLR stands out above their clutchmates!
      3. Null-clutch uniformity check: flags whether the clutch shows a clear visual
         split vs. looks genetically uniform.
    """
    n_babies = len(baby_names)
    if n_babies < 2:
        raise ValueError("Clutch screening requires at least 2 hatchling photos.")

    bayes = apply_mendelian_bayes(
        raw_probs_matrix,
        labels=labels,
        mendelian=mendelian,
        calibration=calibration,
        llr_scale=llr_scale,
        prior_weight=prior_weight,
        enable_twin_transfer=enable_twin_transfer,
    )
    post = bayes["posterior_probs"]  # (N, C)
    llr = bayes["llr"]               # (N, C)
    lbl_to_i = {m: i for i, m in enumerate(labels)}

    segregating = list(mendelian["segregating"])
    guaranteed = list(mendelian["guaranteed"])

    # If user didn't enter parents (no segregating genes), fall back to all non-Normal morphs
    used_parents = bool(segregating or guaranteed)
    if not used_parents:
        cand_morphs = [m for m in labels if m != "Normal"]
    else:
        cand_morphs = segregating

    # Compute per-gene within-clutch excess LLR (relative to clutch median or min for N=2)
    cand_idxs = [lbl_to_i[m] for m in cand_morphs]
    gene_summaries = []
    # Matrix of excess LLR for each baby x candidate gene: (N, M)
    excess_mat = np.zeros((n_babies, len(cand_morphs)), dtype=np.float64)
    post_mat = np.zeros((n_babies, len(cand_morphs)), dtype=np.float64)

    for k, m in enumerate(cand_morphs):
        j = cand_idxs[k]
        col_llr = llr[:, j]
        col_post = post[:, j]
        post_mat[:, k] = col_post
        if n_babies == 2:
            # For 2 babies, excess is positive difference over the lower-scoring sibling
            baseline = float(np.min(col_llr))
        else:
            baseline = float(np.median(col_llr))
        excess = col_llr - baseline
        excess_mat[:, k] = excess

        spread = float(np.max(col_llr) - np.min(col_llr))
        top_i = int(np.argmax(col_llr))
        exp_count = float(mendelian["priors"][m] * n_babies) if used_parents else float("nan")
        n_called = int(np.sum(col_post >= 0.50))
        gene_summaries.append({
            "morph": m,
            "mendelian_prior": round(float(mendelian["priors"][m]), 3) if used_parents else None,
            "expected_in_clutch": round(exp_count, 1) if used_parents else None,
            "called_ge_50pct": n_called,
            "max_posterior": round(float(np.max(col_post)), 3),
            "min_posterior": round(float(np.min(col_post)), 3),
            "llr_spread": round(spread, 2),
            "top_baby": baby_names[top_i],
            "is_subtle_in_stacks": m in SUBTLE_STACK_MORPHS,
        })

    # Per-baby composite triage & anomaly scoring:
    # A baby is high-priority for lab sequencing if:
    #  (a) It carries the strongest extra-gene count / highest sum of posteriors among siblings, OR
    #  (b) It has a strong positive LLR spike above its siblings on a segregating parent gene
    #      that isn't already near-100% obvious (especially uncertain 0.25–0.85 posterior zone
    #      or standout excess LLR where human eyes struggle!).
    baby_rows = []
    for i, bname in enumerate(baby_names):
        called_morphs = list(guaranteed)
        uncertain_morphs: list[tuple[str, float]] = []
        standout_signals: list[tuple[str, float, float]] = []  # (morph, excess_llr, post_prob)

        for k, m in enumerate(cand_morphs):
            p_ik = float(post_mat[i, k])
            ex_ik = float(excess_mat[i, k])
            if p_ik >= 0.50:
                called_morphs.append(m)
            if 0.20 <= p_ik <= 0.85:
                uncertain_morphs.append((m, p_ik))
            # Standout relative to siblings on a candidate gene
            if ex_ik > 0.75 and p_ik >= 0.15:
                standout_signals.append((m, ex_ik, p_ik))

        called_morphs = list(dict.fromkeys(called_morphs))
        if not called_morphs and "Normal" in lbl_to_i and post[i, lbl_to_i["Normal"]] >= 0.40:
            called_morphs = ["Normal"]

        expected_gene_count = float(len(guaranteed) + np.sum(post_mat[i])) if used_parents else float(np.sum(post_mat[i]))
        max_excess_llr = float(np.max(excess_mat[i])) if len(cand_morphs) > 0 else 0.0
        best_standout_k = int(np.argmax(excess_mat[i])) if len(cand_morphs) > 0 else -1
        best_standout_morph = cand_morphs[best_standout_k] if best_standout_k >= 0 else ""
        best_standout_post = float(post_mat[i, best_standout_k]) if best_standout_k >= 0 else 0.0

        # Triage score: combines expected extra-gene richness + standout LLR anomaly above siblings
        # (weighted so babies carrying extra subtle/standout genes rise to the top!)
        extra_gene_sum = float(np.sum(post_mat[i]))
        # Uncertainty-aware bonus: standout excess LLR on genes that aren't trivial 0.999 certainties
        standout_score = float(np.max(np.where(post_mat[i] >= 0.12, excess_mat[i], 0.0))) if len(cand_morphs) > 0 else 0.0
        triage_score = extra_gene_sum + 0.45 * max(standout_score, 0.0)

        standout_signals.sort(key=lambda x: -x[1])
        uncertain_morphs.sort(key=lambda x: -x[1])

        baby_rows.append({
            "baby_idx": i,
            "baby_name": bname,
            "triage_score": round(triage_score, 3),
            "expected_total_genes": round(expected_gene_count, 2),
            "called_morphs": called_morphs,
            "called_str": ", ".join(called_morphs) if called_morphs else "Normal / Unclear",
            "top_standout_gene": best_standout_morph,
            "top_standout_excess_llr": round(max_excess_llr, 2),
            "top_standout_posterior": round(best_standout_post, 3),
            "standout_details": [f"+{m} (post {p*100:.0f}%, +{ex:.1f} LLR vs siblings)" for m, ex, p in standout_signals[:3]],
            "uncertain_details": [f"{m}? ({p*100:.0f}%)" for m, p in uncertain_morphs[:3]],
            "posteriors": {m: round(float(post[i, lbl_to_i[m]]), 4) for m in (guaranteed + cand_morphs)},
        })

    # Rank babies highest triage score first
    baby_rows.sort(key=lambda r: -r["triage_score"])
    for rank, row in enumerate(baby_rows, 1):
        row["rank"] = rank

    # Clutch-level split / uniformity diagnostic
    max_clutch_llr_spread = max((g["llr_spread"] for g in gene_summaries), default=0.0)
    top_split_gene = max(gene_summaries, key=lambda g: g["llr_spread"])["morph"] if gene_summaries else ""
    if max_clutch_llr_spread >= strong_spread_thresh:
        clutch_verdict = (
            f"Strong visual split detected across siblings (largest gap on {top_split_gene}: "
            f"{max_clutch_llr_spread:.1f} LLR). Top-ranked babies are strong lab-sequencing candidates."
        )
    elif max_clutch_llr_spread >= moderate_spread_thresh:
        clutch_verdict = (
            f"Moderate visual difference detected (strongest signal on {top_split_gene}: "
            f"{max_clutch_llr_spread:.1f} LLR). Prioritizing the top 1–2 babies for confirmation is reasonable."
        )
    else:
        clutch_verdict = (
            f"Clutch looks visually uniform across candidate genes (max LLR spread {max_clutch_llr_spread:.1f}). "
            f"Either all babies share the same visual morphs or a subtle gene is masked — consider belly/head angles or targeted RGI testing."
        )

    return {
        "n_babies": n_babies,
        "used_parents": used_parents,
        "guaranteed_morphs": guaranteed,
        "segregating_morphs": segregating,
        "possible_hets": mendelian["possible_hets"],
        "warnings": mendelian["warnings"],
        "clutch_verdict": clutch_verdict,
        "max_llr_spread": round(max_clutch_llr_spread, 2),
        "strong_spread_thresh": float(strong_spread_thresh),
        "moderate_spread_thresh": float(moderate_spread_thresh),
        "ranked_babies": baby_rows,
        "gene_summaries": sorted(gene_summaries, key=lambda g: -g["llr_spread"]),
    }
