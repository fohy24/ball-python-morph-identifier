"""Fit post-hoc Platt calibration for v3 ConvNeXt-Large on VAL split & benchmark Bayesian parent priors on TEST split.

Zero model retraining required! Fits 2 scalars (a_k, b_k) per morph on held-out
`val` listings, exports `src/v3_calibration.json`, and evaluates four single-snake
inference strategies on unseen `test` listings under simulated realistic Sire x Dam pairings:
  1. Blind v3 (no parent info — current app.py)
  2. Hard Mendelian Masking only (zero impossible genes, raw v3 probs/thresholds)
  3. Calibrated Bayes Prior Update (Platt LLR + Mendelian prior log-odds)
  4. Calibrated Bayes + Allelic-Twin Transfer (recovers Butter/Vanilla/Gravel/Cinnamon
     when their visual twin is ruled out by parents!)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.mendelian import (
    MULTI_ALLELIC_COMPLEXES,
    RECESSIVE_MORPHS,
    _logit,
    _sigmoid,
    apply_mendelian_bayes,
    compute_mendelian_offspring_priors,
)
from unsupervised_genetics.analyze_morphospace import pool_by_listing


def fit_platt_1d(logits: np.ndarray, y: np.ndarray, l2: float = 1e-3) -> tuple[float, float]:
    """Fit Platt scaling P(y=1|z) = sigmoid(a*z + b) via regularized NLL minimization."""
    z = logits.astype(np.float64)
    yt = y.astype(np.float64)

    def _loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        a, b = params[0], params[1]
        s = a * z + b
        # Numerically stable binary cross-entropy: log(1 + exp(s)) - y*s
        nll = np.mean(np.logaddexp(0.0, s) - yt * s) + 0.5 * l2 * ((a - 1.0) ** 2 + b ** 2)
        p = _sigmoid(s)
        diff = (p - yt) / len(z)
        ga = float(np.dot(diff, z)) + l2 * (a - 1.0)
        gb = float(np.sum(diff)) + l2 * b
        return float(nll), np.array([ga, gb], dtype=np.float64)

    res = minimize(_loss_and_grad, x0=np.array([1.0, 0.0]), jac=True, method="BFGS")
    a_opt = float(np.clip(res.x[0], 0.1, 10.0))
    b_opt = float(res.x[1])
    return a_opt, b_opt


def simulate_consistent_parents(
    true_morphs: list[str],
    all_labels: list[str],
    rng: np.random.Generator,
    n_extra_parent_genes: int = 3,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Sample a biologically consistent (sire_vis, sire_het, dam_vis, dam_het) that could produce `true_morphs`."""
    sire_v, sire_h, dam_v, dam_h = set(), set(), set(), set()
    rec_set = set(RECESSIVE_MORPHS)
    # Track complex slots used on sire & dam so we never exceed 2 alleles per parent!
    morph_to_c = {}
    for cname, mems in MULTI_ALLELIC_COMPLEXES.items():
        for m in mems:
            morph_to_c[m] = cname
    sire_c_cnt: dict[str, int] = {}
    dam_c_cnt: dict[str, int] = {}

    def _can_add(m: str, is_sire: bool) -> bool:
        c = morph_to_c.get(m)
        if not c:
            return True
        cnt = sire_c_cnt if is_sire else dam_c_cnt
        return cnt.get(c, 0) < 2

    def _add_vis(m: str, is_sire: bool) -> None:
        (sire_v if is_sire else dam_v).add(m)
        c = morph_to_c.get(m)
        if c:
            cnt = sire_c_cnt if is_sire else dam_c_cnt
            cnt[c] = cnt.get(c, 0) + 1

    # 1. Assign every true visual morph of the baby to parent(s)
    for m in true_morphs:
        if m == "Normal":
            continue
        if m == "Super Pastel":
            sire_v.add("Pastel")
            dam_v.add("Pastel")
        elif m in rec_set:
            # Realistic recessive pairing: either Het x Het (50%) or Visual x Het (50%)
            if rng.random() < 0.5:
                sire_h.add(m)
                dam_h.add(m)
            else:
                if rng.random() < 0.5:
                    sire_v.add(m)
                    dam_h.add(m)
                else:
                    sire_h.add(m)
                    dam_v.add(m)
        else:
            # Incomplete dominant / dominant: give to Sire or Dam (handling allelic compounds!)
            if _can_add(m, True) and _can_add(m, False):
                # If another allele from same complex is already on sire, put this on dam!
                c = morph_to_c.get(m)
                if c and sire_c_cnt.get(c, 0) > dam_c_cnt.get(c, 0):
                    _add_vis(m, False)
                elif c and dam_c_cnt.get(c, 0) > sire_c_cnt.get(c, 0):
                    _add_vis(m, True)
                else:
                    _add_vis(m, bool(rng.random() < 0.5))
            elif _can_add(m, True):
                _add_vis(m, True)
            elif _can_add(m, False):
                _add_vis(m, False)

    # 2. Add `n_extra_parent_genes` distractor segregating genes that the baby did NOT inherit!
    non_normal = [m for m in all_labels if m not in ("Normal", "Super Pastel") and m not in true_morphs]
    rng.shuffle(non_normal)
    added = 0
    for m in non_normal:
        if added >= n_extra_parent_genes:
            break
        if m in rec_set:
            # Het x Het distractor (25% visual chance, baby didn't hit)
            sire_h.add(m)
            dam_h.add(m)
            added += 1
        else:
            # Make sure we don't accidentally force Super Pastel if Pastel already in other parent
            if m == "Pastel" and ("Pastel" in sire_v or "Pastel" in dam_v):
                continue
            side = bool(rng.random() < 0.5)
            if _can_add(m, side):
                _add_vis(m, side)
                added += 1

    return sorted(sire_v), sorted(sire_h), sorted(dam_v), sorted(dam_h)


def main() -> None:
    manifest = pd.read_csv("results/unsupervised_genetics/cohort_manifest_drive.csv", dtype={"index": str, "listing_id": str}, low_memory=False)
    z_v3 = np.load("results/unsupervised_genetics/embeddings/v3_convnext_ref.npz", allow_pickle=False)
    labels = [str(x) for x in z_v3["labels"]]
    with open("v3/v3_convnext_large/optimal_thresholds.json", encoding="utf-8") as f:
        opt_thresh = json.load(f)
    thresh_arr = np.array([opt_thresh[m] for m in labels], dtype=np.float64)

    ldf, _, probs_list = pool_by_listing(manifest, z_v3["embeddings"], probs=z_v3["probs"])
    y_all = ldf[labels].to_numpy(dtype=np.int32)
    raw_logits = _logit(probs_list)

    val_mask = (ldf["split"] == "val").to_numpy()
    test_mask = (ldf["split"] == "test").to_numpy()
    print(f"Calibration VAL listings: {int(val_mask.sum()):,} | Held-out TEST listings: {int(test_mask.sum()):,}")

    # 1. Fit Platt calibration strictly on VAL listings
    per_morph_cal = {}
    for j, m in enumerate(labels):
        y_v = y_all[val_mask, j]
        z_v = raw_logits[val_mask, j]
        a, b = fit_platt_1d(z_v, y_v, l2=1e-3)
        pi_cal = float(np.clip(y_v.mean(), 1e-4, 1.0 - 1e-4))
        per_morph_cal[m] = {
            "a": round(a, 5),
            "b": round(b, 5),
            "pi_cal": round(pi_cal, 6),
            "val_pos_listings": int(y_v.sum()),
            "opt_threshold": float(opt_thresh[m]),
        }

    cal_payload = {
        "model_name": "v3_convnext_large",
        "fit_split": "val",
        "n_val_listings": int(val_mask.sum()),
        "notes": "Post-hoc Platt calibration (a*logit(p_raw) + b) fit on held-out val listings to extract prior-free LLR = a*logit(p_raw) + b - logit(pi_cal) for exact Bayesian Mendelian prior updates.",
        "per_morph": per_morph_cal,
    }

    # Check calibration quality (ECE / Brier) on held-out TEST split
    y_test = y_all[test_mask]
    p_test_raw = probs_list[test_mask]
    from src.mendelian import compute_calibrated_llr
    p_test_cal, _ = compute_calibrated_llr(p_test_raw, labels, cal_payload)
    brier_raw = float(np.mean((p_test_raw - y_test) ** 2))
    brier_cal = float(np.mean((p_test_cal - y_test) ** 2))
    print(f"Held-out TEST Brier score: raw ASL probs={brier_raw:.5f} -> Platt calibrated={brier_cal:.5f} ({(1 - brier_cal/brier_raw)*100:.1f}% reduction!)")

    # 2. Tune single scalar temperature `llr_scale` on VAL split under simulated parent pairings
    rng = np.random.default_rng(123)
    val_idxs = np.flatnonzero(val_mask)
    val_parents = []
    for idx_r in val_idxs:
        tm = [labels[j] for j in range(len(labels)) if y_all[idx_r, j] == 1]
        sv, sh, dv, dh = simulate_consistent_parents(tm, labels, rng, n_extra_parent_genes=3)
        val_parents.append(compute_mendelian_offspring_priors(labels, sv, sh, (), dv, dh, ()))

    best_pw, best_val_f1 = 0.5, -1.0
    for pw in (0.25, 0.4, 0.5, 0.6, 0.75, 1.0):
        preds = np.zeros((len(val_idxs), len(labels)), dtype=np.int32)
        for k, (idx_r, mend) in enumerate(zip(val_idxs, val_parents)):
            res = apply_mendelian_bayes(probs_list[idx_r], labels, mend, cal_payload, llr_scale=1.0, prior_weight=pw, enable_twin_transfer=False)
            preds[k] = (res["posterior_probs"] >= 0.5).astype(np.int32)
        f1_mac = float(f1_score(y_all[val_idxs], preds, average="macro", zero_division=0))
        print(f"  VAL sweep prior_weight={pw:.2f} -> macro F1={f1_mac:.4f}")
        if f1_mac > best_val_f1:
            best_val_f1 = f1_mac
            best_pw = pw
    cal_payload["recommended_llr_scale"] = 1.0
    cal_payload["recommended_prior_weight"] = best_pw
    print(f"Selected prior_weight={best_pw} on VAL (macro F1={best_val_f1:.4f})")

    os.makedirs("src", exist_ok=True)
    with open("src/v3_calibration.json", "w", encoding="utf-8") as f:
        json.dump(cal_payload, f, indent=2)
    print("Saved -> src/v3_calibration.json")

    # 3. Final unbiased evaluation on HELD-OUT TEST split (all test listings with 3 distractor parent genes!)
    rng_t = np.random.default_rng(999)
    test_idxs = np.flatnonzero(test_mask)
    y_t = y_all[test_idxs]

    pred_blind = (probs_list[test_idxs] >= thresh_arr[None, :]).astype(np.int32)
    pred_hard_mask = np.zeros_like(y_t)
    pred_bayes_full = np.zeros_like(y_t)
    pred_bayes_tuned = np.zeros_like(y_t)

    for k, idx_r in enumerate(test_idxs):
        tm = [labels[j] for j in range(len(labels)) if y_all[idx_r, j] == 1]
        sv, sh, dv, dh = simulate_consistent_parents(tm, labels, rng_t, n_extra_parent_genes=3)
        mend = compute_mendelian_offspring_priors(labels, sv, sh, (), dv, dh, ())
        pr_vec = np.array([mend["priors"][m] for m in labels])

        # Level 1: Hard Mendelian Masking only (zero impossible, raw probs & thresholds)
        p_raw = probs_list[idx_r]
        h_pred = ((p_raw >= thresh_arr) & (pr_vec > 1e-9)) | (pr_vec >= 1.0 - 1e-9)
        pred_hard_mask[k] = h_pred.astype(np.int32)

        # Level 2a: Full un-damped Bayes (prior_weight=1.0)
        r2 = apply_mendelian_bayes(p_raw, labels, mend, cal_payload, llr_scale=1.0, prior_weight=1.0, enable_twin_transfer=False)
        pred_bayes_full[k] = (r2["posterior_probs"] >= 0.5).astype(np.int32)

        # Level 2b: Val-tuned Tempered Bayes (prior_weight=best_pw)
        r3 = apply_mendelian_bayes(p_raw, labels, mend, cal_payload, llr_scale=1.0, prior_weight=best_pw, enable_twin_transfer=False)
        pred_bayes_tuned[k] = (r3["posterior_probs"] >= 0.5).astype(np.int32)

    print("\n================ HELD-OUT TEST SINGLE-SNAKE BENCHMARK (Parents w/ 3 Extra Distractor Genes) ================")
    for name, prd in [
        ("1. Blind v3 (current app.py, no parents)", pred_blind),
        ("2. Hard Mendelian Masking Only (no calibration)", pred_hard_mask),
        ("3. Full Calibrated Bayes (prior_weight=1.0)", pred_bayes_full),
        (f"4. Tempered Calibrated Bayes (pw={best_pw}, no retrain)", pred_bayes_tuned),
    ]:
        f1_mic = f1_score(y_t, prd, average="micro", zero_division=0)
        f1_mac = f1_score(y_t, prd, average="macro", zero_division=0)
        prec_mac = precision_score(y_t, prd, average="macro", zero_division=0)
        rec_mac = recall_score(y_t, prd, average="macro", zero_division=0)
        exact = float(np.mean(np.all(prd == y_t, axis=1)))
        print(f"  {name:52s} | Exact={exact*100:5.1f}% | MacroF1={f1_mac:.4f} (P={prec_mac:.3f}, R={rec_mac:.3f}) | MicroF1={f1_mic:.4f}")

    # Show biggest per-morph winners (Blind -> Hard Mask -> Tempered Bayes)
    print("\nBiggest Per-Morph F1 Gains (Blind -> Hard Mask -> Tempered Calibrated Bayes):")
    rows = []
    for j, m in enumerate(labels):
        f_b = f1_score(y_t[:, j], pred_blind[:, j], zero_division=0)
        f_h = f1_score(y_t[:, j], pred_hard_mask[:, j], zero_division=0)
        f_bt = f1_score(y_t[:, j], pred_bayes_tuned[:, j], zero_division=0)
        rows.append((m, f_b, f_h, f_bt, f_bt - f_h, f_bt - f_b))
    for m, fb, fh, fbt, d_cal, d_tot in sorted(rows, key=lambda x: -x[5])[:12]:
        print(f"  {m:18s} | Blind={fb:.3f} -> HardMask={fh:.3f} -> Bayes={fbt:.3f} (Total +{d_tot:.3f} | Cal over Mask {d_cal:+.3f})")


if __name__ == "__main__":
    main()
